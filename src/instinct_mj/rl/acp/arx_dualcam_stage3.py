"""Stage 3 Pure-RL Dual-Camera Free-Goal Door Opening & Forward Traversal (NablaEngine + Closed-Loop PODS).

Zero reference trajectory at deployment:
  * Inputs: Camera 1 (Down 48° 24x32) + Camera 2 (Fwd 18° 60x80) + Proprioception + Coarse Forward Goal `(x_g, y_g, yaw_g)`.
  * Policy (warm-started from smooth Dual-Camera Stage 2) learns via NablaEngine differentiable multi-tree physics +
    Closed-Loop PODS to approach a closed/locked or ajar door from randomized poses, press the brass lever handle to
    unlock the dynamic latch, swing the 18 kg door open, and walk straight forward through the doorway to the goal!
  * Uses ACP Paper Stage 3 mixed-batch regularization (85% pure reference-free RL + 15% door-demo gait regularization)
    and full official ACP Table 3 smoothness (`action_rate`, `action_rate_2nd`, `contact_acc`, `joint_torque`, limits).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from instinct_mj.rl.acp.arx_depth_stage2 import DEPTH_HIST_LEN, DEPTH_HIST_TAPS
from instinct_mj.rl.acp.arx_dualcam_acp import (
    CRITIC_OBS_DIM,
    DOWN_H,
    DOWN_W,
    FWD_H,
    FWD_W,
    TRACKER_VEC_DIM,
    DualCamAttentionContactPlanner,
    DualCamTrackerAC,
    DualDepthCameraGPU,
    assemble_dualcam_obs,
    configure_arx_networks,
)
from instinct_mj.rl.acp.arx_dynamic_scene import (
    DOOR_RELOCK_RAD,
    HANDLE_RELOCK_RAD,
    HANDLE_UNLOCK_RAD,
    LATCH_KP,
    LATCH_KV,
    ArxDynamicDataset,
    build_or_load_arx_dynamic_nabla,
    load_arx_dynamic_dataset,
    make_eval_mj_model,
    make_nabla_terrain,
)
from instinct_mj.rl.acp.arx_dynamic_stage2 import (
    ACT_DIM,
    LEFT_HAND_IDX,
    PROPRIO_HIST,
    PROPRIO_STEP_DIM,
    RIGHT_HAND_IDX,
    SCAN_DIM,
    GenericArxEnvHelper,
    _heading,
)
from instinct_mj.rl.acp.optim import CapturedUpdate
from instinct_mj.rl.acp.runner import lambda_return_targets
from instinct_mj.rl.nablamimic.ops import pods_compute_targets
from instinct_mj.rl.supermimic.rotations import mv, quat_to_mat, yaw_mat

# Unprivileged constant task token for free-goal forward traversal ("open & walk forward", ZERO privileged door pose!)
FREE_OBJ_GOAL = (0.50, 0.0, 0.20, math.sin(0.35), math.cos(0.35), 0.0)

# 6 deterministic ZERO-REFERENCE real MuJoCo eval scenarios (door plane x=48.0, doorway y in [-1.0, 0.0], walk in -X!)
FREE_EVAL_SCENARIOS: list[dict] = [
    {"name": "locked_center",   "x": 48.72, "y": -0.95, "yaw": math.pi,        "door_deg": 0.0,  "locked": True,  "gx": 46.20, "gy": -0.60},
    {"name": "locked_far",      "x": 49.15, "y": -1.10, "yaw": math.pi + 0.05, "door_deg": 0.0,  "locked": True,  "gx": 46.20, "gy": -0.60},
    {"name": "locked_right",    "x": 48.80, "y": -0.65, "yaw": math.pi - 0.12, "door_deg": 0.0,  "locked": True,  "gx": 46.20, "gy": -0.60},
    {"name": "ajar_center",     "x": 48.72, "y": -0.95, "yaw": math.pi,        "door_deg": 13.0, "locked": False, "gx": 46.20, "gy": -0.60},
    {"name": "ajar_far",        "x": 49.18, "y": -1.05, "yaw": math.pi + 0.10, "door_deg": 15.0, "locked": False, "gx": 46.20, "gy": -0.60},
    {"name": "closed_unlocked", "x": 48.78, "y": -0.85, "yaw": math.pi,        "door_deg": 2.0,  "locked": False, "gx": 46.20, "gy": -0.60},
]


def _yaw_to_quat(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    z0 = torch.zeros_like(half)
    return torch.stack([torch.cos(half), z0, z0, torch.sin(half)], dim=-1)


def _extract_door_front_handle_w(helper: GenericArxEnvHelper, qpos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable exact world position of the front brass door handle + door_q + handle_q."""
    d_q = qpos[:, helper.door_qadr]
    h_q = qpos[:, helper.handle_qadr]
    c, s = torch.cos(d_q), torch.sin(d_q)
    z0, o1 = torch.zeros_like(c), torch.ones_like(c)
    R_door = torch.stack(
        [
            torch.stack([c, s, z0], dim=-1),
            torch.stack([-s, c, z0], dim=-1),
            torch.stack([z0, z0, o1], dim=-1),
        ],
        dim=-2,
    )
    ch, sh = torch.cos(h_q), torch.sin(h_q)
    hl_y = -0.9 + 0.085 * ch
    hl_z = 0.98 - 0.085 * sh
    hl_f = torch.stack([torch.full_like(c, 0.105), hl_y, hl_z], dim=-1)
    p_hdl = helper.tile3_origin.unsqueeze(0) + mv(R_door, hl_f)
    return p_hdl, d_q, h_q


def assemble_stage3_free_obs(
    helper: GenericArxEnvHelper,
    cam: DualDepthCameraGPU,
    planner: DualCamAttentionContactPlanner,
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    locked: torch.Tensor,
    prop_hist: torch.Tensor,
    down_hist: torch.Tensor,
    fwd_hist: torch.Tensor,
    goal_w: torch.Tensor,     # (B, 3)
    goal_yaw: torch.Tensor,   # (B,)
    noise_scale: float = 0.0,
    lookahead: float = 0.75,
    obj_goal: torch.Tensor | None = None,
    odom_offset: torch.Tensor | None = None,
    odom_pos: torch.Tensor | None = None,
    odom_yaw: torch.Tensor | None = None,
    goal_noise: float | None = None,
    mask_arm_contacts: torch.Tensor | None = None,
):
    """Build 100% reference-free Dual-Camera obs `(vec_611, down_stack, critic_720, pack)` for Stage 3 Pure RL."""
    B = qpos.shape[0]
    dev = qpos.device
    p = qpos[:, 0:3]
    p_est = odom_pos if odom_pos is not None else (p + odom_offset if odom_offset is not None else p)
    R = quat_to_mat(qpos[:, 3:7])
    yaw = _heading(R)
    yaw_est = odom_yaw if odom_yaw is not None else yaw
    Ry = yaw_mat(R)
    RyT = Ry.transpose(-1, -2)
    if odom_yaw is not None:
        cy, sy = torch.cos(yaw_est), torch.sin(yaw_est)
        z0, o1 = torch.zeros_like(cy), torch.ones_like(cy)
        Ry_est = torch.stack(
            [torch.stack([cy, -sy, z0], dim=-1), torch.stack([sy, cy, z0], dim=-1), torch.stack([z0, z0, o1], dim=-1)],
            dim=-2,
        )
        RyT_est = Ry_est.transpose(-1, -2)
    else:
        Ry_est = Ry
        RyT_est = RyT

    p_flat = prop_hist.reshape(B, -1)
    scan_gt = helper.hmap.sample(p, yaw)

    # Pure coarse forward walking goal clamped to lookahead radius (computed in odometry-estimated pelvis frame)
    g_rel = mv(RyT_est, goal_w - p_est)
    g_xy = g_rel[:, :2]
    g_dist = g_xy.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    g_xy_c = g_xy * (g_dist.clamp(max=lookahead) / g_dist)
    dyaw = torch.atan2(torch.sin(goal_yaw - yaw_est), torch.cos(goal_yaw - yaw_est)).clamp(-0.30, 0.30)
    g_cmd = torch.stack([g_xy_c[:, 0], g_xy_c[:, 1], dyaw], dim=-1)
    g_amp = (0.04 * noise_scale) if goal_noise is None else float(goal_noise)
    if g_amp > 0.0:
        g_cmd = g_cmd + (2.0 * torch.rand_like(g_cmd) - 1.0) * g_amp

    if obj_goal is None:
        obj_goal = torch.tensor(FREE_OBJ_GOAL, dtype=torch.float32, device=dev)
    obj_goal = obj_goal.expand(B, -1)
    task_goal = torch.cat([g_cmd, obj_goal], dim=-1)

    d_dn, p_dn, d_fw, p_fw = cam.render_both(qpos.detach(), noise_scale=noise_scale)
    down_stack = torch.stack([d_dn, down_hist[:, DEPTH_HIST_TAPS[1]], down_hist[:, DEPTH_HIST_TAPS[2]]], dim=1)
    fwd_stack = torch.stack([d_fw, fwd_hist[:, DEPTH_HIST_TAPS[1]], fwd_hist[:, DEPTH_HIST_TAPS[2]]], dim=1)

    with torch.no_grad():
        p_out = planner(p_flat.detach(), task_goal.detach(), fwd_stack, p_fw, down_stack, p_dn)
        if mask_arm_contacts is not None:
            m_arm = mask_arm_contacts.bool()[:, None]
            p_out = dict(p_out)
            p_out["valid_logit"] = torch.cat(
                (p_out["valid_logit"][:, :5], torch.where(m_arm, torch.full_like(p_out["valid_logit"][:, 5:13], -10.0), p_out["valid_logit"][:, 5:13])),
                dim=-1,
            )
            p_out["active_logit"] = torch.cat(
                (p_out["active_logit"][:, :5], torch.where(m_arm, torch.full_like(p_out["active_logit"][:, 5:13], -10.0), p_out["active_logit"][:, 5:13])),
                dim=-1,
            )
        plan_cond, pred_obj_obs = planner.pack_outputs(p_out, obj_goal.detach())
    plan_cond = plan_cond.float()
    pred_obj_obs = pred_obj_obs.float()

    plan_pos_b13 = p_out["pos_b"].float()
    plan_pos_w13 = p_est.detach().unsqueeze(1) + mv(Ry_est.detach().unsqueeze(1), plan_pos_b13)
    plan_valid13 = (torch.sigmoid(p_out["valid_logit"].float()) > 0.5).float()
    plan_active13 = torch.sigmoid(p_out["active_logit"].float())
    plan_dt13 = p_out["dt"].float()
    plan_grip = p_out["grip_cmd"].float()
    plan_pos_w = plan_pos_w13[:, :9]
    plan_valid = plan_valid13[:, :9]

    vec_obs = torch.cat([p_flat, plan_cond, g_cmd, pred_obj_obs], dim=-1)  # (B, 611)

    # Rich privileged Stage 3 Critic obs (exact 720-D = 611 + 63 + 46)
    p_hdl, d_q, h_q = _extract_door_front_handle_w(helper, qpos)
    d_v = qvel[:, helper.door_vadr]
    h_v = qvel[:, helper.handle_vadr]
    v_pelvis_b = mv(R.transpose(-1, -2), qvel[:, 0:3])               # 3
    q_rel_def = qpos[:, helper.robot_q_idx] - helper.ds.default_q    # 29
    fq = qpos[:, helper.finger_q_idx]
    grip_ap = torch.stack([fq[:, 0] + fq[:, 1], fq[:, 2] + fq[:, 3]], dim=-1)  # 2
    g_rel_full = mv(RyT, goal_w - p)                                 # 3
    hdl_rel_b = mv(RyT, p_hdl - p)                                   # 3
    door_info = torch.stack(
        [d_q, d_v, h_q, h_v, locked.float(), torch.ones_like(d_q)], dim=-1
    )                                                                # 6 -> total extra = 3+29+2+3+3+6 = 46!
    critic_obs = torch.cat(
        [vec_obs, scan_gt, v_pelvis_b, q_rel_def, grip_ap, g_rel_full, hdl_rel_b, door_info], dim=-1
    )

    pack = {
        "d_dn": d_dn.detach(),
        "d_fw": d_fw.detach(),
        "scan_gt": scan_gt.detach(),
        "plan_pos_w": plan_pos_w,
        "plan_valid": plan_valid,
        "plan_pos_w13": plan_pos_w13,
        "plan_valid13": plan_valid13,
        "plan_active13": plan_active13,
        "plan_dt13": plan_dt13,
        "plan_grip": plan_grip,
    }
    return vec_obs, down_stack, critic_obs, pack


def compute_stage3_free_reward_and_done(
    helper: GenericArxEnvHelper,
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    locked: torch.Tensor,
    a: torch.Tensor,
    a_prev: torch.Tensor,
    a_prev2: torch.Tensor,
    bv_prev: torch.Tensor | None,
    prev_goal_dist: torch.Tensor,
    goal_w: torch.Tensor,
    goal_yaw: torch.Tensor,
    planned_targets_w: torch.Tensor | None,
    planned_mask: torch.Tensor | None,
    action_scale: float = 0.25,
    term_penalty_w: float = 0.5,
    soft_term_softness: float = 0.05,
):
    """Pure goal-directed RL reward for unlocking/opening the door and walking forward (ZERO reference motion!)."""
    p, R, _v, _, q_j, qd_j, bp, bR, bv, _ = helper.extract_robot_fk(qpos, qvel)
    yaw = _heading(R)
    p_hdl, d_q, h_q = _extract_door_front_handle_w(helper, qpos)

    # Hand grasp centers in world frame
    l_grasp = bp[:, LEFT_HAND_IDX] + mv(bR[:, LEFT_HAND_IDX], helper.hand_grasp_local.unsqueeze(0))
    r_grasp = bp[:, RIGHT_HAND_IDX] + mv(bR[:, RIGHT_HAND_IDX], helper.hand_grasp_local.unsqueeze(0))
    d_rh = torch.linalg.norm(r_grasp - p_hdl, dim=-1)
    d_lh = torch.linalg.norm(l_grasp - p_hdl, dim=-1)
    d_hand_hdl = torch.minimum(d_rh, d_lh)

    lk_f = locked.float()
    unlk_f = 1.0 - lk_f
    before_door = (p[:, 0] > 47.45).float()

    # 1. Unlocking phase (when locked: reach hand to front handle + press handle down past 0.34 rad!)
    r_hdl_reach = lk_f * (2.5 * torch.exp(-(d_hand_hdl ** 2) / (0.35 ** 2)) + 2.0 * torch.exp(-(d_hand_hdl ** 2) / (0.12 ** 2)))
    near_hdl = torch.exp(-(d_hand_hdl ** 2) / (0.20 ** 2))
    r_hdl_press = lk_f * near_hdl * 4.5 * (h_q / 0.42).clamp(0.0, 1.2)
    r_unlocked = 3.5 * unlk_f

    # 2. Door opening phase (once unlocked & before/passing doorway: swing door wide open!)
    r_door_open = unlk_f * (4.5 * (d_q / 1.30).clamp(0.0, 1.15))

    # 3. Forward walking progress toward goal on the far side of the doorway (-X direction)
    cur_goal_dist = torch.linalg.norm(goal_w[:, :2] - p[:, :2], dim=-1)
    progress_vel = ((prev_goal_dist - cur_goal_dist) / helper.dt).clamp(-2.0, 1.2)
    # Gate forward progress slightly when locked & very close to closed door so robot unlocks instead of headbutting!
    blocked_by_lock = lk_f * torch.sigmoid((48.55 - p[:, 0]) / 0.12)
    r_progress = (1.0 - 0.7 * blocked_by_lock) * 5.0 * progress_vel
    r_goal_prox = 3.0 * torch.exp(-(cur_goal_dist ** 2) / (1.50 ** 2)) + 4.0 * torch.exp(-(cur_goal_dist ** 2) / (0.45 ** 2))
    r_passed_door = 4.5 * torch.sigmoid((47.85 - p[:, 0]) / 0.18)
    r_doorway_lane = before_door * 1.0 * torch.exp(-((p[:, 1] - (-0.65)) ** 2) / (0.50 ** 2))

    # 4. Upright, natural height, forward facing & gentle default posture prior
    r_upright = 2.0 * R[:, 2, 2].clamp(0.0, 1.0) + 1.5 * torch.exp(-((p[:, 2] - 0.76) ** 2) / (0.12 ** 2))
    r_facing = 1.0 * torch.cos(yaw - goal_yaw)
    r_nom_pose = 0.8 * torch.exp(-(((q_j - helper.ds.default_q.unsqueeze(0)) ** 2).mean(-1)) / (0.60 ** 2))

    # 5. Dual-Camera Planner footstep/contact prior (keeps crisp natural bipedal footsteps!)
    if planned_targets_w is not None and planned_mask is not None:
        # Focus prior on feet (indices 3, 4) so legs step cleanly where the Planner sees ground
        m_feet = planned_mask[:, 3:5]
        has_ft = (m_feet.sum(-1) > 0.5).float()
        e_ft = (((bp[:, 3:5] - planned_targets_w[:, 3:5]) ** 2).sum(-1) * m_feet).sum(-1)
        r_planned = 1.0 * has_ft * torch.exp(-e_ft / ((0.30 ** 2) * m_feet.sum(-1).clamp(min=1.0)))
    else:
        r_planned = torch.zeros_like(r_upright)

    # 6. Official ACP Table 3 smoothness & physical limits
    da_robot_sum = ((a[:, :29] - a_prev[:, :29]) ** 2).sum(-1)
    da_grip_sum = ((a[:, 29:31] - a_prev[:, 29:31]) ** 2).sum(-1)
    dda_robot_sum = ((a[:, :29] - 2.0 * a_prev[:, :29] + a_prev2[:, :29]) ** 2).sum(-1)
    r_act_rate = -0.10 * da_robot_sum - 0.05 * da_grip_sum - 0.05 * dda_robot_sum

    q_tgt = helper.ds.default_q.unsqueeze(0) + action_scale * a[:, :29]
    tau = helper.nom_kp.unsqueeze(0) * (q_tgt - q_j) - helper.nom_kv.unsqueeze(0) * qd_j
    r_torque = -1e-5 * (tau ** 2).sum(-1)
    r_vel_lim = -1.0 * torch.relu(qd_j.abs() - 0.9 * helper.dof_vel_limit).clamp(max=1.0).sum(-1)
    lim_viol = (torch.relu(helper.ds.jnt_lo - q_j) + torch.relu(q_j - helper.ds.jnt_hi)).sum(-1)
    r_limits = -10.0 * lim_viol.clamp(max=30.0)

    if bv_prev is not None:
        acc_b = (bv - bv_prev) / helper.dt
        c_acc = torch.sqrt((acc_b ** 2).sum(-1) + 1e-4).sum(-1).clamp(max=500.0)
        r_contact_acc = -0.01 * c_acc
    else:
        r_contact_acc = torch.zeros_like(r_upright)

    # 7. Pure physical failure termination (fall / tilt / out-of-bounds — NO reference termination!)
    low_z = (0.76 - p[:, 2]).clamp(min=0.0) / 0.32          # fail at z < 0.44
    tilt = (1.0 - R[:, 2, 2]).clamp(min=0.0) / 0.45         # fail at R_zz < 0.55 (~56 deg)
    oob_y = (p[:, 1] - (-0.65)).abs() / 1.75
    oob_x = torch.maximum((p[:, 0] - 50.3).clamp(min=0.0), (44.8 - p[:, 0]).clamp(min=0.0)) / 0.50

    def _hq(x: torch.Tensor) -> torch.Tensor:
        return torch.where(x <= 2.0, x * x, 4.0 * x - 4.0)

    pen = _hq(torch.relu(low_z - 0.6) / 0.4) + _hq(torch.relu(tilt - 0.6) / 0.4) + _hq(torch.relu(oob_y - 0.7) / 0.3)
    r_term_pen = -term_penalty_w * pen

    rew = helper.dt * (
        r_hdl_reach + r_hdl_press + r_unlocked + r_door_open
        + r_progress + r_goal_prox + r_passed_door + r_doorway_lane
        + r_upright + r_facing + r_nom_pose + r_planned
        + r_act_rate + r_torque + r_vel_lim + r_contact_acc + r_limits + r_term_pen
    )

    max_ratio = torch.stack([low_z, tilt, oob_y, oob_x], dim=-1).max(dim=-1).values
    d_soft = torch.sigmoid((max_ratio - 1.0) / max(soft_term_softness, 1e-3))
    nonfin = (~torch.isfinite(qpos).all(-1)) | (~torch.isfinite(qvel).all(-1))
    d_soft = torch.where(nonfin, torch.ones_like(d_soft), d_soft)
    failed = (max_ratio > 1.0) | nonfin

    metrics = {
        "da_rms": torch.sqrt((da_robot_sum / 29.0) + 1e-10).detach(),
        "bv_live": bv,
        "cur_goal_dist": cur_goal_dist.detach(),
        "door_deg": (d_q * 57.2958).detach(),
        "hdl_deg": (h_q * 57.2958).detach(),
        "unlocked": unlk_f.detach(),
        "passed": (p[:, 0] < 47.7).float().detach(),
        "reached": (cur_goal_dist < 0.65).float().detach(),
        "p_x": p[:, 0].detach(),
    }
    return rew, d_soft, failed.detach(), metrics


@dataclass
class Stage3Config:
    dataset: str = "/home/duanxin/DataHHD/datasets/acp/g1_arx_contacts"
    load_stage2: str = ""
    run_name: str = "arx_dualcam_stage3_door_v1"
    log_root: str = "logs/instinct_rl/g1AcpArxDualCamS3V1"
    arch: str = "sm_86"
    islands: bool = True
    use_compile: bool = True
    use_cuda_graph: bool = True
    use_bf16: bool = True
    num_envs: int = 1024
    bptt_batch: int = 1024
    free_frac: float = 0.85          # 85% pure free-goal RL + 15% door-demo gait regularization
    horizon: int = 16
    iters: int = 3000
    critic_warmup_steps: int = 25
    max_ep_steps: int = 400
    action_scale: float = 0.25
    action_noise: float = 0.04
    imagine_action_noise: float = 0.04
    gamma: float = 0.99
    lam: float = 0.95
    pods_steps: int = 8
    pods_lr: float = 3e-4
    pods_step_rms: float = 0.020
    pods_step_floor: float = 0.15
    pods_clip: float = 3.0
    pods_max_rad: float = 0.12
    soft_term_softness: float = 0.05
    ring_buffer_steps: int = 16
    actor_ema: float = 0.005
    critic_lr: float = 5e-4
    critic_epochs: int = 4
    critic_minibatches: int = 4
    v_max: float = 45.0
    term_penalty: float = 0.5
    dr_scale: float = 1.0
    obs_noise_scale: float = 0.5
    eval_interval: int = 250
    save_interval: int = 250
    log_interval: int = 25
    seed: int = 42


def _opening_clips(ds: ArxDynamicDataset) -> list[int]:
    """Use the opening sequences present in the ARX dataset, excluding closing demos."""
    prefix = "push_right" if "push_right_729" in ds.clip_names else "open_go"
    return [
        ds.clip_names.index(name)
        for task in ("ajar_walk", prefix)
        for seed in (729, 2268)
        if (name := f"{task}_{seed}") in ds.clip_names
    ]


@torch.no_grad()
def evaluate_real_mujoco_stage3_free(
    ac: DualCamTrackerAC,
    planner: DualCamAttentionContactPlanner,
    helper: GenericArxEnvHelper,
    cam: DualDepthCameraGPU,
    ds: ArxDynamicDataset,
    meta: dict,
    action_scale: float = 0.25,
    max_steps: int = 400,
) -> dict:
    """Evaluate 6 ZERO-REFERENCE free-goal door-opening & forward-walking scenarios in real CPU MuJoCo."""
    ac.eval()
    planner.eval()
    m = make_eval_mj_model(dt=float(meta["timestep"]))
    d = mujoco.MjData(m)
    dev = helper.device
    latch_id = int(meta["latch_act_id"])

    m_j_qadr = {m.joint(j).name: int(m.jnt_qposadr[j]) for j in range(m.njnt)}
    m_j_vadr = {m.joint(j).name: int(m.jnt_dofadr[j]) for j in range(m.njnt)}
    m_uni = mujoco.MjModel.from_xml_path(meta["xml"])
    u2m_q = np.zeros(m_uni.nq, dtype=np.int64)
    u2m_v = np.zeros(m_uni.nv, dtype=np.int64)
    for j in range(m_uni.njnt):
        jn = m_uni.joint(j).name
        qa, va = int(m_uni.jnt_qposadr[j]), int(m_uni.jnt_dofadr[j])
        mqa, mva = m_j_qadr[jn], m_j_vadr[jn]
        nq_j = 7 if m_uni.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
        nv_j = 6 if m_uni.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
        u2m_q[qa : qa + nq_j] = np.arange(mqa, mqa + nq_j)
        u2m_v[va : va + nv_j] = np.arange(mva, mva + nv_j)
    m2u_q = np.argsort(u2m_q)
    m2u_v = np.argsort(u2m_v)

    # Same standing pose template as training.
    ref_cid = _opening_clips(ds)[2]
    q_template = ds.qpos[int(ds.clip_starts[ref_cid].item())].cpu().numpy().copy()

    results = {}
    for sc in FREE_EVAL_SCENARIOS:
        q0 = q_template.copy()
        q0[0], q0[1], q0[2] = sc["x"], sc["y"], 0.77
        cy, sy = math.cos(0.5 * sc["yaw"]), math.sin(0.5 * sc["yaw"])
        q0[3], q0[4], q0[5], q0[6] = cy, 0.0, 0.0, sy
        q0[meta["door_qadr"]] = math.radians(sc["door_deg"])
        q0[meta["handle_qadr"]] = 0.0

        d.qpos[u2m_q] = q0
        d.qvel[u2m_v] = 0.0
        mujoco.mj_forward(m, d)
        locked = bool(sc["locked"])

        q_t = torch.tensor(d.qpos[m2u_q], dtype=torch.float32, device=dev).unsqueeze(0)
        v_t = torch.tensor(d.qvel[m2u_v], dtype=torch.float32, device=dev).unsqueeze(0)
        a_prev = torch.zeros((1, ACT_DIM), dtype=torch.float32, device=dev)
        prop_hist = helper.proprio_step(q_t, v_t, a_prev).unsqueeze(1).expand(1, PROPRIO_HIST, -1).clone()
        dn0, _, fw0, _ = cam.render_both(q_t, noise_scale=0.0)
        down_hist = dn0.unsqueeze(1).expand(1, DEPTH_HIST_LEN, -1, -1).clone()
        fwd_hist = fw0.unsqueeze(1).expand(1, DEPTH_HIST_LEN, -1, -1).clone()
        goal_w = torch.tensor([[sc["gx"], sc["gy"], 0.76]], dtype=torch.float32, device=dev)
        goal_yaw = torch.tensor([math.pi], dtype=torch.float32, device=dev)

        max_door = float(sc["door_deg"])
        min_x = float(sc["x"])
        unlocked_ever = not locked
        fell = False
        da_sq = []
        steps = 0

        for step in range(max_steps):
            lk_t = torch.tensor([locked], dtype=torch.bool, device=dev)
            vec_obs, dstack, _, pack = assemble_stage3_free_obs(
                helper, cam, planner, q_t, v_t, lk_t, prop_hist, down_hist, fwd_hist, goal_w, goal_yaw, noise_scale=0.0
            )
            down_hist = torch.cat([down_hist[:, 1:], pack["d_dn"].unsqueeze(1)], dim=1)
            fwd_hist = torch.cat([fwd_hist[:, 1:], pack["d_fw"].unsqueeze(1)], dim=1)

            a = ac.act(vec_obs, dstack)
            if step > 0:
                da_sq.append(float(((a[0, :29] - a_prev[0, :29]) ** 2).mean().item()))
            u = helper.action_to_ctrl(a, action_scale=action_scale)[0].cpu().numpy()

            h_q = float(d.qpos[m_j_qadr["handle_axis"]])
            d_q = float(d.qpos[m_j_qadr["door_hinge"]])
            d_v = float(d.qvel[m_j_vadr["door_hinge"]])
            if h_q > HANDLE_UNLOCK_RAD:
                locked = False
                unlocked_ever = True
            elif (not locked) and d_q < DOOR_RELOCK_RAD and h_q < HANDLE_RELOCK_RAD and d_v < 0.0:
                locked = True
            kp_l = LATCH_KP if locked else 0.0
            kv_l = LATCH_KV if locked else 0.0
            m.actuator_gainprm[latch_id, 0] = kp_l
            m.actuator_biasprm[latch_id, 1] = -kp_l
            m.actuator_biasprm[latch_id, 2] = -kv_l

            d.ctrl[:] = u
            for _ in range(4):
                mujoco.mj_step(m, d)

            q_t = torch.tensor(d.qpos[m2u_q], dtype=torch.float32, device=dev).unsqueeze(0)
            v_t = torch.tensor(d.qvel[m2u_v], dtype=torch.float32, device=dev).unsqueeze(0)
            a_prev = a
            prop_hist = torch.cat([prop_hist[:, 1:], helper.proprio_step(q_t, v_t, a_prev).unsqueeze(1)], dim=1)
            max_door = max(max_door, float(np.degrees(d_q)))
            min_x = min(min_x, float(q_t[0, 0].item()))
            steps = step + 1
            if float(q_t[0, 2].item()) < 0.44 or float(quat_to_mat(q_t[:, 3:7])[0, 2, 2].item()) < 0.55:
                fell = True
                break
            if float(q_t[0, 0].item()) <= sc["gx"] + 0.45:
                break

        success = (not fell) and (min_x <= 47.0)
        passed_door = (not fell) and (min_x <= 47.7)
        results[sc["name"]] = {
            "success": success,
            "passed_door": passed_door,
            "unlocked": unlocked_ever,
            "fell": fell,
            "steps": steps,
            "max_door_deg": max_door,
            "min_x": min_x,
            "start_x": sc["x"],
            "da_rms": float(math.sqrt(np.mean(da_sq))) if da_sq else 0.0,
        }
    ac.train()
    return results


def run_stage3_training(cfg: Stage3Config) -> None:
    from nablaengine import torch_ffi

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda")

    meta_path, meta = build_or_load_arx_dynamic_nabla(arch=cfg.arch, with_dr=True, islands=cfg.islands)
    info = torch_ffi.init(device="cuda", artifact=meta["artifact"])
    torch_ffi.set_terrain(make_nabla_terrain(), device="cuda")

    ds = load_arx_dynamic_dataset(cfg.dataset, meta, device=device)
    helper = GenericArxEnvHelper(ds, meta, device=device)
    cam = DualDepthCameraGPU(meta, ds, device=device)

    ac = DualCamTrackerAC().to(device)
    ac_ema = DualCamTrackerAC().to(device)
    planner = DualCamAttentionContactPlanner().to(device)
    configure_arx_networks(ac, ac_ema, planner, cfg)

    ck = torch.load(cfg.load_stage2, map_location=device, weights_only=False)
    state_key = "ac_ema" if ("ac_ema" in ck and "best_tag" not in ck) else "ac"
    ac.load_state_dict(ck[state_key])
    # Re-initialize Critic cleanly for Stage 3's brand-new pure-RL task reward!
    for m_ in ac.critic.modules():
        if isinstance(m_, torch.nn.Linear):
            torch.nn.init.orthogonal_(m_.weight, gain=1.0)
            torch.nn.init.zeros_(m_.bias)
    torch.nn.init.orthogonal_(ac.critic[-1].weight, gain=0.1)
    ac.critic_norm.mean.zero_()
    ac.critic_norm.var.fill_(1.0)
    ac.critic_norm.count.fill_(1e-4)

    ac_ema.load_state_dict(ac.state_dict())
    for p_ in ac_ema.parameters():
        p_.requires_grad_(False)
    planner.load_state_dict(ck["planner"])
    planner.eval()
    for p_ in planner.parameters():
        p_.requires_grad_(False)

    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path(cfg.log_root) / f"{stamp}_{cfg.run_name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(
        f"[INFO] Stage 3 Dual-Camera Free-Goal Door RL ready! Warm-start={cfg.load_stage2} | "
        f"free_frac={cfg.free_frac:.2f} | log_dir={log_dir}",
        flush=True,
    )

    door_cids = _opening_clips(ds)
    door_ref_frames = torch.cat(
        [torch.arange(int(ds.clip_starts[c]), int(ds.clip_starts[c] + ds.clip_lengths[c] - 20), device=device) for c in door_cids]
    )
    door_mid_frames = torch.cat(
        [torch.arange(int(ds.clip_starts[c]) + 15, int(ds.clip_starts[c] + min(220, int(ds.clip_lengths[c]) - 25)), device=device) for c in door_cids]
    )
    q_stand_template = ds.qpos[int(ds.clip_starts[door_cids[2]])].clone()

    com_words = int(info["com_words"])
    lay = info["com_layout"]
    kp0, kp_len = lay["params.actuator_kp"]
    kv0, kv_len = lay["params.actuator_kv"]
    latch_id = int(meta["latch_act_id"])
    nom_kp = torch.tensor(meta["nominal_kp"], dtype=torch.float32, device=device)
    nom_kv = torch.tensor(meta["nominal_kv"], dtype=torch.float32, device=device)
    scale_vec = torch.full((ACT_DIM,), cfg.action_scale, dtype=torch.float32, device=device)
    scale_vec[29:31] = 1.0

    N = cfg.num_envs
    N_free = round(N * cfg.free_frac)
    is_free_env = torch.zeros((N,), dtype=torch.bool, device=device)
    is_free_env[:N_free] = True

    def sample_dr(n: int):
        pw = torch.zeros((n, com_words), dtype=torch.float32, device=device)
        s = cfg.dr_scale
        pw[:, 0:3] = (2.0 * torch.rand((n, 3), device=device) - 1.0) * (0.025 * s)
        kp_scale = torch.ones((n, kp_len), device=device)
        kv_scale = torch.ones((n, kv_len), device=device)
        if s > 0:
            kp_scale[:, :29] = 1.0 + (2.0 * torch.rand((n, 29), device=device) - 1.0) * (0.10 * s)
            kv_scale[:, :29] = 1.0 + (2.0 * torch.rand((n, 29), device=device) - 1.0) * (0.10 * s)
        pw[:, kp0 : kp0 + kp_len] = nom_kp.unsqueeze(0) * kp_scale
        pw[:, kv0 : kv0 + kv_len] = nom_kv.unsqueeze(0) * kv_scale
        fric = 1.0 + (2.0 * torch.rand((n,), device=device) - 1.0) * (0.15 * s)
        enc_bias = (2.0 * torch.rand((n, 29), device=device) - 1.0) * (0.01 * s)
        return pw, fric, enc_bias

    q_env = torch.zeros((N, meta["nq"]), dtype=torch.float32, device=device)
    v_env = torch.zeros((N, meta["nv"]), dtype=torch.float32, device=device)
    w_env = torch.zeros((N, meta["nv"]), dtype=torch.float32, device=device)
    lk_env = torch.zeros((N,), dtype=torch.bool, device=device)
    frame_env = torch.zeros((N,), dtype=torch.long, device=device)
    goal_w_env = torch.zeros((N, 3), dtype=torch.float32, device=device)
    goal_yaw_env = torch.full((N,), math.pi, dtype=torch.float32, device=device)
    a_prev_env = torch.zeros((N, ACT_DIM), dtype=torch.float32, device=device)
    a_prev2_env = torch.zeros((N, ACT_DIM), dtype=torch.float32, device=device)
    pw_env, fric_env, bias_env = sample_dr(N)
    hist_env = torch.zeros((N, PROPRIO_HIST, PROPRIO_STEP_DIM), dtype=torch.float32, device=device)
    dhist_env = torch.zeros((N, DEPTH_HIST_LEN, DOWN_H, DOWN_W), dtype=torch.float32, device=device)
    fhist_env = torch.zeros((N, DEPTH_HIST_LEN, FWD_H, FWD_W), dtype=torch.float32, device=device)
    ep_len_env = torch.zeros((N,), dtype=torch.long, device=device)

    def reset_envs(ids: torch.Tensor):
        m_n = len(ids)
        if m_n == 0:
            return
        pw_n, fr_n, bs_n = sample_dr(m_n)
        pw_env[ids] = pw_n
        fric_env[ids] = fr_n
        bias_env[ids] = bs_n
        w_env[ids] = 0.0
        a_prev_env[ids] = 0.0
        a_prev2_env[ids] = 0.0
        ep_len_env[ids] = 0

        free_ids = ids[is_free_env[ids]]
        ref_ids = ids[~is_free_env[ids]]

        if len(free_ids) > 0:
            nf = len(free_ids)
            u_mode = torch.rand((nf,), device=device)
            # 40% approach locked door | 35% approach ajar door | 25% mid-interaction perturbed door frames!
            m_lock = u_mode < 0.40
            m_ajar = (u_mode >= 0.40) & (u_mode < 0.75)
            m_mid = u_mode >= 0.75

            q_new = q_stand_template.unsqueeze(0).expand(nf, -1).clone()
            v_new = torch.zeros((nf, meta["nv"]), dtype=torch.float32, device=device)
            lk_new = torch.zeros((nf,), dtype=torch.bool, device=device)

            # Approach spawns (locked & ajar)
            n_app = int((m_lock | m_ajar).sum().item())
            if n_app > 0:
                app_mask = m_lock | m_ajar
                q_new[app_mask, 0] = 48.62 + torch.rand((n_app,), device=device) * 0.70   # x in [48.62, 49.32]
                q_new[app_mask, 1] = -1.25 + torch.rand((n_app,), device=device) * 0.75   # y in [-1.25, -0.50]
                q_new[app_mask, 2] = 0.77
                yaw_r = math.pi + (2.0 * torch.rand((n_app,), device=device) - 1.0) * 0.22
                q_new[app_mask, 3:7] = _yaw_to_quat(yaw_r)
                app_idx = app_mask.nonzero(as_tuple=False).squeeze(-1)
                q_new[app_idx[:, None], helper.robot_q_idx[None, :]] += (2.0 * torch.rand((n_app, 29), device=device) - 1.0) * 0.03
                q_new[m_lock, meta["door_qadr"]] = 0.0
                q_new[m_lock, meta["handle_qadr"]] = 0.0
                lk_new[m_lock] = True
                n_aj = int(m_ajar.sum().item())
                if n_aj > 0:
                    q_new[m_ajar, meta["door_qadr"]] = 0.03 + torch.rand((n_aj,), device=device) * 0.35
                    q_new[m_ajar, meta["handle_qadr"]] = 0.0
                    lk_new[m_ajar] = False

            # Mid-interaction spawns (gives immediate unlock/push/traverse experience!)
            n_mid = int(m_mid.sum().item())
            if n_mid > 0:
                f_mid = door_mid_frames[torch.randint(0, len(door_mid_frames), (n_mid,), device=device)]
                q_mid = ds.qpos[f_mid].clone()
                v_mid = ds.qvel[f_mid].clone()
                q_mid[:, 0] += (2.0 * torch.rand((n_mid,), device=device) - 1.0) * 0.10
                q_mid[:, 1] += (2.0 * torch.rand((n_mid,), device=device) - 1.0) * 0.10
                q_new[m_mid] = q_mid
                v_new[m_mid] = v_mid
                lk_new[m_mid] = ds.locked[f_mid]

            q_env[free_ids] = q_new
            v_env[free_ids] = v_new
            lk_env[free_ids] = lk_new
            # Random forward goal beyond the doorway
            goal_w_env[free_ids, 0] = 45.8 + torch.rand((nf,), device=device) * 0.65
            goal_w_env[free_ids, 1] = -0.80 + torch.rand((nf,), device=device) * 0.40
            goal_w_env[free_ids, 2] = 0.76
            goal_yaw_env[free_ids] = math.pi
            frame_env[free_ids] = door_ref_frames[0]

        if len(ref_ids) > 0:
            nr = len(ref_ids)
            f_new = door_ref_frames[torch.randint(0, len(door_ref_frames), (nr,), device=device)]
            frame_env[ref_ids] = f_new
            q_env[ref_ids] = ds.qpos[f_new]
            v_env[ref_ids] = ds.qvel[f_new]
            lk_env[ref_ids] = ds.locked[f_new]
            goal_w_env[ref_ids] = ds.goal_pos_w[f_new]
            goal_yaw_env[ref_ids] = ds.goal_yaw[f_new]

        hist_env[ids] = helper.proprio_step(q_env[ids], v_env[ids], a_prev_env[ids], bias_env[ids]).unsqueeze(1).expand(m_n, PROPRIO_HIST, -1)
        dn, _, fw, _ = cam.render_both(q_env[ids], noise_scale=cfg.obs_noise_scale)
        dhist_env[ids] = dn.unsqueeze(1).expand(m_n, DEPTH_HIST_LEN, -1, -1)
        fhist_env[ids] = fw.unsqueeze(1).expand(m_n, DEPTH_HIST_LEN, -1, -1)

    reset_envs(torch.arange(N, device=device))

    buf_cap = max(1, int(cfg.ring_buffer_steps))
    buf_q = torch.zeros((buf_cap, N, meta["nq"]), dtype=torch.float32, device=device)
    buf_v = torch.zeros((buf_cap, N, meta["nv"]), dtype=torch.float32, device=device)
    buf_lk = torch.zeros((buf_cap, N), dtype=torch.bool, device=device)
    buf_hist = torch.zeros((buf_cap, N, PROPRIO_HIST, PROPRIO_STEP_DIM), dtype=torch.float32, device=device)
    buf_dhist = torch.zeros((buf_cap, N, DEPTH_HIST_LEN, DOWN_H, DOWN_W), dtype=torch.float16, device=device)
    buf_fhist = torch.zeros((buf_cap, N, DEPTH_HIST_LEN, FWD_H, FWD_W), dtype=torch.float16, device=device)
    buf_ap = torch.zeros((buf_cap, N, ACT_DIM), dtype=torch.float32, device=device)
    buf_ap2 = torch.zeros((buf_cap, N, ACT_DIM), dtype=torch.float32, device=device)
    buf_f = torch.zeros((buf_cap, N), dtype=torch.long, device=device)
    buf_gw = torch.zeros((buf_cap, N, 3), dtype=torch.float32, device=device)
    buf_gy = torch.zeros((buf_cap, N), dtype=torch.float32, device=device)
    buf_pw = torch.zeros((buf_cap, N, com_words), dtype=torch.float32, device=device)
    buf_fr = torch.zeros((buf_cap, N), dtype=torch.float32, device=device)
    buf_bs = torch.zeros((buf_cap, N, 29), dtype=torch.float32, device=device)
    buf_ptr = 0
    buf_len = 0

    actor_params = list(ac.down_enc.parameters()) + list(ac.actor.parameters())
    opt_pods = torch.optim.Adam(actor_params, lr=cfg.pods_lr, fused=True)
    opt_critic = torch.optim.Adam(ac.critic.parameters(), lr=cfg.critic_lr, fused=True)

    def _value_bound(v: torch.Tensor) -> torch.Tensor:
        return cfg.v_max * torch.tanh(v / cfg.v_max)

    def _cos(it_now: int, floor: float) -> float:
        if it_now >= cfg.iters:
            return floor
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * it_now / cfg.iters))

    free_goal = torch.tensor(FREE_OBJ_GOAL, dtype=torch.float32, device=device)

    def _obs_mixed(q_in, v_in, lk_in, hist_in, dh_in, fh_in, f_in, gw_in, gy_in, num_free, noise_scale: float):
        """Assemble obs cleanly for a mixed batch of Free-Goal RL (85%) and Ref-Demo Reg (15%) envs."""
        B_m = q_in.shape[0]
        vec_out = torch.empty((B_m, TRACKER_VEC_DIM), dtype=torch.float32, device=device)
        ds_out = torch.empty((B_m, 3, DOWN_H, DOWN_W), dtype=torch.float32, device=device)
        cobs_out = torch.empty((B_m, CRITIC_OBS_DIM), dtype=torch.float32, device=device)
        d_dn_out = torch.empty((B_m, DOWN_H, DOWN_W), dtype=torch.float32, device=device)
        d_fw_out = torch.empty((B_m, FWD_H, FWD_W), dtype=torch.float32, device=device)
        scan_out = torch.empty((B_m, SCAN_DIM), dtype=torch.float32, device=device)
        ppw_out = torch.zeros((B_m, 9, 3), dtype=torch.float32, device=device)
        pval_out = torch.zeros((B_m, 9), dtype=torch.float32, device=device)

        f_idx_m, r_idx_m = slice(None, num_free), slice(num_free, None)
        if num_free:
            vf, dsf, cf, pf = assemble_stage3_free_obs(
                helper, cam, planner,
                q_in[f_idx_m], v_in[f_idx_m], lk_in[f_idx_m],
                hist_in[f_idx_m], dh_in[f_idx_m], fh_in[f_idx_m],
                gw_in[f_idx_m], gy_in[f_idx_m], noise_scale=noise_scale, obj_goal=free_goal,
            )
            vec_out[f_idx_m] = vf
            ds_out[f_idx_m] = dsf
            cobs_out[f_idx_m] = cf
            d_dn_out[f_idx_m] = pf["d_dn"]
            d_fw_out[f_idx_m] = pf["d_fw"]
            scan_out[f_idx_m] = pf["scan_gt"]
            ppw_out[f_idx_m] = pf["plan_pos_w"]
            pval_out[f_idx_m] = pf["plan_valid"]
        if num_free < B_m:
            vr, dsr, cr, pr = assemble_dualcam_obs(
                helper, cam,
                q_in[r_idx_m], v_in[r_idx_m], lk_in[r_idx_m],
                hist_in[r_idx_m], dh_in[r_idx_m], f_in[r_idx_m],
                noise_scale=noise_scale, planner=planner, fwd_hist=fh_in[r_idx_m],
                eta_obs=1.0, render_forward=True,
            )
            vec_out[r_idx_m] = vr
            ds_out[r_idx_m] = dsr
            cobs_out[r_idx_m] = cr
            d_dn_out[r_idx_m] = pr["d_dn"]
            d_fw_out[r_idx_m] = pr["d_fw"]
            scan_out[r_idx_m] = pr["scan_gt"]
            if pr["plan_pos_w"] is not None:
                ppw_out[r_idx_m] = pr["plan_pos_w"]
                pval_out[r_idx_m] = pr["plan_valid"]
        return vec_out, ds_out, cobs_out, {
            "d_dn": d_dn_out, "d_fw": d_fw_out, "scan_gt": scan_out, "plan_pos_w": ppw_out, "plan_valid": pval_out
        }

    # Initial zero-shot free-goal real MuJoCo benchmark
    res0 = evaluate_real_mujoco_stage3_free(ac_ema, planner, helper, cam, ds, meta, cfg.action_scale)
    succ0 = 100.0 * float(np.mean([r["success"] for r in res0.values()]))
    print(f"=== S3 ZERO-SHOT FREE-GOAL DOOR EVAL (BEFORE RL): {succ0:.1f}% ===", flush=True)
    for nm, r in res0.items():
        print(f"  {nm:16s}: ok={int(r['success'])} pass={int(r['passed_door'])} unlk={int(r['unlocked'])} fell={int(r['fell'])} | door={r['max_door_deg']:4.1f}deg x:{r['start_x']:.2f}->{r['min_x']:.2f} da={r['da_rms']:.3f}", flush=True)

    best_score = -1.0
    best_path = log_dir / "best_stage3.pt"
    t_start = time.time()
    free_ep_lens: list[float] = []
    free_passed_hist: list[float] = []
    free_unlk_hist: list[float] = []

    B, HZ = cfg.bptt_batch, cfg.horizon
    # Stratify by the collection mix. Both groups sample with replacement, but
    # contiguous, fixed-size slices avoid host synchronization inside capture.
    n_free = round(B * N_free / N)
    f_idx_b, r_idx_b = slice(None, n_free), slice(n_free, None)

    def imagine(batch, *, backward=True):
        q_b, v_b, lk_b = batch["q"], batch["v"], batch["locked"]
        hist_b, dhist_b, fhist_b = batch["hist"], batch["down"], batch.get("forward")
        a_prev_b, a_prev2_b = batch["prev"], batch["prev2"]
        f_b, clip_end_b = batch["frame"], batch["end"]
        pw_b, fric_b, bias_b = batch["params"], batch["friction"], batch["bias"]
        w_b = torch.zeros_like(v_b)
        gw_b, gy_b = batch["goal"], batch["yaw"]
        bv_prev_free = bv_prev_ref = None
        delta = torch.zeros((HZ, B, ACT_DIM), dtype=torch.float32, device=device, requires_grad=backward)
        vec_list, dstack_list, scan_list, cobs_list, a_pi_list, rew_list, dsoft_list = [], [], [], [], [], [], []
        met_acc = {"da_rms": 0.0, "door_deg": 0.0, "hdl_deg": 0.0, "unlocked": 0.0, "passed": 0.0, "p_x": 0.0}

        for t in range(HZ):
            vec_t, dstack_t, cobs_t, pack_t = _obs_mixed(
                q_b, v_b, lk_b, hist_b, dhist_b, fhist_b, f_b, gw_b, gy_b, n_free, noise_scale=cfg.obs_noise_scale
            )
            dhist_b = torch.cat([dhist_b[:, 1:], pack_t["d_dn"].unsqueeze(1)], dim=1)
            fhist_b = torch.cat([fhist_b[:, 1:], pack_t["d_fw"].unsqueeze(1)], dim=1)

            with torch.no_grad():
                z_dn_t, _ = ac.encode_down(dstack_t)
            a_pi_t = ac.act_with_latent(vec_t, z_dn_t)
            a_exec_t = a_pi_t + cfg.imagine_action_noise * torch.randn_like(a_pi_t) if cfg.imagine_action_noise > 0 else a_pi_t
            a_t = a_exec_t + delta[t]

            vec_list.append(vec_t.detach())
            dstack_list.append(dstack_t.detach().half())
            scan_list.append(pack_t["scan_gt"])
            cobs_list.append(cobs_t.detach())
            a_pi_list.append(a_pi_t.detach())

            with torch.no_grad():
                lk_b = helper.update_latch(q_b.detach(), v_b.detach(), lk_b)
            pw_step = pw_b.clone()
            pw_step[:, kp0 + latch_id] = torch.where(lk_b, LATCH_KP, 0.0)
            pw_step[:, kv0 + latch_id] = torch.where(lk_b, LATCH_KV, 0.0)

            prev_dist_b = torch.linalg.norm(gw_b[:, :2] - q_b[:, :2], dim=-1)
            u_t = helper.action_to_ctrl(a_t, action_scale=cfg.action_scale, enc_bias=bias_b)
            q_b, v_b, w_b = torch_ffi.step(
                q_b, v_b, w_b, u_t, fric_b, pw_step, iterations=10, substeps=4, normal=2
            )
            f_next = torch.minimum(f_b + 1, clip_end_b)

            rew_t = torch.empty((B,), dtype=torch.float32, device=device)
            dsoft_t = torch.empty((B,), dtype=torch.float32, device=device)
            if n_free:
                rf_t, df_t, _, mf_t = compute_stage3_free_reward_and_done(
                    helper, q_b[f_idx_b], v_b[f_idx_b], lk_b[f_idx_b],
                    a_t[f_idx_b], a_prev_b[f_idx_b], a_prev2_b[f_idx_b], bv_prev_free,
                    prev_dist_b[f_idx_b], gw_b[f_idx_b], gy_b[f_idx_b],
                    pack_t["plan_pos_w"][f_idx_b], pack_t["plan_valid"][f_idx_b],
                    action_scale=cfg.action_scale, term_penalty_w=cfg.term_penalty, soft_term_softness=cfg.soft_term_softness,
                )
                rew_t[f_idx_b] = rf_t
                dsoft_t[f_idx_b] = df_t
                bv_prev_free = mf_t["bv_live"]
                with torch.no_grad():
                    for key in met_acc:
                        met_acc[key] += mf_t[key].mean()
            if n_free < B:
                rr_t, dr_t, _, mr_t = helper.compute_reward_and_done(
                    q_b[r_idx_b], v_b[r_idx_b], lk_b[r_idx_b],
                    a_t[r_idx_b], a_prev_b[r_idx_b], f_next[r_idx_b],
                    term_penalty_w=cfg.term_penalty, soft_term_softness=cfg.soft_term_softness,
                    a_prev2=a_prev2_b[r_idx_b], bv_prev=bv_prev_ref,
                    planned_targets_w=pack_t["plan_pos_w"][r_idx_b], planned_mask=pack_t["plan_valid"][r_idx_b],
                    eta_rew=1.0, action_scale=cfg.action_scale,
                )
                rew_t[r_idx_b] = rr_t
                dsoft_t[r_idx_b] = dr_t
                bv_prev_ref = mr_t["bv_live"]

            rew_list.append(rew_t)
            dsoft_list.append(dsoft_t)
            a_prev2_b = a_prev_b
            a_prev_b = a_t
            hist_b = torch.cat([hist_b[:, 1:], helper.proprio_step(q_b, v_b, a_prev_b, bias_b).unsqueeze(1)], dim=1)
            f_b = f_next

        _, _, cobs_H, _ = _obs_mixed(
            q_b, v_b, lk_b, hist_b, dhist_b, fhist_b, f_b, gw_b, gy_b, n_free, noise_scale=0.0
        )
        r_mat = torch.stack(rew_list, dim=0)
        d_mat = torch.stack(dsoft_list, dim=0)
        # cumprod backward synchronizes with the host to check for zeros.
        alive = torch.stack(list(itertools.accumulate((1.0 - d_mat).unbind(), torch.mul)))
        c_t = torch.cat([torch.ones((1, B), device=device), alive[:-1]], dim=0)
        cT = alive[-1]
        disc = (cfg.gamma ** torch.arange(HZ, device=device, dtype=torch.float32)).unsqueeze(-1)
        v_H = _value_bound(ac.value(cobs_H))
        J = (disc * c_t * r_mat).sum(dim=0) + (cfg.gamma ** HZ) * cT * v_H
        loss = -J.mean()

        grad_a = torch.autograd.grad(loss, delta)[0] if backward else None
        return {
            "grad": grad_a, "J": J.detach(), "survival": cT.detach(), "alive": c_t.detach(),
            "reward": r_mat.detach(), "done": d_mat.detach(), "metrics": met_acc,
            "vec": torch.stack(vec_list), "depth": torch.stack(dstack_list),
            "scan": torch.stack(scan_list).detach(), "actions": torch.stack(a_pi_list),
            "critic": torch.stack([*cobs_list, cobs_H.detach()]),
        }

    rollout = CapturedUpdate(imagine) if cfg.use_cuda_graph else imagine

    for it in range(1, cfg.iters + 1):
        # 1. Collection step
        with torch.no_grad():
            buf_q[buf_ptr].copy_(q_env)
            buf_v[buf_ptr].copy_(v_env)
            buf_lk[buf_ptr].copy_(lk_env)
            buf_hist[buf_ptr].copy_(hist_env)
            buf_dhist[buf_ptr].copy_(dhist_env.half())
            buf_fhist[buf_ptr].copy_(fhist_env.half())
            buf_ap[buf_ptr].copy_(a_prev_env)
            buf_ap2[buf_ptr].copy_(a_prev2_env)
            buf_f[buf_ptr].copy_(frame_env)
            buf_gw[buf_ptr].copy_(goal_w_env)
            buf_gy[buf_ptr].copy_(goal_yaw_env)
            buf_pw[buf_ptr].copy_(pw_env)
            buf_fr[buf_ptr].copy_(fric_env)
            buf_bs[buf_ptr].copy_(bias_env)
            buf_ptr = (buf_ptr + 1) % buf_cap
            buf_len = min(buf_len + 1, buf_cap)

            vec_c, dstack_c, cobs_c, pack_c = _obs_mixed(
                q_env, v_env, lk_env, hist_env, dhist_env, fhist_env, frame_env, goal_w_env, goal_yaw_env, N_free,
                noise_scale=cfg.obs_noise_scale,
            )
            ac.critic_norm.update(cobs_c)
            dhist_env = torch.cat([dhist_env[:, 1:], pack_c["d_dn"].unsqueeze(1)], dim=1)
            fhist_env = torch.cat([fhist_env[:, 1:], pack_c["d_fw"].unsqueeze(1)], dim=1)

            a_pi = ac.act(vec_c, dstack_c)
            a_exec = a_pi + cfg.action_noise * torch.randn_like(a_pi)
            u_exec = helper.action_to_ctrl(a_exec, action_scale=cfg.action_scale, enc_bias=bias_env)
            lk_env = helper.update_latch(q_env, v_env, lk_env)
            pw_env[:, kp0 + latch_id] = torch.where(lk_env, LATCH_KP, 0.0)
            pw_env[:, kv0 + latch_id] = torch.where(lk_env, LATCH_KV, 0.0)
            prev_dist_c = torch.linalg.norm(goal_w_env[:, :2] - q_env[:, :2], dim=-1)
            q_env, v_env, w_env = torch_ffi.step(
                q_env, v_env, w_env, u_exec, fric_env, pw_env, iterations=10, substeps=4, normal=2
            )
            ep_len_env += 1

            # Check dones separately for free-goal envs vs ref-reg envs
            done = torch.zeros((N,), dtype=torch.bool, device=device)
            if N_free > 0:
                _, _, f_fail, _f_met = compute_stage3_free_reward_and_done(
                    helper, q_env[:N_free], v_env[:N_free], lk_env[:N_free],
                    a_exec[:N_free], a_prev_env[:N_free], a_prev2_env[:N_free], None,
                    prev_dist_c[:N_free], goal_w_env[:N_free], goal_yaw_env[:N_free], None, None,
                    action_scale=cfg.action_scale, term_penalty_w=cfg.term_penalty, soft_term_softness=cfg.soft_term_softness,
                )
                f_done = f_fail | (ep_len_env[:N_free] >= cfg.max_ep_steps) | (q_env[:N_free, 0] < goal_w_env[:N_free, 0] + 0.25)
                done[:N_free] = f_done
                if f_done.any():
                    fd_i = f_done.nonzero(as_tuple=False).squeeze(-1)
                    free_ep_lens.extend(ep_len_env[fd_i].float().cpu().tolist())
                    free_passed_hist.extend((q_env[fd_i, 0] < 47.7).float().cpu().tolist())
                    free_unlk_hist.extend((~lk_env[fd_i]).float().cpu().tolist())
                    if len(free_ep_lens) > 2000:
                        free_ep_lens = free_ep_lens[-2000:]
                        free_passed_hist = free_passed_hist[-2000:]
                        free_unlk_hist = free_unlk_hist[-2000:]
            if N_free < N:
                frame_env[N_free:] += 1
                cid_r = ds.frame_clip_id[(frame_env[N_free:] - 1).clamp(max=ds.total_frames - 1)]
                clip_end_r = ds.clip_starts[cid_r] + ds.clip_lengths[cid_r] - 1
                timeout_r = frame_env[N_free:] >= clip_end_r
                _, _, fail_r, _ = helper.compute_reward_and_done(
                    q_env[N_free:], v_env[N_free:], lk_env[N_free:],
                    a_exec[N_free:], a_prev_env[N_free:], torch.minimum(frame_env[N_free:], clip_end_r),
                    term_penalty_w=cfg.term_penalty, soft_term_softness=cfg.soft_term_softness,
                    a_prev2=a_prev2_env[N_free:], action_scale=cfg.action_scale,
                )
                done[N_free:] = fail_r | timeout_r

            a_prev2_env = a_prev_env
            a_prev_env = a_exec
            hist_env = torch.cat([hist_env[:, 1:], helper.proprio_step(q_env, v_env, a_prev_env, bias_env).unsqueeze(1)], dim=1)
            if done.any():
                reset_envs(done.nonzero(as_tuple=False).squeeze(-1))

        # 2. Differentiable Physics Closed-Loop PODS BPTT (85% Free-Goal RL + 15% Ref Reg)
        s_t = torch.randint(0, buf_len, (B,), device=device)
        s_e = torch.cat([
            torch.randint(0, max(1, N_free), (n_free,), device=device),
            N_free + torch.randint(0, max(1, N - N_free), (B - n_free,), device=device),
        ])
        frames = buf_f[s_t, s_e]
        cid = ds.frame_clip_id[frames]
        batch = {
            "q": buf_q[s_t, s_e], "v": buf_v[s_t, s_e], "locked": buf_lk[s_t, s_e],
            "hist": buf_hist[s_t, s_e], "down": buf_dhist[s_t, s_e].float(),
            "prev": buf_ap[s_t, s_e], "prev2": buf_ap2[s_t, s_e],
            "frame": frames, "end": ds.clip_starts[cid] + ds.clip_lengths[cid] - 1,
            "params": buf_pw[s_t, s_e], "friction": buf_fr[s_t, s_e], "bias": buf_bs[s_t, s_e],
            "forward": buf_fhist[s_t, s_e].float(), "goal": buf_gw[s_t, s_e], "yaw": buf_gy[s_t, s_e],
        }

        ac.requires_grad_(False)
        try:
            out = rollout(batch) if it > cfg.critic_warmup_steps else imagine(batch, backward=False)
        finally:
            ac.requires_grad_(True)
        grad_a, J, cT, c_t = out["grad"], out["J"], out["survival"], out["alive"]
        r_mat, d_mat, met_acc = out["reward"], out["done"], out["metrics"]
        vec_all, dstack_all, a_pi_all = out["vec"], out["depth"], out["actions"]
        scan_all = out["scan"]
        # Actor PODS update (after Critic warmup so terminal value gradients are calibrated!)
        if grad_a is not None:
            step_rms = cfg.pods_step_rms * _cos(it, cfg.pods_step_floor)
            lr_now = cfg.pods_lr * _cos(it, 0.15)
            for pg in opt_pods.param_groups:
                pg["lr"] = lr_now

            tgt_all, w_rows, _ = pods_compute_targets(
                grad_a=grad_a, a_pi=a_pi_all, act_scale=scale_vec,
                kappa=cfg.pods_clip, step_rms=step_rms, action_bound=0.0,
                row_weight=c_t.detach(), max_delta_rad=cfg.pods_max_rad,
            )
            v_flat = vec_all.reshape(-1, TRACKER_VEC_DIM)
            ds_flat = dstack_all.reshape(-1, 3, DOWN_H, DOWN_W)
            sg_flat = scan_all.reshape(-1, SCAN_DIM)
            y_flat = tgt_all.reshape(-1, ACT_DIM)
            w_flat = w_rows.reshape(-1)
            n_tot = v_flat.shape[0]
            mb_n = min(4096, n_tot)
            for _ in range(cfg.pods_steps):
                perm = torch.randint(0, n_tot, (mb_n,), device=device)
                z_dn, pred_scan_aux = ac.encode_down(ds_flat[perm].float())
                pred = ac.act_with_latent(v_flat[perm], z_dn)
                err = (pred - y_flat[perm]) * scale_vec
                wb = w_flat[perm]
                loss_act = (wb * (err ** 2).mean(dim=-1)).sum() / wb.sum().clamp(min=1.0)
                loss_aux = F.smooth_l1_loss(pred_scan_aux, sg_flat[perm], beta=0.05)
                loss_p = loss_act + 0.10 * loss_aux
                opt_pods.zero_grad(set_to_none=True)
                loss_p.backward()
                gn = torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
                if torch.isfinite(gn):
                    opt_pods.step()

        # Critic update
        with torch.no_grad():
            cobs_seq = out["critic"]
            V_seq = _value_bound(ac.value(cobs_seq.reshape(-1, CRITIC_OBS_DIM))).view(HZ + 1, B)
            targets = lambda_return_targets(r_mat.detach(), d_mat.detach(), V_seq, cfg.gamma, cfg.lam).clamp(-cfg.v_max, cfg.v_max)
            Xf = cobs_seq[:-1].reshape(-1, CRITIC_OBS_DIM)
            Yf = targets.reshape(-1)
            Wf = c_t.detach().reshape(-1)

        v_loss_val = 0.0
        n_cv = Xf.shape[0]
        mb_c = max(1, n_cv // max(1, cfg.critic_minibatches))
        perm_c = torch.randperm(n_cv, device=device)
        for _ in range(cfg.critic_epochs):
            for bi in range(cfg.critic_minibatches):
                idx_c = perm_c[bi * mb_c : (bi + 1) * mb_c]
                wb = Wf[idx_c]
                loss_v = (wb * ((ac.value(Xf[idx_c]) - Yf[idx_c]) ** 2)).sum() / wb.sum().clamp(min=1.0)
                opt_critic.zero_grad(set_to_none=True)
                loss_v.backward()
                gn_v = torch.nn.utils.clip_grad_norm_(ac.critic.parameters(), 1.0)
                if torch.isfinite(gn_v):
                    opt_critic.step()
                v_loss_val = loss_v.detach()

        if it > cfg.critic_warmup_steps:
            with torch.no_grad():
                for pt, ps in zip(ac_ema.parameters(), ac.parameters()):
                    pt.data.mul_(1.0 - cfg.actor_ema).add_(ps.data, alpha=cfg.actor_ema)
                for bt, bs in zip(ac_ema.buffers(), ac.buffers()):
                    bt.copy_(bs)

        if it % cfg.log_interval == 0 or it == 1:
            its = it / max(time.time() - t_start, 1e-3)
            ep_l = float(np.mean(free_ep_lens)) if free_ep_lens else 0.0
            pass_r = 100.0 * float(np.mean(free_passed_hist)) if free_passed_hist else 0.0
            unlk_r = 100.0 * float(np.mean(free_unlk_hist)) if free_unlk_hist else 0.0
            warm_s = " [WARM]" if it <= cfg.critic_warmup_steps else ""
            print(
                f"[DUAL-S3]{warm_s} it={it:5d}/{cfg.iters} ({its:.2f} it/s) | "
                f"J={J.mean().item():6.2f} surv={cT.mean().item():.3f} da={met_acc['da_rms']/HZ:.3f} | "
                f"door={met_acc['door_deg']/HZ:4.1f}deg hdl={met_acc['hdl_deg']/HZ:4.1f}deg "
                f"unlk={100*met_acc['unlocked']/HZ:4.1f}% x={met_acc['p_x']/HZ:.2f} | "
                f"ep={ep_l:5.1f} pass={pass_r:4.1f}% ep_unlk={unlk_r:4.1f}% vl={v_loss_val:.3f}",
                flush=True,
            )

        if it % cfg.save_interval == 0 or it == cfg.iters:
            ck_p = log_dir / f"dual_s3_model_{it}.pt"
            torch.save(
                {
                    "stage": "dual_s3_free_door",
                    "it": it,
                    "cfg": asdict(cfg),
                    "ac": ac.state_dict(),
                    "ac_ema": ac_ema.state_dict(),
                    "planner": planner.state_dict(),
                    "meta_path": str(meta_path),
                },
                ck_p,
            )
            print(f"[SAVE] {ck_p}", flush=True)

        if it % cfg.eval_interval == 0 or it == cfg.iters:
            res_raw = evaluate_real_mujoco_stage3_free(ac, planner, helper, cam, ds, meta, cfg.action_scale)
            res_ema = evaluate_real_mujoco_stage3_free(ac_ema, planner, helper, cam, ds, meta, cfg.action_scale)

            def _score(rdict: dict) -> tuple[float, float]:
                succ = 100.0 * float(np.mean([r["success"] for r in rdict.values()]))
                # Tie-breaker: forward distance progressed past 49.0 + door opening
                prog = float(np.mean([(r["start_x"] - r["min_x"]) for r in rdict.values()]))
                return succ, succ + 5.0 * prog

            s_raw, sc_raw = _score(res_raw)
            s_ema, sc_ema = _score(res_ema)
            use_ema = sc_ema >= sc_raw
            res = res_ema if use_ema else res_raw
            tag = "EMA" if use_ema else "RAW"
            succ_best = s_ema if use_ema else s_raw
            sc_best = max(sc_raw, sc_ema)
            print(
                f"=== REAL MUJOCO S3-FREE-DOOR EVAL @ it={it} ({tag}: succ={succ_best:.1f}% | raw={s_raw:.1f}% ema={s_ema:.1f}%) ===",
                flush=True,
            )
            for nm, r in res.items():
                print(
                    f"  {nm:16s}: ok={int(r['success'])} pass={int(r['passed_door'])} unlk={int(r['unlocked'])} fell={int(r['fell'])} | "
                    f"door={r['max_door_deg']:4.1f}deg x:{r['start_x']:.2f}->{r['min_x']:.2f} da={r['da_rms']:.3f}",
                    flush=True,
                )
            if sc_best >= best_score:
                best_score = sc_best
                torch.save(
                    {
                        "stage": "dual_s3_free_door",
                        "it": it,
                        "best_succ": succ_best,
                        "best_score": best_score,
                        "best_tag": tag,
                        "cfg": asdict(cfg),
                        "ac": ac_ema.state_dict() if use_ema else ac.state_dict(),
                        "ac_raw": ac.state_dict(),
                        "ac_ema": ac_ema.state_dict(),
                        "planner": planner.state_dict(),
                        "meta_path": str(meta_path),
                    },
                    best_path,
                )
                print(f"[BEST DUAL-S3] {best_path} ({tag} succ={succ_best:.1f}% score={best_score:.2f})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="/home/duanxin/DataHHD/datasets/acp/g1_arx_contacts")
    p.add_argument("--load-stage2", required=True)
    p.add_argument("--run-name", default="arx_dualcam_stage3_door_v1")
    p.add_argument("--log-root", default="logs/instinct_rl/g1AcpArxDualCamS3V1")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--bptt-batch", type=int, default=1024)
    p.add_argument("--free-frac", type=float, default=0.85)
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--critic-warmup-steps", type=int, default=25)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--save-interval", type=int, default=250)
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    for flag in ("islands", "use-compile", "use-cuda-graph", "use-bf16"):
        p.add_argument(f"--{flag}", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    cfg = Stage3Config(
        dataset=args.dataset,
        islands=args.islands,
        use_compile=args.use_compile,
        use_cuda_graph=args.use_cuda_graph,
        use_bf16=args.use_bf16,
        load_stage2=args.load_stage2,
        run_name=args.run_name,
        log_root=args.log_root,
        num_envs=args.num_envs,
        bptt_batch=args.bptt_batch,
        free_frac=args.free_frac,
        iters=args.iters,
        critic_warmup_steps=args.critic_warmup_steps,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
        seed=args.seed,
    )
    run_stage3_training(cfg)


if __name__ == "__main__":
    main()
