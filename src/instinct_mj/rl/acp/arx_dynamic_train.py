"""Stage 1 NablaEngine + PODS differentiable physics trainer for Dynamic Interactive G1 + ARX X5.

Trains a single contact- and object-conditioned whole-body manipulation + locomotion policy across all
9 clips of `g1_arx_contacts` (pushing movable 8 kg wooden block + stepping onto ledge, gripping/lifting/
placing movable 1.35 kg bridge plank + crossing gap, pressing spring-loaded door handle to unlock dynamic
latch + swinging 18 kg hinged door open/closed) with EXACT differentiable multi-tree contact gradients
through NablaEngine!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from instinct_mj.rl.acp.arx_dynamic_scene import (
    DOOR_RELOCK_RAD,
    HANDLE_RELOCK_RAD,
    HANDLE_UNLOCK_RAD,
    LATCH_KP,
    LATCH_KV,
    TILE_ORIGINS,
    ArxDynamicDataset,
    StaticHeightMapGPU,
    build_or_load_arx_dynamic_nabla,
    load_arx_dynamic_dataset,
    make_eval_mj_model,
    make_nabla_terrain,
)
from instinct_mj.rl.acp.kinematics import ACPKinematics
from instinct_mj.rl.acp.runner import lambda_return_targets
from instinct_mj.rl.nablamimic.ops import pods_compute_targets
from instinct_mj.rl.supermimic.rotations import mat_to_6d, mm, mv, quat_to_mat, rot_angle_sq, yaw_mat

# Ensure nabla_runtime is importable
_NABLA_RUNTIME = "/home/duanxin/Xyk/Project-Instinct/nabla_runtime"
if _NABLA_RUNTIME not in sys.path and Path(_NABLA_RUNTIME).exists():
    sys.path.insert(0, _NABLA_RUNTIME)

ACT_ROBOT_DIM = 29
ACT_GRIP_DIM = 2
ACT_DIM = ACT_ROBOT_DIM + ACT_GRIP_DIM  # 31
PROPRIO_HIST = 5
PROPRIO_STEP_DIM = 3 + 3 + 29 + 2 + 29 + 2 + ACT_DIM  # 99
SCAN_DIM = 63
CONTACT_TGT_DIM = 13 * 3 + 13 + 13  # 65 (13 next-onset pos + 13 active_now flags + 13 dt_to_next)
GOAL_DIM = 3
OBJ_OBS_DIM = 3 + 3 + 6 + 6 + 5 + 9  # 32
ACTOR_OBS_DIM = PROPRIO_HIST * PROPRIO_STEP_DIM + SCAN_DIM + CONTACT_TGT_DIM + GOAL_DIM + OBJ_OBS_DIM  # 658
PRIV_EXTRA_DIM = 3 + 29 + 2 + 6 + 6  # 46 (pelvis_lin_vel_b, ref_q_err, ref_grip_err, ref_pelvis_err, ref_obj_err)
CRITIC_OBS_DIM = ACTOR_OBS_DIM + PRIV_EXTRA_DIM  # 704

PELVIS_LINK_IDX = 2  # in CONTACT_LINKS: [l_knee, r_knee, pelvis, l_foot, r_foot, l_elbow, r_elbow, l_hand, r_hand]
LEFT_FOOT_IDX = 3
RIGHT_FOOT_IDX = 4
LEFT_HAND_IDX = 7
RIGHT_HAND_IDX = 8


def _wrap_pi(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(x), torch.cos(x))


def _heading(R: torch.Tensor) -> torch.Tensor:
    return torch.atan2(R[..., 1, 0], R[..., 0, 0])


class RunningNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, clip: float = 10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.eps = eps
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.detach().reshape(-1, self.mean.shape[0]).float()
        n = x.shape[0]
        if n == 0:
            return
        bm = x.mean(0)
        bv = x.var(0, unbiased=False)
        tot = self.count + n
        delta = bm - self.mean
        self.mean.add_(delta * (n / tot))
        m_a = self.var * self.count
        m_b = bv * n
        self.var.copy_((m_a + m_b + delta * delta * self.count * n / tot) / tot)
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + self.eps)).clamp(-self.clip, self.clip)


class ActorCritic(nn.Module):
    def __init__(self, actor_dim: int = ACTOR_OBS_DIM, critic_dim: int = CRITIC_OBS_DIM, act_dim: int = ACT_DIM):
        super().__init__()
        self.actor_norm = RunningNorm(actor_dim)
        self.critic_norm = RunningNorm(critic_dim)
        self.actor = nn.Sequential(
            nn.Linear(actor_dim, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(critic_dim, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 1),
        )
        # Small initial output weights for smooth initial policy
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor[-1].bias)
        nn.init.orthogonal_(self.critic[-1].weight, gain=0.1)
        nn.init.zeros_(self.critic[-1].bias)

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.actor_norm(obs))

    def value(self, cobs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_norm(cobs)).squeeze(-1)


@dataclass
class TrainConfig:
    dataset: str = "/home/duanxin/DataHHD/datasets/acp/g1_arx_contacts"
    run_name: str = "arx_dynamic_s1_v1"
    log_root: str = "logs/instinct_rl/g1AcpArxDynamicV1"
    arch: str = "sm_86"
    num_envs: int = 1024
    bptt_batch: int = 1024
    horizon: int = 16
    max_iters: int = 8000
    collect_steps_per_iter: int = 1
    action_scale: float = 0.25
    action_noise: float = 0.04
    gamma: float = 0.99
    lam: float = 0.95
    # PODS (official NablaMimic)
    pods_steps: int = 8
    pods_batch: int = 8192
    pods_lr: float = 6e-4
    pods_step_rms: float = 0.03
    pods_step_floor: float = 0.08
    pods_decay_iters: int = 10000
    pods_clip: float = 3.0
    pods_max_rad: float = 0.15
    imagine_action_noise: float = 0.04
    soft_term_softness: float = 0.05
    ring_buffer_steps: int = 32
    actor_ema: float = 0.005
    norm_freeze_iter: int = 3500
    # Critic (official NablaMimic survival-weighted TD-lambda + smooth value_bound)
    critic_lr: float = 5e-4
    critic_epochs: int = 4
    critic_minibatches: int = 4
    v_max: float = 38.0
    term_penalty: float = 0.5
    # DR & noise
    with_dr: bool = True
    dr_scale: float = 1.0  # 1.0 = moderate manipulation-safe DR
    obs_noise_scale: float = 0.5
    # Eval & checkpoints
    save_interval: int = 500
    eval_interval: int = 500
    log_interval: int = 25
    load_checkpoint: str = ""
    seed: int = 42


class ArxDynamicEnvHelper:
    """Shared differentiable observation, reward, termination, and dynamic latch logic for BOTH
    NablaEngine training AND real MuJoCo deterministic evaluation."""

    def __init__(self, ds: ArxDynamicDataset, meta: dict, device: torch.device | str = "cuda"):
        self.ds = ds
        self.meta = meta
        self.device = torch.device(device)
        self.hmap = StaticHeightMapGPU(self.device)

        # Differentiable FK for the 9 ACP contact links from robot pelvis + 29 hinge joints
        from instinct_mj.assets.acp_g1 import write_acp_g1_mjcf

        robot_xml = write_acp_g1_mjcf(simplified_collision=True, articulated_wrists=True)
        self.kin = ACPKinematics(
            device=str(self.device),
            joint_names=meta["robot_joint_names"],
            tracked=ds.contact_links,
            mjcf_path=robot_xml,
        )

        self.robot_q_idx = torch.tensor(meta["robot_q_idx"], dtype=torch.long, device=self.device)
        self.robot_v_idx = torch.tensor(meta["robot_v_idx"], dtype=torch.long, device=self.device)
        self.finger_q_idx = torch.tensor(meta["finger_q_idx"], dtype=torch.long, device=self.device)
        self.finger_v_idx = torch.tensor(meta["finger_v_idx"], dtype=torch.long, device=self.device)
        self.block_qadr = int(meta["block_qadr"])
        self.block_vadr = int(meta["block_vadr"])
        self.bridge_qadr = int(meta["bridge_qadr"])
        self.bridge_vadr = int(meta["bridge_vadr"])
        self.door_qadr = int(meta["door_qadr"])
        self.door_vadr = int(meta["door_vadr"])
        self.handle_qadr = int(meta["handle_qadr"])
        self.handle_vadr = int(meta["handle_vadr"])
        self.latch_act_id = int(meta["latch_act_id"])

        self.tile3_origin = torch.tensor(TILE_ORIGINS[3], dtype=torch.float32, device=self.device)
        self.handle_local_grasp = torch.tensor([0.105, -0.815, 0.98], dtype=torch.float32, device=self.device)
        self.hand_grasp_local = torch.tensor([0.1765, 0.0, 0.0], dtype=torch.float32, device=self.device)  # wrist -> ARX grasp center
        self.dt = 0.02

    def action_to_ctrl(
        self,
        a: torch.Tensor,
        action_scale: float = 0.25,
        enc_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map 31-D policy action (29 robot joints + 2 gripper commands) -> 34-D Nabla/MuJoCo ctrl."""
        B = a.shape[0]
        u = torch.zeros((B, 34), dtype=torch.float32, device=a.device)
        q_tgt = self.ds.default_q.unsqueeze(0) + action_scale * a[:, :29]
        if enc_bias is not None:
            q_tgt = q_tgt - enc_bias
        u[:, :29] = q_tgt
        # Smoothly map 2 gripper actions -> aperture in (0, 0.088), split equally across finger_1 & finger_2
        grip_ap = 0.044 * (1.0 + torch.tanh(a[:, 29:31]))  # (B, 2) in (0, 0.088)
        half = 0.5 * grip_ap
        u[:, 29] = half[:, 0]
        u[:, 30] = half[:, 0]
        u[:, 31] = half[:, 1]
        u[:, 32] = half[:, 1]
        # u[:, 33] (door_latch) stays 0.0
        return u

    def update_latch(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        locked: torch.Tensor,
    ) -> torch.Tensor:
        """Exact latch unlock/relock rule from arx_latch/sim.py."""
        h_q = qpos[:, self.handle_qadr]
        d_q = qpos[:, self.door_qadr]
        d_v = qvel[:, self.door_vadr]
        unlocked = torch.where(h_q > HANDLE_UNLOCK_RAD, torch.zeros_like(locked), locked)
        relocked = torch.where(
            (~unlocked) & (d_q < DOOR_RELOCK_RAD) & (h_q < HANDLE_RELOCK_RAD) & (d_v < 0.0),
            torch.ones_like(unlocked),
            unlocked,
        )
        return relocked

    def extract_robot_fk(self, qpos: torch.Tensor, qvel: torch.Tensor):
        p = qpos[:, 0:3]
        R = quat_to_mat(qpos[:, 3:7])
        v = qvel[:, 0:3]
        # qvel[:, 3:6] in MuJoCo is angular velocity in BODY (pelvis) frame -> transform to world frame for ACPKinematics!
        w_body = qvel[:, 3:6]
        w_world = mv(R, w_body)
        q_j = qpos[:, self.robot_q_idx]
        qd_j = qvel[:, self.robot_v_idx]
        bp, bR, bv, bw = self.kin.forward_all(p, R, v, w_world, q_j, qd_j)
        return p, R, v, w_body, q_j, qd_j, bp, bR, bv, bw

    def extract_object_kinematics(self, qpos: torch.Tensor, qvel: torch.Tensor, kind: torch.Tensor):
        """Return differentiable active-object (p_w, R_w, vel6_w, door_q, handle_q) per env."""
        B = qpos.shape[0]
        dev = qpos.device

        # Block (kind == 0)
        p_blk = qpos[:, self.block_qadr : self.block_qadr + 3]
        R_blk = quat_to_mat(qpos[:, self.block_qadr + 3 : self.block_qadr + 7])
        v_blk = qvel[:, self.block_vadr : self.block_vadr + 6]

        # Bridge (kind == 1)
        p_brg = qpos[:, self.bridge_qadr : self.bridge_qadr + 3]
        R_brg = quat_to_mat(qpos[:, self.bridge_qadr + 3 : self.bridge_qadr + 7])
        v_brg = qvel[:, self.bridge_vadr : self.bridge_vadr + 6]

        # Door (kind == 2): hinge around -Z at tile3_origin
        d_q = qpos[:, self.door_qadr]
        h_q = qpos[:, self.handle_qadr]
        d_v = qvel[:, self.door_vadr]
        h_v = qvel[:, self.handle_vadr]
        c, s = torch.cos(d_q), torch.sin(d_q)
        z0 = torch.zeros_like(c)
        o1 = torch.ones_like(c)
        R_door = torch.stack(
            [
                torch.stack([c, s, z0], dim=-1),
                torch.stack([-s, c, z0], dim=-1),
                torch.stack([z0, z0, o1], dim=-1),
            ],
            dim=-2,
        )  # (B, 3, 3) rotation by -d_q around Z
        # Handle grasp point in door frame (drops slightly as handle_axis rotates around -X)
        # lever_front tip moves along Y/Z: pivot at (0, -0.9, 0.98), offset (0.105, +0.085, 0) rotated by -h_q about X
        ch, sh = torch.cos(h_q), torch.sin(h_q)
        hl_x = torch.full_like(c, 0.105)
        hl_y = -0.9 + 0.085 * ch
        hl_z = 0.98 - 0.085 * sh
        hl = torch.stack([hl_x, hl_y, hl_z], dim=-1)
        p_door = self.tile3_origin.unsqueeze(0) + mv(R_door, hl)
        v_door = torch.stack([d_v, h_v, z0, z0, z0, z0], dim=-1)

        is_blk = (kind == 0).unsqueeze(-1)
        is_brg = (kind == 1).unsqueeze(-1)
        p_obj = torch.where(is_blk, p_blk, torch.where(is_brg, p_brg, p_door))
        R_obj = torch.where(is_blk.unsqueeze(-1), R_blk, torch.where(is_brg.unsqueeze(-1), R_brg, R_door))
        v_obj = torch.where(is_blk, v_blk, torch.where(is_brg, v_brg, v_door))
        return p_obj, R_obj, v_obj, d_q, h_q, p_blk, R_blk, p_brg, R_brg

    def proprio_step(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        a_prev: torch.Tensor,
        enc_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        R = quat_to_mat(qpos[:, 3:7])
        w_b = qvel[:, 3:6]
        g_b = -R[:, 2, :]  # projected gravity (-z world in pelvis body frame)
        q_j = qpos[:, self.robot_q_idx]
        if enc_bias is not None:
            q_j = q_j + enc_bias
        q_rel = q_j - self.ds.default_q.unsqueeze(0)
        fq = qpos[:, self.finger_q_idx]
        fv = qvel[:, self.finger_v_idx]
        grip_ap = torch.stack([fq[:, 0] + fq[:, 1], fq[:, 2] + fq[:, 3]], dim=-1)
        grip_v = torch.stack([fv[:, 0] + fv[:, 1], fv[:, 2] + fv[:, 3]], dim=-1)
        qd_j = qvel[:, self.robot_v_idx]
        return torch.cat([w_b, g_b, q_rel, grip_ap, qd_j, grip_v, a_prev], dim=-1)

    def build_obs(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        locked: torch.Tensor,
        prop_hist: torch.Tensor,  # (B, PROPRIO_HIST, 99)
        frame_idx: torch.Tensor,  # (B,)
        noise_scale: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build (actor_obs, critic_obs) cleanly in pelvis yaw frame."""
        ds = self.ds
        B = qpos.shape[0]
        dev = qpos.device

        p = qpos[:, 0:3]
        R = quat_to_mat(qpos[:, 3:7])
        yaw = _heading(R)
        Ry = yaw_mat(R)  # (B, 3, 3)
        RyT = Ry.transpose(-1, -2)

        kind = ds.frame_obj_kind[frame_idx]  # (B,)
        # 1. Proprio history (flatten)
        p_flat = prop_hist.reshape(B, -1)

        # 2. Local 9x7 static heightmap
        scan = self.hmap.sample(p, yaw)

        # 3. TRUE ACP next-onset 13-region contact targets + active_now flags + dt_to_next
        ntgt_w = ds.next_target_w[frame_idx]  # (B, 13, 3)
        nval = ds.next_target_valid[frame_idx]  # (B, 13)
        ntgt_b = mv(RyT.unsqueeze(1), ntgt_w - p.unsqueeze(1))
        ntgt_b = torch.where(nval.unsqueeze(-1), ntgt_b, torch.zeros_like(ntgt_b))
        rflag_now = ds.region_flag[frame_idx].float()  # (B, 13)
        ndt_now = ds.next_target_dt[frame_idx]  # (B, 13)
        ct_flat = torch.cat([ntgt_b.reshape(B, -1), rflag_now, ndt_now], dim=-1)  # (B, 65)

        # 4. Goal command (lookahead pelvis XY + delta yaw)
        g_pos_w = ds.goal_pos_w[frame_idx]
        g_yaw = ds.goal_yaw[frame_idx]
        g_rel = mv(RyT, g_pos_w - p)
        g_cmd = torch.stack([g_rel[:, 0], g_rel[:, 1], _wrap_pi(g_yaw - yaw)], dim=-1)

        # 5. Dynamic object state + next-target in pelvis yaw frame (32 floats)
        p_obj, R_obj, v_obj, d_q, h_q, _, _, _, _ = self.extract_object_kinematics(qpos, qvel, kind)
        type_oh = F.one_hot(kind, num_classes=3).float()  # (B, 3)
        obj_pos_b = mv(RyT, p_obj - p)  # (B, 3)
        obj_rot6_b = mat_to_6d(mm(RyT, R_obj))  # (B, 6)
        # Rotate linear/angular vel into pelvis yaw frame for free objects; keep [door_v, handle_v, 0..] for door
        is_door = (kind == 2).unsqueeze(-1)
        v_lin_b = mv(RyT, v_obj[:, 0:3])
        v_ang_b = mv(RyT, v_obj[:, 3:6])
        obj_vel_b = torch.where(is_door, v_obj, torch.cat([v_lin_b, v_ang_b], dim=-1))  # (B, 6)

        hinge_rel = mv(RyT, self.tile3_origin.unsqueeze(0) - p)
        door_extra = torch.where(
            is_door,
            torch.stack([d_q, h_q, locked.float(), hinge_rel[:, 0], hinge_rel[:, 1]], dim=-1),
            torch.zeros((B, 5), dtype=torch.float32, device=dev),
        )  # (B, 5)

        # Short-horizon reference object target (t + 5 frames = 0.1 s ahead, clamped to clip end)
        cid = ds.frame_clip_id[frame_idx]
        clip_end = ds.clip_starts[cid] + ds.clip_lengths[cid] - 1
        f_look = torch.minimum(frame_idx + 5, clip_end)
        q_ref_l = ds.qpos[f_look]
        v_ref_l = ds.qvel[f_look]
        p_obj_ref, R_obj_ref, _, d_q_ref, h_q_ref, _, _, _, _ = self.extract_object_kinematics(q_ref_l, v_ref_l, kind)
        ref_obj_pos_b = mv(RyT, p_obj_ref - p)  # (B, 3)
        ref_obj_dyaw = _wrap_pi(_heading(R_obj_ref) - yaw)
        fq_ref = q_ref_l[:, self.finger_q_idx]
        # Pre-clamp target command when inner gripper pad is in contact at lookahead (generates full clamping force!)
        rf_look = ds.region_flag[f_look]
        l_in_l = rf_look[:, 9].float()
        r_in_l = rf_look[:, 11].float()
        ref_grip = torch.stack(
            [
                (fq_ref[:, 0] + fq_ref[:, 1] - 0.020 * l_in_l).clamp(0.0, 0.088),
                (fq_ref[:, 2] + fq_ref[:, 3] - 0.020 * r_in_l).clamp(0.0, 0.088),
            ],
            dim=-1,
        )  # (B, 2)
        obj_tgt = torch.cat(
            [
                ref_obj_pos_b,
                torch.sin(ref_obj_dyaw).unsqueeze(-1),
                torch.cos(ref_obj_dyaw).unsqueeze(-1),
                torch.where(is_door, d_q_ref.unsqueeze(-1), torch.zeros((B, 1), device=dev)),
                torch.where(is_door, h_q_ref.unsqueeze(-1), torch.zeros((B, 1), device=dev)),
                ref_grip,
            ],
            dim=-1,
        )  # (B, 9)

        if noise_scale > 0.0:
            scan = scan + (2.0 * torch.rand_like(scan) - 1.0) * (0.04 * noise_scale)
            ntgt_b = ntgt_b + (2.0 * torch.rand_like(ntgt_b) - 1.0) * (0.03 * noise_scale)
            ct_flat = torch.cat([ntgt_b.reshape(B, -1), rflag_now, ndt_now], dim=-1)
            g_cmd = g_cmd + (2.0 * torch.rand_like(g_cmd) - 1.0) * (0.05 * noise_scale)
            obj_pos_b = obj_pos_b + (2.0 * torch.rand_like(obj_pos_b) - 1.0) * (0.015 * noise_scale)

        actor_obs = torch.cat(
            [p_flat, scan, ct_flat, g_cmd, type_oh, obj_pos_b, obj_rot6_b, obj_vel_b, door_extra, obj_tgt],
            dim=-1,
        )

        # Privileged critic extras (exact current reference error + pelvis linear velocity)
        q_ref = ds.qpos[frame_idx]
        p_ref = q_ref[:, 0:3]
        R_ref = quat_to_mat(q_ref[:, 3:7])
        p_obj_cur_ref, _, _, d_q_cur_ref, h_q_cur_ref, _, _, _, _ = self.extract_object_kinematics(
            q_ref, ds.qvel[frame_idx], kind
        )
        v_pelvis_b = mv(R.transpose(-1, -2), qvel[:, 0:3])
        ref_q_err = q_ref[:, self.robot_q_idx] - qpos[:, self.robot_q_idx]
        fq_cur = qpos[:, self.finger_q_idx]
        fq_cur_ref = q_ref[:, self.finger_q_idx]
        ref_grip_err = torch.stack(
            [(fq_cur_ref[:, 0] + fq_cur_ref[:, 1]) - (fq_cur[:, 0] + fq_cur[:, 1]),
             (fq_cur_ref[:, 2] + fq_cur_ref[:, 3]) - (fq_cur[:, 2] + fq_cur[:, 3])],
            dim=-1,
        )
        ref_pelvis_err = torch.cat(
            [mv(RyT, p_ref - p), (R_ref[:, 2, :] - R[:, 2, :])],
            dim=-1,
        )
        ref_obj_err = torch.cat(
            [
                mv(RyT, p_obj_cur_ref - p_obj),
                (d_q_cur_ref - d_q).unsqueeze(-1),
                (h_q_cur_ref - h_q).unsqueeze(-1),
                (ds.locked[frame_idx].float() - locked.float()).unsqueeze(-1),
            ],
            dim=-1,
        )
        critic_obs = torch.cat([actor_obs, v_pelvis_b, ref_q_err, ref_grip_err, ref_pelvis_err, ref_obj_err], dim=-1)
        return actor_obs, critic_obs

    def compute_reward_and_done(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        locked: torch.Tensor,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        frame_idx: torch.Tensor,
        term_penalty_w: float = 0.5,
        soft_term_softness: float = 0.05,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Differentiable step reward + soft termination d_t + hard failure + metrics."""
        ds = self.ds
        q_ref = ds.qpos[frame_idx]
        v_ref = ds.qvel[frame_idx]
        kind = ds.frame_obj_kind[frame_idx]

        p, R, v, w_b, q_j, qd_j, bp, bR, bv, bw = self.extract_robot_fk(qpos, qvel)
        p_ref = q_ref[:, 0:3]
        R_ref = quat_to_mat(q_ref[:, 3:7])
        q_j_ref = q_ref[:, self.robot_q_idx]
        qd_j_ref = v_ref[:, self.robot_v_idx]
        bp_ref = ds.ref_body_pos[frame_idx]
        bR_ref = ds.ref_body_rot[frame_idx]

        # 1. Whole-body ACP robot tracking rewards
        e_base_pos = ((p - p_ref) ** 2).sum(-1)
        e_base_ori = rot_angle_sq(R, R_ref)
        e_q = ((q_j - q_j_ref) ** 2).mean(-1)
        e_qd = ((qd_j - qd_j_ref) ** 2).mean(-1)
        e_body_pos = ((bp - bp_ref) ** 2).sum(-1).mean(-1)
        e_body_ori = rot_angle_sq(bR, bR_ref).mean(-1)

        r_base_pos = 1.5 * torch.exp(-e_base_pos / (0.25**2))
        r_base_ori = 1.0 * torch.exp(-e_base_ori / (0.40**2))
        r_q = 2.0 * torch.exp(-e_q / (0.25**2))
        r_qd = 0.5 * torch.exp(-e_qd / (2.5**2))
        r_body_pos = 2.5 * torch.exp(-e_body_pos / (0.15**2))
        r_body_ori = 1.0 * torch.exp(-e_body_ori / (0.50**2))

        # Active contact tracking (feet + wrists when in contact with terrain/object)
        # Map 9 contact links: for hands, use ARX grasp center offset from wrist_yaw_link!
        l_grasp = bp[:, LEFT_HAND_IDX] + mv(bR[:, LEFT_HAND_IDX], self.hand_grasp_local.unsqueeze(0))
        r_grasp = bp[:, RIGHT_HAND_IDX] + mv(bR[:, RIGHT_HAND_IDX], self.hand_grasp_local.unsqueeze(0))
        l_grasp_ref = bp_ref[:, LEFT_HAND_IDX] + mv(bR_ref[:, LEFT_HAND_IDX], self.hand_grasp_local.unsqueeze(0))
        r_grasp_ref = bp_ref[:, RIGHT_HAND_IDX] + mv(bR_ref[:, RIGHT_HAND_IDX], self.hand_grasp_local.unsqueeze(0))
        e_grasp = ((l_grasp - l_grasp_ref) ** 2).sum(-1) + ((r_grasp - r_grasp_ref) ** 2).sum(-1)
        r_grasp = 2.0 * torch.exp(-e_grasp / (0.10**2))

        # 2. Motorized ARX X5 gripper aperture & clamping-force tracking
        #    When inner pad is grasping (left_inner=9, right_inner=11): never penalize closing tighter than
        #    measured gap q_ref (e.g. 52mm plank needs u_grip~32mm to generate 10N normal force!); reward
        #    commanding u_grip near (q_ref - 20mm) so real clamping friction holds the plank/handle firmly!
        fq = qpos[:, self.finger_q_idx]
        fq_ref = q_ref[:, self.finger_q_idx]
        ap_l, ap_r = fq[:, 0] + fq[:, 1], fq[:, 2] + fq[:, 3]
        ap_l_ref, ap_r_ref = fq_ref[:, 0] + fq_ref[:, 1], fq_ref[:, 2] + fq_ref[:, 3]
        u_grip = 0.044 * (1.0 + torch.tanh(a[:, 29:31]))  # (B, 2) commanded aperture
        rf_now = ds.region_flag[frame_idx]
        l_in = rf_now[:, 9].float()
        r_in = rf_now[:, 11].float()
        # Free-space aperture error (symmetric) vs grasping aperture error (one-sided + clamp command target)
        err_l_free = (ap_l - ap_l_ref) ** 2
        err_r_free = (ap_r - ap_r_ref) ** 2
        u_l_clamp_tgt = (ap_l_ref - 0.020).clamp(0.0, 0.088)
        u_r_clamp_tgt = (ap_r_ref - 0.020).clamp(0.0, 0.088)
        err_l_grasp = torch.relu(ap_l - ap_l_ref) ** 2 + (u_grip[:, 0] - u_l_clamp_tgt) ** 2
        err_r_grasp = torch.relu(ap_r - ap_r_ref) ** 2 + (u_grip[:, 1] - u_r_clamp_tgt) ** 2
        e_grip = (1.0 - l_in) * err_l_free + l_in * err_l_grasp + (1.0 - r_in) * err_r_free + r_in * err_r_grasp
        r_grip = 1.8 * torch.exp(-e_grip / (0.015**2))

        # 3. DYNAMIC MOVABLE OBJECT & DOOR TRACKING (exact differentiable NablaEngine contact gradients!)
        _, _, _, d_q, h_q, p_blk, R_blk, p_brg, R_brg = self.extract_object_kinematics(qpos, qvel, kind)
        _, _, _, d_q_ref, h_q_ref, p_blk_ref, R_blk_ref, p_brg_ref, R_brg_ref = self.extract_object_kinematics(
            q_ref, v_ref, kind
        )
        m_blk = (kind == 0).float()
        m_brg = (kind == 1).float()
        m_door = (kind == 2).float()

        e_blk_pos = ((p_blk - p_blk_ref) ** 2).sum(-1)
        e_blk_ori = rot_angle_sq(R_blk, R_blk_ref)
        r_blk = m_blk * (3.5 * torch.exp(-e_blk_pos / (0.12**2)) + 1.0 * torch.exp(-e_blk_ori / (0.30**2)))

        e_brg_pos = ((p_brg - p_brg_ref) ** 2).sum(-1)
        e_brg_ori = rot_angle_sq(R_brg, R_brg_ref)
        r_brg = m_brg * (4.5 * torch.exp(-e_brg_pos / (0.08**2)) + 1.5 * torch.exp(-e_brg_ori / (0.25**2)))

        e_door = (d_q - d_q_ref) ** 2
        e_handle = (h_q - h_q_ref) ** 2
        r_door = m_door * (
            3.5 * torch.exp(-e_door / (0.15**2))
            + 2.5 * torch.exp(-e_handle / (0.12**2))
            + 0.5 * (locked == ds.locked[frame_idx]).float()
        )
        r_obj = r_blk + r_brg + r_door

        # 4. Regularization
        da_robot = ((a[:, :29] - a_prev[:, :29]) ** 2).mean(-1)
        da_grip = ((a[:, 29:31] - a_prev[:, 29:31]) ** 2).mean(-1)
        r_act_rate = -0.05 * da_robot - 0.02 * da_grip
        lim_viol = (torch.relu(self.ds.jnt_lo - q_j) + torch.relu(q_j - self.ds.jnt_hi)).sum(-1)
        r_limits = -1.5 * lim_viol

        # 5. Failure terminations & official nablapo Huber-quad pre-termination penalty
        e_z = (p[:, 2] - p_ref[:, 2]).abs()
        e_xy = torch.linalg.norm(p[:, :2] - p_ref[:, :2], dim=-1)
        e_pg = torch.linalg.norm(R[:, 2, :] - R_ref[:, 2, :], dim=-1)
        e_foot = torch.maximum(
            torch.linalg.norm(bp[:, LEFT_FOOT_IDX] - bp_ref[:, LEFT_FOOT_IDX], dim=-1),
            torch.linalg.norm(bp[:, RIGHT_FOOT_IDX] - bp_ref[:, RIGHT_FOOT_IDX], dim=-1),
        )
        # Gentle object divergence bound (only fail if block/bridge catastrophically dropped/flung)
        e_obj_pos = m_blk * torch.sqrt(e_blk_pos + 1e-8) + m_brg * torch.sqrt(e_brg_pos + 1e-8)

        h_z, h_xy, h_pg, h_foot, h_obj = 0.35, 0.50, 0.55, 0.42, 0.55

        def _huber_quad(x: torch.Tensor) -> torch.Tensor:
            return torch.where(x <= 2.0, x * x, 4.0 * x - 4.0)

        pen = (
            _huber_quad(torch.relu(e_z - 0.6 * h_z) / (0.4 * h_z))
            + _huber_quad(torch.relu(e_xy - 0.6 * h_xy) / (0.4 * h_xy))
            + _huber_quad(torch.relu(e_pg - 0.6 * h_pg) / (0.4 * h_pg))
            + _huber_quad(torch.relu(e_foot - 0.6 * h_foot) / (0.4 * h_foot))
            + _huber_quad(torch.relu(e_obj_pos - 0.6 * h_obj) / (0.4 * h_obj))
        )
        r_term_pen = -term_penalty_w * pen

        # Step reward (scaled by dt=0.02 like ACP)
        rew = self.dt * (
            r_base_pos + r_base_ori + r_q + r_qd + r_body_pos + r_body_ori + r_grasp + r_grip + r_obj
            + r_act_rate + r_limits + r_term_pen
        )

        # Differentiable soft termination (official SuperMimic/NablaMimic softness=0.05) + hard failure
        max_ratio = torch.stack(
            [e_z / h_z, e_xy / h_xy, e_pg / h_pg, e_foot / h_foot, e_obj_pos / h_obj], dim=-1
        ).max(dim=-1).values
        d_soft = torch.sigmoid((max_ratio - 1.0) / max(soft_term_softness, 1e-3))
        nonfin = (~torch.isfinite(qpos).all(-1)) | (~torch.isfinite(qvel).all(-1))
        d_soft = torch.where(nonfin, torch.ones_like(d_soft), d_soft)
        failed = (max_ratio > 1.0) | nonfin

        metrics = {
            "r_robot": (r_base_pos + r_base_ori + r_q + r_body_pos + r_grasp).detach(),
            "r_obj": r_obj.detach(),
            "r_grip": r_grip.detach(),
            "e_pelvis_mm": (torch.sqrt(e_base_pos + 1e-10) * 1000.0).detach(),
            "e_blk_cm": (torch.sqrt(e_blk_pos + 1e-10) * 100.0).detach(),
            "e_brg_cm": (torch.sqrt(e_brg_pos + 1e-10) * 100.0).detach(),
            "e_door_deg": (torch.sqrt(e_door + 1e-10) * 57.2958).detach(),
            "e_handle_deg": (torch.sqrt(e_handle + 1e-10) * 57.2958).detach(),
            "m_blk": m_blk.detach(),
            "m_brg": m_brg.detach(),
            "m_door": m_door.detach(),
        }
        return rew, d_soft, failed.detach(), metrics


class AdaptiveBinSampler:
    """Per-clip adaptive failure-weighted start-frame sampler (SuperMimic/ACP ReturnSampler style)."""

    def __init__(self, ds: ArxDynamicDataset, bin_frames: int = 50, device: torch.device | str = "cuda"):
        self.ds = ds
        self.device = torch.device(device)
        self.bin_starts: list[int] = []
        self.bin_ends: list[int] = []
        self.bin_clip: list[int] = []
        for cid in range(ds.num_clips):
            s = int(ds.clip_starts[cid].item())
            L = int(ds.clip_lengths[cid].item())
            # Leave at least 32 frames before end of clip
            usable = max(1, L - 32)
            nb = max(1, (usable + bin_frames - 1) // bin_frames)
            for b in range(nb):
                bs = s + b * bin_frames
                be = min(s + usable, bs + bin_frames)
                if bs < be:
                    self.bin_starts.append(bs)
                    self.bin_ends.append(be)
                    self.bin_clip.append(cid)
        self.num_bins = len(self.bin_starts)
        self.b_start = torch.tensor(self.bin_starts, dtype=torch.long, device=self.device)
        self.b_end = torch.tensor(self.bin_ends, dtype=torch.long, device=self.device)
        self.fail_ema = torch.full((self.num_bins,), 0.5, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def update(self, bin_ids: torch.Tensor, failed: torch.Tensor) -> None:
        if len(bin_ids) == 0:
            return
        ones = torch.ones_like(bin_ids, dtype=torch.float32)
        cnt = torch.zeros(self.num_bins, device=self.device).scatter_add_(0, bin_ids, ones)
        fsum = torch.zeros(self.num_bins, device=self.device).scatter_add_(0, bin_ids, failed.float())
        mask = cnt > 0
        rate = fsum[mask] / cnt[mask]
        self.fail_ema[mask] = 0.9 * self.fail_ema[mask] + 0.1 * rate

    @torch.no_grad()
    def sample(self, n: int, start_zero_prob: float = 0.15) -> tuple[torch.Tensor, torch.Tensor]:
        # Clip-balanced uniform base (0.25) + strong failure-weighted focus (0.75) so rare hard
        # clips like edge_grip lift/place and push_right_2268 receive ample updates!
        clip_counts = torch.bincount(
            torch.tensor(self.bin_clip, dtype=torch.long, device=self.device), minlength=self.ds.num_clips
        ).float().clamp(min=1.0)
        bin_base = 1.0 / (self.ds.num_clips * clip_counts[torch.tensor(self.bin_clip, dtype=torch.long, device=self.device)])
        f_w = (self.fail_ema + 0.04) ** 1.5
        f_w = f_w / f_w.sum()
        w = 0.25 * bin_base + 0.75 * f_w
        b_idx = torch.multinomial(w, n, replacement=True)
        lo = self.b_start[b_idx]
        hi = self.b_end[b_idx]
        span = (hi - lo).clamp(min=1)
        f = lo + (torch.rand(n, device=self.device) * span.float()).long().clamp(max=span - 1)
        # 15% chance to start cleanly at frame 0 of a uniformly sampled clip!
        z_mask = torch.rand(n, device=self.device) < start_zero_prob
        if z_mask.any():
            c_rand = torch.randint(0, self.ds.num_clips, (int(z_mask.sum().item()),), device=self.device)
            f[z_mask] = self.ds.clip_starts[c_rand]
        return f, b_idx


@torch.no_grad()
def evaluate_real_mujoco(
    ac: ActorCritic,
    helper: ArxDynamicEnvHelper,
    ds: ArxDynamicDataset,
    meta: dict,
    action_scale: float = 0.25,
) -> dict:
    """Deterministic full-clip evaluation in REAL CPU MuJoCo (`mujoco.mj_step`) across ALL 9 clips!"""
    ac.eval()
    m = make_eval_mj_model(dt=float(meta["timestep"]))
    d = mujoco.MjData(m)
    dev = helper.device
    latch_id = int(meta["latch_act_id"])

    # Map unified qpos/qvel indices in m (identical names!)
    m_j_qadr = {m.joint(j).name: int(m.jnt_qposadr[j]) for j in range(m.njnt)}
    m_j_vadr = {m.joint(j).name: int(m.jnt_dofadr[j]) for j in range(m.njnt)}
    # Check if m has exact same joint ordering as meta["xml"]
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

    results = {}
    for cid in range(ds.num_clips):
        name = ds.clip_names[cid]
        s0 = int(ds.clip_starts[cid].item())
        L = int(ds.clip_lengths[cid].item())
        kind = int(ds.clip_kinds[cid].item())

        q_init = ds.qpos[s0].cpu().numpy()
        v_init = ds.qvel[s0].cpu().numpy()
        d.qpos[u2m_q] = q_init
        d.qvel[u2m_v] = v_init
        mujoco.mj_forward(m, d)
        locked = bool(ds.locked[s0].item())

        q_t = ds.qpos[s0 : s0 + 1]
        v_t = ds.qvel[s0 : s0 + 1]
        a_prev = torch.zeros((1, ACT_DIM), dtype=torch.float32, device=dev)
        p0 = helper.proprio_step(q_t, v_t, a_prev)
        prop_hist = p0.unsqueeze(1).expand(1, PROPRIO_HIST, -1).clone()

        pelvis_errs, obj_errs, handle_errs = [], [], []
        steps_done = 0
        for step in range(L - 1):
            f_idx = torch.tensor([s0 + step], dtype=torch.long, device=dev)
            lk_t = torch.tensor([locked], dtype=torch.bool, device=dev)
            obs, _ = helper.build_obs(q_t, v_t, lk_t, prop_hist, f_idx, noise_scale=0.0)
            a = ac.act(obs)
            u = helper.action_to_ctrl(a, action_scale=action_scale)[0].cpu().numpy()

            # Dynamic latch update in real MuJoCo
            h_q = float(d.qpos[m_j_qadr["handle_axis"]])
            d_q = float(d.qpos[m_j_qadr["door_hinge"]])
            d_v = float(d.qvel[m_j_vadr["door_hinge"]])
            if h_q > HANDLE_UNLOCK_RAD:
                locked = False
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
            f_next = torch.tensor([s0 + step + 1], dtype=torch.long, device=dev)
            lk_t2 = torch.tensor([locked], dtype=torch.bool, device=dev)
            _, _, failed, met = helper.compute_reward_and_done(q_t, v_t, lk_t2, a, a_prev, f_next)
            a_prev = a
            p_new = helper.proprio_step(q_t, v_t, a_prev)
            prop_hist = torch.cat([prop_hist[:, 1:], p_new.unsqueeze(1)], dim=1)
            pelvis_errs.append(float(met["e_pelvis_mm"].item()))
            if kind == 0:
                obj_errs.append(float(met["e_blk_cm"].item()))
            elif kind == 1:
                obj_errs.append(float(met["e_brg_cm"].item()))
            else:
                obj_errs.append(float(met["e_door_deg"].item()))
                handle_errs.append(float(met["e_handle_deg"].item()))
            steps_done = step + 1
            if bool(failed.item()):
                break

        pct = 100.0 * steps_done / max(1, L - 1)
        results[name] = {
            "pct": pct,
            "steps": steps_done,
            "total": L - 1,
            "pelvis_mm": float(np.mean(pelvis_errs)) if pelvis_errs else 999.0,
            "obj_err": float(np.mean(obj_errs)) if obj_errs else 999.0,
            "obj_unit": "deg" if kind == 2 else "cm",
            "handle_deg": float(np.mean(handle_errs)) if handle_errs else 0.0,
        }
    ac.train()
    return results


def train(cfg: TrainConfig) -> None:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda")

    from nablaengine import torch_ffi

    meta_path, meta = build_or_load_arx_dynamic_nabla(arch=cfg.arch, with_dr=cfg.with_dr)
    info = torch_ffi.init(device="cuda", artifact=meta["artifact"])
    torch_ffi.set_terrain(make_nabla_terrain(), device="cuda")

    ds = load_arx_dynamic_dataset(cfg.dataset, meta, device=device)
    helper = ArxDynamicEnvHelper(ds, meta, device=device)
    sampler = AdaptiveBinSampler(ds, bin_frames=50, device=device)

    ac = ActorCritic().to(device)
    ac_ema = ActorCritic().to(device)
    ac_ema.load_state_dict(ac.state_dict())
    for p in ac_ema.parameters():
        p.requires_grad_(False)

    opt_pods = torch.optim.Adam(ac.actor.parameters(), lr=cfg.pods_lr)
    opt_critic = torch.optim.Adam(ac.critic.parameters(), lr=cfg.critic_lr)

    start_it = 0
    best_eval_pct = -1.0
    if cfg.load_checkpoint:
        ck = torch.load(cfg.load_checkpoint, map_location=device, weights_only=False)
        ac.load_state_dict(ck["ac"])
        ac_ema.load_state_dict(ck.get("ac_ema", ck["ac"]))
        if "opt_pods" in ck:
            opt_pods.load_state_dict(ck["opt_pods"])
        if "opt_critic" in ck:
            opt_critic.load_state_dict(ck["opt_critic"])
        start_it = int(ck.get("it", 0))
        print(f"[INFO] Resumed from {cfg.load_checkpoint} at it={start_it}", flush=True)

    # Create run log directory
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path(cfg.log_root) / f"{stamp}_{cfg.run_name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(
        f"[INFO] ARX Dynamic Nabla Stage 1 ready: {ds.num_clips} clips ({ds.total_frames} frames) | "
        f"N={cfg.num_envs} B={cfg.bptt_batch} H={cfg.horizon} | actor_obs={ACTOR_OBS_DIM} critic_obs={CRITIC_OBS_DIM} | "
        f"log_dir={log_dir}",
        flush=True,
    )

    # PhysicsParams layout & nominal buffers
    com_words = int(info["com_words"])
    lay = info["com_layout"]
    kp0, kp_len = lay["params.actuator_kp"]
    kv0, kv_len = lay["params.actuator_kv"]
    latch_id = int(meta["latch_act_id"])
    nom_kp = torch.tensor(meta["nominal_kp"], dtype=torch.float32, device=device)
    nom_kv = torch.tensor(meta["nominal_kv"], dtype=torch.float32, device=device)

    has_full_dr = cfg.with_dr and ("params.dof_armature" in lay)
    if has_full_dr:
        arm0, arm_len = lay["params.dof_armature"]
        tm0, _ = lay["params.torso_mass"]
        bi0, bi_len = lay["params.body_inertial"]
        nom_arm = torch.tensor(meta["nominal_armature"], dtype=torch.float32, device=device)
        nom_tm = float(meta["nominal_torso_mass"])
        nom_leg_m = torch.tensor(meta["nominal_leg_masses"], dtype=torch.float32, device=device)
        nom_leg_I = torch.tensor(meta["nominal_leg_inertias"], dtype=torch.float32, device=device)

    N = cfg.num_envs

    def sample_dr(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample per-env (pw_base, fric, enc_bias)."""
        pw = torch.zeros((n, com_words), dtype=torch.float32, device=device)
        s = cfg.dr_scale if cfg.with_dr else 0.0
        # Torso COM offset ±2.5 cm
        pw[:, 0:3] = (2.0 * torch.rand((n, 3), device=device) - 1.0) * (0.025 * s)
        # PD gain DR ±10% on 29 robot joints (keep gripper & latch exact!)
        kp_scale = torch.ones((n, kp_len), device=device)
        kv_scale = torch.ones((n, kv_len), device=device)
        if s > 0:
            kp_scale[:, :29] = 1.0 + (2.0 * torch.rand((n, 29), device=device) - 1.0) * (0.10 * s)
            kv_scale[:, :29] = 1.0 + (2.0 * torch.rand((n, 29), device=device) - 1.0) * (0.10 * s)
        pw[:, kp0 : kp0 + kp_len] = nom_kp.unsqueeze(0) * kp_scale
        pw[:, kv0 : kv0 + kv_len] = nom_kv.unsqueeze(0) * kv_scale
        if has_full_dr:
            arm_scale = torch.ones((n, arm_len), device=device)
            if s > 0:
                arm_scale[:, :39] = 1.0 + (2.0 * torch.rand((n, 39), device=device) - 1.0) * (0.10 * s)
            pw[:, arm0 : arm0 + arm_len] = nom_arm.unsqueeze(0) * arm_scale
            tm_scale = 1.0 + (2.0 * torch.rand((n,), device=device) - 1.0) * (0.10 * s)
            pw[:, tm0] = nom_tm * tm_scale
            lm_scale = 1.0 + (2.0 * torch.rand((n, len(nom_leg_m)), device=device) - 1.0) * (0.08 * s)
            lm = nom_leg_m.unsqueeze(0) * lm_scale  # (n, L)
            lI = nom_leg_I.unsqueeze(0) * lm_scale.unsqueeze(-1)  # (n, L, 3)
            # NablaEngine packs body_inertial as [m, Ix, Iy, Iz] per body
            bi = torch.cat([lm.unsqueeze(-1), lI], dim=-1).reshape(n, -1)
            pw[:, bi0 : bi0 + bi_len] = bi
        fric = torch.ones((n,), dtype=torch.float32, device=device)
        if s > 0:
            fric = 1.0 + (2.0 * torch.rand((n,), device=device) - 1.0) * (0.15 * s)
        enc_bias = (2.0 * torch.rand((n, 29), device=device) - 1.0) * (0.01 * s)
        return pw, fric, enc_bias

    # Initialize vectorized collection envs
    pw_env, fric_env, bias_env = sample_dr(N)
    frame_env, bin_env = sampler.sample(N)
    q_env = ds.qpos[frame_env].clone()
    v_env = ds.qvel[frame_env].clone()
    w_env = torch.zeros_like(v_env)
    lk_env = ds.locked[frame_env].clone()
    a_prev_env = torch.zeros((N, ACT_DIM), dtype=torch.float32, device=device)
    p0_env = helper.proprio_step(q_env, v_env, a_prev_env, bias_env)
    hist_env = p0_env.unsqueeze(1).expand(N, PROPRIO_HIST, -1).clone()
    ep_len_env = torch.zeros((N,), dtype=torch.long, device=device)

    def reset_envs(ids: torch.Tensor) -> None:
        m = len(ids)
        if m == 0:
            return
        f_new, b_new = sampler.sample(m)
        frame_env[ids] = f_new
        bin_env[ids] = b_new
        q_env[ids] = ds.qpos[f_new]
        v_env[ids] = ds.qvel[f_new]
        w_env[ids] = 0.0
        lk_env[ids] = ds.locked[f_new]
        a_prev_env[ids] = 0.0
        pw_n, fr_n, bs_n = sample_dr(m)
        pw_env[ids] = pw_n
        fric_env[ids] = fr_n
        bias_env[ids] = bs_n
        p0 = helper.proprio_step(q_env[ids], v_env[ids], a_prev_env[ids], bias_env[ids])
        hist_env[ids] = p0.unsqueeze(1).expand(m, PROPRIO_HIST, -1)
        ep_len_env[ids] = 0

    # Rolling state ring buffer (decorrelates starting states across recent collection steps, like official NablaMimic)
    buf_cap = max(1, int(cfg.ring_buffer_steps))
    buf_q = torch.zeros((buf_cap, N, meta["nq"]), dtype=torch.float32, device=device)
    buf_v = torch.zeros((buf_cap, N, meta["nv"]), dtype=torch.float32, device=device)
    buf_lk = torch.zeros((buf_cap, N), dtype=torch.bool, device=device)
    buf_hist = torch.zeros((buf_cap, N, PROPRIO_HIST, PROPRIO_STEP_DIM), dtype=torch.float32, device=device)
    buf_ap = torch.zeros((buf_cap, N, ACT_DIM), dtype=torch.float32, device=device)
    buf_f = torch.zeros((buf_cap, N), dtype=torch.long, device=device)
    buf_pw = torch.zeros((buf_cap, N, com_words), dtype=torch.float32, device=device)
    buf_fr = torch.zeros((buf_cap, N), dtype=torch.float32, device=device)
    buf_bs = torch.zeros((buf_cap, N, 29), dtype=torch.float32, device=device)
    buf_ptr = 0
    buf_len = 0

    def _value_bound(v: torch.Tensor) -> torch.Tensor:
        return cfg.v_max * torch.tanh(v / cfg.v_max)

    # Rolling log accumulators
    ep_lens_hist: list[float] = []
    ep_fail_hist: list[float] = []
    t_start = time.time()

    def _pods_cosine(it: int, floor: float) -> float:
        if it >= cfg.pods_decay_iters:
            return floor
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * it / cfg.pods_decay_iters))

    scale_vec = torch.full((ACT_DIM,), cfg.action_scale, dtype=torch.float32, device=device)
    scale_vec[29:31] = 1.0  # gripper actions already in unit tanh space

    for it in range(start_it + 1, cfg.max_iters + 1):
        # ------------------------------------------------------------------
        # 1. Real-horizon vectorized collection in NablaEngine (no_grad)
        # ------------------------------------------------------------------
        with torch.no_grad():
            for _ in range(cfg.collect_steps_per_iter):
                # Store current pre-step state into ring buffer before advancing
                buf_q[buf_ptr].copy_(q_env)
                buf_v[buf_ptr].copy_(v_env)
                buf_lk[buf_ptr].copy_(lk_env)
                buf_hist[buf_ptr].copy_(hist_env)
                buf_ap[buf_ptr].copy_(a_prev_env)
                buf_f[buf_ptr].copy_(frame_env)
                buf_pw[buf_ptr].copy_(pw_env)
                buf_fr[buf_ptr].copy_(fric_env)
                buf_bs[buf_ptr].copy_(bias_env)
                buf_ptr = (buf_ptr + 1) % buf_cap
                buf_len = min(buf_len + 1, buf_cap)

                obs_c, cobs_c = helper.build_obs(
                    q_env, v_env, lk_env, hist_env, frame_env, noise_scale=cfg.obs_noise_scale
                )
                if it <= cfg.norm_freeze_iter:
                    ac.actor_norm.update(obs_c)
                ac.critic_norm.update(cobs_c)
                a_pi = ac.act(obs_c)
                a_exec = a_pi + cfg.action_noise * torch.randn_like(a_pi)
                u_exec = helper.action_to_ctrl(a_exec, action_scale=cfg.action_scale, enc_bias=bias_env)

                lk_env = helper.update_latch(q_env, v_env, lk_env)
                pw_env[:, kp0 + latch_id] = torch.where(lk_env, LATCH_KP, 0.0)
                pw_env[:, kv0 + latch_id] = torch.where(lk_env, LATCH_KV, 0.0)

                q_env, v_env, w_env = torch_ffi.step(
                    q_env, v_env, w_env, u_exec, fric_env, pw_env, iterations=10, substeps=4, normal=2
                )
                ep_len_env += 1
                frame_env = frame_env + 1
                cid = ds.frame_clip_id[(frame_env - 1).clamp(max=ds.total_frames - 1)]
                clip_end = ds.clip_starts[cid] + ds.clip_lengths[cid] - 1
                timeout = frame_env >= clip_end
                frame_clamped = torch.minimum(frame_env, clip_end)

                _, _, failed, _ = helper.compute_reward_and_done(
                    q_env, v_env, lk_env, a_exec, a_prev_env, frame_clamped,
                    term_penalty_w=cfg.term_penalty, soft_term_softness=cfg.soft_term_softness,
                )
                a_prev_env = a_exec
                p_new = helper.proprio_step(q_env, v_env, a_prev_env, bias_env)
                hist_env = torch.cat([hist_env[:, 1:], p_new.unsqueeze(1)], dim=1)

                done = failed | timeout
                if done.any():
                    d_ids = done.nonzero(as_tuple=False).squeeze(-1)
                    sampler.update(bin_env[d_ids], failed[d_ids])
                    ep_lens_hist.extend(ep_len_env[d_ids].float().cpu().tolist())
                    ep_fail_hist.extend(failed[d_ids].float().cpu().tolist())
                    if len(ep_lens_hist) > 2000:
                        ep_lens_hist = ep_lens_hist[-2000:]
                        ep_fail_hist = ep_fail_hist[-2000:]
                    reset_envs(d_ids)

        # ------------------------------------------------------------------
        # 2. Official NablaMimic Closed-Loop PODS + Randomized Smoothing BPTT
        # ------------------------------------------------------------------
        B = cfg.bptt_batch
        HZ = cfg.horizon
        # Sample decorrelated starting states uniformly across filled ring buffer
        s_t = torch.randint(0, buf_len, (B,), device=device)
        s_e = torch.randint(0, N, (B,), device=device)
        q_b = buf_q[s_t, s_e].clone()
        v_b = buf_v[s_t, s_e].clone()
        w_b = torch.zeros_like(v_b)
        lk_b = buf_lk[s_t, s_e].clone()
        hist_b = buf_hist[s_t, s_e].clone()
        a_prev_b = buf_ap[s_t, s_e].clone()
        f_b = buf_f[s_t, s_e].clone()
        pw_b = buf_pw[s_t, s_e].clone()
        fric_b = buf_fr[s_t, s_e].clone()
        bias_b = buf_bs[s_t, s_e].clone()

        cid_b = ds.frame_clip_id[f_b]
        clip_end_b = ds.clip_starts[cid_b] + ds.clip_lengths[cid_b] - 1

        # Freeze actor & critic parameters during closed-loop BPTT rollout (keep state->obs->actor graph!)
        for p_ in ac.parameters():
            p_.requires_grad_(False)

        delta = torch.zeros((HZ, B, ACT_DIM), dtype=torch.float32, device=device, requires_grad=True)
        obs_list, cobs_list, a_pi_list = [], [], []
        rew_list, dsoft_list = [], []
        met_acc = {"r_robot": 0.0, "r_obj": 0.0, "r_grip": 0.0, "e_pelvis_mm": 0.0,
                   "e_blk_cm": 0.0, "e_brg_cm": 0.0, "e_door_deg": 0.0, "e_handle_deg": 0.0}
        cnt_acc = {"blk": 0.0, "brg": 0.0, "door": 0.0}

        for t in range(HZ):
            obs_t, cobs_t = helper.build_obs(
                q_b, v_b, lk_b, hist_b, f_b, noise_scale=cfg.obs_noise_scale
            )
            # Closed-loop policy: differentiable wrt obs_t (hence q_b, v_b), weights frozen!
            a_pi_t = ac.act(obs_t)
            if cfg.imagine_action_noise > 0.0:
                a_exec_t = a_pi_t + cfg.imagine_action_noise * torch.randn_like(a_pi_t)
            else:
                a_exec_t = a_pi_t
            a_t = a_exec_t + delta[t]

            obs_list.append(obs_t.detach())
            cobs_list.append(cobs_t.detach())
            a_pi_list.append(a_pi_t.detach())

            # Dynamic latch update (discrete trigger from current state)
            with torch.no_grad():
                lk_b = helper.update_latch(q_b.detach(), v_b.detach(), lk_b)
            pw_step = pw_b.clone()
            pw_step[:, kp0 + latch_id] = torch.where(lk_b, LATCH_KP, 0.0)
            pw_step[:, kv0 + latch_id] = torch.where(lk_b, LATCH_KV, 0.0)

            u_t = helper.action_to_ctrl(a_t, action_scale=cfg.action_scale, enc_bias=bias_b)
            q_b, v_b, w_b = torch_ffi.step(
                q_b, v_b, w_b, u_t, fric_b, pw_step, iterations=10, substeps=4, normal=2
            )

            f_next = torch.minimum(f_b + 1, clip_end_b)
            rew_t, dsoft_t, _, met_t = helper.compute_reward_and_done(
                q_b, v_b, lk_b, a_t, a_prev_b, f_next,
                term_penalty_w=cfg.term_penalty, soft_term_softness=cfg.soft_term_softness,
            )

            rew_list.append(rew_t)
            dsoft_list.append(dsoft_t)

            a_prev_b = a_t
            p_new_b = helper.proprio_step(q_b, v_b, a_prev_b, bias_b)
            hist_b = torch.cat([hist_b[:, 1:], p_new_b.unsqueeze(1)], dim=1)
            f_b = f_next

            with torch.no_grad():
                met_acc["r_robot"] += float(met_t["r_robot"].mean().item())
                met_acc["r_obj"] += float(met_t["r_obj"].mean().item())
                met_acc["r_grip"] += float(met_t["r_grip"].mean().item())
                met_acc["e_pelvis_mm"] += float(met_t["e_pelvis_mm"].mean().item())
                if met_t["m_blk"].sum() > 0:
                    met_acc["e_blk_cm"] += float((met_t["e_blk_cm"] * met_t["m_blk"]).sum().item())
                    cnt_acc["blk"] += float(met_t["m_blk"].sum().item())
                if met_t["m_brg"].sum() > 0:
                    met_acc["e_brg_cm"] += float((met_t["e_brg_cm"] * met_t["m_brg"]).sum().item())
                    cnt_acc["brg"] += float(met_t["m_brg"].sum().item())
                if met_t["m_door"].sum() > 0:
                    met_acc["e_door_deg"] += float((met_t["e_door_deg"] * met_t["m_door"]).sum().item())
                    met_acc["e_handle_deg"] += float((met_t["e_handle_deg"] * met_t["m_door"]).sum().item())
                    cnt_acc["door"] += float(met_t["m_door"].sum().item())

        # Official NablaMimic soft survival + smooth value_bound terminal bootstrap!
        _, cobs_H = helper.build_obs(q_b, v_b, lk_b, hist_b, f_b, noise_scale=0.0)
        r_mat = torch.stack(rew_list, dim=0)       # (H, B)
        d_mat = torch.stack(dsoft_list, dim=0)     # (H, B)
        alive = torch.cumprod(1.0 - d_mat, dim=0)  # (H, B)
        c_t = torch.cat([torch.ones((1, B), device=device), alive[:-1]], dim=0)
        cT = alive[-1]
        disc = (cfg.gamma ** torch.arange(HZ, device=device, dtype=torch.float32)).unsqueeze(-1)
        v_H = _value_bound(ac.value(cobs_H))
        J = (disc * c_t * r_mat).sum(dim=0) + (cfg.gamma ** HZ) * cT * v_H
        loss = -J.mean()

        # Exact closed-loop PODS gradient d(-J.mean()) / d(delta) through NablaEngine + closed-loop policy!
        grad_a = torch.autograd.grad(loss, delta, retain_graph=False)[0]  # (H, B, 31)

        # Unfreeze actor & critic parameters for regression updates
        for p_ in ac.parameters():
            p_.requires_grad_(True)

        obs_all = torch.stack(obs_list, dim=0)    # (H, B, actor_dim)
        a_pi_all = torch.stack(a_pi_list, dim=0)  # (H, B, 31)

        # Official NablaMimic PODS target computation (median-clipped + RMS normalized + trust-region bounded)
        step_rms = cfg.pods_step_rms * _pods_cosine(it, cfg.pods_step_floor)
        pods_lr_now = cfg.pods_lr * _pods_cosine(it, 0.1)
        for pg in opt_pods.param_groups:
            pg["lr"] = pods_lr_now

        tgt_all, w_rows, pods_stats = pods_compute_targets(
            grad_a=grad_a,
            a_pi=a_pi_all,
            act_scale=scale_vec,
            kappa=cfg.pods_clip,
            step_rms=step_rms,
            action_bound=0.0,
            row_weight=c_t.detach(),
            max_delta_rad=cfg.pods_max_rad,
        )
        x_flat = obs_all.reshape(-1, ACTOR_OBS_DIM)
        y_flat = tgt_all.reshape(-1, ACT_DIM)
        w_flat = w_rows.reshape(-1)
        n_tot = x_flat.shape[0]
        mb_n = min(cfg.pods_batch, n_tot)
        p_loss_val = 0.0
        for _ in range(cfg.pods_steps):
            perm = torch.randint(0, n_tot, (mb_n,), device=device)
            pred = ac.act(x_flat[perm])
            err = (pred - y_flat[perm]) * scale_vec
            wb = w_flat[perm]
            loss_p = (wb * (err ** 2).mean(dim=-1)).sum() / wb.sum().clamp(min=1.0)
            opt_pods.zero_grad(set_to_none=True)
            loss_p.backward()
            gn = torch.nn.utils.clip_grad_norm_(ac.actor.parameters(), 1.0)
            if torch.isfinite(gn):
                opt_pods.step()
            p_loss_val = float(loss_p.item())

        # ------------------------------------------------------------------
        # 3. Official NablaMimic Survival-Weighted TD(lambda) Critic Update
        # ------------------------------------------------------------------
        with torch.no_grad():
            cobs_seq = torch.cat([torch.stack(cobs_list, dim=0), cobs_H.detach().unsqueeze(0)], dim=0)  # (H+1, B, D)
            V_seq = _value_bound(ac.value(cobs_seq.reshape(-1, CRITIC_OBS_DIM))).view(HZ + 1, B)
            rews_det = r_mat.detach()
            dones_det = d_mat.detach()
            targets = lambda_return_targets(rews_det, dones_det, V_seq, cfg.gamma, cfg.lam).clamp(-cfg.v_max, cfg.v_max)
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
                v_pred = ac.value(Xf[idx_c])
                loss_v = (wb * ((v_pred - Yf[idx_c]) ** 2)).sum() / wb.sum().clamp(min=1.0)
                opt_critic.zero_grad(set_to_none=True)
                loss_v.backward()
                gn_v = torch.nn.utils.clip_grad_norm_(ac.critic.parameters(), 1.0)
                if torch.isfinite(gn_v):
                    opt_critic.step()
                v_loss_val = float(loss_v.item())

        # EMA sync ac_ema
        with torch.no_grad():
            ema_tau = 1.0 if it <= 50 else cfg.actor_ema
            for pt, ps in zip(ac_ema.parameters(), ac.parameters()):
                pt.data.mul_(1.0 - ema_tau).add_(ps.data, alpha=ema_tau)
            for bt, bs in zip(ac_ema.buffers(), ac.buffers()):
                bt.copy_(bs)
        surv = cT.detach()

        # ------------------------------------------------------------------
        # 4. Logging, Real-MuJoCo Evaluation & Checkpointing
        # ------------------------------------------------------------------
        if it % cfg.log_interval == 0 or it == 1:
            elapsed = time.time() - t_start
            its = (it - start_it) / max(elapsed, 1e-3)
            ep_l = float(np.mean(ep_lens_hist)) if ep_lens_hist else 0.0
            ep_f = float(np.mean(ep_fail_hist)) if ep_fail_hist else 1.0
            blk_cm = met_acc["e_blk_cm"] / max(cnt_acc["blk"], 1.0)
            brg_cm = met_acc["e_brg_cm"] / max(cnt_acc["brg"], 1.0)
            door_deg = met_acc["e_door_deg"] / max(cnt_acc["door"], 1.0)
            hdl_deg = met_acc["e_handle_deg"] / max(cnt_acc["door"], 1.0)
            print(
                f"it={it:5d}/{cfg.max_iters} ({its:.2f} it/s) | "
                f"J={J.mean().item():6.3f} surv={surv.mean().item():.3f} | "
                f"r_rob={met_acc['r_robot']/cfg.horizon:4.2f} r_obj={met_acc['r_obj']/cfg.horizon:4.2f} r_grp={met_acc['r_grip']/cfg.horizon:4.2f} | "
                f"pelv={met_acc['e_pelvis_mm']/cfg.horizon:4.1f}mm blk={blk_cm:4.1f}cm brg={brg_cm:4.1f}cm door={door_deg:4.1f}deg hdl={hdl_deg:4.1f}deg | "
                f"ep_len={ep_l:5.1f} fail={ep_f:.2f} vloss={v_loss_val:.4f}",
                flush=True,
            )

        if it % cfg.save_interval == 0 or it == cfg.max_iters:
            ck_path = log_dir / f"model_{it}.pt"
            torch.save(
                {
                    "it": it,
                    "cfg": asdict(cfg),
                    "ac": ac.state_dict(),
                    "ac_ema": ac_ema.state_dict(),
                    "opt_pods": opt_pods.state_dict(),
                    "opt_critic": opt_critic.state_dict(),
                    "meta_path": str(meta_path),
                },
                ck_path,
            )
            print(f"[SAVE] {ck_path}", flush=True)

        if it % cfg.eval_interval == 0 or it == cfg.max_iters:
            res_raw = evaluate_real_mujoco(ac, helper, ds, meta, action_scale=cfg.action_scale)
            res_ema = evaluate_real_mujoco(ac_ema, helper, ds, meta, action_scale=cfg.action_scale)
            pct_raw = float(np.mean([r["pct"] for r in res_raw.values()]))
            pct_ema = float(np.mean([r["pct"] for r in res_ema.values()]))
            use_ema = pct_ema >= pct_raw
            res = res_ema if use_ema else res_raw
            mean_pct = max(pct_raw, pct_ema)
            tag = "EMA" if use_ema else "RAW"
            print(
                f"=== REAL MUJOCO EVAL @ it={it} ({tag}: {mean_pct:.1f}% | raw={pct_raw:.1f}% ema={pct_ema:.1f}%) ===",
                flush=True,
            )
            for cname, r in res.items():
                extra = f" hdl={r['handle_deg']:.1f}deg" if r["obj_unit"] == "deg" else ""
                print(
                    f"  {cname:20s}: {r['pct']:5.1f}% ({r['steps']:4d}/{r['total']:4d}) | "
                    f"pelv={r['pelvis_mm']:5.1f}mm | obj={r['obj_err']:5.2f}{r['obj_unit']}{extra}",
                    flush=True,
                )
            if mean_pct > best_eval_pct:
                best_eval_pct = mean_pct
                best_path = log_dir / "best_model.pt"
                torch.save(
                    {
                        "it": it,
                        "best_pct": best_eval_pct,
                        "best_tag": tag,
                        "cfg": asdict(cfg),
                        "ac": ac_ema.state_dict() if use_ema else ac.state_dict(),
                        "ac_raw": ac.state_dict(),
                        "ac_ema": ac_ema.state_dict(),
                        "meta_path": str(meta_path),
                    },
                    best_path,
                )
                print(f"[BEST] {best_path} ({tag} {best_eval_pct:.1f}%)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="/home/duanxin/DataHHD/datasets/acp/g1_arx_contacts")
    p.add_argument("--run-name", default="arx_dynamic_s1_v1")
    p.add_argument("--log-root", default="logs/instinct_rl/g1AcpArxDynamicV1")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--bptt-batch", type=int, default=1024)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--max-iters", type=int, default=8000)
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--dr-scale", type=float, default=1.0)
    p.add_argument("--no-dr", action="store_true")
    p.add_argument("--load-checkpoint", default="")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = TrainConfig(
        dataset=args.dataset,
        run_name=args.run_name,
        log_root=args.log_root,
        num_envs=args.num_envs,
        bptt_batch=args.bptt_batch,
        horizon=args.horizon,
        max_iters=args.max_iters,
        save_interval=args.save_interval,
        eval_interval=args.eval_interval,
        log_interval=args.log_interval,
        with_dr=not args.no_dr,
        dr_scale=args.dr_scale,
        load_checkpoint=args.load_checkpoint,
        seed=args.seed,
    )
    train(cfg)


if __name__ == "__main__":
    main()
