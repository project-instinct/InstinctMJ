"""Dual-Camera Dynamic Interactive ACP (Stage 1 -> Stage 2) with Official NablaMimic Closed-Loop PODS.

Hardware-faithful Dual RealSense D435i setup on Unitree G1 + motorized ARX X5:
  * **Camera 1 (Downward Tracker Camera — Stage 1 & Stage 2 Tracker)**:
      - Mounted on `torso_link` (`[0.05, 0.015, 0.44]`), tilted **48 deg downward** (`fovx=87 deg, fovy=58 deg`),
        resolution **24 x 32** (3 strided frames `[t, t-6, t-15]`).
      - Gives crisp underfoot terrain, step edges, wooden block & bridge-gap depth directly to the Tracker's
        ConvNet (`z_down`, 64-D), replacing privileged `height_scan` already in Stage 1!
  * **Camera 2 (Forward High-Res Planner Camera — Stage 2 Planner)**:
      - Mounted on `torso_link` (`[0.05, 0.015, 0.48]`), tilted **18 deg downward** (`fovx=95 deg, fovy=65 deg`),
        high resolution **60 x 80** (3 strided frames `[t, t-6, t-15]`, ~47-55 px on the 3.4 cm brass door handle!).
      - Gives clear forward view of swinging doors, front & back handles, lifted bridge planks, and movable blocks!
  * **Dual-Camera 348-Token Cross-Attention Planner (Stage 2)**:
      - Encodes Camera 2 (`60x80 -> 15x20 = 300` 3D forward tokens) + Camera 1 (`24x32 -> 6x8 = 48` 3D underfoot
        tokens) = **348 unified 3D dual-camera visual tokens** in pelvis yaw frame!
      - 13-region FiLM queries (9 ACP bodies + 4 ARX inner/outer finger pads) cross-attend over all 348 tokens to
        predict `contact_cond_67` (13 3D contact targets + active + dt + 2 gripper commands) AND live generic
        `obj_state_40` (pose, velocity, size, mass, friction, hinge, front/back handles, locked).
      - At `eta_obs = 1.0`, deployment is **100% vision-only** (Camera 1 + Camera 2 + IMU/encoders + task goal).
"""

from __future__ import annotations

import argparse
import itertools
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
import torch.nn.functional as F
from torch import nn

from instinct_mj.rl.acp.arx_depth_stage2 import (
    DEPTH_HIST_LEN,
    DEPTH_HIST_TAPS,
    DEPTH_MAX,
    DEPTH_MIN,
    OBJ_STATE_DIM,
    TASK_GOAL_DIM,
)
from instinct_mj.rl.acp.arx_dynamic_scene import (
    DOOR_RELOCK_RAD,
    HANDLE_RELOCK_RAD,
    HANDLE_UNLOCK_RAD,
    LATCH_KP,
    LATCH_KV,
    ArxDynamicDataset,
    arx_variant,
    build_or_load_arx_dynamic_nabla,
    load_arx_dynamic_dataset,
    make_eval_mj_model,
    make_nabla_terrain,
)
from instinct_mj.rl.acp.arx_dynamic_stage2 import (
    ACT_DIM,
    CONTACT_COND_DIM,
    GENERIC_OBJ_DIM,
    GOAL_DIM,
    HAND_TRAJ_DIM,
    NUM_REGIONS,
    PROPRIO_FLAT_DIM,
    PROPRIO_HIST,
    PROPRIO_STEP_DIM,
    SCAN_DIM,
    GenericArxEnvHelper,
    RunningNorm,
    _heading,
    _yaw_to_rot,
    make_delayed_ctrl,
)
from instinct_mj.rl.acp.hindsight import episode_success_reference, label_episode
from instinct_mj.rl.acp.kinematics import ACPKinematics
from instinct_mj.rl.acp.nabla_runner import finite_critic_batch, finite_pods_rows
from instinct_mj.rl.acp.optim import CapturedUpdate
from instinct_mj.rl.acp.runner import lambda_return_targets
from instinct_mj.rl.acp.stage2 import eta as eta_schedule
from instinct_mj.rl.nablamimic.ops import pods_compute_targets
from instinct_mj.rl.supermimic.rotations import mm, mv, quat_to_mat, yaw_mat

_NABLA_RUNTIME = "/home/duanxin/Xyk/Project-Instinct/nabla_runtime"
if _NABLA_RUNTIME not in sys.path and Path(_NABLA_RUNTIME).exists():
    sys.path.append(_NABLA_RUNTIME)

# Camera 1: Downward Tracker Depth Camera (48 deg down, 24x32 -> 6x8 = 48 tokens)
DOWN_H, DOWN_W = 24, 32
DOWN_FOVX_DEG, DOWN_FOVY_DEG, DOWN_PITCH_DEG = 87.0, 58.0, 48.0
DOWN_CAM_OFFSET = (0.05, 0.015, 0.44)

# Camera 2: Forward High-Res Planner Depth Camera (18 deg down, 60x80 -> 15x20 = 300 tokens)
FWD_H, FWD_W = 60, 80
FWD_FOVX_DEG, FWD_FOVY_DEG, FWD_PITCH_DEG = 95.0, 65.0, 18.0
FWD_CAM_OFFSET = (0.05, 0.015, 0.48)

DOWN_LATENT_DIM = 64
# Tracker vector obs (without raw depth): proprio(495) + contact_cond(67) + goal(3) + generic_obj(46) = 611
TRACKER_VEC_DIM = PROPRIO_FLAT_DIM + CONTACT_COND_DIM + GOAL_DIM + GENERIC_OBJ_DIM  # 611
# Critic privileged obs: tracker_vec(611) + gt_scan(63) + priv_extra(46) = 720
PRIV_EXTRA_DIM = 3 + 29 + 2 + 6 + 6  # 46
CRITIC_OBS_DIM = TRACKER_VEC_DIM + SCAN_DIM + PRIV_EXTRA_DIM  # 720

# Contact-condition columns below hand level: finger regions 9..12 (position, active, dt) and the gripper command.
FINGER_COND_COLS = [
    PROPRIO_FLAT_DIM + i
    for i in (
        *range(9 * 3, NUM_REGIONS * 3),
        *range(NUM_REGIONS * 3 + 9, NUM_REGIONS * 4),
        *range(NUM_REGIONS * 4 + 9, CONTACT_COND_DIM),
    )
]
OBJ_OBS_SLICE = slice(PROPRIO_FLAT_DIM + CONTACT_COND_DIM + GOAL_DIM, TRACKER_VEC_DIM)

CKPT_FORMAT_VERSION = 2
ODO_HIST = 6
ODO_DT = 0.02
_DEFAULT_RESET_POSE_RANGES = (
    (-0.05, 0.05),
    (-0.05, 0.05),
    (-0.01, 0.01),
    (-0.10, 0.10),
    (-0.10, 0.10),
    (-0.20, 0.20),
)
_DEFAULT_RESET_VEL_RANGES = (
    (-0.50, 0.50),
    (-0.50, 0.50),
    (-0.20, 0.20),
    (-0.52, 0.52),
    (-0.52, 0.52),
    (-0.78, 0.78),
)


def parse_ckpt_stage(ck: dict) -> int | None:
    """Return numeric stage ``1`` / ``2`` / ``3`` from a new or legacy ARX checkpoint."""
    raw = ck.get("stage")
    if isinstance(raw, (int, np.integer)):
        return int(raw)
    if isinstance(raw, str):
        s = raw.lower()
        if s in ("1", "s1", "dual_s1"):
            return 1
        if s in ("2", "s2", "dual_s2"):
            return 2
        if s in ("3", "s3", "dual_s3"):
            return 3
    if "teacher" in ck or ("iteration" in ck and "planner" in ck and "ac_ema" in ck):
        return 3
    return None


def validate_arx_checkpoint(ck: dict, expected_stage: int, *, purpose: str = "init", path: str = "") -> int:
    """Validate stage & mandatory keys for same-stage resume or cross-stage initialization."""
    ckpt_stage = parse_ckpt_stage(ck)
    label = path or "<checkpoint>"
    if ckpt_stage is None:
        raise ValueError(f"Cannot determine stage of checkpoint {label!r} (keys={sorted(ck.keys())}).")
    if purpose == "resume":
        if ckpt_stage != expected_stage:
            raise ValueError(
                f"Same-stage resume for Stage {expected_stage} requires a Stage {expected_stage} checkpoint, "
                f"got Stage {ckpt_stage} ({label})."
            )
        if "ac" not in ck or ("iteration" not in ck and "it" not in ck):
            raise ValueError(f"Same-stage resume checkpoint {label} missing mandatory 'ac'/'iteration' keys.")
        if expected_stage == 2 and ("planner" not in ck or "opt_planner" not in ck):
            raise ValueError(f"Stage 2 resume checkpoint {label} missing mandatory 'planner'/'opt_planner' keys.")
        if expected_stage == 3:
            missing = [k for k in ("planner", "teacher", "critic_fs", "opt_critic_fs") if k not in ck]
            if missing:
                raise ValueError(f"Stage 3 resume checkpoint {label} missing mandatory keys {missing}.")
        return ckpt_stage
    if expected_stage == 1 and ckpt_stage != 1:
        raise ValueError(f"Stage 1 initialization rejects later-stage checkpoint Stage {ckpt_stage} ({label}).")
    if expected_stage == 2 and ckpt_stage != 1:
        raise ValueError(f"Stage 2 initialization requires a Stage 1 checkpoint, got Stage {ckpt_stage} ({label}).")
    if expected_stage == 3:
        if ckpt_stage != 2:
            raise ValueError(f"Stage 3 initialization requires a Stage 2 checkpoint, got Stage {ckpt_stage} ({label}).")
        has_planner = ck.get("has_planner", "planner" in ck)
        if not has_planner or "planner" not in ck:
            raise ValueError(f"Stage 3 initialization requires a Stage 2 checkpoint with a trained planner ({label}).")
    return ckpt_stage


def resolve_nabla_normal(info: dict, requested: int) -> int:
    """Return ``requested`` if compiled into the NablaEngine artifact, else fall back with a warning."""
    variants = info.get("variants") or []
    compiled = sorted({int(v[1]) for v in variants if isinstance(v, (list, tuple)) and len(v) >= 2})
    if not compiled or int(requested) in compiled:
        return int(requested)
    fallback = 2 if 2 in compiled else compiled[-1]
    print(
        f"[WARN] NablaEngine artifact compiles normal modes {compiled}, not requested nabla_normal={requested}; "
        f"using normal={fallback} without rebuilding.",
        flush=True,
    )
    return fallback


def quat_mul_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def euler_to_quat_wxyz(r: torch.Tensor, p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    cr, sr = torch.cos(0.5 * r), torch.sin(0.5 * r)
    cp, sp = torch.cos(0.5 * p), torch.sin(0.5 * p)
    cy, sy = torch.cos(0.5 * y), torch.sin(0.5 * y)
    return torch.stack(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dim=-1,
    )


def init_odom_history(pos: torch.Tensor, quat: torch.Tensor, hist_len: int = ODO_HIST) -> tuple[torch.Tensor, torch.Tensor]:
    """Newest-first pelvis pose history ``((B, ODO_HIST, 3), (B, ODO_HIST, 4))`` matching ``mdp.py``."""
    return pos.unsqueeze(1).expand(-1, hist_len, -1).clone(), quat.unsqueeze(1).expand(-1, hist_len, -1).clone()


def push_odom_history(
    hp: torch.Tensor,
    hq: torch.Tensor,
    pos: torch.Tensor,
    quat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.cat((pos.unsqueeze(1), hp[:, :-1]), dim=1), torch.cat((quat.unsqueeze(1), hq[:, :-1]), dim=1)


def estimate_odom_pose(
    hp: torch.Tensor,
    hq: torch.Tensor,
    delay_s: torch.Tensor,
    drift: torch.Tensor,
    dt: float = ODO_DT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Delayed interpolated pelvis pose + world XYZ drift (matching ``mdp.py:estimated_pose``)."""
    hist_len = hp.shape[1]
    lag = (delay_s / dt).clamp(0.0, hist_len - 1.0)
    lower = lag.floor().long()
    upper = (lower + 1).clamp(max=hist_len - 1)
    frac = (lag - lower).unsqueeze(-1)
    env = torch.arange(len(lag), device=lag.device)
    pos = (1.0 - frac) * hp[env, lower] + frac * hp[env, upper] + drift
    q0, q1 = hq[env, lower], hq[env, upper]
    q1 = torch.where((q0 * q1).sum(-1, keepdim=True) < 0.0, -q1, q1)
    q = (1.0 - frac) * q0 + frac * q1
    w, x, y, z = (q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)).unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return pos, yaw


def build_arx_pair_to_slot(meta: dict, contact_links: list[str], info: dict | None = None) -> list[int]:
    """Map explicit ``meta['pair_info']`` pairs AND NablaEngine virtual terrain pairs to the 13 ARX regions.

    Follows ``nabla_physics.py:276-290`` so virtual terrain contacts (``info['terrain_geoms']``)
    are never silently dropped during hindsight labeling.
    """
    body_to_slot = {bn: i for i, bn in enumerate(contact_links[:9])}
    base: list[int] = []
    for entry in meta.get("pair_info", []):
        g0, g1, b0, b1 = entry[0], entry[1], entry[2], entry[3]
        slot = -1
        for g, b in ((g1, b1), (g0, b0)):
            if "left_finger_1" in g or "left_finger_1" in b:
                slot = 9
                break
            if "left_finger_2" in g or "left_finger_2" in b:
                slot = 10
                break
            if "right_finger_1" in g or "right_finger_1" in b:
                slot = 11
                break
            if "right_finger_2" in g or "right_finger_2" in b:
                slot = 12
                break
            if b in body_to_slot:
                slot = body_to_slot[b]
                break
        base.append(slot)
    if info is None:
        return base
    tgeoms = info.get("terrain_geoms") or []
    terrain = [base[int(tg[1])] if 0 <= int(tg[1]) < len(base) else -1 for tg in tgeoms]
    return base + terrain


def label_arx_hindsight_episode(
    contact_force: torch.Tensor,
    region_pos_w: torch.Tensor,
    base_pos_w: torch.Tensor,
    base_yaw: torch.Tensor,
    *,
    force_threshold: float = 1.0,
    min_segment: int = 10,
    horizon: int = 75,
    footprint: tuple[tuple[float, float], tuple[float, float]] = ((-0.8, 0.8), (-0.5, 0.5)),
):
    """Label a completed episode across all 13 ARX regions using ``hindsight.label_episode``."""
    T, nb = contact_force.shape
    tgt_pos, tgt_flag, known = label_episode(
        contact_force,
        region_pos_w,
        base_pos_w,
        base_yaw,
        force_threshold=force_threshold,
        min_segment=min_segment,
        horizon=horizon,
        footprint=footprint,
        return_known=True,
    )
    contact = contact_force.abs() > force_threshold
    active = contact.float()
    prev = torch.cat([torch.zeros_like(contact[:1]), contact[:-1]])
    run_id = torch.cumsum((contact & ~prev).long(), dim=0) * contact
    counts = torch.zeros(T + 1, nb, dtype=torch.long, device=contact.device).scatter_add_(0, run_id, torch.ones_like(run_id))
    keep = contact & (counts.gather(0, run_id) >= min_segment)
    onset = keep & ~torch.cat([torch.zeros_like(keep[:1]), keep[:-1]])
    idx_t = torch.arange(T, device=contact.device)[:, None].expand(T, nb)
    rc = torch.where(onset, idx_t, torch.full_like(idx_t, T)).flip(0).cummin(0).values.flip(0)
    nxt = torch.cat([rc[1:], torch.full_like(rc[:1], T)])
    dt_norm = ((nxt - idx_t).float() / float(max(1, horizon))).clamp(0.0, 1.0)
    dt_norm = torch.where(tgt_flag, dt_norm, torch.ones_like(dt_norm))
    return tgt_pos, tgt_flag, known, active, dt_norm


def _reconstruct_cam_stack_and_pts(
    depth_u8: torch.Tensor,
    torso_rel: torch.Tensor,
    R_torso: torch.Tensor,
    odom_yaw: torch.Tensor,
    off_torso: torch.Tensor,
    dirs: torch.Tensor,
    H: int,
    W: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct ``(T, 3, H, W)`` strided ``[t, t-6, t-15]`` depth stack & 3D ray points on GPU."""
    T = depth_u8.shape[0]
    d = depth_u8.to(device=device, dtype=torch.float32) * (DEPTH_MAX / 255.0)
    idx = torch.arange(T, device=device)
    d_stack = torch.stack((d[idx], d[(idx - 6).clamp_min(0)], d[(idx - 15).clamp_min(0)]), dim=1)
    RyT = _yaw_to_rot(odom_yaw.to(device=device, dtype=torch.float32)).transpose(-1, -2)
    Rt = R_torso.to(device=device, dtype=torch.float32)
    tr = torso_rel.to(device=device, dtype=torch.float32)
    R_t2py = mm(RyT, Rt)
    cam_pos_py = mv(RyT, tr) + mv(R_t2py, off_torso.unsqueeze(0).expand(T, -1))
    dirs_py = torch.einsum("bij,nj->bni", R_t2py, dirs)
    pts_py = cam_pos_py.unsqueeze(1) + d.reshape(T, -1, 1) * dirs_py
    pts_map = pts_py.transpose(1, 2).reshape(T, 3, H, W)
    return d_stack * (1.0 / DEPTH_MAX), pts_map


class ArxHindsightRecorder:
    """Compact single-frame episode recorder emitting hindsight-labeled 13-region samples only for successful episodes.

    Stores quantized single-frame ``uint8`` depth (reconstructing ``[t, t-6, t-15]`` stacks and 3D ray points
    only when committing a successful episode), reducing host RAM from >32 GiB to ~3.4 GiB at 1024 envs x 500 steps.
    Uses ``known.all(-1)`` (matching ``stage2.py:258-267``) so right-censored samples are never treated as negatives.
    """

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        max_steps: int = 500,
        force_threshold: float = 1.0,
        min_segment: int = 10,
        horizon: int = 75,
        success_phase: float = 0.9,
        footprint: tuple[tuple[float, float], tuple[float, float]] = ((-0.8, 0.8), (-0.5, 0.5)),
    ):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.max_steps = int(max_steps)
        self.force_threshold = float(force_threshold)
        self.min_segment = int(min_segment)
        self.horizon = int(horizon)
        self.success_phase = float(success_phase)
        self.footprint = footprint
        self.proprio = torch.zeros((self.num_envs, self.max_steps, PROPRIO_FLAT_DIM), dtype=torch.float16)
        self.task_goal = torch.zeros((self.num_envs, self.max_steps, TASK_GOAL_DIM), dtype=torch.float32)
        self.fwd_d = torch.zeros((self.num_envs, self.max_steps, FWD_H, FWD_W), dtype=torch.uint8)
        self.down_d = torch.zeros((self.num_envs, self.max_steps, DOWN_H, DOWN_W), dtype=torch.uint8)
        self.torso_rel = torch.zeros((self.num_envs, self.max_steps, 3), dtype=torch.float16)
        self.torso_R = torch.zeros((self.num_envs, self.max_steps, 3, 3), dtype=torch.float16)
        self.odom_yaw = torch.zeros((self.num_envs, self.max_steps), dtype=torch.float32)
        self.obj_state = torch.zeros((self.num_envs, self.max_steps, OBJ_STATE_DIM), dtype=torch.float32)
        self.contact_force = torch.zeros((self.num_envs, self.max_steps, NUM_REGIONS), dtype=torch.float32)
        self.region_pos_w = torch.zeros((self.num_envs, self.max_steps, NUM_REGIONS, 3), dtype=torch.float32)
        self.base_pos_w = torch.zeros((self.num_envs, self.max_steps, 3), dtype=torch.float32)
        self.base_yaw = torch.zeros((self.num_envs, self.max_steps), dtype=torch.float32)
        self.grip_cmd = torch.zeros((self.num_envs, self.max_steps, 2), dtype=torch.float32)
        self.length = np.zeros(self.num_envs, dtype=np.int64)
        self.start_phase = np.zeros(self.num_envs, dtype=np.float32)
        self.max_phase = np.zeros(self.num_envs, dtype=np.float32)
        self.started = np.zeros(self.num_envs, dtype=bool)
        self.kept_episodes = 0
        self.dropped_episodes = 0
        self.total_samples = 0

    def discard(self, env_ids: torch.Tensor | np.ndarray) -> None:
        ids_np = env_ids.detach().cpu().numpy().reshape(-1) if torch.is_tensor(env_ids) else np.asarray(env_ids).reshape(-1)
        if len(ids_np) == 0:
            return
        self.length[ids_np] = 0
        self.start_phase[ids_np] = 0.0
        self.max_phase[ids_np] = 0.0
        self.started[ids_np] = False

    @torch.no_grad()
    def step(
        self,
        *,
        proprio: torch.Tensor,
        task_goal: torch.Tensor,
        fwd_depth: torch.Tensor,
        down_depth: torch.Tensor,
        torso_rel: torch.Tensor,
        torso_R: torch.Tensor,
        odom_yaw: torch.Tensor,
        obj_state: torch.Tensor,
        contact_force: torch.Tensor,
        region_pos_w: torch.Tensor,
        base_pos_w: torch.Tensor,
        base_yaw: torch.Tensor,
        grip_cmd: torch.Tensor,
        phase: torch.Tensor,
    ) -> None:
        ph_np = phase.detach().float().cpu().numpy()
        first = ~self.started
        self.start_phase[first] = ph_np[first]
        self.started[:] = True
        np.maximum(self.max_phase, ph_np, out=self.max_phase)

        keep_ids = np.flatnonzero(self.length < self.max_steps)
        if len(keep_ids) == 0:
            return
        idx_t = torch.from_numpy(keep_ids)
        pos_t = torch.from_numpy(self.length[keep_ids])
        self.proprio[idx_t, pos_t] = proprio[idx_t].half().cpu()
        self.task_goal[idx_t, pos_t] = task_goal[idx_t].float().cpu()
        self.fwd_d[idx_t, pos_t] = (fwd_depth[idx_t].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu()
        self.down_d[idx_t, pos_t] = (down_depth[idx_t].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu()
        self.torso_rel[idx_t, pos_t] = torso_rel[idx_t].half().cpu()
        self.torso_R[idx_t, pos_t] = torso_R[idx_t].half().cpu()
        self.odom_yaw[idx_t, pos_t] = odom_yaw[idx_t].float().cpu()
        self.obj_state[idx_t, pos_t] = obj_state[idx_t].float().cpu()
        self.contact_force[idx_t, pos_t] = contact_force[idx_t].float().cpu()
        self.region_pos_w[idx_t, pos_t] = region_pos_w[idx_t].float().cpu()
        self.base_pos_w[idx_t, pos_t] = base_pos_w[idx_t].float().cpu()
        self.base_yaw[idx_t, pos_t] = base_yaw[idx_t].float().cpu()
        self.grip_cmd[idx_t, pos_t] = grip_cmd[idx_t].float().cpu()
        self.length[keep_ids] += 1

    @torch.no_grad()
    def finish(
        self,
        done_ids: torch.Tensor,
        failed: torch.Tensor,
        plan_buf: DualCamPlannerBuffer,
        cam: DualDepthCameraGPU | None = None,
    ) -> int:
        ids_np = done_ids.detach().cpu().numpy().reshape(-1)
        fail_np = failed.detach().cpu().numpy().reshape(-1).astype(bool)
        added = 0
        dev = plan_buf.device
        for e, is_fail in zip(ids_np, fail_np, strict=True):
            T = int(self.length[e])
            sp = float(self.start_phase[e])
            ep = float(self.max_phase[e])
            self.length[e] = 0
            self.start_phase[e] = 0.0
            self.max_phase[e] = 0.0
            self.started[e] = False
            ok = T >= 2 and episode_success_reference(sp, ep, failed=bool(is_fail), any_start=True)
            if ok and ep < self.success_phase - 1e-4:
                ok = False
            if not ok:
                self.dropped_episodes += 1
                continue
            tgt_pos, tgt_flag, known, active, dt_norm = label_arx_hindsight_episode(
                self.contact_force[e, :T],
                self.region_pos_w[e, :T],
                self.base_pos_w[e, :T],
                self.base_yaw[e, :T],
                force_threshold=self.force_threshold,
                min_segment=self.min_segment,
                horizon=self.horizon,
                footprint=self.footprint,
            )
            # Match stage2.py:258-267: keep only frames where ALL regions are uncensored.
            valid_step = known.all(dim=-1)
            if not valid_step.any():
                continue
            s_idx = valid_step.nonzero(as_tuple=False).squeeze(-1)
            if cam is not None:
                fwd_stack, fwd_pts = _reconstruct_cam_stack_and_pts(
                    self.fwd_d[e, :T], self.torso_rel[e, :T], self.torso_R[e, :T], self.odom_yaw[e, :T],
                    cam.fwd_off_torso, cam.fwd_dirs, FWD_H, FWD_W, dev,
                )
                down_stack, down_pts = _reconstruct_cam_stack_and_pts(
                    self.down_d[e, :T], self.torso_rel[e, :T], self.torso_R[e, :T], self.odom_yaw[e, :T],
                    cam.down_off_torso, cam.down_dirs, DOWN_H, DOWN_W, dev,
                )
                fwd_stack, fwd_pts = fwd_stack[s_idx.to(dev)], fwd_pts[s_idx.to(dev)]
                down_stack, down_pts = down_stack[s_idx.to(dev)], down_pts[s_idx.to(dev)]
            else:
                n_s = len(s_idx)
                fwd_stack = torch.zeros((n_s, 3, FWD_H, FWD_W), device=dev)
                fwd_pts = torch.zeros((n_s, 3, FWD_H, FWD_W), device=dev)
                down_stack = torch.zeros((n_s, 3, DOWN_H, DOWN_W), device=dev)
                down_pts = torch.zeros((n_s, 3, DOWN_H, DOWN_W), device=dev)
            pack = {
                "tgt_pos_b": tgt_pos[s_idx].to(dev),
                "tgt_valid": tgt_flag[s_idx].to(dev),
                "tgt_active": active[s_idx].to(dev),
                "tgt_dt": dt_norm[s_idx].to(dev),
                "tgt_grip": self.grip_cmd[e, s_idx].to(dev),
            }
            plan_buf.add(
                self.proprio[e, s_idx].to(dev),
                self.task_goal[e, s_idx].to(dev),
                fwd_stack,
                fwd_pts,
                down_stack,
                down_pts,
                pack,
                self.obj_state[e, s_idx].to(dev),
            )
            n_add = len(s_idx)
            self.kept_episodes += 1
            self.total_samples += n_add
            added += n_add
        return added



def _make_pinhole_dirs(H: int, W: int, fovx_deg: float, fovy_deg: float, pitch_deg: float, device: torch.device) -> torch.Tensor:
    ty = math.tan(math.radians(fovx_deg) / 2.0)
    tz = math.tan(math.radians(fovy_deg) / 2.0)
    ys = np.linspace(ty, -ty, W, dtype=np.float32)
    zs = np.linspace(tz, -tz, H, dtype=np.float32)
    yy, zz = np.meshgrid(ys, zs)
    d = np.stack([np.ones_like(yy), yy, zz], axis=-1).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    c, s = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    return torch.tensor(d @ R.T, dtype=torch.float32, device=device).contiguous()



class DualDepthCameraGPU:
    """Fused CUDA SceneRays dual-camera renderer (~0.6 ms for 24x32 down + ~2.2 ms for 60x80 fwd at B=1024)."""

    def __init__(self, meta: dict, ds: ArxDynamicDataset, device: torch.device | str = "cuda"):
        if Path("/usr/local/cuda-12.6/bin").exists() and "/usr/local/cuda-12.6/bin" not in os.environ.get("PATH", ""):
            os.environ["PATH"] = "/usr/local/cuda-12.6/bin:" + os.environ.get("PATH", "")
        from nablaengine.sensors.torch_rays import BodyScene, SceneRays

        from instinct_mj.assets.acp_g1 import write_acp_g1_mjcf

        self.device = torch.device(device)
        self.sr = SceneRays(device=str(self.device), terrain=make_nabla_terrain(), cell=1.0)

        robot_xml = write_acp_g1_mjcf(simplified_collision=True, articulated_wrists=True)
        self.torso_kin = ACPKinematics(
            device=str(self.device),
            joint_names=meta["robot_joint_names"],
            tracked=["torso_link"],
            mjcf_path=robot_xml,
        )
        self.robot_q_idx = torch.tensor(meta["robot_q_idx"], dtype=torch.long, device=self.device)
        self.block_qadr = int(meta["block_qadr"])
        self.bridge_qadr = int(meta["bridge_qadr"])

        self.down_off_torso = torch.tensor(DOWN_CAM_OFFSET, dtype=torch.float32, device=self.device)
        self.fwd_off_torso = torch.tensor(FWD_CAM_OFFSET, dtype=torch.float32, device=self.device)
        self.down_dirs = _make_pinhole_dirs(DOWN_H, DOWN_W, DOWN_FOVX_DEG, DOWN_FOVY_DEG, DOWN_PITCH_DEG, self.device)
        self.down_ray_off = torch.zeros((DOWN_H * DOWN_W, 3), dtype=torch.float32, device=self.device)
        self.fwd_dirs = _make_pinhole_dirs(FWD_H, FWD_W, FWD_FOVX_DEG, FWD_FOVY_DEG, FWD_PITCH_DEG, self.device)
        self.fwd_ray_off = torch.zeros((FWD_H * FWD_W, 3), dtype=torch.float32, device=self.device)

        # Use the compiled MJCF dimensions and local frames, including the
        # three true handle capsules. Passive leaves have no lever child.
        m = mujoco.MjModel.from_xml_path(meta["xml"])
        self.bridge = m.body("bridge").id
        self.block = None
        self.doors, self.levers = [], {}
        for b in range(1, m.nbody):
            name = m.body(b).name
            if name == "block":
                self.block = b
            elif name == "push_door" or name.startswith("door"):
                self.doors.append(b)
            elif name.startswith("handle"):
                self.levers[self.doors.index(int(m.body_parentid[b]))] = b
        ids = {self.bridge, *self.doors, *self.levers.values()}
        if self.block is not None:
            ids.add(self.block)
        # pybind enum membership is asymmetric for NumPy integer scalars.
        # Give BodyScene typed mjtGeom values for the capsule dispatch.
        from types import SimpleNamespace

        view = SimpleNamespace(
            nbody=m.nbody,
            geom_bodyid=m.geom_bodyid,
            geom_size=m.geom_size,
            geom_quat=m.geom_quat,
            geom_pos=m.geom_pos,
            geom_type=list(map(mujoco.mjtGeom, m.geom_type)),
        )
        self.dyn = BodyScene(
            view, device=str(self.device), geom_ids=[i for i, b in enumerate(m.geom_bodyid) if b in ids]
        )
        self.hinges = torch.tensor(m.body_pos[self.doors, 0], dtype=torch.float32, device=self.device)

        def addresses(bodies):
            return torch.tensor([int(m.jnt_qposadr[m.body_jntadr[b]]) for b in bodies], device=self.device)

        self.angles = addresses(self.doors)
        self.handles = addresses(self.levers.values())

    def slots(self, q):
        pos = q.new_zeros(len(q), self.dyn.nbody, 3)
        quat = q.new_zeros(len(q), self.dyn.nbody, 4)
        a = self.bridge_qadr
        pos[:, self.bridge] = q[:, a : a + 3]
        quat[:, self.bridge] = q[:, a + 3 : a + 7]
        if self.block is not None:
            b = self.block_qadr
            pos[:, self.block] = q[:, b : b + 3]
            quat[:, self.block] = q[:, b + 3 : b + 7]
        d = q[:, self.angles]
        real = q[:, self.handles]
        h = torch.zeros_like(d)
        for k, j in enumerate(self.levers):
            h[:, j] = real[:, k]
        cd, sd, ch, sh = (
            torch.cos(d / 2),
            -torch.sin(d / 2),
            torch.cos(h / 2),
            -torch.sin(h / 2),
        )
        z = torch.zeros_like(d)
        qd = torch.stack((cd, z, z, sd), -1)
        qh = torch.stack((cd * ch, cd * sh, sd * sh, sd * ch), -1)
        for j, door in enumerate(self.doors):
            pos[:, door, 0] = self.hinges[j]
            quat[:, door] = qd[:, j]
        for j, handle in self.levers.items():
            pos[:, handle, 0] = self.hinges[j] - 0.9 * torch.sin(d[:, j])
            pos[:, handle, 1] = -0.9 * torch.cos(d[:, j])
            pos[:, handle, 2] = 0.98
            quat[:, handle] = qh[:, j]
        return self.dyn.slots(pos, quat)

    @torch.no_grad()
    def _torso_and_objs(self, q):
        p, R, j = q[:, :3], quat_to_mat(q[:, 3:7]), q[:, self.robot_q_idx]
        z = torch.zeros_like(p)
        bp, br, _, _ = self.torso_kin.forward_all(p, R, z, z, j, torch.zeros_like(j))
        return p, R, bp[:, 0], br[:, 0], self.slots(q)

    @torch.no_grad()
    def _cast_one(self, p_pelv, R_pelv, p_torso, R_torso, objs, off_torso, dirs, ray_off, H, W, noise_scale: float):
        B = p_pelv.shape[0]
        cam_pos = (p_torso + mv(R_torso, off_torso.unsqueeze(0).expand(B, -1))).contiguous()
        cam_rot9 = R_torso.reshape(B, 9).contiguous()
        dist, _ = self.sr.cast(cam_pos, cam_rot9, ray_off, dirs, DEPTH_MAX, objects=objs)
        dist = torch.where(dist < 0, DEPTH_MAX, dist).clamp(DEPTH_MIN, DEPTH_MAX)
        if noise_scale > 0.0:
            sigma = (0.004 + 0.006 * (dist / DEPTH_MAX) ** 2) * noise_scale
            dist = (dist + torch.randn_like(dist) * sigma).clamp(DEPTH_MIN, DEPTH_MAX)
            drop = torch.rand_like(dist) < (0.015 * noise_scale)
            dist = torch.where(drop, torch.full_like(dist, DEPTH_MAX), dist)

        RyT = yaw_mat(R_pelv).transpose(-1, -2)
        R_t2py = mm(RyT, R_torso)
        cam_pos_py = mv(RyT, cam_pos - p_pelv)
        dirs_py = torch.einsum("bij,nj->bni", R_t2py, dirs)
        pts_py = cam_pos_py.unsqueeze(1) + dist.unsqueeze(-1) * dirs_py
        depth_norm = (dist / DEPTH_MAX).view(B, H, W)
        pts_map = pts_py.transpose(1, 2).reshape(B, 3, H, W)
        return depth_norm, pts_map

    @torch.no_grad()
    def render_down(self, qpos: torch.Tensor, noise_scale: float = 0.0):
        """Render Camera 1 (downward 48 deg, 24x32) ONLY — super fast (~0.6 ms) for Stage 1!"""
        p_pelv, R_pelv, p_torso, R_torso, objs = self._torso_and_objs(qpos)
        return self._cast_one(
            p_pelv, R_pelv, p_torso, R_torso, objs,
            self.down_off_torso, self.down_dirs, self.down_ray_off, DOWN_H, DOWN_W, noise_scale,
        )

    @torch.no_grad()
    def render_both(self, qpos: torch.Tensor, noise_scale: float = 0.0):
        """Render Camera 1 (down 48 deg, 24x32) + Camera 2 (fwd 18 deg, 60x80) sharing torso FK & dynamic objects!"""
        p_pelv, R_pelv, p_torso, R_torso, objs = self._torso_and_objs(qpos)
        d_dn, p_dn = self._cast_one(
            p_pelv, R_pelv, p_torso, R_torso, objs,
            self.down_off_torso, self.down_dirs, self.down_ray_off, DOWN_H, DOWN_W, noise_scale,
        )
        d_fw, p_fw = self._cast_one(
            p_pelv, R_pelv, p_torso, R_torso, objs,
            self.fwd_off_torso, self.fwd_dirs, self.fwd_ray_off, FWD_H, FWD_W, noise_scale,
        )
        return d_dn, p_dn, d_fw, p_fw



class DownDepthEncoder(nn.Module):
    """Lightweight ConvNet encoding Camera 1's 3 strided downward 48 deg depth frames (24x32) -> 64-D latent."""

    def __init__(self, out_dim: int = DOWN_LATENT_DIM):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),   # 12x16
            nn.GroupNorm(4, 16),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 6x8
            nn.GroupNorm(8, 32),
            nn.ELU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),  # 3x4
            nn.GroupNorm(8, 48),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(48 * 3 * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.ELU(),
        )
        # Auxiliary ground heightmap reconstruction head (accelerates Camera 1 representation learning in Stage 1!)
        self.scan_aux = nn.Linear(out_dim, SCAN_DIM)

    def forward(self, down_stack: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.conv(down_stack)
        return z, torch.tanh(self.scan_aux(z))


class DualCamTrackerAC(nn.Module):
    """Stage 1 & Stage 2 Tracker consuming Camera 1 (downward 48 deg 24x32 depth) + vector obs."""

    def __init__(self, vec_dim: int = TRACKER_VEC_DIM, critic_dim: int = CRITIC_OBS_DIM, act_dim: int = ACT_DIM,
                 contact_traj: bool = False):
        super().__init__()
        # Contact-trajectory tracker: the hand command is appended, and the object observation/goal and the
        # finger-level contact/gripper commands are faded out by ``obj_gate`` (1 -> 0 during fine-tuning), so the final actor follows
        # contacts only. The critic keeps them.
        self.contact_traj = contact_traj
        if contact_traj:
            vec_dim, critic_dim = vec_dim + HAND_TRAJ_DIM, critic_dim + HAND_TRAJ_DIM
            self.register_buffer("obj_gate", torch.ones(()))
            drop = torch.zeros(vec_dim)
            drop[OBJ_OBS_SLICE] = drop[FINGER_COND_COLS] = 1.0
            self.register_buffer("drop_mask", drop)
        self.vec_dim, self.critic_dim = vec_dim, critic_dim
        self.down_enc = DownDepthEncoder(DOWN_LATENT_DIM)
        self.vec_norm = RunningNorm(vec_dim)
        self.critic_norm = RunningNorm(critic_dim)
        self.actor = nn.Sequential(
            nn.Linear(vec_dim + DOWN_LATENT_DIM, 512),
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
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor[-1].bias)
        nn.init.orthogonal_(self.critic[-1].weight, gain=0.1)
        nn.init.zeros_(self.critic[-1].bias)

    use_bf16 = False

    def encode_down(self, down_stack: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            z, scan = self.down_enc(down_stack)
        return z.float(), scan.float()

    def act_with_latent(self, vec_obs: torch.Tensor, z_down: torch.Tensor) -> torch.Tensor:
        x = self.vec_norm(vec_obs)
        if self.contact_traj:
            x = x * (1.0 - self.drop_mask * (1.0 - self.obj_gate))
        x = torch.cat([x, z_down], dim=-1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            return self.actor(x).float()

    def act(self, vec_obs: torch.Tensor, down_stack: torch.Tensor) -> torch.Tensor:
        z_down, _ = self.encode_down(down_stack)
        return self.act_with_latent(vec_obs, z_down)

    def value(self, cobs: torch.Tensor) -> torch.Tensor:
        x = self.critic_norm(cobs)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            return self.critic(x).squeeze(-1).float()


@torch.no_grad()
def load_object_tracker(ac: DualCamTrackerAC, sd: dict[str, torch.Tensor], traj_ref: torch.Tensor) -> None:
    """Start a contact-trajectory tracker from an object-conditioned one.

    New inputs get zero weights, so the first policy equals the source. ``traj_ref`` sets their normalization.
    """
    if not ac.contact_traj:
        raise ValueError("load_object_tracker needs a contact_traj tracker")
    mean, var = traj_ref.mean(0), traj_ref.var(0, unbiased=False).clamp_min(1e-2)
    new = ac.state_dict()
    for norm, layer, old_dim in (
        ("vec_norm", "actor.0.weight", TRACKER_VEC_DIM),
        ("critic_norm", "critic.0.weight", CRITIC_OBS_DIM),
    ):
        w = torch.zeros_like(new[layer])
        w[:, :old_dim] = sd[layer][:, :old_dim]
        w[:, old_dim + HAND_TRAJ_DIM :] = sd[layer][:, old_dim:]
        new[layer] = w
        new[f"{norm}.mean"] = torch.cat([sd[f"{norm}.mean"], mean])
        new[f"{norm}.var"] = torch.cat([sd[f"{norm}.var"], var])
    for k, v in sd.items():
        if k not in ("actor.0.weight", "critic.0.weight") and not k.endswith(("norm.mean", "norm.var")):
            new[k] = v
    new["obj_gate"] = torch.ones_like(new["obj_gate"])
    ac.load_state_dict(new)


def configure_arx_networks(ac, ac_ema, planner, cfg):
    """Compile in place so state_dict, EMA and optimizer parameter identities stay unchanged."""
    ac.use_bf16 = ac_ema.use_bf16 = planner.use_bf16 = cfg.use_bf16
    if cfg.use_compile:
        # The outer rollout owns graph capture. Keep Inductor's graph trees off.
        for module in (ac.down_enc, ac.actor, ac.critic, ac_ema.down_enc, ac_ema.actor, planner):
            module.compile(dynamic=False, options={"triton.cudagraphs": False})


class DualCamAttentionContactPlanner(nn.Module):
    """Stage 2 Dual-Camera 348-Token Cross-Attention Planner (Camera 2 Fwd 18° 60x80 + Camera 1 Down 48° 24x32).

    Attends over 300 forward 3D visual tokens (door, front/back handles, bridge plank, block) PLUS
    48 downward 3D underfoot tokens (steps, ledges, gap sills, footholds) to predict:
      * 13-region 3D contact targets + active/valid flags + dt + 2 gripper commands (67-D)
      * live generic 40-D object state (`pred_obj_state`) for 100% vision-only Stage 2 deployment!
    """

    def __init__(self, d: int = 128, num_heads: int = 8):
        super().__init__()
        self.proprio_norm = RunningNorm(PROPRIO_FLAT_DIM)
        self.goal_norm = RunningNorm(TASK_GOAL_DIM)

        # Forward 18 deg 60x80 encoder -> 15x20 = 300 3D visual tokens
        self.fwd_enc = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, stride=2, padding=1),   # 30x40
            nn.GroupNorm(8, 32),
            nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 15x20
            nn.GroupNorm(8, 64),
            nn.ELU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 96),
            nn.ELU(),
            nn.Conv2d(96, d, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, d),
            nn.ELU(),
        )
        # Downward 48 deg 24x32 encoder -> 6x8 = 48 3D underfoot tokens
        self.down_enc = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, stride=2, padding=1),   # 12x16
            nn.GroupNorm(8, 32),
            nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 6x8
            nn.GroupNorm(8, 64),
            nn.ELU(),
            nn.Conv2d(64, d, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, d),
            nn.ELU(),
        )
        # Camera ID embedding (+3D coords) fused into tokens
        self.cam_emb = nn.Parameter(torch.randn(2, 16) * 0.1)
        self.tok_proj = nn.Linear(d + 3 + 16, d)
        self.ctx_mlp = nn.Sequential(nn.Linear(d, 128), nn.ELU(), nn.Linear(128, 128))

        self.shared_mlp = nn.Sequential(
            nn.Linear(PROPRIO_FLAT_DIM + TASK_GOAL_DIM + 128, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, d),
        )
        self.region_embed = nn.Parameter(torch.randn(NUM_REGIONS, d) * 0.1)
        self.film = nn.Sequential(nn.Linear(d, d), nn.ELU(), nn.Linear(d, 2 * d))
        self.attn = nn.MultiheadAttention(embed_dim=d, num_heads=num_heads, dropout=0.0, batch_first=True)

        self.region_head = nn.Sequential(
            nn.Linear(d + 128, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 6),
        )
        self.grip_head = nn.Sequential(
            nn.Linear(d + 4 * d, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 2),
        )
        self.obj_state_head = nn.Sequential(
            nn.Linear(d + 128 + 4 * d, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, OBJ_STATE_DIM),
        )

    use_bf16 = True

    def forward(self, proprio, task_goal, fwd_stack, fwd_pts, down_stack, down_pts):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16 and proprio.is_cuda):
            out = self._predict(proprio, task_goal, fwd_stack, fwd_pts, down_stack, down_pts)
        return {k: v.float() for k, v in out.items()}

    def _predict(
        self,
        proprio: torch.Tensor,
        task_goal: torch.Tensor,
        fwd_stack: torch.Tensor,   # (B, 3, 60, 80)
        fwd_pts: torch.Tensor,     # (B, 3, 60, 80)
        down_stack: torch.Tensor,  # (B, 3, 24, 32)
        down_pts: torch.Tensor,    # (B, 3, 24, 32)
    ) -> dict[str, torch.Tensor]:
        B = proprio.shape[0]
        p_n = self.proprio_norm(proprio)
        g_n = self.goal_norm(task_goal)

        f_feat = self.fwd_enc(torch.cat([fwd_stack, fwd_pts.clamp(-3.0, 3.0)], dim=1)).flatten(2).transpose(1, 2)  # (B, 300, d)
        f_pts = F.avg_pool2d(fwd_pts, kernel_size=4, stride=4).flatten(2).transpose(1, 2)                           # (B, 300, 3)
        f_cid = self.cam_emb[0].view(1, 1, 16).expand(B, 300, -1)

        d_feat = self.down_enc(torch.cat([down_stack, down_pts.clamp(-3.0, 3.0)], dim=1)).flatten(2).transpose(1, 2)  # (B, 48, d)
        d_pts = F.avg_pool2d(down_pts, kernel_size=4, stride=4).flatten(2).transpose(1, 2)                            # (B, 48, 3)
        d_cid = self.cam_emb[1].view(1, 1, 16).expand(B, 48, -1)

        raw_feat = torch.cat([f_feat, d_feat], dim=1)          # (B, 348, d)
        pts_348 = torch.cat([f_pts, d_pts], dim=1)             # (B, 348, 3)
        cam_ids = torch.cat([f_cid, d_cid], dim=1)             # (B, 348, 16)
        scene_feat = self.tok_proj(torch.cat([raw_feat, pts_348.clamp(-3.0, 3.0), cam_ids], dim=-1))

        pooled = self.ctx_mlp(scene_feat).max(dim=1).values
        s = self.shared_mlp(torch.cat([p_n, g_n, pooled], dim=-1))

        gamma, beta = self.film(self.region_embed).chunk(2, dim=-1)
        query = gamma.unsqueeze(0) * s.unsqueeze(1) + beta.unsqueeze(0)
        att, alpha = self.attn(query, scene_feat, scene_feat, need_weights=True, average_attn_weights=True)

        # Official ACP top-k local attention decoding (rl/acp/planner.py): avoids far-away background tail leakage!
        top_a, top_i = alpha.topk(4, dim=-1)  # (B, 13, 4)
        w_top = torch.softmax(torch.log(top_a.clamp(min=1e-12)), dim=-1)
        pts_top = torch.gather(
            pts_348.unsqueeze(1).expand(-1, NUM_REGIONS, -1, -1),
            2,
            top_i.unsqueeze(-1).expand(-1, -1, -1, 3),
        )
        base_pos = (w_top.unsqueeze(-1) * pts_top).sum(dim=2)
        head_out = self.region_head(torch.cat([att, pooled.unsqueeze(1).expand(-1, NUM_REGIONS, -1)], dim=-1))
        pos_b = base_pos + 0.15 * torch.tanh(head_out[..., :3])
        active_logit = head_out[..., 3]
        valid_logit = head_out[..., 4]
        dt = torch.sigmoid(head_out[..., 5])

        hand_att = att[:, 9:13, :].reshape(B, 4 * att.shape[-1])
        grip_cmd = 0.088 * torch.sigmoid(self.grip_head(torch.cat([s, hand_att], dim=-1)))
        pred_obj_state = self.obj_state_head(torch.cat([s, pooled, hand_att], dim=-1))

        return {
            "pos_b": pos_b,
            "active_logit": active_logit,
            "valid_logit": valid_logit,
            "dt": dt,
            "grip_cmd": grip_cmd,
            "pred_obj_state": pred_obj_state,
            "alpha": alpha,
            "pts_348": pts_348,
        }

    def pack_outputs(self, out: dict[str, torch.Tensor], obj_goal: torch.Tensor):
        B = out["pos_b"].shape[0]
        # Continuous soft validity gate (0 below 0.25, 1 above 0.75) — eliminates hard step-function 0/1 flips!
        valid_prob = torch.sigmoid(out["valid_logit"])
        soft_gate = ((valid_prob - 0.25) * 2.0).clamp(0.0, 1.0).unsqueeze(-1)
        pos = soft_gate * out["pos_b"]
        active = torch.sigmoid(out["active_logit"])
        plan_cond = torch.cat([pos.reshape(B, -1), active, out["dt"], out["grip_cmd"]], dim=-1)
        pred_obj_obs = torch.cat([out["pred_obj_state"], obj_goal], dim=-1)
        return plan_cond, pred_obj_obs


def compute_dualcam_planner_loss(
    out: dict[str, torch.Tensor],
    tgt_pos_b, tgt_valid, tgt_active, tgt_dt, tgt_grip, tgt_obj_state,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    v = tgt_valid.float()
    v_cnt = v.sum().clamp(min=1.0)
    pts = out["pts_348"]
    dist2 = ((pts.unsqueeze(1) - tgt_pos_b.unsqueeze(2)) ** 2).sum(dim=-1)
    soft_tgt = F.softmax(-dist2 / (2.0 * (0.12**2)), dim=-1)
    loss_aff = (-(soft_tgt * torch.log(out["alpha"].clamp(min=1e-7))).sum(dim=-1) * v).sum() / v_cnt
    pos_err = torch.linalg.norm(out["pos_b"] - tgt_pos_b, dim=-1)
    loss_pos = (F.smooth_l1_loss(out["pos_b"], tgt_pos_b, reduction="none", beta=0.05).sum(dim=-1) * v).sum() / v_cnt
    loss_act = F.binary_cross_entropy_with_logits(out["active_logit"], tgt_active)
    loss_val = F.binary_cross_entropy_with_logits(out["valid_logit"], v)
    loss_dt = (((out["dt"] - tgt_dt) ** 2) * v).sum() / v_cnt
    loss_grip = F.smooth_l1_loss(out["grip_cmd"] / 0.088, tgt_grip / 0.088, beta=0.05)
    loss_obj = F.smooth_l1_loss(out["pred_obj_state"], tgt_obj_state, beta=0.10)
    loss = 0.20 * loss_aff + 15.0 * loss_pos + 1.0 * loss_act + 1.0 * loss_val + 1.0 * loss_dt + 3.0 * loss_grip + 5.0 * loss_obj
    return loss, {
        "loss": loss.detach(),
        "pos_cm": (pos_err.detach() * v).sum() / v_cnt * 100.0,
        "act_acc": ((out["active_logit"] > 0) == (tgt_active > 0.5)).float().mean() * 100.0,
        "grip_mm": (out["grip_cmd"].detach() - tgt_grip).abs().mean() * 1000.0,
        "obj_l1": (out["pred_obj_state"].detach() - tgt_obj_state).abs().mean(),
    }


class DualCamPlannerBuffer:
    """Compact float16 GPU ring buffer storing both Camera 1 (24x32) and Camera 2 (60x80) supervision tuples."""

    def __init__(self, capacity: int, device: torch.device | str):
        self.cap = capacity
        self.device = torch.device(device)
        self.proprio = torch.zeros((capacity, PROPRIO_FLAT_DIM), dtype=torch.float16, device=self.device)
        self.task_goal = torch.zeros((capacity, TASK_GOAL_DIM), dtype=torch.float32, device=self.device)
        self.fwd_stack = torch.zeros((capacity, 3, FWD_H, FWD_W), dtype=torch.float16, device=self.device)
        self.fwd_pts = torch.zeros((capacity, 3, FWD_H, FWD_W), dtype=torch.float16, device=self.device)
        self.down_stack = torch.zeros((capacity, 3, DOWN_H, DOWN_W), dtype=torch.float16, device=self.device)
        self.down_pts = torch.zeros((capacity, 3, DOWN_H, DOWN_W), dtype=torch.float16, device=self.device)
        self.tgt_pos_b = torch.zeros((capacity, NUM_REGIONS, 3), dtype=torch.float32, device=self.device)
        self.tgt_valid = torch.zeros((capacity, NUM_REGIONS), dtype=torch.bool, device=self.device)
        self.tgt_active = torch.zeros((capacity, NUM_REGIONS), dtype=torch.float32, device=self.device)
        self.tgt_dt = torch.zeros((capacity, NUM_REGIONS), dtype=torch.float32, device=self.device)
        self.tgt_grip = torch.zeros((capacity, 2), dtype=torch.float32, device=self.device)
        self.tgt_obj_state = torch.zeros((capacity, OBJ_STATE_DIM), dtype=torch.float32, device=self.device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add(self, proprio, task_goal, fwd_stack, fwd_pts, down_stack, down_pts, pack, obj_state_gt) -> None:
        n = proprio.shape[0]
        if n == 0:
            return
        idx = (torch.arange(n, device=self.device) + self.ptr) % self.cap
        self.proprio[idx] = proprio.half()
        self.task_goal[idx] = task_goal
        self.fwd_stack[idx] = fwd_stack.half()
        self.fwd_pts[idx] = fwd_pts.half()
        self.down_stack[idx] = down_stack.half()
        self.down_pts[idx] = down_pts.half()
        self.tgt_pos_b[idx] = pack["tgt_pos_b"]
        self.tgt_valid[idx] = pack["tgt_valid"]
        self.tgt_active[idx] = pack["tgt_active"]
        self.tgt_dt[idx] = pack["tgt_dt"]
        self.tgt_grip[idx] = pack["tgt_grip"]
        self.tgt_obj_state[idx] = obj_state_gt
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)

    @torch.no_grad()
    def sample(self, batch: int):
        idx = torch.randint(0, self.size, (batch,), device=self.device)
        return (
            self.proprio[idx].float(),
            self.task_goal[idx],
            self.fwd_stack[idx].float(),
            self.fwd_pts[idx].float(),
            self.down_stack[idx].float(),
            self.down_pts[idx].float(),
            self.tgt_pos_b[idx],
            self.tgt_valid[idx],
            self.tgt_active[idx],
            self.tgt_dt[idx],
            self.tgt_grip[idx],
            self.tgt_obj_state[idx],
        )


def assemble_dualcam_obs(
    helper: GenericArxEnvHelper,
    cam: DualDepthCameraGPU,
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    locked: torch.Tensor,
    prop_hist: torch.Tensor,
    down_hist: torch.Tensor,   # (B, 16, 24, 32)
    frame_idx: torch.Tensor,
    noise_scale: float = 0.0,
    planner: DualCamAttentionContactPlanner | None = None,
    fwd_hist: torch.Tensor | None = None,  # (B, 16, 60, 80) required in Stage 2
    eta_obs: float = 0.0,
    use_planner_mask: torch.Tensor | None = None,
    render_forward: bool = False,
    odom_offset: torch.Tensor | None = None,
    odom_pos: torch.Tensor | None = None,
    odom_yaw: torch.Tensor | None = None,
    obs_noise: dict[str, float] | None = None,
    contact_traj: bool = False,
):
    """Build (vec_obs_611, down_stack, critic_obs_720, pack) cleanly for BOTH Stage 1 (down cam) & Stage 2 (dual cam)."""
    B = qpos.shape[0]
    p = qpos[:, 0:3]
    p_est = odom_pos if odom_pos is not None else (p + odom_offset if odom_offset is not None else p)
    R = quat_to_mat(qpos[:, 3:7])
    yaw = _heading(R)
    RyT = yaw_mat(R).transpose(-1, -2)
    yaw_est = odom_yaw if odom_yaw is not None else yaw
    Ry_est = _yaw_to_rot(yaw_est) if odom_yaw is not None else yaw_mat(R)
    RyT_est = Ry_est.transpose(-1, -2)

    p_flat = prop_hist.reshape(B, -1)
    scan_gt = helper.hmap.sample(p, yaw)

    g_pos_w = helper.ds.goal_pos_w[frame_idx]
    g_yaw = helper.ds.goal_yaw[frame_idx]
    g_rel = mv(RyT_est, g_pos_w - p_est)
    g_cmd = torch.stack([g_rel[:, 0], g_rel[:, 1], torch.atan2(torch.sin(g_yaw - yaw_est), torch.cos(g_yaw - yaw_est))], dim=-1)
    g_amp = float(obs_noise.get("goal_command", 0.0)) if obs_noise is not None else (0.05 * noise_scale)
    g_cmd_in = g_cmd + (2.0 * torch.rand_like(g_cmd) - 1.0) * g_amp if g_amp > 0 else g_cmd

    obj_obs_gt, _ = helper.build_generic_obj_obs_and_tokens(
        qpos, qvel, locked, frame_idx, noise_scale=noise_scale, odom_pos=p_est, odom_yaw=yaw_est
    )
    obj_state_gt = obj_obs_gt[:, :OBJ_STATE_DIM]
    obj_goal = obj_obs_gt[:, OBJ_STATE_DIM:]
    task_goal = torch.cat([g_cmd_in, obj_goal], dim=-1)

    c_amp = float(obs_noise.get("contact_targets", 0.0)) if obs_noise is not None else None
    ref_cond, tgt_pos_b, tgt_valid, tgt_active, tgt_dt, tgt_grip = helper.reference_contact_cond(
        qpos, frame_idx, noise_scale=noise_scale, odom_pos=p_est, odom_yaw=yaw_est, contact_noise=c_amp
    )

    need_fwd = render_forward or (planner is not None and (use_planner_mask is not None or eta_obs > 0.0))
    if need_fwd:
        d_dn, p_dn, d_fw, p_fw = cam.render_both(qpos.detach(), noise_scale=noise_scale)
        fwd_stack = torch.stack([d_fw, fwd_hist[:, DEPTH_HIST_TAPS[1]], fwd_hist[:, DEPTH_HIST_TAPS[2]]], dim=1)
    else:
        d_dn, p_dn = cam.render_down(qpos.detach(), noise_scale=noise_scale)
        d_fw = p_fw = fwd_stack = None

    down_stack = torch.stack([d_dn, down_hist[:, DEPTH_HIST_TAPS[1]], down_hist[:, DEPTH_HIST_TAPS[2]]], dim=1)

    cond_in, obj_in = ref_cond, obj_obs_gt
    plan_pos_w = None
    plan_valid = None
    plan_pos_w13 = None
    plan_valid13 = None
    plan_active13 = None
    plan_dt13 = None
    plan_grip = None
    if planner is not None and (use_planner_mask is not None or eta_obs > 0.0):
        with torch.no_grad():
            p_out = planner(p_flat.detach(), task_goal.detach(), fwd_stack, p_fw, down_stack, p_dn)
            plan_cond, pred_obj_obs = planner.pack_outputs(p_out, obj_goal.detach())
        plan_cond = plan_cond.float()
        pred_obj_obs = pred_obj_obs.float()
        # Official ACP world-anchored planned contact targets for `track_planned_contact` reward
        plan_pos_b13 = p_out["pos_b"].float()
        plan_pos_w13 = p_est.detach().unsqueeze(1) + mv(Ry_est.detach().unsqueeze(1), plan_pos_b13)
        plan_valid13 = (torch.sigmoid(p_out["valid_logit"].float()) > 0.5).float()
        plan_active13 = torch.sigmoid(p_out["active_logit"].float())
        plan_dt13 = p_out["dt"].float()
        plan_grip = p_out["grip_cmd"].float()
        plan_pos_w = plan_pos_w13[:, :9]
        plan_valid = plan_valid13[:, :9]
        if use_planner_mask is None:
            if eta_obs >= 1.0:
                cond_in, obj_in = plan_cond, pred_obj_obs
            else:
                m = (torch.rand((B, 1), device=qpos.device) < eta_obs).float()
                cond_in = m * plan_cond + (1.0 - m) * ref_cond
                obj_in = m * pred_obj_obs + (1.0 - m) * obj_obs_gt
        else:
            m = use_planner_mask.float().unsqueeze(-1)
            cond_in = m * plan_cond + (1.0 - m) * ref_cond
            obj_in = m * pred_obj_obs + (1.0 - m) * obj_obs_gt

    vec_obs = torch.cat([p_flat, cond_in, g_cmd_in, obj_in], dim=-1)  # (B, 611)

    # Privileged critic obs (720)
    kind = helper.ds.frame_obj_kind[frame_idx]
    q_ref = helper.ds.qpos[frame_idx]
    p_ref = q_ref[:, 0:3]
    R_ref = quat_to_mat(q_ref[:, 3:7])
    st_cur = helper.extract_generic_object_state(qpos, qvel, kind)
    st_ref = helper.extract_generic_object_state(q_ref, helper.ds.qvel[frame_idx], kind)
    v_pelvis_b = mv(R.transpose(-1, -2), qvel[:, 0:3])
    ref_q_err = q_ref[:, helper.robot_q_idx] - qpos[:, helper.robot_q_idx]
    fq_cur, fq_cur_ref = qpos[:, helper.finger_q_idx], q_ref[:, helper.finger_q_idx]
    ref_grip_err = torch.stack(
        [
            (fq_cur_ref[:, 0] + fq_cur_ref[:, 1]) - (fq_cur[:, 0] + fq_cur[:, 1]),
            (fq_cur_ref[:, 2] + fq_cur_ref[:, 3]) - (fq_cur[:, 2] + fq_cur[:, 3]),
        ],
        dim=-1,
    )
    ref_pelvis_err = torch.cat([mv(RyT, p_ref - p), (R_ref[:, 2, :] - R[:, 2, :])], dim=-1)
    ref_obj_err = torch.cat(
        [
            mv(RyT, st_ref["p_obj"] - st_cur["p_obj"]),
            (st_ref["d_q"] - st_cur["d_q"]).unsqueeze(-1),
            (st_ref["h_q"] - st_cur["h_q"]).unsqueeze(-1),
            (helper.ds.locked[frame_idx].float() - locked.float()).unsqueeze(-1),
        ],
        dim=-1,
    )
    critic_obs = torch.cat([vec_obs, scan_gt, v_pelvis_b, ref_q_err, ref_grip_err, ref_pelvis_err, ref_obj_err], dim=-1)

    if contact_traj:
        if planner is not None:
            raise NotImplementedError("The dual-camera planner does not predict hand trajectories yet.")
        # Hands are localized egocentrically: at most 1.5 cm noise, as in ``reference_contact_cond``.
        amp = min(c_amp if c_amp is not None else 0.03 * noise_scale, 0.015)
        traj = helper.reference_hand_traj(qpos, frame_idx, pos_noise=amp)
        vec_obs = torch.cat([vec_obs, traj], dim=-1)
        critic_obs = torch.cat([critic_obs, traj], dim=-1)

    pack = {
        "proprio": p_flat.detach(),
        "task_goal": task_goal.detach(),
        "d_dn": d_dn.detach(),
        "p_dn": p_dn.detach(),
        "down_stack": down_stack.detach(),
        "d_fw": d_fw.detach() if d_fw is not None else None,
        "p_fw": p_fw.detach() if p_fw is not None else None,
        "fwd_stack": fwd_stack.detach() if fwd_stack is not None else None,
        "scan_gt": scan_gt.detach(),
        "obj_state_gt": obj_state_gt.detach(),
        "tgt_pos_b": tgt_pos_b,
        "tgt_valid": tgt_valid,
        "tgt_active": tgt_active,
        "tgt_dt": tgt_dt,
        "tgt_grip": tgt_grip,
        "plan_pos_w": plan_pos_w,
        "plan_valid": plan_valid,
        "plan_pos_w13": plan_pos_w13,
        "plan_valid13": plan_valid13,
        "plan_active13": plan_active13,
        "plan_dt13": plan_dt13,
        "plan_grip": plan_grip,
    }
    return vec_obs, down_stack, critic_obs, pack


@dataclass
class DualCamConfig:
    dataset: str = "/home/duanxin/DataHHD/datasets/acp/g1_arx_contacts_stride"
    run_name: str = "arx_dualcam_s1s2_v1"
    log_root: str = "logs/instinct_rl/g1AcpArxDualCamV1"
    log_dir: str = ""
    device: str = "cuda:0"
    arch: str = "sm_86"
    islands: bool = True
    use_compile: bool = True
    use_cuda_graph: bool = True
    use_bf16: bool = True
    stage: int = 1
    verify: bool = False
    auto_stage2: bool = True
    allow_scratch: bool = False
    resume: bool = False
    resume_path: str = ""
    resume_actor_freeze_iters: int = 0
    load_stage1: str = ""
    num_envs: int = 1024
    bptt_batch: int = 1024
    horizon: int = 16
    s1_iters: int = 4000
    s2_pretrain_collect_steps: int = 40
    s2_pretrain_steps: int = 1500
    s2_iters: int = 4000
    s2_eta_start: float = 0.0
    s2_eta_warmup_iters: int = 1500
    eta_obs_start_iter: int = 0
    eta_rew_start_iter: int = 0
    eta_ann_iters: int = 1500
    eta_gate_min_replay: int = 0
    eta_gate_max_wait: int = 2000
    action_scale: float = 0.25
    action_delay_max_substeps: int = 4
    action_noise: float = 0.04
    imagine_action_noise: float = 0.04
    gamma: float = 0.99
    lam: float = 0.95
    pods_steps: int = 8
    pods_batch: int = 4096
    pods_lr: float = 6e-4
    pods_step_rms: float = 0.03
    pods_step_floor: float = 0.08
    pods_decay_iters: int = 0
    pods_clip: float = 3.0
    pods_max_rad: float = 0.15
    nabla_normal: int = 2
    stopgrad_contact_acc: bool = False
    soft_term_softness: float = 0.05
    ring_buffer_steps: int = 16
    actor_ema: float = 0.005
    critic_lr: float = 5e-4
    critic_epochs: int = 4
    critic_minibatches: int = 4
    v_max: float = 42.0
    term_penalty: float = 0.5
    planner_lr: float = 1e-3
    planner_weight_decay: float = 1e-4
    planner_batch: int = 256
    planner_updates_per_iter: int = 2
    planner_grad_accum: int = 1
    planner_min_replay: int = 256
    planner_buffer_cap: int = 32000
    hindsight_enabled: bool = True
    hindsight_max_steps: int = 500
    hindsight_force_threshold: float = 1.0
    hindsight_min_segment: int = 10
    hindsight_horizon: int = 75
    hindsight_success_phase: float = 0.9
    dr_enabled: bool = True
    dr_scale: float = 1.0
    obs_noise_scale: float = 0.5
    obs_noise: dict[str, float] | None = None
    # ACP Table S2 / acp_env_cfg.py reset, DR & odometry randomization
    reset_pose_ranges: tuple[tuple[float, float], ...] = _DEFAULT_RESET_POSE_RANGES
    reset_vel_ranges: tuple[tuple[float, float], ...] = _DEFAULT_RESET_VEL_RANGES
    reset_joint_pos_range: tuple[float, float] = (-0.10, 0.10)
    hand_contact_pose_scale: float = 0.25
    # Legacy symmetric scalar overrides (kept for backward compatibility)
    reset_pose_xy: float = 0.05
    reset_pose_z: float = 0.01
    reset_pose_rp: float = 0.10
    reset_pose_yaw: float = 0.20
    reset_vel_xy: float = 0.50
    reset_vel_z: float = 0.20
    reset_ang_rp: float = 0.52
    reset_ang_yaw: float = 0.78
    reset_joint_pos: float = 0.10
    joint_bias_range: float = 0.01
    ankle_bias_range: float = 0.03
    kp_scale_range: tuple[float, float] = (0.9, 1.1)
    kd_scale_range: tuple[float, float] = (0.9, 1.1)
    friction_range: tuple[float, float] = (0.3, 1.2)
    torso_com_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-0.025, 0.025),
        (-0.05, 0.05),
        (-0.05, 0.05),
    )
    odom_xy_radius: float = 0.05
    odom_z_range: float = 0.05
    odom_delay_range_s: tuple[float, float] = (0.05, 0.10)
    eval_interval: int = 500
    return_horizon: int = 20
    return_memory: int = 256
    return_steepness: float = 25.0
    return_explore: float = 0.5
    return_keep: float = 0.1
    bridge_clip_weight: float = 1.0
    clip_start_prob: float = 0.0
    # Stage 1 contact-trajectory tracker (object and finger-level command inputs fade out over ``obj_fade_iters``)
    contact_traj: bool = False
    hand_contact_reward: float = 0.0
    obj_fade_iters: int = 1500
    grasp_dwell_variants: tuple[tuple[int, int], ...] = ()
    save_interval: int = 500
    log_interval: int = 25
    seed: int = 42


@torch.no_grad()
def evaluate_real_mujoco_dualcam(
    ac: DualCamTrackerAC,
    helper: GenericArxEnvHelper,
    cam: DualDepthCameraGPU,
    ds: ArxDynamicDataset,
    meta: dict,
    action_scale: float = 0.25,
    planner: DualCamAttentionContactPlanner | None = None,
    eta_obs: float = 0.0,
) -> dict:
    ac.eval()
    if planner is not None:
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

    results = {}
    for cid in range(ds.num_clips):
        name = ds.clip_names[cid]
        s0 = int(ds.clip_starts[cid].item())
        L = int(ds.clip_lengths[cid].item())
        kind = int(ds.clip_kinds[cid].item())

        d.qpos[u2m_q] = ds.qpos[s0].cpu().numpy()
        d.qvel[u2m_v] = ds.qvel[s0].cpu().numpy()
        mujoco.mj_forward(m, d)
        locked = bool(ds.locked[s0].item())

        q_t = ds.qpos[s0 : s0 + 1]
        v_t = ds.qvel[s0 : s0 + 1]
        a_prev = torch.zeros((1, ACT_DIM), dtype=torch.float32, device=dev)
        prop_hist = helper.proprio_step(q_t, v_t, a_prev).unsqueeze(1).expand(1, PROPRIO_HIST, -1).clone()
        if planner is not None and eta_obs > 0:
            dn0, _, fw0, _ = cam.render_both(q_t, noise_scale=0.0)
            down_hist = dn0.unsqueeze(1).expand(1, DEPTH_HIST_LEN, -1, -1).clone()
            fwd_hist = fw0.unsqueeze(1).expand(1, DEPTH_HIST_LEN, -1, -1).clone()
        else:
            dn0, _ = cam.render_down(q_t, noise_scale=0.0)
            down_hist = dn0.unsqueeze(1).expand(1, DEPTH_HIST_LEN, -1, -1).clone()
            fwd_hist = None

        pelvis_errs, obj_errs, handle_errs = [], [], []
        steps_done = 0
        for step in range(L - 1):
            f_idx = torch.tensor([s0 + step], dtype=torch.long, device=dev)
            lk_t = torch.tensor([locked], dtype=torch.bool, device=dev)
            vec_obs, down_stack, _, pack = assemble_dualcam_obs(
                helper, cam, q_t, v_t, lk_t, prop_hist, down_hist, f_idx,
                noise_scale=0.0, planner=planner, fwd_hist=fwd_hist, eta_obs=eta_obs, contact_traj=ac.contact_traj,
            )
            down_hist = torch.cat([down_hist[:, 1:], pack["d_dn"].unsqueeze(1)], dim=1)
            if fwd_hist is not None and pack["d_fw"] is not None:
                fwd_hist = torch.cat([fwd_hist[:, 1:], pack["d_fw"].unsqueeze(1)], dim=1)

            a = ac.act(vec_obs, down_stack)
            u = helper.action_to_ctrl(a, action_scale=action_scale)[0].cpu().numpy()

            h_q = float(d.qpos[m_j_qadr["handle_axis"]])
            d_q = float(d.qpos[m_j_qadr["door_hinge"]])
            d_v = float(d.qvel[m_j_vadr["door_hinge"]])
            if h_q > HANDLE_UNLOCK_RAD:
                locked = False
            elif kind == 2 and (not locked) and d_q < DOOR_RELOCK_RAD and h_q < HANDLE_RELOCK_RAD and d_v < 0.0:
                locked = True
            kp_l = LATCH_KP if locked else 0.0
            kv_l = LATCH_KV if locked else 0.0
            m.actuator_gainprm[latch_id, 0] = kp_l
            m.actuator_biasprm[latch_id, 1] = -kp_l
            m.actuator_biasprm[latch_id, 2] = -kv_l

            d.ctrl[:] = u
            for _ in range(4):
                mujoco.mj_step(m, d)

            q_t = torch.tensor(d.qpos[u2m_q], dtype=torch.float32, device=dev).unsqueeze(0)
            v_t = torch.tensor(d.qvel[u2m_v], dtype=torch.float32, device=dev).unsqueeze(0)
            f_next = torch.tensor([s0 + step + 1], dtype=torch.long, device=dev)
            lk_t2 = torch.tensor([locked], dtype=torch.bool, device=dev)
            _, _, failed, met = helper.compute_reward_and_done(q_t, v_t, lk_t2, a, a_prev, f_next)
            a_prev = a
            prop_hist = torch.cat([prop_hist[:, 1:], helper.proprio_step(q_t, v_t, a_prev).unsqueeze(1)], dim=1)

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
            "obj_unit": "deg" if kind >= 2 else "cm",
            "handle_deg": float(np.mean(handle_errs)) if handle_errs else 0.0,
        }
    ac.train()
    if planner is not None:
        planner.train()
    return results


def run_dualcam_training(cfg: DualCamConfig) -> None:
    from nablaengine import torch_ffi


    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        raise RuntimeError(
            f"ARX Nabla tasks do not yet support distributed multi-GPU training (WORLD_SIZE={world_size})."
        )
    if cfg.contact_traj and (cfg.stage != 1 or cfg.auto_stage2):
        raise NotImplementedError("contact_traj is Stage 1 only until the planner predicts hand trajectories.")
    if cfg.resume and not cfg.resume_path:
        raise ValueError("cfg.resume=True requires cfg.resume_path to be set.")
    if cfg.stage == 2 and not cfg.resume and not cfg.load_stage1 and not cfg.allow_scratch:
        raise ValueError(
            "Stage 2 training requires a Stage 1 checkpoint (load_stage1) or same-stage resume (resume_path); "
            "pass allow_scratch=True only if intentionally training Stage 2 from scratch."
        )

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device if cfg.device else "cuda:0")
    if device.type != "cuda":
        raise ValueError(f"ARX Nabla training requires a CUDA device, got {device}.")
    torch.cuda.set_device(device)

    meta_path, meta = build_or_load_arx_dynamic_nabla(arch=cfg.arch, with_dr=True, islands=cfg.islands, dualcam=True)
    with arx_variant():
        info = torch_ffi.init(device=str(device), artifact=meta["artifact"])
    torch_ffi.set_terrain(make_nabla_terrain(), device=str(device))
    nabla_normal = resolve_nabla_normal(info, cfg.nabla_normal)

    ds = load_arx_dynamic_dataset(cfg.dataset, meta, device=device, grasp_dwell_variants=cfg.grasp_dwell_variants)
    helper = GenericArxEnvHelper(ds, meta, device=device)
    cam = DualDepthCameraGPU(meta, ds, device=device)

    from types import SimpleNamespace

    from instinct_mj.tasks.acp.mdp.reset_bins import ReturnBins

    class _ArxReturnSampler:
        """Official SuperMimic ``ReturnBins`` adapter for ``ArxDynamicDataset``."""

        def __init__(self) -> None:
            shim = SimpleNamespace(
                _all_motion_sequences=SimpleNamespace(
                    framerate=torch.full((ds.num_clips,), 50.0, dtype=torch.float32, device=device),
                    buffer_length=ds.clip_lengths.to(device),
                ),
                _motion_weights=torch.ones(ds.num_clips, dtype=torch.float32, device=device),
            )
            self.bins = ReturnBins(
                shim,
                num_envs=cfg.num_envs,
                device=device,
                max_return=float(cfg.v_max),
                gamma=float(cfg.gamma),
                horizon=int(cfg.return_horizon),
                memory=int(cfg.return_memory),
                steepness=float(cfg.return_steepness),
                explore=float(cfg.return_explore),
                keep=float(cfg.return_keep),
            )
            self.clip_first_bin = torch.zeros(ds.num_clips, dtype=torch.long, device=device)
            for cid in range(ds.num_clips):
                self.clip_first_bin[cid] = torch.where(self.bins.bin_clip == cid)[0][0]

        @torch.no_grad()
        def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
            probs = self.bins.bin_p
            if float(cfg.bridge_clip_weight) != 1.0:
                w = torch.ones_like(probs)
                w[ds.clip_kinds[self.bins.bin_clip] == 1] = float(cfg.bridge_clip_weight)
                probs = probs * w
                probs = probs / probs.sum().clamp(min=1e-12)
            b_idx = torch.multinomial(probs, n, replacement=True)
            c_idx = self.bins.bin_clip[b_idx]
            local_f = self.bins.bin_first[b_idx] + (
                torch.rand(n, device=device) * self.bins.bin_size[b_idx].float()
            ).long()
            if float(cfg.clip_start_prob) > 0.0:
                from_zero = torch.rand(n, device=device) < float(cfg.clip_start_prob)
                if from_zero.any():
                    local_f = torch.where(from_zero, torch.zeros_like(local_f), local_f)
                    b_idx = torch.where(from_zero, self.clip_first_bin[c_idx], b_idx)
            g_frame = ds.clip_starts[c_idx] + local_f
            return g_frame, b_idx

        @torch.no_grad()
        def record(
            self,
            clip: torch.Tensor,
            local_frame: torch.Tensor,
            next_local_frame: torch.Tensor,
            reward: torch.Tensor,
            terminated: torch.Tensor,
            clip_end: torch.Tensor,
            timed_out: torch.Tensor,
        ) -> None:
            self.bins.record(clip, local_frame, next_local_frame, reward, terminated, clip_end, timed_out)

        def state_dict(self) -> dict[str, torch.Tensor]:
            return {
                "value": self.bins.value.detach().cpu(),
                "count": self.bins.count.detach().cpu(),
                "effort": self.bins.effort.detach().cpu(),
                "bin_p": self.bins.bin_p.detach().cpu(),
            }

        def load_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
            if tuple(sd["value"].shape) != tuple(self.bins.value.shape):
                return
            self.bins.value.copy_(sd["value"].to(device))
            self.bins.count.copy_(sd["count"].to(device))
            self.bins.effort.copy_(sd["effort"].to(device))
            self.bins.bin_p.copy_(sd["bin_p"].to(device))

    sampler = _ArxReturnSampler()
    has_contacts = bool(info.get("contact_forces"))
    if cfg.stage == 2 and cfg.hindsight_enabled and not has_contacts:
        raise RuntimeError(
            "Stage 2 hindsight contact labeling requires contact_forces export in the NablaEngine artifact."
        )
    pair_to_slot_list = build_arx_pair_to_slot(meta, list(ds.contact_links), info=info) if has_contacts else []
    pair_to_slot = torch.tensor(pair_to_slot_list, dtype=torch.int64, device=device) if pair_to_slot_list else None
    con_mode = (info.get("contact_forces") or {}).get("mode", "last") if has_contacts else "last"
    con_substeps = 1 if con_mode == "last" else 4

    ac = DualCamTrackerAC(contact_traj=cfg.contact_traj).to(device)
    ac_ema = DualCamTrackerAC(contact_traj=cfg.contact_traj).to(device)
    ac_ema.load_state_dict(ac.state_dict())
    for p in ac_ema.parameters():
        p.requires_grad_(False)

    planner = DualCamAttentionContactPlanner().to(device)
    configure_arx_networks(ac, ac_ema, planner, cfg)
    opt_planner = torch.optim.AdamW(
        planner.parameters(), lr=cfg.planner_lr, weight_decay=cfg.planner_weight_decay, fused=True
    )

    def update_planner(plan_buf):
        accum = max(1, int(cfg.planner_grad_accum))
        micro_bs = max(1, int(cfg.planner_batch) // accum)
        opt_planner.zero_grad(set_to_none=True)
        last_metrics = None
        for _ in range(accum):
            pr, tg, fs, fp, dsk, dp, *targets = plan_buf.sample(micro_bs)
            out = planner(pr, tg, fs, fp, dsk, dp)
            loss, last_metrics = compute_dualcam_planner_loss(out, *targets)
            (loss / float(accum)).backward()
        norm = torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
        if torch.isfinite(norm):
            opt_planner.step()
        return last_metrics

    resume_ck = None
    cross_stage_loaded = False
    if cfg.resume:
        resume_ck = torch.load(cfg.resume_path, map_location=device, weights_only=False)
        validate_arx_checkpoint(resume_ck, cfg.stage, purpose="resume", path=cfg.resume_path)
        ac.load_state_dict(resume_ck.get("ac_raw", resume_ck["ac"]))
        ac_ema.load_state_dict(resume_ck.get("ac_ema", resume_ck["ac"]))
        if "planner" in resume_ck:
            planner.load_state_dict(resume_ck["planner"])
        if "opt_planner" in resume_ck:
            opt_planner.load_state_dict(resume_ck["opt_planner"])
        if "return_bins" in resume_ck:
            sampler.load_state_dict(resume_ck["return_bins"])
        print(
            f"[RESUME] Same-stage Stage {cfg.stage} checkpoint restored from {cfg.resume_path} "
            f"(it={resume_ck.get('iteration', resume_ck.get('it', 0))})",
            flush=True,
        )
    elif cfg.load_stage1:
        ck = torch.load(cfg.load_stage1, map_location=device, weights_only=False)
        if cfg.stage == 2:
            validate_arx_checkpoint(ck, 2, purpose="init", path=cfg.load_stage1)
        best_tag = str(ck.get("best_tag", "")).upper()
        if best_tag == "RAW" and "ac_raw" in ck:
            selected_ac = ck["ac_raw"]
        elif best_tag == "EMA" and "ac_ema" in ck:
            selected_ac = ck["ac_ema"]
        else:
            selected_ac = ck["ac"]
        if cfg.contact_traj and "obj_gate" not in selected_ac:
            frames = torch.arange(ds.total_frames, device=device)
            load_object_tracker(ac, selected_ac, helper.reference_hand_traj(ds.qpos, frames))
            ac_ema.load_state_dict(ac.state_dict())
        else:
            ac.load_state_dict(selected_ac)
            ac_ema.load_state_dict(ck.get("ac_ema", selected_ac))
        if "planner" in ck:
            planner.load_state_dict(ck["planner"])
        cross_stage_loaded = True
        print(
            f"[INIT] Loaded Stage {parse_ckpt_stage(ck)} checkpoint for Stage {cfg.stage}: "
            f"{cfg.load_stage1} (best_tag={best_tag or 'default'})",
            flush=True,
        )

    if cfg.log_dir:
        log_dir = Path(cfg.log_dir)
    else:
        stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        log_dir = Path(cfg.log_root) / f"{stamp}_{cfg.run_name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(
        f"[INFO] Dual-Camera Dynamic ARX ACP ready: Cam1=Down {DOWN_PITCH_DEG}deg {DOWN_H}x{DOWN_W} | "
        f"Cam2=Fwd {FWD_PITCH_DEG}deg {FWD_H}x{FWD_W} | stage={cfg.stage} resume={cfg.resume} "
        f"auto_s2={cfg.auto_stage2} normal={nabla_normal} dr_enabled={cfg.dr_enabled} | log_dir={log_dir}",
        flush=True,
    )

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
    dr_scale = cfg.dr_scale if cfg.dr_enabled else 0.0
    obs_noise_eff = (cfg.obs_noise or {}) if cfg.dr_enabled else {
        "ang_vel": 0.0,
        "projected_gravity": 0.0,
        "joint_pos": 0.0,
        "joint_vel": 0.0,
        "contact_targets": 0.0,
        "goal_command": 0.0,
    }
    obs_noise_scale_eff = cfg.obs_noise_scale if cfg.dr_enabled else 0.0

    jnt_names = list(meta["robot_joint_names"])
    jnt_lo = torch.tensor([r[0] for r in meta["robot_jnt_range"]], dtype=torch.float32, device=device)
    jnt_hi = torch.tensor([r[1] for r in meta["robot_jnt_range"]], dtype=torch.float32, device=device)
    bias_scale_vec = torch.tensor(
        [cfg.ankle_bias_range if "ankle" in jn else cfg.joint_bias_range for jn in jnt_names],
        dtype=torch.float32,
        device=device,
    )
    robot_q_idx = helper.robot_q_idx

    def sample_startup_dr(n: int):
        """Table S2 dynamics DR sampled ONCE per env at simulation startup (``mode='startup'``).

        NOTE: Torso added mass (-2..+4 kg), leg link pseudo-inertia (x0.85..1.15), and joint armature
        (x0.9..1.1) are not currently exported by the compiled ARX NablaEngine ``.so`` artifact (which
        exposes ``params.actuator_kp``, ``params.actuator_kv``, ``torso_link`` CoM offset, and scalar
        ``friction``). Those fields remain documented here pending backend support.
        """
        pw = torch.zeros((n, com_words), dtype=torch.float32, device=device)
        s = dr_scale
        if s > 0.0:
            for axis, (lo, hi) in enumerate(cfg.torso_com_range):
                pw[:, axis] = (lo + torch.rand((n,), device=device) * (hi - lo)) * s
        kp_scale = torch.ones((n, kp_len), device=device)
        kv_scale = torch.ones((n, kv_len), device=device)
        if s > 0.0:
            kp_lo, kp_hi = cfg.kp_scale_range
            kd_lo, kd_hi = cfg.kd_scale_range
            kp_scale[:, :29] = 1.0 + (kp_lo - 1.0 + torch.rand((n, 29), device=device) * (kp_hi - kp_lo)) * s
            kv_scale[:, :29] = 1.0 + (kd_lo - 1.0 + torch.rand((n, 29), device=device) * (kd_hi - kd_lo)) * s
        pw[:, kp0 : kp0 + kp_len] = nom_kp.unsqueeze(0) * kp_scale
        pw[:, kv0 : kv0 + kv_len] = nom_kv.unsqueeze(0) * kv_scale
        if s > 0.0:
            f_lo, f_hi = cfg.friction_range
            fric = 1.0 + (f_lo - 1.0 + torch.rand((n,), device=device) * (f_hi - f_lo)) * s
        else:
            fric = torch.ones((n,), dtype=torch.float32, device=device)
        enc_bias = (2.0 * torch.rand((n, 29), device=device) - 1.0) * (bias_scale_vec.unsqueeze(0) * s)
        return pw, fric, enc_bias

    def sample_episode_dr(n: int):
        """Table S2 per-episode DR: odometry drift/delay and integer substep action lag (0..max_lag)."""
        s = dr_scale
        odom_drift = torch.zeros((n, 3), dtype=torch.float32, device=device)
        odom_delay = torch.zeros((n,), dtype=torch.float32, device=device)
        if s > 0.0 and (cfg.odom_xy_radius > 0.0 or cfg.odom_z_range > 0.0):
            rad = torch.sqrt(torch.rand((n,), device=device)) * (cfg.odom_xy_radius * s)
            ang = torch.rand((n,), device=device) * (2.0 * math.pi)
            odom_drift[:, 0] = rad * torch.cos(ang)
            odom_drift[:, 1] = rad * torch.sin(ang)
            odom_drift[:, 2] = (2.0 * torch.rand((n,), device=device) - 1.0) * (cfg.odom_z_range * s)
        if s > 0.0:
            d_lo, d_hi = cfg.odom_delay_range_s
            if d_hi > 0.0:
                odom_delay = (d_lo + torch.rand((n,), device=device) * max(0.0, d_hi - d_lo)) * s
        max_lag = max(0, int(cfg.action_delay_max_substeps)) if s > 0.0 else 0
        lag = (
            torch.randint(0, max_lag + 1, (n,), dtype=torch.long, device=device)
            if max_lag > 0
            else torch.zeros((n,), dtype=torch.long, device=device)
        )
        return odom_drift, odom_delay, lag

    def sample_reset_state(f_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Asymmetric Table S2 / acp_env_cfg.py reset pose, velocity & joint randomization.

        Properly rotates world-frame angular velocity noise into MuJoCo's body-local free-joint frame:
        ``omega_body_new = R_new^T (R_ref omega_body_ref + noise_world)``.
        """
        q = ds.qpos[f_idx].clone()
        v = ds.qvel[f_idx].clone()
        s = dr_scale
        if s <= 0.0:
            return q, v
        m = len(f_idx)
        hand_contact = ds.region_flag[f_idx, 7:13].any(dim=-1)
        pose_s = torch.where(hand_contact, float(cfg.hand_contact_pose_scale), 1.0) * s

        def _range(lohi: tuple[float, float], scale: float | torch.Tensor) -> torch.Tensor:
            lo, hi = float(lohi[0]), float(lohi[1])
            return (lo + torch.rand((m,), device=device) * (hi - lo)) * scale

        R_ref = quat_to_mat(q[:, 3:7])
        pr = cfg.reset_pose_ranges
        q[:, 0] += _range(pr[0], pose_s)
        q[:, 1] += _range(pr[1], pose_s)
        q[:, 2] += _range(pr[2], pose_s)

        dq = euler_to_quat_wxyz(
            _range(pr[3], pose_s),
            _range(pr[4], pose_s),
            _range(pr[5], pose_s),
        )
        q_rot = quat_mul_wxyz(dq, q[:, 3:7])
        q[:, 3:7] = q_rot / q_rot.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        R_new = quat_to_mat(q[:, 3:7])

        j_lo, j_hi = float(cfg.reset_joint_pos_range[0]), float(cfg.reset_joint_pos_range[1])
        qj = q[:, robot_q_idx] + (j_lo + torch.rand((m, 29), device=device) * (j_hi - j_lo)) * pose_s.unsqueeze(-1)
        q[:, robot_q_idx] = torch.clamp(qj, jnt_lo.unsqueeze(0), jnt_hi.unsqueeze(0))

        vr = cfg.reset_vel_ranges
        v[:, 0] += _range(vr[0], pose_s)
        v[:, 1] += _range(vr[1], pose_s)
        v[:, 2] += _range(vr[2], pose_s)
        w_noise_w = torch.stack((_range(vr[3], pose_s), _range(vr[4], pose_s), _range(vr[5], pose_s)), dim=-1)
        w_world = mv(R_ref, v[:, 3:6]) + w_noise_w
        v[:, 3:6] = mv(R_new.transpose(-1, -2), w_world)
        return q, v

    def _exec_step(q_in, v_in, w_in, ctrl_prev_in, ctrl_now_in, lag_in, fric_in, pw_in, *, want_contacts: bool = False):
        if cfg.action_delay_max_substeps > 0 and dr_scale > 0.0:
            ctrl_arg = make_delayed_ctrl(ctrl_prev_in, ctrl_now_in, lag_in, substeps=4)
        else:
            ctrl_arg = ctrl_now_in
        return torch_ffi.step(
            q_in,
            v_in,
            w_in,
            ctrl_arg,
            fric_in,
            pw_in,
            iterations=10,
            substeps=4,
            normal=nabla_normal,
            contacts=want_contacts and has_contacts,
        )

    def _region_force_vectors(raw_con) -> torch.Tensor:
        """(B, 13, 3) measured contact forces of the last reported substep."""
        return torch_ffi.reduce_contacts(raw_con, pair_to_slot, NUM_REGIONS, con_substeps)["force_xyz"][:, -1]

    def _extract_region_forces(raw_con) -> torch.Tensor:
        if not has_contacts or pair_to_slot is None:
            return torch.zeros((N, NUM_REGIONS), dtype=torch.float32, device=device)
        red = torch_ffi.reduce_contacts(raw_con, pair_to_slot, NUM_REGIONS, con_substeps)
        fxyz = red["force_xyz"]
        body_fz = fxyz[:, :, :9, 2].abs().amax(dim=1)
        grip_fn = fxyz[:, :, 9:13, :].norm(dim=-1).amax(dim=1)
        return torch.cat((body_fz, grip_fn), dim=-1)

    # Startup DR sampled ONCE per env (persists across resets!)
    pw_env, fric_env, bias_env = sample_startup_dr(N)
    odom_drift_env, odom_delay_env, lag_env = sample_episode_dr(N)
    frame_env, bin_env = sampler.sample(N)
    q_env, v_env = sample_reset_state(frame_env)
    w_env = torch.zeros_like(v_env)
    lk_env = ds.locked[frame_env].clone()
    a_prev_env = torch.zeros((N, ACT_DIM), dtype=torch.float32, device=device)
    a_prev2_env = torch.zeros((N, ACT_DIM), dtype=torch.float32, device=device)
    ctrl_prev_env = helper.action_to_ctrl(a_prev_env, action_scale=cfg.action_scale, enc_bias=bias_env)
    odom_hp_env, odom_hq_env = init_odom_history(q_env[:, 0:3], q_env[:, 3:7])
    hist_env = helper.proprio_step(
        q_env, v_env, a_prev_env, bias_env, obs_noise=obs_noise_eff
    ).unsqueeze(1).expand(N, PROPRIO_HIST, -1).clone()
    dn0, _, fw0, _ = cam.render_both(q_env, noise_scale=obs_noise_scale_eff)
    dhist_env = dn0.unsqueeze(1).expand(N, DEPTH_HIST_LEN, -1, -1).clone()
    fhist_env = fw0.unsqueeze(1).expand(N, DEPTH_HIST_LEN, -1, -1).clone()
    ep_len_env = torch.zeros((N,), dtype=torch.long, device=device)

    buf_cap = max(1, int(cfg.ring_buffer_steps))
    buf_q = torch.zeros((buf_cap, N, meta["nq"]), dtype=torch.float32, device=device)
    buf_v = torch.zeros((buf_cap, N, meta["nv"]), dtype=torch.float32, device=device)
    buf_lk = torch.zeros((buf_cap, N), dtype=torch.bool, device=device)
    buf_hist = torch.zeros((buf_cap, N, PROPRIO_HIST, PROPRIO_STEP_DIM), dtype=torch.float32, device=device)
    buf_dhist = torch.zeros((buf_cap, N, DEPTH_HIST_LEN, DOWN_H, DOWN_W), dtype=torch.float16, device=device)
    buf_fhist = None
    buf_ap = torch.zeros((buf_cap, N, ACT_DIM), dtype=torch.float32, device=device)
    buf_ap2 = torch.zeros((buf_cap, N, ACT_DIM), dtype=torch.float32, device=device)
    buf_cp = torch.zeros((buf_cap, N, meta["nu"]), dtype=torch.float32, device=device)
    buf_lag = torch.zeros((buf_cap, N), dtype=torch.long, device=device)
    buf_f = torch.zeros((buf_cap, N), dtype=torch.long, device=device)
    buf_pw = torch.zeros((buf_cap, N, com_words), dtype=torch.float32, device=device)
    buf_fr = torch.zeros((buf_cap, N), dtype=torch.float32, device=device)
    buf_bs = torch.zeros((buf_cap, N, 29), dtype=torch.float32, device=device)
    buf_od = torch.zeros((buf_cap, N, 3), dtype=torch.float32, device=device)
    buf_odly = torch.zeros((buf_cap, N), dtype=torch.float32, device=device)
    buf_ohp = torch.zeros((buf_cap, N, ODO_HIST, 3), dtype=torch.float32, device=device)
    buf_ohq = torch.zeros((buf_cap, N, ODO_HIST, 4), dtype=torch.float32, device=device)
    buf_ptr = 0
    buf_len = 0

    def reset_envs(ids: torch.Tensor, with_fwd: bool = False):
        m = len(ids)
        if m == 0:
            return
        f_new, b_new = sampler.sample(m)
        frame_env[ids] = f_new
        bin_env[ids] = b_new
        q_new, v_new = sample_reset_state(f_new)
        q_env[ids] = q_new
        v_env[ids] = v_new
        w_env[ids] = 0.0
        lk_env[ids] = ds.locked[f_new]
        a_prev_env[ids] = 0.0
        a_prev2_env[ids] = 0.0
        # Hold the actual reset body/finger pose during any action-delay substeps
        # instead of snapping toward default standing pose (a=0) and dropping mid-air objects.
        u_hold = torch.zeros((m, 34), dtype=torch.float32, device=device)
        u_hold[:, :29] = q_new[:, helper.robot_q_idx]
        u_hold[:, 29:33] = q_new[:, helper.finger_q_idx]
        ctrl_prev_env[ids] = u_hold
        od_n, odly_n, lag_n = sample_episode_dr(m)
        odom_drift_env[ids] = od_n
        odom_delay_env[ids] = odly_n
        lag_env[ids] = lag_n
        hp_n, hq_n = init_odom_history(q_new[:, 0:3], q_new[:, 3:7])
        odom_hp_env[ids] = hp_n
        odom_hq_env[ids] = hq_n
        hist_env[ids] = helper.proprio_step(
            q_env[ids], v_env[ids], a_prev_env[ids], bias_env[ids], obs_noise=obs_noise_eff
        ).unsqueeze(1).expand(m, PROPRIO_HIST, -1)
        if with_fwd:
            dn, _, fw, _ = cam.render_both(q_env[ids], noise_scale=obs_noise_scale_eff)
            dhist_env[ids] = dn.unsqueeze(1).expand(m, DEPTH_HIST_LEN, -1, -1)
            fhist_env[ids] = fw.unsqueeze(1).expand(m, DEPTH_HIST_LEN, -1, -1)
        else:
            dn, _ = cam.render_down(q_env[ids], noise_scale=obs_noise_scale_eff)
            dhist_env[ids] = dn.unsqueeze(1).expand(m, DEPTH_HIST_LEN, -1, -1)
        ep_len_env[ids] = 0

    def _value_bound(v: torch.Tensor) -> torch.Tensor:
        return cfg.v_max * torch.tanh(v / cfg.v_max)

    def _run_phase(phase_stage: int, total_iters: int) -> Path:
        nonlocal buf_ptr, buf_len, buf_fhist, q_env, v_env, w_env, lk_env, frame_env, a_prev_env, a_prev2_env
        nonlocal ctrl_prev_env, hist_env, dhist_env, fhist_env, ep_len_env, odom_hp_env, odom_hq_env

        actor_params = list(ac.down_enc.parameters()) + list(ac.actor.parameters())
        opt_pods = torch.optim.Adam(actor_params, lr=cfg.pods_lr, fused=True)
        opt_critic = torch.optim.Adam(ac.critic.parameters(), lr=cfg.critic_lr, fused=True)
        start_it = 0
        eta_gate_it: int | None = None
        saved_hs_samples = 0
        freeze_until = (max(0, int(cfg.resume_actor_freeze_iters))) if (cross_stage_loaded and resume_ck is None) else 0
        if resume_ck is not None and phase_stage == cfg.stage:
            if "opt_pods" in resume_ck:
                opt_pods.load_state_dict(resume_ck["opt_pods"])
            if "opt_critic" in resume_ck:
                opt_critic.load_state_dict(resume_ck["opt_critic"])
            start_it = int(resume_ck.get("iteration", resume_ck.get("it", 0)))
            eta_gate_it = resume_ck.get("eta_gate_it")
            saved_hs_samples = int(resume_ck.get("total_hindsight_samples", 0))
            if "freeze_until" in resume_ck:
                freeze_until = int(resume_ck["freeze_until"])
            if phase_stage == 2 and eta_gate_it is not None:
                print(
                    f"[RESUME] Note: Stage 2 planner GPU replay starts empty on resume with eta_gate_it={eta_gate_it}; "
                    f"it will refill from successful hindsight episodes (cumulative={saved_hs_samples}).",
                    flush=True,
                )

        phase_dir = (log_dir / f"stage{phase_stage}") if (cfg.stage == 1 and cfg.auto_stage2) else log_dir
        phase_dir.mkdir(parents=True, exist_ok=True)
        best_pct = -1.0
        best_path = phase_dir / f"best_stage{phase_stage}.pt"
        ck_p = phase_dir / f"model_{start_it}.pt"

        plan_buf = None
        recorder = None
        if phase_stage == 2:
            # Validate Stage 2 eta ramps can complete within total_iters (P0-B).
            max_gate_start = int(cfg.eta_gate_max_wait) if int(cfg.eta_gate_min_replay) > 0 else 0
            obs_end = max_gate_start + int(cfg.eta_obs_start_iter) + int(cfg.eta_ann_iters)
            rew_end = max_gate_start + int(cfg.eta_rew_start_iter) + int(cfg.eta_ann_iters)
            if total_iters >= 100 and (obs_end > total_iters or rew_end > total_iters):
                raise ValueError(
                    f"Stage 2 eta ramps cannot finish within max_iterations={total_iters}: "
                    f"obs finishes at {obs_end}, rew finishes at {rew_end} "
                    f"(gate_wait={max_gate_start}, obs_start={cfg.eta_obs_start_iter}, "
                    f"rew_start={cfg.eta_rew_start_iter}, ann={cfg.eta_ann_iters})."
                )
            if total_iters < 100 and (obs_end > total_iters or rew_end > total_iters):
                print(
                    f"[WARN] Short Stage 2 run ({total_iters} iters) ends before eta ramps "
                    f"(obs_end={obs_end}, rew_end={rew_end}).",
                    flush=True,
                )
            buf_fhist = torch.zeros((buf_cap, N, DEPTH_HIST_LEN, FWD_H, FWD_W), dtype=torch.float16, device=device)
            plan_buf = DualCamPlannerBuffer(capacity=cfg.planner_buffer_cap, device=device)
            if cfg.hindsight_enabled:
                recorder = ArxHindsightRecorder(
                    N,
                    device,
                    max_steps=cfg.hindsight_max_steps,
                    force_threshold=cfg.hindsight_force_threshold,
                    min_segment=cfg.hindsight_min_segment,
                    horizon=cfg.hindsight_horizon,
                    success_phase=cfg.hindsight_success_phase,
                )
                recorder.total_samples = saved_hs_samples
            buf_ptr = 0
            buf_len = 0
            reset_envs(torch.arange(N, device=device), with_fwd=True)
            if resume_ck is None and cfg.s2_pretrain_steps > 0 and cfg.s2_pretrain_collect_steps > 0:
                print("\n========== STAGE 2: PRE-TRAINING DUAL-CAMERA (60x80 FWD + 24x32 DOWN) PLANNER ==========", flush=True)
                with torch.no_grad():
                    for _ in range(cfg.s2_pretrain_collect_steps):
                        p_est_p, y_est_p = estimate_odom_pose(odom_hp_env, odom_hq_env, odom_delay_env, odom_drift_env)
                        vec_c, dstack_c, _, pack_c = assemble_dualcam_obs(
                            helper, cam, q_env, v_env, lk_env, hist_env, dhist_env, frame_env,
                            noise_scale=obs_noise_scale_eff, fwd_hist=fhist_env, render_forward=True,
                            odom_pos=p_est_p, odom_yaw=y_est_p, obs_noise=obs_noise_eff,
                        )
                        planner.proprio_norm.update(pack_c["proprio"])
                        planner.goal_norm.update(pack_c["task_goal"])
                        sub = torch.randperm(N, device=device)[: min(N, 768)]
                        plan_buf.add(
                            pack_c["proprio"][sub], pack_c["task_goal"][sub],
                            pack_c["fwd_stack"][sub], pack_c["p_fw"][sub],
                            pack_c["down_stack"][sub], pack_c["p_dn"][sub],
                            {k: v[sub] for k, v in pack_c.items() if k.startswith("tgt_")},
                            pack_c["obj_state_gt"][sub],
                        )
                        dhist_env = torch.cat([dhist_env[:, 1:], pack_c["d_dn"].unsqueeze(1)], dim=1)
                        fhist_env = torch.cat([fhist_env[:, 1:], pack_c["d_fw"].unsqueeze(1)], dim=1)

                        a_pi = ac_ema.act(vec_c, dstack_c)
                        a_exec = a_pi + cfg.action_noise * torch.randn_like(a_pi)
                        u_exec = helper.action_to_ctrl(a_exec, action_scale=cfg.action_scale, enc_bias=bias_env)
                        lk_env = helper.update_latch(q_env, v_env, lk_env) & (ds.frame_obj_kind[frame_env] == 2)
                        pw_env[:, kp0 + latch_id] = torch.where(lk_env, LATCH_KP, 0.0)
                        pw_env[:, kv0 + latch_id] = torch.where(lk_env, LATCH_KV, 0.0)
                        q_env, v_env, w_env = _exec_step(q_env, v_env, w_env, ctrl_prev_env, u_exec, lag_env, fric_env, pw_env)
                        ctrl_prev_env = u_exec
                        odom_hp_env, odom_hq_env = push_odom_history(odom_hp_env, odom_hq_env, q_env[:, 0:3], q_env[:, 3:7])
                        frame_env = frame_env + 1
                        cid = ds.frame_clip_id[(frame_env - 1).clamp(max=ds.total_frames - 1)]
                        clip_end = ds.clip_starts[cid] + ds.clip_lengths[cid] - 1
                        timeout = frame_env >= clip_end
                        _, _, failed, _ = helper.compute_reward_and_done(
                            q_env, v_env, lk_env, a_exec, a_prev_env, torch.minimum(frame_env, clip_end)
                        )
                        a_prev2_env = a_prev_env
                        a_prev_env = a_exec
                        hist_env = torch.cat([
                            hist_env[:, 1:],
                            helper.proprio_step(q_env, v_env, a_prev_env, bias_env, obs_noise=obs_noise_eff).unsqueeze(1),
                        ], dim=1)
                        done = failed | timeout
                        if done.any():
                            reset_envs(done.nonzero(as_tuple=False).squeeze(-1), with_fwd=True)

                planner.train()
                t_p0 = time.time()
                for ps in range(1, cfg.s2_pretrain_steps + 1):
                    pmet = update_planner(plan_buf)
                    if ps % 200 == 0 or ps == 1:
                        print(
                            f"[DUALCAM-PLANNER PRETRAIN] step={ps:4d}/{cfg.s2_pretrain_steps} ({time.time()-t_p0:.1f}s) | "
                            f"loss={pmet['loss']:.3f} pos={pmet['pos_cm']:.2f}cm act={pmet['act_acc']:.1f}% "
                            f"grip={pmet['grip_mm']:.2f}mm obj_l1={pmet['obj_l1']:.3f}",
                            flush=True,
                        )
                planner.eval()

                if cfg.eval_interval:
                    res0 = evaluate_real_mujoco_dualcam(ac_ema, helper, cam, ds, meta, cfg.action_scale, planner=planner, eta_obs=1.0)
                    pct0 = float(np.mean([r["pct"] for r in res0.values()]))
                    print(f"=== S2 ZERO-SHOT DUAL-CAM AUTONOMOUS EVAL (eta=1.0 BEFORE annealing): {pct0:.1f}% ===", flush=True)
                    for cname, r in res0.items():
                        extra = f" hdl={r['handle_deg']:.1f}deg" if r["obj_unit"] == "deg" and not cname.startswith("ajar_walk_") else ""
                        print(f"  {cname:20s}: {r['pct']:5.1f}% ({r['steps']:4d}/{r['total']:4d}) | pelv={r['pelvis_mm']:5.1f}mm | obj={r['obj_err']:5.2f}{r['obj_unit']}{extra}", flush=True)
            elif resume_ck is not None:
                print("[RESUME] Skipping Stage 2 planner pretraining on same-stage resume.", flush=True)

        def _eta_pair(it_now: int) -> tuple[float, float]:
            nonlocal eta_gate_it
            if phase_stage == 1:
                return 0.0, 0.0
            u = float(it_now)
            gate = int(cfg.eta_gate_min_replay)
            if gate > 0:
                if eta_gate_it is None:
                    n_hs = recorder.total_samples if recorder is not None else (plan_buf.size if plan_buf is not None else 0)
                    if n_hs < gate and it_now < int(cfg.eta_gate_max_wait):
                        return 0.0, 0.0
                    eta_gate_it = it_now
                u = float(it_now - eta_gate_it)
            ann = max(1.0, float(cfg.eta_ann_iters))
            e_obs = eta_schedule(u, float(cfg.eta_obs_start_iter), ann)
            e_rew = eta_schedule(u, float(cfg.eta_rew_start_iter), ann)
            if cfg.s2_eta_start > 0.0:
                e_obs = max(e_obs, float(cfg.s2_eta_start))
            return float(e_obs), float(e_rew)

        decay_horizon = max(1, int(cfg.pods_decay_iters) if cfg.pods_decay_iters > 0 else total_iters)

        def _cos(it_now: int, floor: float) -> float:
            if it_now >= decay_horizon:
                return floor
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * it_now / decay_horizon))

        ep_lens_hist: list[float] = []
        ep_fail_hist: list[float] = []
        t_start = time.time()
        B, HZ = cfg.bptt_batch, cfg.horizon
        active_planner = planner if phase_stage == 2 else None

        def imagine(batch):
            q_b, v_b, lk_b = batch["q"], batch["v"], batch["locked"]
            hist_b, dhist_b, fhist_b = batch["hist"], batch["down"], batch.get("forward")
            a_prev_b, a_prev2_b = batch["prev"], batch["prev2"]
            ctrl_prev_b, lag_b = batch["ctrl_prev"], batch["lag"]
            f_b, clip_end_b = batch["frame"], batch["end"]
            pw_b, fric_b, bias_b = batch["params"], batch["friction"], batch["bias"]
            odom_drift_b, odom_delay_b = batch["odom"], batch["odom_delay"]
            ohp_b, ohq_b = batch["odom_hp"], batch["odom_hq"]
            w_b = torch.zeros_like(v_b)
            use_plan_b = batch.get("plan")
            eta_rew_b = batch.get("eta_rew", 0.0)
            bv_prev_b = None
            delta = torch.zeros((HZ, B, ACT_DIM), dtype=torch.float32, device=device, requires_grad=True)
            vec_list, dstack_list, scan_list, cobs_list, a_pi_list, rew_list, dsoft_list = [], [], [], [], [], [], []
            met_acc = {"r_robot": 0.0, "r_obj": 0.0, "r_grip": 0.0, "da_rms": 0.0, "e_pelvis_mm": 0.0,
                       "e_blk_cm": 0.0, "e_brg_cm": 0.0, "e_door_deg": 0.0, "e_handle_deg": 0.0,
                       "hold_ok": 0.0, "hold_n": 0.0, "free_bad": 0.0, "free_n": 0.0}
            cnt_acc = {"blk": 0.0, "brg": 0.0, "door": 0.0, "handle": 0.0}
            noise = torch.zeros((B, ACT_DIM), device=device)

            for t in range(HZ):
                p_est_b, yaw_est_b = estimate_odom_pose(ohp_b, ohq_b, odom_delay_b, odom_drift_b)
                vec_t, dstack_t, cobs_t, pack_t = assemble_dualcam_obs(
                    helper, cam, q_b, v_b, lk_b, hist_b, dhist_b, f_b,
                    noise_scale=obs_noise_scale_eff, planner=active_planner,
                    fwd_hist=fhist_b, use_planner_mask=use_plan_b,
                    odom_pos=p_est_b, odom_yaw=yaw_est_b, obs_noise=obs_noise_eff, contact_traj=cfg.contact_traj,
                )
                dhist_b = torch.cat([dhist_b[:, 1:], pack_t["d_dn"].unsqueeze(1)], dim=1)
                if fhist_b is not None and pack_t["d_fw"] is not None:
                    fhist_b = torch.cat([fhist_b[:, 1:], pack_t["d_fw"].unsqueeze(1)], dim=1)

                with torch.no_grad():
                    z_dn_t, _ = ac.encode_down(dstack_t)
                a_pi_t = ac.act_with_latent(vec_t, z_dn_t)
                a_exec_t = a_pi_t + cfg.imagine_action_noise * torch.randn_like(a_pi_t) if cfg.imagine_action_noise > 0 else a_pi_t
                if cfg.verify and t == 0:
                    noise = (a_exec_t - a_pi_t).detach()
                a_t = a_exec_t + delta[t]

                vec_list.append(vec_t.detach())
                dstack_list.append(dstack_t.detach().half())
                scan_list.append(pack_t["scan_gt"])
                cobs_list.append(cobs_t.detach())
                a_pi_list.append(a_pi_t.detach())

                with torch.no_grad():
                    lk_b = helper.update_latch(q_b.detach(), v_b.detach(), lk_b) & (ds.frame_obj_kind[f_b] == 2)
                pw_step = pw_b.clone()
                pw_step[:, kp0 + latch_id] = torch.where(lk_b, LATCH_KP, 0.0)
                pw_step[:, kv0 + latch_id] = torch.where(lk_b, LATCH_KV, 0.0)

                u_t = helper.action_to_ctrl(a_t, action_scale=cfg.action_scale, enc_bias=bias_b)
                step_out = _exec_step(q_b, v_b, w_b, ctrl_prev_b, u_t, lag_b, fric_b, pw_step, want_contacts=force_reward)
                q_b, v_b, w_b = step_out[:3]
                ctrl_prev_b = u_t
                ohp_b, ohq_b = push_odom_history(ohp_b, ohq_b, q_b[:, 0:3], q_b[:, 3:7])
                f_next = torch.minimum(f_b + 1, clip_end_b)
                rew_t, dsoft_t, _, met_t = helper.compute_reward_and_done(
                    q_b, v_b, lk_b, a_t, a_prev_b, f_next,
                    term_penalty_w=cfg.term_penalty, soft_term_softness=cfg.soft_term_softness,
                    a_prev2=a_prev2_b, bv_prev=bv_prev_b,
                    planned_targets_w=pack_t["plan_pos_w"], planned_mask=pack_t["plan_valid"],
                    eta_rew=eta_rew_b,
                    action_scale=cfg.action_scale,
                    stopgrad_contact_acc=cfg.stopgrad_contact_acc,
                )
                bv_prev_b = met_t["bv_live"]
                if force_reward:
                    r_con, met_con = helper.hand_contact_reward(
                        q_b, v_b, _region_force_vectors(step_out[3].detach()), f_next
                    )
                    rew_t = rew_t + helper.dt * cfg.hand_contact_reward * r_con
                    for key, val in met_con.items():
                        met_acc[key] += val
                rew_list.append(rew_t)
                dsoft_list.append(dsoft_t)
                a_prev2_b = a_prev_b
                a_prev_b = a_t
                hist_b = torch.cat([
                    hist_b[:, 1:],
                    helper.proprio_step(q_b, v_b, a_prev_b, bias_b, obs_noise=obs_noise_eff).unsqueeze(1),
                ], dim=1)
                f_b = f_next

                with torch.no_grad():
                    for key in ("r_robot", "r_obj", "r_grip", "da_rms", "e_pelvis_mm"):
                        met_acc[key] += met_t[key].mean()
                    for kind in cnt_acc:
                        mask = met_t["m_" + kind]
                        cnt_acc[kind] += mask.sum()
                        unit = "deg" if kind in ("door", "handle") else "cm"
                        key = f"e_{kind}_{unit}"
                        met_acc[key] += (met_t[key] * mask).sum()

            p_est_H, yaw_est_H = estimate_odom_pose(ohp_b, ohq_b, odom_delay_b, odom_drift_b)
            _, _, cobs_H, _ = assemble_dualcam_obs(
                helper, cam, q_b, v_b, lk_b, hist_b, dhist_b, f_b,
                noise_scale=0.0, planner=active_planner, fwd_hist=fhist_b,
                use_planner_mask=use_plan_b, odom_pos=p_est_H, odom_yaw=yaw_est_H,
                obs_noise={"contact_targets": 0.0, "goal_command": 0.0}, contact_traj=cfg.contact_traj,
            )
            r_mat = torch.stack(rew_list, dim=0)
            d_mat = torch.stack(dsoft_list, dim=0)
            alive = torch.stack(list(itertools.accumulate((1.0 - d_mat).unbind(), torch.mul)))
            c_t = torch.cat([torch.ones((1, B), device=device), alive[:-1]], dim=0)
            cT = alive[-1]
            disc = (cfg.gamma ** torch.arange(HZ, device=device, dtype=torch.float32)).unsqueeze(-1)
            v_H = _value_bound(ac.value(cobs_H))
            J = (disc * c_t * r_mat).sum(dim=0) + (cfg.gamma ** HZ) * cT * v_H
            loss = -J.mean()

            grad_a = torch.autograd.grad(loss, delta)[0]
            return {
                "grad": grad_a, "J": J.detach(), "survival": cT.detach(), "alive": c_t.detach(),
                "reward": r_mat.detach(), "done": d_mat.detach(), "metrics": met_acc,
                "vec": torch.stack(vec_list), "depth": torch.stack(dstack_list),
                "scan": torch.stack(scan_list).detach(), "actions": torch.stack(a_pi_list),
                "critic": torch.stack([*cobs_list, cobs_H.detach()]),
                "counts": cnt_acc,
                **({"noise": noise} if cfg.verify else {}),
            }

        force_reward = phase_stage == 1 and cfg.hand_contact_reward > 0.0
        if force_reward and (not has_contacts or con_substeps != 1):
            raise RuntimeError("hand_contact_reward needs an artifact with last-substep contact forces.")
        rollout = CapturedUpdate(imagine) if cfg.use_cuda_graph else imagine
        checked = False
        timings = []

        for it in range(start_it + 1, total_iters + 1):
            start = time.perf_counter()
            eta_obs, eta_rew = _eta_pair(it)
            if cfg.contact_traj:
                fade = (it - freeze_until) / max(1, cfg.obj_fade_iters)
                ac.obj_gate.fill_(min(1.0, max(0.0, 1.0 - fade)))

            # 1. Collection (validate/reset non-finite envs BEFORE ring insert!)
            with torch.no_grad():
                fin_state = torch.isfinite(q_env).all(-1) & torch.isfinite(v_env).all(-1) & torch.isfinite(hist_env).all(dim=(1, 2))
                if not fin_state.all():
                    bad_s = (~fin_state).nonzero(as_tuple=False).squeeze(-1)
                    if recorder is not None:
                        recorder.discard(bad_s)
                    reset_envs(bad_s, with_fwd=(phase_stage == 2))

                if active_planner is not None:
                    active_planner.eval()
                p_est_c, yaw_est_c = estimate_odom_pose(odom_hp_env, odom_hq_env, odom_delay_env, odom_drift_env)
                vec_c, dstack_c, cobs_c, pack_c = assemble_dualcam_obs(
                    helper, cam, q_env, v_env, lk_env, hist_env, dhist_env, frame_env,
                    noise_scale=obs_noise_scale_eff, planner=active_planner,
                    fwd_hist=fhist_env if phase_stage == 2 else None, eta_obs=eta_obs,
                    render_forward=(phase_stage == 2), odom_pos=p_est_c, odom_yaw=yaw_est_c,
                    obs_noise=obs_noise_eff, contact_traj=cfg.contact_traj,
                )
                fin_obs = torch.isfinite(vec_c).all(-1) & torch.isfinite(cobs_c).all(-1)
                if not fin_obs.all():
                    bad_o = (~fin_obs).nonzero(as_tuple=False).squeeze(-1)
                    if recorder is not None:
                        recorder.discard(bad_o)
                    reset_envs(bad_o, with_fwd=(phase_stage == 2))
                    p_est_c, yaw_est_c = estimate_odom_pose(odom_hp_env, odom_hq_env, odom_delay_env, odom_drift_env)
                    vec_c, dstack_c, cobs_c, pack_c = assemble_dualcam_obs(
                        helper, cam, q_env, v_env, lk_env, hist_env, dhist_env, frame_env,
                        noise_scale=obs_noise_scale_eff, planner=active_planner,
                        fwd_hist=fhist_env if phase_stage == 2 else None, eta_obs=eta_obs,
                        render_forward=(phase_stage == 2), odom_pos=p_est_c, odom_yaw=yaw_est_c,
                        obs_noise=obs_noise_eff, contact_traj=cfg.contact_traj,
                    )

                buf_q[buf_ptr].copy_(q_env)
                buf_v[buf_ptr].copy_(v_env)
                buf_lk[buf_ptr].copy_(lk_env)
                buf_hist[buf_ptr].copy_(hist_env)
                buf_dhist[buf_ptr].copy_(dhist_env.half())
                if phase_stage == 2 and buf_fhist is not None:
                    buf_fhist[buf_ptr].copy_(fhist_env.half())
                buf_ap[buf_ptr].copy_(a_prev_env)
                buf_ap2[buf_ptr].copy_(a_prev2_env)
                buf_cp[buf_ptr].copy_(ctrl_prev_env)
                buf_lag[buf_ptr].copy_(lag_env)
                buf_f[buf_ptr].copy_(frame_env)
                buf_pw[buf_ptr].copy_(pw_env)
                buf_fr[buf_ptr].copy_(fric_env)
                buf_bs[buf_ptr].copy_(bias_env)
                buf_od[buf_ptr].copy_(odom_drift_env)
                buf_odly[buf_ptr].copy_(odom_delay_env)
                buf_ohp[buf_ptr].copy_(odom_hp_env)
                buf_ohq[buf_ptr].copy_(odom_hq_env)
                buf_ptr = (buf_ptr + 1) % buf_cap
                buf_len = min(buf_len + 1, buf_cap)

                if phase_stage == 1 and it <= 3000:
                    ac.vec_norm.update(vec_c)
                ac.critic_norm.update(cobs_c)

                dhist_env = torch.cat([dhist_env[:, 1:], pack_c["d_dn"].unsqueeze(1)], dim=1)
                if phase_stage == 2 and pack_c["d_fw"] is not None:
                    fhist_env = torch.cat([fhist_env[:, 1:], pack_c["d_fw"].unsqueeze(1)], dim=1)

                p_pelv_0, _R_pelv_0, p_torso_0, R_torso_0, _ = cam._torso_and_objs(q_env)
                a_pi = ac.act(vec_c, dstack_c)
                a_exec = a_pi + cfg.action_noise * torch.randn_like(a_pi)
                u_exec = helper.action_to_ctrl(a_exec, action_scale=cfg.action_scale, enc_bias=bias_env)
                lk_env = helper.update_latch(q_env, v_env, lk_env) & (ds.frame_obj_kind[frame_env] == 2)
                pw_env[:, kp0 + latch_id] = torch.where(lk_env, LATCH_KP, 0.0)
                pw_env[:, kv0 + latch_id] = torch.where(lk_env, LATCH_KV, 0.0)
                step_out = _exec_step(
                    q_env, v_env, w_env, ctrl_prev_env, u_exec, lag_env, fric_env, pw_env,
                    want_contacts=(phase_stage == 2 and recorder is not None),
                )
                if phase_stage == 2 and recorder is not None and has_contacts:
                    q_env, v_env, w_env, raw_con = step_out
                else:
                    q_env, v_env, w_env = step_out
                    raw_con = None
                ctrl_prev_env = u_exec
                odom_hp_env, odom_hq_env = push_odom_history(odom_hp_env, odom_hq_env, q_env[:, 0:3], q_env[:, 3:7])

                ep_len_env += 1
                frame_env = frame_env + 1
                cid = ds.frame_clip_id[(frame_env - 1).clamp(max=ds.total_frames - 1)]
                clip_start = ds.clip_starts[cid]
                clip_len = ds.clip_lengths[cid].clamp(min=2)
                clip_end = clip_start + clip_len - 1
                phase_now = ((frame_env - clip_start).float() / (clip_len - 1).float()).clamp(0.0, 1.0)
                timeout = frame_env >= clip_end
                rew_c, _, failed, _ = helper.compute_reward_and_done(
                    q_env, v_env, lk_env, a_exec, a_prev_env, torch.minimum(frame_env, clip_end),
                    term_penalty_w=cfg.term_penalty, soft_term_softness=cfg.soft_term_softness,
                    action_scale=cfg.action_scale,
                )
                f_prev_local = (frame_env - 1 - clip_start).clamp(min=0)
                f_next_local = (torch.minimum(frame_env, clip_end) - clip_start).clamp(min=0)
                sampler.record(
                    cid,
                    f_prev_local,
                    f_next_local,
                    rew_c,
                    failed & ~timeout,
                    timeout,
                    torch.zeros_like(timeout),
                )

                a_prev2_env = a_prev_env
                a_prev_env = a_exec
                hist_env = torch.cat([
                    hist_env[:, 1:],
                    helper.proprio_step(q_env, v_env, a_prev_env, bias_env, obs_noise=obs_noise_eff).unsqueeze(1),
                ], dim=1)

                if phase_stage == 2 and recorder is not None and pack_c["d_fw"] is not None:
                    # Exact stage2.py:14-27 contract: obs/depth/camera pose at pre-step s0,
                    # executed contact forces & body geometry at post-step s1.
                    _, R1, _, _, _, _, bp1, bR1, _, _ = helper.extract_robot_fk(q_env, v_env)
                    fg1 = helper.finger_pad_positions(bp1, bR1, q_env[:, helper.finger_q_idx])
                    reg_pos_w = torch.cat((bp1, fg1), dim=1)
                    reg_force = _extract_region_forces(raw_con) if raw_con is not None else torch.zeros((N, NUM_REGIONS), device=device)
                    grip_cmd = 0.044 * (1.0 + torch.tanh(a_exec[:, 29:31]))
                    recorder.step(
                        proprio=pack_c["proprio"],
                        task_goal=pack_c["task_goal"],
                        fwd_depth=pack_c["d_fw"],
                        down_depth=pack_c["d_dn"],
                        torso_rel=p_torso_0 - p_pelv_0,
                        torso_R=R_torso_0,
                        odom_yaw=_heading(_R_pelv_0),
                        obj_state=pack_c["obj_state_gt"],
                        contact_force=reg_force,
                        region_pos_w=reg_pos_w,
                        base_pos_w=q_env[:, 0:3],
                        base_yaw=_heading(R1),
                        grip_cmd=grip_cmd,
                        phase=phase_now,
                    )

                done = failed | timeout
                if done.any():
                    d_ids = done.nonzero(as_tuple=False).squeeze(-1)
                    if phase_stage == 2 and recorder is not None and plan_buf is not None:
                        recorder.finish(d_ids, failed[d_ids], plan_buf, cam=cam)
                    ep_lens_hist.extend(ep_len_env[d_ids].float().cpu().tolist())
                    ep_fail_hist.extend(failed[d_ids].float().cpu().tolist())
                    if len(ep_lens_hist) > 2000:
                        ep_lens_hist = ep_lens_hist[-2000:]
                        ep_fail_hist = ep_fail_hist[-2000:]
                    reset_envs(d_ids, with_fwd=(phase_stage == 2))

            # 2. Online Dual-Camera Planner update in Stage 2 (strictly on successful-episode hindsight + pretrain replay)
            pmet = None
            min_rep = max(max(1, int(cfg.planner_batch) // max(1, int(cfg.planner_grad_accum))), int(cfg.planner_min_replay))
            if phase_stage == 2 and plan_buf is not None and plan_buf.size >= min_rep:
                planner.train()
                for _ in range(cfg.planner_updates_per_iter):
                    pmet = update_planner(plan_buf)
                planner.eval()

            # 3. NablaMimic Closed-Loop PODS BPTT
            s_t = torch.randint(0, buf_len, (B,), device=device)
            s_e = torch.randint(0, N, (B,), device=device)
            frames = buf_f[s_t, s_e]
            cid = ds.frame_clip_id[frames]
            batch = {
                "q": buf_q[s_t, s_e], "v": buf_v[s_t, s_e], "locked": buf_lk[s_t, s_e],
                "hist": buf_hist[s_t, s_e], "down": buf_dhist[s_t, s_e].float(),
                "prev": buf_ap[s_t, s_e], "prev2": buf_ap2[s_t, s_e],
                "ctrl_prev": buf_cp[s_t, s_e], "lag": buf_lag[s_t, s_e],
                "frame": frames, "end": ds.clip_starts[cid] + ds.clip_lengths[cid] - 1,
                "params": buf_pw[s_t, s_e], "friction": buf_fr[s_t, s_e], "bias": buf_bs[s_t, s_e],
                "odom": buf_od[s_t, s_e], "odom_delay": buf_odly[s_t, s_e],
                "odom_hp": buf_ohp[s_t, s_e], "odom_hq": buf_ohq[s_t, s_e],
            }
            if phase_stage == 2:
                batch["forward"] = buf_fhist[s_t, s_e].float()
                batch["plan"] = torch.rand((B,), device=device) < eta_obs
                batch["eta_rew"] = torch.full((), eta_rew, device=device)

            ac.requires_grad_(False)
            try:
                if cfg.verify and cfg.use_cuda_graph and rollout.graph is not None and not checked:
                    state = torch.cuda.get_rng_state()
                    eager = imagine(batch)
                    torch.cuda.set_rng_state(state)
                    graph = rollout(batch)
                    error = (graph["grad"] - eager["grad"]).abs().max().item()
                    assert error < 1e-5 and graph["grad"].norm() > 0, error
                    keys = ("noise", "vec", "depth")
                    before = [graph[k].clone() for k in keys]
                    replay = rollout(batch)
                    changes = [float((replay[k] - x).float().std()) for k, x in zip(keys, before, strict=True)]
                    assert min(changes) > 0
                    print("graph gradient max error", error, "noise deltas", changes, flush=True)
                    del eager, before
                    checked = True
                out = rollout(batch)
            finally:
                ac.requires_grad_(True)
            grad_a, J, cT, c_t = out["grad"], out["J"], out["survival"], out["alive"]
            r_mat, d_mat, met_acc = out["reward"], out["done"], out["metrics"]
            vec_all, dstack_all, a_pi_all = out["vec"], out["depth"], out["actions"]
            scan_gt_all, cnt_acc = out["scan"], out["counts"]

            gn = torch.zeros((), device=device)
            if it > freeze_until:
                step_rms = cfg.pods_step_rms * _cos(it, cfg.pods_step_floor)
                lr_now = cfg.pods_lr * _cos(it, 0.1)
                for pg in opt_pods.param_groups:
                    pg["lr"] = lr_now

                tgt_all, w_rows, _ = pods_compute_targets(
                    grad_a=grad_a, a_pi=a_pi_all, act_scale=scale_vec,
                    kappa=cfg.pods_clip, step_rms=step_rms, action_bound=0.0,
                    row_weight=c_t.detach(), max_delta_rad=cfg.pods_max_rad,
                )
                v_flat = vec_all.reshape(-1, ac.vec_dim)
                ds_flat = dstack_all.reshape(-1, 3, DOWN_H, DOWN_W)
                sg_flat = scan_gt_all.reshape(-1, SCAN_DIM)
                y_flat = tgt_all.reshape(-1, ACT_DIM)
                w_flat = w_rows.reshape(-1)
                v_flat, y_flat, w_flat = finite_pods_rows(v_flat, y_flat, w_flat)
                ds_ok = torch.isfinite(ds_flat).all(dim=(1, 2, 3)) & torch.isfinite(sg_flat).all(dim=-1)
                ds_flat = torch.where(ds_ok[:, None, None, None], ds_flat, torch.zeros_like(ds_flat))
                sg_flat = torch.where(ds_ok[:, None], sg_flat, torch.zeros_like(sg_flat))
                w_flat = torch.where(ds_ok, w_flat, torch.zeros_like(w_flat))
                n_tot = v_flat.shape[0]
                mb_n = min(max(1, int(cfg.pods_batch)), n_tot)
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

            # Critic update (with finite-row sanitation matching nabla_runner.py)
            with torch.no_grad():
                cobs_seq = out["critic"]
                V_seq = _value_bound(ac.value(cobs_seq.reshape(-1, ac.critic_dim))).view(HZ + 1, B)
                targets = lambda_return_targets(r_mat.detach(), d_mat.detach(), V_seq, cfg.gamma, cfg.lam).clamp(-cfg.v_max, cfg.v_max)
                cobs_seq, targets, w_crit, _n_bad = finite_critic_batch(cobs_seq, targets, c_t.detach())
                Xf = cobs_seq[:-1].reshape(-1, ac.critic_dim)
                Yf = targets.reshape(-1)
                Wf = w_crit.reshape(-1)

            v_loss_val = torch.zeros((), device=device)
            gn_v = torch.zeros((), device=device)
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

            with torch.no_grad():
                ema_tau = 1.0 if (phase_stage == 1 and it <= 50) else cfg.actor_ema
                for pt, ps in zip(ac_ema.parameters(), ac.parameters()):
                    pt.data.mul_(1.0 - ema_tau).add_(ps.data, alpha=ema_tau)
                for bt, bs in zip(ac_ema.buffers(), ac.buffers()):
                    bt.copy_(bs)

            if cfg.verify:
                values = [x for x in out.values() if torch.is_tensor(x)]
                values.extend([q_env, v_env, v_loss_val, gn, gn_v])
                assert torch.stack([x.isfinite().all() for x in values]).all()
                if it > 5:
                    timings.append(time.perf_counter() - start)
            if it % cfg.log_interval == 0 or it == start_it + 1:
                its = max(1, it - start_it) / max(time.time() - t_start, 1e-3)
                ep_l = float(np.mean(ep_lens_hist)) if ep_lens_hist else 0.0
                ep_f = float(np.mean(ep_fail_hist)) if ep_fail_hist else 1.0
                blk_cm = met_acc["e_blk_cm"] / max(cnt_acc["blk"], 1.0)
                brg_cm = met_acc["e_brg_cm"] / max(cnt_acc["brg"], 1.0)
                door_deg = met_acc["e_door_deg"] / max(cnt_acc["door"], 1.0)
                hdl_deg = met_acc["e_handle_deg"] / max(cnt_acc["handle"], 1.0)
                hstr = f" hs={recorder.kept_episodes}/{recorder.dropped_episodes}({recorder.total_samples})" if recorder is not None else ""
                pstr = f" | eta_o={eta_obs:.2f} eta_r={eta_rew:.2f} pl_pos={pmet['pos_cm']:.1f}cm pl_obj={pmet['obj_l1']:.3f}{hstr}" if pmet else (f" | eta_o={eta_obs:.2f} eta_r={eta_rew:.2f}{hstr}" if phase_stage == 2 else "")
                if force_reward:
                    pstr += (f" | hold={met_acc['hold_ok'] / max(met_acc['hold_n'], 1.0):.2f} "
                             f"free_touch={met_acc['free_bad'] / max(met_acc['free_n'], 1.0):.3f}")
                if cfg.contact_traj:
                    pstr += f" obj_gate={ac.obj_gate.item():.2f}"
                fstr = " [ACTOR FROZEN]" if it <= freeze_until else ""
                print(
                    f"[DUAL-S{phase_stage}] it={it:5d}/{total_iters} ({its:.2f} it/s){fstr} | "
                    f"J={J.mean().item():6.2f} surv={cT.mean().item():.3f} da={met_acc['da_rms']/HZ:.3f} | "
                    f"pelv={met_acc['e_pelvis_mm']/HZ:4.1f}mm blk={blk_cm:4.1f}cm brg={brg_cm:4.1f}cm door={door_deg:4.1f}deg hdl={hdl_deg:4.1f}deg | "
                    f"ep={ep_l:5.1f} fail={ep_f:.2f} vl={v_loss_val:.3f}{pstr}",
                    flush=True,
                )

            if it % cfg.save_interval == 0 or it == total_iters:
                ck_p = phase_dir / f"model_{it}.pt"
                torch.save(
                    {
                        "format_version": CKPT_FORMAT_VERSION,
                        "stage": phase_stage,
                        "has_planner": phase_stage == 2,
                        "it": it,
                        "iteration": it,
                        "eta_gate_it": eta_gate_it,
                        "freeze_until": freeze_until,
                        "total_hindsight_samples": recorder.total_samples if recorder is not None else 0,
                        "cfg": asdict(cfg),
                        "ac": ac.state_dict(),
                        "ac_ema": ac_ema.state_dict(),
                        "planner": planner.state_dict(),
                        "opt_pods": opt_pods.state_dict(),
                        "opt_critic": opt_critic.state_dict(),
                        "opt_planner": opt_planner.state_dict(),
                        "return_bins": sampler.state_dict(),
                        "meta_path": str(meta_path),
                    },
                    ck_p,
                )
                print(f"[SAVE] {ck_p}", flush=True)

            if cfg.eval_interval and (it % cfg.eval_interval == 0 or it == total_iters):
                eval_eta = 0.0 if phase_stage == 1 else 1.0
                eval_pl = planner if phase_stage == 2 else None
                res_raw = evaluate_real_mujoco_dualcam(ac, helper, cam, ds, meta, cfg.action_scale, planner=eval_pl, eta_obs=eval_eta)
                res_ema = evaluate_real_mujoco_dualcam(ac_ema, helper, cam, ds, meta, cfg.action_scale, planner=eval_pl, eta_obs=eval_eta)
                pct_raw = float(np.mean([r["pct"] for r in res_raw.values()]))
                pct_ema = float(np.mean([r["pct"] for r in res_ema.values()]))
                use_ema = pct_ema >= pct_raw
                res = res_ema if use_ema else res_raw
                mean_pct = max(pct_raw, pct_ema)
                tag = "EMA" if use_ema else "RAW"
                lbl = "S1-DOWN48" if phase_stage == 1 else "S2-DUALCAM-AUTONOMOUS(eta=1.0)"
                print(
                    f"=== REAL MUJOCO {lbl} EVAL @ it={it} ({tag}: {mean_pct:.1f}% | raw={pct_raw:.1f}% ema={pct_ema:.1f}%) ===",
                    flush=True,
                )
                for cname, r in res.items():
                    extra = f" hdl={r['handle_deg']:.1f}deg" if r["obj_unit"] == "deg" and not cname.startswith("ajar_walk_") else ""
                    print(
                        f"  {cname:20s}: {r['pct']:5.1f}% ({r['steps']:4d}/{r['total']:4d}) | "
                        f"pelv={r['pelvis_mm']:5.1f}mm | obj={r['obj_err']:5.2f}{r['obj_unit']}{extra}",
                        flush=True,
                    )
                if mean_pct >= best_pct:
                    best_pct = mean_pct
                    torch.save(
                        {
                            "format_version": CKPT_FORMAT_VERSION,
                            "stage": phase_stage,
                            "has_planner": phase_stage == 2,
                            "it": it,
                            "iteration": it,
                            "best_pct": best_pct,
                            "best_tag": tag,
                            "eta_gate_it": eta_gate_it,
                            "freeze_until": freeze_until,
                            "total_hindsight_samples": recorder.total_samples if recorder is not None else 0,
                            "cfg": asdict(cfg),
                            "ac": ac_ema.state_dict() if use_ema else ac.state_dict(),
                            "ac_raw": ac.state_dict(),
                            "ac_ema": ac_ema.state_dict(),
                            "planner": planner.state_dict(),
                            "opt_pods": opt_pods.state_dict(),
                            "opt_critic": opt_critic.state_dict(),
                            "opt_planner": opt_planner.state_dict(),
                            "return_bins": sampler.state_dict(),
                            "meta_path": str(meta_path),
                        },
                        best_path,
                    )
                    print(f"[BEST DUAL-S{phase_stage}] {best_path} ({tag} {best_pct:.1f}%)", flush=True)

        if cfg.verify:
            assert checked or not cfg.use_cuda_graph
            if timings:
                print(f"steady {1/np.mean(timings):.3f} it/s, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
        return best_path if cfg.eval_interval else ck_p

    if cfg.stage == 1:
        best_s1 = _run_phase(1, cfg.s1_iters)
        if cfg.auto_stage2:
            ck1 = torch.load(best_s1, map_location=device, weights_only=False)
            ac.load_state_dict(ck1["ac"])
            ac_ema.load_state_dict(ck1["ac"])
            resume_ck = None
            cross_stage_loaded = True
            _run_phase(2, cfg.s2_iters)
    else:
        _run_phase(2, cfg.s2_iters)

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default=DualCamConfig.dataset)
    p.add_argument("--run-name", default="arx_dualcam_s1s2_v1")
    p.add_argument("--log-root", default="logs/instinct_rl/g1AcpArxDualCamV1")
    p.add_argument("--stage", type=int, choices=(1, 2), default=1)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--no-auto-stage2", action="store_true")
    p.add_argument("--load-stage1", default="")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--bptt-batch", type=int, default=1024)
    p.add_argument("--s1-iters", type=int, default=4000)
    p.add_argument("--s2-pretrain-collect-steps", type=int, default=40)
    p.add_argument("--planner-buffer-cap", type=int, default=DualCamConfig.planner_buffer_cap)
    p.add_argument("--s2-pretrain-steps", type=int, default=1500)
    p.add_argument("--s2-iters", type=int, default=4000)
    p.add_argument("--s2-eta-start", type=float, default=0.0)
    p.add_argument("--s2-eta-warmup-iters", type=int, default=1500)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    for flag in ("islands", "use-compile", "use-cuda-graph", "use-bf16"):
        p.add_argument(f"--{flag}", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    cfg = DualCamConfig(
        dataset=args.dataset,
        islands=args.islands,
        use_compile=args.use_compile,
        use_cuda_graph=args.use_cuda_graph,
        use_bf16=args.use_bf16,
        run_name=args.run_name,
        log_root=args.log_root,
        stage=args.stage,
        auto_stage2=not args.no_auto_stage2,
        verify=args.verify,
        load_stage1=args.load_stage1,
        num_envs=args.num_envs,
        bptt_batch=args.bptt_batch,
        s1_iters=args.s1_iters,
        s2_pretrain_collect_steps=args.s2_pretrain_collect_steps,
        s2_pretrain_steps=args.s2_pretrain_steps,
        s2_iters=args.s2_iters,
        planner_buffer_cap=args.planner_buffer_cap,
        s2_eta_start=args.s2_eta_start,
        s2_eta_warmup_iters=args.s2_eta_warmup_iters,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
        seed=args.seed,
    )
    run_dualcam_training(cfg)


if __name__ == "__main__":
    main()
