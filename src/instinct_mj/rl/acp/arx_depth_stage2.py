"""Forward-Looking High-Res (60x80, pitch=22 deg) Depth-Driven Dynamic Interactive ACP Stage 2.

Uses NablaEngine's fused CUDA raycaster (`SceneRays`, ~2.2 ms for 1024 envs x 60x80 rays!) to render
real-time depth of BOTH the static terrain (15 boxes) AND all 6 live dynamic objects (movable block,
movable bridge plank, hinged door leaf, handle stem, front lever, back lever) from a forward-tilted
RealSense D435i camera mounted on `torso_link` (pitch=22 deg downward, fovx=95 deg, fovy=65 deg).

At autonomous deployment (`eta_obs = 1.0`), the robot receives ZERO privileged state:
  * NO ground-truth heightmap (`scan` is predicted from the 60x80 depth camera!)
  * NO ground-truth dynamic object pose/size/handles/door/lock (`obj_obs[:40]` is predicted from 60x80 depth!)
  * NO reference contact labels or gripper commands (`contact_cond_67` is predicted by the 300-token
    3D Depth Attention Contact Planner!)
Only: 60x80 forward depth history (3 strided frames: t, t-6, t-15) + proprioception + coarse task goal!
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
import torch.nn.functional as F
from torch import nn

from instinct_mj.rl.acp.arx_dynamic_scene import (
    DOOR_RELOCK_RAD,
    HANDLE_RELOCK_RAD,
    HANDLE_UNLOCK_RAD,
    LATCH_KP,
    LATCH_KV,
    TILE_ORIGINS,
    ArxDynamicDataset,
    build_or_load_arx_dynamic_nabla,
    load_arx_dynamic_dataset,
    make_eval_mj_model,
    make_nabla_terrain,
)
from instinct_mj.rl.acp.arx_dynamic_stage2 import (
    ACT_DIM,
    ACTOR_OBS_DIM,
    CRITIC_OBS_DIM,
    GOAL_DIM,
    NUM_REGIONS,
    PROPRIO_FLAT_DIM,
    PROPRIO_HIST,
    PROPRIO_STEP_DIM,
    SCAN_DIM,
    ActorCritic,
    GenericArxEnvHelper,
    RunningNorm,
    _heading,
)
from instinct_mj.rl.acp.kinematics import ACPKinematics
from instinct_mj.rl.acp.runner import lambda_return_targets
from instinct_mj.rl.nablamimic.ops import pods_compute_targets
from instinct_mj.rl.supermimic.rotations import mm, mv, quat_to_mat, yaw_mat

_NABLA_RUNTIME = "/home/duanxin/Xyk/Project-Instinct/nabla_runtime"
if _NABLA_RUNTIME not in sys.path and Path(_NABLA_RUNTIME).exists():
    sys.path.insert(0, _NABLA_RUNTIME)

# Forward-looking high-res depth camera geometry (mounted on torso_link)
DEPTH_H = 60
DEPTH_W = 80
DEPTH_MAX = 3.0
DEPTH_MIN = 0.05
DEPTH_FOVX_DEG = 95.0
DEPTH_FOVY_DEG = 65.0
DEPTH_PITCH_DEG = 22.0  # Forward-tilted: covers -54.5 deg (feet/ground) to +10.5 deg (door/handle/frame)!
CAM_OFFSET_TORSO = (0.05, 0.015, 0.44)  # RealSense D435i head mount in torso_link frame

# 3 strided depth frames: [t, t-6 (0.12s), t-15 (0.30s)] -> instantaneous motion & brief turn-around memory!
# Callers pass the current frame `t` separately and index into the oldest-first *previous-frame* ring [t-16 .. t-1]:
# index 15 = t-1, index 10 = t-6, index 1 = t-15.
DEPTH_HIST_LEN = 16
DEPTH_HIST_TAPS = (15, 10, 1)
OBJ_STATE_DIM = 40  # first 40 dims of GENERIC_OBJ_DIM (46) are live object state; last 6 are deployable task goal!
OBJ_GOAL_DIM = 6
TASK_GOAL_DIM = GOAL_DIM + OBJ_GOAL_DIM  # 9 (pelvis lookahead 3 + coarse object task goal 6)


class ForwardDepthCameraGPU:
    """Real-time 60x80 forward-looking depth camera powered by NablaEngine CUDA SceneRays (~2.2 ms / 1024 envs)."""

    def __init__(self, meta: dict, ds: ArxDynamicDataset, device: torch.device | str = "cuda"):
        if Path("/usr/local/cuda-12.6/bin").exists() and "/usr/local/cuda-12.6/bin" not in os.environ.get("PATH", ""):
            os.environ["PATH"] = "/usr/local/cuda-12.6/bin:" + os.environ.get("PATH", "")
        from nablaengine.sensors.torch_rays import SceneRays

        from instinct_mj.assets.acp_g1 import write_acp_g1_mjcf

        self.device = torch.device(device)
        self.sr = SceneRays(device=str(self.device), terrain=make_nabla_terrain(), cell=1.0)

        # Lightweight FK for torso_link pose (exact through waist yaw/roll/pitch!)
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
        self.door_qadr = int(meta["door_qadr"])
        self.handle_qadr = int(meta["handle_qadr"])

        self.cam_off_torso = torch.tensor(CAM_OFFSET_TORSO, dtype=torch.float32, device=self.device)
        self.tile3_origin = torch.tensor(TILE_ORIGINS[3], dtype=torch.float32, device=self.device)
        self.door_leaf_local = torch.tensor([0.0, -0.507, 1.05], dtype=torch.float32, device=self.device)
        self.stem_local = torch.tensor([0.0, -0.9, 0.98], dtype=torch.float32, device=self.device)

        # Precompute unit pinhole ray directions in torso_link frame (H*W, 3)
        ty = math.tan(math.radians(DEPTH_FOVX_DEG) / 2.0)
        tz = math.tan(math.radians(DEPTH_FOVY_DEG) / 2.0)
        ys = np.linspace(ty, -ty, DEPTH_W, dtype=np.float32)
        zs = np.linspace(tz, -tz, DEPTH_H, dtype=np.float32)
        yy, zz = np.meshgrid(ys, zs)  # (H, W)
        dirs = np.stack([np.ones_like(yy), yy, zz], axis=-1).reshape(-1, 3)
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        c, s = math.cos(math.radians(DEPTH_PITCH_DEG)), math.sin(math.radians(DEPTH_PITCH_DEG))
        R_pitch = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
        self.dirs_torso = torch.tensor(dirs @ R_pitch.T, dtype=torch.float32, device=self.device).contiguous()
        self.ray_off = torch.zeros((DEPTH_H * DEPTH_W, 3), dtype=torch.float32, device=self.device)

        # Precompute half-sizes for the 6 live dynamic boxes
        self.sz_wood = torch.tensor([0.26, 0.35, 0.11], dtype=torch.float32, device=self.device)
        self.sz_plank = torch.tensor([0.27, 0.16, 0.026], dtype=torch.float32, device=self.device)
        self.sz_leaf = torch.tensor([0.019, 0.507, 1.04], dtype=torch.float32, device=self.device)
        self.sz_stem = torch.tensor([0.105, 0.019, 0.019], dtype=torch.float32, device=self.device)
        self.sz_lever = torch.tensor([0.017, 0.085, 0.017], dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def pack_dynamic_objects(self, qpos: torch.Tensor) -> torch.Tensor:
        """Pack all 6 live dynamic objects (block, bridge, door_leaf, stem, lever_front, lever_back) -> (B, 6, 15)."""
        B = qpos.shape[0]
        dev = qpos.device
        objs = torch.empty((B, 6, 15), dtype=torch.float32, device=dev)

        # 0: wooden block
        objs[:, 0, 0:3] = qpos[:, self.block_qadr : self.block_qadr + 3]
        objs[:, 0, 3:12] = quat_to_mat(qpos[:, self.block_qadr + 3 : self.block_qadr + 7]).reshape(B, 9)
        objs[:, 0, 12:15] = self.sz_wood

        # 1: bridge plank
        objs[:, 1, 0:3] = qpos[:, self.bridge_qadr : self.bridge_qadr + 3]
        objs[:, 1, 3:12] = quat_to_mat(qpos[:, self.bridge_qadr + 3 : self.bridge_qadr + 7]).reshape(B, 9)
        objs[:, 1, 12:15] = self.sz_plank

        # 2..5: hinged door leaf + stem + front/back spring levers
        d_q = qpos[:, self.door_qadr]
        h_q = qpos[:, self.handle_qadr]
        c, s = torch.cos(d_q), torch.sin(d_q)
        z0, o1 = torch.zeros_like(c), torch.ones_like(c)
        R_door = torch.stack(
            [
                torch.stack([c, s, z0], dim=-1),
                torch.stack([-s, c, z0], dim=-1),
                torch.stack([z0, z0, o1], dim=-1),
            ],
            dim=-2,
        )  # (B, 3, 3)
        R_door_flat = R_door.reshape(B, 9)
        t3 = self.tile3_origin.unsqueeze(0)

        objs[:, 2, 0:3] = t3 + mv(R_door, self.door_leaf_local.unsqueeze(0).expand(B, -1))
        objs[:, 2, 3:12] = R_door_flat
        objs[:, 2, 12:15] = self.sz_leaf

        objs[:, 3, 0:3] = t3 + mv(R_door, self.stem_local.unsqueeze(0).expand(B, -1))
        objs[:, 3, 3:12] = R_door_flat
        objs[:, 3, 12:15] = self.sz_stem

        # Handle rotation around -X by h_q
        ch, sh = torch.cos(h_q), torch.sin(h_q)
        R_hx = torch.stack(
            [
                torch.stack([o1, z0, z0], dim=-1),
                torch.stack([z0, ch, sh], dim=-1),
                torch.stack([z0, -sh, ch], dim=-1),
            ],
            dim=-2,
        )
        R_hdl_flat = mm(R_door, R_hx).reshape(B, 9)
        hl_y = -0.9 + 0.085 * ch
        hl_z = 0.98 - 0.085 * sh
        hl_f = torch.stack([torch.full_like(c, 0.105), hl_y, hl_z], dim=-1)
        hl_b = torch.stack([torch.full_like(c, -0.105), hl_y, hl_z], dim=-1)

        objs[:, 4, 0:3] = t3 + mv(R_door, hl_f)
        objs[:, 4, 3:12] = R_hdl_flat
        objs[:, 4, 12:15] = self.sz_lever

        objs[:, 5, 0:3] = t3 + mv(R_door, hl_b)
        objs[:, 5, 3:12] = R_hdl_flat
        objs[:, 5, 12:15] = self.sz_lever
        return objs

    @torch.no_grad()
    def render_depth_and_pts(
        self,
        qpos: torch.Tensor,
        noise_scale: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Render normalized 60x80 depth (B, H, W) in [0, 1] + 3D points in pelvis yaw frame (B, 3, H, W)."""
        B = qpos.shape[0]
        p_pelv = qpos[:, 0:3]
        R_pelv = quat_to_mat(qpos[:, 3:7])
        q_j = qpos[:, self.robot_q_idx]
        z_v = torch.zeros((B, 3), dtype=torch.float32, device=qpos.device)
        z_qd = torch.zeros_like(q_j)
        bp, bR, _, _ = self.torso_kin.forward_all(p_pelv, R_pelv, z_v, z_v, q_j, z_qd)
        p_torso = bp[:, 0]  # (B, 3)
        R_torso = bR[:, 0]  # (B, 3, 3)

        cam_pos = (p_torso + mv(R_torso, self.cam_off_torso.unsqueeze(0).expand(B, -1))).contiguous()
        cam_rot9 = R_torso.reshape(B, 9).contiguous()
        objs = self.pack_dynamic_objects(qpos)

        dist, _ = self.sr.cast(cam_pos, cam_rot9, self.ray_off, self.dirs_torso, DEPTH_MAX, objects=objs)  # (B, H*W)
        dist = dist.clamp(DEPTH_MIN, DEPTH_MAX)

        if noise_scale > 0.0:
            # Realistic RealSense D435i noise: quadratic range noise + 1.5% dropout holes
            sigma = (0.004 + 0.006 * (dist / DEPTH_MAX) ** 2) * noise_scale
            dist = (dist + torch.randn_like(dist) * sigma).clamp(DEPTH_MIN, DEPTH_MAX)
            drop = torch.rand_like(dist) < (0.015 * noise_scale)
            dist = torch.where(drop, torch.full_like(dist, DEPTH_MAX), dist)

        # Back-project 3D hit points directly into pelvis yaw frame (exact geometry for 3D cross-attention!)
        RyT = yaw_mat(R_pelv).transpose(-1, -2)  # (B, 3, 3)
        R_t2py = mm(RyT, R_torso)                # (B, 3, 3)
        cam_pos_py = mv(RyT, cam_pos - p_pelv)   # (B, 3)
        dirs_py = torch.einsum("bij,nj->bni", R_t2py, self.dirs_torso)  # (B, H*W, 3)
        pts_py = cam_pos_py.unsqueeze(1) + dist.unsqueeze(-1) * dirs_py  # (B, H*W, 3)

        depth_norm = (dist / DEPTH_MAX).view(B, DEPTH_H, DEPTH_W)
        pts_map = pts_py.transpose(1, 2).reshape(B, 3, DEPTH_H, DEPTH_W)
        return depth_norm, pts_map


class DepthAttentionContactPlanner(nn.Module):
    """High-res (60x80) Forward-Depth Attention Contact Planner + Visual State Estimator.

    100% deployable from a single torso-mounted forward-looking 60x80 RealSense D435i depth camera!
    Takes:
      * proprio: (B, 495) 5-step proprioception history
      * task_goal: (B, 9) [pelvis_goal(3), coarse_obj_goal(6)]
      * depth_stack: (B, 3, 60, 80) 3 strided depth frames [t, t-6, t-15] in [0, 1]
      * pts_3d: (B, 3, 60, 80) current frame's exact 3D back-projected points in pelvis yaw frame

    Predicts (replacing ALL privileged Stage 1 inputs at eta_obs = 1.0!):
      * 13-region 3D contact targets (via multi-head cross-attention over 300 3D visual tokens!)
      * 13 active flags + 13 valid logits + 13 dt countdowns + 2 gripper commands (67-D)
      * 63-D local ground heightmap right around the robot's feet (`pred_scan`)
      * 40-D live generic object state (`pred_obj_state`: pose, vel, size, mass, friction, hinge, front/back handles, locked!)
    """

    def __init__(self, d: int = 128, num_heads: int = 8):
        super().__init__()
        self.proprio_norm = RunningNorm(PROPRIO_FLAT_DIM)
        self.goal_norm = RunningNorm(TASK_GOAL_DIM)

        # 6-channel (3 strided depth frames + 3D back-projected XYZ) -> 15x20 = 300 3D visual tokens!
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, stride=2, padding=1),   # -> 30x40
            nn.GroupNorm(8, 32),
            nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # -> 15x20 = 300 tokens!
            nn.GroupNorm(8, 64),
            nn.ELU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 96),
            nn.ELU(),
            nn.Conv2d(96, d, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, d),
            nn.ELU(),
        )
        self.tok_proj = nn.Linear(d + 3, d)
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
            nn.Linear(128, 6),  # [dx, dy, dz, active_logit, valid_logit, dt_logit]
        )
        self.grip_head = nn.Sequential(
            nn.Linear(d + 4 * d, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 2),
        )
        # Visual estimator heads replacing privileged scan(63) + live object state(40)!
        self.scan_head = nn.Sequential(
            nn.Linear(d + 128, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, SCAN_DIM),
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

    def forward(
        self,
        proprio: torch.Tensor,
        task_goal: torch.Tensor,
        depth_stack: torch.Tensor,  # (B, 3, 60, 80)
        pts_3d: torch.Tensor,       # (B, 3, 60, 80)
    ) -> dict[str, torch.Tensor]:
        B = proprio.shape[0]
        p_n = self.proprio_norm(proprio)
        g_n = self.goal_norm(task_goal)

        x_vis = torch.cat([depth_stack, pts_3d.clamp(-3.0, 3.0)], dim=1)  # (B, 6, 60, 80)
        feat_map = self.encoder(x_vis)  # (B, d, 15, 20)
        pts_300 = F.avg_pool2d(pts_3d, kernel_size=4, stride=4).flatten(2).transpose(1, 2)  # (B, 300, 3)
        tok_raw = feat_map.flatten(2).transpose(1, 2)  # (B, 300, d)
        scene_feat = self.tok_proj(torch.cat([tok_raw, pts_300.clamp(-3.0, 3.0)], dim=-1))  # (B, 300, d)

        pooled = self.ctx_mlp(scene_feat).max(dim=1).values  # (B, 128)
        s = self.shared_mlp(torch.cat([p_n, g_n, pooled], dim=-1))  # (B, d)

        gamma, beta = self.film(self.region_embed).chunk(2, dim=-1)
        query = gamma.unsqueeze(0) * s.unsqueeze(1) + beta.unsqueeze(0)  # (B, 13, d)
        att, alpha = self.attn(query, scene_feat, scene_feat, need_weights=True, average_attn_weights=True)  # (B, 13, d), (B, 13, 300)

        base_pos = torch.bmm(alpha, pts_300)  # (B, 13, 3)
        head_out = self.region_head(torch.cat([att, pooled.unsqueeze(1).expand(-1, NUM_REGIONS, -1)], dim=-1))
        pos_b = base_pos + 0.20 * torch.tanh(head_out[..., :3])
        active_logit = head_out[..., 3]
        valid_logit = head_out[..., 4]
        dt = torch.sigmoid(head_out[..., 5])

        hand_att = att[:, 9:13, :].reshape(B, 4 * att.shape[-1])
        grip_cmd = 0.088 * torch.sigmoid(self.grip_head(torch.cat([s, hand_att], dim=-1)))
        pred_scan = torch.tanh(self.scan_head(torch.cat([s, pooled], dim=-1)))
        pred_obj_state = self.obj_state_head(torch.cat([s, pooled, hand_att], dim=-1))

        return {
            "pos_b": pos_b,
            "active_logit": active_logit,
            "valid_logit": valid_logit,
            "dt": dt,
            "grip_cmd": grip_cmd,
            "pred_scan": pred_scan,
            "pred_obj_state": pred_obj_state,
            "alpha": alpha,
            "pts_300": pts_300,
        }

    def pack_tracker_inputs(self, out: dict[str, torch.Tensor], obj_goal: torch.Tensor):
        """Return (plan_cond_67, pred_scan_63, pred_obj_obs_46) for 100% vision-only Stage 2 tracker!"""
        B = out["pos_b"].shape[0]
        valid = (torch.sigmoid(out["valid_logit"]) > 0.5).unsqueeze(-1)
        pos = torch.where(valid, out["pos_b"], torch.zeros_like(out["pos_b"]))
        active = torch.sigmoid(out["active_logit"])
        plan_cond = torch.cat([pos.reshape(B, -1), active, out["dt"], out["grip_cmd"]], dim=-1)
        pred_obj_obs = torch.cat([out["pred_obj_state"], obj_goal], dim=-1)  # (B, 46)
        return plan_cond, out["pred_scan"], pred_obj_obs


def compute_depth_planner_loss(
    out: dict[str, torch.Tensor],
    tgt_pos_b: torch.Tensor,
    tgt_valid: torch.Tensor,
    tgt_active: torch.Tensor,
    tgt_dt: torch.Tensor,
    tgt_grip: torch.Tensor,
    tgt_scan: torch.Tensor,
    tgt_obj_state: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    v = tgt_valid.float()
    v_cnt = v.sum().clamp(min=1.0)

    pts = out["pts_300"]  # (B, 300, 3)
    dist2 = ((pts.unsqueeze(1) - tgt_pos_b.unsqueeze(2)) ** 2).sum(dim=-1)
    soft_tgt = F.softmax(-dist2 / (2.0 * (0.12**2)), dim=-1)
    log_a = torch.log(out["alpha"].clamp(min=1e-7))
    loss_aff = (-(soft_tgt * log_a).sum(dim=-1) * v).sum() / v_cnt

    pos_err = torch.linalg.norm(out["pos_b"] - tgt_pos_b, dim=-1)
    loss_pos = (F.smooth_l1_loss(out["pos_b"], tgt_pos_b, reduction="none", beta=0.05).sum(dim=-1) * v).sum() / v_cnt
    loss_act = F.binary_cross_entropy_with_logits(out["active_logit"], tgt_active)
    loss_val = F.binary_cross_entropy_with_logits(out["valid_logit"], v)
    loss_dt = (((out["dt"] - tgt_dt) ** 2) * v).sum() / v_cnt
    loss_grip = F.smooth_l1_loss(out["grip_cmd"] / 0.088, tgt_grip / 0.088, beta=0.05)
    loss_scan = F.smooth_l1_loss(out["pred_scan"], tgt_scan, beta=0.05)
    loss_obj = F.smooth_l1_loss(out["pred_obj_state"], tgt_obj_state, beta=0.10)

    loss = (
        0.20 * loss_aff
        + 15.0 * loss_pos
        + 1.0 * loss_act
        + 1.0 * loss_val
        + 1.0 * loss_dt
        + 3.0 * loss_grip
        + 3.0 * loss_scan
        + 5.0 * loss_obj
    )
    return loss, {
        "loss": float(loss.item()),
        "pos_cm": float(((pos_err * v).sum() / v_cnt).item() * 100.0),
        "act_acc": float((((out["active_logit"] > 0) == (tgt_active > 0.5)).float().mean().item()) * 100.0),
        "grip_mm": float((out["grip_cmd"] - tgt_grip).abs().mean().item() * 1000.0),
        "obj_l1": float((out["pred_obj_state"] - tgt_obj_state).abs().mean().item()),
        "scan_cm": float((out["pred_scan"] - tgt_scan).abs().mean().item() * 100.0),
    }


class DepthPlannerReplayBuffer:
    """Compact float16 GPU ring buffer for 60x80 depth planner supervision (~1.9 GB for 36,000 samples!)."""

    def __init__(self, capacity: int, device: torch.device | str):
        self.cap = capacity
        self.device = torch.device(device)
        self.proprio = torch.zeros((capacity, PROPRIO_FLAT_DIM), dtype=torch.float16, device=self.device)
        self.task_goal = torch.zeros((capacity, TASK_GOAL_DIM), dtype=torch.float32, device=self.device)
        self.depth_stack = torch.zeros((capacity, 3, DEPTH_H, DEPTH_W), dtype=torch.float16, device=self.device)
        self.pts_3d = torch.zeros((capacity, 3, DEPTH_H, DEPTH_W), dtype=torch.float16, device=self.device)
        self.tgt_pos_b = torch.zeros((capacity, NUM_REGIONS, 3), dtype=torch.float32, device=self.device)
        self.tgt_valid = torch.zeros((capacity, NUM_REGIONS), dtype=torch.bool, device=self.device)
        self.tgt_active = torch.zeros((capacity, NUM_REGIONS), dtype=torch.float32, device=self.device)
        self.tgt_dt = torch.zeros((capacity, NUM_REGIONS), dtype=torch.float32, device=self.device)
        self.tgt_grip = torch.zeros((capacity, 2), dtype=torch.float32, device=self.device)
        self.tgt_scan = torch.zeros((capacity, SCAN_DIM), dtype=torch.float16, device=self.device)
        self.tgt_obj_state = torch.zeros((capacity, OBJ_STATE_DIM), dtype=torch.float32, device=self.device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add(self, proprio, task_goal, depth_stack, pts_3d, ppack, scan_gt, obj_state_gt) -> None:
        n = proprio.shape[0]
        if n == 0:
            return
        idx = (torch.arange(n, device=self.device) + self.ptr) % self.cap
        self.proprio[idx] = proprio.half()
        self.task_goal[idx] = task_goal
        self.depth_stack[idx] = depth_stack.half()
        self.pts_3d[idx] = pts_3d.half()
        self.tgt_pos_b[idx] = ppack["tgt_pos_b"]
        self.tgt_valid[idx] = ppack["tgt_valid"]
        self.tgt_active[idx] = ppack["tgt_active"]
        self.tgt_dt[idx] = ppack["tgt_dt"]
        self.tgt_grip[idx] = ppack["tgt_grip"]
        self.tgt_scan[idx] = scan_gt.half()
        self.tgt_obj_state[idx] = obj_state_gt
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)

    @torch.no_grad()
    def sample(self, batch: int):
        idx = torch.randint(0, self.size, (batch,), device=self.device)
        return (
            self.proprio[idx].float(),
            self.task_goal[idx],
            self.depth_stack[idx].float(),
            self.pts_3d[idx].float(),
            self.tgt_pos_b[idx],
            self.tgt_valid[idx],
            self.tgt_active[idx],
            self.tgt_dt[idx],
            self.tgt_grip[idx],
            self.tgt_scan[idx].float(),
            self.tgt_obj_state[idx],
        )


def assemble_depth_stage2_obs(
    helper: GenericArxEnvHelper,
    cam: ForwardDepthCameraGPU,
    planner: DepthAttentionContactPlanner,
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    locked: torch.Tensor,
    prop_hist: torch.Tensor,
    depth_hist: torch.Tensor,   # (B, DEPTH_HIST_LEN, 60, 80) oldest-first
    frame_idx: torch.Tensor,
    eta_obs: float,
    noise_scale: float = 0.0,
    use_vision_mask: torch.Tensor | None = None,
    cached_depth: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    """Build (actor_obs, critic_obs, vis_pack) mixing ground-truth Stage 1 obs with 100% vision-predicted Stage 2 obs."""
    B = qpos.shape[0]
    p = qpos[:, 0:3]
    R = quat_to_mat(qpos[:, 3:7])
    yaw = _heading(R)
    RyT = yaw_mat(R).transpose(-1, -2)

    p_flat = prop_hist.reshape(B, -1)
    scan_gt = helper.hmap.sample(p, yaw)
    scan_in = scan_gt + (2.0 * torch.rand_like(scan_gt) - 1.0) * (0.04 * noise_scale) if noise_scale > 0 else scan_gt

    g_pos_w = helper.ds.goal_pos_w[frame_idx]
    g_yaw = helper.ds.goal_yaw[frame_idx]
    g_rel = mv(RyT, g_pos_w - p)
    g_cmd = torch.stack([g_rel[:, 0], g_rel[:, 1], torch.atan2(torch.sin(g_yaw - yaw), torch.cos(g_yaw - yaw))], dim=-1)
    g_cmd_in = g_cmd + (2.0 * torch.rand_like(g_cmd) - 1.0) * (0.05 * noise_scale) if noise_scale > 0 else g_cmd

    obj_obs_gt, _ = helper.build_generic_obj_obs_and_tokens(qpos, qvel, locked, frame_idx, noise_scale=noise_scale)
    obj_state_gt = obj_obs_gt[:, :OBJ_STATE_DIM]
    obj_goal = obj_obs_gt[:, OBJ_STATE_DIM:]  # (B, 6) deployable task goal
    task_goal = torch.cat([g_cmd_in, obj_goal], dim=-1)  # (B, 9)

    ref_cond, tgt_pos_b, tgt_valid, tgt_active, tgt_dt, tgt_grip = helper.reference_contact_cond(
        qpos, frame_idx, noise_scale=noise_scale
    )

    if cached_depth is not None:
        depth_now, pts_3d = cached_depth
    else:
        depth_now, pts_3d = cam.render_depth_and_pts(qpos.detach(), noise_scale=noise_scale)
    # 3 strided depth frames: [current(depth_now), t-6, t-15]
    depth_stack = torch.stack([depth_now, depth_hist[:, DEPTH_HIST_TAPS[1]], depth_hist[:, DEPTH_HIST_TAPS[2]]], dim=1)

    with torch.no_grad():
        p_out = planner(p_flat.detach(), task_goal.detach(), depth_stack, pts_3d)
        plan_cond, pred_scan, pred_obj_obs = planner.pack_tracker_inputs(p_out, obj_goal.detach())

    if use_vision_mask is None:
        if eta_obs >= 1.0:
            cond_in, scan_final, obj_final = plan_cond, pred_scan, pred_obj_obs
        elif eta_obs <= 0.0:
            cond_in, scan_final, obj_final = ref_cond, scan_in, obj_obs_gt
        else:
            m = (torch.rand((B, 1), device=qpos.device) < eta_obs).float()
            cond_in = m * plan_cond + (1.0 - m) * ref_cond
            scan_final = m * pred_scan + (1.0 - m) * scan_in
            obj_final = m * pred_obj_obs + (1.0 - m) * obj_obs_gt
    else:
        m = use_vision_mask.float().unsqueeze(-1)
        cond_in = m * plan_cond + (1.0 - m) * ref_cond
        scan_final = m * pred_scan + (1.0 - m) * scan_in
        obj_final = m * pred_obj_obs + (1.0 - m) * obj_obs_gt

    actor_obs = torch.cat([p_flat, scan_final, cond_in, g_cmd_in, obj_final], dim=-1)

    # Privileged critic obs uses exact GT state for low-variance value estimation!
    kind = helper.ds.frame_obj_kind[frame_idx]
    q_ref = helper.ds.qpos[frame_idx]
    p_ref = q_ref[:, 0:3]
    R_ref = quat_to_mat(q_ref[:, 3:7])
    st_cur = helper.extract_generic_object_state(qpos, qvel, kind)
    st_ref = helper.extract_generic_object_state(q_ref, helper.ds.qvel[frame_idx], kind)
    v_pelvis_b = mv(R.transpose(-1, -2), qvel[:, 0:3])
    ref_q_err = q_ref[:, helper.robot_q_idx] - qpos[:, helper.robot_q_idx]
    fq_cur = qpos[:, helper.finger_q_idx]
    fq_cur_ref = q_ref[:, helper.finger_q_idx]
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
    critic_obs = torch.cat([actor_obs, v_pelvis_b, ref_q_err, ref_grip_err, ref_pelvis_err, ref_obj_err], dim=-1)

    vis_pack = {
        "proprio": p_flat.detach(),
        "task_goal": task_goal.detach(),
        "depth_now": depth_now.detach(),
        "depth_stack": depth_stack.detach(),
        "pts_3d": pts_3d.detach(),
        "scan_gt": scan_gt.detach(),
        "obj_state_gt": obj_state_gt.detach(),
        "tgt_pos_b": tgt_pos_b,
        "tgt_valid": tgt_valid,
        "tgt_active": tgt_active,
        "tgt_dt": tgt_dt,
        "tgt_grip": tgt_grip,
    }
    return actor_obs, critic_obs, vis_pack


@dataclass
class DepthStage2Config:
    dataset: str = "/home/duanxin/DataHHD/datasets/acp/g1_arx_contacts"
    load_stage1: str = ""
    run_name: str = "arx_depth60x80_s2_v1"
    log_root: str = "logs/instinct_rl/g1AcpArxDepthStage2V1"
    arch: str = "sm_86"
    num_envs: int = 1024
    bptt_batch: int = 1024
    horizon: int = 16
    pretrain_collect_steps: int = 40
    pretrain_steps: int = 1500
    s2_iters: int = 4000
    eta_warmup_iters: int = 1500
    action_scale: float = 0.25
    action_noise: float = 0.04
    imagine_action_noise: float = 0.04
    gamma: float = 0.99
    lam: float = 0.95
    pods_steps: int = 8
    pods_batch: int = 8192
    pods_lr: float = 3e-4
    pods_step_rms: float = 0.02
    pods_step_floor: float = 0.10
    pods_clip: float = 3.0
    pods_max_rad: float = 0.15
    soft_term_softness: float = 0.05
    ring_buffer_steps: int = 16
    actor_ema: float = 0.005
    critic_lr: float = 5e-4
    critic_epochs: int = 4
    critic_minibatches: int = 4
    v_max: float = 42.0
    term_penalty: float = 0.5
    planner_lr: float = 1e-3
    planner_batch: int = 256
    planner_updates_per_iter: int = 2
    planner_buffer_cap: int = 36000
    dr_scale: float = 1.0
    obs_noise_scale: float = 0.5
    eval_interval: int = 500
    save_interval: int = 500
    log_interval: int = 25
    seed: int = 42


@torch.no_grad()
def evaluate_real_mujoco_depth_s2(
    ac: ActorCritic,
    planner: DepthAttentionContactPlanner,
    helper: GenericArxEnvHelper,
    cam: ForwardDepthCameraGPU,
    ds: ArxDynamicDataset,
    meta: dict,
    action_scale: float = 0.25,
    eta_obs: float = 1.0,
) -> dict:
    """100% Autonomous (eta_obs=1.0, 60x80 forward depth camera ONLY!) real MuJoCo evaluation across all 9 clips."""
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
        d0, _ = cam.render_depth_and_pts(q_t, noise_scale=0.0)
        depth_hist = d0.unsqueeze(1).expand(1, DEPTH_HIST_LEN, -1, -1).clone()

        pelvis_errs, obj_errs, handle_errs = [], [], []
        steps_done = 0
        for step in range(L - 1):
            f_idx = torch.tensor([s0 + step], dtype=torch.long, device=dev)
            lk_t = torch.tensor([locked], dtype=torch.bool, device=dev)
            obs, _, vpack = assemble_depth_stage2_obs(
                helper, cam, planner, q_t, v_t, lk_t, prop_hist, depth_hist, f_idx, eta_obs=eta_obs, noise_scale=0.0
            )
            depth_hist = torch.cat([depth_hist[:, 1:], vpack["depth_now"].unsqueeze(1)], dim=1)
            a = ac.act(obs)
            u = helper.action_to_ctrl(a, action_scale=action_scale)[0].cpu().numpy()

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
            "obj_unit": "deg" if kind == 2 else "cm",
            "handle_deg": float(np.mean(handle_errs)) if handle_errs else 0.0,
        }
    ac.train()
    planner.train()
    return results


def train_depth_stage2(cfg: DepthStage2Config) -> None:
    from nablaengine import torch_ffi

    from instinct_mj.rl.acp.arx_dynamic_train import AdaptiveBinSampler

    assert cfg.load_stage1, "--load-stage1 checkpoint is required for Depth Stage 2!"
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda")

    meta_path, meta = build_or_load_arx_dynamic_nabla(arch=cfg.arch, with_dr=True)
    info = torch_ffi.init(device="cuda", artifact=meta["artifact"])
    torch_ffi.set_terrain(make_nabla_terrain(), device="cuda")

    ds = load_arx_dynamic_dataset(cfg.dataset, meta, device=device)
    helper = GenericArxEnvHelper(ds, meta, device=device)
    cam = ForwardDepthCameraGPU(meta, ds, device=device)
    sampler = AdaptiveBinSampler(ds, bin_frames=50, device=device)

    ac = ActorCritic().to(device)
    ac_ema = ActorCritic().to(device)
    ck1 = torch.load(cfg.load_stage1, map_location=device, weights_only=False)
    ac.load_state_dict(ck1["ac"])
    ac_ema.load_state_dict(ck1["ac"])
    for p in ac_ema.parameters():
        p.requires_grad_(False)

    planner = DepthAttentionContactPlanner().to(device)
    opt_planner = torch.optim.AdamW(planner.parameters(), lr=cfg.planner_lr, weight_decay=1e-4)
    opt_pods = torch.optim.Adam(ac.actor.parameters(), lr=cfg.pods_lr)
    opt_critic = torch.optim.Adam(ac.critic.parameters(), lr=cfg.critic_lr)
    plan_buf = DepthPlannerReplayBuffer(capacity=cfg.planner_buffer_cap, device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path(cfg.log_root) / f"{stamp}_{cfg.run_name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(
        f"[INFO] 60x80 Forward-Depth Stage 2 ready: pitch={DEPTH_PITCH_DEG}deg fov={DEPTH_FOVX_DEG}x{DEPTH_FOVY_DEG} | "
        f"loaded Stage 1: {cfg.load_stage1} | log_dir={log_dir}",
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

    pw_env, fric_env, bias_env = sample_dr(N)
    frame_env, bin_env = sampler.sample(N)
    q_env = ds.qpos[frame_env].clone()
    v_env = ds.qvel[frame_env].clone()
    w_env = torch.zeros_like(v_env)
    lk_env = ds.locked[frame_env].clone()
    a_prev_env = torch.zeros((N, ACT_DIM), dtype=torch.float32, device=device)
    hist_env = helper.proprio_step(q_env, v_env, a_prev_env, bias_env).unsqueeze(1).expand(N, PROPRIO_HIST, -1).clone()
    d0_env, _ = cam.render_depth_and_pts(q_env, noise_scale=cfg.obs_noise_scale)
    dhist_env = d0_env.unsqueeze(1).expand(N, DEPTH_HIST_LEN, -1, -1).clone()
    ep_len_env = torch.zeros((N,), dtype=torch.long, device=device)

    buf_cap = max(1, int(cfg.ring_buffer_steps))
    buf_q = torch.zeros((buf_cap, N, meta["nq"]), dtype=torch.float32, device=device)
    buf_v = torch.zeros((buf_cap, N, meta["nv"]), dtype=torch.float32, device=device)
    buf_lk = torch.zeros((buf_cap, N), dtype=torch.bool, device=device)
    buf_hist = torch.zeros((buf_cap, N, PROPRIO_HIST, PROPRIO_STEP_DIM), dtype=torch.float32, device=device)
    buf_dhist = torch.zeros((buf_cap, N, DEPTH_HIST_LEN, DEPTH_H, DEPTH_W), dtype=torch.float16, device=device)
    buf_ap = torch.zeros((buf_cap, N, ACT_DIM), dtype=torch.float32, device=device)
    buf_f = torch.zeros((buf_cap, N), dtype=torch.long, device=device)
    buf_pw = torch.zeros((buf_cap, N, com_words), dtype=torch.float32, device=device)
    buf_fr = torch.zeros((buf_cap, N), dtype=torch.float32, device=device)
    buf_bs = torch.zeros((buf_cap, N, 29), dtype=torch.float32, device=device)
    buf_ptr = 0
    buf_len = 0

    def reset_envs(ids: torch.Tensor):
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
        hist_env[ids] = helper.proprio_step(q_env[ids], v_env[ids], a_prev_env[ids], bias_env[ids]).unsqueeze(1).expand(m, PROPRIO_HIST, -1)
        dn, _ = cam.render_depth_and_pts(q_env[ids], noise_scale=cfg.obs_noise_scale)
        dhist_env[ids] = dn.unsqueeze(1).expand(m, DEPTH_HIST_LEN, -1, -1)
        ep_len_env[ids] = 0

    def _value_bound(v: torch.Tensor) -> torch.Tensor:
        return cfg.v_max * torch.tanh(v / cfg.v_max)

    # ----------------------------------------------------------------------
    # Phase 1: Collect on-policy Stage 1 rollouts & Pre-train 60x80 Depth Planner
    # ----------------------------------------------------------------------
    print("\n========== PRE-TRAINING 60x80 DEPTH ATTENTION PLANNER ==========", flush=True)
    with torch.no_grad():
        for sc in range(cfg.pretrain_collect_steps):
            obs_c, _, vpack = assemble_depth_stage2_obs(
                helper, cam, planner, q_env, v_env, lk_env, hist_env, dhist_env, frame_env,
                eta_obs=0.0, noise_scale=cfg.obs_noise_scale,
            )
            planner.proprio_norm.update(vpack["proprio"])
            planner.goal_norm.update(vpack["task_goal"])
            plan_buf.add(
                vpack["proprio"], vpack["task_goal"], vpack["depth_stack"], vpack["pts_3d"],
                vpack, vpack["scan_gt"], vpack["obj_state_gt"],
            )
            dhist_env = torch.cat([dhist_env[:, 1:], vpack["depth_now"].unsqueeze(1)], dim=1)

            a_pi = ac_ema.act(obs_c)
            a_exec = a_pi + cfg.action_noise * torch.randn_like(a_pi)
            u_exec = helper.action_to_ctrl(a_exec, action_scale=cfg.action_scale, enc_bias=bias_env)
            lk_env = helper.update_latch(q_env, v_env, lk_env)
            pw_env[:, kp0 + latch_id] = torch.where(lk_env, LATCH_KP, 0.0)
            pw_env[:, kv0 + latch_id] = torch.where(lk_env, LATCH_KV, 0.0)
            q_env, v_env, w_env = torch_ffi.step(
                q_env, v_env, w_env, u_exec, fric_env, pw_env, iterations=10, substeps=4, normal=2
            )
            frame_env = frame_env + 1
            cid = ds.frame_clip_id[(frame_env - 1).clamp(max=ds.total_frames - 1)]
            clip_end = ds.clip_starts[cid] + ds.clip_lengths[cid] - 1
            timeout = frame_env >= clip_end
            _, _, failed, _ = helper.compute_reward_and_done(
                q_env, v_env, lk_env, a_exec, a_prev_env, torch.minimum(frame_env, clip_end)
            )
            a_prev_env = a_exec
            hist_env = torch.cat([hist_env[:, 1:], helper.proprio_step(q_env, v_env, a_prev_env, bias_env).unsqueeze(1)], dim=1)
            done = failed | timeout
            if done.any():
                reset_envs(done.nonzero(as_tuple=False).squeeze(-1))

    planner.train()
    t_p0 = time.time()
    for ps in range(1, cfg.pretrain_steps + 1):
        pr, tg, dstack, pts3, tpos, tval, tact, tdt, tgrp, tscan, tobj = plan_buf.sample(cfg.planner_batch)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = planner(pr, tg, dstack, pts3)
            loss_pl, pmet = compute_depth_planner_loss(out, tpos, tval, tact, tdt, tgrp, tscan, tobj)
        opt_planner.zero_grad(set_to_none=True)
        scaler.scale(loss_pl).backward()
        scaler.unscale_(opt_planner)
        torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
        scaler.step(opt_planner)
        scaler.update()
        if ps % 200 == 0 or ps == 1:
            print(
                f"[DEPTH-PLANNER PRETRAIN] step={ps:4d}/{cfg.pretrain_steps} ({time.time()-t_p0:.1f}s) | "
                f"loss={pmet['loss']:.3f} pos={pmet['pos_cm']:.2f}cm act={pmet['act_acc']:.1f}% "
                f"grip={pmet['grip_mm']:.2f}mm obj_l1={pmet['obj_l1']:.3f} scan={pmet['scan_cm']:.2f}cm",
                flush=True,
            )

    res0 = evaluate_real_mujoco_depth_s2(ac_ema, planner, helper, cam, ds, meta, cfg.action_scale, eta_obs=1.0)
    pct0 = float(np.mean([r["pct"] for r in res0.values()]))
    print(f"=== ZERO-SHOT 60x80 DEPTH AUTONOMOUS EVAL (eta=1.0 BEFORE annealing): {pct0:.1f}% ===", flush=True)
    for cname, r in res0.items():
        extra = f" hdl={r['handle_deg']:.1f}deg" if r["obj_unit"] == "deg" else ""
        print(f"  {cname:20s}: {r['pct']:5.1f}% ({r['steps']:4d}/{r['total']:4d}) | pelv={r['pelvis_mm']:5.1f}mm | obj={r['obj_err']:5.2f}{r['obj_unit']}{extra}", flush=True)

    # ----------------------------------------------------------------------
    # Phase 2: Depth Stage 2 Annealing (eta_obs: 0 -> 1) + Closed-Loop PODS
    # ----------------------------------------------------------------------
    ep_lens_hist: list[float] = []
    ep_fail_hist: list[float] = []
    best_pct = pct0
    best_path = log_dir / "best_depth_stage2.pt"
    t_start = time.time()

    def _cos(it_now: int, floor: float) -> float:
        if it_now >= cfg.s2_iters:
            return floor
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * it_now / cfg.s2_iters))

    for it in range(1, cfg.s2_iters + 1):
        eta_obs = min(1.0, float(it) / max(1.0, float(cfg.eta_warmup_iters)))

        with torch.no_grad():
            buf_q[buf_ptr].copy_(q_env)
            buf_v[buf_ptr].copy_(v_env)
            buf_lk[buf_ptr].copy_(lk_env)
            buf_hist[buf_ptr].copy_(hist_env)
            buf_dhist[buf_ptr].copy_(dhist_env.half())
            buf_ap[buf_ptr].copy_(a_prev_env)
            buf_f[buf_ptr].copy_(frame_env)
            buf_pw[buf_ptr].copy_(pw_env)
            buf_fr[buf_ptr].copy_(fric_env)
            buf_bs[buf_ptr].copy_(bias_env)
            buf_ptr = (buf_ptr + 1) % buf_cap
            buf_len = min(buf_len + 1, buf_cap)

            planner.eval()
            obs_c, cobs_c, vpack_c = assemble_depth_stage2_obs(
                helper, cam, planner, q_env, v_env, lk_env, hist_env, dhist_env, frame_env,
                eta_obs=eta_obs, noise_scale=cfg.obs_noise_scale,
            )
            ac.critic_norm.update(cobs_c)
            # Subsample 256 envs/iter into depth planner replay buffer to keep it fresh & diverse
            sub = torch.randperm(N, device=device)[:256]
            plan_buf.add(
                vpack_c["proprio"][sub], vpack_c["task_goal"][sub], vpack_c["depth_stack"][sub],
                vpack_c["pts_3d"][sub], {k: v[sub] for k, v in vpack_c.items() if k.startswith("tgt_")},
                vpack_c["scan_gt"][sub], vpack_c["obj_state_gt"][sub],
            )
            dhist_env = torch.cat([dhist_env[:, 1:], vpack_c["depth_now"].unsqueeze(1)], dim=1)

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
            _, _, failed, _ = helper.compute_reward_and_done(
                q_env, v_env, lk_env, a_exec, a_prev_env, torch.minimum(frame_env, clip_end),
                term_penalty_w=cfg.term_penalty, soft_term_softness=cfg.soft_term_softness,
            )
            a_prev_env = a_exec
            hist_env = torch.cat([hist_env[:, 1:], helper.proprio_step(q_env, v_env, a_prev_env, bias_env).unsqueeze(1)], dim=1)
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

        # Online 60x80 Depth Planner update
        planner.train()
        pmet = None
        for _ in range(cfg.planner_updates_per_iter):
            pr, tg, dstack, pts3, tpos, tval, tact, tdt, tgrp, tscan, tobj = plan_buf.sample(cfg.planner_batch)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_p = planner(pr, tg, dstack, pts3)
                loss_pl, pmet = compute_depth_planner_loss(out_p, tpos, tval, tact, tdt, tgrp, tscan, tobj)
            opt_planner.zero_grad(set_to_none=True)
            scaler.scale(loss_pl).backward()
            scaler.unscale_(opt_planner)
            torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
            scaler.step(opt_planner)
            scaler.update()
        planner.eval()

        # Closed-Loop NablaMimic PODS BPTT adapting Tracker to live 60x80 Depth Planner predictions!
        B = cfg.bptt_batch
        HZ = cfg.horizon
        s_t = torch.randint(0, buf_len, (B,), device=device)
        s_e = torch.randint(0, N, (B,), device=device)
        q_b = buf_q[s_t, s_e].clone()
        v_b = buf_v[s_t, s_e].clone()
        w_b = torch.zeros_like(v_b)
        lk_b = buf_lk[s_t, s_e].clone()
        hist_b = buf_hist[s_t, s_e].clone()
        dhist_b = buf_dhist[s_t, s_e].float().clone()
        a_prev_b = buf_ap[s_t, s_e].clone()
        f_b = buf_f[s_t, s_e].clone()
        pw_b = buf_pw[s_t, s_e].clone()
        fric_b = buf_fr[s_t, s_e].clone()
        bias_b = buf_bs[s_t, s_e].clone()
        cid_b = ds.frame_clip_id[f_b]
        clip_end_b = ds.clip_starts[cid_b] + ds.clip_lengths[cid_b] - 1
        use_vis_b = torch.rand((B,), device=device) < eta_obs

        for p_ in ac.parameters():
            p_.requires_grad_(False)
        delta = torch.zeros((HZ, B, ACT_DIM), dtype=torch.float32, device=device, requires_grad=True)
        obs_list, cobs_list, a_pi_list, rew_list, dsoft_list = [], [], [], [], []
        met_acc = {"r_robot": 0.0, "r_obj": 0.0, "r_grip": 0.0, "e_pelvis_mm": 0.0,
                   "e_blk_cm": 0.0, "e_brg_cm": 0.0, "e_door_deg": 0.0, "e_handle_deg": 0.0}
        cnt_acc = {"blk": 0.0, "brg": 0.0, "door": 0.0}

        for t in range(HZ):
            obs_t, cobs_t, vpack_t = assemble_depth_stage2_obs(
                helper, cam, planner, q_b, v_b, lk_b, hist_b, dhist_b, f_b,
                eta_obs=eta_obs, noise_scale=cfg.obs_noise_scale, use_vision_mask=use_vis_b,
            )
            dhist_b = torch.cat([dhist_b[:, 1:], vpack_t["depth_now"].unsqueeze(1)], dim=1)
            a_pi_t = ac.act(obs_t)
            a_exec_t = a_pi_t + cfg.imagine_action_noise * torch.randn_like(a_pi_t) if cfg.imagine_action_noise > 0 else a_pi_t
            a_t = a_exec_t + delta[t]

            obs_list.append(obs_t.detach())
            cobs_list.append(cobs_t.detach())
            a_pi_list.append(a_pi_t.detach())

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
            hist_b = torch.cat([hist_b[:, 1:], helper.proprio_step(q_b, v_b, a_prev_b, bias_b).unsqueeze(1)], dim=1)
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

        _, cobs_H, _ = assemble_depth_stage2_obs(
            helper, cam, planner, q_b, v_b, lk_b, hist_b, dhist_b, f_b,
            eta_obs=eta_obs, noise_scale=0.0, use_vision_mask=use_vis_b,
        )
        r_mat = torch.stack(rew_list, dim=0)
        d_mat = torch.stack(dsoft_list, dim=0)
        alive = torch.cumprod(1.0 - d_mat, dim=0)
        c_t = torch.cat([torch.ones((1, B), device=device), alive[:-1]], dim=0)
        cT = alive[-1]
        disc = (cfg.gamma ** torch.arange(HZ, device=device, dtype=torch.float32)).unsqueeze(-1)
        v_H = _value_bound(ac.value(cobs_H))
        J = (disc * c_t * r_mat).sum(dim=0) + (cfg.gamma ** HZ) * cT * v_H
        loss = -J.mean()

        grad_a = torch.autograd.grad(loss, delta, retain_graph=False)[0]
        for p_ in ac.parameters():
            p_.requires_grad_(True)

        obs_all = torch.stack(obs_list, dim=0)
        a_pi_all = torch.stack(a_pi_list, dim=0)
        step_rms = cfg.pods_step_rms * _cos(it, cfg.pods_step_floor)
        lr_now = cfg.pods_lr * _cos(it, 0.1)
        for pg in opt_pods.param_groups:
            pg["lr"] = lr_now

        tgt_all, w_rows, _ = pods_compute_targets(
            grad_a=grad_a, a_pi=a_pi_all, act_scale=scale_vec,
            kappa=cfg.pods_clip, step_rms=step_rms, action_bound=0.0,
            row_weight=c_t.detach(), max_delta_rad=cfg.pods_max_rad,
        )
        x_flat = obs_all.reshape(-1, ACTOR_OBS_DIM)
        y_flat = tgt_all.reshape(-1, ACT_DIM)
        w_flat = w_rows.reshape(-1)
        n_tot = x_flat.shape[0]
        mb_n = min(cfg.pods_batch, n_tot)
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

        with torch.no_grad():
            cobs_seq = torch.cat([torch.stack(cobs_list, dim=0), cobs_H.detach().unsqueeze(0)], dim=0)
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
                v_loss_val = float(loss_v.item())

        with torch.no_grad():
            for pt, ps in zip(ac_ema.parameters(), ac.parameters()):
                pt.data.mul_(1.0 - cfg.actor_ema).add_(ps.data, alpha=cfg.actor_ema)
            for bt, bs in zip(ac_ema.buffers(), ac.buffers()):
                bt.copy_(bs)

        if it % cfg.log_interval == 0 or it == 1:
            its = it / max(time.time() - t_start, 1e-3)
            ep_l = float(np.mean(ep_lens_hist)) if ep_lens_hist else 0.0
            ep_f = float(np.mean(ep_fail_hist)) if ep_fail_hist else 1.0
            blk_cm = met_acc["e_blk_cm"] / max(cnt_acc["blk"], 1.0)
            brg_cm = met_acc["e_brg_cm"] / max(cnt_acc["brg"], 1.0)
            door_deg = met_acc["e_door_deg"] / max(cnt_acc["door"], 1.0)
            hdl_deg = met_acc["e_handle_deg"] / max(cnt_acc["door"], 1.0)
            pstr = f" | eta={eta_obs:.2f} pl_pos={pmet['pos_cm']:.1f}cm pl_obj={pmet['obj_l1']:.3f}" if pmet else ""
            print(
                f"[S2-DEPTH] it={it:5d}/{cfg.s2_iters} ({its:.2f} it/s) | "
                f"J={J.mean().item():6.2f} surv={cT.mean().item():.3f} | "
                f"pelv={met_acc['e_pelvis_mm']/HZ:4.1f}mm blk={blk_cm:4.1f}cm brg={brg_cm:4.1f}cm door={door_deg:4.1f}deg hdl={hdl_deg:4.1f}deg | "
                f"ep={ep_l:5.1f} fail={ep_f:.2f} vl={v_loss_val:.3f}{pstr}",
                flush=True,
            )

        if it % cfg.save_interval == 0 or it == cfg.s2_iters:
            ck_p = log_dir / f"depth_s2_model_{it}.pt"
            torch.save(
                {
                    "stage": "depth_s2",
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

        if it % cfg.eval_interval == 0 or it == cfg.s2_iters:
            res_raw = evaluate_real_mujoco_depth_s2(ac, planner, helper, cam, ds, meta, cfg.action_scale, eta_obs=1.0)
            res_ema = evaluate_real_mujoco_depth_s2(ac_ema, planner, helper, cam, ds, meta, cfg.action_scale, eta_obs=1.0)
            pct_raw = float(np.mean([r["pct"] for r in res_raw.values()]))
            pct_ema = float(np.mean([r["pct"] for r in res_ema.values()]))
            use_ema = pct_ema >= pct_raw
            res = res_ema if use_ema else res_raw
            mean_pct = max(pct_raw, pct_ema)
            tag = "EMA" if use_ema else "RAW"
            print(
                f"=== REAL MUJOCO 60x80 DEPTH-AUTONOMOUS EVAL @ it={it} ({tag}: {mean_pct:.1f}% | raw={pct_raw:.1f}% ema={pct_ema:.1f}%) ===",
                flush=True,
            )
            for cname, r in res.items():
                extra = f" hdl={r['handle_deg']:.1f}deg" if r["obj_unit"] == "deg" else ""
                print(
                    f"  {cname:20s}: {r['pct']:5.1f}% ({r['steps']:4d}/{r['total']:4d}) | "
                    f"pelv={r['pelvis_mm']:5.1f}mm | obj={r['obj_err']:5.2f}{r['obj_unit']}{extra}",
                    flush=True,
                )
            if mean_pct >= best_pct:
                best_pct = mean_pct
                torch.save(
                    {
                        "stage": "depth_s2",
                        "it": it,
                        "best_pct": best_pct,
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
                print(f"[BEST DEPTH-S2] {best_path} ({tag} {best_pct:.1f}%)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="/home/duanxin/DataHHD/datasets/acp/g1_arx_contacts")
    p.add_argument("--load-stage1", required=True)
    p.add_argument("--run-name", default="arx_depth60x80_s2_v1")
    p.add_argument("--log-root", default="logs/instinct_rl/g1AcpArxDepthStage2V1")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--bptt-batch", type=int, default=1024)
    p.add_argument("--pretrain-collect-steps", type=int, default=40)
    p.add_argument("--pretrain-steps", type=int, default=1500)
    p.add_argument("--s2-iters", type=int, default=4000)
    p.add_argument("--eta-warmup-iters", type=int, default=1500)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = DepthStage2Config(
        dataset=args.dataset,
        load_stage1=args.load_stage1,
        run_name=args.run_name,
        log_root=args.log_root,
        num_envs=args.num_envs,
        bptt_batch=args.bptt_batch,
        pretrain_collect_steps=args.pretrain_collect_steps,
        pretrain_steps=args.pretrain_steps,
        s2_iters=args.s2_iters,
        eta_warmup_iters=args.eta_warmup_iters,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
        seed=args.seed,
    )
    train_depth_stage2(cfg)


if __name__ == "__main__":
    main()
