"""Generic Object-Attribute Dynamic Interactive ACP (Stage 1 -> Stage 2) with Official NablaMimic Closed-Loop PODS.

Key architectural upgrades over v4:
  1. **Generic Physical & Geometric Object Attributes (45-D, ZERO hardcoded clip/type one-hots)**:
     Every dynamic object (wooden block, bridge plank, hinged door, etc.) is described uniformly in the
     robot's pelvis yaw frame by its 3D pose & velocity (15), bounding box half-extents (3), log-mass (1),
     sliding friction (1), kinematic mobility [is_free, is_hinged] (2), hinge pivot & axis & joint state (8),
     interactive dual-sided grasp/handle features [has_handle, handle_front_b, handle_back_b, handle_angle,
     handle_vel, is_locked] (10), and task-level object goal (5).
     Including BOTH `handle_front_b` AND `handle_back_b` directly fixes `push_return_close` grabbing the
     back lever to pull the 18 kg door shut and re-latch it!
  2. **Stage 2 DynamicAttentionContactPlanner (ACP Fig. 2C extended to dynamic 3D objects)**:
     FiLM-conditioned 13-region queries (9 ACP bodies + 4 ARX inner/outer finger regions) cross-attend over
     203 unified scene tokens = 187 static terrain points (17x11 ACP planner scan) + 16 live 3D dynamic-object
     tokens (8 bounding-box corners + 6 face centers + front/back handle points), predicting 13-region
     next-onset contact positions, active/valid logits, time-to-contact dt, and 2 gripper aperture commands.
  3. **Full Stage 1 -> Stage 2 Pipeline**:
     - `--stage 1`: Trains the generic-object tracker with Official NablaMimic Closed-Loop PODS.
     - `--stage 2 --load-stage1 <ckpt>`: Pre-trains DynamicAttentionContactPlanner on dataset + tracker
       rollouts, then runs ACP Stage 2 annealing (`eta_obs: 0 -> 1`) with online hindsight relabeling and
       autonomous (`eta_obs = 1.0`, ZERO reference contacts) real MuJoCo evaluation across all 9 clips!
     - `--auto-stage2`: Runs Stage 1 then seamlessly chains into Stage 2 automatically!
"""

from __future__ import annotations

import argparse
import json
import math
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
    TILE_STATIC_BOXES,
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
from instinct_mj.rl.supermimic.rotations import (
    mat_to_6d,
    mm,
    mv,
    quat_to_mat,
    rot_angle_sq,
    yaw_mat,
)

_NABLA_RUNTIME = "/home/duanxin/Xyk/Project-Instinct/nabla_runtime"
if _NABLA_RUNTIME not in sys.path and Path(_NABLA_RUNTIME).exists():
    sys.path.append(_NABLA_RUNTIME)  # Prefer an installed NablaEngine.

ACT_ROBOT_DIM = 29
ACT_GRIP_DIM = 2
ACT_DIM = ACT_ROBOT_DIM + ACT_GRIP_DIM  # 31
PROPRIO_HIST = 5
PROPRIO_STEP_DIM = 3 + 3 + 29 + 2 + 29 + 2 + ACT_DIM  # 99
PROPRIO_FLAT_DIM = PROPRIO_HIST * PROPRIO_STEP_DIM  # 495
SCAN_DIM = 63  # 9x7 tracker scan
PLANNER_SCAN_L, PLANNER_SCAN_W = 17, 11
PLANNER_SCAN_PTS = PLANNER_SCAN_L * PLANNER_SCAN_W  # 187
OBJ_TOKENS = 16  # 8 bbox corners + 6 face centers + front & back handle/grasp points
SCENE_TOKENS = PLANNER_SCAN_PTS + OBJ_TOKENS  # 203

NUM_REGIONS = 13  # 9 ACP bodies + [left_inner, left_outer, right_inner, right_outer]
CONTACT_COND_DIM = NUM_REGIONS * 3 + NUM_REGIONS + NUM_REGIONS + 2  # 67 (pos39 + active13 + dt13 + grip_cmd2)
GOAL_DIM = 3
# Hand command: both hands at now..+1 s, each [grasp pos 3, rot6d 6, contact 0/1].
HAND_TRAJ_FRAMES = (0, 5, 10, 20, 35, 50)
HAND_TRAJ_STEP_DIM = 10
HAND_TRAJ_DIM = 2 * len(HAND_TRAJ_FRAMES) * HAND_TRAJ_STEP_DIM  # 120

# Generic physical + geometric + articulated object attributes (NO type one-hot!)
# pose_vel(15) + phys_geom[size3, log_mass1, fric1, mob2](7) + artic[hinge_p3, hinge_ax3, jq1, jv1](8)
# + handle[has1, front3, back3, hq1, hv1, locked1](10) + obj_goal[g_pos3, g_dyaw_sc2, g_hq1](6) = 46
GENERIC_OBJ_DIM = 15 + 7 + 8 + 10 + 6  # 46

ACTOR_OBS_DIM = PROPRIO_FLAT_DIM + SCAN_DIM + CONTACT_COND_DIM + GOAL_DIM + GENERIC_OBJ_DIM  # 674
PRIV_EXTRA_DIM = 3 + 29 + 2 + 6 + 6  # 46
CRITIC_OBS_DIM = ACTOR_OBS_DIM + PRIV_EXTRA_DIM  # 720

LEFT_FOOT_IDX = 3
RIGHT_FOOT_IDX = 4
LEFT_HAND_IDX = 7
RIGHT_HAND_IDX = 8

# Generic physical constants for the 3 objects in the unified scene (derived directly from XML geoms/inertials!)
# [sx, sy, sz, mass_kg, friction, is_free, is_hinged, has_handle]
OBJ_PHYS_TABLE = [
    [0.260, 0.350, 0.110, 8.00, 0.55, 1.0, 0.0, 0.0],   # kind 0: wooden block
    [0.270, 0.160, 0.080, 1.35, 1.20, 1.0, 0.0, 0.0],   # kind 1: bridge plank (16cm thick bilateral hug)
    [0.019, 0.507, 1.040, 18.0, 1.00, 0.0, 1.0, 1.0],   # kind 2: hinged door leaf + handle
    [0.019, 0.507, 1.040, 18.0, 1.00, 0.0, 1.0, 0.0],   # kind 3: passive push leaf
]

# 8 unit cube corners + 6 face centers in local normalized [-1, 1]^3 coordinates
_BOX_14_LOCAL = np.array(
    [
        [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
        [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1],
        [-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1],
    ],
    dtype=np.float32,
)


def _wrap_pi(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(x), torch.cos(x))


def _heading(R: torch.Tensor) -> torch.Tensor:
    return torch.atan2(R[..., 1, 0], R[..., 0, 0])


def make_delayed_ctrl(
    ctrl_prev: torch.Tensor,
    ctrl_now: torch.Tensor,
    lag: torch.Tensor,
    substeps: int = 4,
) -> torch.Tensor:
    """Build ``(B, substeps, nu)`` controls switching from ``ctrl_prev`` to ``ctrl_now`` at substep ``lag``.

    Matches ``nabla_physics.py`` integer substep delay semantics and is CUDA-Graph safe.
    """
    lag_col = lag.unsqueeze(-1)
    return torch.stack([torch.where(lag_col > s, ctrl_prev, ctrl_now) for s in range(substeps)], dim=1).contiguous()


def _yaw_to_rot(yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    z0, o1 = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack(
        [
            torch.stack([c, -s, z0], dim=-1),
            torch.stack([s, c, z0], dim=-1),
            torch.stack([z0, z0, o1], dim=-1),
        ],
        dim=-2,
    )


class PlannerHeightMapGPU:
    """Exact analytic 17x11 wider ACP planner height scan (1.6 m x 1.0 m, 0.1 m spacing) over the 15 static boxes."""

    def __init__(self, device: torch.device | str):
        boxes_min, boxes_max, boxes_top = [], [], []
        for tid, blist in TILE_STATIC_BOXES.items():
            ox, oy, oz = TILE_ORIGINS[tid]
            for _, pos, size, _, _ in blist:
                cx, cy, cz = pos[0] + ox, pos[1] + oy, pos[2] + oz
                sx, sy, sz = size
                boxes_min.append([cx - sx, cy - sy])
                boxes_max.append([cx + sx, cy + sy])
                boxes_top.append(cz + sz)
        self.bmin = torch.tensor(boxes_min, dtype=torch.float32, device=device)
        self.bmax = torch.tensor(boxes_max, dtype=torch.float32, device=device)
        self.btop = torch.tensor(boxes_top, dtype=torch.float32, device=device)
        dx = np.linspace(-0.8, 0.8, PLANNER_SCAN_L, dtype=np.float32)
        dy = np.linspace(-0.5, 0.5, PLANNER_SCAN_W, dtype=np.float32)
        gx, gy = np.meshgrid(dx, dy, indexing="xy")  # (11, 17)
        self.grid = torch.tensor(np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1), dtype=torch.float32, device=device)

    @torch.no_grad()
    def sample_points(self, pelvis_pos: torch.Tensor, pelvis_yaw: torch.Tensor) -> torch.Tensor:
        """Return (B, 187, 3) physical points (dx, dy, hit_z - pelvis_z) in pelvis yaw frame."""
        c = torch.cos(pelvis_yaw).unsqueeze(-1)
        s = torch.sin(pelvis_yaw).unsqueeze(-1)
        dx = self.grid[:, 0].unsqueeze(0)
        dy = self.grid[:, 1].unsqueeze(0)
        wx = pelvis_pos[:, 0:1] + c * dx - s * dy
        wy = pelvis_pos[:, 1:2] + s * dx + c * dy
        inside = (
            (wx.unsqueeze(-1) >= self.bmin[:, 0])
            & (wx.unsqueeze(-1) <= self.bmax[:, 0])
            & (wy.unsqueeze(-1) >= self.bmin[:, 1])
            & (wy.unsqueeze(-1) <= self.bmax[:, 1])
        )
        below = self.btop.view(1, 1, -1) <= (pelvis_pos[:, 2:3].unsqueeze(-1) + 0.9)
        z_cand = torch.where(inside & below, self.btop.view(1, 1, -1), -1.5)
        ground_z = z_cand.max(dim=-1).values
        dz = (ground_z - pelvis_pos[:, 2:3]).clamp(-1.5, 0.5)
        B = pelvis_pos.shape[0]
        return torch.cat([self.grid.unsqueeze(0).expand(B, -1, -1), dz.unsqueeze(-1)], dim=-1)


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
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor[-1].bias)
        nn.init.orthogonal_(self.critic[-1].weight, gain=0.1)
        nn.init.zeros_(self.critic[-1].bias)

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.actor_norm(obs))

    def value(self, cobs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_norm(cobs)).squeeze(-1)


class DynamicAttentionContactPlanner(nn.Module):
    """ACP Attention-based Contact Planner extended to unified static terrain + dynamic 3D objects.

    Inputs (100% deployable — NO reference motion / NO reference contacts!):
      * proprio: (B, 495) 5-step proprioception history
      * goal: (B, 3) pelvis lookahead XY + yaw
      * obj_obs: (B, 46) generic physical & geometric dynamic object state + object goal
      * terrain_pts: (B, 187, 3) 17x11 static terrain physical points in pelvis yaw frame
      * obj_pts: (B, 16, 3) 16 live 3D object surface & handle points in pelvis yaw frame

    Outputs (used directly by Stage 2 Tracker when eta_obs = 1.0!):
      * pos_b: (B, 13, 3) predicted next-onset contact positions in pelvis yaw frame
      * active_logit: (B, 13) predicted current contact flags (region_flag)
      * valid_logit: (B, 13) predicted validity (whether region has upcoming contact within 1.5 s)
      * dt: (B, 13) predicted time-to-next-contact in [0, 1]
      * grip_cmd: (B, 2) predicted left/right ARX gripper pre-clamp target apertures in [0, 0.088]
      * alpha: (B, 13, 203) affordance attention distribution over unified (terrain + object) tokens
    """

    def __init__(self, d: int = 128, num_heads: int = 8):
        super().__init__()
        self.proprio_norm = RunningNorm(PROPRIO_FLAT_DIM)
        self.obj_norm = RunningNorm(GENERIC_OBJ_DIM)

        # Static terrain token encoder (point MLP + 2D heightmap CNN, matching ACP Fig. 2C)
        self.ter_point_embed = nn.Linear(3, 24)
        self.ter_conv = nn.Sequential(
            nn.Conv2d(1, 24, 5, padding=2),
            nn.ELU(),
            nn.Conv2d(24, 48, 5, padding=2),
            nn.ELU(),
        )
        self.ter_proj = nn.Linear(72, d)

        # Dynamic 3D object surface/handle token encoder (3D pos + token type embedding + global obj context)
        self.obj_slot_embed = nn.Parameter(torch.randn(OBJ_TOKENS, 16) * 0.1)
        self.obj_tok_proj = nn.Sequential(
            nn.Linear(3 + 16 + GENERIC_OBJ_DIM, d),
            nn.LayerNorm(d),
            nn.ELU(),
            nn.Linear(d, d),
        )

        # Global scene context + FiLM-conditioned 13-region queries
        self.ctx_mlp = nn.Sequential(nn.Linear(d, 96), nn.ELU(), nn.Linear(96, 96))
        self.shared_mlp = nn.Sequential(
            nn.Linear(PROPRIO_FLAT_DIM + GOAL_DIM + GENERIC_OBJ_DIM + 96, 256),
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

        # Per-region prediction heads (residual 3D offset, active logit, valid logit, dt)
        self.region_head = nn.Sequential(
            nn.Linear(d + 96, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 6),  # [dx, dy, dz, active_logit, valid_logit, dt_logit]
        )
        # Gripper command head conditioned on shared state + attended hand/inner/outer region features
        self.grip_head = nn.Sequential(
            nn.Linear(d + 4 * d, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Linear(256, 2),
        )

    def forward(
        self,
        proprio: torch.Tensor,
        goal: torch.Tensor,
        obj_obs: torch.Tensor,
        terrain_pts: torch.Tensor,
        obj_pts: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B = proprio.shape[0]
        p_n = self.proprio_norm(proprio)
        o_n = self.obj_norm(obj_obs)

        # 1. Encode 187 static terrain tokens
        t_emb = F.elu(self.ter_point_embed(terrain_pts))  # (B, 187, 24)
        t_z = terrain_pts[..., 2].reshape(B, 1, PLANNER_SCAN_W, PLANNER_SCAN_L)
        t_conv = self.ter_conv(t_z).reshape(B, 48, PLANNER_SCAN_PTS).transpose(1, 2)
        ter_feat = self.ter_proj(torch.cat([t_emb, t_conv], dim=-1))  # (B, 187, d)

        # 2. Encode 16 dynamic 3D object tokens (box corners + face centers + front/back handles)
        slot_e = self.obj_slot_embed.unsqueeze(0).expand(B, -1, -1)
        o_exp = o_n.unsqueeze(1).expand(-1, OBJ_TOKENS, -1)
        obj_feat = self.obj_tok_proj(torch.cat([obj_pts, slot_e, o_exp], dim=-1))  # (B, 16, d)

        # 3. Unified 203 scene tokens & physical 3D coordinates
        scene_feat = torch.cat([ter_feat, obj_feat], dim=1)  # (B, 203, d)
        scene_pts = torch.cat([terrain_pts, obj_pts], dim=1)  # (B, 203, 3)

        pooled = self.ctx_mlp(scene_feat).max(dim=1).values  # (B, 96)
        s = self.shared_mlp(torch.cat([p_n, goal, o_n, pooled], dim=-1))  # (B, d)

        gamma, beta = self.film(self.region_embed).chunk(2, dim=-1)  # (13, d)
        query = gamma.unsqueeze(0) * s.unsqueeze(1) + beta.unsqueeze(0)  # (B, 13, d)
        att, alpha = self.attn(query, scene_feat, scene_feat, need_weights=True, average_attn_weights=True)  # (B,13,d), (B,13,203)

        # Attention-anchored 3D contact point + learned fine residual offset
        base_pos = torch.bmm(alpha, scene_pts)  # (B, 13, 3)
        head_out = self.region_head(torch.cat([att, pooled.unsqueeze(1).expand(-1, NUM_REGIONS, -1)], dim=-1))
        pos_b = base_pos + 0.15 * torch.tanh(head_out[..., :3])
        active_logit = head_out[..., 3]
        valid_logit = head_out[..., 4]
        dt = torch.sigmoid(head_out[..., 5])

        # Gripper command from shared state + 4 gripper region features (indices 9..12)
        grip_in = torch.cat([s, att[:, 9:13, :].reshape(B, 4 * att.shape[-1])], dim=-1)
        grip_cmd = 0.088 * torch.sigmoid(self.grip_head(grip_in))

        return {
            "pos_b": pos_b,
            "active_logit": active_logit,
            "valid_logit": valid_logit,
            "dt": dt,
            "grip_cmd": grip_cmd,
            "alpha": alpha,
            "scene_pts": scene_pts,
        }

    def pack_contact_cond(self, out: dict[str, torch.Tensor]) -> torch.Tensor:
        """Pack planner predictions into the exact 67-D contact-conditioning vector expected by the tracker."""
        B = out["pos_b"].shape[0]
        valid = (torch.sigmoid(out["valid_logit"]) > 0.5).unsqueeze(-1)
        pos = torch.where(valid, out["pos_b"], torch.zeros_like(out["pos_b"]))
        active = torch.sigmoid(out["active_logit"])
        dt = out["dt"]
        return torch.cat([pos.reshape(B, -1), active, dt, out["grip_cmd"]], dim=-1)


def compute_planner_loss(
    out: dict[str, torch.Tensor],
    tgt_pos_b: torch.Tensor,    # (B, 13, 3)
    tgt_valid: torch.Tensor,    # (B, 13) bool
    tgt_active: torch.Tensor,   # (B, 13) float
    tgt_dt: torch.Tensor,       # (B, 13) float
    tgt_grip: torch.Tensor,     # (B, 2) float
) -> tuple[torch.Tensor, dict[str, float]]:
    """Supervised ACP affordance + 3D contact + occupancy + dt + gripper command loss."""
    v = tgt_valid.float()
    v_cnt = v.sum().clamp(min=1.0)

    # 1. Soft-target attention affordance loss over the 203 unified (terrain + dynamic object) tokens!
    pts = out["scene_pts"]  # (B, 203, 3)
    dist2 = ((pts.unsqueeze(1) - tgt_pos_b.unsqueeze(2)) ** 2).sum(dim=-1)  # (B, 13, 203)
    soft_tgt = F.softmax(-dist2 / (2.0 * (0.10**2)), dim=-1)
    log_a = torch.log(out["alpha"].clamp(min=1e-7))
    loss_aff = (-(soft_tgt * log_a).sum(dim=-1) * v).sum() / v_cnt

    # 2. Direct 3D position Huber loss on valid targets (precise cm-level hand/foot placement!)
    pos_err = torch.linalg.norm(out["pos_b"] - tgt_pos_b, dim=-1)
    loss_pos = (F.smooth_l1_loss(out["pos_b"], tgt_pos_b, reduction="none", beta=0.05).sum(dim=-1) * v).sum() / v_cnt

    # 3. Occupancy BCE (active_now + valid) + dt MSE + gripper command L1/MSE
    loss_act = F.binary_cross_entropy_with_logits(out["active_logit"], tgt_active)
    loss_val = F.binary_cross_entropy_with_logits(out["valid_logit"], v)
    loss_dt = (((out["dt"] - tgt_dt) ** 2) * v).sum() / v_cnt
    loss_grip = F.smooth_l1_loss(out["grip_cmd"] / 0.088, tgt_grip / 0.088, beta=0.05)

    loss = 0.25 * loss_aff + 15.0 * loss_pos + 1.0 * loss_act + 1.0 * loss_val + 1.0 * loss_dt + 3.0 * loss_grip
    mean_pos_cm = float(((pos_err * v).sum() / v_cnt).item() * 100.0)
    act_acc = float((((out["active_logit"] > 0) == (tgt_active > 0.5)).float().mean().item()) * 100.0)
    grip_mm = float((out["grip_cmd"] - tgt_grip).abs().mean().item() * 1000.0)
    return loss, {"pos_cm": mean_pos_cm, "act_acc": act_acc, "grip_mm": grip_mm, "loss": float(loss.item())}


class GenericArxEnvHelper:
    """Generic object-attribute kinematics, observations, planner token generator, rewards, and dynamic latch."""

    def __init__(self, ds: ArxDynamicDataset, meta: dict, device: torch.device | str = "cuda"):
        self.ds = ds
        self.meta = meta
        self.device = torch.device(device)
        self.hmap = StaticHeightMapGPU(self.device)
        self.planner_hmap = PlannerHeightMapGPU(self.device)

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

        self.push_qadr = int(meta.get("push_door_qadr", self.door_qadr))
        self.push_vadr = int(meta.get("push_door_vadr", self.door_vadr))
        self.push_origin = torch.tensor(meta.get("push_origin", TILE_ORIGINS[4]), dtype=torch.float32, device=self.device)
        self.tile3_origin = torch.tensor(TILE_ORIGINS[3], dtype=torch.float32, device=self.device)
        self.door_leaf_local_com = torch.tensor([0.0, -0.507, 1.05], dtype=torch.float32, device=self.device)
        self.door_hinge_axis_w = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self.device)
        self.hand_grasp_local = torch.tensor([0.1765, 0.0, 0.0], dtype=torch.float32, device=self.device)
        # Device index tensors: indexing with Python lists copies from the host, which CUDA graph capture forbids.
        self.hand_idx = torch.tensor([LEFT_HAND_IDX, RIGHT_HAND_IDX], device=self.device)
        self.inner_idx = torch.tensor([9, 11], device=self.device)
        self.outer_idx = torch.tensor([10, 12], device=self.device)

        self.phys_table = torch.tensor(OBJ_PHYS_TABLE, dtype=torch.float32, device=self.device)  # (4, 8)
        self.box14_local = torch.tensor(_BOX_14_LOCAL, dtype=torch.float32, device=self.device)  # (14, 3)
        self.nom_kp = torch.tensor(meta["nominal_kp"][:29], dtype=torch.float32, device=self.device)
        self.nom_kv = torch.tensor(meta["nominal_kv"][:29], dtype=torch.float32, device=self.device)
        self.dof_vel_limit = 20.0
        self.dt = 0.02

    def action_to_ctrl(
        self,
        a: torch.Tensor,
        action_scale: float = 0.25,
        enc_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = a.shape[0]
        u = torch.zeros((B, 34), dtype=torch.float32, device=a.device)
        q_tgt = self.ds.default_q.unsqueeze(0) + action_scale * a[:, :29]
        if enc_bias is not None:
            q_tgt = q_tgt - enc_bias
        u[:, :29] = q_tgt
        grip_ap = 0.044 * (1.0 + torch.tanh(a[:, 29:31]))
        half = 0.5 * grip_ap
        u[:, 29] = half[:, 0]
        u[:, 30] = half[:, 0]
        u[:, 31] = half[:, 1]
        u[:, 32] = half[:, 1]
        return u

    def update_latch(self, qpos: torch.Tensor, qvel: torch.Tensor, locked: torch.Tensor) -> torch.Tensor:
        h_q = qpos[:, self.handle_qadr]
        d_q = qpos[:, self.door_qadr]
        d_v = qvel[:, self.door_vadr]
        unlocked = torch.where(h_q > HANDLE_UNLOCK_RAD, torch.zeros_like(locked), locked)
        return torch.where(
            (~unlocked) & (d_q < DOOR_RELOCK_RAD) & (h_q < HANDLE_RELOCK_RAD) & (d_v < 0.0),
            torch.ones_like(unlocked),
            unlocked,
        )

    def extract_robot_fk(self, qpos: torch.Tensor, qvel: torch.Tensor):
        p = qpos[:, 0:3]
        R = quat_to_mat(qpos[:, 3:7])
        v = qvel[:, 0:3]
        w_body = qvel[:, 3:6]
        w_world = mv(R, w_body)
        q_j = qpos[:, self.robot_q_idx]
        qd_j = qvel[:, self.robot_v_idx]
        bp, bR, bv, bw = self.kin.forward_all(p, R, v, w_world, q_j, qd_j)
        return p, R, v, w_body, q_j, qd_j, bp, bR, bv, bw

    def extract_generic_object_state(self, qpos: torch.Tensor, qvel: torch.Tensor, kind: torch.Tensor):
        """Compute differentiable generic object state (COM pos, rot, lin_vel, ang_vel, BOTH front & back handles)."""
        B = qpos.shape[0]

        # Block (kind 0)
        p_blk = qpos[:, self.block_qadr : self.block_qadr + 3]
        R_blk = quat_to_mat(qpos[:, self.block_qadr + 3 : self.block_qadr + 7])
        v_blk_lin = qvel[:, self.block_vadr : self.block_vadr + 3]
        v_blk_ang = qvel[:, self.block_vadr + 3 : self.block_vadr + 6]

        # Bridge (kind 1)
        p_brg = qpos[:, self.bridge_qadr : self.bridge_qadr + 3]
        R_brg = quat_to_mat(qpos[:, self.bridge_qadr + 3 : self.bridge_qadr + 7])
        v_brg_lin = qvel[:, self.bridge_vadr : self.bridge_vadr + 3]
        v_brg_ang = qvel[:, self.bridge_vadr + 3 : self.bridge_vadr + 6]

        # The push leaf is articulated but has no handle or latch.
        push = kind == 3
        hinge_origin = torch.where(push[:, None], self.push_origin, self.tile3_origin)
        d_q = torch.where(push, qpos[:, self.push_qadr], qpos[:, self.door_qadr])
        d_v = torch.where(push, qvel[:, self.push_vadr], qvel[:, self.door_vadr])
        h_q = qpos[:, self.handle_qadr].masked_fill(push, 0)
        h_v = qvel[:, self.handle_vadr].masked_fill(push, 0)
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
        r_leaf_w = mv(R_door, self.door_leaf_local_com.unsqueeze(0).expand(B, -1))
        p_door_com = hinge_origin + r_leaf_w
        w_door = d_v.unsqueeze(-1) * self.door_hinge_axis_w.unsqueeze(0)  # (B, 3)
        v_door_lin = torch.cross(w_door, r_leaf_w, dim=-1)

        # BOTH lever_front (+0.105) AND lever_back (-0.105) grasp points in world coords!
        ch, sh = torch.cos(h_q), torch.sin(h_q)
        hl_y = -0.9 + 0.085 * ch
        hl_z = 0.98 - 0.085 * sh
        hl_front = torch.stack([torch.full_like(c, 0.105), hl_y, hl_z], dim=-1)
        hl_back = torch.stack([torch.full_like(c, -0.105), hl_y, hl_z], dim=-1)
        p_hdl_front = hinge_origin + mv(R_door, hl_front)
        p_hdl_back = hinge_origin + mv(R_door, hl_back)

        is_blk = (kind == 0).unsqueeze(-1)
        is_brg = (kind == 1).unsqueeze(-1)
        is_door = (kind == 2).unsqueeze(-1)

        p_obj = torch.where(is_blk, p_blk, torch.where(is_brg, p_brg, p_door_com))
        R_obj = torch.where(is_blk.unsqueeze(-1), R_blk, torch.where(is_brg.unsqueeze(-1), R_brg, R_door))
        v_lin = torch.where(is_blk, v_blk_lin, torch.where(is_brg, v_brg_lin, v_door_lin))
        v_ang = torch.where(is_blk, v_blk_ang, torch.where(is_brg, v_brg_ang, w_door))

        # Generic front/back grasp points: for free bodies, use +/- Y edges of the object itself!
        phys = self.phys_table[kind]  # (B, 8)
        sz = phys[:, 0:3]
        free_edge_p = p_obj + mv(R_obj, torch.stack([torch.zeros_like(c), sz[:, 1], torch.zeros_like(c)], dim=-1))
        free_edge_m = p_obj + mv(R_obj, torch.stack([torch.zeros_like(c), -sz[:, 1], torch.zeros_like(c)], dim=-1))
        p_feat_front = torch.where(is_door, p_hdl_front, free_edge_p)
        p_feat_back = torch.where(is_door, p_hdl_back, free_edge_m)

        return {
            "hinge_origin": hinge_origin,
            "p_obj": p_obj,
            "R_obj": R_obj,
            "v_lin": v_lin,
            "v_ang": v_ang,
            "p_feat_front": p_feat_front,
            "p_feat_back": p_feat_back,
            "p_hdl_front": p_hdl_front,
            "p_hdl_back": p_hdl_back,
            "d_q": d_q,
            "h_q": h_q,
            "d_v": d_v,
            "h_v": h_v,
            "p_blk": p_blk,
            "R_blk": R_blk,
            "p_brg": p_brg,
            "R_brg": R_brg,
            "phys": phys,
        }

    def finger_pad_positions(
        self,
        bp: torch.Tensor,
        bR: torch.Tensor,
        finger_q: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``(B, 4, 3)`` world positions for ``[left_inner, left_outer, right_inner, right_outer]`` pads.

        Applies the exact ARX palm mounting transform from ``assets/acp_gripper.py``
        (``pos=[0.0415, 0, 0]``, ``quat=[sqrt(0.5), sqrt(0.5), 0, 0]``: +90 deg around wrist X so
        jaw-local Y maps to wrist-local Z) and individual finger slide coordinates ``finger_q[:, 0..3]``.
        Verified to < 0.01 mm against MuJoCo ``mj_kinematics`` on ``{left,right}_finger_{1,2}_pad``
        and < 1 mm against ``edge_grip`` dataset inner-region labels.
        """

        def _side(body_idx: int, q1: torch.Tensor, q2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            p = bp[:, body_idx]
            R = bR[:, body_idx]
            x = torch.full_like(q1, 0.17807)
            y = torch.full_like(q1, 0.0002436)
            z1 = 0.004006 + q1
            z2 = -0.00401 - q2
            p1 = p + mv(R, torch.stack((x, y, z1), dim=-1))
            p2 = p + mv(R, torch.stack((x, y, z2), dim=-1))
            # Dataset inner region matches the pinch midpoint of both pad centers (< 1 mm on edge_grip);
            # outer tracks finger_1 outer pad face along wrist-local Z (the true jaw-opening axis).
            inner = 0.5 * (p1 + p2)
            outer = p1 + 0.004 * R[:, :, 2]
            return inner, outer

        l_in, l_out = _side(LEFT_HAND_IDX, finger_q[:, 0], finger_q[:, 1])
        r_in, r_out = _side(RIGHT_HAND_IDX, finger_q[:, 2], finger_q[:, 3])
        return torch.stack((l_in, l_out, r_in, r_out), dim=1)

    def proprio_step(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        a_prev: torch.Tensor,
        enc_bias: torch.Tensor | None = None,
        obs_noise: dict[str, float] | None = None,
    ) -> torch.Tensor:
        R = quat_to_mat(qpos[:, 3:7])
        w_b = qvel[:, 3:6]
        g_b = -R[:, 2, :]
        q_j = qpos[:, self.robot_q_idx]
        if enc_bias is not None:
            q_j = q_j + enc_bias
        q_rel = q_j - self.ds.default_q.unsqueeze(0)
        fq = qpos[:, self.finger_q_idx]
        fv = qvel[:, self.finger_v_idx]
        grip_ap = torch.stack([fq[:, 0] + fq[:, 1], fq[:, 2] + fq[:, 3]], dim=-1)
        grip_v = torch.stack([fv[:, 0] + fv[:, 1], fv[:, 2] + fv[:, 3]], dim=-1)
        qd_j = qvel[:, self.robot_v_idx]
        if obs_noise is not None:
            n_w = float(obs_noise.get("ang_vel", 0.0))
            n_g = float(obs_noise.get("projected_gravity", 0.0))
            n_q = float(obs_noise.get("joint_pos", 0.0))
            n_qd = float(obs_noise.get("joint_vel", 0.0))
            if n_w > 0.0:
                w_b = w_b + (2.0 * torch.rand_like(w_b) - 1.0) * n_w
            if n_g > 0.0:
                g_b = g_b + (2.0 * torch.rand_like(g_b) - 1.0) * n_g
            if n_q > 0.0:
                q_rel = q_rel + (2.0 * torch.rand_like(q_rel) - 1.0) * n_q
                grip_ap = grip_ap + (2.0 * torch.rand_like(grip_ap) - 1.0) * n_q
            if n_qd > 0.0:
                qd_j = qd_j + (2.0 * torch.rand_like(qd_j) - 1.0) * n_qd
                grip_v = grip_v + (2.0 * torch.rand_like(grip_v) - 1.0) * n_qd
        return torch.cat([w_b, g_b, q_rel, grip_ap, qd_j, grip_v, a_prev], dim=-1)

    def build_generic_obj_obs_and_tokens(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        locked: torch.Tensor,
        frame_idx: torch.Tensor,
        noise_scale: float = 0.0,
        odom_pos: torch.Tensor | None = None,
        odom_yaw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build 46-D generic object observation + 16 live 3D object surface/handle tokens in pelvis yaw frame."""
        ds = self.ds
        B = qpos.shape[0]

        p = odom_pos if odom_pos is not None else qpos[:, 0:3]
        R = quat_to_mat(qpos[:, 3:7])
        RyT = (_yaw_to_rot(odom_yaw) if odom_yaw is not None else yaw_mat(R)).transpose(-1, -2)

        kind = ds.frame_obj_kind[frame_idx]
        st = self.extract_generic_object_state(qpos, qvel, kind)
        phys = st["phys"]
        sz = phys[:, 0:3]
        log_mass = torch.log1p(phys[:, 3:4])
        fric = phys[:, 4:5]
        mob = phys[:, 5:7]          # [is_free, is_hinged]
        has_hdl = phys[:, 7:8]      # [has_handle]
        is_hinged = mob[:, 1:2]

        # Pose & velocity in pelvis yaw frame (15)
        obj_pos_b = mv(RyT, st["p_obj"] - p)
        obj_rot6_b = mat_to_6d(mm(RyT, st["R_obj"]))
        obj_vlin_b = mv(RyT, st["v_lin"])
        obj_vang_b = mv(RyT, st["v_ang"])

        # Articulation descriptor (8): hinge_pos_b(3), hinge_axis_b(3), joint_angle(1), joint_vel(1)
        hinge_pos_b = mv(RyT, st["hinge_origin"] - p) * is_hinged
        hinge_axis_b = mv(RyT, self.door_hinge_axis_w.unsqueeze(0).expand(B, -1)) * is_hinged
        jq = st["d_q"].unsqueeze(-1) * is_hinged
        jv = st["d_v"].unsqueeze(-1) * is_hinged

        # Dual-sided grasp/handle descriptor (10): has_hdl(1), front_b(3), back_b(3), h_q(1), h_v(1), locked(1)
        feat_front_b = mv(RyT, st["p_feat_front"] - p)
        feat_back_b = mv(RyT, st["p_feat_back"] - p)
        hq = st["h_q"].unsqueeze(-1) * has_hdl
        hv = st["h_v"].unsqueeze(-1) * has_hdl
        lk_f = locked.float().unsqueeze(-1) * has_hdl

        # Task-level object goal (6): 0.4 s lookahead object COM pose + yaw delta + handle target
        cid = ds.frame_clip_id[frame_idx]
        clip_end = ds.clip_starts[cid] + ds.clip_lengths[cid] - 1
        f_goal = torch.minimum(frame_idx + 20, clip_end)
        st_g = self.extract_generic_object_state(ds.qpos[f_goal], ds.qvel[f_goal], kind)
        g_obj_pos_b = mv(RyT, st_g["p_obj"] - p)
        g_obj_dyaw = _wrap_pi(_heading(st_g["R_obj"]) - _heading(st["R_obj"]))
        g_hq = st_g["h_q"].unsqueeze(-1) * has_hdl

        if noise_scale > 0.0:
            obj_pos_b = obj_pos_b + (2.0 * torch.rand_like(obj_pos_b) - 1.0) * (0.012 * noise_scale)
            feat_front_b = feat_front_b + (2.0 * torch.rand_like(feat_front_b) - 1.0) * (0.010 * noise_scale)
            feat_back_b = feat_back_b + (2.0 * torch.rand_like(feat_back_b) - 1.0) * (0.010 * noise_scale)

        # No phantom grasp features, even with observation noise enabled.
        feat_front_b = feat_front_b.masked_fill((kind == 3)[:, None], 0)
        feat_back_b = feat_back_b.masked_fill((kind == 3)[:, None], 0)
        obj_obs = torch.cat(
            [
                obj_pos_b, obj_rot6_b, obj_vlin_b, obj_vang_b,               # 15
                sz, log_mass, fric, mob,                                     # 7
                hinge_pos_b, hinge_axis_b, jq, jv,                           # 8
                has_hdl, feat_front_b, feat_back_b, hq, hv, lk_f,            # 10
                g_obj_pos_b, torch.sin(g_obj_dyaw).unsqueeze(-1), torch.cos(g_obj_dyaw).unsqueeze(-1), g_hq,  # 6
            ],
            dim=-1,
        )  # (B, 46)

        # 16 live 3D object tokens in pelvis yaw frame (14 bbox corners/face-centers + front/back grasp features)
        with torch.no_grad():
            local_14 = self.box14_local.unsqueeze(0) * sz.unsqueeze(1)  # (B, 14, 3)
            pts14_w = st["p_obj"].unsqueeze(1) + mv(st["R_obj"].unsqueeze(1), local_14)
            pts14_b = mv(RyT.unsqueeze(1), pts14_w - p.unsqueeze(1))  # (B, 14, 3)
            obj_pts = torch.cat(
                [pts14_b, feat_front_b.detach().unsqueeze(1), feat_back_b.detach().unsqueeze(1)], dim=1
            )  # (B, 16, 3)

        return obj_obs, obj_pts

    def reference_hand_traj(self, qpos: torch.Tensor, frame_idx: torch.Tensor, pos_noise: float = 0.0) -> torch.Tensor:
        """Hand pose and contact over the next second in the current pelvis yaw frame, (B, 120).

        The pose is given with and without contact, so approach, carry and retreat are all commanded. Contact is one
        flag per hand; whether to pinch or press, and the gripper opening, are left to the policy.
        """
        ds = self.ds
        B, K = frame_idx.shape[0], len(HAND_TRAJ_FRAMES)
        cid = ds.frame_clip_id[frame_idx]
        clip_end = ds.clip_starts[cid] + ds.clip_lengths[cid] - 1
        f = torch.stack([torch.minimum(frame_idx + k, clip_end) for k in HAND_TRAJ_FRAMES], dim=1)  # (B, K)
        R_hand = ds.ref_body_rot[f][:, :, self.hand_idx]  # (B, K, 2, 3, 3)
        p_hand = ds.ref_body_pos[f][:, :, self.hand_idx] + mv(R_hand, self.hand_grasp_local.expand(B, K, 2, 3))
        RyT = yaw_mat(quat_to_mat(qpos[:, 3:7])).transpose(-1, -2)[:, None, None]
        pos = mv(RyT, p_hand - qpos[:, None, None, 0:3])
        if pos_noise > 0.0:
            pos = pos + (2.0 * torch.rand((B, 1, 2, 3), device=pos.device) - 1.0) * pos_noise
        flag = ds.region_flag[f]
        contact = (flag[..., self.inner_idx] | flag[..., self.outer_idx]).float()
        cmd = torch.cat((pos, mat_to_6d(mm(RyT, R_hand)), contact.unsqueeze(-1)), dim=-1)
        return cmd.reshape(B, HAND_TRAJ_DIM)

    def hand_contact_reward(self, qpos: torch.Tensor, qvel: torch.Tensor, region_force: torch.Tensor, frame_idx: torch.Tensor):
        """While contact is commanded, reward the reference hand position relative to the object.

        ``region_force``, the measured (B, 13, 3) contact force, is only monitored: how often a commanded contact really
        touches and a free hand touches something. Frames within 0.1 s of a commanded change are skipped.
        """
        ds = self.ds
        cid = ds.frame_clip_id[frame_idx]
        lo = ds.clip_starts[cid]
        hi = lo + ds.clip_lengths[cid] - 1
        f = torch.stack([torch.minimum(torch.maximum(frame_idx + k, lo), hi) for k in (-5, 0, 5)], dim=1)
        want = ds.region_flag[f][..., 9:13].reshape(-1, 3, 2, 2).any(dim=-1)  # (B, 3, 2 hands)
        hold, free = want.all(dim=1).float(), (~want.any(dim=1)).float()

        kind = ds.frame_obj_kind[frame_idx]

        def hands_in_object(q: torch.Tensor, v: torch.Tensor, p_hand: torch.Tensor, R_hand: torch.Tensor) -> torch.Tensor:
            st = self.extract_generic_object_state(q, v, kind)
            anchor = torch.where((kind == 2)[:, None], st["p_feat_front"], st["p_obj"])
            grasp = p_hand + mv(R_hand, self.hand_grasp_local.expand_as(p_hand))
            return mv(st["R_obj"].transpose(-1, -2).unsqueeze(1), grasp - anchor.unsqueeze(1))

        _, _, _, _, _, _, bp, bR, _, _ = self.extract_robot_fk(qpos, qvel)
        rel = hands_in_object(qpos, qvel, bp[:, self.hand_idx], bR[:, self.hand_idx])
        with torch.no_grad():
            rel_ref = hands_in_object(
                ds.qpos[frame_idx], ds.qvel[frame_idx], ds.ref_body_pos[frame_idx][:, self.hand_idx], ds.ref_body_rot[frame_idx][:, self.hand_idx]
            )
        err2 = (rel - rel_ref).square().sum(-1)
        rew = (hold * torch.exp(-err2 / 0.04**2)).sum(-1)
        with torch.no_grad():
            mag = region_force.norm(dim=-1)
            force = torch.stack(
                (mag[:, LEFT_HAND_IDX] + mag[:, 9] + mag[:, 10], mag[:, RIGHT_HAND_IDX] + mag[:, 11] + mag[:, 12]), dim=-1
            )
            on = (force > 1.0).float()
            met = {"hold_ok": (hold * on).sum(), "hold_n": hold.sum(), "free_bad": (free * on).sum(), "free_n": free.sum()}
        return rew, met

    def reference_contact_cond(
        self,
        qpos: torch.Tensor,
        frame_idx: torch.Tensor,
        noise_scale: float = 0.0,
        odom_pos: torch.Tensor | None = None,
        odom_yaw: torch.Tensor | None = None,
        contact_noise: float | None = None,
    ):
        """Ground-truth Stage 1 67-D contact conditioning + targets for planner supervision."""
        ds = self.ds
        B = qpos.shape[0]
        p_true = qpos[:, 0:3]
        R = quat_to_mat(qpos[:, 3:7])
        RyT_true = yaw_mat(R).transpose(-1, -2)
        p_odom = odom_pos if odom_pos is not None else p_true
        RyT_odom = (_yaw_to_rot(odom_yaw) if odom_yaw is not None else yaw_mat(R)).transpose(-1, -2)

        ntgt_w = ds.next_target_w[frame_idx]  # (B, 13, 3)
        nval = ds.next_target_valid[frame_idx]  # (B, 13)
        # Body/foot locomotion targets (0..6) use odometry frame; wrist/gripper manipulation targets (7..12)
        # are observed in egocentric camera frame without global odometry drift.
        ntgt_b_loco = mv(RyT_odom.unsqueeze(1), ntgt_w[:, :7] - p_odom.unsqueeze(1))
        ntgt_b_hand = mv(RyT_true.unsqueeze(1), ntgt_w[:, 7:] - p_true.unsqueeze(1))
        ntgt_b = torch.cat([ntgt_b_loco, ntgt_b_hand], dim=1)
        ntgt_b = torch.where(nval.unsqueeze(-1), ntgt_b, torch.zeros_like(ntgt_b))
        rflag_now = ds.region_flag[frame_idx].float()
        ndt_now = ds.next_target_dt[frame_idx]

        # Pre-clamp gripper target command (0.1 s lookahead)
        cid = ds.frame_clip_id[frame_idx]
        clip_end = ds.clip_starts[cid] + ds.clip_lengths[cid] - 1
        f_look = torch.minimum(frame_idx + 5, clip_end)
        fq_ref = ds.qpos[f_look][:, self.finger_q_idx]
        rf_look = ds.region_flag[f_look]
        l_in_l = rf_look[:, 9].float()
        r_in_l = rf_look[:, 11].float()
        ref_grip_cmd = torch.stack(
            [
                (fq_ref[:, 0] + fq_ref[:, 1] - 0.020 * l_in_l).clamp(0.0, 0.088),
                (fq_ref[:, 2] + fq_ref[:, 3] - 0.020 * r_in_l).clamp(0.0, 0.088),
            ],
            dim=-1,
        )

        c_amp = (0.03 * noise_scale) if contact_noise is None else float(contact_noise)
        ntgt_noisy = ntgt_b
        if c_amp > 0.0:
            # Keep full Table S2 +/-10 cm noise on body/foot targets (0..6), cap fine hand/gripper targets (7..12) at 1.5 cm.
            hand_amp = min(c_amp, 0.015)
            amp_vec = ntgt_b.new_full((1, NUM_REGIONS, 1), c_amp)
            amp_vec[:, 7:, :] = hand_amp
            ntgt_noisy = ntgt_b + (2.0 * torch.rand_like(ntgt_b) - 1.0) * amp_vec
            ntgt_noisy = torch.where(nval.unsqueeze(-1), ntgt_noisy, torch.zeros_like(ntgt_noisy))

        cond = torch.cat([ntgt_noisy.reshape(B, -1), rflag_now, ndt_now, ref_grip_cmd], dim=-1)  # (B, 67)
        return cond, ntgt_b.detach(), nval.detach(), rflag_now.detach(), ndt_now.detach(), ref_grip_cmd.detach()

    def build_obs(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        locked: torch.Tensor,
        prop_hist: torch.Tensor,
        frame_idx: torch.Tensor,
        noise_scale: float = 0.0,
        planner: DynamicAttentionContactPlanner | None = None,
        eta_obs: float = 0.0,
        use_planner_mask: torch.Tensor | None = None,
    ):
        """Build (actor_obs, critic_obs, planner_inputs, ref_planner_targets).

        When ``planner is not None`` and ``eta_obs > 0``, replaces the 67-D reference contact conditioning
        with the planner's autonomous predictions on the selected envs (100% autonomous at ``eta_obs=1.0``!).
        """
        ds = self.ds
        B = qpos.shape[0]
        p = qpos[:, 0:3]
        R = quat_to_mat(qpos[:, 3:7])
        yaw = _heading(R)
        RyT = yaw_mat(R).transpose(-1, -2)

        p_flat = prop_hist.reshape(B, -1)
        scan = self.hmap.sample(p, yaw)
        if noise_scale > 0.0:
            scan = scan + (2.0 * torch.rand_like(scan) - 1.0) * (0.04 * noise_scale)

        g_pos_w = ds.goal_pos_w[frame_idx]
        g_yaw = ds.goal_yaw[frame_idx]
        g_rel = mv(RyT, g_pos_w - p)
        g_cmd = torch.stack([g_rel[:, 0], g_rel[:, 1], _wrap_pi(g_yaw - yaw)], dim=-1)
        g_cmd_in = g_cmd + (2.0 * torch.rand_like(g_cmd) - 1.0) * (0.05 * noise_scale) if noise_scale > 0.0 else g_cmd

        obj_obs, obj_pts = self.build_generic_obj_obs_and_tokens(qpos, qvel, locked, frame_idx, noise_scale=noise_scale)
        ref_cond, tgt_pos_b, tgt_valid, tgt_active, tgt_dt, tgt_grip = self.reference_contact_cond(
            qpos, frame_idx, noise_scale=noise_scale
        )

        ter_pts = None
        cond_in = ref_cond
        if planner is not None and (eta_obs > 0.0 or use_planner_mask is not None):
            with torch.no_grad():
                ter_pts = self.planner_hmap.sample_points(p, yaw)
                if noise_scale > 0.0:
                    ter_pts_in = ter_pts.clone()
                    ter_pts_in[..., 2] = ter_pts_in[..., 2] + torch.randn_like(ter_pts_in[..., 2]) * (0.02 * noise_scale)
                else:
                    ter_pts_in = ter_pts
                p_out = planner(p_flat.detach(), g_cmd_in.detach(), obj_obs.detach(), ter_pts_in, obj_pts)
                plan_cond = planner.pack_contact_cond(p_out)
                if use_planner_mask is None:
                    if eta_obs >= 1.0:
                        cond_in = plan_cond
                    else:
                        use_m = (torch.rand((B, 1), device=qpos.device) < eta_obs).float()
                        cond_in = use_m * plan_cond + (1.0 - use_m) * ref_cond
                else:
                    use_m = use_planner_mask.float().unsqueeze(-1)
                    cond_in = use_m * plan_cond + (1.0 - use_m) * ref_cond

        actor_obs = torch.cat([p_flat, scan, cond_in, g_cmd_in, obj_obs], dim=-1)

        # Privileged critic obs
        kind = ds.frame_obj_kind[frame_idx]
        q_ref = ds.qpos[frame_idx]
        p_ref = q_ref[:, 0:3]
        R_ref = quat_to_mat(q_ref[:, 3:7])
        st_cur = self.extract_generic_object_state(qpos, qvel, kind)
        st_ref = self.extract_generic_object_state(q_ref, ds.qvel[frame_idx], kind)
        v_pelvis_b = mv(R.transpose(-1, -2), qvel[:, 0:3])
        ref_q_err = q_ref[:, self.robot_q_idx] - qpos[:, self.robot_q_idx]
        fq_cur = qpos[:, self.finger_q_idx]
        fq_cur_ref = q_ref[:, self.finger_q_idx]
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
                (ds.locked[frame_idx].float() - locked.float()).unsqueeze(-1),
            ],
            dim=-1,
        )
        critic_obs = torch.cat([actor_obs, v_pelvis_b, ref_q_err, ref_grip_err, ref_pelvis_err, ref_obj_err], dim=-1)

        plan_pack = {
            "proprio": p_flat.detach(),
            "goal": g_cmd.detach(),
            "obj_obs": obj_obs.detach(),
            "obj_pts": obj_pts.detach(),
            "tgt_pos_b": tgt_pos_b,
            "tgt_valid": tgt_valid,
            "tgt_active": tgt_active,
            "tgt_dt": tgt_dt,
            "tgt_grip": tgt_grip,
        }
        return actor_obs, critic_obs, plan_pack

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
        a_prev2: torch.Tensor | None = None,
        bv_prev: torch.Tensor | None = None,
        planned_targets_w: torch.Tensor | None = None,
        planned_mask: torch.Tensor | None = None,
        eta_rew: float | torch.Tensor = 0.0,
        action_scale: float = 0.25,
        stopgrad_contact_acc: bool = False,
    ):
        ds = self.ds
        q_ref = ds.qpos[frame_idx]
        v_ref = ds.qvel[frame_idx]
        kind = ds.frame_obj_kind[frame_idx]

        p, R, _v, _w_b, q_j, qd_j, bp, bR, bv, _bw = self.extract_robot_fk(qpos, qvel)
        p_ref = q_ref[:, 0:3]
        R_ref = quat_to_mat(q_ref[:, 3:7])
        q_j_ref = q_ref[:, self.robot_q_idx]
        qd_j_ref = v_ref[:, self.robot_v_idx]
        bp_ref = ds.ref_body_pos[frame_idx]
        bR_ref = ds.ref_body_rot[frame_idx]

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

        # Tight ARX grasp center tracking (extra sharp sigma=0.06 when inner pad is actively grasping!)
        l_grasp = bp[:, LEFT_HAND_IDX] + mv(bR[:, LEFT_HAND_IDX], self.hand_grasp_local.unsqueeze(0))
        r_grasp = bp[:, RIGHT_HAND_IDX] + mv(bR[:, RIGHT_HAND_IDX], self.hand_grasp_local.unsqueeze(0))
        l_grasp_ref = bp_ref[:, LEFT_HAND_IDX] + mv(bR_ref[:, LEFT_HAND_IDX], self.hand_grasp_local.unsqueeze(0))
        r_grasp_ref = bp_ref[:, RIGHT_HAND_IDX] + mv(bR_ref[:, RIGHT_HAND_IDX], self.hand_grasp_local.unsqueeze(0))
        rf_now = ds.region_flag[frame_idx]
        l_in = rf_now[:, 9].float()
        r_in = rf_now[:, 11].float()
        e_lg = ((l_grasp - l_grasp_ref) ** 2).sum(-1)
        e_rg = ((r_grasp - r_grasp_ref) ** 2).sum(-1)
        r_grasp = (
            1.5 * torch.exp(-(e_lg + e_rg) / (0.25**2))
            + 2.0 * torch.exp(-(e_lg + e_rg) / (0.10**2))
        )
        # High-precision inner-grasp alignment bonus (locks left gripper onto lever_back & jaws onto bridge plank!)
        r_grasp = r_grasp + 1.5 * (l_in * torch.exp(-e_lg / (0.04**2)) + r_in * torch.exp(-e_rg / (0.04**2)))

        # Motorized ARX X5 gripper aperture & clamping-force tracking
        fq = qpos[:, self.finger_q_idx]
        fq_ref = q_ref[:, self.finger_q_idx]
        ap_l, ap_r = fq[:, 0] + fq[:, 1], fq[:, 2] + fq[:, 3]
        ap_l_ref, ap_r_ref = fq_ref[:, 0] + fq_ref[:, 1], fq_ref[:, 2] + fq_ref[:, 3]
        u_grip = 0.044 * (1.0 + torch.tanh(a[:, 29:31]))
        err_l_free = (ap_l - ap_l_ref) ** 2
        err_r_free = (ap_r - ap_r_ref) ** 2
        u_l_clamp_tgt = (ap_l_ref - 0.020).clamp(0.0, 0.088)
        u_r_clamp_tgt = (ap_r_ref - 0.020).clamp(0.0, 0.088)
        # During grasping: penalize BOTH opening too wide (missed grasp) AND closing on empty air (ap < ap_ref - 0.012)!
        err_l_grasp = torch.relu(ap_l - ap_l_ref) ** 2 + torch.relu(ap_l_ref - 0.010 - ap_l) ** 2 + (u_grip[:, 0] - u_l_clamp_tgt) ** 2
        err_r_grasp = torch.relu(ap_r - ap_r_ref) ** 2 + torch.relu(ap_r_ref - 0.010 - ap_r) ** 2 + (u_grip[:, 1] - u_r_clamp_tgt) ** 2
        e_grip = (1.0 - l_in) * err_l_free + l_in * err_l_grasp + (1.0 - r_in) * err_r_free + r_in * err_r_grasp
        r_grip = 1.8 * torch.exp(-e_grip / (0.015**2))

        # Dynamic object & door tracking (generic through NablaEngine multi-tree contact adjoint!)
        st = self.extract_generic_object_state(qpos, qvel, kind)
        st_ref = self.extract_generic_object_state(q_ref, v_ref, kind)
        m_blk = (kind == 0).float()
        m_brg = (kind == 1).float()
        m_door = (kind >= 2).float()

        e_blk_pos = ((st["p_blk"] - st_ref["p_blk"]) ** 2).sum(-1)
        e_blk_ori = rot_angle_sq(st["R_blk"], st_ref["R_blk"])
        r_blk = m_blk * (3.5 * torch.exp(-e_blk_pos / (0.12**2)) + 1.0 * torch.exp(-e_blk_ori / (0.30**2)))

        e_brg_pos = ((st["p_brg"] - st_ref["p_brg"]) ** 2).sum(-1)
        e_brg_ori = rot_angle_sq(st["R_brg"], st_ref["R_brg"])
        r_brg = m_brg * (
            2.0 * torch.exp(-e_brg_pos / (0.30**2))
            + 4.5 * torch.exp(-e_brg_pos / (0.08**2))
            + 1.5 * torch.exp(-e_brg_ori / (0.25**2))
        )

        e_door = (st["d_q"] - st_ref["d_q"]) ** 2
        e_handle = (st["h_q"] - st_ref["h_q"]) ** 2
        # Stronger door-angle tracking (5.0 weight!) so push_return_close pulls door all the way shut & relocks!
        r_door = m_door * 5.0 * torch.exp(-e_door / (0.12**2))
        r_door = r_door + (kind == 2).float() * (
            2.5 * torch.exp(-e_handle / (0.12**2))
            + 0.8 * (locked == ds.locked[frame_idx]).float()
        )
        r_obj = r_blk + r_brg + r_door

        # Official ACP + NablaMimic Table 3 smoothness & contact-acceleration regularization:
        #   action_rate (-0.10 * sum), action_rate_2nd (-0.05 * sum), joint_torque (-1e-5 * sum),
        #   dof_vel_limits (-1.0), contact_acc (-0.01 * sum |dv_b/dt|), plus Stage 2 track_planned_contact (+1.5 * eta_rew).
        da_robot_sum = ((a[:, :29] - a_prev[:, :29]) ** 2).sum(-1)
        da_grip_sum = ((a[:, 29:31] - a_prev[:, 29:31]) ** 2).sum(-1)
        # Gentle gripper anti-saturation penalty prevents a_grip from drifting to +5.6 where tanh' vanishes.
        r_act_rate = -0.10 * da_robot_sum - 0.05 * da_grip_sum - 0.002 * (a[:, 29:31] ** 2).sum(-1)

        if a_prev2 is not None:
            dda_robot_sum = ((a[:, :29] - 2.0 * a_prev[:, :29] + a_prev2[:, :29]) ** 2).sum(-1)
            r_act_rate2 = -0.05 * dda_robot_sum
        else:
            r_act_rate2 = torch.zeros_like(r_act_rate)

        q_tgt = self.ds.default_q.unsqueeze(0) + action_scale * a[:, :29]
        tau = self.nom_kp.unsqueeze(0) * (q_tgt - q_j) - self.nom_kv.unsqueeze(0) * qd_j
        r_torque = -1e-5 * (tau ** 2).sum(-1)
        r_vel_lim = -1.0 * torch.relu(qd_j.abs() - 0.9 * self.dof_vel_limit).clamp(max=1.0).sum(-1)

        if bv_prev is not None:
            bv_cur = bv.detach() if stopgrad_contact_acc else bv
            bv_p = bv_prev.detach() if stopgrad_contact_acc else bv_prev
            acc_b = (bv_cur - bv_p) / self.dt
            c_acc = torch.sqrt((acc_b ** 2).sum(-1) + 1e-4).sum(-1).clamp(max=500.0)
            r_contact_acc = -0.01 * c_acc
        else:
            r_contact_acc = torch.zeros_like(r_act_rate)

        if planned_targets_w is not None and planned_mask is not None and (isinstance(eta_rew, torch.Tensor) or eta_rew > 0.0):
            m9 = planned_mask * rf_now[:, :9].float()
            has_m9 = (m9.sum(-1) > 0.5).float()
            e_plan = (((bp - planned_targets_w) ** 2).sum(-1) * m9).sum(-1)
            r_planned = 1.5 * eta_rew * has_m9 * torch.exp(-e_plan / ((0.25**2) * m9.sum(-1).clamp(min=1.0)))
        else:
            r_planned = torch.zeros_like(r_act_rate)

        lim_viol = (torch.relu(self.ds.jnt_lo - q_j) + torch.relu(q_j - self.ds.jnt_hi)).sum(-1)
        r_limits = -10.0 * lim_viol.clamp(max=30.0)

        e_z = (p[:, 2] - p_ref[:, 2]).abs()
        e_xy = torch.linalg.norm(p[:, :2] - p_ref[:, :2], dim=-1)
        e_pg = torch.linalg.norm(R[:, 2, :] - R_ref[:, 2, :], dim=-1)
        e_foot = torch.maximum(
            torch.linalg.norm(bp[:, LEFT_FOOT_IDX] - bp_ref[:, LEFT_FOOT_IDX], dim=-1),
            torch.linalg.norm(bp[:, RIGHT_FOOT_IDX] - bp_ref[:, RIGHT_FOOT_IDX], dim=-1),
        )
        e_obj_pos = m_blk * torch.sqrt(e_blk_pos + 1e-8) + m_brg * torch.sqrt(e_brg_pos + 1e-8)
        e_door_abs = m_door * torch.sqrt(e_door + 1e-8)

        h_z, h_xy, h_pg, h_foot, h_obj, h_door = 0.35, 0.50, 0.55, 0.42, 0.55, 0.65  # door fail if > ~37 deg off ref!

        def _huber_quad(x: torch.Tensor) -> torch.Tensor:
            return torch.where(x <= 2.0, x * x, 4.0 * x - 4.0)

        pen = (
            _huber_quad(torch.relu(e_z - 0.6 * h_z) / (0.4 * h_z))
            + _huber_quad(torch.relu(e_xy - 0.6 * h_xy) / (0.4 * h_xy))
            + _huber_quad(torch.relu(e_pg - 0.6 * h_pg) / (0.4 * h_pg))
            + _huber_quad(torch.relu(e_foot - 0.6 * h_foot) / (0.4 * h_foot))
            + _huber_quad(torch.relu(e_obj_pos - 0.6 * h_obj) / (0.4 * h_obj))
            + _huber_quad(torch.relu(e_door_abs - 0.6 * h_door) / (0.4 * h_door))
        )
        r_term_pen = -term_penalty_w * pen

        rew = self.dt * (
            r_base_pos + r_base_ori + r_q + r_qd + r_body_pos + r_body_ori + r_grasp + r_grip + r_obj + r_planned
            + r_act_rate + r_act_rate2 + r_torque + r_vel_lim + r_contact_acc + r_limits + r_term_pen
        )

        max_ratio = torch.stack(
            [e_z / h_z, e_xy / h_xy, e_pg / h_pg, e_foot / h_foot, e_obj_pos / h_obj, e_door_abs / h_door], dim=-1
        ).max(dim=-1).values
        d_soft = torch.sigmoid((max_ratio - 1.0) / max(soft_term_softness, 1e-3))
        nonfin = (~torch.isfinite(qpos).all(-1)) | (~torch.isfinite(qvel).all(-1))
        d_soft = torch.where(nonfin, torch.ones_like(d_soft), d_soft)
        failed = (max_ratio > 1.0) | nonfin

        metrics = {
            "r_robot": (r_base_pos + r_base_ori + r_q + r_body_pos + r_grasp).detach(),
            "r_obj": r_obj.detach(),
            "r_grip": r_grip.detach(),
            "da_rms": torch.sqrt((da_robot_sum / 29.0) + 1e-10).detach(),
            "bv_live": bv,
            "e_pelvis_mm": (torch.sqrt(e_base_pos + 1e-10) * 1000.0).detach(),
            "e_blk_cm": (torch.sqrt(e_blk_pos + 1e-10) * 100.0).detach(),
            "e_brg_cm": (torch.sqrt(e_brg_pos + 1e-10) * 100.0).detach(),
            "e_door_deg": (torch.sqrt(e_door + 1e-10) * 57.2958).detach(),
            "e_handle_deg": (torch.sqrt(e_handle + 1e-10) * 57.2958).detach(),
            "m_blk": m_blk.detach(),
            "m_brg": m_brg.detach(),
            "m_door": m_door.detach(),
            "m_handle": (kind == 2).float(),
        }
        return rew, d_soft, failed.detach(), metrics


class PlannerReplayBuffer:
    """GPU ring buffer storing deployable planner supervision tuples (both dataset & on-policy tracker states)."""

    def __init__(self, capacity: int, device: torch.device | str):
        self.cap = capacity
        self.device = torch.device(device)
        self.proprio = torch.zeros((capacity, PROPRIO_FLAT_DIM), dtype=torch.float32, device=self.device)
        self.goal = torch.zeros((capacity, GOAL_DIM), dtype=torch.float32, device=self.device)
        self.obj_obs = torch.zeros((capacity, GENERIC_OBJ_DIM), dtype=torch.float32, device=self.device)
        self.ter_pts = torch.zeros((capacity, PLANNER_SCAN_PTS, 3), dtype=torch.float32, device=self.device)
        self.obj_pts = torch.zeros((capacity, OBJ_TOKENS, 3), dtype=torch.float32, device=self.device)
        self.tgt_pos_b = torch.zeros((capacity, NUM_REGIONS, 3), dtype=torch.float32, device=self.device)
        self.tgt_valid = torch.zeros((capacity, NUM_REGIONS), dtype=torch.bool, device=self.device)
        self.tgt_active = torch.zeros((capacity, NUM_REGIONS), dtype=torch.float32, device=self.device)
        self.tgt_dt = torch.zeros((capacity, NUM_REGIONS), dtype=torch.float32, device=self.device)
        self.tgt_grip = torch.zeros((capacity, 2), dtype=torch.float32, device=self.device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add(self, pack: dict[str, torch.Tensor], ter_pts: torch.Tensor) -> None:
        n = pack["proprio"].shape[0]
        if n == 0:
            return
        idx = (torch.arange(n, device=self.device) + self.ptr) % self.cap
        self.proprio[idx] = pack["proprio"]
        self.goal[idx] = pack["goal"]
        self.obj_obs[idx] = pack["obj_obs"]
        self.ter_pts[idx] = ter_pts
        self.obj_pts[idx] = pack["obj_pts"]
        self.tgt_pos_b[idx] = pack["tgt_pos_b"]
        self.tgt_valid[idx] = pack["tgt_valid"]
        self.tgt_active[idx] = pack["tgt_active"]
        self.tgt_dt[idx] = pack["tgt_dt"]
        self.tgt_grip[idx] = pack["tgt_grip"]
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)

    @torch.no_grad()
    def sample(self, batch: int):
        idx = torch.randint(0, self.size, (batch,), device=self.device)
        return (
            self.proprio[idx],
            self.goal[idx],
            self.obj_obs[idx],
            self.ter_pts[idx],
            self.obj_pts[idx],
            self.tgt_pos_b[idx],
            self.tgt_valid[idx],
            self.tgt_active[idx],
            self.tgt_dt[idx],
            self.tgt_grip[idx],
        )


@dataclass
class Stage2Config:
    dataset: str = "/home/duanxin/DataHHD/datasets/acp/g1_arx_contacts"
    run_name: str = "arx_generic_s1s2_v1"
    log_root: str = "logs/instinct_rl/g1AcpArxStage2V1"
    arch: str = "sm_86"
    stage: int = 1  # 1 = Generic Stage 1, 2 = Planner + Tracker Annealing Stage 2
    auto_stage2: bool = True  # Automatically chain into Stage 2 after Stage 1 finishes!
    load_stage1: str = ""
    num_envs: int = 1024
    bptt_batch: int = 1024
    horizon: int = 16
    s1_iters: int = 4000
    s2_pretrain_steps: int = 1200
    s2_iters: int = 4000
    s2_eta_warmup_iters: int = 2000  # Anneal eta_obs 0.0 -> 1.0 over first 2000 Stage 2 iters
    action_scale: float = 0.25
    action_noise: float = 0.04
    imagine_action_noise: float = 0.04
    gamma: float = 0.99
    lam: float = 0.95
    pods_steps: int = 8
    pods_batch: int = 8192
    pods_lr: float = 6e-4
    pods_step_rms: float = 0.03
    pods_step_floor: float = 0.08
    pods_clip: float = 3.0
    pods_max_rad: float = 0.15
    soft_term_softness: float = 0.05
    ring_buffer_steps: int = 32
    actor_ema: float = 0.005
    critic_lr: float = 5e-4
    critic_epochs: int = 4
    critic_minibatches: int = 4
    v_max: float = 42.0
    term_penalty: float = 0.5
    planner_lr: float = 1e-3
    planner_batch: int = 512
    planner_updates_per_iter: int = 2
    dr_scale: float = 1.0
    obs_noise_scale: float = 0.5
    eval_interval: int = 500
    save_interval: int = 500
    log_interval: int = 25
    seed: int = 42


@torch.no_grad()
def evaluate_real_mujoco_generic(
    ac: ActorCritic,
    helper: GenericArxEnvHelper,
    ds: ArxDynamicDataset,
    meta: dict,
    action_scale: float = 0.25,
    planner: DynamicAttentionContactPlanner | None = None,
    eta_obs: float = 0.0,
) -> dict:
    """Deterministic full-clip evaluation in REAL MuJoCo (Stage 1 ref OR Stage 2 100% autonomous planner!)."""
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
        p0 = helper.proprio_step(q_t, v_t, a_prev)
        prop_hist = p0.unsqueeze(1).expand(1, PROPRIO_HIST, -1).clone()

        pelvis_errs, obj_errs, handle_errs = [], [], []
        steps_done = 0
        for step in range(L - 1):
            f_idx = torch.tensor([s0 + step], dtype=torch.long, device=dev)
            lk_t = torch.tensor([locked], dtype=torch.bool, device=dev)
            obs, _, _ = helper.build_obs(
                q_t, v_t, lk_t, prop_hist, f_idx, noise_scale=0.0, planner=planner, eta_obs=eta_obs
            )
            a = ac.act(obs)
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
            "obj_unit": "deg" if kind >= 2 else "cm",
            "handle_deg": float(np.mean(handle_errs)) if handle_errs else 0.0,
        }
    ac.train()
    if planner is not None:
        planner.train()
    return results


def run_training(cfg: Stage2Config) -> None:
    from nablaengine import torch_ffi

    from instinct_mj.rl.acp.arx_dynamic_train import AdaptiveBinSampler

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda")

    meta_path, meta = build_or_load_arx_dynamic_nabla(arch=cfg.arch, with_dr=True)
    info = torch_ffi.init(device="cuda", artifact=meta["artifact"])
    torch_ffi.set_terrain(make_nabla_terrain(), device="cuda")

    ds = load_arx_dynamic_dataset(cfg.dataset, meta, device=device)
    helper = GenericArxEnvHelper(ds, meta, device=device)
    sampler = AdaptiveBinSampler(ds, bin_frames=50, device=device)

    ac = ActorCritic().to(device)
    ac_ema = ActorCritic().to(device)
    ac_ema.load_state_dict(ac.state_dict())
    for p in ac_ema.parameters():
        p.requires_grad_(False)

    planner = DynamicAttentionContactPlanner().to(device)
    opt_planner = torch.optim.AdamW(planner.parameters(), lr=cfg.planner_lr, weight_decay=1e-4)
    plan_buf = PlannerReplayBuffer(capacity=150_000, device=device)

    if cfg.load_stage1:
        ck = torch.load(cfg.load_stage1, map_location=device, weights_only=False)
        ac.load_state_dict(ck["ac"])
        ac_ema.load_state_dict(ck.get("ac_ema", ck["ac"]))
        if "planner" in ck:
            planner.load_state_dict(ck["planner"])
        print(f"[INFO] Loaded Stage 1 checkpoint: {cfg.load_stage1}", flush=True)

    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path(cfg.log_root) / f"{stamp}_{cfg.run_name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(
        f"[INFO] Generic Dynamic ARX ACP ready: stage={cfg.stage} auto_s2={cfg.auto_stage2} | "
        f"actor_obs={ACTOR_OBS_DIM} critic_obs={CRITIC_OBS_DIM} obj_obs={GENERIC_OBJ_DIM} | log_dir={log_dir}",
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

    # Vectorized env state + ring buffer
    pw_env, fric_env, bias_env = sample_dr(N)
    frame_env, bin_env = sampler.sample(N)
    q_env = ds.qpos[frame_env].clone()
    v_env = ds.qvel[frame_env].clone()
    w_env = torch.zeros_like(v_env)
    lk_env = ds.locked[frame_env].clone()
    a_prev_env = torch.zeros((N, ACT_DIM), dtype=torch.float32, device=device)
    hist_env = helper.proprio_step(q_env, v_env, a_prev_env, bias_env).unsqueeze(1).expand(N, PROPRIO_HIST, -1).clone()
    ep_len_env = torch.zeros((N,), dtype=torch.long, device=device)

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
        p0 = helper.proprio_step(q_env[ids], v_env[ids], a_prev_env[ids], bias_env[ids])
        hist_env[ids] = p0.unsqueeze(1).expand(m, PROPRIO_HIST, -1)
        ep_len_env[ids] = 0

    def _value_bound(v: torch.Tensor) -> torch.Tensor:
        return cfg.v_max * torch.tanh(v / cfg.v_max)

    def _run_phase(phase_stage: int, total_iters: int) -> Path:
        nonlocal buf_ptr, buf_len, q_env, v_env, w_env, lk_env, frame_env, a_prev_env, hist_env, ep_len_env

        opt_pods = torch.optim.Adam(ac.actor.parameters(), lr=cfg.pods_lr * (0.5 if phase_stage == 2 else 1.0))
        opt_critic = torch.optim.Adam(ac.critic.parameters(), lr=cfg.critic_lr)
        best_pct = -1.0
        best_path = log_dir / f"best_stage{phase_stage}.pt"

        # If starting Stage 2: seed planner replay buffer by rolling out the Stage 1 tracker & pre-train planner!
        if phase_stage == 2:
            print("\n========== STAGE 2: COLLECTING & PRE-TRAINING DYNAMIC ATTENTION PLANNER ==========", flush=True)
            reset_envs(torch.arange(N, device=device))
            with torch.no_grad():
                for step_c in range(60):
                    obs_c, _, ppack = helper.build_obs(
                        q_env, v_env, lk_env, hist_env, frame_env, noise_scale=cfg.obs_noise_scale
                    )
                    ter_pts = helper.planner_hmap.sample_points(q_env[:, 0:3], _heading(quat_to_mat(q_env[:, 3:7])))
                    planner.proprio_norm.update(ppack["proprio"])
                    planner.obj_norm.update(ppack["obj_obs"])
                    plan_buf.add(ppack, ter_pts)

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
            for ps in range(1, cfg.s2_pretrain_steps + 1):
                pr, gl, oo, tp, op, tpos, tval, tact, tdt, tgrp = plan_buf.sample(cfg.planner_batch)
                tp_in = tp.clone()
                tp_in[..., 2] += torch.randn_like(tp_in[..., 2]) * 0.015
                out = planner(pr, gl, oo, tp_in, op)
                loss_pl, pmet = compute_planner_loss(out, tpos, tval, tact, tdt, tgrp)
                opt_planner.zero_grad(set_to_none=True)
                loss_pl.backward()
                torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
                opt_planner.step()
                if ps % 200 == 0 or ps == 1:
                    print(
                        f"[S2-PLANNER PRETRAIN] step={ps:4d}/{cfg.s2_pretrain_steps} ({time.time()-t_p0:.1f}s) | "
                        f"loss={pmet['loss']:.3f} pos={pmet['pos_cm']:.2f}cm act_acc={pmet['act_acc']:.1f}% grip={pmet['grip_mm']:.2f}mm",
                        flush=True,
                    )
            # Immediate zero-shot autonomous (eta=1.0) real MuJoCo check BEFORE annealing!
            res0 = evaluate_real_mujoco_generic(ac_ema, helper, ds, meta, cfg.action_scale, planner=planner, eta_obs=1.0)
            pct0 = float(np.mean([r["pct"] for r in res0.values()]))
            print(f"=== S2 ZERO-SHOT AUTONOMOUS EVAL (eta=1.0 BEFORE annealing): {pct0:.1f}% ===", flush=True)
            for cname, r in res0.items():
                extra = f" hdl={r['handle_deg']:.1f}deg" if r["obj_unit"] == "deg" else ""
                print(f"  {cname:20s}: {r['pct']:5.1f}% ({r['steps']:4d}/{r['total']:4d}) | pelv={r['pelvis_mm']:5.1f}mm | obj={r['obj_err']:5.2f}{r['obj_unit']}{extra}", flush=True)

        ep_lens_hist: list[float] = []
        ep_fail_hist: list[float] = []
        t_start = time.time()

        def _cos(it_now: int, floor: float) -> float:
            if it_now >= total_iters:
                return floor
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * it_now / total_iters))

        for it in range(1, total_iters + 1):
            eta_obs = 0.0 if phase_stage == 1 else min(1.0, float(it) / max(1.0, float(cfg.s2_eta_warmup_iters)))
            active_planner = planner if phase_stage == 2 else None

            # 1. Collection
            with torch.no_grad():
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

                obs_c, cobs_c, ppack_c = helper.build_obs(
                    q_env, v_env, lk_env, hist_env, frame_env,
                    noise_scale=cfg.obs_noise_scale, planner=active_planner, eta_obs=eta_obs,
                )
                if phase_stage == 1 and it <= 3000:
                    ac.actor_norm.update(obs_c)
                ac.critic_norm.update(cobs_c)
                if phase_stage == 2:
                    # Feed live on-policy states back into planner replay buffer!
                    ter_pts_c = helper.planner_hmap.sample_points(q_env[:, 0:3], _heading(quat_to_mat(q_env[:, 3:7])))
                    plan_buf.add(ppack_c, ter_pts_c)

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
                hist_env = torch.cat(
                    [hist_env[:, 1:], helper.proprio_step(q_env, v_env, a_prev_env, bias_env).unsqueeze(1)], dim=1
                )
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

            # 2. Online Planner update in Stage 2
            pmet = None
            if phase_stage == 2 and plan_buf.size >= cfg.planner_batch:
                planner.train()
                for _ in range(cfg.planner_updates_per_iter):
                    pr, gl, oo, tp, op, tpos, tval, tact, tdt, tgrp = plan_buf.sample(cfg.planner_batch)
                    tp_in = tp.clone()
                    tp_in[..., 2] += torch.randn_like(tp_in[..., 2]) * 0.015
                    out_p = planner(pr, gl, oo, tp_in, op)
                    loss_pl, pmet = compute_planner_loss(out_p, tpos, tval, tact, tdt, tgrp)
                    opt_planner.zero_grad(set_to_none=True)
                    loss_pl.backward()
                    torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
                    opt_planner.step()
                planner.eval()

            # 3. Official NablaMimic Closed-Loop PODS + Randomized Smoothing BPTT
            B = cfg.bptt_batch
            HZ = cfg.horizon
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
            use_plan_b = (torch.rand((B,), device=device) < eta_obs) if phase_stage == 2 else None

            for p_ in ac.parameters():
                p_.requires_grad_(False)
            delta = torch.zeros((HZ, B, ACT_DIM), dtype=torch.float32, device=device, requires_grad=True)
            obs_list, cobs_list, a_pi_list, rew_list, dsoft_list = [], [], [], [], []
            met_acc = {"r_robot": 0.0, "r_obj": 0.0, "r_grip": 0.0, "e_pelvis_mm": 0.0,
                       "e_blk_cm": 0.0, "e_brg_cm": 0.0, "e_door_deg": 0.0, "e_handle_deg": 0.0}
            cnt_acc = {"blk": 0.0, "brg": 0.0, "door": 0.0}

            for t in range(HZ):
                obs_t, cobs_t, _ = helper.build_obs(
                    q_b, v_b, lk_b, hist_b, f_b,
                    noise_scale=cfg.obs_noise_scale, planner=active_planner,
                    eta_obs=eta_obs, use_planner_mask=use_plan_b,
                )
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

            _, cobs_H, _ = helper.build_obs(
                q_b, v_b, lk_b, hist_b, f_b, noise_scale=0.0,
                planner=active_planner, eta_obs=eta_obs, use_planner_mask=use_plan_b,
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
            step_rms = cfg.pods_step_rms * (0.6 if phase_stage == 2 else 1.0) * _cos(it, cfg.pods_step_floor)
            lr_now = cfg.pods_lr * (0.5 if phase_stage == 2 else 1.0) * _cos(it, 0.1)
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

            # Critic update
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
                ema_tau = 1.0 if (phase_stage == 1 and it <= 50) else cfg.actor_ema
                for pt, ps in zip(ac_ema.parameters(), ac.parameters()):
                    pt.data.mul_(1.0 - ema_tau).add_(ps.data, alpha=ema_tau)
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
                pstr = f" | eta={eta_obs:.2f} pl_pos={pmet['pos_cm']:.1f}cm pl_acc={pmet['act_acc']:.0f}%" if pmet else ""
                print(
                    f"[S{phase_stage}] it={it:5d}/{total_iters} ({its:.2f} it/s) | "
                    f"J={J.mean().item():6.2f} surv={cT.mean().item():.3f} | "
                    f"r_rob={met_acc['r_robot']/HZ:4.2f} r_obj={met_acc['r_obj']/HZ:4.2f} r_grp={met_acc['r_grip']/HZ:4.2f} | "
                    f"pelv={met_acc['e_pelvis_mm']/HZ:4.1f}mm blk={blk_cm:4.1f}cm brg={brg_cm:4.1f}cm door={door_deg:4.1f}deg hdl={hdl_deg:4.1f}deg | "
                    f"ep={ep_l:5.1f} fail={ep_f:.2f} vl={v_loss_val:.3f}{pstr}",
                    flush=True,
                )

            if it % cfg.save_interval == 0 or it == total_iters:
                ck_p = log_dir / f"s{phase_stage}_model_{it}.pt"
                torch.save(
                    {
                        "stage": phase_stage,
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

            if it % cfg.eval_interval == 0 or it == total_iters:
                eval_eta = 0.0 if phase_stage == 1 else 1.0
                eval_pl = planner if phase_stage == 2 else None
                res_raw = evaluate_real_mujoco_generic(ac, helper, ds, meta, cfg.action_scale, planner=eval_pl, eta_obs=eval_eta)
                res_ema = evaluate_real_mujoco_generic(ac_ema, helper, ds, meta, cfg.action_scale, planner=eval_pl, eta_obs=eval_eta)
                pct_raw = float(np.mean([r["pct"] for r in res_raw.values()]))
                pct_ema = float(np.mean([r["pct"] for r in res_ema.values()]))
                use_ema = pct_ema >= pct_raw
                res = res_ema if use_ema else res_raw
                mean_pct = max(pct_raw, pct_ema)
                tag = "EMA" if use_ema else "RAW"
                mode_lbl = "S1-REF" if phase_stage == 1 else "S2-AUTONOMOUS(eta=1.0)"
                print(
                    f"=== REAL MUJOCO {mode_lbl} EVAL @ it={it} ({tag}: {mean_pct:.1f}% | raw={pct_raw:.1f}% ema={pct_ema:.1f}%) ===",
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
                            "stage": phase_stage,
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
                    print(f"[BEST S{phase_stage}] {best_path} ({tag} {best_pct:.1f}%)", flush=True)

        return best_path

    if cfg.stage == 1:
        best_s1 = _run_phase(1, cfg.s1_iters)
        if cfg.auto_stage2:
            # Load best Stage 1 EMA/RAW weights cleanly before Stage 2!
            ck1 = torch.load(best_s1, map_location=device, weights_only=False)
            ac.load_state_dict(ck1["ac"])
            ac_ema.load_state_dict(ck1["ac"])
            _run_phase(2, cfg.s2_iters)
    else:
        _run_phase(2, cfg.s2_iters)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="/home/duanxin/DataHHD/datasets/acp/g1_arx_contacts")
    p.add_argument("--run-name", default="arx_generic_s1s2_v1")
    p.add_argument("--log-root", default="logs/instinct_rl/g1AcpArxStage2V1")
    p.add_argument("--stage", type=int, choices=(1, 2), default=1)
    p.add_argument("--no-auto-stage2", action="store_true")
    p.add_argument("--load-stage1", default="")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--bptt-batch", type=int, default=1024)
    p.add_argument("--s1-iters", type=int, default=4000)
    p.add_argument("--s2-pretrain-steps", type=int, default=1200)
    p.add_argument("--s2-iters", type=int, default=4000)
    p.add_argument("--s2-eta-warmup-iters", type=int, default=2000)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = Stage2Config(
        dataset=args.dataset,
        run_name=args.run_name,
        log_root=args.log_root,
        stage=args.stage,
        auto_stage2=not args.no_auto_stage2,
        load_stage1=args.load_stage1,
        num_envs=args.num_envs,
        bptt_batch=args.bptt_batch,
        s1_iters=args.s1_iters,
        s2_pretrain_steps=args.s2_pretrain_steps,
        s2_iters=args.s2_iters,
        s2_eta_warmup_iters=args.s2_eta_warmup_iters,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
        seed=args.seed,
    )
    run_training(cfg)


if __name__ == "__main__":
    main()
