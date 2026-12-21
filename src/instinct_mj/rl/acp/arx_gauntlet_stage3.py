"""Dual-camera Stage 3 with two locks, a handle-free door and the edge_grip crossing."""

from __future__ import annotations

import copy
import itertools
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from nablaengine import torch_ffi
from nablaengine.sensors.torch_rays import SceneRays

from instinct_mj.rl.acp import arx_gauntlet_scene as scene
from instinct_mj.rl.acp.arx_dualcam_acp import (
    DEPTH_HIST_LEN,
    DualCamAttentionContactPlanner,
    DualCamTrackerAC,
    DualDepthCameraGPU,
    assemble_dualcam_obs,
    configure_arx_networks,
)
from instinct_mj.rl.acp.arx_dualcam_stage3 import (
    Stage3Config,
    _opening_clips,
    assemble_stage3_free_obs,
    compute_stage3_free_reward_and_done,
)
from instinct_mj.rl.acp.arx_dynamic_scene import TILE_ORIGINS, load_arx_dynamic_dataset
from instinct_mj.rl.acp.arx_dynamic_stage2 import (
    ACT_DIM,
    LEFT_HAND_IDX,
    PROPRIO_HIST,
    RIGHT_HAND_IDX,
    GenericArxEnvHelper,
)
from instinct_mj.rl.acp.optim import CapturedUpdate
from instinct_mj.rl.acp.runner import lambda_return_targets
from instinct_mj.rl.nablamimic.ops import pods_compute_targets
from instinct_mj.rl.supermimic.rotations import mv, quat_to_mat, yaw_mat

DEFAULT_CKPT = "/tmp/arx_s2_4000/dual_s2_model_4000_local.pt"
DEFAULT_DATA = "/home/duanxin/DataHHD/datasets/acp/g1_arx_contacts_stride"


@dataclass
class Config(Stage3Config):
    dataset: str = DEFAULT_DATA
    load_stage2: str = DEFAULT_CKPT
    run_name: str = "arx_gauntlet"
    free_frac: float = 0.70
    action_blend: float = (
        0.95  # 1.0 disables filtering. Gripper commands always pass through.
    )
    anchor: float = 0.08
    rate: float = 0.08
    acceleration: float = 0.04
    action_noise: float = 0.025
    imagine_action_noise: float = 0.025
    pods_step_rms: float = 0.025
    critic_warmup_steps: int = 0
    verify: bool = False
    log_interval: int = 10
    # Free resets only. Warm starts below are conditional on the sampled stage.
    stage_fractions: tuple[float, float, float, float] = (0.25, 0.40, 0.175, 0.175)
    bridge_start: float = 0.5
    max_ep_steps: int = 900
    collect_steps: int = 4
    stall_steps: int = 450
    interaction_start: float = 0.5


class GauntletCamera(DualDepthCameraGPU):
    def __init__(self, meta, ds):
        super().__init__(meta, ds)
        self.sr = SceneRays("cuda", terrain=scene.terrain(), cell=0.5)


def handle_columns(x, indices):
    """Insert a zero in the push door column without adding a phantom joint."""
    real = x[:, indices]
    return torch.stack(
        [
            real[:, scene.HANDLE_DOORS.index(i)]
            if has
            else torch.zeros_like(real[:, 0])
            for i, has in enumerate(scene.DOOR_HAS_HANDLE)
        ],
        dim=-1,
    )


def map_edge_grip(ds, meta):
    """Rigidly move Tile 2 into the corridor. Free-joint angular rates are body-local."""
    edge = ds.frame_obj_kind == 1
    origin = ds.qpos.new_tensor(TILE_ORIGINS[2])
    target = ds.qpos.new_tensor(scene.GAP)
    flip = ds.qpos.new_tensor([-1.0, -1.0, 1.0])

    def point(x):
        return (x - origin) * flip + target

    for a, b in ((0, 0), (meta["bridge_qadr"], meta["bridge_vadr"])):
        ds.qpos[edge, a : a + 3] = point(ds.qpos[edge, a : a + 3])
        w, x, y, z = ds.qpos[edge, a + 3 : a + 7].unbind(-1)
        ds.qpos[edge, a + 3 : a + 7] = torch.stack((-z, -y, x, w), -1)
        ds.qvel[edge, b : b + 3] *= flip
    ds.frame_tile_origin[edge] = target
    ds.goal_pos_w[edge] = point(ds.goal_pos_w[edge])
    ds.goal_yaw[edge] += math.pi
    ds.ref_body_pos[edge] = point(ds.ref_body_pos[edge])
    ds.ref_body_rot[edge] *= flip[:, None]
    for pos, valid in (
        (ds.region_pos_w, ds.region_flag),
        (ds.next_target_w, ds.next_target_valid),
    ):
        mask = edge[:, None] & valid
        pos[mask] = point(pos[mask])
    ds.qpos[~edge, meta["bridge_qadr"] : meta["bridge_qadr"] + 7] = ds.qpos.new_tensor(
        scene.PLANK_START
    )


class Course:
    def __init__(self, meta, cfg, *, evaluation=False):
        if not 0 < cfg.action_blend <= 1:
            raise ValueError("action_blend must be in (0,1]")
        if min(cfg.stage_fractions) < 0 or not math.isclose(
            sum(cfg.stage_fractions), 1.0
        ):
            raise ValueError("stage_fractions must be nonnegative and sum to one")
        self.stage_cdf = torch.tensor(cfg.stage_fractions, device="cuda").cumsum(0)[:-1]
        self.cfg = cfg
        self.meta = meta
        self.iter_progress = 0.0
        # Stage 2's generic helpers read both free-object channels before
        # masking by kind. Only bridge and door clips are sampled here. The
        # unused block channel can share the plank slice without a physics body.
        view = dict(
            meta,
            block_qadr=meta["bridge_qadr"],
            block_vadr=meta["bridge_vadr"],
            push_door_qadr=meta["doors_q_idx"][1],
            push_door_vadr=meta["doors_v_idx"][1],
            push_origin=[scene.DOORS[1], 0.0, 0.0],
        )
        ds = self.ds = load_arx_dynamic_dataset(cfg.dataset, view)
        map_edge_grip(ds, meta)
        self.helper = GenericArxEnvHelper(ds, view)
        self.cam = GauntletCamera(view, ds)
        self.plank = slice(meta["bridge_qadr"], meta["bridge_qadr"] + 7)
        self.handle_vel = torch.tensor(meta["handles_v_idx"], device="cuda")
        self.has_handle = torch.tensor(scene.DOOR_HAS_HANDLE, device="cuda")
        self.target = torch.tensor(scene.PLANK_TARGET, device="cuda")
        self.pick = torch.tensor(
            [scene.GAP[0] + 0.61, scene.GAP[1], 0.76], device="cuda"
        )
        self.rest = torch.tensor(scene.PLANK_START, device="cuda")
        self.seated = self.rest.new_tensor([*scene.PLANK_TARGET, 0, 0, 0, 1])
        self.hinges = self.cam.hinges
        self.angles = self.cam.angles
        self.handles = self.cam.handles
        self.vel = torch.tensor(meta["doors_v_idx"], device="cuda")
        # Stage 2 encodes a clockwise door swing as a negative yaw delta.
        # The token specifies intent and never reads the simulated hinge state.
        self.token = torch.tensor(
            [0.56, -0.23, 0.28, math.sin(-0.12), math.cos(-0.12), 0.20], device="cuda"
        )
        # The privileged scanner uses the course footprint, without the old training tiles.
        hm = self.helper.hmap
        boxes = scene.terrain().boxes
        hm.bmin = torch.tensor(
            boxes[:, :2] - boxes[:, 12:14], device="cuda", dtype=torch.float32
        )
        hm.bmax = torch.tensor(
            boxes[:, :2] + boxes[:, 12:14], device="cuda", dtype=torch.float32
        )
        hm.btop = torch.tensor(
            boxes[:, 2] + boxes[:, 14], device="cuda", dtype=torch.float32
        )
        clips = _opening_clips(ds)
        stand_idx = next(
            (i for i in clips if ds.clip_names[i].startswith("open_go")), clips[0]
        )
        self.stand = ds.qpos[ds.clip_starts[stand_idx]].clone()
        self.door_demo = torch.cat(
            [
                torch.arange(
                    int(ds.clip_starts[c]),
                    int(ds.clip_starts[c] + ds.clip_lengths[c]) - 20,
                    device="cuda",
                )
                for c in clips
            ]
        )
        edge = ds.clip_names.index("edge_grip")
        self.edge = torch.arange(
            int(ds.clip_starts[edge]),
            int(ds.clip_starts[edge] + ds.clip_lengths[edge]) - 20,
            device="cuda",
        )
        self.demo = torch.cat((self.door_demo, self.edge))
        # Free warm starts only take a state. Future labels are restricted
        # to the regularization rows.
        approach = ds.qpos[self.door_demo, 0] - self.hinges[0]
        self.reach = self.door_demo[
            (approach > 0.22) & (approach < 0.60) & ds.locked[self.door_demo].bool()
        ]
        if not len(self.reach) and cfg.interaction_start and not evaluation:
            raise ValueError("No locked approach frames")
        self.pickup = self.edge[
            (ds.qpos[self.edge, 0] > scene.GAP[0] + 0.4)
            & ~scene.bridge_ready(ds.qpos[self.edge, self.plank])
        ]
        self.policy = DualCamTrackerAC().cuda()
        self.ema = DualCamTrackerAC().cuda()
        self.planner = DualCamAttentionContactPlanner().cuda()
        ck = torch.load(cfg.load_stage2, map_location="cuda", weights_only=False)
        if evaluation and isinstance(ck.get("cfg"), dict):
            for k in ("action_scale", "action_blend"):
                setattr(cfg, k, ck["cfg"].get(k, getattr(cfg, k)))
        self.policy.load_state_dict(ck.get("ac_ema", ck["ac"]))
        self.ema.load_state_dict(self.policy.state_dict())
        self.teacher = copy.deepcopy(self.policy).eval().requires_grad_(False)
        self.planner.load_state_dict(ck["planner"])
        self.planner.eval().requires_grad_(False)
        self.ema.requires_grad_(False)
        configure_arx_networks(self.policy, self.ema, self.planner, cfg)
        self.teacher.use_bf16 = cfg.use_bf16
        if cfg.use_compile:
            for m in (self.teacher.actor, self.teacher.down_enc):
                m.compile(dynamic=False, options={"triton.cudagraphs": False})

    def apply_action(self, action, previous):
        # Identical differentiable servo command for collection, imagination and evaluation.
        joints = torch.lerp(previous[:, :29], action[:, :29], self.cfg.action_blend)
        return torch.cat((joints, action[:, 29:]), -1)

    def latch(self, q, v, locked):
        return scene.latch_state(
            locked, q[:, self.angles], handle_columns(q, self.handles), v[:, self.vel]
        )

    def standing_pose(self, yaw):
        """Rotate the entire stance around world Z, retaining both sole heights."""
        q = self.stand.expand(len(yaw), -1).clone()
        R = quat_to_mat(self.stand[None, 3:7])[0]
        half = 0.5 * (yaw - torch.atan2(R[1, 0], R[0, 0]))
        c, s = half.cos(), half.sin()
        w, x, y, z = self.stand[3:7].unbind()
        q[:, 3:7] = torch.stack(
            (c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w), dim=1
        )
        return q

    def starting_state(self, n, ref):
        def rand(*shape):
            return torch.rand(*shape, device="cuda")

        f = self.demo[torch.randint(len(self.demo), (n,), device="cuda")]
        q = self.standing_pose(math.pi + 0.36 * (rand(n) - 0.5))
        v = q.new_zeros(n, self.meta["nv"])
        # Stratify the free rows, even in small reset batches. A random phase
        # makes single-world resets follow the same categorical distribution.
        free = (~ref).long()
        quantile = ((free.cumsum(0) - 1) / free.sum().clamp_min(1) + rand(1)) % 1
        stage = torch.bucketize(quantile, self.stage_cdf, right=True)
        stage = torch.where(ref, 0, stage)
        gap, last = stage == 1, stage == 3
        origin = self.hinges[(stage - 1).clamp_min(0)]
        q[:, 0] = torch.where(gap, self.pick[0] + 0.35, origin + 0.70) + rand(n) * 0.68
        q[:, 1] = torch.where(gap, -0.67, -0.91) + rand(n) * 0.38
        q[:, self.angles] = 0.0
        q[:, self.handles] = 0.0
        q[:, self.plank] = self.rest
        warm = rand(n)
        mid = stage == 2
        can_reach = (stage == 0) | last | (mid & bool(scene.DOOR_HAS_HANDLE[1]))
        # Anneal warm-start fractions from configured value -> 0 over the first 60% of training
        # so late training is 100% cold standing starts (matching deployment).
        warm_scale = max(0.0, 1.0 - self.iter_progress / 0.60)
        reach = ~ref & can_reach & (warm < self.cfg.interaction_start * warm_scale)
        pickup = gap & (warm < self.cfg.bridge_start * warm_scale)
        for pool, ids in ((self.reach, reach), (self.pickup, pickup)):
            if len(pool):
                src = pool[torch.randint(len(pool), (n,), device=q.device)][ids]
                q[ids] = self.ds.qpos[src]
                v[ids] = self.ds.qvel[src]
        # Downstream locks have identical hardware. Translate the entire stance
        # and joint state, including the lever velocity, to that doorway.
        for door_i, mask in ((1, mid & reach), (2, last & reach)):
            if door_i in scene.HANDLE_DOORS:
                h_slot = scene.HANDLE_DOORS.index(door_i)
                q[mask, 0] += self.hinges[door_i] - self.hinges[0]
                for state, doors, handles in (
                    (q, self.angles, self.handles),
                    (v, self.vel, self.handle_vel),
                ):
                    state[mask, doors[door_i]] = state[mask, doors[0]]
                    state[mask, handles[h_slot]] = state[mask, handles[0]]
                    state[mask, handles[0]] = 0
                    state[mask, doors[0]] = 0
        q[ref] = self.ds.qpos[f[ref]]
        v[ref] = self.ds.qvel[f[ref]]
        kind = self.ds.frame_obj_kind[f]
        after_first = (stage >= 1) | (ref & ((kind == 1) | (kind == 3)))
        after_gap = (stage >= 2) | (ref & (kind == 3))
        q[after_first, self.angles[0]] = 1.50
        q[after_gap, self.plank] = self.seated
        q[last, self.angles[1]] = 1.50
        locked = self.has_handle.expand(n, -1).clone()
        locked[:, 0] = ~after_first & (~ref | self.ds.locked[f])
        locked[last, 1] = False
        resumed = ref | reach | pickup
        return q, v, locked, f, resumed

    def holding_action(self, q, bias):
        # Mid-motion starts should not command the default standing pose on
        # the first filtered step. Invert the position and aperture servos.
        joints = (
            q[:, self.helper.robot_q_idx] + bias - self.ds.default_q
        ) / self.cfg.action_scale
        fingers = q[:, self.helper.finger_q_idx].reshape(len(q), 2, 2).sum(-1)
        grip = torch.atanh((fingers / 0.044 - 1).clamp(-0.99, 0.99))
        return torch.cat((joints, grip), -1)

    def histories(self, q, v, a, bias):
        p = self.helper.proprio_step(q, v, a, bias)
        down, _, front, _ = self.cam.render_both(q, self.cfg.obs_noise_scale)
        return tuple(
            t.unsqueeze(1).expand(-1, k, *t.shape[1:]).clone()
            for t, k in (
                (p, PROPRIO_HIST),
                (down, DEPTH_HIST_LEN),
                (front, DEPTH_HIST_LEN),
            )
        )

    def local(self, q, v, locked, idx):
        # Express the selected interaction in the original door's coordinate frame.
        offset = torch.stack(
            (
                self.hinges[0] - self.hinges[idx],
                torch.zeros_like(q[:, 0]),
                torch.zeros_like(q[:, 0]),
            ),
            -1,
        )

        local_q, local_v = q.clone(), v.clone()
        local_q[:, :3] = q[:, :3] + offset
        for x, src, angles, handles, i in (
            (local_q, q, self.angles, self.handles, self.helper.door_qadr),
            (local_v, v, self.vel, self.handle_vel, self.helper.door_vadr),
        ):
            x[:, i] = src[:, angles].gather(1, idx[:, None]).squeeze(1)
            x[:, i + 1] = (
                handle_columns(src, handles).gather(1, idx[:, None]).squeeze(1)
            )
        return local_q, local_v, locked.gather(1, idx[:, None]).squeeze(1), offset

    def commands(self, q):
        # Stage 2 commands are expressed in the robot's yaw frame. Issue
        # pickup, carry and crossing waypoints without a reference clock.
        x = q[:, 0]
        plank = q[:, self.plank]
        approach = torch.sigmoid((self.hinges[0] - 0.8 - x) * 6)
        near = torch.exp(-((x - self.pick[0]) / 0.68).square())
        placed = scene.bridge_ready(plank)
        working = (
            approach * (~placed).float() * torch.sigmoid((x - self.target[0]) * 10)
        )
        goal = torch.lerp(
            scene.waypoint(q, self.hinges),
            self.pick.expand(len(q), -1),
            working[:, None],
        )
        # Stage the walking goal lightly at (hx+0.38, -0.78) while a handle door
        # is still closed & unpressed, keeping gentle forward momentum and
        # releasing immediately once the handle is pressed (h > 0.20) or door moves.
        idx = scene.door_index(x, self.hinges)
        hx = self.hinges[idx]
        d_ang = q[:, self.angles].gather(1, idx[:, None]).squeeze(1)
        h_ang = handle_columns(q, self.handles).gather(1, idx[:, None]).squeeze(1)
        gap = scene.course_stage(x, self.hinges) == 1
        released = torch.maximum(
            torch.sigmoid((d_ang - 0.02) / 0.01),
            torch.sigmoid((h_ang - 0.20) / 0.05),
        )
        closed = (
            (1.0 - released)
            * (x > hx - 0.05).float()
            * (~gap).float()
            * self.has_handle[idx].float()
        )
        station = torch.stack(
            (hx + 0.38, torch.full_like(hx, -0.78), torch.full_like(hx, 0.76)), -1
        )
        goal = torch.lerp(goal, station, closed[:, None])
        # Face the cradle until the plank has been lifted to carry height (z>=0.62),
        # then turn toward the sills.
        on_rack = torch.sigmoid((0.62 - plank[:, 2]) * 16) * torch.sigmoid(
            (self.target[1] - 0.27 - plank[:, 1]) * 16
        )
        yaw = math.pi + 0.5 * math.pi * near * working * on_rack
        return goal, yaw, working, on_rack

    def fall_ratio(self, q):
        # The edge grip crouch reaches z=0.445 m with a forward lean. Apply
        # the relaxed limits only at the pickup station.
        pickup = (q[:, 0] - self.pick[0]).abs() < 0.65
        low = (0.76 - q[:, 2]).clamp_min(0) / torch.where(pickup, 0.42, 0.32)
        tilt = (1 - quat_to_mat(q[:, 3:7])[:, 2, 2]).clamp_min(0) / torch.where(
            pickup, 0.72, 0.45
        )
        return torch.maximum(low, tilt)

    def bridge_reward(self, q, v):
        plank = q[:, self.plank]
        pos = plank[:, :3]
        rot = quat_to_mat(plank[:, 3:])
        # Match both grippers to the two long edges in either hand order.
        _, _, _, _, _, _, bp, br, _, _ = self.helper.extract_robot_fk(q, v)

        def grasp(i):
            return bp[:, i] + mv(br[:, i], self.helper.hand_grasp_local.unsqueeze(0))

        left, right = grasp(LEFT_HAND_IDX) - pos, grasp(RIGHT_HAND_IDX) - pos
        side = 0.16 * rot[:, :, 1]

        def error(edge):
            return (left - edge).square().sum(-1) + (right + edge).square().sum(-1)

        min_err = torch.minimum(error(side), error(-side))
        # Broad + fine hand-to-plank reach so standing robots at z=0.76 get a
        # strong gradient to crouch down and grip the plank instead of farming
        # r_upright at standing height.
        reach = torch.exp(-min_err / 0.14) + 0.75 * torch.exp(-min_err / 0.90)
        on_rack = (pos[:, 2] < 0.25).float() * (
            (q[:, :2] - self.pick[:2]).norm(dim=-1) < 0.45
        ).float()
        crouch = on_rack * torch.exp(-((q[:, 2] - 0.48) / 0.18).square())
        lift = ((pos[:, 2] - 0.166) / 0.42).clamp(0, 1)
        delta = pos - self.target
        align = rot[:, 0, 0].square() * rot[:, 2, 2].clamp_min(0)
        approach = torch.exp(-delta.square().sum(-1) / 0.42)
        seated = torch.exp(-delta.square().sum(-1) / 0.007) * align
        return 5 * reach * (1 + lift) + 3.5 * crouch + 6 * approach + 10 * seated

    def object_goal(self, q, idx, on_rack):
        # Match Stage 2's six fields: near-future COM in the pelvis yaw
        # frame, sine/cosine of object yaw change and lever target.
        RyT = yaw_mat(quat_to_mat(q[:, 3:7])).transpose(-1, -2)
        plank = q[:, self.plank]
        dest = torch.lerp(
            self.target.expand(len(q), -1),
            self.rest[:3].expand(len(q), -1),
            on_rack[:, None],
        )
        # Follow edge_grip's grasp -> lift -> carry -> lower sequence:
        # slight +0.10 m bias once crouched prompts gripper closure (matching
        # edge_grip f=140), then full 0.75 m lift once gripped or lifted.
        lifted = ((plank[:, 2] - self.rest[2]) / 0.12).clamp(0, 1)
        fq = q[:, self.helper.finger_q_idx]
        grip_ap = 0.5 * (fq[:, 0] + fq[:, 1] + fq[:, 2] + fq[:, 3])
        crouched = ((0.54 - q[:, 2]) / 0.06).clamp(0, 1) * (
            (q[:, :2] - self.pick[:2]).norm(dim=-1) < 0.45
        ).float()
        gripped = ((0.068 - grip_ap) / 0.020).clamp(0, 1) * crouched
        lift_cmd = torch.maximum(lifted, gripped)
        remaining = (plank[:, :2] - self.target[:2]).norm(dim=-1)
        carry = lift_cmd * ((remaining - 0.04) / 0.18).clamp(0, 1)
        pre_lift = 0.10 * crouched * on_rack
        dest[:, 2] = self.target[2] + pre_lift + (0.75 - self.target[2] - pre_lift) * carry
        delta = dest - plank[:, :3]
        step = delta * (0.45 / delta.norm(dim=-1, keepdim=True).clamp_min(0.45))
        rel = mv(RyT, plank[:, :3] + step - q[:, :3])
        rot = quat_to_mat(plank[:, 3:])
        # The rotated demonstration turns from -pi/2 toward -pi.
        turn = torch.atan2(rot[:, 1, 0], -rot[:, 0, 0]).clamp(-0.35, 0.35)
        turn = turn * (1 - on_rack) * carry
        bridge_token = torch.cat(
            (rel, torch.stack((turn.sin(), turn.cos(), torch.zeros_like(turn)), -1)), -1
        )
        # Match Stage 2's 3-phase dynamic door obj_goal:
        # 1) approach (dx > 0.68): g_hq=0, dyaw=0
        # 2) press handle (d_ang < 0.05): g_hq=0.50, dyaw=-0.04
        # 3) swing open & walk through (d_ang >= 0.05): g_hq=0, dyaw=-0.24
        hx = self.hinges[idx]
        d_ang = q[:, self.angles].gather(1, idx[:, None]).squeeze(1)
        dx = q[:, 0] - hx
        swinging = torch.sigmoid((d_ang - 0.025) / 0.01)
        in_press = torch.sigmoid((0.68 - dx) / 0.06) * torch.sigmoid((dx - 0.15) / 0.06)
        pressing = in_press * (1.0 - swinging) * self.has_handle[idx].float()
        rem = ((1.55 - d_ang) / 0.50).clamp(0.0, 1.0)
        dyaw = -0.04 * pressing - 0.24 * swinging * rem
        g_hq = 0.50 * pressing
        d_fut = (d_ang - dyaw).clamp(0.0, 1.65)
        com_w = torch.stack(
            (hx - 0.507 * d_fut.sin(), -0.507 * d_fut.cos(), torch.full_like(hx, 1.04)),
            -1,
        )
        door_rel = mv(RyT, com_w - q[:, :3])
        token = torch.cat(
            (door_rel, torch.stack((dyaw.sin(), dyaw.cos(), g_hq), -1)), -1
        )
        gap = scene.course_stage(q[:, 0], self.hinges) == 1
        return torch.where(gap[:, None], bridge_token, token)

    def observe(self, q, v, locked, hist, down, front, noise):
        idx = scene.door_index(q[:, 0], self.hinges)
        goal, yaw, _, on_rack = self.commands(q)
        RyT = yaw_mat(quat_to_mat(q[:, 3:7])).transpose(-1, -2)
        token = self.object_goal(q, idx, on_rack)
        lock = locked.gather(1, idx[:, None]).squeeze(1)
        vec, ds, critic, pack = assemble_stage3_free_obs(
            self.helper,
            self.cam,
            self.planner,
            q,
            v,
            lock,
            hist,
            down,
            front,
            goal,
            yaw,
            noise_scale=noise,
            # Half-second walking command with light deceleration near the handle
            # (avoid double-braking with the staged handle-press waypoint).
            lookahead=0.22
            + 0.16
            * (
                1
                - torch.exp(
                    -((q[:, 0:1] - self.hinges[None, :] - 0.53) / 0.52).square()
                ).amax(1, keepdim=True)
            ),
            obj_goal=token.detach(),
        )
        # Reuse the last nine privileged critic features for the current object.
        # Both cameras see the entire course, including cleared doors.
        from instinct_mj.rl.acp.arx_dualcam_stage3 import _extract_door_front_handle_w

        lq, lv, _, _ = self.local(q, v, locked, idx)
        handle, d, h = _extract_door_front_handle_w(self.helper, lq)
        # A flat push door has a leaf centre, not a graspable lever.
        leaf = torch.stack(
            (
                self.hinges[0] - 0.507 * d.sin(),
                -0.507 * d.cos(),
                torch.full_like(d, 1.05),
            ),
            -1,
        )
        rel = mv(RyT, torch.where(self.has_handle[idx, None], handle, leaf) - lq[:, :3])
        info = torch.stack(
            (
                d,
                lv[:, self.helper.door_vadr],
                h,
                lv[:, self.helper.handle_vadr],
                lock.float(),
                self.has_handle[idx].float(),
            ),
            -1,
        )
        plank = q[:, self.plank]
        plank_info = torch.cat(
            (
                mv(RyT, plank[:, :3] - q[:, :3]),
                (RyT @ quat_to_mat(plank[:, 3:]))[:, :, :2].flatten(1),
            ),
            dim=1,
        )
        info = torch.where(
            (scene.course_stage(q[:, 0], self.hinges) == 1)[:, None],
            plank_info,
            torch.cat((rel, info), -1),
        )
        return vec, ds, torch.cat((critic[:, :-9], info), -1), pack


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        meta = scene.build(cfg.islands, cfg.arch)
        self.info = scene.initialize(meta)
        self.layout = self.info["com_layout"]
        self.course = c = Course(meta, cfg)
        self.ac = c.policy
        self.nfree = round(cfg.num_envs * cfg.free_frac)
        self.bfree = round(cfg.bptt_batch * cfg.free_frac)
        self.nominal = torch.zeros(self.info["com_words"], device="cuda")
        for k in ("kp", "kv"):
            start, n = self.layout["params.actuator_" + k]
            self.nominal[start : start + n] = torch.tensor(
                meta["nominal_" + k], device="cuda"
            )
        self.actor_params = list(self.ac.actor.parameters()) + list(
            self.ac.down_enc.parameters()
        )
        self.actor_opt = torch.optim.Adam(self.actor_params, lr=cfg.pods_lr, fused=True)
        self.critic_opt = torch.optim.Adam(
            self.ac.critic.parameters(), lr=cfg.critic_lr, fused=True
        )
        self.scale = torch.full((ACT_DIM,), cfg.action_scale, device="cuda")
        self.scale[29:] = 1.0
        self.rollout = (
            CapturedUpdate(self.imagine) if cfg.use_cuda_graph else self.imagine
        )
        self.state = self.reset(torch.arange(cfg.num_envs, device="cuda"))
        self.ring = {}
        for key, x in self.state.items():
            if key not in ("warm", "length", "passed", "best_x", "stall"):
                dtype = torch.float16 if key in ("down", "front") else x.dtype
                self.ring[key] = torch.empty(
                    (cfg.ring_buffer_steps, *x.shape), device="cuda", dtype=dtype
                )
        self.count = 0
        self.crossings = torch.zeros(4, device="cuda", dtype=torch.long)

    @torch.no_grad()
    def reset(self, ids):
        c = self.course
        n = len(ids)
        q, v, locked, frame, resumed = c.starting_state(n, ids >= self.nfree)
        end = c.ds.clip_starts + c.ds.clip_lengths - 1
        params = self.nominal.expand(n, -1).clone()

        def noise(width):
            return (2 * torch.rand(n, width, device="cuda") - 1) * self.cfg.dr_scale

        params[:, :3] = 0.025 * noise(3)
        for k in ("kp", "kv"):
            start = self.layout["params.actuator_" + k][0]
            params[:, start : start + 29] *= 1 + 0.10 * noise(29)
        bias = 0.01 * noise(29)
        prev = torch.where(resumed[:, None], c.holding_action(q, bias), 0.0)
        hist, down, front = c.histories(q, v, prev, bias)
        return {
            "q": q,
            "v": v,
            "warm": torch.zeros_like(v),
            "locked": locked,
            "passed": locked.new_zeros(n, 4),
            "frame": frame,
            "end": end[c.ds.frame_clip_id[frame]],
            "params": params,
            "bias": bias,
            "friction": 1 + 0.15 * noise(1).flatten(),
            "prev": prev,
            "prev2": prev.clone(),
            "hist": hist,
            "down": down,
            "front": front,
            "length": torch.zeros_like(frame),
            "best_x": q[:, 0].clone(),
            "stall": torch.zeros_like(frame),
        }

    def sense(self, s, noise, nfree):
        # Keep reference gait rows on Stage 2 commands and privileged errors.
        # Only the free-goal partition gets the rolling corridor waypoint.
        c = self.course
        f = slice(None, nfree)
        r = slice(nfree, None)
        free = c.observe(
            s["q"][f],
            s["v"][f],
            s["locked"][f],
            s["hist"][f],
            s["down"][f],
            s["front"][f],
            noise,
        )
        ref = assemble_dualcam_obs(
            c.helper,
            c.cam,
            s["q"][r],
            s["v"][r],
            s["locked"][r, 0],
            s["hist"][r],
            s["down"][r],
            s["frame"][r],
            noise_scale=noise,
            planner=c.planner,
            fwd_hist=s["front"][r],
            eta_obs=1.0,
            render_forward=True,
        )
        pack = {k: torch.cat((x, ref[3][k])) for k, x in free[3].items()}
        return (
            *[torch.cat((a, b)) for a, b in zip(free[:3], ref[:3], strict=True)],
            pack,
        )

    def advance(self, s, action, pack):
        c = self.course
        locked = c.latch(s["q"].detach(), s["v"].detach(), s["locked"])
        params = scene.latch_params(s["params"], locked, self.layout)
        action = c.apply_action(action, s["prev"])
        ctrl = c.helper.action_to_ctrl(action, self.cfg.action_scale, s["bias"])
        ctrl = torch.nn.functional.pad(
            ctrl, (0, self.course.meta["nu"] - ctrl.shape[1])
        )
        q, v, w = torch_ffi.step(
            s["q"],
            s["v"],
            s["warm"],
            ctrl,
            s["friction"],
            params,
            iterations=10,
            substeps=4,
            normal=2,
        )

        def push(key, x):
            return torch.cat((s[key][:, 1:], x[:, None]), dim=1)

        return dict(
            s,
            q=q,
            v=v,
            warm=w,
            locked=locked,
            prev=action,
            prev2=s["prev"],
            frame=torch.minimum(s["frame"] + 1, s["end"]),
            hist=push("hist", c.helper.proprio_step(q, v, action, s["bias"])),
            down=push("down", pack["d_dn"]),
            front=push("front", pack["d_fw"]),
        )

    def invalid_crossing(self, s, nxt):
        boundary = self.course.hinges - 0.28
        crossing = (s["q"][:, :1] >= boundary) & (nxt["q"][:, :1] < boundary)
        return (crossing & nxt["locked"]).any(dim=1) | scene.missed_bridge(
            s["q"], nxt["q"], nxt["q"][:, self.course.plank]
        )

    @torch.no_grad()
    def collect(self):
        s = self.state
        cfg = self.cfg
        for k, x in self.ring.items():
            x[self.count % len(x)].copy_(s[k])
        self.count += 1
        vec, depth, critic, pack = self.sense(s, cfg.obs_noise_scale, self.nfree)
        self.ac.vec_norm.update(vec)
        self.ac.critic_norm.update(critic)
        a = self.ac.act(vec, depth)
        nxt = self.advance(s, a + cfg.action_noise * torch.randn_like(a), pack)
        nxt["length"] += 1
        q = nxt["q"]
        progressed = (q[:, 0] < (s["best_x"] - 0.05)) | (
            (q[:, self.course.plank][:, :3] - s["q"][:, self.course.plank][:, :3])
            .norm(dim=-1)
            > 0.005
        )
        nxt["best_x"] = torch.minimum(s["best_x"], q[:, 0])
        nxt["stall"] = torch.where(
            progressed, torch.zeros_like(s["stall"]), s["stall"] + 1
        )
        stalled = nxt["stall"] >= cfg.stall_steps
        stalled[self.nfree :] = False
        done = (
            (self.course.fall_ratio(q) > 1)
            | (q[:, 0] < scene.FINISH)
            | (nxt["length"] >= cfg.max_ep_steps)
            | stalled
        )
        # Record first forward crossings per episode (free rows only).
        boundary = self.course.hinges - 0.28
        doors = (s["q"][:, :1] >= boundary) & (q[:, :1] < boundary)
        bridge = (s["q"][:, :1] >= scene.GAP[0]) & (q[:, :1] < scene.GAP[0])
        invalid = self.invalid_crossing(s, nxt)
        through = torch.cat((doors[:, :1], bridge, doors[:, 1:]), 1) & ~invalid[:, None]
        self.crossings += (through & ~s["passed"])[: self.nfree].sum(0)
        nxt["passed"] = s["passed"] | through
        done |= invalid
        done |= (q[:, 1] < -2.0) | (q[:, 1] > 0.8)
        done[self.nfree :] |= nxt["frame"][self.nfree :] >= nxt["end"][self.nfree :]
        ids = done.nonzero().flatten()
        if len(ids):
            for k, x in self.reset(ids).items():
                nxt[k][ids] = x
        self.state = nxt
        return q

    def sample(self):
        n, b = self.cfg.num_envs, self.cfg.bptt_batch
        t = torch.randint(
            min(self.count, self.cfg.ring_buffer_steps), (b,), device="cuda"
        )
        e = torch.cat(
            (
                torch.randint(self.nfree, (self.bfree,), device="cuda"),
                self.nfree
                + torch.randint(n - self.nfree, (b - self.bfree,), device="cuda"),
            )
        )
        return {
            k: x[t, e].float() if x.dtype == torch.float16 else x[t, e]
            for k, x in self.ring.items()
        }

    def reward(self, s, nxt, pack, bv, ref_bv):
        cfg, c = self.cfg, self.course
        free, ref = slice(None, self.bfree), slice(self.bfree, None)
        q, v = nxt["q"], nxt["v"]
        a, prev, prev2 = nxt["prev"], s["prev"], s["prev2"]
        dt = c.helper.dt

        # Pure generic ACP Stage 3 reward for all free rows (no task-specific hacks):
        # 1) Full 13-region planned contact tracking (9 body + 4 ARX finger regions) + 2 gripper apertures
        # 2) Generic goal navigation (goal_w, goal_yaw) + corridor milestone bonuses
        # 3) Generic object-goal progress (hinged door/handle OR free plank/object)
        # 4) Generic uprightness (no fixed z=0.76 height penalty) & action smoothness
        qf, vf = q[free], v[free]
        af, prevf, prev2f = a[free], prev[free], prev2[free]
        p, R, _vlin, _vang, _qj, _qdj, bp, bR, bv_live, _ = c.helper.extract_robot_fk(qf, vf)
        yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])

        # 1. Full 13-region track_planned_contact + 2-gripper aperture tracking
        pw13 = pack["plan_pos_w13"][free]
        pv13 = pack["plan_valid13"][free]
        pdt13 = pack["plan_dt13"][free]
        pgrip = pack["plan_grip"][free]
        w13 = pv13 * (0.4 + 0.6 * (1.0 - pdt13))

        # 9 body regions (knees, pelvis, feet, elbows, hands)
        w9 = w13[:, :9]
        has9 = (w9.sum(-1) > 0.1).float()
        e9 = ((bp - pw13[:, :9]).square().sum(-1) * w9).sum(-1) / w9.sum(-1).clamp_min(1e-4)
        r_plan_body = 4.5 * has9 * torch.exp(-e9 / (0.18**2))

        # 4 ARX finger regions (left_inner, left_outer, right_inner, right_outer)
        l_grasp = bp[:, LEFT_HAND_IDX] + mv(
            bR[:, LEFT_HAND_IDX], c.helper.hand_grasp_local.unsqueeze(0)
        )
        r_grasp = bp[:, RIGHT_HAND_IDX] + mv(
            bR[:, RIGHT_HAND_IDX], c.helper.hand_grasp_local.unsqueeze(0)
        )
        fg_pos = torch.stack((l_grasp, l_grasp, r_grasp, r_grasp), dim=1)
        w4 = w13[:, 9:13]
        has4 = (w4.sum(-1) > 0.1).float()
        e4 = ((fg_pos - pw13[:, 9:13]).square().sum(-1) * w4).sum(-1) / w4.sum(-1).clamp_min(1e-4)
        r_plan_finger = 4.0 * has4 * torch.exp(-e4 / (0.14**2))

        fq = qf[:, c.helper.finger_q_idx]
        grip_ap = torch.stack((fq[:, 0] + fq[:, 1], fq[:, 2] + fq[:, 3]), dim=-1)
        r_plan_grip = 1.2 * torch.exp(-((grip_ap - pgrip) / 0.025).square()).mean(-1)

        # 2. Generic goal navigation
        goal, goal_yaw, _, _ = c.commands(s["q"][free].detach())
        prev_dist = (s["q"][free, :2] - goal[:, :2]).norm(dim=-1)
        cur_dist = (p[:, :2] - goal[:, :2]).norm(dim=-1)
        progress_vel = ((prev_dist - cur_dist) / dt).clamp(-2.0, 1.2)
        r_nav = (
            3.5 * progress_vel
            + 2.0 * torch.exp(-(cur_dist**2) / (1.50**2))
            + 2.0 * torch.exp(-(cur_dist**2) / (0.45**2))
            + 1.2 * torch.cos(yaw - goal_yaw)
        )

        # 3. Generic object-goal progress (hinged object OR free object)
        idx = scene.door_index(s["q"][free, 0].detach(), c.hinges)
        stage = scene.course_stage(s["q"][free, 0].detach(), c.hinges)
        gap = (stage == 1).float()
        lock = nxt["locked"][free].gather(1, idx[:, None]).squeeze(1)
        d_ang = qf[:, c.angles].gather(1, idx[:, None]).squeeze(1)
        d_prev = s["q"][free, c.angles].gather(1, idx[:, None]).squeeze(1)
        h_ang = handle_columns(qf, c.handles).gather(1, idx[:, None]).squeeze(1)
        unlk = (~lock).float()

        r_hinged = (1.0 - gap) * (
            lock.float() * 5.0 * (h_ang / 0.34).clamp(0.0, 1.3)
            + 3.5 * unlk
            + unlk * 4.0 * (d_ang / 1.30).clamp(0.0, 1.15)
        )
        plank = qf[:, c.plank]
        plank_prev = s["q"][free, c.plank]
        p_dist = (plank[:, :3] - c.target).norm(dim=-1)
        p_dist_prev = (plank_prev[:, :3] - c.target).norm(dim=-1)
        p_rot = quat_to_mat(plank[:, 3:])
        p_align = p_rot[:, 0, 0].square() * p_rot[:, 2, 2].clamp_min(0)
        seated = scene.bridge_ready(plank)
        # When the Planner's 1 s hand lookahead has not activated yet (has4=0),
        # keep a gentle generic hand-to-object pull so RL does not unlearn crouching.
        hand_obj_d2 = 0.5 * (
            (l_grasp - plank[:, :3]).square().sum(-1)
            + (r_grasp - plank[:, :3]).square().sum(-1)
        )
        r_pre_grasp = (1.0 - has4) * (~seated).float() * 3.0 * torch.exp(
            -hand_obj_d2 / (0.75**2)
        )
        r_free_obj = gap * (
            r_pre_grasp
            + 5.0 * ((p_dist_prev - p_dist) / dt).clamp(-1.0, 1.5)
            + 5.0 * torch.exp(-(p_dist**2) / (0.55**2))
            + 8.0 * torch.exp(-(p_dist**2) / (0.08**2)) * p_align
            + 6.0 * ((plank[:, 2] - c.rest[2]) / 0.45).clamp(0.0, 1.0) * (~seated).float()
        )
        r_obj = r_hinged + r_free_obj

        # 4. Generic uprightness (no z=0.76 height penalty so crouching is free) & smoothness
        r_upright = 1.5 * R[:, 2, 2].clamp(0.0, 1.0) - 0.05 * vf[:, 3:5].square().sum(-1)
        da_f = (af - prevf)[:, :29].square().sum(-1)
        dda_f = (af - 2 * prevf + prev2f)[:, :29].square().sum(-1)
        r_reg = -0.10 * da_f - 0.05 * dda_f

        ratio = torch.maximum(
            c.fall_ratio(qf), (qf[:, 1] - scene.GAP[1]).abs() / 1.55
        )
        df = torch.sigmoid((ratio - 1) / max(cfg.soft_term_softness, 1e-3))
        df = torch.where(qf[:, 0] < scene.FINISH, torch.ones_like(df), df)

        rf = dt * (
            r_plan_body + r_plan_finger + r_plan_grip + r_nav + r_obj + r_upright + r_reg
        ) - cfg.term_penalty * df

        # Sparse milestone progress (cleared doors, bridge crossing, finish)
        before = s["q"][free, :3]
        after = qf[:, :3]

        def progress(pos):
            return torch.sigmoid((c.hinges - 0.18 - pos[:, 0:1]) * 8).sum(-1)

        crossed = torch.sigmoid((scene.GAP[0] - after[:, 0]) * 7) - torch.sigmoid(
            (scene.GAP[0] - before[:, 0]) * 7
        )
        forward = before[:, 0] - after[:, 0]
        rf = (
            rf
            + dt * (10.0 * idx.float() + 12.0 * ((stage >= 2) | (stage == 1) & seated).float())
            + 2.0 * (progress(after) - progress(before))
            + (stage == 1).float() * seated.float() * (4.0 * crossed + 2.5 * forward)
            + (stage >= 2).float() * unlk * (1.5 * (d_ang - d_prev) + 1.5 * forward)
        )

        def finish(pos):
            return torch.sigmoid((scene.FINISH - pos[:, 0]) * 6)

        rf = rf + 4.0 * (finish(after) - finish(before))
        rf = rf + cfg.v_max * (
            (before[:, 0] >= scene.FINISH) & (after[:, 0] < scene.FINISH) & (ratio < 1)
        )
        invalid = self.invalid_crossing(s, nxt)[free]
        rf = torch.where(invalid, -torch.ones_like(rf), rf)
        df = torch.where(invalid, torch.ones_like(df), df)
        rr, dr, _, mr = c.helper.compute_reward_and_done(
            q[ref],
            v[ref],
            nxt["locked"][ref, 0],
            a[ref],
            prev[ref],
            nxt["frame"][ref],
            a_prev2=prev2[ref],
            bv_prev=ref_bv,
            action_scale=cfg.action_scale,
            term_penalty_w=cfg.term_penalty,
            soft_term_softness=cfg.soft_term_softness,
        )
        da = (a - prev)[:, :29].square().sum(-1)
        dda = (a - 2 * prev + prev2)[:, :29].square().sum(-1)
        smooth = dt * ((cfg.rate - 0.10) * da + (cfg.acceleration - 0.05) * dda)
        da_rms = (af - prevf)[:, :29].square().mean(-1).sqrt().mean()
        return (
            torch.cat((rf, rr)) - smooth,
            torch.cat((df, dr)),
            bv_live,
            mr["bv_live"],
            da_rms,
        )

    def value(self, x):
        return self.cfg.v_max * torch.tanh(self.ac.value(x) / self.cfg.v_max)

    def imagine(self, batch):
        cfg = self.cfg
        s = dict(batch, warm=torch.zeros_like(batch["v"]))
        delta = torch.zeros(
            (cfg.horizon, cfg.bptt_batch, ACT_DIM), device="cuda", requires_grad=True
        )
        bv = ref_bv = None
        rows = []
        for t in range(cfg.horizon):
            vec, depth, critic, pack = self.sense(s, cfg.obs_noise_scale, self.bfree)
            with torch.no_grad():
                latent, _ = self.ac.encode_down(depth)
            pi = self.ac.act_with_latent(vec, latent)
            noise = cfg.imagine_action_noise * torch.randn_like(pi)
            nxt = self.advance(s, pi + delta[t] + noise, pack)
            r, d, bv, ref_bv, da = self.reward(s, nxt, pack, bv, ref_bv)
            rows.append(
                (
                    vec.detach(),
                    depth.half(),
                    critic.detach(),
                    pack["scan_gt"],
                    pi.detach(),
                    r,
                    d,
                    da,
                )
            )
            s = nxt
        vec, depth, critic, scan, pi, r, d, da = map(
            torch.stack, zip(*rows, strict=True)
        )
        terminal = self.sense(s, 0.0, self.bfree)[2]
        alive = torch.stack(list(itertools.accumulate((1 - d).unbind(), torch.mul)))
        weight = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
        disc = cfg.gamma ** torch.arange(
            cfg.horizon, device="cuda", dtype=torch.float32
        )
        objective = (disc[:, None] * weight * r).sum(
            0
        ) + cfg.gamma**cfg.horizon * alive[-1] * self.value(terminal)
        grad = torch.autograd.grad(-objective.mean(), delta)[0]
        raw_da = pi[:, : self.bfree, :29].diff(dim=0)
        return {
            "vec": vec,
            "depth": depth,
            "critic": torch.cat((critic, terminal.detach()[None])),
            "scan": scan,
            "pi": pi,
            "grad": grad,
            "r": r.detach(),
            "d": d.detach(),
            "weight": weight.detach(),
            "da": da.mean(),
            "raw_da": raw_da.square().mean(-1).sqrt().mean()
            if cfg.horizon > 1
            else da.new_zeros(()),
            "objective": objective.detach(),
            "noise": noise,
        }

    def verify(self, batch):
        state = torch.cuda.get_rng_state()
        eager = self.imagine(batch)
        torch.cuda.set_rng_state(state)
        graph = self.rollout(batch)
        err = (graph["grad"] - eager["grad"]).abs().max().item()
        assert err < 1e-5 and graph["grad"].norm() > 0
        old = [graph[k].clone() for k in ("noise", "vec", "depth")]
        again = self.rollout(batch)
        changes = [
            float((again[k] - x).float().std())
            for k, x in zip(("noise", "vec", "depth"), old, strict=True)
        ]
        assert min(changes) > 0
        print("graph gradient max error", err, "noise deltas", changes, flush=True)
        stage = scene.course_stage(batch["q"][: self.bfree, 0], self.course.hinges)
        grad = eager["grad"][:, : self.bfree]
        for j in range(4):
            mask = stage == j
            if mask.any():
                rms = grad[:, mask].square().mean().sqrt().item()
                assert rms > 0
                print(
                    f"stage {j + 1} rows={int(mask.sum())} action gradient RMS={rms:.6g}"
                )
        assert all(torch.isfinite(x).all() for x in eager.values())
        self.checked = True

    def update(self, out, it):
        cfg = self.cfg

        def step(opt, loss, params):
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()

        decay = 0.5 + 0.5 * math.cos(math.pi * it / cfg.iters)
        if it > cfg.critic_warmup_steps:
            target, w, _ = pods_compute_targets(
                out["grad"],
                out["pi"],
                self.scale,
                cfg.pods_clip,
                cfg.pods_step_rms
                * (cfg.pods_step_floor + (1 - cfg.pods_step_floor) * decay),
                row_weight=out["weight"],
                max_delta_rad=cfg.pods_max_rad,
            )
            self.actor_opt.param_groups[0]["lr"] = cfg.pods_lr * (0.15 + 0.85 * decay)
            for _ in range(cfg.pods_steps):
                i = torch.randint(w.numel(), (min(w.numel(), 4096),), device="cuda")
                depth = out["depth"].flatten(0, 1)[i].float()
                vec = out["vec"].flatten(0, 1)[i]
                z, scan = self.ac.encode_down(depth)
                pred = self.ac.act_with_latent(vec, z)
                with torch.no_grad():
                    anchor = self.course.teacher.act(vec, depth)

                def mse(y, pred=pred):
                    return ((pred - y) * self.scale).square().mean(-1)

                weights = w.flatten()[i]
                loss = (
                    weights * (mse(target.flatten(0, 1)[i]) + cfg.anchor * mse(anchor))
                ).sum() / weights.sum().clamp(min=1.0)
                loss += 0.1 * torch.nn.functional.smooth_l1_loss(
                    scan, out["scan"].flatten(0, 1)[i], beta=0.05
                )
                step(self.actor_opt, loss, self.actor_params)
        with torch.no_grad():
            seq = out["critic"]
            values = self.value(seq.flatten(0, 1)).reshape(seq.shape[:2])
            targets = lambda_return_targets(
                out["r"], out["d"], values, cfg.gamma, cfg.lam
            ).clamp(-cfg.v_max, cfg.v_max)
        for _ in range(cfg.critic_epochs):
            for idx in torch.randperm(targets.numel(), device="cuda").chunk(
                cfg.critic_minibatches
            ):
                err = (
                    self.ac.value(seq[:-1].flatten(0, 1)[idx]) - targets.flatten()[idx]
                )
                weights = out["weight"].flatten()[idx]
                value_loss = (weights * err.square()).sum() / weights.sum().clamp(
                    min=1.0
                )
                step(self.critic_opt, value_loss, self.ac.critic.parameters())
        with torch.no_grad():
            for dest, src in zip(
                self.course.ema.parameters(), self.ac.parameters(), strict=True
            ):
                dest.lerp_(src, cfg.actor_ema)
            for dest, src in zip(
                self.course.ema.buffers(), self.ac.buffers(), strict=True
            ):
                dest.copy_(src)
        return value_loss.detach()

    def train(self):
        cfg = self.cfg
        log = Path(cfg.log_root) / cfg.run_name / time.strftime("%Y%m%d_%H%M%S")
        log.mkdir(parents=True)
        self.checked = False
        timings = []
        for it in range(1, cfg.iters + 1):
            self.course.iter_progress = it / max(1, cfg.iters)
            start = time.perf_counter()
            for _ in range(max(1, cfg.collect_steps)):
                q = self.collect()
            batch = self.sample()
            self.ac.requires_grad_(False)
            try:
                out = self.rollout(batch)
                if (
                    cfg.verify
                    and cfg.use_cuda_graph
                    and self.rollout.graph is not None
                    and not self.checked
                ):
                    self.verify(batch)
            finally:
                self.ac.requires_grad_(True)
            loss = self.update(out, it)
            if cfg.verify:
                vals = [*out.values(), q, self.state["v"], loss]
                assert torch.stack([x.isfinite().all() for x in vals]).all()
                torch.cuda.synchronize()
                if it > 5:
                    timings.append(time.perf_counter() - start)
            if it % cfg.log_interval == 0 or it in (1, cfg.iters):
                print(
                    f"iter={it} J={out['objective'].mean():.4f} da={out['da']:.4f} raw_da={out['raw_da']:.4f} critic={loss:.4f} "
                    f"grad_rms={out['grad'].square().mean().sqrt():.6g} crossings[lock,gap,push,lock]={self.crossings.tolist()}",
                    flush=True,
                )
            if it % cfg.save_interval == 0 or it == cfg.iters:
                torch.save(
                    {
                        "ac": self.ac.state_dict(),
                        "ac_ema": self.course.ema.state_dict(),
                        "planner": self.course.planner.state_dict(),
                        "cfg": asdict(cfg),
                        "iteration": it,
                    },
                    log / f"model_{it}.pt",
                )
        if cfg.verify and cfg.use_cuda_graph and not self.checked:
            raise RuntimeError(
                "Need at least four iterations for CUDA Graph verification"
            )
        if timings:
            print(
                "it/s",
                1 / np.mean(timings),
                "peak reserved GiB",
                torch.cuda.max_memory_reserved() / 2**30,
                log,
            )


if __name__ == "__main__":
    import tyro

    config = tyro.cli(Config)
    torch.manual_seed(config.seed)
    if (
        not 0 < round(config.free_frac * config.num_envs) < config.num_envs
        or not 0 < round(config.free_frac * config.bptt_batch) < config.bptt_batch
    ):
        raise ValueError(
            "Both the free and reference partitions need at least one world"
        )
    if any(
        not 0 <= prob <= 1
        for prob in (
            config.bridge_start,
            config.interaction_start,
        )
    ):
        raise ValueError("Reset probabilities must be in [0,1]")
    Trainer(config).train()
