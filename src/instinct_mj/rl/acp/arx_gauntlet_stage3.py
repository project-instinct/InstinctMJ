"""Dual-camera Stage 3 with two locks, a handle-free door and the edge_grip crossing."""

from __future__ import annotations

import copy
import itertools
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from nablaengine import torch_ffi
from nablaengine.sensors.torch_rays import SceneRays

from instinct_mj.rl.acp import arx_gauntlet_scene as scene
from instinct_mj.rl.acp.arx_dualcam_acp import (
    _DEFAULT_RESET_POSE_RANGES,
    _DEFAULT_RESET_VEL_RANGES,
    CKPT_FORMAT_VERSION,
    CRITIC_OBS_DIM,
    DEPTH_HIST_LEN,
    DualCamAttentionContactPlanner,
    DualCamTrackerAC,
    DualDepthCameraGPU,
    assemble_dualcam_obs,
    configure_arx_networks,
    estimate_odom_pose,
    init_odom_history,
    parse_ckpt_stage,
    push_odom_history,
    resolve_nabla_normal,
    validate_arx_checkpoint,
)
from instinct_mj.rl.acp.arx_dualcam_acp import euler_to_quat_wxyz as _euler_to_quat_wxyz
from instinct_mj.rl.acp.arx_dualcam_acp import quat_mul_wxyz as _quat_mul_wxyz
from instinct_mj.rl.acp.arx_dualcam_stage3 import (
    Stage3Config,
    _opening_clips,
    assemble_stage3_free_obs,
)
from instinct_mj.rl.acp.arx_dynamic_scene import (
    HANDLE_UNLOCK_RAD,
    TILE_ORIGINS,
    load_arx_dynamic_dataset,
)
from instinct_mj.rl.acp.arx_dynamic_stage2 import (
    ACT_DIM,
    LEFT_HAND_IDX,
    PROPRIO_HIST,
    RIGHT_HAND_IDX,
    GenericArxEnvHelper,
    RunningNorm,
    make_delayed_ctrl,
)
from instinct_mj.rl.acp.nabla_runner import finite_critic_batch, finite_pods_rows
from instinct_mj.rl.acp.optim import CapturedUpdate
from instinct_mj.rl.acp.runner import lambda_return_targets
from instinct_mj.rl.nablamimic.ops import pods_compute_targets
from instinct_mj.rl.supermimic.rotations import mv, quat_to_mat, yaw_mat

DEFAULT_DATA = "/home/duanxin/DataHHD/datasets/acp/g1_arx_contacts_stride"


@dataclass
class Config(Stage3Config):
    dataset: str = DEFAULT_DATA
    load_stage2: str = ""
    run_name: str = "arx_gauntlet"
    log_dir: str = ""
    device: str = "cuda:0"
    resume: bool = False
    resume_path: str = ""
    resume_actor_freeze_iters: int = 200
    vfs_lr: float = 1e-3
    vfs_warmup_iters: int = 500
    return_norm_momentum: float = 0.99
    free_frac: float = 0.70
    action_blend: float = (
        0.95  # 1.0 disables filtering. Gripper commands always pass through.
    )
    action_delay_max_substeps: int = 4
    anchor: float = 0.08
    rate: float = 0.08
    acceleration: float = 0.04
    action_noise: float = 0.025
    imagine_action_noise: float = 0.025
    pods_batch: int = 4096
    pods_step_rms: float = 0.025
    pods_decay_iters: int = 0
    nabla_normal: int = 2
    stopgrad_contact_acc: bool = False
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
    dr_enabled: bool = True
    obs_noise: dict[str, float] | None = None
    # ACP Table S2 / acp_env_cfg.py DR, reset (ref-row) & odometry parameters
    reset_pose_ranges: tuple[tuple[float, float], ...] = _DEFAULT_RESET_POSE_RANGES
    reset_vel_ranges: tuple[tuple[float, float], ...] = _DEFAULT_RESET_VEL_RANGES
    reset_joint_pos_range: tuple[float, float] = (-0.10, 0.10)
    hand_contact_pose_scale: float = 0.25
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
    reset_pose_xy: float = 0.0
    reset_pose_z: float = 0.0
    reset_pose_rp: float = 0.0
    reset_pose_yaw: float = 0.0
    reset_vel_xy: float = 0.0
    reset_vel_z: float = 0.0
    reset_ang_rp: float = 0.0
    reset_ang_yaw: float = 0.0
    reset_joint_pos: float = 0.0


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
        self.rest = torch.tensor(scene.PLANK_START, device=cfg.device)
        self.rest_z = float(scene.PLANK_START[2])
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
        self.cross_bridge = self.edge[
            (ds.qpos[self.edge, 0] > scene.GAP[0] + 0.15)
            & scene.bridge_ready(ds.qpos[self.edge, self.plank])
        ]
        self.policy = DualCamTrackerAC().to(device=cfg.device)
        self.ema = DualCamTrackerAC().to(device=cfg.device)
        self.planner = DualCamAttentionContactPlanner().to(device=cfg.device)
        self.resume_ck = None
        if cfg.resume:
            if not cfg.resume_path:
                raise ValueError("cfg.resume=True requires cfg.resume_path to be set.")
            ck = torch.load(cfg.resume_path, map_location=cfg.device, weights_only=False)
            validate_arx_checkpoint(ck, 3, purpose="resume", path=cfg.resume_path)
            self.resume_ck = ck
            self.policy.load_state_dict(ck.get("ac_raw", ck["ac"]))
            self.ema.load_state_dict(ck.get("ac_ema", ck["ac"]))
            self.teacher = copy.deepcopy(self.policy).eval().requires_grad_(False)
            if "teacher" in ck:
                self.teacher.load_state_dict(ck["teacher"])
            self.planner.load_state_dict(ck["planner"])
            print(
                f"[RESUME] Stage 3 restored from {cfg.resume_path} "
                f"(it={ck.get('iteration', ck.get('it', 0))}, preserved_teacher={'teacher' in ck})",
                flush=True,
            )
        else:
            if not cfg.load_stage2:
                raise ValueError("Stage 3 requires an explicit Stage 2 checkpoint (load_stage2) or same-stage resume_path.")
            ck = torch.load(cfg.load_stage2, map_location=cfg.device, weights_only=False)
            if not evaluation:
                validate_arx_checkpoint(ck, 3, purpose="init", path=cfg.load_stage2)
            if evaluation and isinstance(ck.get("cfg"), dict):
                for k in ("action_scale", "action_blend"):
                    setattr(cfg, k, ck["cfg"].get(k, getattr(cfg, k)))
            best_tag = str(ck.get("best_tag", "")).upper()
            if best_tag == "RAW" and "ac_raw" in ck:
                selected_ac = ck["ac_raw"]
            elif best_tag == "EMA" and "ac_ema" in ck:
                selected_ac = ck["ac_ema"]
            else:
                selected_ac = ck["ac"]
            self.policy.load_state_dict(selected_ac)
            self.ema.load_state_dict(ck.get("ac_ema", selected_ac))
            self.teacher = copy.deepcopy(self.policy).eval().requires_grad_(False)
            self.planner.load_state_dict(ck["planner"])
            print(
                f"[INIT] Stage 3 loaded Stage {parse_ckpt_stage(ck)} checkpoint {cfg.load_stage2} "
                f"(best_tag={best_tag or 'default'})",
                flush=True,
            )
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
        cross_p = 0.25 * max(0.0, 1.0 - self.iter_progress)
        cross_warm = gap & (~pickup) & (warm >= 1.0 - cross_p)
        for pool, ids in ((self.reach, reach), (self.pickup, pickup), (self.cross_bridge, cross_warm)):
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
        resumed = ref | reach | pickup | cross_warm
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

    def histories(self, q, v, a, bias, obs_noise=None, depth_noise=None):
        p = self.helper.proprio_step(q, v, a, bias, obs_noise=obs_noise)
        dn = self.cfg.obs_noise_scale if depth_noise is None else depth_noise
        down, _, front, _ = self.cam.render_both(q, dn)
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

    def commands(self, q, locked=None):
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
        # Stage the walking goal at (hx+0.38, -0.78) while a handle door is locked
        # and handle has not reached HANDLE_UNLOCK_RAD (0.34 rad), releasing cleanly once unlocked or swinging.
        idx = scene.door_index(x, self.hinges)
        hx = self.hinges[idx]
        d_ang = q[:, self.angles].gather(1, idx[:, None]).squeeze(1)
        h_ang = handle_columns(q, self.handles).gather(1, idx[:, None]).squeeze(1)
        gap = scene.course_stage(x, self.hinges) == 1
        released = torch.maximum(
            torch.sigmoid((d_ang - 0.05) / 0.01),
            torch.sigmoid((h_ang - HANDLE_UNLOCK_RAD) / 0.04),
        )
        if locked is not None:
            lock_f = locked.gather(1, idx[:, None]).squeeze(1).float()
            released = torch.maximum(released, 1.0 - lock_f)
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

    def object_goal(self, q, v, idx, on_rack, locked=None, odom_pos=None, odom_yaw=None):
        # Match Stage 2's six fields: near-future COM in the pelvis yaw
        # frame, sine/cosine of object yaw change and lever target.
        p_est = odom_pos if odom_pos is not None else q[:, :3]
        if odom_yaw is not None:
            cy, sy = odom_yaw.cos(), odom_yaw.sin()
            z0, o1 = torch.zeros_like(cy), torch.ones_like(cy)
            RyT = torch.stack(
                (torch.stack((cy, sy, z0), -1), torch.stack((-sy, cy, z0), -1), torch.stack((z0, z0, o1), -1)),
                dim=-2,
            )
        else:
            RyT = yaw_mat(quat_to_mat(q[:, 3:7])).transpose(-1, -2)
        plank = q[:, self.plank]
        dest = torch.lerp(
            self.target.expand(len(q), -1),
            self.rest[:3].expand(len(q), -1),
            on_rack[:, None],
        )
        # Gate `gripped` on BOTH bilateral hand-to-plank proximity AND closed aperture (not empty air!).
        lifted = ((plank[:, 2] - self.rest[2]) / 0.12).clamp(0, 1)
        fq = q[:, self.helper.finger_q_idx]
        grip_ap = 0.5 * (fq[:, 0] + fq[:, 1] + fq[:, 2] + fq[:, 3])
        _, _, _, _, _, _, bp, br, _, _ = self.helper.extract_robot_fk(q, v)
        l_g = bp[:, LEFT_HAND_IDX] + mv(br[:, LEFT_HAND_IDX], self.helper.hand_grasp_local.unsqueeze(0))
        r_g = bp[:, RIGHT_HAND_IDX] + mv(br[:, RIGHT_HAND_IDX], self.helper.hand_grasp_local.unsqueeze(0))
        p_rot = quat_to_mat(plank[:, 3:])
        side = 0.16 * p_rot[:, :, 1]
        d1 = torch.maximum((l_g - (plank[:, :3] + side)).norm(dim=-1), (r_g - (plank[:, :3] - side)).norm(dim=-1))
        d2 = torch.maximum((l_g - (plank[:, :3] - side)).norm(dim=-1), (r_g - (plank[:, :3] + side)).norm(dim=-1))
        hands_on_edges = (torch.minimum(d1, d2) < 0.12).float()
        crouched = ((0.54 - q[:, 2]) / 0.06).clamp(0, 1) * (
            (q[:, :2] - self.pick[:2]).norm(dim=-1) < 0.45
        ).float()
        gripped = ((0.068 - grip_ap) / 0.020).clamp(0, 1) * crouched * hands_on_edges
        lift_cmd = torch.maximum(lifted, gripped)
        remaining = (plank[:, :2] - self.target[:2]).norm(dim=-1)
        carry = lift_cmd * ((remaining - 0.04) / 0.18).clamp(0, 1)
        pre_lift = 0.10 * crouched * hands_on_edges * on_rack
        dest[:, 2] = self.target[2] + pre_lift + (0.75 - self.target[2] - pre_lift) * carry
        delta = dest - plank[:, :3]
        step = delta * (0.45 / delta.norm(dim=-1, keepdim=True).clamp_min(0.45))
        rel = mv(RyT, plank[:, :3] + step - p_est)
        turn = torch.atan2(p_rot[:, 1, 0], -p_rot[:, 0, 0]).clamp(-0.35, 0.35)
        turn = turn * (1 - on_rack) * carry
        bridge_token = torch.cat(
            (rel, torch.stack((turn.sin(), turn.cos(), torch.zeros_like(turn)), -1)), -1
        )
        # Match Stage 2's 3-phase dynamic door obj_goal using actual latch state & HANDLE_UNLOCK_RAD:
        # 1) approach (dx > 0.68): g_hq=0, dyaw=0
        # 2) press handle (locked or d_ang < 0.05): g_hq=0.50, dyaw=-0.04 (keeps pressure until past relock)
        # 3) swing open & walk through (unlocked & d_ang >= 0.05): g_hq=0, dyaw=-0.24
        hx = self.hinges[idx]
        d_ang = q[:, self.angles].gather(1, idx[:, None]).squeeze(1)
        dx = q[:, 0] - hx
        swinging = torch.sigmoid((d_ang - 0.05) / 0.01)
        if locked is not None:
            is_locked = locked.gather(1, idx[:, None]).squeeze(1).float()
            swinging = swinging * (1.0 - is_locked)
        in_press = torch.sigmoid((0.68 - dx) / 0.06) * torch.sigmoid((dx - 0.15) / 0.06)
        pressing = in_press * (1.0 - swinging) * self.has_handle[idx].float()
        rem = ((1.55 - d_ang) / 0.50).clamp(0.0, 1.0)
        dyaw = -0.04 * pressing - 0.24 * swinging * rem
        g_hq = 0.50 * pressing
        d_fut = (d_ang - dyaw).clamp(0.0, 1.65)
        com_w = torch.stack(
            (hx - 0.507 * d_fut.sin(), -0.507 * d_fut.cos(), torch.full_like(hx, 1.05)),
            -1,
        )
        door_rel = mv(RyT, com_w - p_est)
        token = torch.cat(
            (door_rel, torch.stack((dyaw.sin(), dyaw.cos(), g_hq), -1)), -1
        )
        gap = scene.course_stage(q[:, 0], self.hinges) == 1
        return torch.where(gap[:, None], bridge_token, token)

    def observe(self, q, v, locked, hist, down, front, noise, odom_offset=None, odom_pos=None, odom_yaw=None, goal_noise=None):
        idx = scene.door_index(q[:, 0], self.hinges)
        goal, yaw, _, on_rack = self.commands(q, locked=locked)
        RyT = yaw_mat(quat_to_mat(q[:, 3:7])).transpose(-1, -2)
        token = self.object_goal(q, v, idx, on_rack, locked=locked, odom_pos=odom_pos, odom_yaw=odom_yaw)
        lock = locked.gather(1, idx[:, None]).squeeze(1)
        gap_seated = (scene.course_stage(q[:, 0], self.hinges) == 1) & scene.bridge_ready(q[:, self.plank])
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
            odom_offset=odom_offset,
            odom_pos=odom_pos,
            odom_yaw=odom_yaw,
            goal_noise=goal_noise,
            mask_arm_contacts=gap_seated.detach(),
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


def compute_gauntlet_stall(
    progress_x: torch.Tensor,
    q_x: torch.Tensor,
    plank_prev: torch.Tensor,
    plank_cur: torch.Tensor,
    door_prev: torch.Tensor,
    door_cur: torch.Tensor,
    stall: torch.Tensor,
    *,
    x_thresh: float = 0.05,
    plank_thresh: float = 0.005,
    door_thresh: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cumulative-anchor stall detector (fixes the single-step ``best_x - 0.05`` reset bug)."""
    x_prog = q_x < (progress_x - x_thresh)
    p_prog = (plank_cur - plank_prev).norm(dim=-1) > plank_thresh
    d_prog = (door_cur - door_prev).abs() > door_thresh
    progressed = x_prog | p_prog | d_prog
    new_anchor = torch.where(x_prog, q_x, progress_x)
    new_stall = torch.where(progressed, torch.zeros_like(stall), stall + 1)
    return new_anchor, new_stall, progressed


def compute_monotonic_door_reward(
    locked: torch.Tensor,
    h_ang: torch.Tensor,
    d_ang: torch.Tensor,
    *,
    unlock_rad: float = HANDLE_UNLOCK_RAD,
) -> torch.Tensor:
    """Strictly monotonic door reward across the latch unlock boundary (no 5.0 -> 3.5 drop)."""
    lock_f = locked.float()
    unlk_f = 1.0 - lock_f
    press = lock_f * 3.5 * (h_ang / unlock_rad).clamp(0.0, 1.0)
    swing = unlk_f * (4.0 + 4.0 * (d_ang / 1.30).clamp(0.0, 1.15))
    return press + swing


def _bridge_potential(
    plank: torch.Tensor,
    target: torch.Tensor,
    rest_z: float,
    *,
    carry_z: float = 0.75,
) -> torch.Tensor:
    """Smooth continuous lift -> carry -> seat potential (no boundary discontinuities)."""
    xy = (plank[:, :2] - target[:2]).norm(dim=-1)
    # Smooth target height blends from carry_z when far in XY down to target[2] when over the sills.
    over = torch.exp(-(xy / 0.25).square())
    goal_z = target[2] + (carry_z - target[2]) * (1.0 - over)
    lift_pot = ((plank[:, 2] - rest_z) / max(carry_z - rest_z, 1e-3)).clamp(0.0, 1.0) * (1.0 - over)
    z_err = (plank[:, 2] - goal_z).abs()
    carry_pot = torch.exp(-(xy / 0.65).square())
    seat_err = (plank[:, :3] - target).norm(dim=-1)
    p_rot = quat_to_mat(plank[:, 3:])
    align = p_rot[:, 0, 0].square() * p_rot[:, 2, 2].clamp_min(0)
    seat_pot = over * torch.exp(-(seat_err / 0.14).square()) * (0.3 + 0.7 * align)
    return 1.5 * lift_pot + 2.0 * carry_pot + 3.0 * seat_pot - 0.5 * z_err.clamp(0.0, 1.0)


def compute_phase_aware_bridge_reward(
    plank_prev: torch.Tensor,
    plank_cur: torch.Tensor,
    target: torch.Tensor,
    rest_z: float,
    dt: float,
    *,
    carry_z: float = 0.75,
) -> torch.Tensor:
    """Continuous potential-difference lift -> carry -> seat reward (no phase cliffs or standing farm)."""
    pot_prev = _bridge_potential(plank_prev, target, rest_z, carry_z=carry_z)
    pot_cur = _bridge_potential(plank_cur, target, rest_z, carry_z=carry_z)
    d_pot = ((pot_cur - pot_prev) / dt).clamp(-6.0, 6.0)
    seat_err = (plank_cur[:, :3] - target).norm(dim=-1)
    p_rot = quat_to_mat(plank_cur[:, 3:])
    align = p_rot[:, 0, 0].square() * p_rot[:, 2, 2].clamp_min(0)
    hold = 1.5 * torch.exp(-(seat_err / 0.10).square()) * align
    return d_pot + hold


def _build_critic_mlp(critic_dim: int = CRITIC_OBS_DIM):
    mlp = torch.nn.Sequential(
        torch.nn.Linear(critic_dim, 512),
        torch.nn.LayerNorm(512),
        torch.nn.ELU(),
        torch.nn.Linear(512, 512),
        torch.nn.LayerNorm(512),
        torch.nn.ELU(),
        torch.nn.Linear(512, 256),
        torch.nn.LayerNorm(256),
        torch.nn.ELU(),
        torch.nn.Linear(256, 1),
    )
    torch.nn.init.orthogonal_(mlp[-1].weight, gain=0.1)
    torch.nn.init.zeros_(mlp[-1].bias)
    return mlp


class Trainer:
    def __init__(self, cfg):
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size > 1:
            raise RuntimeError(
                f"ARX Stage 3 Nabla does not yet support distributed multi-GPU training (WORLD_SIZE={world_size})."
            )
        if not 0 < round(cfg.free_frac * cfg.num_envs) < cfg.num_envs:
            raise ValueError("Both the free and reference partitions need at least one env (num_envs / free_frac).")
        if not 0 < round(cfg.free_frac * cfg.bptt_batch) < cfg.bptt_batch:
            raise ValueError("Both the free and reference partitions need at least one BPTT row (bptt_batch / free_frac).")
        if any(not 0.0 <= prob <= 1.0 for prob in (cfg.bridge_start, cfg.interaction_start)):
            raise ValueError("Reset probabilities must be in [0, 1].")

        self.device = torch.device(cfg.device if cfg.device else "cuda:0")
        if self.device.type != "cuda":
            raise ValueError(f"ARX Stage 3 Nabla requires a CUDA device, got {self.device}.")
        torch.cuda.set_device(self.device)

        self.cfg = cfg
        meta = scene.build(cfg.islands, cfg.arch)
        self.info = scene.initialize(meta)
        self.nabla_normal = resolve_nabla_normal(self.info, cfg.nabla_normal)
        self.layout = self.info["com_layout"]
        self.course = c = Course(meta, cfg)
        self.ac = c.policy
        self.nfree = round(cfg.num_envs * cfg.free_frac)
        self.bfree = round(cfg.bptt_batch * cfg.free_frac)
        self.dr_scale = cfg.dr_scale if cfg.dr_enabled else 0.0
        self.obs_noise_eff = (cfg.obs_noise or {}) if cfg.dr_enabled else {
            "ang_vel": 0.0,
            "projected_gravity": 0.0,
            "joint_pos": 0.0,
            "joint_vel": 0.0,
            "contact_targets": 0.0,
            "goal_command": 0.0,
        }
        self.obs_noise_scale_eff = cfg.obs_noise_scale if cfg.dr_enabled else 0.0

        # Dual Critics: Vm (self.ac.critic + self.ac.critic_norm) for reference rows,
        # Vfs (self.critic_fs + self.critic_fs_norm) for free-goal corridor rows!
        self.critic_fs = _build_critic_mlp(CRITIC_OBS_DIM).to(self.device)
        self.critic_fs_norm = RunningNorm(CRITIC_OBS_DIM).to(self.device)
        if cfg.use_compile:
            self.critic_fs.compile(dynamic=False, options={"triton.cudagraphs": False})

        self.nominal = torch.zeros(self.info["com_words"], device=self.device)
        for k in ("kp", "kv"):
            start, n = self.layout["params.actuator_" + k]
            self.nominal[start : start + n] = torch.tensor(meta["nominal_" + k], device=self.device)
        self.actor_params = list(self.ac.actor.parameters()) + list(self.ac.down_enc.parameters())
        self.actor_opt = torch.optim.Adam(self.actor_params, lr=cfg.pods_lr, fused=True)
        self.critic_opt = torch.optim.Adam(self.ac.critic.parameters(), lr=cfg.critic_lr, fused=True)
        self.critic_fs_opt = torch.optim.Adam(self.critic_fs.parameters(), lr=cfg.vfs_lr, fused=True)

        self.ret_std_m = torch.tensor(1.0, device=self.device)
        self.ret_std_fs = torch.tensor(1.0, device=self.device)
        self.start_it = 0
        self.crossings = torch.zeros(4, device=self.device, dtype=torch.long)

        if c.resume_ck is not None:
            rck = c.resume_ck
            if "critic_fs" in rck:
                self.critic_fs.load_state_dict(rck["critic_fs"])
            if "critic_fs_norm" in rck:
                self.critic_fs_norm.load_state_dict(rck["critic_fs_norm"])
            if "opt_actor" in rck:
                self.actor_opt.load_state_dict(rck["opt_actor"])
            if "opt_critic" in rck:
                self.critic_opt.load_state_dict(rck["opt_critic"])
            if "opt_critic_fs" in rck:
                self.critic_fs_opt.load_state_dict(rck["opt_critic_fs"])
            if "ret_std_m" in rck:
                self.ret_std_m.copy_(rck["ret_std_m"].to(self.device))
            if "ret_std_fs" in rck:
                self.ret_std_fs.copy_(rck["ret_std_fs"].to(self.device))
            if "crossings" in rck:
                self.crossings.copy_(rck["crossings"].to(self.device))
            self.start_it = int(rck.get("iteration", rck.get("it", 0)))
        self.freeze_until = int(c.resume_ck.get("freeze_until", 0)) if c.resume_ck is not None else max(0, int(cfg.resume_actor_freeze_iters))

        self.scale = torch.full((ACT_DIM,), cfg.action_scale, device=self.device)
        self.scale[29:] = 1.0
        jnt_names = list(meta["robot_joint_names"])
        self.bias_scale = torch.tensor(
            [cfg.ankle_bias_range if "ankle" in jn else cfg.joint_bias_range for jn in jnt_names],
            dtype=torch.float32,
            device=self.device,
        )
        self.jnt_lo = torch.tensor([r[0] for r in meta["robot_jnt_range"]], dtype=torch.float32, device=self.device)
        self.jnt_hi = torch.tensor([r[1] for r in meta["robot_jnt_range"]], dtype=torch.float32, device=self.device)

        # Table S2 startup DR sampled ONCE per env (persists across episode resets).
        # NOTE: torso added mass, leg pseudo-inertia, and joint armature are not exported by the compiled
        # ARX NablaEngine gauntlet .so artifact (which exports actuator_kp, actuator_kv, torso COM, friction).
        self.startup_params, self.startup_friction, self.startup_bias = self._sample_startup_dr(cfg.num_envs)

        self.rollout = CapturedUpdate(self.imagine) if cfg.use_cuda_graph else self.imagine
        self.state = self.reset(torch.arange(cfg.num_envs, device=self.device))
        self.ring = {}
        skip_ring = ("warm", "length", "passed", "best_x", "progress_x", "progress_door", "stall")
        for key, x in self.state.items():
            if key not in skip_ring:
                dtype = torch.float16 if key in ("down", "front") else x.dtype
                self.ring[key] = torch.empty((cfg.ring_buffer_steps, *x.shape), device=self.device, dtype=dtype)
        self.count = 0

    def _sample_startup_dr(self, n: int):
        cfg = self.cfg
        params = self.nominal.expand(n, -1).clone()
        s = self.dr_scale
        if s > 0.0:
            for axis, (lo, hi) in enumerate(cfg.torso_com_range):
                params[:, axis] = (lo + torch.rand(n, device=self.device) * (hi - lo)) * s
            for k, (lo, hi) in (("kp", cfg.kp_scale_range), ("kv", cfg.kd_scale_range)):
                start = self.layout["params.actuator_" + k][0]
                params[:, start : start + 29] *= (
                    1.0 + (lo - 1.0 + torch.rand(n, 29, device=self.device) * (hi - lo)) * s
                )
            f_lo, f_hi = cfg.friction_range
            friction = 1.0 + (f_lo - 1.0 + torch.rand(n, device=self.device) * (f_hi - f_lo)) * s
        else:
            params[:, :3] = 0.0
            friction = torch.ones((n,), dtype=torch.float32, device=self.device)
        bias = (2.0 * torch.rand(n, 29, device=self.device) - 1.0) * (self.bias_scale.unsqueeze(0) * s)
        return params, friction, bias

    def _sample_episode_dr(self, n: int):
        cfg = self.cfg
        s = self.dr_scale
        odom_drift = torch.zeros((n, 3), dtype=torch.float32, device=self.device)
        odom_delay = torch.zeros((n,), dtype=torch.float32, device=self.device)
        if s > 0.0 and (cfg.odom_xy_radius > 0.0 or cfg.odom_z_range > 0.0):
            rad = torch.sqrt(torch.rand((n,), device=self.device)) * (cfg.odom_xy_radius * s)
            ang = torch.rand((n,), device=self.device) * (2.0 * math.pi)
            odom_drift[:, 0] = rad * torch.cos(ang)
            odom_drift[:, 1] = rad * torch.sin(ang)
            odom_drift[:, 2] = (2.0 * torch.rand((n,), device=self.device) - 1.0) * (cfg.odom_z_range * s)
        if s > 0.0:
            d_lo, d_hi = cfg.odom_delay_range_s
            if d_hi > 0.0:
                odom_delay = (d_lo + torch.rand((n,), device=self.device) * max(0.0, d_hi - d_lo)) * s
        max_lag = max(0, int(cfg.action_delay_max_substeps)) if s > 0.0 else 0
        lag = (
            torch.randint(0, max_lag + 1, (n,), dtype=torch.long, device=self.device)
            if max_lag > 0
            else torch.zeros((n,), dtype=torch.long, device=self.device)
        )
        return odom_drift, odom_delay, lag

    @torch.no_grad()
    def reset(self, ids):
        c = self.course
        cfg = self.cfg
        n = len(ids)
        ref_mask = ids >= self.nfree
        q, v, locked, frame, resumed = c.starting_state(n, ref_mask)
        end = c.ds.clip_starts + c.ds.clip_lengths - 1

        params = self.startup_params[ids].clone()
        friction = self.startup_friction[ids].clone()
        bias = self.startup_bias[ids].clone()
        odom_drift, odom_delay, lag = self._sample_episode_dr(n)

        # Asymmetric Table S2 reset pose/vel/joint randomization on reference rows
        # (with proper world -> body angular velocity rotation).
        s = self.dr_scale
        if s > 0.0 and ref_mask.any():
            r_idx = ref_mask.nonzero(as_tuple=False).squeeze(-1)
            m = len(r_idx)
            f_r = frame[r_idx]
            hand_contact = c.ds.region_flag[f_r, 7:13].any(dim=-1)
            pose_s = torch.where(hand_contact, float(cfg.hand_contact_pose_scale), 1.0) * s

            def _range(lohi: tuple[float, float], scale: float | torch.Tensor) -> torch.Tensor:
                lo, hi = float(lohi[0]), float(lohi[1])
                return (lo + torch.rand((m,), device=self.device) * (hi - lo)) * scale

            q_r = q[r_idx]
            v_r = v[r_idx]
            R_ref = quat_to_mat(q_r[:, 3:7])
            pr = cfg.reset_pose_ranges
            q_r[:, 0] += _range(pr[0], pose_s)
            q_r[:, 1] += _range(pr[1], pose_s)
            q_r[:, 2] += _range(pr[2], s)
            dq = _euler_to_quat_wxyz(_range(pr[3], pose_s), _range(pr[4], pose_s), _range(pr[5], pose_s))
            q_rot = _quat_mul_wxyz(dq, q_r[:, 3:7])
            q_r[:, 3:7] = q_rot / q_rot.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            R_new = quat_to_mat(q_r[:, 3:7])

            j_lo, j_hi = float(cfg.reset_joint_pos_range[0]), float(cfg.reset_joint_pos_range[1])
            qj = q_r[:, c.helper.robot_q_idx] + (j_lo + torch.rand((m, 29), device=self.device) * (j_hi - j_lo)) * s
            q_r[:, c.helper.robot_q_idx] = torch.clamp(qj, self.jnt_lo.unsqueeze(0), self.jnt_hi.unsqueeze(0))

            vr = cfg.reset_vel_ranges
            v_r[:, 0] += _range(vr[0], s)
            v_r[:, 1] += _range(vr[1], s)
            v_r[:, 2] += _range(vr[2], s)
            w_noise_w = torch.stack((_range(vr[3], s), _range(vr[4], s), _range(vr[5], s)), dim=-1)
            v_r[:, 3:6] = mv(R_new.transpose(-1, -2), mv(R_ref, v_r[:, 3:6]) + w_noise_w)
            q[r_idx] = q_r
            v[r_idx] = v_r

        prev = torch.where(resumed[:, None], c.holding_action(q, bias), 0.0)
        ctrl_prev = torch.nn.functional.pad(
            c.helper.action_to_ctrl(prev, cfg.action_scale, bias),
            (0, c.meta["nu"] - 34),
        )
        odom_hp, odom_hq = init_odom_history(q[:, 0:3], q[:, 3:7])
        hist, down, front = c.histories(q, v, prev, bias, obs_noise=self.obs_noise_eff, depth_noise=self.obs_noise_scale_eff)
        door_idx = scene.door_index(q[:, 0], c.hinges)
        door_ang = q[:, c.angles].gather(1, door_idx[:, None]).squeeze(1)
        return {
            "q": q,
            "v": v,
            "warm": torch.zeros_like(v),
            "locked": locked,
            "passed": locked.new_zeros(n, 4),
            "ever_seated": scene.bridge_ready(q[:, c.plank]),
            "frame": frame,
            "end": end[c.ds.frame_clip_id[frame]],
            "params": params,
            "bias": bias,
            "odom": odom_drift,
            "odom_delay": odom_delay,
            "odom_hp": odom_hp,
            "odom_hq": odom_hq,
            "ctrl_prev": ctrl_prev,
            "lag": lag,
            "friction": friction,
            "prev": prev,
            "prev2": prev.clone(),
            "hist": hist,
            "down": down,
            "front": front,
            "length": torch.zeros_like(frame),
            "best_x": q[:, 0].clone(),
            "progress_x": q[:, 0].clone(),
            "progress_door": door_ang.clone(),
            "stall": torch.zeros_like(frame),
        }

    def sense(self, s, noise, nfree):
        c = self.course
        f = slice(None, nfree)
        r = slice(nfree, None)
        if "odom_hp" in s:
            p_est, y_est = estimate_odom_pose(s["odom_hp"], s["odom_hq"], s["odom_delay"], s["odom"])
            p_f, y_f, p_r, y_r = p_est[f], y_est[f], p_est[r], y_est[r]
        else:
            p_f = y_f = p_r = y_r = None
        g_amp = float(self.obs_noise_eff.get("goal_command", 0.0)) if noise > 0 else 0.0
        c_amp = float(self.obs_noise_eff.get("contact_targets", 0.0)) if noise > 0 else 0.0
        free = c.observe(
            s["q"][f],
            s["v"][f],
            s["locked"][f],
            s["hist"][f],
            s["down"][f],
            s["front"][f],
            noise,
            odom_pos=p_f,
            odom_yaw=y_f,
            goal_noise=g_amp if noise > 0 else 0.0,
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
            odom_pos=p_r,
            odom_yaw=y_r,
            obs_noise={"goal_command": g_amp, "contact_targets": c_amp} if noise > 0 else {"goal_command": 0.0, "contact_targets": 0.0},
        )
        pack = {k: torch.cat((x, ref[3][k])) for k, x in free[3].items()}
        return (*[torch.cat((a, b)) for a, b in zip(free[:3], ref[:3], strict=True)], pack)

    def advance(self, s, action, pack):
        c = self.course
        locked = c.latch(s["q"].detach(), s["v"].detach(), s["locked"])
        params = scene.latch_params(s["params"], locked, self.layout)
        action = c.apply_action(action, s["prev"])
        ctrl_now = torch.nn.functional.pad(
            c.helper.action_to_ctrl(action, self.cfg.action_scale, s["bias"]),
            (0, self.course.meta["nu"] - 34),
        )
        if self.cfg.action_delay_max_substeps > 0 and self.dr_scale > 0.0:
            ctrl_arg = make_delayed_ctrl(s["ctrl_prev"], ctrl_now, s["lag"], substeps=4)
        else:
            ctrl_arg = ctrl_now
        q, v, w = torch_ffi.step(
            s["q"],
            s["v"],
            s["warm"],
            ctrl_arg,
            s["friction"],
            params,
            iterations=10,
            substeps=4,
            normal=self.nabla_normal,
        )
        ohp, ohq = push_odom_history(s["odom_hp"], s["odom_hq"], q[:, 0:3], q[:, 3:7])

        def push(key, x):
            return torch.cat((s[key][:, 1:], x[:, None]), dim=1)

        return dict(
            s,
            q=q,
            v=v,
            warm=w,
            locked=locked,
            ever_seated=s["ever_seated"] | scene.bridge_ready(q[:, c.plank]),
            prev=action,
            prev2=s["prev"],
            ctrl_prev=ctrl_now,
            odom_hp=ohp,
            odom_hq=ohq,
            frame=torch.minimum(s["frame"] + 1, s["end"]),
            hist=push("hist", c.helper.proprio_step(q, v, action, s["bias"], obs_noise=self.obs_noise_eff)),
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
        fin_state = torch.isfinite(s["q"]).all(-1) & torch.isfinite(s["v"]).all(-1) & torch.isfinite(s["hist"]).all(dim=(1, 2))
        if not fin_state.all():
            bad_s = (~fin_state).nonzero().flatten()
            for k, x in self.reset(bad_s).items():
                s[k][bad_s] = x
        vec, depth, critic, pack = self.sense(s, self.obs_noise_scale_eff, self.nfree)
        fin_obs = torch.isfinite(vec).all(-1) & torch.isfinite(critic).all(-1)
        if not fin_obs.all():
            bad_ids = (~fin_obs).nonzero().flatten()
            for k, x in self.reset(bad_ids).items():
                s[k][bad_ids] = x
            vec, depth, critic, pack = self.sense(s, self.obs_noise_scale_eff, self.nfree)
        for k, x in self.ring.items():
            x[self.count % len(x)].copy_(s[k])
        self.count += 1
        self.ac.vec_norm.update(vec)
        self.ac.critic_norm.update(critic[self.nfree :])
        self.critic_fs_norm.update(critic[: self.nfree])
        a = self.ac.act(vec, depth)
        nxt = self.advance(s, a + cfg.action_noise * torch.randn_like(a), pack)
        nxt["length"] += 1
        q = nxt["q"]
        door_idx = scene.door_index(q[:, 0], self.course.hinges)
        door_ang = q[:, self.course.angles].gather(1, door_idx[:, None]).squeeze(1)
        new_anchor, new_stall, progressed = compute_gauntlet_stall(
            s["progress_x"],
            q[:, 0],
            s["q"][:, self.course.plank][:, :3],
            q[:, self.course.plank][:, :3],
            s["progress_door"],
            door_ang,
            s["stall"],
        )
        nxt["progress_x"] = new_anchor
        nxt["progress_door"] = torch.where(progressed, door_ang, s["progress_door"])
        nxt["best_x"] = torch.minimum(s["best_x"], q[:, 0])
        nxt["stall"] = new_stall
        stalled = nxt["stall"] >= cfg.stall_steps
        stalled[self.nfree :] = False
        nonfin = (~torch.isfinite(q).all(-1)) | (~torch.isfinite(nxt["v"]).all(-1))
        done = (
            (self.course.fall_ratio(q) > 1)
            | (q[:, 0] < scene.FINISH)
            | (nxt["length"] >= cfg.max_ep_steps)
            | stalled
            | nonfin
        )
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
        t = torch.randint(min(self.count, self.cfg.ring_buffer_steps), (b,), device=self.device)
        e = torch.cat(
            (
                torch.randint(self.nfree, (self.bfree,), device=self.device),
                self.nfree + torch.randint(n - self.nfree, (b - self.bfree,), device=self.device),
            )
        )
        return {k: x[t, e].float() if x.dtype == torch.float16 else x[t, e] for k, x in self.ring.items()}

    def reward(self, s, nxt, pack, bv, ref_bv):
        cfg, c = self.cfg, self.course
        free, ref = slice(None, self.bfree), slice(self.bfree, None)
        q, v = nxt["q"], nxt["v"]
        a, prev, prev2 = nxt["prev"], s["prev"], s["prev2"]
        dt = c.helper.dt

        qf, vf = q[free], v[free]
        af, prevf, prev2f = a[free], prev[free], prev2[free]
        p, R, _vlin, _vang, _qj, _qdj, bp, bR, bv_live, _ = c.helper.extract_robot_fk(qf, vf)
        yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])

        # 1. Full 13-region track_planned_contact with DISTINCT finger pad positions + active gating
        idx = scene.door_index(s["q"][free, 0].detach(), c.hinges)
        stage = scene.course_stage(s["q"][free, 0].detach(), c.hinges)
        gap = (stage == 1).float()
        plank = qf[:, c.plank]
        plank_prev = s["q"][free, c.plank]
        seated = scene.bridge_ready(plank)
        # Once the bridge is seated on the sills, release BOTH elbow/hand (5..8) and finger (9..12)
        # planner tracking so the frozen Stage 2 planner cannot glue the arms onto the placed plank.
        arm_release_mask = 1.0 - gap * seated.float()

        pw13 = pack["plan_pos_w13"][free]
        pv13 = pack["plan_valid13"][free]
        pa13 = pack["plan_active13"][free]
        pdt13 = pack["plan_dt13"][free]
        pgrip = pack["plan_grip"][free]
        w13 = pv13 * (0.15 + 0.85 * pa13) * (1.0 - 0.5 * pdt13)

        w9 = torch.cat((w13[:, :5], w13[:, 5:9] * arm_release_mask[:, None]), dim=-1)
        has9 = (w9.sum(-1) > 0.1).float()
        e9 = ((bp - pw13[:, :9]).square().sum(-1) * w9).sum(-1) / w9.sum(-1).clamp_min(1e-4)
        r_plan_body = 4.5 * has9 * torch.exp(-e9 / (0.18**2))

        fg_pos = c.helper.finger_pad_positions(bp, bR, qf[:, c.helper.finger_q_idx])
        w4 = w13[:, 9:13] * arm_release_mask[:, None]
        has4 = (w4.sum(-1) > 0.1).float()
        e4 = ((fg_pos - pw13[:, 9:13]).square().sum(-1) * w4).sum(-1) / w4.sum(-1).clamp_min(1e-4)
        r_plan_finger = 4.0 * has4 * torch.exp(-e4 / (0.14**2))

        # Compare pre-clamp planner target against commanded aperture u_grip (NOT crushing empty air!)
        u_grip = 0.044 * (1.0 + torch.tanh(af[:, 29:31]))
        r_plan_grip = 1.2 * torch.exp(-((u_grip - pgrip) / 0.025).square()).mean(-1)

        # 2. Goal navigation
        goal, goal_yaw, _, _ = c.commands(s["q"][free].detach(), locked=s["locked"][free].detach())
        prev_dist = (s["q"][free, :2] - goal[:, :2]).norm(dim=-1)
        cur_dist = (p[:, :2] - goal[:, :2]).norm(dim=-1)
        progress_vel = ((prev_dist - cur_dist) / dt).clamp(-2.0, 1.2)
        r_nav = (
            3.5 * progress_vel
            + 2.0 * torch.exp(-(cur_dist**2) / (1.50**2))
            + 2.0 * torch.exp(-(cur_dist**2) / (0.45**2))
            + 1.2 * torch.cos(yaw - goal_yaw)
        )

        # 3. Monotonic hinged-door reward & phase-aware lift -> carry -> seat bridge reward
        lock = nxt["locked"][free].gather(1, idx[:, None]).squeeze(1)
        d_ang = qf[:, c.angles].gather(1, idx[:, None]).squeeze(1)
        d_prev = s["q"][free, c.angles].gather(1, idx[:, None]).squeeze(1)
        h_ang = handle_columns(qf, c.handles).gather(1, idx[:, None]).squeeze(1)
        unlk = (~lock).float()

        r_hinged = (1.0 - gap) * compute_monotonic_door_reward(lock, h_ang, d_ang, unlock_rad=HANDLE_UNLOCK_RAD)

        l_grasp = bp[:, LEFT_HAND_IDX] + mv(bR[:, LEFT_HAND_IDX], c.helper.hand_grasp_local.unsqueeze(0))
        r_grasp = bp[:, RIGHT_HAND_IDX] + mv(bR[:, RIGHT_HAND_IDX], c.helper.hand_grasp_local.unsqueeze(0))
        hand_obj_d2 = 0.5 * ((l_grasp - plank[:, :3]).square().sum(-1) + (r_grasp - plank[:, :3]).square().sum(-1))
        r_pre_grasp = (1.0 - has4) * (~seated).float() * 3.0 * torch.exp(-hand_obj_d2 / (0.75**2))
        r_stand_cross = gap * seated.float() * (
            2.5 * torch.exp(-((p[:, 2] - 0.76) / 0.15).square())
            + 1.5 * torch.exp(-((p[:, 1] - scene.GAP[1]) / 0.18).square())
            + 2.0 * (1.0 - torch.exp(-hand_obj_d2 / (0.35**2)))
        )
        r_free_obj = gap * (
            r_pre_grasp
            + (~seated).float() * compute_phase_aware_bridge_reward(plank_prev, plank, c.target, c.rest_z, dt)
            + r_stand_cross
        )
        r_obj = r_hinged + r_free_obj

        # 4. Uprightness & smoothness
        r_upright = 1.5 * R[:, 2, 2].clamp(0.0, 1.0) - 0.05 * vf[:, 3:5].square().sum(-1)
        da_f = (af - prevf)[:, :29].square().sum(-1)
        dda_f = (af - 2 * prevf + prev2f)[:, :29].square().sum(-1)
        r_reg = -0.10 * da_f - 0.05 * dda_f

        ratio = torch.maximum(c.fall_ratio(qf), (qf[:, 1] - scene.GAP[1]).abs() / 1.55)
        df = torch.sigmoid((ratio - 1) / max(cfg.soft_term_softness, 1e-3))
        df = torch.where(qf[:, 0] < scene.FINISH, torch.ones_like(df), df)
        nonfin_f = (~torch.isfinite(qf).all(-1)) | (~torch.isfinite(vf).all(-1))
        df = torch.where(nonfin_f, torch.ones_like(df), df)

        rf = dt * (r_plan_body + r_plan_finger + r_plan_grip + r_nav + r_obj + r_upright + r_reg) - cfg.term_penalty * df

        # One-time crossing bonuses & potential differences (no continuous milestone farm > v_max!)
        before = s["q"][free, :3]
        after = qf[:, :3]

        def progress(pos):
            return torch.sigmoid((c.hinges - 0.18 - pos[:, 0:1]) * 8).sum(-1)

        crossed = torch.sigmoid((scene.GAP[0] - after[:, 0]) * 7) - torch.sigmoid((scene.GAP[0] - before[:, 0]) * 7)
        forward = before[:, 0] - after[:, 0]
        ever_prev = s["ever_seated"][free] if "ever_seated" in s else scene.bridge_ready(plank_prev)
        seat_bonus = (stage == 1).float() * (seated & ~ever_prev).float() * 6.0
        rf = (
            rf
            + seat_bonus
            + 2.0 * (progress(after) - progress(before))
            + (stage == 1).float() * seated.float() * (8.0 * crossed + 4.5 * forward)
            + (stage >= 2).float() * unlk * (1.5 * (d_ang - d_prev) + 1.5 * forward)
        )

        def finish(pos):
            return torch.sigmoid((scene.FINISH - pos[:, 0]) * 6)

        rf = rf + 4.0 * (finish(after) - finish(before))
        rf = rf + 15.0 * ((before[:, 0] >= scene.FINISH) & (after[:, 0] < scene.FINISH) & (ratio < 1))
        invalid = self.invalid_crossing(s, nxt)[free]
        rf = torch.where(invalid, -torch.ones_like(rf), rf)
        df = torch.where(invalid, torch.ones_like(df), df)

        # Reference rows: pass Stage 2 planner targets so track_planned_contact is active!
        rr, dr, _, mr = c.helper.compute_reward_and_done(
            q[ref],
            v[ref],
            nxt["locked"][ref, 0],
            a[ref],
            prev[ref],
            nxt["frame"][ref],
            a_prev2=prev2[ref],
            bv_prev=ref_bv,
            planned_targets_w=pack["plan_pos_w"][ref],
            planned_mask=pack["plan_valid"][ref],
            eta_rew=1.0,
            action_scale=cfg.action_scale,
            term_penalty_w=cfg.term_penalty,
            soft_term_softness=cfg.soft_term_softness,
            stopgrad_contact_acc=cfg.stopgrad_contact_acc,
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

    def value_ref(self, x):
        return self.cfg.v_max * torch.tanh(self.ac.critic(self.ac.critic_norm(x)).squeeze(-1) / self.cfg.v_max)

    def value_fs(self, x):
        return self.cfg.v_max * torch.tanh(self.critic_fs(self.critic_fs_norm(x)).squeeze(-1) / self.cfg.v_max)

    def value(self, x):
        return self.value_ref(x)

    def imagine(self, batch):
        cfg = self.cfg
        s = dict(batch, warm=torch.zeros_like(batch["v"]))
        delta = torch.zeros((cfg.horizon, cfg.bptt_batch, ACT_DIM), device=self.device, requires_grad=True)
        bv = ref_bv = None
        rows = []
        noise = torch.zeros((cfg.bptt_batch, ACT_DIM), device=self.device)
        for t in range(cfg.horizon):
            vec, depth, critic, pack = self.sense(s, self.obs_noise_scale_eff, self.bfree)
            with torch.no_grad():
                latent, _ = self.ac.encode_down(depth)
            pi = self.ac.act_with_latent(vec, latent)
            noise = cfg.imagine_action_noise * torch.randn_like(pi)
            nxt = self.advance(s, pi + delta[t] + noise, pack)
            r, d, bv, ref_bv, da = self.reward(s, nxt, pack, bv, ref_bv)
            rows.append((vec.detach(), depth.half(), critic.detach(), pack["scan_gt"], pi.detach(), r, d, da))
            s = nxt
        vec, depth, critic, scan, pi, r, d, da = map(torch.stack, zip(*rows, strict=True))
        terminal = self.sense(s, 0.0, self.bfree)[2]
        alive = torch.stack(list(itertools.accumulate((1 - d).unbind(), torch.mul)))
        weight = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
        disc = cfg.gamma ** torch.arange(cfg.horizon, device=self.device, dtype=torch.float32)

        f = slice(None, self.bfree)
        rf_sl = slice(self.bfree, None)
        v_term = torch.cat((self.value_fs(terminal[f]), self.value_ref(terminal[rf_sl])), dim=0)
        objective = (disc[:, None] * weight * r).sum(0) + cfg.gamma**cfg.horizon * alive[-1] * v_term
        obj_norm = torch.cat(
            (
                objective[f] / self.ret_std_fs.detach().clamp_min(1e-3),
                objective[rf_sl] / self.ret_std_m.detach().clamp_min(1e-3),
            ),
            dim=0,
        )
        grad = torch.autograd.grad(-obj_norm.mean(), delta)[0]
        raw_da = pi[:, f, :29].diff(dim=0)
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
            "raw_da": raw_da.square().mean(-1).sqrt().mean() if cfg.horizon > 1 else da.new_zeros(()),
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
        changes = [float((again[k] - x).float().std()) for k, x in zip(("noise", "vec", "depth"), old, strict=True)]
        assert min(changes) > 0
        print("graph gradient max error", err, "noise deltas", changes, flush=True)
        stage = scene.course_stage(batch["q"][: self.bfree, 0], self.course.hinges)
        grad = eager["grad"][:, : self.bfree]
        for j in range(4):
            mask = stage == j
            if mask.any():
                rms = grad[:, mask].square().mean().sqrt().item()
                assert rms > 0
                print(f"stage {j + 1} rows={int(mask.sum())} action gradient RMS={rms:.6g}")
        assert all(torch.isfinite(x).all() for x in eager.values())
        self.checked = True

    def update(self, out, it):
        cfg = self.cfg
        f = slice(None, self.bfree)
        rf_sl = slice(self.bfree, None)
        decay_horizon = max(1, int(cfg.pods_decay_iters) if cfg.pods_decay_iters > 0 else cfg.iters)
        decay = 0.5 + 0.5 * math.cos(math.pi * min(it, decay_horizon) / decay_horizon)

        def step(opt, loss, params):
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn):
                opt.step()

        # Dual-regime return std tracking (separate normalization for free Vfs vs ref Vm)
        with torch.no_grad():
            obj = out["objective"]
            mom = float(cfg.return_norm_momentum)
            if torch.isfinite(obj[f]).all() and obj[f].numel() > 1:
                self.ret_std_fs.mul_(mom).add_(obj[f].std().clamp_min(1e-3), alpha=1.0 - mom)
            if torch.isfinite(obj[rf_sl]).all() and obj[rf_sl].numel() > 1:
                self.ret_std_m.mul_(mom).add_(obj[rf_sl].std().clamp_min(1e-3), alpha=1.0 - mom)

        # Actor PODS update:
        # - During resume_actor_freeze_iters: skip ALL actor updates (both critics warm up)
        # - During vfs_warmup_iters: exclude FREE rows from actor updates, keep ref rows active
        # - Afterward: compute PODS targets SEPARATELY for free and ref regimes!
        if it > max(self.freeze_until, cfg.critic_warmup_steps):
            step_rms = cfg.pods_step_rms * (cfg.pods_step_floor + (1.0 - cfg.pods_step_floor) * decay)
            self.actor_opt.param_groups[0]["lr"] = cfg.pods_lr * (0.15 + 0.85 * decay)
            tgt_m, w_m, _ = pods_compute_targets(
                out["grad"][:, rf_sl],
                out["pi"][:, rf_sl],
                self.scale,
                cfg.pods_clip,
                step_rms,
                row_weight=out["weight"][:, rf_sl],
                max_delta_rad=cfg.pods_max_rad,
            )
            if it <= cfg.vfs_warmup_iters:
                vec_sel = out["vec"][:, rf_sl]
                dep_sel = out["depth"][:, rf_sl]
                scn_sel = out["scan"][:, rf_sl]
                tgt_sel = tgt_m
                w_sel = w_m
            else:
                tgt_f, w_f, _ = pods_compute_targets(
                    out["grad"][:, f],
                    out["pi"][:, f],
                    self.scale,
                    cfg.pods_clip,
                    step_rms,
                    row_weight=out["weight"][:, f],
                    max_delta_rad=cfg.pods_max_rad,
                )
                n_tot_w = float(out["weight"].numel())
                wf_norm = w_f / w_f.sum().clamp_min(1.0) * cfg.free_frac * n_tot_w
                wm_norm = w_m / w_m.sum().clamp_min(1.0) * (1.0 - cfg.free_frac) * n_tot_w
                vec_sel = torch.cat((out["vec"][:, f], out["vec"][:, rf_sl]), dim=1)
                dep_sel = torch.cat((out["depth"][:, f], out["depth"][:, rf_sl]), dim=1)
                scn_sel = torch.cat((out["scan"][:, f], out["scan"][:, rf_sl]), dim=1)
                tgt_sel = torch.cat((tgt_f, tgt_m), dim=1)
                w_sel = torch.cat((wf_norm, wm_norm), dim=1)

            v_flat = vec_sel.reshape(-1, vec_sel.shape[-1])
            d_flat = dep_sel.reshape(-1, 3, *dep_sel.shape[-2:])
            s_flat = scn_sel.reshape(-1, scn_sel.shape[-1])
            y_flat = tgt_sel.reshape(-1, ACT_DIM)
            w_flat = w_sel.reshape(-1)
            v_flat, y_flat, w_flat = finite_pods_rows(v_flat, y_flat, w_flat)
            ds_ok = torch.isfinite(d_flat).all(dim=(1, 2, 3)) & torch.isfinite(s_flat).all(dim=-1)
            d_flat = torch.where(ds_ok[:, None, None, None], d_flat, torch.zeros_like(d_flat))
            s_flat = torch.where(ds_ok[:, None], s_flat, torch.zeros_like(s_flat))
            w_flat = torch.where(ds_ok, w_flat, torch.zeros_like(w_flat))
            n_tot = v_flat.shape[0]
            mb_n = min(max(1, int(cfg.pods_batch)), n_tot)
            for _ in range(cfg.pods_steps):
                i = torch.randint(0, n_tot, (mb_n,), device=self.device)
                depth = d_flat[i].float()
                vec = v_flat[i]
                z, scan = self.ac.encode_down(depth)
                pred = self.ac.act_with_latent(vec, z)
                with torch.no_grad():
                    anchor = self.course.teacher.act(vec, depth)
                    anchor = torch.where(torch.isfinite(anchor), anchor, pred.detach())

                def mse(y, pred=pred):
                    return ((pred - y) * self.scale).square().mean(-1)

                weights = w_flat[i]
                loss = (weights * (mse(y_flat[i]) + cfg.anchor * mse(anchor))).sum() / weights.sum().clamp_min(1.0)
                loss = loss + 0.1 * torch.nn.functional.smooth_l1_loss(scan, s_flat[i], beta=0.05)
                step(self.actor_opt, loss, self.actor_params)

        # Dual Critic updates with finite_critic_batch sanitation!
        def _fit_critic(critic_net, critic_norm, critic_opt, sl):
            with torch.no_grad():
                seq = out["critic"][:, sl]
                r_sl = out["r"][:, sl]
                d_sl = out["d"][:, sl]
                w_sl = out["weight"][:, sl]
                vals = (
                    cfg.v_max
                    * torch.tanh(critic_net(critic_norm(seq.flatten(0, 1))).squeeze(-1) / cfg.v_max)
                ).reshape(seq.shape[:2])
                targs = lambda_return_targets(r_sl, d_sl, vals, cfg.gamma, cfg.lam).clamp(-cfg.v_max, cfg.v_max)
                seq, targs, w_sl, _bad = finite_critic_batch(seq, targs, w_sl)
            last_loss = torch.zeros((), device=self.device)
            Xf = seq[:-1].flatten(0, 1)
            Yf = targs.flatten()
            Wf = w_sl.flatten()
            for _ in range(cfg.critic_epochs):
                for idx in torch.randperm(Yf.numel(), device=self.device).chunk(max(1, cfg.critic_minibatches)):
                    err = critic_net(critic_norm(Xf[idx])).squeeze(-1) - Yf[idx]
                    weights = Wf[idx]
                    vloss = (weights * err.square()).sum() / weights.sum().clamp_min(1.0)
                    step(critic_opt, vloss, critic_net.parameters())
                    last_loss = vloss.detach()
            return last_loss

        loss_fs = _fit_critic(self.critic_fs, self.critic_fs_norm, self.critic_fs_opt, f)
        loss_m = _fit_critic(self.ac.critic, self.ac.critic_norm, self.critic_opt, rf_sl)

        with torch.no_grad():
            for dest, src in zip(self.course.ema.parameters(), self.ac.parameters(), strict=True):
                dest.lerp_(src, cfg.actor_ema)
            for dest, src in zip(self.course.ema.buffers(), self.ac.buffers(), strict=True):
                dest.copy_(src)
        return loss_fs, loss_m

    def train(self):
        cfg = self.cfg
        if cfg.log_dir:
            log = Path(cfg.log_dir)
        else:
            log = Path(cfg.log_root) / cfg.run_name / time.strftime("%Y%m%d_%H%M%S")
        log.mkdir(parents=True, exist_ok=True)
        self.checked = False
        timings = []
        for it in range(self.start_it + 1, cfg.iters + 1):
            self.course.iter_progress = it / max(1, cfg.iters)
            start = time.perf_counter()
            for _ in range(max(1, cfg.collect_steps)):
                q = self.collect()
            batch = self.sample()
            self.ac.requires_grad_(False)
            try:
                out = self.rollout(batch)
                if cfg.verify and cfg.use_cuda_graph and self.rollout.graph is not None and not self.checked:
                    self.verify(batch)
            finally:
                self.ac.requires_grad_(True)
            loss_fs, loss_m = self.update(out, it)
            if cfg.verify:
                vals = [*out.values(), q, self.state["v"], loss_fs, loss_m]
                assert torch.stack([x.isfinite().all() for x in vals]).all()
                torch.cuda.synchronize()
                if it > self.start_it + 5:
                    timings.append(time.perf_counter() - start)
            if it % cfg.log_interval == 0 or it in (self.start_it + 1, cfg.iters):
                fstr = " [ALL FROZEN]" if it <= self.freeze_until else (" [VFS WARMUP]" if it <= cfg.vfs_warmup_iters else "")
                print(
                    f"iter={it}/{cfg.iters}{fstr} J={out['objective'].mean():.4f} da={out['da']:.4f} raw_da={out['raw_da']:.4f} "
                    f"vfs={loss_fs:.4f} vm={loss_m:.4f} grad_rms={out['grad'].square().mean().sqrt():.6g} "
                    f"crossings[lock,gap,push,lock]={self.crossings.tolist()}",
                    flush=True,
                )
            if it % cfg.save_interval == 0 or it == cfg.iters:
                torch.save(
                    {
                        "format_version": CKPT_FORMAT_VERSION,
                        "stage": 3,
                        "has_planner": True,
                        "it": it,
                        "iteration": it,
                        "ac": self.ac.state_dict(),
                        "ac_ema": self.course.ema.state_dict(),
                        "teacher": self.course.teacher.state_dict(),
                        "planner": self.course.planner.state_dict(),
                        "critic_fs": self.critic_fs.state_dict(),
                        "critic_fs_norm": self.critic_fs_norm.state_dict(),
                        "opt_actor": self.actor_opt.state_dict(),
                        "opt_critic": self.critic_opt.state_dict(),
                        "opt_critic_fs": self.critic_fs_opt.state_dict(),
                        "ret_std_m": self.ret_std_m.detach().cpu(),
                        "ret_std_fs": self.ret_std_fs.detach().cpu(),
                        "crossings": self.crossings.detach().cpu(),
                        "freeze_until": self.freeze_until,
                        "cfg": asdict(cfg),
                    },
                    log / f"model_{it}.pt",
                )
        if cfg.verify and cfg.use_cuda_graph and not self.checked:
            raise RuntimeError("Need at least four iterations for CUDA Graph verification")
        if timings:
            print("it/s", 1 / np.mean(timings), "peak reserved GiB", torch.cuda.max_memory_reserved() / 2**30, log)


if __name__ == "__main__":
    import tyro

    config = tyro.cli(Config)
    torch.manual_seed(config.seed)
    Trainer(config).train()
