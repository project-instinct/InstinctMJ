"""Dual-camera Stage 3 with three independent locks and two movable obstacles."""

from __future__ import annotations

import copy
import itertools
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
from nablaengine import torch_ffi
from nablaengine.sensors.torch_rays import BodyScene, SceneRays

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
from instinct_mj.rl.acp.arx_dynamic_scene import load_arx_dynamic_dataset
from instinct_mj.rl.acp.arx_dynamic_stage2 import (
    ACT_DIM,
    PROPRIO_HIST,
    GenericArxEnvHelper,
)
from instinct_mj.rl.acp.optim import CapturedUpdate
from instinct_mj.rl.acp.runner import lambda_return_targets
from instinct_mj.rl.nablamimic.ops import pods_compute_targets
from instinct_mj.rl.supermimic.rotations import quat_to_mat

DEFAULT_CKPT = "/tmp/arx_s2_4000/dual_s2_model_4000_local.pt"
DEFAULT_DATA = "/home/duanxin/DataHHD/datasets/acp/g1_arx_contacts_stride"


@dataclass
class Config(Stage3Config):
    dataset: str = DEFAULT_DATA
    load_stage2: str = DEFAULT_CKPT
    run_name: str = "arx_gauntlet"
    free_frac: float = 0.70
    action_blend: float = (
        0.85  # 1.0 disables filtering. Gripper commands always pass through.
    )
    anchor: float = 0.35
    rate: float = 0.22
    acceleration: float = 0.12
    action_noise: float = 0.015
    imagine_action_noise: float = 0.015
    pods_step_rms: float = 0.012
    max_ep_steps: int = 1100
    critic_warmup_steps: int = 0
    verify: bool = False
    log_interval: int = 10
    crate_probability: float = 0.5
    locked_probability: float = 1.0  # Doors with handles (DOOR_HAS_HANDLE) are locked; handle-free doors are always unlocked push doors.
    interaction_start: float = 0.15  # Free worlds starting at the first handle.


class DepthRays(SceneRays):
    """Map the native -1 miss sentinel to far depth before clipping and noise."""

    def cast(self, pos, rot, off, dirs, max_distance=10.0, **kwargs):
        distance, *rest = super().cast(pos, rot, off, dirs, max_distance, **kwargs)
        return (torch.where(distance < 0, max_distance, distance), *rest)


class GauntletCamera(DualDepthCameraGPU):
    def __init__(self, meta, ds):
        super().__init__(meta, ds)
        self.sr = DepthRays("cuda", terrain=scene.terrain(), cell=0.5)
        m = mujoco.MjModel.from_xml_path(meta["xml"])
        self.boxes = [meta["block_qadr"], meta["bridge_qadr"]]
        names = ["block", "bridge"] + [
            name + s for name in ("door", "handle") for s in scene.SUFFIX
        ]
        self.ids = [m.body(n).id for n in names]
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
            view, geom_ids=[i for i, b in enumerate(m.geom_bodyid) if b in self.ids]
        )
        self.hinges = torch.tensor(scene.DOORS, device="cuda")
        self.angles = torch.tensor(meta["doors_q_idx"], device="cuda")
        self.handles = torch.tensor(meta["handles_q_idx"], device="cuda")

    def slots(self, q):
        pos = q.new_zeros(len(q), self.dyn.nbody, 3)
        quat = q.new_zeros(len(q), self.dyn.nbody, 4)
        for b, a in zip(self.ids[:2], self.boxes, strict=True):
            pos[:, b] = q[:, a : a + 3]
            quat[:, b] = q[:, a + 3 : a + 7]
        d, h = q[:, self.angles], q[:, self.handles]
        cd, sd, ch, sh = (
            torch.cos(d / 2),
            -torch.sin(d / 2),
            torch.cos(h / 2),
            -torch.sin(h / 2),
        )
        z = torch.zeros_like(d)
        qd = torch.stack((cd, z, z, sd), -1)
        qh = torch.stack((cd * ch, cd * sh, sd * sh, sd * ch), -1)
        for j in range(3):
            door, handle = self.ids[2 + j], self.ids[5 + j]
            pos[:, door, 0] = self.hinges[j]
            pos[:, handle, 0] = self.hinges[j] - 0.9 * torch.sin(d[:, j])
            pos[:, handle, 1] = -0.9 * torch.cos(d[:, j])
            pos[:, handle, 2] = 0.98
            quat[:, door] = qd[:, j]
            quat[:, handle] = qh[:, j]
        return self.dyn.slots(pos, quat)

    @torch.no_grad()
    def _torso_and_objs(self, q):
        p, R, j = q[:, :3], quat_to_mat(q[:, 3:7]), q[:, self.robot_q_idx]
        z = torch.zeros_like(p)
        bp, br, _, _ = self.torso_kin.forward_all(p, R, z, z, j, torch.zeros_like(j))
        return p, R, bp[:, 0], br[:, 0], self.slots(q)


class Course:
    def __init__(self, meta, cfg, *, evaluation=False):
        if not 0 < cfg.action_blend <= 1:
            raise ValueError("action_blend must be in (0,1]")
        self.cfg = cfg
        self.meta = meta
        ds = self.ds = load_arx_dynamic_dataset(cfg.dataset, meta)
        self.helper = GenericArxEnvHelper(ds, meta)
        self.cam = GauntletCamera(meta, ds)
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
        self.stand = ds.qpos[ds.clip_starts[clips[2]]].clone()
        self.demo = torch.cat(
            [
                torch.arange(
                    int(ds.clip_starts[c]),
                    int(ds.clip_starts[c] + ds.clip_lengths[c]) - 20,
                    device="cuda",
                )
                for c in clips
            ]
        )
        # Bootstrap reach and press gradients within H=16, even before the
        # free policy learns to approach the first lock. No future demo input.
        approach = ds.qpos[self.demo, 0] - self.hinges[0]
        self.reach = self.demo[
            (approach > 0.22) & (approach < 0.60) & ds.locked[self.demo].bool()
        ]
        if not len(self.reach) and cfg.interaction_start and not evaluation:
            raise ValueError(
                "No locked approach frames. Set --interaction-start 0 to use standing starts only."
            )
        self.park = torch.tensor(scene.PARK, device="cuda")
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
            locked, q[:, self.angles], q[:, self.handles], v[:, self.vel]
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
        q[:, 0] = 48.7 + rand(n) * 0.68
        q[:, 1] = -0.99 + rand(n) * 0.56
        has_handle = torch.tensor(scene.DOOR_HAS_HANDLE, dtype=torch.bool, device="cuda").unsqueeze(0)
        locked = has_handle & (rand(n, 3) < self.cfg.locked_probability)
        q[:, self.angles] = (~locked).float() * (0.04 * rand(n, 3))
        q[:, self.handles] = 0
        if self.cfg.interaction_start:
            at_handle = (~ref) & (rand(n) < self.cfg.interaction_start)
            starts = self.reach[torch.randint(len(self.reach), (n,), device=q.device)]
            # Leave the second and third randomized door states intact.
            stop = self.meta["doors_q_idx"][1]
            vstop = self.meta["doors_v_idx"][1]
            q[at_handle, :stop] = self.ds.qpos[starts[at_handle], :stop]
            v[at_handle, :vstop] = self.ds.qvel[starts[at_handle], :vstop]
            locked[at_handle, 0] = True
        q[ref] = self.ds.qpos[f[ref]]
        v[ref] = self.ds.qvel[f[ref]]
        locked[ref, 0] = self.ds.locked[f[ref]]
        locked[ref, 1:] = True
        for j, a in enumerate(self.cam.boxes):
            on = (rand(n) < self.cfg.crate_probability) & ~ref
            pos = torch.stack(
                (
                    self.hinges[j] - 1.45 - 0.1 * rand(n),
                    -0.75 + 0.35 * rand(n),
                    q.new_full((n,), 0.23),
                ),
                -1,
            )
            q[:, a : a + 3] = torch.where(on[:, None], pos, self.park[j])
            q[:, a + 3 : a + 7] = 0
            q[:, a + 3] = 1
        return q, v, locked, f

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

        def select(x, start):
            pairs = x[:, start : start + 6].reshape(len(q), 3, 2)
            return pairs.gather(1, idx[:, None, None].expand(-1, 1, 2)).squeeze(1)

        local_q, local_v = q.clone(), v.clone()
        local_q[:, :3] = q[:, :3] + offset
        for x, src, i in (
            (local_q, q, self.helper.door_qadr),
            (local_v, v, self.helper.door_vadr),
        ):
            x[:, i : i + 2] = select(src, i)
        return local_q, local_v, locked.gather(1, idx[:, None]).squeeze(1), offset

    def observe(self, q, v, locked, hist, down, front, noise):
        idx = scene.door_index(q[:, 0], self.hinges)
        goal = scene.waypoint(q, self.hinges)
        yaw = q.new_full((len(q),), math.pi)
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
            # Half-second walking command. Brake near the handle to match
            # the displacements seen in Stage 2's opening sequences.
            lookahead=0.12
            + 0.23
            * (
                1
                - torch.exp(
                    -((q[:, 0:1] - self.hinges[None, :] - 0.53) / 0.52).square()
                ).amax(1, keepdim=True)
            ),
            obj_goal=self.token,
        )
        # Only the privileged final nine words describe the door. RGB-D rays
        # and all policy inputs always use the actual world, including past doors.
        from instinct_mj.rl.acp.arx_dualcam_stage3 import _extract_door_front_handle_w
        from instinct_mj.rl.supermimic.rotations import mv, yaw_mat

        lq, lv, _, _ = self.local(q, v, locked, idx)
        handle, d, h = _extract_door_front_handle_w(self.helper, lq)
        rel = mv(yaw_mat(quat_to_mat(q[:, 3:7])).transpose(-1, -2), handle - lq[:, :3])
        info = torch.stack(
            (
                d,
                lv[:, self.helper.door_vadr],
                h,
                lv[:, self.helper.handle_vadr],
                lock.float(),
                torch.ones_like(d),
            ),
            -1,
        )
        return vec, ds, torch.cat((critic[:, :-9], rel, info), -1), pack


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
            if key not in ("warm", "length", "passed"):
                dtype = torch.float16 if key in ("down", "front") else x.dtype
                self.ring[key] = torch.empty(
                    (cfg.ring_buffer_steps, *x.shape), device="cuda", dtype=dtype
                )
        self.count = 0
        self.crossings = torch.zeros(3, device="cuda", dtype=torch.long)

    @torch.no_grad()
    def reset(self, ids):
        c = self.course
        n = len(ids)
        q, v, locked, frame = c.starting_state(n, ids >= self.nfree)
        end = c.ds.clip_starts + c.ds.clip_lengths - 1
        params = self.nominal.expand(n, -1).clone()

        def noise(width):
            return (2 * torch.rand(n, width, device="cuda") - 1) * self.cfg.dr_scale

        params[:, :3] = 0.025 * noise(3)
        for k in ("kp", "kv"):
            start = self.layout["params.actuator_" + k][0]
            params[:, start : start + 29] *= 1 + 0.10 * noise(29)
        bias = 0.01 * noise(29)
        prev = q.new_zeros(n, ACT_DIM)
        hist, down, front = c.histories(q, v, prev, bias)
        return {
            "q": q,
            "v": v,
            "warm": torch.zeros_like(v),
            "locked": locked,
            "passed": torch.zeros_like(locked),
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
        ctrl = torch.nn.functional.pad(ctrl, (0, 2))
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
        return (crossing & nxt["locked"]).any(dim=1)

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
        done = (
            (q[:, 2] < 0.44)
            | (quat_to_mat(q[:, 3:7])[:, 2, 2] < 0.55)
            | (q[:, 0] < 40.95)
            | (nxt["length"] >= cfg.max_ep_steps)
        )
        # Record first forward crossings per episode (free rows only).
        boundary = self.course.hinges - 0.28
        through = (q[:, :1] < boundary) & ~nxt["locked"]
        self.crossings += (through & ~s["passed"])[: self.nfree].sum(0)
        nxt["passed"] = s["passed"] | through
        done |= self.invalid_crossing(s, nxt)
        done |= (q[:, 1] < -1.7) | (q[:, 1] > 0.7)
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
        idx = scene.door_index(s["q"][free, 0].detach(), c.hinges)
        lq, lv, lock, offset = c.local(q[free], v[free], nxt["locked"][free], idx)
        goal = scene.waypoint(s["q"][free].detach(), c.hinges)
        distance = (s["q"][free, :2] - goal[:, :2]).norm(dim=-1)
        rf, df, _, mf = compute_stage3_free_reward_and_done(
            c.helper,
            lq,
            lv,
            lock,
            a[free],
            prev[free],
            prev2[free],
            bv,
            distance,
            goal + offset,
            q.new_full((self.bfree,), math.pi),
            pack["plan_pos_w"][free] + offset[:, None],
            pack["plan_valid"][free],
            action_scale=cfg.action_scale,
            term_penalty_w=cfg.term_penalty,
            soft_term_softness=cfg.soft_term_softness,
        )
        # Reward progress through every portal and clearing the lane near a crate.
        before = s["q"][free, :3]
        after = q[free, :3]

        def progress(p):
            return torch.sigmoid((c.hinges - 0.18 - p[:, 0:1]) * 8).sum(-1)

        # Keep credit for cleared doors when the local task switches back
        # to a locked door. Otherwise waiting in a doorway earns more return.
        rf = (
            rf
            + c.helper.dt * 13.0 * idx.float()
            + 2 * (progress(after) - progress(before))
        )
        for j in c.cam.boxes:
            near = torch.exp(
                -((before[:, :2] - s["q"][free, j : j + 2]).square().sum(-1)) / 0.7
            )
            clearance = (q[free, j + 1] + 0.5).square() - (
                s["q"][free, j + 1] + 0.5
            ).square()
            rf = rf + near * clearance.clamp(-0.1, 0.1)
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
        smooth = c.helper.dt * (
            (cfg.rate - 0.10) * da + (cfg.acceleration - 0.05) * dda
        )
        return (
            torch.cat((rf, rr)) - smooth,
            torch.cat((df, dr)),
            mf["bv_live"],
            mr["bv_live"],
            mf["da_rms"].mean(),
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
            start = time.perf_counter()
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
                    f"grad_rms={out['grad'].square().mean().sqrt():.6g} crossings={self.crossings.tolist()}",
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
            config.crate_probability,
            config.locked_probability,
            config.interaction_start,
        )
    ):
        raise ValueError("Reset probabilities must be in [0,1]")
    Trainer(config).train()
