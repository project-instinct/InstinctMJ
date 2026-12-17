"""NablaEngine differentiable physics bridge for ACP Stage 1 / Stage 2 / Stage 3.

Supports:
  * Both 23-DOF (welded wrists) and 29-DOF (``ACP_ARTICULATED_WRISTS=1``) ACP Unitree G1 models.
  * Stage 1 / Stage 2 dataset terrain tiles AND Stage 3 procedural goal-reaching arena tiles
    (automatically extracted into tight GPU heightfield tiles for ``nablaengine.torch_ffi``).
  * Exact ACP actuator control law: per-env encoder bias (``XI_BIAS``), differentiable action-delay
    substep blending (``XI_LAG``), per-env friction (``XI_FRIC``), and torso CoM offset (``XI_COM``).
  * Zero-host-sync exact normal contact force readout across all 9 ACP ``CONTACT_LINKS`` directly
    from ``torch_ffi.last_contacts()``, converted to sharp contact logits (or optionally blended with
    ``mdp.geo`` geometric clearance when differentiable contact gradients are desired).
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

from instinct_mj.rl.supermimic.rotations import mat_to_quat, mv, quat_to_mat
from instinct_mj.rl.supermimic.terrain import MISS_HEIGHT, load_or_build_heightmap
from instinct_mj.tasks.acp.goal_terrains import ARENA_GEOM_PREFIX

from .layout import ARTICULATED_WRISTS
from .mdp import ACPMDP, XI_BIAS, XI_COM, XI_FRIC, XI_LAG
from .motion import NUM_CONTACT
from .planner import CONTACT_LINKS


def _pack_heightmap_tiles(
    heights: np.ndarray,
    x0: float,
    y0: float,
    resolution: float,
    centers: np.ndarray | None = None,
    half_x: float = 12.0,
    half_y: float = 8.0,
    tile_chunk_m: float = 16.0,
) -> tuple[list[np.ndarray], list[list[int]], list[np.ndarray]]:
    """Slice a dense heightmap into tight non-empty MuJoCo heightfield tiles."""
    ny, nx = heights.shape
    hf_heads, hf_ints, hf_datas = [], [], []

    def _emit_patch(r0: int, r1: int, c0: int, c1: int) -> None:
        sub = heights[r0 : r1 + 1, c0 : c1 + 1]
        valid = sub > MISS_HEIGHT + 1.0
        if not valid.any():
            return
        ys, xs = np.where(valid)
        rr0, rr1 = r0 + int(ys.min()), r0 + int(ys.max())
        cc0, cc1 = c0 + int(xs.min()), c0 + int(xs.max())
        patch = heights[rr0 : rr1 + 1, cc0 : cc1 + 1].copy()
        z_min = float(patch[patch > MISS_HEIGHT + 1.0].min())
        z_max = float(patch.max())
        patch[patch <= MISS_HEIGHT + 1.0] = z_min
        z_span = max(z_max - z_min, 1e-3)
        norm_h = np.clip((patch - z_min) / z_span, 0.0, 1.0).astype(np.float64)
        nrow, ncol = patch.shape
        cx = x0 + 0.5 * (cc0 + cc1) * resolution
        cy = y0 + 0.5 * (rr0 + rr1) * resolution
        rx = 0.5 * max(ncol - 1, 1) * resolution
        ry = 0.5 * max(nrow - 1, 1) * resolution
        hf_heads.append(np.concatenate([[cx, cy, z_min], np.eye(3).flatten(), [rx, ry, z_span, 1.0]]))
        hf_ints.append([nrow, ncol, 0, 0])  # adr filled by caller
        hf_datas.append(norm_h.flatten())

    if centers is not None and len(centers) > 0:
        for ox, oy in centers[:, :2]:
            ix0 = max(0, int(math.floor((ox - half_x - x0) / resolution)))
            ix1 = min(nx - 1, int(math.ceil((ox + half_x - x0) / resolution)))
            iy0 = max(0, int(math.floor((oy - half_y - y0) / resolution)))
            iy1 = min(ny - 1, int(math.ceil((oy + half_y - y0) / resolution)))
            if ix1 >= ix0 and iy1 >= iy0:
                _emit_patch(iy0, iy1, ix0, ix1)
    else:
        step = max(8, int(round(tile_chunk_m / resolution)))
        for r0 in range(0, ny, step):
            r1 = min(ny - 1, r0 + step)
            for c0 in range(0, nx, step):
                c1 = min(nx - 1, c0 + step)
                _emit_patch(r0, r1, c0, c1)

    return hf_heads, hf_ints, hf_datas


def _model_filter_arena(mj_model: mujoco.MjModel, keep_arena: bool) -> mujoco.MjModel:
    m = copy.deepcopy(mj_model)
    terrain = m.body("terrain").id
    names = np.array([mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)])
    arena = np.char.startswith(names, ARENA_GEOM_PREFIX)
    drop = (m.geom_bodyid == terrain) & (~arena if keep_arena else arena)
    m.geom_bodyid[drop] = 0
    return m


def build_acp_terrain_tiles(env, resolution: float, cache_dir: str):
    """Build NablaEngine heightfield tiles covering both ACP dataset tiles and (in Stage 3) the procedural arena."""
    from nablaengine.terrain import Terrain

    mj = env.sim.mj_model
    mgr = env.scene["motion_reference"]
    meta_yaml = next(iter(mgr.motion_buffers.values())).cfg.metadata_yaml

    names = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(mj.ngeom)]
    has_arena = any(n.startswith(ARENA_GEOM_PREFIX) for n in names)

    ter_ent = getattr(env.scene, "terrain", None)
    origins = (
        ter_ent.terrain_origins.cpu().numpy().reshape(-1, 3)
        if ter_ent is not None and getattr(ter_ent, "terrain_origins", None) is not None
        else None
    )

    all_heads, all_ints, all_datas = [], [], []

    # 1. Dataset reference-anchored terrain tiles
    ref_model = _model_filter_arena(mj, keep_arena=False) if has_arena else mj
    ref_h, ref_x0, ref_y0 = load_or_build_heightmap(ref_model, meta_yaml, resolution, cache_dir)
    h1, i1, d1 = _pack_heightmap_tiles(ref_h, ref_x0, ref_y0, resolution, centers=origins)
    all_heads.extend(h1)
    all_ints.extend(i1)
    all_datas.extend(d1)

    # 2. Stage 3 procedural goal-reaching arena tiles (if present)
    n_arena = 0
    if has_arena:
        arena_model = _model_filter_arena(mj, keep_arena=True)
        arena_h, arena_x0, arena_y0 = load_or_build_heightmap(arena_model, f"{meta_yaml}#arena", resolution, cache_dir)
        h2, i2, d2 = _pack_heightmap_tiles(arena_h, arena_x0, arena_y0, resolution, centers=None, tile_chunk_m=12.0)
        n_arena = len(h2)
        all_heads.extend(h2)
        all_ints.extend(i2)
        all_datas.extend(d2)

    if not all_heads:
        box = np.array([[0, 0, -0.5, 1, 0, 0, 0, 1, 0, 0, 0, 1, 50, 50, 0.5]], dtype=np.float64)
        return Terrain(boxes=box), 0, 0, 0

    adr = 0
    for meta, data in zip(all_ints, all_datas):
        meta[2] = adr
        adr += len(data)

    ter = Terrain(
        hf_head=np.asarray(all_heads, np.float64),
        hf_int=np.asarray(all_ints, np.int64),
        hf_data=np.concatenate(all_datas),
    )
    return ter, len(h1), n_arena, adr


def _resolve_acp_artifact(artifact: str) -> tuple[str, dict | None]:
    """Locate prebuilt ACP NablaEngine artifact `.json` and optional `*_meta.json` (pair -> body map)."""
    tag = "29dof" if ARTICULATED_WRISTS else "23dof"
    if artifact:
        p = Path(os.path.expanduser(artifact))
        if not p.exists():
            raise FileNotFoundError(f"ACP NablaEngine artifact not found: {p}")
        if p.name.endswith("_meta.json"):
            meta = json.loads(p.read_text())
            return meta["artifact"], meta
        return str(p), None

    candidates = [
        Path(os.environ.get("ACP_NABLA_META", "")),
        Path(os.environ.get("ACP_NABLA_ARTIFACT", "")),
        Path.home() / f".cache/instinct_mj/acp_nabla/acp_g1_{tag}_nabla_meta.json",
        Path(f"/home/campus/xyk/Project-Instinct/acp_g1_{tag}_nabla_meta.json"),
    ]
    for cand in candidates:
        if not str(cand) or not cand.is_file():
            continue
        if cand.name.endswith("_meta.json"):
            meta = json.loads(cand.read_text())
            if Path(meta["artifact"]).is_file():
                return meta["artifact"], meta
        elif cand.suffix == ".json":
            return str(cand), None
        else:
            txt = cand.read_text().strip()
            if txt and Path(txt).is_file():
                return txt, None

    raise FileNotFoundError(
        f"No prebuilt ACP ({tag}) NablaEngine artifact found. Build it once with:\n"
        f"  python -m instinct_mj.rl.acp.build_nabla_model --export-spec --build\n"
        f"or pass --agent.nabla-artifact <path_to_meta_or_artifact.json>."
    )


class ACPNablaPhysics:
    """Exact GPU-differentiable MuJoCo transition engine for ACP Stage 1 / Stage 2 / Stage 3."""

    def __init__(
        self,
        env,
        mdp: ACPMDP,
        kin,
        artifact: str = "",
        terrain_resolution: float = 0.04,
        heightmap_cache_dir: str = "~/.cache/instinct_mj/acp_heightmaps",
        iterations: int = 10,
        substeps: int = 4,
        normal: int = 3,
        contact_threshold: float = 1.0,
        contact_temp: float = 2.0,
        device: str = "cuda:0",
    ):
        from nablaengine import torch_ffi

        self.torch_ffi = torch_ffi
        self.mdp = mdp
        self.kin = kin
        self.device = device
        self.iterations = int(iterations)
        self.substeps = int(substeps)
        self.normal = int(normal)
        self.contact_threshold = float(contact_threshold)
        self.contact_temp = float(contact_temp)

        art_path, meta = _resolve_acp_artifact(artifact)
        self.info = torch_ffi.init(device=device, artifact=art_path)

        # Verify joint ordering matches live ACP robot
        robot_joints = list(env.scene["robot"].joint_names)
        if meta is not None and "joint_names" in meta:
            meta_joints = [n.split("/")[-1] for n in meta["joint_names"]]
            env_joints = [n.split("/")[-1] for n in robot_joints]
            if meta_joints != env_joints:
                raise ValueError(f"ACP NablaEngine joint order mismatch:\n  nabla: {meta_joints}\n  env:   {env_joints}")
        assert int(self.info["nu"]) == len(robot_joints), (
            f"ACP NablaEngine nu={self.info['nu']} != env joints {len(robot_joints)}"
        )

        # Upload both dataset terrain tiles AND (in Stage 3) procedural arena tiles
        ter, n_ref, n_arena, n_floats = build_acp_terrain_tiles(env, terrain_resolution, heightmap_cache_dir)
        torch_ffi.set_terrain(ter, device=device)
        print(
            f"[INFO] ACP NablaEngine ready: engine={self.info['engine']} nq={self.info['nq']} nv={self.info['nv']} "
            f"nu={self.info['nu']} maxcon={self.info['maxcon']}/{self.info['nefc']} | "
            f"terrain: {n_ref} ref tiles + {n_arena} arena tiles ({n_floats * 4 / 1e6:.2f} MB @ {terrain_resolution * 100:.1f} cm)",
            flush=True,
        )

        # Map each NablaEngine floor pair index -> ACP CONTACT_LINKS index (0..8, or -1 if non-contact body)
        link_to_slot = {name: i for i, name in enumerate(CONTACT_LINKS)}
        if meta is not None and "pair_source_bodies" in meta:
            source_bodies = meta["pair_source_bodies"]
        else:
            # Fallback: inspect live env collision geoms in body order
            mj = env.sim.mj_model
            source_bodies = [mj.body(mj.geom_bodyid[g]).name.split("/")[-1] for g in mdp.collision_geom_ids.cpu().tolist()]
        pair_slots = [link_to_slot.get(b.split("/")[-1], -1) for b in source_bodies]
        self._pair_to_slot = torch.tensor(pair_slots, dtype=torch.long, device=device)

    @staticmethod
    def state_to_mj(S) -> tuple[torch.Tensor, torch.Tensor]:
        p, R, v, w_world, q, qd = S
        quat = mat_to_quat(R)
        w_body = mv(R.transpose(-1, -2), w_world)
        qpos = torch.cat((p, quat, q), dim=-1).contiguous()
        qvel = torch.cat((v, w_body, qd), dim=-1).contiguous()
        return qpos, qvel

    @staticmethod
    def mj_to_state(qpos: torch.Tensor, qvel: torch.Tensor):
        p = qpos[:, 0:3]
        R = quat_to_mat(qpos[:, 3:7])
        v = qvel[:, 0:3]
        w_world = mv(R, qvel[:, 3:6])
        q = qpos[:, 7:]
        qd = qvel[:, 6:]
        return p, R, v, w_world, q, qd

    @torch.no_grad()
    def _contact_logits_from_forces(self, B: int) -> torch.Tensor:
        """Exact per-CONTACT_LINK normal force -> sharp contact logits (B, 9), branchless / zero host syncs."""
        out = torch.zeros((B, NUM_CONTACT + 1), dtype=torch.float32, device=self.device)
        ct = self.torch_ffi.last_contacts(self.device)
        if ct is not None and "force_normal" in ct:
            pair = ct["pair"]
            fn = ct["force_normal"]
            n_pairs = len(self._pair_to_slot)
            valid = (pair >= 0) & (pair < n_pairs) & (fn > 0.0)
            safe_pair = pair.clamp(0, n_pairs - 1).long()
            slot = self._pair_to_slot[safe_pair]
            hit = valid & (slot >= 0)
            dst_slot = torch.where(hit, slot, NUM_CONTACT)
            out.scatter_add_(1, dst_slot, torch.where(hit, fn, torch.zeros_like(fn)))
        fn_link = out[:, :NUM_CONTACT]
        return ((fn_link - self.contact_threshold) / max(self.contact_temp, 1e-3)).clamp(-10.0, 10.0)

    def step_mj(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        xi: torch.Tensor,
        warm: torch.Tensor | None = None,
    ):
        """Fast differentiable 1-control-step ACP transition keeping (qpos, qvel) directly without mat<->quat roundtrips."""
        B = qpos.shape[0]
        if warm is None:
            warm = torch.zeros_like(qvel)

        alpha = (xi[..., XI_LAG] / float(self.substeps)).clamp(0.0, 1.0)
        a_eff = (1.0 - alpha) * a + alpha * a_prev
        ctrl = (self.mdp.default_q + xi[..., XI_BIAS] + self.mdp.act_scale * a_eff).contiguous()
        fric = xi[..., XI_FRIC].squeeze(-1).contiguous()
        com = xi[..., XI_COM].contiguous()

        qpos1, qvel1, warm1 = self.torch_ffi.step(
            qpos,
            qvel,
            warm,
            ctrl,
            fric,
            com,
            iterations=self.iterations,
            substeps=self.substeps,
            normal=self.normal,
        )
        S1 = self.mj_to_state(qpos1, qvel1)
        fk1 = self.kin.forward_all(*S1)
        logits = self._contact_logits_from_forces(B)
        hard = self.mdp.joint_violation(S1[4])[1]
        return qpos1, qvel1, S1, fk1, logits, hard, warm1

    def step(
        self,
        S,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        xi: torch.Tensor,
        warm: torch.Tensor | None = None,
    ):
        """Differentiable 1-control-step ACP transition via NablaEngine."""
        qpos, qvel = self.state_to_mj(S)
        _, _, S1, fk1, logits, hard, warm1 = self.step_mj(qpos, qvel, a, a_prev, xi, warm=warm)
        return S1, fk1, logits, hard, warm1
