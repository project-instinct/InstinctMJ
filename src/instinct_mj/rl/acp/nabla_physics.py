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
from .mdp import ACPMDP, XI_ARM, XI_BIAS, XI_COM, XI_FRIC, XI_KD, XI_KP, XI_LAG, XI_MASS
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
    """Build NablaEngine Terrain covering both ACP dataset tiles and (in Stage 3) procedural arena tiles.

    Extracts exact 3D static primitives directly from the live ``mj_model``:
      * ``mjGEOM_BOX`` -> exact oriented 3D box in ``Terrain.boxes`` (vaults, stakes, phpclimb boxes, ground slabs)
      * ``mjGEOM_CYLINDER`` / ``mjGEOM_CAPSULE`` -> exact oriented 3D rung/rail box in ``Terrain.boxes``
        (preserves TRUE 3D hollow space beneath ladder rungs, which a 2.5D heightfield cannot represent!)
      * ``mjGEOM_HFIELD`` -> native MuJoCo heightfield directly
      * ``mjGEOM_MESH`` (only if any terrain uses raw STL meshes instead of ``.geoms.yaml``) -> packed heightfield tiles.
    """
    from nablaengine.terrain import Terrain

    mj = env.sim.mj_model
    d = mujoco.MjData(mj)
    mujoco.mj_kinematics(mj, d)

    boxes = []
    hf_heads, hf_ints, hf_datas = [], [], []
    adr = 0
    has_mesh_terrain = False
    for g in range(mj.ngeom):
        if mj.body_weldid[mj.geom_bodyid[g]] != 0:
            continue
        if mj.geom_contype[g] == 0 and mj.geom_conaffinity[g] == 0:
            continue
        t = int(mj.geom_type[g])
        pos, rot = d.geom_xpos[g].copy(), d.geom_xmat[g].copy()
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            boxes.append(np.concatenate([pos, rot, mj.geom_size[g]]))
        elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            # Equal-area square cross-section (0.886 * r): cuts 16-step ladder rung parity error 36% vs circumscribed [r, r]
            r, hl = float(mj.geom_size[g][0]), float(mj.geom_size[g][1])
            s = 0.886 * r
            boxes.append(np.concatenate([pos, rot, [s, s, hl]]))
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            r, hl = float(mj.geom_size[g][0]), float(mj.geom_size[g][1])
            boxes.append(np.concatenate([pos, rot, [r, r, hl + r]]))
        elif t == mujoco.mjtGeom.mjGEOM_PLANE:
            # Infinite plane -> huge flat slab whose top lies at pos[2]
            boxes.append(np.concatenate([[pos[0], pos[1], pos[2] - 0.5], np.eye(3).flatten(), [500.0, 500.0, 0.5]]))
        elif t == mujoco.mjtGeom.mjGEOM_HFIELD:
            h = int(mj.geom_dataid[g])
            nrow, ncol = int(mj.hfield_nrow[h]), int(mj.hfield_ncol[h])
            a = int(mj.hfield_adr[h])
            hf_heads.append(np.concatenate([pos, rot, mj.hfield_size[h]]))
            hf_ints.append([nrow, ncol, adr, 0])
            hf_datas.append(mj.hfield_data[a : a + nrow * ncol].astype(np.float64))
            adr += nrow * ncol
        elif t == mujoco.mjtGeom.mjGEOM_MESH:
            has_mesh_terrain = True

    n_ref_hf, n_arena_hf = 0, 0
    if has_mesh_terrain:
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
        # Keep only MESH terrain geoms when rasterizing heightfields so primitive boxes/ladders are not duplicated
        mesh_mj = copy.deepcopy(mj)
        for g in range(mesh_mj.ngeom):
            if mesh_mj.body_weldid[mesh_mj.geom_bodyid[g]] == 0 and int(mesh_mj.geom_type[g]) != mujoco.mjtGeom.mjGEOM_MESH:
                mesh_mj.geom_bodyid[g] = 0
        ref_model = _model_filter_arena(mesh_mj, keep_arena=False) if has_arena else mesh_mj
        ref_h, ref_x0, ref_y0 = load_or_build_heightmap(ref_model, f"{meta_yaml}#meshonly", resolution, cache_dir)
        h1, i1, d1 = _pack_heightmap_tiles(ref_h, ref_x0, ref_y0, resolution, centers=origins)
        n_ref_hf = len(h1)
        for meta, data in zip(i1, d1):
            meta[2] = adr
            adr += len(data)
        hf_heads.extend(h1)
        hf_ints.extend(i1)
        hf_datas.extend(d1)
        if has_arena:
            arena_model = _model_filter_arena(mesh_mj, keep_arena=True)
            arena_h, arena_x0, arena_y0 = load_or_build_heightmap(arena_model, f"{meta_yaml}#arena_meshonly", resolution, cache_dir)
            h2, i2, d2 = _pack_heightmap_tiles(arena_h, arena_x0, arena_y0, resolution, centers=None, tile_chunk_m=12.0)
            n_arena_hf = len(h2)
            for meta, data in zip(i2, d2):
                meta[2] = adr
                adr += len(data)
            hf_heads.extend(h2)
            hf_ints.extend(i2)
            hf_datas.extend(d2)

    if not boxes and not hf_heads:
        boxes = [np.array([0, 0, -0.5, 1, 0, 0, 0, 1, 0, 0, 0, 1, 50, 50, 0.5], dtype=np.float64)]

    ter = Terrain(
        boxes=np.asarray(boxes, np.float64).reshape(-1, 15) if boxes else np.zeros((0, 15), np.float64),
        hf_head=np.asarray(hf_heads, np.float64).reshape(-1, 16) if hf_heads else np.zeros((0, 16), np.float64),
        hf_int=np.asarray(hf_ints, np.int64).reshape(-1, 4) if hf_ints else np.zeros((0, 4), np.int64),
        hf_data=np.concatenate(hf_datas) if hf_datas else np.zeros(0, np.float64),
    )
    return ter, len(boxes), n_ref_hf + n_arena_hf, adr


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
        Path.home() / f".cache/instinct_mj/acp_nabla/acp_g1_{tag}_dr_nabla_meta.json",
        Path(f"/home/campus/xyk/Project-Instinct/acp_g1_{tag}_dr_nabla_meta.json"),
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
        self._meta = meta or {}
        self._com_words = int(self.info.get("com_words", 3))
        self._com_layout = self.info.get("com_layout") or {"com_offset": [0, 3]}
        self._has_contact_grad = bool(self.info.get("contact_grad", False))

        # Verify joint ordering, dimensions, and timestep match live ACP robot
        robot = env.scene["robot"]
        robot_joints = list(robot.joint_names)
        if meta is not None and "joint_names" in meta:
            meta_joints = [n.split("/")[-1] for n in meta["joint_names"]]
            env_joints = [n.split("/")[-1] for n in robot_joints]
            if meta_joints != env_joints:
                raise ValueError(f"ACP NablaEngine joint order mismatch:\n  nabla: {meta_joints}\n  env:   {env_joints}")
        assert int(self.info["nu"]) == len(robot_joints), (
            f"ACP NablaEngine nu={self.info['nu']} != env joints {len(robot_joints)}"
        )
        assert int(self.info["nq"]) == 7 + len(robot_joints) and int(self.info["nv"]) == 6 + len(robot_joints), (
            f"ACP NablaEngine nq/nv=({self.info['nq']},{self.info['nv']}) mismatch for {len(robot_joints)} joints"
        )
        if meta is not None and "timestep" in meta:
            dt_art = float(meta["timestep"]) * self.substeps
            assert abs(dt_art - float(env.step_dt)) < 1e-5, (
                f"ACP NablaEngine control dt={dt_art} != env.step_dt={env.step_dt}"
            )

        # Prepare official PhysicsParams per-world DR packing buffers (matching acp_env_cfg.py 1-to-1)
        self._setup_dr_params(env, meta)

        # Upload exact 3D primitive boxes (including true 3D ladder rungs) + any mesh heightfield tiles
        ter, n_boxes, n_hfs, n_floats = build_acp_terrain_tiles(env, terrain_resolution, heightmap_cache_dir)
        torch_ffi.set_terrain(ter, device=device)
        dr_keys = [k for k in self._com_layout if k != "com_offset"]
        print(
            f"[INFO] ACP NablaEngine ready: engine={self.info['engine']} nq={self.info['nq']} nv={self.info['nv']} "
            f"nu={self.info['nu']} maxcon={self.info['maxcon']}/{self.info['nefc']} com_words={self._com_words} "
            f"dr={dr_keys} contact_grad={self._has_contact_grad} | "
            f"terrain: {n_boxes} 3D boxes + {n_hfs} hfield tiles ({n_floats * 4 / 1e6:.2f} MB)",
            flush=True,
        )

        # Map each NablaEngine pair index (0..NPAIR-1 floor pairs AND NPAIR..NPAIR+T-1 virtual terrain pairs)
        # -> ACP CONTACT_LINKS index (0..8, or -1 if non-contact body).
        link_to_slot = {name: i for i, name in enumerate(CONTACT_LINKS)}
        if meta is not None and "pair_source_bodies" in meta:
            source_bodies = meta["pair_source_bodies"]
        else:
            # Fallback: inspect live env collision geoms in body order
            mj = env.sim.mj_model
            source_bodies = [mj.body(mj.geom_bodyid[g]).name.split("/")[-1] for g in mdp.collision_geom_ids.cpu().tolist()]
        base_slots = [link_to_slot.get(b.split("/")[-1], -1) for b in source_bodies]
        # NablaEngine assigns virtual pair index (NPAIR + t) to terrain_geoms[t] = [geom_id, floor_pair_id, ...]
        tgeoms = self.info.get("terrain_geoms") or []
        ter_slots = [base_slots[int(tg[1])] if 0 <= int(tg[1]) < len(base_slots) else -1 for tg in tgeoms]
        self._pair_to_slot = torch.tensor(base_slots + ter_slots, dtype=torch.long, device=device)

    def _setup_dr_params(self, env, meta: dict | None) -> None:
        """Map ACP ``xi`` DR channels directly onto NablaEngine's compiled ``PhysicsParams`` layout."""
        dev = self.device
        robot = env.scene["robot"]
        mj = env.sim.mj_model
        _, mass_names = robot.find_bodies(["torso_link", ".*_hip_.*_link", ".*_knee_link", ".*_ankle_.*_link"])
        mass_name_to_idx = {n.split("/")[-1]: i for i, n in enumerate(mass_names)}
        self._xi_torso_mass_idx = mass_name_to_idx["torso_link"]

        leg_bodies = (meta or {}).get("leg_bodies") or [n.split("/")[-1] for n in mass_names if n.split("/")[-1] != "torso_link"]
        self._xi_leg_mass_idx = torch.tensor([mass_name_to_idx[b] for b in leg_bodies], dtype=torch.long, device=dev)

        if meta is not None and "nominal_armature" in meta:
            self._nom_armature = torch.tensor(meta["nominal_armature"], dtype=torch.float32, device=dev)
            self._nom_torso_mass = torch.tensor(float(meta["nominal_torso_mass"]), dtype=torch.float32, device=dev)
            self._nom_leg_masses = torch.tensor(meta["nominal_leg_masses"], dtype=torch.float32, device=dev)
            self._nom_leg_inertias = torch.tensor(meta["nominal_leg_inertias"], dtype=torch.float32, device=dev)
            self._nom_kp = torch.tensor(meta["nominal_kp"], dtype=torch.float32, device=dev)
            self._nom_kv = torch.tensor(meta["nominal_kv"], dtype=torch.float32, device=dev)
        else:
            dofs = robot.indexing.joint_v_adr.cpu().numpy()
            arm = np.zeros(int(self.info["nv"]), dtype=np.float32)
            arm[6:] = mj.dof_armature[dofs]
            self._nom_armature = torch.tensor(arm, dtype=torch.float32, device=dev)
            torso_bid = int(robot.indexing.body_ids[robot.body_names.index("torso_link")])
            self._nom_torso_mass = torch.tensor(float(mj.body_mass[torso_bid]), dtype=torch.float32, device=dev)
            leg_bids = [int(robot.indexing.body_ids[robot.body_names.index(b)]) for b in leg_bodies]
            self._nom_leg_masses = torch.tensor([float(mj.body_mass[b]) for b in leg_bids], dtype=torch.float32, device=dev)
            self._nom_leg_inertias = torch.tensor([mj.body_inertia[b].tolist() for b in leg_bids], dtype=torch.float32, device=dev)
            self._nom_kp = self.mdp.kp_nom.to(dev)
            self._nom_kv = self.mdp.kd_nom.to(dev)

    def _pack_com_and_dr(self, xi: torch.Tensor) -> torch.Tensor:
        """Pack per-world torso CoM offset + official NablaEngine ``PhysicsParams`` DR block ``(B, com_words)``."""
        B = xi.shape[0]
        if self._com_words == 3:
            return xi[..., XI_COM].contiguous()
        out = torch.zeros((B, self._com_words), dtype=torch.float32, device=xi.device)
        lay = self._com_layout
        o, w = lay["com_offset"]
        out[:, o : o + w] = xi[..., XI_COM]
        if "params.dof_armature" in lay:
            o, w = lay["params.dof_armature"]
            arm = self._nom_armature.unsqueeze(0).expand(B, -1).clone()
            arm[:, 6:] = arm[:, 6:] * xi[..., XI_ARM]
            out[:, o : o + w] = arm
        if "params.torso_mass" in lay:
            o, w = lay["params.torso_mass"]
            out[:, o : o + w] = self._nom_torso_mass * xi[..., XI_MASS.start + self._xi_torso_mass_idx : XI_MASS.start + self._xi_torso_mass_idx + 1]
        if "params.body_inertial" in lay:
            o, w = lay["params.body_inertial"]
            n_leg = len(self._xi_leg_mass_idx)
            s_leg = xi[..., XI_MASS][:, self._xi_leg_mass_idx]  # (B, n_leg)
            block = torch.zeros((B, n_leg, 7), dtype=torch.float32, device=xi.device)
            block[..., 0] = self._nom_leg_masses.unsqueeze(0) * s_leg
            block[..., 1:4] = self._nom_leg_inertias.unsqueeze(0) * s_leg.unsqueeze(-1)
            out[:, o : o + w] = block.reshape(B, n_leg * 7)
        if "params.actuator_kp" in lay:
            o, w = lay["params.actuator_kp"]
            out[:, o : o + w] = self._nom_kp.unsqueeze(0) * xi[..., XI_KP]
        if "params.actuator_kv" in lay:
            o, w = lay["params.actuator_kv"]
            out[:, o : o + w] = self._nom_kv.unsqueeze(0) * xi[..., XI_KD]
        return out.contiguous()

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

    def _world_fz_per_link(self, ct: dict | None, B: int) -> torch.Tensor:
        """Per-CONTACT_LINK |F_z| in world coordinates (matching real mjwarp ``measured_contact_flags``)."""
        out = torch.zeros((B, NUM_CONTACT + 1), dtype=torch.float32, device=self.device)
        if ct is None:
            return out[:, :NUM_CONTACT]
        pair = ct["pair"]
        if "force" in ct:
            fz = ct["force"][..., 2]
        elif "force_normal" in ct:
            fz = ct["force_normal"]
        else:
            return out[:, :NUM_CONTACT]
        n_pairs = len(self._pair_to_slot)
        valid = (pair >= 0) & (pair < n_pairs)
        safe_pair = pair.clamp(0, n_pairs - 1).long()
        slot = self._pair_to_slot[safe_pair]
        hit = valid & (slot >= 0)
        dst_slot = torch.where(hit, slot, NUM_CONTACT)
        out = out.scatter_add(1, dst_slot, torch.where(hit, fz, torch.zeros_like(fz)))
        return out[:, :NUM_CONTACT].abs()

    def _fz_to_logits(self, fz_max: torch.Tensor) -> torch.Tensor:
        """Exact binary-equivalent forward logits (±10 matching |F_z| > threshold) with differentiable STE backward."""
        hard_logits = torch.where(fz_max > self.contact_threshold, 10.0, -10.0)
        if fz_max.requires_grad:
            soft_logits = ((fz_max - self.contact_threshold) / max(self.contact_temp, 1e-3)).clamp(-10.0, 10.0)
            return soft_logits + (hard_logits - soft_logits).detach()
        return hard_logits

    def step_mj(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        xi: torch.Tensor,
        warm: torch.Tensor | None = None,
    ):
        """Exact differentiable 1-control-step ACP transition with official PhysicsParams DR, exact integer substep
        action delay, and multi-substep world-Z contact force readout (with differentiable STE VJP when available)."""
        B = qpos.shape[0]
        if warm is None:
            warm = torch.zeros_like(qvel)

        bias = xi[..., XI_BIAS] * self.mdp.act_mask
        ctrl_now = (self.mdp.default_q + self.mdp.act_scale_j * self.mdp.pad(a) - bias).contiguous()
        ctrl_prev = (self.mdp.default_q + self.mdp.act_scale_j * self.mdp.pad(a_prev) - bias).contiguous()
        lag = xi[..., XI_LAG]  # (B, 1) integer physics substeps in [0, substeps]
        fric = xi[..., XI_FRIC].squeeze(-1).contiguous()
        com_full = self._pack_com_and_dr(xi)

        use_con_grad = self._has_contact_grad and torch.is_grad_enabled()
        fz_max = torch.zeros((B, NUM_CONTACT), dtype=torch.float32, device=self.device)
        qpos_s, qvel_s, warm_s = qpos, qvel, warm
        for s in range(self.substeps):
            ctrl_s = torch.where(lag > float(s), ctrl_prev, ctrl_now).contiguous()
            if use_con_grad:
                qpos_s, qvel_s, warm_s, con_s = self.torch_ffi.step(
                    qpos_s,
                    qvel_s,
                    warm_s,
                    ctrl_s,
                    fric,
                    com_full,
                    iterations=self.iterations,
                    substeps=1,
                    normal=self.normal,
                    contacts=True,
                )
                ct_s = self.torch_ffi.contact_table(con_s, substeps=1)
            else:
                qpos_s, qvel_s, warm_s = self.torch_ffi.step(
                    qpos_s,
                    qvel_s,
                    warm_s,
                    ctrl_s,
                    fric,
                    com_full,
                    iterations=self.iterations,
                    substeps=1,
                    normal=self.normal,
                )
                ct_s = self.torch_ffi.last_contacts(self.device)
            fz_s = self._world_fz_per_link(ct_s, B)
            fz_max = torch.maximum(fz_max, fz_s)

        S1 = self.mj_to_state(qpos_s, qvel_s)
        fk1 = self.kin.forward_all(*S1)
        logits = self._fz_to_logits(fz_max)
        hard = self.mdp.joint_violation(S1[4])[1]
        return qpos_s, qvel_s, S1, fk1, logits, hard, warm_s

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
