"""NablaEngine differentiable physics bridge for ACP Stage 1 / Stage 2 / Stage 3.

Supports:
  * Both 23-DOF (welded wrists) and 29-DOF (``ACP_ARTICULATED_WRISTS=1``) ACP Unitree G1 models.
  * Stage 1 / Stage 2 dataset terrain tiles AND Stage 3 procedural goal-reaching arena tiles
    (native 3D primitives, convex mesh hulls, and native MuJoCo heightfields for ``nablaengine.torch_ffi``).
  * Exact ACP actuator control law: per-env encoder bias (``XI_BIAS``), differentiable action-delay
    substep blending (``XI_LAG``), per-env friction (``XI_FRIC``), and torso CoM offset (``XI_COM``).
  * Zero-host-sync exact normal contact force readout across all 9 ACP ``CONTACT_LINKS`` directly
    from the per-substep force tables, converted to binary-equivalent logits.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

from instinct_mj.rl.supermimic.rotations import mat_to_quat, mv, quat_to_mat

from .layout import ARTICULATED_WRISTS
from .mdp import ACPMDP, XI_ARM, XI_BIAS, XI_COM, XI_FRIC, XI_KD, XI_KP, XI_LAG, XI_MASS
from .motion import NUM_CONTACT
from .planner import CONTACT_LINKS
from .sdf_contact import SdfContact


def build_acp_terrain_tiles(env):
    """Build NablaEngine Terrain covering both ACP dataset tiles and (in Stage 3) procedural arena tiles.

    Extracts exact 3D static geometry directly from the live ``mj_model``:
      * ``mjGEOM_BOX`` -> native ``Terrain.boxes``
      * ``mjGEOM_CAPSULE`` / ``mjGEOM_CYLINDER`` -> native ``Terrain.capsules`` / ``Terrain.cylinders``
      * ``mjGEOM_SPHERE`` / ``mjGEOM_ELLIPSOID`` -> native ``Terrain.spheres`` / ``Terrain.ellipsoids``
      * ``mjGEOM_MESH`` -> native convex hulls in ``Terrain.meshes`` (one MuJoCo collision hull per geom)
      * ``mjGEOM_HFIELD`` -> native MuJoCo heightfield directly
    """
    from nablaengine.terrain import Terrain

    mj = env.sim.mj_model
    d = mujoco.MjData(mj)
    mujoco.mj_kinematics(mj, d)

    boxes, capsules, cylinders = [], [], []
    hf_heads, hf_ints, hf_datas = [], [], []
    adr = 0
    spheres, ellipsoids, meshes = [], [], []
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
            cylinders.append(np.concatenate([pos, rot, mj.geom_size[g]]))
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            capsules.append(np.concatenate([pos, rot, mj.geom_size[g]]))
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            spheres.append(np.r_[pos, rot, mj.geom_size[g, 0], 0., 0.])
        elif t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            ellipsoids.append(np.r_[pos, rot, mj.geom_size[g]])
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
            meshes.append(g)

    hulls = Terrain.mesh_fields(mj, d, meshes) if meshes else {}
    if not any((boxes, hf_heads, capsules, cylinders, spheres, ellipsoids, hulls)):
        boxes = [np.array([0, 0, -0.5, 1, 0, 0, 0, 1, 0, 0, 0, 1, 50, 50, 0.5], dtype=np.float64)]

    ter = Terrain(
        **hulls,
        spheres=np.asarray(spheres, np.float64).reshape(-1, 15),
        ellipsoids=np.asarray(ellipsoids, np.float64).reshape(-1, 15),
        capsules=np.asarray(capsules, np.float64).reshape(-1, 15),
        cylinders=np.asarray(cylinders, np.float64).reshape(-1, 15),
        boxes=np.asarray(boxes, np.float64).reshape(-1, 15) if boxes else np.zeros((0, 15), np.float64),
        hf_head=np.asarray(hf_heads, np.float64).reshape(-1, 16) if hf_heads else np.zeros((0, 16), np.float64),
        hf_int=np.asarray(hf_ints, np.int64).reshape(-1, 4) if hf_ints else np.zeros((0, 4), np.int64),
        hf_data=np.concatenate(hf_datas) if hf_datas else np.zeros(0, np.float64),
    )
    return ter, len(boxes), len(hf_heads), adr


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


def _current_terrain_artifact(path, meta):
    """Rebuild a pre-ABI-change ACP artifact from its companion XML and build options."""
    from nablaengine import engines, torch_ffi
    from nablaengine.params import PhysicsParams
    from nablaengine.terrain import TERRAIN_ABI, TerrainConfig

    info = json.loads(Path(path).read_text())
    # NablaEngine v5 uploads the complete v4 prefix. Respect compatible
    # prebuilt artifacts, as torch_ffi.load does, without a startup rebuild.
    if info.get("terrain_abi") == 4 and TERRAIN_ABI == 5:
        return path
    if info.get("terrain_abi") == TERRAIN_ABI or not info.get("terrain"):
        return path
    if not meta or not meta.get("xml") or info.get("actuator"):
        # A standalone artifact lacks the source model. Let the loader report the ABI mismatch.
        return path
    model = mujoco.MjModel.from_xml_path(meta["xml"])
    engines.prefer_forest(model)
    fields = list(info.get("params") or ())
    extra = fields.pop() if fields and isinstance(fields[-1], dict) else {}
    return str(torch_ffi.build(
        info["arch"], model=model, foot_pairs=info["foot_pairs"], set_current=False,
        terrain=TerrainConfig(**info["terrain"]), com_body=info["com_body"],
        params=PhysicsParams(fields=tuple(fields), **extra) if fields else None,
        max_contacts=info["maxcon"], max_rows=info["nefc"], contact_forces="substeps",
        contact_surrogate=not info.get("contact_grad", False),
        contact_grad=info.get("contact_grad", False),
    ))


class ContactLabelSTE:
    """Force-based forward label with the pose derivative of a 3D clearance sigmoid.

    Use the pre-weld G1 collision model so the wrists have their own link frames.
    All steps of a rollout share a single batched clearance query.
    """

    def __init__(self, model: mujoco.MjModel, device: str, d0: float, tau: float):
        if not np.isfinite(d0) or not np.isfinite(tau) or tau <= 0:
            raise ValueError("Contact clearance requires a finite offset and a positive finite temperature")
        self.d0, self.tau = d0, tau
        # The float32 sigmoid is zero past this distance. Include the entire
        # transition in the grid even for links reaching across a cell boundary.
        self.sdf = SdfContact(model, device, links=CONTACT_LINKS, margin=max(0.05, d0 + 90 * tau))

    def probability(self, bp: torch.Tensor, bR: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid((self.d0 - self.sdf.distance(bp, bR)) / self.tau)

    def __call__(self, measured: torch.Tensor, bp: torch.Tensor, bR: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or not (bp.requires_grad or bR.requires_grad):
            return measured
        soft = self.probability(bp, bR)
        # Subtract first to preserve even the small sigmoid(-10) exactly.
        return measured.detach() + (soft - soft.detach())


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
        *,
        fk_all=None,
        nabla_grad_decay: float = 1.0,
        nabla_cone_mu: float = 0.0,
        nabla_impulse_clip: float | None = None,
        nabla_substep_lag: bool | None = None,
    ):
        from nablaengine import torch_ffi

        self.torch_ffi = torch_ffi
        self.mdp = mdp
        self.kin = kin
        self.fk_all = fk_all or (lambda state: kin.forward_all(*state))
        self.device = device
        self.iterations = int(iterations)
        self.substeps = int(substeps)
        self.normal = int(normal)
        self.contact_threshold = float(contact_threshold)
        self.contact_temp = float(contact_temp)

        art_path, meta = _resolve_acp_artifact(artifact)
        art_path = _current_terrain_artifact(art_path, meta)
        self.info = torch_ffi.init(device=device, artifact=art_path)
        self._meta = meta or {}
        self._com_words = int(self.info.get("com_words", 3))
        self._com_layout = self.info.get("com_layout") or {"com_offset": [0, 3]}
        self._has_contact_grad = bool(self.info.get("contact_grad", False))
        self.nabla_grad_decay = float(nabla_grad_decay)
        self.nabla_cone_mu = float(nabla_cone_mu)
        self.nabla_impulse_clip = nabla_impulse_clip
        if (self.nabla_cone_mu or nabla_impulse_clip is not None) and not self.info.get("contact_surrogate"):
            raise ValueError("Rebuild with contact_surrogate=True to use cone_mu or impulse_clip")
        # Static for the life of the graph. Never branch on the sampled GPU lags.
        delay = any(act.has_delay for act in env.scene["robot"].actuators)
        if delay and nabla_substep_lag is False:
            raise ValueError("Disable actuator delay in the environment before setting nabla_substep_lag=False")
        self.substep_lag = delay if nabla_substep_lag is None else nabla_substep_lag
        forces = self.info.get("contact_forces") or {}
        # Legacy last-only builds must still read every physics step.
        self.split_steps = forces.get("mode") != "substeps" or (
            self.substep_lag and not self.info.get("ctrl_schedule", False)
        )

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

        ter, n_boxes, n_hfs, n_floats = build_acp_terrain_tiles(env)
        # A finer grid pays off for ray scans in compact, hull-dense rooms.
        # Keep the default for large scenes and planes represented by huge slabs.
        cell = 1.0
        if len(ter.meshes):
            bounds = ter.element_aabbs()
            span = bounds[:, 2:].max(0) - bounds[:, :2].min(0)
            if np.prod(np.maximum(span, 1.0)) < len(ter.meshes):
                cell = 0.25
        torch_ffi.set_terrain(ter, device=device, cell=cell)
        self.terrain, self.cell = ter, cell
        dr_keys = [k for k in self._com_layout if k != "com_offset"]
        print(
            f"[INFO] ACP NablaEngine ready: engine={self.info['engine']} nq={self.info['nq']} nv={self.info['nv']} "
            f"nu={self.info['nu']} maxcon={self.info['maxcon']}/{self.info['nefc']} com_words={self._com_words} "
            f"dr={dr_keys} contact_grad={self._has_contact_grad} forces={forces.get('mode')} "
            f"z_cull={(self.info.get('terrain') or {}).get('z_cull', False)} "
            f"substep_lag={self.substep_lag} split_steps={self.split_steps} | "
            f"terrain: {n_boxes} boxes, {len(ter.capsules)} capsules, {len(ter.cylinders)} cylinders, "
            f"{len(ter.spheres)} spheres, {len(ter.ellipsoids)} ellipsoids, {len(ter.meshes)} convex hulls, cell={cell} m, "
            f"{n_hfs} native hfields ({n_floats * 4 / 1e6:.2f} MB)",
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
        self.pair_source_bodies = source_bodies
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

    def _world_fz_per_link(self, pair, fz):
        """Sum signed world-Z forces per link before taking the peak over substeps."""
        B = pair.shape[0]
        out = fz.new_zeros((B, pair.shape[1], NUM_CONTACT + 1))
        n_pairs = len(self._pair_to_slot)
        valid = (pair >= 0) & (pair < n_pairs)
        safe_pair = pair.clamp(0, n_pairs - 1).long()
        slot = self._pair_to_slot[safe_pair]
        hit = valid & (slot >= 0)
        dst_slot = torch.where(hit, slot, NUM_CONTACT)
        out.scatter_add_(2, dst_slot, torch.where(hit, fz, 0.0))
        return out[..., :NUM_CONTACT].abs().amax(dim=1)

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
        com_full: torch.Tensor | None = None,
    ):
        """Exact differentiable 1-control-step ACP transition with official PhysicsParams DR, exact integer substep
        action delay, and multi-substep world-Z contact force readout (with differentiable STE VJP when available)."""
        B = qpos.shape[0]
        if warm is None:
            warm = torch.zeros_like(qvel)

        bias = xi[..., XI_BIAS] * self.mdp.act_mask
        ctrl_now = (self.mdp.default_q + self.mdp.act_scale_j * self.mdp.pad(a) - bias).contiguous()
        fric = xi[..., XI_FRIC].squeeze(-1).contiguous()
        if com_full is None:
            com_full = self._pack_com_and_dr(xi)
        if self.substep_lag:
            ctrl_prev = self.mdp.default_q + self.mdp.act_scale_j * self.mdp.pad(a_prev) - bias
            lag = xi[..., XI_LAG]

        def advance(q, v, w, ctrl, steps, decay):
            result = self.torch_ffi.step(
                q, v, w, ctrl, fric, com_full, iterations=self.iterations, substeps=steps,
                normal=self.normal, clamp_kv=0, contacts=self._has_contact_grad, grad_decay=decay, cone_mu=self.nabla_cone_mu,
                impulse_clip=self.nabla_impulse_clip,
            )
            # Read the just-launched step's buffer on the same stream. Capture
            # the reduction itself so replay never consults Python's last step.
            table = (self.torch_ffi.contact_table(result[3], substeps=steps) if self._has_contact_grad
                     else self.torch_ffi.last_contacts(self.device))
            if table is None or "force" not in table:
                raise RuntimeError("ACP needs a NablaEngine artifact with contact_forces='substeps'")
            pair = table["pair"].reshape(B, -1, table["pair"].shape[-1])
            return *result[:3], pair, table["force"][..., 2].reshape_as(pair)

        if not self.split_steps:
            ctrl = ctrl_now
            if self.substep_lag:
                # Keep the original reverse-order additions into a and a_prev. A broadcast
                # where would use a different FP32 reduction across the substep dimension.
                ctrl = torch.stack([torch.where(lag > s, ctrl_prev, ctrl_now) for s in range(self.substeps)], dim=1)
            qpos_s, qvel_s, warm_s, pair, fz = advance(qpos, qvel, warm, ctrl, self.substeps, self.nabla_grad_decay)
            if self.substep_lag and self._has_contact_grad:
                # Preserve the split reduction shape and sequential tie weights for the STE.
                for s in range(self.substeps):
                    peak = self._world_fz_per_link(pair[:, s : s + 1], fz[:, s : s + 1])
                    fz_max = peak if s == 0 else torch.maximum(fz_max, peak)
            else:
                fz_max = self._world_fz_per_link(pair, fz)
        else:
            qpos_s, qvel_s, warm_s = qpos, qvel, warm
            pairs, forces = [], []
            for s in range(self.substeps):
                ctrl = torch.where(lag > s, ctrl_prev, ctrl_now) if self.substep_lag else ctrl_now
                # Decay the incoming state cotangent once per control interval.
                qpos_s, qvel_s, warm_s, pair, fz = advance(
                    qpos_s, qvel_s, warm_s, ctrl, 1, self.nabla_grad_decay if s == 0 else 1.0,
                )
                if self._has_contact_grad:
                    # Preserve the optional STE's tie gradients across equal peaks.
                    peak = self._world_fz_per_link(pair, fz)
                    fz_max = peak if s == 0 else torch.maximum(fz_max, peak)
                else:
                    # pair is already an int32 copy. Save the strided force channel
                    # before the next step and reduce all substeps in one scatter.
                    pairs.append(pair)
                    forces.append(fz.contiguous())
            if not self._has_contact_grad:
                fz_max = self._world_fz_per_link(torch.cat(pairs, 1), torch.cat(forces, 1))

        S1 = self.mj_to_state(qpos_s, qvel_s)
        fk1 = self.fk_all(S1)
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
