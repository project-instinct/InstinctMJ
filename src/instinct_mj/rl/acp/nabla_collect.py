"""NablaEngine dynamics and sensing for the ACP manager loop.

The manager remains the owner of resets, substep actuator delays, contact
history, observations and camera post-processing. Only raw physics and ray
outputs are replaced. This module isn't imported for MJWarp collection.
"""

from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np
import torch
import warp as wp
from nablaengine.sensors import robot_mesh
from nablaengine.sensors.torch_rays import SceneRays

from .mdp import XI_FRIC


class NablaCollector:
    def __init__(self, runner):
        env = runner.unwrapped
        self.sim = env.sim
        self.engine = runner.nabla
        self.dt = env.physics_dt
        m = self.sim.mj_model
        if (
            env.cfg.decimation != self.engine.substeps
            or m.nq != self.engine.info["nq"]
            or m.nv != self.engine.info["nv"]
        ):
            raise ValueError(
                "Native ACP collection requires matching physics substeps and the G1 state layout"
            )
        # All inertial, PD and friction DR is sampled at startup. Encoder bias
        # and lag are episode variables already applied by the actuators.
        xi = runner.xi_of(
            torch.arange(runner.N, device=env.device), runner.reader.dynamic_context()
        )
        self.com = self.engine._pack_com_and_dr(xi)
        self.friction = xi[..., XI_FRIC].squeeze(-1).contiguous()
        self.pos_ids = torch.full((m.nv - 6,), -1, device=env.device, dtype=torch.long)
        self.vel_ids = torch.full_like(self.pos_ids, -1)
        for actuator in env.scene["robot"].actuators:
            ids = actuator.global_ctrl_ids
            n = actuator.num_targets
            self.pos_ids[actuator.target_ids] = ids[:n]
            self.vel_ids[actuator.target_ids] = ids[n:]
        if (self.pos_ids < 0).any() or (self.vel_ids < 0).any():
            raise ValueError(
                "Expected a position and velocity PD actuator for every G1 joint"
            )
        self.limits = self.sim.model.jnt_actfrcrange[:, 1:, 1]
        self.all_sensor = env.scene["contact_forces"]
        self.links = env.scene["acp_contact_forces"]
        self.points = env.scene["acp_contact_points"]
        names = self.all_sensor.primary_names

        def indices(bodies):
            return torch.tensor(
                [names.index(b.split("/")[-1]) for b in bodies], device=env.device
            )

        self.link_ids = indices(self.links.primary_names)
        self.point_ids = indices(self.points.primary_names)
        pairs = self.engine.pair_source_bodies
        terrain_pairs = self.engine.info.get("terrain_geoms") or []
        if any(not 0 <= int(pair[1]) < len(pairs) for pair in terrain_pairs):
            raise ValueError(
                "Native collection requires a source body for each terrain collision pair"
            )
        self.pair_body = indices(
            [*pairs, *(pairs[int(pair[1])] for pair in terrain_pairs)]
        )
        offset, width = self.engine._com_layout.get("objects", (0, 0))
        # Borrow the live kinematic slots so collision, scans and camera see the same poses.
        self.objects = (
            self.com[:, offset : offset + width].view(runner.N, -1, 15)
            if width
            else None
        )
        self.rays = NativeRays(env, self.engine, self.objects)
        self.substeps = 0

    def _contacts(self, raw, *, points):
        table = self.engine.torch_ffi.contact_table(raw, substeps=1)
        batch = raw.shape[0]
        pair = table["pair"].reshape(batch, -1)
        body = self.pair_body[pair.clamp_min(0).long()]
        valid = pair >= 0
        force = torch.where(valid[..., None], table["force"].reshape(batch, -1, 3), 0.0)
        net = self.all_sensor._field_views["force"]
        net.zero_().scatter_add_(1, body[..., None].expand_as(force), force)
        self.links._field_views["force"].copy_(net.index_select(1, self.link_ids))
        if not points:
            return
        # maxforce reduction, stable first slot on ties. A valid contact
        # with zero force is distinct from a padded entry.
        score = force.square().sum(-1).masked_fill(~valid, -1.0)
        score = torch.where(
            body[:, None] == self.point_ids[:, None], score[:, None], -1.0
        )
        peak, index = score.max(-1)
        hit = peak[..., None] >= 0
        views = self.points._field_views
        views["found"].copy_(hit)
        for key in ("pos", "force"):
            value = (
                table[key]
                .reshape(batch, -1, 3)
                .gather(1, index[..., None].expand(-1, -1, 3))
            )
            views[key].copy_(torch.where(hit, value, 0.0))

    def _solve(self, *, integrate, points):
        d = self.sim.data
        ctrl = d.ctrl.index_select(1, self.pos_ids)
        q, v, warm, _, raw = self.engine.torch_ffi.forward(
            d.qpos[:],
            d.qvel[:],
            d.qacc_warmstart[:],
            ctrl,
            self.friction,
            self.com,
            iterations=self.engine.iterations,
            substeps=1,
            contacts=True,
        )
        self._contacts(raw, points=points)
        if integrate:
            d.qacc.copy_((v - d.qvel) / self.dt)
            d.qpos.copy_(q)
            d.qvel.copy_(v)
            d.qacc_warmstart.copy_(warm)
            d.time.add_(self.dt)
            self.sim.data.bump_version()

    @torch.no_grad()
    def substep(self, *, skip_sensor=False):
        self.substeps = (self.substeps + 1) % self.engine.substeps
        self._solve(integrate=True, points=self.substeps == 0)

    @torch.no_grad()
    def forward(self):
        """Refresh contacts after reset/teleport without integrating any world or advancing delay/history."""
        self._solve(integrate=False, points=True)
        self.refresh()

    def refresh(self):
        # Populate the complete mjlab state (including welded links and sites)
        # for managers. This FK-only path has no step, collision or solver.
        self.sim.refresh_kinematics()
        d = self.sim.data
        gains = self.sim.model.actuator_gainprm[..., 0]
        p, v = self.pos_ids, self.vel_ids
        pos = gains[:, p] * (d.ctrl[:, p] - d.qpos[:, 7:])
        vel = gains[:, v] * (d.ctrl[:, v] - d.qvel[:, 6:])
        d.actuator_force[:, p] = pos
        d.actuator_force[:, v] = vel
        d.qfrc_actuator[:, 6:].copy_((pos + vel).clamp(-self.limits, self.limits))

    @torch.no_grad()
    def sense(self):
        ctx = self.sim._sensor_context
        ctx.prepare()
        for sensor in ctx.raycast_sensors:
            self.rays.fill(sensor)
        ctx.finalize()


class NativeRays:
    """Use the exact prepared rays, including per-world camera intrinsics and odometry."""

    def __init__(self, env, engine, objects=None):
        self.objects = objects
        self.data = env.sim.data
        self.origin = torch.zeros(env.num_envs, 3, device=env.device)
        self.rotation = (
            torch.eye(3, device=env.device).expand(env.num_envs, 3, 3).contiguous()
        )
        self.scanner = SceneRays(env.device, terrain=engine.terrain, cell=engine.cell)
        self.camera = env.scene.sensors.get("camera")
        ctx = env.sim._sensor_context
        if ctx.has_cameras or any(
            s is not self.camera and tuple(s.cfg.include_geom_groups) != (0,)
            for s in ctx.raycast_sensors
        ):
            raise ValueError(
                "Expected ACP terrain scans and optional grouped depth camera"
            )
        if self.camera is None:
            return
        cam = self.camera
        if cam._mesh_filter_enabled or tuple(cam.cfg.include_geom_groups) != (0, 2):
            raise ValueError(
                "Native ACP camera requires terrain and robot visual groups without path filtering"
            )
        m = env.sim.mj_model
        # The camera sees the compiled face triangles, including their winding.
        # Convex collision planes can differ along silhouettes and thin walls.
        terrain_mesh = (m.geom_group == 0) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
        self.visual_ids = np.flatnonzero((m.geom_group == 2) | terrain_mesh)
        visual_terrain = replace(
            engine.terrain, meshes=engine.terrain.meshes[:0], material=None
        )
        self.depth = SceneRays(
            env.device,
            terrain=visual_terrain,
            cell=engine.cell,
            robot=robot_mesh.from_model(m, self.visual_ids),
            nbody=m.nbody,
            exclude_body=cam._ray_bodyexclude_value,
            cull_backfaces=True,
        )
        cam._raycast_active_rays = self._continue_depth

    def _depth(self, origins, directions, ids, *, pinhole):
        """Trace only refreshed environments, using the prepared world directions."""
        n = directions.shape[0]
        # Camera rotations use batched matmul, potentially TF32. The native
        # mesh sphere tests require unit directions. Return the original ray
        # parameter to ACP for near-plane filtering and depth projection.
        length = directions.norm(dim=-1).clamp_min(1e-12)
        dist, geom, normal = self.depth.cast(
            origins[:, 0] if pinhole else self.origin[:n],
            self.rotation[:n],
            None if pinhole else origins,
            directions / length[..., None],
            self.camera.cfg.max_distance,
            xpos=self.data.xpos[ids],
            xquat=self.data.xquat[ids],
            normals=True,
            objects=self.objects[ids] if self.objects is not None else None,
        )

        return torch.where(dist >= 0, dist / length, dist), geom, normal

    def _continue_depth(self, *, active_pairs, current_origins, world_rays):
        # Same near-plane epsilon and hop limit as GroupedRayCaster. The
        # pairs are row-major, so only pad to the largest active row.
        rows, cols = active_pairs.unbind(1)
        ids, group, counts = torch.unique_consecutive(
            rows, return_inverse=True, return_counts=True
        )
        slot = (
            torch.arange(rows.numel(), device=rows.device)
            - (counts.cumsum(0) - counts)[group]
        )
        shape = (ids.numel(), int(counts.max()), 3)
        origins = current_origins.new_zeros(shape)
        directions = world_rays.new_zeros(shape)
        directions[..., 2] = -1
        origins[group, slot] = current_origins[rows, cols]
        directions[group, slot] = world_rays[rows, cols]
        dist, geom, normal = self._depth(origins, directions, ids, pinhole=False)
        return (
            rows,
            cols,
            dist[group, slot],
            geom[group, slot].long(),
            normal[group, slot],
        )

    def fill(self, sensor):
        camera = sensor is self.camera
        directions = sensor._cached_world_rays
        ids = slice(None)
        if camera and not sensor._last_refresh_all:
            ids = sensor._last_refresh_ids
            if not ids.numel():
                return
        for suffix in ("", "2") if hasattr(sensor, "_ray_pnt2") else ("",):
            origins = wp.to_torch(getattr(sensor, "_ray_pnt" + suffix)).view_as(
                directions
            )
            if camera:
                dist, geom, normal = self._depth(
                    origins[ids], directions[ids], ids, pinhole=True
                )
            else:
                dist, geom, normal = self.scanner.cast(
                    self.origin,
                    self.rotation,
                    origins,
                    directions,
                    sensor.cfg.max_distance,
                    normals=True,
                    objects=self.objects,
                )
            for name, value in (("dist", dist), ("geomid", geom), ("normal", normal)):
                view = wp.to_torch(getattr(sensor, "_ray_" + name + suffix))
                if name == "normal":
                    view = view.view_as(directions)
                view[ids] = value
