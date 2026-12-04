"""Track the PPO self-collision cost directly from solved constraints."""

from __future__ import annotations

import numpy as np
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5


@wp.kernel
def _find_self_contacts(
    robot_geom: wp.array(dtype=bool),
    geom: wp.array(dtype=wp.vec2i),
    world: wp.array(dtype=int),
    addresses: wp.array2d(dtype=int),
    count: wp.array(dtype=int),
    first: wp.array(dtype=int),
):
    i = wp.tid()
    if i < count[0] and addresses[i, 0] >= 0:
        pair = geom[i]
        if pair[0] >= 0 and pair[1] >= 0 and robot_geom[pair[0]] and robot_geom[pair[1]]:
            wp.atomic_min(first, world[i], i)


@wp.kernel
def _accumulate_self_collision_cost(
    first: wp.array(dtype=int),
    count: wp.array(dtype=int),
    frame: wp.array(dtype=wp.mat33),
    friction: wp.array(dtype=vec5),
    dimension: wp.array(dtype=int),
    addresses: wp.array2d(dtype=int),
    forces: wp.array2d(dtype=float),
    njmax: int,
    cone: int,
    cost: wp.array(dtype=float),
):
    world = wp.tid()
    i = first[world]
    if i < frame.shape[0] and i < count[0]:
        wrench = contact_force_fn(
            cone, frame, friction, dimension, addresses, forces, njmax, count, world, i, False,
        )
        force = wp.vec3(wrench[0], wrench[1], wrench[2])
        if wp.dot(force, force) > 100.0:
            cost[world] += 1.0


class _SelfCollisionCost:
    def __init__(self, env):
        self.env = env
        sim = env.sim
        model = sim.mj_model
        pelvis = model.body("robot/pelvis").id
        robot_bodies = np.zeros(model.nbody, dtype=bool)
        robot_bodies[pelvis] = True
        for i in range(pelvis + 1, model.nbody):
            robot_bodies[i] = robot_bodies[model.body_parentid[i]]
        self.robot_geom = wp.array(robot_bodies[model.geom_bodyid], dtype=bool, device=env.device)
        self.first = wp.empty(env.num_envs, dtype=int, device=env.device)
        self.cost = wp.zeros(env.num_envs, dtype=float, device=env.device)
        self.value = wp.to_torch(self.cost)

    def capture(self):
        sim = self.env.sim
        data = sim.wp_data
        contact = data.contact
        if (self.env.sim_step_counter - 1) % self.env.cfg.decimation == 0:
            self.cost.zero_()
        self.first.fill_(data.naconmax)
        wp.launch(
            _find_self_contacts, dim=data.naconmax, device=self.env.device,
            inputs=[self.robot_geom, contact.geom, contact.worldid, contact.efc_address, data.nacon, self.first],
        )
        wp.launch(
            _accumulate_self_collision_cost, dim=self.env.num_envs, device=self.env.device,
            inputs=[
                self.first, data.nacon, contact.frame, contact.friction, contact.dim, contact.efc_address,
                data.efc.force, data.njmax, sim.wp_model.opt.cone, self.cost,
            ],
        )


def self_collision_cost(env):
    return env.self_collision_cost.value


class TerrainTrackingEnv(ManagerBasedRlEnv):
    def _has_substep_callbacks(self) -> bool:
        return super()._has_substep_callbacks() or ("self_collision" not in self.scene.sensors)

    def load_managers(self):
        super().load_managers()
        if "self_collision" not in self.scene.sensors:
            self.self_collision_cost = _SelfCollisionCost(self)
            # No per-substep logging terms are configured for training.
            self.metrics_manager.compute_substep = self.self_collision_cost.capture

    def step(self, action):
        obs, reward, terminated, truncated, extras = super().step(action)
        if not self.cfg.auto_reset or "self_collision" in self.scene.sensors:
            return obs, reward, terminated, truncated, extras

        # The final physics forward can fail after mjlab has checked the usual
        # terminations. End those episodes before PPO receives the observations.
        invalid = ~torch.isfinite(reward)
        for group in ("actor", "critic"):
            invalid |= ~torch.isfinite(obs[group]).all(dim=-1)
        env_ids = invalid.nonzero(as_tuple=True)[0]
        if len(env_ids) == 0:
            return obs, reward, terminated, truncated, extras

        reward[env_ids] = 0.0
        terminated[env_ids] = True
        truncated[env_ids] = False
        log = extras["log"]
        obs, extras = self.reset(env_ids=env_ids)
        extras["log"] = log
        log["Episode_Termination/nonfinite"] = len(env_ids)
        if any(not torch.isfinite(obs[group][env_ids]).all() for group in ("actor", "critic")):
            raise RuntimeError("BeyondMimic reset produced nonfinite observations")
        return obs, reward, terminated, truncated, extras
