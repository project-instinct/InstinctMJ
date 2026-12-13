"""Observation terms that describe the simulator state for a learned world model (SuperMimic).

Ported from InstinctLab (``envs/mdp/observations/{world_frame,sim_context,motion_reference}.py``).

* World-frame body state: the policy's link terms return base-frame quantities, but a differentiable dynamics model is
  compared with the reference in the *world* frame, so these expose the raw world-frame fields and a world-model state
  group can be assembled from observation terms (the term names are the state component names).
* Simulation context: the randomized physics parameters the domain randomization actually realized (friction, centre of
  mass, joint calibration offset), read from the model rather than re-sampled, so the world model is conditioned on the
  world that is running.
* ``reference_cursor``: which clip and time each env tracks, so a rollout seeded from a replayed state looks up the
  reference that state was tracking.

Quaternions are MuJoCo's ``(w, x, y, z)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv as ManagerBasedEnv

    from instinct_mj.motion_reference.motion_reference_manager import MotionReferenceManager

__all__ = [
    "body_root_pos_w",
    "body_root_quat_w",
    "body_root_lin_vel_w",
    "body_root_ang_vel_w",
    "joint_pos_abs",
    "joint_vel_abs",
    "body_link_pos_w",
    "body_link_quat_w",
    "body_link_lin_vel_w",
    "body_link_ang_vel_w",
    "rigid_body_friction",
    "rigid_body_com",
    "joint_calibration_offset",
    "reference_cursor",
]


# -- world-frame body state ------------------------------------------------------------------------------------------


def body_root_pos_w(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Root position in the world frame, without subtracting the env origin (as ``body_link_pos_w`` and every reward term).

    Returns:
        (num_envs, 3)
    """
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.root_link_pos_w


def body_root_quat_w(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Root orientation ``(w, x, y, z)`` in the world frame. Returns (num_envs, 4)."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.root_link_quat_w


def body_root_lin_vel_w(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Root (link frame origin) linear velocity in the world frame. Returns (num_envs, 3)."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.root_link_lin_vel_w


def body_root_ang_vel_w(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Root angular velocity in the world frame. Returns (num_envs, 3)."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.root_link_ang_vel_w


def joint_pos_abs(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Absolute joint positions (not relative to the default pose). Returns (num_envs, num_joints)."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.joint_pos[:, asset_cfg.joint_ids]


def joint_vel_abs(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Joint velocities. Returns (num_envs, num_joints)."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.joint_vel[:, asset_cfg.joint_ids]


def body_link_pos_w(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """World positions of the selected bodies. Returns (num_envs, num_bodies, 3)."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.body_link_pos_w[:, asset_cfg.body_ids]


def body_link_quat_w(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """World orientations ``(w, x, y, z)`` of the selected bodies. Returns (num_envs, num_bodies, 4)."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.body_link_quat_w[:, asset_cfg.body_ids]


def body_link_lin_vel_w(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """World linear velocities of the selected bodies. Returns (num_envs, num_bodies, 3)."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids]


def body_link_ang_vel_w(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """World angular velocities of the selected bodies. Returns (num_envs, num_bodies, 3)."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids]


# -- simulation context ----------------------------------------------------------------------------------------------


def _per_env(field: torch.Tensor, num_envs: int) -> torch.Tensor:
    """A batched model field ``(nworld, ...)`` as ``(num_envs, ...)``: per-env once a randomization expanded it, else one
    shared world (leading axis 1) broadcast over the envs."""
    if field.shape[0] == num_envs:
        return field
    return field[:1].expand(num_envs, *field.shape[1:])


def rigid_body_friction(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Mean tangential friction coefficient of the asset's geoms, one value per env.

    ``randomize_rigid_body_material`` samples the friction per geom (shared or not); the dynamics model only needs to tell
    grippier from slipperier worlds, so the mean is reported.

    Returns:
        (num_envs, 1)
    """
    asset: Entity = env.scene[asset_cfg.name]
    friction = _per_env(env.sim.model.geom_friction, env.num_envs)  # (num_envs, ngeom, 3)
    return friction[:, asset.indexing.geom_ids, 0].mean(dim=-1, keepdim=True).float()


def rigid_body_com(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Centre of mass of the selected bodies in each body's own frame (MuJoCo ``body_ipos``, what ``randomize_rigid_body_com``
    changes).

    Returns:
        (num_envs, num_bodies * 3), ordered by ``asset_cfg.body_ids``.
    """
    asset: Entity = env.scene[asset_cfg.name]
    ipos = _per_env(env.sim.model.body_ipos, env.num_envs)  # (num_envs, nbody, 3)
    body_ids = asset.indexing.body_ids[asset_cfg.body_ids]
    return ipos[:, body_ids].reshape(env.num_envs, -1).float()


def joint_calibration_offset(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Per-joint calibration offset: the realized default pose minus the nominal one.

    ``randomize_default_joint_pos`` records the nominal pose (``default_joint_pos_nominal``) before adding the offset, so the
    difference is exactly the joint zero error the simulator uses.

    Returns:
        (num_envs, num_joints), zero when the event did not run.
    """
    asset: Entity = env.scene[asset_cfg.name]
    default = asset.data.default_joint_pos
    nominal = getattr(asset.data, "default_joint_pos_nominal", None)
    if nominal is None:
        return torch.zeros_like(default[:, asset_cfg.joint_ids])
    return (default - nominal)[:, asset_cfg.joint_ids]


# -- motion reference ------------------------------------------------------------------------------------------------


def reference_cursor(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference")
) -> torch.Tensor:
    """Which clip each env tracks and how far into it, ``[motion_id, clip_time_s]``.

    Stored with each transition so a rollout seeded from a replayed state looks up the reference *that state* was tracking.
    The env origin is not included: it is fixed per env and recovered from the env index. The motion id is a float so the
    term fits a float observation group (small integers are exact in float32).

    Returns:
        (num_envs, 2)
    """
    motion_reference: MotionReferenceManager = env.scene[asset_cfg.name]
    out = torch.zeros(env.num_envs, 2, device=env.device)
    for buffer in motion_reference.motion_buffers.values():
        env_ids = motion_reference.ALL_INDICES[buffer.assigned_env_slice]
        if env_ids.numel() == 0:
            continue
        motion_ids, clip_time_s = buffer.motion_cursor(env_ids, motion_reference.reference_time_s[env_ids])
        out[env_ids, 0] = motion_ids.to(out.dtype)
        out[env_ids, 1] = clip_time_s.to(out.dtype)
    return out
