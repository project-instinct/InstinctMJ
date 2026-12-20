from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import tqdm
from mjlab.managers import SceneEntityCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.utils.lab_api import math as math_utils

from instinct_mj.envs.mdp.events.reset_rejection import (
    AuxPenetrationProbe,
    reduce_contact_depth,
    robot_terrain_masks,
    select_first_passing,
)
from instinct_mj.motion_reference.motion_reference_hoi_data import HoiMotionReferenceData, HoiMotionReferenceState

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.entity import Entity as Articulation
    from mjlab.entity import Entity as RigidObject
    from mjlab.envs import ManagerBasedRlEnv as ManagerBasedEnv

    from instinct_mj.envs.mdp import BeyondMimicAdaptiveWeighting
    from instinct_mj.motion_reference import MotionReferenceData
    from instinct_mj.motion_reference.motion_reference_manager import MotionReferenceManager


@requires_model_fields("body_gravcomp", recompute=RecomputeLevel.set_const_fixed)
def virtualize_articulation(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot_reference"),
):
    """Virtualize the robot reference (Articulation) in the simulation by removing all
    their collision shapes and setting their mass to zero.
    """
    asset: Articulation = env.scene[asset_cfg.name]

    # resolve environment ids (num_envs)
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, dtype=torch.long, device=env.device)
    else:
        env_ids = env_ids.to(dtype=torch.long, device=env.device)

    # resolve body indices (global ids in MuJoCo model arrays)
    if asset_cfg.body_ids == slice(None):
        body_ids = asset.indexing.body_ids
    else:
        body_ids_local = torch.tensor(asset_cfg.body_ids, dtype=torch.long, device=env.device)
        body_ids = asset.indexing.body_ids[body_ids_local]

    # MuJoCo does not provide the previous backend-style per-body gravity toggle.
    # gravcomp=1.0 compensates full gravity for the selected bodies.
    env_grid, body_grid = torch.meshgrid(env_ids, body_ids, indexing="ij")
    env.sim.model.body_gravcomp[env_grid, body_grid] = 1.0


def match_motion_ref_with_scene(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    motion_ref_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
):
    """Match information between motion reference and the scene, use at 'startup' stage."""
    print("[Event] Match motion reference with scene.")
    motion_ref: MotionReferenceManager = env.scene[motion_ref_cfg.name]
    motion_ref.match_scene(env.scene)


def _sample_reset_state(
    asset,
    env_ids: torch.Tensor,
    ref: tuple[torch.Tensor, ...],
    randomize_pose_range: dict[str, tuple[float, float]],
    randomize_velocity_range: dict[str, tuple[float, float]],
    randomize_joint_pos_range: tuple[float, float],
    clamp_joint_pos_to_limits: bool,
) -> tuple[torch.Tensor, ...]:
    """Draw the reset noise on the (noise-free) reference state ``ref`` of ``env_ids`` (``ref`` rows may repeat an env: one independent draw per row) and return the state
    (base pos, base quat, base lin vel, base ang vel, joint pos, joint vel) without writing it."""
    base_pos_w, base_quat_w, base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel = ref
    # apply randomizations on the reset states if specified
    if randomize_pose_range:
        # Apply pose randomization similar to reset_root_state_uniform
        range_list = [randomize_pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=base_pos_w.device)
        rand_samples = math_utils.sample_uniform(
            ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=base_pos_w.device
        )

        # Add position randomization
        base_pos_w = base_pos_w + rand_samples[:, 0:3]

        # Add orientation randomization
        orientations_delta = math_utils.quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        base_quat_w = math_utils.quat_mul(orientations_delta, base_quat_w)

    # apply velocity randomization if specified
    if randomize_velocity_range:
        # Apply velocity randomization
        range_list = [randomize_velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=base_lin_vel_w.device)
        vel_samples = math_utils.sample_uniform(
            ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=base_lin_vel_w.device
        )

        # Add velocity randomization
        base_lin_vel_w = base_lin_vel_w + vel_samples[:, 0:3]
        base_ang_vel_w = base_ang_vel_w + vel_samples[:, 3:6]

    # apply joint position randomization if specified
    if randomize_joint_pos_range != (0.0, 0.0):
        # Apply joint position randomization
        joint_pos_noise = math_utils.sample_uniform(
            randomize_joint_pos_range[0], randomize_joint_pos_range[1], joint_pos.shape, device=joint_pos.device
        )
        joint_pos = joint_pos + joint_pos_noise
    if clamp_joint_pos_to_limits:
        limits = asset.data.joint_pos_limits[env_ids]
        joint_pos = torch.clamp(joint_pos, limits[..., 0], limits[..., 1])
    return base_pos_w, base_quat_w, base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel


def _write_reset_state(asset, env_ids: torch.Tensor, state: tuple[torch.Tensor, ...]) -> None:
    """Write a reset state (see ``_sample_reset_state``) of ``env_ids`` to the simulation."""
    base_pos_w, base_quat_w, base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel = state
    asset.write_root_link_pose_to_sim(torch.cat([base_pos_w, base_quat_w], dim=-1), env_ids=env_ids)
    asset.write_root_link_velocity_to_sim(torch.cat([base_lin_vel_w, base_ang_vel_w], dim=-1), env_ids=env_ids)
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)


def _write_reference_reset(
    asset,
    env_ids: torch.Tensor,
    base_pos_w: torch.Tensor,
    base_quat_w: torch.Tensor,
    base_lin_vel_w: torch.Tensor,
    base_ang_vel_w: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    randomize_pose_range: dict[str, tuple[float, float]],
    randomize_velocity_range: dict[str, tuple[float, float]],
    randomize_joint_pos_range: tuple[float, float],
    clamp_joint_pos_to_limits: bool,
):
    """Draw the reset noise on the (noise-free) reference state of ``env_ids`` and write the result to the simulation."""
    ref = (base_pos_w, base_quat_w, base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel)
    noise = (randomize_pose_range, randomize_velocity_range, randomize_joint_pos_range, clamp_joint_pos_to_limits)
    _write_reset_state(asset, env_ids, _sample_reset_state(asset, env_ids, ref, *noise))


def terrain_penetration_depth(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    terrain_name: str = "terrain",
) -> torch.Tensor:
    """Deepest robot-vs-terrain penetration [m] of every env at its CURRENT (just written) state, shape ``(num_envs,)`` (0 = no penetrating contact).

    Runs kinematics + collision detection (a CUDA graph captured once on the sim's data; ``sim.forward()`` without CUDA graphs) on the existing data and reduces the contacts of the robot
    geoms against the terrain geoms (robot self-contacts and contacts with other entities are ignored) to the per-world minimum of
    ``contact.dist``. ``contact.dist`` is the signed distance of a contact (negative = penetration); with a zero margin only penetrating
    contacts are generated. Contacts beyond the contact buffer (``nacon`` > ``naconmax``) are not seen. Note that the derived
    quantities and the contact buffer of ALL envs are recomputed (from the same states; a ``sim.forward()`` follows every reset anyway).
    """
    import warp as wp

    sim = env.sim
    robot, terrain = robot_terrain_masks(env, asset_cfg, terrain_name)

    # kinematics + collision detection only (the contacts are all this needs; 7x cheaper than the full forward with the constraint solver), as a CUDA graph captured once
    # on the sim's data (an eager ``mjwarp.collision`` allocates ~4 MB per env of scratch); recaptured when the sim recaptures its graphs (replaced arrays).
    if sim.use_cuda_graph:
        graph = getattr(env, "_penetration_graph", None)
        if graph is None or graph[0] is not sim.forward_graph:
            import mujoco_warp as mjwarp

            with wp.ScopedDevice(sim.wp_device), wp.ScopedCapture() as capture:
                mjwarp.kinematics(sim.wp_model, sim.wp_data)
                mjwarp.collision(sim.wp_model, sim.wp_data)
            graph = env._penetration_graph = (sim.forward_graph, capture.graph)
        with wp.ScopedDevice(sim.wp_device):
            wp.capture_launch(graph[1])
        # Direct Warp launches bypass Simulation.forward(). Invalidate cached
        # root poses before lifting the newly selected sequential reset state.
        if hasattr(sim.data, "bump_version"):
            sim.data.bump_version()
    else:
        sim.forward()
    return reduce_contact_depth(sim.wp_data, robot, terrain, env.num_envs)[0]


def reference_reset_state(motion_ref, env_ids, position_offset, dof_vel_ratio, base_lin_vel_ratio, base_ang_vel_ratio):
    """The noise-free reset state of ``env_ids``: (base pos, base quat, base lin vel, base ang vel, joint pos, joint vel) of the motion reference start frame."""
    state = motion_ref.get_init_reference_state(env_ids)
    base_pos_w = state.base_pos_w + torch.tensor(position_offset, device=state.base_pos_w.device).unsqueeze(0)
    return (
        base_pos_w,
        state.base_quat_w,
        state.base_lin_vel_w * base_lin_vel_ratio,
        state.base_ang_vel_w * base_ang_vel_ratio,
        state.joint_pos,
        state.joint_vel * dof_vel_ratio,
    )


def reset_robot_state_by_reference(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    motion_ref_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    position_offset: list = [0.0, 0.0, 0.1],
    dof_vel_ratio: float = 0.5,
    base_lin_vel_ratio: float = 0.5,
    base_ang_vel_ratio: float = 0.5,
    randomize_pose_range: dict[str, tuple[float, float]] = {},
    randomize_velocity_range: dict[str, tuple[float, float]] = {},
    randomize_joint_pos_range: tuple[float, float] = (0.0, 0.0),
    clamp_joint_pos_to_limits: bool = False,
    max_penetration: float | None = None,
    max_resample: int = 8,
    lift_out_of_terrain: bool = False,
    terrain_name: str = "terrain",
    batched_rejection: bool = True,
):
    """Reset robot state based on motion reference with optional randomization.

    Args:
        env: The environment instance.
        env_ids: Environment IDs to reset.
        motion_ref_cfg: Motion reference configuration.
        asset_cfg: Robot asset configuration.
        position_offset: Position offset to apply [x, y, z].
        dof_vel_ratio: Ratio to scale joint velocities.
        base_lin_vel_ratio: Ratio to scale base linear velocities.
        base_ang_vel_ratio: Ratio to scale base angular velocities.
        randomize_pose_range: Optional pose randomization ranges for ["x", "y", "z", "roll", "pitch", "yaw"].
        randomize_velocity_range: Optional velocity randomization ranges for ["x", "y", "z", "roll", "pitch", "yaw"].
        randomize_joint_pos_range: Optional joint position randomization range (min, max).
        clamp_joint_pos_to_limits: Clamp the randomized joint positions to the joint position limits.
        max_penetration: If set [m], reject-sample the reset noise against the terrain: after the noisy state is written, the deepest
            robot-vs-terrain penetration of each env is measured (``terrain_penetration_depth``); the envs that penetrate by more than
            ``max_penetration`` redraw the noise (same distributions), up to ``max_resample`` times; the envs that still penetrate fall back to
            the noise-free reference state (kept even if that penetrates: the reference is what the data defines). ``None`` (default): no check.
            The counts are accumulated in ``env.reset_penetration_stats`` (a ``(4,)`` tensor: resets, resampled, fell back, reference penetrates).
        max_resample: Number of noise redraws of the penetration rejection.
        lift_out_of_terrain: After the reset state is written (and after the rejection, if any), raise the root of every env by its deepest
            robot-vs-terrain penetration (``terrain_penetration_depth``, one pass, as the ACP reproduction Acp_supermimic_vibed ``env.py``): a foot or
            hand that the reset noise pushed into a box top starts on it instead of inside it. Vertical only: a contact from the side or from
            above (a ladder rung over the hand) is not resolved. Skipped in the reset of the env construction (step counter 0).
        terrain_name: Scene entity whose geoms are the terrain of the penetration check.
        batched_rejection: Run the ``max_penetration`` rejection in bounded batches (``reset_rejection``): the ``1 + max_resample`` noise candidates of every reset env (and its
            noise-free reference) are measured together on a small private mujoco_warp ``Data``, the first clear candidate in draw order is written once (the same distribution as the
            sequential redraws), and its depth is used for ``lift_out_of_terrain``. Used only if the env model has no randomized collision geometry (checked once, with a one-time
            print otherwise) and, per call, if no pass of the probe overflowed its contact buffer (a call that did is redone sequentially; counted in the probe's ``num_overflow_calls``); the sequential
            rejection on the env's data is the fallback (``False``: always that).
    """
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    motion_ref: MotionReferenceManager = env.scene[motion_ref_cfg.name]

    # reset the motion reference object
    # motion reference (as sensor) is already reset(ed) in scene.reset(...)
    # motion_ref.reset(env_ids)

    # reset the robot state based on motion reference data
    data: MotionReferenceData = motion_ref.data  # triggering the motion reference to update the data.
    ref = reference_reset_state(motion_ref, env_ids, position_offset, dof_vel_ratio, base_lin_vel_ratio, base_ang_vel_ratio)
    noise = (randomize_pose_range, randomize_velocity_range, randomize_joint_pos_range, clamp_joint_pos_to_limits)
    lift = lift_out_of_terrain and getattr(env, "common_step_counter", 0) > 0

    probe = _rejection_probe(env, asset_cfg, terrain_name) if (max_penetration is not None and batched_rejection) else None
    if probe is not None:
        if len(env_ids) == 0 or _reset_batched_rejection(env, probe, asset, env_ids, ref, noise, max_penetration, max_resample, lift):
            return
        # the probe's contact buffer overflowed in this call: its depths are unusable, nothing was written; redo the call with the exact sequential rejection below

    _write_reference_reset(asset, env_ids, *ref, *noise)
    depth = None  # the penetration depth of every env at the state written last (set by the rejection)
    if max_penetration is not None:
        depth = _reject_penetrating_noise(env, asset, asset_cfg, terrain_name, env_ids, ref, noise, max_penetration, max_resample, clamp_joint_pos_to_limits)
    if lift:
        if depth is None:
            depth = terrain_penetration_depth(env, asset_cfg, terrain_name)  # (runs sim.forward(): xpos below is the written state)
        depth = depth[env_ids]
        pose = asset.data.root_link_pose_w[env_ids].clone()
        pose[:, 2] += depth
        asset.write_root_link_pose_to_sim(pose, env_ids=env_ids)


def _rejection_probe(env, asset_cfg, terrain_name) -> AuxPenetrationProbe | None:
    """The batched rejection's auxiliary penetration probe of the env (built once; ``None`` = use the sequential rejection, the reason is printed once)."""
    probes = env.__dict__.setdefault("_reset_rejection_probes", {})
    key = (asset_cfg.name, terrain_name)
    if key not in probes:
        probe, reason = AuxPenetrationProbe.build(env, asset_cfg, terrain_name)
        probes[key] = probe
        if probe is None:
            print(f"[reset rejection] batched rejection disabled, using the sequential one: {reason}")
        else:
            print(f"[reset rejection] batched rejection: noise candidates on a private model (up to {probe.max_capacity} per pass)")
    return probes[key]


def _gather_candidate(x: torch.Tensor, index: torch.Tensor, num: int) -> torch.Tensor:
    """Row ``index[r]`` of the ``num`` consecutive rows of env ``r`` in ``x`` ``(R * num, ...)``."""
    return x.view(-1, num, *x.shape[1:])[torch.arange(len(index), device=x.device), index]


def _reset_batched_rejection(env, probe, asset, env_ids, ref, noise, max_penetration, max_resample, lift) -> bool:
    """``reset_robot_state_by_reference`` with the batched rejection (see ``reset_rejection``): draw ``K = 1 + max_resample`` candidates per env, measure them and the noise-free
    references in batches, write the first clear candidate (the reference if none is clear; raised by its depth if ``lift``) and accumulate ``env.reset_penetration_stats``.

    Returns False, with nothing written and no statistics accumulated, if any pass of the probe overflowed its contact buffer (one host sync per call): the depths are then
    underestimates, of the candidates and of the references the lift reads, and the caller runs the sequential rejection on the env's data for this call."""
    R, K = len(env_ids), 1 + max_resample
    cand = _sample_reset_state(asset, env_ids.repeat_interleave(K), tuple(x.repeat_interleave(K, dim=0) for x in ref), *noise)  # env r: rows r*K .. r*K+K-1, in draw order
    fallback_state = _sample_reset_state(asset, env_ids, ref, {}, {}, (0.0, 0.0), noise[3])  # the noise-free reference (clamped as the candidates)
    pose = torch.cat([torch.cat([cand[0], cand[1]], dim=-1), torch.cat([fallback_state[0], fallback_state[1]], dim=-1)])
    depth, overflow = probe.depth(pose, torch.cat([cand[4], fallback_state[4]]))
    if probe.note_overflow(overflow):
        return False
    depth_cand, depth_ref = depth[: R * K].view(R, K), depth[R * K :]
    index, fallback = select_first_passing(depth_cand, max_penetration)
    chosen_depth = torch.where(fallback, depth_ref, depth_cand[torch.arange(R, device=index.device), index])
    chosen = tuple(torch.where(fallback.view(-1, *([1] * (c.ndim - 1))), f, _gather_candidate(c, index, K)) for c, f in zip(cand, fallback_state))
    if lift:  # raise the root by the depth of the chosen state (vertical only), as the sequential path
        chosen = (chosen[0] + torch.stack([torch.zeros_like(chosen_depth), torch.zeros_like(chosen_depth), chosen_depth], dim=-1), *chosen[1:])
    _write_reset_state(asset, env_ids, chosen)
    counts = torch.stack([
        depth.new_full((), R, dtype=torch.float64),
        (depth_cand[:, 0] > max_penetration).sum().double(),
        fallback.sum().double(),
        (fallback & (depth_ref > max_penetration)).sum().double(),
    ])  # fmt: skip
    stats = getattr(env, "reset_penetration_stats", None)
    if stats is None:
        stats = env.reset_penetration_stats = torch.zeros(4, dtype=torch.float64, device=depth.device)
    stats += counts.to(stats.device)
    return True


def _reject_penetrating_noise(env, asset, asset_cfg, terrain_name, env_ids, ref, noise, max_penetration, max_resample, clamp_joint_pos_to_limits) -> torch.Tensor:
    """The ``max_penetration`` rejection of ``reset_robot_state_by_reference``. Returns the penetration depth ``(num_envs,)`` of the state written last: every step of the
    rejection ends with "write, then measure", so the last measurement is the depth of the final state of every env of ``env_ids``."""
    # penetration rejection: redraw the noise of the envs that start inside the terrain (one host sync per round: the size of the failing subset)
    depth = terrain_penetration_depth(env, asset_cfg, terrain_name)
    sel = (depth[env_ids] > max_penetration).nonzero(as_tuple=False).squeeze(-1)
    num_resampled = len(sel)
    for _ in range(max_resample):
        if len(sel) == 0:
            break
        _write_reference_reset(asset, env_ids[sel], *(x[sel] for x in ref), *noise)
        depth = terrain_penetration_depth(env, asset_cfg, terrain_name)
        still = depth[env_ids[sel]] > max_penetration
        sel = sel[still.nonzero(as_tuple=False).squeeze(-1)]
    num_fallback, num_ref_pen = len(sel), 0
    if num_fallback > 0:  # the noise-free reference state
        _write_reference_reset(asset, env_ids[sel], *(x[sel] for x in ref), {}, {}, (0.0, 0.0), clamp_joint_pos_to_limits)
        depth = terrain_penetration_depth(env, asset_cfg, terrain_name)
        num_ref_pen = int((depth[env_ids[sel]] > max_penetration).sum())
    stats = getattr(env, "reset_penetration_stats", None)
    if stats is None:
        stats = env.reset_penetration_stats = torch.zeros(4, dtype=torch.float64)
    stats += torch.tensor([len(env_ids), num_resampled, num_fallback, num_ref_pen], dtype=torch.float64, device=stats.device)
    return depth


def _apply_rigid_object_states(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    object_pos: torch.Tensor,
    object_quat: torch.Tensor,
    object_lin_vel: torch.Tensor,
    object_ang_vel: torch.Tensor,
    object_validity: torch.Tensor,
    scene_object_names: list[str],
    invalid_object_pos: tuple[float, float, float] | None = None,
):
    """Helper to apply rigid object states to simulation.

    Args:
        env: The environment instance.
        env_ids: Environment IDs to update.
        object_pos: Object positions [N_env, N_obj, 3].
        object_quat: Object orientations [N_env, N_obj, 4].
        object_lin_vel: Object linear velocities [N_env, N_obj, 3].
        object_ang_vel: Object angular velocities [N_env, N_obj, 3].
        object_validity: Object validity mask [N_env, N_obj].
        scene_object_names: List of object names in the scene.
        invalid_object_pos: If not None, set invalid objects to this position (e.g. to hide them).
            If None, invalid objects are not updated.
    """
    # Ensure env_ids is on the same device as data
    if env_ids.device != object_pos.device:
        env_ids = env_ids.to(object_pos.device)

    device = object_pos.device
    identity_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=object_quat.dtype)
    zero_vel = torch.zeros(3, device=device, dtype=object_lin_vel.dtype)

    # Individual objects case
    scene_entities = env.scene.entities
    for obj_idx, entity_name in enumerate(scene_object_names):
        if obj_idx >= object_validity.shape[1]:
            break

        # Use scene entity names for membership check; env.scene[key] raises KeyError for invalid keys
        # (e.g. numeric strings like '0' from object index slots that are not scene entity names)
        if entity_name not in scene_entities:
            continue
        asset: Entity = scene_entities[entity_name]

        valid_mask = object_validity[:, obj_idx]

        # Update valid objects
        if valid_mask.any():
            valid_env_ids = env_ids[valid_mask].contiguous()

            root_pose = torch.cat(
                [object_pos[valid_mask, obj_idx], object_quat[valid_mask, obj_idx]],
                dim=-1,
            )
            root_velocity = torch.cat(
                [object_lin_vel[valid_mask, obj_idx], object_ang_vel[valid_mask, obj_idx]],
                dim=-1,
            )

            if asset.is_fixed_base:
                if not asset.is_mocap:
                    raise ValueError(f"Cannot apply HOI object reference to fixed non-mocap entity '{entity_name}'.")
                asset.write_mocap_pose_to_sim(root_pose, env_ids=valid_env_ids)
            else:
                asset.write_root_link_pose_to_sim(root_pose, env_ids=valid_env_ids)
                asset.write_root_link_velocity_to_sim(root_velocity, env_ids=valid_env_ids)

        # Optionally set invalid objects to a fixed position
        if invalid_object_pos is not None and (~valid_mask).any():
            invalid_env_ids = env_ids[~valid_mask].contiguous()
            n_invalid = invalid_env_ids.shape[0]
            invalid_pos = (
                torch.tensor(invalid_object_pos, device=device, dtype=object_pos.dtype)
                .unsqueeze(0)
                .expand(n_invalid, 3)
            )
            invalid_quat = identity_quat.unsqueeze(0).expand(n_invalid, 4)
            invalid_lin_vel = zero_vel.unsqueeze(0).expand(n_invalid, 3)
            invalid_ang_vel = zero_vel.unsqueeze(0).expand(n_invalid, 3)
            root_pose = torch.cat([invalid_pos, invalid_quat], dim=-1)
            root_velocity = torch.cat([invalid_lin_vel, invalid_ang_vel], dim=-1)
            if asset.is_fixed_base:
                if not asset.is_mocap:
                    raise ValueError(f"Cannot apply HOI object reference to fixed non-mocap entity '{entity_name}'.")
                asset.write_mocap_pose_to_sim(root_pose, env_ids=invalid_env_ids)
            else:
                asset.write_root_link_pose_to_sim(root_pose, env_ids=invalid_env_ids)
                asset.write_root_link_velocity_to_sim(root_velocity, env_ids=invalid_env_ids)


def reset_rigid_objects_state_by_reference(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    motion_ref_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
):
    """Reset rigid object states in scene from HOI init reference state.

    This function intentionally uses object index order and ignores object-name matching.
    """
    motion_ref: MotionReferenceManager = env.scene[motion_ref_cfg.name]
    init_state = motion_ref.get_init_reference_state(env_ids)

    if not isinstance(init_state, HoiMotionReferenceState):
        return

    scene_object_names = getattr(motion_ref.cfg, "scene_object_names", None)
    if not scene_object_names:
        return

    # init_state is already indexed by env_ids (get_init_reference_state returns state[env_ids]),
    # so its tensors have shape [len(env_ids), ...] with row i mapping to env_ids[i].
    # Do NOT index again with env_ids - that treats env IDs (e.g. 2) as positional indices
    # and causes out-of-bounds when a subset of envs reset (e.g. env_ids=[2] -> tensor has 1 row).
    env_ids_t = torch.as_tensor(env_ids, device=init_state.object_pos_w.device)

    _apply_rigid_object_states(
        env,
        env_ids_t,
        init_state.object_pos_w,
        init_state.object_quat_w,
        init_state.object_lin_vel_w,
        init_state.object_ang_vel_w,
        init_state.object_validity,
        scene_object_names,
    )
    motion_ref.sync_reference_entity_state()


def update_rigid_objects_state_by_reference(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    motion_ref_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    invalid_object_pos: tuple[float, float, float] | None = None,
):
    """Set rigid object states from the current HOI reference frame every step.

    This function uses object index order and ignores object-name matching.

    Args:
        invalid_object_pos: If not None, set invalid (non-visible) objects to this position
            (e.g. to hide them far from the scene). If None, invalid objects are not updated.
    """
    motion_ref: MotionReferenceManager = env.scene[motion_ref_cfg.name]
    data: HoiMotionReferenceData = motion_ref.data
    scene_object_names = getattr(motion_ref.cfg, "scene_object_names", None)
    if not scene_object_names:
        return

    if not all(
        hasattr(data, attr)
        for attr in ("object_pos_w", "object_quat_w", "object_lin_vel_w", "object_ang_vel_w", "object_validity")
    ):
        return

    # Always use all env ids to avoid block index / out-of-bounds when interval event passes a subset.
    # Object pose updates must run for all envs to keep motion reference in sync.
    num_envs = env.scene.num_envs
    all_env_ids = torch.arange(num_envs, device=data.object_pos_w.device, dtype=torch.long)

    # data shape is [N, T, O, ...]; use the first target frame.
    _apply_rigid_object_states(
        env,
        all_env_ids,
        data.object_pos_w[:, 0],
        data.object_quat_w[:, 0],
        data.object_lin_vel_w[:, 0],
        data.object_ang_vel_w[:, 0],
        data.object_validity[:, 0],
        scene_object_names,
        invalid_object_pos,
    )
    motion_ref.sync_reference_entity_state()


def beyondmimic_bin_fail_counter_smoothing(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    curriculum_name: str,
):
    # Acquire the curriculum term instance, which should be a ManagerTermBase
    curriculum: BeyondMimicAdaptiveWeighting = env.curriculum_manager.get_term_cfg(curriculum_name).func

    if (
        getattr(curriculum, "enabled", True) is False
        or curriculum.motion_bin_fail_counter is None
        or curriculum.current_motion_bin_fail_counter is None
    ):
        return

    curriculum.motion_bin_fail_counter.concatenated_tensor.mul_(1 - curriculum.adaptive_alpha)
    curriculum.motion_bin_fail_counter.concatenated_tensor.add_(
        curriculum.adaptive_alpha * curriculum.current_motion_bin_fail_counter.concatenated_tensor
    )
    curriculum.current_motion_bin_fail_counter.concatenated_tensor.fill_(0)
