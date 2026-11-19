"""BeyondMimic tracking on ACP terrain with the ACP G1."""

from __future__ import annotations

import os
from copy import deepcopy
from dataclasses import replace

import mujoco
import torch
from mjlab.managers import ObservationTermCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.mdp import bad_anchor_pos
from mjlab.utils.lab_api.math import quat_apply_inverse

from instinct_mj.assets.acp_g1 import get_acp_g1_spec
from instinct_mj.rl.acp.planner import CONTACT_BODIES, CONTACT_LINKS
from instinct_mj.tasks.acp.config.g1.acp_tracking_cfg import G1_CFG

from .action import ReferenceJointPositionActionCfg
from .command import MultiMotionCommandCfg, clip_finished
from .dataset import DEFAULT_DATASET, FPS, TrackingDataset
from .env import self_collision_cost


def bm_robot_spec():
    spec = get_acp_g1_spec(self_collision=True)
    for name, kind in (
        ("imu_lin_vel", mujoco.mjtSensor.mjSENS_VELOCIMETER),
        ("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO),
    ):
        spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    return spec


def reference_preview(env):
    """Future poses in the current reference anchor frame."""
    motion = env.command_manager.get_term("motion")
    indices = (motion.time_steps[:, None] + motion.preview_steps).minimum(motion.last_frame[:, None])
    anchor = motion.motion_anchor_body_index
    offset = motion.motion.body_pos_w[indices, anchor] - motion.motion.body_pos_w[motion.time_steps, anchor][:, None]
    rotation = motion.anchor_quat_w[:, None, :].expand(-1, len(motion.preview_steps), -1)
    future_root = quat_apply_inverse(rotation, offset).flatten(1)
    return torch.cat((future_root, motion.motion.joint_pos[indices].flatten(1)), dim=-1)


def make_env_cfg(dataset=None, clips=(), *, play=False, record_contacts=False, residual=False):
    dataset = str(dataset if dataset is not None else os.environ.get("BM_DATASET", DEFAULT_DATASET))
    library = TrackingDataset(dataset, tuple(clips))
    cfg = unitree_g1_flat_tracking_env_cfg()
    cfg.scene.terrain = None
    cfg.scene.spec_fn = library.add_terrain
    cfg.scene.extent = 4.0
    cfg.scene.entities["robot"] = deepcopy(G1_CFG)
    cfg.scene.entities["robot"].spec_fn = bm_robot_spec
    cfg.actions["joint_pos"].scale = 0.35
    if residual:
        cfg.actions["joint_pos"] = ReferenceJointPositionActionCfg(
            entity_name="robot", actuator_names=(".*",), scale=0.25,
        )
    for actuator in cfg.scene.entities["robot"].articulation.actuators:
        actuator.delay_min_lag = 0
        actuator.delay_max_lag = 0
    motion = cfg.commands["motion"]
    cfg.commands["motion"] = MultiMotionCommandCfg(
        dataset=dataset,
        clips=tuple(clips),
        entity_name=motion.entity_name,
        motion_file=motion.motion_file,
        anchor_body_name=motion.anchor_body_name,
        body_names=motion.body_names,
        resampling_time_range=motion.resampling_time_range,
        debug_vis=play,
        track_metrics=play,
        joint_position_range=(0.0, 0.0),
        pose_range={},
        velocity_range={},
        sampling_mode="start" if play else "adaptive",
        adaptive_kernel_size=3,
        adaptive_uniform_ratio=0.25,
    )
    cfg.events.clear()
    for group in cfg.observations.values():
        group.enable_corruption = False
        for term in group.terms.values():
            term.noise = None
        group.terms["motion_preview"] = ObservationTermCfg(func=reference_preview)

    # A missed obstacle can be followed far beyond the clip in the horizontal
    # plane with the stock height-only termination. Keep it local to the tile.
    cfg.terminations["anchor_distance"] = TerminationTermCfg(
        func=bad_anchor_pos, params={"command_name": "motion", "threshold": 0.65},
    )
    if play:
        cfg.episode_length_s = 1e6
    else:
        cfg.terminations["motion_finished"] = TerminationTermCfg(func=clip_finished, time_out=True)
        cfg.episode_length_s = max(40., library.max_frames / FPS + 1.)
    if record_contacts:
        terrain = ContactMatch(mode="body", pattern="terrain")
        cfg.scene.sensors += tuple(
            ContactSensorCfg(
                name=f"terrain_{body}",
                primary=ContactMatch(mode="body", pattern=link, entity="robot"),
                secondary=terrain,
                # Sum normal loads from all points in postprocessing. Keep one
                # real point and normal from the strongest contact.
                fields=("found", "force", "pos", "normal", "tangent", "dist"),
                reduce="maxforce",
                num_slots=32 if "foot" in body else 16,
            )
            for body, link in zip(CONTACT_BODIES, CONTACT_LINKS, strict=True)
        )
        cfg.scene.sensors += (
            ContactSensorCfg(
                name="terrain_depth",
                primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
                secondary=terrain,
                fields=("found", "dist"),
                reduce="mindist",
                history_length=cfg.decimation,
            ),
        )
        cfg.scene.sensors = (
            replace(cfg.scene.sensors[0], fields=("found", "force", "dist"), reduce="mindist"),
            *cfg.scene.sensors[1:],
        )
    else:
        cfg.scene.sensors = ()
        cfg.rewards["self_collisions"].func = self_collision_cost
        cfg.rewards["self_collisions"].params = {}
    cfg.sim.nconmax = 80
    cfg.sim.njmax = 384
    cfg.sim.broadphase = "sap_segmented"
    return cfg


def make_play_cfg():
    return make_env_cfg(play=True, record_contacts=True)


def make_runner_cfg():
    cfg = unitree_g1_tracking_ppo_runner_cfg()
    cfg.logger = "tensorboard"
    cfg.upload_model = False
    cfg.experiment_name = "bm_tracking_terrain_g1"
    cfg.actor.distribution_cfg["init_std"] = 0.6
    return cfg
