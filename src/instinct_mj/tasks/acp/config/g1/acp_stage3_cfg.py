"""G1 Stage-3 environment of ACP: reference tracking mixed with goal reaching on the procedural terrains."""

from dataclasses import dataclass, field
from typing import Literal

from mjlab.viewer.viewer_config import ViewerConfig

import instinct_mj.tasks.acp.acp_env_cfg as acp_cfg
from instinct_mj.rl.acp.layout import ARTICULATED_WRISTS
from instinct_mj.tasks.acp.acp_stage3_env_cfg import AcpStage3EnvCfg, AcpStage3SceneCfg
from instinct_mj.tasks.acp.goal_terrains import ARENA_TERRAIN_TYPES, GoalArenaCfg

from .acp_tracking_cfg import _set_motion_terrain, apply_arm_effort_scale, apply_fixed_grippers, apply_simplified_collision, make_scene_cfg


@dataclass(kw_only=True)
class G1AcpStage3V1EnvCfg(AcpStage3EnvCfg):
    """Stage 3 of the v1 task (``Instinct-ACP-Stage3-G1-v1``): ``goal_env_fraction`` of the envs reach goals on the procedural terrains (10 levels,
    curriculum), the rest tracks the reference motions from phase 0 (the reference-anchored terrains) with the same rewards / terminations / reset as
    Stages 1 / 2 (``acp_cfg.make_*``, masked to the reference envs). No episode cap: the reference envs have to reach 90 % of the clip for the planner
    replay (the longest clip is 18.7 s, the 120 s of the base cfg is only an upper bound); the goal envs have their own 15 s time-out."""

    scene: AcpStage3SceneCfg = field(default_factory=lambda: make_scene_cfg(AcpStage3SceneCfg, num_envs=2048))
    run_name: str = "g1AcpStage3V1"

    gripper_model: Literal["panda", "arx_x5"] = "panda"
    gripper_width: float | None = None  # Fixed gap in metres. With no gap specified, only arx_x5 installs jaws (34 mm).
    simplified_collision: bool = True
    """As in Stage 1 (v1 default: analytic collision primitives for the upper body, sidecar labels not relabelled)."""

    def __post_init__(self):
        # only derived settings: the collision model of the robot / the reference kinematics, perception sensors and the dataset terrain
        if self.simplified_collision:
            apply_simplified_collision(self)
            self.commands[acp_cfg.CONTACTS_COMMAND].allow_label_collision_mismatch = not ARTICULATED_WRISTS
        if self.gripper_width is not None or self.gripper_model == "arx_x5":
            apply_fixed_grippers(self)
        self.configure_actions()
        apply_arm_effort_scale(self)
        self.configure_rewards()
        self.configure_perception()
        _set_motion_terrain(self)


@dataclass(kw_only=True)
class G1AcpStage3V1EnvCfg_PLAY(G1AcpStage3V1EnvCfg):
    """Evaluation: one goal-reaching env, no domain randomization / observation noise / action delay."""

    # a single reference tile (the goal-reaching env needs only the arena)
    scene: AcpStage3SceneCfg = field(default_factory=lambda: make_scene_cfg(AcpStage3SceneCfg, num_envs=1, env_spacing=2.5, num_tiles=1))
    run_name: str = "g1AcpStage3V1_play"
    viewer: ViewerConfig = field(
        default_factory=lambda: ViewerConfig(
            lookat=(0.0, 0.0, 0.0), distance=2.1213, elevation=45.0, azimuth=0.0,
            origin_type=ViewerConfig.OriginType.WORLD, entity_name="robot", body_name="torso_link",
        )
    )  # fmt: skip

    def __post_init__(self):
        super().__post_init__()
        # The dataset override recounts all reference tiles. Goal-only play needs a single one.
        self.scene.terrain.terrain_generator.num_rows = 1
        self.disable_randomization()
        self.commands[acp_cfg.GOAL_COMMAND].goal_env_fraction = 1.0
        for actuator in self.scene.entities["robot"].articulation.actuators:
            actuator.delay_max_lag = 0


@dataclass(kw_only=True)
class G1AcpDepthStage3V1EnvCfg(G1AcpStage3V1EnvCfg):
    """Stage 3 with head-mounted 30 x 20 depth camera + history (``tracker_perception='depth'``)."""

    tracker_perception: acp_cfg.TrackerPerception = "depth"
    run_name: str = "g1AcpDepthStage3V1"


@dataclass(kw_only=True)
class G1AcpDepthStage3V1EnvCfg_PLAY(G1AcpStage3V1EnvCfg_PLAY):
    """Evaluation for the depth-enabled ACP Stage 3 tracker."""

    tracker_perception: acp_cfg.TrackerPerception = "depth"
    run_name: str = "g1AcpDepthStage3V1_play"


def _apply_arena_stage3_settings(cfg: G1AcpStage3V1EnvCfg) -> None:
    """Apply Freestyle Training Arena Stage 3 rewards (gentle running speed nudge + stronger planned-contact anchor) and Stage 2 ref terminations."""
    m2g = cfg.rewards["rewards"]["move2goal"].params
    m2g["speed_cap"] = 2.8
    m2g["speed_bonus"] = 0.35
    m2g["target_speed"] = 2.4
    m2g["nonfoot_target_speed"] = 0.8
    m2g["climb_z_bonus"] = False  # as in the paper: no reward for moving up away from the goal (hopping in place collected it)
    # Stand height within the 0.1 m of the curriculum success (paper Table 3: 0.2 m, which a robot beside a low platform can reach)
    cfg.rewards["rewards"]["standatgoal"].params["z_tolerance"] = 0.1
    cfg.rewards["rewards"]["track_planned_contact"].weight = 2.0
    cfg.rewards["rewards"]["ang_vel_xy"].weight = -0.5  # extra torso angular-velocity damping on foot terrains only (zero impact on climbs)
    # Focus more goal envs on the hard platform climbing / railing / vaulting terrains while retaining every other terrain
    cfg.commands[acp_cfg.GOAL_COMMAND].terrain_weights = {
        "arena_climb_solid": 4,
        "arena_climb_open": 4,
        "arena_rail_over": 3,
        "arena_vault": 2,
    }
    # A robot lying on the ground or turned over on a climb / vault tile has fallen (ACP authors: "the robot fell"; the paper gives no thresholds).
    # Deliberately loose: heights count from the ground, so an obstacle under the robot never ends the episode, and only upside down counts as a tilt
    # (the 221 clips of arena_v6_ok221 stay above 0.28 m over any surface and 0.25 up axis, climbs and vaults included).
    cfg.terminations["goal_fall"].params.update(nonfoot_min_height=0.15, nonfoot_min_up=-0.5)
    # Reference envs use the Contact Planner throughout (eta_obs = 1): match Stage 2's velocity-scaled pelvis-height + tilt terminations
    cfg.terminations.pop("foot_pos_too_far", None)
    cfg.terminations.pop("base_xy_too_far", None)
    cfg.terminations["base_pos_too_far"].params["distance_threshold"] = 0.25
    cfg.terminations["base_pos_too_far"].params["vel_scale"] = 0.5


@dataclass(kw_only=True)
class G1AcpDepthArenaStage3V1EnvCfg(G1AcpDepthStage3V1EnvCfg):
    """Pure single-depth-camera Stage 3 on the Freestyle Training Arena obstacle & course suite (running speed up to 3.2 m/s)."""

    scene: AcpStage3SceneCfg = field(
        default_factory=lambda: make_scene_cfg(
            AcpStage3SceneCfg, num_envs=1024, arena_cfg=GoalArenaCfg(types=ARENA_TERRAIN_TYPES)
        )
    )
    run_name: str = "g1AcpDepthArenaStage3V1"

    def __post_init__(self):
        super().__post_init__()
        _apply_arena_stage3_settings(self)


@dataclass(kw_only=True)
class G1AcpDepthArenaStage3V1EnvCfg_PLAY(G1AcpDepthStage3V1EnvCfg_PLAY):
    """Evaluation for the pure-depth Freestyle Training Arena Stage 3 policy."""

    scene: AcpStage3SceneCfg = field(
        default_factory=lambda: make_scene_cfg(
            AcpStage3SceneCfg, num_envs=1, env_spacing=2.5, num_tiles=1, arena_cfg=GoalArenaCfg(types=ARENA_TERRAIN_TYPES)
        )
    )
    run_name: str = "g1AcpDepthArenaStage3V1_play"

    def __post_init__(self):
        super().__post_init__()
        _apply_arena_stage3_settings(self)


@dataclass(kw_only=True)
class G1AcpDepthArenaStage3PpoV1EnvCfg(G1AcpDepthArenaStage3V1EnvCfg):
    """Pure-depth Freestyle Training Arena Stage 3 env configured for standard clipped PPO (2048 envs, gentle running speed bonus)."""

    scene: AcpStage3SceneCfg = field(
        default_factory=lambda: make_scene_cfg(
            AcpStage3SceneCfg, num_envs=2048, arena_cfg=GoalArenaCfg(types=ARENA_TERRAIN_TYPES)
        )
    )
    run_name: str = "g1AcpDepthArenaStage3PpoV1"

    def __post_init__(self):
        super().__post_init__()
        m2g = self.rewards["rewards"]["move2goal"].params
        m2g["speed_bonus"] = 0.35  # pulls flat-ground arena_run into 1.5-2.5 m/s while Stage-2 anchor preserves natural running gait
        m2g["target_speed"] = 2.4
        self.rewards["rewards"]["track_planned_contact"].weight = 2.0

