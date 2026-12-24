"""ARX 29-DOF + motorized X5 gripper interactive ACP task configs.

Inherits directly from ``G1AcpDepth*V1EnvCfg`` and ``G1AcpDepth*NablaRunnerCfg``
so Table S2 DR, ``reset_robot`` pose/vel/joint randomization, ``ankle_zero_bias``,
``odometry`` drift, and NablaEngine PODS/CUDA-Graph defaults have a single source
of truth in ``acp_env_cfg.py`` and ``rl_cfg.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from instinct_mj.tasks.acp import scene_cfg
from instinct_mj.tasks.acp.acp_stage3_env_cfg import AcpStage3SceneCfg
from instinct_mj.tasks.acp.config.g1.acp_stage3_cfg import G1AcpDepthStage3V1EnvCfg
from instinct_mj.tasks.acp.config.g1.acp_tracking_cfg import (
    G1AcpDepthStage2V1EnvCfg,
    G1AcpDepthTrackV1EnvCfg,
    make_scene_cfg,
)
from instinct_mj.tasks.acp.config.g1.rl_cfg import (
    G1AcpDepthStage2NablaRunnerCfg,
    G1AcpDepthTrackNablaRunnerCfg,
    _default_run_name,
)
from instinct_mj.tasks.acp.config.g1.rl_stage3_cfg import G1AcpDepthStage3NablaRunnerCfg

DEFAULT_ARX_DATASET = "/home/duanxin/DataHHD/datasets/acp/g1_arx_contacts_stride_no_ajar"


def _apply_hoi_manipulation_dr(env_cfg) -> None:
    """Scale reset/odometry perturbations for fine ARX HOI manipulation (inspired by perceptive_hoi).

    Preserves Table S2 dynamics/sensor DR (PD gains, friction >= 0.6, actuator lag, proprio/depth noise)
    while replacing parkour-scale 0.5 m/s reset kicks that break deep-squat millimeter grasping.
    """
    events = getattr(env_cfg, "events", None) or {}
    rr = events.get("reset_robot")
    if rr is not None and isinstance(getattr(rr, "params", None), dict):
        rr.params["randomize_pose_range"] = {
            "x": (-0.015, 0.015),
            "y": (-0.015, 0.015),
            "z": (-0.005, 0.005),
            "roll": (-0.03, 0.03),
            "pitch": (-0.03, 0.03),
            "yaw": (-0.06, 0.06),
        }
        rr.params["randomize_velocity_range"] = {
            "x": (-0.10, 0.10),
            "y": (-0.10, 0.10),
            "z": (-0.05, 0.05),
            "roll": (-0.10, 0.10),
            "pitch": (-0.10, 0.10),
            "yaw": (-0.15, 0.15),
        }
        rr.params["randomize_joint_pos_range"] = (-0.03, 0.03)
    odom = events.get("odometry")
    if odom is not None and isinstance(getattr(odom, "params", None), dict):
        odom.params["xy_radius"] = 0.02
        odom.params["z_range"] = 0.02


@dataclass(kw_only=True)
class G1AcpArxTrackV1EnvCfg(G1AcpDepthTrackV1EnvCfg):
    """Stage 1 ARX interactive tracker env cfg inheriting standard ACP Table S2 events."""

    scene: scene_cfg.AcpSceneCfg = field(default_factory=lambda: make_scene_cfg(scene_cfg.AcpSceneCfg, num_envs=1024))
    dataset: str = DEFAULT_ARX_DATASET

    def __post_init__(self):
        # Keep acp_env_cfg.make_events() (Table S2 DR, reset_robot, odometry) intact with HOI-appropriate reset bounds;
        # avoid compiling a static-terrain MJWarp scene since ARX uses multi-tree NablaEngine.
        _apply_hoi_manipulation_dr(self)


@dataclass(kw_only=True)
class G1AcpArxStage2V1EnvCfg(G1AcpDepthStage2V1EnvCfg):
    """Stage 2 ARX dual-camera planner + tracker env cfg inheriting standard ACP Table S2 events."""

    scene: scene_cfg.AcpSceneCfg = field(default_factory=lambda: make_scene_cfg(scene_cfg.AcpSceneCfg, num_envs=1024))
    dataset: str = DEFAULT_ARX_DATASET

    def __post_init__(self):
        _apply_hoi_manipulation_dr(self)


@dataclass(kw_only=True)
class G1AcpArxStage3V1EnvCfg(G1AcpDepthStage3V1EnvCfg):
    """Stage 3 ARX sealed-corridor gauntlet env cfg inheriting standard ACP Stage 3 events."""

    scene: AcpStage3SceneCfg = field(default_factory=lambda: make_scene_cfg(AcpStage3SceneCfg, num_envs=1024))
    dataset: str = DEFAULT_ARX_DATASET

    def __post_init__(self):
        _apply_hoi_manipulation_dr(self)


@dataclass(kw_only=True)
class G1AcpArxTrackNablaRunnerCfg(G1AcpDepthTrackNablaRunnerCfg):
    """Stage 1 ARX Nabla runner cfg inheriting ``G1AcpDepthTrackNablaRunnerCfg``."""

    experiment_name: str = "g1AcpArxTrackNablaV1"
    run_name: str = field(default_factory=lambda: _default_run_name("arx_nabla_s1"))
    max_iterations: int = 8000
    save_interval: int = 500
    eval_interval: int = 500
    log_interval: int = 25
    auto_stage2: bool = False
    s2_iters: int = 4000
    islands: bool = True
    use_compile: bool = True
    use_bf16: bool = True
    horizon: int = 16
    dr_scale: float = 1.0
    obs_noise_scale: float = 0.5
    action_noise: float = 0.04
    imagine_action_noise: float = 0.04
    pods_step_rms: float = 0.03
    pods_step_floor: float = 0.08
    pods_lr: float = 6e-4
    # 8 heterogeneous ARX clips have intrinsic return spread (28..36); steepness=25
    # causes 40x runaway concentration on a single squat/lift bin, starving other clips.
    return_steepness: float = 8.0
    bridge_clip_weight: float = 1.0  # the plank already has three clips (grasp_dwell_variants)
    clip_start_prob: float = 0.20
    # Tracker input: ACP next contacts + 1 s hand pose/contact trajectory; no object state, object goal or gripper opening.
    contact_traj: bool = True
    hand_contact_reward: float = 0.5
    obj_fade_iters: int = 1500
    # (pause before grasp, pause before release) in frames: extra plank clips with different contact timing.
    grasp_dwell_variants: tuple[tuple[int, int], ...] = ((25, 50), (50, 25))
    verify: bool = False


@dataclass(kw_only=True)
class G1AcpArxStage2NablaRunnerCfg(G1AcpDepthStage2NablaRunnerCfg):
    """Stage 2 ARX Nabla runner cfg inheriting ``G1AcpDepthStage2NablaRunnerCfg``."""

    experiment_name: str = "g1AcpArxStage2NablaV1"
    run_name: str = field(default_factory=lambda: _default_run_name("arx_nabla_s2"))
    max_iterations: int = 10000
    save_interval: int = 500
    eval_interval: int = 500
    log_interval: int = 25
    islands: bool = True
    use_compile: bool = True
    use_bf16: bool = True
    horizon: int = 16
    dr_scale: float = 1.0
    obs_noise_scale: float = 0.5
    action_noise: float = 0.04
    imagine_action_noise: float = 0.04
    pods_step_rms: float = 0.03
    pods_step_floor: float = 0.08
    pods_lr: float = 6e-4
    s2_pretrain_collect_steps: int = 40
    s2_pretrain_steps: int = 1500
    s2_eta_start: float = 0.0
    s2_eta_warmup_iters: int = 1500
    planner_buffer_cap: int = 32_000
    planner_updates_per_iter: int = 3
    planner_grad_accum: int = 2
    planner_min_replay: int = 1000
    hindsight_enabled: bool = True
    return_steepness: float = 8.0
    bridge_clip_weight: float = 2.0
    clip_start_prob: float = 0.20
    verify: bool = False


@dataclass(kw_only=True)
class G1AcpArxStage3NablaRunnerCfg(G1AcpDepthStage3NablaRunnerCfg):
    """Stage 3 ARX Nabla corridor runner cfg inheriting ``G1AcpDepthStage3NablaRunnerCfg``."""

    experiment_name: str = "g1AcpArxStage3NablaV1"
    run_name: str = field(default_factory=lambda: _default_run_name("arx_nabla_s3"))
    max_iterations: int = 4000
    save_interval: int = 500
    log_interval: int = 25
    islands: bool = True
    use_compile: bool = True
    use_bf16: bool = True
    horizon: int = 16
    dr_scale: float = 1.0
    obs_noise_scale: float = 0.5
    free_frac: float = 0.70
    action_blend: float = 0.95
    anchor: float = 0.08
    rate: float = 0.08
    acceleration: float = 0.04
    action_noise: float = 0.025
    imagine_action_noise: float = 0.025
    pods_step_rms: float = 0.025
    collect_steps: int = 4
    max_ep_steps: int = 900
    stall_steps: int = 450
    stage_fractions: tuple[float, float, float, float] = (0.25, 0.40, 0.175, 0.175)
    interaction_start: float = 0.5
    bridge_start: float = 0.5
    verify: bool = False
