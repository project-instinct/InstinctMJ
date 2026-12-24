"""Register Instinct Mj ACP G1 tasks."""

from instinct_mj.rl.acp.layout import ARTICULATED_WRISTS
from instinct_mj.tasks.acp.env import ACP_ENV_ENTRY_POINT
from instinct_mj.tasks.registry import register_instinct_task

# Joint order of the deploy policy (authors' g1_rsl_cpp, REPORT.md section 3.4) of the 23 controlled joints. The env keeps
# the MJCF joint order (``waist_*`` first, then legs, then arms); the ONNX export remaps with this list.
DEPLOY_POLICY_JOINT_ORDER = tuple(
    f"{name}_joint"
    for name in (
        "left_hip_pitch",
        "right_hip_pitch",
        "waist_yaw",
        "left_hip_roll",
        "right_hip_roll",
        "waist_roll",
        "left_hip_yaw",
        "right_hip_yaw",
        "waist_pitch",
        "left_knee",
        "right_knee",
        "left_shoulder_pitch",
        "right_shoulder_pitch",
        "left_ankle_pitch",
        "right_ankle_pitch",
        "left_shoulder_roll",
        "right_shoulder_roll",
        "left_ankle_roll",
        "right_ankle_roll",
        "left_shoulder_yaw",
        "right_shoulder_yaw",
        "left_elbow",
        "right_elbow",
    )
)
if ARTICULATED_WRISTS:
    DEPLOY_POLICY_JOINT_ORDER += tuple(
        f"{side}_wrist_{axis}_joint" for axis in ("roll", "pitch", "yaw") for side in ("left", "right")
    )

# The ACP tracker is trained with SuperMimic (``*-G1-v1``) or NablaEngine differentiable physics (``*-Nabla-G1-v1``).
ACP_RUNNER_ENTRY_POINT = "instinct_mj.rl.acp.runner:ACPRunner"
# Stage 3: reference tracking + goal reaching on the procedural terrains, dual-critic SuperMimic runner.
ACP_STAGE3_RUNNER_ENTRY_POINT = "instinct_mj.rl.acp.stage3_runner:ACPStage3Runner"
# NablaEngine exact differentiable physics runners (Stage 1 / Stage 2 and Stage 3).
ACP_NABLA_RUNNER_ENTRY_POINT = "instinct_mj.rl.acp.nabla_runner:ACPNablaRunner"
ACP_STAGE3_NABLA_RUNNER_ENTRY_POINT = "instinct_mj.rl.acp.nabla_runner:ACPStage3NablaRunner"
ACP_STAGE3_PPO_RUNNER_ENTRY_POINT = "instinct_mj.rl.acp.stage3_ppo_runner:ACPStage3PPORunner"


def g1_acp_track_instinct_rl_cfg():
    from .rl_cfg import g1_acp_track_instinct_rl_cfg as _cfg

    return _cfg()


def g1_acp_stage2_instinct_rl_cfg():
    from .rl_cfg import g1_acp_stage2_instinct_rl_cfg as _cfg

    return _cfg()


def g1_acp_stage3_instinct_rl_cfg():
    from .rl_stage3_cfg import g1_acp_stage3_instinct_rl_cfg as _cfg

    return _cfg()


def g1_acp_depth_track_instinct_rl_cfg():
    from .rl_cfg import g1_acp_depth_track_instinct_rl_cfg as _cfg

    return _cfg()


def g1_acp_depth_stage2_instinct_rl_cfg():
    from .rl_cfg import g1_acp_depth_stage2_instinct_rl_cfg as _cfg

    return _cfg()


def g1_acp_depth_stage3_instinct_rl_cfg():
    from .rl_stage3_cfg import g1_acp_depth_stage3_instinct_rl_cfg as _cfg

    return _cfg()


def _acp_track_env_cfg():
    from .acp_tracking_cfg import G1AcpTrackV1EnvCfg

    return G1AcpTrackV1EnvCfg()


def _acp_track_play_env_cfg():
    from .acp_tracking_cfg import G1AcpTrackV1EnvCfg_PLAY

    return G1AcpTrackV1EnvCfg_PLAY()


def _acp_stage2_env_cfg():
    from .acp_tracking_cfg import G1AcpStage2V1EnvCfg

    return G1AcpStage2V1EnvCfg()


def _acp_stage3_env_cfg():
    from .acp_stage3_cfg import G1AcpStage3V1EnvCfg

    return G1AcpStage3V1EnvCfg()


def _acp_stage3_play_env_cfg():
    from .acp_stage3_cfg import G1AcpStage3V1EnvCfg_PLAY

    return G1AcpStage3V1EnvCfg_PLAY()


def _acp_depth_track_env_cfg():
    from .acp_tracking_cfg import G1AcpDepthTrackV1EnvCfg

    return G1AcpDepthTrackV1EnvCfg()


def _acp_depth_track_play_env_cfg():
    from .acp_tracking_cfg import G1AcpDepthTrackV1EnvCfg_PLAY

    return G1AcpDepthTrackV1EnvCfg_PLAY()


def _acp_depth_stage2_env_cfg():
    from .acp_tracking_cfg import G1AcpDepthStage2V1EnvCfg

    return G1AcpDepthStage2V1EnvCfg()


def _acp_depth_stage3_env_cfg():
    from .acp_stage3_cfg import G1AcpDepthStage3V1EnvCfg

    return G1AcpDepthStage3V1EnvCfg()


def _acp_depth_stage3_play_env_cfg():
    from .acp_stage3_cfg import G1AcpDepthStage3V1EnvCfg_PLAY

    return G1AcpDepthStage3V1EnvCfg_PLAY()


def _acp_depth_arena_stage3_env_cfg():
    from .acp_stage3_cfg import G1AcpDepthArenaStage3V1EnvCfg

    return G1AcpDepthArenaStage3V1EnvCfg()


def _acp_depth_arena_stage3_play_env_cfg():
    from .acp_stage3_cfg import G1AcpDepthArenaStage3V1EnvCfg_PLAY

    return G1AcpDepthArenaStage3V1EnvCfg_PLAY()


def _acp_depth_arena_stage3_ppo_env_cfg():
    from .acp_stage3_cfg import G1AcpDepthArenaStage3PpoV1EnvCfg

    return G1AcpDepthArenaStage3PpoV1EnvCfg()


def g1_acp_depth_arena_stage3_ppo_instinct_rl_cfg():
    from .rl_stage3_cfg import g1_acp_depth_arena_stage3_ppo_instinct_rl_cfg as _cfg

    return _cfg()


# Stage 1: the tracker follows the reference contact targets.
register_instinct_task(
    task_id="Instinct-ACP-Track-G1-v1",
    env_cfg_factory=_acp_track_env_cfg,
    play_env_cfg_factory=_acp_track_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_track_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Track-G1-Play-v1",
    env_cfg_factory=_acp_track_play_env_cfg,
    play_env_cfg_factory=_acp_track_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_track_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_RUNNER_ENTRY_POINT,
)

# Stage 2: the tracker follows the planner's contact commands (eta schedules), the planner trains on hindsight labels.
register_instinct_task(
    task_id="Instinct-ACP-Stage2-G1-v1",
    env_cfg_factory=_acp_stage2_env_cfg,
    play_env_cfg_factory=_acp_track_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_stage2_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_RUNNER_ENTRY_POINT,
)

# Stage 3: reference tracking + goal reaching on the procedural terrains.
register_instinct_task(
    task_id="Instinct-ACP-Stage3-G1-v1",
    env_cfg_factory=_acp_stage3_env_cfg,
    play_env_cfg_factory=_acp_stage3_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_stage3_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Stage3-G1-Play-v1",
    env_cfg_factory=_acp_stage3_play_env_cfg,
    play_env_cfg_factory=_acp_stage3_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_stage3_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_RUNNER_ENTRY_POINT,
)

# Depth-enabled variants (tracker_perception="depth": 30 x 20 depth history replacing the 9 x 7 heightmap; override with --env.tracker-perception heightmap|depth).
register_instinct_task(
    task_id="Instinct-ACP-Depth-Track-G1-v1",
    env_cfg_factory=_acp_depth_track_env_cfg,
    play_env_cfg_factory=_acp_depth_track_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_depth_track_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Depth-Track-G1-Play-v1",
    env_cfg_factory=_acp_depth_track_play_env_cfg,
    play_env_cfg_factory=_acp_depth_track_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_depth_track_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Depth-Stage2-G1-v1",
    env_cfg_factory=_acp_depth_stage2_env_cfg,
    play_env_cfg_factory=_acp_depth_track_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_depth_stage2_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Depth-Stage3-G1-v1",
    env_cfg_factory=_acp_depth_stage3_env_cfg,
    play_env_cfg_factory=_acp_depth_stage3_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_depth_stage3_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Depth-Stage3-G1-Play-v1",
    env_cfg_factory=_acp_depth_stage3_play_env_cfg,
    play_env_cfg_factory=_acp_depth_stage3_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_depth_stage3_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_RUNNER_ENTRY_POINT,
)


# ---- NablaEngine exact differentiable physics tasks (all 3 ACP stages, heightmap + depth) ----
def g1_acp_track_nabla_instinct_rl_cfg():
    from .rl_cfg import g1_acp_track_nabla_instinct_rl_cfg as _cfg

    return _cfg()


def g1_acp_stage2_nabla_instinct_rl_cfg():
    from .rl_cfg import g1_acp_stage2_nabla_instinct_rl_cfg as _cfg

    return _cfg()


def g1_acp_stage3_nabla_instinct_rl_cfg():
    from .rl_stage3_cfg import g1_acp_stage3_nabla_instinct_rl_cfg as _cfg

    return _cfg()


def g1_acp_depth_track_nabla_instinct_rl_cfg():
    from .rl_cfg import g1_acp_depth_track_nabla_instinct_rl_cfg as _cfg

    return _cfg()


def g1_acp_depth_stage2_nabla_instinct_rl_cfg():
    from .rl_cfg import g1_acp_depth_stage2_nabla_instinct_rl_cfg as _cfg

    return _cfg()


def g1_acp_depth_stage3_nabla_instinct_rl_cfg():
    from .rl_stage3_cfg import g1_acp_depth_stage3_nabla_instinct_rl_cfg as _cfg

    return _cfg()


register_instinct_task(
    task_id="Instinct-ACP-Track-Nabla-G1-v1",
    env_cfg_factory=_acp_track_env_cfg,
    play_env_cfg_factory=_acp_track_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_track_nabla_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_NABLA_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Track-Nabla-G1-Play-v1",
    env_cfg_factory=_acp_track_play_env_cfg,
    play_env_cfg_factory=_acp_track_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_track_nabla_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_NABLA_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Stage2-Nabla-G1-v1",
    env_cfg_factory=_acp_stage2_env_cfg,
    play_env_cfg_factory=_acp_track_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_stage2_nabla_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_NABLA_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Stage3-Nabla-G1-v1",
    env_cfg_factory=_acp_stage3_env_cfg,
    play_env_cfg_factory=_acp_stage3_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_stage3_nabla_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_NABLA_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Stage3-Nabla-G1-Play-v1",
    env_cfg_factory=_acp_stage3_play_env_cfg,
    play_env_cfg_factory=_acp_stage3_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_stage3_nabla_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_NABLA_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Depth-Track-Nabla-G1-v1",
    env_cfg_factory=_acp_depth_track_env_cfg,
    play_env_cfg_factory=_acp_depth_track_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_depth_track_nabla_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_NABLA_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Depth-Track-Nabla-G1-Play-v1",
    env_cfg_factory=_acp_depth_track_play_env_cfg,
    play_env_cfg_factory=_acp_depth_track_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_depth_track_nabla_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_NABLA_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Depth-Stage2-Nabla-G1-v1",
    env_cfg_factory=_acp_depth_stage2_env_cfg,
    play_env_cfg_factory=_acp_depth_track_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_depth_stage2_nabla_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_NABLA_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Depth-Stage3-Nabla-G1-v1",
    env_cfg_factory=_acp_depth_stage3_env_cfg,
    play_env_cfg_factory=_acp_depth_stage3_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_depth_stage3_nabla_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_NABLA_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Depth-Stage3-Nabla-G1-Play-v1",
    env_cfg_factory=_acp_depth_stage3_play_env_cfg,
    play_env_cfg_factory=_acp_depth_stage3_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_depth_stage3_nabla_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_NABLA_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Depth-Arena-Stage3-Nabla-G1-v1",
    env_cfg_factory=_acp_depth_arena_stage3_env_cfg,
    play_env_cfg_factory=_acp_depth_arena_stage3_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_depth_stage3_nabla_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_NABLA_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Depth-Arena-Stage3-Nabla-G1-Play-v1",
    env_cfg_factory=_acp_depth_arena_stage3_play_env_cfg,
    play_env_cfg_factory=_acp_depth_arena_stage3_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_depth_stage3_nabla_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_NABLA_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Depth-Arena-Stage3-PPO-G1-v1",
    env_cfg_factory=_acp_depth_arena_stage3_ppo_env_cfg,
    play_env_cfg_factory=_acp_depth_arena_stage3_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_depth_arena_stage3_ppo_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_PPO_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-Depth-Arena-Stage3-PPO-G1-Play-v1",
    env_cfg_factory=_acp_depth_arena_stage3_play_env_cfg,
    play_env_cfg_factory=_acp_depth_arena_stage3_play_env_cfg,
    instinct_rl_cfg_factory=g1_acp_depth_arena_stage3_ppo_instinct_rl_cfg,
    env_entry_point=ACP_ENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_PPO_RUNNER_ENTRY_POINT,
)


# ---- ARX 29-DOF + motorized X5 gripper interactive ACP Nabla tasks ----
ARX_ENV_ENTRY_POINT = "instinct_mj.tasks.acp.arx_env:AcpArxEnv"
ARX_VECENV_ENTRY_POINT = "instinct_mj.tasks.acp.arx_env:AcpArxVecEnvWrapper"
ACP_NABLA_ARX_RUNNER_ENTRY_POINT = "instinct_mj.rl.acp.arx_nabla_runner:ACPNablaArxRunner"
ACP_STAGE3_NABLA_ARX_RUNNER_ENTRY_POINT = "instinct_mj.rl.acp.arx_nabla_runner:ACPStage3NablaArxRunner"


def _acp_arx_track_env_cfg():
    from .acp_arx_cfg import G1AcpArxTrackV1EnvCfg

    return G1AcpArxTrackV1EnvCfg()


def _acp_arx_stage2_env_cfg():
    from .acp_arx_cfg import G1AcpArxStage2V1EnvCfg

    return G1AcpArxStage2V1EnvCfg()


def _acp_arx_stage3_env_cfg():
    from .acp_arx_cfg import G1AcpArxStage3V1EnvCfg

    return G1AcpArxStage3V1EnvCfg()


def g1_acp_arx_track_nabla_instinct_rl_cfg():
    from .acp_arx_cfg import G1AcpArxTrackNablaRunnerCfg

    return G1AcpArxTrackNablaRunnerCfg()


def g1_acp_arx_stage2_nabla_instinct_rl_cfg():
    from .acp_arx_cfg import G1AcpArxStage2NablaRunnerCfg

    return G1AcpArxStage2NablaRunnerCfg()


def g1_acp_arx_stage3_nabla_instinct_rl_cfg():
    from .acp_arx_cfg import G1AcpArxStage3NablaRunnerCfg

    return G1AcpArxStage3NablaRunnerCfg()


register_instinct_task(
    task_id="Instinct-ACP-ARX-Track-Nabla-G1-v1",
    env_cfg_factory=_acp_arx_track_env_cfg,
    play_env_cfg_factory=_acp_arx_track_env_cfg,
    instinct_rl_cfg_factory=g1_acp_arx_track_nabla_instinct_rl_cfg,
    env_entry_point=ARX_ENV_ENTRY_POINT,
    vecenv_entry_point=ARX_VECENV_ENTRY_POINT,
    runner_entry_point=ACP_NABLA_ARX_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-ARX-Stage2-Nabla-G1-v1",
    env_cfg_factory=_acp_arx_stage2_env_cfg,
    play_env_cfg_factory=_acp_arx_stage2_env_cfg,
    instinct_rl_cfg_factory=g1_acp_arx_stage2_nabla_instinct_rl_cfg,
    env_entry_point=ARX_ENV_ENTRY_POINT,
    vecenv_entry_point=ARX_VECENV_ENTRY_POINT,
    runner_entry_point=ACP_NABLA_ARX_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-ACP-ARX-Stage3-Nabla-G1-v1",
    env_cfg_factory=_acp_arx_stage3_env_cfg,
    play_env_cfg_factory=_acp_arx_stage3_env_cfg,
    instinct_rl_cfg_factory=g1_acp_arx_stage3_nabla_instinct_rl_cfg,
    env_entry_point=ARX_ENV_ENTRY_POINT,
    vecenv_entry_point=ARX_VECENV_ENTRY_POINT,
    runner_entry_point=ACP_STAGE3_NABLA_ARX_RUNNER_ENTRY_POINT,
)
