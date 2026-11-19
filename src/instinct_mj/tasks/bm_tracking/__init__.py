"""Register the ACP-terrain BeyondMimic task."""

from instinct_mj.tasks.registry import register_instinct_task

from .config import make_env_cfg, make_play_cfg, make_runner_cfg

TASK_ID = "Instinct-BM-Track-Terrain-G1"

register_instinct_task(
    TASK_ID,
    env_cfg_factory=make_env_cfg,
    play_env_cfg_factory=make_play_cfg,
    instinct_rl_cfg_factory=make_runner_cfg,
    env_entry_point="instinct_mj.tasks.bm_tracking.env:TerrainTrackingEnv",
    vecenv_entry_point="mjlab.rl:RslRlVecEnvWrapper",
    runner_entry_point="instinct_mj.tasks.bm_tracking.runner:MultiMotionRunner",
)
