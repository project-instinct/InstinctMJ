"""Register the G1 SuperMimic tasks (instinct_rl's ``SuperMimic`` algorithm, ported from InstinctLab)."""

from instinct_mj.tasks.registry import register_instinct_task


def _env_cfg(play: bool):
    from .supermimic_plane_cfg import g1_supermimic_env_cfg

    return g1_supermimic_env_cfg(play=play)


def _supermimic_rl_cfg():
    from .rl_cfg import g1_supermimic_instinct_rl_cfg

    return g1_supermimic_instinct_rl_cfg()


def _ppo_rl_cfg():
    from .rl_cfg import g1_supermimic_ppo_instinct_rl_cfg

    return g1_supermimic_ppo_instinct_rl_cfg()


for _suffix, _rl_cfg in (("", _supermimic_rl_cfg), ("-PPO", _ppo_rl_cfg)):
    register_instinct_task(
        task_id=f"Instinct-SuperMimic{_suffix}-Plane-G1-v0",
        env_cfg_factory=lambda: _env_cfg(play=False),
        play_env_cfg_factory=lambda: _env_cfg(play=True),
        instinct_rl_cfg_factory=_rl_cfg,
    )
    register_instinct_task(
        task_id=f"Instinct-SuperMimic{_suffix}-Plane-G1-Play-v0",
        env_cfg_factory=lambda: _env_cfg(play=True),
        play_env_cfg_factory=lambda: _env_cfg(play=True),
        instinct_rl_cfg_factory=_rl_cfg,
    )
