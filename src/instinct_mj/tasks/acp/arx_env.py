"""Lightweight env wrapper for registered ARX Dynamic Interactive ACP Nabla tasks.

Holds the inherited ``G1AcpArx*V1EnvCfg`` (single source of truth for Table S2 DR,
reset pose/vel/joint randomization, odometry drift, and dataset path) without
allocating an unused static-terrain MJWarp scene, since ARX training runs native
multi-tree NablaEngine physics (``islands=True``) + dual depth cameras.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch


class AcpArxEnv:
    """Minimal InstinctRlEnv-compatible carrier for ``ACPNablaArxRunner`` / ``ACPStage3NablaArxRunner``."""

    def __init__(self, cfg, device: str = "cuda:0", render_mode: str | None = None):
        if render_mode is not None:
            raise NotImplementedError(
                f"AcpArxEnv does not support render_mode={render_mode!r} (video/viewer rendering uses standalone MuJoCo eval scripts)."
            )
        self.cfg = cfg
        self.device = device
        self.render_mode = render_mode
        self.num_envs = int(cfg.scene.num_envs)
        self.num_actions = 31  # 29 G1 joints + 2 ARX X5 gripper apertures
        self.unwrapped = self
        self.sim = SimpleNamespace(device=device)
        self.observation_manager = SimpleNamespace(
            group_obs_dim={"policy": (611,), "critic": (720,)}
        )

    def get_observations(self):
        return {
            "policy": torch.zeros((self.num_envs, 611), device=self.device),
            "critic": torch.zeros((self.num_envs, 720), device=self.device),
        }

    def close(self) -> None:
        pass


class AcpArxVecEnvWrapper:
    """Pass-through VecEnv wrapper matching ``train.py``'s ``load_vecenv_cls`` contract."""

    def __init__(self, env: AcpArxEnv, policy_group: str = "policy", critic_group: str = "critic", **_kwargs):
        self.env = env
        self.unwrapped = env
        self.num_envs = env.num_envs
        self.num_actions = env.num_actions
        self.device = env.device
        self.policy_group = policy_group
        self.critic_group = critic_group

    def close(self) -> None:
        self.env.close()
