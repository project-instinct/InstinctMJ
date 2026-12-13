from __future__ import annotations

from collections.abc import Sequence

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.logging import print_info
from mjlab.viewer.debug_visualizer import DebugVisualizer

from instinct_mj.managers import MultiRewardCfg


class InstinctRlEnv(ManagerBasedRlEnv):
    """This class adds additional logging mechanism on sensors to get more
    comprehensive running statistics.
    """

    def __init__(
        self,
        cfg,
        device: str,
        render_mode: str | None = None,
        **kwargs,
    ) -> None:
        self._instinct_body_lin_acc_cache: dict[str, dict[str, object]] = {}
        super().__init__(cfg, device=device, render_mode=render_mode, **kwargs)

    def _create_scene(self, device: str):
        # Use InstinctScene so terrain cfg.class_type is honored (e.g. hacked_generator importer).
        return self.cfg.scene_class_type(self.cfg.scene, device=device)

    def load_managers(self) -> None:
        """Extend mjlab manager loading with InstinctLab multi-reward routing."""
        if isinstance(self.cfg.rewards, MultiRewardCfg):
            reward_group_cfg = self.cfg.rewards
            self.cfg.rewards = {}

        super().load_managers()

        if "reward_group_cfg" in locals():
            self.cfg.rewards = reward_group_cfg
            self.reward_manager = self.cfg.multi_reward_manager_class_type(
                self.cfg.rewards,
                self,
                scale_by_dt=self.cfg.scale_rewards_by_dt,
            )
            print_info(f"[INFO] {self.reward_manager}")

        self.monitor_manager = self.cfg.monitor_manager_class_type(self.cfg.monitors, self)
        print_info(f"[INFO] Monitor Manager: {self.monitor_manager}")

        if getattr(self.cfg, "refresh_kinematics_before_rewards", False):
            # terminations are the first thing ``step`` computes after the physics substeps, rewards follow them
            compute_terminations = self.termination_manager.compute

            def _compute_terminations_on_fresh_kinematics(*args, **kwargs):
                self.sim.refresh_kinematics()
                return compute_terminations(*args, **kwargs)

            self.termination_manager.compute = _compute_terminations_on_fresh_kinematics

    def setup_manager_visualizers(self) -> None:
        super().setup_manager_visualizers()
        self.manager_visualizers["monitor_manager"] = self.monitor_manager

    def step(self, action: torch.Tensor):
        # ``final_obs`` belongs to this step only (``self.extras`` persists across steps)
        self.extras.pop("final_obs", None)
        self._final_obs = None
        self._collect_final_obs = bool(getattr(self.cfg, "compute_final_obs", False))
        try:
            obs, reward, terminated, truncated, extras = super().step(action)
        finally:
            self._collect_final_obs = False
        if self._final_obs is not None:
            extras["final_obs"] = self._final_obs
            self._final_obs = None
        monitor_infos = self.monitor_manager.update(dt=self.step_dt)
        extras.setdefault("step", {})
        extras["step"].update(monitor_infos)
        return obs, reward, terminated, truncated, extras

    def update_visualizers(self, visualizer: DebugVisualizer) -> None:
        super().update_visualizers(visualizer)
        terrain = self.scene.terrain
        if terrain is not None:
            terrain.debug_vis(visualizer)

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        if isinstance(env_ids, Sequence):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.int64)
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.int64)

        if getattr(self, "_collect_final_obs", False):
            self._final_obs = self._compute_final_obs()

        monitor_infos = self.monitor_manager.reset(env_ids, is_episode=True)

        super()._reset_idx(env_ids)

        self.extras["log"] = self.extras.get("log", {})
        self.extras["log"].update(monitor_infos)

    def _compute_final_obs(self) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """Observations of every env on the terminal state of this step, before the auto-reset (``cfg.compute_final_obs``).

        The derived quantities (link poses / velocities) lag ``qpos`` / ``qvel`` by the last physics substep until the forward
        call after the reset block, so they are refreshed first: the terminal state is then the same kind of state the step
        reports for the envs that keep running. The history buffers are not advanced.
        """
        self.sim.refresh_kinematics()
        om = self.observation_manager
        groups = self.cfg.final_obs_groups or tuple(om.active_terms)
        out = {}
        for group in groups:
            obs = om.compute_group(group, update_history=False)
            out[group] = {k: v.clone() for k, v in obs.items()} if isinstance(obs, dict) else obs.clone()
        return out

    """
  Properties.
  """

    @property
    def num_rewards(self) -> int:
        return getattr(self.reward_manager, "num_rewards", 1)

    @property
    def body_lin_acc_cache(self) -> dict[str, dict[str, object]]:
        """Get the per-entity body linear acceleration cache."""
        return self._instinct_body_lin_acc_cache
