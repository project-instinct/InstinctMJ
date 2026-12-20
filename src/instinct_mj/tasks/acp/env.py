"""Environment class of the ACP tasks: ``InstinctRlEnv`` with fresh kinematics for the terminations and rewards."""

from __future__ import annotations

from instinct_mj.envs import InstinctRlEnv

ACP_ENV_ENTRY_POINT = "instinct_mj.tasks.acp.env:AcpRlEnv"


class AcpRlEnv(InstinctRlEnv):
    """``ManagerBasedRlEnv.step`` calls ``sim.forward()`` once, after the reset block and before the observations; the terminations and rewards before it
    read ``xpos`` / ``xquat`` / ``cvel`` that lag ``qpos`` / ``qvel`` by the last physics substep (the last ``mj_step`` computed them from the pre-integration state).
    The ACP rewards and terminations compare body positions and velocities with the reference at the 1 cm / 0.1 m/s level (and the analytic MDP of
    the imagination evaluates them on the exact end state), so the kinematics are refreshed once before the termination manager. No other
    step logic changes (nothing between the physics loop and the terminations writes state; the actuator forces ``qfrc_actuator`` come from the
    control the last substep used, which the refresh keeps)."""

    def __init__(self, cfg, *args, **kwargs):
        if hasattr(cfg, "sync_perception"):
            cfg.sync_perception()
        super().__init__(cfg, *args, **kwargs)

    def load_managers(self) -> None:
        super().load_managers()
        self._collector = None
        self._skip_next_sim_forward = False
        compute = self.termination_manager.compute
        sim_forward = self.sim.forward

        def guarded_forward(*args, **kwargs):
            if self._skip_next_sim_forward:
                self._skip_next_sim_forward = False
                return None
            return sim_forward(*args, **kwargs)

        def compute_with_fresh_kinematics(*args, **kwargs):
            if self._collector is not None:
                self._collector.refresh()
                return compute(*args, **kwargs)
            sim_forward()
            # When auto_reset=False and no step/interval events write sim state between
            # termination_manager.compute() and step()'s post-reset sim.forward(), qpos/qvel
            # are unmodified so the second sim.forward() in ManagerBasedRlEnv.step() is a
            # bit-exact no-op.
            if (
                not self.cfg.auto_reset
                and "step" not in self.event_manager.available_modes
                and "interval" not in self.event_manager.available_modes
            ):
                self._skip_next_sim_forward = True
            return compute(*args, **kwargs)

        self.sim.forward = guarded_forward
        self.termination_manager.compute = compute_with_fresh_kinematics

    def install_collector(self, collector) -> None:
        """Keep the manager step/reset order, including all four delayed actuator writes and history updates."""
        if self._collector is not None or self.cfg.auto_reset:
            raise ValueError("Native ACP collection requires one collector and explicit resets")
        self._collector = collector
        self._can_fuse_substeps = False
        self.sim.step = collector.substep
        self.sim.forward = collector.forward
        self.sim.sense = collector.sense

    def reset(self, *args, **kwargs):
        self._skip_next_sim_forward = False
        return super().reset(*args, **kwargs)
