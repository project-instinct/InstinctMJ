"""Optional trajectory feed-forward for BeyondMimic's joint-position policy."""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg


@dataclass(kw_only=True)
class ReferenceJointPositionActionCfg(JointPositionActionCfg):
    use_default_offset: bool = False

    def build(self, env):
        return ReferenceJointPositionAction(self, env)


class ReferenceJointPositionAction(JointPositionAction):
    def process_actions(self, actions):
        super().process_actions(actions)
        motion = self._env.command_manager.get_term("motion")
        next_frame = (motion.time_steps + 1).minimum(motion.last_frame)
        nominal = motion.motion.joint_pos[next_frame][:, self.target_ids]
        self._processed_actions += nominal
