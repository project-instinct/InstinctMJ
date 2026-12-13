"""Configuration for the G1 robot in the SuperMimic task (ported from InstinctLab).

SuperMimic (arXiv:2610.28480v1) trains a motion-tracking policy by backpropagating through a learned world model, so the task
provides three things beyond a normal tracking task:

* the reference motion stack (LAFAN1, InstinctLab npz),
* a **world-model state layout** (the ``wm_state``, ``ref_cursor`` and ``sim_context`` observation groups) whose term names
  *are* the world-model state component names, and
* a provider for the algorithm's differentiable view of the MDP (``supermimic_provider.py``), named by the agent config and
  resolved by instinct_rl's ``OnPolicyRunner`` once the env exists.

The env is the BeyondMimic G1 plane task (``g1_beyondmimic_plane_env_cfg``) with the paper's changes applied on top, so the
tracking terms, action scaling and the rest of the MDP are shared instead of duplicated.

Data: ``~/Datasets/UbisoftLAFAN1_GMR_g1_29dof_torsoBase_retargetted_instinctnpz`` (InstinctLab's default) -- LAFAN1
retargeted to the G1 with ``torso_link`` as the base, the root link of ``G1_29DOF_TORSOBASE_POPSICLE_CFG``. Training uses
the paper's 40 clips (2.45 h) listed in ``lafan1_paper_40clips.yaml``. Override with ``--env.dataset <dir>`` and
``--env.motion-selection <yaml>`` (``None`` loads every clip of the folder).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from typing import Literal

import mjlab.envs.mdp as mdp
from mjlab.managers import EventTermCfg, ObservationGroupCfg
from mjlab.managers import ObservationTermCfg as ObsTermCfg
from mjlab.managers import SceneEntityCfg
from mjlab.utils.noise import UniformNoiseCfg

import instinct_mj.envs.mdp as instinct_mdp
import instinct_mj.tasks.shadowing.beyondmimic.beyondmimic_env_cfg as beyondmimic_cfg
from instinct_mj.managers import MultiRewardCfg
from instinct_mj.motion_reference.motion_reference_cfg import MotionReferenceManagerCfg
from instinct_mj.tasks.shadowing.beyondmimic.config.g1.beyondmimic_plane_cfg import g1_beyondmimic_plane_env_cfg
from instinct_mj.tasks.shadowing.supermimic.config.g1.supermimic_rewards_cfg import (
    make_supermimic_rewards,
    make_supermimic_terminations,
)

LAFAN1_G1_PATH = "~/Datasets/UbisoftLAFAN1_GMR_g1_29dof_torsoBase_retargetted_instinctnpz"
#: The paper's 40 LAFAN1 clips (Fig. 4), as file names inside ``LAFAN1_G1_PATH``.
LAFAN1_PAPER_SELECTION = os.path.join(os.path.dirname(__file__), "lafan1_paper_40clips.yaml")
MOTION_NAME = "Lafan1"

#: Paper App. A: the goal encoder sees a K = 10 future reference sequence.
SUPER_MIMIC_GOAL_WINDOW = 10

#: Paper Table A.1: the policy sees the last 10 proprioceptive observations.
SUPER_MIMIC_OBS_HISTORY = 10

#: Terms of the policy group that carry observation history: exactly the proprioceptive observation of Table A.1. Deliberately
#: *not* the four reference terms: those already span the K = 10 future window.
SUPER_MIMIC_HISTORY_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "last_action")

SUPER_MIMIC_DESIGNS = ("paper", "beyondmimic")

#: World-model groups added to the observation dict (consumed by the algorithm, not by the policy).
WM_GROUPS = ("wm_state", "ref_cursor", "sim_context")


def _robot(**kwargs) -> SceneEntityCfg:
    return SceneEntityCfg("robot", **kwargs)


def _sim_context_terms() -> dict[str, ObsTermCfg]:
    """The randomized simulation parameters the dynamics model (and the critic) is conditioned on (paper Sec. 3.2).

    These read the values the randomization events realized. ``base_com`` must select the body whose CoM the parent task
    randomizes (``base_com`` event, ``torso_link``); a never-randomized body would give a constant.
    """
    return {
        "friction": ObsTermCfg(func=instinct_mdp.rigid_body_friction, params={"asset_cfg": _robot()}),
        "base_com": ObsTermCfg(
            func=instinct_mdp.rigid_body_com,
            params={"asset_cfg": _robot(body_names=("torso_link",), preserve_order=True)},
        ),
        "joint_offset": ObsTermCfg(func=instinct_mdp.joint_calibration_offset, params={"asset_cfg": _robot()}),
    }


def make_supermimic_wm_groups(tracked_bodies: list[str]) -> dict[str, ObservationGroupCfg]:
    """Observation groups the SuperMimic algorithm consumes beyond ``policy`` / ``critic``.

    ``concatenate_terms`` is False so each term keeps its own shape (``body_link_pos_w`` stays (num_links, 3)), which is
    what the reward cores index. Corruption is off: these values train the dynamics model and must not carry sensor noise.
    The joint terms are in the articulation order, which is also the policy / reference order in InstinctMJ.
    """

    def bodies() -> SceneEntityCfg:
        # a fresh selector per term: scene-entity resolution mutates the cfg it is given
        return _robot(body_names=list(tracked_bodies), preserve_order=True)

    wm_state = {
        # world frame (env origin not subtracted), to match ``body_link_pos_w`` and the reward / reference terms
        "root_pos_w": ObsTermCfg(func=instinct_mdp.body_root_pos_w, params={"asset_cfg": _robot()}),
        "root_quat_w": ObsTermCfg(func=instinct_mdp.body_root_quat_w, params={"asset_cfg": _robot()}),
        "root_lin_vel_w": ObsTermCfg(func=instinct_mdp.body_root_lin_vel_w, params={"asset_cfg": _robot()}),
        "root_ang_vel_w": ObsTermCfg(func=instinct_mdp.body_root_ang_vel_w, params={"asset_cfg": _robot()}),
        "joint_pos": ObsTermCfg(func=instinct_mdp.joint_pos_abs, params={"asset_cfg": _robot()}),
        "joint_vel": ObsTermCfg(func=instinct_mdp.joint_vel_abs, params={"asset_cfg": _robot()}),
        "body_link_pos_w": ObsTermCfg(func=instinct_mdp.body_link_pos_w, params={"asset_cfg": bodies()}),
        "body_link_quat_w": ObsTermCfg(func=instinct_mdp.body_link_quat_w, params={"asset_cfg": bodies()}),
        "body_link_lin_vel_w": ObsTermCfg(func=instinct_mdp.body_link_lin_vel_w, params={"asset_cfg": bodies()}),
        "body_link_ang_vel_w": ObsTermCfg(func=instinct_mdp.body_link_ang_vel_w, params={"asset_cfg": bodies()}),
    }
    # Which clip and time each transition was tracking, so a rollout seeded from a replayed state reads the reference that
    # state was actually tracking (paper Sec. 3.3).
    ref_cursor = {
        "ref_cursor": ObsTermCfg(
            func=instinct_mdp.reference_cursor, params={"asset_cfg": SceneEntityCfg("motion_reference")}
        ),
    }
    return {
        name: ObservationGroupCfg(terms=terms, enable_corruption=False, concatenate_terms=False)
        for name, terms in (("wm_state", wm_state), ("ref_cursor", ref_cursor), ("sim_context", _sim_context_terms()))
    }


def _apply_paper_observations(observations: dict[str, ObservationGroupCfg]) -> None:
    """Paper Table A.1 (policy) and Eq. 2-3 (critic) on top of the BeyondMimic groups."""
    policy = observations["policy"].terms
    # Proprioception is joint positions, joint velocities, base angular velocity, projected gravity and the previous action;
    # BeyondMimic's base linear velocity is not part of it, projected gravity is added with its listed noise. The goal is read
    # from the reference motion, so BeyondMimic's noise on the reference position / rotation commands is dropped.
    new_policy: dict[str, ObsTermCfg] = {}
    for name, term in policy.items():
        if name == "base_lin_vel":
            continue
        if name in ("position_ref", "rotation_ref"):
            term.noise = None
        new_policy[name] = term
        if name == "base_ang_vel":
            new_policy["projected_gravity"] = ObsTermCfg(
                func=mdp.projected_gravity, noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05)
            )
    # Table A.1 proprioceptive history. ``flatten_history_dim`` (default) makes each term report ``history * dim`` with the
    # newest frame last; the imagination reproduces exactly this.
    for name in SUPER_MIMIC_HISTORY_TERMS:
        new_policy[name].history_length = SUPER_MIMIC_OBS_HISTORY
    observations["policy"].terms = new_policy

    # The critic is V(s, g, xi): world-model state, goal and sim context, no action. With ``last_action`` the bootstrap V(s_H)
    # would pass a gradient straight into a_{H-1} along an input the critic only ever saw on-policy.
    critic = observations["critic"].terms
    critic.pop("last_action", None)
    critic.update(_sim_context_terms())


def _apply_supermimic(cfg: beyondmimic_cfg.BeyondMimicEnvCfg, *, play: bool) -> None:
    """Turn the BeyondMimic G1 plane cfg into the SuperMimic one (everything that does not depend on tyro-overridable fields)."""
    motion_ref: MotionReferenceManagerCfg = next(
        s for s in cfg.scene.sensors if isinstance(s, MotionReferenceManagerCfg)
    )
    # Goal encoder: K = 10 future reference frames t, t+1, ..., t+9 at 0.02 s (App. A, "Goal").
    motion_ref.frame_interval_s = 0.02
    motion_ref.update_period = 0.02
    motion_ref.num_frames = SUPER_MIMIC_GOAL_WINDOW
    motion_ref.data_start_from = "current_time"
    (old_name,) = motion_ref.motion_buffers.keys()
    motion = motion_ref.motion_buffers.pop(old_name)
    motion_ref.motion_buffers[MOTION_NAME] = motion
    motion.motion_bin_length_s = None if play else 1.0  # paper App. D.1: 1 s bins for return-based reset sampling
    # resets draw (clip, bin) pairs from one distribution over every bin of the library
    motion.env_starting_stub_sampling_strategy = "independent" if play else "concat_motion_bins"

    _apply_paper_observations(cfg.observations)
    cfg.observations.update(make_supermimic_wm_groups(list(motion_ref.link_of_interests)))

    # The env resets a finished episode inside ``step``; the world model must also learn the steps that end episodes, so the
    # pre-reset observations are reported (``infos["final_observations"]``).
    cfg.compute_final_obs = True
    # The imagined reward is computed on the observed (refreshed) state; evaluate the env's on the same state.
    cfg.refresh_kinematics_before_rewards = True

    # Paper App. D.1: return-based reset sampling over 1 s bins replaces BeyondMimic's failure-count adaptive sampling.
    cfg.curriculum["beyond_adaptive_sampling"] = None
    cfg.events["bin_fail_counter_smoothing"] = None
    step_dt = cfg.sim.mujoco.timestep * cfg.decimation
    cfg.events["return_based_reset_sampling"] = (
        None
        if play
        else EventTermCfg(
            func=instinct_mdp.return_based_reset_sampling,
            mode="step",
            params={
                "reference_name": "motion_reference",
                "gamma": 0.99,
                # positive tracking weights (4 x 1 + 2 x 0.5) times the control interval
                "max_step_reward": 5.0 * step_dt,
            },
        )
    )
    # Paper App. A: BeyondMimic's root-velocity pushes are omitted -- they inject state discontinuities the deterministic world
    # model cannot capture. Table A.3: friction mu ~ U[0.3, 1.2].
    cfg.events["push_robot"] = None
    cfg.events["physics_material"].params["static_friction_range"] = (0.3, 1.2)
    cfg.events["physics_material"].params["dynamic_friction_range"] = (0.3, 1.2)
    if play:
        cfg.observations["policy"].enable_corruption = False


@dataclass(kw_only=True)
class G1SuperMimicEnvCfg(beyondmimic_cfg.BeyondMimicEnvCfg):
    """G1 SuperMimic environment: the BeyondMimic tracking task on LAFAN1 with the paper's MDP.

    ``super_mimic_design`` selects the reward / termination sets:

    * ``"paper"`` (default) -- SuperMimic's own (App. A): eight reward terms, no self-collision penalty, joint limit at -2,
      no end-effector termination.
    * ``"beyondmimic"`` -- the parent task's sets unchanged, for A/B comparison.

    Build it with ``g1_supermimic_env_cfg``. ``__post_init__`` only applies the tyro-overridable fields and is idempotent (tyro
    reconstructs the dataclass from the defaults after applying the CLI overrides).
    """

    super_mimic_design: Literal["paper", "beyondmimic"] = "paper"
    dataset: str = LAFAN1_G1_PATH
    """Motion folder (InstinctLab npz)."""
    motion_selection: str | None = LAFAN1_PAPER_SELECTION
    """YAML with ``selected_files`` relative to ``dataset``; None loads every clip of the folder."""
    play: bool = False

    def __post_init__(self):
        super().__post_init__()
        # LAFAN1 includes acrobatic clips (falls, rolls) whose contact count overflows BeyondMimic's budgets.
        if self.play:
            self.sim.nconmax = None
            self.sim.njmax = None
            self.sim.contact_sensor_maxmatch = 500
        else:
            self.sim.nconmax = 256
            self.sim.njmax = 1024
            self.sim.nccdmax = 100
        for sensor in self.scene.sensors:
            if isinstance(sensor, MotionReferenceManagerCfg):
                motion = sensor.motion_buffers[MOTION_NAME]
                motion.path = os.path.expanduser(self.dataset)
                motion.filtered_motion_selection_filepath = self.motion_selection
        if self.super_mimic_design == "paper":
            self.rewards = MultiRewardCfg({"rewards": make_supermimic_rewards()})
            self.terminations = make_supermimic_terminations()
        else:
            self.rewards = MultiRewardCfg({"rewards": beyondmimic_cfg.make_beyondmimic_rewards()})
            self.terminations = beyondmimic_cfg.make_beyondmimic_terminations()
        if self.play:
            for term in self.terminations.values():
                if "print_reason" in term.params:
                    term.params["print_reason"] = True
            self.episode_length_s = 6000.0
        self.run_name = f"G1SuperMimic_{MOTION_NAME}_{self.super_mimic_design}"


def g1_supermimic_env_cfg(*, play: bool = False) -> G1SuperMimicEnvCfg:
    base = g1_beyondmimic_plane_env_cfg(play=play)
    _apply_supermimic(base, play=play)
    base_fields = {f.name: getattr(base, f.name) for f in fields(base) if f.init}
    return G1SuperMimicEnvCfg(**base_fields, play=play)
