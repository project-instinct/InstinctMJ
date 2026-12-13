"""Instinct-RL configuration for the G1 SuperMimic task (ported from InstinctLab).

* ``g1_supermimic_instinct_rl_cfg``: instinct_rl's ``SuperMimic`` algorithm (stock ``OnPolicyRunner``). ``algorithm.inputs``
  names the provider of the task's ``ImaginationInterface``, built by the runner once the env exists.
* ``g1_supermimic_ppo_instinct_rl_cfg``: the paper's PPO-Sim baseline (Sec. 4.1) -- the same env and networks, BeyondMimic's
  PPO hyperparameters and rollout length.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from instinct_mj.rl import (
    InstinctRlEncoderActorCriticCfg,
    InstinctRlMlpCfg,
    InstinctRlOnPolicyRunnerCfg,
    InstinctRlSuperMimicAlgorithmCfg,
    InstinctRlSuperMimicRunnerCfg,
)
from instinct_mj.tasks.config.rl_utils import default_policy_critic_normalizers
from instinct_mj.tasks.shadowing.beyondmimic.config.g1.rl_cfg import _beyondmimic_algorithm_cfg

IMAGINATION_PROVIDER = "instinct_mj.tasks.shadowing.supermimic.supermimic_provider:build_imagination"


@dataclass(kw_only=True)
class MotionEncoderCfg(InstinctRlMlpCfg):
    """Paper Table A.4: motion encoder, MLP (2048, 1024, 512, 256) over the K = 10 future reference frames, to a 32-d latent
    bounded by tanh. The decoder sees the latent in place of the raw reference terms."""

    component_names: list = field(
        default_factory=lambda: ["joint_pos_ref", "joint_vel_ref", "position_ref", "rotation_ref"]
    )
    hidden_sizes: list = field(default_factory=lambda: [2048, 1024, 512, 256])
    output_size: int = 32
    nonlinearity: str = "ELU"
    output_nonlinearity: str = "Tanh"
    takeout_input_components: bool = True


@dataclass(kw_only=True)
class SuperMimicEncoderConfigs:
    motion: object = field(default_factory=MotionEncoderCfg)


@dataclass(kw_only=True)
class SuperMimicPolicyCfg(InstinctRlEncoderActorCriticCfg):
    """Paper Table A.4: policy = motion encoder -> decoder MLP (2048, 1024, 512, 256) over the latent and the proprioceptive
    history; critic = MLP (256, 128) over state, goal and simulation context (the ``critic`` group)."""

    init_noise_std: float = 1.0
    encoder_configs: object = field(default_factory=SuperMimicEncoderConfigs)
    critic_encoder_configs: object = None
    actor_hidden_dims: list = field(default_factory=lambda: [2048, 1024, 512, 256])
    critic_hidden_dims: list = field(default_factory=lambda: [256, 128])
    activation: str = "elu"


def _gpu_tag() -> str:
    return f"_GPU{os.environ.get('CUDA_VISIBLE_DEVICES')}" if "CUDA_VISIBLE_DEVICES" in os.environ else ""


def g1_supermimic_instinct_rl_cfg() -> InstinctRlSuperMimicRunnerCfg:
    return InstinctRlSuperMimicRunnerCfg(
        policy=SuperMimicPolicyCfg(),
        algorithm=InstinctRlSuperMimicAlgorithmCfg(inputs={"imagination": IMAGINATION_PROVIDER}),
        normalizers=default_policy_critic_normalizers(),
        num_steps_per_env=5,
        max_iterations=30000,
        # checkpoints hold networks + optimizers (~225 MB); the replay is kept once in ``replay_latest.pt``
        save_interval=1000,
        log_interval=10,
        experiment_name="g1_supermimic",
        run_name=_gpu_tag(),
    )


def g1_supermimic_ppo_instinct_rl_cfg() -> InstinctRlOnPolicyRunnerCfg:
    return InstinctRlOnPolicyRunnerCfg(
        policy=SuperMimicPolicyCfg(),
        algorithm=_beyondmimic_algorithm_cfg(),
        normalizers=default_policy_critic_normalizers(),
        num_steps_per_env=24,  # BeyondMimic
        max_iterations=30000,
        save_interval=250,
        log_interval=10,
        experiment_name="g1_supermimic_ppo",
        run_name=_gpu_tag(),
    )
