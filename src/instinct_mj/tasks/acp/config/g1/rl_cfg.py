"""Instinct-RL configuration of the G1 ACP tracking task (SuperMimic ``ACPRunner``)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from instinct_mj.rl import (
    InstinctRlActorCriticCfg,
    InstinctRlConv2dHeadCfg,
    InstinctRlEncoderActorCriticCfg,
    InstinctRlNormalizerCfg,
    InstinctRlOnPolicyRunnerCfg,
)
from instinct_mj.rl.acp.config import ACPRunnerCfg
from instinct_mj.rl.acp.nabla_runner import ACPNablaCfg


def _default_run_name(prefix: str) -> str:
    return prefix + (f"_GPU{os.environ['CUDA_VISIBLE_DEVICES']}" if "CUDA_VISIBLE_DEVICES" in os.environ else "")


@dataclass(kw_only=True)
class AcpDepthEncoderConv2dCfg(InstinctRlConv2dHeadCfg):
    """Compact Conv2d encoder for the tracker's multi-frame 20 x 30 depth stack ``(C, H, W) -> 64``."""

    channels: list = field(default_factory=lambda: [16, 32])
    kernel_sizes: list = field(default_factory=lambda: [3, 3])
    strides: list = field(default_factory=lambda: [2, 2])
    paddings: list = field(default_factory=lambda: [1, 1])
    hidden_sizes: list = field(default_factory=lambda: [128])
    nonlinearity: str = "ELU"
    use_maxpool: bool = False
    output_size: int = 64
    component_names: list = field(default_factory=lambda: ["depth_image"])
    takeout_input_components: bool = True


@dataclass(kw_only=True)
class AcpDepthEncoderConfigs:
    depth_image: object = field(default_factory=AcpDepthEncoderConv2dCfg)


@dataclass(kw_only=True)
class AcpDepthPolicyCfg(InstinctRlEncoderActorCriticCfg):
    init_noise_std: float = 1.0
    actor_hidden_dims: tuple = (512, 256, 128)
    critic_hidden_dims: tuple = (512, 256, 128)
    activation: str = "elu"
    encoder_configs: object = field(default_factory=AcpDepthEncoderConfigs)
    critic_encoder_configs: object | None = None



@dataclass(kw_only=True)
class G1AcpTrackRunnerCfg(InstinctRlOnPolicyRunnerCfg, ACPRunnerCfg):
    """Agent cfg of the ACP tracking task: the actor MLP (512-256-128 ELU on the ``policy`` group, 468 -> 23) and its observation
    normalizer plus the ``ACPRunnerCfg`` hyperparameters (flat, ``--agent.<field>``). The runner's critic is its own network on
    privileged features, so there is no critic normalizer, no PPO algorithm and no ``num_steps_per_env``."""

    policy: InstinctRlActorCriticCfg = field(
        default_factory=lambda: InstinctRlActorCriticCfg(
            class_name="ActorCritic",
            init_noise_std=1.0,
            actor_hidden_dims=(512, 256, 128),
            critic_hidden_dims=(512, 256, 128),
            activation="elu",
        )
    )
    algorithm: None = None
    normalizers: dict = field(default_factory=lambda: {"policy": InstinctRlNormalizerCfg()})
    num_steps_per_env: None = None
    max_iterations: int = 20000
    save_interval: int = 250
    log_interval: int = 10
    profile_phases: bool = True
    experiment_name: str = "g1AcpTrackV1"
    load_run: str | None = None
    policy_observation_group: str = "policy"
    critic_observation_group: str = "critic"

    run_name: str = field(default_factory=lambda: _default_run_name("supermimic"))

    def __post_init__(self):
        self.resume = self.load_run is not None


def g1_acp_track_instinct_rl_cfg() -> G1AcpTrackRunnerCfg:
    return G1AcpTrackRunnerCfg()


@dataclass(kw_only=True)
class G1AcpStage2RunnerCfg(G1AcpTrackRunnerCfg):
    """Stage 2: the tracker follows the contact commands of the planner (paper Eq. 3) while the planner is trained on the hindsight
    labels of the successful episodes. Starts from a Stage 1 checkpoint (``--agent.load-run <abs run dir> --agent.load-checkpoint
    model_<it>.pt``: actor, normalizer, world model, critic, failure head) and counts its iterations from 0."""

    experiment_name: str = "g1AcpStage2V1"
    max_iterations: int = 10000
    contact_source: str = "mixed"
    # ACP-unspecified (the paper gives the form of the schedules, not u_obs / u_rew / N_ann): the planner trains alone for the first 1000
    # iterations (``planner_updates_per_iter`` = 1 optimizer step each) before the tracker sees any of its commands (eta_obs leaves 0); the reward keeps following the
    # reference until 3000, when the tracker has adapted to the planner commands for ~2000 iterations (u_rew > u_obs, Eq. 3); both ramp over
    # the same 4000 iterations, so eta_obs = 1 at iteration 5000 and eta_rew = 1 at 7000. Counted from the start of Stage 2.
    eta_obs_start_iter: int = 1000
    eta_rew_start_iter: int = 3000
    eta_ann_iters: int = 4000
    eta_gate_min_replay: int = 100_000  # the iterations above count from the first iteration with >= 100k hindsight samples (planner has data first)
    train_planner: bool = True
    planner_updates_per_iter: int = 10  # Table S5: ten planner optimizer steps per iteration (was 1: the curated28 planner plateaued at affordance loss 3.0)
    restart_iteration: bool = True
    wm_only_iters: int = 0  # the world model comes from Stage 1

    run_name: str = field(default_factory=lambda: _default_run_name("stage2"))


def g1_acp_stage2_instinct_rl_cfg() -> G1AcpStage2RunnerCfg:
    return G1AcpStage2RunnerCfg()


@dataclass(kw_only=True)
class G1AcpDepthTrackRunnerCfg(G1AcpTrackRunnerCfg):
    """Stage 1 runner cfg with Conv2d depth encoder (``tracker_perception='depth'``)."""

    policy: AcpDepthPolicyCfg = field(default_factory=AcpDepthPolicyCfg)
    wm_amp: str = "bf16"
    experiment_name: str = "g1AcpDepthTrackV1"


def g1_acp_depth_track_instinct_rl_cfg() -> G1AcpDepthTrackRunnerCfg:
    return G1AcpDepthTrackRunnerCfg()


@dataclass(kw_only=True)
class G1AcpDepthStage2RunnerCfg(G1AcpStage2RunnerCfg):
    """Stage 2 runner cfg with Conv2d depth encoder (``tracker_perception='depth'``)."""

    policy: AcpDepthPolicyCfg = field(default_factory=AcpDepthPolicyCfg)
    wm_amp: str = "bf16"
    experiment_name: str = "g1AcpDepthStage2V1"


def g1_acp_depth_stage2_instinct_rl_cfg() -> G1AcpDepthStage2RunnerCfg:
    return G1AcpDepthStage2RunnerCfg()


# ---- NablaEngine differentiable-physics runner configs (Stage 1 & Stage 2, heightmap + depth) ----


@dataclass(kw_only=True)
class G1AcpTrackNablaRunnerCfg(G1AcpTrackRunnerCfg, ACPNablaCfg):
    """Stage 1 ACP tracker trained via NablaEngine exact differentiable physics (no neural world model)."""

    policy: InstinctRlActorCriticCfg = field(
        default_factory=lambda: InstinctRlActorCriticCfg(
            class_name="ActorCritic",
            init_noise_std=1.0,
            actor_hidden_dims=(1024, 1024, 512),
            critic_hidden_dims=(512, 256, 128),
            activation="elu",
        )
    )
    experiment_name: str = "g1AcpTrackNablaV1"
    wm_only_iters: int = 0
    wm_batches: int = 1
    cuda_graph_wm: bool = False
    cuda_graph_policy: bool = True
    pi_batch: int = 1024
    critic_hidden: str = "1024,512"
    imagine_action_noise: float = 0.08
    bptt_stopgrad_terms: str = "contact_acc"
    # the configuration of the curated28 Stage 1 that works (v4 / v4_polish, eval 0.79): clip-balanced imagination starts. "uniform" (the
    # ACPRunnerCfg default) silently replaced it in every later run (mix58 Stage 1, all Stage 2 runs): the starts follow the buffer, rare /
    # short / hard clips get few starts and are forgotten
    start_sampling: str = "per_motion"
    resume_actor_freeze_iters: int = 200  # critic-only warm-up after loading a checkpoint (ACPRunnerCfg.resume_actor_freeze_iters)
    run_name: str = field(default_factory=lambda: _default_run_name("nabla_track"))


def g1_acp_track_nabla_instinct_rl_cfg() -> G1AcpTrackNablaRunnerCfg:
    return G1AcpTrackNablaRunnerCfg()


@dataclass(kw_only=True)
class G1AcpStage2NablaRunnerCfg(G1AcpStage2RunnerCfg, ACPNablaCfg):
    """Stage 2 ACP tracker + hindsight planner trained via NablaEngine exact differentiable physics."""

    policy: InstinctRlActorCriticCfg = field(
        default_factory=lambda: InstinctRlActorCriticCfg(
            class_name="ActorCritic",
            init_noise_std=1.0,
            actor_hidden_dims=(1024, 1024, 512),
            critic_hidden_dims=(512, 256, 128),
            activation="elu",
        )
    )
    experiment_name: str = "g1AcpStage2NablaV1"
    wm_only_iters: int = 0
    wm_batches: int = 1
    cuda_graph_wm: bool = False
    cuda_graph_policy: bool = True
    pi_batch: int = 1024
    critic_hidden: str = "1024,512"
    imagine_action_noise: float = 0.08
    bptt_stopgrad_terms: str = "contact_acc"
    # the configuration of the curated28 Stage 1 that works (v4 / v4_polish, eval 0.79): clip-balanced imagination starts. "uniform" (the
    # ACPRunnerCfg default) silently replaced it in every later run (mix58 Stage 1, all Stage 2 runs): the starts follow the buffer, rare /
    # short / hard clips get few starts and are forgotten
    start_sampling: str = "per_motion"
    resume_actor_freeze_iters: int = 200  # critic-only warm-up after loading a checkpoint (ACPRunnerCfg.resume_actor_freeze_iters)
    pods_step_rms: float = 0.015
    pods_step_floor: float = 0.25
    pods_lr: float = 2.5e-4
    pods_steps: int = 8
    pods_decay_iters: int = 10000
    run_name: str = field(default_factory=lambda: _default_run_name("nabla_stage2"))


def g1_acp_stage2_nabla_instinct_rl_cfg() -> G1AcpStage2NablaRunnerCfg:
    return G1AcpStage2NablaRunnerCfg()


@dataclass(kw_only=True)
class G1AcpDepthTrackNablaRunnerCfg(G1AcpTrackNablaRunnerCfg):
    """Stage 1 depth-perception ACP tracker trained via NablaEngine."""

    # the hidden layers of the heightmap Nabla tracker (``warm_start_heightmap`` takes over its actor)
    policy: AcpDepthPolicyCfg = field(default_factory=lambda: AcpDepthPolicyCfg(actor_hidden_dims=(1024, 1024, 512)))
    start_sampling: str = "adaptive"
    # Pure clip-weighted RSI + 20% from-start (never use return_difficulty="failure", which over-focuses on 2-3 outlier clips and erodes the rest)
    start_adaptive_frac: float = 1.0
    return_difficulty: str = "weight"
    return_explore: float = 0.0
    return_csi: float = 0.0
    return_keep: float = 0.0
    return_from_start: float = 0.2
    imagine_depth_stride: int = 4
    wm_amp: str = "bf16"
    experiment_name: str = "g1AcpDepthTrackNablaV1"


def g1_acp_depth_track_nabla_instinct_rl_cfg() -> G1AcpDepthTrackNablaRunnerCfg:
    return G1AcpDepthTrackNablaRunnerCfg()


@dataclass(kw_only=True)
class G1AcpDepthStage2NablaRunnerCfg(G1AcpStage2NablaRunnerCfg):
    """Stage 2 depth-perception ACP tracker + planner trained via NablaEngine."""

    policy: AcpDepthPolicyCfg = field(default_factory=lambda: AcpDepthPolicyCfg(actor_hidden_dims=(1024, 1024, 512)))
    start_sampling: str = "adaptive"
    start_adaptive_frac: float = 1.0
    return_difficulty: str = "weight"
    return_explore: float = 0.0
    return_keep: float = 0.0
    return_csi: float = 0.0
    return_from_start: float = 0.2
    imagine_depth_stride: int = 4
    planner_perception: str = "depth"
    wm_amp: str = "bf16"
    experiment_name: str = "g1AcpDepthStage2NablaV1"


def g1_acp_depth_stage2_nabla_instinct_rl_cfg() -> G1AcpDepthStage2NablaRunnerCfg:
    return G1AcpDepthStage2NablaRunnerCfg()

