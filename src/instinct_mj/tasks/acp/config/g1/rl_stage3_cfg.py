"""Instinct-RL configuration of the G1 ACP Stage 3 task (SuperMimic ``ACPStage3Runner``)."""

from __future__ import annotations

from dataclasses import dataclass, field

from instinct_mj.rl import InstinctRlActorCriticCfg
from instinct_mj.rl.acp.nabla_runner import ACPNablaCfg
from instinct_mj.rl.acp.stage3_config import ACPStage3Cfg

from .rl_cfg import AcpDepthPolicyCfg, G1AcpTrackRunnerCfg, _default_run_name


@dataclass(kw_only=True)
class G1AcpStage3RunnerCfg(G1AcpTrackRunnerCfg, ACPStage3Cfg):
    """Stage 3: reference tracking + goal reaching with the planner throughout (eta_obs = eta_rew = 1, paper "Stage 3 uses predicted
    contacts throughout"), the planner keeps training on the partitioned replay. Starts from a Stage 2 checkpoint (``--agent.load-run <abs
    run dir> --agent.load-checkpoint model_<it>.pt``: actor, normalizer, world model, critic Vm, planner) and counts its
    iterations from 0."""

    experiment_name: str = "g1AcpStage3V1"
    max_iterations: int = 10000
    contact_source: str = "planner"
    train_planner: bool = True
    restart_iteration: bool = True
    planner_updates_per_iter: int = 1  # one planner optimizer step per iteration, as Stage 2
    wm_only_iters: int = 0  # the world model comes from Stage 2 (it keeps training on all data)
    lazy_exact_heightmap: bool = False  # Stage 3 keeps the eager auxiliary heightmap (the global default is True)

    run_name: str = field(default_factory=lambda: _default_run_name("stage3"))


def g1_acp_stage3_instinct_rl_cfg() -> G1AcpStage3RunnerCfg:
    return G1AcpStage3RunnerCfg()


@dataclass(kw_only=True)
class G1AcpDepthStage3RunnerCfg(G1AcpStage3RunnerCfg):
    """Stage 3 runner cfg with Conv2d depth encoder (``tracker_perception='depth'``)."""

    policy: AcpDepthPolicyCfg = field(default_factory=AcpDepthPolicyCfg)
    wm_amp: str = "bf16"
    experiment_name: str = "g1AcpDepthStage3V1"


def g1_acp_depth_stage3_instinct_rl_cfg() -> G1AcpDepthStage3RunnerCfg:
    return G1AcpDepthStage3RunnerCfg()


@dataclass(kw_only=True)
class G1AcpStage3NablaRunnerCfg(G1AcpStage3RunnerCfg, ACPNablaCfg):
    """Stage 3 ACP mixed reference + goal-reaching runner trained via NablaEngine exact differentiable physics."""

    policy: InstinctRlActorCriticCfg = field(
        default_factory=lambda: InstinctRlActorCriticCfg(
            class_name="ActorCritic",
            init_noise_std=1.0,
            actor_hidden_dims=(1024, 1024, 512),
            critic_hidden_dims=(512, 256, 128),
            activation="elu",
        )
    )
    experiment_name: str = "g1AcpStage3NablaV1"
    wm_only_iters: int = 0
    wm_batches: int = 1
    cuda_graph_wm: bool = False
    cuda_graph_policy: bool = True
    pi_batch: int = 1024
    critic_hidden: str = "1024,512"
    nabla_utd: float = 0.25  # 4 real control steps per update (4x real episodes & Vfs warmup = 40s ~= 2.7 full goal episodes)
    action_noise: float = 0.04  # lightweight real exploration so Stage 3 discovers new climbing/getup contacts for planner replay
    imagine_action_noise: float = 0.08
    bptt_stopgrad_terms: str = "contact_acc"
    resume_actor_freeze_iters: int = 200  # critic-only warm-up after loading a checkpoint (ACPRunnerCfg.resume_actor_freeze_iters)
    goal_soft_tau_dist: float = 0.12
    goal_soft_tau_speed: float = 0.08
    goal_soft_tau_height: float = 0.08
    goal_soft_tau_angle: float = 0.10
    pods_step_rms: float = 0.015
    pods_step_floor: float = 0.25
    pods_max_rad: float = 0.15
    pods_lr: float = 2.5e-4
    pods_steps: int = 8
    pods_decay_iters: int = 10000
    run_name: str = field(default_factory=lambda: _default_run_name("nabla_stage3"))


def g1_acp_stage3_nabla_instinct_rl_cfg() -> G1AcpStage3NablaRunnerCfg:
    return G1AcpStage3NablaRunnerCfg()


@dataclass(kw_only=True)
class G1AcpDepthStage3NablaRunnerCfg(G1AcpStage3NablaRunnerCfg):
    """Stage 3 depth-perception ACP runner trained via NablaEngine."""

    policy: AcpDepthPolicyCfg = field(default_factory=AcpDepthPolicyCfg)
    wm_amp: str = "bf16"
    experiment_name: str = "g1AcpDepthStage3NablaV1"


def g1_acp_depth_stage3_nabla_instinct_rl_cfg() -> G1AcpDepthStage3NablaRunnerCfg:
    return G1AcpDepthStage3NablaRunnerCfg()
