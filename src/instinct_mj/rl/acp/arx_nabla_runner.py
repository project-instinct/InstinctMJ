"""Standard Instinct-RL runner adapters for ARX interactive ACP Nabla tasks.

Bridges ``train.py``'s runner contract to:
- ``arx_dualcam_acp.run_dualcam_training`` (Stage 1 & Stage 2)
- ``arx_gauntlet_stage3.Trainer`` (Stage 3 sealed-corridor gauntlet)

Table S2 domain randomization, asymmetric reset pose/vel/joint bounds,
encoder biases, actuator delay, odometry drift/delay, and observation noise
are extracted directly from ``env.unwrapped.cfg`` so ``acp_env_cfg.py``
remains the single source of truth.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from instinct_mj.rl.acp.arx_dualcam_acp import (
    DualCamConfig,
    parse_ckpt_stage,
    run_dualcam_training,
    validate_arx_checkpoint,
)
from instinct_mj.rl.acp.arx_gauntlet_stage3 import Config as GauntletStage3Config
from instinct_mj.rl.acp.arx_gauntlet_stage3 import Trainer as GauntletStage3Trainer


def _sym_mag(val: Any, default: float = 0.0) -> float:
    """Return symmetric magnitude from either a scalar or a ``(lo, hi)`` pair."""
    if val is None:
        return default
    if isinstance(val, (tuple, list)):
        if len(val) == 0:
            return default
        return float(max(abs(x) for x in val))
    return abs(float(val))


def _pair(val: Any, default: tuple[float, float]) -> tuple[float, float]:
    if val is None:
        return default
    if isinstance(val, (tuple, list)) and len(val) == 2:
        return (float(val[0]), float(val[1]))
    v = float(val)
    return (-abs(v), abs(v))


def _event_params(events: dict[str, Any], name: str) -> dict[str, Any] | None:
    term = events.get(name)
    if term is None:
        return None
    params = getattr(term, "params", None)
    if params is None and isinstance(term, dict):
        params = term.get("params")
    return params if isinstance(params, dict) else None


def _noise_mag(term: Any) -> float:
    if term is None:
        return 0.0
    noise = getattr(term, "noise", None)
    if noise is not None:
        n_min = getattr(noise, "n_min", None)
        n_max = getattr(noise, "n_max", None)
        if n_min is not None or n_max is not None:
            return max(abs(float(n_min or 0.0)), abs(float(n_max or 0.0)))
    params = getattr(term, "params", None)
    if isinstance(params, dict) and "noise" in params:
        return abs(float(params["noise"]))
    return 0.0


def _extract_obs_noise(env_cfg: Any) -> dict[str, float]:
    out = {
        "ang_vel": 0.0,
        "projected_gravity": 0.0,
        "joint_pos": 0.0,
        "joint_vel": 0.0,
        "contact_targets": 0.0,
        "goal_command": 0.0,
    }
    observations = getattr(env_cfg, "observations", None) or {}
    policy_group = observations.get("policy") if isinstance(observations, dict) else None
    if policy_group is None or not getattr(policy_group, "enable_corruption", False):
        return out
    terms = getattr(policy_group, "terms", None) or {}
    out["ang_vel"] = _noise_mag(terms.get("base_ang_vel"))
    out["projected_gravity"] = _noise_mag(terms.get("projected_gravity"))
    out["joint_pos"] = _noise_mag(terms.get("joint_pos"))
    out["joint_vel"] = _noise_mag(terms.get("joint_vel"))
    out["contact_targets"] = _noise_mag(terms.get("contact_targets"))
    out["goal_command"] = _noise_mag(terms.get("goal_command"))
    return out


def _extract_action_delay_max(env_cfg: Any) -> int:
    scene = getattr(env_cfg, "scene", None)
    entities = getattr(scene, "entities", None) or {}
    robot = entities.get("robot") if isinstance(entities, dict) else None
    artic = getattr(robot, "articulation", None)
    actuators = getattr(artic, "actuators", None) or ()
    lags = [int(getattr(a, "delay_max_lag", 0) or 0) for a in actuators]
    return max(lags) if lags else 0


def extract_table_s2_from_env_cfg(env_cfg: Any) -> dict[str, Any]:
    """Extract ACP Table S2 DR, asymmetric reset bounds, odometry, delay & obs noise from ``env_cfg``.

    Absent or ``None`` event terms (e.g. after ``disable_randomization()``) map
    strictly to disabled values (``0.0`` / ``(1.0, 1.0)`` / ``(0.0, 0.0)``) and
    ``dr_enabled=False`` when no DR event term is active.
    """
    events = getattr(env_cfg, "events", None) or {}
    if not isinstance(events, dict):
        events = {}

    zero_pair = (0.0, 0.0)
    out: dict[str, Any] = {
        "dr_enabled": False,
        "reset_pose_ranges": (zero_pair, zero_pair, zero_pair, zero_pair, zero_pair, zero_pair),
        "reset_vel_ranges": (zero_pair, zero_pair, zero_pair, zero_pair, zero_pair, zero_pair),
        "reset_joint_pos_range": zero_pair,
        "reset_pose_xy": 0.0,
        "reset_pose_z": 0.0,
        "reset_pose_rp": 0.0,
        "reset_pose_yaw": 0.0,
        "reset_vel_xy": 0.0,
        "reset_vel_z": 0.0,
        "reset_ang_rp": 0.0,
        "reset_ang_yaw": 0.0,
        "reset_joint_pos": 0.0,
        "joint_bias_range": 0.0,
        "ankle_bias_range": 0.0,
        "odom_xy_radius": 0.0,
        "odom_z_range": 0.0,
        "odom_delay_range_s": zero_pair,
        "kp_scale_range": (1.0, 1.0),
        "kd_scale_range": (1.0, 1.0),
        "friction_range": (1.0, 1.0),
        "torso_com_range": (zero_pair, zero_pair, zero_pair),
        "action_delay_max_substeps": _extract_action_delay_max(env_cfg),
        "obs_noise": _extract_obs_noise(env_cfg),
    }

    reset_params = _event_params(events, "reset_robot")
    if reset_params is not None:
        pose = reset_params.get("randomize_pose_range") or {}
        vel = reset_params.get("randomize_velocity_range") or {}
        pose_ranges = (
            _pair(pose.get("x"), zero_pair),
            _pair(pose.get("y"), zero_pair),
            _pair(pose.get("z"), zero_pair),
            _pair(pose.get("roll"), zero_pair),
            _pair(pose.get("pitch"), zero_pair),
            _pair(pose.get("yaw"), zero_pair),
        )
        vel_ranges = (
            _pair(vel.get("x"), zero_pair),
            _pair(vel.get("y"), zero_pair),
            _pair(vel.get("z"), zero_pair),
            _pair(vel.get("roll"), zero_pair),
            _pair(vel.get("pitch"), zero_pair),
            _pair(vel.get("yaw"), zero_pair),
        )
        j_pair = _pair(reset_params.get("randomize_joint_pos_range"), zero_pair)
        out["reset_pose_ranges"] = pose_ranges
        out["reset_vel_ranges"] = vel_ranges
        out["reset_joint_pos_range"] = j_pair
        out["reset_pose_xy"] = max(_sym_mag(pose.get("x")), _sym_mag(pose.get("y")))
        out["reset_pose_z"] = _sym_mag(pose.get("z"))
        out["reset_pose_rp"] = max(_sym_mag(pose.get("roll")), _sym_mag(pose.get("pitch")))
        out["reset_pose_yaw"] = _sym_mag(pose.get("yaw"))
        out["reset_vel_xy"] = max(_sym_mag(vel.get("x")), _sym_mag(vel.get("y")))
        out["reset_vel_z"] = _sym_mag(vel.get("z"))
        out["reset_ang_rp"] = max(_sym_mag(vel.get("roll")), _sym_mag(vel.get("pitch")))
        out["reset_ang_yaw"] = _sym_mag(vel.get("yaw"))
        out["reset_joint_pos"] = _sym_mag(reset_params.get("randomize_joint_pos_range"))

    any_dr = False
    jb_params = _event_params(events, "joint_zero_bias")
    if jb_params is not None:
        out["joint_bias_range"] = _sym_mag(jb_params.get("bias_range"))
        any_dr = True

    ab_params = _event_params(events, "ankle_zero_bias")
    if ab_params is not None:
        out["ankle_bias_range"] = _sym_mag(ab_params.get("bias_range"))
        any_dr = True

    odom_params = _event_params(events, "odometry")
    if odom_params is not None:
        out["odom_xy_radius"] = float(odom_params.get("xy_radius", 0.0))
        out["odom_z_range"] = _sym_mag(odom_params.get("z_range"))
        out["odom_delay_range_s"] = _pair(odom_params.get("delay_range_s"), zero_pair)
        any_dr = True

    pd_params = _event_params(events, "randomize_actuator_gains")
    if pd_params is not None:
        out["kp_scale_range"] = _pair(pd_params.get("kp_range"), (1.0, 1.0))
        out["kd_scale_range"] = _pair(pd_params.get("kd_range"), (1.0, 1.0))
        any_dr = True

    fric_params = _event_params(events, "physics_material")
    if fric_params is not None:
        ranges = fric_params.get("ranges") or {}
        f_pair = ranges.get(0) if isinstance(ranges, dict) else ranges
        f_lo, f_hi = _pair(f_pair, (1.0, 1.0))
        # Global NablaEngine friction multiplier also scales ARX gripper pads; keep >= 0.60 so 10 N jaws can lift the 1.35 kg plank.
        out["friction_range"] = (max(0.60, f_lo), max(0.60, f_hi))
        any_dr = True

    com_params = _event_params(events, "base_com") or _event_params(events, "torso_com")
    if com_params is not None:
        com = com_params.get("com_range") or {}
        out["torso_com_range"] = (
            _pair(com.get("x"), zero_pair),
            _pair(com.get("y"), zero_pair),
            _pair(com.get("z"), zero_pair),
        )
        any_dr = True

    out["dr_enabled"] = any_dr
    if not any_dr:
        out["action_delay_max_substeps"] = 0
    return out


def _scalar_action_scale(env_cfg: Any) -> float:
    scale = getattr(env_cfg, "action_scale", 0.25)
    if isinstance(scale, str):
        raise TypeError(f"ARX Nabla tasks require a numeric action_scale, got {scale!r}")
    return float(scale)


def _stopgrad_contact_acc(cfg: dict[str, Any]) -> bool:
    raw = str(cfg.get("bptt_stopgrad_terms", "") or "")
    return "contact_acc" in {tok.strip() for tok in raw.split(",") if tok.strip()}


def _classify_loaded_checkpoint(path: str, target_stage: int) -> tuple[bool, int]:
    """Peek at checkpoint stage to distinguish same-stage resume vs cross-stage init."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ckpt_stage = parse_ckpt_stage(ck)
    if ckpt_stage == target_stage:
        validate_arx_checkpoint(ck, target_stage, purpose="resume", path=path)
        return True, ckpt_stage
    validate_arx_checkpoint(ck, target_stage, purpose="init", path=path)
    return False, ckpt_stage


def _has_contact_traj(path: str) -> bool:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return "obj_gate" in ck["ac"]


class _BaseArxNablaRunner:
    """Shared ``train.py`` runner boilerplate for ARX Nabla ACP runners."""

    target_stage: int = 1

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cuda:0"):
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size > 1:
            raise RuntimeError(
                f"ARX Nabla tasks do not yet support distributed multi-GPU training (WORLD_SIZE={world_size})."
            )
        self.env = env
        self.env_cfg = env.unwrapped.cfg
        self.cfg = dict(train_cfg)
        self.log_dir = str(log_dir) if log_dir is not None else ""
        self.device = device
        self.git_status_repos: list[str] = []
        self._load_path: str = ""
        self._is_same_stage_resume: bool = False
        self.table_s2 = extract_table_s2_from_env_cfg(self.env_cfg)

    def add_git_repo_to_log(self, file_path: str) -> None:
        self.git_status_repos.append(file_path)

    def load(self, path: str, **kwargs) -> None:
        del kwargs
        path_str = str(path)
        self._is_same_stage_resume, _ = _classify_loaded_checkpoint(path_str, self.target_stage)
        self._load_path = path_str


class ACPNablaArxRunner(_BaseArxNablaRunner):
    """Stage 1 / Stage 2 runner delegating to ``arx_dualcam_acp.run_dualcam_training``."""

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cuda:0"):
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)
        self.target_stage = 2 if self._is_stage2() else 1

    def _is_stage2(self) -> bool:
        return bool(self.cfg.get("train_planner", False)) or self.cfg.get("contact_source", "reference") != "reference"

    def build_config(self, num_learning_iterations: int) -> DualCamConfig:
        c = self.cfg
        is_s2 = self._is_stage2()
        target_stage = 2 if is_s2 else 1
        num_envs = int(self.env.unwrapped.num_envs)
        log_root = (
            str(Path(self.log_dir).parent)
            if self.log_dir
            else f"logs/instinct_rl/{c.get('experiment_name', 'g1AcpArxDualCamV1')}"
        )
        contact_traj = bool(c.get("contact_traj", False)) and not is_s2
        same_stage = bool(self._load_path and self._is_same_stage_resume)
        if self._load_path and _has_contact_traj(self._load_path) != contact_traj:
            if not contact_traj:
                raise ValueError(f"{self._load_path} is a contact-trajectory tracker; this run uses object inputs.")
            same_stage = False  # new inputs: fresh optimizers and iteration count, weights copied
        cross_stage = bool(self._load_path and not same_stage)
        return DualCamConfig(
            dataset=str(self.env_cfg.dataset),
            run_name=str(c.get("run_name", "arx_nabla_s2" if is_s2 else "arx_nabla_s1")),
            log_root=log_root,
            log_dir=self.log_dir,
            device=self.device,
            islands=bool(c.get("islands", True)),
            use_compile=bool(c.get("use_compile", True)),
            use_cuda_graph=bool(c.get("cuda_graph_policy", True)),
            use_bf16=bool(c.get("use_bf16", True)),
            stage=target_stage,
            verify=bool(c.get("verify", False)),
            auto_stage2=False if is_s2 else bool(c.get("auto_stage2", False)),
            allow_scratch=bool(c.get("allow_scratch", False)),
            resume=same_stage,
            resume_path=self._load_path if same_stage else "",
            resume_actor_freeze_iters=int(c.get("resume_actor_freeze_iters", 200)),
            load_stage1=self._load_path if cross_stage else "",
            num_envs=num_envs,
            bptt_batch=int(c.get("pi_batch", num_envs)),
            horizon=int(c.get("horizon", 16)),
            s1_iters=int(num_learning_iterations),
            s2_pretrain_collect_steps=int(c.get("s2_pretrain_collect_steps", 40)),
            s2_pretrain_steps=int(c.get("s2_pretrain_steps", 1500)),
            s2_iters=int(num_learning_iterations) if is_s2 else int(c.get("s2_iters", 4000)),
            s2_eta_start=float(c.get("s2_eta_start", 0.0)),
            s2_eta_warmup_iters=int(c.get("s2_eta_warmup_iters", 1500)),
            eta_obs_start_iter=int(c.get("eta_obs_start_iter", 0)),
            eta_rew_start_iter=int(c.get("eta_rew_start_iter", 0)),
            eta_ann_iters=int(c.get("eta_ann_iters", c.get("s2_eta_warmup_iters", 1500))),
            eta_gate_min_replay=int(c.get("eta_gate_min_replay", 0)),
            eta_gate_max_wait=int(c.get("eta_gate_max_wait", 2000)),
            action_scale=_scalar_action_scale(self.env_cfg),
            action_noise=float(c.get("action_noise", 0.04)),
            imagine_action_noise=float(c.get("imagine_action_noise", 0.04)),
            gamma=float(c.get("gamma", 0.99)),
            lam=float(c.get("lam", 0.95)),
            pods_steps=int(c.get("pods_steps", 8)),
            pods_batch=int(c.get("pods_batch", 4096)),
            pods_lr=float(c.get("pods_lr", 6e-4)),
            pods_step_rms=float(c.get("pods_step_rms", 0.03)),
            pods_step_floor=float(c.get("pods_step_floor", 0.08)),
            pods_decay_iters=int(c.get("pods_decay_iters", 0)),
            pods_clip=float(c.get("pods_clip", 3.0)),
            pods_max_rad=float(c.get("pods_max_rad", 0.15)),
            nabla_normal=int(c.get("nabla_normal", 2)),
            stopgrad_contact_acc=_stopgrad_contact_acc(c),
            critic_lr=float(c.get("critic_lr", 5e-4)),
            critic_epochs=int(c.get("critic_epochs", 4)),
            critic_minibatches=int(c.get("critic_minibatches", 4)),
            planner_lr=float(c.get("planner_lr", 1e-4 if is_s2 else 1e-3)),
            planner_batch=int(c.get("planner_batch", 4096 if is_s2 else 256)),
            # Nabla collects 1024*16 = 16k steps/iter (1/6 of PPO's 98k); 3 updates x 4096 matches update-to-data ratio.
            planner_updates_per_iter=int(c.get("planner_updates_per_iter", 3 if is_s2 else 2)),
            planner_buffer_cap=int(c.get("planner_buffer_cap", 32_000)),
            planner_grad_accum=int(c.get("planner_grad_accum", 2 if is_s2 else 1)),
            planner_min_replay=int(c.get("planner_min_replay", 1000 if is_s2 else 256)),
            hindsight_enabled=bool(c.get("hindsight_enabled", True)),
            dr_scale=float(c.get("dr_scale", 1.0)),
            obs_noise_scale=float(c.get("obs_noise_scale", 0.5)),
            return_horizon=int(c.get("return_horizon", 20)),
            return_memory=int(c.get("return_memory", 256)),
            return_steepness=float(c.get("return_steepness", 25.0)),
            return_explore=float(c.get("return_explore", 0.5)),
            return_keep=float(c.get("return_keep", 0.1)),
            bridge_clip_weight=float(c.get("bridge_clip_weight", 1.0)),
            clip_start_prob=float(c.get("clip_start_prob", 0.0)),
            contact_traj=contact_traj,
            hand_contact_reward=float(c.get("hand_contact_reward", 0.0)) if contact_traj else 0.0,
            obj_fade_iters=int(c.get("obj_fade_iters", 1500)),
            grasp_dwell_variants=tuple(c.get("grasp_dwell_variants", ())) if contact_traj else (),
            eval_interval=int(c.get("eval_interval", 500)),
            save_interval=int(c.get("save_interval", 500)),
            log_interval=int(c.get("log_interval", 25)),
            seed=int(c.get("seed", 42)),
            **self.table_s2,
        )

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        del init_at_random_ep_len
        # PyTorch 2.10 Inductor bmm.py reads legacy allow_tf32 after mjlab sets fp32_precision.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        cfg = self.build_config(num_learning_iterations)
        run_dualcam_training(cfg)


class ACPStage3NablaArxRunner(_BaseArxNablaRunner):
    """Stage 3 runner delegating to ``arx_gauntlet_stage3.Trainer``."""

    target_stage = 3

    def build_config(self, num_learning_iterations: int) -> GauntletStage3Config:
        c = self.cfg
        num_envs = int(self.env.unwrapped.num_envs)
        log_root = (
            str(Path(self.log_dir).parent)
            if self.log_dir
            else f"logs/instinct_rl/{c.get('experiment_name', 'g1AcpArxStage3NablaV1')}"
        )
        same_stage = bool(self._load_path and self._is_same_stage_resume)
        cross_stage = bool(self._load_path and not self._is_same_stage_resume)
        return GauntletStage3Config(
            dataset=str(self.env_cfg.dataset),
            load_stage2=self._load_path if cross_stage else "",
            resume=same_stage,
            resume_path=self._load_path if same_stage else "",
            resume_actor_freeze_iters=int(c.get("resume_actor_freeze_iters", 200)),
            vfs_lr=float(c.get("vfs_lr", 1e-3)),
            vfs_warmup_iters=int(c.get("vfs_warmup_iters", 500)),
            return_norm_momentum=float(c.get("return_norm_momentum", 0.99)),
            run_name=str(c.get("run_name", "arx_nabla_s3")),
            log_root=log_root,
            log_dir=self.log_dir,
            device=self.device,
            islands=bool(c.get("islands", True)),
            use_compile=bool(c.get("use_compile", True)),
            use_cuda_graph=bool(c.get("cuda_graph_policy", True)),
            use_bf16=bool(c.get("use_bf16", True)),
            num_envs=num_envs,
            bptt_batch=int(c.get("pi_batch", num_envs)),
            free_frac=float(c.get("free_frac", 0.70)),
            horizon=int(c.get("horizon", 16)),
            iters=int(num_learning_iterations),
            max_ep_steps=int(c.get("max_ep_steps", 900)),
            action_scale=_scalar_action_scale(self.env_cfg),
            action_blend=float(c.get("action_blend", 0.95)),
            anchor=float(c.get("anchor", 0.08)),
            rate=float(c.get("rate", 0.08)),
            acceleration=float(c.get("acceleration", 0.04)),
            action_noise=float(c.get("action_noise", 0.025)),
            imagine_action_noise=float(c.get("imagine_action_noise", 0.025)),
            gamma=float(c.get("gamma", 0.99)),
            lam=float(c.get("lam", 0.95)),
            pods_steps=int(c.get("pods_steps", 8)),
            pods_batch=int(c.get("pods_batch", 4096)),
            pods_lr=float(c.get("pods_lr", 2.5e-4)),
            pods_step_rms=float(c.get("pods_step_rms", 0.025)),
            pods_step_floor=float(c.get("pods_step_floor", 0.25)),
            pods_decay_iters=int(c.get("pods_decay_iters", 0)),
            pods_clip=float(c.get("pods_clip", 3.0)),
            pods_max_rad=float(c.get("pods_max_rad", 0.15)),
            nabla_normal=int(c.get("nabla_normal", 2)),
            stopgrad_contact_acc=_stopgrad_contact_acc(c),
            critic_lr=float(c.get("critic_lr", 5e-4)),
            critic_epochs=int(c.get("critic_epochs", 4)),
            critic_minibatches=int(c.get("critic_minibatches", 4)),
            dr_scale=float(c.get("dr_scale", 1.0)),
            obs_noise_scale=float(c.get("obs_noise_scale", 0.5)),
            eval_interval=int(c.get("eval_interval", 250)),
            save_interval=int(c.get("save_interval", 500)),
            log_interval=int(c.get("log_interval", 25)),
            seed=int(c.get("seed", 42)),
            verify=bool(c.get("verify", False)),
            stage_fractions=tuple(c.get("stage_fractions", (0.25, 0.40, 0.175, 0.175))),
            bridge_start=float(c.get("bridge_start", 0.5)),
            collect_steps=int(c.get("collect_steps", 4)),
            stall_steps=int(c.get("stall_steps", 450)),
            interaction_start=float(c.get("interaction_start", 0.5)),
            **self.table_s2,
        )

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        del init_at_random_ep_len
        # PyTorch 2.10 Inductor bmm.py reads legacy allow_tf32 after mjlab sets fp32_precision.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        cfg = self.build_config(num_learning_iterations)
        torch.manual_seed(cfg.seed)
        GauntletStage3Trainer(cfg).train()
