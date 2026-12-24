"""Standard clipped PPO runner for ACP Stage 3 (paper Fig. 3, Tables 2/3/S4/S5/S6), compatible with Stage 2 Nabla checkpoints.

Preserves Stage 2's natural human motion style via PPO's KL-controlled trust region (clipped surrogate loss + adaptive KL LR
schedule + small initial action std), while training on exact real-env rewards (true contact-force stumbling, slippage,
move2goal, standatgoal, planned-contact tracking, and reference-motion tracking on reference envs) with:

* Dual privileged critics: ``Vm`` (reference envs, warm-started from Stage 2 ``self.critic``) and ``Vfs`` (goal envs,
  fixed learning rate 1e-3 per Table S6, warmed up for ``vfs_warmup_iters`` PPO iterations before goal advantages enter
  the actor loss).
* Separate masked GAE advantage normalization for reference vs goal envs (Table S6).
* Pure single-depth-camera ``DepthContactPlanner`` (or heightmap ``AttentionContactPlanner``), kept frozen during
  ``planner_freeze_iters`` and refined on clean hindsight episodes from the partitioned replay afterwards.
* Optional ``NablaCollector`` (``nabla_collect=True``) for exact Stage 1/2 physics parity and fast GPU collection on 2048 envs.
* 100% compatible checkpoint format (``model_<it>.pt`` + ``acp_state_<it>.pt``) with ``record_rollouts.py --use-planner`` and
  ``eval_stage3_arena.py``.
"""

from __future__ import annotations

import copy
import os
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from instinct_mj.tasks.acp.mdp.commands import yaw_of_quat

from .mdp import make_xi
from .motion import NUM_CONTACT, PELVIS
from .nabla_physics import ACPNablaPhysics
from .stage3_runner import ACPStage3Runner


GOAL_REJECT_REASONS = ("early", "fall", "dist", "short", "stumble", "slow", "evicted")
"""Why a goal episode that reached the goal did not enter the planner replay (``record_episodes``)."""


@dataclass(kw_only=True)
class ACPStage3PPOCfg:
    """Hyperparameters for standard ACP Stage 3 PPO fine-tuning."""

    ppo_num_steps_per_env: int = 24
    """On-policy rollout horizon per PPO iteration (Table S6: 24 control steps = 0.48 s)."""
    ppo_epochs: int = 5
    """PPO epochs per iteration (Table S6: 5)."""
    ppo_mini_batches: int = 4
    """PPO minibatches per epoch. Table S6 has 8 per worker on 4 workers (effective minibatch 25,200); 4 on one GPU with 4096 envs gives 24,576."""
    ppo_clip_param: float = 0.2
    """PPO ratio clip epsilon (Table S6: 0.2)."""
    ppo_desired_kl: float = 0.01
    """Target KL divergence for adaptive actor learning rate (Table S6: 0.01)."""
    ppo_lr: float = 3e-5
    """Initial actor learning rate, KL-adaptive afterwards (Table S6: 1e-4; lower here because Adam starts fresh on the Stage 2 actor)."""
    ppo_lr_min: float = 5e-6
    """Lower clamp for adaptive actor learning rate."""
    ppo_lr_max: float = 3e-4
    """Upper clamp for adaptive actor learning rate."""
    ppo_vm_lr: float = 5e-4
    """Fixed learning rate of the warm-started reference critic Vm (Table S6: the KL-adaptive rate of the tracker)."""
    ppo_critic_lr: float = 1e-3
    """Fixed learning rate for goal-reaching critic Vfs (Table S6: 1e-3)."""
    ppo_depth_enc_lr_scale: float = 0.1
    """Relative LR multiplier for the depth CNN encoder (0.0 freezes depth_enc completely)."""
    ppo_entropy_coef: float = 0.002
    """Entropy bonus coefficient (Table S6, Stage 3: 0.002)."""
    ppo_value_loss_coef: float = 1.0
    """Value loss weight."""
    ppo_use_clipped_value_loss: bool = True
    """Use PPO clipped value loss (disabled automatically during Vfs warmup for Vfs)."""
    ppo_init_std: float = 0.25
    """Action Gaussian std set when transitioning from a deterministic Stage 2 Nabla checkpoint (raw action units)."""
    ppo_min_std: float = 0.05
    """Lower bound on action std."""
    ppo_max_std: float = 0.40
    """Upper bound on action std (keeps exploration tight around Stage 2's natural gait)."""
    ppo_freeze_actor_during_warmup: bool = False
    """Freeze the actor completely during the Vfs warmup. Paper (False): only the goal samples are excluded, the reference samples keep training the actor."""
    ppo_max_grad_norm: float = 1.0
    """Gradient norm clip for actor and critics."""
    ppo_freeze_pol_norm: bool = True
    """Keep policy EmpiricalNormalization frozen at Stage 2 statistics so ref/goal input distributions do not drift."""
    ppo_vfs_warmup_iters: int = 500
    """PPO iterations during which Vfs trains on goal envs while goal advantages are zeroed out of the actor loss (Table S6: 500)."""
    ppo_goal_record_start_iter: int = 500
    """PPO iteration before which NO goal episodes enter the planner replay (only clean reference clips fill ref_tiles)."""
    ppo_planner_freeze_iters: int = 600
    """PPO iterations during which DepthContactPlanner is kept frozen (prevents early exploration from polluting planner)."""
    ppo_planner_min_ref_samples: int = 60000
    """Minimum reference samples required in planner replay before Stage 3 planner updates begin."""
    ppo_planner_lr: float = 5e-5
    """Conservative planner fine-tuning LR in Stage 3 (Stage 2 used 1e-4)."""
    ppo_planner_anchor_coef: float = 5e-4
    """Proximal L2 anchor penalty toward Stage 2 DepthContactPlanner weights (prevents drift/forgetting)."""
    ppo_planner_max_goal_frac: float = 0.35
    """Upper cap on goal-partition fraction per planner minibatch (ensures >= 65% clean reference motions)."""
    ppo_planner_goal_max_xy: float = 0.5
    """Horizontal reach threshold [m] (paper: 0.5) (with |dz| <= 0.1 m and zero falls) for admitting a goal episode to planner replay."""
    ppo_planner_max_stumble_rate: float = 0.03
    """Maximum allowed mean stumbling link fraction (on stumble-enabled terrains) for admitting a goal episode to planner replay."""
    ppo_planner_min_speed: float = 0.20
    """Minimum average travel speed [m/s] (when init_xy >= 1.0 m) for admitting a goal episode to planner replay."""
    ppo_goal_adv_weight: float = 1.0
    """Multiplier on normalized goal advantages relative to reference advantages (1.0 = paper Table S6)."""
    ppo_s2_anchor_coef: float = 0.1
    """RLHF-style KL/MSE anchor coefficient pulling actor mean gently toward frozen Stage 2 natural-motion policy (0 = off)."""
    ppo_s2_waist_scale: float = 3.0
    """Extra Stage-2 anchor multiplier on waist joints (waist_yaw/roll/pitch) to suppress torso wobbling while preserving natural climbing bend."""
    ppo_cpu_replay: bool = True
    """Store EpisodeRecorder and PartitionedReplay in CPU RAM (frees ~8-15 GiB GPU VRAM for 4096 envs with <1% overhead)."""
    ppo_nabla_collect: bool = False
    """Use native mjlab (MJWarp) physics by default; set True to use NablaCollector."""
    nabla_artifact: str = ""
    """Path to prebuilt ACP NablaEngine meta/artifact .json."""
    nabla_terrain_resolution: float = 0.04
    nabla_iterations: int = 10
    nabla_substeps: int = 4
    nabla_normal: int = 3
    nabla_contact_temp: float = 2.0
    nabla_substep_lag: bool | None = None


class ACPStage3PPORunner(ACPStage3Runner):
    """Standard clipped PPO trainer for ACP Stage 3 with dual critics, separate advantage norm, and DepthContactPlanner."""

    policy_graph_capable = False
    allow_frozen_planner = True

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cuda:0"):
        train_cfg = dict(train_cfg)
        train_cfg["cuda_graph_policy"] = False
        train_cfg["cuda_graph_wm"] = False
        train_cfg["compile"] = False
        train_cfg["compile_policy"] = False
        train_cfg["horizon"] = 2
        train_cfg["wm_window"] = 2
        train_cfg["warmup_steps"] = 2
        train_cfg["buffer_steps"] = 4
        train_cfg["imagine_action_noise"] = 0.0
        train_cfg["bptt_stopgrad_terms"] = ""
        # When planner is frozen for the entire run, skip allocating the ~8 GiB EpisodeRecorder + PartitionedReplay!
        # self.planner is still created (contact_source="planner"), loaded from Stage 2, evaluated, and saved.
        self._planner_permanently_frozen = int(train_cfg.get("ppo_planner_freeze_iters", 600)) >= int(train_cfg.get("max_iterations", 10000))
        if self._planner_permanently_frozen:
            train_cfg["train_planner"] = False
        super().__init__(env, train_cfg, log_dir, device)

    def uses_env_reward(self) -> bool:
        """PPO trains directly on the real environment's exact rewards (synced with planner targets)."""
        return True

    def make_recorder(self, pts_shape, pts_dtype):
        from .stage2 import EpisodeRecorder

        rec_dev = "cpu" if bool(self.cfg.get("ppo_cpu_replay", True)) else self.device
        return EpisodeRecorder(self.N, rec_dev, points_shape=pts_shape, points_dtype=pts_dtype)

    def make_replay(self):
        from .stage2 import PartitionedReplay

        c = self.cfg
        cap_frac = float(c.get("ppo_planner_max_goal_frac", 0.30))
        rep_dev = "cpu" if bool(c.get("ppo_cpu_replay", True)) else self.device
        if self.planner_is_depth:
            return PartitionedReplay(
                c["planner_replay_capacity"], c["planner_tile_capacity"], rep_dev, c["planner_ref_tile_capacity"],
                points_shape=self.depth_spec.shape, points_dtype=torch.uint8, max_goal_frac=cap_frac,
            )
        return PartitionedReplay(
            c["planner_replay_capacity"], c["planner_tile_capacity"], rep_dev, c["planner_ref_tile_capacity"],
            max_goal_frac=cap_frac,
        )

    def _load_sidecar(self, path: str, ck: dict | None = None) -> None:
        """Lenient sidecar loader compatible with Stage 2 Nabla checkpoints (which omit neural WM keys) and Stage 3 PPO resumes."""
        if ck is None:
            ck = torch.load(self._sidecar(path), map_location=self.device, weights_only=False)
        if "wm" in ck and "opt_wm" in ck:
            try:
                self.wm.load_state_dict(ck["wm"])
                self.opt_wm.load_state_dict(ck["opt_wm"])
            except Exception:
                pass
        if "critic" in ck:
            self.critic.load_state_dict(ck["critic"])
        if ck.get("stage3_ppo", False):
            self.wall_offset, self.sim_steps = float(ck.get("wall_time", 0.0)), int(ck.get("sim_steps", 0))
        else:
            self.wall_offset, self.sim_steps = 0.0, 0
        if "xi_mean" in ck and "xi_scale" in ck:
            if not (torch.allclose(ck["xi_mean"].to(self.device), self.mdp.xi_mean) and torch.allclose(ck["xi_scale"].to(self.device), self.mdp.xi_scale)):
                raise ValueError("the sidecar's xi encoding differs from the DR ranges of this env")
        if self.planner_trainer is not None and "planner_trainer" in ck:
            self.planner_trainer.load_state_dict(ck["planner_trainer"])

    def _load_stage3_sidecar(self, path: str) -> None:
        ck = torch.load(self._sidecar(path), map_location=self.device, weights_only=False)
        if "critic_goal" not in ck:
            return
        self.critic_goal.load_state_dict(ck["critic_goal"])
        gt = self.goal_term
        if "goal_terrain_type" in ck:
            old_t = ck["goal_terrain_type"].to(self.device)
            old_lv = ck["goal_level"].to(self.device)
            old_ema = ck["goal_success_ema"].to(self.device)
            if torch.equal(old_t, gt.terrain_type):
                gt.level, gt.success_ema = old_lv, old_ema
            else:
                # Re-map per terrain type (e.g. when terrain_weights changes) while preserving earned curriculum levels
                old_goal = old_lv.shape[0] == old_t.shape[0]
                if old_goal:
                    for t_idx in range(gt.arena.num_types):
                        src = old_t == t_idx
                        dst = gt.is_goal & (gt.terrain_type == t_idx)
                        if src.any() and dst.any():
                            # exclude non-goal zeros at t_idx==0 by taking the top-half or non-zero-ema entries when needed
                            lv_src, ema_src = old_lv[src], old_ema[src]
                            if t_idx == 0 and (ema_src > 0).any():
                                keep = ema_src > 0
                                lv_src, ema_src = lv_src[keep], ema_src[keep]
                            idx_map = torch.arange(int(dst.sum()), device=self.device) % lv_src.shape[0]
                            gt.level[dst] = lv_src[idx_map]
                            gt.success_ema[dst] = ema_src[idx_map]

    def setup_training(self) -> None:
        c, dev = self.cfg, self.device
        super().setup_training()
        if self.recorder is not None:
            self.recorder.stop_work_at_goal = True

        # Efficiency optimizations (mathematically identical):
        # 1) Silence MJWarp solver-iteration overflow printf spam inside CUDA step_graph
        if hasattr(self.unwrapped.sim.wp_model.opt, "warn_overflow"):
            self.unwrapped.sim.wp_model.opt.warn_overflow = 0
        # 2) In pure-depth mode (DepthContactPlanner + no tracker height scan), skip unused 187x2 height_scanner rays
        #    and planner_height_scan obs (odometry estimated_pos_w / estimated_quat_w still updates every step!)
        if self.planner_is_depth and not self.has_tracker_scan:
            hs = self.unwrapped.scene["height_scanner"]
            if hasattr(hs, "skip_raycast"):
                hs.skip_raycast = True
            self.env.skip_observation_group("planner")
        # Re-capture CUDA graphs so both warn_overflow=0 and skip_raycast=True take effect inside the graphs
        ctx_sc = self.unwrapped.scene.sensor_context
        if ctx_sc is not None:
            self.unwrapped.sim.set_sensor_context(ctx_sc)

        # Freeze placeholder world model & StumbleHead (PPO uses true env rewards directly)
        for p in self.wm.parameters():
            p.requires_grad_(False)
        for p in self.stumble_head.parameters():
            p.requires_grad_(False)

        # Install NablaCollector for exact Stage 1/2 physics parity & fast collection
        if c.get("ppo_nabla_collect", True):
            self.nabla = ACPNablaPhysics(
                self.unwrapped,
                self.mdp,
                self.kin,
                artifact=c.get("nabla_artifact", ""),
                terrain_resolution=c.get("nabla_terrain_resolution", 0.04),
                heightmap_cache_dir=c.get("heightmap_cache_dir", "~/.cache/instinct_mj/acp_heightmaps"),
                iterations=c.get("nabla_iterations", 10),
                substeps=c.get("nabla_substeps", 4),
                normal=c.get("nabla_normal", 3),
                fk_all=self.fk_all,
                nabla_substep_lag=c.get("nabla_substep_lag"),
                contact_threshold=float(self.reader.contact_threshold),
                contact_temp=c.get("nabla_contact_temp", 2.0),
                device=dev,
            )
            from .nabla_collect import NablaCollector

            self.native_collector = NablaCollector(self)
            self.unwrapped.install_collector(self.native_collector)
            if c.get("exact_scan", True):
                self.scanner.use_nabla(self.nabla.torch_ffi)

        # Build dedicated PPO optimizers
        self.ppo_lr = float(c["ppo_lr"])
        actor_groups = [{"params": list(self.ac.actor.parameters()) + [self.ac.std], "lr": self.ppo_lr, "scale": 1.0}]
        if self.has_depth and self.depth_enc is not None:
            enc_scale = float(c.get("ppo_depth_enc_lr_scale", 0.1))
            if enc_scale > 0.0:
                actor_groups.append({"params": list(self.depth_enc.parameters()), "lr": self.ppo_lr * enc_scale, "scale": enc_scale})
            else:
                for p in self.depth_enc.parameters():
                    p.requires_grad_(False)
        self.opt_ppo_actor = torch.optim.Adam(actor_groups)
        self.opt_ppo_vm = torch.optim.Adam(self.critic.parameters(), lr=float(c.get("ppo_vm_lr", 5e-4)))
        self.opt_ppo_vg = torch.optim.Adam(self.critic_goal.parameters(), lr=float(c["ppo_critic_lr"]))

        # Conservative planner LR + Stage 2 proximal L2 weight anchor (prevents early/noisy Stage 3 episodes from degrading Stage 2 planner)
        if self.planner_trainer is not None:
            for pg in self.planner_trainer.opt.param_groups:
                pg["lr"] = float(c.get("ppo_planner_lr", 3e-5))
            self.planner_trainer.set_anchor(float(c.get("ppo_planner_anchor_coef", 1e-3)))

        # Snapshot frozen Stage 2 actor (+ depth encoder) as RLHF-style natural-motion anchor
        self._s2_actor = copy.deepcopy(self.ac.actor).to(dev).eval()
        for p in self._s2_actor.parameters():
            p.requires_grad_(False)
        self._s2_depth_enc = copy.deepcopy(self.depth_enc).to(dev).eval() if (self.has_depth and self.depth_enc is not None) else None
        if self._s2_depth_enc is not None:
            for p in self._s2_depth_enc.parameters():
                p.requires_grad_(False)
        robot_joints = list(self.unwrapped.scene["robot"].joint_names)
        act_names = [robot_joints[int(i)] for i in self.mdp.act_ids.tolist()]
        waist_scale = float(c.get("ppo_s2_waist_scale", 3.0))
        self._s2_joint_w = torch.tensor(
            [waist_scale if "waist" in n else 1.0 for n in act_names], dtype=torch.float32, device=dev
        )

        # Restore PPO optimizer state if resuming a Stage 3 PPO checkpoint; else reset std from Stage 2's unused 1.0
        resumed_ppo = False
        if self.resume_path is not None:
            side = self._sidecar(self.resume_path)
            if os.path.exists(side):
                ck = torch.load(side, map_location=dev, weights_only=False)
                if ck.get("stage3_ppo", False):
                    resumed_ppo = True
                    self.opt_ppo_actor.load_state_dict(ck["opt_ppo_actor"])
                    self.opt_ppo_vm.load_state_dict(ck["opt_ppo_vm"])
                    self.opt_ppo_vg.load_state_dict(ck["opt_ppo_vg"])
                    self.ppo_lr = float(ck.get("ppo_lr", self.ppo_lr))
                    if self.planner_trainer is not None and "planner_anchor" in ck and ck["planner_anchor"] is not None:
                        self.planner_trainer._anchor_params = [t.to(dev) for t in ck["planner_anchor"]]
                    if "s2_actor" in ck and ck["s2_actor"] is not None:
                        self._s2_actor.load_state_dict(ck["s2_actor"])
                    if self._s2_depth_enc is not None and "s2_depth_enc" in ck and ck["s2_depth_enc"] is not None:
                        self._s2_depth_enc.load_state_dict(ck["s2_depth_enc"])
                    print(f"[stage3-ppo] resumed PPO state at it {self.it}, lr={self.ppo_lr:.2e}, std={float(self.ac.std.mean()):.3f}", flush=True)
        if not resumed_ppo:
            with torch.no_grad():
                self.ac.std.data.fill_(float(c["ppo_init_std"]))
            print(
                f"[stage3-ppo] initialized from Stage 2 checkpoint: reset action std -> {float(c['ppo_init_std']):.3f}, "
                f"lr={self.ppo_lr:.2e}, s2_anchor={float(c.get('ppo_s2_anchor_coef', 0.10)):.2f}, "
                f"goal_adv_w={float(c.get('ppo_goal_adv_weight', 0.7)):.2f}, planner anchor={float(c.get('ppo_planner_anchor_coef', 1e-3)):.1e}, "
                f"goal_rec>={int(c.get('ppo_goal_record_start_iter', 500))}, pl_unfreeze>={int(c.get('ppo_planner_freeze_iters', 600))}",
                flush=True,
            )

        # Allocate compact on-policy rollout storage (depth stored as uint8 to save 4x VRAM)
        T, N = int(c["ppo_num_steps_per_env"]), self.N
        self._roll_nd = torch.zeros(T, N, self.depth_start, dtype=torch.float32, device=dev)
        self._roll_depth = torch.zeros(T, N, *self.depth_spec.shape, dtype=torch.uint8, device=dev) if self.has_depth else None
        self._roll_xvm = torch.zeros(T, N, self.mdp.critic_dim(), dtype=torch.float32, device=dev)
        self._roll_xvg = torch.zeros(T, N, self.mdp.goal_critic_dim(), dtype=torch.float32, device=dev)
        self._roll_act = torch.zeros(T, N, self.mdp.act_ids.numel(), dtype=torch.float32, device=dev)
        self._roll_logp = torch.zeros(T, N, dtype=torch.float32, device=dev)
        self._roll_mu = torch.zeros(T, N, self.mdp.act_ids.numel(), dtype=torch.float32, device=dev)
        self._roll_sigma = torch.zeros(T, N, self.mdp.act_ids.numel(), dtype=torch.float32, device=dev)
        self._roll_val = torch.zeros(T, N, dtype=torch.float32, device=dev)
        self._roll_rew = torch.zeros(T, N, dtype=torch.float32, device=dev)
        self._roll_done = torch.zeros(T, N, dtype=torch.bool, device=dev)
        self._roll_mu_s2 = torch.zeros(T, N, self.mdp.act_ids.numel(), dtype=torch.float32, device=dev)
        self._all_env_ids = torch.arange(N, device=dev)
        self._ref_ids = (~self.is_goal).nonzero(as_tuple=False).squeeze(-1)
        self._goal_ids = self.is_goal.nonzero(as_tuple=False).squeeze(-1)

        # Fast single-sense auto_reset path (avoids 2x full-scene sim.sense() per step; works both with & without EpisodeRecorder!)
        self._fast_auto_reset = not bool(c.get("ppo_nabla_collect", False))
        self._capture_pre_reset = False
        self._pre_reset_info: dict = {}
        self._cur_stats: dict | None = None
        self._cur_ptgt: torch.Tensor | None = None
        self._cur_pvalid: torch.Tensor | None = None
        if self._fast_auto_reset:
            self._install_pre_reset_hook()
            sim = self.unwrapped.sim
            print(
                f"[stage3-ppo] fast single-sense auto_reset enabled "
                f"(N={N}, planner_frozen={self._planner_permanently_frozen}, cpu_replay={bool(c.get('ppo_cpu_replay', True))}, "
                f"skip_hs_rays={self.planner_is_depth and not self.has_tracker_scan}, "
                f"sim_cuda_graph={sim.use_cuda_graph}, step_graph={sim.step_graph is not None}, sense_graph={sim.sense_graph is not None})",
                flush=True,
            )

    def _install_pre_reset_hook(self) -> None:
        """Capture pre-reset terminal state/stats ONLY on resetting envs (~1% of N) right before _reset_idx clears them."""
        unwrapped = self.unwrapped
        orig_reset_idx = unwrapped._reset_idx

        def _hooked_reset_idx(env_ids=None):
            if self._capture_pre_reset and env_ids is not None and len(env_ids) > 0:
                with torch.no_grad():
                    ids = env_ids
                    term_all = unwrapped.reset_terminated
                    term = term_all[ids].clone()
                    to = unwrapped.reset_time_outs[ids].clone()
                    ep_len = unwrapped.episode_length_buf[ids].clone()
                    gt = self.goal_term
                    g_mask = self.is_goal[ids]
                    g_succ = ((gt.min_xy_ok[ids[g_mask]] <= 0.5) & ~term[g_mask]).float() if g_mask.any() else None
                    if self.recorder is not None and self._cur_stats is not None:
                        self.record_episodes(ids, self._cur_stats, failed=term_all)
                    S_full = self.reader.state()
                    S_done = tuple(x[ids].clone() for x in S_full)
                    hs = unwrapped.scene["height_scanner"]
                    est_pos_done = hs.estimated_pos_w[ids].clone()
                    est_yaw_done = yaw_of_quat(hs.estimated_quat_w[ids])

                    # Exact timeout bootstrapping computed ONLY on pure-timeout envs (usually 0-5 envs, not all 2048!)
                    boot_mask = to & ~term
                    boot_ids = None
                    v_boot = None
                    if bool(boot_mask.any()):
                        boot_ids = ids[boot_mask]
                        S_b = tuple(x[boot_mask] for x in S_done)
                        v_boot = self._value_for_subset(boot_ids, S_b)
                    self._pre_reset_info = {
                        "ids": ids.clone(),
                        "term": term,
                        "to": to,
                        "ep_len": ep_len,
                        "g_succ": g_succ,
                        "S_done": S_done,
                        "est_pos_done": est_pos_done,
                        "est_yaw_done": est_yaw_done,
                        "boot_ids": boot_ids,
                        "v_boot": v_boot,
                    }
            return orig_reset_idx(env_ids)

        unwrapped._reset_idx = _hooked_reset_idx

    @torch.no_grad()
    def _value_for_subset(self, ids: torch.Tensor, S_sub) -> torch.Tensor:
        """Evaluate Vm / Vfs ONLY on the small subset ``ids`` (used for timeout bootstrapping without scanning all 2048 envs)."""
        dev = self.device
        out = torch.zeros(ids.shape[0], device=dev)
        f_all, phase_all, origin_all = self.motion.current_frame()
        xi_dyn = self.reader.dynamic_context()[ids]
        xi_n = self.mdp.normalize_xi(self.xi_of(ids, xi_dyn))
        goal = self.reader.goal(self.motion.framerate)[ids]
        gpos, gyaw = goal[:, :3], goal[:, 3]
        fk_sub = self.fk_all(S_sub)
        g_m = self.is_goal[ids]
        r_m = ~g_m
        if r_m.any():
            S_r = tuple(x[r_m] for x in S_sub)
            fk_r = tuple(x[r_m] for x in fk_sub)
            r_ids = ids[r_m]
            x_vm = self.critic_input(S_r, f_all[r_ids], phase_all[r_ids], origin_all[r_ids], xi_n[r_m], gpos[r_m], gyaw[r_m], fk_r)
            out[r_m] = self.critic(x_vm)
        if g_m.any():
            S_g = tuple(x[g_m] for x in S_sub)
            fk_g = tuple(x[g_m] for x in fk_sub)
            g_ids = ids[g_m]
            t_norm = (self.unwrapped.episode_length_buf[g_ids].float() * self.mdp.dt / self.mdp.goal_episode_s).clamp(0.0, 1.5)
            x_vg = self.mdp.goal_critic_features(S_g, gpos[g_m], gyaw[g_m], t_norm, self._cur_ptgt[g_ids], self._cur_pvalid[g_ids], xi_n[g_m], fk_g)
            out[g_m] = self.critic_goal(x_vg)
        return out

    def _critic_features_split(self, ptgt: torch.Tensor, pvalid: torch.Tensor):
        """Compute Vm features ONLY on reference envs and Vfs features ONLY on goal envs (2x fewer exact heightmap rays!)."""
        S = self.reader.state()
        f, phase, origin = self.motion.current_frame()
        xi_dyn = self.reader.dynamic_context()
        xi_n = self.mdp.normalize_xi(self.xi_of(self._all_env_ids, xi_dyn))
        goal = self.reader.goal(self.motion.framerate)
        gpos, gyaw = goal[:, :3], goal[:, 3]
        fk = self.fk_all(S)
        r_ids, g_ids = self._ref_ids, self._goal_ids
        S_r = tuple(x[r_ids] for x in S)
        fk_r = tuple(x[r_ids] for x in fk)
        x_vm_r = self.critic_input(S_r, f[r_ids], phase[r_ids], origin[r_ids], xi_n[r_ids], gpos[r_ids], gyaw[r_ids], fk_r)
        S_g = tuple(x[g_ids] for x in S)
        fk_g = tuple(x[g_ids] for x in fk)
        t_norm_g = (self.unwrapped.episode_length_buf[g_ids].float() * self.mdp.dt / self.mdp.goal_episode_s).clamp(0.0, 1.5)
        x_vg_g = self.mdp.goal_critic_features(S_g, gpos[g_ids], gyaw[g_ids], t_norm_g, ptgt[g_ids], pvalid[g_ids], xi_n[g_ids], fk_g)
        return x_vm_r, x_vg_g, S, fk, f, phase

    def _critic_features_now(self, obs_with_plan: torch.Tensor, ptgt: torch.Tensor, pvalid: torch.Tensor):
        """Compute privileged Vm (ref) and Vfs (goal) features at the current real simulator state."""
        S = self.reader.state()
        f, phase, origin = self.motion.current_frame()
        xi_dyn = self.reader.dynamic_context()
        xi_n = self.mdp.normalize_xi(self.xi_of(self._all_env_ids, xi_dyn))
        goal = self.reader.goal(self.motion.framerate)
        gpos, gyaw = goal[:, :3], goal[:, 3]
        fk = self.fk_all(S)
        x_vm = self.critic_input(S, f, phase, origin, xi_n, gpos, gyaw, fk)
        t_norm = (self.unwrapped.episode_length_buf.float() * self.mdp.dt / self.mdp.goal_episode_s).clamp(0.0, 1.5)
        x_vg = self.mdp.goal_critic_features(S, gpos, gyaw, t_norm, ptgt, pvalid, xi_n, fk)
        return x_vm, x_vg, S, fk, f, phase

    def _plan_with_decoded(self, obs: torch.Tensor, planner_obs: torch.Tensor):
        """Run planner (eta_obs=1.0) and return (obs_with_plan, ptgt (N,9,3), pvalid (N,9))."""
        from .planner import AttentionContactPlanner, DepthContactPlanner

        if self.planner_is_depth:
            vis = obs[:, self.depth_spec.obs_slice].view(-1, *self.depth_spec.shape)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=getattr(self, "_planner_bf16", False)):
                out = self.planner(obs[:, : self.targets_slice.start], obs[:, self.goal_slice], vis)
            tgt, valid = DepthContactPlanner.decode(out)
        else:
            points = planner_obs.view(-1, 187, 3)
            tgt, valid = AttentionContactPlanner.decode(
                self.planner(obs[:, : self.targets_slice.start], obs[:, self.goal_slice], points), points
            )
        obs_in = obs.clone()
        obs_in[:, self.targets_slice] = tgt.flatten(1)
        return obs_in, tgt, valid

    def _actor_dist(self, obs_nd: torch.Tensor, depth_u8: torch.Tensor | None) -> Normal:
        """Forward normalized obs (+ optional uint8 depth) through EncoderActorCritic actor -> Normal(mean, std)."""
        x_nd = self.normalize_non_depth(obs_nd)
        if self.has_depth:
            depth_f = depth_u8.float() / 255.0
            z = self.encode_depth(depth_f, amp=True)
            x = torch.cat((x_nd, z), dim=-1)
        else:
            x = x_nd
        mean = self.ac.actor(x)
        std = self.ac.std.clamp(min=float(self.cfg["ppo_min_std"]), max=float(self.cfg["ppo_max_std"]))
        return Normal(mean, std.expand_as(mean))

    @torch.no_grad()
    def _s2_actor_mean(self, obs_nd: torch.Tensor, depth_u8: torch.Tensor | None) -> torch.Tensor:
        """Frozen Stage 2 reference actor mean (for RLHF-style KL/MSE natural-motion anchoring)."""
        x_nd = self.normalize_non_depth(obs_nd)
        if self.has_depth and self._s2_depth_enc is not None:
            depth_f = depth_u8.float() / 255.0
            sl = self.depth_spec.obs_slice
            n = self.pol_norm
            xd = (depth_f.flatten(1) - n._mean[:, sl]) / (n._std[:, sl] + n.eps)
            if self.wm_amp_dtype is not None:
                with torch.autocast("cuda", dtype=self.wm_amp_dtype):
                    z = self._s2_depth_enc(xd.view(-1, *self.depth_spec.shape)).float()
            else:
                z = self._s2_depth_enc(xd.view(-1, *self.depth_spec.shape))
            x = torch.cat((x_nd, z), dim=-1)
        else:
            x = x_nd
        return self._s2_actor(x)

    @torch.no_grad()
    def sync_env_reward_ppo(self, obs1: torch.Tensor, planner_obs1: torch.Tensor, S1):
        """Exact Stage 3 env reward synced with planner targets on ALL envs, respecting the env's track_planned_contact weight."""
        from .mdp import planned_contact_error, targets_to_world

        mdp = self.mdp
        terms = self.unwrapped.reward_manager._termwise_reward_buf["rewards"]
        r = torch.zeros(self.N, device=self.device)
        for n, v in terms.items():
            if n == "track_planned_contact":
                continue
            if float(mdp.w[n]) != 0.0:
                r = r + v * mdp.dt
        obs1_in, ptgt1, pvalid1 = self._plan_with_decoded(obs1, planner_obs1)
        sensor = self.unwrapped.scene["height_scanner"]
        tgt_w = targets_to_world(sensor.estimated_pos_w.clone(), yaw_of_quat(sensor.estimated_quat_w), ptgt1)
        bp, bR = self.kin.forward(*S1)[:2]
        err = planned_contact_error(bp, bR[:, PELVIS], tgt_w, pvalid1)
        sigma = mdp.p["track_planned_contact"]["sigma"]
        w_plan = float(mdp.w["track_planned_contact"]) if float(mdp.w["track_planned_contact"]) > 0.0 else 1.5
        r = r + w_plan * mdp.dt * torch.exp(-err / (sigma**2 * pvalid1.sum(-1).float().clamp(min=1.0)))
        return r, obs1_in, ptgt1, pvalid1

    def recorder_fields(self, progress: torch.Tensor, ctx: dict) -> dict:
        fields = super().recorder_fields(progress, ctx)
        if "stumble_frac" in ctx:
            fields["stumble_frac"] = ctx["stumble_frac"]
        return fields

    def record_episodes(self, done_ids: torch.Tensor, stats: dict, failed: torch.Tensor | None = None) -> None:
        """Strict anti-pollution planner episode filter:
        - Reference episodes: standard Stage 2 clean filter (not failed, start <= 0.1, end >= 0.9).
        - Goal episodes: completely blocked before ``ppo_goal_record_start_iter``; afterwards MUST pass ALL gates:
          (1) zero falls (not failed), (2) reached within ``ppo_planner_goal_max_xy``,
          (3) segment >= 15 steps, (4) stumble_rate <= ``ppo_planner_max_stumble_rate``,
          (5) avg travel speed >= ``ppo_planner_min_speed`` when init_xy >= 1.0 m.
        The rejections are counted per gate (first failing gate) in ``stats["goal_rej_*"]``; only episodes that reached the goal get here.
        """
        from .stage2 import add_episodes

        c = self.cfg
        episodes = self.recorder.finish(
            done_ids, only_successful=True, failed=failed, any_start=c.get("planner_success_any_start", False)
        )
        allow_goal = self.it >= int(c.get("ppo_goal_record_start_iter", 160))
        max_xy = float(c.get("ppo_planner_goal_max_xy", 0.5))
        max_stumble = float(c.get("ppo_planner_max_stumble_rate", 0.025))
        min_speed = float(c.get("ppo_planner_min_speed", 0.25))

        clean_eps = []
        rej = dict.fromkeys(GOAL_REJECT_REASONS, 0)
        for ep in episodes:
            if not ep.is_goal:
                clean_eps.append(ep)
                continue
            travel_s = max(ep.proprio.shape[0] * self.mdp.dt, 0.2)
            if not allow_goal:
                rej["early"] += 1
            elif ep.failed:
                rej["fall"] += 1
            elif ep.min_xy_ok > max_xy:
                rej["dist"] += 1
            elif ep.proprio.shape[0] < 15:
                rej["short"] += 1
            elif ep.stumble_rate > max_stumble:
                rej["stumble"] += 1
            elif ep.init_xy >= 1.0 and (ep.init_xy / travel_s) < min_speed:
                rej["slow"] += 1
            else:
                clean_eps.append(ep)

        added = add_episodes(self.replay, clean_eps)
        stats["rec_episodes"].append(float(added["ref_episodes"] + added["goal_episodes"]))
        stats["rec_samples"].append(float(added["samples"]))
        stats.setdefault("goal_admit", []).append(float(added["goal_episodes"]))
        rej["evicted"] = added["goal_rejected"]  # tile full of episodes with less work per distance
        stats.setdefault("goal_reject", []).append(float(sum(rej.values())))
        for k, v in rej.items():
            stats.setdefault(f"goal_rej_{k}", []).append(float(v))

    @torch.no_grad()
    def _collect_rollout(self, stats: dict) -> dict[str, float]:
        """Collect ``ppo_num_steps_per_env`` on-policy steps and compute GAE returns + separate masked advantages."""
        c, dev = self.cfg, self.device
        T, N = int(c["ppo_num_steps_per_env"]), self.N
        env, reader = self.env, self.reader
        is_goal = self.is_goal
        r_ids, g_ids = self._ref_ids, self._goal_ids
        freeze_norm = bool(c.get("ppo_freeze_pol_norm", True))

        self.ac.eval()
        self.critic.eval()
        self.critic_goal.eval()
        if self.planner is not None:
            self.planner.eval()

        ep_succ_list, ep_len_list, ep_term_list = [], [], []
        obs_in, ptgt, pvalid = self._plan_with_decoded(self.obs, self.planner_obs)
        if self._fast_auto_reset:
            from instinct_mj.tasks.acp.mdp import goal as goal_mdp

            from .mdp import planned_contact_error, targets_to_world

            mdp = self.mdp
            sigma = mdp.p["track_planned_contact"]["sigma"]
            w_plan = float(mdp.w["track_planned_contact"]) if float(mdp.w["track_planned_contact"]) > 0.0 else 1.5
            non_plan_terms = [n for n in self.unwrapped.reward_manager._termwise_reward_buf["rewards"] if n != "track_planned_contact" and float(mdp.w[n]) != 0.0]
            hs = self.unwrapped.scene["height_scanner"]
            self._cur_stats = stats

            for t in range(T):
                x_vm_r, x_vg_g, S, fk, f, phase = self._critic_features_split(ptgt, pvalid)
                if self.recorder is not None:
                    ctx_rec = self.step_context()
                    ep_step_rec = self.unwrapped.episode_length_buf
                    est_pos_rec, est_yaw_rec = hs.estimated_pos_w.clone(), yaw_of_quat(hs.estimated_quat_w)
                    force_z_rec, contact_pos_rec = self.contact_measurement(fk[0][:, :NUM_CONTACT], ep_step_rec == 0, fk[1][:, :NUM_CONTACT])
                    ctx_rec["stumble_frac"] = goal_mdp.stumbling_links(self.unwrapped).mean(-1) * self.goal_term.flag("stumble").float()
                    self.record_step(self.obs, self.planner_obs, est_pos_rec, est_yaw_rec, force_z_rec, contact_pos_rec, f, phase, ctx_rec)
                if not freeze_norm:
                    self.pol_norm.update(obs_in)

                nd = obs_in[:, : self.depth_start]
                depth_u8 = (obs_in[:, self.depth_spec.obs_slice].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).view(N, *self.depth_spec.shape) if self.has_depth else None
                dist = self._actor_dist(nd, depth_u8)
                a = dist.sample()
                logp = dist.log_prob(a).sum(-1)
                v = torch.empty(N, device=dev)
                v[r_ids] = self.critic(x_vm_r)
                v[g_ids] = self.critic_goal(x_vg_g)

                sent_action = a.clone()
                self._cur_ptgt, self._cur_pvalid = ptgt, pvalid
                self._pre_reset_info = {}
                self._capture_pre_reset = True
                obs1, _, dones, extras1 = env.step(a)
                self._capture_pre_reset = False
                a = sent_action

                done = dones.bool()
                S1_post = reader.state()
                pre = self._pre_reset_info

                # Single planner pass on obs1 (already post-reset for done envs -> reused directly for t+1!)
                planner_obs1 = extras1["observations"]["planner"]
                obs1_in, ptgt1, pvalid1 = self._plan_with_decoded(obs1, planner_obs1)

                # Build exact pre-reset S1 / targets for track_planned_contact (only ~1% done envs patched from pre-reset hook)
                S1_eval = S1_post
                ptgt_eval = ptgt1
                pvalid_eval = pvalid1
                est_pos = hs.estimated_pos_w
                est_yaw = yaw_of_quat(hs.estimated_quat_w)
                if pre:
                    d_ids = pre["ids"]
                    S1_eval = tuple(x.clone() for x in S1_post)
                    for x_e, x_d in zip(S1_eval, pre["S_done"]):
                        x_e[d_ids] = x_d
                    ptgt_eval = ptgt1.clone()
                    pvalid_eval = pvalid1.clone()
                    ptgt_eval[d_ids] = ptgt[d_ids]
                    pvalid_eval[d_ids] = pvalid[d_ids]
                    est_pos = est_pos.clone()
                    est_yaw = est_yaw.clone()
                    est_pos[d_ids] = pre["est_pos_done"]
                    est_yaw[d_ids] = pre["est_yaw_done"]

                bad = ~torch.stack([torch.isfinite(x).flatten(1).all(-1) for x in S1_eval]).all(0)
                if bool(bad.any()):
                    S1_eval = tuple(torch.where(bad.view(-1, *[1] * (x0.dim() - 1)), x0, x1) for x0, x1 in zip(S, S1_eval))
                    if bool((bad & ~done).any()):
                        self.unwrapped._reset_idx((bad & ~done).nonzero(as_tuple=False).squeeze(-1))
                    done = done | bad

                # Exact Stage 3 env reward synced with planner targets
                terms = self.unwrapped.reward_manager._termwise_reward_buf["rewards"]
                r_step = torch.zeros(N, device=dev)
                for n in non_plan_terms:
                    r_step = r_step + terms[n] * mdp.dt
                tgt_w = targets_to_world(est_pos, est_yaw, ptgt_eval)
                bp, bR = self.kin.forward(*S1_eval)[:2]
                err = planned_contact_error(bp, bR[:, PELVIS], tgt_w, pvalid_eval)
                r_step = r_step + w_plan * mdp.dt * torch.exp(-err / (sigma**2 * pvalid_eval.sum(-1).float().clamp(min=1.0)))
                r_step = torch.where(bad | ~torch.isfinite(r_step), torch.zeros_like(r_step), r_step)

                # Standard PPO timeout bootstrapping (already evaluated only on timed-out subset in pre-reset hook)
                if pre and pre["boot_ids"] is not None:
                    r_step[pre["boot_ids"]] = r_step[pre["boot_ids"]] + float(c["gamma"]) * pre["v_boot"]

                if pre:
                    ep_len_list.append((pre["ep_len"].float()).mean().item())
                    ep_term_list.append(pre["term"].float().mean().item())
                    if pre["g_succ"] is not None:
                        ep_succ_list.append(pre["g_succ"].mean().item())

                self._roll_nd[t] = nd
                if self.has_depth:
                    self._roll_depth[t] = depth_u8
                self._roll_xvm[t, r_ids] = x_vm_r
                self._roll_xvg[t, g_ids] = x_vg_g
                self._roll_act[t] = a
                self._roll_logp[t] = logp
                self._roll_mu[t] = dist.mean
                self._roll_sigma[t] = dist.stddev
                self._roll_val[t] = v
                self._roll_rew[t] = r_step
                self._roll_done[t] = done

                self.obs, self.planner_obs = obs1, planner_obs1
                obs_in, ptgt, pvalid = obs1_in, ptgt1, pvalid1
                self.sim_steps += N
        else:
            for t in range(T):
                obs_pre, planner_pre = self.obs, self.planner_obs
                ctx = self.step_context()
                ep_step = self.unwrapped.episode_length_buf.clone()
                x_vm_r, x_vg_g, S, fk, f, phase = self._critic_features_split(ptgt, pvalid)

                if self.recorder is not None:
                    sensor = self.unwrapped.scene["height_scanner"]
                    est_pos, est_yaw = sensor.estimated_pos_w.clone(), yaw_of_quat(sensor.estimated_quat_w)
                    force_z, contact_pos = self.contact_measurement(fk[0][:, :NUM_CONTACT], ep_step == 0, fk[1][:, :NUM_CONTACT])

                if not freeze_norm:
                    self.pol_norm.update(obs_in)

                nd = obs_in[:, : self.depth_start]
                depth_u8 = (obs_in[:, self.depth_spec.obs_slice].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).view(N, *self.depth_spec.shape) if self.has_depth else None
                dist = self._actor_dist(nd, depth_u8)
                a = dist.sample()
                logp = dist.log_prob(a).sum(-1)
                v = torch.empty(N, device=dev)
                v[r_ids] = self.critic(x_vm_r)
                v[g_ids] = self.critic_goal(x_vg_g)

                sent_action = a.clone()
                obs1, rew_raw, dones, extras1 = env.step(a)
                a = sent_action

                done = dones.bool()
                terminated = self.unwrapped.reset_terminated.clone()
                time_out = self.unwrapped.reset_time_outs.bool().clone()
                S1 = reader.state()
                bad = ~torch.stack([torch.isfinite(x).flatten(1).all(-1) for x in S1]).all(0)
                S1_clean = tuple(torch.where(bad.view(-1, *[1] * (x0.dim() - 1)), x0, x1) for x0, x1 in zip(S, S1))
                done = done | bad
                terminated = terminated | bad
                contact = reader.contact() if self.read_contact else self.no_contact
                contact = torch.where(bad[:, None], torch.zeros_like(contact), contact)

                # Exact Stage 3 real-env reward synced with planner targets on ALL envs
                r_step, obs1_in, ptgt1, pvalid1 = self.sync_env_reward_ppo(obs1, extras1["observations"]["planner"], S1_clean)
                r_step = torch.where(bad | ~torch.isfinite(r_step), torch.zeros_like(r_step), r_step)

                # Standard PPO timeout bootstrapping (do not penalize 15 s timeouts / clip ends as terminal 0 value)
                boot_mask = time_out & ~terminated
                if bool(boot_mask.any()):
                    boot_ids = boot_mask.nonzero(as_tuple=False).squeeze(-1)
                    self._cur_ptgt, self._cur_pvalid = ptgt1, pvalid1
                    S_b = tuple(x[boot_ids] for x in S1_clean)
                    r_step[boot_ids] = r_step[boot_ids] + float(c["gamma"]) * self._value_for_subset(boot_ids, S_b)

                # Store transition
                self._roll_nd[t] = nd
                if self.has_depth:
                    self._roll_depth[t] = depth_u8
                self._roll_xvm[t, r_ids] = x_vm_r
                self._roll_xvg[t, g_ids] = x_vg_g
                self._roll_act[t] = a
                self._roll_logp[t] = logp
                self._roll_mu[t] = dist.mean
                self._roll_sigma[t] = dist.stddev
                self._roll_val[t] = v
                self._roll_rew[t] = r_step
                self._roll_done[t] = done

                # Measure stumbling BEFORE reset (masked to stumble-enabled terrains: pushing hands/feet on climb/vault/rail is NOT stumbling!)
                from instinct_mj.tasks.acp.mdp import goal as goal_mdp

                ctx["stumble_frac"] = goal_mdp.stumbling_links(self.unwrapped).mean(-1) * self.goal_term.flag("stumble").float()

                # Record episodes for planner hindsight replay BEFORE reset
                any_done = bool(done.any())
                done_ids = done.nonzero(as_tuple=False).squeeze(-1) if any_done else None
                if self.recorder is not None:
                    self.record_step(obs_pre, planner_pre, est_pos, est_yaw, force_z, contact_pos, f, phase, ctx)
                    if done_ids is not None:
                        self.record_episodes(done_ids, stats, failed=terminated)
                self.before_reset(ctx, done, terminated, contact)

                if done_ids is not None:
                    ep_len_list.append((ep_step[done_ids] + 1).float().mean().item())
                    ep_term_list.append(terminated[done_ids].float().mean().item())
                    ended_g = done & is_goal
                    if ended_g.any():
                        gt = self.goal_term
                        ep_succ_list.append(((gt.min_xy_ok <= 0.5) & ~terminated)[ended_g].float().mean().item())
                    obs_reset, extras_reset = env.reset_envs(done_ids)
                    self.obs = torch.where(done[:, None], obs_reset, obs1)
                    self.planner_obs = torch.where(done[:, None], extras_reset["observations"]["planner"], extras1["observations"]["planner"])
                    # Reuse planner outputs for non-done envs; only re-run planner on the reset subset!
                    obs_in, ptgt, pvalid = obs1_in, ptgt1, pvalid1
                    rst_in, rst_t, rst_v = self._plan_with_decoded(self.obs[done_ids], self.planner_obs[done_ids])
                    obs_in[done_ids] = rst_in
                    ptgt[done_ids] = rst_t
                    pvalid[done_ids] = rst_v
                else:
                    self.obs, self.planner_obs = obs1, extras1["observations"]["planner"]
                    obs_in, ptgt, pvalid = obs1_in, ptgt1, pvalid1
                self.sim_steps += N

        # Bootstrap value at t = T for GAE (reuses cached obs_in / ptgt / pvalid, split ref/goal -> 2x fewer rays)
        x_vm_lr, x_vg_lg, _, _, _, _ = self._critic_features_split(ptgt, pvalid)
        v_last = torch.empty(N, device=dev)
        v_last[r_ids] = self.critic(x_vm_lr)
        v_last[g_ids] = self.critic_goal(x_vg_lg)

        gamma, lam = float(c["gamma"]), float(c["lam"])
        adv = torch.zeros(T, N, device=dev)
        gae = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            next_v = v_last if t == T - 1 else self._roll_val[t + 1]
            not_done = (~self._roll_done[t]).float()
            delta = self._roll_rew[t] + gamma * next_v * not_done - self._roll_val[t]
            gae = delta + gamma * lam * not_done * gae
            adv[t] = gae
        ret = adv + self._roll_val

        # Separate advantage normalization for reference envs vs goal envs (ACP Table S6)
        adv_norm = torch.zeros_like(adv)
        ref_mask = ~is_goal
        for mask in (ref_mask, is_goal):
            sub = adv[:, mask]
            adv_norm[:, mask] = (sub - sub.mean()) / (sub.std() + 1e-8)

        self._roll_ret = ret
        self._roll_adv = adv_norm
        return {
            "ref_rew_s": float(self._roll_rew[:, ref_mask].mean() / self.mdp.dt),
            "goal_rew_s": float(self._roll_rew[:, is_goal].mean() / self.mdp.dt),
            "ep_len": sum(ep_len_list) / len(ep_len_list) if ep_len_list else float("nan"),
            "term": sum(ep_term_list) / len(ep_term_list) if ep_term_list else float("nan"),
            "goal_succ": sum(ep_succ_list) / len(ep_succ_list) if ep_succ_list else float("nan"),
        }

    def _ppo_update(self, warm: bool) -> dict[str, float]:
        """Standard clipped PPO epochs with adaptive KL LR and dual critics (Vm + Vfs)."""
        c, dev = self.cfg, self.device
        T, N = int(c["ppo_num_steps_per_env"]), self.N
        M = T * N
        n_mb = int(c["ppo_mini_batches"])
        mb = M // n_mb
        clip_eps = float(c["ppo_clip_param"])
        ent_coef = float(c["ppo_entropy_coef"])
        val_coef = float(c["ppo_value_loss_coef"])
        desired_kl = float(c["ppo_desired_kl"])
        max_gn = float(c["ppo_max_grad_norm"])
        use_clip_v = bool(c["ppo_use_clipped_value_loss"])
        goal_adv_w = float(c.get("ppo_goal_adv_weight", 1.0))

        self.ac.train()
        self.critic.train()
        self.critic_goal.train()

        nd_f = self._roll_nd.reshape(M, -1)
        depth_f = self._roll_depth.reshape(M, *self.depth_spec.shape) if self.has_depth else None
        xvm_f = self._roll_xvm.reshape(M, -1)
        xvg_f = self._roll_xvg.reshape(M, -1)
        act_f = self._roll_act.reshape(M, -1)
        old_logp_f = self._roll_logp.reshape(M)
        old_mu_f = self._roll_mu.reshape(M, -1)
        old_sigma_f = self._roll_sigma.reshape(M, -1)
        old_val_f = self._roll_val.reshape(M)
        ret_f = self._roll_ret.reshape(M)
        adv_f = self._roll_adv.reshape(M)
        is_goal_f = self.is_goal.unsqueeze(0).expand(T, N).reshape(M)

        tot_surr = tot_vm = tot_vg = tot_ent = tot_kl = tot_s2_mse = 0.0
        n_steps = 0
        s2_anchor_coef = float(c.get("ppo_s2_anchor_coef", 0.10))
        skip_actor = warm and bool(c.get("ppo_freeze_actor_during_warmup", True))
        # Precompute frozen Stage-2 actor mean ONCE per rollout (instead of ppo_epochs=5x redundantly!)
        mu_s2_f = self._roll_mu_s2.reshape(M, -1)
        if not skip_actor and s2_anchor_coef > 0.0:
            for b in range(n_mb):
                s_b, e_b = b * mb, M if b == n_mb - 1 else (b + 1) * mb
                mu_s2_f[s_b:e_b] = self._s2_actor_mean(nd_f[s_b:e_b], depth_f[s_b:e_b] if depth_f is not None else None)
        for _ in range(int(c["ppo_epochs"])):
            perm = torch.randperm(M, device=dev)
            for b in range(n_mb):
                idx = perm[b * mb : (b + 1) * mb]
                g_m = is_goal_f[idx]
                r_m = ~g_m

                if skip_actor:
                    surr_loss = torch.zeros((), device=dev)
                    ent_loss = torch.zeros((), device=dev)
                    s2_mse_val = 0.0
                    kl_mean = 0.0
                else:
                    dist = self._actor_dist(nd_f[idx], depth_f[idx] if depth_f is not None else None)
                    logp = dist.log_prob(act_f[idx]).sum(-1)
                    ent = dist.entropy().sum(-1)

                    # KL divergence for adaptive LR schedule (computed over active actor rows)
                    with torch.no_grad():
                        kl_all = (
                            torch.log(dist.stddev / (old_sigma_f[idx] + 1e-8))
                            + (old_sigma_f[idx].square() + (old_mu_f[idx] - dist.mean).square()) / (2.0 * dist.stddev.square() + 1e-8)
                            - 0.5
                        ).sum(-1)
                        kl_mask = r_m if warm else torch.ones_like(g_m)
                        kl_mean = float(kl_all[kl_mask].mean()) if kl_mask.any() else 0.0
                        if desired_kl > 0.0 and kl_mean > 0.0:
                            if kl_mean > desired_kl * 2.0:
                                self.ppo_lr = max(float(c["ppo_lr_min"]), self.ppo_lr / 1.5)
                            elif kl_mean < desired_kl / 2.0:
                                self.ppo_lr = min(float(c["ppo_lr_max"]), self.ppo_lr * 1.5)
                            for pg in self.opt_ppo_actor.param_groups:
                                pg["lr"] = self.ppo_lr * pg["scale"]

                    # Clipped surrogate loss (during Vfs warmup, mask goal envs out of actor gradient!)
                    ratio = torch.exp((logp - old_logp_f[idx]).clamp(-10.0, 10.0))
                    adv_b = adv_f[idx]
                    row_w = torch.where(g_m, torch.zeros_like(adv_b) if warm else torch.full_like(adv_b, goal_adv_w), torch.ones_like(adv_b))
                    surr1 = -adv_b * ratio
                    surr2 = -adv_b * ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
                    surr_loss = (torch.maximum(surr1, surr2) * row_w).sum() / row_w.sum().clamp(min=1.0)
                    ent_loss = (ent * row_w).sum() / row_w.sum().clamp(min=1.0)

                    # RLHF-style Stage 2 natural-motion anchor: penalizes gratuitous gait/arm/waist wobble while allowing targeted adaptation
                    if s2_anchor_coef > 0.0:
                        mu_s2 = mu_s2_f[idx]
                        s2_mse = (self._s2_joint_w * (dist.mean - mu_s2).square()).mean(-1)
                        s2_anchor_loss = (s2_mse * row_w).sum() / row_w.sum().clamp(min=1.0)
                        s2_mse_val = float((dist.mean - mu_s2).detach().square().mean())
                    else:
                        s2_anchor_loss = torch.zeros((), device=dev)
                        s2_mse_val = 0.0

                    actor_loss = surr_loss - ent_coef * ent_loss + s2_anchor_coef * s2_anchor_loss

                    self.opt_ppo_actor.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    gn_a = nn.utils.clip_grad_norm_(
                        [p for pg in self.opt_ppo_actor.param_groups for p in pg["params"]], max_gn
                    )
                    if torch.isfinite(gn_a):
                        self.opt_ppo_actor.step()
                        with torch.no_grad():
                            self.ac.std.data.clamp_(float(c["ppo_min_std"]), float(c["ppo_max_std"]))

                # Critic Vm update on reference rows
                vm_loss = torch.zeros((), device=dev)
                if r_m.any():
                    pred_m = self.critic(xvm_f[idx][r_m])
                    ret_m, old_m = ret_f[idx][r_m], old_val_f[idx][r_m]
                    if use_clip_v:
                        pred_c = old_m + (pred_m - old_m).clamp(-clip_eps, clip_eps)
                        vm_loss = torch.maximum((pred_m - ret_m).square(), (pred_c - ret_m).square()).mean()
                    else:
                        vm_loss = (pred_m - ret_m).square().mean()
                    self.opt_ppo_vm.zero_grad(set_to_none=True)
                    (val_coef * vm_loss).backward()
                    if torch.isfinite(nn.utils.clip_grad_norm_(self.critic.parameters(), max_gn)):
                        self.opt_ppo_vm.step()

                # Critic Vfs update on goal rows (no value clipping during Vfs warmup so Vfs converges rapidly!)
                vg_loss = torch.zeros((), device=dev)
                if g_m.any():
                    pred_g = self.critic_goal(xvg_f[idx][g_m])
                    ret_g, old_g = ret_f[idx][g_m], old_val_f[idx][g_m]
                    if use_clip_v and not warm:
                        pred_c = old_g + (pred_g - old_g).clamp(-clip_eps, clip_eps)
                        vg_loss = torch.maximum((pred_g - ret_g).square(), (pred_c - ret_g).square()).mean()
                    else:
                        vg_loss = (pred_g - ret_g).square().mean()
                    self.opt_ppo_vg.zero_grad(set_to_none=True)
                    (val_coef * vg_loss).backward()
                    if torch.isfinite(nn.utils.clip_grad_norm_(self.critic_goal.parameters(), max_gn)):
                        self.opt_ppo_vg.step()

                tot_surr += float(surr_loss.detach())
                tot_vm += float(vm_loss.detach())
                tot_vg += float(vg_loss.detach())
                tot_ent += float(ent_loss.detach())
                tot_kl += kl_mean
                tot_s2_mse += s2_mse_val
                n_steps += 1

        s2_rad = ((tot_s2_mse / n_steps) ** 0.5) * 0.25
        return {
            "surr": tot_surr / n_steps,
            "vm": tot_vm / n_steps,
            "vg": tot_vg / n_steps,
            "ent": tot_ent / n_steps,
            "kl": tot_kl / n_steps,
            "lr": self.ppo_lr,
            "std": float(self.ac.std.detach().mean()),
            "s2_rad": s2_rad,
        }

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        del init_at_random_ep_len
        if not getattr(self, "training_ready", False):
            self.setup_training()
        c = self.cfg
        self.unwrapped.cfg.auto_reset = bool(self._fast_auto_reset)
        t_start = time.time() - self.wall_offset
        t_log = time.time()
        it_log = self.it
        stats = {"rec_episodes": [], "rec_samples": []}
        planner_last: dict[str, float] = {}

        while self.it < num_learning_iterations:
            warm = self.it < int(c["ppo_vfs_warmup_iters"])
            roll_m = self._collect_rollout(stats)
            ppo_m = self._ppo_update(warm)

            if (
                self.planner_trainer is not None
                and self.it >= int(c["ppo_planner_freeze_iters"])
                and self.replay.ref_size >= int(c.get("ppo_planner_min_ref_samples", 40000))
            ):
                pl = self.planner_update()
                if pl is not None:
                    planner_last = pl

            self.it += 1
            if self.it % int(c["log_interval"]) == 0 or self.it == 1 or self.it == num_learning_iterations:
                now = time.time()
                dt_log = max(now - t_log, 1e-6)
                ips = (self.it - it_log) / dt_log
                t_log, it_log = now, self.it
                gt, goal = self.goal_term, self.is_goal
                lv_mean = float(gt.level[goal].float().mean())
                pl_drift = self.planner_trainer.anchor_rms_drift() if self.planner_trainer is not None else 0.0
                g_ok = int(sum(stats.get("goal_admit", [])))
                g_rej = int(sum(stats.get("goal_reject", [])))
                g_why = {k: int(sum(stats.get(f"goal_rej_{k}", []))) for k in GOAL_REJECT_REASONS}
                pl_goal_sz = self.replay.goal_size if self.replay is not None else 0
                pl_ref_sz = self.replay.ref_size if self.replay is not None else 0
                if self.writer is not None:
                    for k, v in {
                        **roll_m,
                        **ppo_m,
                        "level_mean": lv_mean,
                        "replay_goal": float(pl_goal_sz),
                        "replay_ref": float(pl_ref_sz),
                        "planner_anchor_drift": pl_drift,
                        "goal_admit": float(g_ok),
                        "goal_reject": float(g_rej),
                        **{f"goal_reject_{k}": float(v) for k, v in g_why.items()},
                    }.items():
                        if v == v:
                            self.writer.add_scalar(f"stage3_ppo/{k}", v, self.it)
                    for k, v in planner_last.items():
                        self.writer.add_scalar(f"planner/{k}", v, self.it)
                    for t_idx, name in enumerate(self.unwrapped.cfg.scene.arena.types):
                        sel = goal & (gt.terrain_type == t_idx)
                        if sel.any():
                            self.writer.add_scalar(f"terrain_level/{name}", float(gt.level[sel].float().mean()), self.it)
                            self.writer.add_scalar(f"terrain_success_ema/{name}", float(gt.success_ema[sel].mean()), self.it)
                pl_aff = planner_last.get("affordance", float("nan"))
                pl_occ = planner_last.get("occupancy", float("nan"))
                pl_acc = planner_last.get("occ_acc", float("nan"))
                mem_gb = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                print(
                    f"it {self.it:5d} | {(now - t_start)/3600:.3f} h | warm {int(warm)} | kl {ppo_m['kl']:.4f} lr {ppo_m['lr']:.1e} std {ppo_m['std']:.3f} s2 {ppo_m['s2_rad']:.3f}r "
                    f"| vm {ppo_m['vm']:.3f} vg {ppo_m['vg']:.3f} | ref_r {roll_m['ref_rew_s']:.2f} goal_r {roll_m['goal_rew_s']:.2f} "
                    f"succ {roll_m['goal_succ']:.3f} term {roll_m['term']:.2f} | lv {lv_mean:.2f} "
                    f"| pl goal {pl_goal_sz}({g_ok}/{g_ok+g_rej}) rej {','.join(f'{k}:{v}' for k, v in g_why.items() if v) or '-'} ref {pl_ref_sz} aff {pl_aff:.3f} occ {pl_occ:.3f} acc {pl_acc:.3f} drift {pl_drift:.4f} "
                    f"| {ips:.2f} it/s mem {mem_gb:.1f}G",
                    flush=True,
                )
                stats = {"rec_episodes": [], "rec_samples": [], "goal_admit": [], "goal_reject": []}

            if self.it % int(c["save_interval"]) == 0 or self.it == num_learning_iterations:
                self.wall_offset = time.time() - t_start
                self.save(os.path.join(self.log_dir, f"model_{self.it}.pt"))

    def save(self, path: str, infos=None) -> None:
        super().save(path, infos={"stage": "3_ppo", **(infos or {})})
        sidecar = self._sidecar(path)
        ck = torch.load(sidecar, map_location="cpu", weights_only=False)
        ck.pop("wm", None)
        ck.pop("opt_wm", None)
        ck.update({
            "stage3_ppo": True,
            "opt_ppo_actor": self.opt_ppo_actor.state_dict(),
            "opt_ppo_vm": self.opt_ppo_vm.state_dict(),
            "opt_ppo_vg": self.opt_ppo_vg.state_dict(),
            "ppo_lr": self.ppo_lr,
            "planner_anchor": (
                [t.cpu() for t in self.planner_trainer._anchor_params]
                if (self.planner_trainer is not None and self.planner_trainer._anchor_params is not None)
                else None
            ),
            "s2_actor": {k: v.cpu() for k, v in self._s2_actor.state_dict().items()},
            "s2_depth_enc": ({k: v.cpu() for k, v in self._s2_depth_enc.state_dict().items()} if self._s2_depth_enc is not None else None),
        })
        torch.save(ck, sidecar)

    def load(self, path: str):
        from .runner import ACPRunner

        infos = ACPRunner.load(self, path)
        if self.cfg["restart_iteration"] and not (isinstance(infos, dict) and infos.get("stage") == "3_ppo"):
            self.it = 0
        elif isinstance(infos, dict) and infos.get("stage") == "3_ppo":
            self.it = self.checkpoint_it
        return infos
