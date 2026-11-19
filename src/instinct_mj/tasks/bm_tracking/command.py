"""Multi-clip extension of mjlab's BeyondMimic motion command."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.managers import CommandTerm
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg

from .dataset import FPS, PackedMotion, TrackingDataset


@dataclass(kw_only=True)
class MultiMotionCommandCfg(MotionCommandCfg):
    dataset: str
    clips: tuple[str, ...] = ()
    track_metrics: bool = True

    def build(self, env):
        return MultiMotionCommand(self, env)


class MultiMotionCommand(MotionCommand):
    cfg: MultiMotionCommandCfg

    def __init__(self, cfg: MultiMotionCommandCfg, env):
        # The upstream loader takes a single file. Inherited observations, metrics,
        # state writing and rewards operate on the same packed frame indexing.
        CommandTerm.__init__(self, cfg, env)
        self.robot = env.scene[cfg.entity_name]
        self.robot_anchor_body_index = self.robot.body_names.index(cfg.anchor_body_name)
        self.motion_anchor_body_index = cfg.body_names.index(cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(cfg.body_names, preserve_order=True)[0], device=self.device,
        )
        self.dataset = TrackingDataset(cfg.dataset, cfg.clips)
        self.motion = PackedMotion(
            self.dataset, self.robot.cfg.spec_fn(), self.robot.joint_names, cfg.body_names, self.device,
        )
        self.tile_origins = torch.as_tensor(self.dataset.origins, dtype=torch.float32, device=self.device)
        self.clip_tiles = torch.as_tensor(self.dataset.clip_tiles, device=self.device)
        self.clip_ids = torch.arange(self.num_envs, device=self.device) % len(self.dataset.clips)
        self.time_steps = self.motion.starts[self.clip_ids].clone()
        self.preview_steps = torch.tensor((2, 5, 10), device=self.device)
        self._next_frame = torch.ones_like(self.time_steps, dtype=torch.bool)
        self._sync_origins(torch.arange(self.num_envs, device=self.device))
        self.body_pos_relative_w = self.body_pos_w.clone()
        self.body_quat_relative_w = self.body_quat_w.clone()
        self._pending_forward = False

        counts = (self.motion.lengths + FPS - 1) // FPS
        first_bin = counts.cumsum(0) - counts
        self.first_bin = first_bin
        self.bin_count = int(counts.sum())
        self.bin_clip = torch.repeat_interleave(torch.arange(len(counts), device=self.device), counts)
        bins = torch.arange(self.bin_count, device=self.device)
        self.bin_phase = bins - first_bin[self.bin_clip]
        last_bin = (first_bin + counts - 1)[self.bin_clip]
        offsets = torch.arange(cfg.adaptive_kernel_size, device=self.device)
        self.smoothing_bins = torch.minimum(bins[:, None] + offsets, last_bin[:, None])
        self.kernel = cfg.adaptive_lambda ** offsets
        self.kernel = self.kernel / self.kernel.sum()
        self.bin_failed_count = torch.zeros(self.bin_count, device=self.device)
        self._current_bin_failed = torch.zeros_like(self.bin_failed_count)
        for name in (
            "error_anchor_pos", "error_anchor_rot", "error_anchor_lin_vel", "error_anchor_ang_vel",
            "error_body_pos", "error_body_rot", "error_body_lin_vel", "error_body_ang_vel",
            "error_joint_pos", "error_joint_vel", "sampling_entropy", "sampling_top1_prob",
            "sampling_top1_bin",
        ):
            if cfg.track_metrics:
                self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    @property
    def frames(self):
        return self.time_steps - self.motion.starts[self.clip_ids]

    @property
    def last_frame(self):
        return self.motion.starts[self.clip_ids] + self.motion.lengths[self.clip_ids] - 1

    def _sync_origins(self, env_ids):
        self._env.scene.env_origins[env_ids] = self.tile_origins[self.clip_tiles[self.clip_ids[env_ids]]]

    def _adaptive_sampling(self, env_ids):
        clip = self.clip_ids[env_ids]
        bins = self.first_bin[clip] + self.frames[env_ids] // FPS
        failed = self._env.termination_manager.terminated[env_ids]
        self._current_bin_failed.scatter_add_(0, bins, failed.float())
        weights = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / self.bin_count
        weights = (weights[self.smoothing_bins] * self.kernel).sum(-1)
        selected = torch.multinomial(weights, len(env_ids), replacement=True)
        self._assign_sample(env_ids, selected)
        if not self.cfg.track_metrics:
            return
        probabilities = weights / weights.sum()
        entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum()
        pmax, imax = probabilities.max(0)
        self.metrics["sampling_entropy"].fill_(entropy / math.log(max(self.bin_count, 2)))
        self.metrics["sampling_top1_prob"].fill_(pmax)
        self.metrics["sampling_top1_bin"].fill_(imax.float() / self.bin_count)

    def _assign_sample(self, env_ids, bins):
        clip = self.bin_clip[bins]
        start = self.bin_phase[bins] * FPS
        count = (self.motion.lengths[clip] - start).clamp(max=FPS)
        phase = start + (torch.rand(len(bins), device=self.device) * count).long()
        self.clip_ids[env_ids] = clip
        self.time_steps[env_ids] = self.motion.starts[clip] + phase
        self._sync_origins(env_ids)

    def _uniform_sampling(self, env_ids):
        self._assign_sample(env_ids, torch.randint(self.bin_count, (len(env_ids),), device=self.device))

    def _resample_command(self, env_ids):
        if self.cfg.sampling_mode == "adaptive":
            self._adaptive_sampling(env_ids)
        elif self.cfg.sampling_mode == "uniform":
            self._uniform_sampling(env_ids)
        else:
            self.time_steps[env_ids] = self.motion.starts[self.clip_ids[env_ids]]
            self._sync_origins(env_ids)
        self._write_current_frame(env_ids)
        self._next_frame[env_ids] = False
        self._pending_forward = True

    def reset_to_frame(self, env_ids, frame):
        clip = self.clip_ids[env_ids]
        frame = (self.motion.lengths[clip] - 1).clamp(max=frame)
        self.time_steps[env_ids] = self.motion.starts[clip] + frame
        self._write_current_frame(env_ids)

    def _write_current_frame(self, env_ids):
        self._write_reference_state_to_sim(
            env_ids, self.body_pos_w[env_ids, 0], self.body_quat_w[env_ids, 0],
            self.body_lin_vel_w[env_ids, 0], self.body_ang_vel_w[env_ids, 0],
            self.joint_pos[env_ids], self.joint_vel[env_ids],
        )

    def _update_command(self, env_ids=None):
        # Reset-path rows already have the correct phase. The first policy
        # observation after every reset must see that phase, including frame 0.
        if env_ids is None:
            self.time_steps = torch.minimum(self.time_steps + self._next_frame, self.last_frame)
            self._next_frame.fill_(True)
            if self.cfg.sampling_mode == "adaptive":
                self.bin_failed_count.lerp_(self._current_bin_failed, self.cfg.adaptive_alpha)
                self._current_bin_failed.zero_()
        else:
            self._next_frame[env_ids] = True
        if self._pending_forward:
            self._pending_forward = False
            self._env.sim.forward()
        self.update_relative_body_poses()

    def _update_metrics(self):
        if not self.cfg.track_metrics:
            return
        super()._update_metrics()
        # During auto-reset the robot already occupies its new tile while the
        # relative pose buffer still belongs to the previous clip.
        for name in ("error_body_pos", "error_body_rot"):
            self.metrics[name].masked_fill_(~self._next_frame, 0)

    def create_gui(self, name, server, get_env_idx, on_change=None, request_action=None):
        # The single-clip scrubber indexes a global timeline. Keep inherited
        # ghost drawing with the current clip's tile and frame.
        return None


def clip_finished(env):
    motion = env.command_manager.get_term("motion")
    return motion.time_steps >= motion.last_frame
