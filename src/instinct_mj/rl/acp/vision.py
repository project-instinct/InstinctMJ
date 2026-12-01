"""Depth-image observation helpers for ACP (history reconstruction, clean decoding, visual latent decoder).

Used when the ACP tracker observes a multi-frame depth history stack ``(C, H, W)`` (either replacing the 9 x 7 tracker
height scan or paired with it for overhang / tunnel tasks). The replay buffer stores only ONE quantized ``uint8`` frame
per control step (``(H, W)`` at ``s_t`` and pre-reset ``s_{t+1}``) plus the per-episode integer camera delay, and
reconstructs the exact ``(C, H, W)`` history stacks on demand (same episode-start backfill as ``AsyncCircularBuffer``
and ``delayed_visualizable_image``) at 1/C the GPU memory of storing full stacks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from instinct_rl.utils.utils import get_obs_slice

from instinct_mj.utils.noise import CropAndResizeCfg, DepthNormalizationCfg

DEPTH_SCALE = 255.0


@dataclass(frozen=True)
class DepthSpec:
    """Layout and history geometry of the policy's ``depth_image`` observation term."""

    channels: int
    height: int
    width: int
    skip: int
    max_delay: int
    obs_slice: slice
    recon_clean: bool = True

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.channels, self.height, self.width)

    @property
    def frame_shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def flat_dim(self) -> int:
        return self.channels * self.height * self.width

    @property
    def history_back(self) -> int:
        """Maximum steps into the past needed to reconstruct a full depth history stack."""
        return (self.channels - 1) * self.skip + self.max_delay

    def frame_offsets(self, device: str | torch.device) -> torch.Tensor:
        """(C,) lookback offsets in control steps, oldest first (matches ``delayed_visualizable_image.frame_offset``)."""
        return torch.flip(torch.arange(0, self.channels * self.skip, self.skip, device=device, dtype=torch.long), dims=(0,))


def inspect_depth_spec(env, obs_format: dict, *, recon_clean: bool = True) -> DepthSpec | None:
    """Inspect the live unwrapped env and ``obs_format['policy']``; return ``None`` if there is no ``depth_image`` term."""
    policy_fmt = obs_format["policy"]
    if "depth_image" not in policy_fmt:
        return None
    depth_sl, depth_shape = get_obs_slice(policy_fmt, "depth_image")
    if len(depth_shape) != 3:
        raise ValueError(f"Expected 3-D (C, H, W) depth_image observation, got shape {depth_shape}")
    C, H, W = (int(x) for x in depth_shape)
    term_cfg = env.cfg.observations["policy"].terms["depth_image"]
    params = term_cfg.params
    skip = max(int(params.get("history_skip_frames", 1)), 1)
    delay_range = params.get("delayed_frame_ranges", (0, 0))
    max_delay = int(delay_range[1]) if delay_range is not None else 0
    if C == 1 and "history" not in params.get("data_type", ""):
        skip, max_delay = 1, 0
    cam = env.scene["camera"]
    has_random_noise = any(
        not isinstance(stage, (DepthNormalizationCfg, CropAndResizeCfg)) for stage in getattr(cam, "noise_pipeline", ())
    )
    return DepthSpec(
        channels=C,
        height=H,
        width=W,
        skip=skip,
        max_delay=max_delay,
        obs_slice=depth_sl,
        recon_clean=bool(recon_clean and has_random_noise),
    )


def quantize_depth(x: torch.Tensor) -> torch.Tensor:
    """Normalized depth in [0, 1] -> uint8 in [0, 255]."""
    return (x.clamp(0.0, 1.0) * DEPTH_SCALE).round().to(torch.uint8)


def dequantize_depth(x: torch.Tensor) -> torch.Tensor:
    """Quantized uint8 depth -> float32 in [0, 1]."""
    return x.float() * (1.0 / DEPTH_SCALE)


def read_camera_noised_frame(cam) -> torch.Tensor:
    """Latest processed noised depth frame (N, H, W) in [0, 1] from a ``NoisyGroupedRayCasterCamera``."""
    return cam.data.output["distance_to_image_plane_noised"][..., 0]


def read_camera_clean_frame(cam) -> torch.Tensor:
    """Clean processed depth frame (N, H, W) in [0, 1]: applies only ``DepthNormalizationCfg`` and ``CropAndResizeCfg``
    from ``cam.noise_pipeline`` to the raw ``distance_to_image_plane``."""
    raw = cam.data.output["distance_to_image_plane"].clone()
    ids = torch.arange(raw.shape[0], device=raw.device)
    x = raw
    for stage in cam.noise_pipeline:
        if isinstance(stage, (DepthNormalizationCfg, CropAndResizeCfg)):
            x = stage.func(x, stage, ids)
    return x[..., 0]


def read_depth_delay(env) -> torch.Tensor:
    """Per-env integer camera delay (N,) ``uint8`` matching ``delayed_visualizable_image``'s index arithmetic:
    ``int(hist_len - 1 - offset - d) == hist_len - 1 - offset - ceil(d)`` for non-negative float ``d``."""
    om = env.observation_manager
    term_names = om._group_obs_term_names["policy"]
    idx = term_names.index("depth_image")
    term_cfg = om._group_obs_term_cfgs["policy"][idx]
    delayed = getattr(term_cfg.func, "_num_delayed_frames", None)
    if delayed is None:
        return torch.zeros(env.num_envs, dtype=torch.uint8, device=env.device)
    return torch.ceil(delayed).to(torch.uint8).clone()


def reconstruct_depth_stack(
    buf,
    age: torch.Tensor,
    env: torch.Tensor,
    offsets: torch.Tensor,
    *,
    frame_key: str = "depth_frame",
    delay: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reconstruct ``(B, C, H, W)`` float32 depth stacks at state ``s`` of buffered transitions ``(age, env)``.

    Matches ``AsyncCircularBuffer`` + ``delayed_visualizable_image`` exactly (up to 1/255 uint8 quantization):
    lookbacks beyond the episode start clamp to the episode's first frame (backfill).
    """
    row = buf._row(age)
    ep = buf.data["ep_step"][row, env].long()  # (B,)
    d = buf.data["depth_delay"][row, env].long() if delay is None else delay.long()  # (B,)
    off = offsets.unsqueeze(0) + d.unsqueeze(-1)  # (B, C)
    back = torch.minimum(off, ep.unsqueeze(-1))
    back = torch.minimum(back, age.unsqueeze(-1))
    rows = buf._row(age.unsqueeze(-1) - back)  # (B, C)
    frames = buf.data[frame_key][rows, env.unsqueeze(-1)]  # (B, C, H, W) uint8
    return dequantize_depth(frames)


def reconstruct_depth1_stack(
    buf,
    age: torch.Tensor,
    env: torch.Tensor,
    offsets: torch.Tensor,
    *,
    frame_key: str = "depth_frame",
    frame1_key: str = "depth1_frame",
    delay: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reconstruct ``(B, C, H, W)`` float32 depth stacks at pre-reset state ``s1`` of buffered transitions ``(age, env)``.

    Uses ``frame1_key`` wherever total lookback ``offset + delay == 0`` (the transition's pre-reset end frame) and
    ``frame_key`` for earlier frames (clamped to the episode start ``ep_step``). Valid even on terminal transitions.
    """
    row = buf._row(age)
    ep = buf.data["ep_step"][row, env].long()  # (B,)
    d = buf.data["depth_delay"][row, env].long() if delay is None else delay.long()  # (B,)
    off = offsets.unsqueeze(0) + d.unsqueeze(-1)  # (B, C)
    use_s1 = off == 0
    back_from_s = torch.minimum((off - 1).clamp_min(0), ep.unsqueeze(-1))
    back_from_s = torch.minimum(back_from_s, age.unsqueeze(-1))
    rows = buf._row(age.unsqueeze(-1) - back_from_s)  # (B, C)
    env_e = env.unsqueeze(-1)
    past = buf.data[frame_key][rows, env_e]  # (B, C, H, W) uint8
    cur1 = buf.data[frame1_key][row, env].unsqueeze(1).expand_as(past)  # (B, C, H, W) uint8
    frames = torch.where(use_s1.unsqueeze(-1).unsqueeze(-1), cur1, past)
    return dequantize_depth(frames)


class DepthLatentDecoder(nn.Module):
    """Training-only convolutional decoder from visual latent ``z`` to processed depth stack ``(B, channels, H, W)``
    in ``[0, 1]``. Works for any ``(H, W)`` (e.g. ``(20, 30)``, ``(30, 20)``, ``(18, 32)``) via bilinear upsampling
    + Conv2d (no checkerboard artifacts, ``torch.compile`` and CUDA-graph safe)."""

    def __init__(self, latent_dim: int, channels: int, height: int, width: int):
        super().__init__()
        self.height, self.width = int(height), int(width)
        self.h0 = max(1, math.ceil(self.height / 4))
        self.w0 = max(1, math.ceil(self.width / 4))
        self.h1 = max(1, math.ceil(self.height / 2))
        self.w1 = max(1, math.ceil(self.width / 2))
        self.fc = nn.Sequential(nn.Linear(latent_dim, 32 * self.h0 * self.w0), nn.ELU())
        self.conv1 = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.ELU())
        self.conv2 = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ELU())
        self.out = nn.Conv2d(16, channels, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        from instinct_mj.rl.supermimic import networks

        amp_dtype = networks.AMP_DTYPE
        with torch.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None and z.is_cuda):
            h = self.fc(z).view(-1, 32, self.h0, self.w0)
            h = F.interpolate(h, size=(self.h1, self.w1), mode="bilinear", align_corners=False)
            h = self.conv1(h)
            h = F.interpolate(h, size=(self.height, self.width), mode="bilinear", align_corners=False)
            h = self.conv2(h)
            return torch.sigmoid(self.out(h)).float()
