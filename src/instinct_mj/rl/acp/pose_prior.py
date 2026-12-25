"""Frozen motion prior of the Stage 3 goal-reaching rollouts: distance of a robot state to the reference frame of the most similar SITUATION.

The goal terms say where to go, not how to move, and BPTT follows every shortcut they leave open (dragging the shins over an edge, diving onto a
platform). Nearest-pose distance as a reward: PDF-HR (arXiv 2602.04851), here with the joint and body velocities, and computed on the reference clips
themselves instead of a fitted distance field. Nothing is trained, so the policy has no discriminator to exploit (a frozen AMP discriminator fails
that way: SMP, arXiv 2512.03028).

The frame is chosen by the terrain around the pelvis AND the motion, the reward only looks at the motion: in front of a 0.35 m edge the state is
compared with the clips that step onto a 0.35 m platform. Without the terrain a robot that stumbled there passed as one climbing 0.76 m on its hands.
"""

from __future__ import annotations

import torch
from torch import nn

from ..supermimic.rotations import mv

W_QD, W_UP, W_V, W_W, W_Z = 0.05, 1.0, 0.3, 0.1, 2.0
"""ACP-unspecified: weights of joint velocity [s], body up axis, body linear [s] and angular [s] velocity and pelvis height above the ground under it
[1/m] against the joint angles [rad]."""
W_TERRAIN = 8.0
"""ACP-unspecified: weight [1/m] of the RMS difference of the terrain heights in the choice of the reference frame."""
CONTEXT_X, CONTEXT_Y = (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8), (-0.2, 0.0, 0.2)
"""ACP-unspecified: points [m] of the terrain context in the pelvis yaw frame (0.1 m grid of the planner scan: +-0.8 x +-0.5 m)."""
CONTEXT_MAX = 1.4
"""Depth below the pelvis [m] at which the context saturates (pits)."""


def terrain_context(scan: torch.Tensor) -> torch.Tensor:
    """(B, 18) pelvis height above the terrain at the context points, from the planner scan (B, 187 = 11 x 17, y-major, ``pelvis_z - ground - 0.5``)."""
    ix = slice(round((CONTEXT_X[0] + 0.8) / 0.1), round((CONTEXT_X[-1] + 0.8) / 0.1) + 1, 2)  # slices: index lists would be copied to the GPU inside the
    iy = slice(round((CONTEXT_Y[0] + 0.5) / 0.1), round((CONTEXT_Y[-1] + 0.5) / 0.1) + 1, 2)  # captured CUDA graph
    return (scan.view(-1, 11, 17)[:, iy, ix].flatten(1) + 0.5).clamp(max=CONTEXT_MAX)


_UNDER = CONTEXT_Y.index(0.0) * len(CONTEXT_X) + CONTEXT_X.index(0.0)  # the point under the pelvis


def prior_features(S, joints: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
    """(B, F) heading- and position-invariant features of the states ``S`` = (p, R, v, w, q, qd): joint angles and velocities of ``joints``, the world up
    axis and the linear / angular velocity in the root frame, the height above the ground, scaled so that the squared distance is in rad^2."""
    p, R, v, w, q, qd = S
    Rt = R.transpose(-1, -2)
    x = [q[:, joints], W_QD * qd[:, joints], W_UP * Rt[..., 2], W_V * mv(Rt, v), W_W * mv(Rt, w)]
    if context is not None:  # (the terrain has no gradient, the pelvis height does)
        x.append(W_Z * (context[:, _UNDER].detach() + p[:, 2] - p[:, 2].detach()).unsqueeze(-1))
    return torch.cat(x, -1)


class ReferencePrior(nn.Module):
    def __init__(self, S_ref, joints: torch.Tensor, stride: int = 2, context: torch.Tensor | None = None):
        super().__init__()
        ctx = None if context is None else context[::stride]
        x = prior_features(tuple(s[::stride] for s in S_ref), joints, ctx)
        key = x if ctx is None else torch.cat((x, self._terrain_key(ctx)), -1)
        ok = torch.isfinite(key).all(-1)
        self.register_buffer("joints", joints.clone(), persistent=False)
        self.register_buffer("ref", x[ok], persistent=False)
        self.register_buffer("key", key[ok], persistent=False)
        self.register_buffer("key_sq", key[ok].square().sum(-1), persistent=False)

    @staticmethod
    def _terrain_key(ctx: torch.Tensor) -> torch.Tensor:
        return ctx * (W_TERRAIN / ctx.shape[-1] ** 0.5)

    def nearest(self, x: torch.Tensor, context: torch.Tensor | None = None, chunk: int = 2048) -> torch.Tensor:
        """(B,) index of the reference frame closest in motion features ``x`` and terrain ``context``."""
        with torch.no_grad():
            key = x if context is None else torch.cat((x, self._terrain_key(context)), -1)
            return torch.cat([(self.key_sq - 2.0 * (y @ self.key.T)).argmin(-1) for y in torch.nan_to_num(key.detach()).split(chunk)])

    def distance2(self, S, context: torch.Tensor | None = None, chunk: int = 2048) -> torch.Tensor:
        """(B,) squared distance [rad^2] of the motion to the chosen reference frame. The choice is not differentiated: the gradient pulls the state
        towards that frame."""
        x = prior_features(S, self.joints, context)
        return (x - self.ref[self.nearest(x, context, chunk)]).square().sum(-1)


def prior_reward(d2: torch.Tensor, sigma: float) -> torch.Tensor:
    """1 / (1 + d^2 / sigma^2), in (0, 1]: unlike exp(-d^2 / sigma^2) it keeps a gradient far away from the references."""
    return 1.0 / (1.0 + d2 / sigma**2)
