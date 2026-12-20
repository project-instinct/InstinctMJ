"""NablaMimic / NablaPO gradient stabilization and PODS target-regression operators."""

from __future__ import annotations

import torch


class _ClipRowsToMedian(torch.autograd.Function):
    """Per-sample median-relative cotangent norm clipper (NablaMimic / NablaPO)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, kappa: float, stats: list | None):
        ctx.kappa = float(kappa)
        ctx.stats = stats
        return x

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        kappa = ctx.kappa
        if kappa <= 0.0:
            return g, None, None
        flat = g.reshape(g.shape[0], -1)
        finite = torch.isfinite(flat).all(dim=-1)
        safe = torch.where(finite.unsqueeze(-1), flat, torch.zeros_like(flat))
        norms = safe.norm(dim=-1)
        # Fixed-size lower median of positive rows. Boolean indexing would
        # synchronize the host to determine the number of active samples.
        med = torch.nanmedian(norms.masked_fill(norms <= 0, torch.nan)).nan_to_num(nan=0.0)
        cap = (kappa * med).clamp(min=1e-12)
        over = norms > cap
        scale = torch.where(over, cap / norms.clamp(min=1e-12), torch.ones_like(norms))
        out = (safe * scale.unsqueeze(-1)).view_as(g)
        if ctx.stats is not None:
            nonfin = int((~finite).sum().item())
            ctx.stats.append((float(over.float().mean().item()), float(med.item()), nonfin))
        return out, None, None


def clip_rows_to_median(x: torch.Tensor, kappa: float, stats: list | None = None) -> torch.Tensor:
    if kappa <= 0.0:
        return x
    return _ClipRowsToMedian.apply(x, kappa, stats)


@torch.no_grad()
def pods_compute_targets(
    grad_a: torch.Tensor,
    a_pi: torch.Tensor,
    act_scale: torch.Tensor,
    kappa: float,
    step_rms: float,
    action_bound: float = 0.0,
    row_weight: torch.Tensor | None = None,
    max_delta_rad: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Build PODS-style multistep action targets ``tgt = a_pi + eta * (-dL/da)``."""
    g_raw = -grad_a
    finite = torch.isfinite(g_raw).all(dim=-1)
    g = torch.where(finite.unsqueeze(-1), g_raw, torch.zeros_like(g_raw))
    norms = (g * act_scale).norm(dim=-1)
    if row_weight is not None:
        rw_safe = torch.where(torch.isfinite(row_weight), row_weight.clamp(min=0.0), torch.zeros_like(row_weight))
    else:
        rw_safe = None
    w_base = finite.float() if rw_safe is None else (finite.float() * rw_safe)
    pos = norms[(w_base > 0.05) & (norms > 0)]
    if pos.numel() == 0:
        pos = norms[finite & (norms > 0)]
    if pos.numel() == 0:
        return a_pi.clone(), torch.zeros_like(norms), {"pods_clip_frac": 0.0, "pods_eta": 0.0, "pods_med_norm": 0.0, "pods_nonfin": int((~finite).sum().item())}
    med = pos.median()
    if kappa > 0.0:
        cap = (kappa * med).clamp(min=1e-12)
        over = norms > cap
        scale = torch.where(over, cap / norms.clamp(min=1e-12), torch.ones_like(norms))
        g = g * scale.unsqueeze(-1)
        clip_frac = float(over.float().mean().item())
    else:
        clip_frac = 0.0

    scaled_g = g * act_scale
    live = finite & (norms > 0)
    weights = live.float() * (1.0 if rw_safe is None else rw_safe)
    w_sum = weights.sum().clamp(min=1e-8)
    ss = ((scaled_g ** 2).mean(-1) * weights).sum()
    rms_g = torch.sqrt((ss / w_sum).clamp(min=1e-16))
    eta = float(step_rms) / float(rms_g.item())
    delta_a = eta * g
    if max_delta_rad > 0.0:
        max_da = max_delta_rad / act_scale.clamp(min=1e-4)
        delta_a = delta_a.clamp(-max_da, max_da)
    tgt = a_pi + delta_a
    if action_bound > 0.0:
        tgt = tgt.clamp(-action_bound, action_bound)
    return tgt, weights, {
        "pods_clip_frac": clip_frac,
        "pods_eta": eta,
        "pods_med_norm": float(med.item()),
        "pods_nonfin": int((~finite).sum().item()),
    }
