"""Shared NablaMimic / NablaPO gradient stabilization and PODS target-regression operators."""

from .ops import clip_rows_to_median, pods_compute_targets

__all__ = ["clip_rows_to_median", "pods_compute_targets"]
