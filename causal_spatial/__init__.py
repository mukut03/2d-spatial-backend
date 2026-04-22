"""Isolated spatial causal exploration helpers (RF local slopes, ray sampling).

Designed so attribution payloads can later be filled by PCM/CCM or other backends
using the same JSON shape (discriminated by ``method``).
"""

from .attribution import compute_trend_local_slopes, sample_explore_ray

__all__ = ["compute_trend_local_slopes", "sample_explore_ray"]
