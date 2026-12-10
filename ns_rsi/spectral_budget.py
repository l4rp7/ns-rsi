"""Spectral-Entropy Dynamic Rank Allocator for Multi-Layer Frequent-Directions Null-Space RSI.

Instead of applying a uniform static rank cap across all Transformer projection layers
(which under-protects high-rank layers like `o_proj`/`down_proj` and over-constrains
low-rank layers like `k_proj`), `DynamicSpectralBudget` computes each layer's
Roy-Vetterli effective rank:

    p_i = sigma_i^2 / sum_j(sigma_j^2)
    r_eff = exp(-sum_i p_i * log(p_i))

and allocates the layer-wise protected rank budget proportionally while strictly
honoring both a minimum rank floor and a permanent orthogonal plasticity ceiling
(`max_subspace_ratio * d_in`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from .fd_nullspace import FrequentDirectionsNullSpace


@dataclass(frozen=True)
class LayerSpectralProfile:
    """Spectral summary and dynamically allocated rank for a single layer."""

    layer_name: str
    dim: int
    effective_rank: float
    allocated_rank: int
    plasticity_ceiling: int
    free_null_dim: int
    top_sv_ratio: float
    suggested_ridge_ratio: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "layer_name": self.layer_name,
            "dim": self.dim,
            "effective_rank": round(self.effective_rank, 4),
            "allocated_rank": self.allocated_rank,
            "plasticity_ceiling": self.plasticity_ceiling,
            "free_null_dim": self.free_null_dim,
            "top_sv_ratio": round(self.top_sv_ratio, 6),
            "suggested_ridge_ratio": round(self.suggested_ridge_ratio, 6),
        }


def compute_effective_rank(singular_values: np.ndarray, eps: float = 1e-12) -> float:
    """Compute Roy & Vetterli (2007) spectral effective rank from singular values."""
    sv = np.asarray(singular_values, dtype=np.float64).ravel()
    sv = sv[sv > eps]
    if sv.size == 0:
        return 0.0
    energy = sv ** 2
    total = float(np.sum(energy))
    if total <= eps:
        return 0.0
    p = energy / total
    p = p[p > eps]
    entropy = -float(np.sum(p * np.log(p)))
    return float(math.exp(entropy))


@dataclass
class DynamicSpectralBudget:
    """Allocates per-layer null-space projector ranks via spectral effective rank.

    Parameters
    ----------
    mean_target_rank : int
        Desired average protected rank per layer (total budget = mean_target_rank * n_layers).
    min_rank : int
        Minimum protected rank for any non-empty layer.
    max_subspace_ratio : float
        Hard upper bound on fraction of each layer's input dimension that may be
        protected, guaranteeing at least `(1 - max_subspace_ratio) * d_in` free
        orthogonal dimensions for continual plasticity.
    base_ridge_ratio : float
        Base Tikhonov soft-projection ratio; layers with sharper spectral decay
        receive slightly lower ridge (harder protection of dominant axes), while
        flatter layers receive slightly higher ridge (softer tail preservation).
    """

    mean_target_rank: int = 32
    min_rank: int = 4
    max_subspace_ratio: float = 0.65
    base_ridge_ratio: float = 0.02
    last_profiles: Dict[str, LayerSpectralProfile] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.mean_target_rank < 1:
            raise ValueError(f"mean_target_rank must be >= 1, got {self.mean_target_rank}")
        if self.min_rank < 1:
            raise ValueError(f"min_rank must be >= 1, got {self.min_rank}")
        if not (0.05 <= self.max_subspace_ratio <= 0.95):
            raise ValueError(f"max_subspace_ratio must be in [0.05, 0.95], got {self.max_subspace_ratio}")
        if self.base_ridge_ratio < 0.0:
            raise ValueError(f"base_ridge_ratio must be >= 0, got {self.base_ridge_ratio}")

    def allocate(
        self,
        projectors: Mapping[str, FrequentDirectionsNullSpace],
        *,
        apply_in_place: bool = True,
    ) -> Dict[str, LayerSpectralProfile]:
        """Compute per-layer spectral effective ranks and allocate rank budgets."""
        if not projectors:
            self.last_profiles = {}
            return {}

        raw_stats: Dict[str, Tuple[int, float, float, int]] = {}
        total_eff = 0.0

        for name, fd in projectors.items():
            if fd.dim is None or fd.sketch is None:
                continue
            d = int(fd.dim)
            sv = np.linalg.svd(fd.sketch.astype(np.float64), compute_uv=False)
            r_eff = compute_effective_rank(sv)
            top_ratio = float((sv[0] ** 2) / max(float(np.sum(sv ** 2)), 1e-12)) if sv.size > 0 else 0.0
            ceiling = max(1, min(int(math.floor(self.max_subspace_ratio * d)), int(fd.sketch.shape[0])))
            raw_stats[name] = (d, r_eff, top_ratio, ceiling)
            total_eff += max(r_eff, 1e-6)

        n_layers = len(raw_stats)
        if n_layers == 0:
            self.last_profiles = {}
            return {}

        total_budget = self.mean_target_rank * n_layers
        profiles: Dict[str, LayerSpectralProfile] = {}

        for name, (d, r_eff, top_ratio, ceiling) in raw_stats.items():
            share = max(r_eff, 1e-6) / total_eff
            raw_alloc = int(round(share * total_budget))
            floor_r = min(self.min_rank, ceiling)
            alloc = max(floor_r, min(ceiling, raw_alloc))

            # Sharper spectrum (high top_ratio) -> tighter protection (lower ridge);
            # flatter spectrum -> softer tail (higher ridge, capped at 2x base_ridge_ratio)
            ridge_mult = 0.5 + 1.5 * (1.0 - min(max(top_ratio, 0.0), 1.0))
            suggested_ridge = float(self.base_ridge_ratio * ridge_mult)

            if apply_in_place:
                fd = projectors[name]
                fd.max_projector_rank = alloc
                fd.max_subspace_ratio = self.max_subspace_ratio
                fd.ridge_ratio = suggested_ridge
                fd._invalidate_caches()

            profiles[name] = LayerSpectralProfile(
                layer_name=name,
                dim=d,
                effective_rank=r_eff,
                allocated_rank=alloc,
                plasticity_ceiling=ceiling,
                free_null_dim=max(0, d - alloc),
                top_sv_ratio=top_ratio,
                suggested_ridge_ratio=suggested_ridge,
            )

        self.last_profiles = profiles
        return profiles

    def summary(self) -> Dict[str, object]:
        if not self.last_profiles:
            return {"num_layers": 0}
        allocs = [p.allocated_rank for p in self.last_profiles.values()]
        effs = [p.effective_rank for p in self.last_profiles.values()]
        free_ratios = [p.free_null_dim / max(p.dim, 1) for p in self.last_profiles.values()]
        return {
            "num_layers": len(self.last_profiles),
            "mean_effective_rank": round(float(np.mean(effs)), 3),
            "min_allocated_rank": int(min(allocs)),
            "mean_allocated_rank": round(float(np.mean(allocs)), 3),
            "max_allocated_rank": int(max(allocs)),
            "min_free_plasticity_ratio": round(float(min(free_ratios)), 4),
        }
