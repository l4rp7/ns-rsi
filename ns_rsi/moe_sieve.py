"""MoE-Sieve Routing-Guided Hot-Expert LoRA Profiler for NS-RSI v0.7.0.

Implements `MoE-Sieve` (`arXiv:2603.24044`, Manzoni 2026):
  1. Profile: Run ONE gradient-free forward pass over a small calibration subset
     to count per-layer routed expert activations ``c_l(e)``.
  2. Select: Pick the uniform top-k most-routed ("hot") experts per layer
     (default ``k = floor(0.25 * n_experts)``), avoiding noisy cold-expert LoRAs.
  3. Target: Emit exact PEFT `target_modules` regex/names covering always-active
     attention / linear-attention / shared-expert trunk modules plus ONLY the hot
     routed experts (70-73% fewer trainable expert LoRA params, up to 50% faster).

Important GGUF Deployment Note:
  Use `MoE-Sieve` hot routed-expert targeting for PyTorch / HuggingFace MoE training
  (BF16 / 4-bit bitsandbytes). When exporting pure consumer GGUFs with 3D-packed
  low-bit routed experts (e.g., `Qwen4-35B-A3B-UD-IQ4_XS` `ffn_*_exps.weight`),
  pass ``gguf_trunk_only=True`` to restrict LoRA targets to lossless 2D Q8_0/Q5_K
  trunk tensors (`self_attn`, `linear_attn`, `shared_expert`).

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False


@dataclass
class LayerRoutingStats:
    """Routing activation profile for a single MoE layer."""

    layer_name: str
    layer_idx: int
    num_experts: int
    top_k_selected: int
    hot_experts: List[int]
    total_activations: int
    hot_coverage_fraction: float
    counts: List[int] = field(default_factory=list)


@dataclass
class MoESieveProfile:
    """Full model MoE-Sieve calibration profile and PEFT target plan."""

    top_fraction: float
    top_k_route: int
    layers: List[LayerRoutingStats]
    mean_hot_coverage: float
    expert_param_reduction_pct: float
    gguf_packed_warning: str = (
        "For 3D-packed IQ4_XS/IQ2_S consumer GGUFs, prefer trunk-only LoRA "
        "(gguf_trunk_only=True) to avoid low-bit re-quantization drift on routed experts."
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def select_hot_experts_from_counts(
    counts: Sequence[int] | np.ndarray,
    *,
    top_fraction: float = 0.25,
    min_k: int = 1,
) -> Tuple[List[int], float]:
    """Select uniform top-k most-routed expert indices and compute token coverage fraction."""
    arr = np.asarray(counts, dtype=np.int64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("counts must be a non-empty 1D array.")
    n_experts = int(arr.size)
    k = max(int(min_k), min(n_experts, int(math.floor(float(top_fraction) * n_experts))))
    # Stable descending sort by activation count (tie-break by lower expert index)
    order = sorted(range(n_experts), key=lambda i: (-int(arr[i]), i))
    hot = sorted(order[:k])
    total = int(arr.sum())
    cov = float(arr[hot].sum() / total) if total > 0 else 0.0
    return hot, cov


def build_moe_sieve_target_regex(
    profile: MoESieveProfile,
    *,
    include_attention: bool = True,
    include_linear_attn: bool = True,
    include_shared_expert: bool = True,
    gguf_trunk_only: bool = False,
    expert_proj_names: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
) -> str:
    """Build a PEFT-compatible regex targeting trunk modules + MoE-Sieve hot experts."""
    trunk_parts: List[str] = []
    if include_attention:
        trunk_parts.append(r"self_attn\.(q_proj|k_proj|v_proj|o_proj)")
    if include_linear_attn:
        trunk_parts.append(r"linear_attn\.(in_proj_qkv|in_proj_z|in_proj|out_proj)")
    if include_shared_expert:
        trunk_parts.append(r"shared_expert\.(gate_proj|up_proj|down_proj)")

    if gguf_trunk_only or not profile.layers:
        if not trunk_parts:
            raise ValueError("No trunk modules enabled when gguf_trunk_only=True.")
        return r"^(?!.*nextn)(?!.*mtp)(?!.*\.experts\.).*(" + "|".join(trunk_parts) + r")$"

    proj_alt = "|".join(re.escape(p) for p in expert_proj_names)
    layer_expert_clauses: List[str] = []
    for st in profile.layers:
        if not st.hot_experts:
            continue
        exp_alt = "|".join(str(e) for e in st.hot_experts)
        layer_expert_clauses.append(
            rf"layers\.{st.layer_idx}\..*experts\.({exp_alt})\.({proj_alt})"
        )

    all_clauses = []
    if trunk_parts:
        all_clauses.append(r"(?!.*\.experts\.).*(" + "|".join(trunk_parts) + r")")
    all_clauses.extend(layer_expert_clauses)
    return r"^(?!.*nextn)(?!.*mtp).*(" + "|".join(all_clauses) + r")$"


class MoESieveProfiler:
    """One-pass gradient-free router activation profiler (`arXiv:2603.24044`)."""

    def __init__(
        self,
        *,
        top_fraction: float = 0.25,
        top_k_route: int = 8,
        router_name_patterns: Tuple[str, ...] = ("mlp.gate", "block_sparse_moe.gate", "router"),
    ) -> None:
        if not (0.0 < top_fraction <= 1.0):
            raise ValueError("top_fraction must lie in (0, 1].")
        if top_k_route <= 0:
            raise ValueError("top_k_route must be positive.")
        self.top_fraction = float(top_fraction)
        self.top_k_route = int(top_k_route)
        self.router_name_patterns = tuple(p.lower() for p in router_name_patterns)

    def _is_router_module(self, name: str, module: Any) -> bool:
        lname = name.lower()
        if "shared_expert" in lname or "gate_proj" in lname or "nextn" in lname:
            return False
        if not isinstance(module, torch.nn.Linear):
            return False
        return any(lname.endswith(pat) or pat in lname for pat in self.router_name_patterns)

    @staticmethod
    def _extract_layer_idx(name: str, fallback_idx: int) -> int:
        m = re.search(r"layers\.(\d+)\.", name)
        if m:
            return int(m.group(1))
        m2 = re.search(r"(\d+)", name)
        return int(m2.group(1)) if m2 else fallback_idx

    def profile(
        self,
        model: Any,
        calibration_batches: Iterable[Any],
        *,
        forward_fn: Optional[Callable[[Any, Any], Any]] = None,
    ) -> MoESieveProfile:
        """Run one inference pass over calibration batches and return the hot-expert profile."""
        if not _HAS_TORCH:  # pragma: no cover
            raise ImportError("PyTorch is required for MoESieveProfiler.profile.")

        counts_by_layer: Dict[str, np.ndarray] = {}
        layer_idx_map: Dict[str, int] = {}
        handles = []

        router_mods: List[Tuple[str, Any]] = [
            (n, m) for n, m in model.named_modules() if self._is_router_module(n, m)
        ]
        if not router_mods:
            raise ValueError(
                f"No MoE router Linear modules matched patterns {self.router_name_patterns}."
            )

        for fallback_i, (r_name, r_mod) in enumerate(router_mods):
            n_exp = int(r_mod.out_features)
            counts_by_layer[r_name] = np.zeros(n_exp, dtype=np.int64)
            layer_idx_map[r_name] = self._extract_layer_idx(r_name, fallback_i)

            def _make_hook(lname: str, num_e: int):
                def _hook(_m, _inp, out):
                    logits = out[0] if isinstance(out, (tuple, list)) else out
                    if not isinstance(logits, torch.Tensor):
                        return
                    flat = logits.detach().reshape(-1, num_e)
                    k = min(self.top_k_route, num_e)
                    topk_idx = flat.topk(k=k, dim=-1).indices.reshape(-1).cpu().numpy()
                    np.add.at(counts_by_layer[lname], topk_idx, 1)
                return _hook

            handles.append(r_mod.register_forward_hook(_make_hook(r_name, n_exp)))

        was_training = model.training
        try:
            model.eval()
            with torch.no_grad():
                for batch in calibration_batches:
                    if forward_fn is not None:
                        forward_fn(model, batch)
                    elif isinstance(batch, Mapping):
                        model(**batch)
                    else:
                        model(batch)
        finally:
            for h in handles:
                h.remove()
            if was_training:
                model.train()

        layer_stats: List[LayerRoutingStats] = []
        tot_experts = 0
        tot_hot = 0
        for r_name in sorted(counts_by_layer.keys(), key=lambda n: layer_idx_map[n]):
            c = counts_by_layer[r_name]
            hot, cov = select_hot_experts_from_counts(c, top_fraction=self.top_fraction)
            tot_experts += int(c.size)
            tot_hot += len(hot)
            layer_stats.append(
                LayerRoutingStats(
                    layer_name=r_name,
                    layer_idx=layer_idx_map[r_name],
                    num_experts=int(c.size),
                    top_k_selected=len(hot),
                    hot_experts=hot,
                    total_activations=int(c.sum()),
                    hot_coverage_fraction=round(cov, 6),
                    counts=[int(x) for x in c.tolist()],
                )
            )

        mean_cov = float(np.mean([s.hot_coverage_fraction for s in layer_stats])) if layer_stats else 0.0
        red_pct = 100.0 * (1.0 - (tot_hot / max(tot_experts, 1)))
        return MoESieveProfile(
            top_fraction=self.top_fraction,
            top_k_route=self.top_k_route,
            layers=layer_stats,
            mean_hot_coverage=round(mean_cov, 6),
            expert_param_reduction_pct=round(red_pct, 2),
        )
