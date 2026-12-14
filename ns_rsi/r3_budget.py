"""R^3-LoRA: Retaining, Reallocating, and Reactivating Rank-1 Directions (NS-RSI v0.7.0).

Implements the continual LoRA rank-direction pool manager inspired by `R^3-LoRA`
(`arXiv:2612.15207`) to prevent rank saturation and plasticity death across unbounded
multi-cycle continual self-improvement while maintaining a single static merged LoRA:

  1. Retain: Tracks exponential-moving-average historical importance ``h_{l,k}`` for
     every rank-1 direction ``(u_k, v_k, sigma_k)`` in each layer and protects top
     historically important slots from overwriting prior skills.
  2. Reallocate: Combines historical importance, current-task gradient sensitivity, and
     module-level evidence to globally reallocate a fixed active rank budget ``B`` across
     all layers so high-leverage layers receive more rank capacity.
  3. Reactivate: Decays dormant slots over cycles so unused directions expire cleanly
     and can be reactivated on new tasks (no monotonic plasticity death).

Zero required dependencies beyond `numpy`.

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


@dataclass
class RankDirectionSlot:
    """State of a single rank-1 direction inside a layer's shared LoRA pool."""

    layer: str
    slot_idx: int
    historical_importance: float = 0.0
    current_sensitivity: float = 0.0
    active: bool = True
    retained: bool = False
    cycles_dormant: int = 0
    reactivation_count: int = 0


@dataclass
class R3AllocationPlan:
    """Global rank-1 allocation plan produced for a continual training cycle."""

    cycle: int
    total_budget: int
    active_per_layer: Dict[str, List[int]]
    retained_per_layer: Dict[str, List[int]]
    reactivated_slots: List[Tuple[str, int]] = field(default_factory=list)
    layer_rank_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class R3LoRABudgetManager:
    """Global rank-1 retention, reallocation, and reactivation manager (`arXiv:2612.15207`)."""

    def __init__(
        self,
        layer_max_ranks: Mapping[str, int],
        *,
        total_active_budget: int,
        retain_fraction: float = 0.35,
        history_decay: float = 0.88,
        dormant_expiry_cycles: int = 8,
        sensitivity_weight: float = 0.65,
        module_evidence_weight: float = 0.15,
    ) -> None:
        if not layer_max_ranks:
            raise ValueError("layer_max_ranks must be non-empty.")
        total_capacity = sum(int(r) for r in layer_max_ranks.values())
        if total_active_budget <= 0 or total_active_budget > total_capacity:
            raise ValueError(
                f"total_active_budget ({total_active_budget}) must be in [1, {total_capacity}]."
            )
        if not (0.0 <= retain_fraction < 1.0):
            raise ValueError("retain_fraction must be in [0, 1).")

        self.layer_max_ranks: Dict[str, int] = {k: int(v) for k, v in sorted(layer_max_ranks.items())}
        self.total_active_budget = int(total_active_budget)
        self.retain_fraction = float(retain_fraction)
        self.history_decay = float(history_decay)
        self.dormant_expiry_cycles = int(dormant_expiry_cycles)
        self.sensitivity_weight = float(sensitivity_weight)
        self.module_evidence_weight = float(module_evidence_weight)
        self.cycle: int = 0

        self.slots: Dict[str, List[RankDirectionSlot]] = {
            layer: [RankDirectionSlot(layer=layer, slot_idx=i) for i in range(r_max)]
            for layer, r_max in self.layer_max_ranks.items()
        }

    def record_cycle_importance(
        self,
        layer_direction_energies: Mapping[str, Sequence[float]],
    ) -> None:
        """Update historical importance EMA after a verified continual cycle."""
        for layer, slots in self.slots.items():
            energies = layer_direction_energies.get(layer)
            for s in slots:
                # Decay old importance so dormant directions eventually expire cleanly.
                s.historical_importance *= self.history_decay
                if energies is not None and s.slot_idx < len(energies):
                    e = max(0.0, float(energies[s.slot_idx]))
                    if s.active and e > 1e-12:
                        s.historical_importance += (1.0 - self.history_decay) * e
                        s.cycles_dormant = 0
                    else:
                        s.cycles_dormant += 1
                else:
                    s.cycles_dormant += 1

                if s.cycles_dormant >= self.dormant_expiry_cycles:
                    s.historical_importance *= 0.25
                    s.retained = False

    def allocate_budget(
        self,
        current_sensitivities: Mapping[str, Sequence[float]],
        *,
        module_evidence: Optional[Mapping[str, float]] = None,
    ) -> R3AllocationPlan:
        """Globally retain, reallocate, and reactivate rank-1 directions for the next cycle."""
        self.cycle += 1
        all_slots: List[RankDirectionSlot] = [
            s for layer in sorted(self.slots.keys()) for s in self.slots[layer]
        ]

        # 1. Retain historically critical directions up to retain_fraction * total_active_budget
        max_retained = int(round(self.retain_fraction * self.total_active_budget))
        hist_ranked = sorted(
            [s for s in all_slots if s.historical_importance > 1e-12],
            key=lambda s: (-s.historical_importance, s.layer, s.slot_idx),
        )
        retained_set = {(s.layer, s.slot_idx) for s in hist_ranked[:max_retained]}

        # 2. Score remaining slots using sensitivity + decayed history + module-level evidence
        mod_ev = {k: float(v) for k, v in (module_evidence or {}).items()}
        max_mod = max(mod_ev.values(), default=1.0)
        max_mod = max(max_mod, 1e-12)

        scored_candidates: List[Tuple[float, RankDirectionSlot]] = []
        for layer, slots in self.slots.items():
            sens_seq = current_sensitivities.get(layer, [])
            m_score = mod_ev.get(layer, 0.0) / max_mod
            for s in slots:
                cur_s = max(0.0, float(sens_seq[s.slot_idx])) if s.slot_idx < len(sens_seq) else 0.0
                s.current_sensitivity = cur_s
                s.retained = (layer, s.slot_idx) in retained_set
                if s.retained:
                    continue
                hist_w = max(0.0, 1.0 - self.sensitivity_weight - self.module_evidence_weight)
                score = (
                    self.sensitivity_weight * cur_s
                    + hist_w * s.historical_importance
                    + self.module_evidence_weight * m_score
                )
                scored_candidates.append((score, s))

        scored_candidates.sort(key=lambda item: (-item[0], item[1].layer, item[1].slot_idx))
        remaining_budget = max(0, self.total_active_budget - len(retained_set))
        newly_active_set = {(s.layer, s.slot_idx) for _, s in scored_candidates[:remaining_budget]}

        # 3. Activate selected slots & track reactivations of previously inactive directions
        reactivated: List[Tuple[str, int]] = []
        active_per_layer: Dict[str, List[int]] = {layer: [] for layer in self.layer_max_ranks}
        retained_per_layer: Dict[str, List[int]] = {layer: [] for layer in self.layer_max_ranks}

        for layer in sorted(self.slots.keys()):
            for s in self.slots[layer]:
                key = (layer, s.slot_idx)
                was_active = s.active
                is_retained = key in retained_set
                is_active = is_retained or (key in newly_active_set)
                if is_active and not was_active and not is_retained:
                    s.reactivation_count += 1
                    s.cycles_dormant = 0
                    reactivated.append(key)
                s.active = is_active
                s.retained = is_retained
                if is_active:
                    active_per_layer[layer].append(s.slot_idx)
                if is_retained:
                    retained_per_layer[layer].append(s.slot_idx)

        return R3AllocationPlan(
            cycle=self.cycle,
            total_budget=self.total_active_budget,
            active_per_layer=active_per_layer,
            retained_per_layer=retained_per_layer,
            reactivated_slots=reactivated,
            layer_rank_counts={k: len(v) for k, v in active_per_layer.items()},
        )

    @staticmethod
    def apply_plan_to_lora_factors(
        A: np.ndarray,
        B: np.ndarray,
        active_indices: Sequence[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Mask inactive rank-1 slots to zero while keeping a single static LoRA tensor shape."""
        A_out = np.asarray(A, dtype=np.float64).copy()
        B_out = np.asarray(B, dtype=np.float64).copy()
        mask = np.zeros(A_out.shape[0], dtype=bool)
        for idx in active_indices:
            if 0 <= idx < A_out.shape[0]:
                mask[idx] = True
        A_out[~mask, :] = 0.0
        B_out[:, ~mask] = 0.0
        return A_out, B_out
