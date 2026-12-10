"""Unified NS-RSI v2/v3 Closed-Loop Self-Rewriting Engine (`NSRSIv2Engine`).

Wires together:
  1. Online Frequent-Directions Activation Null-Space Folding (`FrequentDirectionsHookManager`)
     - Null-space `lora_A` initialization
     - Pre-step gradient projection + post-`optimizer.step()` exact weight projection
     - Online weight folding (`fold_and_reset_lora`) on accepted generations
     - Permanent plasticity floor (`max_subspace_ratio`)
  2. Spectral-Entropy Dynamic Rank Allocation (`DynamicSpectralBudget`, optional v0.3)
     - Roy-Vetterli effective-rank allocation across layers with adaptive Tikhonov ridge
  3. Dual-Space Logit-KL Trust Region (`AnchorKLRegularizer`, optional v0.3)
     - CPU-stored top-K Gen-0 logit anchors preventing multi-layer nonlinear drift
  4. Tri-Gate (+ Canary) Anti-Collapse Controller (`TriGateRSIController`)
     - Retention Gate + Skill Gate + Diversity Floor + Optional Canary Gate
     - Instant CPU snapshot rollback + optimizer reset + adaptive LR backoff
  5. Atomic `tmp -> fsync -> os.replace` JSON ledger & `events.jsonl` watchdog stream

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional

from .dual_space_regularizer import AnchorKLRegularizer
from .fd_nullspace import FrequentDirectionsHookManager
from .spectral_budget import DynamicSpectralBudget
from .tri_gate_controller import (
    TriGateDecision,
    TriGateMetrics,
    TriGateRSIController,
    snapshot_model_state,
)


def atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    """Crash-safe atomic JSON write (`tmp -> flush -> fsync -> os.replace`)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def append_jsonl(path: str, event: Dict[str, Any]) -> None:
    """Append one JSON telemetry line with immediate flush for live watchdogs."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
        f.flush()


@dataclass
class GenerationStepReport:
    """Complete telemetry record for one closed-loop NS-RSI generation."""

    generation: int
    accepted: bool
    reason: str
    wall_time_sec: float
    max_subspace_leakage: float
    mean_fd_rank: float
    min_plasticity_ratio: float
    folded_online: bool
    decision: Dict[str, Any]
    spectral_budget_summary: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class NSRSIv2Engine:
    """End-to-end closed-loop inference-time RSI orchestrator (v0.2 + v0.3 Dual-Space)."""

    def __init__(
        self,
        model: Any,
        optimizer: Any,
        hook_manager: FrequentDirectionsHookManager,
        controller: TriGateRSIController,
        *,
        fold_weights_on_accept: bool = True,
        retention_fold_weight: float = 0.70,
        skill_fold_weight: float = 0.30,
        spectral_budget: Optional[DynamicSpectralBudget] = None,
        kl_regularizer: Optional[AnchorKLRegularizer] = None,
        events_jsonl_path: Optional[str] = None,
        checkpoint_json_path: Optional[str] = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.hook_manager = hook_manager
        self.controller = controller
        self.fold_weights_on_accept = bool(fold_weights_on_accept)
        self.retention_fold_weight = float(retention_fold_weight)
        self.skill_fold_weight = float(skill_fold_weight)
        self.spectral_budget = spectral_budget
        self.kl_regularizer = kl_regularizer
        self.events_jsonl_path = events_jsonl_path
        self.checkpoint_json_path = checkpoint_json_path
        self.reports: List[GenerationStepReport] = []

    def initialize_gen0(
        self,
        retention_batches: Iterable[Any],
        baseline_metrics: TriGateMetrics,
        *,
        device: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Fold Gen-0 retention anchors, allocate spectral ranks, capture KL anchors, and snapshot baseline."""
        ret_list = list(retention_batches)
        self.hook_manager.fold_from_model(
            self.model,
            ret_list,
            generation=0,
            label="gen0_retention",
            weight=self.retention_fold_weight,
            normalize_frobenius=True,
        )
        spectral_summary: Optional[Dict[str, Any]] = None
        if self.spectral_budget is not None:
            self.spectral_budget.allocate(self.hook_manager.projectors, apply_in_place=True)
            spectral_summary = self.spectral_budget.summary()

        kl_anchors_captured = 0
        if self.kl_regularizer is not None:
            kl_anchors_captured = self.kl_regularizer.capture_gen0_anchors(
                self.model, ret_list, device=device
            )

        self.hook_manager.init_lora_a_in_nullspace(self.model, preserve_norm=True)
        snap = snapshot_model_state(self.model)
        self.controller.set_baseline(snap, baseline_metrics)
        leak = self.hook_manager.max_subspace_leakage(self.model)
        info: Dict[str, Any] = {
            "generation": 0,
            "baseline_metrics": baseline_metrics.to_dict(),
            "max_subspace_leakage": leak,
            "mean_fd_rank": self._mean_fd_rank(),
            "min_plasticity_ratio": self._min_plasticity_ratio(),
            "kl_anchors_captured": kl_anchors_captured,
        }
        if spectral_summary is not None:
            info["spectral_budget_summary"] = spectral_summary
        if self.events_jsonl_path:
            append_jsonl(self.events_jsonl_path, {"event": "gen0_init", **info})
        return info

    def anchor_kl_loss(self, device: Optional[Any] = None, *, n_batches: int = 1) -> Any:
        """Return differentiable Gen-0 Anchor-KL penalty (or 0.0 if kl_regularizer is None)."""
        if self.kl_regularizer is None:
            return 0.0
        return self.kl_regularizer.kl_loss(self.model, device=device, n_batches=n_batches)

    def _mean_fd_rank(self) -> float:
        ranks = [p.rank for p in self.hook_manager.projectors.values() if p.is_fitted]
        return float(sum(ranks) / len(ranks)) if ranks else 0.0

    def _min_plasticity_ratio(self) -> float:
        ratios = [p.plasticity_ratio for p in self.hook_manager.projectors.values() if p.is_fitted]
        return float(min(ratios)) if ratios else 1.0

    def optimizer_step_projected(self) -> int:
        """Perform one gradient-projected + post-step-projected AdamW update."""
        self.hook_manager.project_gradients(self.model)
        self.optimizer.step()
        return self.hook_manager.project_lora_weights_post_step(self.model)

    def run_generation(
        self,
        generation: int,
        train_step_fn: Callable[["NSRSIv2Engine"], None],
        eval_metrics_fn: Callable[[], TriGateMetrics],
        *,
        verified_skill_batches: Optional[Iterable[Any]] = None,
        retention_refresh_batches: Optional[Iterable[Any]] = None,
    ) -> GenerationStepReport:
        """Execute one complete closed-loop RSI generation with Tri-Gate & online folding."""
        t0 = time.perf_counter()
        train_step_fn(self)
        # Guarantee exact post-step null-space alignment prior to evaluation.
        self.hook_manager.project_lora_weights_post_step(self.model)
        leak = self.hook_manager.max_subspace_leakage(self.model)

        candidate_metrics = eval_metrics_fn()
        candidate_snap = snapshot_model_state(self.model)
        decision: TriGateDecision = self.controller.evaluate_and_gate(
            generation=generation,
            candidate_metrics=candidate_metrics,
            candidate_snapshot=candidate_snap,
            model=self.model,
            optimizer=self.optimizer,
        )

        folded_online = False
        spectral_summary: Optional[Dict[str, Any]] = None
        if decision.accepted:
            # CRITICAL ORDER:
            # 1) Fold accepted dW_t = s * B_t @ A_t into base weights using Q_t (protects Gen 0..t-1, preserves Gen t!).
            if self.fold_weights_on_accept:
                self.hook_manager.fold_and_reset_lora(self.model, preserve_norm=True)
                folded_online = True
            # 2) Fold Gen t's refreshed retention & verified skill activations into FD sketch (Q_t -> Q_{t+1}).
            if retention_refresh_batches is not None:
                self.hook_manager.fold_from_model(
                    self.model,
                    retention_refresh_batches,
                    generation=generation,
                    label=f"gen{generation}_ret_refresh",
                    weight=self.retention_fold_weight,
                    normalize_frobenius=True,
                )
            if verified_skill_batches is not None:
                self.hook_manager.fold_from_model(
                    self.model,
                    verified_skill_batches,
                    generation=generation,
                    label=f"gen{generation}_skill",
                    weight=self.skill_fold_weight,
                    normalize_frobenius=True,
                )
            # 3) Re-allocate spectral rank budgets if enabled.
            if self.spectral_budget is not None:
                self.spectral_budget.allocate(self.hook_manager.projectors, apply_in_place=True)
                spectral_summary = self.spectral_budget.summary()
            # 4) Re-align fresh lora_A strictly inside null(Q_{t+1}^T) and refresh snapshot.
            if self.fold_weights_on_accept:
                self.hook_manager.init_lora_a_in_nullspace(self.model, preserve_norm=True)
                self.controller._snapshot = snapshot_model_state(self.model)
                leak = self.hook_manager.max_subspace_leakage(self.model)

        wall = time.perf_counter() - t0
        report = GenerationStepReport(
            generation=generation,
            accepted=decision.accepted,
            reason=decision.reason,
            wall_time_sec=wall,
            max_subspace_leakage=leak,
            mean_fd_rank=self._mean_fd_rank(),
            min_plasticity_ratio=self._min_plasticity_ratio(),
            folded_online=folded_online,
            decision=decision.to_dict(),
            spectral_budget_summary=spectral_summary,
        )
        self.reports.append(report)

        if self.events_jsonl_path:
            append_jsonl(self.events_jsonl_path, {"event": "generation_end", **report.to_dict()})
        if self.checkpoint_json_path:
            atomic_write_json(
                self.checkpoint_json_path,
                {"reports": [r.to_dict() for r in self.reports]},
            )
        return report
