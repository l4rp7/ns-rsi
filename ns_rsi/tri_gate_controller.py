"""Tri-Gate (+ Canary + MSP Split Scorecard) Anti-Collapse Controller for NS-RSI.

Enforces ALL hard invariants before committing any self-rewriting generation:
  (a) Retention Gate (Gen-0 anchored):
        delta_nll <= max_delta_nll  AND  retention_drop_pp <= max_retention_drop_pp
  (b) Skill Gate:
        skill_gain_pp >= min_skill_delta_pp  (verified held-out skill does not regress)
  (c) Anti-Collapse Diversity Gate:
        diversity_ratio >= min_diversity_ratio  (Pass@K / unique-solution entropy ratio)
  (d) Optional Anti-Deception Canary Gate:
        canary_acc >= min_canary_ratio * baseline_canary_acc  (catches prompt-format hacking)
  (e) Optional MSP Split Scorecard Gate (v0.8.0):
        candidate_metrics.msp_scorecard.accepted == True (non-pooled repair,
        abstention, zero-edit-on-abstain, anti-slop, and speed floors)

On ANY gate violation:
  1. Immediately restores the CPU weight snapshot,
  2. Resets optimizer state so stale momentum / second-moment buffers cannot poison
     subsequent generations, and
  3. Applies adaptive trust-region LR backoff (`lr_backoff_factor`, floored at
     `min_lr_scale`) to prevent repeated rollback thrashing.

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from .msp_gate import MSPSplitScorecard

try:
    import torch  # type: ignore

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False


def compute_diversity_metrics(
    candidate_groups: Sequence[Sequence[str]],
    baseline_entropy: Optional[float] = None,
) -> Dict[str, float]:
    """Compute unique-solution ratio, normalized Shannon entropy, and diversity ratio."""
    if not candidate_groups:
        return {
            "unique_solution_ratio": 0.0,
            "solution_entropy": 0.0,
            "diversity_ratio": 0.0,
        }

    uniq_scores: List[float] = []
    ent_scores: List[float] = []
    for grp in candidate_groups:
        k = len(grp)
        if k == 0:
            uniq_scores.append(0.0)
            ent_scores.append(0.0)
            continue
        counts: Dict[str, int] = {}
        for sig in grp:
            counts[sig] = counts.get(sig, 0) + 1
        uniq_scores.append(len(counts) / float(k))
        if k == 1:
            ent_scores.append(1.0)
        else:
            h = -sum((c / k) * math.log(c / k) for c in counts.values())
            ent_scores.append(h / math.log(k))

    uniq_ratio = float(sum(uniq_scores) / len(uniq_scores))
    sol_entropy = float(sum(ent_scores) / len(ent_scores))
    if baseline_entropy is not None and baseline_entropy > 0.0:
        div_ratio = float(sol_entropy / baseline_entropy)
    else:
        div_ratio = float(0.5 * (uniq_ratio + sol_entropy))

    return {
        "unique_solution_ratio": uniq_ratio,
        "solution_entropy": sol_entropy,
        "diversity_ratio": div_ratio,
    }


@dataclass
class TriGateMetrics:
    """Retention, held-out skill, diversity, optional canary, and optional MSP metrics."""

    retention_nll: float
    retention_acc: float  # Fraction in [0.0, 1.0]
    skill_acc: float  # Verified held-out skill Pass@1 or Pass@K in [0.0, 1.0]
    diversity_ratio: float = 1.0  # Pass@K / unique-solution entropy ratio
    solution_entropy: float = 1.0
    unique_solution_ratio: float = 1.0
    pass_at_k: Optional[float] = None
    canary_acc: Optional[float] = None  # Optional perturbed-input anti-deception probe
    msp_scorecard: Optional["MSPSplitScorecard"] = None
    extra: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TriGateDecision:
    """Full audit record emitted by TriGateRSIController for one generation."""

    generation: int
    accepted: bool
    retention_passed: bool
    skill_passed: bool
    diversity_passed: bool
    violated_gates: List[str]
    reason: str
    rollback_executed: bool
    optimizer_reset_executed: bool
    delta_nll: float
    retention_drop_pp: float
    skill_gain_pp: float
    diversity_ratio: float
    baseline_retention_nll: float
    candidate_retention_nll: float
    baseline_retention_acc: float
    candidate_retention_acc: float
    reference_skill_acc: float
    candidate_skill_acc: float
    canary_passed: bool = True
    msp_passed: bool = True
    current_lr_scale: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def snapshot_model_state(model: Any, include_buffers: bool = False) -> Dict[str, Any]:
    """Capture a lightweight CPU snapshot of trainable (or LoRA+base) PyTorch parameters."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for snapshot_model_state().")
    snap = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    if include_buffers:
        for name, buf in model.named_buffers():
            snap[f"__buf__:{name}"] = buf.detach().cpu().clone()
    return snap


def restore_model_state(model: Any, snapshot: Dict[str, Any]) -> None:
    """Restore PyTorch parameters from a CPU snapshot in-place."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for restore_model_state().")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in snapshot:
                param.data.copy_(snapshot[name].to(device=param.device, dtype=param.dtype))
        for name, buf in model.named_buffers():
            key = f"__buf__:{name}"
            if key in snapshot:
                buf.data.copy_(snapshot[key].to(device=buf.device, dtype=buf.dtype))


def reset_optimizer_state(optimizer: Any) -> None:
    """Clear all stateful optimizer buffers (e.g., Adam exp_avg / exp_avg_sq)."""
    if optimizer is None:
        return
    if hasattr(optimizer, "state") and hasattr(optimizer.state, "clear"):
        optimizer.state.clear()
    if hasattr(optimizer, "zero_grad"):
        try:
            optimizer.zero_grad(set_to_none=True)
        except TypeError:
            optimizer.zero_grad()


class TriGateRSIController:
    """Hard Tri-Gate (+ Canary + MSP) Anti-Collapse Controller with rollback & LR backoff.

    Invariants enforced on every generation:
      (a) Retention Gate (Gen-0 anchored):
          ``delta_nll <= max_delta_nll`` AND ``retention_drop_pp <= max_retention_drop_pp``
      (b) Skill Gate:
          ``skill_gain_pp >= min_skill_delta_pp``
      (c) Anti-Collapse Diversity Gate:
          ``diversity_ratio >= min_diversity_ratio``
      (d) Optional Anti-Deception Canary Gate:
          ``canary_acc >= min_canary_ratio * baseline_canary_acc`` (when both are supplied)
      (e) Optional MSP Split Scorecard Gate:
          ``candidate_metrics.msp_scorecard.accepted`` (when supplied)
    """

    def __init__(
        self,
        max_delta_nll: float = 0.03,
        max_retention_drop_pp: float = 1.0,
        min_skill_delta_pp: float = 0.0,
        min_diversity_ratio: float = 0.5,
        skill_reference_mode: Literal["previous_accepted", "baseline"] = "previous_accepted",
        min_canary_ratio: float = 0.85,
        lr_backoff_factor: float = 0.5,
        min_lr_scale: float = 0.125,
        lr_recovery_factor: float = 1.15,
    ) -> None:
        if skill_reference_mode not in ("previous_accepted", "baseline"):
            raise ValueError(f"Invalid skill_reference_mode: {skill_reference_mode!r}")
        if not (0.0 < lr_backoff_factor <= 1.0):
            raise ValueError(f"lr_backoff_factor must be in (0, 1], got {lr_backoff_factor}")
        if not (0.0 < min_lr_scale <= 1.0):
            raise ValueError(f"min_lr_scale must be in (0, 1], got {min_lr_scale}")
        self.max_delta_nll = float(max_delta_nll)
        self.max_retention_drop_pp = float(max_retention_drop_pp)
        self.min_skill_delta_pp = float(min_skill_delta_pp)
        self.min_diversity_ratio = float(min_diversity_ratio)
        self.skill_reference_mode = skill_reference_mode
        self.min_canary_ratio = float(min_canary_ratio)
        self.lr_backoff_factor = float(lr_backoff_factor)
        self.min_lr_scale = float(min_lr_scale)
        self.lr_recovery_factor = float(lr_recovery_factor)

        self._snapshot: Optional[Any] = None
        self._baseline_metrics: Optional[TriGateMetrics] = None
        self._latest_accepted_metrics: Optional[TriGateMetrics] = None
        self._current_lr_scale: float = 1.0
        self._base_lrs: Optional[List[float]] = None
        self._consecutive_accepts: int = 0
        self._consecutive_rollbacks: int = 0
        self.history: List[TriGateDecision] = []

    @property
    def baseline_metrics(self) -> Optional[TriGateMetrics]:
        return self._baseline_metrics

    @property
    def latest_accepted_metrics(self) -> Optional[TriGateMetrics]:
        return self._latest_accepted_metrics

    @property
    def current_lr_scale(self) -> float:
        return self._current_lr_scale

    def set_baseline(self, state_snapshot: Any, metrics: TriGateMetrics) -> None:
        """Record Gen-0 anchor snapshot and baseline metrics."""
        self._snapshot = copy.deepcopy(state_snapshot)
        self._baseline_metrics = copy.deepcopy(metrics)
        self._latest_accepted_metrics = copy.deepcopy(metrics)
        self._current_lr_scale = 1.0
        self._consecutive_accepts = 0
        self._consecutive_rollbacks = 0

    def _apply_lr_scale(self, optimizer: Optional[Any]) -> None:
        if optimizer is None or not hasattr(optimizer, "param_groups"):
            return
        if self._base_lrs is None or len(self._base_lrs) != len(optimizer.param_groups):
            self._base_lrs = [float(pg.get("lr", 0.0)) for pg in optimizer.param_groups]
        for pg, base_lr in zip(optimizer.param_groups, self._base_lrs):
            pg["lr"] = base_lr * self._current_lr_scale

    def evaluate_and_gate(
        self,
        generation: int,
        candidate_metrics: TriGateMetrics,
        candidate_snapshot: Any,
        *,
        restore_fn: Optional[Callable[[Any], None]] = None,
        optimizer: Optional[Any] = None,
        reset_optimizer_fn: Optional[Callable[[], None]] = None,
        model: Optional[Any] = None,
    ) -> TriGateDecision:
        """Evaluate all gates; commit snapshot or rollback + reset optimizer + backoff LR."""
        if self._baseline_metrics is None or self._snapshot is None:
            raise RuntimeError("Call set_baseline() before evaluate_and_gate().")

        if optimizer is not None and hasattr(optimizer, "param_groups") and self._base_lrs is None:
            self._base_lrs = [float(pg.get("lr", 0.0)) for pg in optimizer.param_groups]

        base = self._baseline_metrics
        ref_skill = (
            self._latest_accepted_metrics.skill_acc
            if (
                self.skill_reference_mode == "previous_accepted"
                and self._latest_accepted_metrics is not None
            )
            else base.skill_acc
        )

        delta_nll = float(candidate_metrics.retention_nll - base.retention_nll)
        retention_drop_pp = float((base.retention_acc - candidate_metrics.retention_acc) * 100.0)
        skill_gain_pp = float((candidate_metrics.skill_acc - ref_skill) * 100.0)
        diversity_ratio = float(candidate_metrics.diversity_ratio)

        # Gate (a): Retention
        retention_reasons: List[str] = []
        if delta_nll > self.max_delta_nll:
            retention_reasons.append(
                f"delta_nll={delta_nll:.4f} > max_delta_nll={self.max_delta_nll:.4f}"
            )
        if retention_drop_pp > self.max_retention_drop_pp:
            retention_reasons.append(
                f"retention_drop={retention_drop_pp:.2f}pp > max_drop={self.max_retention_drop_pp:.2f}pp"
            )
        retention_passed = len(retention_reasons) == 0

        # Gate (b): Skill non-regression
        skill_passed = skill_gain_pp >= self.min_skill_delta_pp
        skill_reasons = (
            []
            if skill_passed
            else [
                f"skill_gain={skill_gain_pp:.2f}pp < min_skill_delta={self.min_skill_delta_pp:.2f}pp"
            ]
        )

        # Gate (c): Anti-collapse diversity
        diversity_passed = diversity_ratio >= self.min_diversity_ratio
        diversity_reasons = (
            []
            if diversity_passed
            else [
                f"diversity_ratio={diversity_ratio:.4f} < min_diversity={self.min_diversity_ratio:.4f}"
            ]
        )

        # Gate (d): Optional Anti-Deception Canary Gate
        canary_passed = True
        canary_reasons: List[str] = []
        if (
            candidate_metrics.canary_acc is not None
            and base.canary_acc is not None
            and base.canary_acc > 0.0
        ):
            canary_floor = self.min_canary_ratio * base.canary_acc
            if candidate_metrics.canary_acc < canary_floor:
                canary_passed = False
                canary_reasons.append(
                    f"canary_acc={candidate_metrics.canary_acc:.4f} < floor={canary_floor:.4f}"
                )

        # Gate (e): Optional MSP Split Scorecard Gate (v0.8.0)
        msp_passed = True
        msp_reasons: List[str] = []
        if candidate_metrics.msp_scorecard is not None:
            sc = candidate_metrics.msp_scorecard
            if not sc.accepted:
                msp_passed = False
                sub = ",".join(sc.violated_gates) if sc.violated_gates else "unknown"
                msp_reasons.append(f"msp_scorecard_rejected({sub})")

        violated_gates: List[str] = []
        if not retention_passed:
            violated_gates.append("retention_gate")
        if not skill_passed:
            violated_gates.append("skill_gate")
        if not diversity_passed:
            violated_gates.append("diversity_gate")
        if not canary_passed:
            violated_gates.append("canary_gate")
        if not msp_passed:
            violated_gates.append("msp_gate")

        accepted = len(violated_gates) == 0
        rollback_executed = False
        optimizer_reset_executed = False

        if accepted:
            self._snapshot = copy.deepcopy(candidate_snapshot)
            self._latest_accepted_metrics = copy.deepcopy(candidate_metrics)
            self._consecutive_accepts += 1
            self._consecutive_rollbacks = 0
            if self._current_lr_scale < 1.0 and self._consecutive_accepts >= 2:
                self._current_lr_scale = min(1.0, self._current_lr_scale * self.lr_recovery_factor)
                self._apply_lr_scale(optimizer)
            reason = "accepted: passed retention, skill, diversity, canary, and MSP gates"
        else:
            if restore_fn is not None:
                restore_fn(copy.deepcopy(self._snapshot))
                rollback_executed = True
            elif model is not None:
                restore_model_state(model, self._snapshot)
                rollback_executed = True

            if reset_optimizer_fn is not None:
                reset_optimizer_fn()
                optimizer_reset_executed = True
            elif optimizer is not None:
                reset_optimizer_state(optimizer)
                optimizer_reset_executed = True

            self._consecutive_accepts = 0
            self._consecutive_rollbacks += 1
            self._current_lr_scale = max(
                self.min_lr_scale, self._current_lr_scale * self.lr_backoff_factor
            )
            self._apply_lr_scale(optimizer)

            all_reasons = (
                retention_reasons
                + skill_reasons
                + diversity_reasons
                + canary_reasons
                + msp_reasons
            )
            reason = "rolled_back: " + "; ".join(all_reasons)

        decision = TriGateDecision(
            generation=generation,
            accepted=accepted,
            retention_passed=retention_passed,
            skill_passed=skill_passed,
            diversity_passed=diversity_passed,
            violated_gates=violated_gates,
            reason=reason,
            rollback_executed=rollback_executed,
            optimizer_reset_executed=optimizer_reset_executed,
            delta_nll=delta_nll,
            retention_drop_pp=retention_drop_pp,
            skill_gain_pp=skill_gain_pp,
            diversity_ratio=diversity_ratio,
            baseline_retention_nll=base.retention_nll,
            candidate_retention_nll=candidate_metrics.retention_nll,
            baseline_retention_acc=base.retention_acc,
            candidate_retention_acc=candidate_metrics.retention_acc,
            reference_skill_acc=ref_skill,
            candidate_skill_acc=candidate_metrics.skill_acc,
            canary_passed=canary_passed,
            msp_passed=msp_passed,
            current_lr_scale=self._current_lr_scale,
        )
        self.history.append(decision)
        return decision
