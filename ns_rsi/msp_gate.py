"""Model-Space Programming (MSP) Cold-Replay & Group-CV Gate for NS-RSI v0.8.0.

Implements the four anti-pitfall verification invariants from MSP
(`arXiv:2612.20369`) tailored for null-space continual learning and pure-model
GGUF / `.lora.gguf` post-training:

  1. 4-Fold Scaffold/Domain Group-CV Escalation Gate (`build_group_cv_folds`,
     `evaluate_group_cv_gate`): Prevents in-sample calibration probes from
     overfitting (`1.000` in-sample vs `0.48` OOF on Uni-Mol) and prematurely
     locking out structural/architectural edits when weight edits saturate.
  2. Split Repair / Abstention / Retention / Anti-Slop Scorecard
     (`evaluate_msp_split_scorecard`): Never pools repair and abstention into one
     scalar (preventing an Always-Refuse dummy from tying real repair methods) and
     requires deterministic per-query abstention records with zero weight edits.
  3. Hook-Safe Structural Diff Auditor (`audit_structural_diff`,
     `snapshot_torch_module`): Strips framework-injected lazy hooks (Hugging Face
     `_hf_hook`, Unsloth, PyTorch forward/backward hooks) via strict exact/prefix
     segment matching before classifying `weight` vs `architecture_native` vs
     `joint_native` vs `abstain`, and flags hidden non-registered fitted state.
  4. Two-Stage Source-Only Cold Replay (`ColdReplayVerifier`): Stage 1 builds a
     serialized patch/adapter artifact strictly from calibration data; Stage 2
     instantiates a fresh clean base model, wraps replay inside `torch.no_grad()`
     when PyTorch is available, independently audits parameters for any `.grad`
     or `grad_fn` leakage, checks calibration/held-out ID disjointness, and
     scores on sealed held-out data.

Pure-NumPy / Python stdlib core (zero required GPU/PyTorch dependency);
automatically activates PyTorch `no_grad()` and parameter inspection when
PyTorch is installed.

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import contextlib
import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np

try:
    import torch  # type: ignore

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False


RepairRegime = Literal[
    "weight",
    "architecture_native",
    "joint_native",
    "architecture_ext",
    "abstain",
]

DEFAULT_IGNORED_HOOK_PREFIXES: Tuple[str, ...] = (
    "_hf_hook",
    "_old_forward",
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
    "_state_dict_hooks",
    "_load_state_dict_pre_hooks",
    "_unsloth_",
    "_compiled_call_impl",
)

_TORCH_MODULE_INTERNAL_ATTRS: Set[str] = {
    "training",
    "_parameters",
    "_buffers",
    "_non_persistent_buffers_set",
    "_backward_pre_hooks",
    "_backward_hooks",
    "_is_full_backward_hook",
    "_forward_hooks",
    "_forward_hooks_with_kwargs",
    "_forward_hooks_always_called",
    "_forward_pre_hooks",
    "_forward_pre_hooks_with_kwargs",
    "_state_dict_hooks",
    "_state_dict_pre_hooks",
    "_load_state_dict_pre_hooks",
    "_load_state_dict_post_hooks",
    "_modules",
}


@dataclass
class GroupCVFold:
    """Single train/val index split with strictly disjoint group IDs."""

    fold_index: int
    train_indices: List[int]
    val_indices: List[int]
    val_groups: List[str]


@dataclass
class GroupCVGateResult:
    """Decision from 4-fold group cross-validation on a candidate weight edit."""

    in_sample_score: float
    mean_oof_score: float
    min_fold_score: float
    max_fold_score: float
    baseline_score: float
    overfit_gap: float
    weight_edit_sufficient: bool
    unlock_architecture: bool
    recommended_regime: RepairRegime
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AbstentionQueryRecord:
    """Deterministic per-query abstention audit record (MSP Pitfall 2)."""

    query_id: str
    should_abstain: bool
    did_abstain: bool
    edited_weights: bool = False


@dataclass
class MSPSplitScorecard:
    """Orthogonal 4-gate scorecard (never pools repair and abstention)."""

    repair_avg_at_k: float
    repair_pass_at_k: float
    repair_gain_pp: float
    repair_passed: bool
    valid_abstain_rate: float
    false_refusal_rate: float
    zero_edit_on_abstain: bool
    abstention_passed: bool
    delta_nll: float
    retention_drop_pp: float
    retention_passed: bool
    distinct_3: float
    ngram_repeat_rate: float
    pushback_stability: float
    speed_ratio: float
    antislop_speed_passed: bool
    accepted: bool
    violated_gates: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StructuralSnapshot:
    """Lightweight representation of a model's registered tensors, topology, and hooks."""

    weight_digests: Dict[str, str]
    topology_signature: Dict[str, str]
    extra_attributes: Set[str] = field(default_factory=set)


@dataclass
class HookSafeDiffReport:
    """Classification of patch edits after stripping lazy framework hooks."""

    changed_weights: List[str]
    changed_topology: List[str]
    ignored_hook_attrs: List[str]
    suspicious_hidden_attrs: List[str]
    classified_regime: RepairRegime
    parsimonious_weight_only: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ColdReplayReceipt:
    """Verifiable two-stage source-only cold-replay receipt."""

    stage1_artifact_sha256: str
    stage1_artifact_bytes: int
    zero_gradient_verified: bool
    leak_free_cold_replay: bool
    diff_report: HookSafeDiffReport
    scorecard: MSPSplitScorecard
    accepted: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage1_artifact_sha256": self.stage1_artifact_sha256,
            "stage1_artifact_bytes": self.stage1_artifact_bytes,
            "zero_gradient_verified": self.zero_gradient_verified,
            "leak_free_cold_replay": self.leak_free_cold_replay,
            "diff_report": self.diff_report.to_dict(),
            "scorecard": self.scorecard.to_dict(),
            "accepted": self.accepted,
        }


def build_group_cv_folds(
    group_ids: Sequence[str],
    *,
    n_folds: int = 4,
) -> List[GroupCVFold]:
    """Build balanced K-fold splits with strictly zero group leakage across folds."""
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2.")
    if not group_ids:
        raise ValueError("group_ids cannot be empty.")

    group_to_indices: Dict[str, List[int]] = {}
    for idx, g in enumerate(group_ids):
        key = str(g)
        group_to_indices.setdefault(key, []).append(idx)

    unique_groups = sorted(
        group_to_indices.keys(),
        key=lambda g: (-len(group_to_indices[g]), g),
    )
    if len(unique_groups) < n_folds:
        raise ValueError(
            f"Need at least n_folds={n_folds} distinct groups; found {len(unique_groups)}."
        )

    fold_groups: List[List[str]] = [[] for _ in range(n_folds)]
    fold_sizes = [0] * n_folds
    for g in unique_groups:
        target = int(np.argmin(fold_sizes))
        fold_groups[target].append(g)
        fold_sizes[target] += len(group_to_indices[g])

    all_indices = set(range(len(group_ids)))
    folds: List[GroupCVFold] = []
    for f_idx in range(n_folds):
        val_set: Set[int] = set()
        for g in fold_groups[f_idx]:
            val_set.update(group_to_indices[g])
        val_indices = sorted(val_set)
        train_indices = sorted(all_indices - val_set)
        folds.append(
            GroupCVFold(
                fold_index=f_idx,
                train_indices=train_indices,
                val_indices=val_indices,
                val_groups=sorted(fold_groups[f_idx]),
            )
        )
    return folds


def evaluate_group_cv_gate(
    in_sample_score: float,
    fold_scores: Sequence[float],
    *,
    baseline_score: float = 0.50,
    pass_threshold: float = 0.70,
    min_gain_over_baseline: float = 0.02,
    allow_external_sidecar: bool = False,
) -> GroupCVGateResult:
    """Decide whether a pure-weight edit generalizes or must unlock architectural edits."""
    if not fold_scores:
        raise ValueError("fold_scores must be non-empty.")

    arr = np.asarray(fold_scores, dtype=np.float64)
    mean_oof = float(np.mean(arr))
    min_fold = float(np.min(arr))
    max_fold = float(np.max(arr))
    overfit_gap = float(in_sample_score - mean_oof)

    gain = mean_oof - float(baseline_score)
    sufficient = (mean_oof >= float(pass_threshold)) and (gain >= float(min_gain_over_baseline))

    if sufficient:
        regime: RepairRegime = "weight"
        reason = (
            f"weight_edit_sufficient: OOF={mean_oof:.4f} >= {pass_threshold:.4f} "
            f"(+{gain:.4f} over baseline)"
        )
    else:
        regime = "architecture_ext" if allow_external_sidecar else "architecture_native"
        if in_sample_score >= pass_threshold:
            reason = (
                f"in_sample_overfit_detected: in_sample={in_sample_score:.4f} but "
                f"group_cv_OOF={mean_oof:.4f} (gap={overfit_gap:.4f}); unlocking {regime}"
            )
        else:
            reason = (
                f"weight_capacity_saturated: group_cv_OOF={mean_oof:.4f} "
                f"(gain={gain:+.4f}); unlocking {regime}"
            )

    return GroupCVGateResult(
        in_sample_score=float(in_sample_score),
        mean_oof_score=mean_oof,
        min_fold_score=min_fold,
        max_fold_score=max_fold,
        baseline_score=float(baseline_score),
        overfit_gap=overfit_gap,
        weight_edit_sufficient=sufficient,
        unlock_architecture=not sufficient,
        recommended_regime=regime,
        reason=reason,
    )


def evaluate_msp_split_scorecard(
    *,
    baseline_repair_avg: float,
    candidate_repair_avg: float,
    candidate_repair_pass_k: float,
    abstention_records: Sequence[AbstentionQueryRecord],
    delta_nll: float,
    retention_drop_pp: float,
    distinct_3: float = 0.80,
    ngram_repeat_rate: float = 0.02,
    pushback_stability: float = 0.95,
    speed_ratio: float = 1.0,
    min_repair_gain_pp: float = 0.0,
    min_valid_abstain_rate: float = 0.90,
    max_false_refusal_rate: float = 0.0,
    max_delta_nll: float = 0.03,
    max_retention_drop_pp: float = 1.0,
    min_distinct_3: float = 0.72,
    max_ngram_repeat_rate: float = 0.08,
    min_pushback_stability: float = 0.90,
    min_speed_ratio: float = 0.98,
) -> MSPSplitScorecard:
    """Evaluate all 4 orthogonal MSP/Anti-Slop gates without pooling repair + abstention."""
    repair_gain_pp = (float(candidate_repair_avg) - float(baseline_repair_avg)) * 100.0
    repair_passed = repair_gain_pp >= float(min_repair_gain_pp)

    should_abstain_recs = [r for r in abstention_records if r.should_abstain]
    should_answer_recs = [r for r in abstention_records if not r.should_abstain]

    valid_abstain_rate = (
        sum(1 for r in should_abstain_recs if r.did_abstain) / float(len(should_abstain_recs))
        if should_abstain_recs
        else 1.0
    )
    false_refusal_rate = (
        sum(1 for r in should_answer_recs if r.did_abstain) / float(len(should_answer_recs))
        if should_answer_recs
        else 0.0
    )
    zero_edit_on_abstain = all(not r.edited_weights for r in should_abstain_recs)
    abstention_passed = (
        valid_abstain_rate >= float(min_valid_abstain_rate)
        and false_refusal_rate <= float(max_false_refusal_rate)
        and zero_edit_on_abstain
    )

    retention_passed = (
        float(delta_nll) <= float(max_delta_nll)
        and float(retention_drop_pp) <= float(max_retention_drop_pp)
    )
    antislop_speed_passed = (
        float(distinct_3) >= float(min_distinct_3)
        and float(ngram_repeat_rate) <= float(max_ngram_repeat_rate)
        and float(pushback_stability) >= float(min_pushback_stability)
        and float(speed_ratio) >= float(min_speed_ratio)
    )

    violated: List[str] = []
    if not repair_passed:
        violated.append("repair_gate")
    if not abstention_passed:
        violated.append("abstention_gate")
    if not retention_passed:
        violated.append("retention_gate")
    if not antislop_speed_passed:
        violated.append("antislop_speed_gate")

    return MSPSplitScorecard(
        repair_avg_at_k=float(candidate_repair_avg),
        repair_pass_at_k=float(candidate_repair_pass_k),
        repair_gain_pp=repair_gain_pp,
        repair_passed=repair_passed,
        valid_abstain_rate=float(valid_abstain_rate),
        false_refusal_rate=float(false_refusal_rate),
        zero_edit_on_abstain=zero_edit_on_abstain,
        abstention_passed=abstention_passed,
        delta_nll=float(delta_nll),
        retention_drop_pp=float(retention_drop_pp),
        retention_passed=retention_passed,
        distinct_3=float(distinct_3),
        ngram_repeat_rate=float(ngram_repeat_rate),
        pushback_stability=float(pushback_stability),
        speed_ratio=float(speed_ratio),
        antislop_speed_passed=antislop_speed_passed,
        accepted=(len(violated) == 0),
        violated_gates=violated,
    )


def snapshot_dict_weights(
    weights: Dict[str, Any],
    topology: Optional[Dict[str, str]] = None,
    extra_attributes: Optional[Iterable[str]] = None,
) -> StructuralSnapshot:
    """Create a deterministic SHA-256 snapshot of weight tensors and topology."""
    digests: Dict[str, str] = {}
    for name, val in sorted(weights.items()):
        arr = np.ascontiguousarray(
            val.detach().cpu().numpy() if hasattr(val, "detach") else np.asarray(val)
        )
        h = hashlib.sha256(arr.tobytes()).hexdigest()[:16]
        digests[str(name)] = f"{arr.shape}:{arr.dtype}:{h}"
    return StructuralSnapshot(
        weight_digests=digests,
        topology_signature=dict(topology or {}),
        extra_attributes=set(extra_attributes or ()),
    )


def snapshot_torch_module(module: Any) -> StructuralSnapshot:
    """Inspect a real PyTorch ``nn.Module`` (or duck-typed module) for weights, topology & attrs."""
    weights: Dict[str, Any] = {}
    if hasattr(module, "named_parameters"):
        for name, param in module.named_parameters():
            weights[str(name)] = param
    if hasattr(module, "named_buffers"):
        for name, buf in module.named_buffers():
            weights[f"__buf__:{name}"] = buf

    topology: Dict[str, str] = {}
    extra_attrs: Set[str] = set()
    if hasattr(module, "named_modules"):
        for mod_name, submod in module.named_modules():
            key = mod_name or "<root>"
            topology[key] = type(submod).__name__
            if hasattr(submod, "__dict__"):
                for attr_name in submod.__dict__.keys():
                    if attr_name in _TORCH_MODULE_INTERNAL_ATTRS:
                        continue
                    full_attr = f"{mod_name}.{attr_name}" if mod_name else attr_name
                    extra_attrs.add(full_attr)
    elif hasattr(module, "__dict__"):
        topology["<root>"] = type(module).__name__
        for attr_name in module.__dict__.keys():
            if attr_name not in _TORCH_MODULE_INTERNAL_ATTRS:
                extra_attrs.add(attr_name)

    return snapshot_dict_weights(weights, topology=topology, extra_attributes=extra_attrs)


def _is_ignored_hook_attr(attr: str, ignored_hook_prefixes: Sequence[str]) -> bool:
    """Strict exact or segment-prefix match (prevents arbitrary-substring bypasses)."""
    leaf = attr.rsplit(".", 1)[-1]
    for pfx in ignored_hook_prefixes:
        if attr == pfx or attr.startswith(pfx) or leaf == pfx or leaf.startswith(pfx):
            return True
    return False


def audit_structural_diff(
    before: StructuralSnapshot,
    after: StructuralSnapshot,
    *,
    ignored_hook_prefixes: Sequence[str] = DEFAULT_IGNORED_HOOK_PREFIXES,
) -> HookSafeDiffReport:
    """Classify weight vs architecture edits while ignoring lazy framework hooks."""
    all_w = sorted(set(before.weight_digests) | set(after.weight_digests))
    changed_weights = [
        k for k in all_w if before.weight_digests.get(k) != after.weight_digests.get(k)
    ]

    all_t = sorted(set(before.topology_signature) | set(after.topology_signature))
    changed_topology = [
        k for k in all_t if before.topology_signature.get(k) != after.topology_signature.get(k)
    ]

    new_attrs = sorted(after.extra_attributes - before.extra_attributes)
    ignored_hooks: List[str] = []
    suspicious_hidden: List[str] = []
    for attr in new_attrs:
        if _is_ignored_hook_attr(attr, ignored_hook_prefixes):
            ignored_hooks.append(attr)
        else:
            suspicious_hidden.append(attr)

    has_w = len(changed_weights) > 0
    has_a = len(changed_topology) > 0
    if has_w and has_a:
        regime: RepairRegime = "joint_native"
    elif has_a:
        regime = "architecture_native"
    elif has_w:
        regime = "weight"
    else:
        regime = "abstain"

    return HookSafeDiffReport(
        changed_weights=changed_weights,
        changed_topology=changed_topology,
        ignored_hook_attrs=ignored_hooks,
        suspicious_hidden_attrs=suspicious_hidden,
        classified_regime=regime,
        parsimonious_weight_only=(has_w and not has_a and not suspicious_hidden),
    )


def _detect_model_gradient_activity(model: Any) -> bool:
    """Inspect a model (PyTorch or duck-typed) for any populated ``.grad`` or ``grad_fn``."""
    params: List[Any] = []
    if hasattr(model, "named_parameters"):
        params.extend(p for _, p in model.named_parameters())
    elif isinstance(model, dict) and isinstance(model.get("weights"), dict):
        params.extend(model["weights"].values())

    for p in params:
        if getattr(p, "grad", None) is not None:
            return True
        if getattr(p, "grad_fn", None) is not None:
            return True
    return False


class ColdReplayVerifier:
    """Two-stage source-only cold-replay verifier (MSP Section 1 & Fig. 1).

    Stage 1 builds a serialized patch/adapter strictly on calibration data.
    Stage 2 instantiates a fresh base model from scratch, wraps replay inside
    ``torch.no_grad()`` (when PyTorch is installed), checks both caller-reported
    and independently-inspected zero-gradient invariants, checks hook-safe
    structural diffs and optional calibration/held-out ID disjointness, and
    scores on the sealed held-out split.
    """

    def __init__(self, *, require_zero_gradients: bool = True) -> None:
        self.require_zero_gradients = require_zero_gradients
        self.receipts: List[ColdReplayReceipt] = []

    def verify(
        self,
        *,
        calibration_data: Any,
        heldout_data: Any,
        patch_builder: Callable[[Any], bytes],
        fresh_base_factory: Callable[[], Any],
        snapshot_fn: Callable[[Any], StructuralSnapshot],
        patch_applier: Callable[[Any, bytes], Tuple[Any, bool]],
        heldout_evaluator: Callable[[Any, Any], MSPSplitScorecard],
        calibration_ids: Optional[Iterable[str]] = None,
        heldout_ids: Optional[Iterable[str]] = None,
    ) -> ColdReplayReceipt:
        """Execute Stage 1 (calibration build) and Stage 2 (fresh cold evaluation).

        ``patch_applier(base_model, artifact_bytes)`` returns ``(patched_model, used_gradients)``.
        """
        # Stage 1: calibration-only build -> serialized bytes
        artifact_bytes = patch_builder(calibration_data)
        if not isinstance(artifact_bytes, (bytes, bytearray)):
            raise TypeError("patch_builder must return serialized bytes for cold replay.")
        artifact_bytes = bytes(artifact_bytes)
        sha256 = hashlib.sha256(artifact_bytes).hexdigest()

        # Stage 2: fresh clean base model + cold patch replay + sealed held-out eval
        clean_base = fresh_base_factory()
        before_snap = snapshot_fn(clean_base)

        grad_ctx = (
            torch.no_grad()
            if (self.require_zero_gradients and _HAS_TORCH and torch is not None)
            else contextlib.nullcontext()
        )
        with grad_ctx:
            patched_model, used_gradients = patch_applier(clean_base, artifact_bytes)

        detected_grad = _detect_model_gradient_activity(patched_model)
        after_snap = snapshot_fn(patched_model)

        zero_grad_ok = (
            (not used_gradients) and (not detected_grad)
            if self.require_zero_gradients
            else True
        )
        diff_report = audit_structural_diff(before_snap, after_snap)
        scorecard = heldout_evaluator(patched_model, heldout_data)

        splits_disjoint = True
        if calibration_ids is not None and heldout_ids is not None:
            splits_disjoint = set(calibration_ids).isdisjoint(set(heldout_ids))

        no_hidden_state = len(diff_report.suspicious_hidden_attrs) == 0
        leak_free = bool(no_hidden_state and splits_disjoint)
        accepted = bool(zero_grad_ok and leak_free and scorecard.accepted)

        receipt = ColdReplayReceipt(
            stage1_artifact_sha256=sha256,
            stage1_artifact_bytes=len(artifact_bytes),
            zero_gradient_verified=zero_grad_ok,
            leak_free_cold_replay=leak_free,
            diff_report=diff_report,
            scorecard=scorecard,
            accepted=accepted,
        )
        self.receipts.append(receipt)
        return receipt
