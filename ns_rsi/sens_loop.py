"""Dual-Branch Needs-Driven Self-Evolution Engine (SENS) for NS-RSI v0.8.0.

Implements the dual-branch on-policy distillation + verifiable RL self-evolution
loop from SENS (`arXiv:2612.20551`) adapted for memory-efficient LoRA / null-space
continual post-training:

  1. Support-Aware Conditional Divergence Scoring (`compute_support_aware_divergence`,
     `compute_support_aware_divergence_topk`):
     Measures token-level KL divergence on the union of top-K student and teacher
     supports, weighted by teacher mass inside the student's support and damped
     for length/truncation (Eqs. 1-3 of `arXiv:2612.20551`). Includes a sparse
     top-K logprob fast path so 150K+ vocab LLMs never allocate gigabyte float64
     logit matrices on CPU.
  2. Pool-A OPD Selection (`select_pool_a_opd`):
     Skeleton-deduplicated selection with O(n_opd * N) cached in-batch Jaccard
     similarity penalty so small-budget OPD (`S_k -> S_{k+1}`) matches
     same-architecture teacher reachability without template collapse.
  3. Disjoint Pool-B Outcome-Advantage Re-Selection (`select_pool_b_rl`):
     Enforces zero skeleton overlap against Pool A, respects
     `min_mixed_reward_ratio` to avoid GRPO zero-variance collapse, and ranks RL
     candidates by `w_k(q) = A(q; S_{k+1}, T_k) * [p_hat_{T_k}(q) - p_hat_{S_{k+1}}(q)]_+`
     (Eq. 4 of `arXiv:2612.20551`) without mutating caller candidate objects.
  4. e-Geodesic Directionality Diagnostics (`compute_e_geodesic_projection`):
     Uses convex 1D golden-section search (or an explicit custom grid) to project
     post-OPD (`S_{k+1}`) and post-RL (`T_{k+1}`) distributions onto the 1D
     normalized geometric mixture `pi_lambda(S_k, T_k)`.

Pure-NumPy core (zero required GPU/PyTorch dependency); seamlessly accepts both
`numpy.ndarray` and `torch.Tensor` inputs.

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


def _to_float64_array(x: Any) -> np.ndarray:
    """Convert numpy array, Python sequence, or optional torch.Tensor to float64 ndarray."""
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        return np.asarray(x.detach().cpu().numpy(), dtype=np.float64)
    return np.asarray(x, dtype=np.float64)


def _to_int64_array(x: Any) -> np.ndarray:
    """Convert numpy array, Python sequence, or optional torch.Tensor to int64 ndarray."""
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        return np.asarray(x.detach().cpu().numpy(), dtype=np.int64)
    return np.asarray(x, dtype=np.int64)


def _log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    log_z = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - log_z


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.exp(_log_softmax(logits, axis=axis))


@dataclass
class SENSConfig:
    """Configuration for multi-round SENS dual-branch self-evolution."""

    top_k: int = 16
    length_alpha: float = 0.5
    truncation_lambda: float = 0.3
    max_length: int = 4096
    delta_ref_percentile: float = 95.0
    eps: float = 1e-8
    similarity_penalty: float = 0.1
    n_opd: int = 256
    n_rl: int = 256
    min_outcome_advantage: float = 0.0
    min_mixed_reward_ratio: float = 0.5

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if self.length_alpha < 0.0:
            raise ValueError("length_alpha must be >= 0.0.")
        if not (0.0 <= self.truncation_lambda <= 1.0):
            raise ValueError("truncation_lambda must be in [0.0, 1.0].")
        if self.max_length < 1:
            raise ValueError("max_length must be >= 1.")
        if not (0.0 < self.delta_ref_percentile <= 100.0):
            raise ValueError("delta_ref_percentile must be in (0.0, 100.0].")
        if self.n_opd < 1 or self.n_rl < 1:
            raise ValueError("n_opd and n_rl must be >= 1.")
        if not (0.0 <= self.min_mixed_reward_ratio <= 1.0):
            raise ValueError("min_mixed_reward_ratio must be in [0.0, 1.0].")


@dataclass
class DivergenceScore:
    """Support-aware conditional divergence summary for one prompt trajectory."""

    prompt_score: float
    mean_kl: float
    mean_support_weight: float
    top_k_overlap: float
    token_count: int
    delta_ref_used: float
    token_kls: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SENSCandidate:
    """Candidate synthesized task for Pool A (OPD) or Pool B (RL re-selection)."""

    task_id: str
    prompt: str
    skeleton: str = ""
    divergence_score: float = 0.0
    student_acc: Optional[float] = None
    teacher_acc: Optional[float] = None
    rl_weight: float = 0.0
    valid: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.skeleton:
            self.skeleton = normalize_task_skeleton(self.prompt)


@dataclass
class PoolSelectionResult:
    """Selection audit for Pool A (OPD) or Pool B (RL)."""

    pool_name: str
    selected: List[SENSCandidate]
    total_candidates: int
    valid_candidates: int
    unique_skeletons: int
    excluded_overlap_count: int = 0
    mixed_reward_count: int = 0
    mean_score: float = 0.0
    mean_teacher_advantage: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["selected_task_ids"] = [c.task_id for c in self.selected]
        del d["selected"]
        return d


@dataclass
class GeodesicProjectionReport:
    """Projection of a policy onto the 1D e-geodesic pi_lambda(S_k, T_k)."""

    optimal_lambda: float
    kl_to_start: float
    min_geodesic_kl: float
    explained_kl_fraction: float
    orthogonal_residual_fraction: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SENSRoundReport:
    """End-to-end audit receipt for one SENS self-evolution round."""

    round_index: int
    delta_ref_pool_a: float
    delta_ref_pool_b: float
    pool_a_selected: int
    pool_b_selected: int
    pool_b_excluded_overlap: int
    pool_b_mixed_reward_count: int
    mean_teacher_advantage: float
    opd_geodesic_explained: Optional[float] = None
    rl_orthogonal_residual: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_NUM_RE = re.compile(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?(?![A-Za-z_])")
_STR_RE = re.compile(r"(['\"])(?:\\.|(?!\1).)*\1")
_WS_RE = re.compile(r"\s+")


def normalize_task_skeleton(text: str) -> str:
    """Strip numeric/string literals and normalize whitespace to hash task structure."""
    norm = _STR_RE.sub("<STR>", text.strip().lower())
    norm = _NUM_RE.sub("<NUM>", norm)
    norm = _WS_RE.sub(" ", norm)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _token_set(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return float(len(a & b) / union) if union > 0 else 0.0


def calibrate_delta_ref(
    token_kls_batch: Sequence[Sequence[float]],
    *,
    percentile: float = 95.0,
    min_value: float = 1e-6,
) -> float:
    """Calibrate reference divergence scale delta_ref at the given percentile."""
    flat: List[float] = []
    for seq in token_kls_batch:
        for val in seq:
            v = float(val)
            if math.isfinite(v) and v >= 0.0:
                flat.append(v)
    if not flat:
        return min_value
    ref = float(np.percentile(np.asarray(flat, dtype=np.float64), percentile))
    return max(ref, min_value)


def _finalize_divergence_score(
    token_kls: List[float],
    support_weights: List[float],
    overlaps: List[float],
    *,
    delta_ref: Optional[float],
    delta_ref_percentile: float,
    length_alpha: float,
    truncation_lambda: float,
    max_length: int,
    eps: float,
) -> DivergenceScore:
    seq_len = len(token_kls)
    if seq_len == 0:
        return DivergenceScore(0.0, 0.0, 0.0, 1.0, 0, float(delta_ref or 1.0), [])

    d_ref = (
        float(delta_ref)
        if delta_ref is not None
        else calibrate_delta_ref([token_kls], percentile=delta_ref_percentile)
    )
    denom = max(d_ref, 0.0) + float(eps)

    s_scores = [min(1.0, kl_t / denom) * w_t for kl_t, w_t in zip(token_kls, support_weights)]
    damping = 1.0 - float(truncation_lambda) * min(float(seq_len) / float(max_length), 1.0)
    norm = float(seq_len) ** float(length_alpha)
    prompt_score = float(damping * sum(s_scores) / max(norm, 1e-12))

    return DivergenceScore(
        prompt_score=prompt_score,
        mean_kl=float(np.mean(token_kls)),
        mean_support_weight=float(np.mean(support_weights)),
        top_k_overlap=float(np.mean(overlaps)),
        token_count=seq_len,
        delta_ref_used=d_ref,
        token_kls=token_kls,
    )


def compute_support_aware_divergence_topk(
    student_top_ids: Any,
    student_top_logprobs: Any,
    teacher_top_ids: Any,
    teacher_top_logprobs: Any,
    *,
    vocab_size: Optional[int] = None,
    delta_ref: Optional[float] = None,
    delta_ref_percentile: float = 95.0,
    length_alpha: float = 0.5,
    truncation_lambda: float = 0.3,
    max_length: int = 4096,
    eps: float = 1e-8,
    response_mask: Optional[Any] = None,
) -> DivergenceScore:
    """Memory-safe sparse top-K SENS divergence (avoids gigabyte (L, V) float64 arrays).

    Args:
        student_top_ids: Token IDs of shape ``(L, K)`` for student support ``A_t``.
        student_top_logprobs: Log-probabilities of shape ``(L, K)`` for ``A_t``.
        teacher_top_ids: Token IDs of shape ``(L, K)`` for teacher support ``B_t``.
        teacher_top_logprobs: Log-probabilities of shape ``(L, K)`` for ``B_t``.
        vocab_size: Optional total vocabulary size used to estimate out-of-top-K tail mass.
        delta_ref: Reference divergence scale. If None, calibrated at ``delta_ref_percentile``.
        delta_ref_percentile: Percentile for self-calibration when ``delta_ref`` is None.
        length_alpha: Exponent alpha for length normalization ``1 / L^alpha``.
        truncation_lambda: Truncation damping coefficient ``lambda``.
        max_length: Context truncation horizon ``L_max``.
        eps: Numerical floor added to ``delta_ref``.
        response_mask: Optional boolean/0-1 mask of shape ``(L,)``.
    """
    s_ids = _to_int64_array(student_top_ids)
    s_lp = _to_float64_array(student_top_logprobs)
    t_ids = _to_int64_array(teacher_top_ids)
    t_lp = _to_float64_array(teacher_top_logprobs)

    if s_ids.ndim != 2 or s_lp.shape != s_ids.shape or t_ids.shape != s_ids.shape or t_lp.shape != s_ids.shape:
        raise ValueError(
            "student_top_ids, student_top_logprobs, teacher_top_ids, and teacher_top_logprobs "
            f"must all be 2D with matching shape (L, K); got {s_ids.shape}, {s_lp.shape}, "
            f"{t_ids.shape}, {t_lp.shape}."
        )

    seq_len, k = s_ids.shape
    if seq_len == 0 or k == 0:
        return DivergenceScore(0.0, 0.0, 0.0, 1.0, 0, float(delta_ref or 1.0), [])

    if response_mask is not None:
        mask = np.asarray(_to_float64_array(response_mask) > 0.5, dtype=bool)
        if mask.shape != (seq_len,):
            raise ValueError(f"response_mask must have shape ({seq_len},), got {mask.shape}.")
        s_ids = s_ids[mask]
        s_lp = s_lp[mask]
        t_ids = t_ids[mask]
        t_lp = t_lp[mask]
        seq_len = s_ids.shape[0]
        if seq_len == 0:
            return DivergenceScore(0.0, 0.0, 0.0, 1.0, 0, float(delta_ref or 1.0), [])

    s_probs = np.exp(np.minimum(s_lp, 0.0))
    t_probs = np.exp(np.minimum(t_lp, 0.0))
    tail_slots = float(max(int(vocab_size) - k, 1)) if vocab_size is not None else 1000.0

    token_kls: List[float] = []
    support_weights: List[float] = []
    overlaps: List[float] = []

    for t in range(seq_len):
        s_map = {int(tid): float(p) for tid, p in zip(s_ids[t], s_probs[t])}
        t_map = {int(tid): float(p) for tid, p in zip(t_ids[t], t_probs[t])}

        a_set = set(s_map.keys())
        b_set = set(t_map.keys())
        union_ids = sorted(a_set | b_set)

        s_rem = max(0.0, 1.0 - sum(s_map.values()))
        t_rem = max(0.0, 1.0 - sum(t_map.values()))
        s_tail = max(s_rem / tail_slots, 1e-30)
        t_tail = max(t_rem / tail_slots, 1e-30)

        ps_u = np.asarray([max(s_map.get(tid, s_tail), 1e-30) for tid in union_ids], dtype=np.float64)
        pt_u = np.asarray([max(t_map.get(tid, t_tail), 1e-30) for tid in union_ids], dtype=np.float64)
        ps_u = ps_u / np.sum(ps_u)
        pt_u = pt_u / np.sum(pt_u)

        kl_t = max(0.0, float(np.sum(pt_u * (np.log(pt_u) - np.log(ps_u)))))
        omega_t = float(sum(t_map.get(tid, t_tail) for tid in a_set))
        omega_t = min(1.0, max(0.0, omega_t))
        overlap_t = float(len(a_set & b_set) / float(max(len(a_set), 1)))

        token_kls.append(kl_t)
        support_weights.append(omega_t)
        overlaps.append(overlap_t)

    return _finalize_divergence_score(
        token_kls,
        support_weights,
        overlaps,
        delta_ref=delta_ref,
        delta_ref_percentile=delta_ref_percentile,
        length_alpha=length_alpha,
        truncation_lambda=truncation_lambda,
        max_length=max_length,
        eps=eps,
    )


def compute_support_aware_divergence(
    student_logits: Any,
    teacher_logits: Any,
    *,
    top_k: int = 16,
    delta_ref: Optional[float] = None,
    delta_ref_percentile: float = 95.0,
    length_alpha: float = 0.5,
    truncation_lambda: float = 0.3,
    max_length: int = 4096,
    eps: float = 1e-8,
    response_mask: Optional[Any] = None,
) -> DivergenceScore:
    """Compute SENS support-aware conditional divergence A(q; S, T) (Eqs. 1-3).

    Args:
        student_logits: Array/Tensor of shape ``(L, V)``.
        teacher_logits: Array/Tensor of shape ``(L, V)``.
        top_k: Number of top tokens in student set A_t and teacher set B_t.
        delta_ref: Reference divergence scale. If None, uses ``delta_ref_percentile``.
        delta_ref_percentile: Percentile for self-calibration when ``delta_ref`` is None.
        length_alpha: Exponent alpha for length normalization ``1 / L^alpha``.
        truncation_lambda: Truncation damping coefficient ``lambda``.
        max_length: Context truncation horizon ``L_max``.
        eps: Numerical floor added to ``delta_ref``.
        response_mask: Optional boolean/0-1 mask of shape ``(L,)`` selecting active tokens.
    """
    s_log = _to_float64_array(student_logits)
    t_log = _to_float64_array(teacher_logits)
    if s_log.ndim != 2 or t_log.ndim != 2 or s_log.shape != t_log.shape:
        raise ValueError(
            f"student_logits and teacher_logits must be 2D with matching shape (L, V); "
            f"got {s_log.shape} vs {t_log.shape}."
        )

    seq_len, vocab_size = s_log.shape
    if seq_len == 0 or vocab_size == 0:
        return DivergenceScore(0.0, 0.0, 0.0, 1.0, 0, float(delta_ref or 1.0), [])

    if response_mask is not None:
        mask = np.asarray(_to_float64_array(response_mask) > 0.5, dtype=bool)
        if mask.shape != (seq_len,):
            raise ValueError(f"response_mask must have shape ({seq_len},), got {mask.shape}.")
        s_log = s_log[mask]
        t_log = t_log[mask]
        seq_len = s_log.shape[0]
        if seq_len == 0:
            return DivergenceScore(0.0, 0.0, 0.0, 1.0, 0, float(delta_ref or 1.0), [])

    k = min(int(top_k), vocab_size)
    p_s_full = _softmax(s_log, axis=-1)
    p_t_full = _softmax(t_log, axis=-1)

    token_kls: List[float] = []
    support_weights: List[float] = []
    overlaps: List[float] = []

    for t in range(seq_len):
        ps = p_s_full[t]
        pt = p_t_full[t]

        a_idx = np.argpartition(ps, -k)[-k:]
        b_idx = np.argpartition(pt, -k)[-k:]
        a_set = set(int(i) for i in a_idx)
        b_set = set(int(i) for i in b_idx)
        u_idx = np.asarray(sorted(a_set | b_set), dtype=np.int64)

        ps_u = np.maximum(ps[u_idx], 1e-30)
        pt_u = np.maximum(pt[u_idx], 1e-30)
        ps_u = ps_u / np.sum(ps_u)
        pt_u = pt_u / np.sum(pt_u)

        kl_t = float(np.sum(pt_u * (np.log(pt_u) - np.log(ps_u))))
        kl_t = max(0.0, kl_t)
        omega_t = float(np.sum(pt[a_idx]))
        overlap_t = float(len(a_set & b_set) / float(k))

        token_kls.append(kl_t)
        support_weights.append(omega_t)
        overlaps.append(overlap_t)

    return _finalize_divergence_score(
        token_kls,
        support_weights,
        overlaps,
        delta_ref=delta_ref,
        delta_ref_percentile=delta_ref_percentile,
        length_alpha=length_alpha,
        truncation_lambda=truncation_lambda,
        max_length=max_length,
        eps=eps,
    )


def select_pool_a_opd(
    candidates: Sequence[SENSCandidate],
    *,
    n_opd: int,
    similarity_penalty: float = 0.1,
) -> PoolSelectionResult:
    """Select top-N_OPD deduplicated prompts from Pool A with O(n_opd * N) Jaccard penalty."""
    valid = [c for c in candidates if c.valid and math.isfinite(c.divergence_score)]
    best_by_skel: Dict[str, SENSCandidate] = {}
    for cand in valid:
        prev = best_by_skel.get(cand.skeleton)
        if prev is None or cand.divergence_score > prev.divergence_score:
            best_by_skel[cand.skeleton] = cand

    remaining = sorted(
        best_by_skel.values(),
        key=lambda c: (-c.divergence_score, c.task_id),
    )
    n_rem = len(remaining)
    token_sets = [_token_set(c.prompt) for c in remaining]
    max_sims = [0.0] * n_rem
    used = [False] * n_rem

    selected: List[SENSCandidate] = []
    target_n = min(int(n_opd), n_rem)
    pen = float(similarity_penalty)

    for _ in range(target_n):
        best_idx = -1
        best_adj = -float("inf")
        for idx in range(n_rem):
            if used[idx]:
                continue
            adj = remaining[idx].divergence_score - (pen * max_sims[idx] if pen > 0.0 else 0.0)
            if adj > best_adj:
                best_adj = adj
                best_idx = idx
        if best_idx < 0:
            break
        used[best_idx] = True
        selected.append(remaining[best_idx])

        if pen > 0.0 and len(selected) < target_n:
            chosen_toks = token_sets[best_idx]
            for idx in range(n_rem):
                if not used[idx]:
                    sim = _jaccard(token_sets[idx], chosen_toks)
                    if sim > max_sims[idx]:
                        max_sims[idx] = sim

    mean_score = float(np.mean([c.divergence_score for c in selected])) if selected else 0.0
    return PoolSelectionResult(
        pool_name="pool_a_opd",
        selected=selected,
        total_candidates=len(candidates),
        valid_candidates=len(valid),
        unique_skeletons=len(best_by_skel),
        mean_score=mean_score,
    )


def select_pool_b_rl(
    candidates: Sequence[SENSCandidate],
    *,
    pool_a_skeletons: Iterable[str],
    n_rl: int,
    min_advantage: float = 0.0,
    min_mixed_reward_ratio: float = 0.0,
) -> PoolSelectionResult:
    """Re-select RL tasks from disjoint Pool B via SENS Eq. (4) outcome advantage.

    ``w_k(q) = A(q; S_{k+1}, T_k) * max(0, p_hat_{T_k}(q) - p_hat_{S_{k+1}}(q))``

    Never mutates caller ``SENSCandidate`` instances in place. When
    ``min_mixed_reward_ratio > 0``, reserves at least
    ``ceil(min_mixed_reward_ratio * target_n)`` slots for mixed-reward prompts
    (``0 < student_acc < 1``) when available to prevent GRPO zero-variance collapse.
    """
    forbidden = set(pool_a_skeletons)
    excluded_overlap = 0
    valid_pool: List[SENSCandidate] = []

    for cand in candidates:
        if not cand.valid:
            continue
        if cand.skeleton in forbidden:
            excluded_overlap += 1
            continue
        if cand.student_acc is None or cand.teacher_acc is None:
            raise ValueError(
                f"Pool B candidate '{cand.task_id}' requires both student_acc and teacher_acc."
            )
        valid_pool.append(cand)

    best_by_skel: Dict[str, SENSCandidate] = {}
    for cand in valid_pool:
        adv = max(0.0, float(cand.teacher_acc) - float(cand.student_acc))
        weight = float(cand.divergence_score) * adv if adv > min_advantage else 0.0
        scored = replace(cand, rl_weight=weight)
        prev = best_by_skel.get(scored.skeleton)
        if prev is None or scored.rl_weight > prev.rl_weight:
            best_by_skel[scored.skeleton] = scored

    ranked = sorted(
        (c for c in best_by_skel.values() if c.rl_weight > 0.0),
        key=lambda c: (-c.rl_weight, c.task_id),
    )

    target_n = min(int(n_rl), len(ranked))
    if target_n == 0:
        selected: List[SENSCandidate] = []
    elif min_mixed_reward_ratio > 0.0:
        mixed = [c for c in ranked if c.student_acc is not None and 0.0 < float(c.student_acc) < 1.0]
        non_mixed = [c for c in ranked if not (c.student_acc is not None and 0.0 < float(c.student_acc) < 1.0)]
        min_mixed_slots = min(len(mixed), math.ceil(float(min_mixed_reward_ratio) * target_n))
        reserved = mixed[:min_mixed_slots]
        leftover = sorted(
            mixed[min_mixed_slots:] + non_mixed,
            key=lambda c: (-c.rl_weight, c.task_id),
        )
        selected = sorted(
            reserved + leftover[: target_n - len(reserved)],
            key=lambda c: (-c.rl_weight, c.task_id),
        )
    else:
        selected = ranked[:target_n]

    mixed_count = sum(
        1
        for c in selected
        if c.student_acc is not None and 0.0 < float(c.student_acc) < 1.0
    )
    mean_w = float(np.mean([c.rl_weight for c in selected])) if selected else 0.0
    mean_adv = (
        float(np.mean([float(c.teacher_acc) - float(c.student_acc) for c in selected]))
        if selected
        else 0.0
    )

    return PoolSelectionResult(
        pool_name="pool_b_rl",
        selected=selected,
        total_candidates=len(candidates),
        valid_candidates=len(valid_pool),
        unique_skeletons=len(best_by_skel),
        excluded_overlap_count=excluded_overlap,
        mixed_reward_count=mixed_count,
        mean_score=mean_w,
        mean_teacher_advantage=mean_adv,
    )


def compute_e_geodesic_projection(
    start_logits: Any,
    end_logits: Any,
    target_logits: Any,
    *,
    lambdas: Optional[Sequence[float]] = None,
    lambda_bounds: Tuple[float, float] = (-0.5, 2.0),
    tol: float = 1e-4,
) -> GeodesicProjectionReport:
    """Project target policy onto the 1D e-geodesic pi_lambda(start, end).

    Measures how much of ``KL(target || start)`` is explained by the 1D geometric
    mixture ``softmax((1 - lambda) log p_start + lambda log p_end)`` versus the
    orthogonal residual (SENS Section 5.2). Because ``KL(p_t || pi_lambda)`` is
    convex in ``lambda``, defaults to golden-section search on ``lambda_bounds``
    (or evaluates an explicit ``lambdas`` grid if supplied).
    """
    log_s = _log_softmax(_to_float64_array(start_logits), axis=-1)
    log_e = _log_softmax(_to_float64_array(end_logits), axis=-1)
    log_t = _log_softmax(_to_float64_array(target_logits), axis=-1)

    if not (log_s.shape == log_e.shape == log_t.shape):
        raise ValueError("start_logits, end_logits, and target_logits must share the same shape.")

    p_t = np.exp(log_t)
    kl_start = max(0.0, float(np.mean(np.sum(p_t * (log_t - log_s), axis=-1))))
    delta_log = log_e - log_s

    def _kl_at(lam: float) -> float:
        mix_log = _log_softmax(log_s + lam * delta_log, axis=-1)
        return max(0.0, float(np.mean(np.sum(p_t * (log_t - mix_log), axis=-1))))

    if lambdas is not None:
        best_lam = 0.0
        best_kl = float("inf")
        for lam in lambdas:
            val = _kl_at(float(lam))
            if val < best_kl:
                best_kl = val
                best_lam = float(lam)
    else:
        lo, hi = float(lambda_bounds[0]), float(lambda_bounds[1])
        inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
        inv_phi2 = (3.0 - math.sqrt(5.0)) / 2.0
        c = lo + inv_phi2 * (hi - lo)
        d = lo + inv_phi * (hi - lo)
        fc = _kl_at(c)
        fd = _kl_at(d)
        for _ in range(28):
            if abs(hi - lo) <= tol:
                break
            if fc < fd:
                hi = d
                d = c
                fd = fc
                c = lo + inv_phi2 * (hi - lo)
                fc = _kl_at(c)
            else:
                lo = c
                c = d
                fc = fd
                d = lo + inv_phi * (hi - lo)
                fd = _kl_at(d)
        mid = 0.5 * (lo + hi)
        fmid = _kl_at(mid)
        best_lam, best_kl = min(
            [(c, fc), (d, fd), (mid, fmid), (0.0, kl_start)],
            key=lambda kv: kv[1],
        )

    if kl_start <= 1e-12:
        explained = 1.0 if best_kl <= 1e-12 else 0.0
    else:
        explained = float(np.clip(1.0 - (best_kl / kl_start), 0.0, 1.0))

    return GeodesicProjectionReport(
        optimal_lambda=float(best_lam),
        kl_to_start=kl_start,
        min_geodesic_kl=float(best_kl),
        explained_kl_fraction=explained,
        orthogonal_residual_fraction=float(1.0 - explained),
    )


class SENSDualBranchController:
    """Stateful multi-round SENS coordinator for dual-branch LoRA self-evolution."""

    def __init__(self, config: Optional[SENSConfig] = None) -> None:
        self.config = config or SENSConfig()
        self.round_index: int = 0
        self.seen_pool_a_skeletons: Set[str] = set()
        self.seen_pool_b_skeletons: Set[str] = set()
        self.history: List[SENSRoundReport] = []

    def _resolve_delta_ref(
        self,
        explicit_val: Optional[float],
        candidates: Sequence[SENSCandidate],
    ) -> float:
        if explicit_val is not None and explicit_val > 0.0:
            return float(explicit_val)
        kls_batch = [
            c.metadata["token_kls"]
            for c in candidates
            if isinstance(c.metadata.get("token_kls"), (list, tuple)) and c.metadata["token_kls"]
        ]
        if kls_batch:
            return calibrate_delta_ref(
                kls_batch, percentile=self.config.delta_ref_percentile
            )
        return float(explicit_val or 0.0)

    def prepare_round(
        self,
        pool_a_candidates: Sequence[SENSCandidate],
        pool_b_candidates: Sequence[SENSCandidate],
        *,
        delta_ref_pool_a: Optional[float] = None,
        delta_ref_pool_b: Optional[float] = None,
        opd_geodesic: Optional[GeodesicProjectionReport] = None,
        rl_geodesic: Optional[GeodesicProjectionReport] = None,
    ) -> Tuple[PoolSelectionResult, PoolSelectionResult, SENSRoundReport]:
        """Select Pool A (OPD) and strictly disjoint Pool B (RL) for the next round."""
        self.round_index += 1

        prior_used = self.seen_pool_a_skeletons | self.seen_pool_b_skeletons
        fresh_a = [c for c in pool_a_candidates if c.skeleton not in prior_used]
        res_a = select_pool_a_opd(
            fresh_a,
            n_opd=self.config.n_opd,
            similarity_penalty=self.config.similarity_penalty,
        )
        round_a_skels = {c.skeleton for c in res_a.selected}
        self.seen_pool_a_skeletons.update(round_a_skels)

        res_b = select_pool_b_rl(
            pool_b_candidates,
            pool_a_skeletons=self.seen_pool_a_skeletons | self.seen_pool_b_skeletons,
            n_rl=self.config.n_rl,
            min_advantage=self.config.min_outcome_advantage,
            min_mixed_reward_ratio=self.config.min_mixed_reward_ratio,
        )
        self.seen_pool_b_skeletons.update(c.skeleton for c in res_b.selected)

        d_ref_a = self._resolve_delta_ref(delta_ref_pool_a, fresh_a)
        d_ref_b = self._resolve_delta_ref(delta_ref_pool_b, pool_b_candidates)

        report = SENSRoundReport(
            round_index=self.round_index,
            delta_ref_pool_a=d_ref_a,
            delta_ref_pool_b=d_ref_b,
            pool_a_selected=len(res_a.selected),
            pool_b_selected=len(res_b.selected),
            pool_b_excluded_overlap=res_b.excluded_overlap_count,
            pool_b_mixed_reward_count=res_b.mixed_reward_count,
            mean_teacher_advantage=res_b.mean_teacher_advantage,
            opd_geodesic_explained=(
                opd_geodesic.explained_kl_fraction if opd_geodesic is not None else None
            ),
            rl_orthogonal_residual=(
                rl_geodesic.orthogonal_residual_fraction if rl_geodesic is not None else None
            ),
        )
        self.history.append(report)
        return res_a, res_b, report
