"""Verified On-Policy Self-Distillation Engine (OASIS + DCE + SRCL + VOPD) for NS-RSI v0.7.0.

Implements single-checkpoint, zero-external-teacher on-policy self-distillation designed
for consumer-GPU (1x-2x T4) packed-GGUF LoRA / NS-RSI training:

  1. OASIS Verified Shortest-Scaffold Gate (`arXiv:2609.37915`):
     Strictly restricts distillation to verified (correct) on-policy trajectories and
     picks the shortest verified scaffold. Explicitly guards against the naive
     forward-KL unverified-rollout collapse documented in `arXiv:2611.38946`.
  2. Dynamic Co-Evolution (DCE) + Self-Refined Concise Learning (SRCL) (`arXiv:2609.30652`):
     Co-evolves the detached privileged teacher checkpoint every round using the exact
     same loaded base weights (zero duplicate base model VRAM) while pairing reverse-KL
     distillation with shorter, answer-verified self-rewrites to curb `<think>` bloat.
  3. Verifiable On-Policy Distillation (VOPD) (`arXiv:2611.30325`):
     Projects verifier advantage onto the teacher's implicit-reward log-ratio direction
     and Rao-Blackwellizes over the vocabulary for dense, low-variance token-level updates.

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False


@dataclass
class RolloutCandidate:
    """Single on-policy rollout sampled from the current student checkpoint."""

    prompt: str
    response: str
    verified: bool
    token_length: int
    think_tokens: int = 0
    reward: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScaffoldSelection:
    """Selected OASIS on-policy scaffold and privileged teacher reference for one problem."""

    problem_id: str
    scaffold: RolloutCandidate
    teacher_reference_text: str
    n_candidates: int
    n_verified: int
    shortest_rewrite: Optional[RolloutCandidate] = None


@dataclass
class SelfDistillConfig:
    """Configuration for OASIS + DCE + SRCL + VOPD on-policy self-distillation."""

    kl_direction: Literal["reverse", "forward_clipped"] = "reverse"
    require_verified_scaffold: bool = True
    temperature: float = 1.0
    kl_clip_kappa: float = 10.0
    srcl_weight: float = 0.25
    vopd_beta: float = 0.5
    max_think_tokens: Optional[int] = None
    dce_update_every_round: bool = True

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError("temperature must be strictly positive.")
        if self.kl_clip_kappa <= 0.0:
            raise ValueError("kl_clip_kappa must be strictly positive.")
        # Guard against arXiv:2611.38946 naive forward-KL collapse on unverified rollouts.
        if self.kl_direction == "forward_clipped" and not self.require_verified_scaffold:
            raise ValueError(
                "Unsafe configuration (arXiv:2611.38946): forward-KL self-distillation "
                "without require_verified_scaffold=True degrades reasoning accuracy."
            )


def select_oasis_shortest_verified_scaffold(
    problem_id: str,
    candidates: Sequence[RolloutCandidate],
    *,
    gold_reference: Optional[str] = None,
    require_verified: bool = True,
    max_think_tokens: Optional[int] = None,
) -> Optional[ScaffoldSelection]:
    """Select the shortest verified on-policy scaffold (OASIS, arXiv:2609.37915).

    Returns ``None`` when ``require_verified=True`` and no rollout passes verification,
    masking out failed problems so updates never chase unrecoverable privileged prefixes.
    When multiple distinct verified attempts exist and no ``gold_reference`` is given,
    a *distinct* verified attempt is used as the privileged teacher context (OASIS rule).
    """
    if not candidates:
        return None

    verified_pool = [c for c in candidates if c.verified]
    if max_think_tokens is not None:
        within_budget = [c for c in verified_pool if c.think_tokens <= max_think_tokens]
        if within_budget:
            verified_pool = within_budget

    if require_verified and not verified_pool:
        return None

    pool = verified_pool if verified_pool else list(candidates)
    ordered = sorted(pool, key=lambda c: (c.token_length, c.think_tokens, -c.reward))
    shortest = ordered[0]

    if gold_reference is not None and gold_reference.strip():
        teacher_ref = gold_reference.strip()
    elif len(ordered) >= 2:
        # Distinct verified attempt provides non-identical privileged teacher signal (OASIS).
        teacher_ref = ordered[1].response
    else:
        # Fall back to distinct unverified attempt if available, else the scaffold itself.
        distinct_other = [c for c in candidates if c is not shortest]
        teacher_ref = distinct_other[0].response if distinct_other else shortest.response

    return ScaffoldSelection(
        problem_id=problem_id,
        scaffold=shortest,
        teacher_reference_text=teacher_ref,
        n_candidates=len(candidates),
        n_verified=len(verified_pool),
        shortest_rewrite=shortest if len(ordered) >= 2 else None,
    )


def format_privileged_teacher_prompt(
    problem_prompt: str,
    privileged_reference: str,
) -> str:
    """Place reference guidance in the user turn for the detached privileged teacher (DCE/OPSD)."""
    return (
        f"{problem_prompt}\n\n"
        f"[Verified Reference Solution for Guidance]\n{privileged_reference}\n"
        f"Produce a clear, concise, step-by-step solution."
    )


def _require_torch() -> None:
    if not _HAS_TORCH:  # pragma: no cover
        raise ImportError("PyTorch is required for self-distillation tensor losses.")


def compute_clipped_kl_loss(
    student_logits: "torch.Tensor",
    teacher_logits: "torch.Tensor",
    response_mask: "torch.Tensor",
    *,
    direction: Literal["reverse", "forward_clipped"] = "reverse",
    temperature: float = 1.0,
    clip_kappa: float = 10.0,
) -> Tuple["torch.Tensor", Dict[str, float]]:
    """Compute token-level reverse-KL or clipped forward-KL with strict teacher stop-grad.

    Args:
        student_logits: ``[B, T, V]`` student logits (gradients flow here).
        teacher_logits: ``[B, T, V]`` privileged teacher logits (detached via stop-grad).
        response_mask: ``[B, T]`` binary/float mask (1.0 on response tokens, 0.0 on prompt/pad).
    """
    _require_torch()
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: student={tuple(student_logits.shape)} vs teacher={tuple(teacher_logits.shape)}"
        )
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0")

    s_logp = F.log_softmax(student_logits.float() / temperature, dim=-1)
    t_logp = F.log_softmax(teacher_logits.detach().float() / temperature, dim=-1)

    if direction == "reverse":
        # D_KL(p_student || sg(q_teacher)) = sum_v p_s * (log p_s - log q_t)
        p_s = s_logp.exp()
        per_tok_kl = (p_s * (s_logp - t_logp)).sum(dim=-1)
    elif direction == "forward_clipped":
        # Clipped D_KL(sg(q_teacher) || p_student) = min(kappa, sum_v q_t * (log q_t - log p_s))
        q_t = t_logp.exp()
        per_tok_kl = (q_t * (t_logp - s_logp)).sum(dim=-1)
    else:
        raise ValueError(f"Unsupported kl_direction: {direction}")

    clipped_kl = torch.clamp(per_tok_kl, min=0.0, max=float(clip_kappa))
    mask_f = response_mask.to(device=student_logits.device, dtype=torch.float32)
    denom = mask_f.sum().clamp_min(1.0)
    loss = (clipped_kl * mask_f).sum() / denom * (temperature ** 2)

    with torch.no_grad():
        raw_mean = float(((per_tok_kl * mask_f).sum() / denom).item())
        clip_frac = float((((per_tok_kl > clip_kappa).float() * mask_f).sum() / denom).item())
    return loss, {
        "kl_loss": float(loss.detach().item()),
        "kl_raw_mean": raw_mean,
        "kl_clip_frac": clip_frac,
        "active_tokens": float(mask_f.sum().item()),
    }


def compute_vopd_loss(
    student_logits: "torch.Tensor",
    teacher_logits: "torch.Tensor",
    response_mask: "torch.Tensor",
    verifier_advantage: "torch.Tensor",
    *,
    temperature: float = 1.0,
    beta: float = 0.5,
    clip_kappa: float = 10.0,
) -> Tuple["torch.Tensor", Dict[str, float]]:
    """Verifiable On-Policy Distillation loss (VOPD, arXiv:2611.30325).

    Combines dense reverse-KL on-policy distillation with a Rao-Blackwellized
    verifier-advantage weighting aligned along the teacher's implicit-reward
    direction ``r_T(v | s) = log q_T(v | s) - log p_theta(v | s)`` over the full
    vocabulary, avoiding the high variance of sparse trajectory-level GRPO alone.

    Args:
        student_logits: ``[B, T, V]`` student logits.
        teacher_logits: ``[B, T, V]`` privileged teacher logits (stop-grad).
        response_mask: ``[B, T]`` response token mask.
        verifier_advantage: ``[B]`` or ``[B, 1]`` centered verifier advantage per sequence.
    """
    _require_torch()
    base_kl, kl_stats = compute_clipped_kl_loss(
        student_logits,
        teacher_logits,
        response_mask,
        direction="reverse",
        temperature=temperature,
        clip_kappa=clip_kappa,
    )

    s_logp = F.log_softmax(student_logits.float() / temperature, dim=-1)
    t_logp = F.log_softmax(teacher_logits.detach().float() / temperature, dim=-1)
    p_s = s_logp.exp()

    # Teacher implicit reward direction (detached baseline) projected over full vocabulary:
    # E_{v ~ p_s}[ r_T(v | s) ] where r_T = sg(log q_T - log p_s_old), differentiating through p_s.
    r_implicit = (t_logp - s_logp.detach()).clamp(min=-clip_kappa, max=clip_kappa)
    # Rao-Blackwellized expected implicit reward per token: sum_v p_theta(v|s) * r_T(v|s)
    rb_expected_reward = (p_s * r_implicit).sum(dim=-1)

    adv = verifier_advantage.to(device=student_logits.device, dtype=torch.float32)
    if adv.ndim == 1:
        adv = adv.unsqueeze(-1)
    # Positive advantage amplifies movement toward teacher's implicit-reward direction;
    # negative advantage dampens it cleanly (clamped multiplier prevents gradient sign flips).
    adv_weight = (1.0 + float(beta) * torch.tanh(adv)).clamp(min=0.1, max=2.0)

    mask_f = response_mask.to(device=student_logits.device, dtype=torch.float32)
    denom = mask_f.sum().clamp_min(1.0)
    # Maximize expected implicit reward weighted by verifier advantage -> minimize negative.
    rb_term = -((adv_weight * rb_expected_reward) * mask_f).sum() / denom * (temperature ** 2)
    total_loss = 0.5 * base_kl + 0.5 * rb_term

    stats = dict(kl_stats)
    stats["vopd_total_loss"] = float(total_loss.detach().item())
    stats["vopd_rb_term"] = float(rb_term.detach().item())
    stats["mean_advantage"] = float(adv.mean().item())
    return total_loss, stats


def compute_srcl_concise_loss(
    student_logits: "torch.Tensor",
    target_ids: "torch.Tensor",
    response_mask: "torch.Tensor",
    *,
    compression_ratios: Optional["torch.Tensor"] = None,
) -> Tuple["torch.Tensor", Dict[str, float]]:
    """Self-Refined Concise Learning loss (SRCL, arXiv:2609.30652).

    Computes masked cross-entropy on shorter, answer-verified self-rewrites, optionally
    weighted by each rewrite's length compression ratio ``clamp(L_orig / L_short, 1.0, 2.0)``.
    """
    _require_torch()
    bsz, seqlen, vocab = student_logits.shape
    per_tok_ce = F.cross_entropy(
        student_logits.float().reshape(-1, vocab),
        target_ids.long().reshape(-1),
        reduction="none",
    ).reshape(bsz, seqlen)

    mask_f = response_mask.to(device=student_logits.device, dtype=torch.float32)
    if compression_ratios is not None:
        w = compression_ratios.to(device=student_logits.device, dtype=torch.float32).clamp(min=1.0, max=2.0)
        if w.ndim == 1:
            w = w.unsqueeze(-1)
        weights = mask_f * w
    else:
        weights = mask_f

    denom = weights.sum().clamp_min(1.0)
    loss = (per_tok_ce * weights).sum() / denom
    return loss, {
        "srcl_loss": float(loss.detach().item()),
        "srcl_tokens": float(mask_f.sum().item()),
    }


class DynamicCoEvolutionTeacher:
    """Zero-extra-VRAM co-evolving privileged teacher (DCE, arXiv:2609.30652).

    Runs teacher forward passes directly through the *exact same* loaded model under
    ``torch.no_grad()`` (or an optional detached lightweight LoRA state snapshot) so
    a 35B packed-GGUF model never duplicates base weights in GPU VRAM.
    """

    def __init__(
        self,
        model: Any,
        *,
        snapshot_lora_only: bool = True,
    ) -> None:
        _require_torch()
        self.model = model
        self.snapshot_lora_only = snapshot_lora_only
        self.round_index: int = 0
        self._teacher_lora_state: Optional[Dict[str, "torch.Tensor"]] = None
        if snapshot_lora_only:
            self.sync_from_student()

    def _collect_lora_params(self) -> Dict[str, "torch.Tensor"]:
        out: Dict[str, "torch.Tensor"] = {}
        for name, param in self.model.named_parameters():
            lname = name.lower()
            if "lora_a" in lname or "lora_b" in lname:
                out[name] = param.detach().clone()
        return out

    def sync_from_student(self) -> int:
        """Promote current student checkpoint to be the round-k privileged teacher (DCE)."""
        if self.snapshot_lora_only:
            self._teacher_lora_state = self._collect_lora_params()
        self.round_index += 1
        return self.round_index

    def forward_teacher_logits(self, forward_fn: Callable[[Any], "torch.Tensor"]) -> "torch.Tensor":
        """Evaluate detached teacher logits with zero duplicate base-weight memory."""
        saved_student: Dict[str, "torch.Tensor"] = {}
        swapped = False
        if self.snapshot_lora_only and self._teacher_lora_state:
            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    if name in self._teacher_lora_state:
                        saved_student[name] = param.detach().clone()
                        param.copy_(self._teacher_lora_state[name].to(device=param.device, dtype=param.dtype))
                swapped = True

        was_training = self.model.training
        try:
            self.model.eval()
            with torch.no_grad():
                logits = forward_fn(self.model)
            return logits.detach()
        finally:
            if swapped:
                with torch.no_grad():
                    for name, param in self.model.named_parameters():
                        if name in saved_student:
                            param.copy_(saved_student[name])
            if was_training:
                self.model.train()


class OASISDCEDistiller:
    """High-level single-GPU OASIS + DCE + SRCL + VOPD loss orchestrator."""

    def __init__(self, config: Optional[SelfDistillConfig] = None) -> None:
        self.config = config or SelfDistillConfig()
        self.history: List[Dict[str, float]] = []

    def compute_step_loss(
        self,
        student_logits: "torch.Tensor",
        teacher_logits: "torch.Tensor",
        response_mask: "torch.Tensor",
        *,
        verifier_advantage: Optional["torch.Tensor"] = None,
        srcl_student_logits: Optional["torch.Tensor"] = None,
        srcl_target_ids: Optional["torch.Tensor"] = None,
        srcl_mask: Optional["torch.Tensor"] = None,
        srcl_compression_ratios: Optional["torch.Tensor"] = None,
    ) -> Tuple["torch.Tensor", Dict[str, float]]:
        """Compute combined OASIS/DCE/VOPD + optional SRCL concise-rewrite loss."""
        if verifier_advantage is not None:
            distill_loss, metrics = compute_vopd_loss(
                student_logits,
                teacher_logits,
                response_mask,
                verifier_advantage,
                temperature=self.config.temperature,
                beta=self.config.vopd_beta,
                clip_kappa=self.config.kl_clip_kappa,
            )
        else:
            distill_loss, metrics = compute_clipped_kl_loss(
                student_logits,
                teacher_logits,
                response_mask,
                direction=self.config.kl_direction,
                temperature=self.config.temperature,
                clip_kappa=self.config.kl_clip_kappa,
            )

        total_loss = distill_loss
        if (
            self.config.srcl_weight > 0.0
            and srcl_student_logits is not None
            and srcl_target_ids is not None
            and srcl_mask is not None
        ):
            srcl_loss, srcl_metrics = compute_srcl_concise_loss(
                srcl_student_logits,
                srcl_target_ids,
                srcl_mask,
                compression_ratios=srcl_compression_ratios,
            )
            total_loss = total_loss + float(self.config.srcl_weight) * srcl_loss
            metrics.update(srcl_metrics)

        metrics["total_loss"] = float(total_loss.detach().item())
        self.history.append(metrics)
        return total_loss, metrics
