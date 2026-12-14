"""Soft-MTP & Two-Stage Frozen-Backbone MTP Drafter Alignment for NS-RSI v0.7.1.

Prevents the severe speculative-decoding acceptance-rate regression observed when
fine-tuning a target LLM backbone while leaving its native Multi-Token Prediction
(MTP / `nextn` / `blk.40`) head frozen:

  1. Soft-MTP KL Gradient Recovery (`arXiv:2610.38331`):
     Standard hard-label MTP cross-entropy gradient decomposes as:
         grad_CE(z_mtp) = (p_mtp - e_y) = (p_mtp - p_ntp) + (p_ntp - e_y)
     The second term is a high-variance noisy residual (~80% of gradient norm at ~4x
     lower SNR). `compute_soft_mtp_loss` and `soft_mtp_ce_gradient_hook` recover the
     pure KL self-distillation gradient ``(p_mtp - sg(p_ntp))`` cleanly, compatible
     with standard and fused cross-entropy kernels.
     (v0.7.1: uses zero-allocation in-place ``scatter_add_`` on ``p_ntp`` instead of
     materializing a ``[B, T, V]`` ``F.one_hot`` tensor, saving ~2 GB VRAM at
     ``T=2048, V=248k``, and automatically masks HuggingFace ``ignore_index=-100``
     labels so token 0's gradient is never corrupted.)
  2. Two-Stage Frozen-Backbone MTP Alignment (`arXiv:2611.25813`, `arXiv:2610.00888`):
     Freezes 100% of backbone parameters and trains ONLY the lightweight 1-layer MTP
     drafter on backbone-generated CoT trajectories, recovering >=96% of speculative
     block efficiency (`beta`) on consumer GPUs without touching backbone weights.

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False


DEFAULT_MTP_NAME_PATTERNS: Tuple[str, ...] = (
    "nextn",
    "mtp",
    "speculative_head",
    "draft_head",
    "blk.40",
)


@dataclass
class MTPAlignConfig:
    """Configuration for Two-Stage Frozen-Backbone Soft-MTP Drafter Alignment."""

    temperature: float = 1.0
    hard_ce_mix: float = 0.0
    learning_rate: float = 1e-4
    max_grad_norm: float = 1.0
    mtp_name_patterns: Tuple[str, ...] = DEFAULT_MTP_NAME_PATTERNS


@dataclass
class MTPAcceptanceMetrics:
    """Measured speculative drafting quality of an MTP head against the target backbone."""

    top1_acceptance_rate: float
    top5_acceptance_rate: float
    expected_block_efficiency: float
    mean_kl_to_ntp: float
    tokens_evaluated: int


def _require_torch() -> None:
    if not _HAS_TORCH:  # pragma: no cover
        raise ImportError("PyTorch is required for Soft-MTP drafter alignment.")


def compute_soft_mtp_loss(
    mtp_logits: "torch.Tensor",
    ntp_logits: "torch.Tensor",
    mask: Optional["torch.Tensor"] = None,
    *,
    target_ids: Optional["torch.Tensor"] = None,
    temperature: float = 1.0,
    hard_ce_mix: float = 0.0,
    ignore_index: int = -100,
) -> Tuple["torch.Tensor", Dict[str, float]]:
    """Compute Soft-MTP KL self-distillation loss from detached NTP logits (`arXiv:2610.38331`)."""
    _require_torch()
    if mtp_logits.shape != ntp_logits.shape:
        raise ValueError(
            f"MTP/NTP logit shape mismatch: {tuple(mtp_logits.shape)} vs {tuple(ntp_logits.shape)}"
        )
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive.")

    mtp_logp = F.log_softmax(mtp_logits.float() / temperature, dim=-1)
    ntp_logp = F.log_softmax(ntp_logits.detach().float() / temperature, dim=-1)
    ntp_p = ntp_logp.exp()

    per_tok_kl = (ntp_p * (ntp_logp - mtp_logp)).sum(dim=-1)

    if mask is not None:
        m = mask.to(device=mtp_logits.device, dtype=torch.float32)
    else:
        m = torch.ones(mtp_logits.shape[:-1], device=mtp_logits.device, dtype=torch.float32)

    if target_ids is not None:
        valid_mask = (target_ids.to(device=mtp_logits.device) != int(ignore_index)).to(dtype=torch.float32)
        m = m * valid_mask

    denom = m.sum().clamp_min(1.0)
    kl_loss = (per_tok_kl * m).sum() / denom * (temperature ** 2)

    total_loss = kl_loss
    hard_val = 0.0
    if hard_ce_mix > 0.0 and target_ids is not None:
        vocab = mtp_logits.shape[-1]
        per_tok_ce = F.cross_entropy(
            mtp_logits.float().reshape(-1, vocab),
            target_ids.to(device=mtp_logits.device, dtype=torch.long).reshape(-1),
            ignore_index=int(ignore_index),
            reduction="none",
        ).reshape(mtp_logits.shape[:-1])
        hard_loss = (per_tok_ce * m).sum() / denom
        total_loss = (1.0 - float(hard_ce_mix)) * kl_loss + float(hard_ce_mix) * hard_loss
        hard_val = float(hard_loss.detach().item())

    return total_loss, {
        "soft_mtp_kl": float(kl_loss.detach().item()),
        "hard_ce": hard_val,
        "total_loss": float(total_loss.detach().item()),
        "active_tokens": float(m.sum().item()),
    }


def soft_mtp_ce_gradient_hook(
    mtp_logits: "torch.Tensor",
    ntp_logits: "torch.Tensor",
    target_ids: "torch.Tensor",
    mask: Optional["torch.Tensor"] = None,
    *,
    ignore_index: int = -100,
) -> "torch.Tensor":
    """One-line straight-through Soft-MTP CE gradient recovery hook (`arXiv:2610.38331`).

    Uses in-place ``scatter_add_`` (zero ``[B, T, V]`` one-hot allocation) and masks
    ``target_ids == ignore_index`` (default HuggingFace ``-100``) automatically.
    """
    _require_torch()
    if not mtp_logits.requires_grad:
        return mtp_logits

    ntp_det = ntp_logits.detach().float()
    tgt = target_ids.to(device=mtp_logits.device, dtype=torch.long)
    valid_mask = (tgt != int(ignore_index)).to(device=mtp_logits.device, dtype=torch.float32)
    if mask is not None:
        mask_f = mask.to(device=mtp_logits.device, dtype=torch.float32) * valid_mask
    else:
        mask_f = valid_mask
    denom = mask_f.sum().clamp_min(1.0)
    vocab = int(mtp_logits.shape[-1])
    safe_tgt = tgt.clamp(min=0, max=vocab - 1).unsqueeze(-1)
    neg_valid = (-valid_mask).unsqueeze(-1)
    scale_factor = (mask_f / denom).unsqueeze(-1)

    def _strip_residual(grad: "torch.Tensor") -> "torch.Tensor":
        p_ntp = F.softmax(ntp_det, dim=-1)
        p_ntp.scatter_add_(-1, safe_tgt, neg_valid)
        p_ntp.mul_(scale_factor)
        return (grad.float() - p_ntp).to(dtype=grad.dtype)

    mtp_logits.register_hook(_strip_residual)
    return mtp_logits


def freeze_backbone_unfreeze_mtp(
    model: Any,
    *,
    mtp_name_patterns: Sequence[str] = DEFAULT_MTP_NAME_PATTERNS,
) -> Dict[str, int]:
    """Freeze all backbone parameters and unfreeze ONLY MTP/nextn drafter parameters."""
    _require_torch()
    patterns = tuple(p.lower() for p in mtp_name_patterns)
    frozen_tensors = 0
    trainable_tensors = 0
    trainable_params = 0

    for name, param in model.named_parameters():
        lname = name.lower()
        if any(pat in lname for pat in patterns):
            param.requires_grad = True
            trainable_tensors += 1
            trainable_params += int(param.numel())
        else:
            param.requires_grad = False
            frozen_tensors += 1

    if trainable_tensors == 0:
        raise ValueError(
            f"No MTP parameters matched patterns {patterns}. "
            "Check your model's MTP/nextn module naming before two-stage alignment."
        )
    return {
        "frozen_tensors": frozen_tensors,
        "trainable_mtp_tensors": trainable_tensors,
        "trainable_mtp_params": trainable_params,
    }


def compute_expected_block_efficiency(alpha: float, lookahead_k: int = 3) -> float:
    """Expected tokens accepted per target step ``beta = sum_{j=0}^{K} alpha^j``."""
    a = max(0.0, min(1.0, float(alpha)))
    return float(sum(a ** j for j in range(max(1, int(lookahead_k)) + 1)))


def measure_mtp_acceptance_rate(
    ntp_logits_seq: Iterable[Tuple["torch.Tensor", "torch.Tensor", Optional["torch.Tensor"]]],
    *,
    lookahead_k: int = 1,
) -> MTPAcceptanceMetrics:
    """Measure greedy top-1 / top-5 agreement and KL divergence between MTP and NTP heads."""
    _require_torch()
    top1_hits = 0.0
    top5_hits = 0.0
    kl_sum = 0.0
    tok_total = 0.0

    with torch.no_grad():
        for mtp_logits, ntp_logits, mask in ntp_logits_seq:
            m = (
                mask.to(device=mtp_logits.device, dtype=torch.float32)
                if mask is not None
                else torch.ones(mtp_logits.shape[:-1], device=mtp_logits.device, dtype=torch.float32)
            )
            ntp_top1 = ntp_logits.argmax(dim=-1)
            mtp_top1 = mtp_logits.argmax(dim=-1)
            top1_hits += float(((mtp_top1 == ntp_top1).float() * m).sum().item())

            k = min(5, mtp_logits.shape[-1])
            mtp_top5 = mtp_logits.topk(k=k, dim=-1).indices
            in_top5 = (mtp_top5 == ntp_top1.unsqueeze(-1)).any(dim=-1).float()
            top5_hits += float((in_top5 * m).sum().item())

            mtp_logp = F.log_softmax(mtp_logits.float(), dim=-1)
            ntp_logp = F.log_softmax(ntp_logits.float(), dim=-1)
            kl_tok = (ntp_logp.exp() * (ntp_logp - mtp_logp)).sum(dim=-1)
            kl_sum += float((kl_tok * m).sum().item())
            tok_total += float(m.sum().item())

    denom = max(tok_total, 1.0)
    alpha1 = top1_hits / denom
    alpha5 = top5_hits / denom
    return MTPAcceptanceMetrics(
        top1_acceptance_rate=round(alpha1, 6),
        top5_acceptance_rate=round(alpha5, 6),
        expected_block_efficiency=round(compute_expected_block_efficiency(alpha1, lookahead_k=lookahead_k), 4),
        mean_kl_to_ntp=round(kl_sum / denom, 6),
        tokens_evaluated=int(tok_total),
    )


class TwoStageMTPAligner:
    """Two-stage Soft-MTP drafter aligner (`arXiv:2611.25813` + `arXiv:2610.38331`)."""

    def __init__(
        self,
        model: Any,
        config: Optional[MTPAlignConfig] = None,
    ) -> None:
        _require_torch()
        self.model = model
        self.config = config or MTPAlignConfig()
        self.freeze_report = freeze_backbone_unfreeze_mtp(
            model, mtp_name_patterns=self.config.mtp_name_patterns
        )
        trainable = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=self.config.learning_rate)
        self.step_count = 0

    def align_step(
        self,
        mtp_logits: "torch.Tensor",
        ntp_logits: "torch.Tensor",
        mask: Optional["torch.Tensor"] = None,
        target_ids: Optional["torch.Tensor"] = None,
    ) -> Dict[str, float]:
        """Run one frozen-backbone Soft-MTP optimizer step on aligned MTP/NTP logits."""
        self.optimizer.zero_grad(set_to_none=True)
        loss, metrics = compute_soft_mtp_loss(
            mtp_logits,
            ntp_logits.detach(),
            mask=mask,
            target_ids=target_ids,
            temperature=self.config.temperature,
            hard_ce_mix=self.config.hard_ce_mix,
        )
        loss.backward()
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(trainable, self.config.max_grad_norm)
        self.optimizer.step()
        self.step_count += 1
        metrics["step"] = float(self.step_count)
        return metrics
