"""Dual-Space Logit-KL Trust Region & GRPO-Lite Verification Advantage Weighting (NS-RSI v0.3.0).

Addresses the two empirical failure modes observed in real LLM continual RSI:
1. Multi-layer nonlinear amplification across stacked Transformer layers (`RMSNorm`,
   `SiLU`, `softmax`) even when per-layer linear `lora_A` updates lie strictly in the
   input null space -> solved by `AnchorKLRegularizer`, which anchors Gen-0 top-K
   (or full) log-probabilities on retention anchors with minimal memory overhead.
2. Small-batch self-play overfitting & mode collapse under uniform SFT on verified
   traces -> solved by `VerificationAdvantageWeighter` (GRPO-Lite inverse-difficulty
   x anti-duplicate diversity weighting, mean-normalized to 1.0).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


def _require_torch() -> None:
    if torch is None:
        raise ImportError("PyTorch is required for dual_space_regularizer.")


@dataclass(frozen=True)
class AnchorLogitSnapshot:
    """Compact Gen-0 logit snapshot for a single anchor batch (CPU-stored for zero VRAM tax)."""

    input_ids: Any  # torch.Tensor
    top_indices: Any  # torch.LongTensor of shape (..., top_k)
    top_log_probs: Any  # torch.FloatTensor of shape (..., top_k)


class AnchorKLRegularizer:
    """Lightweight top-K Forward-KL trust-region regularizer against Gen-0 anchor logits.

    Captures only the top-K Gen-0 log-probabilities on a small retention anchor set
    (stored on CPU to keep T4 VRAM overhead near zero) and computes:

        L_KL = beta * E_{x in anchors}[ sum_{v in topK(p0)} p0(v|x) * (log p0(v|x) - log p_theta(v|x)) ]

    Paired with Frequent-Directions input-space null-space projection, this forms
    NS-RSI v0.3.0's Dual-Space Invariance guarantee (linear input-space + nonlinear output-space).
    """

    def __init__(
        self,
        beta: float = 0.05,
        top_k: int = 32,
        temperature: float = 1.0,
    ) -> None:
        _require_torch()
        if beta < 0.0:
            raise ValueError(f"beta must be >= 0, got {beta}")
        if top_k < 2:
            raise ValueError(f"top_k must be >= 2, got {top_k}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.beta = float(beta)
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.snapshots: List[AnchorLogitSnapshot] = []
        self._cursor: int = 0

    @torch.no_grad()
    def capture_gen0_anchors(
        self,
        model: "nn.Module",
        batches: Sequence[Any],
        device: Optional[Any] = None,
    ) -> int:
        """Record compact Gen-0 top-K log-prob targets on CPU for each anchor batch."""
        _require_torch()
        self.snapshots.clear()
        self._cursor = 0
        was_training = model.training
        model.eval()

        for batch in batches:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            if device is not None:
                x_dev = x.to(device)
            else:
                x_dev = x

            if x_dev.dtype in (torch.int32, torch.int64):
                out = model(input_ids=x_dev)
                logits = out["logits"] if isinstance(out, dict) else (out.logits if hasattr(out, "logits") else out)
            else:
                out = model(x_dev)
                logits = out["logits"] if isinstance(out, dict) else (out.logits if hasattr(out, "logits") else out)

            logits_f = logits.float() / self.temperature
            vocab_dim = logits_f.shape[-1]
            k = min(self.top_k, vocab_dim)
            log_probs = F.log_softmax(logits_f, dim=-1)
            top_lp, top_idx = torch.topk(log_probs, k=k, dim=-1)

            self.snapshots.append(
                AnchorLogitSnapshot(
                    input_ids=x.detach().cpu(),
                    top_indices=top_idx.detach().cpu(),
                    top_log_probs=top_lp.detach().cpu(),
                )
            )

        if was_training:
            model.train()
        return len(self.snapshots)

    def kl_loss(
        self,
        model: "nn.Module",
        device: Optional[Any] = None,
        *,
        n_batches: int = 1,
    ) -> "torch.Tensor":
        """Compute differentiable top-K forward KL penalty on `n_batches` cycling anchors."""
        _require_torch()
        if not self.snapshots or self.beta == 0.0:
            return torch.zeros((), device=device, dtype=torch.float32)

        losses: List[torch.Tensor] = []
        count = min(max(1, n_batches), len(self.snapshots))
        for _ in range(count):
            snap = self.snapshots[self._cursor % len(self.snapshots)]
            self._cursor += 1

            x_dev = snap.input_ids.to(device) if device is not None else snap.input_ids
            top_idx = snap.top_indices.to(device) if device is not None else snap.top_indices
            ref_lp = snap.top_log_probs.to(device) if device is not None else snap.top_log_probs

            if x_dev.dtype in (torch.int32, torch.int64):
                out = model(input_ids=x_dev)
                logits = out["logits"] if isinstance(out, dict) else (out.logits if hasattr(out, "logits") else out)
            else:
                out = model(x_dev)
                logits = out["logits"] if isinstance(out, dict) else (out.logits if hasattr(out, "logits") else out)

            cur_logits = (logits.float() / self.temperature).gather(-1, top_idx)
            cur_lp_norm = F.log_softmax(cur_logits, dim=-1)

            # Re-normalize both ref and cur over top-K support so KL(p0 || p_theta) == 0 iff identical
            ref_p = F.softmax(ref_lp, dim=-1)
            ref_lp_norm = F.log_softmax(ref_lp, dim=-1)
            kl_per_pos = (ref_p * (ref_lp_norm - cur_lp_norm)).sum(dim=-1).clamp_min(0.0)
            losses.append(kl_per_pos.mean())

        mean_kl = torch.stack(losses).mean()
        return self.beta * mean_kl


@dataclass(frozen=True)
class WeightedTrace:
    """A verified self-play trace paired with its GRPO-Lite advantage weight."""

    task_id: str
    signature: str
    task_pass_rate: float
    weight: float
    payload: Any


class VerificationAdvantageWeighter:
    """GRPO-Lite inverse-difficulty x diversity advantage weighter for verified self-play traces.

    For each verified trace j from task t (with empirical pass rate p_t in (0, 1] and
    canonical signature frequency c(s_{t,j}) >= 1):

        raw_w = (1.0 - p_t + difficulty_eps) / sqrt(c(s_{t,j}))
        w     = clip(raw_w, min_weight, max_weight)
        w_norm = w / mean(w)

    Harder tasks (low p_t) and structurally novel verified traces (low c) receive higher
    gradient weight, while trivial tasks (p_t = 1.0) and duplicate solution templates are
    downweighted to prevent mode collapse and overfitting on small self-play batches.
    """

    def __init__(
        self,
        difficulty_eps: float = 0.15,
        min_weight: float = 0.25,
        max_weight: float = 3.0,
        normalize_mean: bool = True,
    ) -> None:
        if difficulty_eps <= 0.0:
            raise ValueError(f"difficulty_eps must be > 0, got {difficulty_eps}")
        if not (0.0 < min_weight <= max_weight):
            raise ValueError(f"Invalid weight bounds [{min_weight}, {max_weight}]")
        self.difficulty_eps = float(difficulty_eps)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.normalize_mean = bool(normalize_mean)

    def score_traces(
        self,
        traces: Sequence[Tuple[str, str, float, Any]],
    ) -> List[WeightedTrace]:
        """Score a batch of `(task_id, canonical_signature, task_pass_rate, payload)` tuples."""
        if not traces:
            return []

        sig_counts = Counter(sig for _, sig, _, _ in traces)
        raw_weights: List[float] = []
        for _, sig, pass_rate, _ in traces:
            p = min(max(float(pass_rate), 0.0), 1.0)
            diff_factor = (1.0 - p) + self.difficulty_eps
            div_factor = 1.0 / math.sqrt(max(1, sig_counts[sig]))
            w = min(max(diff_factor * div_factor, self.min_weight), self.max_weight)
            raw_weights.append(w)

        mean_w = sum(raw_weights) / len(raw_weights)
        if self.normalize_mean and mean_w > 0.0:
            final_weights = [w / mean_w for w in raw_weights]
        else:
            final_weights = raw_weights

        return [
            WeightedTrace(
                task_id=tid,
                signature=sig,
                task_pass_rate=float(pr),
                weight=float(w),
                payload=payload,
            )
            for (tid, sig, pr, payload), w in zip(traces, final_weights)
        ]
