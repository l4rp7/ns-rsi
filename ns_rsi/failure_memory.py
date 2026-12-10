"""Failure-Aware Contrastive Rollback & Safe Meta-RSI Strategy Evolver.

When a local RSI generation drops performance and triggers rollback:
  1. Weights revert cleanly to the last verified checkpoint, BUT `FailureMemory`
     persists what went wrong (`failure_ledger.jsonl`) across rollbacks & reboots.
  2. Failing `(prompt, chosen_good, rejected_bad)` pairs feed a differentiable
     SimPO/DPO-Lite contrastive loss on the next cycle so the model actively
     pushes probability away from the failed mode instead of repeating it.
  3. `MetaRSIEvolver` adapts mutable RSI strategy knobs (`lr`, `kl_beta`,
     `temperature`, `reflection_hint`) based on failure history while verifying
     an **Immutable Kernel SHA-256** over the Retention/Canary/Tri-Gate rules
     so the model can NEVER reward-hack its own verifier.

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


@dataclass
class FailureEpisode:
    """Persistent record of one rolled-back RSI run or user-reported failure."""

    episode_id: str
    generation: int
    timestamp_utc: str
    failed_gate: str  # e.g. "retention_nll", "skill_drop", "diversity_collapse", "canary", "user_correction"
    reason: str
    lr_used: float
    kl_beta_used: float
    prompt: str = ""
    chosen_good: str = ""
    rejected_bad: str = ""
    lesson: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FailureMemory:
    """Append-only crash-safe failure ledger that survives weight rollbacks and reboots."""

    def __init__(self, ledger_path: str | Path, max_in_memory: int = 200) -> None:
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_in_memory = int(max_in_memory)
        self.episodes: List[FailureEpisode] = []
        self._load()

    def _load(self) -> None:
        if not self.ledger_path.exists():
            return
        loaded: List[FailureEpisode] = []
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                loaded.append(FailureEpisode(**json.loads(line)))
            except Exception:
                continue
        self.episodes = loaded[-self.max_in_memory :]

    def record_failure(
        self,
        *,
        generation: int,
        failed_gate: str,
        reason: str,
        lr_used: float,
        kl_beta_used: float,
        prompt: str = "",
        chosen_good: str = "",
        rejected_bad: str = "",
        lesson: str = "",
    ) -> FailureEpisode:
        ep = FailureEpisode(
            episode_id=f"fail_g{generation}_{int(time.time() * 1000)}",
            generation=int(generation),
            timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            failed_gate=str(failed_gate),
            reason=str(reason),
            lr_used=float(lr_used),
            kl_beta_used=float(kl_beta_used),
            prompt=prompt,
            chosen_good=chosen_good,
            rejected_bad=rejected_bad,
            lesson=lesson or f"Avoid {failed_gate}: {reason}",
        )
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ep.to_dict()) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.episodes.append(ep)
        if len(self.episodes) > self.max_in_memory:
            self.episodes = self.episodes[-self.max_in_memory :]
        return ep

    def recent_contrastive_pairs(self, limit: int = 8) -> List[FailureEpisode]:
        """Return recent failure episodes that have both chosen_good and rejected_bad."""
        pairs = [ep for ep in reversed(self.episodes) if ep.prompt and ep.chosen_good and ep.rejected_bad]
        return pairs[:limit]

    def build_reflection_hint(self, max_lessons: int = 3) -> str:
        """Compact natural-language anti-failure hint injected into self-play prompts."""
        if not self.episodes:
            return ""
        seen = []
        for ep in reversed(self.episodes):
            if ep.lesson and ep.lesson not in seen:
                seen.append(ep.lesson)
            if len(seen) >= max_lessons:
                break
        if not seen:
            return ""
        return "Lessons from prior rolled-back runs (do not repeat): " + "; ".join(seen)

    def summary(self) -> Dict[str, Any]:
        gate_counts: Dict[str, int] = {}
        for ep in self.episodes:
            gate_counts[ep.failed_gate] = gate_counts.get(ep.failed_gate, 0) + 1
        return {
            "total_failures_logged": len(self.episodes),
            "contrastive_pairs_available": len(self.recent_contrastive_pairs(limit=self.max_in_memory)),
            "by_gate": gate_counts,
        }


def compute_contrastive_failure_loss(
    chosen_logits: "torch.Tensor",
    rejected_logits: "torch.Tensor",
    chosen_labels: "torch.Tensor",
    rejected_labels: "torch.Tensor",
    *,
    beta: float = 0.1,
    margin: float = 0.25,
) -> "torch.Tensor":
    """SimPO-style reference-free contrastive loss pushing away from prior rolled-back failures.

    Computes length-normalized log-probability margin:
        L = -log sigmoid( beta * (mean_logp(chosen) - mean_logp(rejected)) - margin )
    """
    if torch is None:
        raise ImportError("PyTorch is required for compute_contrastive_failure_loss.")

    def _mean_seq_logp(logits: "torch.Tensor", labels: "torch.Tensor") -> "torch.Tensor":
        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        safe_labels = shift_labels.clamp_min(0)
        log_probs = F.log_softmax(shift_logits, dim=-1)
        tok_lp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        masked_lp = tok_lp * mask.float()
        denom = mask.float().sum(dim=-1).clamp_min(1.0)
        return masked_lp.sum(dim=-1) / denom

    lp_chosen = _mean_seq_logp(chosen_logits, chosen_labels)
    lp_rejected = _mean_seq_logp(rejected_logits, rejected_labels)
    return -F.logsigmoid(beta * (lp_chosen - lp_rejected) - margin).mean()


@dataclass
class RSIStrategy:
    """Mutable Meta-RSI hyperparameters that evolve across generations."""

    learning_rate: float = 1.5e-4
    kl_beta: float = 0.05
    temperature: float = 0.7
    contrastive_weight: float = 0.20
    consecutive_rollbacks: int = 0
    consecutive_accepts: int = 0
    meta_updates: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MetaRSIEvolver:
    """Safe Meta-RSI controller that improves its own training strategy under an Immutable Kernel."""

    def __init__(
        self,
        immutable_kernel_config: Dict[str, Any],
        *,
        initial_strategy: Optional[RSIStrategy] = None,
        min_lr: float = 1e-5,
        max_lr: float = 5e-4,
        min_kl_beta: float = 0.01,
        max_kl_beta: float = 0.50,
    ) -> None:
        self._kernel_snapshot = json.dumps(immutable_kernel_config, sort_keys=True)
        self.kernel_sha256 = hashlib.sha256(self._kernel_snapshot.encode("utf-8")).hexdigest()
        self.strategy = initial_strategy or RSIStrategy()
        self.min_lr = float(min_lr)
        self.max_lr = float(max_lr)
        self.min_kl_beta = float(min_kl_beta)
        self.max_kl_beta = float(max_kl_beta)

    def verify_immutable_kernel(self, current_kernel_config: Dict[str, Any]) -> bool:
        """Guarantee that Retention/Canary/Tri-Gate safety thresholds were NOT tampered with."""
        cur_hash = hashlib.sha256(
            json.dumps(current_kernel_config, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if cur_hash != self.kernel_sha256:
            raise SecurityError(
                f"IMMUTABLE KERNEL VIOLATION: verifier/gate config mutated "
                f"(expected {self.kernel_sha256[:12]}, got {cur_hash[:12]})."
            )
        return True

    def adapt_after_outcome(self, *, accepted: bool, failed_gate: str = "") -> RSIStrategy:
        """Evolve RSI hyperparameters based on real gate outcome."""
        s = self.strategy
        s.meta_updates += 1
        if accepted:
            s.consecutive_accepts += 1
            s.consecutive_rollbacks = 0
            # Gently recover LR and relax temperature slightly after 2 consecutive verified wins
            if s.consecutive_accepts >= 2:
                s.learning_rate = min(self.max_lr, s.learning_rate * 1.15)
                s.kl_beta = max(self.min_kl_beta, s.kl_beta * 0.90)
        else:
            s.consecutive_rollbacks += 1
            s.consecutive_accepts = 0
            # Gate-specific intelligent adaptation (not blind retry!)
            if "retention" in failed_gate or "nll" in failed_gate:
                s.learning_rate = max(self.min_lr, s.learning_rate * 0.60)
                s.kl_beta = min(self.max_kl_beta, s.kl_beta * 1.60)
            elif "diversity" in failed_gate or "pass4" in failed_gate or "entropy" in failed_gate:
                s.temperature = min(1.05, s.temperature + 0.08)
                s.learning_rate = max(self.min_lr, s.learning_rate * 0.75)
                s.contrastive_weight = min(0.50, s.contrastive_weight + 0.05)
            else:
                s.learning_rate = max(self.min_lr, s.learning_rate * 0.70)
                s.contrastive_weight = min(0.50, s.contrastive_weight + 0.05)
        return s


class SecurityError(RuntimeError):
    """Raised when an immutable safety/verifier kernel hash check fails."""
