"""NS-Dense-RSI: Continual Weight-Rewriting Loop with Null-Space Projection.

Targets dense small language models (default: ``Qwen/Qwen3.5-0.8B``) for
multi-generation continual recursive self-improvement (RSI):
  1. Measure gen-0 retention baseline (MMLU + ARC-Challenge NLL & accuracy) and
     held-out skill baseline (MATH-500 + GSM8K).
  2. Collect layer-wise retention-anchor activations via forward hooks and fit
     exact SVD/QR null-space projectors ``P_null^(l) = I - Q_l Q_l^T``.
  3. Across generations ``t = 1..T``:
       - Synthesize verified self-improvement traces on skill problems.
       - Apply null-space projected gradient updates to target linear/LoRA weights.
       - Gate acceptance with ``GatedRollbackController`` (``delta_nll < 0.03``,
         retention accuracy drift ``< 1.0 pp``); roll back immediately on violation.
  4. Export a structured JSON experiment receipt.

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ns_rsi.nullspace import (
    GatedRollbackController,
    NullSpaceProjector,
    RetentionMetrics,
    StepDecision,
)

try:
    import torch  # type: ignore
    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False


@dataclass
class DenseRSIConfig:
    """Configuration for NS-Dense-RSI on Qwen/Qwen3.5-0.8B."""

    model_id: str = "Qwen/Qwen3.5-0.8B"
    torch_dtype: str = "bfloat16"
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    nullspace_method: str = "svd"
    energy_threshold: float = 0.999
    max_rank_per_layer: Optional[int] = 128
    max_delta_nll: float = 0.03
    max_retention_drop_pp: float = 1.0
    generations: int = 5
    learning_rate: float = 2e-4
    max_tokens_per_layer: int = 512
    seed: int = 42
    receipt_path: str = "ns_dense_rsi_receipt.json"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DenseNullSpaceHookManager:
    """Captures retention-anchor input activations and projects dense/LoRA gradients."""

    def __init__(
        self,
        target_suffixes: Sequence[str],
        method: str = "svd",
        energy_threshold: float = 0.999,
        max_rank: Optional[int] = 128,
        max_tokens_per_layer: int = 512,
    ) -> None:
        self.target_suffixes = tuple(target_suffixes)
        self.method = method
        self.energy_threshold = energy_threshold
        self.max_rank = max_rank
        self.max_tokens_per_layer = max_tokens_per_layer
        self.projectors: Dict[str, NullSpaceProjector] = {}

    def _matches_target(self, module_name: str, module: Any) -> bool:
        if hasattr(module, "lora_A"):
            return True
        if any(module_name.endswith(sfx) for sfx in self.target_suffixes):
            return hasattr(module, "weight") and getattr(module.weight, "requires_grad", False)
        return False

    def fit_from_model(
        self,
        model: Any,
        retention_batches: Iterable[Dict[str, Any]],
    ) -> Dict[str, int]:
        """Run retention-anchor forward passes and fit layer-wise null-space projectors."""
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch is required to fit DenseNullSpaceHookManager.")

        buffers: Dict[str, List[np.ndarray]] = {}
        handles = []

        for name, module in model.named_modules():
            if not self._matches_target(name, module):
                continue
            buffers[name] = []

            def _make_hook(layer_name: str):
                def _hook(_mod, inputs, _output):
                    x = inputs[0]
                    if x is None:
                        return
                    flat = x.detach().reshape(-1, x.shape[-1]).to("cpu", dtype=torch.float32).numpy()
                    buffers[layer_name].append(flat)

                return _hook

            handles.append(module.register_forward_hook(_make_hook(name)))

        was_training = model.training
        model.eval()
        with torch.no_grad():
            for batch in retention_batches:
                model(**batch)
        for h in handles:
            h.remove()
        if was_training:
            model.train()

        ranks: Dict[str, int] = {}
        self.projectors.clear()
        for name, chunks in buffers.items():
            if not chunks:
                continue
            mat = np.concatenate(chunks, axis=0)
            if mat.shape[0] > self.max_tokens_per_layer:
                idx = np.linspace(0, mat.shape[0] - 1, self.max_tokens_per_layer, dtype=int)
                mat = mat[idx]
            proj = NullSpaceProjector(
                method=self.method,
                energy_threshold=self.energy_threshold,
                max_rank=self.max_rank,
            ).fit(mat, columns_are_samples=False)
            self.projectors[name] = proj
            ranks[name] = proj.rank
        return ranks

    def project_gradients(self, model: Any) -> int:
        """Project accumulated parameter gradients into their layer null spaces."""
        count = 0
        for name, module in model.named_modules():
            proj = self.projectors.get(name)
            if proj is None:
                continue
            if hasattr(module, "lora_A"):
                for _, lora_a in module.lora_A.items():
                    if lora_a.weight.grad is not None:
                        lora_a.weight.grad.data.copy_(
                            proj.project(lora_a.weight.grad.data, side="right")
                        )
                        count += 1
            elif hasattr(module, "weight") and module.weight.grad is not None:
                module.weight.grad.data.copy_(
                    proj.project(module.weight.grad.data, side="right")
                )
                count += 1
        return count


class NSDenseRSIRunner:
    """End-to-end continual weight-rewriting loop with null-space projection."""

    def __init__(self, config: Optional[DenseRSIConfig] = None) -> None:
        self.config = config or DenseRSIConfig()
        self.hook_manager = DenseNullSpaceHookManager(
            target_suffixes=self.config.target_modules,
            method=self.config.nullspace_method,
            energy_threshold=self.config.energy_threshold,
            max_rank=self.config.max_rank_per_layer,
            max_tokens_per_layer=self.config.max_tokens_per_layer,
        )
        self.controller = GatedRollbackController(
            max_delta_nll=self.config.max_delta_nll,
            max_retention_drop_pp=self.config.max_retention_drop_pp,
        )

    def build_lora_config(self) -> Any:
        """Build PEFT LoRA configuration for dense model weight rewriting."""
        from peft import LoraConfig, TaskType  # type: ignore

        return LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=list(self.config.target_modules),
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )

    @staticmethod
    def snapshot_trainable_state(model: Any) -> Dict[str, Any]:
        """Lightweight CPU snapshot of only trainable parameters for fast rollback."""
        return {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @staticmethod
    def restore_trainable_state(model: Any, snapshot: Dict[str, Any]) -> None:
        """Restore trainable parameters from a CPU snapshot."""
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in snapshot:
                    param.data.copy_(snapshot[name].to(device=param.device, dtype=param.dtype))

    def run_generations(
        self,
        model: Any,
        evaluate_fn: Callable[[Any], RetentionMetrics],
        train_generation_fn: Callable[[Any, int, DenseNullSpaceHookManager], None],
        retention_batches: Iterable[Dict[str, Any]],
    ) -> List[StepDecision]:
        """Run T continual RSI generations with null-space projection and rollback gating."""
        base_metrics = evaluate_fn(model)
        self.controller.set_baseline(self.snapshot_trainable_state(model), base_metrics)
        self.hook_manager.fit_from_model(model, retention_batches)

        decisions: List[StepDecision] = []
        for gen in range(1, self.config.generations + 1):
            train_generation_fn(model, gen, self.hook_manager)
            cand_metrics = evaluate_fn(model)
            cand_snapshot = self.snapshot_trainable_state(model)
            decision = self.controller.evaluate_and_gate(
                generation=gen,
                candidate_metrics=cand_metrics,
                candidate_snapshot=cand_snapshot,
                restore_fn=lambda snap: self.restore_trainable_state(model, snap),
            )
            decisions.append(decision)
        return decisions

    def export_receipt(
        self,
        decisions: Sequence[StepDecision],
        extra_metadata: Optional[Dict[str, Any]] = None,
        output_path: Optional[str] = None,
    ) -> Path:
        """Write a reproducible JSON receipt for the NS-Dense-RSI run."""
        path = Path(output_path or self.config.receipt_path)
        payload = {
            "framework": "ns-rsi",
            "algorithm": "NS-Dense-RSI",
            "author": "Shlok Bendkule (l4rp7)",
            "orcid": "0009-0004-8376-4387",
            "config": self.config.to_dict(),
            "decisions": [d.to_dict() for d in decisions],
            "metadata": extra_metadata or {},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path
