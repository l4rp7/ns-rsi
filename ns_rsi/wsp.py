"""Null-Space Weight Space Programming (WSP) Engine for NS-RSI v0.6.0.

Compiles verified contrast pairs directly into closed-form, zero-gradient LoRA
weight updates strictly orthogonal to both a model's retention anchor subspace
(`U_ret`, shared with `FrequentDirectionsNullSpace`) and previously compiled
cognitive specialists:

  1. Closed-Form Orthogonal Multi-Specialist Compilation:
     For each specialist s with contrast embeddings D_s = E_s^+ - E_s^-,
     projects D_s orthogonal to U_accum = QR([U_ret, V_1^T, ..., V_{s-1}^T]),
     extracts top-r_s singular directions V_s, and expands U_accum so multiple
     cognitive modes compose without destructive interference.
  2. Composable Weight-Space Skill Algebra (+a +b -c):
     Supports signed algebraic composition (`{"reasoning": +1.0, "coding": +0.8,
     "sycophancy": -0.6}`) where negative weights flip the sign of B_s while
     keeping A_s strictly in null(U_ret^T), guaranteeing dW @ U_ret == 0.
  3. Circuit-Atlas (.cidx) Sensitivity Weighting & Safety Guardrails:
     Applies middle-late depth sensitivity + periodic full-attention boost for
     hybrid SSM/Attention MoE models while strictly excluding unused MTP/nextn
     heads (`blk.>=num_layers`, `nextn`, `mtp`), MoE router gates
     (`ffn_gate_inp`), embeddings, and 1D norm tensors.
  4. WSP <-> NS-RSI Bridge (Generation 0.5 Warm-Start):
     - Shares/folds directly with `FrequentDirectionsNullSpace` so subsequent
       gradient-based NS-RSI cycles never overwrite WSP-compiled skills.
     - Warm-starts PyTorch PEFT LoRA modules directly in memory.
     - Exports atomic GGUF v3 LoRA adapters (`export_lora_to_gguf`) + Ollama
       Modelfiles + portable `.npz` pre-calibrated anchor basis packs.
     - Provides gated multi-alpha tournament selection (`select_best_alpha`).

Zero required dependencies beyond `numpy` (optional `torch` for PEFT warm-start).

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ns_rsi.fd_nullspace import FoldRecord, FrequentDirectionsNullSpace
from ns_rsi.gguf_export import (
    export_lora_to_gguf,
    inspect_gguf_file,
    write_ollama_modelfile,
)

try:
    import torch  # type: ignore

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False


_GGUF_TO_PEFT_PROJ: Dict[str, str] = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate_shexp": "mlp.shared_expert.gate_proj",
    "ffn_up_shexp": "mlp.shared_expert.up_proj",
    "ffn_down_shexp": "mlp.shared_expert.down_proj",
    "ssm_in": "linear_attn.in_proj",
    "ssm_out": "linear_attn.out_proj",
}

_SAFE_TRUNK_KEYS: Tuple[str, ...] = (
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
    "ffn_gate_shexp",
    "ffn_up_shexp",
    "ffn_down_shexp",
    "ssm_in",
    "ssm_out",
)

_FORBIDDEN_SUBSTRINGS: Tuple[str, ...] = (
    "nextn",
    "mtp",
    "ffn_gate_inp",
    "token_embd",
    "embed_tokens",
    "lm_head",
    "norm",
    "bias",
)

_BLK_RE = re.compile(r"blk\.(\d+)\.")
_PEFT_LAYER_RE = re.compile(r"layers\.(\d+)\.")


def is_safe_trunk_tensor(
    name: str,
    shape: Sequence[int],
    num_layers: int,
    *,
    allow_routed_experts: bool = False,
) -> bool:
    """Return True iff tensor is a safe 2D backbone trunk projection for WSP edits."""
    if len(shape) != 2:
        return False
    if int(shape[0]) <= 0 or int(shape[1]) <= 0:
        return False
    low = name.lower()
    if low == "output.weight" or any(bad in low for bad in _FORBIDDEN_SUBSTRINGS):
        return False
    if not allow_routed_experts and (".exps" in low or "_exps" in low):
        return False

    m = _BLK_RE.search(name)
    if not m:
        return False
    layer_idx = int(m.group(1))
    if layer_idx < 0 or layer_idx >= int(num_layers):
        return False

    return any(tok in name for tok in _SAFE_TRUNK_KEYS)


@dataclass(frozen=True)
class WSPTrunkTensor:
    """Descriptor for one verified 2D trunk weight tensor inside a Circuit Atlas."""

    name: str
    in_dim: int
    out_dim: int
    layer_idx: int
    tensor_type: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "shape": [int(self.in_dim), int(self.out_dim)],
            "layer_idx": int(self.layer_idx),
            "type": self.tensor_type,
        }


@dataclass
class WSPCircuitAtlas:
    """Model trunk topology (`.cidx`) governing which tensors WSP may safely edit."""

    model_name: str
    num_layers: int
    d_model: int
    trunk_tensors: List[WSPTrunkTensor]
    excluded_tensors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model_name,
            "num_layers": int(self.num_layers),
            "d_model": int(self.d_model),
            "trunk_tensors_count": len(self.trunk_tensors),
            "excluded_tensors_count": len(self.excluded_tensors),
            "trunk_tensors": [t.to_dict() for t in self.trunk_tensors],
            "excluded_tensors": list(self.excluded_tensors),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        d_model: Optional[int] = None,
        allow_routed_experts: bool = False,
    ) -> "WSPCircuitAtlas":
        """Load and safety-filter a `.cidx.json` Circuit Atlas dictionary."""
        num_layers = int(data["num_layers"])
        model_name = str(data.get("model", data.get("model_name", "unknown")))
        raw_tensors = list(data.get("trunk_tensors", []))

        safe: List[WSPTrunkTensor] = []
        excluded: List[str] = list(data.get("excluded_tensors", []))
        inferred_dims: List[int] = []

        for item in raw_tensors:
            tname = str(item["name"])
            shape = item.get("shape")
            if shape is None and "in_dim" in item and "out_dim" in item:
                shape = [int(item["in_dim"]), int(item["out_dim"])]
            if not isinstance(shape, (list, tuple)) or not is_safe_trunk_tensor(
                tname, shape, num_layers, allow_routed_experts=allow_routed_experts
            ):
                excluded.append(tname)
                continue
            m = _BLK_RE.search(tname)
            assert m is not None
            l_idx = int(m.group(1))
            in_d, out_d = int(shape[0]), int(shape[1])
            inferred_dims.extend([in_d, out_d])
            safe.append(
                WSPTrunkTensor(
                    name=tname,
                    in_dim=in_d,
                    out_dim=out_d,
                    layer_idx=l_idx,
                    tensor_type=str(item.get("type", "")),
                )
            )

        resolved_d = int(d_model) if d_model is not None else int(data.get("d_model", 0))
        if resolved_d <= 0 and inferred_dims:
            vals, counts = np.unique(np.asarray(inferred_dims), return_counts=True)
            resolved_d = int(vals[int(np.argmax(counts))])

        return cls(
            model_name=model_name,
            num_layers=num_layers,
            d_model=resolved_d,
            trunk_tensors=safe,
            excluded_tensors=excluded,
        )

    @classmethod
    def default_transformer_atlas(
        cls,
        num_layers: int,
        d_model: int,
        *,
        ffn_dim: Optional[int] = None,
        kv_dim: Optional[int] = None,
        model_name: str = "generic-transformer",
        hybrid_ssm_stride: Optional[int] = None,
        shared_expert_dim: Optional[int] = None,
    ) -> "WSPCircuitAtlas":
        """Construct a clean GGUF trunk atlas for dense or hybrid SSM/MoE transformers."""
        ffn = int(ffn_dim or (4 * d_model))
        kv = int(kv_dim or d_model)
        tensors: List[WSPTrunkTensor] = []
        for l_idx in range(int(num_layers)):
            is_full_attn = (
                True
                if hybrid_ssm_stride is None
                else ((l_idx % int(hybrid_ssm_stride)) == (int(hybrid_ssm_stride) - 1))
            )
            if is_full_attn:
                tensors.extend(
                    [
                        WSPTrunkTensor(f"blk.{l_idx}.attn_q.weight", d_model, d_model, l_idx),
                        WSPTrunkTensor(f"blk.{l_idx}.attn_k.weight", d_model, kv, l_idx),
                        WSPTrunkTensor(f"blk.{l_idx}.attn_v.weight", d_model, kv, l_idx),
                        WSPTrunkTensor(f"blk.{l_idx}.attn_output.weight", d_model, d_model, l_idx),
                    ]
                )
            else:
                tensors.extend(
                    [
                        WSPTrunkTensor(f"blk.{l_idx}.ssm_in.weight", d_model, d_model, l_idx),
                        WSPTrunkTensor(f"blk.{l_idx}.ssm_out.weight", d_model, d_model, l_idx),
                    ]
                )

            if shared_expert_dim is not None:
                shexp = int(shared_expert_dim)
                tensors.extend(
                    [
                        WSPTrunkTensor(f"blk.{l_idx}.ffn_gate_shexp.weight", d_model, shexp, l_idx),
                        WSPTrunkTensor(f"blk.{l_idx}.ffn_up_shexp.weight", d_model, shexp, l_idx),
                        WSPTrunkTensor(f"blk.{l_idx}.ffn_down_shexp.weight", shexp, d_model, l_idx),
                    ]
                )
            else:
                tensors.extend(
                    [
                        WSPTrunkTensor(f"blk.{l_idx}.ffn_gate.weight", d_model, ffn, l_idx),
                        WSPTrunkTensor(f"blk.{l_idx}.ffn_up.weight", d_model, ffn, l_idx),
                        WSPTrunkTensor(f"blk.{l_idx}.ffn_down.weight", ffn, d_model, l_idx),
                    ]
                )
        return cls(
            model_name=model_name,
            num_layers=int(num_layers),
            d_model=int(d_model),
            trunk_tensors=tensors,
        )


def compute_retention_basis(
    retention_source: Union[FrequentDirectionsNullSpace, np.ndarray],
    *,
    var_keep: float = 0.85,
    max_k: int = 128,
    min_k: int = 1,
    sv_tol: float = 1e-10,
) -> Tuple[np.ndarray, float]:
    """Extract orthonormal retention basis `U_ret` of shape `(d_model, k)` in float64."""
    if isinstance(retention_source, FrequentDirectionsNullSpace):
        if not retention_source.is_fitted:
            raise RuntimeError("FrequentDirectionsNullSpace must be fitted before WSP compilation.")
        q = np.ascontiguousarray(retention_source.basis, dtype=np.float64)
        sv = retention_source.singular_values
        if sv.size > 0 and q.shape[1] > 0:
            total = float(np.sum(sv ** 2))
            kept = float(np.sum(sv[: q.shape[1]] ** 2))
            var_ratio = kept / total if total > 0.0 else 1.0
        else:
            var_ratio = 1.0
        return q, float(var_ratio)

    arr = np.asarray(retention_source, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D retention anchors (N, d_model), got shape {arr.shape}")
    if not (0.0 < var_keep <= 1.0):
        raise ValueError(f"var_keep must be in (0, 1], got {var_keep}")

    centered = arr - arr.mean(axis=0, keepdims=True) if arr.shape[0] > 1 else arr
    _, sv, vt = np.linalg.svd(centered, full_matrices=False)
    valid = sv > max(sv_tol, sv_tol * (float(sv[0]) if sv.size else 0.0))
    if not np.any(valid):
        return np.zeros((arr.shape[1], 0), dtype=np.float64), 0.0

    sv_valid = sv[valid]
    vt_valid = vt[valid]
    energy = np.cumsum(sv_valid ** 2) / (float(np.sum(sv_valid ** 2)) + 1e-12)
    k_var = int(np.searchsorted(energy, var_keep) + 1)
    hard_cap = min(int(max_k), vt_valid.shape[0], arr.shape[1] - 1)
    k = max(min(int(min_k), hard_cap), min(k_var, hard_cap))
    if k <= 0:
        return np.zeros((arr.shape[1], 0), dtype=np.float64), 0.0

    u_ret = np.ascontiguousarray(vt_valid[:k].T, dtype=np.float64)
    return u_ret, float(energy[k - 1])


def project_orthogonal(matrix: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Right-project row vectors `M` onto `null(basis^T)` via `M - (M @ U) @ U^T`."""
    m = np.asarray(matrix, dtype=np.float64)
    u = np.asarray(basis, dtype=np.float64)
    if u.size == 0 or u.shape[1] == 0:
        return m.copy()
    if m.ndim == 1:
        return m - u @ (u.T @ m)
    if m.ndim == 2:
        if m.shape[1] != u.shape[0]:
            raise ValueError(f"Dimension mismatch: matrix cols {m.shape[1]} != basis rows {u.shape[0]}")
        return m - (m @ u) @ u.T
    raise ValueError(f"Expected 1D or 2D array, got shape {m.shape}")


def compute_cidx_layer_weights(
    num_layers: int,
    contrast_snr: float = 1.0,
    *,
    center_ratio: float = 0.60,
    sigma_ratio: float = 0.2375,
    full_attn_stride: Optional[int] = 4,
    full_attn_boost: float = 1.15,
) -> List[float]:
    """Compute mean-normalized `.cidx` layer sensitivity weights across transformer depth."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    center = float(center_ratio) * float(num_layers)
    sigma = max(float(sigma_ratio) * float(num_layers), 1.0)
    snr_scale = min(max(float(contrast_snr), 0.5), 1.5)

    raw: List[float] = []
    for i in range(int(num_layers)):
        bell = math.exp(-0.5 * ((i - center) / sigma) ** 2)
        boost = (
            float(full_attn_boost)
            if (full_attn_stride is not None and full_attn_stride > 0 and (i % full_attn_stride) == (full_attn_stride - 1))
            else 1.0
        )
        raw.append((0.25 + 0.75 * bell) * boost * snr_scale)

    mean_w = sum(raw) / float(len(raw))
    return [round(w / mean_w, 6) for w in raw]


@dataclass
class SpecialistSubspace:
    """Orthogonalized contrast subspace compiled for one cognitive specialist."""

    name: str
    basis: np.ndarray
    normalized_sv: np.ndarray
    raw_sv: np.ndarray
    pair_count: int
    orth_energy_ratio: float
    retention_leak: float

    @property
    def rank(self) -> int:
        return int(self.basis.shape[0])

    def summary(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "rank": self.rank,
            "pairs": int(self.pair_count),
            "orth_energy_ratio": round(float(self.orth_energy_ratio), 6),
            "retention_leak": float(self.retention_leak),
        }


@dataclass
class CompiledWSPBank:
    """Multi-specialist orthogonal WSP bank anchored to a retention basis `U_ret`."""

    d_model: int
    retention_basis: np.ndarray
    retention_variance_kept: float
    specialists: Dict[str, SpecialistSubspace]
    cross_specialist_max_leak: float
    max_retention_leak: float
    layer_weights: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_rank(self) -> int:
        return sum(spec.rank for spec in self.specialists.values())

    @property
    def specialist_names(self) -> List[str]:
        return list(self.specialists.keys())

    @property
    def mean_orth_energy_ratio(self) -> float:
        if not self.specialists:
            return 0.0
        return float(np.mean([s.orth_energy_ratio for s in self.specialists.values()]))

    def compose(
        self,
        weights: Optional[Mapping[str, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compose selected specialists algebraically (`+a +b -c`) in orthogonal weight space."""
        if weights is None:
            active_weights = {name: 1.0 for name in self.specialists}
        else:
            unknown = [k for k in weights if k not in self.specialists]
            if unknown:
                raise KeyError(
                    f"Unknown specialist(s) in skill algebra: {unknown}. "
                    f"Available: {self.specialist_names}"
                )
            active_weights = {k: float(v) for k, v in weights.items() if abs(float(v)) > 0.0}

        if not active_weights:
            raise ValueError("Skill composition has zero active specialists.")

        v_blocks: List[np.ndarray] = []
        mag_blocks: List[np.ndarray] = []
        sign_blocks: List[np.ndarray] = []
        for name, coeff in active_weights.items():
            spec = self.specialists[name]
            if spec.rank == 0:
                continue
            v_blocks.append(spec.basis.astype(np.float64, copy=False))
            mag_blocks.append(spec.normalized_sv.astype(np.float64, copy=False) * abs(coeff))
            sign_blocks.append(np.full((spec.rank,), 1.0 if coeff >= 0.0 else -1.0, dtype=np.float64))

        if not v_blocks:
            raise ValueError("All active specialists have rank 0.")

        return (
            np.vstack(v_blocks),
            np.concatenate(mag_blocks),
            np.concatenate(sign_blocks),
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "d_model": int(self.d_model),
            "retention_rank": int(self.retention_basis.shape[1]),
            "retention_variance_kept": round(float(self.retention_variance_kept), 6),
            "total_rank": self.total_rank,
            "max_retention_leak": float(self.max_retention_leak),
            "cross_specialist_max_leak": float(self.cross_specialist_max_leak),
            "mean_orth_energy_ratio": round(self.mean_orth_energy_ratio, 6),
            "specialists": {k: v.summary() for k, v in self.specialists.items()},
            "num_layers": len(self.layer_weights),
        }

    def save_anchor_basis(self, path: str | Path) -> Path:
        """Atomically save `U_ret` + compiled specialist bases into a portable `.npz` pack."""
        out = Path(path)
        if out.suffix != ".npz":
            out = out.with_suffix(".npz")
        out.parent.mkdir(parents=True, exist_ok=True)

        arrays: Dict[str, np.ndarray] = {
            "retention_basis": self.retention_basis.astype(np.float32),
            "layer_weights": np.asarray(self.layer_weights, dtype=np.float32),
        }
        spec_meta: List[Dict[str, Any]] = []
        for idx, (name, spec) in enumerate(self.specialists.items()):
            arrays[f"spec_{idx}_basis"] = spec.basis.astype(np.float32)
            arrays[f"spec_{idx}_norm_sv"] = spec.normalized_sv.astype(np.float32)
            arrays[f"spec_{idx}_raw_sv"] = spec.raw_sv.astype(np.float32)
            spec_meta.append(
                {
                    "idx": idx,
                    "name": name,
                    "pair_count": int(spec.pair_count),
                    "orth_energy_ratio": float(spec.orth_energy_ratio),
                    "retention_leak": float(spec.retention_leak),
                }
            )

        manifest = {
            "format": "ns_rsi_wsp_anchor_pack_v1",
            "d_model": int(self.d_model),
            "retention_variance_kept": float(self.retention_variance_kept),
            "cross_specialist_max_leak": float(self.cross_specialist_max_leak),
            "max_retention_leak": float(self.max_retention_leak),
            "specialists": spec_meta,
            "metadata": self.metadata,
        }
        arrays["manifest_json"] = np.frombuffer(
            json.dumps(manifest).encode("utf-8"), dtype=np.uint8
        )

        tmp = out.parent / f".{out.stem}.tmp.{os.getpid()}.npz"
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)
        return out

    @classmethod
    def load_anchor_basis(cls, path: str | Path) -> "CompiledWSPBank":
        """Load a portable `.npz` WSP anchor + specialist pack saved by `save_anchor_basis`."""
        with np.load(Path(path), allow_pickle=False) as z:
            manifest = json.loads(bytes(z["manifest_json"].tolist()).decode("utf-8"))
            u_ret = np.ascontiguousarray(z["retention_basis"], dtype=np.float64)
            layer_w = [float(x) for x in z["layer_weights"].tolist()]
            specs: Dict[str, SpecialistSubspace] = {}
            for sm in manifest["specialists"]:
                idx = int(sm["idx"])
                specs[str(sm["name"])] = SpecialistSubspace(
                    name=str(sm["name"]),
                    basis=np.ascontiguousarray(z[f"spec_{idx}_basis"], dtype=np.float64),
                    normalized_sv=np.ascontiguousarray(z[f"spec_{idx}_norm_sv"], dtype=np.float64),
                    raw_sv=np.ascontiguousarray(z[f"spec_{idx}_raw_sv"], dtype=np.float64),
                    pair_count=int(sm["pair_count"]),
                    orth_energy_ratio=float(sm["orth_energy_ratio"]),
                    retention_leak=float(sm["retention_leak"]),
                )
        return cls(
            d_model=int(manifest["d_model"]),
            retention_basis=u_ret,
            retention_variance_kept=float(manifest["retention_variance_kept"]),
            specialists=specs,
            cross_specialist_max_leak=float(manifest["cross_specialist_max_leak"]),
            max_retention_leak=float(manifest["max_retention_leak"]),
            layer_weights=layer_w,
            metadata=dict(manifest.get("metadata", {})),
        )


def _normalize_contrast_input(
    val: Union[np.ndarray, Tuple[np.ndarray, np.ndarray]],
    d_model: int,
    name: str,
) -> np.ndarray:
    if isinstance(val, tuple) and len(val) == 2:
        pos = np.asarray(val[0], dtype=np.float64)
        neg = np.asarray(val[1], dtype=np.float64)
        if pos.shape != neg.shape:
            raise ValueError(f"Specialist '{name}': pos shape {pos.shape} != neg shape {neg.shape}")
        diffs = pos - neg
    else:
        diffs = np.asarray(val, dtype=np.float64)
    if diffs.ndim == 1:
        diffs = diffs[None, :]
    if diffs.ndim != 2 or diffs.shape[1] != d_model:
        raise ValueError(f"Specialist '{name}': expected shape (N, {d_model}), got {diffs.shape}")
    return diffs


def _compute_orth_leak(a_rows: np.ndarray, b_cols: np.ndarray) -> float:
    if a_rows.size == 0 or b_cols.size == 0:
        return 0.0
    denom = float(np.linalg.norm(a_rows)) + 1e-12
    return float(np.linalg.norm(a_rows @ b_cols) / denom)



def _symmetric_polar_rows(mat: np.ndarray, sv_rel_tol: float = 1e-7) -> Tuple[np.ndarray, bool]:
    """Return the nearest row-orthonormal matrix (Lowdin / polar factor) U @ Vt.

    If `mat` (R x D, R <= D) is well-conditioned (min_sv / max_sv > sv_rel_tol),
    returns `(U @ Vt, True)` which minimizes Frobenius distortion symmetrically
    across all rows (order-invariant across specialist blocks).
    If rank-deficient, returns `(mat, False)` so caller can fall back safely.
    """
    if mat.shape[0] == 0:
        return mat.copy(), True
    if mat.shape[0] > mat.shape[1]:
        return mat.copy(), False
    u, s, vt = np.linalg.svd(mat, full_matrices=False)
    if s.size == 0 or float(s[0]) <= 0.0:
        return mat.copy(), False
    if float(s[-1]) <= sv_rel_tol * float(s[0]):
        return mat.copy(), False
    return np.ascontiguousarray(u @ vt, dtype=np.float64), True


def _infer_paired_projection_family(tensor_name: str) -> str:
    """Group paired rectangular projections within a block so up/down share Q_mid."""
    lower = tensor_name.lower()
    if "shexp" in lower or "shared_expert" in lower:
        return "shexp"
    if any(k in lower for k in ("ffn_gate", "ffn_up", "ffn_down", "gate_proj", "up_proj", "down_proj")):
        return "ffn"
    if any(k in lower for k in ("ssm_", "in_proj", "out_proj")):
        return "ssm"
    if any(k in lower for k in ("attn_", "q_proj", "k_proj", "v_proj", "o_proj")):
        return "attn"
    return "other"


class NullSpaceWSPCompiler:
    """Closed-form orthogonal multi-specialist Weight Space Programming compiler."""

    def __init__(
        self,
        *,
        rank_per_specialist: int = 8,
        var_keep: float = 0.85,
        max_retention_rank: int = 128,
        sv_tol: float = 1e-9,
        max_leak_tol: float = 1e-5,
    ) -> None:
        if rank_per_specialist < 1:
            raise ValueError(f"rank_per_specialist must be >= 1, got {rank_per_specialist}")
        self.rank_per_specialist = int(rank_per_specialist)
        self.var_keep = float(var_keep)
        self.max_retention_rank = int(max_retention_rank)
        self.sv_tol = float(sv_tol)
        self.max_leak_tol = float(max_leak_tol)

    def compile(
        self,
        retention_source: Union[FrequentDirectionsNullSpace, np.ndarray],
        specialist_contrasts: Mapping[str, Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]],
        *,
        num_layers: int = 32,
        rank_per_specialist: Optional[int] = None,
        full_attn_stride: Optional[int] = 4,
        full_attn_boost: float = 1.15,
        orthogonalization: Literal["symmetric", "sequential"] = "symmetric",
    ) -> CompiledWSPBank:
        """Compile multiple specialists orthogonal to `U_ret` and each other.

        Args:
            orthogonalization:
                - `"symmetric"` (default, v0.6.1+): Lowdin / polar symmetric
                  orthogonalization inside `P_null = I - Q_ret Q_ret^T`. Every
                  specialist is treated order-invariantly, minimizing total
                  Frobenius distortion so earlier specialists never starve
                  later ones. Automatically falls back to sequential QR if
                  specialists are strictly rank-deficient / collinear.
                - `"sequential"`: Gram-Schmidt / QR sequential extraction in
                  dictionary order (v0.6.0 behavior).
        """
        if not specialist_contrasts:
            raise ValueError("specialist_contrasts must contain at least one specialist.")
        if orthogonalization not in ("symmetric", "sequential"):
            raise ValueError(
                f"Unsupported orthogonalization {orthogonalization!r}; expected 'symmetric' or 'sequential'."
            )

        u_ret, var_kept = compute_retention_basis(
            retention_source,
            var_keep=self.var_keep,
            max_k=self.max_retention_rank,
        )
        d_model = int(u_ret.shape[0])
        r_target = int(rank_per_specialist or self.rank_per_specialist)

        if u_ret.shape[1] > 0:
            q_ret, _ = np.linalg.qr(u_ret, mode="reduced")
        else:
            q_ret = np.zeros((d_model, 0), dtype=np.float64)

        specialists: Dict[str, SpecialistSubspace] = {}
        max_ret_leak = 0.0
        orth_used = orthogonalization

        # Attempt symmetric (Lowdin / polar) orthogonalization inside P_null
        used_symmetric = False
        if orthogonalization == "symmetric":
            raw_blocks: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, float]] = []
            total_req = 0
            remaining_null = max(0, d_model - q_ret.shape[1])

            for spec_name, raw_val in specialist_contrasts.items():
                diffs = _normalize_contrast_input(raw_val, d_model, spec_name)
                raw_norm = float(np.linalg.norm(diffs))
                d_orth = project_orthogonal(diffs, q_ret)
                orth_norm = float(np.linalg.norm(d_orth))
                orth_ratio = orth_norm / (raw_norm + 1e-12)

                if orth_norm <= self.sv_tol:
                    raw_blocks.append((
                        spec_name,
                        np.zeros((0, d_model), dtype=np.float64),
                        np.zeros((0,), dtype=np.float64),
                        np.zeros((0,), dtype=np.float64),
                        int(diffs.shape[0]),
                        0.0,
                    ))
                    continue

                _, sv, vt = np.linalg.svd(d_orth, full_matrices=False)
                valid = sv > max(self.sv_tol, self.sv_tol * float(sv[0]))
                sv_v = sv[valid]
                vt_v = vt[valid]
                r_s = min(r_target, int(vt_v.shape[0]))
                if r_s <= 0:
                    raw_blocks.append((
                        spec_name,
                        np.zeros((0, d_model), dtype=np.float64),
                        np.zeros((0,), dtype=np.float64),
                        np.zeros((0,), dtype=np.float64),
                        int(diffs.shape[0]),
                        float(orth_ratio),
                    ))
                    continue

                v_cand = project_orthogonal(vt_v[:r_s], q_ret)
                q_s, _ = np.linalg.qr(v_cand.T, mode="reduced")
                v_s = np.ascontiguousarray(q_s.T[:r_s], dtype=np.float64)
                sig_raw = np.ascontiguousarray(sv_v[:r_s], dtype=np.float64)
                sig_norm = np.ascontiguousarray(sig_raw / (float(sig_raw[0]) + 1e-12), dtype=np.float64)
                raw_blocks.append((spec_name, v_s, sig_norm, sig_raw, int(diffs.shape[0]), float(orth_ratio)))
                total_req += r_s

            non_empty = [b for b in raw_blocks if b[1].shape[0] > 0]
            if total_req == 0:
                used_symmetric = True
                for spec_name, v_s, sig_norm, sig_raw, n_pairs, orth_ratio in raw_blocks:
                    specialists[spec_name] = SpecialistSubspace(
                        name=spec_name,
                        basis=v_s,
                        normalized_sv=sig_norm,
                        raw_sv=sig_raw,
                        pair_count=n_pairs,
                        orth_energy_ratio=orth_ratio,
                        retention_leak=0.0,
                    )
            elif total_req <= remaining_null:
                stacked_v = np.vstack([b[1] for b in non_empty])
                # Two-pass null-space projection + symmetric polar orthogonalization
                polar_v, ok = _symmetric_polar_rows(stacked_v, sv_rel_tol=1e-7)
                if ok:
                    polar_v = project_orthogonal(polar_v, q_ret)
                    polar_v, ok2 = _symmetric_polar_rows(polar_v, sv_rel_tol=1e-7)
                if ok and ok2:
                    used_symmetric = True
                    cursor = 0
                    for spec_name, v_s, sig_norm, sig_raw, n_pairs, orth_ratio in raw_blocks:
                        r_s = v_s.shape[0]
                        if r_s == 0:
                            v_out = v_s
                            leak_s = 0.0
                        else:
                            v_out = np.ascontiguousarray(polar_v[cursor : cursor + r_s], dtype=np.float64)
                            cursor += r_s
                            leak_s = _compute_orth_leak(v_out, u_ret)
                            max_ret_leak = max(max_ret_leak, leak_s)
                        specialists[spec_name] = SpecialistSubspace(
                            name=spec_name,
                            basis=v_out,
                            normalized_sv=sig_norm,
                            raw_sv=sig_raw,
                            pair_count=n_pairs,
                            orth_energy_ratio=orth_ratio,
                            retention_leak=float(leak_s),
                        )

        if not used_symmetric:
            if orthogonalization == "symmetric":
                orth_used = "sequential_fallback"
            specialists = {}
            max_ret_leak = 0.0
            u_accum = q_ret.copy()

            for spec_name, raw_val in specialist_contrasts.items():
                diffs = _normalize_contrast_input(raw_val, d_model, spec_name)
                raw_norm = float(np.linalg.norm(diffs))
                d_orth = project_orthogonal(diffs, u_accum)
                orth_norm = float(np.linalg.norm(d_orth))
                orth_ratio = orth_norm / (raw_norm + 1e-12)

                if orth_norm <= self.sv_tol:
                    specialists[spec_name] = SpecialistSubspace(
                        name=spec_name,
                        basis=np.zeros((0, d_model), dtype=np.float64),
                        normalized_sv=np.zeros((0,), dtype=np.float64),
                        raw_sv=np.zeros((0,), dtype=np.float64),
                        pair_count=int(diffs.shape[0]),
                        orth_energy_ratio=0.0,
                        retention_leak=0.0,
                    )
                    continue

                _, sv, vt = np.linalg.svd(d_orth, full_matrices=False)
                valid = sv > max(self.sv_tol, self.sv_tol * float(sv[0]))
                sv_v = sv[valid]
                vt_v = vt[valid]

                remaining_dim = max(0, d_model - u_accum.shape[1])
                r_s = min(r_target, int(vt_v.shape[0]), remaining_dim)
                if r_s <= 0:
                    v_s = np.zeros((0, d_model), dtype=np.float64)
                    sig_norm = np.zeros((0,), dtype=np.float64)
                    sig_raw = np.zeros((0,), dtype=np.float64)
                    leak_s = 0.0
                else:
                    v_cand = project_orthogonal(vt_v[:r_s], u_accum)
                    q_s, _ = np.linalg.qr(v_cand.T, mode="reduced")
                    v_s = np.ascontiguousarray(q_s.T[:r_s], dtype=np.float64)
                    sig_raw = np.ascontiguousarray(sv_v[:r_s], dtype=np.float64)
                    sig_norm = np.ascontiguousarray(sig_raw / (float(sig_raw[0]) + 1e-12), dtype=np.float64)
                    leak_s = _compute_orth_leak(v_s, u_ret)
                    max_ret_leak = max(max_ret_leak, leak_s)

                    stacked = np.hstack([u_accum, v_s.T]) if u_accum.shape[1] > 0 else v_s.T
                    u_accum, _ = np.linalg.qr(stacked, mode="reduced")

                specialists[spec_name] = SpecialistSubspace(
                    name=spec_name,
                    basis=v_s,
                    normalized_sv=sig_norm,
                    raw_sv=sig_raw,
                    pair_count=int(diffs.shape[0]),
                    orth_energy_ratio=float(orth_ratio),
                    retention_leak=float(leak_s),
                )

        names = list(specialists.keys())
        cross_leak = 0.0
        for i in range(len(names)):
            vi = specialists[names[i]].basis
            if vi.shape[0] == 0:
                continue
            for j in range(i + 1, len(names)):
                vj = specialists[names[j]].basis
                if vj.shape[0] == 0:
                    continue
                cross_leak = max(cross_leak, _compute_orth_leak(vi, vj.T))

        if max_ret_leak > self.max_leak_tol:
            raise RuntimeError(
                f"WSP retention orthogonality violation: leak={max_ret_leak:.3e} > tol={self.max_leak_tol:.3e}"
            )
        if cross_leak > self.max_leak_tol:
            raise RuntimeError(
                f"WSP cross-specialist orthogonality violation: leak={cross_leak:.3e} > tol={self.max_leak_tol:.3e}"
            )

        mean_snr = float(np.mean([s.orth_energy_ratio for s in specialists.values()]))
        layer_weights = compute_cidx_layer_weights(
            num_layers=num_layers,
            contrast_snr=mean_snr,
            full_attn_stride=full_attn_stride,
            full_attn_boost=full_attn_boost,
        )

        return CompiledWSPBank(
            d_model=d_model,
            retention_basis=u_ret,
            retention_variance_kept=var_kept,
            specialists=specialists,
            cross_specialist_max_leak=float(cross_leak),
            max_retention_leak=float(max_ret_leak),
            layer_weights=layer_weights,
            metadata={
                "rank_per_specialist": r_target,
                "var_keep": self.var_keep,
                "full_attn_stride": full_attn_stride,
                "full_attn_boost": full_attn_boost,
                "orthogonalization": orth_used,
            },
        )

    def build_lora_state(
        self,
        bank: CompiledWSPBank,
        atlas: WSPCircuitAtlas,
        *,
        alpha_scale: float = 0.014,
        skill_weights: Optional[Mapping[str, float]] = None,
        key_format: Literal["gguf", "peft"] = "gguf",
        asymmetric_scale: float = 0.35,
        paired_intermediate: bool = True,
        seed: int = 20011,
        dtype: Literal["float32", "float16"] = "float32",
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Materialize LoRA `(A, B)` matrices for every safe trunk tensor in `atlas`.

        When `paired_intermediate=True` (default, v0.6.1+), paired rectangular
        projections in the same block and family (e.g., `ffn_up_shexp` [d, m]
        and `ffn_down_shexp` [m, d]) share a single deterministic orthonormal
        intermediate basis `Q_mid` of shape `(m, R)` instead of independent
        random bases, preserving coherent rank-R transmission `dW_down @ dW_up`.
        """
        if key_format not in ("gguf", "peft"):
            raise ValueError(f"Unsupported key_format {key_format!r}; expected 'gguf' or 'peft'.")

        v_active, mag_active, sign_active = bank.compose(skill_weights)
        r_total, d_model = v_active.shape
        if atlas.d_model != d_model:
            raise ValueError(f"Atlas d_model ({atlas.d_model}) != WSP bank d_model ({d_model})")

        sqrt_mag = np.sqrt(np.maximum(mag_active, 0.0))
        np_dtype = np.float16 if dtype == "float16" else np.float32

        if len(bank.layer_weights) == atlas.num_layers:
            layer_w = bank.layer_weights
        else:
            layer_w = compute_cidx_layer_weights(atlas.num_layers, bank.mean_orth_energy_ratio)

        lora_state: Dict[str, np.ndarray] = {}
        targeted = 0
        skipped: List[str] = []
        q_mid_cache: Dict[Tuple[int, str, int], np.ndarray] = {}

        def _get_intermediate_basis(l_idx: int, fam: str, mid_dim: int, idx_salt: int) -> np.ndarray:
            if paired_intermediate:
                ckey = (l_idx, fam, mid_dim)
                if ckey not in q_mid_cache:
                    fam_hash = sum((i + 1) * ord(ch) for i, ch in enumerate(fam))
                    prng = np.random.default_rng(int(seed) + l_idx * 1009 + fam_hash * 37 + mid_dim)
                    q_m, _ = np.linalg.qr(prng.standard_normal((mid_dim, r_total)), mode="reduced")
                    q_mid_cache[ckey] = np.ascontiguousarray(q_m, dtype=np.float64)
                return q_mid_cache[ckey]
            prng = np.random.default_rng(int(seed) + l_idx * 101 + idx_salt)
            q_m, _ = np.linalg.qr(prng.standard_normal((mid_dim, r_total)), mode="reduced")
            return np.ascontiguousarray(q_m, dtype=np.float64)

        for tensor in atlas.trunk_tensors:
            if not is_safe_trunk_tensor(tensor.name, [tensor.in_dim, tensor.out_dim], atlas.num_layers):
                skipped.append(tensor.name)
                continue
            in_d, out_d = tensor.in_dim, tensor.out_dim
            if in_d != d_model and out_d != d_model:
                skipped.append(tensor.name)
                continue

            lw = float(layer_w[tensor.layer_idx])
            fam = _infer_paired_projection_family(tensor.name)

            if in_d == d_model and out_d == d_model:
                a_mat = v_active * sqrt_mag[:, None]
                b_mat = v_active.T * (sign_active * float(alpha_scale) * lw * sqrt_mag)[None, :]
            elif in_d == d_model:
                a_mat = v_active * sqrt_mag[:, None]
                q_out = _get_intermediate_basis(tensor.layer_idx, fam, out_d, targeted)
                b_mat = q_out * (sign_active * float(alpha_scale) * lw * float(asymmetric_scale) * sqrt_mag)[None, :]
            else:
                q_in = _get_intermediate_basis(tensor.layer_idx, fam, in_d, targeted)
                a_mat = q_in.T * (float(asymmetric_scale) * sqrt_mag)[:, None]
                b_mat = v_active.T * (sign_active * float(alpha_scale) * lw * sqrt_mag)[None, :]

            if key_format == "gguf":
                key_a = f"{tensor.name}.lora_a"
                key_b = f"{tensor.name}.lora_b"
            else:
                key_a, key_b = _gguf_tensor_to_peft_keys(tensor.name)

            lora_state[key_a] = np.ascontiguousarray(a_mat, dtype=np_dtype)
            lora_state[key_b] = np.ascontiguousarray(b_mat, dtype=np_dtype)
            targeted += 1

        meta = {
            "total_rank": int(r_total),
            "alpha_scale": float(alpha_scale),
            "targeted_trunk_tensors": targeted,
            "skipped_tensors": skipped,
            "retention_leak": float(_compute_orth_leak(v_active, bank.retention_basis)),
            "cross_specialist_max_leak": float(bank.cross_specialist_max_leak),
            "skill_weights": dict(skill_weights) if skill_weights is not None else {k: 1.0 for k in bank.specialists},
            "key_format": key_format,
            "paired_intermediate": bool(paired_intermediate),
        }
        return lora_state, meta

    def export_gguf(
        self,
        bank: CompiledWSPBank,
        atlas: WSPCircuitAtlas,
        output_path: str | Path,
        *,
        architecture: str = "qwen2",
        alpha_scale: float = 0.014,
        skill_weights: Optional[Mapping[str, float]] = None,
        dtype: Literal["f16", "f32"] = "f16",
        asymmetric_scale: float = 0.35,
        paired_intermediate: bool = True,
        seed: int = 20011,
        ollama_base: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compile and atomically export a GGUF v3 LoRA adapter + optional Ollama Modelfile."""
        lora_state, build_meta = self.build_lora_state(
            bank,
            atlas,
            alpha_scale=alpha_scale,
            skill_weights=skill_weights,
            key_format="gguf",
            asymmetric_scale=asymmetric_scale,
            paired_intermediate=paired_intermediate,
            seed=seed,
            dtype="float32",
        )
        r_total = int(build_meta["total_rank"])
        extra_meta = {
            "ns_rsi.wsp.enabled": "true",
            "ns_rsi.wsp.alpha_scale": float(alpha_scale),
            "ns_rsi.wsp.retention_leak": float(build_meta["retention_leak"]),
            "ns_rsi.wsp.cross_specialist_leak": float(build_meta["cross_specialist_max_leak"]),
            "ns_rsi.wsp.specialists": ",".join(
                f"{k}:{v:+.3f}" for k, v in build_meta["skill_weights"].items()
            ),
        }
        export_info = export_lora_to_gguf(
            lora_state,
            output_path,
            architecture=architecture,
            lora_alpha=float(r_total),
            dtype=dtype,
            generation=0,
            score=float(bank.mean_orth_energy_ratio),
            extra_metadata=extra_meta,
        )
        if ollama_base:
            mf_path = Path(output_path).with_name("Modelfile")
            write_ollama_modelfile(output_path, mf_path, base_model=ollama_base)
            export_info["modelfile_path"] = str(mf_path)
        export_info.update(build_meta)
        return export_info


def _gguf_tensor_to_peft_keys(gguf_tensor_name: str) -> Tuple[str, str]:
    m = _BLK_RE.search(gguf_tensor_name)
    if not m:
        clean = gguf_tensor_name.replace(".weight", "")
        return f"{clean}.lora_A.weight", f"{clean}.lora_B.weight"
    l_idx = m.group(1)
    rest = gguf_tensor_name.split(f"blk.{l_idx}.", 1)[1].replace(".weight", "")
    peft_proj = _GGUF_TO_PEFT_PROJ.get(rest, rest)
    return (
        f"model.layers.{l_idx}.{peft_proj}.lora_A.weight",
        f"model.layers.{l_idx}.{peft_proj}.lora_B.weight",
    )


def fold_wsp_into_fd_nullspace(
    fd_nullspace: FrequentDirectionsNullSpace,
    bank: CompiledWSPBank,
    *,
    skill_weights: Optional[Mapping[str, float]] = None,
    generation: int = 0,
    label: str = "wsp_compiled_skills",
    weight: float = 0.5,
    match_sketch_scale: bool = True,
) -> FoldRecord:
    """Fold compiled WSP skill basis into `FrequentDirectionsNullSpace`.

    When `match_sketch_scale=True`, scales the unit-norm WSP rows to match the
    existing FD sketch's Frobenius energy so unnormalized retention sketches do
    not drown out the folded WSP subspace during Frequent-Directions shrinkage.
    """
    v_active, mag_active, _ = bank.compose(skill_weights)
    weighted_rows = v_active * np.sqrt(np.maximum(mag_active, 1e-12))[:, None]
    if match_sketch_scale and fd_nullspace.is_fitted:
        sketch_frob = float(np.linalg.norm(fd_nullspace.sketch, ord="fro"))
        row_frob = float(np.linalg.norm(weighted_rows, ord="fro"))
        if sketch_frob > 0.0 and row_frob > 0.0:
            weighted_rows = weighted_rows * (sketch_frob / row_frob)
        return fd_nullspace.fold_activations(
            weighted_rows,
            generation=generation,
            label=label,
            weight=weight,
            normalize_frobenius=False,
        )
    return fd_nullspace.fold_activations(
        weighted_rows,
        generation=generation,
        label=label,
        weight=weight,
        normalize_frobenius=True,
    )


def warm_start_peft_lora(
    model: Any,
    bank: CompiledWSPBank,
    *,
    alpha_scale: float = 0.014,
    skill_weights: Optional[Mapping[str, float]] = None,
    num_layers: Optional[int] = None,
    asymmetric_scale: float = 0.35,
    seed: int = 20011,
) -> Dict[str, Any]:
    """Inject WSP Generation-0.5 weights directly into a PyTorch model's LoRA modules."""
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for warm_start_peft_lora().")

    v_active, mag_active, sign_active = bank.compose(skill_weights)
    r_wsp, d_model = v_active.shape
    sqrt_mag = np.sqrt(np.maximum(mag_active, 0.0))

    max_layers = int(num_layers) if num_layers is not None else len(bank.layer_weights)
    layer_w = (
        bank.layer_weights
        if len(bank.layer_weights) == max_layers
        else compute_cidx_layer_weights(max_layers, bank.mean_orth_energy_ratio)
    )

    updated_modules: List[str] = []
    skipped_modules: List[str] = []

    def _extract_param(obj: Any) -> Optional[Any]:
        if isinstance(obj, torch.nn.Parameter):
            return obj
        if hasattr(obj, "weight") and isinstance(obj.weight, torch.Tensor):
            return obj.weight
        if isinstance(obj, torch.nn.ModuleDict):
            for key in ("default", "live"):
                if key in obj and hasattr(obj[key], "weight"):
                    return obj[key].weight
            for child in obj.values():
                if hasattr(child, "weight"):
                    return child.weight
        return None

    with torch.no_grad():
        for mod_name, mod in model.named_modules():
            if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
                continue
            low = mod_name.lower()
            if any(bad in low for bad in _FORBIDDEN_SUBSTRINGS):
                skipped_modules.append(mod_name)
                continue
            m_l = _PEFT_LAYER_RE.search(mod_name)
            l_idx = int(m_l.group(1)) if m_l else 0
            if m_l and l_idx >= max_layers:
                skipped_modules.append(mod_name)
                continue

            pa = _extract_param(mod.lora_A)
            pb = _extract_param(mod.lora_B)
            if pa is None or pb is None or pa.ndim != 2 or pb.ndim != 2:
                skipped_modules.append(mod_name)
                continue

            r_mod, in_d = int(pa.shape[0]), int(pa.shape[1])
            out_d, r_mod_b = int(pb.shape[0]), int(pb.shape[1])
            if r_mod != r_mod_b or (in_d != d_model and out_d != d_model):
                skipped_modules.append(mod_name)
                continue

            r_use = min(r_mod, r_wsp)
            v_use = v_active[:r_use]
            sm_use = sqrt_mag[:r_use]
            sg_use = sign_active[:r_use]
            lw = float(layer_w[min(l_idx, len(layer_w) - 1)])

            a_full = np.zeros((r_mod, in_d), dtype=np.float64)
            b_full = np.zeros((out_d, r_mod), dtype=np.float64)
            rng = np.random.default_rng(int(seed) + l_idx * 101 + len(updated_modules))

            if in_d == d_model and out_d == d_model:
                a_full[:r_use, :] = v_use * sm_use[:, None]
                b_full[:, :r_use] = v_use.T * (sg_use * float(alpha_scale) * lw * sm_use)[None, :]
            elif in_d == d_model:
                a_full[:r_use, :] = v_use * sm_use[:, None]
                q_out, _ = np.linalg.qr(rng.standard_normal((out_d, r_use)), mode="reduced")
                b_full[:, :r_use] = q_out * (sg_use * float(alpha_scale) * lw * float(asymmetric_scale) * sm_use)[None, :]
            else:
                q_in, _ = np.linalg.qr(rng.standard_normal((in_d, r_use)), mode="reduced")
                a_full[:r_use, :] = q_in.T * (float(asymmetric_scale) * sm_use)[:, None]
                b_full[:, :r_use] = v_use.T * (sg_use * float(alpha_scale) * lw * sm_use)[None, :]

            pa.copy_(torch.from_numpy(a_full).to(device=pa.device, dtype=pa.dtype))
            pb.copy_(torch.from_numpy(b_full).to(device=pb.device, dtype=pb.dtype))
            updated_modules.append(mod_name)

    return {
        "updated_modules": len(updated_modules),
        "skipped_modules": len(skipped_modules),
        "module_names": updated_modules,
        "retention_leak": float(_compute_orth_leak(v_active, bank.retention_basis)),
        "alpha_scale": float(alpha_scale),
    }


def project_lora_weights_to_nullspace(
    target: Union[Any, Dict[str, np.ndarray]],
    retention_source: Union[FrequentDirectionsNullSpace, CompiledWSPBank, np.ndarray],
    *,
    var_keep: float = 0.85,
    max_k: int = 128,
) -> Dict[str, Any]:
    """Post-AdamW null-space projection for trained LoRA adapters.

    Adaptive optimizers (AdamW / paged_adamw_8bit) accumulate momentum and
    weight-decay updates that slowly drift LoRA weights out of the retention
    null space even when per-step gradients are projected. Calling this after
    training (or between epochs) projects every residual-dimension LoRA tensor
    (`lora_A` with shape `[r, d_model]` or `lora_B` with shape `[d_model, r]`)
    cleanly back onto `P_null = I - Q_ret Q_ret^T` in-place.

    Supports both PyTorch PEFT models (`named_parameters()`) and NumPy/Torch
    state dicts.
    """
    if isinstance(retention_source, CompiledWSPBank):
        u_ret = retention_source.retention_basis
    else:
        u_ret, _ = compute_retention_basis(retention_source, var_keep=var_keep, max_k=max_k)

    d_model = int(u_ret.shape[0])
    if u_ret.shape[1] > 0:
        q_ret, _ = np.linalg.qr(u_ret.astype(np.float64), mode="reduced")
    else:
        q_ret = np.zeros((d_model, 0), dtype=np.float64)

    projected = 0
    max_before = 0.0
    max_after = 0.0

    def _leak_rows(mat_2d: np.ndarray) -> float:
        if q_ret.shape[1] == 0:
            return 0.0
        denom = float(np.linalg.norm(mat_2d))
        if denom <= 1e-12:
            return 0.0
        return float(np.linalg.norm(mat_2d @ q_ret) / denom)

    if isinstance(target, Mapping):
        for name, arr in list(target.items()):
            lname = name.lower()
            if "lora_a" not in lname and "lora_b" not in lname:
                continue
            is_torch = hasattr(arr, "detach") and hasattr(arr, "cpu")
            np_arr = arr.detach().cpu().to(dtype=arr.dtype).numpy() if is_torch else np.asarray(arr)
            if np_arr.ndim != 2:
                continue
            orig_dtype = np_arr.dtype
            w64 = np_arr.astype(np.float64)
            changed = False
            if ("lora_a" in lname) and w64.shape[1] == d_model:
                max_before = max(max_before, _leak_rows(w64))
                w64 = w64 - (w64 @ q_ret) @ q_ret.T if q_ret.shape[1] > 0 else w64
                max_after = max(max_after, _leak_rows(w64))
                changed = True
            elif ("lora_b" in lname) and w64.shape[0] == d_model:
                max_before = max(max_before, _leak_rows(w64.T))
                w64 = w64 - q_ret @ (q_ret.T @ w64) if q_ret.shape[1] > 0 else w64
                max_after = max(max_after, _leak_rows(w64.T))
                changed = True
            if changed:
                if is_torch:
                    import torch
                    with torch.no_grad():
                        arr.copy_(torch.from_numpy(w64).to(device=arr.device, dtype=arr.dtype))
                else:
                    target[name] = np.ascontiguousarray(w64, dtype=orig_dtype)
                projected += 1
    elif hasattr(target, "named_parameters"):
        import torch
        q_cache: Dict[Tuple[str, Any], Any] = {}
        with torch.no_grad():
            for name, param in target.named_parameters():
                lname = name.lower()
                if ("lora_a" not in lname and "lora_b" not in lname) or param.ndim != 2:
                    continue
                if param.device.type == "meta":
                    continue
                k = (str(param.device), param.dtype)
                if k not in q_cache:
                    q_cache[k] = torch.from_numpy(q_ret).to(device=param.device, dtype=torch.float64)
                qt = q_cache[k]
                w64 = param.data.to(dtype=torch.float64)
                changed = False
                if ("lora_a" in lname) and w64.shape[1] == d_model:
                    denom = float(torch.linalg.norm(w64).item())
                    if denom > 1e-12 and qt.shape[1] > 0:
                        max_before = max(max_before, float(torch.linalg.norm(w64 @ qt).item()) / denom)
                        w64 = w64 - (w64 @ qt) @ qt.T
                        max_after = max(max_after, float(torch.linalg.norm(w64 @ qt).item()) / (float(torch.linalg.norm(w64).item()) + 1e-12))
                    changed = True
                elif ("lora_b" in lname) and w64.shape[0] == d_model:
                    denom = float(torch.linalg.norm(w64).item())
                    if denom > 1e-12 and qt.shape[1] > 0:
                        max_before = max(max_before, float(torch.linalg.norm(qt.T @ w64).item()) / denom)
                        w64 = w64 - qt @ (qt.T @ w64)
                        max_after = max(max_after, float(torch.linalg.norm(qt.T @ w64).item()) / (float(torch.linalg.norm(w64).item()) + 1e-12))
                    changed = True
                if changed:
                    param.data.copy_(w64.to(dtype=param.dtype))
                    projected += 1
    else:
        raise TypeError("target must be a dict/Mapping of LoRA tensors or a PyTorch module with named_parameters().")

    return {
        "projected_tensors": projected,
        "max_leak_before": float(max_before),
        "max_leak_after": float(max_after),
        "retention_rank": int(q_ret.shape[1]),
    }


@dataclass(frozen=True)
class AlphaSweepCandidate:
    """Evaluation record for one `alpha_scale` candidate in a WSP tournament."""

    alpha: float
    skill_score: float
    retention_score: float
    retention_leak: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AlphaTournamentResult:
    """Promotion decision from a retention-gated WSP multi-alpha tournament."""

    promoted: bool
    best_alpha: float
    best_skill_score: float
    base_skill_score: float
    skill_delta: float
    retention_drift: float
    reason: str
    candidates: List[AlphaSweepCandidate]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "promoted": self.promoted,
            "best_alpha": self.best_alpha,
            "best_skill_score": self.best_skill_score,
            "base_skill_score": self.base_skill_score,
            "skill_delta": round(self.skill_delta, 6),
            "retention_drift": round(self.retention_drift, 6),
            "reason": self.reason,
            "candidates": [c.to_dict() for c in self.candidates],
        }


def select_best_alpha(
    candidates: Sequence[AlphaSweepCandidate],
    *,
    base_skill_score: float,
    base_retention_score: float,
    max_retention_drop: float = 0.01,
    max_retention_leak: float = 1e-4,
    min_skill_gain: float = 0.005,
) -> AlphaTournamentResult:
    """Select the highest-scoring WSP `alpha_scale` that passes retention & leak gates."""
    cand_list = list(candidates)
    if not cand_list:
        return AlphaTournamentResult(
            promoted=False,
            best_alpha=0.0,
            best_skill_score=float(base_skill_score),
            base_skill_score=float(base_skill_score),
            skill_delta=0.0,
            retention_drift=0.0,
            reason="no_candidates",
            candidates=[],
        )

    eligible: List[AlphaSweepCandidate] = []
    for c in cand_list:
        ret_drop = float(base_retention_score) - float(c.retention_score)
        if ret_drop <= float(max_retention_drop) + 1e-12 and float(c.retention_leak) <= float(max_retention_leak):
            eligible.append(c)

    if not eligible:
        return AlphaTournamentResult(
            promoted=False,
            best_alpha=0.0,
            best_skill_score=float(base_skill_score),
            base_skill_score=float(base_skill_score),
            skill_delta=0.0,
            retention_drift=0.0,
            reason="all_candidates_violated_retention_or_leak_gate",
            candidates=cand_list,
        )

    best = max(eligible, key=lambda c: (c.skill_score, c.retention_score, -abs(c.alpha)))
    delta = float(best.skill_score) - float(base_skill_score)
    drift = float(best.retention_score) - float(base_retention_score)
    promoted = delta >= float(min_skill_gain) - 1e-12
    reason = "promoted" if promoted else f"skill_gain_below_threshold ({delta:+.4f} < {min_skill_gain:.4f})"

    return AlphaTournamentResult(
        promoted=promoted,
        best_alpha=float(best.alpha) if promoted else 0.0,
        best_skill_score=float(best.skill_score) if promoted else float(base_skill_score),
        base_skill_score=float(base_skill_score),
        skill_delta=delta if promoted else 0.0,
        retention_drift=drift if promoted else 0.0,
        reason=reason,
        candidates=cand_list,
    )


def _parse_skill_weights(spec: Optional[str]) -> Optional[Dict[str, float]]:
    if not spec:
        return None
    out: Dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid --weights entry {item!r}; expected name=float")
        k, v = item.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint (`ns-rsi-wsp`) for Weight Space Programming compilation & GGUF export."""
    parser = argparse.ArgumentParser(
        prog="ns-rsi-wsp",
        description="NS-RSI v0.6.0 Null-Space Weight Space Programming (WSP) Compiler & GGUF Exporter.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run a zero-GPU 4-specialist WSP compile + algebra + GGUF export demo.")
    p_demo.add_argument("--out", type=str, default="./ns_rsi_wsp_demo.gguf")
    p_demo.add_argument("--d-model", type=int, default=64)
    p_demo.add_argument("--layers", type=int, default=4)
    p_demo.add_argument("--rank", type=int, default=4)
    p_demo.add_argument("--arch", type=str, default="qwen2")
    p_demo.add_argument("--save-basis", type=str, default=None)

    p_comp = sub.add_parser("compile", help="Compile real anchor & specialist embeddings into an orthogonal WSP GGUF LoRA.")
    p_comp.add_argument("--anchors", type=str, required=True)
    p_comp.add_argument("--skills", type=str, required=True)
    p_comp.add_argument("--out", type=str, required=True)
    p_comp.add_argument("--atlas", type=str, default=None)
    p_comp.add_argument("--layers", type=int, default=32)
    p_comp.add_argument("--rank", type=int, default=8)
    p_comp.add_argument("--alpha-scale", type=float, default=0.014)
    p_comp.add_argument("--weights", type=str, default=None)
    p_comp.add_argument("--arch", type=str, default="qwen2")
    p_comp.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    p_comp.add_argument("--ollama-base", type=str, default=None)
    p_comp.add_argument("--save-basis", type=str, default=None)

    args = parser.parse_args(argv)

    if args.command == "demo":
        rng = np.random.default_rng(42)
        d = int(args.d_model)
        anchors = rng.standard_normal((48, d))
        skills = {
            "reasoning": rng.standard_normal((24, d)),
            "coding": rng.standard_normal((24, d)),
            "anti_sycophancy": rng.standard_normal((24, d)),
            "calibration": rng.standard_normal((24, d)),
        }
        compiler = NullSpaceWSPCompiler(rank_per_specialist=int(args.rank), max_retention_rank=max(8, d // 4))
        bank = compiler.compile(anchors, skills, num_layers=int(args.layers))
        atlas = WSPCircuitAtlas.default_transformer_atlas(int(args.layers), d, ffn_dim=d * 2)
        algebra = {"reasoning": 1.0, "coding": 0.8, "anti_sycophancy": 1.0, "calibration": 0.6}
        info = compiler.export_gguf(bank, atlas, args.out, architecture=args.arch, skill_weights=algebra)
        parsed = inspect_gguf_file(args.out)
        if args.save_basis:
            bank.save_anchor_basis(args.save_basis)
        print(
            f"[ns-rsi-wsp] Demo compiled 4 orthogonal specialists (rank={info['total_rank']}, "
            f"ret_leak={info['retention_leak']:.2e}, cross_leak={info['cross_specialist_max_leak']:.2e}) -> "
            f"{info['output_path']} ({parsed['tensor_count']} GGUF tensors, valid={parsed['valid']})"
        )
        return 0

    if args.command == "compile":
        anchors = np.load(args.anchors)
        with np.load(args.skills) as z:
            skills = {k: z[k] for k in z.files}
        if args.atlas:
            atlas = WSPCircuitAtlas.from_dict(json.loads(Path(args.atlas).read_text(encoding="utf-8")), d_model=anchors.shape[1])
            n_layers = atlas.num_layers
        else:
            n_layers = int(args.layers)
            atlas = WSPCircuitAtlas.default_transformer_atlas(n_layers, int(anchors.shape[1]))

        compiler = NullSpaceWSPCompiler(rank_per_specialist=int(args.rank))
        bank = compiler.compile(anchors, skills, num_layers=n_layers)
        weights = _parse_skill_weights(args.weights)
        info = compiler.export_gguf(
            bank,
            atlas,
            args.out,
            architecture=args.arch,
            alpha_scale=float(args.alpha_scale),
            skill_weights=weights,
            dtype=args.dtype,
            ollama_base=args.ollama_base,
        )
        if args.save_basis:
            bank.save_anchor_basis(args.save_basis)
        print(
            f"[ns-rsi-wsp] Compiled {len(bank.specialists)} specialists (rank={info['total_rank']}, "
            f"ret_leak={info['retention_leak']:.2e}, cross_leak={info['cross_specialist_max_leak']:.2e}) -> "
            f"{info['output_path']} ({info['tensor_count']} tensors, {info['size_bytes']/1024:.1f} KB)"
        )
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
