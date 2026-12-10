"""Online Frequent-Directions Activation Null-Space Projector for NS-RSI v2.

Maintains a bounded-memory Frequent-Directions covariance sketch S of shape
(2*k, d) per target layer with the deterministic spectral error guarantee
(Ghashami, Liberty, Phillips, Woodruff 2016):

    0 <= X^T X - S^T S <= (||X - X_k||_F^2 / k) * I

Supports incremental multi-generation subspace folding (`fold_activations`),
allowing Generation 0 general retention anchors (MMLU / ARC-C) and every
accepted Generation t verified skill activations to be folded into the same
bounded sketch so Generation t+1 cannot overwrite Generation t.

Supports both NumPy (CPU, float32/float64) and PyTorch (CPU/GPU, including
fp16/bf16 frozen base weights paired with fp32 LoRA adapters).

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from collections.abc import Mapping
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch  # type: ignore

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False

ArrayLike = Union[np.ndarray, Any]


def _is_torch_tensor(x: Any) -> bool:
    return _HAS_TORCH and isinstance(x, torch.Tensor)


def _to_numpy_rows(x: ArrayLike, columns_are_samples: bool = False) -> np.ndarray:
    """Convert 1D/2D array or tensor to contiguous float64 (n_samples, dim)."""
    if _is_torch_tensor(x):
        arr = x.detach().to(device="cpu", dtype=torch.float64).numpy()
    else:
        arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D activations, got shape {arr.shape}")
    if columns_are_samples:
        arr = arr.T
    return np.ascontiguousarray(arr, dtype=np.float64)


@dataclass
class FoldRecord:
    """Audit record for one generation folded into a Frequent-Directions sketch."""

    generation: int
    label: str
    n_samples: int
    weight: float
    active_rank: int
    cumulative_delta_bound: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FrequentDirectionsNullSpace:
    """Online Frequent-Directions activation null-space projector.

    Maintains a sketch matrix ``S`` of shape ``(2 * rank, dim)`` in float32 or
    float64. When new activation rows ``X`` of shape ``(n, dim)`` arrive via
    ``fold_activations(X)``, block Frequent-Directions updates ``S`` such that:

        ||X_all^T X_all - S^T S||_2 <= cumulative_delta_bound
                                    <= ||X_all - X_k||_F^2 / (k + 1)
                                    <= ||X_all - X_k||_F^2 / k

    where ``k = self.sketch_rank`` and ``X_k`` is the best rank-``k``
    approximation of the stacked activations ``X_all``.

    The orthonormal basis ``Q`` of shape ``(dim, r)`` spans the active row
    space of ``S``, yielding the null-space projector ``P_null = I - Q Q^T``.
    """

    def __init__(
        self,
        sketch_rank: int,
        dim: Optional[int] = None,
        dtype: Literal["float64", "float32"] = "float64",
        energy_threshold: float = 1.0,
        sv_tol: float = 1e-12,
        max_projector_rank: Optional[int] = None,
        max_subspace_ratio: float = 1.0,
        ridge_ratio: float = 0.0,
    ) -> None:
        if sketch_rank < 1:
            raise ValueError(f"sketch_rank must be >= 1, got {sketch_rank}")
        if dtype not in ("float64", "float32"):
            raise ValueError(f"dtype must be 'float64' or 'float32', got {dtype!r}")
        if not (0.0 < energy_threshold <= 1.0):
            raise ValueError("energy_threshold must be in (0.0, 1.0].")

        self.sketch_rank = int(sketch_rank)
        self.sketch_rows = 2 * self.sketch_rank
        self.dtype_name = dtype
        self.np_dtype = np.float64 if dtype == "float64" else np.float32
        self.energy_threshold = float(energy_threshold)
        if not (0.0 < max_subspace_ratio <= 1.0):
            raise ValueError(f"max_subspace_ratio must be in (0, 1], got {max_subspace_ratio}")
        self.sv_tol = float(sv_tol)
        self.max_projector_rank = max_projector_rank
        if ridge_ratio < 0.0:
            raise ValueError(f"ridge_ratio must be >= 0, got {ridge_ratio}")
        self.max_subspace_ratio = float(max_subspace_ratio)
        self.ridge_ratio = float(ridge_ratio)

        self._dim: Optional[int] = int(dim) if dim is not None else None
        self._sketch: Optional[np.ndarray] = (
            np.zeros((self.sketch_rows, self._dim), dtype=self.np_dtype)
            if self._dim is not None
            else None
        )
        self._filled_rows: int = 0
        self._cumulative_delta: float = 0.0
        self._total_samples: int = 0
        self._basis_cache: Optional[np.ndarray] = None
        self._singular_values_cache: Optional[np.ndarray] = None
        self._torch_basis_cache: Dict[Any, Any] = {}
        self.fold_history: List[FoldRecord] = []

    @property
    def dim(self) -> int:
        if self._dim is None:
            raise RuntimeError("FrequentDirectionsNullSpace has not seen any activations yet.")
        return self._dim

    @property
    def is_fitted(self) -> bool:
        return self._sketch is not None and self._total_samples > 0

    @property
    def sketch(self) -> np.ndarray:
        """Return the current (2*k, d) Frequent-Directions sketch matrix S."""
        if self._sketch is None:
            raise RuntimeError("Sketch not initialized; call fold_activations() first.")
        return self._sketch

    @property
    def cumulative_delta_bound(self) -> float:
        """Exact deterministic upper bound sum(delta_t) on ||X^T X - S^T S||_2."""
        return float(self._cumulative_delta)

    @property
    def rank(self) -> int:
        """Current orthonormal projector basis rank."""
        if not self.is_fitted:
            return 0
        return int(self.basis.shape[1])

    @property
    def basis(self) -> np.ndarray:
        """Orthonormal basis Q of shape (dim, rank) in float64."""
        if self._sketch is None:
            raise RuntimeError("Sketch not initialized; call fold_activations() first.")
        if self._basis_cache is None:
            self._recompute_basis()
        assert self._basis_cache is not None
        return self._basis_cache

    @property
    def singular_values(self) -> np.ndarray:
        if self._sketch is None:
            raise RuntimeError("Sketch not initialized; call fold_activations() first.")
        if self._singular_values_cache is None:
            self._recompute_basis()
        assert self._singular_values_cache is not None
        return self._singular_values_cache

    def _invalidate_caches(self) -> None:
        self._basis_cache = None
        self._singular_values_cache = None
        self._torch_basis_cache.clear()

    def _init_sketch(self, dim: int) -> None:
        if self._dim is None:
            self._dim = dim
            self._sketch = np.zeros((self.sketch_rows, dim), dtype=self.np_dtype)
        elif self._dim != dim:
            raise ValueError(f"Activation dim mismatch: expected {self._dim}, got {dim}")

    def _compress_block(self, stacked: np.ndarray) -> None:
        """Apply exact Frequent-Directions shrinkage to stacked rows -> (2*k, d)."""
        # Run SVD in float64 for numerical stability regardless of storage dtype.
        _, sigma, vt = np.linalg.svd(stacked.astype(np.float64, copy=False), full_matrices=False)
        ell = self.sketch_rows
        if sigma.size > ell:
            delta = float(sigma[ell] ** 2)
            self._cumulative_delta += delta
            top_sq = np.maximum(sigma[:ell] ** 2 - delta, 0.0)
            top_s = np.sqrt(top_sq)
            new_s = top_s[:, None] * vt[:ell, :]
            self._filled_rows = int(np.sum(top_s > 0.0))
        else:
            n_keep = sigma.size
            new_s = np.zeros((ell, self.dim), dtype=np.float64)
            if n_keep > 0:
                new_s[:n_keep, :] = sigma[:, None] * vt
            self._filled_rows = int(np.sum(sigma > 0.0))

        self._sketch = np.ascontiguousarray(new_s.astype(self.np_dtype, copy=False))

    def fold_activations(
        self,
        activations: ArrayLike,
        *,
        generation: int = 0,
        label: str = "",
        weight: float = 1.0,
        sample_weights: Optional[ArrayLike] = None,
        columns_are_samples: bool = False,
        normalize_frobenius: bool = False,
    ) -> FoldRecord:
        """Incrementally fold a generation's activations into the FD sketch.

        Args:
            activations: 2D array/tensor of shape ``(n_samples, dim)`` (or
                ``(dim, n_samples)`` when ``columns_are_samples=True``).
            generation: Generation index (0 for general retention, >=1 for skill).
            label: Human-readable tag (e.g., ``"gen0_mmlu_arc"``, ``"gen1_skill"``).
            weight: Non-negative scalar covariance weight for this generation.
            sample_weights: Optional per-sample non-negative covariance weights.
            columns_are_samples: Orientation flag matching ``NullSpaceProjector``.

        Returns:
            ``FoldRecord`` documenting the fold and updated spectral bound.
        """
        if weight < 0.0:
            raise ValueError(f"weight must be non-negative, got {weight}")

        mat = _to_numpy_rows(activations, columns_are_samples=columns_are_samples)
        n_samples, dim = mat.shape
        self._init_sketch(dim)
        assert self._sketch is not None

        if n_samples == 0 or weight == 0.0:
            rec = FoldRecord(
                generation=generation,
                label=label or f"gen{generation}",
                n_samples=0,
                weight=float(weight),
                active_rank=self.rank,
                cumulative_delta_bound=self._cumulative_delta,
            )
            self.fold_history.append(rec)
            return rec

        if sample_weights is not None:
            w = np.asarray(
                sample_weights.detach().cpu().numpy()
                if _is_torch_tensor(sample_weights)
                else sample_weights,
                dtype=np.float64,
            ).reshape(-1)
            if w.shape[0] != n_samples:
                raise ValueError(
                    f"sample_weights length ({w.shape[0]}) != n_samples ({n_samples})"
                )
            if np.any(w < 0.0):
                raise ValueError("sample_weights must be non-negative.")
            mat = mat * np.sqrt(w)[:, None]

        if normalize_frobenius:
            frob = float(np.linalg.norm(mat, ord="fro"))
            if frob > 0.0:
                mat = mat / frob
        if weight != 1.0:
            mat = mat * np.sqrt(float(weight))

        # Stream in blocks of size sketch_rank so peak SVD rows <= 3 * k.
        block_size = max(self.sketch_rank, 1)
        idx = 0
        while idx < n_samples:
            chunk = mat[idx : idx + block_size]
            idx += chunk.shape[0]
            if self._filled_rows + chunk.shape[0] <= self.sketch_rows:
                end = self._filled_rows + chunk.shape[0]
                self._sketch[self._filled_rows : end, :] = chunk.astype(
                    self.np_dtype, copy=False
                )
                self._filled_rows = end
            else:
                active = self._sketch[: self._filled_rows, :].astype(np.float64, copy=False)
                stacked = np.vstack([active, chunk])
                self._compress_block(stacked)

        self._total_samples += n_samples
        self._invalidate_caches()
        rec = FoldRecord(
            generation=generation,
            label=label or f"gen{generation}",
            n_samples=n_samples,
            weight=float(weight),
            active_rank=self.rank,
            cumulative_delta_bound=self._cumulative_delta,
        )
        self.fold_history.append(rec)
        return rec

    def merge(self, other: "FrequentDirectionsNullSpace", label: str = "merged") -> FoldRecord:
        """Merge another FrequentDirectionsNullSpace sketch into this one."""
        if not other.is_fitted:
            return FoldRecord(
                generation=-1,
                label=label,
                n_samples=0,
                weight=1.0,
                active_rank=self.rank,
                cumulative_delta_bound=self._cumulative_delta,
            )
        rec = self.fold_activations(other.sketch, generation=-1, label=label, weight=1.0)
        self._cumulative_delta += other.cumulative_delta_bound
        rec.cumulative_delta_bound = self._cumulative_delta
        return rec

    def _recompute_basis(self) -> None:
        assert self._sketch is not None and self._dim is not None
        s_mat = self._sketch.astype(np.float64, copy=False)
        if np.linalg.norm(s_mat) <= self.sv_tol:
            self._basis_cache = np.zeros((self._dim, 0), dtype=np.float64)
            self._singular_values_cache = np.zeros((0,), dtype=np.float64)
            return

        _, sigma, vt = np.linalg.svd(s_mat, full_matrices=False)
        self._singular_values_cache = sigma
        s_max = float(sigma[0]) if sigma.size > 0 else 0.0
        cutoff = max(self.sv_tol, self.sv_tol * s_max)
        valid = sigma > cutoff
        if not np.any(valid):
            r = 0
        else:
            s_valid = sigma[valid]
            if self.energy_threshold >= 1.0:
                r = int(s_valid.size)
            else:
                energy = np.cumsum(s_valid ** 2) / np.sum(s_valid ** 2)
                r = int(np.searchsorted(energy, self.energy_threshold) + 1)
                r = min(r, int(s_valid.size))

        if self.max_projector_rank is not None:
            r = min(r, int(self.max_projector_rank))
        if self.max_subspace_ratio < 1.0 and self._dim is not None:
            ratio_cap = max(1, int(self._dim * self.max_subspace_ratio))
            r = min(r, ratio_cap)

        # Columns of Q are right singular vectors v_i (shape: dim x r).
        self._basis_cache = np.ascontiguousarray(vt[:r, :].T, dtype=np.float64)

    def _get_torch_basis(self, ref_tensor: Any) -> Any:
        # Compute projection in at least float32 for numerical safety on fp16/bf16.
        compute_dtype = (
            ref_tensor.dtype
            if ref_tensor.dtype in (torch.float32, torch.float64)
            else torch.float32
        )
        key = (ref_tensor.device, compute_dtype)
        cached = self._torch_basis_cache.get(key)
        if cached is None:
            cached = torch.from_numpy(self.basis).to(
                device=ref_tensor.device, dtype=compute_dtype
            )
            self._torch_basis_cache[key] = cached
        return cached

    def project(
        self,
        vec_or_mat: ArrayLike,
        side: Literal["left", "right"] = "left",
    ) -> ArrayLike:
        """Project vector/matrix into the orthogonal complement of the FD subspace.

        - 1D ``(d,)``: ``(I - Q Q^T) v``
        - 2D ``side='left'`` ``(d, m)``: ``(I - Q Q^T) M``
        - 2D ``side='right'`` ``(out, d)``: ``M (I - Q Q^T)`` (for ``lora_A`` / linear weights)
        """
        if not self.is_fitted:
            raise RuntimeError("Call fold_activations() before project().")

        q_np = self.basis
        if q_np.shape[1] == 0:
            return (
                vec_or_mat.clone()
                if _is_torch_tensor(vec_or_mat)
                else np.array(vec_or_mat, copy=True)
            )

        if _is_torch_tensor(vec_or_mat):
            orig_dtype = vec_or_mat.dtype
            q = self._get_torch_basis(vec_or_mat)
            x = vec_or_mat.to(dtype=q.dtype)
            w_spec = None
            if self.ridge_ratio > 0.0:
                s = torch.from_numpy(self.singular_values[: q.shape[1]]).to(device=q.device, dtype=q.dtype)
                if s.numel() > 0 and float(s[0]) > 0.0:
                    lam = self.ridge_ratio * (s[0] ** 2)
                    w_spec = (s ** 2) / (s ** 2 + lam)
            if x.ndim == 1:
                if x.shape[0] != self.dim:
                    raise ValueError(f"Expected vector length {self.dim}, got {x.shape[0]}")
                coeff = q.T @ x
                out = x - q @ (coeff * w_spec if w_spec is not None else coeff)
            elif x.ndim == 2:
                if side == "left":
                    if x.shape[0] != self.dim:
                        raise ValueError(f"Expected rows={self.dim}, got {x.shape}")
                    coeff = q.T @ x
                    out = x - q @ (w_spec[:, None] * coeff if w_spec is not None else coeff)
                elif side == "right":
                    if x.shape[1] != self.dim:
                        raise ValueError(f"Expected cols={self.dim}, got {x.shape}")
                    coeff = x @ q
                    out = x - (coeff * w_spec[None, :] if w_spec is not None else coeff) @ q.T
                else:
                    raise ValueError(f"Unknown side {side!r}")
            else:
                raise ValueError(f"Unsupported tensor rank {x.ndim}")
            return out.to(dtype=orig_dtype)

        arr = np.asarray(vec_or_mat, dtype=np.float64)
        w_np = None
        if self.ridge_ratio > 0.0:
            s_np = self.singular_values[: q_np.shape[1]]
            if s_np.size > 0 and float(s_np[0]) > 0.0:
                lam = self.ridge_ratio * (float(s_np[0]) ** 2)
                w_np = (s_np ** 2) / (s_np ** 2 + lam)
        if arr.ndim == 1:
            if arr.shape[0] != self.dim:
                raise ValueError(f"Expected vector length {self.dim}, got {arr.shape[0]}")
            c = q_np.T @ arr
            proj = arr - q_np @ (c * w_np if w_np is not None else c)
        elif arr.ndim == 2:
            if side == "left":
                if arr.shape[0] != self.dim:
                    raise ValueError(f"Expected rows={self.dim}, got {arr.shape}")
                c = q_np.T @ arr
                proj = arr - q_np @ (w_np[:, None] * c if w_np is not None else c)
            elif side == "right":
                if arr.shape[1] != self.dim:
                    raise ValueError(f"Expected cols={self.dim}, got {arr.shape}")
                c = arr @ q_np
                proj = arr - (c * w_np[None, :] if w_np is not None else c) @ q_np.T
            else:
                raise ValueError(f"Unknown side {side!r}")
        else:
            raise ValueError(f"Unsupported array rank {arr.ndim}")

        if isinstance(vec_or_mat, np.ndarray) and np.issubdtype(vec_or_mat.dtype, np.floating):
            return proj.astype(vec_or_mat.dtype, copy=False)
        return proj

    def project_lora_gradients(
        self,
        lora_a_grad: ArrayLike,
        lora_b_grad: Optional[ArrayLike] = None,
        *,
        max_lora_b_norm: Optional[float] = None,
        lora_b_damping: float = 1.0,
    ) -> Tuple[ArrayLike, Optional[ArrayLike]]:
        """Project ``lora_A`` gradient into null space and trust-region damp ``lora_B``.

        For LoRA adapter ``dW = B @ A``:
          - Right-projecting ``G_A <- G_A (I - Q Q^T)`` keeps ``dA @ X_protected = 0``.
          - Damping & trust-region clipping ``G_B`` bounds the second-order
            coupling term ``dB @ A @ X_protected`` during multi-step updates.
        """
        proj_a = self.project(lora_a_grad, side="right")
        if lora_b_grad is None:
            return proj_a, None

        if lora_b_damping <= 0.0:
            raise ValueError(f"lora_b_damping must be > 0, got {lora_b_damping}")

        if _is_torch_tensor(lora_b_grad):
            gb = lora_b_grad * float(lora_b_damping)
            if max_lora_b_norm is not None:
                norm = float(torch.linalg.norm(gb.to(dtype=torch.float32)).item())
                if norm > max_lora_b_norm and norm > 0.0:
                    gb = gb * (float(max_lora_b_norm) / norm)
            return proj_a, gb

        gb_np = np.asarray(lora_b_grad, dtype=np.float64) * float(lora_b_damping)
        if max_lora_b_norm is not None:
            norm = float(np.linalg.norm(gb_np))
            if norm > max_lora_b_norm and norm > 0.0:
                gb_np = gb_np * (float(max_lora_b_norm) / norm)
        if isinstance(lora_b_grad, np.ndarray) and np.issubdtype(lora_b_grad.dtype, np.floating):
            gb_np = gb_np.astype(lora_b_grad.dtype, copy=False)
        return proj_a, gb_np

    def covariance_spectral_error(
        self,
        full_activations: ArrayLike,
        columns_are_samples: bool = False,
    ) -> float:
        """Compute exact ||X^T X - S^T S||_2 against reference activations X."""
        x = _to_numpy_rows(full_activations, columns_are_samples=columns_are_samples)
        s = self.sketch.astype(np.float64, copy=False)
        diff = (x.T @ x) - (s.T @ s)
        # Symmetric matrix spectral norm = max |eigenvalue|.
        eigvals = np.linalg.eigvalsh(diff)
        return float(np.max(np.abs(eigvals)))

    def orthogonality_residual(
        self,
        anchors: ArrayLike,
        columns_are_samples: bool = True,
    ) -> float:
        """Compute ||P_null A||_F for exactness verification."""
        mat = _to_numpy_rows(anchors, columns_are_samples=columns_are_samples).T
        proj = self.project(mat, side="left")
        return float(np.linalg.norm(proj))

    @property
    def nullspace_dim(self) -> int:
        if not self.is_fitted or self._dim is None:
            return self._dim or 0
        return int(self._dim - self.rank)

    @property
    def plasticity_ratio(self) -> float:
        if self._dim is None or self._dim == 0:
            return 1.0
        return float(self.nullspace_dim / self._dim)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "sketch_rank": self.sketch_rank,
            "dim": self._dim,
            "dtype": self.dtype_name,
            "energy_threshold": self.energy_threshold,
            "sv_tol": self.sv_tol,
            "max_projector_rank": self.max_projector_rank,
            "max_subspace_ratio": self.max_subspace_ratio,
            "ridge_ratio": self.ridge_ratio,
            "sketch": None if self._sketch is None else self._sketch.copy(),
            "filled_rows": self._filled_rows,
            "cumulative_delta": self._cumulative_delta,
            "total_samples": self._total_samples,
            "fold_history": [r.to_dict() for r in self.fold_history],
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "FrequentDirectionsNullSpace":
        obj = cls(
            sketch_rank=int(state["sketch_rank"]),
            dim=state["dim"],
            dtype=state["dtype"],
            energy_threshold=float(state["energy_threshold"]),
            sv_tol=float(state["sv_tol"]),
            max_projector_rank=state["max_projector_rank"],
            max_subspace_ratio=float(state.get("max_subspace_ratio", 1.0)),
            ridge_ratio=float(state.get("ridge_ratio", 0.0)),
        )
        if state["sketch"] is not None:
            obj._sketch = np.ascontiguousarray(state["sketch"], dtype=obj.np_dtype)
        obj._filled_rows = int(state["filled_rows"])
        obj._cumulative_delta = float(state["cumulative_delta"])
        obj._total_samples = int(state["total_samples"])
        obj.fold_history = [FoldRecord(**r) for r in state.get("fold_history", [])]
        obj._invalidate_caches()
        return obj


class FrequentDirectionsHookManager:
    """Layer-wise Frequent-Directions activation hook & LoRA gradient projector.

    Drop-in v0.2 upgrade to ``DenseNullSpaceHookManager`` supporting incremental
    multi-generation subspace folding and optional norm-damped ``lora_B``
    trust-region clipping.
    """

    def __init__(
        self,
        target_suffixes: Sequence[str],
        sketch_rank: int = 64,
        dtype: Literal["float64", "float32"] = "float32",
        energy_threshold: float = 0.9999,
        max_projector_rank: Optional[int] = None,
        max_subspace_ratio: float = 0.75,
        max_lora_b_norm: Optional[float] = None,
        lora_b_damping: float = 1.0,
    ) -> None:
        self.target_suffixes = tuple(target_suffixes)
        self.sketch_rank = int(sketch_rank)
        self.dtype = dtype
        self.energy_threshold = float(energy_threshold)
        self.max_projector_rank = max_projector_rank
        self.max_subspace_ratio = float(max_subspace_ratio)
        self.max_lora_b_norm = max_lora_b_norm
        self.lora_b_damping = float(lora_b_damping)
        self.projectors: Dict[str, FrequentDirectionsNullSpace] = {}

    def _matches_target(self, module_name: str, module: Any) -> bool:
        if hasattr(module, "lora_A"):
            return True
        if any(module_name.endswith(sfx) for sfx in self.target_suffixes):
            return hasattr(module, "weight") and getattr(module.weight, "requires_grad", False)
        return False

    def fold_from_model(
        self,
        model: Any,
        batches: Iterable[Any],
        *,
        generation: int = 0,
        label: str = "",
        weight: float = 1.0,
        normalize_frobenius: bool = False,
    ) -> Dict[str, FoldRecord]:
        """Run forward passes and fold layer input activations into FD sketches."""
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch is required for FrequentDirectionsHookManager.")

        buffers: Dict[str, List[np.ndarray]] = {}
        handles = []

        for name, module in model.named_modules():
            if not self._matches_target(name, module):
                continue
            buffers[name] = []

            def _make_hook(layer_name: str):
                def _hook(_mod, inputs, _output):
                    if not inputs or inputs[0] is None:
                        return
                    x = inputs[0]
                    flat = x.detach().reshape(-1, x.shape[-1]).to("cpu", dtype=torch.float64).numpy()
                    buffers[layer_name].append(flat)

                return _hook

            handles.append(module.register_forward_hook(_make_hook(name)))

        was_training = model.training
        model.eval()
        with torch.no_grad():
            for batch in batches:
                if isinstance(batch, Mapping):
                    model(**batch)
                else:
                    model(batch)
        for h in handles:
            h.remove()
        if was_training:
            model.train()

        records: Dict[str, FoldRecord] = {}
        for name, chunks in buffers.items():
            if not chunks:
                continue
            mat = np.concatenate(chunks, axis=0)
            proj = self.projectors.get(name)
            if proj is None:
                proj = FrequentDirectionsNullSpace(
                    sketch_rank=self.sketch_rank,
                    dim=mat.shape[1],
                    dtype=self.dtype,
                    energy_threshold=self.energy_threshold,
                    max_projector_rank=self.max_projector_rank,
                    max_subspace_ratio=self.max_subspace_ratio,
                )
                self.projectors[name] = proj
            records[name] = proj.fold_activations(
                mat,
                generation=generation,
                label=label or f"gen{generation}",
                weight=weight,
                columns_are_samples=False,
                normalize_frobenius=normalize_frobenius,
            )
        return records

    def project_gradients(
        self,
        model: Any,
        *,
        max_lora_b_norm: Optional[float] = None,
        lora_b_damping: Optional[float] = None,
    ) -> int:
        """Project accumulated LoRA / dense gradients into FD null spaces."""
        b_norm = self.max_lora_b_norm if max_lora_b_norm is None else max_lora_b_norm
        b_damp = self.lora_b_damping if lora_b_damping is None else lora_b_damping
        count = 0

        for name, module in model.named_modules():
            proj = self.projectors.get(name)
            if proj is None or not proj.is_fitted:
                continue

            if hasattr(module, "lora_A"):
                lora_a_container = module.lora_A
                lora_b_container = getattr(module, "lora_B", None)

                # Support both PEFT ModuleDict (`lora_A["default"]`) and direct nn.Linear (`lora_A`).
                if hasattr(lora_a_container, "items"):
                    pairs = [
                        (
                            lora_a,
                            lora_b_container[k]
                            if (lora_b_container is not None and k in lora_b_container)
                            else None,
                        )
                        for k, lora_a in lora_a_container.items()
                    ]
                else:
                    pairs = [(lora_a_container, lora_b_container)]

                for lora_a, lora_b in pairs:
                    if lora_a.weight.grad is None:
                        continue
                    b_grad = (
                        lora_b.weight.grad.data
                        if (lora_b is not None and lora_b.weight.grad is not None)
                        else None
                    )
                    proj_a, proj_b = proj.project_lora_gradients(
                        lora_a.weight.grad.data,
                        b_grad,
                        max_lora_b_norm=b_norm,
                        lora_b_damping=b_damp,
                    )
                    lora_a.weight.grad.data.copy_(proj_a)
                    count += 1
                    if lora_b is not None and proj_b is not None:
                        lora_b.weight.grad.data.copy_(proj_b)
            elif hasattr(module, "weight") and module.weight.grad is not None:
                module.weight.grad.data.copy_(
                    proj.project(module.weight.grad.data, side="right")
                )
                count += 1
        return count

    @staticmethod
    def _iter_lora_pairs(module: Any) -> List[Tuple[str, Any, Any]]:
        """Yield (adapter_key, lora_A_linear, lora_B_linear) for PEFT or custom LoRA modules."""
        if not hasattr(module, "lora_A"):
            return []
        lora_a_container = module.lora_A
        lora_b_container = getattr(module, "lora_B", None)
        if hasattr(lora_a_container, "items"):
            return [
                (
                    str(k),
                    lora_a,
                    lora_b_container[k]
                    if (lora_b_container is not None and k in lora_b_container)
                    else None,
                )
                for k, lora_a in lora_a_container.items()
            ]
        return [("default", lora_a_container, lora_b_container)]

    @staticmethod
    def _get_lora_scaling(module: Any, adapter_key: str) -> float:
        scaling = getattr(module, "scaling", 1.0)
        if isinstance(scaling, dict):
            return float(scaling.get(adapter_key, 1.0))
        return float(scaling)

    def init_lora_a_in_nullspace(self, model: Any, preserve_norm: bool = True) -> int:
        """Project lora_A weights into null(Q^T) at initialization (kills Step-0 leakage).

        Optionally rescales projected lora_A to preserve its initial Frobenius norm so
        forward-pass activation variance matches Kaiming initialization.
        """
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch is required for init_lora_a_in_nullspace().")
        count = 0
        with torch.no_grad():
            for name, module in model.named_modules():
                proj = self.projectors.get(name)
                if proj is None or not proj.is_fitted:
                    continue
                for _, lora_a, _ in self._iter_lora_pairs(module):
                    w = lora_a.weight.data
                    orig_norm = float(torch.linalg.norm(w.to(torch.float32)).item())
                    w_proj = proj.project(w, side="right")
                    if preserve_norm and orig_norm > 0.0:
                        new_norm = float(torch.linalg.norm(w_proj.to(torch.float32)).item())
                        if new_norm > 1e-12:
                            w_proj = w_proj * (orig_norm / new_norm)
                    lora_a.weight.data.copy_(w_proj)
                    count += 1
        return count

    def project_lora_weights_post_step(self, model: Any) -> int:
        """Exact post-optimizer.step() projection: A <- A (I - Q Q^T).

        Eliminates 100% of AdamW adaptive-preconditioning (1/sqrt(v_hat)) and
        decoupled weight-decay rotation leakage back into span(Q).
        """
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch is required for project_lora_weights_post_step().")
        count = 0
        with torch.no_grad():
            for name, module in model.named_modules():
                proj = self.projectors.get(name)
                if proj is None or not proj.is_fitted:
                    continue
                for _, lora_a, _ in self._iter_lora_pairs(module):
                    lora_a.weight.data.copy_(proj.project(lora_a.weight.data, side="right"))
                    count += 1
        return count

    def fold_and_reset_lora(self, model: Any, preserve_norm: bool = True) -> int:
        """Online weight folding: merge accepted dW = s * B @ A into base weight,
        zero lora_B, and re-initialize lora_A strictly inside null(Q_{t+1}^T).

        Provides O(1) adapter memory across arbitrary generations T while preventing
        Gen t+1 from overwriting Gen 0..t.
        """
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch is required for fold_and_reset_lora().")
        folded = 0
        with torch.no_grad():
            for name, module in model.named_modules():
                proj = self.projectors.get(name)
                if proj is None or not proj.is_fitted:
                    continue
                base_layer = getattr(module, "base_layer", module)
                base_weight = getattr(base_layer, "weight", None)
                if base_weight is None:
                    continue
                for adapter_key, lora_a, lora_b in self._iter_lora_pairs(module):
                    if lora_b is None:
                        continue
                    s = self._get_lora_scaling(module, adapter_key)
                    # Ensure exact post-step null-space alignment before folding.
                    a_clean = proj.project(lora_a.weight.data, side="right")
                    delta_w = (lora_b.weight.data.to(torch.float32) @ a_clean.to(torch.float32)) * s
                    base_weight.data.add_(delta_w.to(device=base_weight.device, dtype=base_weight.dtype))
                    # Re-initialize lora_A in updated null space and zero lora_B.
                    torch.nn.init.kaiming_uniform_(lora_a.weight, a=float(np.sqrt(5.0)))
                    orig_norm = float(torch.linalg.norm(lora_a.weight.data.to(torch.float32)).item())
                    a_new = proj.project(lora_a.weight.data, side="right")
                    if preserve_norm and orig_norm > 0.0:
                        new_norm = float(torch.linalg.norm(a_new.to(torch.float32)).item())
                        if new_norm > 1e-12:
                            a_new = a_new * (orig_norm / new_norm)
                    lora_a.weight.data.copy_(a_new)
                    lora_b.weight.data.zero_()
                    folded += 1
        return folded

    def measure_subspace_leakage(self, model: Any) -> Dict[str, float]:
        """Compute exact relative subspace leakage ||A Q||_F / (||A||_F + 1e-12) per layer."""
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch is required for measure_subspace_leakage().")
        leakage: Dict[str, float] = {}
        with torch.no_grad():
            for name, module in model.named_modules():
                proj = self.projectors.get(name)
                if proj is None or not proj.is_fitted or proj.rank == 0:
                    continue
                for adapter_key, lora_a, _ in self._iter_lora_pairs(module):
                    w = lora_a.weight.data.to(torch.float32)
                    q = proj._get_torch_basis(w)
                    leak_norm = float(torch.linalg.norm(w @ q).item())
                    w_norm = float(torch.linalg.norm(w).item())
                    key = f"{name}:{adapter_key}" if adapter_key != "default" else name
                    leakage[key] = leak_norm / (w_norm + 1e-12)
        return leakage

    def max_subspace_leakage(self, model: Any) -> float:
        leaks = self.measure_subspace_leakage(model)
        return float(max(leaks.values())) if leaks else 0.0

    def state_dict(self) -> Dict[str, Any]:
        return {
            "target_suffixes": list(self.target_suffixes),
            "sketch_rank": self.sketch_rank,
            "dtype": self.dtype,
            "energy_threshold": self.energy_threshold,
            "max_projector_rank": self.max_projector_rank,
            "max_subspace_ratio": self.max_subspace_ratio,
            "max_lora_b_norm": self.max_lora_b_norm,
            "lora_b_damping": self.lora_b_damping,
            "projectors": {k: v.state_dict() for k, v in self.projectors.items()},
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.projectors = {
            k: FrequentDirectionsNullSpace.from_state_dict(v)
            for k, v in state.get("projectors", {}).items()
        }
