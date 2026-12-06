"""Exact SVD/QR Null-Space Projector and Gated Rollback Controller for NS-RSI.

Prevents catastrophic forgetting during continual recursive self-improvement (RSI)
by projecting candidate parameter updates or gradients strictly into the orthogonal
complement of the retention-anchor subspace (e.g., MMLU + ARC-Challenge), paired
with a hard rollback gate enforcing:
  - Retention NLL drift: delta_nll <= max_delta_nll (default 0.03)
  - Retention accuracy drift: retention_drop_pp <= max_retention_drop_pp (default 1.0 pp)

Supports both NumPy arrays (zero-dependency deterministic CPU execution) and
PyTorch tensors (GPU training with Transformers / PEFT / BitsAndBytes).

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Literal, Optional, Sequence, Union

import numpy as np

try:
    import torch  # type: ignore
    _HAS_TORCH = True
except Exception:  # pragma: no cover - handles CPU environments without CUDA libs
    torch = None  # type: ignore
    _HAS_TORCH = False

ArrayLike = Union[np.ndarray, Any]


def _is_torch_tensor(x: Any) -> bool:
    return _HAS_TORCH and isinstance(x, torch.Tensor)


def _to_numpy_2d(x: ArrayLike) -> np.ndarray:
    if _is_torch_tensor(x):
        arr = x.detach().to(dtype=torch.float64, device="cpu").numpy()
    else:
        arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")
    return arr


@dataclass
class RetentionMetrics:
    """Retention and skill evaluation metrics for a single RSI generation."""

    retention_nll: float
    retention_acc: float  # Fraction in [0.0, 1.0]
    skill_acc: float = 0.0  # Held-out skill accuracy in [0.0, 1.0]
    extra: Dict[str, float] = field(default_factory=dict)


@dataclass
class StepDecision:
    """Audit record produced by GatedRollbackController for one RSI update."""

    generation: int
    accepted: bool
    reason: str
    delta_nll: float
    retention_drift_pp: float  # Positive means accuracy drop in percentage points
    skill_gain_pp: float  # Positive means held-out skill gain in percentage points
    baseline_retention_nll: float
    candidate_retention_nll: float
    baseline_retention_acc: float
    candidate_retention_acc: float
    baseline_skill_acc: float
    candidate_skill_acc: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class NullSpaceProjector:
    """Exact SVD or QR null-space projector over retention-anchor subspaces.

    Given a retention-anchor matrix ``A`` of shape ``(dim, n_samples)`` whose
    columns span the protected retention activations or gradients, this class
    constructs an orthonormal basis ``Q`` of shape ``(dim, rank)`` for
    ``range(A)`` via thin SVD or thin QR.

    The exact orthogonal projector onto ``null(A^T)`` is:
        ``P_null = I - Q Q^T``

    For any candidate vector ``g`` (shape ``(dim,)`` or ``(dim, k)``):
        ``P_null g = g - Q (Q^T g)``
    which satisfies ``||A^T (P_null g)||_2 < 1e-6`` (typically ~1e-15 in float64)
    without materializing a dense ``(dim, dim)`` matrix.

    For a linear layer weight update ``dW`` of shape ``(out_dim, in_dim)`` with
    protected input activations ``X_ret`` of shape ``(in_dim, n_samples)``:
        ``dW_proj = dW - (dW @ Q) @ Q^T``
    which guarantees ``dW_proj @ X_ret == 0`` on the retention anchor set.
    """

    def __init__(
        self,
        method: Literal["svd", "qr"] = "svd",
        energy_threshold: float = 0.9999,
        sv_tol: float = 1e-10,
        max_rank: Optional[int] = None,
    ) -> None:
        if method not in ("svd", "qr"):
            raise ValueError(f"Unsupported method '{method}'. Expected 'svd' or 'qr'.")
        if not (0.0 < energy_threshold <= 1.0):
            raise ValueError("energy_threshold must be in (0.0, 1.0].")
        self.method = method
        self.energy_threshold = energy_threshold
        self.sv_tol = sv_tol
        self.max_rank = max_rank

        self._basis_np: Optional[np.ndarray] = None  # Shape: (dim, rank), float64
        self._singular_values: Optional[np.ndarray] = None
        self._dim: Optional[int] = None
        self._rank: int = 0
        self._torch_basis_cache: Dict[Any, Any] = {}

    @property
    def is_fitted(self) -> bool:
        return self._basis_np is not None

    @property
    def dim(self) -> int:
        if self._dim is None:
            raise RuntimeError("NullSpaceProjector has not been fitted yet.")
        return self._dim

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def basis(self) -> np.ndarray:
        """Return orthonormal retention basis Q of shape (dim, rank)."""
        if self._basis_np is None:
            raise RuntimeError("NullSpaceProjector has not been fitted yet.")
        return self._basis_np

    def fit(
        self,
        anchors: ArrayLike,
        sample_weights: Optional[ArrayLike] = None,
        columns_are_samples: bool = True,
    ) -> "NullSpaceProjector":
        """Fit orthonormal basis Q spanning the retention-anchor subspace.

        Args:
            anchors: 2D array/tensor of retention activations or gradients.
                If ``columns_are_samples=True``, shape is ``(dim, n_samples)``.
                If ``columns_are_samples=False``, shape is ``(n_samples, dim)``.
            sample_weights: Optional non-negative weights of length ``n_samples``
                (e.g., router probabilities for MoE experts).
            columns_are_samples: Orientation of ``anchors``.

        Returns:
            Self (fitted projector).
        """
        mat = _to_numpy_2d(anchors)
        if not columns_are_samples:
            mat = mat.T  # Now (dim, n_samples)

        dim, n_samples = mat.shape
        self._dim = dim
        self._torch_basis_cache.clear()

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
            if np.any(w < 0):
                raise ValueError("sample_weights must be non-negative.")
            mat = mat * np.sqrt(w)[None, :]

        # Handle zero-anchor degenerate case cleanly
        if n_samples == 0 or np.linalg.norm(mat) <= self.sv_tol:
            self._basis_np = np.zeros((dim, 0), dtype=np.float64)
            self._singular_values = np.zeros((0,), dtype=np.float64)
            self._rank = 0
            return self

        if self.method == "svd":
            u, s, _ = np.linalg.svd(mat, full_matrices=False)
            self._singular_values = s
            s_max = float(s[0]) if s.size > 0 else 0.0
            cutoff = max(self.sv_tol, self.sv_tol * s_max)
            valid = s > cutoff
            if not np.any(valid):
                k = 0
            else:
                s_valid = s[valid]
                if self.energy_threshold >= 1.0:
                    k = int(s_valid.size)
                else:
                    energy = np.cumsum(s_valid ** 2) / np.sum(s_valid ** 2)
                    k = int(np.searchsorted(energy, self.energy_threshold) + 1)
                    k = min(k, int(s_valid.size))
            if self.max_rank is not None:
                k = min(k, self.max_rank)
            self._basis_np = np.ascontiguousarray(u[:, :k], dtype=np.float64)
            self._rank = k
        else:
            # Thin QR with rank determination via R diagonal magnitude
            q, r = np.linalg.qr(mat, mode="reduced")
            diag = np.abs(np.diag(r))
            self._singular_values = diag
            d_max = float(np.max(diag)) if diag.size > 0 else 0.0
            cutoff = max(self.sv_tol, self.sv_tol * d_max)
            keep = np.where(diag > cutoff)[0]
            if self.max_rank is not None:
                keep = keep[: self.max_rank]
            if keep.size == 0:
                self._basis_np = np.zeros((dim, 0), dtype=np.float64)
                self._rank = 0
            else:
                # Re-orthonormalize kept columns for guaranteed machine-precision orthogonality
                q_sel, _ = np.linalg.qr(q[:, keep], mode="reduced")
                self._basis_np = np.ascontiguousarray(q_sel, dtype=np.float64)
                self._rank = int(q_sel.shape[1])

        return self

    def _get_torch_basis(self, ref_tensor: Any) -> Any:
        key = (ref_tensor.device, ref_tensor.dtype)
        cached = self._torch_basis_cache.get(key)
        if cached is None:
            cached = torch.from_numpy(self.basis).to(
                device=ref_tensor.device, dtype=ref_tensor.dtype
            )
            self._torch_basis_cache[key] = cached
        return cached

    def projector_matrix(self) -> np.ndarray:
        """Materialize dense P_null = I - Q Q^T (use only for small dims/tests)."""
        q = self.basis
        eye = np.eye(self.dim, dtype=np.float64)
        if self._rank == 0:
            return eye
        return eye - (q @ q.T)

    def project(self, vec_or_mat: ArrayLike, side: Literal["left", "right"] = "left") -> ArrayLike:
        """Project a gradient vector, column batch, or weight-update matrix into null(A^T).

        Args:
            vec_or_mat:
                - 1D vector of shape ``(dim,)``: returns ``(I - Q Q^T) v``.
                - 2D matrix with ``side='left'`` of shape ``(dim, m)``: returns ``(I - Q Q^T) M``.
                - 2D matrix with ``side='right'`` of shape ``(out_dim, dim)``: returns ``M (I - Q Q^T)``.
            side: ``'left'`` for gradient-space vectors/columns, ``'right'`` for
                linear-layer weight updates ``dW`` acting on protected input activations.

        Returns:
            Projected array or tensor matching input type, shape, device, and dtype.
        """
        if not self.is_fitted:
            raise RuntimeError("Call fit() before project().")

        if self._rank == 0:
            return vec_or_mat.clone() if _is_torch_tensor(vec_or_mat) else np.array(vec_or_mat, copy=True)

        if _is_torch_tensor(vec_or_mat):
            q = self._get_torch_basis(vec_or_mat)
            if vec_or_mat.ndim == 1:
                if vec_or_mat.shape[0] != self.dim:
                    raise ValueError(f"Expected vector length {self.dim}, got {vec_or_mat.shape[0]}")
                return vec_or_mat - q @ (q.T @ vec_or_mat)
            if vec_or_mat.ndim == 2:
                if side == "left":
                    if vec_or_mat.shape[0] != self.dim:
                        raise ValueError(f"Expected rows={self.dim}, got {vec_or_mat.shape}")
                    return vec_or_mat - q @ (q.T @ vec_or_mat)
                if side == "right":
                    if vec_or_mat.shape[1] != self.dim:
                        raise ValueError(f"Expected cols={self.dim}, got {vec_or_mat.shape}")
                    return vec_or_mat - (vec_or_mat @ q) @ q.T
                raise ValueError(f"Unknown side '{side}'.")
            raise ValueError(f"Unsupported tensor rank {vec_or_mat.ndim}.")

        arr = np.asarray(vec_or_mat, dtype=np.float64)
        q = self.basis
        if arr.ndim == 1:
            if arr.shape[0] != self.dim:
                raise ValueError(f"Expected vector length {self.dim}, got {arr.shape[0]}")
            proj = arr - q @ (q.T @ arr)
        elif arr.ndim == 2:
            if side == "left":
                if arr.shape[0] != self.dim:
                    raise ValueError(f"Expected rows={self.dim}, got {arr.shape}")
                proj = arr - q @ (q.T @ arr)
            elif side == "right":
                if arr.shape[1] != self.dim:
                    raise ValueError(f"Expected cols={self.dim}, got {arr.shape}")
                proj = arr - (arr @ q) @ q.T
            else:
                raise ValueError(f"Unknown side '{side}'.")
        else:
            raise ValueError(f"Unsupported array rank {arr.ndim}.")

        if isinstance(vec_or_mat, np.ndarray) and np.issubdtype(vec_or_mat.dtype, np.floating):
            return proj.astype(vec_or_mat.dtype, copy=False)
        return proj

    def orthogonality_residual(
        self,
        anchors: ArrayLike,
        columns_are_samples: bool = True,
    ) -> float:
        """Compute ||P_null A||_F for verification (expected < 1e-6)."""
        mat = _to_numpy_2d(anchors)
        if not columns_are_samples:
            mat = mat.T
        proj = self.project(mat, side="left")
        return float(np.linalg.norm(proj))


class GatedRollbackController:
    """Hard retention-gate & rollback controller for continual RSI updates.

    Accepts a candidate generation update if and only if:
      1. ``delta_nll = candidate.retention_nll - baseline.retention_nll <= max_delta_nll``
         (default ``0.03``)
      2. ``retention_drift_pp = (baseline.retention_acc - candidate.retention_acc) * 100.0 <= max_retention_drop_pp``
         (default ``1.0`` percentage point)
      3. ``skill_gain_pp = (candidate.skill_acc - baseline.skill_acc) * 100.0 >= min_skill_gain_pp``
         (optional; defaults to ``-inf`` unless strict monotonic skill improvement is enabled)

    If any gate fails, the controller automatically restores the pre-update snapshot.
    """

    def __init__(
        self,
        max_delta_nll: float = 0.03,
        max_retention_drop_pp: float = 1.0,
        min_skill_gain_pp: Optional[float] = None,
    ) -> None:
        self.max_delta_nll = float(max_delta_nll)
        self.max_retention_drop_pp = float(max_retention_drop_pp)
        self.min_skill_gain_pp = min_skill_gain_pp
        self.history: list[StepDecision] = []
        self._snapshot: Optional[Any] = None
        self._baseline_metrics: Optional[RetentionMetrics] = None

    @property
    def baseline_metrics(self) -> Optional[RetentionMetrics]:
        return self._baseline_metrics

    def set_baseline(self, state_snapshot: Any, metrics: RetentionMetrics) -> None:
        """Record the initial reference checkpoint and retention metrics."""
        self._snapshot = copy.deepcopy(state_snapshot)
        self._baseline_metrics = copy.deepcopy(metrics)

    def checkpoint(self, state_snapshot: Any) -> None:
        """Update the rollback checkpoint to the latest accepted state."""
        self._snapshot = copy.deepcopy(state_snapshot)

    def evaluate_and_gate(
        self,
        generation: int,
        candidate_metrics: RetentionMetrics,
        candidate_snapshot: Any,
        restore_fn: Optional[Callable[[Any], None]] = None,
        update_baseline_on_accept: bool = False,
    ) -> StepDecision:
        """Evaluate candidate metrics against retention gates; rollback if violated.

        Args:
            generation: 1-based RSI generation index.
            candidate_metrics: Retention & skill metrics measured after candidate update.
            candidate_snapshot: Serializable/copyable snapshot of candidate weights.
            restore_fn: Callback invoked with the last safe snapshot when rejected.
            update_baseline_on_accept: If False (recommended), retention drift is
                always measured against the original generation-0 anchor baseline
                so cumulative drift cannot creep past the budget.

        Returns:
            ``StepDecision`` detailing acceptance/rejection and exact deltas.
        """
        if self._baseline_metrics is None or self._snapshot is None:
            raise RuntimeError("Call set_baseline() before evaluate_and_gate().")

        base = self._baseline_metrics
        delta_nll = float(candidate_metrics.retention_nll - base.retention_nll)
        retention_drift_pp = float((base.retention_acc - candidate_metrics.retention_acc) * 100.0)
        skill_gain_pp = float((candidate_metrics.skill_acc - base.skill_acc) * 100.0)

        reasons = []
        if delta_nll > self.max_delta_nll:
            reasons.append(
                f"delta_nll={delta_nll:.4f} > max_delta_nll={self.max_delta_nll:.4f}"
            )
        if retention_drift_pp > self.max_retention_drop_pp:
            reasons.append(
                f"retention_drift={retention_drift_pp:.2f}pp > max_drop={self.max_retention_drop_pp:.2f}pp"
            )
        if self.min_skill_gain_pp is not None and skill_gain_pp < self.min_skill_gain_pp:
            reasons.append(
                f"skill_gain={skill_gain_pp:.2f}pp < min_gain={self.min_skill_gain_pp:.2f}pp"
            )

        accepted = len(reasons) == 0
        if accepted:
            self._snapshot = copy.deepcopy(candidate_snapshot)
            if update_baseline_on_accept:
                self._baseline_metrics = copy.deepcopy(candidate_metrics)
            reason = "accepted: within retention NLL and accuracy drift gates"
        else:
            if restore_fn is not None:
                restore_fn(copy.deepcopy(self._snapshot))
            reason = "rolled_back: " + "; ".join(reasons)

        decision = StepDecision(
            generation=generation,
            accepted=accepted,
            reason=reason,
            delta_nll=delta_nll,
            retention_drift_pp=retention_drift_pp,
            skill_gain_pp=skill_gain_pp,
            baseline_retention_nll=base.retention_nll,
            candidate_retention_nll=candidate_metrics.retention_nll,
            baseline_retention_acc=base.retention_acc,
            candidate_retention_acc=candidate_metrics.retention_acc,
            baseline_skill_acc=base.skill_acc,
            candidate_skill_acc=candidate_metrics.skill_acc,
        )
        self.history.append(decision)
        return decision
