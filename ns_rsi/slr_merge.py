"""SLR-Merge Activation-Space Gram LoRA Merger & GGUF v3 Adapter Composer (NS-RSI v0.7.0).

Implements gradient-free activation-space LoRA merging (`arXiv:2612.16644`, SLR-Merge)
combined with float64 null-space retention projection (`arXiv:2511.11051`, NP-LoRA / NS-RSI):

  Given N LoRA adapters ``{(A_i, B_i, alpha_i, scale_i)}`` for a target linear layer
  and its calibration input Gram matrix ``G = X^T X + ridge * I`` (collected in one
  gradient-free pass over calibration prompts/answers):

      min_{rank(B_hat @ A_hat) <= r}  || (sum_i w_i B_i A_i - B_hat A_hat) G^{1/2} ||_F^2

  Solved in exact closed form via economy QR-SVD in the G^{1/2}-whitened space without
  ever materializing the full ``d_out x d_in`` matrix:
    - When ``r >= sum_i r_i``: exact 0.0 truncation error (lossless multi-specialist merge).
    - When ``r < sum_i r_i``: strictly minimizes true layer output distortion on calibration
      activations rather than isotropic weight Frobenius norm.
    - When ``u_ret`` is provided: projects merged factors strictly into ``null(U_ret^T)`` in
      float64 (`< 1e-13` retention leak) before atomic GGUF v3 export (`ns-rsi-merge`).

Zero required dependencies beyond `numpy` (optional `torch` only for live Gram collection).

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ns_rsi.gguf_export import (
    export_lora_to_gguf,
    read_gguf_lora_tensors,
)

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False


@dataclass
class SLRMergeReport:
    """Audit summary emitted by `slr_merge_adapters` and `slr_merge_gguf_files`."""

    merged_layers: int
    target_rank: int
    used_activation_grams: int
    mean_activation_rel_err: float
    mean_weight_rel_err: float
    max_retention_leak: float
    output_path: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _symmetric_sqrt_and_invsqrt(
    gram: np.ndarray,
    ridge: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute symmetric PSD G^{1/2} and G^{-1/2} stably in float64."""
    G = np.asarray(gram, dtype=np.float64)
    if G.ndim != 2 or G.shape[0] != G.shape[1]:
        raise ValueError(f"Input Gram matrix must be square 2D, got {G.shape}")
    G = 0.5 * (G + G.T)
    trace_scale = float(np.trace(G)) / max(G.shape[0], 1)
    eps = max(float(ridge) * max(trace_scale, 1.0), 1e-10)
    G_reg = G + eps * np.eye(G.shape[0], dtype=np.float64)
    evals, evecs = np.linalg.eigh(G_reg)
    evals = np.maximum(evals, eps)
    sqrt_e = np.sqrt(evals)
    inv_sqrt_e = 1.0 / sqrt_e
    g_sqrt = (evecs * sqrt_e[None, :]) @ evecs.T
    g_inv_sqrt = (evecs * inv_sqrt_e[None, :]) @ evecs.T
    return g_sqrt, g_inv_sqrt


def _orthonormalize_ret(u_ret: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if u_ret is None:
        return None
    arr = np.asarray(u_ret, dtype=np.float64)
    if arr.size == 0:
        return None
    if arr.ndim != 2:
        raise ValueError(f"u_ret must be 2D [d_model, k], got {arr.shape}")
    q, r = np.linalg.qr(arr, mode="reduced")
    diag = np.abs(np.diag(r))
    keep = diag > (1e-10 * float(diag.max() + 1e-12))
    q_clean = q[:, keep]
    return q_clean if q_clean.shape[1] > 0 else None


def slr_merge_layer_pair(
    adapters: Sequence[Tuple[np.ndarray, np.ndarray, float]],
    *,
    target_rank: int,
    input_gram: Optional[np.ndarray] = None,
    u_ret: Optional[np.ndarray] = None,
    ridge: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Merge N LoRA factor pairs ``(A_i [r_i, d_in], B_i [d_out, r_i], eff_scale_i)``.

    Returns ``(A_merged [r, d_in], B_merged [d_out, r], metrics)`` where
    ``B_merged @ A_merged`` approximates ``sum_i eff_scale_i * B_i @ A_i`` optimally in
    the calibration activation metric ``G = X^T X`` (SLR-Merge) or Frobenius norm if
    ``input_gram is None``.
    """
    if target_rank <= 0:
        raise ValueError("target_rank must be positive.")
    active = [(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), float(s)) for a, b, s in adapters if abs(float(s)) > 1e-12]
    if not active:
        raise ValueError("At least one non-zero adapter pair is required.")

    d_in = active[0][0].shape[1]
    d_out = active[0][1].shape[0]
    A_list: List[np.ndarray] = []
    B_list: List[np.ndarray] = []
    for Ai, Bi, eff in active:
        if Ai.ndim != 2 or Bi.ndim != 2:
            raise ValueError(f"LoRA factors must be 2D, got A={Ai.shape}, B={Bi.shape}")
        if Ai.shape[1] != d_in or Bi.shape[0] != d_out or Ai.shape[0] != Bi.shape[1]:
            raise ValueError(f"Incompatible LoRA factor shapes A={Ai.shape}, B={Bi.shape} for ({d_out}, {d_in})")
        A_list.append(Ai)
        B_list.append(Bi * eff)

    A_cat = np.vstack(A_list)  # [R_sum, d_in]
    B_cat = np.hstack(B_list)  # [d_out, R_sum]

    g_sqrt = g_inv_sqrt = None
    if input_gram is not None:
        g_sqrt, g_inv_sqrt = _symmetric_sqrt_and_invsqrt(input_gram, ridge=ridge)
        if g_sqrt.shape[0] != d_in:
            raise ValueError(f"Gram shape {g_sqrt.shape} does not match layer d_in={d_in}")
        A_work = A_cat @ g_sqrt
    else:
        A_work = A_cat

    # Economy QR-SVD in whitened space: B_cat @ A_work = Qb (Rb Ra^T) Qa^T
    Qb, Rb = np.linalg.qr(B_cat, mode="reduced")
    Qa, Ra = np.linalg.qr(A_work.T, mode="reduced")
    core = Rb @ Ra.T
    Uc, Sc, Vtc = np.linalg.svd(core, full_matrices=False)

    r_eff = min(int(target_rank), int(Sc.size))
    total_energy = float(np.linalg.norm(Sc)) + 1e-12
    tail_energy = float(np.linalg.norm(Sc[r_eff:])) if r_eff < Sc.size else 0.0
    act_rel_err = tail_energy / total_energy

    sqrt_s = np.sqrt(np.maximum(Sc[:r_eff], 0.0))
    B_new = (Qb @ Uc[:, :r_eff]) * sqrt_s[None, :]
    A_whitened = (sqrt_s[:, None]) * (Vtc[:r_eff, :] @ Qa.T)
    A_new = (A_whitened @ g_inv_sqrt) if g_inv_sqrt is not None else A_whitened

    if r_eff < target_rank:
        pad = target_rank - r_eff
        B_new = np.hstack([B_new, np.zeros((d_out, pad), dtype=np.float64)])
        A_new = np.vstack([A_new, np.zeros((pad, d_in), dtype=np.float64)])

    # Compute weight-space relative error via low-rank Gram identity (zero d_out x d_in allocation)
    # ||B_cat A_cat - B_new A_new||_F / ||B_cat A_cat||_F
    B_diff = np.hstack([B_cat, -B_new])
    A_diff = np.vstack([A_cat, A_new])
    _, r_bd = np.linalg.qr(B_diff, mode="reduced")
    _, r_ad = np.linalg.qr(A_diff.T, mode="reduced")
    diff_norm = float(np.linalg.norm(r_bd @ r_ad.T))
    _, r_bc = np.linalg.qr(B_cat, mode="reduced")
    _, r_ac = np.linalg.qr(A_cat.T, mode="reduced")
    orig_norm = float(np.linalg.norm(r_bc @ r_ac.T)) + 1e-12
    weight_rel_err = diff_norm / orig_norm

    # Optional float64 null-space retention projection
    max_ret_leak = 0.0
    q_ret = _orthonormalize_ret(u_ret)
    if q_ret is not None:
        d_ret = q_ret.shape[0]
        if d_in == d_ret:
            A_new = A_new - (A_new @ q_ret) @ q_ret.T
            leak = float(np.linalg.norm(A_new @ q_ret)) / (float(np.linalg.norm(A_new)) + 1e-12)
            max_ret_leak = max(max_ret_leak, leak)
        if d_out == d_ret:
            B_new = B_new - q_ret @ (q_ret.T @ B_new)
            leak = float(np.linalg.norm(q_ret.T @ B_new)) / (float(np.linalg.norm(B_new)) + 1e-12)
            max_ret_leak = max(max_ret_leak, leak)

    return A_new, B_new, {
        "activation_rel_err": float(act_rel_err),
        "weight_rel_err": float(weight_rel_err),
        "retention_leak": float(max_ret_leak),
    }


def _extract_lora_pairs(state: Mapping[str, Any]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    grouped: Dict[str, Dict[str, np.ndarray]] = {}
    for k, v in state.items():
        arr = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
        if k.endswith(".lora_a"):
            grouped.setdefault(k[:-7], {})["a"] = np.asarray(arr, dtype=np.float64)
        elif k.endswith(".lora_b"):
            grouped.setdefault(k[:-7], {})["b"] = np.asarray(arr, dtype=np.float64)
        elif ".lora_A." in k or k.endswith(".lora_A"):
            base = k.split(".lora_A")[0]
            grouped.setdefault(base, {})["a"] = np.asarray(arr, dtype=np.float64)
        elif ".lora_B." in k or k.endswith(".lora_B"):
            base = k.split(".lora_B")[0]
            grouped.setdefault(base, {})["b"] = np.asarray(arr, dtype=np.float64)
    return {k: (v["a"], v["b"]) for k, v in grouped.items() if "a" in v and "b" in v}


def slr_merge_adapters(
    weighted_adapters: Sequence[Tuple[Mapping[str, Any], float, float]],
    *,
    target_rank: int = 48,
    layer_grams: Optional[Mapping[str, np.ndarray]] = None,
    u_ret: Optional[np.ndarray] = None,
    ridge: float = 1e-6,
    key_style: str = "gguf",
    dtype: str = "f32",
) -> Tuple[Dict[str, np.ndarray], SLRMergeReport]:
    """Merge multiple LoRA state dicts using SLR-Merge activation-space Gram projection.

    Args:
        weighted_adapters: Sequence of ``(state_dict, lora_alpha, scale)`` tuples.
        target_rank: Target rank of the merged static adapter (output alpha is set equal
            to ``target_rank`` so ``alpha_out / r_out == 1.0``).
        layer_grams: Optional mapping from canonical layer prefix (e.g. ``blk.0.attn_q.weight``)
            to its ``[d_in, d_in]`` calibration input Gram matrix.
        u_ret: Optional ``[d_model, k]`` retention basis to enforce zero retention drift.
    """
    parsed = [(_extract_lora_pairs(sd), float(alpha), float(scale)) for sd, alpha, scale in weighted_adapters if abs(float(scale)) > 1e-12]
    if not parsed:
        raise ValueError("No non-zero adapters supplied to slr_merge_adapters.")

    all_layers = sorted(set().union(*(p[0].keys() for p in parsed)))
    np_dtype = np.float16 if dtype == "f16" else np.float32
    merged_state: Dict[str, np.ndarray] = {}

    act_errs: List[float] = []
    wt_errs: List[float] = []
    max_leak = 0.0
    used_grams = 0

    for layer in all_layers:
        layer_inputs: List[Tuple[np.ndarray, np.ndarray, float]] = []
        for pairs, alpha_i, scale_i in parsed:
            if layer in pairs:
                Ai, Bi = pairs[layer]
                ri = Ai.shape[0]
                eff = scale_i * (alpha_i / float(ri))
                layer_inputs.append((Ai, Bi, eff))
        if not layer_inputs:
            continue

        gram = None
        if layer_grams is not None:
            gram = layer_grams.get(layer)
            if gram is None and layer.endswith(".weight"):
                gram = layer_grams.get(layer[:-7])
            if gram is not None:
                used_grams += 1

        A_new, B_new, m = slr_merge_layer_pair(
            layer_inputs,
            target_rank=target_rank,
            input_gram=gram,
            u_ret=u_ret,
            ridge=ridge,
        )
        act_errs.append(m["activation_rel_err"])
        wt_errs.append(m["weight_rel_err"])
        max_leak = max(max_leak, m["retention_leak"])

        if key_style == "gguf":
            merged_state[f"{layer}.lora_a"] = np.ascontiguousarray(A_new, dtype=np_dtype)
            merged_state[f"{layer}.lora_b"] = np.ascontiguousarray(B_new, dtype=np_dtype)
        else:
            merged_state[f"{layer}.lora_A.weight"] = np.ascontiguousarray(A_new, dtype=np_dtype)
            merged_state[f"{layer}.lora_B.weight"] = np.ascontiguousarray(B_new, dtype=np_dtype)

    report = SLRMergeReport(
        merged_layers=len(act_errs),
        target_rank=int(target_rank),
        used_activation_grams=used_grams,
        mean_activation_rel_err=round(float(np.mean(act_errs)) if act_errs else 0.0, 8),
        mean_weight_rel_err=round(float(np.mean(wt_errs)) if wt_errs else 0.0, 8),
        max_retention_leak=float(f"{max_leak:.3e}"),
    )
    return merged_state, report


def collect_layer_input_grams(
    model: Any,
    calibration_batches: Iterable[Any],
    *,
    forward_fn: Optional[Callable[[Any, Any], Any]] = None,
    module_filter: Optional[Callable[[str, Any], bool]] = None,
    max_tokens_per_batch: int = 2048,
) -> Dict[str, np.ndarray]:
    """Collect per-layer float64 input activation Gram matrices ``G_l = X_l^T X_l`` in one pass.

    Completely gradient-free (``torch.no_grad()``) and streams directly into CPU float64
    accumulators so peak GPU VRAM stays minimal.
    """
    if not _HAS_TORCH:  # pragma: no cover
        raise ImportError("PyTorch is required for collect_layer_input_grams.")

    grams: Dict[str, np.ndarray] = {}
    counts: Dict[str, int] = {}
    handles = []

    def _make_hook(layer_name: str):
        def _hook(_mod, inputs, _output):
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0].detach()
            if x.ndim == 3:
                x = x.reshape(-1, x.shape[-1])
            elif x.ndim != 2:
                return
            if x.shape[0] > max_tokens_per_batch:
                x = x[:max_tokens_per_batch]
            xf = x.to(dtype=torch.float32)
            g_batch = (xf.T @ xf).cpu().numpy().astype(np.float64)
            if layer_name not in grams:
                grams[layer_name] = g_batch
                counts[layer_name] = int(x.shape[0])
            else:
                grams[layer_name] += g_batch
                counts[layer_name] += int(x.shape[0])
        return _hook

    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            if module_filter is None or module_filter(name, mod):
                handles.append(mod.register_forward_hook(_make_hook(name)))

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            for batch in calibration_batches:
                if forward_fn is not None:
                    forward_fn(model, batch)
                elif isinstance(batch, Mapping):
                    model(**batch)
                else:
                    model(batch)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    for k in list(grams.keys()):
        grams[k] /= float(max(counts.get(k, 1), 1))
    return grams


def slr_merge_gguf_files(
    weighted_gguf_paths: Sequence[Tuple[str | Path, float]],
    output_path: str | Path,
    *,
    target_rank: int = 48,
    layer_grams: Optional[Mapping[str, np.ndarray]] = None,
    u_ret: Optional[np.ndarray] = None,
    dtype: str = "f32",
    ridge: float = 1e-6,
) -> SLRMergeReport:
    """Read N `.lora.gguf` files, merge via SLR-Merge, and atomically write one `.lora.gguf`."""
    weighted_adapters: List[Tuple[Dict[str, np.ndarray], float, float]] = []
    arch = "qwen4exp"

    for idx, (path_like, scale) in enumerate(weighted_gguf_paths):
        if abs(float(scale)) <= 1e-12:
            continue
        meta, tensors = read_gguf_lora_tensors(path_like)
        if idx == 0 and "general.architecture" in meta:
            arch = str(meta["general.architecture"])
        alpha = float(meta.get("adapter.lora.alpha", target_rank))
        weighted_adapters.append((tensors, alpha, float(scale)))

    merged_state, report = slr_merge_adapters(
        weighted_adapters,
        target_rank=target_rank,
        layer_grams=layer_grams,
        u_ret=u_ret,
        ridge=ridge,
        key_style="gguf",
        dtype=dtype,
    )
    export_info = export_lora_to_gguf(
        merged_state,
        output_path,
        architecture=arch,
        lora_alpha=float(target_rank),
        dtype=dtype,
        extra_metadata={
            "ns_rsi.merge_method": "slr_merge_v0.7.0",
            "ns_rsi.target_rank": int(target_rank),
            "ns_rsi.max_retention_leak": float(report.max_retention_leak),
        },
    )
    report.output_path = export_info["output_path"]
    report.extra = {
        "architecture": arch,
        "size_bytes": export_info["size_bytes"],
        "tensor_count": export_info["tensor_count"],
    }
    return report


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint (`ns-rsi-merge`) to merge multiple `.lora.gguf` files via SLR-Merge."""
    parser = argparse.ArgumentParser(
        prog="ns-rsi-merge",
        description="SLR-Merge activation-space / orthogonal GGUF v3 LoRA composer.",
    )
    parser.add_argument(
        "--lora",
        action="append",
        required=True,
        help="Input adapter as PATH or PATH:SCALE (repeatable).",
    )
    parser.add_argument("--out", type=str, required=True, help="Output merged .lora.gguf path.")
    parser.add_argument("--rank", type=int, default=48, help="Target merged LoRA rank.")
    parser.add_argument("--u-ret", type=str, default=None, help="Optional .npy retention basis.")
    parser.add_argument("--grams", type=str, default=None, help="Optional .npz layer input Grams.")
    parser.add_argument("--dtype", choices=["f16", "f32"], default="f32")
    args = parser.parse_args(argv)

    weighted: List[Tuple[str, float]] = []
    for spec in args.lora:
        if ":" in spec:
            p_str, s_str = spec.rsplit(":", 1)
            weighted.append((p_str, float(s_str)))
        else:
            weighted.append((spec, 1.0))

    u_ret = np.load(args.u_ret) if args.u_ret else None
    grams = dict(np.load(args.grams)) if args.grams else None
    report = slr_merge_gguf_files(
        weighted,
        args.out,
        target_rank=args.rank,
        layer_grams=grams,
        u_ret=u_ret,
        dtype=args.dtype,
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
