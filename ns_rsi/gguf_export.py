"""Pure-Python GGUF v3 LoRA Adapter Exporter, Reader & Ollama Modelfile Generator.

Converts NS-RSI `LoRA_live` checkpoints and Null-Space WSP LoRA states into
spec-compliant GGUF v3 binary LoRA adapter files (`general.type = "adapter"`,
`adapter.type = "lora"`) directly loadable by `llama.cpp` (`llama-server --lora`)
and `ollama` (`Modelfile ADAPTER`). Also provides pure-Python GGUF v3 tensor
reading (`read_gguf_lora_tensors`) for `SLR-Merge` multi-adapter composition.

Zero external dependencies beyond `numpy` (and optional `torch` for `.pt` loading).
Writes atomically (`tmp -> fsync -> os.replace`) so power outages never leave
half-written `.gguf` adapters.

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import argparse
import os
import re
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore


GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

_SCALAR_STRUCT_FMTS: Dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

_HF_TO_GGUF_PROJ: Dict[str, str] = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
    "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
    "linear_attn.in_proj_qkv": "attn_qkv",
    "linear_attn.in_proj_z": "attn_qkv_gate",
    "linear_attn.in_proj": "ssm_in",
    "linear_attn.out_proj": "ssm_out",
}

_LAYER_RE = re.compile(
    r"layers\.(\d+)\.("
    r"self_attn\.[qkvo]_proj|"
    r"mlp\.(?:shared_expert\.)?(?:gate|up|down)_proj|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj|out_proj)"
    r")\.(lora_[AB])"
)

_CANONICAL_GGUF_LORA_RE = re.compile(r"^blk\.\d+\.[A-Za-z0-9_.]+\.lora_[ab]$")


def map_peft_key_to_gguf(key: str) -> str:
    """Map a PEFT / HuggingFace LoRA state-dict key to llama.cpp GGUF LoRA naming."""
    if _CANONICAL_GGUF_LORA_RE.match(key):
        return key

    m = _LAYER_RE.search(key)
    if m:
        layer_idx, proj, ab = m.group(1), m.group(2), m.group(3)
        gguf_proj = _HF_TO_GGUF_PROJ[proj]
        suffix = "lora_a" if ab == "lora_A" else "lora_b"
        return f"blk.{layer_idx}.{gguf_proj}.weight.{suffix}"

    clean = key.replace(".live.", ".").replace(".shadow.", ".").replace(".default.", ".")
    if clean.endswith("lora_A") or ".lora_A" in clean:
        return f"ns_rsi.{clean.replace('.lora_A', '')}.weight.lora_a"
    if clean.endswith("lora_B") or ".lora_B" in clean:
        return f"ns_rsi.{clean.replace('.lora_B', '')}.weight.lora_b"
    return f"ns_rsi.{clean}"


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv_string(key: str, value: str) -> bytes:
    return _pack_string(key) + struct.pack("<I", GGUF_TYPE_STRING) + _pack_string(value)


def _pack_kv_uint32(key: str, value: int) -> bytes:
    return _pack_string(key) + struct.pack("<II", GGUF_TYPE_UINT32, int(value))


def _pack_kv_float32(key: str, value: float) -> bytes:
    return _pack_string(key) + struct.pack("<If", GGUF_TYPE_FLOAT32, float(value))


def _align_up(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _to_numpy(tensor: Any, dtype: str) -> np.ndarray:
    if hasattr(tensor, "detach"):
        arr = tensor.detach().cpu().numpy()
    else:
        arr = np.asarray(tensor)
    np_dtype = np.float16 if dtype == "f16" else np.float32
    return np.ascontiguousarray(arr, dtype=np_dtype)


def export_lora_to_gguf(
    lora_state: Dict[str, Any],
    output_path: str | Path,
    *,
    architecture: str = "qwen2",
    lora_alpha: float = 16.0,
    dtype: str = "f16",
    generation: int = 0,
    score: float = 0.0,
    kernel_sha256: str = "",
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Atomically write a LoRA state dict to a spec-compliant GGUF v3 LoRA adapter file."""
    if dtype not in ("f16", "f32"):
        raise ValueError(f"Unsupported GGUF dtype '{dtype}'; expected 'f16' or 'f32'.")
    if not lora_state:
        raise ValueError("lora_state is empty; cannot export GGUF adapter.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ggml_type = GGML_TYPE_F16 if dtype == "f16" else GGML_TYPE_F32

    tensor_entries: List[Tuple[str, np.ndarray, bytes]] = []
    for raw_key in sorted(lora_state.keys()):
        arr = _to_numpy(lora_state[raw_key], dtype=dtype)
        gguf_name = map_peft_key_to_gguf(raw_key)
        tensor_entries.append((gguf_name, arr, arr.tobytes(order="C")))

    kv_blobs = [
        _pack_kv_string("general.type", "adapter"),
        _pack_kv_string("general.architecture", str(architecture)),
        _pack_kv_string("general.name", f"ns-rsi-gen{generation}"),
        _pack_kv_string("adapter.type", "lora"),
        _pack_kv_float32("adapter.lora.alpha", float(lora_alpha)),
        _pack_kv_uint32("general.alignment", GGUF_DEFAULT_ALIGNMENT),
        _pack_kv_uint32("ns_rsi.generation", int(generation)),
        _pack_kv_float32("ns_rsi.score", float(score)),
    ]
    if kernel_sha256:
        kv_blobs.append(_pack_kv_string("ns_rsi.kernel_sha256", str(kernel_sha256)))
    if extra_metadata:
        for k in sorted(extra_metadata.keys()):
            v = extra_metadata[k]
            if isinstance(v, bool):
                kv_blobs.append(_pack_kv_string(str(k), "true" if v else "false"))
            elif isinstance(v, int):
                kv_blobs.append(_pack_kv_uint32(str(k), int(v)))
            elif isinstance(v, float):
                kv_blobs.append(_pack_kv_float32(str(k), float(v)))
            else:
                kv_blobs.append(_pack_kv_string(str(k), str(v)))

    header = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(tensor_entries), len(kv_blobs))
    meta_bytes = b"".join(kv_blobs)

    tensor_info_parts: List[bytes] = []
    cur_data_offset = 0
    for name, arr, raw_bytes in tensor_entries:
        ggml_dims = tuple(reversed(arr.shape))
        info = _pack_string(name) + struct.pack("<I", len(ggml_dims))
        for d in ggml_dims:
            info += struct.pack("<Q", int(d))
        info += struct.pack("<IQ", ggml_type, cur_data_offset)
        tensor_info_parts.append(info)
        cur_data_offset = _align_up(cur_data_offset + len(raw_bytes), GGUF_DEFAULT_ALIGNMENT)

    prefix = header + meta_bytes + b"".join(tensor_info_parts)
    pad_to_data = _align_up(len(prefix), GGUF_DEFAULT_ALIGNMENT) - len(prefix)

    tmp_path = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}"
    with tmp_path.open("wb") as f:
        f.write(prefix)
        if pad_to_data:
            f.write(b"\x00" * pad_to_data)
        written_data = 0
        for _, _, raw_bytes in tensor_entries:
            f.write(raw_bytes)
            written_data += len(raw_bytes)
            aligned = _align_up(written_data, GGUF_DEFAULT_ALIGNMENT)
            if aligned > written_data:
                f.write(b"\x00" * (aligned - written_data))
                written_data = aligned
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)

    return {
        "output_path": str(out_path),
        "gguf_version": GGUF_VERSION,
        "architecture": architecture,
        "dtype": dtype,
        "lora_alpha": float(lora_alpha),
        "tensor_count": len(tensor_entries),
        "size_bytes": out_path.stat().st_size,
        "generation": int(generation),
    }


def _parse_gguf_bytes(data: bytes) -> Dict[str, Any]:
    """Parse a GGUF v3 byte buffer's header, metadata KV pairs, and tensor table."""
    pos = 0

    def _read(fmt: str):
        nonlocal pos
        sz = struct.calcsize(fmt)
        val = struct.unpack_from(fmt, data, pos)
        pos += sz
        return val

    def _read_str() -> str:
        nonlocal pos
        (length,) = _read("<Q")
        s = data[pos : pos + length].decode("utf-8")
        pos += length
        return s

    def _read_value(vtype: int) -> Any:
        if vtype == GGUF_TYPE_STRING:
            return _read_str()
        if vtype in _SCALAR_STRUCT_FMTS:
            return _read(_SCALAR_STRUCT_FMTS[vtype])[0]
        if vtype == GGUF_TYPE_ARRAY:
            elem_type, count = _read("<IQ")
            return [_read_value(elem_type) for _ in range(count)]
        raise ValueError(f"Unexpected GGUF metadata type {vtype}")

    magic = data[:4]
    pos = 4
    if magic != GGUF_MAGIC:
        raise ValueError(f"Invalid GGUF magic: {magic!r}")
    version, tensor_count, kv_count = _read("<IQQ")
    if version != GGUF_VERSION:
        raise ValueError(f"Unsupported GGUF version: {version}")

    metadata: Dict[str, Any] = {}
    for _ in range(kv_count):
        k = _read_str()
        (vtype,) = _read("<I")
        metadata[k] = _read_value(vtype)

    tensors: List[Dict[str, Any]] = []
    for _ in range(tensor_count):
        tname = _read_str()
        (ndims,) = _read("<I")
        dims = [int(_read("<Q")[0]) for _ in range(ndims)]
        ttype, toffset = _read("<IQ")
        tensors.append({"name": tname, "ggml_dims": dims, "ggml_type": ttype, "offset": toffset})

    alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
    data_start = _align_up(pos, alignment)
    return {
        "valid": True,
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "metadata": metadata,
        "tensors": tensors,
        "data_start_offset": data_start,
        "file_size_bytes": len(data),
    }


def inspect_gguf_file(path: str | Path) -> Dict[str, Any]:
    """Parse and validate a GGUF v3 binary file's header, metadata KV pairs, and tensor descriptors."""
    return _parse_gguf_bytes(Path(path).read_bytes())


def read_gguf_lora_tensors(path: str | Path) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Read metadata and all F16/F32 tensors from a GGUF v3 LoRA adapter file.

    Returns ``(metadata, tensors)`` where each tensor array is returned in standard
    row-major NumPy shape ``tuple(reversed(ggml_dims))`` matching `export_lora_to_gguf`.
    """
    data = Path(path).read_bytes()
    parsed = _parse_gguf_bytes(data)
    data_start = int(parsed["data_start_offset"])

    tensors: Dict[str, np.ndarray] = {}
    for t in parsed["tensors"]:
        ggml_type = int(t["ggml_type"])
        if ggml_type == GGML_TYPE_F32:
            np_dtype = np.dtype("<f4")
        elif ggml_type == GGML_TYPE_F16:
            np_dtype = np.dtype("<f2")
        else:
            raise ValueError(
                f"Unsupported GGML tensor dtype {ggml_type} for LoRA tensor '{t['name']}'; "
                "only F16 (1) and F32 (0) are supported."
            )

        shape = tuple(int(d) for d in reversed(t["ggml_dims"]))
        numel = int(np.prod(shape)) if shape else 1
        nbytes = numel * np_dtype.itemsize
        start = data_start + int(t["offset"])
        end = start + nbytes
        if end > len(data):
            raise ValueError(
                f"Truncated GGUF tensor '{t['name']}': expected bytes [{start}, {end}), "
                f"file size is {len(data)}."
            )
        arr = np.frombuffer(data, dtype=np_dtype, count=numel, offset=start).reshape(shape).copy()
        tensors[str(t["name"])] = arr

    return dict(parsed["metadata"]), tensors


def write_ollama_modelfile(
    gguf_adapter_path: str | Path,
    modelfile_path: str | Path,
    *,
    base_model: str = "qwen2.5:1.5b",
) -> Path:
    """Write an Ollama `Modelfile` pointing `ADAPTER` at the exported NS-RSI `.gguf` LoRA."""
    mf = Path(modelfile_path)
    mf.parent.mkdir(parents=True, exist_ok=True)
    adapter_ref = Path(gguf_adapter_path).resolve()
    content = (
        f"# Auto-generated by NS-RSI GGUF Exporter\n"
        f"# Build with: ollama create ns-rsi-local -f {mf.name}\n"
        f"FROM {base_model}\n"
        f"ADAPTER {adapter_ref}\n"
    )
    tmp = mf.parent / f".{mf.name}.tmp.{os.getpid()}"
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, mf)
    return mf


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint (`ns-rsi-export-gguf`) to convert a checkpoint to `.gguf` + Ollama `Modelfile`."""
    parser = argparse.ArgumentParser(
        prog="ns-rsi-export-gguf",
        description="Export an NS-RSI LoRA checkpoint to a GGUF v3 LoRA adapter for llama.cpp & Ollama.",
    )
    parser.add_argument("--state-dir", type=str, required=True)
    parser.add_argument("--checkpoint-id", type=str, default=None)
    parser.add_argument("--out", type=str, default="./ns_rsi_latest.gguf")
    parser.add_argument("--arch", type=str, default="qwen2")
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    parser.add_argument("--ollama-base", type=str, default=None)
    args = parser.parse_args(argv)

    from ns_rsi.checkpoint_manager import PowerSafeCheckpointManager

    mgr = PowerSafeCheckpointManager(args.state_dir)
    rec, lora_state, _ = mgr.load_delta(args.checkpoint_id)
    info = export_lora_to_gguf(
        lora_state,
        args.out,
        architecture=args.arch,
        lora_alpha=args.lora_alpha,
        dtype=args.dtype,
        generation=rec.generation,
        score=rec.score,
    )
    print(
        f"[ns-rsi-export-gguf] Exported {rec.checkpoint_id} (gen={rec.generation}) -> "
        f"{info['output_path']} ({info['tensor_count']} tensors, {info['size_bytes']/1024:.1f} KB, {args.dtype})"
    )
    if args.ollama_base:
        mf_path = Path(args.out).with_name("Modelfile")
        write_ollama_modelfile(args.out, mf_path, base_model=args.ollama_base)
        print(f"[ns-rsi-export-gguf] Wrote Ollama Modelfile -> {mf_path}")
        print(f"  Run: ollama create ns-rsi-local -f {mf_path}")
    print(f"  Or llama.cpp: llama-server -m <base.gguf> --lora {info['output_path']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
