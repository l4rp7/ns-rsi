"""Tests for NS-RSI v0.5.0 Pure-Python GGUF v3 LoRA Exporter & Ollama Modelfile Integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import ns_rsi
from ns_rsi.gguf_export import (
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    export_lora_to_gguf,
    inspect_gguf_file,
    main as gguf_cli_main,
    map_peft_key_to_gguf,
    write_ollama_modelfile,
)
from ns_rsi.local_daemon import DemoCPUBackend, ShadowAdapterManager
from ns_rsi.resource_governor import ResourceGovernor


def test_peft_key_to_gguf_mapping() -> None:
    assert (
        map_peft_key_to_gguf("base_model.model.model.layers.0.self_attn.q_proj.lora_A.live.weight")
        == "blk.0.attn_q.weight.lora_a"
    )
    assert (
        map_peft_key_to_gguf("base_model.model.model.layers.12.self_attn.v_proj.lora_B.default.weight")
        == "blk.12.attn_v.weight.lora_b"
    )
    assert (
        map_peft_key_to_gguf("base_model.model.model.layers.5.mlp.down_proj.lora_A.shadow.weight")
        == "blk.5.ffn_down.weight.lora_a"
    )
    assert map_peft_key_to_gguf("lora_A").endswith(".lora_a")
    assert map_peft_key_to_gguf("lora_B").endswith(".lora_b")


@pytest.mark.parametrize("dtype,expected_type", [("f16", GGML_TYPE_F16), ("f32", GGML_TYPE_F32)])
def test_export_and_inspect_gguf_v3_binary(tmp_path: Path, dtype: str, expected_type: int) -> None:
    state = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.live.weight": torch.randn(8, 64),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.live.weight": torch.randn(64, 8),
        "base_model.model.model.layers.1.mlp.gate_proj.lora_A.live.weight": torch.randn(8, 64),
        "base_model.model.model.layers.1.mlp.gate_proj.lora_B.live.weight": torch.randn(128, 8),
    }
    out = tmp_path / f"adapter_{dtype}.gguf"
    info = export_lora_to_gguf(
        state,
        out,
        architecture="qwen2",
        lora_alpha=16.0,
        dtype=dtype,
        generation=3,
        score=0.875,
        kernel_sha256="abcdef123456",
    )
    assert out.exists() and info["tensor_count"] == 4

    parsed = inspect_gguf_file(out)
    assert parsed["valid"] is True
    assert parsed["version"] == 3
    assert parsed["tensor_count"] == 4
    meta = parsed["metadata"]
    assert meta["general.type"] == "adapter"
    assert meta["adapter.type"] == "lora"
    assert meta["general.architecture"] == "qwen2"
    assert meta["ns_rsi.generation"] == 3
    assert pytest.approx(meta["adapter.lora.alpha"], rel=1e-5) == 16.0
    assert meta["ns_rsi.kernel_sha256"] == "abcdef123456"

    names = [t["name"] for t in parsed["tensors"]]
    assert "blk.0.attn_q.weight.lora_a" in names
    assert "blk.1.ffn_gate.weight.lora_b" in names
    for t in parsed["tensors"]:
        assert t["ggml_type"] == expected_type
        assert t["offset"] % 32 == 0
    # Verify reversed GGML shape: torch (128, 8) -> ggml [8, 128]
    gate_b = next(t for t in parsed["tensors"] if t["name"] == "blk.1.ffn_gate.weight.lora_b")
    assert gate_b["ggml_dims"] == [8, 128]


def test_ollama_modelfile_generation(tmp_path: Path) -> None:
    gguf_path = tmp_path / "ns_rsi_latest.gguf"
    gguf_path.write_bytes(b"GGUF")
    mf = write_ollama_modelfile(gguf_path, tmp_path / "Modelfile", base_model="qwen2.5:1.5b")
    content = mf.read_text(encoding="utf-8")
    assert "FROM qwen2.5:1.5b" in content
    assert f"ADAPTER {gguf_path.resolve()}" in content


def test_shadow_adapter_auto_gguf_export_and_cli(tmp_path: Path) -> None:
    backend = DemoCPUBackend(seed=11)
    gov = ResourceGovernor(idle_grace_sec=0.0, gpu_stats_fn=lambda: (58.0, 8192.0))
    gguf_out = tmp_path / "live_adapter.gguf"
    mgr = ShadowAdapterManager(
        backend,
        tmp_path / "state",
        governor=gov,
        gguf_export_path=gguf_out,
        gguf_arch="qwen2",
        ollama_base="qwen2.5:1.5b",
    )

    rep = mgr.run_rsi_cycle()
    assert rep.status == "accepted"
    assert gguf_out.exists()
    parsed = inspect_gguf_file(gguf_out)
    assert parsed["metadata"]["ns_rsi.generation"] == 1
    assert (tmp_path / "Modelfile").exists()

    # Rollback to gen0 should also re-export gen0 to live_adapter.gguf
    mgr.rollback_to("gen0000_anchor")
    parsed_rb = inspect_gguf_file(gguf_out)
    assert parsed_rb["metadata"]["ns_rsi.generation"] == 0

    # Standalone CLI export test
    cli_out = tmp_path / "cli_export.gguf"
    rc = gguf_cli_main(
        [
            "--state-dir",
            str(tmp_path / "state"),
            "--out",
            str(cli_out),
            "--arch",
            "llama",
            "--dtype",
            "f32",
            "--ollama-base",
            "llama3.2:3b",
        ]
    )
    assert rc == 0
    assert inspect_gguf_file(cli_out)["metadata"]["general.architecture"] == "llama"
    assert ns_rsi.__version__ == "0.5.0"
