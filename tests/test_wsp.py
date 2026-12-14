"""Tests for NS-RSI v0.6.0 Null-Space Weight Space Programming (WSP)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import ns_rsi
from ns_rsi.fd_nullspace import FrequentDirectionsNullSpace
from ns_rsi.gguf_export import inspect_gguf_file, map_peft_key_to_gguf
from ns_rsi.wsp import (
    AlphaSweepCandidate,
    CompiledWSPBank,
    NullSpaceWSPCompiler,
    WSPCircuitAtlas,
    compute_cidx_layer_weights,
    fold_wsp_into_fd_nullspace,
    is_safe_trunk_tensor,
    main as wsp_cli_main,
    select_best_alpha,
    warm_start_peft_lora,
)


def test_wsp_4specialist_orthogonality_and_zero_retention_leak() -> None:
    rng = np.random.default_rng(7)
    d = 96
    anchors = rng.standard_normal((64, d))
    skills = {
        "reasoning": rng.standard_normal((32, d)),
        "coding": (rng.standard_normal((28, d)), rng.standard_normal((28, d))),
        "anti_sycophancy": rng.standard_normal((30, d)),
        "calibration": rng.standard_normal((26, d)),
    }

    compiler = NullSpaceWSPCompiler(rank_per_specialist=6, var_keep=0.85, max_retention_rank=24)
    bank = compiler.compile(anchors, skills, num_layers=12)

    assert bank.total_rank == 24
    assert bank.max_retention_leak < 1e-6
    assert bank.cross_specialist_max_leak < 1e-6

    u_ret = bank.retention_basis
    names = bank.specialist_names
    for i, ni in enumerate(names):
        vi = bank.specialists[ni].basis
        assert np.linalg.norm(vi @ u_ret) < 1e-6
        assert np.allclose(vi @ vi.T, np.eye(vi.shape[0]), atol=1e-6)
        for nj in names[i + 1 :]:
            vj = bank.specialists[nj].basis
            assert np.linalg.norm(vi @ vj.T) < 1e-6


def test_wsp_shared_frequent_directions_basis_and_folding() -> None:
    rng = np.random.default_rng(13)
    d = 64
    a_basis = rng.standard_normal((6, d))
    gen0_anchors = rng.standard_normal((32, 6)) @ a_basis
    fd = FrequentDirectionsNullSpace(sketch_rank=12, dim=d, max_projector_rank=20)
    fd.fold_activations(gen0_anchors, generation=0, label="gen0_retention")

    skills = {
        "reasoning": rng.standard_normal((20, d)),
        "coding": rng.standard_normal((20, d)),
    }
    compiler = NullSpaceWSPCompiler(rank_per_specialist=4)
    bank = compiler.compile(fd, skills, num_layers=8)
    assert bank.max_retention_leak < 1e-6
    assert np.allclose(bank.retention_basis, fd.basis, atol=1e-12)

    rec = fold_wsp_into_fd_nullspace(fd, bank, generation=0, weight=0.5)
    assert rec.label == "wsp_compiled_skills"
    assert rec.n_samples == bank.total_rank

    v_wsp, _, _ = bank.compose()
    g_cand = rng.standard_normal((4, d))
    g_proj = fd.project(g_cand, side="right")
    assert float(np.linalg.norm(g_proj @ bank.retention_basis)) < 1e-6
    assert float(np.linalg.norm(g_proj @ v_wsp.T)) < 1e-6

    fd_comp = FrequentDirectionsNullSpace(sketch_rank=10, dim=d, max_projector_rank=16)
    fd_comp.fold_activations(rng.standard_normal((40, d)) * 10.0, generation=0, label="gen0_full")
    bank_comp = compiler.compile(fd_comp, skills, num_layers=8)
    fold_wsp_into_fd_nullspace(fd_comp, bank_comp, generation=0, weight=1.0)
    v_comp, _, _ = bank_comp.compose()
    g_proj_comp = fd_comp.project(g_cand, side="right")
    assert float(np.linalg.norm(g_proj_comp @ v_comp.T)) < float(np.linalg.norm(g_cand @ v_comp.T))


def test_wsp_composable_skill_algebra_signed_and_zero_leak() -> None:
    rng = np.random.default_rng(21)
    d = 64
    anchors = rng.standard_normal((32, d))
    skills = {
        "reasoning": rng.standard_normal((20, d)),
        "coding": rng.standard_normal((20, d)),
        "sycophancy": rng.standard_normal((20, d)),
    }
    compiler = NullSpaceWSPCompiler(rank_per_specialist=4, max_retention_rank=12)
    bank = compiler.compile(anchors, skills, num_layers=4)
    atlas = WSPCircuitAtlas.default_transformer_atlas(4, d, ffn_dim=d * 2)

    lora_state, meta = compiler.build_lora_state(
        bank,
        atlas,
        alpha_scale=0.05,
        skill_weights={"reasoning": 1.0, "coding": 0.0, "sycophancy": -0.75},
        key_format="gguf",
    )
    assert meta["total_rank"] == 8
    assert meta["retention_leak"] < 1e-6

    a_q = lora_state["blk.2.attn_q.weight.lora_a"].astype(np.float64)
    b_q = lora_state["blk.2.attn_q.weight.lora_b"].astype(np.float64)
    dw = b_q @ a_q

    assert np.linalg.norm(dw @ bank.retention_basis) < 1e-6

    v_reas = bank.specialists["reasoning"].basis[0]
    v_code = bank.specialists["coding"].basis[0]
    v_syco = bank.specialists["sycophancy"].basis[0]
    assert float(v_reas @ dw @ v_reas) > 1e-3
    assert abs(float(v_code @ dw @ v_code)) < 1e-6
    assert float(v_syco @ dw @ v_syco) < -1e-3

    a_g = lora_state["blk.2.ffn_gate.weight.lora_a"].astype(np.float64)
    b_g = lora_state["blk.2.ffn_gate.weight.lora_b"].astype(np.float64)
    assert np.linalg.norm((b_g @ a_g) @ bank.retention_basis) < 1e-6

    a_d = lora_state["blk.2.ffn_down.weight.lora_a"].astype(np.float64)
    b_d = lora_state["blk.2.ffn_down.weight.lora_b"].astype(np.float64)
    assert np.linalg.norm(bank.retention_basis.T @ (b_d @ a_d)) < 1e-6


def test_circuit_atlas_excludes_mtp_nextn_router_and_1d_tensors() -> None:
    raw_cidx = {
        "model": "qwen4-35b-a3b-mock",
        "num_layers": 40,
        "d_model": 64,
        "trunk_tensors": [
            {"name": "blk.0.attn_q.weight", "shape": [64, 64]},
            {"name": "blk.3.ssm_in.weight", "shape": [64, 64]},
            {"name": "blk.39.ffn_down_shexp.weight", "shape": [128, 64]},
            {"name": "blk.40.attn_q.weight", "shape": [64, 64]},
            {"name": "blk.40.nextn.ffn_gate.weight", "shape": [64, 128]},
            {"name": "blk.12.mtp.attn_q.weight", "shape": [64, 64]},
            {"name": "blk.5.ffn_gate_inp.weight", "shape": [64, 256]},
            {"name": "blk.5.ffn_gate_exps.weight", "shape": [64, 128]},
            {"name": "blk.0.attn_norm.weight", "shape": [64]},
            {"name": "token_embd.weight", "shape": [64, 1000]},
            {"name": "output.weight", "shape": [64, 1000]},
        ],
    }
    atlas = WSPCircuitAtlas.from_dict(raw_cidx)
    kept = {t.name for t in atlas.trunk_tensors}
    assert kept == {
        "blk.0.attn_q.weight",
        "blk.3.ssm_in.weight",
        "blk.39.ffn_down_shexp.weight",
    }
    assert len(atlas.excluded_tensors) == 8
    assert not is_safe_trunk_tensor("blk.40.attn_q.weight", [64, 64], num_layers=40)
    assert is_safe_trunk_tensor("blk.7.ffn_gate_shexp.weight", [64, 128], num_layers=40)

    lw = compute_cidx_layer_weights(40, contrast_snr=0.95)
    assert len(lw) == 40
    assert pytest.approx(sum(lw) / 40.0, abs=1e-4) == 1.0
    assert lw[23] > lw[0] and lw[23] > lw[38]


def test_gguf_export_canonical_keys_and_anchor_basis_roundtrip(tmp_path: Path) -> None:
    assert map_peft_key_to_gguf("blk.3.ssm_in.weight.lora_a") == "blk.3.ssm_in.weight.lora_a"
    assert map_peft_key_to_gguf("blk.7.ffn_down_shexp.weight.lora_b") == "blk.7.ffn_down_shexp.weight.lora_b"

    rng = np.random.default_rng(99)
    d = 48
    anchors = rng.standard_normal((32, d))
    skills = {"reasoning": rng.standard_normal((16, d)), "coding": rng.standard_normal((16, d))}
    compiler = NullSpaceWSPCompiler(rank_per_specialist=3, max_retention_rank=10)
    bank = compiler.compile(anchors, skills, num_layers=4)

    pack_path = bank.save_anchor_basis(tmp_path / "tert_anchor_pack.npz")
    reloaded = CompiledWSPBank.load_anchor_basis(pack_path)
    assert reloaded.d_model == bank.d_model
    assert reloaded.specialist_names == bank.specialist_names
    assert np.allclose(reloaded.retention_basis, bank.retention_basis, atol=1e-6)
    assert np.allclose(reloaded.specialists["reasoning"].basis, bank.specialists["reasoning"].basis, atol=1e-6)

    atlas = WSPCircuitAtlas.default_transformer_atlas(4, d, hybrid_ssm_stride=2, shared_expert_dim=64)
    out_gguf = tmp_path / "wsp_adapter.gguf"
    compiler.export_gguf(
        reloaded,
        atlas,
        out_gguf,
        architecture="qwen4exp",
        alpha_scale=0.014,
        skill_weights={"reasoning": 1.0, "coding": 0.5},
        dtype="f16",
        ollama_base="tert-35b-a3b:latest",
    )
    assert out_gguf.exists()
    assert (tmp_path / "Modelfile").exists()
    parsed = inspect_gguf_file(out_gguf)
    assert parsed["valid"] is True
    assert parsed["metadata"]["general.architecture"] == "qwen4exp"
    assert parsed["metadata"]["ns_rsi.wsp.enabled"] == "true"
    assert pytest.approx(parsed["metadata"]["ns_rsi.wsp.alpha_scale"], rel=1e-4) == 0.014

    tnames = {t["name"] for t in parsed["tensors"]}
    assert "blk.0.ssm_in.weight.lora_a" in tnames
    assert "blk.1.attn_q.weight.lora_b" in tnames
    assert "blk.3.ffn_down_shexp.weight.lora_a" in tnames
    assert all(not n.startswith("ns_rsi.") for n in tnames)


def test_warm_start_peft_lora_preserves_zero_anchor_perturbation() -> None:
    class _ToyLoRALinear(nn.Module):
        def __init__(self, in_d: int, out_d: int, r: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(out_d, in_d) * 0.05, requires_grad=False)
            self.lora_A = nn.Linear(in_d, r, bias=False)
            self.lora_B = nn.Linear(r, out_d, bias=False)
            nn.init.zeros_(self.lora_B.weight)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.weight.T + self.lora_B(self.lora_A(x))

    class _ToyModel(nn.Module):
        def __init__(self, d: int, r: int) -> None:
            super().__init__()
            self.layers = nn.ModuleList(
                [
                    nn.ModuleDict({"q_proj": _ToyLoRALinear(d, d, r), "up_proj": _ToyLoRALinear(d, d * 2, r)})
                    for _ in range(3)
                ]
            )
            self.nextn_head = _ToyLoRALinear(d, d, r)

    rng = np.random.default_rng(5)
    d = 32
    anchors = rng.standard_normal((24, d))
    skills = {"reasoning": rng.standard_normal((16, d)), "coding": rng.standard_normal((16, d))}
    compiler = NullSpaceWSPCompiler(rank_per_specialist=4, max_retention_rank=8)
    bank = compiler.compile(anchors, skills, num_layers=2)

    model = _ToyModel(d=d, r=8)
    x_anchor = torch.from_numpy(bank.retention_basis.T.astype(np.float32))
    with torch.no_grad():
        base_out = model.layers[0]["q_proj"](x_anchor)

    res = warm_start_peft_lora(model, bank, alpha_scale=0.05, num_layers=2)
    assert res["updated_modules"] == 4
    assert res["skipped_modules"] == 3

    with torch.no_grad():
        wsp_out = model.layers[0]["q_proj"](x_anchor)
        assert float(torch.linalg.norm(wsp_out - base_out).item()) < 1e-5
        x_skill = torch.from_numpy(bank.specialists["reasoning"].basis.astype(np.float32))
        delta_skill = model.layers[0]["q_proj"](x_skill) - (x_skill @ model.layers[0]["q_proj"].weight.T)
        assert float(torch.linalg.norm(delta_skill).item()) > 1e-3


def test_alpha_tournament_gate_blocks_forgetting_and_promotes_best() -> None:
    cands = [
        AlphaSweepCandidate(alpha=0.008, skill_score=0.72, retention_score=0.90, retention_leak=1e-7),
        AlphaSweepCandidate(alpha=0.014, skill_score=0.76, retention_score=0.895, retention_leak=2e-7),
        AlphaSweepCandidate(alpha=0.040, skill_score=0.84, retention_score=0.85, retention_leak=1e-7),
        AlphaSweepCandidate(alpha=0.025, skill_score=0.82, retention_score=0.90, retention_leak=5e-3),
    ]
    res = select_best_alpha(cands, base_skill_score=0.70, base_retention_score=0.90)
    assert res.promoted is True
    assert res.best_alpha == 0.014
    assert pytest.approx(res.skill_delta, abs=1e-6) == 0.06

    flat = [AlphaSweepCandidate(alpha=0.01, skill_score=0.701, retention_score=0.90, retention_leak=1e-7)]
    res_flat = select_best_alpha(flat, base_skill_score=0.70, base_retention_score=0.90, min_skill_gain=0.01)
    assert res_flat.promoted is False
    assert res_flat.best_alpha == 0.0


def test_wsp_cli_demo_and_compile(tmp_path: Path) -> None:
    demo_gguf = tmp_path / "demo.gguf"
    demo_basis = tmp_path / "demo_basis.npz"
    rc = wsp_cli_main(["demo", "--out", str(demo_gguf), "--save-basis", str(demo_basis), "--d-model", "32", "--layers", "2", "--rank", "2"])
    assert rc == 0
    assert demo_gguf.exists() and demo_basis.exists()
    assert inspect_gguf_file(demo_gguf)["valid"] is True

    rng = np.random.default_rng(3)
    anchors_p = tmp_path / "anchors.npy"
    skills_p = tmp_path / "skills.npz"
    out_p = tmp_path / "compiled.gguf"
    np.save(anchors_p, rng.standard_normal((24, 32)).astype(np.float32))
    np.savez(skills_p, reasoning=rng.standard_normal((16, 32)).astype(np.float32), sycophancy=rng.standard_normal((16, 32)).astype(np.float32))
    rc2 = wsp_cli_main(
        [
            "compile",
            "--anchors",
            str(anchors_p),
            "--skills",
            str(skills_p),
            "--out",
            str(out_p),
            "--layers",
            "2",
            "--rank",
            "3",
            "--weights",
            "reasoning=1.0,sycophancy=-0.5",
        ]
    )
    assert rc2 == 0
    assert inspect_gguf_file(out_p)["valid"] is True
    assert ns_rsi.__version__ == "0.6.0"


def test_pure_numpy_import_without_torch() -> None:
    """Ensure `import ns_rsi` and `ns_rsi.wsp` succeed cleanly even if PyTorch is absent."""
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import ns_rsi; "
        "from ns_rsi import NullSpaceWSPCompiler, WSPCircuitAtlas; "
        "assert ns_rsi.__version__ == '0.6.0'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Pure-NumPy import failed: {proc.stderr}"
