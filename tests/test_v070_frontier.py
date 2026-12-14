"""Comprehensive tests for NS-RSI v0.7.0 Frontier Consumer-GPU Modules.

Covers:
  1. OASIS + DCE + SRCL + VOPD Verified On-Policy Self-Distillation (`ns_rsi/self_distill.py`)
  2. SLR-Merge Activation-Space Gram LoRA Merger + GGUF v3 Round-Trip + CLI (`ns_rsi/slr_merge.py`, `ns_rsi/gguf_export.py`)
  3. Soft-MTP Straight-Through KL Gradient Recovery & Two-Stage Frozen-Backbone Alignment (`ns_rsi/mtp_align.py`)
  4. MoE-Sieve Hot-Expert Profiler & `gguf_trunk_only` Safeguard (`ns_rsi/moe_sieve.py`)
  5. R^3-LoRA Continual Rank-1 Direction Retention, Reallocation & Reactivation (`ns_rsi/r3_budget.py`)
  6. Pure-NumPy Core Importability without PyTorch.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import ns_rsi
from ns_rsi.gguf_export import (
    export_lora_to_gguf,
    inspect_gguf_file,
    map_peft_key_to_gguf,
    read_gguf_lora_tensors,
)
from ns_rsi.moe_sieve import (
    MoESieveProfiler,
    build_moe_sieve_target_regex,
    select_hot_experts_from_counts,
)
from ns_rsi.mtp_align import (
    MTPAlignConfig,
    TwoStageMTPAligner,
    compute_expected_block_efficiency,
    compute_soft_mtp_loss,
    freeze_backbone_unfreeze_mtp,
    measure_mtp_acceptance_rate,
    soft_mtp_ce_gradient_hook,
)
from ns_rsi.r3_budget import R3LoRABudgetManager
from ns_rsi.self_distill import (
    DynamicCoEvolutionTeacher,
    OASISDCEDistiller,
    RolloutCandidate,
    SelfDistillConfig,
    compute_clipped_kl_loss,
    compute_srcl_concise_loss,
    compute_vopd_loss,
    format_privileged_teacher_prompt,
    select_oasis_shortest_verified_scaffold,
)
from ns_rsi.slr_merge import (
    collect_layer_input_grams,
    main as slr_merge_cli_main,
    slr_merge_adapters,
    slr_merge_gguf_files,
    slr_merge_layer_pair,
)


# ---------------------------------------------------------------------------
# 1. OASIS + DCE + SRCL + VOPD Verified On-Policy Self-Distillation
# ---------------------------------------------------------------------------


def test_oasis_scaffold_selection_and_unsafe_forward_kl_guard() -> None:
    # Guard against arXiv:2611.38946: unverified forward-KL must raise ValueError.
    with pytest.raises(ValueError, match="2611.38946"):
        SelfDistillConfig(kl_direction="forward_clipped", require_verified_scaffold=False)

    # Safe configs succeed
    cfg_rev = SelfDistillConfig(kl_direction="reverse", require_verified_scaffold=True)
    cfg_fwd = SelfDistillConfig(kl_direction="forward_clipped", require_verified_scaffold=True)
    assert cfg_rev.kl_direction == "reverse"
    assert cfg_fwd.require_verified_scaffold is True

    # Zero verified candidates -> returns None (masked out) when require_verified=True
    unverified_only = [
        RolloutCandidate(prompt="2+2?", response="5", verified=False, token_length=4),
        RolloutCandidate(prompt="2+2?", response="6", verified=False, token_length=3),
    ]
    assert select_oasis_shortest_verified_scaffold("p0", unverified_only, require_verified=True) is None

    # Picks shortest verified scaffold and uses a distinct verified attempt as teacher context
    mixed = [
        RolloutCandidate(prompt="p", response="wrong_short", verified=False, token_length=5, think_tokens=2),
        RolloutCandidate(prompt="p", response="verified_long_reasoning", verified=True, token_length=42, think_tokens=30),
        RolloutCandidate(prompt="p", response="verified_concise", verified=True, token_length=14, think_tokens=6),
        RolloutCandidate(prompt="p", response="verified_medium", verified=True, token_length=25, think_tokens=15),
    ]
    sel = select_oasis_shortest_verified_scaffold("p1", mixed, require_verified=True)
    assert sel is not None
    assert sel.scaffold.response == "verified_concise"
    assert sel.teacher_reference_text == "verified_medium"
    assert sel.teacher_reference_text != sel.scaffold.response
    assert sel.n_candidates == 4 and sel.n_verified == 3
    assert sel.shortest_rewrite is sel.scaffold

    # Privileged prompt formatting includes reference clearly
    priv = format_privileged_teacher_prompt("Solve x^2=4", sel.teacher_reference_text)
    assert "Verified Reference Solution" in priv and "verified_medium" in priv


def test_self_distill_losses_stop_grad_and_dce_teacher() -> None:
    torch.manual_seed(7)
    s_logits = torch.randn(2, 6, 17, requires_grad=True)
    t_logits = torch.randn(2, 6, 17, requires_grad=True)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 0]], dtype=torch.float32)

    # Reverse KL flows grad to student ONLY (strict stop-grad on teacher)
    loss_kl, stats_kl = compute_clipped_kl_loss(s_logits, t_logits, mask, direction="reverse")
    loss_kl.backward()
    assert s_logits.grad is not None and float(s_logits.grad.abs().sum()) > 0.0
    assert t_logits.grad is None
    assert stats_kl["active_tokens"] == 8.0

    # VOPD + SRCL orchestrator
    s_logits2 = torch.randn(2, 6, 17, requires_grad=True)
    t_logits2 = torch.randn(2, 6, 17, requires_grad=True)
    adv = torch.tensor([1.0, -0.5])
    srcl_logits = torch.randn(2, 4, 17, requires_grad=True)
    srcl_targets = torch.randint(0, 17, (2, 4))
    srcl_mask = torch.ones(2, 4)
    comp = torch.tensor([1.6, 1.2])

    distiller = OASISDCEDistiller(SelfDistillConfig(srcl_weight=0.3, vopd_beta=0.5))
    total_loss, m = distiller.compute_step_loss(
        s_logits2,
        t_logits2,
        mask,
        verifier_advantage=adv,
        srcl_student_logits=srcl_logits,
        srcl_target_ids=srcl_targets,
        srcl_mask=srcl_mask,
        srcl_compression_ratios=comp,
    )
    total_loss.backward()
    assert s_logits2.grad is not None and srcl_logits.grad is not None
    assert t_logits2.grad is None
    assert "vopd_total_loss" in m and "srcl_loss" in m and len(distiller.history) == 1

    # Direct VOPD & SRCL check: positive advantage lowers loss on teacher-aligned logits
    s_aligned = t_logits.detach().clone().requires_grad_(True)
    loss_aligned, _ = compute_vopd_loss(s_aligned, t_logits.detach(), mask, torch.tensor([1.0, 1.0]))
    assert torch.isfinite(loss_aligned)
    loss_srcl, sm = compute_srcl_concise_loss(srcl_logits.detach().requires_grad_(True), srcl_targets, srcl_mask)
    assert float(loss_srcl.detach()) > 0.0 and sm["srcl_tokens"] == 8.0

    # DynamicCoEvolutionTeacher: zero duplicate base weights, isolates round-k LoRA snapshot
    class TinyLoRAModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = nn.Linear(8, 8, bias=False)
            self.lora_A = nn.Parameter(torch.randn(2, 8) * 0.1)
            self.lora_B = nn.Parameter(torch.randn(8, 2) * 0.1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x) + (x @ self.lora_A.T) @ self.lora_B.T

    model = TinyLoRAModel()
    x = torch.randn(3, 8)
    teacher = DynamicCoEvolutionTeacher(model, snapshot_lora_only=True)
    t_out_r1 = teacher.forward_teacher_logits(lambda m: m(x))
    assert not t_out_r1.requires_grad

    # Mutate student LoRA; teacher output must remain pinned to round-1 snapshot until sync
    with torch.no_grad():
        model.lora_B.add_(2.0)
    s_out_mut = model(x).detach()
    t_out_still_r1 = teacher.forward_teacher_logits(lambda m: m(x))
    assert torch.allclose(t_out_r1, t_out_still_r1, atol=1e-6)
    assert not torch.allclose(s_out_mut, t_out_still_r1, atol=1e-3)
    # Student weights must be intact after teacher eval swap-back
    assert torch.allclose(model(x).detach(), s_out_mut, atol=1e-6)

    # Sync promotes student -> round-2 teacher
    assert teacher.sync_from_student() == 2
    t_out_r2 = teacher.forward_teacher_logits(lambda m: m(x))
    assert torch.allclose(t_out_r2, s_out_mut, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. SLR-Merge Activation-Space Gram Merger + GGUF v3 Round-Trip + Qwen4 GDN
# ---------------------------------------------------------------------------


def test_slr_merge_beats_weight_svd_lossless_rank_and_nullspace_leak() -> None:
    rng = np.random.default_rng(42)
    d_in, d_out = 32, 24

    # Construct highly anisotropic calibration activations (strong signal in first 6 dims)
    scales = np.array([10.0] * 6 + [0.05] * (d_in - 6), dtype=np.float64)
    X_cal = rng.normal(size=(256, d_in)) * scales[None, :]
    G = (X_cal.T @ X_cal) / X_cal.shape[0]

    # Two LoRA adapters of rank 4 each -> sum rank = 8
    A1 = rng.normal(size=(4, d_in))
    B1 = rng.normal(size=(d_out, 4))
    A2 = rng.normal(size=(4, d_in))
    B2 = rng.normal(size=(d_out, 4))
    W_true = 1.0 * (B1 @ A1) + 0.8 * (B2 @ A2)

    # (a) Exact lossless merge when target_rank >= sum(r_i)
    A_exact, B_exact, m_exact = slr_merge_layer_pair(
        [(A1, B1, 1.0), (A2, B2, 0.8)], target_rank=8, input_gram=G
    )
    assert m_exact["activation_rel_err"] < 1e-12
    assert m_exact["weight_rel_err"] < 1e-11
    assert np.allclose(B_exact @ A_exact, W_true, atol=1e-10)

    # (b) Under rank compression (target_rank=4 < 8), SLR-Merge strictly beats weight-space SVD
    # on true calibration output distortion ||(W_true - W_hat) X_cal^T||_F
    A_slr, B_slr, _ = slr_merge_layer_pair(
        [(A1, B1, 1.0), (A2, B2, 0.8)], target_rank=4, input_gram=G
    )
    A_wt, B_wt, _ = slr_merge_layer_pair(
        [(A1, B1, 1.0), (A2, B2, 0.8)], target_rank=4, input_gram=None
    )
    err_slr = float(np.linalg.norm((W_true - B_slr @ A_slr) @ X_cal.T))
    err_wt = float(np.linalg.norm((W_true - B_wt @ A_wt) @ X_cal.T))
    assert err_slr < err_wt * 0.75

    # (c) Float64 null-space retention projection guarantees < 1e-13 retention leak
    U_ret, _ = np.linalg.qr(rng.normal(size=(d_in, 6)), mode="reduced")
    A_proj, B_proj, m_proj = slr_merge_layer_pair(
        [(A1, B1, 1.0), (A2, B2, 0.8)], target_rank=6, input_gram=G, u_ret=U_ret
    )
    assert m_proj["retention_leak"] < 1e-13
    assert float(np.linalg.norm((B_proj @ A_proj) @ U_ret)) < 1e-12


def test_gguf_v3_reader_qwen4_gdn_keys_and_slr_merge_cli(tmp_path: Path) -> None:
    # Qwen4 GDN key mappings
    assert (
        map_peft_key_to_gguf("base_model.model.model.layers.3.linear_attn.in_proj_qkv.lora_A.default.weight")
        == "blk.3.attn_qkv.weight.lora_a"
    )
    assert (
        map_peft_key_to_gguf("base_model.model.model.layers.3.linear_attn.in_proj_z.lora_B.default.weight")
        == "blk.3.attn_qkv_gate.weight.lora_b"
    )
    assert (
        map_peft_key_to_gguf("base_model.model.model.layers.3.linear_attn.out_proj.lora_A.weight")
        == "blk.3.ssm_out.weight.lora_a"
    )

    rng = np.random.default_rng(123)
    d = 16
    a1 = {
        "blk.0.attn_qkv.weight.lora_a": rng.normal(size=(4, d)).astype(np.float32),
        "blk.0.attn_qkv.weight.lora_b": rng.normal(size=(d, 4)).astype(np.float32),
        "blk.0.ffn_down_shexp.weight.lora_a": rng.normal(size=(4, d)).astype(np.float32),
        "blk.0.ffn_down_shexp.weight.lora_b": rng.normal(size=(d, 4)).astype(np.float32),
    }
    a2 = {
        "blk.0.attn_qkv.weight.lora_a": rng.normal(size=(4, d)).astype(np.float32),
        "blk.0.attn_qkv.weight.lora_b": rng.normal(size=(d, 4)).astype(np.float32),
        "blk.0.ffn_down_shexp.weight.lora_a": rng.normal(size=(4, d)).astype(np.float32),
        "blk.0.ffn_down_shexp.weight.lora_b": rng.normal(size=(d, 4)).astype(np.float32),
    }

    p1 = tmp_path / "spec1.lora.gguf"
    p2 = tmp_path / "spec2.lora.gguf"
    export_lora_to_gguf(a1, p1, architecture="qwen4exp", lora_alpha=4.0, dtype="f32")
    export_lora_to_gguf(a2, p2, architecture="qwen4exp", lora_alpha=4.0, dtype="f16")

    # Binary round-trip verification (F32 exact, F16 within float16 precision)
    meta1, read1 = read_gguf_lora_tensors(p1)
    assert meta1["general.architecture"] == "qwen4exp"
    assert np.allclose(read1["blk.0.attn_qkv.weight.lora_a"], a1["blk.0.attn_qkv.weight.lora_a"], atol=1e-7)

    meta2, read2 = read_gguf_lora_tensors(p2)
    assert meta2["adapter.lora.alpha"] == pytest.approx(4.0)
    assert np.allclose(
        read2["blk.0.attn_qkv.weight.lora_b"].astype(np.float32),
        a2["blk.0.attn_qkv.weight.lora_b"],
        atol=1e-2,
    )

    # Live PyTorch Gram collection check
    toy = nn.Sequential(nn.Linear(d, d, bias=False))
    grams = collect_layer_input_grams(toy, [torch.randn(16, d), torch.randn(16, d)])
    assert "0" in grams and grams["0"].shape == (d, d)

    # Save u_ret + grams and invoke CLI `ns-rsi-merge`
    u_ret, _ = np.linalg.qr(rng.normal(size=(d, 4)), mode="reduced")
    u_ret_path = tmp_path / "u_ret.npy"
    np.save(u_ret_path, u_ret)
    grams_path = tmp_path / "grams.npz"
    np.savez(grams_path, **{"blk.0.attn_qkv.weight": grams["0"]})

    merged_out = tmp_path / "merged.lora.gguf"
    rc = slr_merge_cli_main(
        [
            "--lora",
            f"{p1}:1.0",
            "--lora",
            f"{p2}:0.5",
            "--out",
            str(merged_out),
            "--rank",
            "8",
            "--u-ret",
            str(u_ret_path),
            "--grams",
            str(grams_path),
            "--dtype",
            "f32",
        ]
    )
    assert rc == 0 and merged_out.exists()
    info = inspect_gguf_file(merged_out)
    assert info["metadata"]["general.architecture"] == "qwen4exp"
    assert info["metadata"]["ns_rsi.merge_method"] == "slr_merge_v0.7.1"
    assert info["metadata"]["adapter.lora.alpha"] == pytest.approx(8.0)

    _, merged_tensors = read_gguf_lora_tensors(merged_out)
    A_m = merged_tensors["blk.0.attn_qkv.weight.lora_a"].astype(np.float64)
    B_m = merged_tensors["blk.0.attn_qkv.weight.lora_b"].astype(np.float64)
    assert float(np.linalg.norm(A_m @ u_ret)) < 1e-5
    # Default project_output=False preserves output-space expressivity on square layers
    assert float(np.linalg.norm((B_m @ A_m) @ u_ret)) < 1e-5

    # Direct Python helper check
    merged_out2 = tmp_path / "merged2.lora.gguf"
    rep = slr_merge_gguf_files([(p1, 1.0), (p2, 1.0)], merged_out2, target_rank=8, dtype="f32")
    assert rep.merged_layers == 2 and rep.mean_activation_rel_err < 1e-6

    # Adapter-dict helper check
    sd_m, rep_sd = slr_merge_adapters([(a1, 4.0, 1.0), (a2, 4.0, 0.5)], target_rank=8)
    assert len(sd_m) == 4 and rep_sd.merged_layers == 2


# ---------------------------------------------------------------------------
# 3. Soft-MTP KL Gradient Recovery & Two-Stage Frozen-Backbone Alignment
# ---------------------------------------------------------------------------


def test_soft_mtp_gradient_hook_exact_parity_and_two_stage_alignment() -> None:
    torch.manual_seed(19)
    B, T, V = 2, 5, 13
    mtp_base = torch.randn(B, T, V)
    ntp_logits = torch.randn(B, T, V)
    targets = torch.randint(0, V, (B, T))
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.float32)

    # Path A: Explicit Soft-MTP KL loss
    z_kl = mtp_base.clone().requires_grad_(True)
    loss_kl, _ = compute_soft_mtp_loss(z_kl, ntp_logits, mask=mask, temperature=1.0, hard_ce_mix=0.0)
    loss_kl.backward()

    # Path B: Hard-label CE + 1-line straight-through `soft_mtp_ce_gradient_hook`
    z_ce = mtp_base.clone().requires_grad_(True)
    soft_mtp_ce_gradient_hook(z_ce, ntp_logits, targets, mask=mask)
    per_tok_ce = F.cross_entropy(z_ce.reshape(-1, V), targets.reshape(-1), reduction="none").reshape(B, T)
    loss_ce = (per_tok_ce * mask).sum() / mask.sum()
    loss_ce.backward()

    # Machine-precision gradient parity (arXiv:2610.38331 Theorem 1)
    assert z_kl.grad is not None and z_ce.grad is not None
    assert torch.allclose(z_kl.grad, z_ce.grad, atol=1e-5, rtol=1e-5)

    # Two-stage frozen-backbone MTP alignment raises acceptance rate with zero backbone drift
    class ToyBackboneWithMTP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone_proj = nn.Linear(12, 12, bias=False)
            self.lm_head = nn.Linear(12, 16, bias=False)
            self.nextn_mtp_proj = nn.Linear(12, 12, bias=False)
            self.nextn_mtp_head = nn.Linear(12, 16, bias=False)

        def forward(self, x: torch.Tensor):
            h = torch.tanh(self.backbone_proj(x))
            ntp = self.lm_head(h)
            mtp = self.nextn_mtp_head(torch.tanh(self.nextn_mtp_proj(h.detach())))
            return ntp, mtp

    model = ToyBackboneWithMTP()
    backbone_before = model.backbone_proj.weight.detach().clone()
    lm_head_before = model.lm_head.weight.detach().clone()

    x_eval = torch.randn(8, 6, 12)
    with torch.no_grad():
        ntp0, mtp0 = model(x_eval)
    m_before = measure_mtp_acceptance_rate([(mtp0, ntp0, None)], lookahead_k=3)

    aligner = TwoStageMTPAligner(model, MTPAlignConfig(learning_rate=5e-2))
    assert aligner.freeze_report["frozen_tensors"] == 2
    assert aligner.freeze_report["trainable_mtp_tensors"] == 2
    assert not model.backbone_proj.weight.requires_grad
    assert model.nextn_mtp_head.weight.requires_grad

    for _ in range(80):
        ntp_cur, mtp_cur = model(x_eval)
        aligner.align_step(mtp_cur, ntp_cur)

    with torch.no_grad():
        ntp1, mtp1 = model(x_eval)
    m_after = measure_mtp_acceptance_rate([(mtp1, ntp1, None)], lookahead_k=3)

    # Backbone untouched, acceptance & block efficiency surged, KL dropped
    assert torch.equal(model.backbone_proj.weight.detach(), backbone_before)
    assert torch.equal(model.lm_head.weight.detach(), lm_head_before)
    assert m_after.top1_acceptance_rate > m_before.top1_acceptance_rate + 0.35
    assert m_after.mean_kl_to_ntp < m_before.mean_kl_to_ntp * 0.25
    assert compute_expected_block_efficiency(0.9, lookahead_k=3) == pytest.approx(1 + 0.9 + 0.81 + 0.729)

    # Missing MTP modules raises clear ValueError
    with pytest.raises(ValueError, match="No MTP parameters"):
        freeze_backbone_unfreeze_mtp(nn.Linear(4, 4))


# ---------------------------------------------------------------------------
# 4. MoE-Sieve Hot-Expert Profiler & `gguf_trunk_only` Safeguard
# ---------------------------------------------------------------------------


def test_moe_sieve_hot_expert_profiling_and_gguf_trunk_safeguard() -> None:
    hot, cov = select_hot_experts_from_counts([1, 2, 100, 90, 3, 4, 0, 5], top_fraction=0.25)
    assert hot == [2, 3]
    assert cov > 0.90

    class ToyMoELayer(nn.Module):
        def __init__(self, hot_ids: List[int]) -> None:
            super().__init__()
            self.mlp = nn.Module()
            gate = nn.Linear(8, 16, bias=True)
            with torch.no_grad():
                gate.weight.zero_()
                gate.bias.fill_(-5.0)
                for idx in hot_ids:
                    gate.bias[idx] = 5.0
            self.mlp.gate = gate

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp.gate(x)

    class ToyMoEModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([ToyMoELayer([1, 4, 7, 12]), ToyMoELayer([0, 3, 9, 15])])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = None
            for layer in self.layers:
                out = layer(x)
            return out

    model = ToyMoEModel()
    profiler = MoESieveProfiler(top_fraction=0.25, top_k_route=4)
    profile = profiler.profile(model, [torch.randn(10, 8), torch.randn(10, 8)])

    assert len(profile.layers) == 2
    assert profile.layers[0].hot_experts == [1, 4, 7, 12]
    assert profile.layers[1].hot_experts == [0, 3, 9, 15]
    assert profile.mean_hot_coverage == pytest.approx(1.0)
    assert profile.expert_param_reduction_pct == pytest.approx(75.0)

    # Full MoE-Sieve regex matches hot experts + trunk, rejects cold experts & nextn/mtp
    rx_full = re.compile(build_moe_sieve_target_regex(profile, gguf_trunk_only=False))
    assert rx_full.match("model.layers.0.mlp.experts.4.gate_proj")
    assert rx_full.match("model.layers.1.mlp.experts.15.down_proj")
    assert rx_full.match("model.layers.0.linear_attn.in_proj_qkv")
    assert rx_full.match("model.layers.0.mlp.shared_expert.up_proj")
    assert not rx_full.match("model.layers.0.mlp.experts.2.gate_proj")  # cold expert excluded
    assert not rx_full.match("model.layers.40.nextn.self_attn.q_proj")  # MTP excluded

    # GGUF 3D-packed safeguard: excludes ALL routed experts, keeps lossless 2D trunk
    rx_gguf = re.compile(build_moe_sieve_target_regex(profile, gguf_trunk_only=True))
    assert rx_gguf.match("model.layers.0.self_attn.q_proj")
    assert rx_gguf.match("model.layers.0.linear_attn.in_proj_z")
    assert rx_gguf.match("model.layers.0.mlp.shared_expert.down_proj")
    assert not rx_gguf.match("model.layers.0.mlp.experts.4.gate_proj")
    assert not rx_gguf.match("model.layers.40.mtp.self_attn.q_proj")


# ---------------------------------------------------------------------------
# 5. R^3-LoRA Continual Rank-1 Direction Retention, Reallocation & Reactivation
# ---------------------------------------------------------------------------


def test_r3_lora_retention_reallocation_dormancy_and_reactivation() -> None:
    mgr = R3LoRABudgetManager(
        {"blk.0": 4, "blk.1": 4, "blk.2": 4},
        total_active_budget=6,
        retain_fraction=0.34,  # retains top 2 historically important slots
        history_decay=0.85,
        dormant_expiry_cycles=3,
    )

    # Cycle 1: blk.0 slots 0,1 are super important; blk.2 gets low energy
    mgr.record_cycle_importance(
        {
            "blk.0": [10.0, 9.0, 0.1, 0.1],
            "blk.1": [1.0, 1.0, 0.1, 0.1],
            "blk.2": [0.1, 0.1, 0.0, 0.0],
        }
    )
    plan1 = mgr.allocate_budget(
        {
            "blk.0": [0.2, 0.2, 0.1, 0.1],
            "blk.1": [0.1, 0.1, 0.1, 0.1],
            "blk.2": [5.0, 4.5, 4.0, 3.5],  # new task strongly needs blk.2
        },
        module_evidence={"blk.0": 0.2, "blk.1": 0.2, "blk.2": 1.0},
    )
    assert sum(plan1.layer_rank_counts.values()) == 6
    # Historically critical blk.0 [0, 1] are retained
    assert plan1.retained_per_layer["blk.0"] == [0, 1]
    # Remaining 4 slots globally reallocated to high-sensitivity blk.2
    assert plan1.active_per_layer["blk.2"] == [0, 1, 2, 3]
    assert plan1.active_per_layer["blk.1"] == []

    # Cycle 2: Previously inactive blk.1 slots spike in sensitivity -> must reactivate!
    plan2 = mgr.allocate_budget(
        {
            "blk.0": [0.0, 0.0, 0.0, 0.0],
            "blk.1": [8.0, 7.0, 6.0, 0.0],
            "blk.2": [1.0, 0.0, 0.0, 0.0],
        }
    )
    assert ("blk.1", 0) in plan2.reactivated_slots
    assert ("blk.1", 1) in plan2.reactivated_slots
    assert ("blk.1", 2) in plan2.reactivated_slots
    assert mgr.slots["blk.1"][0].reactivation_count == 1

    # Dormant expiry: keep blk.0 slots dormant for >= 3 cycles -> history decays & unlocks
    for _ in range(4):
        mgr.record_cycle_importance({"blk.0": [0.0, 0.0, 0.0, 0.0], "blk.1": [5.0, 5.0, 5.0, 0.0]})
    assert mgr.slots["blk.0"][0].cycles_dormant >= 3
    assert mgr.slots["blk.0"][0].retained is False

    # Static factor masking helper preserves tensor shapes cleanly
    A = np.ones((4, 8), dtype=np.float64)
    B = np.ones((8, 4), dtype=np.float64)
    A_m, B_m = R3LoRABudgetManager.apply_plan_to_lora_factors(A, B, [0, 2])
    assert A_m.shape == (4, 8) and B_m.shape == (8, 4)
    assert np.all(A_m[[1, 3], :] == 0.0) and np.all(B_m[:, [1, 3]] == 0.0)
    assert np.all(A_m[[0, 2], :] == 1.0)


# ---------------------------------------------------------------------------
# 6. Version & Pure-NumPy Core Importability Check
# ---------------------------------------------------------------------------


def test_v070_version_and_pure_numpy_imports() -> None:
    assert ns_rsi.__version__ == "0.7.1"
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import ns_rsi; "
        "from ns_rsi import slr_merge_layer_pair, R3LoRABudgetManager, read_gguf_lora_tensors; "
        "assert ns_rsi.__version__ == '0.7.1'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Pure-NumPy import failed: {res.stderr}"


# ---------------------------------------------------------------------------
# 7. v0.7.1 Audit Regression Tests (All 4 Live-GPU Bugs Fixed)
# ---------------------------------------------------------------------------


def test_v071_r3_reactivation_breaks_saddle_point_in_nullspace_and_folds_inactive() -> None:
    rng = np.random.default_rng(71)
    d_in, d_out, rank = 24, 16, 6
    A = rng.normal(size=(rank, d_in))
    B = rng.normal(size=(d_out, rank))
    U_ret, _ = np.linalg.qr(rng.normal(size=(d_in, 5)), mode="reduced")

    W_full = B @ A
    delta_folded, A_kept, B_kept = R3LoRABudgetManager.fold_inactive_slots_to_delta(A, B, [0, 1], scale=1.0)
    assert np.allclose(delta_folded + B_kept @ A_kept, W_full, atol=1e-12)
    assert np.all(A_kept[2:, :] == 0.0) and np.all(B_kept[:, 2:] == 0.0)

    A_pres, B_pres = R3LoRABudgetManager.apply_plan_to_lora_factors(
        A, B, [0, 1], zero_inactive=False, auto_reinit_zero_active=False
    )
    assert np.allclose(B_pres @ A_pres, W_full, atol=1e-12)

    A_react, B_react = R3LoRABudgetManager.apply_plan_to_lora_factors(
        A_kept,
        B_kept,
        active_indices=[0, 1, 2, 3],
        reactivated_indices=[2, 3],
        u_ret=U_ret,
        rng=np.random.default_rng(99),
    )
    assert float(np.linalg.norm(A_react[2, :])) > 0.1
    assert float(np.linalg.norm(A_react[3, :])) > 0.1
    assert np.all(B_react[:, [2, 3]] == 0.0)
    assert np.allclose(B_react @ A_react, B_kept @ A_kept, atol=1e-12)
    assert float(np.linalg.norm(A_react[[2, 3], :] @ U_ret)) < 1e-13

    A_t = torch.tensor(A_react, dtype=torch.float32, requires_grad=True)
    B_t = torch.tensor(B_react, dtype=torch.float32, requires_grad=True)
    x = torch.randn(4, d_in)
    y = (x @ A_t.T) @ B_t.T
    loss = (y ** 2).sum()
    loss.backward()
    assert B_t.grad is not None
    assert float(B_t.grad[:, 2].norm()) > 1e-4
    assert float(B_t.grad[:, 3].norm()) > 1e-4


def test_v071_vopd_large_vocab_stability_no_blowup_or_mode_collapse() -> None:
    torch.manual_seed(71)
    V = 50000
    s_logits = torch.full((1, 2, V), -12.0)
    s_logits[..., :10] = torch.tensor([2.5, 2.0, 1.5, 1.0, 0.5, 0.2, 0.0, -0.5, -1.0, -1.5])
    t_logits = torch.full((1, 2, V), -12.0)
    t_logits[..., 1:11] = torch.tensor([2.8, 2.1, 1.4, 0.9, 0.6, 0.3, 0.0, -0.4, -0.8, -1.2])
    s_logits[..., 49999] = -18.0
    t_logits[..., 49999] = -6.0

    s_param = s_logits.clone().requires_grad_(True)
    mask = torch.ones(1, 2)
    adv = torch.tensor([3.0])
    opt = torch.optim.Adam([s_param], lr=0.1)

    for _ in range(15):
        opt.zero_grad()
        loss, stats = compute_vopd_loss(s_param, t_logits, mask, adv, beta=0.8, clip_kappa=10.0)
        assert torch.isfinite(loss) and float(loss.detach()) >= 0.0
        loss.backward()
        assert s_param.grad is not None and torch.isfinite(s_param.grad).all()
        assert float(s_param.grad[..., 49999].abs().max()) < 1e-2
        opt.step()

    probs_after = F.softmax(s_param.detach(), dim=-1)
    assert float(probs_after[..., 49999].max()) < 1e-2
    assert float(probs_after[..., :11].sum(dim=-1).mean()) > 0.95
    assert "vopd_mean_eta" in stats


def test_v071_slr_merge_joint_nullspace_honest_metrics_square_layer_and_rslora() -> None:
    rng = np.random.default_rng(71)
    d = 24
    scales = np.array([8.0] * 6 + [0.1] * (d - 6), dtype=np.float64)
    X_cal = rng.normal(size=(200, d)) * scales[None, :]
    G = (X_cal.T @ X_cal) / X_cal.shape[0]
    U_ret, _ = np.linalg.qr(rng.normal(size=(d, 4)), mode="reduced")

    A1 = rng.normal(size=(16, d))
    B1 = rng.normal(size=(d, 16))
    A2 = rng.normal(size=(8, d))
    B2 = rng.normal(size=(d, 8))
    W_true = B1 @ A1 + 0.5 * (B2 @ A2)

    A_m, B_m, m = slr_merge_layer_pair(
        [(A1, B1, 1.0), (A2, B2, 0.5)],
        target_rank=8,
        input_gram=G,
        u_ret=U_ret,
        project_output=False,
    )
    W_hat = B_m @ A_m
    G_reg = 0.5 * (G + G.T) + max(1e-6 * max(float(np.trace(G)) / d, 1.0), 1e-10) * np.eye(d)
    ev, ec = np.linalg.eigh(G_reg)
    G_sqrt = (ec * np.sqrt(ev)[None, :]) @ ec.T
    true_wt_err = float(np.linalg.norm(W_true - W_hat) / np.linalg.norm(W_true))
    true_act_err = float(np.linalg.norm((W_true - W_hat) @ G_sqrt) / np.linalg.norm(W_true @ G_sqrt))
    assert m["weight_rel_err"] == pytest.approx(true_wt_err, rel=1e-6, abs=1e-8)
    assert m["activation_rel_err"] == pytest.approx(true_act_err, rel=1e-6, abs=1e-8)
    assert m["retention_leak"] < 1e-13
    assert float(np.linalg.norm(W_hat @ U_ret)) < 1e-11
    assert float(np.linalg.norm(U_ret.T @ B_m)) > 1e-2

    A_po, B_po, m_po = slr_merge_layer_pair(
        [(A1, B1, 1.0), (A2, B2, 0.5)],
        target_rank=8,
        input_gram=G,
        u_ret=U_ret,
        project_output=True,
    )
    assert m_po["retention_leak"] < 1e-13
    assert float(np.linalg.norm(U_ret.T @ B_po)) < 1e-11

    sd_rs = {"blk.0.attn_q.weight.lora_a": A1, "blk.0.attn_q.weight.lora_b": B1}
    merged_rs, _ = slr_merge_adapters([(sd_rs, 32.0, 1.0)], target_rank=16, use_rslora=True)
    merged_std, _ = slr_merge_adapters([(sd_rs, 32.0, 1.0)], target_rank=16, use_rslora=False)
    W_rs = merged_rs["blk.0.attn_q.weight.lora_b"].astype(np.float64) @ merged_rs["blk.0.attn_q.weight.lora_a"].astype(np.float64)
    W_std = merged_std["blk.0.attn_q.weight.lora_b"].astype(np.float64) @ merged_std["blk.0.attn_q.weight.lora_a"].astype(np.float64)
    assert np.allclose(W_rs, (32.0 / 4.0) * (B1 @ A1), atol=1e-4)
    assert np.allclose(W_std, (32.0 / 16.0) * (B1 @ A1), atol=1e-4)
    assert np.allclose(W_rs, 4.0 * W_std, atol=1e-4)


def test_v071_soft_mtp_hook_ignore_index_minus_100_and_zero_one_hot() -> None:
    import inspect
    from ns_rsi import mtp_align

    src = inspect.getsource(mtp_align.soft_mtp_ce_gradient_hook)
    assert "scatter_add_" in src and "one_hot" not in src

    torch.manual_seed(71)
    B, T, V = 2, 6, 19
    mtp_base = torch.randn(B, T, V)
    ntp_logits = torch.randn(B, T, V)
    targets = torch.randint(1, V, (B, T))
    targets[0, :2] = -100
    targets[1, 4:] = -100

    z_kl = mtp_base.clone().requires_grad_(True)
    loss_kl, stats_kl = compute_soft_mtp_loss(
        z_kl, ntp_logits, mask=None, target_ids=targets, temperature=1.0, hard_ce_mix=0.0, ignore_index=-100
    )
    loss_kl.backward()
    assert stats_kl["active_tokens"] == 8.0

    z_ce = mtp_base.clone().requires_grad_(True)
    soft_mtp_ce_gradient_hook(z_ce, ntp_logits, targets, mask=None, ignore_index=-100)
    loss_ce = F.cross_entropy(z_ce.reshape(-1, V), targets.reshape(-1), ignore_index=-100)
    loss_ce.backward()

    assert z_kl.grad is not None and z_ce.grad is not None
    assert torch.allclose(z_kl.grad, z_ce.grad, atol=1e-5, rtol=1e-5)
    assert torch.all(z_ce.grad[0, :2, :] == 0.0)
    assert torch.all(z_ce.grad[1, 4:, :] == 0.0)
