"""Comprehensive unit, adversarial, and integration test suite for NS-RSI v0.3.0 ("Apex").

Covers:
  - DynamicSpectralBudget & Roy-Vetterli compute_effective_rank
  - AnchorKLRegularizer (Dual-Space CPU-anchored top-K Forward-KL trust region)
  - VerificationAdvantageWeighter (GRPO-Lite inverse-difficulty x diversity weighting)
  - NSRSIv2Engine v0.3 integration (spectral_budget + kl_regularizer)
  - End-to-end crash-safe `--resume` recovery in closed-loop benchmark
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import ns_rsi
from ns_rsi import (
    AnchorKLRegularizer,
    DynamicSpectralBudget,
    FrequentDirectionsHookManager,
    FrequentDirectionsNullSpace,
    NSRSIv2Engine,
    TriGateMetrics,
    TriGateRSIController,
    VerificationAdvantageWeighter,
    compute_effective_rank,
)


# ---------------------------------------------------------------------------
# 1. Roy-Vetterli Effective Rank & DynamicSpectralBudget
# ---------------------------------------------------------------------------


def test_effective_rank_rank1_and_isotropic() -> None:
    assert abs(compute_effective_rank(np.array([5.0, 0.0, 0.0])) - 1.0) < 1e-9
    assert abs(compute_effective_rank(np.ones(8)) - 8.0) < 1e-9
    assert compute_effective_rank(np.array([])) == 0.0
    assert compute_effective_rank(np.zeros(5)) == 0.0


def test_effective_rank_scale_invariant() -> None:
    sv = np.array([10.0, 5.0, 2.0, 0.5])
    r1 = compute_effective_rank(sv)
    r2 = compute_effective_rank(sv * 37.5)
    assert abs(r1 - r2) < 1e-9
    assert 1.0 < r1 < 4.0


def test_dynamic_spectral_budget_allocates_proportionally_across_layers() -> None:
    rng = np.random.RandomState(7)
    d = 64
    # Layer A: sharp rank-3 spectrum
    fd_low = FrequentDirectionsNullSpace(sketch_rank=32, energy_threshold=0.999)
    X_low = rng.randn(80, 3) @ rng.randn(3, d)
    fd_low.fold_activations(X_low.astype(np.float32), generation=0, label='low')

    # Layer B: flat rank-24 spectrum
    fd_high = FrequentDirectionsNullSpace(sketch_rank=32, energy_threshold=0.999)
    X_high = rng.randn(80, 24) @ rng.randn(24, d)
    fd_high.fold_activations(X_high.astype(np.float32), generation=0, label='high')

    budget = DynamicSpectralBudget(mean_target_rank=16, min_rank=4, max_subspace_ratio=0.70, base_ridge_ratio=0.02)
    profs = budget.allocate({"low_layer": fd_low, "high_layer": fd_high}, apply_in_place=True)

    assert profs["high_layer"].effective_rank > profs["low_layer"].effective_rank * 4.0
    assert profs["high_layer"].allocated_rank > profs["low_layer"].allocated_rank
    assert profs["low_layer"].allocated_rank >= 4
    assert profs["high_layer"].allocated_rank <= int(math.floor(0.70 * d))
    assert fd_high.max_projector_rank == profs["high_layer"].allocated_rank
    assert fd_low.max_projector_rank == profs["low_layer"].allocated_rank
    # Sharper spectrum gets lower ridge than flatter spectrum
    assert profs["low_layer"].suggested_ridge_ratio < profs["high_layer"].suggested_ridge_ratio


def test_dynamic_spectral_budget_enforces_plasticity_ceiling() -> None:
    rng = np.random.RandomState(11)
    d = 32
    fd = FrequentDirectionsNullSpace(sketch_rank=30, energy_threshold=0.999)
    fd.fold_activations(rng.randn(100, d).astype(np.float32), generation=0, label='flood')

    budget = DynamicSpectralBudget(mean_target_rank=28, min_rank=4, max_subspace_ratio=0.50)
    profs = budget.allocate({"layer": fd}, apply_in_place=True)
    assert profs["layer"].allocated_rank <= 16
    assert profs["layer"].free_null_dim >= 16
    summ = budget.summary()
    assert summ["num_layers"] == 1
    assert summ["min_free_plasticity_ratio"] >= 0.50


def test_dynamic_spectral_budget_validation_errors() -> None:
    with pytest.raises(ValueError):
        DynamicSpectralBudget(mean_target_rank=0)
    with pytest.raises(ValueError):
        DynamicSpectralBudget(min_rank=0)
    with pytest.raises(ValueError):
        DynamicSpectralBudget(max_subspace_ratio=0.99)
    with pytest.raises(ValueError):
        DynamicSpectralBudget(base_ridge_ratio=-0.1)


def test_dynamic_spectral_budget_empty_projectors() -> None:
    budget = DynamicSpectralBudget()
    assert budget.allocate({}) == {}
    assert budget.summary() == {"num_layers": 0}


# ---------------------------------------------------------------------------
# 2. Dual-Space AnchorKLRegularizer
# ---------------------------------------------------------------------------


class _TinyLogitNet(nn.Module):
    def __init__(self, d: int = 16, vocab: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(d, vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def test_anchor_kl_zero_at_gen0_and_positive_after_perturbation() -> None:
    torch.manual_seed(0)
    model = _TinyLogitNet(16, 32)
    batches = [torch.randn(4, 16) for _ in range(3)]

    reg = AnchorKLRegularizer(beta=0.1, top_k=10)
    n_cap = reg.capture_gen0_anchors(model, batches)
    assert n_cap == 3
    # Snapshots must live on CPU
    assert reg.snapshots[0].top_log_probs.device.type == "cpu"

    kl0 = reg.kl_loss(model, n_batches=3)
    assert float(kl0.item()) < 1e-6

    # Perturb weights -> KL must become strictly positive and differentiable
    with torch.no_grad():
        model.proj.weight.add_(0.5 * torch.randn_like(model.proj.weight))
    kl1 = reg.kl_loss(model, n_batches=2)
    assert float(kl1.item()) > 1e-3
    kl1.backward()
    assert model.proj.weight.grad is not None
    assert float(model.proj.weight.grad.abs().sum().item()) > 0.0


def test_anchor_kl_beta_zero_returns_zero() -> None:
    model = _TinyLogitNet(8, 16)
    reg = AnchorKLRegularizer(beta=0.0, top_k=8)
    reg.capture_gen0_anchors(model, [torch.randn(2, 8)])
    assert float(reg.kl_loss(model).item()) == 0.0


def test_anchor_kl_invalid_hyperparameters() -> None:
    with pytest.raises(ValueError):
        AnchorKLRegularizer(beta=-0.01)
    with pytest.raises(ValueError):
        AnchorKLRegularizer(top_k=1)
    with pytest.raises(ValueError):
        AnchorKLRegularizer(temperature=0.0)


def test_anchor_kl_integer_token_ids_dict_output() -> None:
    class _ToyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(24, 8)
            self.lm_head = nn.Linear(8, 24)

        def forward(self, input_ids: torch.Tensor) -> dict:
            return {"logits": self.lm_head(self.emb(input_ids))}

    torch.manual_seed(3)
    lm = _ToyLM()
    toks = [torch.randint(0, 24, (1, 6)) for _ in range(2)]
    reg = AnchorKLRegularizer(beta=0.05, top_k=12)
    assert reg.capture_gen0_anchors(lm, toks) == 2
    assert float(reg.kl_loss(lm).item()) < 1e-6


# ---------------------------------------------------------------------------
# 3. GRPO-Lite VerificationAdvantageWeighter
# ---------------------------------------------------------------------------


def test_grpo_lite_inverse_difficulty_and_diversity_weighting() -> None:
    w = VerificationAdvantageWeighter(difficulty_eps=0.15, min_weight=0.25, max_weight=3.0, normalize_mean=True)
    traces = [
        ("t_hard_unique", "sig_hard", 0.25, "p1"),
        ("t_easy_dup1", "sig_dup", 1.00, "p2"),
        ("t_easy_dup2", "sig_dup", 1.00, "p3"),
        ("t_easy_dup3", "sig_dup", 1.00, "p4"),
        ("t_easy_dup4", "sig_dup", 1.00, "p5"),
    ]
    scored = w.score_traces(traces)
    assert len(scored) == 5
    # Mean normalized to 1.0
    assert abs(np.mean([s.weight for s in scored]) - 1.0) < 1e-9
    # Hard unique trace must outweigh trivial duplicated traces substantially
    assert scored[0].weight > scored[1].weight * 2.5
    assert abs(scored[1].weight - scored[2].weight) < 1e-9


def test_grpo_lite_empty_and_validation() -> None:
    w = VerificationAdvantageWeighter()
    assert w.score_traces([]) == []
    with pytest.raises(ValueError):
        VerificationAdvantageWeighter(difficulty_eps=0.0)
    with pytest.raises(ValueError):
        VerificationAdvantageWeighter(min_weight=2.0, max_weight=1.0)


# ---------------------------------------------------------------------------
# 4. NSRSIv2Engine v0.3 End-to-End Integration (Spectral + KL + Folding)
# ---------------------------------------------------------------------------


class _PeftMiniBlock(nn.Module):
    def __init__(self, d: int = 24, r: int = 4) -> None:
        super().__init__()
        self.base_layer = nn.Linear(d, d)
        self.scaling = 2.0
        self.lora_A = nn.Linear(d, r, bias=False)
        self.lora_B = nn.Linear(r, d, bias=False)
        nn.init.zeros_(self.lora_B.weight)
        for p in self.base_layer.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self.lora_B(self.lora_A(x)) * self.scaling


class _PeftMiniNet(nn.Module):
    def __init__(self, d: int = 24) -> None:
        super().__init__()
        self.proj1 = _PeftMiniBlock(d, r=4)
        self.proj2 = _PeftMiniBlock(d, r=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj2(torch.relu(self.proj1(x)))


def test_ns_rsi_v3_engine_integrated_spectral_and_kl(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model = _PeftMiniNet(24)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    hm = FrequentDirectionsHookManager(target_suffixes=("proj1", "proj2"), sketch_rank=16, max_projector_rank=10)
    ctrl = TriGateRSIController(max_delta_nll=0.1, max_retention_drop_pp=2.0)
    sb = DynamicSpectralBudget(mean_target_rank=8, min_rank=3, max_subspace_ratio=0.65, base_ridge_ratio=0.0)
    kl = AnchorKLRegularizer(beta=0.05, top_k=8)

    engine = NSRSIv2Engine(
        model,
        opt,
        hm,
        ctrl,
        spectral_budget=sb,
        kl_regularizer=kl,
        events_jsonl_path=str(tmp_path / "events.jsonl"),
        checkpoint_json_path=str(tmp_path / "ckpt.json"),
    )

    ret_batches = [torch.randn(16, 24) for _ in range(2)]
    base_m = TriGateMetrics(retention_nll=0.5, retention_acc=0.95, skill_acc=0.40, pass_at_k=0.70, unique_solution_ratio=0.80, solution_entropy=1.2)
    init_info = engine.initialize_gen0(ret_batches, base_m)
    assert init_info["kl_anchors_captured"] == 2
    assert "spectral_budget_summary" in init_info
    assert init_info["max_subspace_leakage"] < 1e-6

    skill_x = torch.randn(16, 24)

    def _train(eng: NSRSIv2Engine) -> None:
        eng.optimizer.zero_grad()
        out = eng.model(skill_x)
        loss = out.pow(2).mean() + eng.anchor_kl_loss()
        loss.backward()
        eng.optimizer_step_projected()

    def _eval() -> TriGateMetrics:
        return TriGateMetrics(retention_nll=0.501, retention_acc=0.95, skill_acc=0.55, pass_at_k=0.80, unique_solution_ratio=0.82, solution_entropy=1.18)

    rep = engine.run_generation(1, _train, _eval, verified_skill_batches=[skill_x])
    assert rep.accepted is True
    assert rep.folded_online is True
    assert rep.max_subspace_leakage < 1e-6
    assert rep.spectral_budget_summary is not None
    assert (tmp_path / "ckpt.json").exists()
    assert (tmp_path / "events.jsonl").exists()


# ---------------------------------------------------------------------------
# 5. Version & Export Integrity + Crash-Resumable Benchmark Test
# ---------------------------------------------------------------------------


def test_v030_exports_and_version() -> None:
    assert ns_rsi.__version__ == "0.3.0"
    for sym in (
        "DynamicSpectralBudget",
        "LayerSpectralProfile",
        "compute_effective_rank",
        "AnchorKLRegularizer",
        "AnchorLogitSnapshot",
        "VerificationAdvantageWeighter",
        "WeightedTrace",
    ):
        assert hasattr(ns_rsi, sym), f"Missing v0.3.0 export: {sym}"


def test_closed_loop_bench_crash_resume_recovery(tmp_path: Path) -> None:
    bench_script = Path(__file__).resolve().parents[2] / "bench" / "ns_rsi_v2_closed_loop_bench.py"
    if not bench_script.exists():
        pytest.skip("bench script not co-located in isolated package tree")

    out_dir = tmp_path / "resume_run"
    cmd_base = [
        sys.executable,
        str(bench_script),
        "--dry-run-cpu",
        "--generations",
        "1",
        "--kl-beta",
        "0.05",
        "--output-dir",
        str(out_dir),
    ]
    r1 = subprocess.run(cmd_base, capture_output=True, text=True, check=True)
    assert "JSON receipt" in r1.stdout
    resume_file = out_dir / "resume_state.json"
    assert resume_file.exists()

    # Simulate crash after 3 arms by removing ns_rsi_v2 from resume_state.json
    state = json.loads(resume_file.read_text(encoding="utf-8"))
    assert len(state["completed_arms"]) == 4
    state["completed_arms"] = [a for a in state["completed_arms"] if a != "ns_rsi_v2"]
    state["arm_summaries"].pop("ns_rsi_v2", None)
    state["records"] = [r for r in state["records"] if r["arm"] != "ns_rsi_v2"]
    resume_file.write_text(json.dumps(state), encoding="utf-8")

    r2 = subprocess.run(cmd_base + ["--resume"], capture_output=True, text=True, check=True)
    assert "Skipping already-completed arm: naive_star_lora" in r2.stdout
    assert "Skipping already-completed arm: experience_replay" in r2.stdout
    assert "Skipping already-completed arm: o_lora" in r2.stdout
    assert "Running Paired Arm: ns_rsi_v2" in r2.stdout
    final_state = json.loads(resume_file.read_text(encoding="utf-8"))
    assert len(final_state["completed_arms"]) == 4


def test_anchor_kl_empty_snapshots_returns_zero() -> None:
    model = _TinyLogitNet(8, 16)
    reg = AnchorKLRegularizer(beta=0.1, top_k=4)
    assert float(reg.kl_loss(model).item()) == 0.0


def test_anchor_kl_temperature_scaling() -> None:
    torch.manual_seed(9)
    model = _TinyLogitNet(8, 16)
    x = [torch.randn(3, 8)]
    reg = AnchorKLRegularizer(beta=0.2, top_k=8, temperature=2.0)
    reg.capture_gen0_anchors(model, x)
    assert float(reg.kl_loss(model).item()) < 1e-6


def test_grpo_lite_unnormalized_clipping_bounds() -> None:
    w = VerificationAdvantageWeighter(difficulty_eps=0.05, min_weight=0.3, max_weight=0.8, normalize_mean=False)
    scored = w.score_traces([("t1", "s1", 0.0, None), ("t2", "s2", 1.0, None)])
    assert abs(scored[0].weight - 0.8) < 1e-9
    assert abs(scored[1].weight - 0.3) < 1e-9


def test_spectral_profile_to_dict_serializable() -> None:
    rng = np.random.RandomState(5)
    fd = FrequentDirectionsNullSpace(sketch_rank=16, energy_threshold=0.99)
    fd.fold_activations(rng.randn(40, 24).astype(np.float32), generation=0, label="test")
    sb = DynamicSpectralBudget(mean_target_rank=8, min_rank=2, max_subspace_ratio=0.6)
    profs = sb.allocate({"fc": fd})
    d = profs["fc"].to_dict()
    assert json.loads(json.dumps(d))["layer_name"] == "fc"


def test_ns_rsi_v3_engine_zero_kl_helper_when_unconfigured() -> None:
    torch.manual_seed(1)
    model = _PeftMiniNet(16)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    hm = FrequentDirectionsHookManager(target_suffixes=("proj1", "proj2"), sketch_rank=8)
    ctrl = TriGateRSIController()
    eng = NSRSIv2Engine(model, opt, hm, ctrl)
    assert eng.anchor_kl_loss() == 0.0
