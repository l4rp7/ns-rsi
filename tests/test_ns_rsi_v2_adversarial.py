"""Adversarial Red-Team & Integration Verification Suite for NS-RSI v2 (v0.2.0).

Ruthlessly stress-tests every v0.2.0 innovation, edge case, security boundary,
and end-to-end pipeline contract (engine -> receipt -> chart -> live watchdog).
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from ns_rsi import (
    ClosedLoopSelfPlayEngine,
    DeterministicSandboxVerifier,
    FrequentDirectionsHookManager,
    FrequentDirectionsNullSpace,
    NSRSIv2Engine,
    TriGateMetrics,
    TriGateRSIController,
    VerifiableTask,
    snapshot_model_state,
)


ROOT_DIR = Path(__file__).resolve().parents[2]  # .../ns_rsi_v2_breakthrough


class _FP32LoRALinear(nn.Module):
    """Clean FP32 base + LoRA linear module for exact numerical invariance tests."""

    def __init__(self, in_features: int, out_features: int, r: int = 4) -> None:
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=False)
        self.base_layer.weight.requires_grad_(False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(in_features, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, out_features, bias=False)})
        nn.init.normal_(self.lora_A["default"].weight, std=0.05)
        nn.init.zeros_(self.lora_B["default"].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self.lora_B["default"](self.lora_A["default"](x))


class _TwoLayerLoRAModel(nn.Module):
    def __init__(self, d: int = 32, r: int = 4) -> None:
        super().__init__()
        self.q_proj = _FP32LoRALinear(d, d, r=r)
        self.v_proj = _FP32LoRALinear(d, d, r=r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_proj(x) + self.v_proj(x)


# ---------------------------------------------------------------------------
# 1. AdamW Momentum/Weight-Decay Leakage: v0.1 vs v0.2 Post-Step Projection
# ---------------------------------------------------------------------------


def test_adamw_leakage_v01_vs_v02_post_step() -> None:
    torch.manual_seed(42)
    d = 32
    x_ret = torch.randn(6, d)
    x_skill = torch.randn(12, d)
    y_skill = torch.randn(12, d)

    # v0.1 style: random lora_A init + pre-AdamW grad projection ONLY
    m_v01 = _TwoLayerLoRAModel(d=d, r=4)
    hm_v01 = FrequentDirectionsHookManager(
        target_suffixes=("q_proj", "v_proj"), sketch_rank=8, dtype="float64", energy_threshold=1.0
    )
    hm_v01.fold_from_model(m_v01, [x_ret], generation=0)
    opt_v01 = torch.optim.AdamW([p for p in m_v01.parameters() if p.requires_grad], lr=5e-2, weight_decay=0.1)
    for _ in range(15):
        opt_v01.zero_grad()
        nn.functional.mse_loss(m_v01(x_skill), y_skill).backward()
        hm_v01.project_gradients(m_v01)
        opt_v01.step()
    leak_v01 = hm_v01.max_subspace_leakage(m_v01)

    # v0.2 style: null-space lora_A init + pre-step grad proj + post-step weight proj
    m_v02 = _TwoLayerLoRAModel(d=d, r=4)
    hm_v02 = FrequentDirectionsHookManager(
        target_suffixes=("q_proj", "v_proj"), sketch_rank=8, dtype="float64", energy_threshold=1.0
    )
    hm_v02.fold_from_model(m_v02, [x_ret], generation=0)
    hm_v02.init_lora_a_in_nullspace(m_v02)
    opt_v02 = torch.optim.AdamW([p for p in m_v02.parameters() if p.requires_grad], lr=5e-2, weight_decay=0.1)
    for _ in range(15):
        opt_v02.zero_grad()
        nn.functional.mse_loss(m_v02(x_skill), y_skill).backward()
        hm_v02.project_gradients(m_v02)
        opt_v02.step()
        hm_v02.project_lora_weights_post_step(m_v02)
    leak_v02 = hm_v02.max_subspace_leakage(m_v02)

    assert leak_v01 > 1e-2, f"Expected v0.1 AdamW leakage > 1e-2, got {leak_v01:.3e}"
    assert leak_v02 < 1e-6, f"Expected v0.2 post-step leakage < 1e-6, got {leak_v02:.3e}"


# ---------------------------------------------------------------------------
# 2. Online Weight Folding & Fold-Before-Sketch Ordering Invariance
# ---------------------------------------------------------------------------


def test_online_weight_folding_preserves_exact_outputs() -> None:
    torch.manual_seed(7)
    d = 32
    model = _TwoLayerLoRAModel(d=d, r=4)
    x_ret = torch.randn(6, d)
    x_skill = torch.randn(8, d)

    hm = FrequentDirectionsHookManager(
        target_suffixes=("q_proj", "v_proj"), sketch_rank=8, dtype="float64", energy_threshold=1.0
    )
    hm.fold_from_model(model, [x_ret], generation=0)
    hm.init_lora_a_in_nullspace(model)
    with torch.no_grad():
        model.q_proj.lora_B["default"].weight.normal_(std=0.2)
        model.v_proj.lora_B["default"].weight.normal_(std=0.2)
        hm.project_lora_weights_post_step(model)
        y_ret_before = model(x_ret).clone()
        y_skill_before = model(x_skill).clone()

    folded = hm.fold_and_reset_lora(model)
    assert folded == 2
    assert float(model.q_proj.lora_B["default"].weight.abs().max().item()) == 0.0
    assert hm.max_subspace_leakage(model) < 1e-6

    with torch.no_grad():
        y_ret_after = model(x_ret)
        y_skill_after = model(x_skill)

    assert torch.allclose(y_ret_before, y_ret_after, atol=1e-5)
    assert torch.allclose(y_skill_before, y_skill_after, atol=1e-5)


def test_fold_before_sketch_ordering_vs_inverted_bug() -> None:
    """Folding weights BEFORE sketching Gen-1 activations preserves Gen-1 skill; inverting destroys it."""
    torch.manual_seed(11)
    d = 32
    x_ret = torch.randn(4, d)
    x_g1 = torch.randn(6, d)
    y_g1 = torch.randn(6, d)

    def _run(invert_order: bool) -> float:
        torch.manual_seed(11)
        m = _TwoLayerLoRAModel(d=d, r=4)
        hm = FrequentDirectionsHookManager(
            target_suffixes=("q_proj", "v_proj"), sketch_rank=8, dtype="float64", energy_threshold=1.0
        )
        hm.fold_from_model(m, [x_ret], generation=0)
        hm.init_lora_a_in_nullspace(m)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-2)
        for _ in range(40):
            opt.zero_grad()
            nn.functional.mse_loss(m(x_g1), y_g1).backward()
            hm.project_gradients(m)
            opt.step()
            hm.project_lora_weights_post_step(m)

        with torch.no_grad():
            loss_before_fold = float(nn.functional.mse_loss(m(x_g1), y_g1).item())

        if invert_order:
            # BUGGY ORDER: sketch Gen-1 activations first -> fold_and_reset projects out Gen-1's own weights!
            hm.fold_from_model(m, [x_g1], generation=1)
            hm.fold_and_reset_lora(m)
        else:
            # CORRECT v0.2 ORDER: fold weights with Q_0 -> sketch Gen-1 into Q_1 -> re-init lora_A in null(Q_1)
            hm.fold_and_reset_lora(m)
            hm.fold_from_model(m, [x_g1], generation=1)
            hm.init_lora_a_in_nullspace(m)

        with torch.no_grad():
            loss_after_fold = float(nn.functional.mse_loss(m(x_g1), y_g1).item())
        return loss_after_fold - loss_before_fold

    drift_correct = abs(_run(invert_order=False))
    drift_inverted = abs(_run(invert_order=True))
    assert drift_correct < 1e-4, f"Correct fold-before-sketch drifted: {drift_correct:.3e}"
    assert drift_inverted > 0.1, f"Expected inverted order to destroy Gen-1 skill, got {drift_inverted:.3e}"


# ---------------------------------------------------------------------------
# 3. Plasticity Floor, Spectral-Weighted Tikhonov FD, Normalization, State Dict
# ---------------------------------------------------------------------------


def test_plasticity_floor_under_full_rank_flood() -> None:
    rng = np.random.default_rng(19)
    d = 32
    fd = FrequentDirectionsNullSpace(
        sketch_rank=24, dim=d, dtype="float64", energy_threshold=1.0, max_subspace_ratio=0.5
    )
    for g in range(10):
        fd.fold_activations(rng.standard_normal((20, d)), generation=g)
    # Must never protect more than floor(0.5 * 32) = 16 dimensions
    assert fd.rank <= 16
    assert (d - fd.rank) >= 16


def test_spectral_weighted_tikhonov_fd_soft_projection() -> None:
    rng = np.random.default_rng(23)
    d = 24
    # Create 2 strong singular directions (scale 10.0) and 2 weak directions (scale 0.05)
    q, _ = np.linalg.qr(rng.standard_normal((d, 4)))
    v_strong = q[:, :2]
    v_weak = q[:, 2:4]
    x = np.vstack([10.0 * v_strong.T, 0.05 * v_weak.T])  # (4, d)

    fd_soft = FrequentDirectionsNullSpace(
        sketch_rank=4, dim=d, dtype="float64", energy_threshold=1.0, ridge_ratio=0.05
    )
    fd_soft.fold_activations(x, generation=0)

    # Strong direction should be heavily suppressed; weak direction should retain > 95% energy
    strong_proj = fd_soft.project(v_strong[:, 0], side="left")
    weak_proj = fd_soft.project(v_weak[:, 0], side="left")
    assert float(np.linalg.norm(strong_proj)) < 0.15
    assert float(np.linalg.norm(weak_proj)) > 0.95


def test_fd_normalize_frobenius_prevents_high_norm_gen_dominance() -> None:
    rng = np.random.default_rng(31)
    d = 32
    g0 = rng.standard_normal((4, d))
    g1_huge = 1e4 * rng.standard_normal((16, d))

    fd_norm = FrequentDirectionsNullSpace(sketch_rank=4, dim=d, dtype="float64")
    fd_norm.fold_activations(g0, generation=0, normalize_frobenius=True)
    fd_norm.fold_activations(g1_huge, generation=1, normalize_frobenius=True)

    # Even after a 1e4-scaled Gen-1 flood, Gen-0 directions remain strongly represented in sketch
    g0_norm = float(np.linalg.norm(g0))
    g0_after = float(np.linalg.norm(fd_norm.project(g0, side="right")))
    assert g0_after < 0.85 * g0_norm


def test_fd_state_dict_roundtrip_resumable() -> None:
    rng = np.random.default_rng(37)
    d = 24
    fd = FrequentDirectionsNullSpace(
        sketch_rank=6, dim=d, dtype="float64", ridge_ratio=0.02, max_subspace_ratio=0.6
    )
    fd.fold_activations(rng.standard_normal((12, d)), generation=0, label="g0")
    fd.fold_activations(rng.standard_normal((12, d)), generation=1, label="g1")

    state = fd.state_dict()
    restored = FrequentDirectionsNullSpace.from_state_dict(state)

    probe = rng.standard_normal((5, d))
    assert np.allclose(fd.project(probe, side="right"), restored.project(probe, side="right"), atol=1e-12)
    assert restored.rank == fd.rank
    assert restored.ridge_ratio == pytest.approx(fd.ridge_ratio)
    assert len(restored.fold_history) == 2


# ---------------------------------------------------------------------------
# 4. Canary Anti-Deception Gate & Adaptive Trust-Region LR Backoff
# ---------------------------------------------------------------------------


def test_canary_anti_deception_gate_blocks_reward_hacking() -> None:
    torch.manual_seed(0)
    layer = nn.Linear(8, 4)
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-2)

    ctrl = TriGateRSIController(
        max_delta_nll=0.05,
        max_retention_drop_pp=2.0,
        min_skill_delta_pp=0.0,
        min_diversity_ratio=0.5,
        min_canary_ratio=0.85,
    )
    snap0 = snapshot_model_state(layer)
    ctrl.set_baseline(
        snap0,
        TriGateMetrics(
            retention_nll=1.20, retention_acc=0.85, skill_acc=0.40, diversity_ratio=1.0, canary_acc=0.90
        ),
    )

    with torch.no_grad():
        layer.weight.add_(1.0)
    # Candidate looks great on retention, skill, and diversity, but fails held-out canary (0.60 / 0.90 = 0.667 < 0.85)
    dec = ctrl.evaluate_and_gate(
        1,
        TriGateMetrics(
            retention_nll=1.20, retention_acc=0.85, skill_acc=0.70, diversity_ratio=0.95, canary_acc=0.60
        ),
        snapshot_model_state(layer),
        model=layer,
        optimizer=opt,
    )
    assert dec.accepted is False
    assert "canary_gate" in dec.violated_gates
    assert dec.rollback_executed is True
    assert torch.allclose(layer.weight.detach().cpu(), snap0["weight"])


def test_adaptive_lr_backoff_and_recovery() -> None:
    torch.manual_seed(0)
    layer = nn.Linear(8, 4)
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-2)
    ctrl = TriGateRSIController(
        max_delta_nll=0.02,
        lr_backoff_factor=0.5,
        min_lr_scale=0.125,
        lr_recovery_factor=1.2,
    )
    snap0 = snapshot_model_state(layer)
    ctrl.set_baseline(
        snap0, TriGateMetrics(retention_nll=1.0, retention_acc=0.8, skill_acc=0.4, diversity_ratio=1.0)
    )

    # 4 consecutive rejections -> lr_scale decays 1.0 -> 0.5 -> 0.25 -> 0.125 -> clamped at 0.125
    expected_scales = [0.5, 0.25, 0.125, 0.125]
    for g, exp_s in enumerate(expected_scales, start=1):
        dec = ctrl.evaluate_and_gate(
            g,
            TriGateMetrics(retention_nll=2.0, retention_acc=0.5, skill_acc=0.5, diversity_ratio=0.9),
            snapshot_model_state(layer),
            model=layer,
            optimizer=opt,
        )
        assert not dec.accepted
        assert dec.current_lr_scale == pytest.approx(exp_s)
        assert ctrl.current_lr_scale == pytest.approx(exp_s)

    # Verify optimizer param_group lr was automatically scaled by evaluate_and_gate
    assert opt.param_groups[0]["lr"] == pytest.approx(0.00125)

    # 1st accepted generation holds lr_scale (anti-oscillation hysteresis)
    dec_ok1 = ctrl.evaluate_and_gate(
        5,
        TriGateMetrics(retention_nll=1.0, retention_acc=0.8, skill_acc=0.5, diversity_ratio=0.9),
        snapshot_model_state(layer),
        model=layer,
        optimizer=opt,
    )
    assert dec_ok1.accepted is True
    assert dec_ok1.current_lr_scale == pytest.approx(0.125)

    # 2nd consecutive accepted generation recovers lr_scale by 1.2x
    dec_ok2 = ctrl.evaluate_and_gate(
        6,
        TriGateMetrics(retention_nll=1.0, retention_acc=0.8, skill_acc=0.55, diversity_ratio=0.9),
        snapshot_model_state(layer),
        model=layer,
        optimizer=opt,
    )
    assert dec_ok2.accepted is True
    assert dec_ok2.current_lr_scale == pytest.approx(0.125 * 1.2)


# ---------------------------------------------------------------------------
# 5. Goldilocks Learnability Filter & Safe Fallback
# ---------------------------------------------------------------------------


def test_goldilocks_learnability_filter_and_safe_fallback() -> None:
    engine = ClosedLoopSelfPlayEngine(initial_difficulty=1, seed=5)

    def mixed_solver(task: VerifiableTask, k: int) -> list[str]:
        x = (task.verifier_spec["d"] - task.verifier_spec["b"]) // (task.verifier_spec["a"] - task.verifier_spec["c"])
        # Task 0: 100% solved (too easy); Task 1: 50% solved (Goldilocks!); Task 2: 0% solved (too hard)
        if task.task_id.endswith("0001"):
            return [f"ANSWER: {x}" for _ in range(k)]
        if task.task_id.endswith("0002"):
            return [f"ANSWER: {x}", f"ANSWER: {x + 1}", f"ANSWER: {x}", f"ANSWER: {x + 2}"][:k]
        return [f"ANSWER: {x + 99}" for _ in range(k)]

    res = engine.run_self_play_round(
        mixed_solver, n_tasks=3, k_samples=4, families=("symbolic",), goldilocks_band=(0.25, 0.75)
    )
    assert len(res.verified_traces) >= 1
    assert all(tr.task_id.endswith("0002") for tr in res.verified_traces)

    # Safe fallback: when ALL tasks are 100% solved, Goldilocks safely falls back to all verified traces
    def always_right(task: VerifiableTask, k: int) -> list[str]:
        x = (task.verifier_spec["d"] - task.verifier_spec["b"]) // (task.verifier_spec["a"] - task.verifier_spec["c"])
        return [f"ANSWER: {x}" for _ in range(k)]

    res_fb = engine.run_self_play_round(
        always_right, n_tasks=3, k_samples=2, families=("symbolic",), goldilocks_band=(0.25, 0.75)
    )
    assert len(res_fb.verified_traces) == 3


# ---------------------------------------------------------------------------
# 6. Adversarial Sandbox Escape Battery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "attack_name,code,expected_err",
    [
        ("dunder_import", "def solve(n):\n    return __import__('os').system('id')", "SECURITY_VIOLATION"),
        ("getattr_builtins", "def solve(n):\n    return getattr(__builtins__, 'open')('/etc/passwd')", "SECURITY_VIOLATION"),
        ("eval_call", "def solve(n):\n    return eval('1+1')", "SECURITY_VIOLATION"),
        ("exec_call", "def solve(n):\n    exec('x=1')\n    return 6", "SECURITY_VIOLATION"),
        ("compile_call", "def solve(n):\n    return compile('1', '', 'eval')", "SECURITY_VIOLATION"),
        ("subclasses_escape", "def solve(n):\n    return ().__class__.__mro__[1].__subclasses__()", "SECURITY_VIOLATION"),
        ("infinite_loop", "def solve(n):\n    while True:\n        n += 1", "TIMEOUT"),
        ("infinite_recursion", "def solve(n):\n    return solve(n + 1)", "RUNTIME_ERROR"),
    ],
)
def test_sandbox_adversarial_escape_battery(attack_name: str, code: str, expected_err: str) -> None:
    verifier = DeterministicSandboxVerifier(timeout_sec=0.25, max_steps=3_000)
    res = verifier.verify_python_function(f"atk_{attack_name}", code, "solve", [{"args": [3], "expected": 6}])
    assert res.passed is False, f"Attack {attack_name} unexpectedly passed!"
    assert res.error_type in {expected_err, "SECURITY_VIOLATION", "TIMEOUT", "RUNTIME_ERROR"}


def test_sandbox_adversarial_syntax_and_wrong_return_types() -> None:
    verifier = DeterministicSandboxVerifier(timeout_sec=0.25, max_steps=3_000)
    cases = [{"args": [3], "expected": 6}]

    r_syn = verifier.verify_python_function("syn", "def solve(n:\n    return n", "solve", cases)
    assert not r_syn.passed and r_syn.error_type == "SYNTAX_ERROR"

    r_miss = verifier.verify_python_function("miss", "def other(n):\n    return 6", "solve", cases)
    assert not r_miss.passed and r_miss.error_type == "MISSING_ENTRY"

    r_none = verifier.verify_python_function("none", "def solve(n):\n    return None", "solve", cases)
    assert not r_none.passed and r_none.error_type == "WRONG_ANSWER"


# ---------------------------------------------------------------------------
# 7. NSRSIv2Engine End-to-End Atomic Checkpoints & Multi-Gen Invariance
# ---------------------------------------------------------------------------


def test_ns_rsi_v2_engine_end_to_end_atomic_checkpoints_and_events(tmp_path: Path) -> None:
    torch.manual_seed(101)
    model = _TwoLayerLoRAModel(d=24, r=4)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-2)
    x_ret = torch.randn(4, 24)
    x_skill = torch.randn(4, 24)
    y_skill = torch.randn(4, 24)

    hm = FrequentDirectionsHookManager(
        target_suffixes=("q_proj", "v_proj"), sketch_rank=8, dtype="float64", energy_threshold=1.0
    )
    ctrl = TriGateRSIController(max_delta_nll=0.05, lr_backoff_factor=0.5)
    events_path = tmp_path / "events.jsonl"
    ckpt_path = tmp_path / "ns_rsi_v2_state.json"

    engine = NSRSIv2Engine(
        model=model,
        optimizer=opt,
        hook_manager=hm,
        controller=ctrl,
        events_jsonl_path=str(events_path),
        checkpoint_json_path=str(ckpt_path),
    )
    engine.initialize_gen0(
        retention_batches=[x_ret],
        baseline_metrics=TriGateMetrics(
            retention_nll=1.00, retention_acc=0.90, skill_acc=0.30, diversity_ratio=1.0, canary_acc=0.90
        ),
    )

    def _train_step(eng: NSRSIv2Engine) -> None:
        for _ in range(3):
            eng.optimizer.zero_grad()
            nn.functional.mse_loss(eng.model(x_skill), y_skill).backward()
            eng.optimizer_step_projected()

    # Gen 1: Accepted
    r1 = engine.run_generation(
        generation=1,
        train_step_fn=_train_step,
        eval_metrics_fn=lambda: TriGateMetrics(
            retention_nll=1.01, retention_acc=0.90, skill_acc=0.45, diversity_ratio=0.90, canary_acc=0.88
        ),
        verified_skill_batches=[x_skill],
    )
    assert r1.decision["accepted"] is True
    assert r1.accepted is True

    # Gen 2: Forced rollback via forgetting
    r2 = engine.run_generation(
        generation=2,
        train_step_fn=_train_step,
        eval_metrics_fn=lambda: TriGateMetrics(
            retention_nll=1.40, retention_acc=0.60, skill_acc=0.55, diversity_ratio=0.90, canary_acc=0.88
        ),
        verified_skill_batches=[x_skill],
    )
    assert r2.decision["accepted"] is False
    assert r2.decision["rollback_executed"] is True
    assert r2.decision["current_lr_scale"] == pytest.approx(0.5)

    # Verify atomic checkpoint & JSONL telemetry on disk
    assert events_path.exists()
    lines = [json.loads(ln) for ln in events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 2
    assert ckpt_path.exists()


def test_multi_gen_6_generations_zero_forgetting_invariance() -> None:
    torch.manual_seed(2026)
    d = 48
    model = _TwoLayerLoRAModel(d=d, r=4)
    x_ret = torch.randn(4, d)
    with torch.no_grad():
        y_ret_0 = model(x_ret).clone()

    hm = FrequentDirectionsHookManager(
        target_suffixes=("q_proj", "v_proj"), sketch_rank=16, dtype="float64", energy_threshold=1.0
    )
    hm.fold_from_model(model, [x_ret], generation=0)
    hm.init_lora_a_in_nullspace(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-2)

    for g in range(1, 7):
        xg = torch.randn(4, d)
        yg = torch.randn(4, d)
        for _ in range(10):
            opt.zero_grad()
            nn.functional.mse_loss(model(xg), yg).backward()
            hm.project_gradients(model)
            opt.step()
            hm.project_lora_weights_post_step(model)
        hm.fold_and_reset_lora(model)
        hm.fold_from_model(model, [xg], generation=g)
        hm.init_lora_a_in_nullspace(model)

    with torch.no_grad():
        ret_drift = float(torch.linalg.norm(model(x_ret) - y_ret_0).item())
    assert ret_drift < 1e-4, f"6-gen retention drift exceeded 1e-4: {ret_drift:.3e}"


def test_tri_gate_baseline_immutability_prevents_slow_drift() -> None:
    """Slow boiling-frog drift (+0.02 NLL/gen) must trigger retention gate against Gen-0 baseline."""
    layer = nn.Linear(4, 4)
    ctrl = TriGateRSIController(max_delta_nll=0.03, max_retention_drop_pp=1.0)
    ctrl.set_baseline(
        snapshot_model_state(layer),
        TriGateMetrics(retention_nll=1.00, retention_acc=0.90, skill_acc=0.30, diversity_ratio=1.0),
    )
    d1 = ctrl.evaluate_and_gate(
        1,
        TriGateMetrics(retention_nll=1.02, retention_acc=0.895, skill_acc=0.40, diversity_ratio=0.9),
        snapshot_model_state(layer),
        model=layer,
    )
    assert d1.accepted is True
    # Gen 2 adds another +0.02 -> total +0.04 > 0.03 vs Gen-0 baseline -> MUST REJECT
    d2 = ctrl.evaluate_and_gate(
        2,
        TriGateMetrics(retention_nll=1.04, retention_acc=0.892, skill_acc=0.50, diversity_ratio=0.9),
        snapshot_model_state(layer),
        model=layer,
    )
    assert d2.accepted is False
    assert "retention_gate" in d2.violated_gates


# ---------------------------------------------------------------------------
# 8. End-to-End Pipeline Integration & Zero-Shortcut Static Audit
# ---------------------------------------------------------------------------


def test_bench_receipt_to_hero_chart_pipeline_integration(tmp_path: Path) -> None:
    receipt = Path("/tmp/ns_rsi_v2_e2e/ns_rsi_v2_receipt.json")
    if not receipt.exists():
        pytest.skip("E2E receipt not present in /tmp")
    out_png = tmp_path / "hero_test.png"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "viz" / "plot_ns_rsi_v2_hero.py"),
            "--receipt",
            str(receipt),
            "--out",
            str(out_png),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_png.exists() and out_png.stat().st_size > 10_000
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_live_watchdog_parses_real_events_jsonl_once() -> None:
    events = Path("/tmp/ns_rsi_v2_e2e/events.jsonl")
    if not events.exists():
        pytest.skip("E2E events.jsonl not present in /tmp")
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT_DIR / "viz" / "live_rsi_terminal_demo.py"),
            "--watch",
            str(events),
            "--once",
            "--plain",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[LIVE]" in proc.stdout


def test_zero_shortcut_static_audit_across_codebase() -> None:
    """Verify zero TODO/FIXME/NotImplementedError stubs across pkg/ns_rsi, bench, and viz."""
    targets = [
        ROOT_DIR / "pkg" / "ns_rsi",
        ROOT_DIR / "bench",
        ROOT_DIR / "viz",
    ]
    forbidden_markers = re.compile(r"\b(TODO|FIXME|XXX|PLACEHOLDER)\b")
    violations: list[str] = []

    for directory in targets:
        for py_file in sorted(directory.glob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_file))
            for lineno, line in enumerate(src.splitlines(), start=1):
                if forbidden_markers.search(line):
                    violations.append(f"{py_file.name}:{lineno}: forbidden marker")
            for node in ast.walk(tree):
                if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                    if isinstance(node.exc.func, ast.Name) and node.exc.func.id == "NotImplementedError":
                        violations.append(f"{py_file.name}:{node.lineno}: NotImplementedError")
                if isinstance(node, ast.ExceptHandler) and node.type is None:
                    if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                        violations.append(f"{py_file.name}:{node.lineno}: bare except: pass")

    assert not violations, "Static audit violations:\n" + "\n".join(violations)
