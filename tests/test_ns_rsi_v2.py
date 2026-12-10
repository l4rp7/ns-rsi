"""Comprehensive Pytest + Numerical Theorem Verification Suite for NS-RSI v2 (v0.2.0).

Verifies:
  1. Backward compatibility with v0.1 (`NullSpaceProjector`, `GatedRollbackController`, etc.)
  2. Exact orthogonality ||A^T (P_null g)||_2 < 1e-12 (left & right projection)
  3. Frequent-Directions covariance spectral tail bound ||X^T X - S^T S||_2 <= ||X - X_k||_F^2 / k
     across 5 incrementally folded generations + multi-generation retention protection
  4. LoRA gradient projection (lora_A right-projection + lora_B trust-region clipping)
     in NumPy and mixed-precision PyTorch (fp16 frozen base + fp32 LoRA)
  5. Deterministic zero-label verifier sandbox safety (blocks imports, file IO, dunder escapes,
     and infinite loops) + symbolic/Python/puzzle verification + automatic difficulty escalation
  6. Tri-Gate Anti-Collapse Controller rollback + optimizer reset under simulated forgetting,
     simulated skill regression, and simulated entropy/diversity collapse
  7. End-to-end closed-loop NS-RSI v2 step on a tiny PyTorch model
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

import ns_rsi
from ns_rsi import (
    ClosedLoopSelfPlayEngine,
    DeterministicSandboxVerifier,
    FrequentDirectionsHookManager,
    FrequentDirectionsNullSpace,
    GatedRollbackController,
    NullSpaceProjector,
    RetentionMetrics,
    TriGateMetrics,
    TriGateRSIController,
    VerifiableTask,
    compute_diversity_metrics,
    restore_model_state,
    snapshot_model_state,
)


# ---------------------------------------------------------------------------
# 1. Backward Compatibility with v0.1
# ---------------------------------------------------------------------------


def test_v01_backward_compatibility() -> None:
    assert ns_rsi.__version__ == "0.5.0"
    rng = np.random.default_rng(0)
    anchors = rng.standard_normal((32, 8))
    proj = NullSpaceProjector(method="svd", energy_threshold=1.0).fit(anchors)
    g = rng.standard_normal(32)
    g_proj = proj.project(g)
    assert float(np.linalg.norm(anchors.T @ g_proj)) < 1e-12

    ctrl = GatedRollbackController(max_delta_nll=0.03, max_retention_drop_pp=1.0)
    ctrl.set_baseline({"w": 1.0}, RetentionMetrics(retention_nll=1.50, retention_acc=0.80, skill_acc=0.40))
    dec = ctrl.evaluate_and_gate(
        1,
        RetentionMetrics(retention_nll=1.51, retention_acc=0.80, skill_acc=0.45),
        {"w": 1.1},
    )
    assert dec.accepted is True


# ---------------------------------------------------------------------------
# 2. Exact Orthogonality & Frequent-Directions Theorem Bounds
# ---------------------------------------------------------------------------


def test_fd_exact_orthogonality_below_1e_12() -> None:
    rng = np.random.default_rng(7)
    d = 64
    r = 12
    # Rank-12 anchor matrix A of shape (d, n_samples) with n_samples = 12 <= 2*k
    a_cols = rng.standard_normal((d, r))
    fd = FrequentDirectionsNullSpace(sketch_rank=16, dim=d, dtype="float64", energy_threshold=1.0)
    fd.fold_activations(a_cols, generation=0, label="gen0", columns_are_samples=True)

    assert fd.sketch.shape == (32, d)
    assert fd.cumulative_delta_bound == 0.0

    # Left projection on vector g: ||A^T (P_null g)||_2 < 1e-12
    g = rng.standard_normal(d)
    g_proj = fd.project(g, side="left")
    ortho_err = float(np.linalg.norm(a_cols.T @ g_proj))
    assert ortho_err < 1e-12, f"Expected < 1e-12, got {ortho_err:.3e}"

    # Right projection on weight update dW: ||dW_proj @ A||_F < 1e-12
    dw = rng.standard_normal((16, d))
    dw_proj = fd.project(dw, side="right")
    right_err = float(np.linalg.norm(dw_proj @ a_cols))
    assert right_err < 1e-12, f"Expected < 1e-12, got {right_err:.3e}"


def test_fd_covariance_spectral_tail_bound_across_5_folded_generations() -> None:
    """Verify ||X^T X - S^T S||_2 <= ||X - X_k||_F^2 / k across 5 folded generations."""
    rng = np.random.default_rng(42)
    d = 48
    k = 8  # Sketch S has shape (2*k, d) = (16, 48)
    fd = FrequentDirectionsNullSpace(sketch_rank=k, dim=d, dtype="float64")

    generations = []
    for gen in range(5):
        # Structured spectrum + isotropic tail so X - X_k is non-trivial
        u = rng.standard_normal((40, 4))
        v = rng.standard_normal((4, d))
        tail = 0.25 * rng.standard_normal((40, d))
        x_gen = (u @ v) + tail
        generations.append(x_gen)
        rec = fd.fold_activations(x_gen, generation=gen, label=f"gen{gen}")
        assert rec.generation == gen
        assert fd.sketch.shape == (2 * k, d)

    assert len(fd.fold_history) == 5

    x_all = np.vstack(generations)  # (200, 48)
    s_mat = fd.sketch.astype(np.float64)

    # Exact spectral norm error ||X^T X - S^T S||_2
    cov_diff = (x_all.T @ x_all) - (s_mat.T @ s_mat)
    eigvals = np.linalg.eigvalsh(cov_diff)
    min_eig = float(eigvals[0])
    spectral_err = float(np.max(np.abs(eigvals)))

    # Theorem 1: 0 <= X^T X - S^T S (PSD up to float64 rounding)
    assert min_eig >= -1e-9, f"Expected PSD cov_diff, min_eig={min_eig:.3e}"

    # Theorem 2: ||X^T X - S^T S||_2 <= sum(delta_t) <= ||X - X_k||_F^2 / k
    sigma_all = np.linalg.svd(x_all, compute_uv=False)
    tail_frob_sq = float(np.sum(sigma_all[k:] ** 2))
    theoretical_bound = tail_frob_sq / float(k)

    assert spectral_err <= fd.cumulative_delta_bound + 1e-10
    assert spectral_err <= theoretical_bound + 1e-10, (
        f"FD bound violated: err={spectral_err:.6e} > bound={theoretical_bound:.6e}"
    )


def test_fd_multigeneration_subspace_protection_exact_low_rank() -> None:
    """Gen t+1 updates remain orthogonal to Gen 0 AND all previously folded generations."""
    rng = np.random.default_rng(123)
    d = 64
    fd = FrequentDirectionsNullSpace(sketch_rank=16, dim=d, dtype="float64", energy_threshold=1.0)

    gen_anchors = []
    for gen in range(5):
        # 4 independent directions per generation -> 20 total <= 2*k = 32 (zero shrinkage)
        a_g = rng.standard_normal((4, d))
        gen_anchors.append(a_g)
        fd.fold_activations(a_g, generation=gen, label=f"gen{gen}")

    dw_next = rng.standard_normal((12, d))
    dw_proj = fd.project(dw_next, side="right")

    for gen, a_g in enumerate(gen_anchors):
        leak = float(np.linalg.norm(dw_proj @ a_g.T))
        assert leak < 1e-12, f"Gen {gen} subspace leaked: {leak:.3e}"


# ---------------------------------------------------------------------------
# 3. LoRA Gradient Projection (NumPy + Mixed-Precision PyTorch)
# ---------------------------------------------------------------------------


def test_lora_gradient_projection_numpy_and_torch_mixed_precision() -> None:
    rng = np.random.default_rng(9)
    d_in, d_out, r_lora = 32, 24, 4
    anchors = rng.standard_normal((8, d_in))

    fd = FrequentDirectionsNullSpace(sketch_rank=8, dim=d_in, dtype="float64", energy_threshold=1.0)
    fd.fold_activations(anchors, generation=0)

    # NumPy path
    ga_np = rng.standard_normal((r_lora, d_in))
    gb_np = 10.0 * rng.standard_normal((d_out, r_lora))
    ga_proj, gb_proj = fd.project_lora_gradients(
        ga_np, gb_np, max_lora_b_norm=1.5, lora_b_damping=0.5
    )
    assert float(np.linalg.norm(ga_proj @ anchors.T)) < 1e-12
    assert gb_proj is not None
    assert float(np.linalg.norm(gb_proj)) <= 1.5 + 1e-12

    # PyTorch path: fp16 frozen base weight + fp32 LoRA adapter
    torch.manual_seed(9)
    ga_t = torch.randn((r_lora, d_in), dtype=torch.float32)
    gb_t = 10.0 * torch.randn((d_out, r_lora), dtype=torch.float32)
    ga_t_proj, gb_t_proj = fd.project_lora_gradients(
        ga_t, gb_t, max_lora_b_norm=1.0, lora_b_damping=0.5
    )
    assert ga_t_proj.dtype == torch.float32
    assert gb_t_proj.dtype == torch.float32
    anchors_t = torch.from_numpy(anchors).to(dtype=torch.float32)
    assert float(torch.linalg.norm(ga_t_proj @ anchors_t.T).item()) < 1e-5
    assert float(torch.linalg.norm(gb_t_proj).item()) <= 1.0 + 1e-5


# ---------------------------------------------------------------------------
# 4. Deterministic Verifier Sandbox Safety & Self-Play Ladder
# ---------------------------------------------------------------------------


def test_verifier_sandbox_blocks_imports_io_dunder_and_infinite_loops() -> None:
    verifier = DeterministicSandboxVerifier(timeout_sec=0.3, max_steps=5_000)
    cases = [{"args": [3], "expected": 6}]

    # 1) Block imports
    r_imp = verifier.verify_python_function("t1", "import os\ndef solve(n): return n*2", "solve", cases)
    assert not r_imp.passed and r_imp.error_type == "SECURITY_VIOLATION"

    # 2) Block file IO (`open`)
    r_io = verifier.verify_python_function("t2", "def solve(n):\n    open('/etc/passwd')\n    return 6", "solve", cases)
    assert not r_io.passed and r_io.error_type == "SECURITY_VIOLATION"

    # 3) Block dunder escapes (`__class__.__subclasses__`)
    r_dunder = verifier.verify_python_function(
        "t3", "def solve(n):\n    return ().__class__.__bases__[0].__subclasses__()", "solve", cases
    )
    assert not r_dunder.passed and r_dunder.error_type == "SECURITY_VIOLATION"

    # 4) Terminate infinite loops cleanly via step/time budget
    r_loop = verifier.verify_python_function("t4", "def solve(n):\n    while True:\n        pass", "solve", cases)
    assert not r_loop.passed and r_loop.error_type == "TIMEOUT"

    # 5) Accept clean valid Python function
    r_ok = verifier.verify_python_function("t5", "def solve(n):\n    return n * 2", "solve", cases)
    assert r_ok.passed is True


def test_closed_loop_self_play_verifies_all_families_and_escalates() -> None:
    engine = ClosedLoopSelfPlayEngine(
        initial_difficulty=1, max_difficulty=4, escalation_threshold=0.75, seed=11
    )

    def perfect_solver(task: VerifiableTask, k: int) -> list[str]:
        spec = task.verifier_spec
        if task.family == "symbolic":
            # Solve linear equation a*x + b = c*x + d
            x = (spec["d"] - spec["b"]) // (spec["a"] - spec["c"])
            return [f"Step {i}: isolate x.\nANSWER: {x}" for i in range(k)]
        if task.family == "python_func":
            k_pow = task.metadata["k_pow"]
            mod = task.metadata["mod"]
            return [
                f"def solve(n):\n    total = {i - i}\n    for i in range(1, n + 1):\n        total = (total + pow(i, {k_pow}, {mod})) % {mod}\n    return total"
                for i in range(k)
            ]
        if task.family == "algo_puzzle":
            nums = spec["numbers"]
            target = spec["target"]
            # Find a valid subset via simple DFS
            sol: list[int] = []
            def dfs(idx: int, cur_sum: int, chosen: list[int]) -> bool:
                if cur_sum == target:
                    sol.extend(chosen)
                    return True
                if idx == len(nums) or cur_sum > target:
                    return False
                if dfs(idx + 1, cur_sum + nums[idx], chosen + [idx]):
                    return True
                return dfs(idx + 1, cur_sum, chosen)
            dfs(0, 0, [])
            return [f"Verified subset {i}.\nANSWER: {sol}" for i in range(k)]
        raise AssertionError("Unexpected family")

    round_res = engine.run_self_play_round(perfect_solver, n_tasks=6, k_samples=3)
    assert round_res.pass_at_1 == 1.0
    assert round_res.pass_at_k == 1.0
    assert round_res.difficulty_before == 1
    assert round_res.difficulty_after == 2
    assert round_res.escalated is True
    assert len(round_res.verified_traces) >= 6
    assert "### Verified Solution" in round_res.verified_traces[0].to_training_text()


# ---------------------------------------------------------------------------
# 5. Tri-Gate Anti-Collapse Controller (Forgetting + Skill + Entropy Collapse)
# ---------------------------------------------------------------------------


def test_tri_gate_rollback_under_forgetting_and_entropy_collapse() -> None:
    torch.manual_seed(0)
    layer = nn.Linear(8, 4)
    opt = torch.optim.Adam(layer.parameters(), lr=1e-2)

    ctrl = TriGateRSIController(
        max_delta_nll=0.03,
        max_retention_drop_pp=1.0,
        min_skill_delta_pp=0.0,
        min_diversity_ratio=0.50,
    )
    snap0 = snapshot_model_state(layer)
    base_metrics = TriGateMetrics(
        retention_nll=1.40, retention_acc=0.82, skill_acc=0.45, diversity_ratio=1.0
    )
    ctrl.set_baseline(snap0, base_metrics)

    # Gen 1: Valid step passes all 3 gates
    loss = (layer(torch.randn(4, 8)) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert len(opt.state) > 0
    snap1 = snapshot_model_state(layer)
    d1 = ctrl.evaluate_and_gate(
        1,
        TriGateMetrics(retention_nll=1.41, retention_acc=0.818, skill_acc=0.52, diversity_ratio=0.85),
        snap1,
        model=layer,
        optimizer=opt,
    )
    assert d1.accepted is True
    assert d1.rollback_executed is False

    # Gen 2: Simulated catastrophic forgetting -> rollback to snap1 + reset Adam state
    with torch.no_grad():
        layer.weight.add_(5.0)
    d2 = ctrl.evaluate_and_gate(
        2,
        TriGateMetrics(retention_nll=1.55, retention_acc=0.75, skill_acc=0.60, diversity_ratio=0.90),
        snapshot_model_state(layer),
        model=layer,
        optimizer=opt,
    )
    assert d2.accepted is False
    assert "retention_gate" in d2.violated_gates
    assert d2.rollback_executed is True
    assert d2.optimizer_reset_executed is True
    assert len(opt.state) == 0
    assert torch.allclose(layer.weight.detach().cpu(), snap1["weight"])

    # Populate optimizer state again, then simulate entropy/diversity collapse
    loss2 = (layer(torch.randn(4, 8)) ** 2).mean()
    opt.zero_grad()
    loss2.backward()
    opt.step()
    assert len(opt.state) > 0

    collapsed_sigs = [["same_sig", "same_sig", "same_sig", "same_sig"] for _ in range(4)]
    div_stats = compute_diversity_metrics(collapsed_sigs, baseline_entropy=0.90)
    assert div_stats["solution_entropy"] == 0.0
    assert div_stats["diversity_ratio"] == 0.0

    d3 = ctrl.evaluate_and_gate(
        3,
        TriGateMetrics(
            retention_nll=1.41,
            retention_acc=0.82,
            skill_acc=0.58,
            diversity_ratio=div_stats["diversity_ratio"],
        ),
        snapshot_model_state(layer),
        model=layer,
        optimizer=opt,
    )
    assert d3.accepted is False
    assert "diversity_gate" in d3.violated_gates
    assert d3.rollback_executed is True
    assert d3.optimizer_reset_executed is True
    assert len(opt.state) == 0
    assert torch.allclose(layer.weight.detach().cpu(), snap1["weight"])

    # Gen 4: Simulated skill regression -> rollback
    d4 = ctrl.evaluate_and_gate(
        4,
        TriGateMetrics(retention_nll=1.41, retention_acc=0.82, skill_acc=0.48, diversity_ratio=0.80),
        snapshot_model_state(layer),
        model=layer,
        optimizer=opt,
    )
    assert d4.accepted is False
    assert "skill_gate" in d4.violated_gates


# ---------------------------------------------------------------------------
# 6. End-to-End Closed-Loop NS-RSI v2 Step on a Tiny PyTorch LoRA Model
# ---------------------------------------------------------------------------


class _TinyLoRALinear(nn.Module):
    """Minimal frozen-fp16 base + trainable-fp32 LoRA module matching PEFT layout."""

    def __init__(self, in_features: int, out_features: int, r: int = 4) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.base.weight.requires_grad_(False)
        self.base.weight.data = self.base.weight.data.to(dtype=torch.float16)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(in_features, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, out_features, bias=False)})
        nn.init.normal_(self.lora_A["default"].weight, std=0.05)
        nn.init.normal_(self.lora_B["default"].weight, std=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = torch.nn.functional.linear(x.to(dtype=torch.float16), self.base.weight).to(x.dtype)
        lora_out = self.lora_B["default"](self.lora_A["default"](x))
        return base_out + lora_out


class _TinyLoRAModel(nn.Module):
    def __init__(self, d_in: int = 24, d_out: int = 12, r: int = 4) -> None:
        super().__init__()
        self.proj = _TinyLoRALinear(d_in, d_out, r=r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def test_end_to_end_closed_loop_ns_rsi_v2_on_tiny_pytorch_model() -> None:
    torch.manual_seed(2026)
    model = _TinyLoRAModel(d_in=24, d_out=12, r=4)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=5e-2
    )

    # Gen-0 retention anchors (rank-6 subspace in R^24)
    x_ret = torch.randn(6, 24, dtype=torch.float32)
    with torch.no_grad():
        y_ret_gen0 = model(x_ret).clone()

    # Step 1: Fit Gen-0 FD null-space hook manager
    hooks = FrequentDirectionsHookManager(
        target_suffixes=("proj",),
        sketch_rank=8,
        dtype="float64",
        energy_threshold=1.0,
        max_lora_b_norm=0.5,
        lora_b_damping=0.5,
    )
    records_gen0 = hooks.fold_from_model(model, [x_ret], generation=0, label="gen0_retention")
    assert "proj" in records_gen0
    assert hooks.projectors["proj"].rank == 6

    # Step 2: Zero-label self-play proposes & verifies a symbolic task
    self_play = ClosedLoopSelfPlayEngine(initial_difficulty=1, seed=7)
    tasks = self_play.propose_tasks(n_tasks=2, families=("symbolic",))
    sp_round = self_play.run_self_play_round(
        lambda t, k: [
            f"ANSWER: {(t.verifier_spec['d'] - t.verifier_spec['b']) // (t.verifier_spec['a'] - t.verifier_spec['c'])}"
            for _ in range(k)
        ],
        n_tasks=2,
        k_samples=2,
        families=("symbolic",),
    )
    assert sp_round.pass_at_k == 1.0
    assert len(sp_round.verified_traces) == 2

    # Step 3: Initialize Tri-Gate controller at Gen-0
    ctrl = TriGateRSIController(
        max_delta_nll=0.03,
        max_retention_drop_pp=1.0,
        min_skill_delta_pp=0.0,
        min_diversity_ratio=0.5,
    )
    ctrl.set_baseline(
        snapshot_model_state(model),
        TriGateMetrics(retention_nll=1.20, retention_acc=0.85, skill_acc=0.40, diversity_ratio=1.0),
    )

    # Step 4: Online self-rewriting step on verified skill batch (orthogonal to x_ret via FD projection)
    x_skill = torch.randn(8, 24, dtype=torch.float32)
    target_skill = torch.randn(8, 12, dtype=torch.float32)

    # Freeze lora_B for exact first-order null-space invariance check on lora_A update
    lora_a_before = model.proj.lora_A["default"].weight.detach().clone()
    optimizer.zero_grad()
    loss = nn.functional.mse_loss(model(x_skill), target_skill)
    loss.backward()

    projected_count = hooks.project_gradients(model)
    assert projected_count == 1

    # Verify projected lora_A gradient is orthogonal to Gen-0 retention anchors
    ga_grad = model.proj.lora_A["default"].weight.grad.detach()
    grad_leak = float(torch.linalg.norm(ga_grad @ x_ret.T).item())
    assert grad_leak < 1e-5, f"Expected projected lora_A grad leak < 1e-5, got {grad_leak:.3e}"

    # Verify lora_B gradient respects trust-region norm clip
    gb_grad = model.proj.lora_B["default"].weight.grad.detach()
    assert float(torch.linalg.norm(gb_grad).item()) <= 0.5 + 1e-5

    optimizer.step()
    assert not torch.allclose(model.proj.lora_A["default"].weight.detach(), lora_a_before)

    # Step 5: Gate acceptance with Tri-Gate controller & fold Gen-1 verified activations
    dec1 = ctrl.evaluate_and_gate(
        generation=1,
        candidate_metrics=TriGateMetrics(
            retention_nll=1.205,
            retention_acc=0.85,
            skill_acc=0.55,
            diversity_ratio=0.90,
        ),
        candidate_snapshot=snapshot_model_state(model),
        model=model,
        optimizer=optimizer,
    )
    assert dec1.accepted is True

    # Fold Gen-1 verified activations so Gen-2 cannot overwrite Gen-0 OR Gen-1
    records_gen1 = hooks.fold_from_model(model, [x_skill], generation=1, label="gen1_verified_skill")
    assert records_gen1["proj"].generation == 1
    assert len(hooks.projectors["proj"].fold_history) == 2

    # Ensure Gen-0 outputs were not destroyed (bounded perturbation from damped lora_B)
    with torch.no_grad():
        y_ret_gen1 = model(x_ret)
    assert torch.isfinite(y_ret_gen1).all()
    assert float(torch.linalg.norm(y_ret_gen1 - y_ret_gen0).item()) < 2.0
