"""Deterministic CPU unit & micro-looped-MoE integration test suite for NS-RSI.

Verifies:
  (a) Exact null-space orthogonality ||P_null g_ret|| < 1e-6 for SVD and QR modes,
      plus linear weight-update invariance ||dW_proj X_ret||_F < 1e-6.
  (b) Positive held-out skill gain across multi-generation RSI updates in a
      deterministic MicroLoopedMoE with bounded retention drift (< 1.0 pp,
      delta_nll < 0.03), outperforming the frozen-expert rse_looper baseline.
  (c) Hard rollback gate triggers when delta_nll exceeds threshold (0.03) or
      retention accuracy drop exceeds 1.0 pp, restoring exact pre-update weights.
  (d) Notebook JSON validity and author attribution integrity.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ns_rsi.dense_rsi import DenseRSIConfig, NSDenseRSIRunner
from ns_rsi.moe_rsi import MicroLoopedMoE, MoERSIConfig, NSMoERSIRunner, RouterAwareExpertProjector
from ns_rsi.nullspace import GatedRollbackController, NullSpaceProjector, RetentionMetrics

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("method", ["svd", "qr"])
def test_nullspace_orthogonality_vectors_and_matrices(method: str) -> None:
    """Verify ||P_null g_ret|| < 1e-6 and idempotence P_null^2 == P_null."""
    rng = np.random.default_rng(123)
    dim = 32
    n_anchors = 10
    G_ret = rng.normal(size=(dim, n_anchors))

    proj = NullSpaceProjector(method=method, energy_threshold=1.0).fit(
        G_ret, columns_are_samples=True
    )
    assert proj.rank == n_anchors

    # (1) Every retention vector g_ret must vanish under P_null
    for i in range(n_anchors):
        g_ret = G_ret[:, i]
        residual = float(np.linalg.norm(proj.project(g_ret)))
        assert residual < 1e-6, f"Expected ||P_null g_ret|| < 1e-6, got {residual}"

    # (2) Batch residual ||P_null G_ret||_F < 1e-6
    assert proj.orthogonality_residual(G_ret) < 1e-6

    # (3) Any projected candidate gradient is strictly orthogonal to G_ret
    g_cand = rng.normal(size=(dim,))
    g_proj = proj.project(g_cand)
    cross_norm = float(np.linalg.norm(G_ret.T @ g_proj))
    assert cross_norm < 1e-6
    # Non-trivial component survives in the 22D orthogonal complement
    assert float(np.linalg.norm(g_proj)) > 0.5

    # (4) Right-side weight update projection: dW_proj @ X_ret == 0
    dW = rng.normal(size=(8, dim))
    dW_proj = proj.project(dW, side="right")
    activation_drift = float(np.linalg.norm(dW_proj @ G_ret))
    assert activation_drift < 1e-6

    # (5) Idempotence and symmetry of dense P_null
    P = proj.projector_matrix()
    assert np.linalg.norm(P @ P - P) < 1e-10
    assert np.linalg.norm(P - P.T) < 1e-10


def _make_disjoint_subspace_tasks(seed: int = 7):
    """Build deterministic retention (MMLU/ARC proxy) and skill (MATH proxy) datasets.

    Retention features occupy an 8D subspace of R^24; held-out skill features
    occupy a complementary 16D subspace with realistic shared router traffic.
    """
    rng = np.random.default_rng(seed)
    d_in = 24
    n_classes = 4

    # Orthonormal basis splitting R^24 into 8D retention subspace and 16D skill subspace
    Q, _ = np.linalg.qr(rng.normal(size=(d_in, d_in)))
    U_ret = Q[:, :8]
    U_skill = Q[:, 8:]

    # Ground-truth linear classifiers in each subspace
    W_true_ret = rng.normal(0.0, 1.5, size=(8, n_classes))
    W_true_skill = rng.normal(0.0, 1.5, size=(16, n_classes))

    def sample_ret(n: int):
        z = rng.normal(size=(n, 8))
        X = z @ U_ret.T
        y = np.argmax(z @ W_true_ret, axis=1)
        return X, y

    def sample_skill(n: int):
        z = rng.normal(size=(n, 16))
        X = z @ U_skill.T
        y = np.argmax(z @ W_true_skill, axis=1)
        return X, y

    X_ret_train, y_ret_train = sample_ret(240)
    X_ret_eval, y_ret_eval = sample_ret(120)
    X_skill_train, y_skill_train = sample_skill(320)
    X_skill_eval, y_skill_eval = sample_skill(160)
    return (
        X_ret_train,
        y_ret_train,
        X_ret_eval,
        y_ret_eval,
        X_skill_train,
        y_skill_train,
        X_skill_eval,
        y_skill_eval,
    )


def test_micro_looped_moe_multigen_rsi_gain_and_bounded_drift() -> None:
    """Verify positive held-out skill gain across multi-gen RSI with bounded retention drift."""
    (
        X_ret_train,
        y_ret_train,
        X_ret_eval,
        y_ret_eval,
        X_skill_train,
        y_skill_train,
        X_skill_eval,
        y_skill_eval,
    ) = _make_disjoint_subspace_tasks(seed=14)

    # Pre-train gen-0 MicroLoopedMoE on retention task
    base_moe = MicroLoopedMoE(d_in=24, d_out=4, num_experts=4, top_k=2, num_loops=2, seed=42)
    base_moe.fit_retention_baseline(X_ret_train, y_ret_train, steps=100, lr=0.35)
    base_state = base_moe.state_dict()

    ret_nll_0, ret_acc_0 = base_moe.evaluate(X_ret_eval, y_ret_eval)
    skill_nll_0, skill_acc_0 = base_moe.evaluate(X_skill_eval, y_skill_eval)
    assert ret_acc_0 >= 0.80, f"Gen-0 retention baseline too weak: {ret_acc_0:.3f}"

    # Fit router-aware per-expert null-space projector on retention activations
    _, ret_gates = base_moe.forward(X_ret_train)
    expert_proj = RouterAwareExpertProjector(
        num_experts=4, method="svd", energy_threshold=1.0
    ).fit_from_routed_activations(X_ret_train, ret_gates)

    # Run 4 generations of NS-MoE-RSI with GatedRollbackController
    ns_moe = MicroLoopedMoE(d_in=24, d_out=4, num_experts=4, top_k=2, num_loops=2, seed=42)
    ns_moe.load_state_dict(base_state)
    controller = GatedRollbackController(max_delta_nll=0.03, max_retention_drop_pp=1.0)
    controller.set_baseline(
        ns_moe.state_dict(),
        RetentionMetrics(retention_nll=ret_nll_0, retention_acc=ret_acc_0, skill_acc=skill_acc_0),
    )

    skill_accs = [skill_acc_0]
    for gen in range(1, 5):
        ns_moe.rsi_step(
            X_skill_train,
            y_skill_train,
            projector=expert_proj,
            freeze_experts=False,
            steps=30,
            lr=0.35,
        )
        ret_nll_g, ret_acc_g = ns_moe.evaluate(X_ret_eval, y_ret_eval)
        _, skill_acc_g = ns_moe.evaluate(X_skill_eval, y_skill_eval)
        decision = controller.evaluate_and_gate(
            generation=gen,
            candidate_metrics=RetentionMetrics(
                retention_nll=ret_nll_g,
                retention_acc=ret_acc_g,
                skill_acc=skill_acc_g,
            ),
            candidate_snapshot=ns_moe.state_dict(),
            restore_fn=ns_moe.load_state_dict,
        )
        assert decision.accepted, f"Gen {gen} unexpectedly rejected: {decision.reason}"
        assert decision.delta_nll < 0.03
        assert decision.retention_drift_pp < 1.0
        skill_accs.append(skill_acc_g)

    # Compare against frozen-expert rse_looper baseline
    frozen_moe = MicroLoopedMoE(d_in=24, d_out=4, num_experts=4, top_k=2, num_loops=2, seed=42)
    frozen_moe.load_state_dict(base_state)
    for _ in range(4):
        frozen_moe.rsi_step(
            X_skill_train, y_skill_train, projector=None, freeze_experts=True, steps=30, lr=0.35
        )
    _, frozen_skill_acc = frozen_moe.evaluate(X_skill_eval, y_skill_eval)

    # NS-MoE-RSI must deliver substantial held-out skill gain & beat frozen-expert baseline
    ns_gain_pp = (skill_accs[-1] - skill_acc_0) * 100.0
    margin_over_frozen_pp = (skill_accs[-1] - frozen_skill_acc) * 100.0
    assert ns_gain_pp >= 25.0, f"Expected >= +25 pp held-out skill gain, got +{ns_gain_pp:.2f} pp"
    assert margin_over_frozen_pp >= 20.0, (
        f"Expected NS-MoE-RSI to beat frozen-expert baseline by >=20 pp, got +{margin_over_frozen_pp:.2f} pp"
    )


def test_rollback_gate_triggers_on_delta_nll_and_restores_weights() -> None:
    """Verify rollback gate rejects update when delta_nll > 0.03 and restores exact weights."""
    model_state = {"w": np.array([1.0, -2.0, 3.0], dtype=np.float64)}
    controller = GatedRollbackController(max_delta_nll=0.03, max_retention_drop_pp=1.0)
    controller.set_baseline(
        model_state,
        RetentionMetrics(retention_nll=1.200, retention_acc=0.750, skill_acc=0.300),
    )

    # Valid generation 1: delta_nll = 0.012 <= 0.03, drift = 0.4 pp <= 1.0 pp
    model_state["w"] = np.array([1.2, -1.8, 3.1], dtype=np.float64)
    d1 = controller.evaluate_and_gate(
        generation=1,
        candidate_metrics=RetentionMetrics(retention_nll=1.212, retention_acc=0.746, skill_acc=0.420),
        candidate_snapshot=model_state,
        restore_fn=lambda snap: model_state.update(snap),
    )
    assert d1.accepted is True
    assert np.allclose(model_state["w"], [1.2, -1.8, 3.1])

    # Destructive generation 2: delta_nll = 0.085 > 0.03 -> MUST trigger rollback to gen-1 weights
    model_state["w"] = np.array([9.9, 9.9, 9.9], dtype=np.float64)
    d2 = controller.evaluate_and_gate(
        generation=2,
        candidate_metrics=RetentionMetrics(retention_nll=1.285, retention_acc=0.745, skill_acc=0.550),
        candidate_snapshot=model_state,
        restore_fn=lambda snap: model_state.update(snap),
    )
    assert d2.accepted is False
    assert "delta_nll=" in d2.reason
    assert np.allclose(model_state["w"], [1.2, -1.8, 3.1]), "Weights were not restored on rollback!"


def test_receipt_export_and_notebooks_valid(tmp_path: Path) -> None:
    """Verify JSON receipt export for both runners and valid nbformat JSON for Colab notebooks."""
    dense_runner = NSDenseRSIRunner(DenseRSIConfig(receipt_path=str(tmp_path / "dense.json")))
    moe_runner = NSMoERSIRunner(MoERSIConfig(receipt_path=str(tmp_path / "moe.json")))

    p1 = dense_runner.export_receipt([], extra_metadata={"env": "cpu-test"})
    p2 = moe_runner.export_receipt([], extra_metadata={"env": "cpu-test"})
    assert json.loads(p1.read_text(encoding="utf-8"))["algorithm"] == "NS-Dense-RSI"
    assert json.loads(p2.read_text(encoding="utf-8"))["algorithm"] == "NS-MoE-RSI"

    nb_dir = REPO_ROOT / "notebooks"
    expected_notebooks = [
        nb_dir / "ns_dense_rsi_qwen_t4.ipynb",
        nb_dir / "ns_moe_rsi_olmoe_t4.ipynb",
    ]
    for nb_path in expected_notebooks:
        assert nb_path.exists(), f"Missing notebook: {nb_path}"
        nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb_data["nbformat"] == 4
        assert len(nb_data["cells"]) >= 4
        header_src = "".join(nb_data["cells"][0]["source"])
        assert "Shlok Bendkule (l4rp7)" in header_src
        assert "0009-0004-8376-4387" in header_src
