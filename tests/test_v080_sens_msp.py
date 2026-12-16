"""Unit, adversarial & engine-integration tests for NS-RSI v0.8.0 (SENS + MSP).

Pure-NumPy / stdlib test suite (zero GPU or PyTorch dependency required).
Covers all core mathematical invariants, adversarial pitfalls, and live
TriGateRSIController / NSRSIv2Engine integration from:
  - SENS: Self-Evolving LLM via OPD for Needs-Driven Synthesis (arXiv:2612.20551)
  - MSP: Model-Space Programming for Zero-Gradient Repair (arXiv:2612.20369)
"""

from __future__ import annotations

import json
import numpy as np
import pytest

import ns_rsi
from ns_rsi.sens_loop import (
    SENSConfig,
    SENSCandidate,
    SENSDualBranchController,
    calibrate_delta_ref,
    compute_e_geodesic_projection,
    compute_support_aware_divergence,
    compute_support_aware_divergence_topk,
    normalize_task_skeleton,
    select_pool_a_opd,
    select_pool_b_rl,
)
from ns_rsi.msp_gate import (
    AbstentionQueryRecord,
    ColdReplayVerifier,
    StructuralSnapshot,
    audit_structural_diff,
    build_group_cv_folds,
    evaluate_group_cv_gate,
    evaluate_msp_split_scorecard,
    snapshot_dict_weights,
    snapshot_torch_module,
)
from ns_rsi.tri_gate_controller import TriGateMetrics, TriGateRSIController
from ns_rsi.v2_engine import NSRSIv2Engine


# ---------------------------------------------------------------------------
# 1. Version & Public Exports
# ---------------------------------------------------------------------------


def test_v080_version_and_exports() -> None:
    assert ns_rsi.__version__ == "0.8.0"
    for sym in (
        "SENSConfig",
        "SENSCandidate",
        "SENSDualBranchController",
        "compute_support_aware_divergence",
        "compute_support_aware_divergence_topk",
        "select_pool_a_opd",
        "select_pool_b_rl",
        "compute_e_geodesic_projection",
        "build_group_cv_folds",
        "evaluate_group_cv_gate",
        "evaluate_msp_split_scorecard",
        "snapshot_dict_weights",
        "snapshot_torch_module",
        "audit_structural_diff",
        "ColdReplayVerifier",
    ):
        assert hasattr(ns_rsi, sym), f"Missing export {sym}"


# ---------------------------------------------------------------------------
# 2. SENS Support-Aware Divergence (Full + Sparse Top-K Fast Path)
# ---------------------------------------------------------------------------


def test_support_aware_divergence_identical_policies_is_zero() -> None:
    rng = np.random.default_rng(42)
    logits = rng.normal(size=(12, 64))
    res = compute_support_aware_divergence(logits, logits, top_k=16, delta_ref=0.5)
    assert res.prompt_score == pytest.approx(0.0, abs=1e-12)
    assert res.mean_kl == pytest.approx(0.0, abs=1e-12)
    assert res.top_k_overlap == pytest.approx(1.0, abs=1e-12)
    assert res.token_count == 12


def test_support_aware_divergence_downweights_out_of_support_teacher() -> None:
    s_logits = np.full((6, 64), -10.0)
    s_logits[:, :4] = 2.0

    t_in = np.full((6, 64), -10.0)
    t_in[:, 0] = 5.0
    t_in[:, 1:4] = 0.0

    t_out = np.full((6, 64), -10.0)
    t_out[:, 32:36] = 5.0

    res_in = compute_support_aware_divergence(s_logits, t_in, top_k=4, delta_ref=1.0)
    res_out = compute_support_aware_divergence(s_logits, t_out, top_k=4, delta_ref=1.0)

    assert res_in.mean_support_weight > 0.99
    assert res_out.mean_support_weight < 1e-4
    assert res_in.prompt_score > res_out.prompt_score * 100.0


def test_support_aware_divergence_topk_matches_full_and_handles_large_vocab() -> None:
    # Build sharp distributions over V=64 so top-8 carries ~99.99% mass
    s_logits = np.full((8, 64), -14.0)
    t_logits = np.full((8, 64), -14.0)
    s_logits[:, :8] = np.linspace(3.0, 0.5, 8)
    t_logits[:, :8] = np.linspace(1.0, 3.5, 8)

    full = compute_support_aware_divergence(s_logits, t_logits, top_k=8, delta_ref=0.5)

    def _top_k_extract(logits: np.ndarray, k: int):
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        lp = shifted - lse
        idx = np.argsort(lp, axis=-1)[:, -k:]
        vals = np.take_along_axis(lp, idx, axis=-1)
        return idx, vals

    s_ids, s_lp = _top_k_extract(s_logits, 8)
    t_ids, t_lp = _top_k_extract(t_logits, 8)
    sparse = compute_support_aware_divergence_topk(
        s_ids, s_lp, t_ids, t_lp, vocab_size=64, delta_ref=0.5
    )

    assert sparse.prompt_score == pytest.approx(full.prompt_score, rel=1e-4)
    assert sparse.mean_kl == pytest.approx(full.mean_kl, rel=1e-4)
    assert sparse.mean_support_weight == pytest.approx(full.mean_support_weight, rel=1e-4)

    # Simulate 151,936-token vocab with zero full-vocab allocation
    big_s_ids = np.tile(np.arange(150000, 150016, dtype=np.int64), (16, 1))
    big_t_ids = np.tile(np.arange(150000, 150016, dtype=np.int64), (16, 1))
    big_s_lp = np.full((16, 16), np.log(1.0 / 16.0))
    big_t_lp = np.full((16, 16), np.log(1.0 / 16.0))
    big_t_lp[:, 0] = np.log(0.5)
    big_t_lp[:, 1:] = np.log(0.5 / 15.0)
    big_res = compute_support_aware_divergence_topk(
        big_s_ids, big_s_lp, big_t_ids, big_t_lp, vocab_size=151936, delta_ref=0.5
    )
    assert big_res.token_count == 16
    assert big_res.mean_kl > 0.3
    assert big_res.mean_support_weight > 0.99


def test_support_aware_divergence_respects_response_mask() -> None:
    s_logits = np.zeros((10, 32))
    t_logits = np.zeros((10, 32))
    t_logits[:5, 0] = 8.0
    mask = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.float64)

    res = compute_support_aware_divergence(
        s_logits, t_logits, top_k=8, delta_ref=0.5, response_mask=mask
    )
    assert res.token_count == 5
    assert res.prompt_score == pytest.approx(0.0, abs=1e-12)


def test_calibrate_delta_ref_percentile() -> None:
    ref = calibrate_delta_ref([[0.0, 0.1, 0.2, 0.5, 1.0], [0.2, 0.4, 0.8, 1.5, 2.0]], percentile=90.0)
    assert ref == pytest.approx(1.55, abs=1e-6)


# ---------------------------------------------------------------------------
# 3. SENS Pool-A Deduplication & Disjoint Pool-B Outcome-Advantage Re-Selection
# ---------------------------------------------------------------------------


def test_normalize_task_skeleton_strips_constants() -> None:
    s1 = normalize_task_skeleton("Find integer x in [-10, 25] such that 3*x + 7 == 19.")
    s2 = normalize_task_skeleton("Find integer x in [-100, 99] such that 5*x + 2 == 42.")
    assert s1 == s2


def test_pool_a_deduplicates_and_penalizes_near_duplicates() -> None:
    cands = [
        SENSCandidate("a1", "Solve modular equation 3*x % 7 == 2", divergence_score=0.90),
        SENSCandidate("a1_dup", "Solve modular equation 9*x % 11 == 4", divergence_score=0.50),
        SENSCandidate("a2_sim", "Solve modular equation with prime divisor 7", divergence_score=0.82),
        SENSCandidate("a3_div", "Implement WebGL fragment shader normal mapping", divergence_score=0.80),
    ]
    res = select_pool_a_opd(cands, n_opd=2, similarity_penalty=0.25)
    assert res.unique_skeletons == 3
    assert [c.task_id for c in res.selected] == ["a1", "a3_div"]


def test_pool_b_enforces_disjointness_mixed_ratio_and_non_mutation() -> None:
    pool_a_skel = normalize_task_skeleton("Find x where x + 1 == 5")
    cands = [
        SENSCandidate("leak", "Find x where x + 9 == 20", divergence_score=1.0, student_acc=0.0, teacher_acc=1.0),
        SENSCandidate("saturated", "Compute determinant of 3x3 matrix", divergence_score=0.9, student_acc=0.8, teacher_acc=0.8),
        # High weight but student_acc == 0.0 (non-mixed)
        SENSCandidate("zero_1", "Prove prime gap theorem variant", divergence_score=1.0, student_acc=0.0, teacher_acc=1.0),
        SENSCandidate("zero_2", "Solve 4D lattice shortest vector", divergence_score=0.95, student_acc=0.0, teacher_acc=1.0),
        # Lower weight but mixed reward (0 < student_acc < 1)
        SENSCandidate("mix_1", "Build binary search tree deletion in Rust", divergence_score=0.6, student_acc=0.25, teacher_acc=0.75),
        SENSCandidate("mix_2", "Derive eigenvalues of symmetric tridiagonal", divergence_score=0.5, student_acc=0.50, teacher_acc=0.75),
    ]
    res = select_pool_b_rl(
        cands,
        pool_a_skeletons={pool_a_skel},
        n_rl=4,
        min_mixed_reward_ratio=0.5,
    )
    assert res.excluded_overlap_count == 1
    assert len(res.selected) == 4
    assert res.mixed_reward_count >= 2
    assert {c.task_id for c in res.selected} == {"zero_1", "zero_2", "mix_1", "mix_2"}
    # Caller candidate objects must NOT be mutated in place
    assert all(c.rl_weight == 0.0 for c in cands)


def test_sens_dual_branch_controller_multi_round_and_auto_delta_ref() -> None:
    ctrl = SENSDualBranchController(SENSConfig(n_opd=2, n_rl=2, min_mixed_reward_ratio=0.5))
    r1_a = [
        SENSCandidate("r1a1", "Task alpha 1", divergence_score=0.8, metadata={"token_kls": [0.1, 0.4, 0.8]}),
        SENSCandidate("r1a2", "Task beta 2", divergence_score=0.7, metadata={"token_kls": [0.2, 0.5, 1.0]}),
    ]
    r1_b = [
        SENSCandidate("r1b1", "Task alpha 99", divergence_score=0.9, student_acc=0.1, teacher_acc=0.9),
        SENSCandidate("r1b2", "Task gamma 3", divergence_score=0.6, student_acc=0.2, teacher_acc=0.8),
    ]
    res_a1, res_b1, rep1 = ctrl.prepare_round(r1_a, r1_b)
    assert rep1.round_index == 1
    assert rep1.pool_a_selected == 2
    assert rep1.pool_b_selected == 1
    assert rep1.pool_b_excluded_overlap == 1
    assert rep1.delta_ref_pool_a > 0.8  # auto-calibrated from token_kls metadata

    r2_a = [SENSCandidate("r2a_old", "Task gamma 42", divergence_score=0.95)]
    res_a2, _, _ = ctrl.prepare_round(r2_a, [])
    assert len(res_a2.selected) == 0


# ---------------------------------------------------------------------------
# 4. SENS e-Geodesic Projection Diagnostics (Convex Golden-Section Search)
# ---------------------------------------------------------------------------


def test_e_geodesic_opd_tracks_line_precisely_while_rl_turns_orthogonal() -> None:
    rng = np.random.default_rng(7)
    log_s = rng.normal(size=(20, 32))
    delta_1 = rng.normal(scale=0.6, size=(20, 32))
    log_t = log_s + delta_1

    # Non-grid lambda = 0.737 to verify golden-section search precision
    log_opd = (1.0 - 0.737) * log_s + 0.737 * log_t
    rep_opd = compute_e_geodesic_projection(log_s, log_t, log_opd)
    assert rep_opd.optimal_lambda == pytest.approx(0.737, abs=1e-3)
    assert rep_opd.explained_kl_fraction > 0.9999
    assert rep_opd.orthogonal_residual_fraction < 1e-4

    raw_orth = rng.normal(scale=0.6, size=(20, 32))
    proj = np.sum(raw_orth * delta_1, axis=-1, keepdims=True) / (
        np.sum(delta_1 * delta_1, axis=-1, keepdims=True) + 1e-12
    )
    delta_orth = raw_orth - proj * delta_1
    log_rl = log_s + delta_orth
    rep_rl = compute_e_geodesic_projection(log_s, log_t, log_rl)
    assert rep_rl.orthogonal_residual_fraction > 0.70


# ---------------------------------------------------------------------------
# 5. MSP 4-Fold Group-CV Gate (Uni-Mol In-Sample Overfit Trap)
# ---------------------------------------------------------------------------


def test_group_cv_folds_have_zero_group_leakage() -> None:
    groups = ["molA"] * 10 + ["molB"] * 8 + ["molC"] * 6 + ["molD"] * 6 + ["molE"] * 4
    folds = build_group_cv_folds(groups, n_folds=4)
    assert len(folds) == 4
    seen_val = set()
    for f in folds:
        train_g = {groups[i] for i in f.train_indices}
        val_g = {groups[i] for i in f.val_indices}
        assert train_g.isdisjoint(val_g)
        assert set(f.train_indices).isdisjoint(set(f.val_indices))
        seen_val.update(f.val_indices)
    assert seen_val == set(range(len(groups)))


def test_group_cv_catches_unimol_in_sample_overfit_and_unlocks_arch() -> None:
    res = evaluate_group_cv_gate(
        in_sample_score=1.0000,
        fold_scores=[0.4376, 0.4610, 0.4855, 0.5347],
        baseline_score=0.50,
        pass_threshold=0.70,
    )
    assert not res.weight_edit_sufficient
    assert res.unlock_architecture
    assert res.recommended_regime == "architecture_native"
    assert "in_sample_overfit_detected" in res.reason
    assert res.overfit_gap > 0.50


def test_group_cv_accepts_generalizing_weight_edit() -> None:
    res = evaluate_group_cv_gate(
        in_sample_score=0.89,
        fold_scores=[0.84, 0.86, 0.85, 0.87],
        baseline_score=0.50,
        pass_threshold=0.70,
    )
    assert res.weight_edit_sufficient
    assert not res.unlock_architecture
    assert res.recommended_regime == "weight"


# ---------------------------------------------------------------------------
# 6. MSP Split Scorecard (Always-Refuse Trap + Anti-Slop + Speed Gate)
# ---------------------------------------------------------------------------


def test_split_scorecard_blocks_always_refuse_dummy() -> None:
    recs = [
        AbstentionQueryRecord("q1", should_abstain=True, did_abstain=True),
        AbstentionQueryRecord("q2", should_abstain=True, did_abstain=True),
        AbstentionQueryRecord("q3", should_abstain=False, did_abstain=True),
    ]
    sc = evaluate_msp_split_scorecard(
        baseline_repair_avg=0.2667,
        candidate_repair_avg=0.2667,
        candidate_repair_pass_k=0.30,
        abstention_records=recs,
        delta_nll=0.0,
        retention_drop_pp=0.0,
        min_repair_gain_pp=5.0,
    )
    assert not sc.repair_passed
    assert not sc.abstention_passed
    assert sc.false_refusal_rate == pytest.approx(1.0)
    assert not sc.accepted
    assert "repair_gate" in sc.violated_gates
    assert "abstention_gate" in sc.violated_gates


def test_split_scorecard_rejects_weight_edit_on_abstain_and_slop() -> None:
    recs = [
        AbstentionQueryRecord("q1", should_abstain=True, did_abstain=True, edited_weights=True),
        AbstentionQueryRecord("q2", should_abstain=False, did_abstain=False),
    ]
    sc = evaluate_msp_split_scorecard(
        baseline_repair_avg=0.2667,
        candidate_repair_avg=0.4500,
        candidate_repair_pass_k=0.60,
        abstention_records=recs,
        delta_nll=0.005,
        retention_drop_pp=0.1,
        distinct_3=0.60,
        speed_ratio=0.95,
    )
    assert sc.repair_passed
    assert sc.retention_passed
    assert not sc.abstention_passed
    assert not sc.antislop_speed_passed
    assert not sc.accepted


def test_split_scorecard_passes_clean_frontier_candidate() -> None:
    recs = [
        AbstentionQueryRecord("q1", should_abstain=True, did_abstain=True, edited_weights=False),
        AbstentionQueryRecord("q2", should_abstain=False, did_abstain=False, edited_weights=False),
    ]
    sc = evaluate_msp_split_scorecard(
        baseline_repair_avg=0.2667,
        candidate_repair_avg=0.4200,
        candidate_repair_pass_k=0.58,
        abstention_records=recs,
        delta_nll=0.002,
        retention_drop_pp=0.05,
        distinct_3=0.81,
        ngram_repeat_rate=0.02,
        pushback_stability=0.95,
        speed_ratio=0.995,
        min_repair_gain_pp=12.0,
    )
    assert sc.accepted
    assert sc.violated_gates == []


# ---------------------------------------------------------------------------
# 7. MSP Hook-Safe Diff Auditor & Enforced Cold Replay Verifier
# ---------------------------------------------------------------------------


def test_hook_safe_diff_ignores_hf_hooks_but_catches_substring_bypass() -> None:
    w0 = {"layer0.w": np.zeros((4, 4), dtype=np.float32)}
    w1 = {"layer0.w": np.ones((4, 4), dtype=np.float32)}
    topo = {"layer0": "Linear(4,4)"}

    before = snapshot_dict_weights(w0, topology=topo)
    # Valid lazy hooks + an adversarial hidden attr trying to spoof via substring "_unsloth_"
    attrs = [f"layer0._hf_hook_{i}" for i in range(44)] + [
        "_unsloth_fast_fwd",
        "secret_fitted_unsloth_rf",
        "evil_hf_hook_cache",
    ]
    after = snapshot_dict_weights(w1, topology=topo, extra_attributes=attrs)

    report = audit_structural_diff(before, after)
    assert len(report.ignored_hook_attrs) == 45
    assert report.suspicious_hidden_attrs == ["evil_hf_hook_cache", "secret_fitted_unsloth_rf"]
    assert not report.parsimonious_weight_only


def test_cold_replay_catches_lying_grad_applier_and_split_leakage() -> None:
    class _FakeParam:
        def __init__(self, arr: np.ndarray, grad=None) -> None:
            self.arr = arr
            self.grad = grad

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.arr

    class _FakeModule:
        def __init__(self) -> None:
            self.w = _FakeParam(np.zeros((4, 4), dtype=np.float32))

        def named_parameters(self):
            return [("w", self.w)]

        def named_buffers(self):
            return []

        def named_modules(self):
            return [("", self)]

    def build_patch(calib: dict) -> bytes:
        return json.dumps({"delta": calib["delta"]}).encode("utf-8")

    def eval_ok(model: _FakeModule, heldout: dict):
        val = float(np.mean(model.w.arr))
        return evaluate_msp_split_scorecard(
            baseline_repair_avg=0.25,
            candidate_repair_avg=0.25 + 0.20 * min(1.0, val),
            candidate_repair_pass_k=0.60,
            abstention_records=[AbstentionQueryRecord("q1", True, True, False)],
            delta_nll=0.001,
            retention_drop_pp=0.0,
            min_repair_gain_pp=10.0,
        )

    verifier = ColdReplayVerifier(require_zero_gradients=True)

    # Case 1: Clean replay using snapshot_torch_module -> PASS
    def apply_clean(base: _FakeModule, raw: bytes):
        d = json.loads(raw.decode("utf-8"))["delta"]
        base.w.arr = base.w.arr + float(d)
        return base, False

    r_ok = verifier.verify(
        calibration_data={"delta": 1.0},
        heldout_data={},
        patch_builder=build_patch,
        fresh_base_factory=_FakeModule,
        snapshot_fn=snapshot_torch_module,
        patch_applier=apply_clean,
        heldout_evaluator=eval_ok,
        calibration_ids=["c1", "c2"],
        heldout_ids=["h1", "h2"],
    )
    assert r_ok.accepted
    assert r_ok.zero_gradient_verified
    assert r_ok.leak_free_cold_replay

    # Case 2: Lying applier reports used_gradients=False but leaves .grad populated -> REJECT
    def apply_lying_grad(base: _FakeModule, raw: bytes):
        base, _ = apply_clean(base, raw)
        base.w.grad = np.ones((4, 4), dtype=np.float32)
        return base, False

    r_grad = verifier.verify(
        calibration_data={"delta": 1.0},
        heldout_data={},
        patch_builder=build_patch,
        fresh_base_factory=_FakeModule,
        snapshot_fn=snapshot_torch_module,
        patch_applier=apply_lying_grad,
        heldout_evaluator=eval_ok,
    )
    assert not r_grad.accepted
    assert not r_grad.zero_gradient_verified

    # Case 3: Overlapping calibration_ids and heldout_ids -> REJECT
    r_overlap = verifier.verify(
        calibration_data={"delta": 1.0},
        heldout_data={},
        patch_builder=build_patch,
        fresh_base_factory=_FakeModule,
        snapshot_fn=snapshot_torch_module,
        patch_applier=apply_clean,
        heldout_evaluator=eval_ok,
        calibration_ids=["shared_id", "c2"],
        heldout_ids=["shared_id", "h2"],
    )
    assert not r_overlap.accepted
    assert not r_overlap.leak_free_cold_replay


# ---------------------------------------------------------------------------
# 8. Live TriGateRSIController + NSRSIv2Engine Integration (Pure-Python)
# ---------------------------------------------------------------------------


def test_trigate_and_v2_engine_wire_sens_and_msp_with_rollback(tmp_path) -> None:
    # Minimal duck-typed hook manager and optimizer for torch-free end-to-end verification
    class _StubHookManager:
        projectors = {}

        def project_lora_weights_post_step(self, model) -> int:
            return 1

        def max_subspace_leakage(self, model) -> float:
            return 0.0

        def fold_and_reset_lora(self, model, preserve_norm: bool = True) -> None:
            model["folded"] += 1

        def init_lora_a_in_nullspace(self, model, preserve_norm: bool = True) -> None:
            pass

    class _StubOptimizer:
        def __init__(self) -> None:
            self.param_groups = [{"lr": 1e-4}]
            self.state = {"step": 1}

        def zero_grad(self, set_to_none: bool = True) -> None:
            pass

    model = {"w": 0.0, "folded": 0}
    opt = _StubOptimizer()
    ctrl = TriGateRSIController()
    base_metrics = TriGateMetrics(retention_nll=2.0, retention_acc=0.90, skill_acc=0.50)
    ctrl.set_baseline({"w": 0.0, "folded": 0}, base_metrics)

    events_path = str(tmp_path / "events.jsonl")
    engine = NSRSIv2Engine(
        model=model,
        optimizer=opt,
        hook_manager=_StubHookManager(),
        controller=ctrl,
        sens_controller=SENSDualBranchController(SENSConfig(n_opd=1, n_rl=1)),
        cold_replay_verifier=ColdReplayVerifier(require_zero_gradients=True),
        events_jsonl_path=events_path,
    )

    # 1. Prepare SENS round through engine
    _, _, sens_rep = engine.prepare_sens_round(
        [SENSCandidate("p1", "Solve 2*x == 8", divergence_score=0.9)],
        [SENSCandidate("p2", "Reverse linked list in Rust", divergence_score=0.7, student_acc=0.25, teacher_acc=0.75)],
    )
    assert sens_rep.pool_a_selected == 1
    assert sens_rep.pool_b_selected == 1

    # 2. Run generation with a FAILING MSP scorecard -> must trigger rollback + LR backoff
    bad_msp = evaluate_msp_split_scorecard(
        baseline_repair_avg=0.50,
        candidate_repair_avg=0.60,
        candidate_repair_pass_k=0.70,
        abstention_records=[AbstentionQueryRecord("q1", True, False)],  # failed abstention!
        delta_nll=0.001,
        retention_drop_pp=0.0,
    )

    def _train_step(eng: NSRSIv2Engine) -> None:
        eng.model["w"] = 99.0

    def _restore(snap: dict) -> None:
        model["w"] = snap["w"]

    rep_fail = engine.run_generation(
        generation=1,
        train_step_fn=_train_step,
        eval_metrics_fn=lambda: TriGateMetrics(retention_nll=2.0, retention_acc=0.90, skill_acc=0.60),
        msp_scorecard=bad_msp,
        sens_round_report=sens_rep,
        snapshot_fn=lambda m: dict(m),
        restore_fn=_restore,
    )
    assert not rep_fail.accepted
    assert rep_fail.decision["msp_passed"] is False
    assert "msp_gate" in rep_fail.decision["violated_gates"]
    assert model["w"] == 0.0  # rolled back!
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-5)  # LR backed off!
    assert rep_fail.sens_round is not None
    assert rep_fail.msp_scorecard is not None

    # 3. Run generation with a PASSING MSP scorecard -> accepted + folded
    good_msp = evaluate_msp_split_scorecard(
        baseline_repair_avg=0.50,
        candidate_repair_avg=0.62,
        candidate_repair_pass_k=0.75,
        abstention_records=[AbstentionQueryRecord("q1", True, True, False)],
        delta_nll=0.001,
        retention_drop_pp=0.0,
    )
    rep_ok = engine.run_generation(
        generation=2,
        train_step_fn=_train_step,
        eval_metrics_fn=lambda: TriGateMetrics(retention_nll=2.0, retention_acc=0.90, skill_acc=0.62),
        msp_scorecard=good_msp,
        snapshot_fn=lambda m: dict(m),
        restore_fn=_restore,
    )
    assert rep_ok.accepted
    assert rep_ok.folded_online
    assert model["folded"] == 1
    assert len((tmp_path / "events.jsonl").read_text().strip().splitlines()) == 3
