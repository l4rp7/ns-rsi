"""Comprehensive test suite for NS-RSI v0.4.0 Local RSI Daemon.

Covers:
  - Power-outage-safe atomic delta checkpoints, SHA-256 verification, crash quarantine,
    and ring-buffer storage pruning (gen0 + best + active pinning).
  - Failure-aware SimPO/DPO-Lite contrastive rollback & persistent `failure_ledger.jsonl`.
  - Safe Meta-RSI strategy evolution & Immutable Kernel SHA-256 tamper detection.
  - ResourceGovernor (user-request yield, idle grace, thermal throttle, low VRAM, pause/resume).
  - ShadowAdapterManager (<5ms hot-swap, reboot recovery, rollback, user feedback).
  - End-to-end live HTTP server tests for all OpenAI & `/v1/rsi/*` endpoints.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import torch

import ns_rsi
from ns_rsi.checkpoint_manager import PowerSafeCheckpointManager
from ns_rsi.failure_memory import (
    FailureMemory,
    MetaRSIEvolver,
    SecurityError,
    compute_contrastive_failure_loss,
)
from ns_rsi.local_daemon import (
    DEFAULT_IMMUTABLE_KERNEL,
    DemoCPUBackend,
    LocalRSIDaemon,
    ShadowAdapterManager,
    create_http_server,
)
from ns_rsi.resource_governor import ResourceGovernor


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Version & Public Exports
# ---------------------------------------------------------------------------


def test_v04_version_and_exports() -> None:
    assert ns_rsi.__version__ == "0.5.0"
    for sym in [
        "PowerSafeCheckpointManager",
        "FailureMemory",
        "MetaRSIEvolver",
        "SecurityError",
        "compute_contrastive_failure_loss",
        "ResourceGovernor",
        "DemoCPUBackend",
        "ShadowAdapterManager",
        "LocalRSIDaemon",
        "create_http_server",
    ]:
        assert hasattr(ns_rsi, sym), f"Missing v0.4 export: {sym}"


# ---------------------------------------------------------------------------
# 2. Power-Outage-Safe Checkpoints & Ring-Buffer Pruning
# ---------------------------------------------------------------------------


def test_checkpoint_save_load_and_sha256_integrity(tmp_path: Path) -> None:
    mgr = PowerSafeCheckpointManager(tmp_path, max_disk_mb=50.0, keep_last_k=3)
    w0 = {"lora_A": torch.ones(4, 16) * 0.5, "lora_B": torch.zeros(16, 4)}
    rec0 = mgr.save_delta(
        generation=0, lora_state=w0, score=0.50, retention_acc=1.0, retention_nll=1.2
    )
    assert rec0.checkpoint_id == "gen0000_anchor"
    assert rec0.pinned is True
    ok, reason = mgr.verify_checkpoint(rec0.checkpoint_id)
    assert ok and reason == "ok"

    loaded_rec, loaded_w, _ = mgr.load_delta(rec0.checkpoint_id)
    assert loaded_rec.generation == 0
    assert torch.allclose(loaded_w["lora_A"], w0["lora_A"])


def test_power_outage_crash_recovery_quarantines_corrupt_checkpoints(tmp_path: Path) -> None:
    mgr = PowerSafeCheckpointManager(tmp_path, max_disk_mb=50.0, keep_last_k=3)
    w0 = {"lora_A": torch.ones(4, 8), "lora_B": torch.zeros(8, 4)}
    w1 = {"lora_A": torch.ones(4, 8) * 2.0, "lora_B": torch.ones(8, 4) * 0.1}
    w2 = {"lora_A": torch.ones(4, 8) * 3.0, "lora_B": torch.ones(8, 4) * 0.2}

    mgr.save_delta(generation=0, lora_state=w0, score=0.50, retention_acc=1.0, retention_nll=1.2)
    rec1 = mgr.save_delta(
        generation=1, lora_state=w1, score=0.60, retention_acc=0.98, retention_nll=1.21
    )
    rec2 = mgr.save_delta(
        generation=2, lora_state=w2, score=0.70, retention_acc=0.97, retention_nll=1.22
    )

    # Simulate power outage:
    # (a) bit-flip corruption on gen2 weights
    (tmp_path / "checkpoints" / rec2.checkpoint_id / "lora_delta.pt").write_bytes(b"CORRUPTED_BY_OUTAGE")
    # (b) half-written checkpoint directory with no manifest.json
    half_dir = tmp_path / "checkpoints" / "gen0003_partial"
    half_dir.mkdir(parents=True, exist_ok=True)
    (half_dir / "lora_delta.pt").write_bytes(b"partial")
    # (c) orphan atomic temp file left mid-write
    orphan_tmp = tmp_path / ".checkpoint_index.json.tmp.99999"
    orphan_tmp.write_text("{incomplete", encoding="utf-8")

    # Reboot: construct a fresh manager over the same directory
    recovered = PowerSafeCheckpointManager(tmp_path, max_disk_mb=50.0, keep_last_k=3)
    assert not orphan_tmp.exists()
    assert rec2.checkpoint_id not in recovered.records
    assert "gen0003_partial" not in recovered.records
    assert recovered.active_id == rec1.checkpoint_id
    assert recovered.best_id == rec1.checkpoint_id
    # Both corrupt dirs were quarantined
    quarantined_items = list((tmp_path / "quarantine").iterdir())
    assert len(quarantined_items) == 2

    _, loaded_w, _ = recovered.load_delta()
    assert torch.allclose(loaded_w["lora_A"], w1["lora_A"])


def test_ring_buffer_pruning_protects_gen0_best_and_active(tmp_path: Path) -> None:
    mgr = PowerSafeCheckpointManager(tmp_path, max_disk_mb=50.0, keep_last_k=2)
    scores = [0.50, 0.55, 0.92, 0.60, 0.65, 0.70, 0.75]  # gen 2 is best!
    ids = []
    for gen, sc in enumerate(scores):
        w = {"lora_A": torch.full((4, 8), float(gen)), "lora_B": torch.zeros(8, 4)}
        rec = mgr.save_delta(
            generation=gen, lora_state=w, score=sc, retention_acc=0.95, retention_nll=1.2
        )
        ids.append(rec.checkpoint_id)
        time.sleep(0.002)

    # Protected set: gen0 (ids[0]), best (ids[2]), and last 2 (ids[5], ids[6])
    assert ids[0] in mgr.records
    assert ids[2] in mgr.records
    assert ids[-1] in mgr.records
    # Older unpinned intermediate checkpoints (gen 1, 3, 4) should be pruned!
    assert ids[1] not in mgr.records
    assert ids[3] not in mgr.records
    assert len(mgr.records) <= 4


# ---------------------------------------------------------------------------
# 3. Failure-Aware Contrastive Rollback & Meta-RSI Immutable Kernel
# ---------------------------------------------------------------------------


def test_failure_memory_persists_across_reboots_and_builds_hints(tmp_path: Path) -> None:
    ledger = tmp_path / "failure_ledger.jsonl"
    fm = FailureMemory(ledger)
    fm.record_failure(
        generation=1,
        failed_gate="retention_nll",
        reason="NLL spike +0.45",
        lr_used=1.5e-4,
        kl_beta_used=0.05,
        prompt="Solve 2+2",
        chosen_good="4",
        rejected_bad="5",
        lesson="Lower LR on math retention drift",
    )

    # Reboot FailureMemory from disk
    fm2 = FailureMemory(ledger)
    assert len(fm2.episodes) == 1
    assert len(fm2.recent_contrastive_pairs()) == 1
    hint = fm2.build_reflection_hint()
    assert "Lower LR on math retention drift" in hint


def test_compute_contrastive_failure_loss_differentiable() -> None:
    chosen_logits = torch.randn(2, 6, 32, requires_grad=True)
    rejected_logits = torch.randn(2, 6, 32, requires_grad=True)
    chosen_labels = torch.randint(0, 32, (2, 6))
    rejected_labels = torch.randint(0, 32, (2, 6))
    chosen_labels[:, 0] = -100  # mask prompt token

    loss = compute_contrastive_failure_loss(
        chosen_logits, rejected_logits, chosen_labels, rejected_labels, beta=0.2, margin=0.25
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert chosen_logits.grad is not None and chosen_logits.grad.abs().sum() > 0
    assert rejected_logits.grad is not None and rejected_logits.grad.abs().sum() > 0


def test_meta_rsi_evolver_adapts_and_blocks_kernel_tampering() -> None:
    kernel = dict(DEFAULT_IMMUTABLE_KERNEL)
    evolver = MetaRSIEvolver(kernel)
    lr0 = evolver.strategy.learning_rate
    kl0 = evolver.strategy.kl_beta

    # Retention failure -> lower LR, raise KL beta
    evolver.adapt_after_outcome(accepted=False, failed_gate="retention_nll")
    assert evolver.strategy.learning_rate < lr0
    assert evolver.strategy.kl_beta > kl0

    # Diversity failure -> raise temperature
    t0 = evolver.strategy.temperature
    evolver.adapt_after_outcome(accepted=False, failed_gate="diversity_collapse")
    assert evolver.strategy.temperature > t0

    # Two consecutive accepts -> gently recover LR
    lr_before_wins = evolver.strategy.learning_rate
    evolver.adapt_after_outcome(accepted=True)
    evolver.adapt_after_outcome(accepted=True)
    assert evolver.strategy.learning_rate > lr_before_wins

    # Tampering with immutable safety kernel MUST raise SecurityError!
    tampered = dict(kernel)
    tampered["max_retention_nll_increase"] = 999.0
    with pytest.raises(SecurityError, match="IMMUTABLE KERNEL VIOLATION"):
        evolver.verify_immutable_kernel(tampered)


# ---------------------------------------------------------------------------
# 4. Desktop-Friendly ResourceGovernor
# ---------------------------------------------------------------------------


def test_resource_governor_pauses_on_user_thermal_vram_and_manual() -> None:
    fake_temp = [65.0]
    fake_vram = [8192.0]
    gov = ResourceGovernor(
        idle_grace_sec=0.15,
        max_gpu_temp_c=78.0,
        min_free_vram_mb=2048.0,
        gpu_stats_fn=lambda: (fake_temp[0], fake_vram[0]),
    )

    assert gov.check().can_run_rsi is True

    # Manual pause
    gov.pause()
    assert gov.check().can_run_rsi is False
    assert gov.check().reason == "manually_paused"
    gov.resume()

    # Active user request yields immediately
    gov.notify_user_request_start()
    assert gov.check().can_run_rsi is False
    assert gov.check().reason == "user_inference_active"
    gov.notify_user_request_end()
    # Still within idle_grace_sec
    assert gov.check().can_run_rsi is False
    assert "idle_grace_wait" in gov.check().reason
    time.sleep(0.18)
    assert gov.check().can_run_rsi is True

    # Thermal throttle
    fake_temp[0] = 84.0
    dec = gov.check()
    assert dec.can_run_rsi is False
    assert "gpu_thermal_throttle" in dec.reason
    fake_temp[0] = 68.0

    # Low VRAM headroom
    fake_vram[0] = 1024.0
    dec = gov.check()
    assert dec.can_run_rsi is False
    assert "low_vram_headroom" in dec.reason


# ---------------------------------------------------------------------------
# 5. ShadowAdapterManager: Hot-Swap, Contrastive Rollback & Reboot Persistence
# ---------------------------------------------------------------------------


def test_shadow_adapter_accept_rollback_contrastive_and_reboot(tmp_path: Path) -> None:
    backend = DemoCPUBackend(seed=7)
    gov = ResourceGovernor(idle_grace_sec=0.0, gpu_stats_fn=lambda: (60.0, 8192.0))
    mgr = ShadowAdapterManager(backend, tmp_path, governor=gov)

    assert mgr.generation == 0
    assert mgr.checkpoints.gen0_id == "gen0000_anchor"

    # Cycle 1: Accepted!
    rep1 = mgr.run_rsi_cycle()
    assert rep1.status == "accepted"
    assert rep1.generation == 1
    assert rep1.swap_latency_ms < 50.0
    assert mgr.total_accepts == 1

    # Snapshot live weights before an injected failure
    live_before_fail = backend.get_live_lora_state()
    lr_before_fail = mgr.meta_evolver.strategy.learning_rate

    # Cycle 2: Injected retention_nll failure -> MUST rollback weights AND retain failure!
    backend.inject_next_failure("retention_nll")
    rep2 = mgr.run_rsi_cycle()
    assert rep2.status == "rolled_back"
    assert rep2.failed_gate == "retention_nll"
    assert mgr.generation == 1  # unchanged!
    assert mgr.total_rollbacks == 1
    assert mgr.meta_evolver.strategy.learning_rate < lr_before_fail

    # Live weights must be 100% untouched after rollback
    live_after_fail = backend.get_live_lora_state()
    for k in live_before_fail:
        assert torch.allclose(live_before_fail[k], live_after_fail[k])

    # Cycle 3: Next cycle MUST consume the logged contrastive failure pair!
    rep3 = mgr.run_rsi_cycle()
    assert rep3.status == "accepted"
    assert rep3.generation == 2
    assert rep3.contrastive_pairs_used >= 1

    # Reboot simulation: fresh backend + fresh manager over same state_dir
    saved_live = backend.get_live_lora_state()
    backend2 = DemoCPUBackend(seed=999)
    mgr2 = ShadowAdapterManager(backend2, tmp_path, governor=gov)
    assert mgr2.generation == 2
    assert mgr2.failure_memory.summary()["total_failures_logged"] == 1
    for k in saved_live:
        assert torch.allclose(saved_live[k], backend2.get_live_lora_state()[k])


def test_shadow_adapter_blocks_tampered_immutable_kernel(tmp_path: Path) -> None:
    backend = DemoCPUBackend()
    gov = ResourceGovernor(idle_grace_sec=0.0, gpu_stats_fn=lambda: (60.0, 8192.0))
    mgr = ShadowAdapterManager(backend, tmp_path, governor=gov)
    # Tamper with safety threshold in memory
    mgr.immutable_kernel_config["min_retention_acc"] = 0.0
    with pytest.raises(SecurityError):
        mgr.run_rsi_cycle(force=True)


# ---------------------------------------------------------------------------
# 6. End-to-End Live OpenAI-Compatible HTTP Server & Idle Background Worker
# ---------------------------------------------------------------------------


def test_http_server_end_to_end_and_background_daemon(tmp_path: Path) -> None:
    backend = DemoCPUBackend(model_name="qwen-local-demo")
    gov = ResourceGovernor(idle_grace_sec=0.05, gpu_stats_fn=lambda: (62.0, 12000.0))
    mgr = ShadowAdapterManager(backend, tmp_path, governor=gov)
    daemon = LocalRSIDaemon(mgr, poll_interval_sec=0.08)

    server = create_http_server(daemon, host="127.0.0.1", port=0)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        # 1. Health & OpenAI /v1/models
        code, health = _http_json(f"{base_url}/health")
        assert code == 200 and health["status"] == "ok"

        code, models = _http_json(f"{base_url}/v1/models")
        assert code == 200 and models["data"][0]["id"] == "qwen-local-demo"

        # 2. OpenAI /v1/chat/completions
        code, chat = _http_json(
            f"{base_url}/v1/chat/completions",
            method="POST",
            payload={"model": "qwen-local-demo", "messages": [{"role": "user", "content": "Hello local RSI"}]},
        )
        assert code == 200
        assert chat["object"] == "chat.completion"
        assert "Hello local RSI" in chat["choices"][0]["message"]["content"]

        # 3. User contrastive feedback -> /v1/rsi/feedback
        code, fb = _http_json(
            f"{base_url}/v1/rsi/feedback",
            method="POST",
            payload={
                "prompt": "What is 17*23?",
                "chosen_good": "391",
                "rejected_bad": "381",
                "reason": "arithmetic_fix",
            },
        )
        assert code == 200 and fb["status"] == "logged"

        # 4. Trigger accepted RSI cycle via HTTP -> /v1/rsi/trigger
        code, trig = _http_json(f"{base_url}/v1/rsi/trigger", method="POST", payload={"force": True})
        assert code == 200
        assert trig["status"] == "accepted"
        assert trig["generation"] == 1
        assert trig["contrastive_pairs_used"] == 1

        # 5. Pause & Resume endpoints
        code, paused = _http_json(f"{base_url}/v1/rsi/pause", method="POST", payload={})
        assert code == 200 and paused["status"] == "paused"
        code, st = _http_json(f"{base_url}/v1/rsi/status")
        assert code == 200 and st["governor"]["manually_paused"] is True

        code, resumed = _http_json(f"{base_url}/v1/rsi/resume", method="POST", payload={})
        assert code == 200 and resumed["status"] == "resumed"

        # 6. Manual rollback to gen0 anchor -> /v1/rsi/rollback
        code, rb = _http_json(
            f"{base_url}/v1/rsi/rollback",
            method="POST",
            payload={"checkpoint_id": "gen0000_anchor"},
        )
        assert code == 200 and rb["generation"] == 0

        # 7. Background idle daemon automatically runs a cycle when idle
        daemon.start()
        deadline = time.time() + 2.5
        while time.time() < deadline and mgr.generation < 1:
            time.sleep(0.05)
        daemon.stop()
        assert mgr.generation >= 1

        # 8. Bad request & 404 handling
        code, _ = _http_json(f"{base_url}/v1/chat/completions", method="POST", payload={"messages": []})
        assert code == 400
        code, _ = _http_json(f"{base_url}/v1/nonexistent")
        assert code == 404
    finally:
        daemon.stop()
        server.shutdown()
        server.server_close()
