"""Power-Outage-Safe, Storage-Bounded Ring-Buffer Checkpoint Manager for Local RSI.

Designed specifically for consumer PCs / local AI rigs where power outages,
reboots, or crashes can interrupt training at any millisecond:
  - Saves ONLY compact LoRA delta weights + FD null-space sketch + metadata
    (tens of MB instead of multi-GB base model copies).
  - Writes every file atomically (`tmp -> flush -> fsync -> os.replace`) and
    seals each checkpoint with a SHA-256 integrity manifest (`manifest.json`).
  - On startup after a crash or power loss, verifies SHA-256 hashes, quarantines
    any half-written/corrupted checkpoint, and restores the latest valid active
    or best checkpoint automatically.
  - Enforces a strict ring-buffer disk quota (`max_disk_mb`, `keep_last_k`),
    always pinning `gen0` (immutable baseline) and `best` (highest verified
    score) while pruning older delta checkpoints.

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    _atomic_write_bytes(path, raw)


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


@dataclass
class CheckpointRecord:
    """Verified metadata for one power-safe delta checkpoint."""

    checkpoint_id: str
    generation: int
    score: float
    retention_acc: float
    retention_nll: float
    created_utc: str
    size_bytes: int
    pinned: bool = False
    is_best: bool = False
    files_sha256: Dict[str, str] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PowerSafeCheckpointManager:
    """Atomic, SHA-256-verified, storage-bounded ring-buffer checkpoint manager."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        max_disk_mb: float = 500.0,
        keep_last_k: int = 3,
    ) -> None:
        if max_disk_mb <= 0:
            raise ValueError(f"max_disk_mb must be > 0, got {max_disk_mb}")
        if keep_last_k < 1:
            raise ValueError(f"keep_last_k must be >= 1, got {keep_last_k}")
        self.root_dir = Path(root_dir)
        self.ckpt_dir = self.root_dir / "checkpoints"
        self.quarantine_dir = self.root_dir / "quarantine"
        self.index_path = self.root_dir / "checkpoint_index.json"
        self.max_disk_bytes = int(max_disk_mb * 1024 * 1024)
        self.keep_last_k = int(keep_last_k)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.records: Dict[str, CheckpointRecord] = {}
        self.active_id: Optional[str] = None
        self.best_id: Optional[str] = None
        self.gen0_id: Optional[str] = None
        self._load_and_verify_index()

    # ------------------------------------------------------------------
    # Startup Crash / Power-Outage Recovery
    # ------------------------------------------------------------------

    def verify_checkpoint(self, checkpoint_id: str) -> Tuple[bool, str]:
        """Verify manifest existence and SHA-256 checksums of all files in a checkpoint."""
        cdir = self.ckpt_dir / checkpoint_id
        manifest_path = cdir / "manifest.json"
        if not cdir.is_dir() or not manifest_path.is_file():
            return False, "missing_manifest"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            files_map: Dict[str, str] = manifest.get("files_sha256", {})
            if not files_map:
                return False, "empty_manifest"
            for rel_name, expected_hash in files_map.items():
                fpath = cdir / rel_name
                if not fpath.is_file():
                    return False, f"missing_file:{rel_name}"
                actual = _sha256_file(fpath)
                if actual != expected_hash:
                    return False, f"sha256_mismatch:{rel_name}"
            return True, "ok"
        except Exception as exc:
            return False, f"corrupt_manifest:{exc}"

    def _quarantine(self, checkpoint_id: str, reason: str) -> None:
        src = self.ckpt_dir / checkpoint_id
        if src.exists():
            self.quarantine_dir.mkdir(parents=True, exist_ok=True)
            dst = self.quarantine_dir / f"{checkpoint_id}_{int(time.time())}_{reason.replace(':', '_')}"
            try:
                shutil.move(str(src), str(dst))
            except OSError:
                shutil.rmtree(src, ignore_errors=True)

    def _clean_orphan_tmp_files(self) -> int:
        removed = 0
        for tmp in self.root_dir.rglob("*.tmp.*"):
            try:
                tmp.unlink()
                removed += 1
            except OSError:
                pass
        return removed

    def _load_and_verify_index(self) -> Dict[str, Any]:
        """Scan disk on boot, purge partial writes, quarantine corrupt checkpoints."""
        removed_tmps = self._clean_orphan_tmp_files()
        quarantined: List[str] = []
        valid_records: Dict[str, CheckpointRecord] = {}

        if self.ckpt_dir.exists():
            for child in sorted(self.ckpt_dir.iterdir()):
                if not child.is_dir():
                    continue
                cid = child.name
                ok, reason = self.verify_checkpoint(cid)
                if not ok:
                    self._quarantine(cid, reason)
                    quarantined.append(f"{cid}:{reason}")
                    continue
                manifest = json.loads((child / "manifest.json").read_text(encoding="utf-8"))
                valid_records[cid] = CheckpointRecord(
                    checkpoint_id=cid,
                    generation=int(manifest["generation"]),
                    score=float(manifest["score"]),
                    retention_acc=float(manifest["retention_acc"]),
                    retention_nll=float(manifest["retention_nll"]),
                    created_utc=str(manifest["created_utc"]),
                    size_bytes=_dir_size_bytes(child),
                    pinned=bool(manifest.get("pinned", False)),
                    is_best=bool(manifest.get("is_best", False)),
                    files_sha256=dict(manifest["files_sha256"]),
                    extra=dict(manifest.get("extra", {})),
                )

        self.records = valid_records
        self.gen0_id = next((k for k, r in valid_records.items() if r.generation == 0), None)

        if valid_records:
            best_rec = max(valid_records.values(), key=lambda r: (r.score, r.generation))
            self.best_id = best_rec.checkpoint_id
            latest_rec = max(valid_records.values(), key=lambda r: (r.generation, r.created_utc))
            self.active_id = latest_rec.checkpoint_id
        else:
            self.best_id = None
            self.active_id = None

        self._persist_index()
        return {
            "valid_checkpoints": len(self.records),
            "quarantined": quarantined,
            "removed_tmp_files": removed_tmps,
            "active_id": self.active_id,
            "best_id": self.best_id,
        }

    def _persist_index(self) -> None:
        payload = {
            "active_id": self.active_id,
            "best_id": self.best_id,
            "gen0_id": self.gen0_id,
            "total_disk_bytes": self.total_disk_bytes(),
            "max_disk_bytes": self.max_disk_bytes,
            "checkpoints": {k: v.to_dict() for k, v in self.records.items()},
        }
        _atomic_write_json(self.index_path, payload)

    # ------------------------------------------------------------------
    # Save / Load / Prune
    # ------------------------------------------------------------------

    def save_delta(
        self,
        *,
        generation: int,
        lora_state: Dict[str, Any],
        score: float,
        retention_acc: float,
        retention_nll: float,
        fd_state: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
        pin: bool = False,
    ) -> CheckpointRecord:
        """Atomically save a compact LoRA delta + optional FD sketch and prune old deltas."""
        cid = f"gen{generation:04d}_{int(time.time() * 1000)}"
        if generation == 0:
            cid = "gen0000_anchor"
            pin = True

        staging = self.ckpt_dir / f".staging_{cid}_{os.getpid()}"
        final_dir = self.ckpt_dir / cid
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)

        files_sha: Dict[str, str] = {}

        # 1. Save compact LoRA delta weights
        if torch is not None:
            w_path = staging / "lora_delta.pt"
            cpu_state = {
                k: (v.detach().cpu() if hasattr(v, "detach") else v)
                for k, v in lora_state.items()
            }
            torch.save(cpu_state, w_path)
            files_sha["lora_delta.pt"] = _sha256_file(w_path)
        else:
            w_path = staging / "lora_delta.json"
            _atomic_write_json(w_path, lora_state)
            files_sha["lora_delta.json"] = _sha256_file(w_path)

        # 2. Save optional FD null-space sketch state
        if fd_state is not None:
            fd_path = staging / "fd_state.json"
            _atomic_write_json(fd_path, fd_state)
            files_sha["fd_state.json"] = _sha256_file(fd_path)

        # 3. Determine if this is the new best checkpoint
        is_best = (self.best_id is None) or (score >= self.records[self.best_id].score)
        created_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        manifest = {
            "checkpoint_id": cid,
            "generation": int(generation),
            "score": float(score),
            "retention_acc": float(retention_acc),
            "retention_nll": float(retention_nll),
            "created_utc": created_utc,
            "pinned": bool(pin),
            "is_best": bool(is_best),
            "files_sha256": files_sha,
            "extra": extra or {},
        }
        _atomic_write_json(staging / "manifest.json", manifest)

        # Atomic directory publish
        if final_dir.exists():
            shutil.rmtree(final_dir, ignore_errors=True)
        os.replace(staging, final_dir)

        rec = CheckpointRecord(
            checkpoint_id=cid,
            generation=int(generation),
            score=float(score),
            retention_acc=float(retention_acc),
            retention_nll=float(retention_nll),
            created_utc=created_utc,
            size_bytes=_dir_size_bytes(final_dir),
            pinned=bool(pin),
            is_best=bool(is_best),
            files_sha256=files_sha,
            extra=extra or {},
        )
        self.records[cid] = rec
        self.active_id = cid
        if generation == 0:
            self.gen0_id = cid
        if is_best:
            if self.best_id and self.best_id in self.records and self.best_id != cid:
                self.records[self.best_id].is_best = False
            self.best_id = cid

        self.prune()
        self._persist_index()
        return rec

    def load_delta(self, checkpoint_id: Optional[str] = None) -> Tuple[CheckpointRecord, Dict[str, Any], Optional[Dict[str, Any]]]:
        """Verify SHA-256 integrity and load LoRA delta + optional FD sketch state."""
        cid = checkpoint_id or self.active_id or self.best_id or self.gen0_id
        if cid is None or cid not in self.records:
            raise FileNotFoundError(f"Checkpoint not found: {cid}")

        ok, reason = self.verify_checkpoint(cid)
        if not ok:
            self._quarantine(cid, reason)
            self.records.pop(cid, None)
            self._persist_index()
            raise RuntimeError(f"Checkpoint {cid} failed SHA-256 verification ({reason}) and was quarantined.")

        cdir = self.ckpt_dir / cid
        w_pt = cdir / "lora_delta.pt"
        if w_pt.exists() and torch is not None:
            lora_state = torch.load(w_pt, map_location="cpu", weights_only=True)
        else:
            lora_state = json.loads((cdir / "lora_delta.json").read_text(encoding="utf-8"))

        fd_path = cdir / "fd_state.json"
        fd_state = json.loads(fd_path.read_text(encoding="utf-8")) if fd_path.exists() else None
        return self.records[cid], lora_state, fd_state

    def total_disk_bytes(self) -> int:
        return sum(r.size_bytes for r in self.records.values())

    def prune(self) -> List[str]:
        """Enforce `keep_last_k` ring buffer + `max_disk_mb` cap while protecting gen0, best, active."""
        protected = {cid for cid in (self.gen0_id, self.best_id, self.active_id) if cid}
        for cid, rec in self.records.items():
            if rec.pinned:
                protected.add(cid)

        # Sort unpinned/unprotected candidates oldest-first
        non_protected = sorted(
            [r for cid, r in self.records.items() if cid not in protected],
            key=lambda r: (r.generation, r.created_utc),
        )

        # Keep the newest `keep_last_k` non-gen0 checkpoints overall
        all_sorted_newest = sorted(
            self.records.values(), key=lambda r: (r.generation, r.created_utc), reverse=True
        )
        recent_keep = {r.checkpoint_id for r in all_sorted_newest[: self.keep_last_k]}

        pruned: List[str] = []
        # Pass 1: drop checkpoints outside ring buffer
        for rec in list(non_protected):
            if rec.checkpoint_id not in recent_keep:
                shutil.rmtree(self.ckpt_dir / rec.checkpoint_id, ignore_errors=True)
                self.records.pop(rec.checkpoint_id, None)
                pruned.append(rec.checkpoint_id)

        # Pass 2: if still over disk budget, prune oldest non-protected until under quota
        if self.total_disk_bytes() > self.max_disk_bytes:
            rem = sorted(
                [r for cid, r in self.records.items() if cid not in protected],
                key=lambda r: (r.generation, r.created_utc),
            )
            for rec in rem:
                if self.total_disk_bytes() <= self.max_disk_bytes:
                    break
                shutil.rmtree(self.ckpt_dir / rec.checkpoint_id, ignore_errors=True)
                self.records.pop(rec.checkpoint_id, None)
                pruned.append(rec.checkpoint_id)

        return pruned

    def status(self) -> Dict[str, Any]:
        return {
            "num_checkpoints": len(self.records),
            "active_id": self.active_id,
            "best_id": self.best_id,
            "gen0_id": self.gen0_id,
            "disk_used_mb": round(self.total_disk_bytes() / (1024 * 1024), 3),
            "max_disk_mb": round(self.max_disk_bytes / (1024 * 1024), 1),
            "keep_last_k": self.keep_last_k,
        }
