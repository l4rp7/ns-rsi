"""Desktop-Friendly Resource & Idle-Cycle Governor for Local RSI Daemon.

Prevents background RSI from ever lagging user chat, overheating consumer GPUs,
or starving foreground apps/games:
  - Tracks `last_user_activity_ts`: immediately yields GPU/CPU whenever a user
    chat request arrives and waits `idle_grace_sec` before resuming RSI.
  - Queries GPU temperature and free VRAM via `nvidia-smi` / `torch.cuda`
    (gracefully degrading on CPU-only laptops) and pauses RSI if temp exceeds
    `max_gpu_temp_c` or free VRAM drops below `min_free_vram_mb`.
  - Supports explicit manual pause/resume overrides.

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass
class GovernorDecision:
    can_run_rsi: bool
    reason: str
    idle_seconds: float
    gpu_temp_c: Optional[float]
    free_vram_mb: Optional[float]
    manually_paused: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def query_nvidia_gpu_stats() -> Tuple[Optional[float], Optional[float]]:
    """Return `(gpu_temp_c, free_vram_mb)` via `nvidia-smi`, or `(None, None)` if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            return None, None
        first_line = out.splitlines()[0]
        temp_s, mem_s = [x.strip() for x in first_line.split(",")[:2]]
        return float(temp_s), float(mem_s)
    except Exception:
        return None, None


class ResourceGovernor:
    """Idle-cycle, thermal, and VRAM governor for local background RSI."""

    def __init__(
        self,
        *,
        idle_grace_sec: float = 10.0,
        max_gpu_temp_c: float = 78.0,
        min_free_vram_mb: float = 2048.0,
        gpu_stats_fn: Any = None,
    ) -> None:
        self.idle_grace_sec = float(idle_grace_sec)
        self.max_gpu_temp_c = float(max_gpu_temp_c)
        self.min_free_vram_mb = float(min_free_vram_mb)
        self._gpu_stats_fn = gpu_stats_fn or query_nvidia_gpu_stats
        self._lock = threading.Lock()
        self._last_user_activity_ts: float = 0.0
        self._active_user_requests: int = 0
        self._manually_paused: bool = False

    def notify_user_request_start(self) -> None:
        with self._lock:
            self._active_user_requests += 1
            self._last_user_activity_ts = time.monotonic()

    def notify_user_request_end(self) -> None:
        with self._lock:
            self._active_user_requests = max(0, self._active_user_requests - 1)
            self._last_user_activity_ts = time.monotonic()

    def pause(self) -> None:
        with self._lock:
            self._manually_paused = True

    def resume(self) -> None:
        with self._lock:
            self._manually_paused = False

    def check(self) -> GovernorDecision:
        with self._lock:
            paused = self._manually_paused
            active_reqs = self._active_user_requests
            last_ts = self._last_user_activity_ts

        now = time.monotonic()
        idle_sec = (now - last_ts) if last_ts > 0.0 else 1e9
        temp_c, free_mb = self._gpu_stats_fn()

        if paused:
            return GovernorDecision(False, "manually_paused", idle_sec, temp_c, free_mb, True)
        if active_reqs > 0:
            return GovernorDecision(False, "user_inference_active", 0.0, temp_c, free_mb, False)
        if idle_sec < self.idle_grace_sec:
            return GovernorDecision(
                False, f"idle_grace_wait({idle_sec:.1f}s<{self.idle_grace_sec:.1f}s)", idle_sec, temp_c, free_mb, False
            )
        if temp_c is not None and temp_c > self.max_gpu_temp_c:
            return GovernorDecision(
                False, f"gpu_thermal_throttle({temp_c:.1f}C>{self.max_gpu_temp_c:.1f}C)", idle_sec, temp_c, free_mb, False
            )
        if free_mb is not None and free_mb < self.min_free_vram_mb:
            return GovernorDecision(
                False, f"low_vram_headroom({free_mb:.0f}MB<{self.min_free_vram_mb:.0f}MB)", idle_sec, temp_c, free_mb, False
            )
        return GovernorDecision(True, "ok", idle_sec, temp_c, free_mb, False)
