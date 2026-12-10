#!/usr/bin/env python3
"""
NS-RSI v2 — Live Closed-Loop Self-Rewriting Terminal Watchdog.

Built for two workflows:
  1. Live GPU monitoring (`--watch events.jsonl` or library `LiveRSIWatchdog` API):
     Displays Generation t, self-generated problem count, deterministic verifier
     pass rate, live SVD/Frequent-Directions null-space rank, Tri-Gate decision
     (COMMIT vs ROLLBACK), and real-time VRAM / wall-clock telemetry.
  2. 30-second viral demo clip recorder (`--demo-sim`):
     Runs a clearly labeled `[SIMULATED DEMO — NOT LIVE GPU]` sequence tuned for
     120x34 terminal capture (asciinema / VHS / OBS) for X & GitHub README.

Usage:
  python3 live_rsi_terminal_demo.py --demo-sim --speed 1.0
  python3 live_rsi_terminal_demo.py --demo-sim --once   # Single-frame smoke test
  python3 live_rsi_terminal_demo.py --watch path/to/ns_rsi_v2_events.jsonl
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from rich.align import Align
    from rich.box import ROUNDED, HEAVY
    from rich.console import Console, Group
    from rich.layout import Layout
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


@dataclass
class GenerationTelemetry:
    gen: int
    max_gens: int = 6
    phase: str = "IDLE"
    arm: str = "NS-RSI v2"
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    problems_generated: int = 0
    problems_valid: int = 0
    verifier_pass_at_1: float = 0.0
    verifier_pass_at_4: float = 0.0
    unique_trace_entropy: float = 0.0
    retention_acc: float = 0.0
    retention_nll: float = 0.0
    retention_acc_floor: float = 54.7
    nullspace_rank: int = 0
    nullspace_dim: int = 1536
    fd_energy_retained_pct: float = 0.0
    projection_leakage_pct: float = 0.0
    delta_w_frobenius: float = 0.0
    gate_gain: str = "PENDING"       # PASS / FAIL / PENDING
    gate_retention: str = "PENDING"  # PASS / FAIL / PENDING
    gate_diversity: str = "PENDING"  # PASS / FAIL / PENDING
    decision: str = "PENDING"        # COMMIT / ROLLBACK / BASELINE / PENDING
    vram_used_gb: float = 0.0
    vram_total_gb: float = 15.0
    wall_clock_s: float = 0.0
    gen_duration_s: float = 0.0
    note: str = ""


def probe_live_vram() -> tuple[float, float]:
    """Query live GPU VRAM via nvidia-smi if available; returns (used_gb, total_gb)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if out:
            first_line = out.splitlines()[0]
            used_mb, total_mb = [float(x.strip()) for x in first_line.split(",")]
            return round(used_mb / 1024.0, 2), round(total_mb / 1024.0, 2)
    except Exception:
        pass
    return 0.0, 15.0


def _bar(fraction: float, width: int = 18, fill_char: str = "█", empty_char: str = "░") -> str:
    f = max(0.0, min(1.0, fraction))
    n_fill = int(round(f * width))
    return fill_char * n_fill + empty_char * (width - n_fill)


def _fmt_pct(val: float) -> float:
    return val * 100.0 if 0.0 <= val <= 1.0 else val


class LiveRSIWatchdog:
    """Reusable Rich/ANSI dashboard for NS-RSI v2 closed-loop runs."""

    def __init__(self, simulated: bool = False, plain: bool = False) -> None:
        self.simulated = simulated
        self.plain = plain or (not RICH_AVAILABLE)
        self.history: List[GenerationTelemetry] = []
        self.current = GenerationTelemetry(gen=0)
        self.console = Console(width=120) if (RICH_AVAILABLE and not self.plain) else None

    def update(self, telemetry: GenerationTelemetry) -> None:
        self.current = telemetry
        # Record completed or baseline generation in history table
        if telemetry.decision in ("BASELINE", "COMMIT", "ROLLBACK"):
            existing = [i for i, h in enumerate(self.history) if h.gen == telemetry.gen]
            if existing:
                self.history[existing[0]] = telemetry
            else:
                self.history.append(telemetry)

    def _gate_badge(self, status: str) -> Text:
        s = status.upper()
        if s == "PASS":
            return Text(" PASS ", style="bold black on bright_green")
        if s == "FAIL":
            return Text(" FAIL ", style="bold white on red")
        return Text(" WAIT ", style="bold black on yellow")

    def render_rich(self) -> Layout:
        t = self.current
        p1 = _fmt_pct(t.verifier_pass_at_1)
        p4 = _fmt_pct(t.verifier_pass_at_4)
        ret_acc = _fmt_pct(t.retention_acc)
        ratio = (p4 / p1) if p1 > 1e-6 else 1.0

        layout = Layout()
        layout.split_column(
            Layout(name="header", size=4),
            Layout(name="body", size=14),
            Layout(name="history", size=11),
            Layout(name="footer", size=3),
        )
        layout["body"].split_row(
            Layout(name="selfplay", ratio=1),
            Layout(name="nullspace", ratio=1),
        )

        # Header
        mode_tag = (
            "[bold black on yellow] SIMULATED DEMO (NOT LIVE GPU) [/]"
            if self.simulated
            else "[bold black on bright_green] LIVE GPU TELEMETRY [/]"
        )
        hdr = Text.from_markup(
            f"[bold bright_cyan]NS-RSI v2[/] [dim]//[/] "
            f"[bold white]Closed-Loop Weight-Rewriting Watchdog[/]   {mode_tag}\n"
            f"[dim]Model:[/] [white]{t.model}[/]   "
            f"[dim]Arm:[/] [bright_green]{t.arm}[/]   "
            f"[dim]Generation:[/] [bold cyan]{t.gen}/{t.max_gens}[/]   "
            f"[dim]Phase:[/] [bold yellow]{t.phase}[/]"
        )
        layout["header"].update(Panel(hdr, box=ROUNDED, border_style="bright_cyan"))

        # Left Body: Self-Play & Deterministic Verifier
        sp_tbl = Table.grid(padding=(0, 1))
        sp_tbl.add_column(style="dim", width=22)
        sp_tbl.add_column(style="bold white")
        sp_tbl.add_row("Self-Gen Problems", f"{t.problems_generated} synthesized  ({t.problems_valid} syntax-valid)")
        sp_tbl.add_row("Verifier Pass@1", f"[bright_green]{p1:5.1f}%[/]  {_bar(p1 / 100.0, 16)}")
        sp_tbl.add_row("Verifier Pass@4", f"[bright_cyan]{p4:5.1f}%[/]  {_bar(p4 / 100.0, 16)}")
        sp_tbl.add_row("Diversity (P@4 / P@1)", f"[bold white]{ratio:4.2f}x[/]  (collapse if → 1.00x)")
        sp_tbl.add_row("Unique-Trace Entropy", f"[bright_magenta]{t.unique_trace_entropy:4.2f} bits[/]  {_bar(t.unique_trace_entropy / 4.0, 14)}")
        sp_tbl.add_row("MMLU+ARC-C Retention", f"[white]{ret_acc:5.1f}%[/]  (NLL {t.retention_nll:.3f}, floor {t.retention_acc_floor:.1f}%)")
        sp_tbl.add_row("Human Labels Used", "[bold bright_green]0[/]  [dim](100% deterministic sandbox verifier)[/]")

        layout["selfplay"].update(
            Panel(
                sp_tbl,
                title="[bold bright_cyan]Self-Play & Verifier Telemetry[/]",
                box=ROUNDED,
                border_style="cyan",
            )
        )

        # Right Body: Null-Space Projection & Tri-Gate
        ns_tbl = Table.grid(padding=(0, 1))
        ns_tbl.add_column(style="dim", width=22)
        ns_tbl.add_column(style="bold white")
        ns_tbl.add_row("SVD/FD Null-Space Rank", f"[bright_yellow]{t.nullspace_rank}[/] / {t.nullspace_dim}  (retained {t.fd_energy_retained_pct:.1f}%)")
        ns_tbl.add_row("Subspace Leakage", f"[bright_green]{t.projection_leakage_pct:.3f}%[/]  [dim](||Uᵀ ΔW|| / ||ΔW||)[/]")
        ns_tbl.add_row("Projected ||ΔW||_F", f"[white]{t.delta_w_frobenius:.4f}[/]")
        ns_tbl.add_row("Gate 1: Self-Play Gain", self._gate_badge(t.gate_gain))
        ns_tbl.add_row("Gate 2: Retention", self._gate_badge(t.gate_retention))
        ns_tbl.add_row("Gate 3: Anti-Collapse", self._gate_badge(t.gate_diversity))

        dec = t.decision.upper()
        if dec == "COMMIT":
            verdict = Panel(
                Align.center(Text("✓ COMMIT — WEIGHTS REWRITTEN IN NULL-SPACE", style="bold black")),
                style="on bright_green",
                box=HEAVY,
            )
        elif dec == "ROLLBACK":
            verdict = Panel(
                Align.center(Text("↺ ROLLBACK — GATE TRIPPED, CHECKPOINT RESTORED", style="bold white")),
                style="on red",
                box=HEAVY,
            )
        elif dec == "BASELINE":
            verdict = Panel(
                Align.center(Text("● GEN 0 BASELINE — FROZEN REFERENCE SNAPSHOT", style="bold white")),
                style="on blue",
                box=ROUNDED,
            )
        else:
            verdict = Panel(
                Align.center(Text(f"⋯ EVALUATING ({t.phase})", style="bold black")),
                style="on yellow",
                box=ROUNDED,
            )

        layout["nullspace"].update(
            Panel(
                Group(ns_tbl, Text(""), verdict),
                title="[bold bright_green]Null-Space Geometry & Tri-Gate[/]",
                box=ROUNDED,
                border_style="green" if dec == "COMMIT" else ("red" if dec == "ROLLBACK" else "yellow"),
            )
        )

        # History Table
        htbl = Table(box=ROUNDED, expand=True, border_style="dim")
        htbl.add_column("Gen", justify="center", no_wrap=True)
        htbl.add_column("Probs", justify="right", no_wrap=True)
        htbl.add_column("P@1", justify="right", no_wrap=True)
        htbl.add_column("P@4", justify="right", no_wrap=True)
        htbl.add_column("Ratio", justify="right", no_wrap=True)
        htbl.add_column("Ent.", justify="right", no_wrap=True)
        htbl.add_column("Ret%", justify="right", no_wrap=True)
        htbl.add_column("Rank", justify="right", no_wrap=True)
        htbl.add_column("Gate", justify="center", no_wrap=True)
        htbl.add_column("Note", style="dim", ratio=1, no_wrap=True, overflow="ellipsis")

        for h in self.history[-6:]:
            hp1 = _fmt_pct(h.verifier_pass_at_1)
            hp4 = _fmt_pct(h.verifier_pass_at_4)
            hrat = (hp4 / hp1) if hp1 > 1e-6 else 1.0
            hret = _fmt_pct(h.retention_acc)
            d_style = (
                "[bold bright_green]COMMIT[/]"
                if h.decision == "COMMIT"
                else ("[bold red]ROLLBACK[/]" if h.decision == "ROLLBACK" else "[cyan]BASELINE[/]")
            )
            htbl.add_row(
                f"t={h.gen}",
                str(h.problems_generated),
                f"{hp1:.1f}%",
                f"{hp4:.1f}%",
                f"{hrat:.2f}x",
                f"{h.unique_trace_entropy:.2f}b",
                f"{hret:.1f}%",
                str(h.nullspace_rank),
                d_style,
                h.note,
            )

        layout["history"].update(
            Panel(htbl, title="[bold white]Generation Ledger (Atomic Checkpoint History)[/]", box=ROUNDED, border_style="blue")
        )

        # Footer: VRAM & Wall-clock
        vram_frac = (t.vram_used_gb / t.vram_total_gb) if t.vram_total_gb > 0 else 0.0
        mins, secs = divmod(int(t.wall_clock_s), 60)
        ftr = Text.from_markup(
            f"[dim]VRAM:[/] [bold bright_cyan]{t.vram_used_gb:.2f} / {t.vram_total_gb:.1f} GB[/] "
            f"[{_bar(vram_frac, 14)}]   "
            f"[dim]Wall-Clock:[/] [white]{mins:02d}m {secs:02d}s[/]   "
            f"[dim]Last Gen:[/] [white]{t.gen_duration_s:.1f}s[/]   "
            f"[dim]Status:[/] [white]{t.note or 'Nominal'}[/]"
        )
        layout["footer"].update(Panel(ftr, box=ROUNDED, border_style="dim"))
        return layout

    def render_plain(self) -> str:
        t = self.current
        p1 = _fmt_pct(t.verifier_pass_at_1)
        p4 = _fmt_pct(t.verifier_pass_at_4)
        ret = _fmt_pct(t.retention_acc)
        ratio = (p4 / p1) if p1 > 1e-6 else 1.0
        tag = "[SIMULATED DEMO]" if self.simulated else "[LIVE]"
        return (
            f"{tag} Gen {t.gen}/{t.max_gens} [{t.phase}] | "
            f"Probs={t.problems_generated} | Pass@1={p1:.1f}% Pass@4={p4:.1f}% "
            f"Ratio={ratio:.2f}x Entropy={t.unique_trace_entropy:.2f}b | "
            f"RetAcc={ret:.1f}% NLL={t.retention_nll:.3f} | "
            f"FDRank={t.nullspace_rank}/{t.nullspace_dim} Leak={t.projection_leakage_pct:.3f}% | "
            f"TriGate={t.decision} | VRAM={t.vram_used_gb:.2f}/{t.vram_total_gb:.1f}GB "
            f"Wall={t.wall_clock_s:.0f}s | {t.note}"
        )


def build_simulated_frames() -> List[GenerationTelemetry]:
    """
    Deterministic simulated telemetry sequence for 30-second terminal demo capture.
    Clearly labeled as SIMULATED DEMO (not live GPU results).
    """
    frames = [
        GenerationTelemetry(
            gen=0, max_gens=6, phase="BASELINE EVAL",
            problems_generated=0, problems_valid=0,
            verifier_pass_at_1=24.0, verifier_pass_at_4=43.2,
            unique_trace_entropy=3.45, retention_acc=56.2, retention_nll=1.420,
            nullspace_rank=128, fd_energy_retained_pct=96.4, projection_leakage_pct=0.000,
            delta_w_frobenius=0.0000, gate_gain="PASS", gate_retention="PASS", gate_diversity="PASS",
            decision="BASELINE", vram_used_gb=5.82, vram_total_gb=15.0, wall_clock_s=42.0, gen_duration_s=42.0,
            note="Frozen Gen-0 snapshot + FD sketch initialized",
        ),
        GenerationTelemetry(
            gen=1, max_gens=6, phase="SELF-PLAY + VERIFY",
            problems_generated=128, problems_valid=121,
            verifier_pass_at_1=29.2, verifier_pass_at_4=51.2,
            unique_trace_entropy=3.42, retention_acc=56.1, retention_nll=1.424,
            nullspace_rank=128, fd_energy_retained_pct=96.1, projection_leakage_pct=0.018,
            delta_w_frobenius=0.0412, gate_gain="PASS", gate_retention="PASS", gate_diversity="PASS",
            decision="COMMIT", vram_used_gb=8.45, vram_total_gb=15.0, wall_clock_s=310.0, gen_duration_s=268.0,
            note="Orthogonal LoRA update committed (+5.2 pp)",
        ),
        GenerationTelemetry(
            gen=2, max_gens=6, phase="NULL-SPACE UPDATE",
            problems_generated=128, problems_valid=124,
            verifier_pass_at_1=34.2, verifier_pass_at_4=58.5,
            unique_trace_entropy=3.39, retention_acc=55.9, retention_nll=1.430,
            nullspace_rank=128, fd_energy_retained_pct=95.8, projection_leakage_pct=0.021,
            delta_w_frobenius=0.0389, gate_gain="PASS", gate_retention="PASS", gate_diversity="PASS",
            decision="COMMIT", vram_used_gb=8.62, vram_total_gb=15.0, wall_clock_s=585.0, gen_duration_s=275.0,
            note="Zero human labels; retention delta -0.3 pp",
        ),
        GenerationTelemetry(
            gen=3, max_gens=6, phase="TRI-GATE AUDIT",
            problems_generated=128, problems_valid=125,
            verifier_pass_at_1=38.2, verifier_pass_at_4=64.2,
            unique_trace_entropy=3.35, retention_acc=55.8, retention_nll=1.436,
            nullspace_rank=128, fd_energy_retained_pct=95.5, projection_leakage_pct=0.024,
            delta_w_frobenius=0.0365, gate_gain="PASS", gate_retention="PASS", gate_diversity="PASS",
            decision="COMMIT", vram_used_gb=8.58, vram_total_gb=15.0, wall_clock_s=862.0, gen_duration_s=277.0,
            note="Strong gain; entropy stable at 3.35 bits",
        ),
        GenerationTelemetry(
            gen=4, max_gens=6, phase="TRI-GATE AUDIT",
            problems_generated=128, problems_valid=119,
            verifier_pass_at_1=39.1, verifier_pass_at_4=54.0,
            unique_trace_entropy=2.48, retention_acc=53.9, retention_nll=1.498,
            nullspace_rank=128, fd_energy_retained_pct=95.1, projection_leakage_pct=0.029,
            delta_w_frobenius=0.0521, gate_gain="PASS", gate_retention="FAIL", gate_diversity="FAIL",
            decision="ROLLBACK", vram_used_gb=8.74, vram_total_gb=15.0, wall_clock_s=1140.0, gen_duration_s=278.0,
            note="Retention floor breached (53.9% < 54.7%) → restored t=3",
        ),
        GenerationTelemetry(
            gen=5, max_gens=6, phase="RECOVERY + COMMIT",
            problems_generated=128, problems_valid=126,
            verifier_pass_at_1=41.8, verifier_pass_at_4=69.4,
            unique_trace_entropy=3.32, retention_acc=55.6, retention_nll=1.442,
            nullspace_rank=128, fd_energy_retained_pct=95.3, projection_leakage_pct=0.019,
            delta_w_frobenius=0.0284, gate_gain="PASS", gate_retention="PASS", gate_diversity="PASS",
            decision="COMMIT", vram_used_gb=8.51, vram_total_gb=15.0, wall_clock_s=1415.0, gen_duration_s=275.0,
            note="LR damped after rollback; clean commit (+3.6 pp)",
        ),
        GenerationTelemetry(
            gen=6, max_gens=6, phase="COMPLETE",
            problems_generated=128, problems_valid=127,
            verifier_pass_at_1=44.6, verifier_pass_at_4=73.6,
            unique_trace_entropy=3.30, retention_acc=55.5, retention_nll=1.446,
            nullspace_rank=128, fd_energy_retained_pct=95.2, projection_leakage_pct=0.020,
            delta_w_frobenius=0.0261, gate_gain="PASS", gate_retention="PASS", gate_diversity="PASS",
            decision="COMMIT", vram_used_gb=8.44, vram_total_gb=15.0, wall_clock_s=1690.0, gen_duration_s=275.0,
            note="Atomic receipt saved; +20.6 pp Pass@1, -0.7 pp retention",
        ),
    ]
    return frames


def run_demo_sim(speed: float = 1.0, once: bool = False, plain: bool = False) -> None:
    watchdog = LiveRSIWatchdog(simulated=True, plain=plain)
    frames = build_simulated_frames()

    if once:
        for f in frames:
            watchdog.update(f)
        if watchdog.plain:
            print(watchdog.render_plain())
        else:
            watchdog.console.print(watchdog.render_rich())
        return

    delay = max(0.05, 3.8 / max(0.1, speed))
    if watchdog.plain:
        for f in frames:
            watchdog.update(f)
            print(watchdog.render_plain(), flush=True)
            time.sleep(delay)
        return

    with Live(watchdog.render_rich(), console=watchdog.console, refresh_per_second=6, screen=False) as live:
        for f in frames:
            # Brief transitional "evaluating" state for visual drama during video capture
            pending = GenerationTelemetry(**{**f.__dict__, "decision": "PENDING", "phase": "PROJECTING ΔW"})
            watchdog.update(pending)
            live.update(watchdog.render_rich())
            time.sleep(delay * 0.35)

            watchdog.update(f)
            live.update(watchdog.render_rich())
            time.sleep(delay * 0.65)


def watch_jsonl(path: Path, poll_s: float = 1.0, plain: bool = False, once: bool = False) -> None:
    watchdog = LiveRSIWatchdog(simulated=False, plain=plain)
    offset = 0

    def ingest_new_lines() -> bool:
        nonlocal offset
        if not path.exists():
            return False
        updated = False
        with path.open("r", encoding="utf-8") as f:
            f.seek(offset)
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                used_gb, total_gb = probe_live_vram()
                tel = GenerationTelemetry(
                    gen=int(ev.get("gen", ev.get("generation", 0))),
                    max_gens=int(ev.get("max_gens", 6)),
                    phase=str(ev.get("phase", "RUNNING")),
                    arm=str(ev.get("arm", "NS-RSI v2")),
                    model=str(ev.get("model", "Qwen/Qwen2.5-1.5B-Instruct")),
                    problems_generated=int(ev.get("problems_generated", 0)),
                    problems_valid=int(ev.get("problems_valid", 0)),
                    verifier_pass_at_1=float(ev.get("pass_at_1", 0.0)),
                    verifier_pass_at_4=float(ev.get("pass_at_4", 0.0)),
                    unique_trace_entropy=float(ev.get("unique_trace_entropy", 0.0)),
                    retention_acc=float(ev.get("retention_acc", 0.0)),
                    retention_nll=float(ev.get("retention_nll", 0.0)),
                    retention_acc_floor=float(ev.get("retention_acc_floor", 54.7)),
                    nullspace_rank=int(ev.get("nullspace_rank", 128)),
                    nullspace_dim=int(ev.get("nullspace_dim", 1536)),
                    fd_energy_retained_pct=float(ev.get("fd_energy_retained_pct", 0.0)),
                    projection_leakage_pct=float(ev.get("projection_leakage_pct", 0.0)),
                    delta_w_frobenius=float(ev.get("delta_w_frobenius", 0.0)),
                    gate_gain=str(ev.get("gate_gain", "PENDING")),
                    gate_retention=str(ev.get("gate_retention", "PENDING")),
                    gate_diversity=str(ev.get("gate_diversity", "PENDING")),
                    decision=str(ev.get("gate_decision", ev.get("decision", "PENDING"))),
                    vram_used_gb=float(ev.get("vram_used_gb", used_gb)),
                    vram_total_gb=float(ev.get("vram_total_gb", total_gb)),
                    wall_clock_s=float(ev.get("wall_clock_s", 0.0)),
                    gen_duration_s=float(ev.get("gen_duration_s", 0.0)),
                    note=str(ev.get("note", "")),
                )
                watchdog.update(tel)
                updated = True
            offset = f.tell()
        return updated

    if watchdog.plain:
        try:
            while True:
                if ingest_new_lines():
                    print(watchdog.render_plain(), flush=True)
                if once:
                    return
                time.sleep(poll_s)
        except KeyboardInterrupt:
            return
    else:
        with Live(watchdog.render_rich(), console=watchdog.console, refresh_per_second=4) as live:
            try:
                while True:
                    if ingest_new_lines():
                        live.update(watchdog.render_rich())
                    if once:
                        return
                    time.sleep(poll_s)
            except KeyboardInterrupt:
                return


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NS-RSI v2 Live Closed-Loop Weight-Rewriting Terminal Watchdog."
    )
    parser.add_argument(
        "--watch",
        type=Path,
        default=None,
        help="Path to live ns_rsi_v2_events.jsonl stream to monitor.",
    )
    parser.add_argument(
        "--demo-sim",
        action="store_true",
        help="Run clearly labeled simulated demo mode for 30s terminal recording.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier for --demo-sim (default: 1.0 ≈ 27s total).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Render final frame once and exit (useful for CI/VM verification).",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Force plain ANSI/text output without Rich.",
    )
    args = parser.parse_args()

    if args.demo_sim:
        run_demo_sim(speed=args.speed, once=args.once, plain=args.plain)
    elif args.watch is not None:
        watch_jsonl(args.watch, plain=args.plain, once=args.once)
    else:
        parser.error("Specify either --demo-sim or --watch <events.jsonl>.")


if __name__ == "__main__":
    main()
