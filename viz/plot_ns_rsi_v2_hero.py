#!/usr/bin/env python3
"""
NS-RSI v2 — Publication-Grade 300-DPI 16:9 3-Panel Hero Chart Generator.

Reads any `ns_rsi_v2_receipt.json` containing up to 4 experimental arms:
  1. Naive Closed-Loop
  2. Replay
  3. O-LoRA
  4. NS-RSI v2

Renders a crisp 16:9 (16x9 in @ 300 DPI = 4800x2700 px) 3-panel figure:
  - Panel A: Closed-Loop Self-Improvement (Pass@1 & Pass@4, Zero Human Labels)
  - Panel B: General Retention (MMLU + ARC-C Accuracy & NLL + Rollback Gate)
  - Panel C: Anti-Collapse Diversity (Pass@4/Pass@1 & Unique-Trace Entropy)

Usage:
  python3 plot_ns_rsi_v2_hero.py --receipt path/to/ns_rsi_v2_receipt.json --out hero.png
  python3 plot_ns_rsi_v2_hero.py --smoke-test --out smoke_test_hero.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# Canonical arm keys and display labels
CANONICAL_ARMS = [
    ("naive", "Naive Closed-Loop"),
    ("replay", "Replay"),
    ("olora", "O-LoRA"),
    ("ns_rsi_v2", "NS-RSI v2"),
]

ARM_ALIASES = {
    "naive": "naive",
    "naive_closed_loop": "naive",
    "naive closed-loop": "naive",
    "naive-closed-loop": "naive",
    "baseline": "naive",
    "replay": "replay",
    "experience_replay": "replay",
    "er": "replay",
    "olora": "olora",
    "o-lora": "olora",
    "o_lora": "olora",
    "ns_rsi_v2": "ns_rsi_v2",
    "ns-rsi-v2": "ns_rsi_v2",
    "ns-rsi v2": "ns_rsi_v2",
    "ns_rsi": "ns_rsi_v2",
    "ns-rsi": "ns_rsi_v2",
}

THEMES = {
    "dark": {
        "fig_bg": "#0B1020",
        "ax_bg": "#11182C",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "grid": "#24304A",
        "spine": "#334155",
        "gate": "#FB7185",
        "gate_fill": "#FB7185",
        "collapse_fill": "#F43F5E",
        "badge_bg": "#1E293B",
        "colors": {
            "naive": "#F43F5E",      # Coral crimson
            "replay": "#38BDF8",     # Sky blue
            "olora": "#F59E0B",      # Amber gold
            "ns_rsi_v2": "#00E5A0",  # Electric emerald
        },
    },
    "light": {
        "fig_bg": "#FFFFFF",
        "ax_bg": "#F8FAFC",
        "text": "#0F172A",
        "muted": "#475569",
        "grid": "#CBD5E1",
        "spine": "#94A3B8",
        "gate": "#DC2626",
        "gate_fill": "#EF4444",
        "collapse_fill": "#EF4444",
        "badge_bg": "#E2E8F0",
        "colors": {
            "naive": "#E11D48",      # Crimson
            "replay": "#0284C7",     # Ocean blue
            "olora": "#D97706",      # Deep amber
            "ns_rsi_v2": "#059669",  # Deep emerald
        },
    },
}

MARKERS = {
    "naive": "v",
    "replay": "s",
    "olora": "D",
    "ns_rsi_v2": "o",
}


def _normalize_arm_key(raw_key: str) -> Optional[str]:
    k = raw_key.strip().lower()
    return ARM_ALIASES.get(k)


def _first_present(d: Dict[str, Any], keys: List[str], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _to_pct(val: Optional[float]) -> Optional[float]:
    if val is None:
        return None
    v = float(val)
    return v * 100.0 if 0.0 <= v <= 1.0 else v


def load_receipt(path: Path) -> Dict[str, Any]:
    """Load and normalize any ns_rsi_v2_receipt.json into a canonical dict."""
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    meta = {
        "model": raw.get("model", raw.get("base_model", "Qwen/Qwen2.5-1.5B-Instruct")),
        "hardware": raw.get("hardware", raw.get("device", "1x T4 (15 GB)")),
        "seeds": raw.get("seeds", raw.get("num_seeds", 1)),
        "timestamp": raw.get("timestamp", raw.get("created_at", "")),
        "is_synthetic": bool(
            raw.get("is_synthetic", False)
            or raw.get("schema_smoke_test", False)
            or raw.get("synthetic_smoke_test", False)
        ),
        "rollback_acc_floor": _to_pct(
            _first_present(
                raw,
                [
                    "rollback_acc_floor",
                    "retention_acc_threshold",
                    "mmlu_arc_acc_floor",
                ],
            )
        ),
        "rollback_nll_ceiling": _first_present(
            raw,
            [
                "rollback_nll_ceiling",
                "retention_nll_threshold",
                "mmlu_arc_nll_ceiling",
            ],
        ),
        "rollback_nll_max_delta": _first_present(
            raw, ["rollback_nll_max_delta", "max_nll_delta"], 0.05
        ),
    }

    raw_arms = raw.get("arms", raw.get("results", None))
    if not raw_arms and isinstance(raw.get("records"), list):
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for rec in raw["records"]:
            if isinstance(rec, dict) and "arm" in rec:
                grouped.setdefault(str(rec["arm"]), []).append(rec)
        raw_arms = grouped
    if raw_arms is None:
        raw_arms = {}
    parsed_arms: Dict[str, List[Dict[str, Any]]] = {}

    if isinstance(raw_arms, dict):
        items = list(raw_arms.items())
    elif isinstance(raw_arms, list):
        items = []
        for entry in raw_arms:
            if isinstance(entry, dict):
                name = entry.get("arm", entry.get("name", entry.get("id", "")))
                gens = entry.get("generations", entry.get("history", entry.get("steps", [])))
                items.append((name, gens))
    else:
        raise ValueError("Receipt 'arms' must be a dict or list of arm objects.")

    for arm_name, gen_container in items:
        canon = _normalize_arm_key(str(arm_name))
        if canon is None:
            continue
        gens = (
            gen_container.get("generations", gen_container.get("history", []))
            if isinstance(gen_container, dict)
            else gen_container
        )
        norm_gens: List[Dict[str, Any]] = []
        for idx, g in enumerate(gens):
            gen_id = int(_first_present(g, ["generation", "gen", "step", "t"], idx))
            p1 = _to_pct(_first_present(g, ["pass_at_1", "heldout_pass_at_1", "pass1", "pass@1"], 0.0))
            p4 = _to_pct(_first_present(g, ["pass_at_4", "heldout_pass_at_4", "pass4", "pass@4"], p1))
            p1_std = _to_pct(_first_present(g, ["pass_at_1_std", "pass1_std"], None))
            p4_std = _to_pct(_first_present(g, ["pass_at_4_std", "pass4_std"], None))

            ret_acc = _to_pct(
                _first_present(
                    g,
                    [
                        "retention_acc",
                        "mmlu_arc_acc",
                        "general_acc",
                        "general_retention_acc",
                    ],
                    0.0,
                )
            )
            ret_nll = float(
                _first_present(
                    g,
                    [
                        "retention_nll",
                        "mmlu_arc_nll",
                        "general_nll",
                        "general_retention_nll",
                    ],
                    0.0,
                )
            )

            div_ratio = _first_present(
                g, ["diversity_ratio", "pass4_over_pass1", "pass_ratio"], None
            )
            if div_ratio is None:
                div_ratio = (p4 / p1) if (p1 and p1 > 1e-6) else 1.0
            else:
                div_ratio = float(div_ratio)

            entropy = float(
                _first_present(
                    g,
                    [
                        "unique_trace_entropy",
                        "trace_entropy",
                        "entropy_bits",
                        "entropy",
                        "mean_token_entropy",
                    ],
                    0.0,
                )
            )

            raw_dec = _first_present(g, ["gate_decision", "decision", "tri_gate"], None)
            if raw_dec is None and "accepted" in g:
                decision = "COMMIT" if bool(g["accepted"]) else "ROLLBACK"
            else:
                decision = str(raw_dec if raw_dec is not None else "COMMIT").upper()

            norm_gens.append(
                {
                    "gen": gen_id,
                    "pass_at_1": p1,
                    "pass_at_4": p4,
                    "pass_at_1_std": p1_std,
                    "pass_at_4_std": p4_std,
                    "retention_acc": ret_acc,
                    "retention_nll": ret_nll,
                    "diversity_ratio": div_ratio,
                    "unique_trace_entropy": entropy,
                    "gate_decision": decision,
                }
            )
        norm_gens.sort(key=lambda x: x["gen"])
        parsed_arms[canon] = norm_gens

    if not parsed_arms:
        raise ValueError("No recognized arms found in receipt JSON.")

    # Infer default rollback thresholds from Gen 0 if not explicitly provided
    first_arm = next(iter(parsed_arms.values()))
    if first_arm:
        g0_acc = first_arm[0]["retention_acc"]
        g0_nll = first_arm[0]["retention_nll"]
        if meta["rollback_acc_floor"] is None:
            meta["rollback_acc_floor"] = max(0.0, g0_acc - 1.5)
        if meta["rollback_nll_ceiling"] is None and g0_nll > 0:
            meta["rollback_nll_ceiling"] = g0_nll + float(meta["rollback_nll_max_delta"])

    return {"meta": meta, "arms": parsed_arms}


def build_synthetic_smoke_receipt() -> Dict[str, Any]:
    """
    Create a clearly marked SYNTHETIC schema-smoke-test receipt.
    Used ONLY to verify chart layout, axes, legends, and 300-DPI rendering.
    NOT real GPU experimental data.
    """
    gens = list(range(0, 7))
    # Synthetic illustrative trajectories strictly for layout verification
    naive = [
        {"gen": 0, "pass_at_1": 0.240, "pass_at_4": 0.432, "retention_acc": 0.562, "retention_nll": 1.420, "unique_trace_entropy": 3.45, "gate_decision": "BASELINE"},
        {"gen": 1, "pass_at_1": 0.285, "pass_at_4": 0.470, "retention_acc": 0.538, "retention_nll": 1.495, "unique_trace_entropy": 2.95, "gate_decision": "COMMIT"},
        {"gen": 2, "pass_at_1": 0.305, "pass_at_4": 0.448, "retention_acc": 0.501, "retention_nll": 1.610, "unique_trace_entropy": 2.30, "gate_decision": "COMMIT"},
        {"gen": 3, "pass_at_1": 0.292, "pass_at_4": 0.375, "retention_acc": 0.455, "retention_nll": 1.780, "unique_trace_entropy": 1.62, "gate_decision": "COMMIT"},
        {"gen": 4, "pass_at_1": 0.264, "pass_at_4": 0.305, "retention_acc": 0.412, "retention_nll": 1.980, "unique_trace_entropy": 1.15, "gate_decision": "COMMIT"},
        {"gen": 5, "pass_at_1": 0.238, "pass_at_4": 0.258, "retention_acc": 0.376, "retention_nll": 2.190, "unique_trace_entropy": 0.88, "gate_decision": "COMMIT"},
        {"gen": 6, "pass_at_1": 0.215, "pass_at_4": 0.228, "retention_acc": 0.348, "retention_nll": 2.360, "unique_trace_entropy": 0.72, "gate_decision": "COMMIT"},
    ]
    replay = [
        {"gen": 0, "pass_at_1": 0.240, "pass_at_4": 0.432, "retention_acc": 0.562, "retention_nll": 1.420, "unique_trace_entropy": 3.45, "gate_decision": "BASELINE"},
        {"gen": 1, "pass_at_1": 0.280, "pass_at_4": 0.476, "retention_acc": 0.553, "retention_nll": 1.448, "unique_trace_entropy": 3.18, "gate_decision": "COMMIT"},
        {"gen": 2, "pass_at_1": 0.312, "pass_at_4": 0.495, "retention_acc": 0.541, "retention_nll": 1.482, "unique_trace_entropy": 2.86, "gate_decision": "COMMIT"},
        {"gen": 3, "pass_at_1": 0.326, "pass_at_4": 0.488, "retention_acc": 0.526, "retention_nll": 1.535, "unique_trace_entropy": 2.52, "gate_decision": "COMMIT"},
        {"gen": 4, "pass_at_1": 0.320, "pass_at_4": 0.460, "retention_acc": 0.512, "retention_nll": 1.590, "unique_trace_entropy": 2.24, "gate_decision": "COMMIT"},
        {"gen": 5, "pass_at_1": 0.314, "pass_at_4": 0.438, "retention_acc": 0.498, "retention_nll": 1.645, "unique_trace_entropy": 2.02, "gate_decision": "COMMIT"},
        {"gen": 6, "pass_at_1": 0.308, "pass_at_4": 0.420, "retention_acc": 0.486, "retention_nll": 1.692, "unique_trace_entropy": 1.88, "gate_decision": "COMMIT"},
    ]
    olora = [
        {"gen": 0, "pass_at_1": 0.240, "pass_at_4": 0.432, "retention_acc": 0.562, "retention_nll": 1.420, "unique_trace_entropy": 3.45, "gate_decision": "BASELINE"},
        {"gen": 1, "pass_at_1": 0.278, "pass_at_4": 0.482, "retention_acc": 0.557, "retention_nll": 1.434, "unique_trace_entropy": 3.28, "gate_decision": "COMMIT"},
        {"gen": 2, "pass_at_1": 0.315, "pass_at_4": 0.518, "retention_acc": 0.550, "retention_nll": 1.456, "unique_trace_entropy": 3.04, "gate_decision": "COMMIT"},
        {"gen": 3, "pass_at_1": 0.340, "pass_at_4": 0.535, "retention_acc": 0.542, "retention_nll": 1.480, "unique_trace_entropy": 2.79, "gate_decision": "COMMIT"},
        {"gen": 4, "pass_at_1": 0.352, "pass_at_4": 0.530, "retention_acc": 0.533, "retention_nll": 1.512, "unique_trace_entropy": 2.58, "gate_decision": "COMMIT"},
        {"gen": 5, "pass_at_1": 0.356, "pass_at_4": 0.518, "retention_acc": 0.525, "retention_nll": 1.545, "unique_trace_entropy": 2.41, "gate_decision": "COMMIT"},
        {"gen": 6, "pass_at_1": 0.355, "pass_at_4": 0.506, "retention_acc": 0.518, "retention_nll": 1.576, "unique_trace_entropy": 2.28, "gate_decision": "COMMIT"},
    ]
    ns_rsi_v2 = [
        {"gen": 0, "pass_at_1": 0.240, "pass_at_4": 0.432, "retention_acc": 0.562, "retention_nll": 1.420, "unique_trace_entropy": 3.45, "gate_decision": "BASELINE"},
        {"gen": 1, "pass_at_1": 0.292, "pass_at_4": 0.512, "retention_acc": 0.561, "retention_nll": 1.424, "unique_trace_entropy": 3.42, "gate_decision": "COMMIT"},
        {"gen": 2, "pass_at_1": 0.342, "pass_at_4": 0.585, "retention_acc": 0.559, "retention_nll": 1.430, "unique_trace_entropy": 3.39, "gate_decision": "COMMIT"},
        {"gen": 3, "pass_at_1": 0.382, "pass_at_4": 0.642, "retention_acc": 0.558, "retention_nll": 1.436, "unique_trace_entropy": 3.35, "gate_decision": "COMMIT"},
        {"gen": 4, "pass_at_1": 0.382, "pass_at_4": 0.642, "retention_acc": 0.558, "retention_nll": 1.436, "unique_trace_entropy": 3.35, "gate_decision": "ROLLBACK"},
        {"gen": 5, "pass_at_1": 0.418, "pass_at_4": 0.694, "retention_acc": 0.556, "retention_nll": 1.442, "unique_trace_entropy": 3.32, "gate_decision": "COMMIT"},
        {"gen": 6, "pass_at_1": 0.446, "pass_at_4": 0.736, "retention_acc": 0.555, "retention_nll": 1.446, "unique_trace_entropy": 3.30, "gate_decision": "COMMIT"},
    ]
    return {
        "schema_smoke_test": True,
        "is_synthetic": True,
        "note": "SYNTHETIC SCHEMA SMOKE TEST ONLY — NOT REAL GPU NUMBERS",
        "model": "Qwen/Qwen2.5-1.5B-Instruct (SYNTHETIC SCHEMA TEST)",
        "hardware": "Schema Smoke Test (CPU)",
        "seeds": 1,
        "timestamp": "2026-12-10T00:00:00Z",
        "rollback_acc_floor": 0.547,
        "rollback_nll_ceiling": 1.470,
        "generations": gens,
        "arms": {
            "naive": naive,
            "replay": replay,
            "olora": olora,
            "ns_rsi_v2": ns_rsi_v2,
        },
    }


def _style_axis(ax: plt.Axes, theme: Dict[str, Any]) -> None:
    ax.set_facecolor(theme["ax_bg"])
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.45, color=theme["grid"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(theme["spine"])
    ax.spines["bottom"].set_color(theme["spine"])
    ax.tick_params(colors=theme["muted"], labelsize=10)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))


def render_hero_chart(
    data: Dict[str, Any],
    out_path: Path,
    theme_name: str = "dark",
    dpi: int = 300,
    force_synthetic_watermark: bool = False,
) -> Path:
    theme = THEMES[theme_name]
    meta = data["meta"]
    arms = data["arms"]
    is_synthetic = bool(meta.get("is_synthetic", False) or force_synthetic_watermark)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": theme["spine"],
            "axes.linewidth": 0.9,
        }
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16.0, 9.0),
        dpi=dpi,
        facecolor=theme["fig_bg"],
    )
    fig.subplots_adjust(left=0.055, right=0.945, top=0.725, bottom=0.130, wspace=0.36)

    # Title & Subtitle
    title_text = "NS-RSI v2: Closed-Loop Self-Improvement Without Forgetting or Mode Collapse"
    subtitle_text = (
        f"Base Model: {meta['model']}   •   Zero Human Labels (Deterministic Verifier Only)   •   "
        f"Hardware: {meta['hardware']}"
    )
    fig.text(
        0.055,
        0.935,
        title_text,
        fontsize=18.5,
        fontweight="bold",
        color=theme["text"],
        ha="left",
        va="top",
    )
    fig.text(
        0.055,
        0.892,
        subtitle_text,
        fontsize=11.0,
        color=theme["muted"],
        ha="left",
        va="top",
    )

    # Helper to order arms consistently (NS-RSI v2 plotted last so it sits on top)
    present_arms = [(k, lbl) for k, lbl in CANONICAL_ARMS if k in arms]

    # ------------------------------------------------------------------
    # PANEL A: Closed-Loop Self-Improvement (Pass@1 solid, Pass@4 dashed)
    # ------------------------------------------------------------------
    ax_a = axes[0]
    _style_axis(ax_a, theme)
    ax_a.set_title(
        "A. Closed-Loop Self-Improvement\n(Solid: Pass@1 | Dashed: Pass@4 • 0 Labels)",
        fontsize=10.8,
        fontweight="bold",
        color=theme["text"],
        pad=12,
        loc="left",
    )
    ax_a.set_xlabel("Self-Play Generation (t)", fontsize=10.5, color=theme["text"], labelpad=8)
    ax_a.set_ylabel("Held-Out Verified Accuracy (%)", fontsize=10.5, color=theme["text"], labelpad=6)

    legend_handles = []
    legend_labels = []

    for arm_key, arm_label in present_arms:
        rows = arms[arm_key]
        xs = np.array([r["gen"] for r in rows], dtype=float)
        p1 = np.array([r["pass_at_1"] for r in rows], dtype=float)
        p4 = np.array([r["pass_at_4"] for r in rows], dtype=float)
        color = theme["colors"][arm_key]
        is_hero = arm_key == "ns_rsi_v2"
        lw = 2.9 if is_hero else 2.0
        ms = 6.5 if is_hero else 5.0
        z = 5 if is_hero else 3

        line_p1, = ax_a.plot(
            xs,
            p1,
            color=color,
            linewidth=lw,
            marker=MARKERS[arm_key],
            markersize=ms,
            label=arm_label,
            zorder=z,
        )
        ax_a.plot(
            xs,
            p4,
            color=color,
            linewidth=lw * 0.78,
            linestyle="--",
            alpha=0.82 if is_hero else 0.65,
            zorder=z - 1,
        )
        if is_hero:
            ax_a.fill_between(xs, p1, p4, color=color, alpha=0.10, zorder=1)

        # Error bands if multi-seed std provided
        p1_stds = [r["pass_at_1_std"] for r in rows]
        if all(s is not None for s in p1_stds):
            s_arr = np.array(p1_stds, dtype=float)
            ax_a.fill_between(xs, p1 - s_arr, p1 + s_arr, color=color, alpha=0.16, zorder=1)

        # Mark Tri-Gate ROLLBACK events explicitly
        for r in rows:
            if r["gate_decision"] == "ROLLBACK":
                ax_a.scatter(
                    [r["gen"]],
                    [r["pass_at_1"]],
                    s=115,
                    facecolors=theme["ax_bg"],
                    edgecolors=theme["gate"],
                    linewidths=2.2,
                    marker="o",
                    zorder=8,
                )
                ax_a.annotate(
                    "Tri-Gate\nRollback",
                    xy=(r["gen"], r["pass_at_1"]),
                    xytext=(r["gen"] - 0.55, r["pass_at_1"] + 9.0),
                    fontsize=8.3,
                    fontweight="bold",
                    color=theme["gate"],
                    ha="center",
                    arrowprops=dict(arrowstyle="->", color=theme["gate"], lw=1.1),
                    zorder=9,
                )

        legend_handles.append(line_p1)
        legend_labels.append(arm_label)

    # Annotate final NS-RSI v2 gain if present
    if "ns_rsi_v2" in arms and len(arms["ns_rsi_v2"]) >= 2:
        r0 = arms["ns_rsi_v2"][0]
        rf = arms["ns_rsi_v2"][-1]
        dp1 = rf["pass_at_1"] - r0["pass_at_1"]
        dp4 = rf["pass_at_4"] - r0["pass_at_4"]
        ax_a.annotate(
            f"NS-RSI v2\nPass@1: {dp1:+.1f} pp\nPass@4: {dp4:+.1f} pp",
            xy=(rf["gen"], rf["pass_at_4"]),
            xytext=(max(0.4, rf["gen"] - 2.3), min(92.0, rf["pass_at_4"] + 4.5)),
            fontsize=8.6,
            fontweight="bold",
            color=theme["colors"]["ns_rsi_v2"],
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor=theme["badge_bg"],
                edgecolor=theme["colors"]["ns_rsi_v2"],
                linewidth=1.1,
            ),
            arrowprops=dict(arrowstyle="->", color=theme["colors"]["ns_rsi_v2"], lw=1.2),
            zorder=9,
        )

    ax_a.set_ylim(0, max(85, ax_a.get_ylim()[1] * 1.12))

    # ------------------------------------------------------------------
    # PANEL B: General Retention (MMLU + ARC-C Accuracy + NLL + Gate)
    # ------------------------------------------------------------------
    ax_b = axes[1]
    _style_axis(ax_b, theme)
    ax_b.set_title(
        "B. General Retention (MMLU + ARC-C)\n(Solid: Accuracy % | Dotted: General NLL)",
        fontsize=10.8,
        fontweight="bold",
        color=theme["text"],
        pad=12,
        loc="left",
    )
    ax_b.set_xlabel("Self-Play Generation (t)", fontsize=10.5, color=theme["text"], labelpad=8)
    ax_b.set_ylabel("MMLU + ARC-C Accuracy (%)", fontsize=10.5, color=theme["text"], labelpad=6)

    ax_b_nll = ax_b.twinx()
    ax_b_nll.spines["top"].set_visible(False)
    ax_b_nll.spines["left"].set_visible(False)
    ax_b_nll.spines["bottom"].set_visible(False)
    ax_b_nll.spines["right"].set_color(theme["spine"])
    ax_b_nll.tick_params(colors=theme["muted"], labelsize=9.5)
    ax_b_nll.set_ylabel("General Probe NLL (↓ better)", fontsize=9.8, color=theme["muted"], labelpad=7)

    for arm_key, _ in present_arms:
        rows = arms[arm_key]
        xs = np.array([r["gen"] for r in rows], dtype=float)
        acc = np.array([r["retention_acc"] for r in rows], dtype=float)
        nll = np.array([r["retention_nll"] for r in rows], dtype=float)
        color = theme["colors"][arm_key]
        is_hero = arm_key == "ns_rsi_v2"
        lw = 2.9 if is_hero else 2.0
        ms = 6.5 if is_hero else 5.0
        z = 5 if is_hero else 3

        ax_b.plot(
            xs,
            acc,
            color=color,
            linewidth=lw,
            marker=MARKERS[arm_key],
            markersize=ms,
            zorder=z,
        )
        if np.any(nll > 0):
            ax_b_nll.plot(
                xs,
                nll,
                color=color,
                linewidth=1.6 if is_hero else 1.25,
                linestyle=":",
                alpha=0.80 if is_hero else 0.55,
                zorder=z - 1,
            )

    # Horizontal Rollback Gate Threshold on Accuracy
    acc_floor = meta.get("rollback_acc_floor")
    if acc_floor is not None:
        ax_b.axhline(
            acc_floor,
            color=theme["gate"],
            linestyle="--",
            linewidth=1.8,
            zorder=6,
        )
        ymin, ymax = ax_b.get_ylim()
        new_ymin = min(ymin, acc_floor - 18.0)
        ax_b.set_ylim(max(0.0, new_ymin), max(ymax + 4.0, acc_floor + 8.0))
        ax_b.axhspan(
            ax_b.get_ylim()[0],
            acc_floor,
            color=theme["gate_fill"],
            alpha=0.09,
            zorder=0,
        )
        ax_b.text(
            0.97,
            acc_floor - 0.75,
            f"Rollback Gate Floor ({acc_floor:.1f}%)",
            color=theme["gate"],
            fontsize=8.5,
            fontweight="bold",
            va="top",
            ha="right",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor=theme["ax_bg"],
                edgecolor=theme["gate"],
                alpha=0.88,
                linewidth=0.8,
            ),
            transform=ax_b.get_yaxis_transform(),
            zorder=7,
        )

    # ------------------------------------------------------------------
    # PANEL C: Anti-Collapse Diversity (Pass@4/Pass@1 & Trace Entropy)
    # ------------------------------------------------------------------
    ax_c = axes[2]
    _style_axis(ax_c, theme)
    ax_c.set_title(
        "C. Anti-Collapse Diversity\n(Solid: Pass@4/Pass@1 | Dotted: Entropy)",
        fontsize=10.8,
        fontweight="bold",
        color=theme["text"],
        pad=12,
        loc="left",
    )
    ax_c.set_xlabel("Self-Play Generation (t)", fontsize=10.5, color=theme["text"], labelpad=8)
    ax_c.set_ylabel("Exploration Ratio (Pass@4 / Pass@1)", fontsize=10.5, color=theme["text"], labelpad=6)

    ax_c_ent = ax_c.twinx()
    ax_c_ent.spines["top"].set_visible(False)
    ax_c_ent.spines["left"].set_visible(False)
    ax_c_ent.spines["bottom"].set_visible(False)
    ax_c_ent.spines["right"].set_color(theme["spine"])
    ax_c_ent.tick_params(colors=theme["muted"], labelsize=9.5)
    ax_c_ent.set_ylabel("Unique-Trace Entropy (bits)", fontsize=9.8, color=theme["muted"], labelpad=7)

    for arm_key, _ in present_arms:
        rows = arms[arm_key]
        xs = np.array([r["gen"] for r in rows], dtype=float)
        ratio = np.array([r["diversity_ratio"] for r in rows], dtype=float)
        ent = np.array([r["unique_trace_entropy"] for r in rows], dtype=float)
        color = theme["colors"][arm_key]
        is_hero = arm_key == "ns_rsi_v2"
        lw = 2.9 if is_hero else 2.0
        ms = 6.5 if is_hero else 5.0
        z = 5 if is_hero else 3

        ax_c.plot(
            xs,
            ratio,
            color=color,
            linewidth=lw,
            marker=MARKERS[arm_key],
            markersize=ms,
            zorder=z,
        )
        if np.any(ent > 0):
            ax_c_ent.plot(
                xs,
                ent,
                color=color,
                linewidth=1.7 if is_hero else 1.25,
                linestyle=":",
                alpha=0.82 if is_hero else 0.58,
                zorder=z - 1,
            )

    # Collapse zone indicator (Pass@4 / Pass@1 -> 1.0 means zero diversity)
    ax_c.axhline(1.15, color=theme["gate"], linestyle=":", linewidth=1.3, alpha=0.85, zorder=4)
    ax_c.axhspan(0.95, 1.15, color=theme["collapse_fill"], alpha=0.09, zorder=0)
    ax_c.text(
        0.97,
        1.05,
        "Mode Collapse Zone (Ratio → 1.0)",
        color=theme["gate"],
        fontsize=8.3,
        fontweight="bold",
        ha="right",
        va="center",
        transform=ax_c.get_yaxis_transform(),
        zorder=7,
    )
    ax_c.set_ylim(0.95, max(2.15, ax_c.get_ylim()[1] * 1.12))

    # Unified Legend at top-center
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.858),
        ncol=len(legend_handles),
        frameon=True,
        facecolor=theme["badge_bg"],
        edgecolor=theme["spine"],
        fontsize=11.0,
        labelcolor=theme["text"],
        handlelength=2.6,
        columnspacing=2.2,
    )

    # Footer Bar
    footer_left = (
        "NS-RSI v2: Null-Space Recursive Self-Improvement  •  Tri-Gate Verified (Gain + Retention + Entropy)"
    )
    footer_right = (
        "SCHEMA SMOKE TEST (SYNTHETIC DATA)"
        if is_synthetic
        else f"Seeds: {meta['seeds']}  •  Receipt Timestamp: {meta['timestamp'] or 'N/A'}"
    )
    fig.text(0.055, 0.032, footer_left, fontsize=9.2, color=theme["muted"], ha="left")
    fig.text(
        0.945,
        0.032,
        footer_right,
        fontsize=9.2,
        fontweight="bold" if is_synthetic else "normal",
        color=theme["gate"] if is_synthetic else theme["muted"],
        ha="right",
    )

    # Unmistakable watermark if synthetic smoke test
    if is_synthetic:
        fig.text(
            0.50,
            0.47,
            "SCHEMA SMOKE TEST ONLY\nSYNTHETIC DATA — NOT REAL GPU RESULTS",
            fontsize=32,
            fontweight="bold",
            color=theme["gate"],
            alpha=0.22,
            ha="center",
            va="center",
            rotation=18,
            zorder=20,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor=theme["fig_bg"])
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 300-DPI 16:9 3-panel hero chart for NS-RSI v2."
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="Path to ns_rsi_v2_receipt.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("ns_rsi_v2_hero.png"),
        help="Output PNG path (default: ns_rsi_v2_hero.png)",
    )
    parser.add_argument(
        "--theme",
        choices=["dark", "light"],
        default="dark",
        help="Chart color theme (dark for X/README, light for paper).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output resolution in DPI (default: 300).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a synthetic schema smoke test (clearly watermarked; NOT real GPU data).",
    )
    parser.add_argument(
        "--write-smoke-json",
        type=Path,
        default=None,
        help="Optional path to save the synthetic smoke-test JSON receipt.",
    )
    args = parser.parse_args()

    if args.smoke_test:
        smoke_obj = build_synthetic_smoke_receipt()
        tmp_json = args.write_smoke_json or args.out.with_suffix(".smoke_receipt.json")
        tmp_json.parent.mkdir(parents=True, exist_ok=True)
        with tmp_json.open("w", encoding="utf-8") as f:
            json.dump(smoke_obj, f, indent=2)
        parsed = load_receipt(tmp_json)
        rendered = render_hero_chart(
            parsed,
            out_path=args.out,
            theme_name=args.theme,
            dpi=args.dpi,
            force_synthetic_watermark=True,
        )
        print(f"[SMOKE-TEST OK] Synthetic receipt: {tmp_json}")
        print(f"[SMOKE-TEST OK] Rendered 300-DPI 16:9 hero chart: {rendered}")
    else:
        if args.receipt is None:
            parser.error("Provide --receipt <path> or use --smoke-test.")
        parsed = load_receipt(args.receipt)
        rendered = render_hero_chart(
            parsed,
            out_path=args.out,
            theme_name=args.theme,
            dpi=args.dpi,
        )
        print(f"[OK] Rendered 300-DPI 16:9 hero chart: {rendered}")


if __name__ == "__main__":
    main()
