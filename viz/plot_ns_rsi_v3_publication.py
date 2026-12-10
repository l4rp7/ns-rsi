#!/usr/bin/env python3
"""Generate 300-DPI Publication Figures for NS-RSI v0.3.0 from `bench/multiseed_v3_receipt.json`.

Outputs:
  1. ns_rsi_v3_multiseed_hero.png      (2x2: Continual Skill, BWT, Pareto Frontier, Retention dNLL)
  2. ns_rsi_v3_spectral_leakage.png    (1x2: Subspace Leakage Log-Scale + Roy-Vetterli Layer Rank)

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARM_META = {
    "naive_star_lora": ("Naive STaR-LoRA", "#94A3B8", "--", "o"),
    "experience_replay": ("Experience Replay", "#F59E0B", "-.", "s"),
    "v01_pre_adamw": ("v0.1 Pre-AdamW Proj", "#EF4444", ":", "^"),
    "o_lora": ("O-LoRA (EMNLP'23)", "#8B5CF6", "--", "D"),
    "ns_rsi_v2": ("NS-RSI v0.2 (FD+Fold)", "#0EA5E9", "-", "v"),
    "ns_rsi_v3_apex": ("NS-RSI v0.3 Apex (Dual-Space)", "#10B981", "-", "P"),
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFBFD",
        }
    )


def plot_hero(receipt: dict, out_path: Path) -> None:
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=300)
    gens = list(range(receipt["n_generations"] + 1))
    traj = receipt["trajectories"]
    final = receipt["final_gen8_summary"]

    # Panel A: All-Task Continual Skill (%) over 8 Generations
    ax = axes[0, 0]
    for arm, (label, color, ls, mk) in ARM_META.items():
        y = np.array([row["all_skill_acc"]["mean"] for row in traj[arm]])
        ci = np.array([row["all_skill_acc"]["ci95"] for row in traj[arm]])
        lw = 2.6 if arm in ("ns_rsi_v3_apex", "ns_rsi_v2") else 1.7
        ax.plot(gens[1:], y[1:], label=label, color=color, linestyle=ls, marker=mk, linewidth=lw, markersize=5.5)
        ax.fill_between(gens[1:], np.clip(y[1:] - ci[1:], 0, 100), np.clip(y[1:] + ci[1:], 0, 100), color=color, alpha=0.13)
    ax.set_title("A. All-Task Continual Skill Accuracy (5 Seeds, 95% CI)")
    ax.set_xlabel("Continual Generation")
    ax.set_ylabel("Mean Accuracy Across All Seen Tasks (%)")
    ax.set_xticks(gens[1:])
    ax.set_ylim(0, 108)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=8.3, ncol=2)

    # Panel B: Backward Transfer (BWT, pp)
    ax = axes[0, 1]
    ax.axhline(0.0, color="#334155", linewidth=1.0, linestyle="-")
    for arm, (label, color, ls, mk) in ARM_META.items():
        y = np.array([row["bwt_pp"]["mean"] for row in traj[arm]])
        ci = np.array([row["bwt_pp"]["ci95"] for row in traj[arm]])
        lw = 2.6 if arm in ("ns_rsi_v3_apex", "ns_rsi_v2") else 1.7
        ax.plot(gens[1:], y[1:], label=label, color=color, linestyle=ls, marker=mk, linewidth=lw, markersize=5.5)
        ax.fill_between(gens[1:], y[1:] - ci[1:], y[1:] + ci[1:], color=color, alpha=0.12)
    ax.set_title("B. Backward Transfer Across Prior Generations (pp)")
    ax.set_xlabel("Continual Generation")
    ax.set_ylabel("Backward Transfer (pp, higher is better)")
    ax.set_xticks(gens[1:])
    ax.set_ylim(-95, 12)
    ax.grid(True)

    # Panel C: Retention vs Continual Skill Pareto Frontier (Gen 8)
    ax = axes[1, 0]
    offsets = {
        "naive_star_lora": (-45, 16),
        "experience_replay": (-118, 2),
        "v01_pre_adamw": (-110, -18),
        "o_lora": (-58, 10),
        "ns_rsi_v2": (-78, 8),
        "ns_rsi_v3_apex": (-108, -18),
    }
    for arm, (label, color, _, mk) in ARM_META.items():
        rx = final[arm]["ret_acc"]["mean"]
        rx_ci = final[arm]["ret_acc"]["ci95"]
        sy = final[arm]["all_skill_acc"]["mean"]
        sy_ci = final[arm]["all_skill_acc"]["ci95"]
        ax.errorbar(
            rx,
            sy,
            xerr=rx_ci,
            yerr=sy_ci,
            fmt=mk,
            color=color,
            ecolor=color,
            elinewidth=1.4,
            capsize=3.5,
            markersize=9.5 if "ns_rsi" in arm else 7.5,
            zorder=5,
        )
        dx, dy = offsets[arm]
        ax.annotate(
            label.split(" (")[0],
            (rx, sy),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if "ns_rsi" in arm else "normal",
            color="#0F172A",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
        )
    ax.set_title("C. Gen-8 Retention vs Continual Skill Pareto Frontier")
    ax.set_xlabel("Held-Out Retention Accuracy (%)")
    ax.set_ylabel("Gen-8 All-Task Continual Skill (%)")
    ax.set_xlim(88, 101.5)
    ax.set_ylim(0, 105)
    ax.grid(True)

    # Panel D: Held-Out Retention Delta-NLL (Gen 8 vs Gen 0)
    ax = axes[1, 1]
    arm_keys = list(ARM_META.keys())
    short_labels = [ARM_META[k][0].split(" (")[0].replace(" ", "\n") for k in arm_keys]
    colors = [ARM_META[k][1] for k in arm_keys]
    dnlls = [max(0.0, final[k]["delta_nll"]["mean"]) for k in arm_keys]
    cis = [final[k]["delta_nll"]["ci95"] for k in arm_keys]
    x = np.arange(len(arm_keys))
    bars = ax.bar(x, dnlls, color=colors, edgecolor="#1E293B", linewidth=0.7, alpha=0.9)
    ax.errorbar(x, dnlls, yerr=cis, fmt="none", ecolor="#334155", elinewidth=1.1, capsize=3)
    for bar, val in zip(bars, dnlls):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.008,
            f"{val:+.4f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_title("D. Held-Out Retention Drift (Delta-NLL vs Gen-0, lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.3)
    ax.set_ylabel("Delta Retention NLL (nats)")
    ax.set_ylim(0, max(v + c for v, c in zip(dnlls, cis)) * 1.18 + 0.03)
    ax.grid(True, axis="y")

    fig.suptitle(
        "NS-RSI v0.3.0 Multi-Seed Nonlinear Continual Learning Ablation (5 Seeds x 8 Generations x 6 Arms)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved -> {out_path}")


def plot_spectral_and_leakage(receipt: dict, out_path: Path) -> None:
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    final = receipt["final_gen8_summary"]

    # Panel A: Subspace Leakage (log10 scale, floor at 1e-8 for exact 0.0)
    ax = axes[0]
    proj_arms = ["v01_pre_adamw", "ns_rsi_v2", "ns_rsi_v3_apex"]
    labels = ["v0.1 Pre-AdamW\n(Gradient Only)", "NS-RSI v0.2\n(Post-Step + Fold)", "NS-RSI v0.3 Apex\n(Dual-Space + Spectral)"]
    colors = ["#EF4444", "#0EA5E9", "#10B981"]
    vals = [max(final[k]["leakage"]["mean"], 1e-8) for k in proj_arms]
    x = np.arange(len(proj_arms))
    bars = ax.bar(x, vals, color=colors, edgecolor="#1E293B", linewidth=0.8, width=0.55)
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 2.0)
    ax.axhline(1e-6, color="#64748B", linestyle="--", linewidth=1.0, label="Numerical Orthogonality Floor (1e-6)")
    for bar, raw_k in zip(bars, proj_arms):
        raw_v = final[raw_k]["leakage"]["mean"]
        txt = f"{raw_v:.2e}" if raw_v > 1e-8 else "< 1e-8\n(Exact 0.0)"
        y_pos = max(raw_v, 1e-8) * 1.8
        ax.text(bar.get_x() + bar.get_width() / 2.0, y_pos, txt, ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Max Subspace Leakage ||Q^T A^T||_F / ||A||_F (log)")
    ax.set_title("A. Elimination of AdamW Momentum Subspace Leakage")
    ax.legend(loc="upper right", fontsize=8.3)
    ax.grid(True, axis="y")

    # Panel B: Layer-wise Roy-Vetterli Effective Rank vs Allocated Rank (NS-RSI v0.3)
    ax = axes[1]
    sp = receipt["layer_spectral_profiles_v3"]
    layers = list(sp.keys())
    eff = [sp[l]["effective_rank"]["mean"] for l in layers]
    eff_ci = [sp[l]["effective_rank"]["ci95"] for l in layers]
    alloc = [sp[l]["allocated_rank"]["mean"] for l in layers]
    alloc_ci = [sp[l]["allocated_rank"]["ci95"] for l in layers]
    x = np.arange(len(layers))
    w = 0.34
    b1 = ax.bar(x - w / 2, eff, w, yerr=eff_ci, capsize=3, label="Roy-Vetterli Effective Rank", color="#6366F1", edgecolor="#1E293B", linewidth=0.7)
    b2 = ax.bar(x + w / 2, alloc, w, yerr=alloc_ci, capsize=3, label="Dynamically Allocated Rank", color="#10B981", edgecolor="#1E293B", linewidth=0.7)
    for bars, errs in ((b1, eff_ci), (b2, alloc_ci)):
        for b, e in zip(bars, errs):
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h + e + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Layer {l}" for l in layers], fontsize=9.5)
    ax.set_ylabel("Rank (out of d_in = 64)")
    ax.set_ylim(0, max(max(eff), max(alloc)) * 1.35 + 3)
    ax.set_title("B. DynamicSpectralBudget Per-Layer Rank Allocation (Gen 8)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, axis="y")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved -> {out_path}")


def main() -> None:
    receipt_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("bench/multiseed_v3_receipt.json")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/working_dir/c_c32684163e7b542a/artifacts/file_generation/ttl=63d/output")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    plot_hero(receipt, out_dir / "ns_rsi_v3_multiseed_hero.png")
    plot_spectral_and_leakage(receipt, out_dir / "ns_rsi_v3_spectral_leakage.png")


if __name__ == "__main__":
    main()
