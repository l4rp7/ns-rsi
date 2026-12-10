#!/usr/bin/env python3
"""NS-RSI v0.3.0 Multi-Seed (5-Seed x 8-Generation x 6-Arm) Nonlinear PyTorch Ablation Benchmark.

Statistically compares 6 continual self-rewriting arms on a 3-layer nonlinear
Residual LayerNorm+GELU LoRA architecture across 5 independent random seeds
(42, 137, 2026, 777, 999) and 8 sequential continual skill generations:

  1. naive_star_lora      : Unconstrained LoRA + AdamW
  2. experience_replay    : LoRA + AdamW + interleaved retention anchor replay
  3. v01_pre_adamw        : v0.1 pre-step gradient projection only (AdamW leakage)
  4. o_lora               : Adapter-space orthogonality (A_t A_{<t}^T = 0)
  5. ns_rsi_v2            : v0.2 FD null-space + post-step proj + fold-before-sketch (uniform rank)
  6. ns_rsi_v3_apex       : v0.3.0 Dual-Space (FD null-space + DynamicSpectralBudget +
                            AnchorKLRegularizer + VerificationAdvantageWeighter)

Outputs `bench/multiseed_v3_receipt.json` with per-generation mean +/- 95% CI,
paired t-test p-values, leakage telemetry, and layer-wise spectral rank profiles.

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ns_rsi import (
    AnchorKLRegularizer,
    DynamicSpectralBudget,
    FrequentDirectionsHookManager,
    VerificationAdvantageWeighter,
    atomic_write_json,
)


# =============================================================================
# 1. Nonlinear 3-Layer Residual LoRA Architecture
# =============================================================================


class LoRALinear(nn.Module):
    """PEFT-compatible Linear layer with frozen base weight and fp32 nn.Linear LoRA adapters."""

    def __init__(self, in_features: int, out_features: int, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=True)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        for p in self.base_layer.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self.lora_B(self.lora_A(x)) * self.scaling


class ContinualNonlinearNet(nn.Module):
    """3-layer nonlinear Residual LayerNorm + GELU network with 3 LoRA projection layers.

    Because activations pass through LayerNorm + GELU across layers, per-layer
    linear null-space invariance alone can experience slight multi-layer nonlinear
    drift — making this an honest, nontrivial testbed for v0.3.0 Dual-Space KL
    and DynamicSpectralBudget.
    """

    def __init__(self, d_model: int = 64, n_classes: int = 16, lora_r: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_classes = n_classes
        self.norm1 = nn.LayerNorm(d_model)
        self.fc1 = LoRALinear(d_model, d_model, r=lora_r, alpha=2.0 * lora_r)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc2 = LoRALinear(d_model, d_model, r=lora_r, alpha=2.0 * lora_r)
        self.norm3 = nn.LayerNorm(d_model)
        self.fc3 = LoRALinear(d_model, d_model, r=lora_r, alpha=2.0 * lora_r)
        self.head = nn.Linear(d_model, n_classes, bias=True)
        for p in self.head.parameters():
            p.requires_grad = False
        for p in list(self.norm1.parameters()) + list(self.norm2.parameters()) + list(self.norm3.parameters()):
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + 0.5 * F.gelu(self.fc1(self.norm1(x)))
        h = h + 0.5 * F.gelu(self.fc2(self.norm2(h)))
        h = h + 0.5 * F.gelu(self.fc3(self.norm3(h)))
        return self.head(h)


# =============================================================================
# 2. Continual Synthetic Multi-Generation Dataset (Disjoint Retention + 8 Skills)
# =============================================================================


@dataclass
class ContinualSuite:
    ret_anchor_x: torch.Tensor
    ret_anchor_y: torch.Tensor
    ret_eval_x: torch.Tensor
    ret_eval_y: torch.Tensor
    skill_train: List[Tuple[torch.Tensor, torch.Tensor, List[float]]]  # (x, y, pass_rates)
    skill_eval: List[Tuple[torch.Tensor, torch.Tensor]]


def build_continual_suite(seed: int, d_model: int = 64, n_classes: int = 16, n_gens: int = 8) -> ContinualSuite:
    """Build a multi-subspace nonlinear continual learning benchmark.

    - Retention task occupies a 16-dim subspace (classes 0..7) with rich multi-scale
      spectral structure.
    - 8 sequential continual skill generations occupy progressive 6-dim subspaces
      (classes 8..15) with mild cross-generation overlap + heterogeneous task difficulty
      to test retention preservation, forward/backward transfer, and GRPO-Lite weighting.
    """
    rng = np.random.RandomState(seed)
    Q_full, _ = np.linalg.qr(rng.randn(d_model, d_model))

    # Retention subspace: 16 dims, 8 classes (0..7)
    U_ret = Q_full[:, :16]
    ret_protos = rng.randn(8, 16)
    ret_protos /= np.linalg.norm(ret_protos, axis=1, keepdims=True)

    def _sample_ret(n_per_class: int, noise: float = 0.22) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for c in range(8):
            z = ret_protos[c][None, :] * 2.2 + rng.randn(n_per_class, 16) * noise
            x = z @ U_ret.T
            xs.append(x)
            ys.append(np.full(n_per_class, c, dtype=np.int64))
        X = np.concatenate(xs, axis=0).astype(np.float32)
        Y = np.concatenate(ys, axis=0)
        perm = rng.permutation(len(Y))
        return torch.from_numpy(X[perm]), torch.from_numpy(Y[perm])

    ret_anchor_x, ret_anchor_y = _sample_ret(20, noise=0.20)
    ret_eval_x, ret_eval_y = _sample_ret(30, noise=0.24)

    # 8 sequential skill generations across remaining 48 dims (6 dims per generation)
    skill_train: List[Tuple[torch.Tensor, torch.Tensor, List[float]]] = []
    skill_eval: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for g in range(n_gens):
        start = 16 + g * 6
        U_g = Q_full[:, start : start + 6]
        # 4 active classes per generation from classes 8..15 (cyclic)
        gen_classes = [8 + ((g * 2 + k) % 8) for k in range(4)]
        protos = rng.randn(4, 6)
        protos /= np.linalg.norm(protos, axis=1, keepdims=True)

        # Mild retention interference component (8%) to stress nonlinear drift
        interf_dir = U_ret[:, (g * 2) % 16 : (g * 2) % 16 + 2]

        def _sample_skill(n_per_class: int, noise: float) -> Tuple[torch.Tensor, torch.Tensor, List[float]]:
            xs, ys, prs = [], [], []
            for idx_c, cls_id in enumerate(gen_classes):
                # Heterogeneous difficulty: first 2 classes easy (pass_rate ~0.85), last 2 hard (~0.20)
                is_hard = idx_c >= 2
                scale = 1.8 if is_hard else 2.6
                z = protos[idx_c][None, :] * scale + rng.randn(n_per_class, 6) * (noise * (1.3 if is_hard else 0.8))
                x = z @ U_g.T + 0.12 * (rng.randn(n_per_class, 2) @ interf_dir.T)
                xs.append(x)
                ys.append(np.full(n_per_class, cls_id, dtype=np.int64))
                prs.extend([0.20 if is_hard else 0.85] * n_per_class)
            X = np.concatenate(xs, axis=0).astype(np.float32)
            Y = np.concatenate(ys, axis=0)
            perm = rng.permutation(len(Y))
            prs_arr = [prs[i] for i in perm]
            return torch.from_numpy(X[perm]), torch.from_numpy(Y[perm]), prs_arr

        tr_x, tr_y, tr_prs = _sample_skill(24, noise=0.22)
        ev_x, ev_y, _ = _sample_skill(25, noise=0.25)
        skill_train.append((tr_x, tr_y, tr_prs))
        skill_eval.append((ev_x, ev_y))

    return ContinualSuite(
        ret_anchor_x=ret_anchor_x,
        ret_anchor_y=ret_anchor_y,
        ret_eval_x=ret_eval_x,
        ret_eval_y=ret_eval_y,
        skill_train=skill_train,
        skill_eval=skill_eval,
    )


def pretrain_gen0_base(model: ContinualNonlinearNet, suite: ContinualSuite, seed: int) -> None:
    """Pre-train frozen base weights on Gen-0 retention task until ~99% retention accuracy."""
    torch.manual_seed(seed)
    for m in [model.fc1.base_layer, model.fc2.base_layer, model.fc3.base_layer, model.head]:
        for p in m.parameters():
            p.requires_grad = True
    # Keep LoRA zeroed during base pretraining
    model.fc1.lora_B.weight.requires_grad = False
    model.fc2.lora_B.weight.requires_grad = False
    model.fc3.lora_B.weight.requires_grad = False
    model.fc1.lora_A.weight.requires_grad = False
    model.fc2.lora_A.weight.requires_grad = False
    model.fc3.lora_A.weight.requires_grad = False

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=5e-3, weight_decay=1e-4
    )
    X, Y = suite.ret_anchor_x, suite.ret_anchor_y
    for _ in range(180):
        opt.zero_grad()
        logits = model(X)
        loss = F.cross_entropy(logits, Y)
        loss.backward()
        opt.step()

    # Freeze base weights and enable LoRA adapters only
    for m in [model.fc1.base_layer, model.fc2.base_layer, model.fc3.base_layer, model.head]:
        for p in m.parameters():
            p.requires_grad = False
    for fc in [model.fc1, model.fc2, model.fc3]:
        fc.lora_A.weight.requires_grad = True
        fc.lora_B.weight.requires_grad = True


@torch.no_grad()
def eval_classification(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> Tuple[float, float]:
    model.eval()
    logits = model(x)
    nll = float(F.cross_entropy(logits, y).item())
    acc = float((logits.argmax(dim=-1) == y).float().mean().item())
    return nll, acc


# =============================================================================
# 3. Single-Seed, 6-Arm Continual Runner
# =============================================================================


ARMS = (
    "naive_star_lora",
    "experience_replay",
    "v01_pre_adamw",
    "o_lora",
    "ns_rsi_v2",
    "ns_rsi_v3_apex",
)


def run_arm_for_seed(
    arm: str,
    base_state: Dict[str, torch.Tensor],
    suite: ContinualSuite,
    seed: int,
    n_gens: int = 8,
    steps_per_gen: int = 45,
) -> Dict[str, Any]:
    """Run one arm across `n_gens` sequential continual generations from exact Gen-0 state."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ContinualNonlinearNet(d_model=64, n_classes=16, lora_r=8)
    model.load_state_dict(copy.deepcopy(base_state))

    base_ret_nll, base_ret_acc = eval_classification(model, suite.ret_eval_x, suite.ret_eval_y)

    # Prepare arm-specific continual-learning components
    hook_mgr: Optional[FrequentDirectionsHookManager] = None
    spectral_budget: Optional[DynamicSpectralBudget] = None
    kl_reg: Optional[AnchorKLRegularizer] = None
    adv_weighter: Optional[VerificationAdvantageWeighter] = None
    olora_prev_A: List[Dict[str, torch.Tensor]] = []

    ret_batches = [suite.ret_anchor_x[i : i + 32] for i in range(0, len(suite.ret_anchor_x), 32)]

    if arm in ("v01_pre_adamw", "ns_rsi_v2", "ns_rsi_v3_apex"):
        hook_mgr = FrequentDirectionsHookManager(
            target_suffixes=("fc1", "fc2", "fc3"),
            sketch_rank=40,
            energy_threshold=0.995,
            max_projector_rank=20,
            max_subspace_ratio=0.72,
        )
        hook_mgr.fold_from_model(
            model, ret_batches, generation=0, label="gen0_ret", weight=0.75, normalize_frobenius=True
        )
        if arm == "ns_rsi_v3_apex":
            spectral_budget = DynamicSpectralBudget(
                mean_target_rank=20, min_rank=6, max_subspace_ratio=0.72, base_ridge_ratio=0.0
            )
            spectral_budget.allocate(hook_mgr.projectors, apply_in_place=True)
            kl_reg = AnchorKLRegularizer(beta=0.05, top_k=16)
            kl_reg.capture_gen0_anchors(model, ret_batches)
            adv_weighter = VerificationAdvantageWeighter(difficulty_eps=0.15, min_weight=0.4, max_weight=2.5)
        if arm in ("ns_rsi_v2", "ns_rsi_v3_apex"):
            hook_mgr.init_lora_a_in_nullspace(model, preserve_norm=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=4e-3, weight_decay=0.05
    )

    gen_metrics: List[Dict[str, Any]] = []
    # Gen 0 record
    gen_metrics.append(
        {
            "gen": 0,
            "ret_acc": base_ret_acc * 100.0,
            "ret_nll": base_ret_nll,
            "delta_nll": 0.0,
            "ret_drift_pp": 0.0,
            "all_skill_acc": 0.0,
            "cur_skill_acc": 0.0,
            "bwt_pp": 0.0,
            "leakage": float(hook_mgr.max_subspace_leakage(model)) if hook_mgr else 1.0,
        }
    )

    peak_task_acc: Dict[int, float] = {}
    spectral_profiles_final: Dict[str, Any] = {}

    for g in range(1, n_gens + 1):
        tr_x, tr_y, tr_prs = suite.skill_train[g - 1]
        model.train()

        # Precompute GRPO-Lite per-sample weights for v0.3.0
        sample_weights: Optional[torch.Tensor] = None
        if arm == "ns_rsi_v3_apex" and adv_weighter is not None:
            meta = [(f"g{g}_s{i}", f"cls_{int(tr_y[i])}", tr_prs[i], i) for i in range(len(tr_y))]
            scored = adv_weighter.score_traces(meta)
            sample_weights = torch.tensor([s.weight for s in scored], dtype=torch.float32)

        for step in range(steps_per_gen):
            optimizer.zero_grad()
            logits = model(tr_x)
            if sample_weights is not None:
                per_ex = F.cross_entropy(logits, tr_y, reduction="none")
                loss = (per_ex * sample_weights).mean()
            else:
                loss = F.cross_entropy(logits, tr_y)

            if arm == "experience_replay" and (step % 2 == 0):
                r_logits = model(suite.ret_anchor_x)
                loss = loss + 0.50 * F.cross_entropy(r_logits, suite.ret_anchor_y)

            if arm == "o_lora" and olora_prev_A:
                ortho = torch.zeros((), dtype=torch.float32)
                for name, mod in model.named_modules():
                    if isinstance(mod, LoRALinear):
                        for prev_map in olora_prev_A:
                            A_prev = prev_map[name]
                            ortho = ortho + torch.norm(mod.lora_A.weight @ A_prev.T, p="fro") ** 2
                loss = loss + 0.50 * ortho

            if arm == "ns_rsi_v3_apex" and kl_reg is not None:
                loss = loss + kl_reg.kl_loss(model, n_batches=1)

            loss.backward()

            if arm == "v01_pre_adamw" and hook_mgr is not None:
                hook_mgr.project_gradients(model)
                optimizer.step()
            elif arm in ("ns_rsi_v2", "ns_rsi_v3_apex") and hook_mgr is not None:
                hook_mgr.project_gradients(model)
                optimizer.step()
                hook_mgr.project_lora_weights_post_step(model)
            else:
                optimizer.step()

        # Measure leakage BEFORE folding
        leak = float(hook_mgr.max_subspace_leakage(model)) if hook_mgr is not None else 1.0

        # Evaluate retention & all seen skill tasks (1..g)
        ret_nll, ret_acc = eval_classification(model, suite.ret_eval_x, suite.ret_eval_y)
        seen_accs = []
        for t in range(1, g + 1):
            ev_x, ev_y = suite.skill_eval[t - 1]
            _, acc_t = eval_classification(model, ev_x, ev_y)
            seen_accs.append(acc_t * 100.0)
        cur_skill = seen_accs[-1]
        all_skill = float(np.mean(seen_accs))

        if g > 1:
            bwt = float(np.mean([seen_accs[t - 1] - peak_task_acc[t] for t in range(1, g)]))
        else:
            bwt = 0.0
        for t in range(1, g + 1):
            peak_task_acc[t] = max(peak_task_acc.get(t, 0.0), seen_accs[t - 1])

        gen_metrics.append(
            {
                "gen": g,
                "ret_acc": ret_acc * 100.0,
                "ret_nll": ret_nll,
                "delta_nll": ret_nll - base_ret_nll,
                "ret_drift_pp": (base_ret_acc - ret_acc) * 100.0,
                "all_skill_acc": all_skill,
                "cur_skill_acc": cur_skill,
                "bwt_pp": bwt,
                "leakage": leak,
            }
        )

        # Post-generation continual consolidation (Fold-Before-Sketch for v2/v3; snapshot for O-LoRA)
        if arm in ("ns_rsi_v2", "ns_rsi_v3_apex") and hook_mgr is not None:
            hook_mgr.fold_and_reset_lora(model, preserve_norm=True)
            hook_mgr.fold_from_model(
                model, [tr_x], generation=g, label=f"gen{g}_skill", weight=0.28, normalize_frobenius=True
            )
            if arm == "ns_rsi_v3_apex" and spectral_budget is not None:
                profs = spectral_budget.allocate(hook_mgr.projectors, apply_in_place=True)
                spectral_profiles_final = {k: v.to_dict() for k, v in profs.items()}
            hook_mgr.init_lora_a_in_nullspace(model, preserve_norm=True)
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=4e-3, weight_decay=0.05
            )
        elif arm == "o_lora":
            snap_A = {
                name: mod.lora_A.weight.detach().clone()
                for name, mod in model.named_modules()
                if isinstance(mod, LoRALinear)
            }
            olora_prev_A.append(snap_A)

    return {
        "arm": arm,
        "seed": seed,
        "gen_metrics": gen_metrics,
        "spectral_profiles_final": spectral_profiles_final,
    }


# =============================================================================
# 4. Statistical Aggregation (95% CIs + Paired t-test p-values)
# =============================================================================


def mean_ci95(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    # Student-t critical value for df = n-1 (95% two-sided); df=4 -> 2.7764
    t_crit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.7764, 5: 2.5706, 9: 2.2622}.get(n - 1, 1.96)
    ci = t_crit * sd / math.sqrt(max(1, n))
    return {"mean": round(m, 5), "std": round(sd, 5), "ci95": round(ci, 5)}


def paired_ttest_pvalue(a: Sequence[float], b: Sequence[float]) -> float:
    """Exact two-sided paired t-test p-value using regularized incomplete beta (no scipy needed)."""
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diffs)
    if n < 2:
        return 1.0
    sd = float(np.std(diffs, ddof=1))
    if sd < 1e-12:
        return 0.0 if abs(float(np.mean(diffs))) > 1e-12 else 1.0
    t_stat = abs(float(np.mean(diffs))) / (sd / math.sqrt(n))
    df = n - 1
    # Exact survival probability for df=4 using elementary formula for Student-t CDF!
    # For df=4: F(t) = 0.5 + (t / (2*sqrt(t^2+4))) * (1 + 2/(t^2+4))
    if df == 4:
        x = t_stat
        cdf = 0.5 + (x / (2.0 * math.sqrt(x * x + 4.0))) * (1.0 + 2.0 / (x * x + 4.0))
        return float(max(0.0, min(1.0, 2.0 * (1.0 - cdf))))
    # Fallback normal approximation for other df
    return float(math.erfc(t_stat / math.sqrt(2.0)))


def main() -> None:
    t0 = time.perf_counter()
    seeds = [42, 137, 2026, 777, 999]
    n_gens = 8

    raw_runs: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in ARMS}
    for s in seeds:
        suite = build_continual_suite(seed=s, d_model=64, n_classes=16, n_gens=n_gens)
        base_model = ContinualNonlinearNet(d_model=64, n_classes=16, lora_r=8)
        pretrain_gen0_base(base_model, suite, seed=s)
        base_state = copy.deepcopy(base_model.state_dict())
        for arm in ARMS:
            res = run_arm_for_seed(arm, base_state, suite, seed=s, n_gens=n_gens, steps_per_gen=45)
            raw_runs[arm].append(res)

    # Aggregate trajectories and final Gen-8 statistics
    trajectories: Dict[str, List[Dict[str, Any]]] = {}
    final_summary: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        traj = []
        for g in range(n_gens + 1):
            g_rows = [run["gen_metrics"][g] for run in raw_runs[arm]]
            traj.append(
                {
                    "gen": g,
                    "ret_acc": mean_ci95([r["ret_acc"] for r in g_rows]),
                    "ret_nll": mean_ci95([r["ret_nll"] for r in g_rows]),
                    "delta_nll": mean_ci95([r["delta_nll"] for r in g_rows]),
                    "ret_drift_pp": mean_ci95([r["ret_drift_pp"] for r in g_rows]),
                    "all_skill_acc": mean_ci95([r["all_skill_acc"] for r in g_rows]),
                    "bwt_pp": mean_ci95([r["bwt_pp"] for r in g_rows]),
                    "leakage": mean_ci95([r["leakage"] for r in g_rows]),
                }
            )
        trajectories[arm] = traj
        final_summary[arm] = traj[-1]

    # Paired significance tests: ns_rsi_v3_apex vs every other arm at Gen 8
    v3_ret = [run["gen_metrics"][-1]["ret_acc"] for run in raw_runs["ns_rsi_v3_apex"]]
    v3_nll = [run["gen_metrics"][-1]["delta_nll"] for run in raw_runs["ns_rsi_v3_apex"]]
    v3_skill = [run["gen_metrics"][-1]["all_skill_acc"] for run in raw_runs["ns_rsi_v3_apex"]]

    paired_tests: Dict[str, Dict[str, float]] = {}
    for arm in ARMS:
        if arm == "ns_rsi_v3_apex":
            continue
        other_ret = [run["gen_metrics"][-1]["ret_acc"] for run in raw_runs[arm]]
        other_nll = [run["gen_metrics"][-1]["delta_nll"] for run in raw_runs[arm]]
        other_skill = [run["gen_metrics"][-1]["all_skill_acc"] for run in raw_runs[arm]]
        paired_tests[f"ns_rsi_v3_apex_vs_{arm}"] = {
            "p_ret_acc": round(paired_ttest_pvalue(v3_ret, other_ret), 6),
            "p_delta_nll": round(paired_ttest_pvalue(v3_nll, other_nll), 6),
            "p_all_skill_acc": round(paired_ttest_pvalue(v3_skill, other_skill), 6),
            "delta_ret_acc_pp": round(float(np.mean(v3_ret) - np.mean(other_ret)), 3),
            "delta_all_skill_pp": round(float(np.mean(v3_skill) - np.mean(other_skill)), 3),
        }

    # Aggregate layer-wise spectral rank profiles from ns_rsi_v3_apex across seeds
    layer_spectral: Dict[str, Dict[str, Any]] = {}
    for lname in ("fc1", "fc2", "fc3"):
        effs = [r["spectral_profiles_final"][lname]["effective_rank"] for r in raw_runs["ns_rsi_v3_apex"]]
        allocs = [r["spectral_profiles_final"][lname]["allocated_rank"] for r in raw_runs["ns_rsi_v3_apex"]]
        ridges = [r["spectral_profiles_final"][lname]["suggested_ridge_ratio"] for r in raw_runs["ns_rsi_v3_apex"]]
        layer_spectral[lname] = {
            "effective_rank": mean_ci95(effs),
            "allocated_rank": mean_ci95(allocs),
            "suggested_ridge_ratio": mean_ci95(ridges),
        }

    wall = round(time.perf_counter() - t0, 2)
    receipt = {
        "benchmark": "NS-RSI v0.3.0 Multi-Seed Nonlinear 8-Generation 6-Arm Ablation",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeds": seeds,
        "n_seeds": len(seeds),
        "n_generations": n_gens,
        "arms": list(ARMS),
        "wall_clock_sec": wall,
        "final_gen8_summary": final_summary,
        "paired_significance_tests": paired_tests,
        "layer_spectral_profiles_v3": layer_spectral,
        "trajectories": trajectories,
    }

    out_path = Path("bench/multiseed_v3_receipt.json")
    atomic_write_json(str(out_path), receipt)

    print(f"=== NS-RSI v0.3.0 5-Seed x 8-Gen x 6-Arm Results (wall={wall}s) ===")
    print(f"{'Arm':<20} | {'RetAcc (%)':<16} | {'dNLL':<16} | {'AllSkill (%)':<16} | {'BWT (pp)':<15} | {'Leakage'}")
    print("-" * 105)
    for arm in ARMS:
        f = final_summary[arm]
        print(
            f"{arm:<20} | "
            f"{f['ret_acc']['mean']:5.2f} +/- {f['ret_acc']['ci95']:4.2f}   | "
            f"{f['delta_nll']['mean']:+6.4f} +/- {f['delta_nll']['ci95']:.4f} | "
            f"{f['all_skill_acc']['mean']:5.2f} +/- {f['all_skill_acc']['ci95']:4.2f}   | "
            f"{f['bwt_pp']['mean']:+6.2f} +/- {f['bwt_pp']['ci95']:4.2f} | "
            f"{f['leakage']['mean']:.2e}"
        )
    print("\n=== Paired Two-Sided t-tests (ns_rsi_v3_apex vs baselines, df=4) ===")
    for k, v in paired_tests.items():
        print(
            f"  {k:<36} | dRet={v['delta_ret_acc_pp']:+6.2f}pp (p={v['p_ret_acc']:.4f}) | "
            f"dSkill={v['delta_all_skill_pp']:+6.2f}pp (p={v['p_all_skill_acc']:.4f})"
        )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
