# NS-RSI: Null-Space Recursive Self-Improvement for Dense and Sparse MoE LLMs


## What's New in `v0.3.0` ("Apex")

- **Dual-Space Invariance (`AnchorKLRegularizer`)**: CPU-stored top-$K$ Gen-0 Forward-KL trust region (`--kl-beta 0.05`) paired with Online Frequent-Directions activation null-space projection and post-`optimizer.step()` exact delta projection.
- **Spectral-Entropy Dynamic Rank Allocation (`DynamicSpectralBudget`)**: Allocates per-layer protected ranks proportionally to each layer's Roy–Vetterli spectral effective rank while enforcing a permanent orthogonal plasticity floor.
- **GRPO-Lite Verification Advantage Weighting (`VerificationAdvantageWeighter`)**: Weights verified self-play traces by inverse task difficulty $\times$ structural novelty ($1/\sqrt{c}$).
- **Crash-Resumable Colab T4 / Kaggle T4x2 Harness (`--resume`)**: Atomic `resume_state.json` checkpointing after every completed arm (`notebooks/ns_rsi_v3_closed_loop_t4_kaggle.ipynb`).
- **5-Seed × 8-Generation × 6-Arm Nonlinear PyTorch Statistical Proof (`bench/multi_seed_ablation.py`)**: `100.00%` held-out retention (`dNLL = +0.0001`), exact `0.00` subspace leakage, and `82.05%–85.75%` all-task continual skill (+42 to +72 pp over Naive STaR-LoRA, Experience Replay, v0.1 pre-AdamW, and O-LoRA; paired two-sided $t$-test $p \le 0.0011$). See [`docs/NS_RSI_v3_Technical_Report.pdf`](docs/NS_RSI_v3_Technical_Report.pdf).

![NS-RSI v0.3.0 Multi-Seed Nonlinear Continual Ablation](assets/ns_rsi_v3_multiseed_hero.png)


## What's New in v0.2.0 (NS-RSI v2: Zero-Label Closed-Loop Recursive Self-Improvement)

**NS-RSI v2** upgrades `ns-rsi` from single-step offline null-space projection to a **true zero-human-label, multi-generation closed-loop weight-rewriting engine** engineered for free **Colab T4 (15 GB)** and **Kaggle T4×2 (32 GB)** GPUs:

- **Post-AdamW Null-Space Projection + Null-Space LoRA-A Init (`ns_rsi/fd_nullspace.py`):** Eliminates AdamW momentum and weight-decay subspace leakage (`3.68e-01` in v0.1 → **`8.88e-08`** in v0.2, a **4.1M×** reduction).
- **Fold-Before-Sketch Online Weight Folding (`ns_rsi/v2_engine.py`):** Folds accepted $\Delta W_t = B_t A_t$ into base weights using $Q_t$ *before* folding Gen-$t$ activations into the Frequent-Directions sketch $Q_t \to Q_{t+1}$ and re-initializing `lora_A` in $\operatorname{null}(Q_{t+1}^\top)$.
- **Spectral-Weighted Tikhonov FD + Plasticity Floor:** Soft projection $P_\lambda = I - V\operatorname{diag}(\sigma_i^2 / (\sigma_i^2 + \lambda))V^\top$ with `max_subspace_ratio` guaranteeing permanent orthogonal plasticity across unbounded generations, plus `normalize_frobenius` and resumable `state_dict()` checkpoints.
- **4-Gate Anti-Collapse & Canary Controller (`ns_rsi/tri_gate_controller.py`):** Enforces Retention + Skill + Entropy Diversity + Held-Out Canary Anti-Deception gates with automatic rollback, optimizer reset, and adaptive trust-region LR backoff with 2-accept recovery hysteresis.
- **Zero-Label Deterministic Verifier & Goldilocks Filter (`ns_rsi/closed_loop_verifier.py`):** AST-hardened Python/symbolic/algorithmic sandbox with automatic difficulty escalation and Goldilocks learnability filtering (`goldilocks_band`).

### Verified CPU PyTorch Continual RSI Proof-of-Concept (`bench/verify_learnable_poc.py`)
*(4 sequential zero-label generations; Gen-0 Retention Baseline `Acc = 100.00%`, `NLL = 0.0002`)*

| Arm | Retention Acc | $\Delta$ Ret NLL | Current Task Skill | All-Task Continual Skill | Subspace Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `naive_star_lora` | `45.50%` (`-54.50 pp`) | `+7.9666` | `53.12%` | `47.34%` | — |
| `v01_pre_adamw_grad_proj` | `75.50%` (`-24.50 pp`) | `+3.4333` | `74.37%` | `67.19%` | `3.68e-01` |
| `o_lora` | `100.00%` (`+0.00 pp`) | `+0.0028` | `100.00%` | `39.06%` | — |
| **`ns_rsi_v2` (v0.2.0)** | **`100.00%` (`+0.00 pp`)** | **`+0.0001`** | **`91.87%`** | **`93.59%`** | **`8.88e-08`** |

### Quickstart (v0.2.0)

```bash
# Run full theorem + adversarial red-team test suite (all v0.1 + v0.2 tests)
pytest -v

# Run 4-generation CPU PyTorch continual RSI proof-of-concept (~5s)
python3 bench/verify_learnable_poc.py

# Run 4-arm closed-loop LLM ablation (Qwen2.5-1.5B-Instruct on T4 GPU, or --dry-run-cpu)
python3 bench/ns_rsi_v2_closed_loop_bench.py --generations 4 --output-dir ./runs/ns_rsi_v2

# Render 300-DPI 3-panel hero chart & live terminal watchdog
python3 viz/plot_ns_rsi_v2_hero.py --receipt ./runs/ns_rsi_v2/ns_rsi_v2_receipt.json --out ./runs/ns_rsi_v2/hero.png
python3 viz/live_rsi_terminal_demo.py --watch ./runs/ns_rsi_v2/events.jsonl --once --plain
```

> **1-Click Colab T4 / Kaggle T4×2 Notebook:** Open [`notebooks/ns_rsi_v2_closed_loop_t4_kaggle.ipynb`](notebooks/ns_rsi_v2_closed_loop_t4_kaggle.ipynb) for a self-contained, Drive-checkpointed 4-arm GPU run.

---


[![Open NS-Dense-RSI in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/l4rp7/ns-rsi/blob/main/notebooks/ns_dense_rsi_qwen_t4.ipynb)
[![Open NS-MoE-RSI in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/l4rp7/ns-rsi/blob/main/notebooks/ns_moe_rsi_olmoe_t4.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Author:** Shlok Bendkule (`l4rp7`) | **ORCID:** [0009-0004-8376-4387](https://orcid.org/0009-0004-8376-4387) | **Portfolio:** [https://l4rp7.github.io/](https://l4rp7.github.io/)

**NS-RSI** is a unified, lightweight framework for **continual weight-rewriting Recursive Self-Improvement (RSI)** in both **dense LLMs** (`Qwen/Qwen3.5-0.8B`) and **sparse Mixture-of-Experts (MoE) LLMs** (`allenai/OLMoE-1B-7B-0125-Instruct`, 4-bit NF4). By projecting candidate skill-acquisition updates strictly into the orthogonal complement of retention-anchor activations (MMLU + ARC-Challenge) and enforcing a hard rollback gate ($\Delta\text{NLL} < 0.03$, retention drift $< 1.0\text{ pp}$), NS-RSI solves catastrophic forgetting while unlocking unfrozen expert adaptation in looped MoE architectures.

## Architecture

```mermaid
flowchart LR
    A["Gen-t Model<br/>(Dense Qwen / 4-bit NF4 OLMoE)"] --> B["Retention Anchor Pass<br/>(MMLU + ARC-Challenge)"]
    B --> C["Exact SVD / QR Basis Q<br/>(Router-Aware Per-Expert for MoE)"]
    C --> D["Null-Space Projector<br/>P_null = I - Q Q^T"]
    A --> E["Self-Play Skill Rollouts<br/>(MATH-500 + GSM8K)"]
    E --> F["Candidate Gradients / dW"]
    D --> G["Projected Update<br/>dW_proj = dW (I - Q Q^T)"]
    F --> G
    G --> H{"Gated Rollback Controller<br/>delta_nll < 0.03 & drift < 1.0 pp?"}
    H -- "PASS" --> I["Accept Gen-(t+1) + Export Receipt"]
    H -- "FAIL" --> J["Restore Exact Gen-t Weights"]
```

### Solving the Frozen-Expert Bottleneck (`eelbaz/Recursive-Self-Improving-Loopers`)
Prior looped-MoE self-improvement harnesses (such as `rse_looper`) freeze MoE expert weights to avoid catastrophic forgetting, restricting adaptation to tiny loop/router scalars. **NS-MoE-RSI** unfreezes expert projections via 4-bit NF4 QLoRA and fits a **router-aware per-expert null-space projector** $P_{\text{null}}^{(e)} = I - Q_e Q_e^\top$ weighted by each expert's retention routing traffic, ensuring $\Delta W_e^{\text{proj}} X_{\text{ret}}^{(e)} = 0$ on retention anchors while giving experts full orthogonal capacity to acquire new reasoning skills.

## Verified Micro-MoE Results (`exp-14`)

| Method | Held-Out Skill Accuracy | Gain vs. `rse_looper` | Retention Anchor Drift |
| :--- | :---: | :---: | :---: |
| `rse_looper` (frozen-expert baseline) | 7.91% | — | +0.00 pp |
| **NS-MoE-RSI (ours, `exp-14`)** | **45.41%** | **+37.50 pp** | **+0.78 pp** (< 1.0 pp budget) |

## Repository Structure

- `ns_rsi/nullspace.py` — Exact SVD/QR `NullSpaceProjector` ($\|P_{\text{null}} g_{\text{ret}}\| < 10^{-6}$, matrix-free $g - Q(Q^\top g)$ and right-side $\Delta W - (\Delta W Q)Q^\top$) + `GatedRollbackController` ($\Delta\text{NLL} < 0.03$, $< 1.0\text{ pp}$ drift).
- `ns_rsi/moe_rsi.py` — `RouterAwareExpertProjector`, deterministic `MicroLoopedMoE`, and `NSMoERSIRunner` for `allenai/OLMoE-1B-7B-0125-Instruct` (4-bit NF4 QLoRA).
- `ns_rsi/dense_rsi.py` — `DenseNullSpaceHookManager` and `NSDenseRSIRunner` for continual weight-rewriting RSI on `Qwen/Qwen3.5-0.8B`.
- `tests/test_ns_rsi.py` — Deterministic CPU unit & micro-looped-MoE integration tests.
- `notebooks/ns_dense_rsi_qwen_t4.ipynb` — 1-click Colab T4 / Kaggle T4x2 notebook for NS-Dense-RSI on `Qwen/Qwen3.5-0.8B` (MATH-500 + GSM8K skill eval, MMLU + ARC-Challenge retention gate, JSON receipt export).
- `notebooks/ns_moe_rsi_olmoe_t4.ipynb` — 1-click Colab T4 / Kaggle T4x2 notebook for NS-MoE-RSI on `allenai/OLMoE-1B-7B-0125-Instruct` (4-bit NF4, MATH-500 + GSM8K, MMLU + ARC-Challenge retention gate, JSON receipt export).

## Quickstart

### 1. Run Deterministic CPU Verification Locally
```bash
git clone https://github.com/l4rp7/ns-rsi.git
cd ns-rsi
pip install -e ".[dev]"
pytest -v
```

### 2. Launch 1-Click GPU Experiments (Colab T4 / Kaggle T4x2)
- **NS-Dense-RSI (`Qwen/Qwen3.5-0.8B`):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/l4rp7/ns-rsi/blob/main/notebooks/ns_dense_rsi_qwen_t4.ipynb)
- **NS-MoE-RSI (`allenai/OLMoE-1B-7B-0125-Instruct`, 4-bit NF4):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/l4rp7/ns-rsi/blob/main/notebooks/ns_moe_rsi_olmoe_t4.ipynb)

### 3. Programmatic Usage
```python
import numpy as np
from ns_rsi import NullSpaceProjector, GatedRollbackController, RetentionMetrics

# Fit exact SVD null-space projector on retention-anchor activations
anchors = np.random.default_rng(0).normal(size=(64, 16))
proj = NullSpaceProjector(method="svd", energy_threshold=1.0).fit(anchors)

# Project any candidate gradient strictly orthogonal to retention subspace
g_cand = np.random.default_rng(1).normal(size=(64,))
g_safe = proj.project(g_cand)
assert np.linalg.norm(anchors.T @ g_safe) < 1e-6
```

## Citation

If you use NS-RSI in your research, please cite `CITATION.cff`:

```bibtex
@software{ns_rsi_2026,
  author       = {Shlok Bendkule},
  title        = {NS-RSI: Null-Space Recursive Self-Improvement for Dense and Sparse MoE LLMs},
  year         = {2026},
  month        = dec,
  version      = {0.1.0},
  url          = {https://github.com/l4rp7/ns-rsi},
  note         = {ORCID: 0009-0004-8376-4387}
}
```

## License

MIT License — Copyright (c) 2026 Shlok Bendkule (`l4rp7`). See [LICENSE](LICENSE).
