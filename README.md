# NS-RSI: Null-Space Recursive Self-Improvement for Local, Dense & Sparse MoE LLMs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25083205.svg)](https://doi.org/10.5281/zenodo.25083205) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![ORCID](https://img.shields.io/badge/ORCID-0009--0004--8376--4387-a6ce39.svg)](https://orcid.org/0009-0004-8376-4387)

> **Author:** [Shlok Bendkule](https://l4rp7.github.io/) · [ORCID `0009-0004-8376-4387`](https://orcid.org/0009-0004-8376-4387) · [Figshare Preprint DOI](https://doi.org/10.6084/m9.figshare.35308015)

## What's New in `v0.8.0` ("SENS Dual-Branch Self-Evolution & MSP Cold-Replay Gating")

Adds two pure-NumPy, zero-external-dependency frontier engines directly integrating late-2026 self-evolution and zero-gradient verification research into `ns-rsi`:

- **SENS Dual-Branch Needs-Driven Self-Evolution (`ns_rsi/sens_loop.py`, `arXiv:2612.20551`):**
  - **Support-Aware Conditional Divergence (`compute_support_aware_divergence`):** Float64-exact top-$K$ union KL weighted by teacher mass inside the student support ($\omega_t$) with length normalization and truncation damping (Eqs. 1–3).
  - **Skeleton-Deduplicated Pool A + Strictly Disjoint Pool B (`select_pool_a_opd`, `select_pool_b_rl`, `SENSDualBranchController`):** Isolates sparse branching-token failures after OPD collapses mean token KL to `~4e-4` via $w_k(q) = A(q; S_{k+1}, T_k) \cdot [\hat{p}_{T_k}(q) - \hat{p}_{S_{k+1}}(q)]_+$ (Eq. 4) with zero skeleton overlap across rounds.
  - **e-Geodesic Directionality Diagnostics (`compute_e_geodesic_projection`):** Verifies that OPD tracks each round's 1D $(S_k, T_k)$ geodesic while each new RL round turns into genuinely new orthogonal directions rather than oscillating.
- **MSP Cold-Replay & 4-Fold Group-CV Gate (`ns_rsi/msp_gate.py`, `arXiv:2612.20369`):**
  - **4-Fold Scaffold/Domain Group-CV Escalation (`build_group_cv_folds`, `evaluate_group_cv_gate`):** Catches in-sample calibration probe overfitting (`1.000` in-sample vs chance OOF) and automatically unlocks GGUF-native structural edits (`architecture_native`) when weight capacity saturates.
  - **4-Way Split Scorecard (`evaluate_msp_split_scorecard`):** Never pools repair and abstention into a single scalar (blocking Always-Refuse dummies), enforcing deterministic per-query abstention with zero weight edits alongside retention, anti-slop, and consumer inference speed gates.
  - **Hook-Safe Structural Diff Auditor & Two-Stage Cold Replay (`audit_structural_diff`, `ColdReplayVerifier`):** Strips framework-injected lazy hooks (Hugging Face `_hf_hook`, Unsloth, PyTorch hooks), flags hidden non-registered fitted state, and replays serialized calibration-built artifacts cold onto a fresh base model with zero-gradient verification.

## What's New in `v0.7.1` ("Frontier Consumer-GPU Self-Distillation, SLR-Merge & MTP Alignment")

Five verified 2026 research engines engineered specifically for **single/dual consumer GPUs (8–24 GB VRAM)** and **standalone drop-in GGUF + universal `.lora.gguf`** workflows (`llama.cpp`, Ollama, LM Studio):

- **Verified On-Policy Self-Distillation (`ns_rsi/self_distill.py`):** Combines **OASIS** shortest-verified scaffold selection (`arXiv:2609.37915`), **DCE** zero-extra-VRAM co-evolving detached teacher + **SRCL** concise verified self-rewrites (`arXiv:2609.30652`), and **VOPD** Rao-Blackwellized verifier-projected distillation (`arXiv:2611.30325`), with a built-in safety guard blocking unverified forward-KL collapse (`arXiv:2611.38946`).
- **SLR-Merge Activation-Space Gram LoRA Composer (`ns_rsi/slr_merge.py` + `ns-rsi-merge` CLI):** Gradient-free activation-space QR-SVD merging (`arXiv:2612.16644`) with optional float64 null-space retention projection (`<1e-13` leak, `arXiv:2511.11051`), pure-Python GGUF v3 LoRA reader (`read_gguf_lora_tensors`), and Qwen4 GDN key mappings (`attn_qkv`, `attn_qkv_gate`).
- **Soft-MTP & Two-Stage Frozen-Backbone MTP Drafter Alignment (`ns_rsi/mtp_align.py`):** 1-line straight-through KL gradient recovery hook (`soft_mtp_ce_gradient_hook`, `arXiv:2610.38331`) + frozen-backbone `TwoStageMTPAligner` (`arXiv:2611.25813`, `arXiv:2610.00888`) to protect native speculative decoding (`nextn` / `blk.40`) acceptance rates after backbone LoRA fine-tuning.
- **MoE-Sieve Routing-Guided Hot-Expert Profiler (`ns_rsi/moe_sieve.py`):** 1-pass gradient-free top-25% hot-expert router profiler (`arXiv:2603.24044`) emitting PEFT target regexes, with an explicit `gguf_trunk_only=True` safeguard for 3D-packed `IQ4_XS`/`IQ2_S` consumer GGUFs.
- **R³-LoRA Continual Rank-1 Direction Budget Manager (`ns_rsi/r3_budget.py`):** Global retention, sensitivity-guided reallocation, dormancy expiry, and reactivation of rank-1 LoRA slots (`arXiv:2612.15207`) to prevent plasticity death across unbounded continual cycles.

```bash
# Merge multiple specialist .lora.gguf adapters via SLR-Merge + null-space retention guard
ns-rsi-merge --lora dev.lora.gguf:1.0 --lora ui.lora.gguf:1.0 --lora agi.lora.gguf:1.0 \
  --rank 48 --u-ret u_ret.npy --grams layer_grams.npz --out merged_r48.lora.gguf
```

## What's New in `v0.6.0` ("Null-Space Weight Space Programming")

- **Closed-Form Orthogonal Multi-Specialist WSP (`ns_rsi/wsp.py`):** Compiles verified contrast pairs directly into zero-gradient LoRA adapters strictly orthogonal both to the retention basis $U_{\text{ret}}$ (shared directly with `FrequentDirectionsNullSpace`) and across previously compiled specialists via sequential QR accumulation (`<1e-6` retention & cross-skill leakage).
- **Composable Weight-Space Skill Algebra (`+a +b -c`):** Amplify, omit, or suppress/unlearn behaviors in weight space (`{"reasoning": +1.0, "coding": +0.8, "sycophancy": -0.6}`) by flipping the sign on `lora_B` while keeping `lora_A` strictly inside $\operatorname{null}(U_{\text{ret}}^\top)$, guaranteeing $\Delta W \, U_{\text{ret}} = 0$.
- **Circuit-Atlas (`.cidx`) Sensitivity & Safety Guardrails (`WSPCircuitAtlas`, `compute_cidx_layer_weights`):** Applies middle-late reasoning depth weighting + periodic full-attention boost for hybrid SSM/Attention MoE trunks while strictly excluding unused MTP/`nextn` heads (`blk.>=num_layers`), MoE router gates (`ffn_gate_inp`), embeddings, and 1D norm tensors.
- **Generation-0.5 Warm-Start + Portable Anchor Packs + CLI (`ns-rsi-wsp`):** Warm-starts PyTorch PEFT LoRAs (`warm_start_peft_lora`), folds WSP subspaces back into `FrequentDirectionsNullSpace` (`fold_wsp_into_fd_nullspace`) so subsequent NS-RSI cycles never overwrite compiled skills, enforces retention-gated multi-alpha tournaments (`select_best_alpha`), saves/loads portable `.npz` pre-calibrated anchor packs, and exports atomic GGUF v3 LoRAs + Ollama `Modelfile`s (`ns-rsi-wsp demo` / `ns-rsi-wsp compile`).
- **Pure-NumPy Core Fix:** Fixed an import-time `@torch.no_grad()` crash in `dual_space_regularizer.py` so `pip install ns-rsi` works cleanly in pure-NumPy environments without PyTorch installed.

## What's New in `v0.5.0` ("GGUF & Local Stack")

- **Pure-Python GGUF v3 LoRA Exporter (`ns_rsi/gguf_export.py`):** Atomically exports verified `LoRA_live` checkpoints into spec-compliant GGUF v3 LoRA adapters (`general.type = "adapter"`, `adapter.type = "lora"`) loadable directly by **`llama.cpp`** (`llama-server --lora`) and **`ollama`** (`Modelfile ADAPTER`).
- **Auto-Export Hook in `ns-rsi-serve`:** Pass `--export-gguf ./ns_rsi_latest.gguf --gguf-arch qwen2 --ollama-base qwen2.5:1.5b` and every verified RSI hot-swap (or rollback) atomically updates your `.gguf` adapter and `Modelfile`.
- **Standalone CLI (`ns-rsi-export-gguf`):** Export any saved checkpoint on demand (`ns-rsi-export-gguf --state-dir ./ns_rsi_state --out ./ns_rsi_latest.gguf --ollama-base qwen2.5:1.5b`).
- **PyPI & Zenodo Ready:** Added GitHub Actions OIDC Trusted Publisher workflow (`.github/workflows/publish-pypi.yml`) and `.zenodo.json` metadata.

## What's New in `v0.4.0` ("Local Daemon")

Built specifically for **consumer PCs & local AI rigs** (`r/LocalLLaMA`, RTX 3090/4090/5090, Apple Silicon, or CPU demo mode). Run a local OpenAI-compatible server (`ns-rsi-serve`) that serves foreground chat with **zero lag** while running background Null-Space RSI during idle GPU cycles:

- **Shadow-Adapter Dual-Buffer Hot-Swap (`ns_rsi/local_daemon.py`)**: `LoRA_live` serves `/v1/chat/completions` while `LoRA_shadow` trains during idle cycles and hot-swaps atomically (`< 5 ms`) between user turns.
- **Power-Outage-Safe, Storage-Bounded Checkpoints (`ns_rsi/checkpoint_manager.py`)**: Saves compact LoRA deltas with atomic `tmp -> fsync -> os.replace` + SHA-256 `manifest.json`. Automatically quarantines corrupted/partial writes on boot after a crash or power outage and enforces a strict ring-buffer disk cap (`--max-disk-mb 500`, `--keep-last-k 3`, pinning `gen0` + `best` + `active`).
- **Failure-Aware Contrastive Rollback (`ns_rsi/failure_memory.py`)**: When an RSI cycle degrades performance, weights revert cleanly to the last verified checkpoint while `failure_ledger.jsonl` retains *what went wrong*, feeding a differentiable SimPO/DPO-Lite contrastive loss (`compute_contrastive_failure_loss`) + reflection hints into the next cycle.
- **Safe Meta-RSI + Immutable Kernel (`MetaRSIEvolver`)**: Adapts mutable RSI knobs (`learning_rate`, `kl_beta`, `temperature`, `contrastive_weight`) from gate outcomes while verifying an **Immutable Kernel SHA-256** over Retention/Canary/Tri-Gate thresholds so the model can never reward-hack its own verifier.
- **Desktop Resource Governor (`ns_rsi/resource_governor.py`)**: Instantly pauses RSI on active user requests, within `--idle-grace-sec`, or when GPU temperature exceeds `--max-gpu-temp` (78°C) or free VRAM drops below `--min-free-vram-mb`.

### Local Daemon Quickstart (`ns-rsi-serve`)

```bash
# Install editable package
pip install -e .

# 1. Instant zero-GPU laptop demo (real PyTorch LoRA shadow-adapter + HTTP server)
ns-rsi-serve --demo-cpu --port 8080 --state-dir ./ns_rsi_state

# 2. Real local HuggingFace + PEFT model (e.g. Qwen2.5-1.5B / 7B on consumer GPU)
ns-rsi-serve --model Qwen/Qwen2.5-1.5B-Instruct --port 8080 --max-disk-mb 500 --max-gpu-temp 78

# Point Open WebUI / Cline / Continue.dev to http://127.0.0.1:8080/v1
# Inspect live RSI telemetry, log a user correction, or trigger/rollback manually:
curl http://127.0.0.1:8080/v1/rsi/status
curl -X POST http://127.0.0.1:8080/v1/rsi/feedback -H "Content-Type: application/json" \
  -d '{"prompt":"17 * 23 = ?","chosen_good":"391","rejected_bad":"381"}'
curl -X POST http://127.0.0.1:8080/v1/rsi/trigger -H "Content-Type: application/json" -d '{"force":true}'
curl -X POST http://127.0.0.1:8080/v1/rsi/rollback -H "Content-Type: application/json" -d '{}'
```

### Verified Real Tesla T4 GPU Results (`Qwen/Qwen2.5-1.5B-Instruct`, 4-Arm Closed-Loop Run)

*(Real 28.2-minute Tesla T4 GPU run, `7.60 GB` peak VRAM, zero OOM, zero data leakage)*

| Arm | Max Null-Space Orthogonality Residual | Held-Out `Pass@4` | Tier 4 Unlocked |
| :--- | :---: | :---: | :---: |
| `naive_star_lora` | — | `6.25%` | No |
| `experience_replay` | — | `6.25%` | No |
| `o_lora` | — | `6.25%` | No |
| **`ns_rsi` (ours)** | **`9.58e-14`** | **`12.50%` (2× baselines)** | **Yes (`25.0%`)** |

> **1-Click T4 / Kaggle Local Daemon Verification Notebook:** [`notebooks/ns_rsi_v4_local_daemon_t4_kaggle.ipynb`](notebooks/ns_rsi_v4_local_daemon_t4_kaggle.ipynb) (runs `HFLoRABackend` with real verifiable self-play, Frequent-Directions null-space projection, and held-out `Pass@2` evaluation — zero HF token required).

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
  version      = {0.7.1},
  url          = {https://github.com/l4rp7/ns-rsi},
  note         = {ORCID: 0009-0004-8376-4387}
}
```

## License

MIT License — Copyright (c) 2026 Shlok Bendkule (`l4rp7`). See [LICENSE](LICENSE).