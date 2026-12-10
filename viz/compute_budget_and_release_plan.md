# NS-RSI v2: Free-T4 & Kaggle T4x2 Compute Budget, Resumable Runner Plan & Anti-Hype Launch Kit

**Target Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters, 28 transformer layers, $d_{\text{model}}=1536$, $d_{\text{ff}}=8960$, GQA: 12 Q-heads / 2 KV-heads, $d_{\text{head}}=128$)  
**Experimental Matrix:** 4 Arms (`Naive Closed-Loop`, `Replay`, `O-LoRA`, `NS-RSI v2`) $\times$ 5–8 Self-Play Generations (`Gen 0..T`)  
**Zero Human Labels:** Every generation synthesizes its own tasks, samples $K=4$ rollouts, filters strictly via a deterministic sandbox verifier, and updates weights inside the Frequent-Directions (FD) null-space under Tri-Gate verification.

---

## 1. Exact VRAM Budget (Single T4 15.0 GB vs. Kaggle T4x2 30.0 GB)

### Model & Optimizer Footprint (`Qwen2.5-1.5B-Instruct`)
- **Base Weights (FP16):** $1.54 \times 10^9 \times 2\text{ B} = \mathbf{3.08\text{ GB}}$  
  *(Optional 4-bit NF4 QLoRA fallback: $\approx \mathbf{1.05\text{ GB}}$, though FP16 is preferred on T4 for clean exact null-space projection and faster matmuls without dequantization overhead.)*
- **LoRA Adapters (`r=16`, all 7 linear projections `q,k,v,o,gate,up,down` across 28 layers):**
  - Trainable parameters: $\approx 18.46\text{M}$ params.
  - FP32 adapter weights + gradients: $18.46\text{M} \times 8\text{ B} = \mathbf{0.15\text{ GB}}$.
  - Paged 8-bit AdamW (`bitsandbytes` `paged_adamw_8bit`) optimizer states: $\approx \mathbf{0.04\text{ GB}}$ (standard FP32 AdamW: $\mathbf{0.15\text{ GB}}$).
- **Batched Self-Play KV-Cache (`batch=16`, `max_len=1024`, FP16):**
  - Per-token KV size with 2 KV heads: $28 \text{ layers} \times 2\text{ (K,V)} \times 2\text{ heads} \times 128\text{ dim} \times 2\text{ B} = 28.67\text{ KB/tok}$.
  - Total KV-cache: $16 \times 1024 \times 28.67\text{ KB} = \mathbf{0.47\text{ GB}}$.
- **Training Activations (Gradient Checkpointing ON, `micro_batch=2`, `seq_len=1024`, FP16 + Flash/SDPA):**
  - Peak activation + logit buffer (vocab $151{,}936 \times 2 \times 1024 \times 2\text{ B}$ chunked CE or FP32 cast): $\approx \mathbf{2.4\text{–}3.2\text{ GB}}$ (use chunked cross-entropy or `micro_batch=1, grad_accum=8` to cap logit peak under **1.4 GB**).
- **Frequent-Directions (FD) Null-Space Sketch (`k=128` sketch vectors across projected layers):**
  - Per input-dim $d=1536$ sketch ($128 \times 1536 \times 4\text{ B}$ FP32): $0.79\text{ MB}$ per layer.
  - Across 28 layers (shared input-space sketches for QKV/O and GateUp/Down): $\approx \mathbf{88\text{–}145\text{ MB}}$ total (can stay permanently in VRAM or pin to host RAM between updates).
- **CUDA Context + PyTorch Allocator Fragmentation Margin:** $\approx \mathbf{1.2\text{ GB}}$ (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).

### Peak VRAM Summary Table

| Configuration | Base Weights | LoRA + Opt | Activations / KV | FD Sketch | CUDA Overhead | **Peak VRAM** | **T4 Headroom (15.0 GB)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP16 + LoRA (Recommended)** | 3.08 GB | 0.30 GB | 3.10 GB | 0.15 GB | 1.20 GB | **7.83 GB** | **+7.17 GB Safe** |
| **FP16 + LoRA (`batch=16` rollout peak)** | 3.08 GB | 0.15 GB | 1.85 GB | 0.15 GB | 1.20 GB | **6.43 GB** | **+8.57 GB Safe** |
| **NF4 QLoRA Fallback** | 1.05 GB | 0.19 GB | 2.60 GB | 0.15 GB | 1.20 GB | **5.19 GB** | **+9.81 GB Safe** |

> **Critical T4 Rule:** Always call `torch.cuda.empty_cache(); gc.collect()` between the rollout phase (`model.eval()`) and the update phase (`model.train()`), and use `torch.float16` (Turing SM 7.5 has native FP16 Tensor Cores, NOT native BF16).

---

## 2. Exact Wall-Clock Runtime Budget (4 Arms $\times$ 5–8 Generations)

Assumptions per generation on a single NVIDIA T4 (FP16 Tensor Cores, `Qwen2.5-1.5B-Instruct`, batched `batch=16` decoding at ~280–360 aggregate tok/s):
- **Phase 1 — Self-Play Problem Synthesis + $K=4$ Rollouts:** 64 problems $\times 4$ rollouts = 256 completions $\times \sim 260$ avg tokens = ~66.5k tokens $\rightarrow$ **~3.2 min**
- **Phase 2 — Deterministic Sandbox Verification (CPU parallel subprocesses):** 256 traces $\rightarrow$ **~0.25 min**
- **Phase 3 — Filtered SFT/RFT LoRA Update + FD Null-Space Projection:** ~64–128 verified traces, 2 epochs, `grad_accum=8` $\rightarrow$ **~1.4 min** (Naive/Replay: ~1.1 min; O-LoRA/NS-RSI v2: ~1.4 min)
- **Phase 4 — Held-Out Benchmark Eval (`Pass@1`, `Pass@4`, Entropy) + MMLU/ARC-C Retention Probe (200 stratified items):** $\rightarrow$ **~1.8 min**
- **Phase 5 — Tri-Gate Decision + Atomic Checkpoint Commit/Rollback:** $\rightarrow$ **~0.15 min**

**Per-Generation Wall-Clock Total:** **~6.8 minutes / generation** (conservative upper bound: **8.0 min / gen**).

### End-to-End 4-Arm Wall-Clock Table

| Run Profile | Total Arm-Generations | 1x Colab Free T4 (Sequential) | Kaggle T4x2 (2 Arms Parallel: GPU 0 + GPU 1) | Fits Single Unattended Kaggle 12h Session? |
| :--- | :---: | :---: | :---: | :---: |
| **Smoke / Pilot (4 arms $\times$ 3 gens)** | 12 | ~1.4 hrs | **~0.75 hrs** | Yes (15x margin) |
| **Core Proof Run (4 arms $\times$ 5 gens)** | 20 | ~2.3–2.7 hrs | **~1.2–1.4 hrs** | Yes (8x margin) |
| **Full Paper Run (4 arms $\times$ 8 gens)** | 32 | ~3.6–4.3 hrs | **~1.9–2.2 hrs** | Yes (5x margin) |
| **3-Seed Paper Run (4 arms $\times$ 6 gens $\times$ 3 seeds)** | 72 | ~8.2–9.6 hrs (use resume) | **~4.2–5.0 hrs** | Yes (2.4x margin) |

---

## 3. Hands-Free Atomic Checkpoint & Resume Architecture

Colab disconnects after inactivity/T4 quota limits, and Kaggle terminates headless `Save & Run All` notebooks at 12 hours. Never lose a generation:

### Canonical Resumable Directory Layout
```text
ns_rsi_v2_run/
├── ns_rsi_v2_receipt.json          # Master receipt (atomically replaced after every gen)
├── ns_rsi_v2_events.jsonl          # Append-only telemetry stream for live_rsi_terminal_demo.py
├── run_state.json                  # Exact cursor: {"arm": "ns_rsi_v2", "next_gen": 4, "seed": 42}
└── checkpoints/
    ├── naive/gen_000/ ...
    ├── replay/gen_000/ ...
    ├── olora/gen_000/ ...
    └── ns_rsi_v2/
        ├── active_adapter/         # Current committed LoRA weights
        ├── fd_sketch.pt            # Frequent-Directions basis state
        └── gen_003_snapshot/       # Last committed snapshot for instant Tri-Gate rollback
```

### Atomic Write & Timeout Guard Protocol
1. **Atomic JSON Writes:** Always write to `<file>.tmp` followed by `os.fsync(fd)` and `os.replace(tmp_path, target_path)`. A crash mid-write never corrupts `ns_rsi_v2_receipt.json` or `run_state.json`.
2. **Idempotent Startup Resume:** On boot, the runner reads `run_state.json` (from `/content/drive/MyDrive/ns_rsi_v2_run` on Colab or `/kaggle/working/ns_rsi_v2_run` on Kaggle). If an arm+gen already exists in `ns_rsi_v2_receipt.json`, it skips straight to `next_gen`, reloads `active_adapter/` + `fd_sketch.pt`, and continues seamlessly.
3. **Kaggle 12h Graceful Exit Guard:** Track `elapsed_hours = (time.time() - boot_ts) / 3600`. If `elapsed_hours >= 10.5`, finish the current generation, flush `ns_rsi_v2_receipt.json`, render `ns_rsi_v2_hero.png`, and exit with code `0` so Kaggle saves all output artifacts cleanly.
4. **Kaggle T4x2 Parallelism:** Launch two independent OS processes (`CUDA_VISIBLE_DEVICES=0` running `naive,replay` and `CUDA_VISIBLE_DEVICES=1` running `olora,ns_rsi_v2`), writing separate per-arm receipts (`receipt_gpu0.json`, `receipt_gpu1.json`) and merging them into `ns_rsi_v2_receipt.json` on completion.

---

## 4. Anti-Hype Viral Launch Kit (GitHub, X, Hacker News, r/LocalLLaMA)

### Core Positioning Hook
> **"Watch a 1.5B model rewrite its own weights live with zero human labels — without forgetting or collapsing."**

### GitHub README Hero Structure
1. **Top Banner (3 lines max):** Title (`NS-RSI v2`), 1-sentence thesis (null-space projected closed-loop self-improvement with deterministic verification and Tri-Gate rollback on a single 15 GB T4), and badges (`Colab T4`, `Kaggle T4x2`, `Zero Human Labels`, `MIT License`).
2. **Above-the-Fold Media Pair:**
   - **30-second terminal clip** recorded from `live_rsi_terminal_demo.py` showing live `COMMIT` and `ROLLBACK` events in real time.
   - **300-DPI 3-Panel Hero Chart** rendered from `plot_ns_rsi_v2_hero.py` directly from the committed `ns_rsi_v2_receipt.json` (link directly to the raw JSON receipt underneath the image!).
3. **One-Command Reproducibility Box:** Exact Colab/Kaggle command + hardware/time stamp (`~1.3 hrs on free Kaggle T4x2`).

### Platform-Specific Launch Angles
- **X / Twitter (5-Tweet Technical Thread):**
  - *Tweet 1 (Video + Hook):* 30s terminal recording of `live_rsi_terminal_demo.py` + *"Closed-loop self-training usually dies in 2 ways: catastrophic forgetting or mode collapse. We projected LoRA weight updates into the Frequent-Directions null-space of general knowledge and gated every generation with a deterministic verifier. Watch Qwen2.5-1.5B rewrite its own weights on a free T4 — zero human labels."*
  - *Tweet 2 (Hero Chart):* Attach the 3-panel 300-DPI dark-theme PNG comparing Naive vs. Replay vs. O-LoRA vs. NS-RSI v2.
  - *Tweet 3 (The Mechanism in 3 Bullets):* (1) Deterministic verifier only, (2) Frequent-Directions null-space projection (`<150 MB` VRAM), (3) Tri-Gate automatic rollback when retention or trace entropy drops.
  - *Tweet 4 (Honest Scope & Failures):* Explicitly show a real `ROLLBACK` generation and where the method plateaus.
  - *Tweet 5 (Code + Raw Receipt):* Link to GitHub repo, raw `ns_rsi_v2_receipt.json`, and 1-click Kaggle/Colab runner.
- **Hacker News (`Show HN`):**
  - *Title:* `Show HN: NS-RSI v2 – Closed-loop self-training for 1.5B LLMs in the null-space (1x T4, zero labels)`
  - *First Comment:* Lead immediately with engineering constraints (how FD sketch fits in <150 MB on Turing FP16, why Naive collapses in Panel C, exact wall-clock cost, and explicit limitations). Zero marketing adjectives.
- **r/LocalLLaMA:**
  - *Title:* `I got Qwen2.5-1.5B to self-improve over N generations on a free T4 with zero human labels by projecting updates into a Frequent-Directions null-space (code + raw receipts)`
  - *Body:* Lead with the 3-panel chart, VRAM table (`7.8 GB` peak on T4), and exact comparison against O-LoRA and Replay.

---

## 5. Strict Credibility Shield (Non-Negotiable Publishing Rules)

1. **Zero Synthetic-as-Real Contamination:** Any chart generated via `--smoke-test` carries an indelible `"SCHEMA SMOKE TEST ONLY — SYNTHETIC DATA"` watermark. Never post or crop a smoke-test chart as an experimental result.
2. **No AGI / Unbounded Self-Improvement Claims:** Explicitly state that NS-RSI v2 improves performance **only on deterministically verifiable tasks** (code/math/formal checks) and is bounded by the base model's exploration floor and verifier coverage.
3. **Publish Rollbacks & Plateaus:** Show every `ROLLBACK` event in the receipt and Panel A. A real rollback proves the safety gate actually works and immediately earns trust with ML engineers.
4. **Raw Receipts Always Linked:** Every published figure must point to the exact `ns_rsi_v2_receipt.json`, git commit SHA, random seed(s), and base model revision hash that produced it.
5. **Exact Attribution & Clean Filenames:** Keep all repository and release filenames clean and strictly scoped to `ns_rsi_v2_*`.
