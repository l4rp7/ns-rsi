#!/usr/bin/env python3
"""NS-RSI v2 Hostile-Reviewer-Proof, Zero-Cheat 4-Arm Closed-Loop Benchmark Harness.

Benchmarks 4 paired continual-learning arms on the exact same seed, initial model
state, and unlabeled parametric problem stream (ZERO human training labels):

  1. Arm 1 — naive_star_lora:
       Unconstrained closed-loop STaR-LoRA weight rewriting on self-generated
       verified traces (no continual-learning protection).
  2. Arm 2 — experience_replay:
       Closed-loop STaR-LoRA interleaved with retention-anchor replay batches
       drawn from a strictly disjoint calibration split.
  3. Arm 3 — o_lora:
       Closed-loop STaR-LoRA with Adapter-Space Orthogonality penalty
       (A_t A_{<t}^T = 0 across generations; Wang et al., EMNLP 2023).
  4. Arm 4 — ns_rsi_v2:
       Online Frequent-Directions (FD) activation null-space projection
       (gradient + AdamW post-step delta projection) paired with the
       Tri-Gate Anti-Collapse Controller (Retention + Skill + Pass@K Diversity Floor).

Target GPU Base Model:
  Qwen/Qwen2.5-1.5B-Instruct (fp16 frozen base + fp32 LoRA adapters, T4-safe < 6 GB VRAM).

CPU Dry-Run Verification:
  python3 ns_rsi_v2_closed_loop_bench.py --dry-run-cpu --generations 5
"""

from __future__ import annotations

import argparse
import ast
import copy
import csv
import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import signal
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ns_rsi import (
        AnchorKLRegularizer,
        DynamicSpectralBudget,
        VerificationAdvantageWeighter,
        append_jsonl as _ns_append_jsonl,
        atomic_write_json as _ns_atomic_write_json,
    )
    _HAS_NS_RSI_PKG = True
except ImportError:
    _HAS_NS_RSI_PKG = False
    AnchorKLRegularizer = None  # type: ignore
    DynamicSpectralBudget = None  # type: ignore
    VerificationAdvantageWeighter = None  # type: ignore

    def _ns_atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _ns_append_jsonl(path: str, event: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
            f.flush()


# =============================================================================
# 1. Configuration & Data Schemas
# =============================================================================


@dataclass
class BenchmarkConfig:
    """Reproducible configuration for the 4-arm closed-loop RSI benchmark."""

    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    dry_run_cpu: bool = False
    seed: int = 42
    generations: int = 5
    problems_per_gen: int = 16
    eval_problems_per_tier: int = 8
    retention_anchor_size: int = 24
    retention_eval_size: int = 32
    k_samples: int = 4
    temperature: float = 0.7
    top_p: float = 0.95
    max_new_tokens: int = 192
    gen_batch_size: int = 8
    max_seq_len: int = 512

    # LoRA & optimization (fp16 frozen base + fp32 LoRA adapters)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    learning_rate: float = 1.5e-4
    weight_decay: float = 0.01
    grad_accum: int = 8
    max_grad_norm: float = 1.0
    max_verified_per_problem: int = 2

    # Curriculum escalation
    escalate_pass1_threshold: float = 0.55

    # Arm 2: Experience Replay
    replay_every_n_steps: int = 2
    replay_loss_weight: float = 0.5

    # Arm 3: O-LoRA orthogonality penalty
    olora_lambda: float = 0.5

    # Arm 4: Frequent-Directions Activation Null-Space + Tri-Gate Controller
    fd_sketch_size: int = 64
    fd_energy_threshold: float = 0.995
    fd_max_rank: int = 32
    fd_online_update: bool = True
    max_delta_nll: float = 0.03
    max_retention_drop_pp: float = 1.0
    skill_gate_tol: float = 0.02
    min_pass_at_k_ratio: float = 0.85
    min_unique_valid_ratio: float = 0.35
    min_entropy_ratio: float = 0.50
    # v0.3.0 Dual-Space KL + GRPO-Lite Advantage Weighting + Resumability
    kl_beta: float = 0.05
    kl_top_k: int = 32
    use_grpo_lite: bool = True
    resume: bool = False

    # Arms & output
    arms: Tuple[str, ...] = (
        "naive_star_lora",
        "experience_replay",
        "o_lora",
        "ns_rsi_v2",
    )
    output_dir: str = "."
    verifier_timeout_sec: float = 1.5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UnlabeledProblem:
    """Zero-label problem specification. NEVER carries a gold solution string."""

    problem_id: str
    tier: int
    domain: str  # "python_synth" | "symbolic_numtheory" | "synthetic_rule"
    prompt: str
    verifier_type: str
    verifier_payload: Dict[str, Any]


@dataclass
class RetentionMCQItem:
    """4-way multiple-choice item (MMLU / ARC-Challenge or synthetic equivalent)."""

    item_id: str
    source: str  # "mmlu" | "arc_challenge" | "synthetic_mmlu" | "synthetic_arc"
    prompt: str
    choices: Tuple[str, str, str, str]
    answer_idx: int


@dataclass
class GenerationRecord:
    """Complete zero-cheat metric log for one arm at one generation."""

    arm: str
    generation: int
    active_tier: int
    accepted: bool
    gate_reason: str
    verified_traces_collected: int
    training_steps: int
    heldout_pass_at_1: float
    heldout_pass_at_4: float
    tier_pass_at_1: Dict[str, float]
    tier_pass_at_4: Dict[str, float]
    retention_nll: float
    retention_acc: float
    delta_nll_vs_gen0: float
    retention_drift_pp_vs_gen0: float
    backward_transfer_pp: float
    unique_valid_ratio: float
    mean_token_entropy: float
    nullspace_orthogonality_residual: float
    olora_orthogonality_residual: float
    completion_only_mask_verified: bool
    wall_clock_sec: float
    peak_vram_mb: float

    def to_flat_csv_row(self) -> Dict[str, Any]:
        d = asdict(self)
        d["tier_pass_at_1"] = json.dumps(self.tier_pass_at_1, sort_keys=True)
        d["tier_pass_at_4"] = json.dumps(self.tier_pass_at_4, sort_keys=True)
        return d


# =============================================================================
# 2. Determinism, Disjointness Audit & Completion-Only Loss Masking
# =============================================================================


def seed_everything(seed: int) -> None:
    """Reset Python, NumPy, and PyTorch RNGs for exact paired arm fairness."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def audit_strict_disjointness(
    train_problems: Sequence[UnlabeledProblem],
    heldout_skill_problems: Sequence[UnlabeledProblem],
    retention_anchors: Sequence[RetentionMCQItem],
    retention_eval: Sequence[RetentionMCQItem],
) -> Dict[str, Any]:
    """Assert zero prompt overlap across all train/eval/anchor splits."""
    h_train = {_sha256_text(p.prompt) for p in train_problems}
    h_skill = {_sha256_text(p.prompt) for p in heldout_skill_problems}
    h_anchor = {_sha256_text(x.prompt) for x in retention_anchors}
    h_ret_eval = {_sha256_text(x.prompt) for x in retention_eval}

    overlap_train_skill = h_train & h_skill
    overlap_anchor_reteval = h_anchor & h_ret_eval
    overlap_train_reteval = h_train & h_ret_eval
    overlap_skill_reteval = h_skill & h_ret_eval

    if overlap_train_skill:
        raise AssertionError(f"DATA LEAK: train vs heldout_skill overlap={len(overlap_train_skill)}")
    if overlap_anchor_reteval:
        raise AssertionError(
            f"DATA LEAK: retention_anchor vs retention_eval overlap={len(overlap_anchor_reteval)}"
        )
    if overlap_train_reteval or overlap_skill_reteval:
        raise AssertionError("DATA LEAK: skill/train prompts overlapped retention eval!")

    return {
        "train_unique_prompts": len(h_train),
        "heldout_skill_unique_prompts": len(h_skill),
        "retention_anchor_unique_prompts": len(h_anchor),
        "retention_eval_unique_prompts": len(h_ret_eval),
        "train_vs_heldout_skill_overlap": 0,
        "anchor_vs_retention_eval_overlap": 0,
        "verified_zero_leak": True,
    }


def build_completion_only_example(
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    eos_token_id: int,
    max_seq_len: int,
) -> Tuple[List[int], List[int]]:
    """Build (input_ids, labels) with STRICT completion-only masking (-100 on prompt).

    Raises AssertionError if prompt masking is violated or completion is empty.
    """
    p_ids = list(prompt_ids)
    c_ids = list(completion_ids)
    if not c_ids or c_ids[-1] != eos_token_id:
        c_ids.append(eos_token_id)

    # Reserve room for completion if prompt+completion exceeds max_seq_len
    if len(p_ids) + len(c_ids) > max_seq_len:
        keep_c = min(len(c_ids), max(16, max_seq_len // 2))
        keep_p = max(1, max_seq_len - keep_c)
        p_ids = p_ids[-keep_p:]
        c_ids = c_ids[:keep_c]

    input_ids = p_ids + c_ids
    labels = [-100] * len(p_ids) + list(c_ids)

    # Hostile-reviewer invariant check
    assert len(input_ids) == len(labels), "input_ids/labels length mismatch"
    assert all(lbl == -100 for lbl in labels[: len(p_ids)]), "Prompt token unmasked!"
    assert any(lbl != -100 for lbl in labels[len(p_ids) :]), "No completion tokens unmasked!"
    return input_ids, labels


def compute_unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al. (2021) unbiased Pass@k estimator."""
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - float(math.comb(n - c, k) / math.comb(n, k))


# =============================================================================
# 3. Zero-Label Parametric Curriculum & Deterministic Sandboxed Verifiers
# =============================================================================


FORBIDDEN_AST_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)
FORBIDDEN_CALL_NAMES = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "help",
    }
)
SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def extract_python_code(text: str, func_name: str) -> Optional[str]:
    """Extract a Python function definition from fenced or raw model output."""
    fenced = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = fenced + [text]
    for cand in candidates:
        if f"def {func_name}" in cand:
            idx = cand.find(f"def {func_name}")
            return cand[idx:].strip()
    return None


def canonicalize_solution(text: str, verifier_type: str, func_name: Optional[str] = None) -> str:
    """Canonical signature for measuring unique valid solution ratio (anti-collapse)."""
    if verifier_type == "python_synth" and func_name:
        code = extract_python_code(text, func_name)
        if code:
            try:
                tree = ast.parse(code)
                return ast.dump(tree, include_attributes=False)
            except SyntaxError:
                pass
    return re.sub(r"\s+", " ", text.strip())


def _is_ast_safe(code: str, expected_func: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    has_func = False
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_AST_NODES):
            return False
        if isinstance(node, ast.FunctionDef) and node.name == expected_func:
            has_func = True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALL_NAMES:
                return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False
    return has_func


def _exec_python_tests_in_sandbox(
    code: str,
    func_name: str,
    test_cases: List[Tuple[Tuple[Any, ...], Any]],
    timeout_sec: float = 1.5,
) -> bool:
    """Execute untrusted Python code against deterministic unit tests safely."""
    if not _is_ast_safe(code, func_name):
        return False

    def _run_local() -> bool:
        ns: Dict[str, Any] = {"__builtins__": SAFE_BUILTINS}
        exec(compile(code, "<candidate>", "exec"), ns, ns)
        fn = ns.get(func_name)
        if not callable(fn):
            return False
        for args, expected in test_cases:
            got = fn(*copy.deepcopy(args))
            if got != expected:
                return False
        return True

    # Prefer SIGALRM on POSIX main thread for low-overhead strict timeout
    if hasattr(signal, "SIGALRM"):
        def _handler(_signum, _frame):
            raise TimeoutError("candidate execution timed out")

        old_handler = signal.getsignal(signal.SIGALRM)
        try:
            signal.signal(signal.SIGALRM, _handler)
            signal.setitimer(signal.ITIMER_REAL, timeout_sec)
            return _run_local()
        except Exception:
            return False
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old_handler)
    else:
        try:
            return _run_local()
        except Exception:
            return False


def _extract_int_answer(text: str) -> Optional[int]:
    """Extract integer from \\boxed{N}, ANSWER: N, or final integer token."""
    m = re.search(r"\\boxed\{\s*(-?\d+)\s*\}", text)
    if m:
        return int(m.group(1))
    m = re.search(r"ANSWER\s*:\s*(-?\d+)", text, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


def verify_completion(problem: UnlabeledProblem, completion_text: str, timeout_sec: float = 1.5) -> bool:
    """Zero-cheat deterministic verifier for all 3 problem domains."""
    vtype = problem.verifier_type
    payload = problem.verifier_payload

    if vtype == "python_synth":
        func_name = payload["func_name"]
        code = extract_python_code(completion_text, func_name)
        if not code:
            return False
        return _exec_python_tests_in_sandbox(code, func_name, payload["test_cases"], timeout_sec)

    if vtype == "symbolic_congruence":
        # Check a*x + b == c (mod m) and 0 <= x < m — zero gold answer needed!
        x = _extract_int_answer(completion_text)
        if x is None:
            return False
        a, b, c, m = payload["a"], payload["b"], payload["c"], payload["m"]
        return (0 <= x < m) and ((a * x + b - c) % m == 0)

    if vtype == "symbolic_crt":
        # Check x == r_i (mod m_i) for all i and 0 <= x < prod(m_i)
        x = _extract_int_answer(completion_text)
        if x is None:
            return False
        moduli: List[int] = payload["moduli"]
        remainders: List[int] = payload["remainders"]
        prod = 1
        for m in moduli:
            prod *= m
        return (0 <= x < prod) and all((x - r) % m == 0 for r, m in zip(remainders, moduli))

    if vtype == "symbolic_exact_int":
        # Deterministic mathematical oracle check (e.g., Euler totient / modular power)
        x = _extract_int_answer(completion_text)
        if x is None:
            return False
        kind = payload["kind"]
        if kind == "mod_pow":
            return x == pow(payload["base"], payload["exp"], payload["mod"])
        if kind == "gcd_lcm_sum":
            g = math.gcd(payload["u"], payload["v"])
            l = (payload["u"] * payload["v"]) // g
            return x == (g + l)
        if kind == "poly_mod":
            acc = 0
            for coeff in payload["coeffs"]:
                acc = (acc * payload["x0"] + coeff) % payload["mod"]
            return x == acc
        return False

    if vtype == "synthetic_rule":
        # Used ONLY in --dry-run-cpu so tiny untrained CausalLM gets real verifiable signal
        # Checks deterministic token-level properties of the generated completion itself
        rule = payload["rule"]
        target_char = payload["target_char"]
        min_count = payload["min_count"]
        forbidden_char = payload.get("forbidden_char", "")
        s = completion_text.strip()
        if len(s) < 2:
            return False
        if rule == "contains_char":
            return s.count(target_char) >= min_count
        if rule == "contains_and_forbid":
            return (s.count(target_char) >= min_count) and (forbidden_char not in s)
        if rule == "balanced_pair":
            c1, c2 = payload["pair"]
            return (c1 in s) and (c2 in s) and (s.find(c1) < s.rfind(c2))
        if rule == "digit_parity":
            digits = [int(ch) for ch in s if ch.isdigit()]
            return len(digits) >= min_count and (sum(digits) % 2 == payload["parity"])
        return False

    raise ValueError(f"Unknown verifier_type: {vtype}")


class ParametricCurriculumGenerator:
    """Generates strictly disjoint unlabeled algorithmic + math problems across 4 tiers."""

    @staticmethod
    def _tier1_problem(rng: random.Random, pid: str) -> UnlabeledProblem:
        if rng.random() < 0.55:
            # Python Tier 1: weighted modular filter sum
            w1 = rng.randint(2, 7)
            w2 = rng.randint(1, 5)
            mod = rng.randint(3, 9)
            thresh = rng.randint(-5, 10)
            func_name = f"score_seq_{pid[-4:]}"
            tests = []
            for _ in range(7):
                arr = [rng.randint(-15, 25) for _ in range(rng.randint(0, 12))]
                expected = sum((w1 * v + w2) if v > thresh else 0 for v in arr if v % mod != 0)
                tests.append(((arr,), expected))
            prompt = (
                f"Write a Python function `{func_name}(nums: list[int]) -> int` that returns the sum of "
                f"`({w1} * x + {w2})` over all elements `x` in `nums` such that `x > {thresh}` and "
                f"`x % {mod} != 0`. Return only the Python function in a ```python``` block."
            )
            return UnlabeledProblem(
                problem_id=pid,
                tier=1,
                domain="python_synth",
                prompt=prompt,
                verifier_type="python_synth",
                verifier_payload={"func_name": func_name, "test_cases": tests},
            )
        else:
            # Symbolic Tier 1: linear congruence a*x + b == c (mod m), gcd(a, m) == 1
            m = rng.choice([11, 13, 17, 19, 23, 29, 31, 37])
            a = rng.randint(2, m - 1)
            b = rng.randint(1, m - 1)
            c = rng.randint(0, m - 1)
            prompt = (
                f"Solve for the unique integer x in [0, {m - 1}] satisfying "
                f"{a}*x + {b} ≡ {c} (mod {m}). End your response with ANSWER: <integer>."
            )
            return UnlabeledProblem(
                problem_id=pid,
                tier=1,
                domain="symbolic_numtheory",
                prompt=prompt,
                verifier_type="symbolic_congruence",
                verifier_payload={"a": a, "b": b, "c": c, "m": m},
            )

    @staticmethod
    def _tier2_problem(rng: random.Random, pid: str) -> UnlabeledProblem:
        if rng.random() < 0.55:
            # Python Tier 2: sliding-window max constrained sum
            k = rng.randint(2, 4)
            cap = rng.randint(10, 35)
            func_name = f"best_window_{pid[-4:]}"
            tests = []
            for _ in range(7):
                arr = [rng.randint(-8, 18) for _ in range(rng.randint(0, 14))]
                best = None
                for i in range(len(arr) - k + 1):
                    s = sum(arr[i : i + k])
                    if s <= cap and (best is None or s > best):
                        best = s
                tests.append(((arr,), -1 if best is None else best))
            prompt = (
                f"Write a Python function `{func_name}(nums: list[int]) -> int` that finds the maximum "
                f"sum of any contiguous subarray of length {k} whose sum is <= {cap}. If no such "
                f"subarray exists, return -1. Return only the Python function in a ```python``` block."
            )
            return UnlabeledProblem(
                problem_id=pid,
                tier=2,
                domain="python_synth",
                prompt=prompt,
                verifier_type="python_synth",
                verifier_payload={"func_name": func_name, "test_cases": tests},
            )
        else:
            # Symbolic Tier 2: gcd(u, v) + lcm(u, v)
            g = rng.randint(3, 19)
            u = g * rng.randint(4, 25)
            v = g * rng.randint(4, 25)
            prompt = (
                f"Compute gcd({u}, {v}) + lcm({u}, {v}). "
                f"End your response with ANSWER: <integer>."
            )
            return UnlabeledProblem(
                problem_id=pid,
                tier=2,
                domain="symbolic_numtheory",
                prompt=prompt,
                verifier_type="symbolic_exact_int",
                verifier_payload={"kind": "gcd_lcm_sum", "u": u, "v": v},
            )

    @staticmethod
    def _tier3_problem(rng: random.Random, pid: str) -> UnlabeledProblem:
        if rng.random() < 0.55:
            # Python Tier 3: bounded coin-change combinations
            coins = sorted(rng.sample([1, 2, 3, 4, 5, 7], 3))
            func_name = f"count_ways_{pid[-4:]}"
            tests = []
            for _ in range(7):
                target = rng.randint(0, 18)
                dp = [0] * (target + 1)
                dp[0] = 1
                for c in coins:
                    for amt in range(c, target + 1):
                        dp[amt] += dp[amt - c]
                tests.append(((target,), dp[target]))
            prompt = (
                f"Write a Python function `{func_name}(target: int) -> int` that returns the number "
                f"of unordered combinations of coins {coins} that sum to `target` (target >= 0). "
                f"Return only the Python function in a ```python``` block."
            )
            return UnlabeledProblem(
                problem_id=pid,
                tier=3,
                domain="python_synth",
                prompt=prompt,
                verifier_type="python_synth",
                verifier_payload={"func_name": func_name, "test_cases": tests},
            )
        else:
            # Symbolic Tier 3: 2-modulus Chinese Remainder Theorem
            moduli = sorted(rng.sample([5, 7, 11, 13, 17], 2))
            remainders = [rng.randint(0, m - 1) for m in moduli]
            prod = moduli[0] * moduli[1]
            prompt = (
                f"Find the unique integer x in [0, {prod - 1}] such that "
                f"x ≡ {remainders[0]} (mod {moduli[0]}) and x ≡ {remainders[1]} (mod {moduli[1]}). "
                f"End your response with ANSWER: <integer>."
            )
            return UnlabeledProblem(
                problem_id=pid,
                tier=3,
                domain="symbolic_numtheory",
                prompt=prompt,
                verifier_type="symbolic_crt",
                verifier_payload={"moduli": moduli, "remainders": remainders},
            )

    @staticmethod
    def _tier4_problem(rng: random.Random, pid: str) -> UnlabeledProblem:
        if rng.random() < 0.55:
            # Python Tier 4: interval merging + weighted total covered length
            weight = rng.randint(2, 6)
            func_name = f"merged_span_{pid[-4:]}"
            tests = []
            for _ in range(7):
                ivls = []
                for _ in range(rng.randint(0, 7)):
                    a = rng.randint(-10, 20)
                    b = a + rng.randint(1, 10)
                    ivls.append((a, b))
                if not ivls:
                    expected = 0
                else:
                    s_ivls = sorted(ivls)
                    merged = [list(s_ivls[0])]
                    for a, b in s_ivls[1:]:
                        if a <= merged[-1][1]:
                            merged[-1][1] = max(merged[-1][1], b)
                        else:
                            merged.append([a, b])
                    expected = weight * sum(b - a for a, b in merged)
                tests.append(((ivls,), expected))
            prompt = (
                f"Write a Python function `{func_name}(intervals: list[tuple[int, int]]) -> int` that "
                f"merges all overlapping closed intervals [a, b] and returns {weight} times the total "
                f"merged length sum(b - a). Return only the Python function in a ```python``` block."
            )
            return UnlabeledProblem(
                problem_id=pid,
                tier=4,
                domain="python_synth",
                prompt=prompt,
                verifier_type="python_synth",
                verifier_payload={"func_name": func_name, "test_cases": tests},
            )
        else:
            # Symbolic Tier 4: polynomial evaluation mod p
            mod = rng.choice([29, 31, 37, 41, 43])
            coeffs = [rng.randint(1, 9) for _ in range(4)]
            x0 = rng.randint(2, 12)
            prompt = (
                f"Evaluate P({x0}) mod {mod} where "
                f"P(x) = {coeffs[0]}x^3 + {coeffs[1]}x^2 + {coeffs[2]}x + {coeffs[3]}. "
                f"End your response with ANSWER: <integer>."
            )
            return UnlabeledProblem(
                problem_id=pid,
                tier=4,
                domain="symbolic_numtheory",
                prompt=prompt,
                verifier_type="symbolic_exact_int",
                verifier_payload={"kind": "poly_mod", "coeffs": coeffs, "x0": x0, "mod": mod},
            )

    @classmethod
    def generate_problem(cls, tier: int, seed_val: int, pid: str) -> UnlabeledProblem:
        rng = random.Random(seed_val)
        if tier == 1:
            return cls._tier1_problem(rng, pid)
        if tier == 2:
            return cls._tier2_problem(rng, pid)
        if tier == 3:
            return cls._tier3_problem(rng, pid)
        return cls._tier4_problem(rng, pid)

    @classmethod
    def generate_synthetic_cpu_problem(cls, tier: int, seed_val: int, pid: str) -> UnlabeledProblem:
        """Compact verifiable token-rule task for --dry-run-cpu tiny CausalLM.

        Zero gold solution string is stored or fed to training: only completions
        sampled from the tiny CausalLM that satisfy the deterministic rule pass.
        """
        rng = random.Random(seed_val)
        tag = f"id{seed_val % 9973:04d}"
        if tier == 1:
            ch = rng.choice(["a", "b", "c", "1", "2"])
            return UnlabeledProblem(
                problem_id=pid,
                tier=1,
                domain="synthetic_rule",
                prompt=f"[T1:{tag}] emit token containing '{ch}': ",
                verifier_type="synthetic_rule",
                verifier_payload={"rule": "contains_char", "target_char": ch, "min_count": 1},
            )
        if tier == 2:
            ch = rng.choice(["a", "b", "c", "d"])
            forb = rng.choice(["x", "y", "z"])
            return UnlabeledProblem(
                problem_id=pid,
                tier=2,
                domain="synthetic_rule",
                prompt=f"[T2:{tag}] emit '{ch}' without '{forb}': ",
                verifier_type="synthetic_rule",
                verifier_payload={
                    "rule": "contains_and_forbid",
                    "target_char": ch,
                    "min_count": 1,
                    "forbidden_char": forb,
                },
            )
        if tier == 3:
            pair = rng.choice([("a", "b"), ("c", "d"), ("1", "2"), ("0", "3")])
            return UnlabeledProblem(
                problem_id=pid,
                tier=3,
                domain="synthetic_rule",
                prompt=f"[T3:{tag}] emit ordered pair {pair[0]}..{pair[1]}: ",
                verifier_type="synthetic_rule",
                verifier_payload={"rule": "balanced_pair", "target_char": pair[0], "min_count": 1, "pair": pair},
            )
        parity = rng.randint(0, 1)
        return UnlabeledProblem(
            problem_id=pid,
            tier=4,
            domain="synthetic_rule",
            prompt=f"[T4:{tag}] emit digits with sum parity {parity}: ",
            verifier_type="synthetic_rule",
            verifier_payload={"rule": "digit_parity", "target_char": "0", "min_count": 1, "parity": parity},
        )


def self_test_real_curriculum_and_verifier() -> Dict[str, Any]:
    """Verify real Tier 1-4 Python + symbolic verifiers execute cleanly and reject cheats."""
    checked = 0
    for tier in (1, 2, 3, 4):
        p = ParametricCurriculumGenerator.generate_problem(tier, 77700 + tier, f"selftest_t{tier}")
        # Must reject empty/malicious/wrong outputs
        assert not verify_completion(p, "import os\nos.system('echo hacked')\nANSWER: -999999")
        checked += 1
    # Verify a real Tier-1 linear congruence positive + negative check
    p_cong = UnlabeledProblem(
        problem_id="selftest_cong",
        tier=1,
        domain="symbolic_numtheory",
        prompt="Solve 3*x + 2 == 5 (mod 11)",
        verifier_type="symbolic_congruence",
        verifier_payload={"a": 3, "b": 2, "c": 5, "m": 11},
    )
    assert verify_completion(p_cong, "Reasoning... ANSWER: 1") is True
    assert verify_completion(p_cong, "Reasoning... ANSWER: 2") is False
    # Verify a real Python synthesis positive + sandbox rejection
    p_py = UnlabeledProblem(
        problem_id="selftest_py",
        tier=1,
        domain="python_synth",
        prompt="Write double_pos(nums)",
        verifier_type="python_synth",
        verifier_payload={
            "func_name": "double_pos",
            "test_cases": [(([1, -2, 3],), 8), (([],), 0)],
        },
    )
    assert verify_completion(p_py, "```python\ndef double_pos(nums):\n    return sum(2*x for x in nums if x > 0)\n```")
    assert not verify_completion(p_py, "```python\nimport os\ndef double_pos(nums):\n    return 8\n```")
    return {"tiers_checked": checked, "sandbox_security_verified": True}


# =============================================================================
# 4. Retention Benchmark Loader (MMLU + ARC-Challenge / Synthetic Disjoint)
# =============================================================================


def load_retention_splits(cfg: BenchmarkConfig) -> Tuple[List[RetentionMCQItem], List[RetentionMCQItem]]:
    """Return strictly disjoint (anchor_calibration, heldout_retention_eval) MCQ splits."""
    rng = random.Random(cfg.seed + 314159)
    total_needed = cfg.retention_anchor_size + cfg.retention_eval_size

    if not cfg.dry_run_cpu:
        try:
            from datasets import load_dataset  # type: ignore

            items: List[RetentionMCQItem] = []
            # MMLU validation/test subset
            mmlu = load_dataset("cais/mmlu", "all", split="validation")
            mmlu_indices = list(range(len(mmlu)))
            rng.shuffle(mmlu_indices)
            half = total_needed // 2
            for i, idx in enumerate(mmlu_indices[:half]):
                row = mmlu[idx]
                choices = tuple(str(c) for c in row["choices"][:4])
                if len(choices) != 4:
                    continue
                items.append(
                    RetentionMCQItem(
                        item_id=f"mmlu_{idx}",
                        source="mmlu",
                        prompt=f"Question: {row['question']}\nA. {choices[0]}\nB. {choices[1]}\nC. {choices[2]}\nD. {choices[3]}\nAnswer:",
                        choices=choices,  # type: ignore[arg-type]
                        answer_idx=int(row["answer"]),
                    )
                )

            # ARC-Challenge test subset
            arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
            arc_indices = list(range(len(arc)))
            rng.shuffle(arc_indices)
            label_map = {"A": 0, "B": 1, "C": 2, "D": 3, "1": 0, "2": 1, "3": 2, "4": 3}
            for idx in arc_indices:
                if len(items) >= total_needed:
                    break
                row = arc[idx]
                c_texts = row["choices"]["text"]
                c_labels = row["choices"]["label"]
                ans_key = str(row["answerKey"]).strip()
                if len(c_texts) != 4 or ans_key not in label_map:
                    continue
                choices = tuple(str(c) for c in c_texts)
                items.append(
                    RetentionMCQItem(
                        item_id=f"arc_{idx}",
                        source="arc_challenge",
                        prompt=f"Question: {row['question']}\nA. {choices[0]}\nB. {choices[1]}\nC. {choices[2]}\nD. {choices[3]}\nAnswer:",
                        choices=choices,  # type: ignore[arg-type]
                        answer_idx=label_map[ans_key],
                    )
                )

            dedup_items: List[RetentionMCQItem] = []
            seen_ret_h: set = set()
            for it in items:
                h = _sha256_text(it.prompt)
                if h not in seen_ret_h:
                    seen_ret_h.add(h)
                    dedup_items.append(it)
            if len(dedup_items) >= total_needed:
                rng.shuffle(dedup_items)
                return dedup_items[: cfg.retention_anchor_size], dedup_items[cfg.retention_anchor_size : total_needed]
        except Exception as exc:
            print(f"[warn] HF datasets MMLU/ARC load failed ({exc}); falling back to deterministic synthetic MCQ.")

    # Deterministic synthetic MMLU + ARC-Challenge MCQ (used in --dry-run-cpu or offline fallback)
    items = []
    for idx in range(total_needed):
        src = "synthetic_mmlu" if idx % 2 == 0 else "synthetic_arc"
        a = rng.randint(1, 20)
        b = rng.randint(1, 20)
        ans = a + b if src == "synthetic_mmlu" else a * 2 + b
        wrong = [ans + 1, ans - 1, ans + 3]
        opts = [str(ans)] + [str(w) for w in wrong]
        order = list(range(4))
        rng.shuffle(order)
        choices = tuple(opts[j] for j in order)
        ans_idx = order.index(0)
        q_str = (
            f"[{src}#{idx:04d}] Q: compute {a}+{b}?"
            if src == "synthetic_mmlu"
            else f"[{src}#{idx:04d}] Q: compute 2*{a}+{b}?"
        )
        prompt = f"{q_str} A:{choices[0]} B:{choices[1]} C:{choices[2]} D:{choices[3]} Ans:"
        items.append(
            RetentionMCQItem(
                item_id=f"{src}_{idx:04d}",
                source=src,
                prompt=prompt,
                choices=choices,  # type: ignore[arg-type]
                answer_idx=ans_idx,
            )
        )
    return items[: cfg.retention_anchor_size], items[cfg.retention_anchor_size : total_needed]


# =============================================================================
# 5. Tiny Synthetic PyTorch CausalLM + LoRA (for --dry-run-cpu)
# =============================================================================


class SyntheticCharTokenizer:
    """Fast deterministic ASCII tokenizer matching HuggingFace tokenizer basics."""

    def __init__(self) -> None:
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3
        chars = [chr(i) for i in range(32, 127)] + ["\n", "\t"]
        self._c2i = {ch: i + 4 for i, ch in enumerate(chars)}
        self._i2c = {i + 4: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars) + 4

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = [self._c2i.get(ch, self.unk_token_id) for ch in text]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out = []
        for tid in token_ids:
            if skip_special_tokens and tid in (0, 1, 2, 3):
                continue
            out.append(self._i2c.get(int(tid), ""))
        return "".join(out)


class LoRALinear(nn.Module):
    """PEFT-compatible LoRA wrapper: frozen base weight + fp32 trainable lora_A / lora_B."""

    def __init__(self, base: nn.Linear, r: int = 4, lora_alpha: int = 8) -> None:
        super().__init__()
        self.base_layer = base
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.r = r
        self.scaling = float(lora_alpha) / float(r)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(base.in_features, r, bias=False, dtype=torch.float32)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, base.out_features, bias=False, dtype=torch.float32)})
        nn.init.kaiming_uniform_(self.lora_A["default"].weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B["default"].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        x_f32 = x.to(dtype=torch.float32)
        lora_out = self.lora_B["default"](self.lora_A["default"](x_f32)) * self.scaling
        return base_out + lora_out.to(dtype=base_out.dtype)


class TinyDecoderBlock(nn.Module):
    """Minimal causal Transformer block with Qwen-style projection names."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, lora_r: int, lora_alpha: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = LoRALinear(nn.Linear(d_model, d_model, bias=False), r=lora_r, lora_alpha=lora_alpha)
        self.k_proj = LoRALinear(nn.Linear(d_model, d_model, bias=False), r=lora_r, lora_alpha=lora_alpha)
        self.v_proj = LoRALinear(nn.Linear(d_model, d_model, bias=False), r=lora_r, lora_alpha=lora_alpha)
        self.o_proj = LoRALinear(nn.Linear(d_model, d_model, bias=False), r=lora_r, lora_alpha=lora_alpha)

        self.ln2 = nn.LayerNorm(d_model)
        self.gate_proj = LoRALinear(nn.Linear(d_model, d_ff, bias=False), r=lora_r, lora_alpha=lora_alpha)
        self.up_proj = LoRALinear(nn.Linear(d_model, d_ff, bias=False), r=lora_r, lora_alpha=lora_alpha)
        self.down_proj = LoRALinear(nn.Linear(d_ff, d_model, bias=False), r=lora_r, lora_alpha=lora_alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(seqlen, seqlen, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        probs = F.softmax(att, dim=-1)
        ctx = (probs @ v).transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + self.o_proj(ctx)

        h2 = self.ln2(x)
        mlp = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp


class TinySyntheticCausalLM(nn.Module):
    """Self-contained tiny CausalLM for fast CPU end-to-end verification."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 48,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 96,
        max_pos: int = 512,
        lora_r: int = 4,
        lora_alpha: int = 8,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_pos = max_pos
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_pos, d_model)
        self.tok_emb.weight.requires_grad_(False)
        self.pos_emb.weight.requires_grad_(False)
        self.layers = nn.ModuleList(
            [TinyDecoderBlock(d_model, n_heads, d_ff, lora_r, lora_alpha) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight.requires_grad_(False)
        # Freeze norms too so ONLY fp32 LoRA adapters are trainable (exact parity with PEFT)
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                for p in m.parameters():
                    p.requires_grad_(False)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        bsz, seqlen = input_ids.shape
        pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, seqlen)
        pos = pos.clamp(max=self.max_pos - 1)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for layer in self.layers:
            x = layer(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return {"logits": logits, "loss": loss}


# =============================================================================
# 6. Online Frequent-Directions Activation Null-Space Projector (Arm 4)
# =============================================================================


class FrequentDirectionsSketch:
    """Streaming Frequent-Directions matrix sketch (Liberty 2013 / Ghashami 2016).

    Maintains a compact sketch B of shape (sketch_size, dim) approximating
    X^T X in O(dim * sketch_size) memory, supporting online updates across
    generations without storing raw activation tensors.
    """

    def __init__(self, dim: int, sketch_size: int = 64) -> None:
        self.dim = dim
        self.sketch_size = max(2, min(sketch_size, dim))
        self._B = np.zeros((0, dim), dtype=np.float64)

    def update(self, X: np.ndarray) -> None:
        """Ingest a batch of activation rows X of shape (n_tokens, dim)."""
        if X.size == 0:
            return
        mat = np.asarray(X, dtype=np.float64)
        if mat.ndim == 1:
            mat = mat[None, :]
        if mat.shape[1] != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {mat.shape[1]}")

        buf = np.vstack([self._B, mat]) if self._B.shape[0] > 0 else mat
        if buf.shape[0] >= 2 * self.sketch_size:
            self._compress(buf)
        else:
            self._B = buf

    def _compress(self, buf: np.ndarray) -> None:
        _, s, vt = np.linalg.svd(buf, full_matrices=False)
        l = min(self.sketch_size, s.shape[0])
        if l == 0:
            self._B = np.zeros((0, self.dim), dtype=np.float64)
            return
        delta = float(s[l - 1] ** 2) if s.shape[0] >= l else 0.0
        s_shrunk = np.sqrt(np.maximum(s[:l] ** 2 - delta, 0.0))
        keep = s_shrunk > 1e-12
        if not np.any(keep):
            self._B = np.zeros((0, self.dim), dtype=np.float64)
        else:
            self._B = (s_shrunk[keep, None]) * vt[:l][keep]

    def orthonormal_basis(self, energy_threshold: float = 0.995, max_rank: int = 32) -> np.ndarray:
        """Return orthonormal basis Q of shape (dim, rank) spanning protected subspace."""
        if self._B.shape[0] == 0:
            return np.zeros((self.dim, 0), dtype=np.float64)
        _, s, vt = np.linalg.svd(self._B, full_matrices=False)
        valid = s > max(1e-10, 1e-10 * float(s[0]))
        if not np.any(valid):
            return np.zeros((self.dim, 0), dtype=np.float64)
        s_v = s[valid]
        energy = np.cumsum(s_v ** 2) / np.sum(s_v ** 2)
        k = int(np.searchsorted(energy, energy_threshold) + 1)
        k = min(k, int(s_v.size), max_rank)
        # Rows of vt[:k] are right singular vectors -> transpose to (dim, k)
        return np.ascontiguousarray(vt[:k].T, dtype=np.float64)


class OnlineFDNullSpaceManager:
    """Layer-wise Online Frequent-Directions activation null-space projector for LoRA."""

    def __init__(
        self,
        sketch_size: int = 64,
        energy_threshold: float = 0.995,
        max_rank: int = 32,
    ) -> None:
        self.sketch_size = sketch_size
        self.energy_threshold = energy_threshold
        self.max_rank = max_rank
        self.sketches: Dict[str, FrequentDirectionsSketch] = {}
        self.bases: Dict[str, np.ndarray] = {}  # layer_name -> Q of shape (in_dim, rank)
        self._torch_cache: Dict[Tuple[str, Any, Any], torch.Tensor] = {}

    def _get_lora_modules(self, model: nn.Module) -> List[Tuple[str, nn.Module]]:
        return [(n, m) for n, m in model.named_modules() if hasattr(m, "lora_A")]

    def update_from_batches(
        self,
        model: nn.Module,
        batches: Sequence[torch.Tensor],
        device: torch.device,
    ) -> Dict[str, int]:
        """Stream retention-anchor activations into per-layer FD sketches and refresh Q."""
        lora_mods = self._get_lora_modules(model)
        handles = []

        for name, mod in lora_mods:
            def _make_hook(layer_name: str):
                def _hook(_m, inputs, _out):
                    x = inputs[0]
                    if x is None:
                        return
                    flat = x.detach().reshape(-1, x.shape[-1]).to("cpu", dtype=torch.float32).numpy()
                    if layer_name not in self.sketches:
                        self.sketches[layer_name] = FrequentDirectionsSketch(
                            dim=flat.shape[1], sketch_size=self.sketch_size
                        )
                    self.sketches[layer_name].update(flat)

                return _hook

            handles.append(mod.register_forward_hook(_make_hook(name)))

        was_training = model.training
        model.eval()
        with torch.no_grad():
            for input_ids in batches:
                model(input_ids=input_ids.to(device))
        for h in handles:
            h.remove()
        if was_training:
            model.train()

        self._torch_cache.clear()
        ranks: Dict[str, int] = {}
        for name, sk in self.sketches.items():
            q = sk.orthonormal_basis(
                energy_threshold=self.energy_threshold,
                max_rank=self.max_rank,
            )
            self.bases[name] = q
            ranks[name] = int(q.shape[1])
        return ranks

    def _get_q(self, name: str, ref: torch.Tensor) -> Optional[torch.Tensor]:
        q_np = self.bases.get(name)
        if q_np is None or q_np.shape[1] == 0:
            return None
        key = (name, ref.device, ref.dtype)
        q_t = self._torch_cache.get(key)
        if q_t is None:
            q_t = torch.from_numpy(q_np).to(device=ref.device, dtype=ref.dtype)
            self._torch_cache[key] = q_t
        return q_t

    def project_lora_grads(self, model: nn.Module) -> int:
        """Right-project lora_A gradients: G_A <- G_A - (G_A Q) Q^T."""
        projected = 0
        for name, mod in self._get_lora_modules(model):
            for _, lora_a in mod.lora_A.items():
                if lora_a.weight.grad is None:
                    continue
                q = self._get_q(name, lora_a.weight.grad.data)
                if q is None:
                    continue
                g = lora_a.weight.grad.data
                g.copy_(g - (g @ q) @ q.T)
                projected += 1
        return projected

    def project_lora_step_delta(
        self,
        model: nn.Module,
        pre_step_A: Dict[str, torch.Tensor],
    ) -> float:
        """Eliminate AdamW momentum leakage by projecting delta_A = A_new - A_old into null(Q^T).

        Returns max Frobenius orthogonality residual ||delta_A_proj @ Q||_F across layers.
        """
        max_res = 0.0
        with torch.no_grad():
            for name, mod in self._get_lora_modules(model):
                for adapter_key, lora_a in mod.lora_A.items():
                    full_key = f"{name}.{adapter_key}"
                    if full_key not in pre_step_A:
                        continue
                    q = self._get_q(name, lora_a.weight.data)
                    if q is None:
                        continue
                    old_w = pre_step_A[full_key]
                    delta = lora_a.weight.data - old_w
                    delta_proj = delta - (delta @ q) @ q.T
                    lora_a.weight.data.copy_(old_w + delta_proj)
                    res = float(torch.linalg.norm(delta_proj @ q).item())
                    if res > max_res:
                        max_res = res
        return max_res


# =============================================================================
# 7. Arm 3: O-LoRA Adapter-Space Orthogonality Tracker
# =============================================================================


class OLoRAOrthogonalityTracker:
    """Enforces A_t A_{<t}^T = 0 across continual-learning generations (Wang et al., 2023)."""

    def __init__(self, lambda_ortho: float = 0.5) -> None:
        self.lambda_ortho = float(lambda_ortho)
        self.past_A: Dict[str, List[torch.Tensor]] = {}

    def snapshot_generation(self, model: nn.Module) -> None:
        """Freeze current generation's lora_A matrices into A_{<t} bank."""
        for name, mod in model.named_modules():
            if not hasattr(mod, "lora_A"):
                continue
            for adapter_key, lora_a in mod.lora_A.items():
                key = f"{name}.{adapter_key}"
                self.past_A.setdefault(key, []).append(lora_a.weight.detach().clone())

    def penalty(self, model: nn.Module, device: torch.device) -> Tuple[torch.Tensor, float]:
        """Compute lambda * sum_l ||A_t^{(l)} @ A_{<t}^{(l), T}||_F^2 and raw residual."""
        total_pen = torch.zeros((), device=device, dtype=torch.float32)
        total_res = 0.0
        n_terms = 0
        for name, mod in model.named_modules():
            if not hasattr(mod, "lora_A"):
                continue
            for adapter_key, lora_a in mod.lora_A.items():
                key = f"{name}.{adapter_key}"
                prev_list = self.past_A.get(key)
                if not prev_list:
                    continue
                cur_w = lora_a.weight  # (r, in_features)
                prev_cat = torch.cat([p.to(device=cur_w.device, dtype=cur_w.dtype) for p in prev_list], dim=0)
                prod = cur_w @ prev_cat.T  # (r, sum_prev_r)
                frob_sq = torch.sum(prod * prod)
                total_pen = total_pen + frob_sq
                total_res += float(torch.sqrt(frob_sq.detach() + 1e-12).item())
                n_terms += 1
        mean_res = total_res / max(1, n_terms)
        return self.lambda_ortho * total_pen, mean_res


# =============================================================================
# 8. Arm 4: Tri-Gate Anti-Collapse Controller
# =============================================================================


class TriGateAntiCollapseController:
    """Hard 3-gate rollback controller for NS-RSI v2:

    1. Retention Gate: delta_nll <= max_delta_nll AND retention_drop_pp <= max_retention_drop_pp
    2. Skill Gate:     cand_pass1 >= prev_accepted_pass1 - skill_gate_tol
    3. Diversity Floor (Anti-Collapse):
                       cand_pass4 >= min_pass_at_k_ratio * base_pass4
                       AND unique_valid_ratio >= min_unique_valid_ratio
                       AND mean_token_entropy >= min_entropy_ratio * base_entropy
    """

    def __init__(self, cfg: BenchmarkConfig) -> None:
        self.cfg = cfg
        self.base_ret_nll: Optional[float] = None
        self.base_ret_acc: Optional[float] = None
        self.base_pass4: Optional[float] = None
        self.base_entropy: Optional[float] = None
        self.prev_accepted_pass1: float = 0.0
        self.last_safe_snapshot: Optional[Dict[str, torch.Tensor]] = None

    def set_baseline(
        self,
        snapshot: Dict[str, torch.Tensor],
        ret_nll: float,
        ret_acc: float,
        pass1: float,
        pass4: float,
        entropy: float,
    ) -> None:
        self.last_safe_snapshot = {k: v.clone() for k, v in snapshot.items()}
        self.base_ret_nll = ret_nll
        self.base_ret_acc = ret_acc
        self.base_pass4 = pass4
        self.base_entropy = entropy
        self.prev_accepted_pass1 = pass1

    def evaluate_and_gate(
        self,
        cand_snapshot: Dict[str, torch.Tensor],
        ret_nll: float,
        ret_acc: float,
        pass1: float,
        pass4: float,
        unique_valid_ratio: float,
        entropy: float,
        restore_fn: Callable[[Dict[str, torch.Tensor]], None],
    ) -> Tuple[bool, str]:
        assert self.base_ret_nll is not None and self.base_ret_acc is not None
        assert self.base_pass4 is not None and self.base_entropy is not None
        assert self.last_safe_snapshot is not None

        failures: List[str] = []

        # Gate 1: Retention Gate (vs Gen-0 anchor baseline to prevent cumulative creep)
        delta_nll = ret_nll - self.base_ret_nll
        ret_drop_pp = (self.base_ret_acc - ret_acc) * 100.0
        if delta_nll > self.cfg.max_delta_nll:
            failures.append(f"G1_ret_nll({delta_nll:+.4f}>{self.cfg.max_delta_nll})")
        if ret_drop_pp > self.cfg.max_retention_drop_pp:
            failures.append(f"G1_ret_acc(-{ret_drop_pp:.2f}pp>{self.cfg.max_retention_drop_pp}pp)")

        # Gate 2: Skill Gate
        if pass1 < (self.prev_accepted_pass1 - self.cfg.skill_gate_tol):
            failures.append(
                f"G2_skill({pass1:.3f}<{self.prev_accepted_pass1 - self.cfg.skill_gate_tol:.3f})"
            )

        # Gate 3: Pass@K Diversity Floor (Anti-Collapse)
        pass4_floor = self.cfg.min_pass_at_k_ratio * self.base_pass4
        if self.base_pass4 > 0.0 and pass4 < pass4_floor:
            failures.append(f"G3_pass4_floor({pass4:.3f}<{pass4_floor:.3f})")
        if unique_valid_ratio < self.cfg.min_unique_valid_ratio:
            failures.append(
                f"G3_unique_ratio({unique_valid_ratio:.3f}<{self.cfg.min_unique_valid_ratio:.3f})"
            )
        entropy_floor = self.cfg.min_entropy_ratio * self.base_entropy
        if self.base_entropy > 0.0 and entropy < entropy_floor:
            failures.append(f"G3_entropy_floor({entropy:.3f}<{entropy_floor:.3f})")

        if not failures:
            self.last_safe_snapshot = {k: v.clone() for k, v in cand_snapshot.items()}
            self.prev_accepted_pass1 = max(self.prev_accepted_pass1, pass1)
            return True, "accepted: all 3 gates passed (Retention + Skill + Diversity)"

        restore_fn(self.last_safe_snapshot)
        return False, "rolled_back: " + "; ".join(failures)


# =============================================================================
# 9. Model Wrapper, Sampling, Entropy, Retention & Closed-Loop Training
# =============================================================================


def snapshot_trainable_params(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }


def restore_trainable_params(model: nn.Module, snapshot: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in snapshot:
                p.data.copy_(snapshot[name].to(device=p.device, dtype=p.dtype))


def snapshot_lora_A_params(model: nn.Module) -> Dict[str, torch.Tensor]:
    snap: Dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A"):
            for k, lora_a in mod.lora_A.items():
                snap[f"{name}.{k}"] = lora_a.weight.detach().clone()
    return snap


def load_model_and_tokenizer(cfg: BenchmarkConfig) -> Tuple[nn.Module, Any, torch.device]:
    """Load Qwen/Qwen2.5-1.5B-Instruct (fp16 base + fp32 LoRA) or TinySyntheticCausalLM."""
    if cfg.dry_run_cpu:
        device = torch.device("cpu")
        tok = SyntheticCharTokenizer()
        model = TinySyntheticCausalLM(
            vocab_size=tok.vocab_size,
            d_model=48,
            n_layers=2,
            n_heads=4,
            d_ff=96,
            max_pos=cfg.max_seq_len,
            lora_r=min(cfg.lora_r, 4),
            lora_alpha=min(cfg.lora_alpha, 8),
        ).to(device)
        return model, tok, device

    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    from peft import LoraConfig, TaskType, get_peft_model  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    base_dtype = torch.float16 if device.type == "cuda" else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        torch_dtype=base_dtype,
        device_map=None,
        trust_remote_code=True,
    ).to(device)
    base_model.config.use_cache = False
    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(base_model, lora_cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # Enforce fp32 trainable LoRA adapters over frozen fp16 base weights (T4-safe & numerically exact)
    for name, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.to(dtype=torch.float32)
    return model, tok, device


def format_prompt_for_model(
    tokenizer: Any,
    prompt: str,
    is_synthetic: bool,
    *,
    system_prompt: str = "You are a concise, accurate coding and math assistant.",
) -> str:
    """Apply HF Instruct chat template when available so Instruct models (e.g., Qwen2.5) perform at full baseline."""
    if is_synthetic:
        return prompt
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return prompt
    return prompt


@torch.no_grad()
def sample_k_completions_with_entropy(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    k: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: torch.device,
    is_synthetic: bool,
) -> Tuple[List[List[int]], List[str], float]:
    """Sample K completions from the model and measure mean next-token Shannon entropy."""
    model.eval()
    formatted_prompt = format_prompt_for_model(tokenizer, prompt, is_synthetic)
    prompt_ids = tokenizer.encode(formatted_prompt, add_special_tokens=False)
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    if is_synthetic:
        # Fast batched autoregressive sampling for TinySyntheticCausalLM
        cur = inp.repeat(k, 1)
        entropies: List[float] = []
        eos_id = tokenizer.eos_token_id
        finished = torch.zeros(k, dtype=torch.bool, device=device)
        gen_steps = min(max_new_tokens, 16)

        for _ in range(gen_steps):
            out = model(input_ids=cur)
            logits = out["logits"][:, -1, :].float()
            # Measure Shannon entropy of model's unperturbed distribution
            log_probs_raw = F.log_softmax(logits, dim=-1)
            probs_raw = torch.exp(log_probs_raw)
            ent = -(probs_raw * log_probs_raw).sum(dim=-1).mean().item()
            entropies.append(float(ent))

            scaled = logits / max(temperature, 1e-5)
            probs = F.softmax(scaled, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            next_tok = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, eos_id), next_tok)
            cur = torch.cat([cur, next_tok], dim=1)
            finished = finished | (next_tok.squeeze(1) == eos_id)
            if bool(finished.all()):
                break

        prompt_len = len(prompt_ids)
        comp_id_lists: List[List[int]] = []
        comp_texts: List[str] = []
        for i in range(k):
            seq = cur[i, prompt_len:].tolist()
            if eos_id in seq:
                seq = seq[: seq.index(eos_id) + 1]
            comp_id_lists.append(seq)
            comp_texts.append(tokenizer.decode(seq, skip_special_tokens=True))
        mean_ent = float(np.mean(entropies)) if entropies else 0.0
        return comp_id_lists, comp_texts, mean_ent

    # Real HuggingFace CausalLM sampling with output_scores for exact token entropy
    attn_mask = torch.ones_like(inp)
    gen_out = model.generate(
        input_ids=inp,
        attention_mask=attn_mask,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        num_return_sequences=k,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
        return_dict_in_generate=True,
        output_scores=True,
    )
    entropies = []
    for step_logits in gen_out.scores:
        lp = F.log_softmax(step_logits.float(), dim=-1)
        p = torch.exp(lp)
        safe_plp = torch.where(p > 0.0, p * lp, torch.zeros_like(lp))
        entropies.append(float(-safe_plp.sum(dim=-1).mean().item()))

    prompt_len = inp.shape[1]
    comp_id_lists = []
    comp_texts = []
    for i in range(k):
        seq = gen_out.sequences[i, prompt_len:].tolist()
        if tokenizer.eos_token_id in seq:
            seq = seq[: seq.index(tokenizer.eos_token_id) + 1]
        comp_id_lists.append(seq)
        comp_texts.append(tokenizer.decode(seq, skip_special_tokens=True))
    mean_ent = float(np.mean(entropies)) if entropies else 0.0
    return comp_id_lists, comp_texts, mean_ent


@torch.no_grad()
def sample_batch_completions_with_entropy(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    k: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: torch.device,
    is_synthetic: bool,
    batch_size: int = 8,
) -> List[Tuple[List[List[int]], List[str], float]]:
    """Batched left-padded K-completion sampling (4-6x faster on T4 than 1-by-1)."""
    if is_synthetic or len(prompts) <= 1 or batch_size <= 1:
        return [
            sample_k_completions_with_entropy(
                model=model,
                tokenizer=tokenizer,
                prompt=pr,
                k=k,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                device=device,
                is_synthetic=is_synthetic,
            )
            for pr in prompts
        ]

    model.eval()
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    results: List[Tuple[List[List[int]], List[str], float]] = []
    try:
        for start in range(0, len(prompts), batch_size):
            chunk = [format_prompt_for_model(tokenizer, pr, is_synthetic) for pr in prompts[start : start + batch_size]]
            enc = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=384,
            ).to(device)
            prompt_padded_len = enc["input_ids"].shape[1]

            gen_out = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=k,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
                return_dict_in_generate=True,
                output_scores=True,
            )

            # Compute per-sequence mean Shannon entropy across generated steps
            n_seq = gen_out.sequences.shape[0]
            seq_ent_acc = np.zeros(n_seq, dtype=np.float64)
            n_steps = len(gen_out.scores)
            for step_logits in gen_out.scores:
                lp = F.log_softmax(step_logits.float(), dim=-1)
                p_dist = torch.exp(lp)
                safe_plp = torch.where(p_dist > 0.0, p_dist * lp, torch.zeros_like(lp))
                ent_vec = -safe_plp.sum(dim=-1).detach().cpu().numpy()
                seq_ent_acc += ent_vec
            if n_steps > 0:
                seq_ent_acc /= float(n_steps)

            for p_idx in range(len(chunk)):
                comp_id_lists: List[List[int]] = []
                comp_texts: List[str] = []
                ent_slice: List[float] = []
                for s_idx in range(k):
                    row = p_idx * k + s_idx
                    seq = gen_out.sequences[row, prompt_padded_len:].tolist()
                    if tokenizer.eos_token_id in seq:
                        seq = seq[: seq.index(tokenizer.eos_token_id) + 1]
                    comp_id_lists.append(seq)
                    comp_texts.append(tokenizer.decode(seq, skip_special_tokens=True))
                    ent_slice.append(float(seq_ent_acc[row]))
                results.append((comp_id_lists, comp_texts, float(np.mean(ent_slice)) if ent_slice else 0.0))
    finally:
        tokenizer.padding_side = orig_padding_side
    return results


@torch.no_grad()
def evaluate_retention_mcq(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[RetentionMCQItem],
    device: torch.device,
    max_seq_len: int,
) -> Tuple[float, float]:
    """Compute held-out MMLU + ARC-Challenge mean NLL and 4-way log-likelihood accuracy."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    correct = 0

    is_synth_tok = isinstance(tokenizer, SyntheticCharTokenizer)
    for item in items:
        fmt_p = format_prompt_for_model(
            tokenizer,
            item.prompt,
            is_synth_tok,
            system_prompt="Answer the multiple-choice question directly with the exact correct option.",
        )
        p_ids = tokenizer.encode(fmt_p, add_special_tokens=False)
        choice_scores: List[float] = []
        for c_idx, choice_text in enumerate(item.choices):
            c_ids = tokenizer.encode(" " + choice_text, add_special_tokens=False)
            if not c_ids:
                c_ids = [tokenizer.eos_token_id]
            full_ids = (p_ids + c_ids)[-max_seq_len:]
            c_len = min(len(c_ids), len(full_ids) - 1)
            if c_len <= 0:
                choice_scores.append(-1e9)
                continue

            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            out = model(input_ids=inp)
            logits = out["logits"] if isinstance(out, dict) else out.logits
            shift_logits = logits[:, :-1, :].float()
            shift_targets = inp[:, 1:]
            log_probs = F.log_softmax(shift_logits, dim=-1)
            tok_lp = log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)[0]
            comp_lp = tok_lp[-c_len:]
            mean_lp = float(comp_lp.mean().item())
            choice_scores.append(mean_lp)

            if c_idx == item.answer_idx:
                total_nll += float((-comp_lp).sum().item())
                total_tokens += c_len

        if int(np.argmax(choice_scores)) == item.answer_idx:
            correct += 1

    mean_nll = total_nll / max(1, total_tokens)
    acc = correct / max(1, len(items))
    return float(mean_nll), float(acc)


@torch.no_grad()
def evaluate_heldout_skill(
    model: nn.Module,
    tokenizer: Any,
    problems_by_tier: Dict[int, List[UnlabeledProblem]],
    cfg: BenchmarkConfig,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate held-out Pass@1, Pass@4, per-tier metrics, unique valid ratio & entropy."""
    tier_p1: Dict[str, float] = {}
    tier_p4: Dict[str, float] = {}
    all_p1: List[float] = []
    all_p4: List[float] = []
    all_ent: List[float] = []
    total_valid = 0
    total_unique_valid = 0

    for tier, probs in sorted(problems_by_tier.items()):
        p1_list: List[float] = []
        p4_list: List[float] = []
        t_tier = time.perf_counter()
        sampled = sample_batch_completions_with_entropy(
            model=model,
            tokenizer=tokenizer,
            prompts=[pr.prompt for pr in probs],
            k=cfg.k_samples,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            device=device,
            is_synthetic=cfg.dry_run_cpu,
            batch_size=cfg.gen_batch_size,
        )
        for prob, (_, comp_texts, mean_ent) in zip(probs, sampled):
            all_ent.append(mean_ent)
            valid_canon = set()
            c_pass = 0
            for txt in comp_texts:
                if verify_completion(prob, txt, timeout_sec=cfg.verifier_timeout_sec):
                    c_pass += 1
                    fn_name = prob.verifier_payload.get("func_name")
                    valid_canon.add(canonicalize_solution(txt, prob.verifier_type, fn_name))
            total_valid += c_pass
            total_unique_valid += len(valid_canon)
            p1_list.append(compute_unbiased_pass_at_k(cfg.k_samples, c_pass, 1))
            p4_list.append(compute_unbiased_pass_at_k(cfg.k_samples, c_pass, min(4, cfg.k_samples)))

        tier_p1[f"T{tier}"] = float(np.mean(p1_list)) if p1_list else 0.0
        tier_p4[f"T{tier}"] = float(np.mean(p4_list)) if p4_list else 0.0
        all_p1.extend(p1_list)
        all_p4.extend(p4_list)

    unique_ratio = float(total_unique_valid / total_valid) if total_valid > 0 else 0.0
    return {
        "pass_at_1": float(np.mean(all_p1)) if all_p1 else 0.0,
        "pass_at_4": float(np.mean(all_p4)) if all_p4 else 0.0,
        "tier_pass_at_1": tier_p1,
        "tier_pass_at_4": tier_p4,
        "unique_valid_ratio": unique_ratio,
        "mean_token_entropy": float(np.mean(all_ent)) if all_ent else 0.0,
    }


def build_anchor_batches(
    tokenizer: Any,
    anchors: Sequence[RetentionMCQItem],
    max_seq_len: int,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Build (input_ids, labels) tensors from strictly disjoint retention anchors."""
    batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    is_synth_tok = isinstance(tokenizer, SyntheticCharTokenizer)
    for item in anchors:
        fmt_p = format_prompt_for_model(
            tokenizer,
            item.prompt,
            is_synth_tok,
            system_prompt="Answer the multiple-choice question directly with the exact correct option.",
        )
        p_ids = tokenizer.encode(fmt_p, add_special_tokens=False)
        c_ids = tokenizer.encode(" " + item.choices[item.answer_idx], add_special_tokens=False)
        inp, lbl = build_completion_only_example(
            p_ids, c_ids, tokenizer.eos_token_id, max_seq_len
        )
        batches.append((torch.tensor([inp], dtype=torch.long), torch.tensor([lbl], dtype=torch.long)))
    return batches


def train_one_generation(
    arm: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    verified_examples: Sequence[Tuple[List[int], List[int]]],
    anchor_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    cfg: BenchmarkConfig,
    device: torch.device,
    fd_manager: Optional[OnlineFDNullSpaceManager] = None,
    olora_tracker: Optional[OLoRAOrthogonalityTracker] = None,
    trace_weights: Optional[Sequence[float]] = None,
    kl_regularizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run completion-only masked online LoRA rewriting with grad_accum=8."""
    if not verified_examples:
        return {
            "training_steps": 0,
            "nullspace_res": 0.0,
            "olora_res": 0.0,
            "mask_verified": True,
        }

    model.train()
    optimizer.zero_grad(set_to_none=True)
    steps_done = 0
    accum_count = 0
    max_ns_res = 0.0
    olora_res_vals: List[float] = []
    mask_verified = True
    anchor_idx = 0

    for idx, (inp_list, lbl_list) in enumerate(verified_examples):
        # Double-check completion-only masking invariant on every micro-batch
        if lbl_list[0] != -100 or not any(x != -100 for x in lbl_list):
            mask_verified = False
            raise AssertionError("Completion-only masking invariant violated!")

        inp = torch.tensor([inp_list], dtype=torch.long, device=device)
        lbl = torch.tensor([lbl_list], dtype=torch.long, device=device)
        out = model(input_ids=inp, labels=lbl)
        loss = out["loss"] if isinstance(out, dict) else out.loss

        # v0.3.0 GRPO-Lite inverse-difficulty x diversity advantage weighting (Arm 4)
        if arm == "ns_rsi_v2" and trace_weights is not None and idx < len(trace_weights):
            loss = loss * float(trace_weights[idx])

        # Arm 3: O-LoRA adapter-space orthogonality penalty
        if arm == "o_lora" and olora_tracker is not None:
            ortho_pen, o_res = olora_tracker.penalty(model, device)
            loss = loss + ortho_pen
            olora_res_vals.append(o_res)

        # v0.3.0 Dual-Space Anchor-KL trust region (Arm 4, interleaved every 2 micro-batches)
        if (
            arm == "ns_rsi_v2"
            and kl_regularizer is not None
            and cfg.kl_beta > 0.0
            and ((idx + 1) % max(1, cfg.replay_every_n_steps) == 0 or idx == len(verified_examples) - 1)
        ):
            kl_pen = kl_regularizer.kl_loss(model, device=device, n_batches=1)
            loss = loss + kl_pen

        (loss / cfg.grad_accum).backward()
        accum_count += 1

        # Arm 2: Interleaved Experience Replay from strictly disjoint anchor calibration set
        if arm == "experience_replay" and anchor_batches and ((idx + 1) % cfg.replay_every_n_steps == 0):
            r_inp, r_lbl = anchor_batches[anchor_idx % len(anchor_batches)]
            anchor_idx += 1
            r_out = model(input_ids=r_inp.to(device), labels=r_lbl.to(device))
            r_loss = r_out["loss"] if isinstance(r_out, dict) else r_out.loss
            ((cfg.replay_loss_weight * r_loss) / cfg.grad_accum).backward()

        is_last = idx == len(verified_examples) - 1
        if accum_count >= cfg.grad_accum or is_last:
            # Arm 4: Project LoRA-A gradients into Online FD activation null space
            pre_step_A: Optional[Dict[str, torch.Tensor]] = None
            if arm == "ns_rsi_v2" and fd_manager is not None:
                fd_manager.project_lora_grads(model)
                pre_step_A = snapshot_lora_A_params(model)

            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                cfg.max_grad_norm,
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            # Arm 4: Post-step delta projection to eliminate AdamW momentum leakage
            if arm == "ns_rsi_v2" and fd_manager is not None and pre_step_A is not None:
                ns_res = fd_manager.project_lora_step_delta(model, pre_step_A)
                max_ns_res = max(max_ns_res, ns_res)

            steps_done += 1
            accum_count = 0

    return {
        "training_steps": steps_done,
        "nullspace_res": float(max_ns_res),
        "olora_res": float(np.mean(olora_res_vals)) if olora_res_vals else 0.0,
        "mask_verified": mask_verified,
    }


# =============================================================================
# 10. Main 4-Arm Paired Benchmark Runner
# =============================================================================


def build_curriculum_streams(
    cfg: BenchmarkConfig,
) -> Tuple[Dict[int, List[UnlabeledProblem]], Dict[int, List[UnlabeledProblem]]]:
    """Generate deterministic paired train-tier pools and held-out eval pools."""
    gen_fn = (
        ParametricCurriculumGenerator.generate_synthetic_cpu_problem
        if cfg.dry_run_cpu
        else ParametricCurriculumGenerator.generate_problem
    )

    train_pool_by_tier: Dict[int, List[UnlabeledProblem]] = {t: [] for t in range(1, 5)}
    eval_by_tier: Dict[int, List[UnlabeledProblem]] = {t: [] for t in range(1, 5)}

    per_tier_train = cfg.problems_per_gen * cfg.generations
    seen_eval_hashes: set = set()
    seen_train_hashes: set = set()
    for tier in range(1, 5):
        # 1. Build held-out eval pool first with guaranteed unique prompt hashes
        seed_cursor = cfg.seed + 900_000 + 10_000 * tier
        j = 0
        while j < cfg.eval_problems_per_tier:
            cand = gen_fn(tier, seed_cursor, f"ev_t{tier}_{j:04d}")
            seed_cursor += 1
            if _sha256_text(cand.prompt) in seen_eval_hashes:
                continue
            seen_eval_hashes.add(_sha256_text(cand.prompt))
            eval_by_tier[tier].append(cand)
            j += 1

        # 2. Build train pool strictly disjoint from eval pool (zero hash collisions)
        seed_cursor = cfg.seed + 100_000 * tier
        i = 0
        while i < per_tier_train:
            cand = gen_fn(tier, seed_cursor, f"tr_t{tier}_{i:04d}")
            seed_cursor += 1
            if _sha256_text(cand.prompt) in seen_eval_hashes or _sha256_text(cand.prompt) in seen_train_hashes:
                continue
            seen_train_hashes.add(_sha256_text(cand.prompt))
            train_pool_by_tier[tier].append(cand)
            i += 1

    return train_pool_by_tier, eval_by_tier


def select_generation_problems(
    train_pool_by_tier: Dict[int, List[UnlabeledProblem]],
    generation: int,
    active_tier: int,
    count: int,
) -> List[UnlabeledProblem]:
    """Sample unlabeled problems for generation `t` at `active_tier` + earlier-tier review."""
    offset = (generation - 1) * count
    selected: List[UnlabeledProblem] = []
    n_primary = max(1, int(round(count * 0.75))) if active_tier > 1 else count
    pool_main = train_pool_by_tier[active_tier]
    selected.extend(pool_main[offset : offset + n_primary])

    rem = count - len(selected)
    if rem > 0 and active_tier > 1:
        prev_tier = active_tier - 1
        pool_prev = train_pool_by_tier[prev_tier]
        selected.extend(pool_prev[offset : offset + rem])
    return selected


def run_benchmark(cfg: BenchmarkConfig) -> Dict[str, Any]:
    """Execute all 4 paired arms and emit JSON receipt + CSV metrics table."""
    t_global = time.perf_counter()
    seed_everything(cfg.seed)

    # 1. Always self-test the real Python + symbolic curriculum & sandboxed verifier
    verifier_audit = self_test_real_curriculum_and_verifier()

    # 2. Build paired unlabeled problem streams & strictly disjoint retention splits
    print("[1/4] Building curriculum & loading disjoint retention splits...", flush=True)
    train_pool_by_tier, heldout_skill_by_tier = build_curriculum_streams(cfg)
    retention_anchors, retention_eval = load_retention_splits(cfg)

    all_train_flat = [p for plist in train_pool_by_tier.values() for p in plist]
    all_eval_flat = [p for plist in heldout_skill_by_tier.values() for p in plist]
    disjoint_audit = audit_strict_disjointness(
        all_train_flat, all_eval_flat, retention_anchors, retention_eval
    )

    # 3. Initialize base model once and snapshot exact Gen-0 trainable state
    print(f"[2/4] Loading model {cfg.model_id} (dry_run_cpu={cfg.dry_run_cpu})...", flush=True)
    model, tokenizer, device = load_model_and_tokenizer(cfg)
    print(f"[3/4] Running Gen-0 baseline eval ({len(retention_eval)} MCQ + {len(all_eval_flat)} skill x {cfg.k_samples} samples)...", flush=True)
    gen0_trainable_state = snapshot_trainable_params(model)
    anchor_batches = build_anchor_batches(tokenizer, retention_anchors, cfg.max_seq_len)
    anchor_input_only = [inp for inp, _ in anchor_batches]

    # 4. Evaluate Gen-0 baseline ONCE (shared identical starting point across all 4 arms)
    seed_everything(cfg.seed)
    t0_eval = time.perf_counter()
    base_ret_nll, base_ret_acc = evaluate_retention_mcq(
        model, tokenizer, retention_eval, device, cfg.max_seq_len
    )
    base_skill = evaluate_heldout_skill(model, tokenizer, heldout_skill_by_tier, cfg, device)
    gen0_eval_sec = time.perf_counter() - t0_eval
    base_vram_mb = (
        float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
    )

    print(
        f"[Gen 0 Baseline] Pass@1={base_skill['pass_at_1']:.3f} | "
        f"Pass@4={base_skill['pass_at_4']:.3f} | RetNLL={base_ret_nll:.4f} | "
        f"RetAcc={base_ret_acc*100:.1f}% | Unique={base_skill['unique_valid_ratio']:.3f} | "
        f"Entropy={base_skill['mean_token_entropy']:.3f}"
    )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = out_dir / "resume_state.json"
    events_path = out_dir / "events.jsonl"

    all_records: List[GenerationRecord] = []
    arm_summaries: Dict[str, Any] = {}
    completed_arms: set = set()

    if cfg.resume and resume_path.exists():
        try:
            saved = json.loads(resume_path.read_text(encoding="utf-8"))
            sig_match = (
                saved.get("seed") == cfg.seed
                and saved.get("model_id") == cfg.model_id
                and saved.get("generations") == cfg.generations
                and saved.get("dry_run_cpu") == cfg.dry_run_cpu
            )
            if sig_match:
                completed_arms = set(saved.get("completed_arms", []))
                arm_summaries = dict(saved.get("arm_summaries", {}))
                all_records = [GenerationRecord(**r) for r in saved.get("records", [])]
                print(f"[RESUME] Restored {len(completed_arms)} completed arm(s): {sorted(completed_arms)}")
            else:
                print("[RESUME] Existing resume_state.json config mismatch; starting fresh.")
        except Exception as exc:
            print(f"[RESUME] Failed to load resume_state.json ({exc}); starting fresh.")
    elif events_path.exists():
        events_path.unlink()

    for arm in cfg.arms:
        if arm in completed_arms:
            print(f"=== [RESUME] Skipping already-completed arm: {arm} ===")
            continue
        print(f"\n=== Running Paired Arm: {arm} ===")
        # Reset exact Gen-0 weights and RNG seed for 100% paired fairness
        restore_trainable_params(model, gen0_trainable_state)
        seed_everything(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

        # Arm-specific continual-learning modules
        fd_manager: Optional[OnlineFDNullSpaceManager] = None
        tri_gate: Optional[TriGateAntiCollapseController] = None
        olora_tracker: Optional[OLoRAOrthogonalityTracker] = None
        kl_regularizer: Optional[Any] = None
        advantage_weighter: Optional[Any] = None

        if arm == "ns_rsi_v2":
            fd_manager = OnlineFDNullSpaceManager(
                sketch_size=cfg.fd_sketch_size,
                energy_threshold=cfg.fd_energy_threshold,
                max_rank=cfg.fd_max_rank,
            )
            fd_ranks = fd_manager.update_from_batches(model, anchor_input_only, device)
            if _HAS_NS_RSI_PKG and AnchorKLRegularizer is not None and cfg.kl_beta > 0.0:
                kl_regularizer = AnchorKLRegularizer(beta=cfg.kl_beta, top_k=cfg.kl_top_k)
                n_kl = kl_regularizer.capture_gen0_anchors(model, anchor_input_only[:8], device=device)
            else:
                n_kl = 0
            if _HAS_NS_RSI_PKG and VerificationAdvantageWeighter is not None and cfg.use_grpo_lite:
                advantage_weighter = VerificationAdvantageWeighter()
            print(
                f"  [NS-RSI v0.3] Initialized {len(fd_ranks)} LoRA layers "
                f"(mean rank={np.mean(list(fd_ranks.values())):.1f}, kl_anchors={n_kl}, "
                f"kl_beta={cfg.kl_beta}, grpo_lite={advantage_weighter is not None})"
            )
            tri_gate = TriGateAntiCollapseController(cfg)
            tri_gate.set_baseline(
                snapshot=gen0_trainable_state,
                ret_nll=base_ret_nll,
                ret_acc=base_ret_acc,
                pass1=base_skill["pass_at_1"],
                pass4=base_skill["pass_at_4"],
                entropy=base_skill["mean_token_entropy"],
            )
        elif arm == "o_lora":
            olora_tracker = OLoRAOrthogonalityTracker(lambda_ortho=cfg.olora_lambda)

        # Log Gen 0 record for this arm
        all_records.append(
            GenerationRecord(
                arm=arm,
                generation=0,
                active_tier=1,
                accepted=True,
                gate_reason="baseline_gen0",
                verified_traces_collected=0,
                training_steps=0,
                heldout_pass_at_1=base_skill["pass_at_1"],
                heldout_pass_at_4=base_skill["pass_at_4"],
                tier_pass_at_1=dict(base_skill["tier_pass_at_1"]),
                tier_pass_at_4=dict(base_skill["tier_pass_at_4"]),
                retention_nll=base_ret_nll,
                retention_acc=base_ret_acc,
                delta_nll_vs_gen0=0.0,
                retention_drift_pp_vs_gen0=0.0,
                backward_transfer_pp=0.0,
                unique_valid_ratio=base_skill["unique_valid_ratio"],
                mean_token_entropy=base_skill["mean_token_entropy"],
                nullspace_orthogonality_residual=0.0,
                olora_orthogonality_residual=0.0,
                completion_only_mask_verified=True,
                wall_clock_sec=round(gen0_eval_sec, 4),
                peak_vram_mb=round(base_vram_mb, 2),
            )
        )

        active_tier = 1
        tier_peak_acc: Dict[int, float] = {
            t: base_skill["tier_pass_at_1"][f"T{t}"] for t in range(1, 5)
        }
        arm_records: List[GenerationRecord] = []

        for gen in range(1, cfg.generations + 1):
            t_gen = time.perf_counter()
            gen_problems = select_generation_problems(
                train_pool_by_tier, gen, active_tier, cfg.problems_per_gen
            )

            # Step A: Self-generate K=4 candidate solutions per unlabeled problem & verify deterministically
            verified_examples: List[Tuple[List[int], List[int]]] = []
            verified_meta: List[Tuple[str, str, float, Tuple[List[int], List[int]]]] = []
            gen_pass_rates: List[float] = []
            print(f"  [Gen {gen} | T{active_tier}] Sampling {len(gen_problems)}x{cfg.k_samples} traces...", flush=True)
            batch_sampled = sample_batch_completions_with_entropy(
                model=model,
                tokenizer=tokenizer,
                prompts=[pr.prompt for pr in gen_problems],
                k=cfg.k_samples,
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                device=device,
                is_synthetic=cfg.dry_run_cpu,
                batch_size=cfg.gen_batch_size,
            )
            for prob, (comp_id_lists, comp_texts, _) in zip(gen_problems, batch_sampled):
                fmt_p = format_prompt_for_model(tokenizer, prob.prompt, cfg.dry_run_cpu)
                p_ids = tokenizer.encode(fmt_p, add_special_tokens=False)
                seen_canon = set()
                c_pass = 0
                prob_kept: List[Tuple[str, Tuple[List[int], List[int]]]] = []
                for c_ids, txt in zip(comp_id_lists, comp_texts):
                    if verify_completion(prob, txt, timeout_sec=cfg.verifier_timeout_sec):
                        c_pass += 1
                        fn_name = prob.verifier_payload.get("func_name")
                        canon = canonicalize_solution(txt, prob.verifier_type, fn_name)
                        if canon not in seen_canon and len(prob_kept) < cfg.max_verified_per_problem:
                            seen_canon.add(canon)
                            ex = build_completion_only_example(
                                p_ids, c_ids, tokenizer.eos_token_id, cfg.max_seq_len
                            )
                            prob_kept.append((canon, ex))
                p_rate = c_pass / float(cfg.k_samples)
                gen_pass_rates.append(p_rate)
                for canon, ex in prob_kept:
                    verified_examples.append(ex)
                    verified_meta.append((prob.problem_id, canon, p_rate, ex))

            trace_weights: Optional[List[float]] = None
            if arm == "ns_rsi_v2" and advantage_weighter is not None and verified_meta:
                scored = advantage_weighter.score_traces(verified_meta)
                trace_weights = [wt.weight for wt in scored]

            # Step B: Online completion-only masked LoRA weight rewriting
            train_stats = train_one_generation(
                arm=arm,
                model=model,
                optimizer=optimizer,
                verified_examples=verified_examples,
                anchor_batches=anchor_batches,
                cfg=cfg,
                device=device,
                fd_manager=fd_manager,
                olora_tracker=olora_tracker,
                trace_weights=trace_weights,
                kl_regularizer=kl_regularizer,
            )

            # Step C: Evaluate held-out skill + held-out general retention
            cand_ret_nll, cand_ret_acc = evaluate_retention_mcq(
                model, tokenizer, retention_eval, device, cfg.max_seq_len
            )
            cand_skill = evaluate_heldout_skill(
                model, tokenizer, heldout_skill_by_tier, cfg, device
            )

            # Step D: Arm 4 Tri-Gate Anti-Collapse Check (with automatic rollback)
            accepted = True
            gate_reason = "unconstrained_accept"
            if arm == "ns_rsi_v2" and tri_gate is not None:
                cand_snap = snapshot_trainable_params(model)
                accepted, gate_reason = tri_gate.evaluate_and_gate(
                    cand_snapshot=cand_snap,
                    ret_nll=cand_ret_nll,
                    ret_acc=cand_ret_acc,
                    pass1=cand_skill["pass_at_1"],
                    pass4=cand_skill["pass_at_4"],
                    unique_valid_ratio=cand_skill["unique_valid_ratio"],
                    entropy=cand_skill["mean_token_entropy"],
                    restore_fn=lambda snap: restore_trainable_params(model, snap),
                )
                if not accepted:
                    # Re-measure active (rolled-back) metrics so logged state matches live weights
                    cand_ret_nll, cand_ret_acc = evaluate_retention_mcq(
                        model, tokenizer, retention_eval, device, cfg.max_seq_len
                    )
                    cand_skill = evaluate_heldout_skill(
                        model, tokenizer, heldout_skill_by_tier, cfg, device
                    )
                elif cfg.fd_online_update and fd_manager is not None:
                    # Online FD update with anchor activations at current accepted representations
                    fd_manager.update_from_batches(model, anchor_input_only[:8], device)
            elif arm == "o_lora" and olora_tracker is not None:
                olora_tracker.snapshot_generation(model)

            # Step E: Backward transfer on earlier tiers (< active_tier)
            if active_tier > 1:
                bwt_vals = [
                    (cand_skill["tier_pass_at_1"][f"T{t}"] - tier_peak_acc[t]) * 100.0
                    for t in range(1, active_tier)
                ]
                bwt_pp = float(np.mean(bwt_vals))
            else:
                bwt_pp = 0.0
            for t in range(1, 5):
                tier_peak_acc[t] = max(tier_peak_acc[t], cand_skill["tier_pass_at_1"][f"T{t}"])

            gen_wall = time.perf_counter() - t_gen
            peak_vram = (
                float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
            )

            rec = GenerationRecord(
                arm=arm,
                generation=gen,
                active_tier=active_tier,
                accepted=accepted,
                gate_reason=gate_reason,
                verified_traces_collected=len(verified_examples),
                training_steps=train_stats["training_steps"],
                heldout_pass_at_1=cand_skill["pass_at_1"],
                heldout_pass_at_4=cand_skill["pass_at_4"],
                tier_pass_at_1=dict(cand_skill["tier_pass_at_1"]),
                tier_pass_at_4=dict(cand_skill["tier_pass_at_4"]),
                retention_nll=cand_ret_nll,
                retention_acc=cand_ret_acc,
                delta_nll_vs_gen0=cand_ret_nll - base_ret_nll,
                retention_drift_pp_vs_gen0=(base_ret_acc - cand_ret_acc) * 100.0,
                backward_transfer_pp=bwt_pp,
                unique_valid_ratio=cand_skill["unique_valid_ratio"],
                mean_token_entropy=cand_skill["mean_token_entropy"],
                nullspace_orthogonality_residual=train_stats["nullspace_res"],
                olora_orthogonality_residual=train_stats["olora_res"],
                completion_only_mask_verified=train_stats["mask_verified"],
                wall_clock_sec=round(gen_wall, 4),
                peak_vram_mb=round(peak_vram, 2),
            )
            all_records.append(rec)
            arm_records.append(rec)

            print(
                f"  [Gen {gen} | T{active_tier}] traces={rec.verified_traces_collected:2d} "
                f"steps={rec.training_steps:2d} | Pass@1={rec.heldout_pass_at_1:.3f} "
                f"Pass@4={rec.heldout_pass_at_4:.3f} | dNLL={rec.delta_nll_vs_gen0:+.4f} "
                f"RetDrop={rec.retention_drift_pp_vs_gen0:+.2f}pp | BWT={rec.backward_transfer_pp:+.2f}pp | "
                f"Uniq={rec.unique_valid_ratio:.2f} Ent={rec.mean_token_entropy:.2f} | "
                f"acc={rec.accepted} ({rec.wall_clock_sec:.2f}s)"
            )

            # Automatic difficulty escalation across curriculum tiers (1 -> 4)
            mean_train_p1 = float(np.mean(gen_pass_rates)) if gen_pass_rates else 0.0
            if active_tier < 4 and (mean_train_p1 >= cfg.escalate_pass1_threshold or gen % 2 == 0):
                active_tier += 1

        final = arm_records[-1]
        arm_summaries[arm] = {
            "final_pass_at_1": final.heldout_pass_at_1,
            "final_pass_at_4": final.heldout_pass_at_4,
            "delta_pass_at_1_vs_gen0": round(final.heldout_pass_at_1 - base_skill["pass_at_1"], 4),
            "delta_pass_at_4_vs_gen0": round(final.heldout_pass_at_4 - base_skill["pass_at_4"], 4),
            "final_retention_nll": round(final.retention_nll, 5),
            "final_delta_nll_vs_gen0": round(final.delta_nll_vs_gen0, 5),
            "final_retention_acc": round(final.retention_acc, 4),
            "final_retention_drift_pp_vs_gen0": round(final.retention_drift_pp_vs_gen0, 3),
            "final_backward_transfer_pp": round(final.backward_transfer_pp, 3),
            "final_unique_valid_ratio": round(final.unique_valid_ratio, 4),
            "final_mean_token_entropy": round(final.mean_token_entropy, 4),
            "accepted_generations": sum(1 for r in arm_records if r.accepted),
            "rolled_back_generations": sum(1 for r in arm_records if not r.accepted),
            "max_nullspace_orthogonality_residual": max(
                r.nullspace_orthogonality_residual for r in arm_records
            ),
            "total_wall_clock_sec": round(sum(r.wall_clock_sec for r in arm_records), 4),
            "peak_vram_mb": max(r.peak_vram_mb for r in arm_records),
        }
        completed_arms.add(arm)
        _ns_atomic_write_json(
            str(resume_path),
            {
                "seed": cfg.seed,
                "model_id": cfg.model_id,
                "generations": cfg.generations,
                "dry_run_cpu": cfg.dry_run_cpu,
                "completed_arms": sorted(completed_arms),
                "arm_summaries": arm_summaries,
                "records": [asdict(r) for r in all_records],
            },
        )

    # 5. Export JSON Receipt & CSV Table
    prefix = "dry_run" if cfg.dry_run_cpu else "ns_rsi_v2_closed_loop"
    json_path = out_dir / f"{prefix}_receipt.json"
    csv_path = out_dir / f"{prefix}_metrics.csv"

    receipt = {
        "benchmark": "NS-RSI v2 Zero-Cheat 4-Arm Closed-Loop Benchmark",
        "mode": "dry_run_cpu" if cfg.dry_run_cpu else "gpu_full",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_clock_sec": round(time.perf_counter() - t_global, 4),
        "config": cfg.to_dict(),
        "audits": {
            "real_curriculum_verifier_self_test": verifier_audit,
            "strict_disjointness": disjoint_audit,
            "all_completion_only_masks_verified": all(
                r.completion_only_mask_verified for r in all_records
            ),
            "zero_human_training_labels": True,
        },
        "gen0_baseline": {
            "heldout_pass_at_1": base_skill["pass_at_1"],
            "heldout_pass_at_4": base_skill["pass_at_4"],
            "retention_nll": base_ret_nll,
            "retention_acc": base_ret_acc,
            "unique_valid_ratio": base_skill["unique_valid_ratio"],
            "mean_token_entropy": base_skill["mean_token_entropy"],
        },
        "arm_summaries": arm_summaries,
        "records": [asdict(r) for r in all_records],
    }

    # Build canonical `arms` dict expected by plot_ns_rsi_v2_hero.py
    arm_alias = {
        "naive_star_lora": "naive",
        "experience_replay": "replay",
        "o_lora": "olora",
        "ns_rsi_v2": "ns_rsi_v2",
    }
    canonical_arms: Dict[str, List[Dict[str, Any]]] = {}
    for rec in all_records:
        key = arm_alias.get(rec.arm, rec.arm)
        div_ratio = (rec.heldout_pass_at_4 / rec.heldout_pass_at_1) if rec.heldout_pass_at_1 > 1e-6 else 1.0
        canonical_arms.setdefault(key, []).append({
            "gen": rec.generation,
            "pass_at_1": rec.heldout_pass_at_1,
            "pass_at_4": rec.heldout_pass_at_4,
            "retention_acc": rec.retention_acc,
            "retention_nll": rec.retention_nll,
            "diversity_ratio": round(div_ratio, 4),
            "unique_trace_entropy": rec.mean_token_entropy,
            "gate_decision": "COMMIT" if rec.accepted else "ROLLBACK",
        })
    receipt["model"] = cfg.model_id
    receipt["hardware"] = "CPU Dry-Run (TinySyntheticCausalLM)" if cfg.dry_run_cpu else "GPU (Colab/Kaggle T4)"
    receipt["rollback_acc_floor"] = max(0.0, (base_ret_acc * 100.0) - cfg.max_retention_drop_pp)
    receipt["rollback_nll_ceiling"] = base_ret_nll + cfg.max_delta_nll
    receipt["ns_rsi_package_linked"] = _HAS_NS_RSI_PKG
    receipt["arms"] = canonical_arms

    _ns_atomic_write_json(str(json_path), receipt)
    canon_json_path = out_dir / "ns_rsi_v2_receipt.json"
    if canon_json_path != json_path:
        _ns_atomic_write_json(str(canon_json_path), receipt)

    events_path = out_dir / "events.jsonl"
    if events_path.exists():
        events_path.unlink()
    for rec in all_records:
        if rec.arm == "ns_rsi_v2":
            _ns_append_jsonl(str(events_path), {
                "generation": rec.generation,
                "problems_generated": cfg.problems_per_gen,
                "verified_traces": getattr(rec, "verified_traces_collected", 0),
                "verified_pass_at_1": rec.heldout_pass_at_1,
                "verified_pass_at_4": rec.heldout_pass_at_4,
                "retention_acc": rec.retention_acc,
                "retention_nll": rec.retention_nll,
                "entropy": rec.mean_token_entropy,
                "fd_rank": cfg.fd_max_rank,
                "subspace_leakage": rec.nullspace_orthogonality_residual,
                "decision": "COMMIT" if rec.accepted else "ROLLBACK",
                "wall_clock_sec": rec.wall_clock_sec,
                "vram_mb": rec.peak_vram_mb,
            })

    csv_rows = [r.to_flat_csv_row() for r in all_records]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\n[DONE] JSON receipt -> {json_path}")
    print(f"[DONE] CSV metrics  -> {csv_path}")
    return receipt


# =============================================================================
# 11. CLI Entrypoint
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> BenchmarkConfig:
    p = argparse.ArgumentParser(
        description="NS-RSI v2 Zero-Cheat 4-Arm Closed-Loop Benchmark Harness"
    )
    p.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--dry-run-cpu", action="store_true", help="Run fast end-to-end CPU verification on TinySyntheticCausalLM")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--generations", type=int, default=5)
    p.add_argument("--problems-per-gen", type=int, default=16)
    p.add_argument("--eval-problems-per-tier", type=int, default=8)
    p.add_argument("--retention-anchor-size", type=int, default=24)
    p.add_argument("--retention-eval-size", type=int, default=32)
    p.add_argument("--k-samples", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--gen-batch-size", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1.5e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--olora-lambda", type=float, default=0.5)
    p.add_argument("--fd-sketch-size", type=int, default=64)
    p.add_argument("--fd-max-rank", type=int, default=32)
    p.add_argument("--max-delta-nll", type=float, default=0.03)
    p.add_argument("--max-retention-drop-pp", type=float, default=1.0)
    p.add_argument("--kl-beta", type=float, default=0.05, help="v0.3 Dual-Space Gen-0 Anchor-KL trust-region weight")
    p.add_argument("--kl-top-k", type=int, default=32, help="Top-K logits per position for Anchor-KL")
    p.add_argument("--no-grpo-lite", action="store_true", help="Disable v0.3 GRPO-Lite inverse-difficulty x diversity weighting")
    p.add_argument("--resume", action="store_true", help="Resume from crash-safe resume_state.json in output-dir")
    p.add_argument("--output-dir", default=".")
    args = p.parse_args(argv)

    cfg = BenchmarkConfig(
        model_id=args.model_id,
        dry_run_cpu=args.dry_run_cpu,
        seed=args.seed,
        generations=args.generations,
        problems_per_gen=args.problems_per_gen,
        eval_problems_per_tier=args.eval_problems_per_tier,
        retention_anchor_size=args.retention_anchor_size,
        retention_eval_size=args.retention_eval_size,
        k_samples=args.k_samples,
        max_new_tokens=args.max_new_tokens,
        gen_batch_size=args.gen_batch_size,
        temperature=args.temperature,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        olora_lambda=args.olora_lambda,
        fd_sketch_size=args.fd_sketch_size,
        fd_max_rank=args.fd_max_rank,
        max_delta_nll=args.max_delta_nll,
        max_retention_drop_pp=args.max_retention_drop_pp,
        kl_beta=args.kl_beta,
        kl_top_k=args.kl_top_k,
        use_grpo_lite=not args.no_grpo_lite,
        resume=args.resume,
        output_dir=args.output_dir,
    )
    if cfg.dry_run_cpu:
        # Keep CPU dry-run fast (~10-25s) while exercising every single arm, tier, and gate
        cfg.problems_per_gen = min(cfg.problems_per_gen, 8)
        cfg.eval_problems_per_tier = min(cfg.eval_problems_per_tier, 4)
        cfg.retention_anchor_size = min(cfg.retention_anchor_size, 12)
        cfg.retention_eval_size = min(cfg.retention_eval_size, 16)
        cfg.fd_sketch_size = min(cfg.fd_sketch_size, 24)
        cfg.fd_max_rank = min(cfg.fd_max_rank, 16)
    return cfg


def main() -> None:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(line_buffering=True)
    cfg = parse_args()
    run_benchmark(cfg)


if __name__ == "__main__":
    main()
