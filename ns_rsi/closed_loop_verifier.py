"""Zero-Label Deterministic Self-Play & Verification Engine for NS-RSI v2.

Implements a parametric self-proposing & deterministically verifiable task
ladder with ZERO human labels and ZERO LLM-as-a-judge:
  1. ``symbolic``: Multi-step symbolic/arithmetic & modular equations verified
     algebraically via SymPy / exact substitution.
  2. ``python_func``: Modular & combinatorial Python functions verified in a
     strictly sandboxed allowlist-only AST auditor and step-budgeted pure-AST
     interpreter (blocks imports, file IO, dunder escapes, and infinite loops).
  3. ``algo_puzzle``: NP-verifiable algorithmic constraint puzzles (e.g.,
     subset-sum certificates, valid graph-path certificates) verified directly
     in polynomial time without an external oracle.

Verified self-generated traces (from Pass@K sampling) are formatted for online
self-rewriting, with automatic difficulty escalation when pass rate exceeds
the configured threshold.

Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import random
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple

try:
    import sympy as sp  # type: ignore

    _HAS_SYMPY = True
except Exception:  # pragma: no cover
    sp = None  # type: ignore
    _HAS_SYMPY = False


TaskFamily = Literal["symbolic", "python_func", "algo_puzzle"]


@dataclass
class VerifiableTask:
    """Self-proposed task with deterministic zero-label verification spec."""

    task_id: str
    family: TaskFamily
    difficulty: int
    prompt: str
    verifier_spec: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationResult:
    """Deterministic verification verdict for one candidate solution."""

    task_id: str
    passed: bool
    normalized_answer: str
    canonical_signature: str
    error_type: Optional[str] = None
    error_message: str = ""
    runtime_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VerifiedTrace:
    """Self-generated, deterministically verified trace ready for online SFT."""

    task_id: str
    family: TaskFamily
    difficulty: int
    prompt: str
    completion: str
    canonical_signature: str

    def to_training_text(self) -> str:
        return f"### Task\n{self.prompt}\n\n### Verified Solution\n{self.completion}\n"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SelfPlayRoundResult:
    """Summary of one zero-label Pass@K self-play round."""

    difficulty_before: int
    difficulty_after: int
    escalated: bool
    n_tasks: int
    k_samples: int
    pass_at_1: float
    pass_at_k: float
    unique_solution_ratio: float
    solution_entropy: float
    verified_traces: List[VerifiedTrace]
    candidate_signatures: List[List[str]]
    results: List[List[VerificationResult]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "difficulty_before": self.difficulty_before,
            "difficulty_after": self.difficulty_after,
            "escalated": self.escalated,
            "n_tasks": self.n_tasks,
            "k_samples": self.k_samples,
            "pass_at_1": self.pass_at_1,
            "pass_at_k": self.pass_at_k,
            "unique_solution_ratio": self.unique_solution_ratio,
            "solution_entropy": self.solution_entropy,
            "n_verified_traces": len(self.verified_traces),
        }


# ---------------------------------------------------------------------------
# Pure-AST Allowlist Sandboxed Python Interpreter
# ---------------------------------------------------------------------------


class _SandboxTimeout(Exception):
    pass


class _SandboxSecurityError(Exception):
    pass


class _ReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


_BIN_OPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.BitAnd: operator.and_,
}

_UNARY_OPS: Dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
    ast.Invert: operator.invert,
}

_CMP_OPS: Dict[type, Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}

_SAFE_FUNCS: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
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
    "gcd": math.gcd,
    "isqrt": math.isqrt,
    "comb": math.comb,
    "factorial": math.factorial,
}

_ALLOWED_AST_NODES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.For,
    ast.While,
    ast.If,
    ast.Pass,
    ast.Break,
    ast.Continue,
    ast.Expr,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.Subscript,
    ast.Slice,
    ast.ListComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Attribute,
    ast.keyword,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.LShift,
    ast.RShift,
    ast.BitOr,
    ast.BitXor,
    ast.BitAnd,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.Invert,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
)

_SAFE_METHODS = frozenset(
    {
        "append",
        "extend",
        "pop",
        "copy",
        "get",
        "keys",
        "values",
        "items",
        "add",
        "remove",
        "discard",
        "sort",
        "reverse",
        "count",
        "index",
        "join",
        "split",
        "strip",
    }
)


def _dispatch_safe_method(obj: Any, method: str, args: List[Any]) -> Any:
    if isinstance(obj, list):
        if method == "append":
            return obj.append(*args)
        if method == "extend":
            return obj.extend(*args)
        if method == "pop":
            return obj.pop(*args)
        if method == "copy":
            return obj.copy()
        if method == "sort":
            return obj.sort(*args)
        if method == "reverse":
            return obj.reverse()
        if method == "count":
            return obj.count(*args)
        if method == "index":
            return obj.index(*args)
    elif isinstance(obj, dict):
        if method == "get":
            return obj.get(*args)
        if method == "keys":
            return obj.keys()
        if method == "values":
            return obj.values()
        if method == "items":
            return obj.items()
        if method == "pop":
            return obj.pop(*args)
        if method == "copy":
            return obj.copy()
    elif isinstance(obj, set):
        if method == "add":
            return obj.add(*args)
        if method == "remove":
            return obj.remove(*args)
        if method == "discard":
            return obj.discard(*args)
        if method == "copy":
            return obj.copy()
    elif isinstance(obj, str):
        if method == "join":
            return obj.join(*args)
        if method == "split":
            return obj.split(*args)
        if method == "strip":
            return obj.strip(*args)
        if method == "count":
            return obj.count(*args)
        if method == "index":
            return obj.index(*args)
    raise _SandboxSecurityError(f"Blocked method '{method}' on {type(obj).__name__}")


class _SafeASTInterpreter:
    """Minimal deterministic pure-AST Python subset evaluator with hard step & time limits."""

    def __init__(
        self,
        max_steps: int = 50_000,
        timeout_sec: float = 1.0,
        max_recursion: int = 64,
    ) -> None:
        self.max_steps = int(max_steps)
        self.timeout_sec = float(timeout_sec)
        self.max_recursion = int(max_recursion)
        self._steps = 0
        self._deadline = 0.0
        self._depth = 0
        self._functions: Dict[str, ast.FunctionDef] = {}

    def _tick(self) -> None:
        self._steps += 1
        if self._steps > self.max_steps:
            raise _SandboxTimeout(f"Step budget ({self.max_steps}) exceeded")
        if (self._steps & 255) == 0 and time.perf_counter() > self._deadline:
            raise _SandboxTimeout(f"Wall-clock timeout ({self.timeout_sec:.2f}s) exceeded")

    def load_module(self, tree: ast.Module) -> Dict[str, Any]:
        self._steps = 0
        self._deadline = time.perf_counter() + self.timeout_sec
        self._functions.clear()
        env: Dict[str, Any] = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef):
                self._functions[stmt.name] = stmt
            else:
                self._run_stmt(stmt, env)
        return env

    def call_function(self, name: str, args: Sequence[Any], global_env: Dict[str, Any]) -> Any:
        if name not in self._functions:
            raise KeyError(f"Function {name!r} not defined")
        self._steps = 0
        self._depth = 0
        self._deadline = time.perf_counter() + self.timeout_sec
        return self._invoke_user_fn(self._functions[name], list(args), global_env)

    def _invoke_user_fn(
        self,
        fn_node: ast.FunctionDef,
        arg_values: List[Any],
        global_env: Dict[str, Any],
    ) -> Any:
        self._depth += 1
        if self._depth > self.max_recursion:
            raise _SandboxTimeout(f"Recursion limit ({self.max_recursion}) exceeded")
        try:
            params = [a.arg for a in fn_node.args.args]
            defaults = [self._eval_expr(d, global_env) for d in fn_node.args.defaults]
            local_env: Dict[str, Any] = dict(global_env)
            n_req = len(params) - len(defaults)
            if len(arg_values) < n_req or len(arg_values) > len(params):
                raise TypeError(f"{fn_node.name}() argument count mismatch")
            for i, p in enumerate(params):
                if i < len(arg_values):
                    local_env[p] = arg_values[i]
                else:
                    local_env[p] = defaults[i - n_req]
            try:
                for stmt in fn_node.body:
                    self._run_stmt(stmt, local_env)
            except _ReturnSignal as ret:
                return ret.value
            return None
        finally:
            self._depth -= 1

    def _assign_target(self, target: ast.AST, value: Any, env: Dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            seq = list(value)
            if len(seq) != len(target.elts):
                raise ValueError("Unpacking length mismatch")
            for elt, val in zip(target.elts, seq):
                self._assign_target(elt, val, env)
        elif isinstance(target, ast.Subscript):
            container = self._eval_expr(target.value, env)
            key = self._eval_expr(target.slice, env)
            container[key] = value
        else:
            raise _SandboxSecurityError(f"Unsupported assignment target: {type(target).__name__}")

    def _run_stmt(self, stmt: ast.AST, env: Dict[str, Any]) -> None:
        self._tick()
        if isinstance(stmt, ast.Pass):
            return
        if isinstance(stmt, ast.Return):
            val = self._eval_expr(stmt.value, env) if stmt.value is not None else None
            raise _ReturnSignal(val)
        if isinstance(stmt, ast.Break):
            raise _BreakSignal()
        if isinstance(stmt, ast.Continue):
            raise _ContinueSignal()
        if isinstance(stmt, ast.Expr):
            self._eval_expr(stmt.value, env)
            return
        if isinstance(stmt, ast.Assign):
            val = self._eval_expr(stmt.value, env)
            for tgt in stmt.targets:
                self._assign_target(tgt, val, env)
            return
        if isinstance(stmt, ast.AugAssign):
            op_fn = _BIN_OPS.get(type(stmt.op))
            if op_fn is None:
                raise _SandboxSecurityError(f"Unsupported operator {type(stmt.op).__name__}")
            cur = self._eval_expr(stmt.target, env)
            rhs = self._eval_expr(stmt.value, env)
            self._assign_target(stmt.target, op_fn(cur, rhs), env)
            return
        if isinstance(stmt, ast.If):
            branch = stmt.body if self._eval_expr(stmt.test, env) else stmt.orelse
            for s in branch:
                self._run_stmt(s, env)
            return
        if isinstance(stmt, ast.For):
            iterable = self._eval_expr(stmt.iter, env)
            for item in iterable:
                self._tick()
                self._assign_target(stmt.target, item, env)
                try:
                    for s in stmt.body:
                        self._run_stmt(s, env)
                except _ContinueSignal:
                    continue
                except _BreakSignal:
                    break
            return
        if isinstance(stmt, ast.While):
            while self._eval_expr(stmt.test, env):
                self._tick()
                try:
                    for s in stmt.body:
                        self._run_stmt(s, env)
                except _ContinueSignal:
                    continue
                except _BreakSignal:
                    break
            return
        if isinstance(stmt, ast.FunctionDef):
            self._functions[stmt.name] = stmt
            return
        raise _SandboxSecurityError(f"Unsupported statement: {type(stmt).__name__}")

    def _eval_expr(self, node: ast.AST, env: Dict[str, Any]) -> Any:
        self._tick()
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in _SAFE_FUNCS:
                return _SAFE_FUNCS[node.id]
            if node.id in self._functions:
                return self._functions[node.id]
            raise NameError(f"Undefined name {node.id!r}")
        if isinstance(node, ast.List):
            return [self._eval_expr(e, env) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self._eval_expr(e, env) for e in node.elts)
        if isinstance(node, ast.Set):
            return {self._eval_expr(e, env) for e in node.elts}
        if isinstance(node, ast.Dict):
            return {
                self._eval_expr(k, env): self._eval_expr(v, env)
                for k, v in zip(node.keys, node.values)
                if k is not None
            }
        if isinstance(node, ast.BinOp):
            op_fn = _BIN_OPS.get(type(node.op))
            if op_fn is None:
                raise _SandboxSecurityError(f"Unsupported binary op {type(node.op).__name__}")
            left = self._eval_expr(node.left, env)
            right = self._eval_expr(node.right, env)
            if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 10_000:
                raise _SandboxTimeout("Exponent too large in sandbox")
            return op_fn(left, right)
        if isinstance(node, ast.UnaryOp):
            op_fn = _UNARY_OPS.get(type(node.op))
            if op_fn is None:
                raise _SandboxSecurityError(f"Unsupported unary op {type(node.op).__name__}")
            return op_fn(self._eval_expr(node.operand, env))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                res: Any = True
                for val_node in node.values:
                    res = self._eval_expr(val_node, env)
                    if not res:
                        return res
                return res
            res = False
            for val_node in node.values:
                res = self._eval_expr(val_node, env)
                if res:
                    return res
            return res
        if isinstance(node, ast.Compare):
            left = self._eval_expr(node.left, env)
            for op, comp in zip(node.ops, node.comparators):
                op_fn = _CMP_OPS.get(type(op))
                if op_fn is None:
                    raise _SandboxSecurityError(f"Unsupported compare op {type(op).__name__}")
                right = self._eval_expr(comp, env)
                if not op_fn(left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return (
                self._eval_expr(node.body, env)
                if self._eval_expr(node.test, env)
                else self._eval_expr(node.orelse, env)
            )
        if isinstance(node, ast.Subscript):
            container = self._eval_expr(node.value, env)
            if isinstance(node.slice, ast.Slice):
                lo = self._eval_expr(node.slice.lower, env) if node.slice.lower else None
                hi = self._eval_expr(node.slice.upper, env) if node.slice.upper else None
                st = self._eval_expr(node.slice.step, env) if node.slice.step else None
                return container[slice(lo, hi, st)]
            return container[self._eval_expr(node.slice, env)]
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            return self._eval_comprehension(node.elt, node.generators, env)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr.startswith("__") or node.func.attr not in _SAFE_METHODS:
                    raise _SandboxSecurityError(f"Blocked method call '.{node.func.attr}()'")
                obj = self._eval_expr(node.func.value, env)
                args = [self._eval_expr(a, env) for a in node.args]
                return _dispatch_safe_method(obj, node.func.attr, args)
            callee = self._eval_expr(node.func, env)
            args = [self._eval_expr(a, env) for a in node.args]
            kwargs = {kw.arg: self._eval_expr(kw.value, env) for kw in node.keywords if kw.arg}
            if isinstance(callee, ast.FunctionDef):
                return self._invoke_user_fn(callee, args, env)
            if callable(callee):
                return callee(*args, **kwargs)
            raise TypeError(f"Object {callee!r} is not callable")
        raise _SandboxSecurityError(f"Unsupported expression: {type(node).__name__}")

    def _eval_comprehension(
        self,
        elt: ast.AST,
        generators: List[ast.comprehension],
        env: Dict[str, Any],
    ) -> List[Any]:
        results: List[Any] = []

        def _recurse(idx: int, cur_env: Dict[str, Any]) -> None:
            if idx == len(generators):
                results.append(self._eval_expr(elt, cur_env))
                return
            gen = generators[idx]
            for item in self._eval_expr(gen.iter, cur_env):
                self._tick()
                next_env = dict(cur_env)
                self._assign_target(gen.target, item, next_env)
                if all(self._eval_expr(cond, next_env) for cond in gen.ifs):
                    _recurse(idx + 1, next_env)

        _recurse(0, env)
        return results


# ---------------------------------------------------------------------------
# Strict Allowlist AST Auditor + Deterministic Verifier
# ---------------------------------------------------------------------------


class DeterministicSandboxVerifier:
    """Zero-label deterministic verifier for symbolic, Python, and puzzle tasks."""

    def __init__(
        self,
        timeout_sec: float = 1.0,
        max_steps: int = 50_000,
        max_ast_nodes: int = 400,
    ) -> None:
        self.timeout_sec = float(timeout_sec)
        self.max_steps = int(max_steps)
        self.max_ast_nodes = int(max_ast_nodes)

    @staticmethod
    def extract_python_code(text: str) -> str:
        """Extract Python code block if fenced, else return stripped text."""
        match = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return text.strip()

    @staticmethod
    def _canonical_code_signature(code: str) -> str:
        try:
            tree = ast.parse(code)
            dumped = ast.dump(tree, include_attributes=False)
            return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:16]
        except SyntaxError:
            norm = re.sub(r"\s+", " ", code.strip())
            return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]

    def audit_python_ast(self, code: str) -> Tuple[bool, Optional[str], str, Optional[ast.Module]]:
        """Strict allowlist AST gate blocking imports, IO, dunders, and unsafe calls."""
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, "SYNTAX_ERROR", f"SyntaxError: {exc}", None

        defined_fns: Set[str] = {
            n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
        }
        allowed_calls = set(_SAFE_FUNCS.keys()) | defined_fns

        node_count = 0
        for node in ast.walk(tree):
            node_count += 1
            if node_count > self.max_ast_nodes:
                return (
                    False,
                    "SECURITY_VIOLATION",
                    f"AST node limit ({self.max_ast_nodes}) exceeded",
                    None,
                )

            if not isinstance(node, _ALLOWED_AST_NODES):
                return (
                    False,
                    "SECURITY_VIOLATION",
                    f"Syntax node '{type(node).__name__}' is not allowed in sandbox",
                    None,
                )

            if isinstance(node, ast.Attribute):
                if node.attr.startswith("__") or node.attr not in _SAFE_METHODS:
                    return (
                        False,
                        "SECURITY_VIOLATION",
                        f"Attribute access '.{node.attr}' is blocked in sandbox",
                        None,
                    )

            if isinstance(node, ast.Name) and node.id.startswith("__"):
                return (
                    False,
                    "SECURITY_VIOLATION",
                    f"Dunder identifier '{node.id}' is blocked in sandbox",
                    None,
                )

            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id not in allowed_calls:
                    return (
                        False,
                        "SECURITY_VIOLATION",
                        f"Call '{node.func.id}()' is not in sandbox allowlist",
                        None,
                    )
                if isinstance(node.func, ast.Attribute) and node.func.attr not in _SAFE_METHODS:
                    return (
                        False,
                        "SECURITY_VIOLATION",
                        f"Method call '.{node.func.attr}()' is not in sandbox allowlist",
                        None,
                    )

        return True, None, "", tree

    def verify_python_function(
        self,
        task_id: str,
        candidate_text: str,
        entry_point: str,
        cases: Sequence[Dict[str, Any]],
    ) -> VerificationResult:
        """Audit AST and run candidate function inside the step-budgeted pure-AST sandbox."""
        t0 = time.perf_counter()
        code = self.extract_python_code(candidate_text)
        sig = self._canonical_code_signature(code)

        safe, err_type, err_msg, tree = self.audit_python_ast(code)
        if not safe or tree is None:
            return VerificationResult(
                task_id=task_id,
                passed=False,
                normalized_answer="",
                canonical_signature=sig,
                error_type=err_type,
                error_message=err_msg,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )

        interp = _SafeASTInterpreter(max_steps=self.max_steps, timeout_sec=self.timeout_sec)
        try:
            global_env = interp.load_module(tree)
            outputs = []
            for idx, case in enumerate(cases):
                got = interp.call_function(entry_point, case["args"], global_env)
                if got != case["expected"]:
                    return VerificationResult(
                        task_id=task_id,
                        passed=False,
                        normalized_answer="",
                        canonical_signature=sig,
                        error_type="WRONG_ANSWER",
                        error_message=f"Case {idx}: expected {case['expected']!r}, got {got!r}",
                        runtime_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                outputs.append(got)
            return VerificationResult(
                task_id=task_id,
                passed=True,
                normalized_answer=json.dumps(outputs),
                canonical_signature=sig,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except _SandboxTimeout as exc:
            return VerificationResult(
                task_id=task_id,
                passed=False,
                normalized_answer="",
                canonical_signature=sig,
                error_type="TIMEOUT",
                error_message=str(exc),
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except _SandboxSecurityError as exc:
            return VerificationResult(
                task_id=task_id,
                passed=False,
                normalized_answer="",
                canonical_signature=sig,
                error_type="SECURITY_VIOLATION",
                error_message=str(exc),
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except KeyError as exc:
            return VerificationResult(
                task_id=task_id,
                passed=False,
                normalized_answer="",
                canonical_signature=sig,
                error_type="MISSING_ENTRY",
                error_message=str(exc),
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            return VerificationResult(
                task_id=task_id,
                passed=False,
                normalized_answer="",
                canonical_signature=sig,
                error_type="RUNTIME_ERROR",
                error_message=f"{type(exc).__name__}: {exc}",
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )

    @staticmethod
    def _extract_numeric_or_expr(text: str) -> str:
        """Extract final answer token after 'ANSWER:' or last boxed/numeric expression."""
        m = re.search(r"ANSWER\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip().rstrip(".")
        m_box = re.search(r"\\boxed\{([^}]+)\}", text)
        if m_box:
            return m_box.group(1).strip()
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        return lines[-1] if lines else ""

    def verify_symbolic(
        self,
        task_id: str,
        candidate_text: str,
        spec: Dict[str, Any],
    ) -> VerificationResult:
        """Deterministically verify a symbolic/arithmetic equation by direct substitution."""
        t0 = time.perf_counter()
        raw = self._extract_numeric_or_expr(candidate_text)
        sig = hashlib.sha256(
            re.sub(r"\s+", " ", candidate_text.strip()).encode("utf-8")
        ).hexdigest()[:16]

        kind = spec["kind"]
        if kind == "linear_equation":
            a, b, c, d = spec["a"], spec["b"], spec["c"], spec["d"]
            try:
                if _HAS_SYMPY:
                    val = sp.nsimplify(raw, rational=True)
                    lhs = sp.Rational(a) * val + sp.Rational(b)
                    rhs = sp.Rational(c) * val + sp.Rational(d)
                    ok = sp.simplify(lhs - rhs) == 0
                    norm_ans = str(val)
                else:
                    val_f = float(raw)
                    ok = abs((a * val_f + b) - (c * val_f + d)) < 1e-9
                    norm_ans = str(val_f)
            except Exception as exc:
                return VerificationResult(
                    task_id=task_id,
                    passed=False,
                    normalized_answer=raw,
                    canonical_signature=sig,
                    error_type="PARSE_ERROR",
                    error_message=str(exc),
                    runtime_ms=(time.perf_counter() - t0) * 1000.0,
                )
            return VerificationResult(
                task_id=task_id,
                passed=bool(ok),
                normalized_answer=norm_ans,
                canonical_signature=sig,
                error_type=None if ok else "WRONG_ANSWER",
                error_message="" if ok else f"Substitution failed for x={norm_ans}",
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if kind == "modular_congruence":
            a, b, m, r = spec["a"], spec["b"], spec["m"], spec["r"]
            try:
                x_val = int(raw.split("=")[-1].strip())
            except Exception as exc:
                return VerificationResult(
                    task_id=task_id,
                    passed=False,
                    normalized_answer=raw,
                    canonical_signature=sig,
                    error_type="PARSE_ERROR",
                    error_message=str(exc),
                    runtime_ms=(time.perf_counter() - t0) * 1000.0,
                )
            ok = (0 <= x_val < m) and ((a * x_val + b) % m == r)
            return VerificationResult(
                task_id=task_id,
                passed=ok,
                normalized_answer=str(x_val),
                canonical_signature=sig,
                error_type=None if ok else "WRONG_ANSWER",
                error_message="" if ok else f"Congruence failed for x={x_val}",
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if kind == "quadratic_root":
            p, q, r = spec["p"], spec["q"], spec["r"]
            try:
                if _HAS_SYMPY:
                    val = sp.nsimplify(raw, rational=True)
                    resid = sp.simplify(sp.Rational(p) * val**2 + sp.Rational(q) * val + sp.Rational(r))
                    ok = resid == 0
                    norm_ans = str(val)
                else:
                    val_f = float(raw)
                    ok = abs(p * val_f**2 + q * val_f + r) < 1e-9
                    norm_ans = str(val_f)
            except Exception as exc:
                return VerificationResult(
                    task_id=task_id,
                    passed=False,
                    normalized_answer=raw,
                    canonical_signature=sig,
                    error_type="PARSE_ERROR",
                    error_message=str(exc),
                    runtime_ms=(time.perf_counter() - t0) * 1000.0,
                )
            return VerificationResult(
                task_id=task_id,
                passed=bool(ok),
                normalized_answer=norm_ans,
                canonical_signature=sig,
                error_type=None if ok else "WRONG_ANSWER",
                error_message="" if ok else f"Root check failed for x={norm_ans}",
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )

        return VerificationResult(
            task_id=task_id,
            passed=False,
            normalized_answer=raw,
            canonical_signature=sig,
            error_type="UNKNOWN_SPEC",
            error_message=f"Unsupported symbolic kind: {kind}",
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def verify_algo_puzzle(
        self,
        task_id: str,
        candidate_text: str,
        spec: Dict[str, Any],
    ) -> VerificationResult:
        """Polynomial-time certificate verification for NP-verifiable puzzles."""
        t0 = time.perf_counter()
        raw = self._extract_numeric_or_expr(candidate_text)
        sig = hashlib.sha256(
            re.sub(r"\s+", " ", candidate_text.strip()).encode("utf-8")
        ).hexdigest()[:16]

        kind = spec["kind"]
        try:
            parsed = json.loads(raw)
        except Exception as exc:
            return VerificationResult(
                task_id=task_id,
                passed=False,
                normalized_answer=raw,
                canonical_signature=sig,
                error_type="PARSE_ERROR",
                error_message=f"Expected JSON list certificate: {exc}",
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if kind == "subset_sum":
            nums = spec["numbers"]
            target = spec["target"]
            if (
                not isinstance(parsed, list)
                or not all(isinstance(i, int) for i in parsed)
                or len(set(parsed)) != len(parsed)
                or any(i < 0 or i >= len(nums) for i in parsed)
            ):
                return VerificationResult(
                    task_id=task_id,
                    passed=False,
                    normalized_answer=json.dumps(parsed),
                    canonical_signature=sig,
                    error_type="INVALID_CERTIFICATE",
                    error_message="Indices must be distinct integers within bounds",
                    runtime_ms=(time.perf_counter() - t0) * 1000.0,
                )
            total = sum(nums[i] for i in parsed)
            ok = total == target
            return VerificationResult(
                task_id=task_id,
                passed=ok,
                normalized_answer=json.dumps(sorted(parsed)),
                canonical_signature=sig,
                error_type=None if ok else "WRONG_ANSWER",
                error_message="" if ok else f"Subset sum={total}, expected {target}",
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if kind == "graph_path":
            edges = {tuple(e[:2]): e[2] for e in spec["edges"]}
            start = spec["start"]
            goal = spec["goal"]
            max_cost = spec["max_cost"]
            if (
                not isinstance(parsed, list)
                or len(parsed) < 2
                or parsed[0] != start
                or parsed[-1] != goal
                or len(set(parsed)) != len(parsed)
            ):
                return VerificationResult(
                    task_id=task_id,
                    passed=False,
                    normalized_answer=json.dumps(parsed),
                    canonical_signature=sig,
                    error_type="INVALID_CERTIFICATE",
                    error_message="Path must be a simple path from start to goal",
                    runtime_ms=(time.perf_counter() - t0) * 1000.0,
                )
            cost = 0
            for u, v in zip(parsed[:-1], parsed[1:]):
                if (u, v) not in edges:
                    return VerificationResult(
                        task_id=task_id,
                        passed=False,
                        normalized_answer=json.dumps(parsed),
                        canonical_signature=sig,
                        error_type="INVALID_EDGE",
                        error_message=f"Edge ({u}, {v}) not in graph",
                        runtime_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                cost += edges[(u, v)]
            ok = cost <= max_cost
            return VerificationResult(
                task_id=task_id,
                passed=ok,
                normalized_answer=json.dumps(parsed),
                canonical_signature=sig,
                error_type=None if ok else "COST_EXCEEDED",
                error_message="" if ok else f"Path cost {cost} > max_cost {max_cost}",
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )

        return VerificationResult(
            task_id=task_id,
            passed=False,
            normalized_answer=raw,
            canonical_signature=sig,
            error_type="UNKNOWN_SPEC",
            error_message=f"Unsupported puzzle kind: {kind}",
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def verify(self, task: VerifiableTask, candidate_text: str) -> VerificationResult:
        """Dispatch deterministic verification according to task family."""
        if task.family == "symbolic":
            return self.verify_symbolic(task.task_id, candidate_text, task.verifier_spec)
        if task.family == "python_func":
            return self.verify_python_function(
                task.task_id,
                candidate_text,
                entry_point=task.verifier_spec["entry_point"],
                cases=task.verifier_spec["cases"],
            )
        if task.family == "algo_puzzle":
            return self.verify_algo_puzzle(task.task_id, candidate_text, task.verifier_spec)
        raise ValueError(f"Unknown task family: {task.family!r}")


# ---------------------------------------------------------------------------
# Parametric Self-Proposing Task Ladder & Closed-Loop Self-Play Engine
# ---------------------------------------------------------------------------


class ClosedLoopSelfPlayEngine:
    """Zero-label parametric task proposer + deterministic verifier + auto-escalation."""

    def __init__(
        self,
        initial_difficulty: int = 1,
        max_difficulty: int = 5,
        escalation_threshold: float = 0.75,
        timeout_sec: float = 1.0,
        max_steps: int = 50_000,
        seed: int = 42,
    ) -> None:
        if initial_difficulty < 1 or initial_difficulty > max_difficulty:
            raise ValueError("initial_difficulty must be in [1, max_difficulty].")
        self.difficulty = int(initial_difficulty)
        self.max_difficulty = int(max_difficulty)
        self.escalation_threshold = float(escalation_threshold)
        self.verifier = DeterministicSandboxVerifier(
            timeout_sec=timeout_sec, max_steps=max_steps
        )
        self._rng = random.Random(seed)
        self._task_counter = 0

    def _next_id(self, family: str) -> str:
        self._task_counter += 1
        return f"{family}_d{self.difficulty}_{self._task_counter:04d}"

    def _propose_symbolic(self, difficulty: int) -> VerifiableTask:
        scale = 3 + 4 * difficulty
        if difficulty == 1:
            x_true = self._rng.randint(-scale, scale)
            a = self._rng.randint(2, 2 + 2 * difficulty)
            c = self._rng.randint(1, a - 1)
            b = self._rng.randint(-scale, scale)
            d = (a - c) * x_true + b
            prompt = (
                f"Solve for x: {a}*x + ({b}) = {c}*x + ({d}). "
                "Output your final answer as `ANSWER: <number>`."
            )
            return VerifiableTask(
                task_id=self._next_id("symbolic"),
                family="symbolic",
                difficulty=difficulty,
                prompt=prompt,
                verifier_spec={"kind": "linear_equation", "a": a, "b": b, "c": c, "d": d},
            )

        if difficulty == 2:
            primes = [7, 11, 13, 17, 19, 23, 29]
            m = self._rng.choice(primes)
            a = self._rng.randint(2, m - 1)
            b = self._rng.randint(0, m - 1)
            x_true = self._rng.randint(0, m - 1)
            r = (a * x_true + b) % m
            prompt = (
                f"Find the unique integer x in [0, {m - 1}] satisfying "
                f"({a}*x + {b}) mod {m} = {r}. Output `ANSWER: <integer>`."
            )
            return VerifiableTask(
                task_id=self._next_id("symbolic"),
                family="symbolic",
                difficulty=difficulty,
                prompt=prompt,
                verifier_spec={"kind": "modular_congruence", "a": a, "b": b, "m": m, "r": r},
            )

        r1 = self._rng.randint(-scale, scale)
        r2 = self._rng.randint(-scale, scale)
        p = self._rng.randint(1, difficulty)
        q = -p * (r1 + r2)
        r = p * r1 * r2
        prompt = (
            f"Find any real root x of the quadratic equation "
            f"{p}*x^2 + ({q})*x + ({r}) = 0. Output `ANSWER: <number>`."
        )
        return VerifiableTask(
            task_id=self._next_id("symbolic"),
            family="symbolic",
            difficulty=difficulty,
            prompt=prompt,
            verifier_spec={"kind": "quadratic_root", "p": p, "q": q, "r": r},
        )

    def _propose_python_func(self, difficulty: int) -> VerifiableTask:
        mod = self._rng.choice([97, 101, 1009, 10007])
        if difficulty <= 2:
            k_pow = difficulty + 1
            cases = []
            for _ in range(4):
                n = self._rng.randint(2, 6 + 3 * difficulty)
                expected = sum(pow(i, k_pow, mod) for i in range(1, n + 1)) % mod
                cases.append({"args": [n], "expected": expected})
            prompt = (
                f"Write a Python function `def solve(n):` that returns "
                f"(sum_{{i=1..n}} i^{k_pow}) mod {mod}."
            )
            return VerifiableTask(
                task_id=self._next_id("python_func"),
                family="python_func",
                difficulty=difficulty,
                prompt=prompt,
                verifier_spec={"entry_point": "solve", "cases": cases},
                metadata={"k_pow": k_pow, "mod": mod},
            )

        c1 = self._rng.randint(1, 5)
        c2 = self._rng.randint(1, 5)
        a0, a1 = 1, 2
        cases = []
        for _ in range(4):
            n = self._rng.randint(3, 8 + 2 * difficulty)
            x, y = a0, a1
            for _step in range(n):
                x, y = y, (c1 * y + c2 * x) % mod
            cases.append({"args": [n], "expected": x})
        prompt = (
            f"Write a Python function `def solve(n):` returning a_n where "
            f"a_0={a0}, a_1={a1}, and a_k = ({c1}*a_{{k-1}} + {c2}*a_{{k-2}}) % {mod}."
        )
        return VerifiableTask(
            task_id=self._next_id("python_func"),
            family="python_func",
            difficulty=difficulty,
            prompt=prompt,
            verifier_spec={"entry_point": "solve", "cases": cases},
            metadata={"c1": c1, "c2": c2, "mod": mod},
        )

    def _propose_algo_puzzle(self, difficulty: int) -> VerifiableTask:
        n_items = 4 + 2 * difficulty
        nums = [self._rng.randint(1, 10 * difficulty) for _ in range(n_items)]
        chosen_k = self._rng.randint(2, max(2, n_items // 2))
        chosen_idx = sorted(self._rng.sample(range(n_items), chosen_k))
        target = sum(nums[i] for i in chosen_idx)
        prompt = (
            f"Given numbers = {nums} and target = {target}, return a JSON list of "
            "distinct 0-based indices whose values sum to target. "
            "Output `ANSWER: [i1, i2, ...]`."
        )
        return VerifiableTask(
            task_id=self._next_id("algo_puzzle"),
            family="algo_puzzle",
            difficulty=difficulty,
            prompt=prompt,
            verifier_spec={"kind": "subset_sum", "numbers": nums, "target": target},
        )

    def propose_tasks(
        self,
        n_tasks: int,
        families: Sequence[TaskFamily] = ("symbolic", "python_func", "algo_puzzle"),
        difficulty: Optional[int] = None,
    ) -> List[VerifiableTask]:
        """Propose a batch of self-verifiable tasks at the active difficulty tier."""
        diff = self.difficulty if difficulty is None else int(difficulty)
        tasks: List[VerifiableTask] = []
        for i in range(n_tasks):
            fam = families[i % len(families)]
            if fam == "symbolic":
                tasks.append(self._propose_symbolic(diff))
            elif fam == "python_func":
                tasks.append(self._propose_python_func(diff))
            elif fam == "algo_puzzle":
                tasks.append(self._propose_algo_puzzle(diff))
            else:
                raise ValueError(f"Unknown family: {fam!r}")
        return tasks

    @staticmethod
    def _entropy_and_uniqueness(signature_groups: Sequence[Sequence[str]]) -> Tuple[float, float]:
        """Compute mean unique ratio and normalized Shannon entropy across tasks."""
        if not signature_groups:
            return 0.0, 0.0
        uniq_ratios: List[float] = []
        norm_entropies: List[float] = []
        for grp in signature_groups:
            k = len(grp)
            if k == 0:
                uniq_ratios.append(0.0)
                norm_entropies.append(0.0)
                continue
            counts: Dict[str, int] = {}
            for s in grp:
                counts[s] = counts.get(s, 0) + 1
            uniq_ratios.append(len(counts) / float(k))
            if k == 1:
                norm_entropies.append(1.0)
            else:
                ent = -sum((c / k) * math.log(c / k) for c in counts.values())
                norm_entropies.append(ent / math.log(k))
        return float(sum(uniq_ratios) / len(uniq_ratios)), float(
            sum(norm_entropies) / len(norm_entropies)
        )

    def run_self_play_round(
        self,
        generator_fn: Callable[[VerifiableTask, int], Sequence[str]],
        n_tasks: int = 6,
        k_samples: int = 4,
        families: Sequence[TaskFamily] = ("symbolic", "python_func", "algo_puzzle"),
        auto_escalate: bool = True,
        goldilocks_band: Optional[Tuple[float, float]] = None,
    ) -> SelfPlayRoundResult:
        """Execute one zero-label Pass@K self-play round with deterministic verification."""
        diff_before = self.difficulty
        tasks = self.propose_tasks(n_tasks=n_tasks, families=families, difficulty=diff_before)

        all_results: List[List[VerificationResult]] = []
        all_signatures: List[List[str]] = []
        verified_traces: List[VerifiedTrace] = []
        goldilocks_traces: List[VerifiedTrace] = []

        pass1_hits = 0
        passk_hits = 0

        for task in tasks:
            candidates = list(generator_fn(task, k_samples))
            task_results: List[VerificationResult] = []
            task_sigs: List[str] = []
            seen_verified_sigs = set()
            task_verified: List[VerifiedTrace] = []

            for cand in candidates:
                res = self.verifier.verify(task, cand)
                task_results.append(res)
                task_sigs.append(res.canonical_signature)
                if res.passed and res.canonical_signature not in seen_verified_sigs:
                    seen_verified_sigs.add(res.canonical_signature)
                    trace = VerifiedTrace(
                        task_id=task.task_id,
                        family=task.family,
                        difficulty=task.difficulty,
                        prompt=task.prompt,
                        completion=cand,
                        canonical_signature=res.canonical_signature,
                    )
                    task_verified.append(trace)
                    verified_traces.append(trace)

            if goldilocks_band is not None and task_results:
                p_low, p_high = goldilocks_band
                p_hat = sum(1 for r in task_results if r.passed) / float(len(task_results))
                if p_low <= p_hat <= p_high:
                    goldilocks_traces.extend(task_verified)

            if task_results and task_results[0].passed:
                pass1_hits += 1
            if any(r.passed for r in task_results):
                passk_hits += 1

            all_results.append(task_results)
            all_signatures.append(task_sigs)

        pass_at_1 = pass1_hits / float(max(n_tasks, 1))
        pass_at_k = passk_hits / float(max(n_tasks, 1))
        uniq_ratio, sol_entropy = self._entropy_and_uniqueness(all_signatures)

        escalated = False
        if (
            auto_escalate
            and pass_at_k >= self.escalation_threshold
            and self.difficulty < self.max_difficulty
        ):
            self.difficulty += 1
            escalated = True

        return SelfPlayRoundResult(
            difficulty_before=diff_before,
            difficulty_after=self.difficulty,
            escalated=escalated,
            n_tasks=n_tasks,
            k_samples=k_samples,
            pass_at_1=pass_at_1,
            pass_at_k=pass_at_k,
            unique_solution_ratio=uniq_ratio,
            solution_entropy=sol_entropy,
            verified_traces=(goldilocks_traces if (goldilocks_band is not None and goldilocks_traces) else verified_traces),
            candidate_signatures=all_signatures,
            results=all_results,
        )
