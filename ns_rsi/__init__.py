"""NS-RSI: Null-Space Recursive Self-Improvement for Dense and Sparse MoE LLMs.

v0.2 adds true closed-loop, zero-external-label, inference-time self-rewriting:
  - FrequentDirectionsNullSpace & FrequentDirectionsHookManager (online FD sketch)
  - ClosedLoopSelfPlayEngine & DeterministicSandboxVerifier (zero-label Pass@K)
  - TriGateRSIController (Retention + Skill + Anti-Collapse Diversity gates)

Fully backward-compatible with v0.1 (`NullSpaceProjector`, `GatedRollbackController`,
`NSDenseRSIRunner`, `NSMoERSIRunner`).

Author: Shlok Bendkule (l4rp7)
ORCID: https://orcid.org/0009-0004-8376-4387
Portfolio: https://l4rp7.github.io/
License: MIT
"""

from ns_rsi.nullspace import (
    GatedRollbackController,
    NullSpaceProjector,
    RetentionMetrics,
    StepDecision,
)
from ns_rsi.moe_rsi import (
    MicroLoopedMoE,
    MoERSIConfig,
    NSMoERSIRunner,
    RouterAwareExpertProjector,
)
from ns_rsi.dense_rsi import (
    DenseNullSpaceHookManager,
    DenseRSIConfig,
    NSDenseRSIRunner,
)
from ns_rsi.fd_nullspace import (
    FoldRecord,
    FrequentDirectionsHookManager,
    FrequentDirectionsNullSpace,
)
from ns_rsi.closed_loop_verifier import (
    ClosedLoopSelfPlayEngine,
    DeterministicSandboxVerifier,
    SelfPlayRoundResult,
    VerifiableTask,
    VerificationResult,
    VerifiedTrace,
)
from ns_rsi.tri_gate_controller import (
    TriGateDecision,
    TriGateMetrics,
    TriGateRSIController,
    compute_diversity_metrics,
    reset_optimizer_state,
    restore_model_state,
    snapshot_model_state,
)

__version__ = "0.2.0"


from .v2_engine import (
    GenerationStepReport,
    NSRSIv2Engine,
    append_jsonl,
    atomic_write_json,
)

__all__ = [
    "NSRSIv2Engine",
    "GenerationStepReport",
    "atomic_write_json",
    "append_jsonl",
    # v0.1 exports (backward-compatible)
    "NullSpaceProjector",
    "GatedRollbackController",
    "RetentionMetrics",
    "StepDecision",
    "MoERSIConfig",
    "RouterAwareExpertProjector",
    "MicroLoopedMoE",
    "NSMoERSIRunner",
    "DenseRSIConfig",
    "DenseNullSpaceHookManager",
    "NSDenseRSIRunner",
    # v0.2 exports
    "FoldRecord",
    "FrequentDirectionsNullSpace",
    "FrequentDirectionsHookManager",
    "VerifiableTask",
    "VerificationResult",
    "VerifiedTrace",
    "SelfPlayRoundResult",
    "DeterministicSandboxVerifier",
    "ClosedLoopSelfPlayEngine",
    "TriGateMetrics",
    "TriGateDecision",
    "TriGateRSIController",
    "compute_diversity_metrics",
    "snapshot_model_state",
    "restore_model_state",
    "reset_optimizer_state",
]
