"""NS-RSI: Null-Space Recursive Self-Improvement for Dense and Sparse MoE LLMs.

v0.3 ("Apex") adds Dual-Space Invariance, Spectral-Entropy Dynamic Rank Allocation,
and GRPO-Lite Verification Advantage Weighting on top of v0.2's closed-loop engine:
  - DynamicSpectralBudget & compute_effective_rank (Roy-Vetterli layer rank allocator)
  - AnchorKLRegularizer (CPU-stored top-K Gen-0 Forward-KL trust region)
  - VerificationAdvantageWeighter (GRPO-Lite inverse-difficulty x diversity weighting)
  - FrequentDirectionsNullSpace & FrequentDirectionsHookManager (online FD sketch)
  - ClosedLoopSelfPlayEngine & DeterministicSandboxVerifier (zero-label Pass@K)
  - TriGateRSIController (Retention + Skill + Anti-Collapse Diversity gates)

Fully backward-compatible with v0.1 (`NullSpaceProjector`, `GatedRollbackController`,
`NSDenseRSIRunner`, `NSMoERSIRunner`) and v0.2 (`NSRSIv2Engine`).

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
from ns_rsi.spectral_budget import (
    DynamicSpectralBudget,
    LayerSpectralProfile,
    compute_effective_rank,
)
from ns_rsi.dual_space_regularizer import (
    AnchorKLRegularizer,
    AnchorLogitSnapshot,
    VerificationAdvantageWeighter,
    WeightedTrace,
)
from .v2_engine import (
    GenerationStepReport,
    NSRSIv2Engine,
    append_jsonl,
    atomic_write_json,
)

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "NSRSIv2Engine",
    "GenerationStepReport",
    "atomic_write_json",
    "append_jsonl",
    # v0.3 exports
    "DynamicSpectralBudget",
    "LayerSpectralProfile",
    "compute_effective_rank",
    "AnchorKLRegularizer",
    "AnchorLogitSnapshot",
    "VerificationAdvantageWeighter",
    "WeightedTrace",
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
