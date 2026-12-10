"""NS-RSI: Null-Space Recursive Self-Improvement for Dense, Sparse MoE, and Local LLMs.

v0.4 ("Local Daemon") adds a production-grade consumer-PC Local RSI Daemon on top of
v0.3's Apex engine:
  - ShadowAdapterManager & LocalRSIDaemon (dual-buffer LoRA_live / LoRA_shadow <5ms hot-swap)
  - PowerSafeCheckpointManager & CheckpointRecord (atomic fsync + SHA-256 + ring-buffer quota)
  - FailureMemory, compute_contrastive_failure_loss & MetaRSIEvolver (contrastive rollback + Immutable Kernel)
  - ResourceGovernor (idle-grace, GPU thermal throttle, VRAM headroom)
  - Zero-dependency OpenAI-compatible HTTP server (`create_http_server`, CLI `ns-rsi-serve`)

Fully backward-compatible with v0.1 (`NullSpaceProjector`, `GatedRollbackController`,
`NSDenseRSIRunner`, `NSMoERSIRunner`), v0.2 (`NSRSIv2Engine`), and v0.3 (`DynamicSpectralBudget`,
`AnchorKLRegularizer`, `VerificationAdvantageWeighter`).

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
from ns_rsi.v2_engine import (
    GenerationStepReport,
    NSRSIv2Engine,
    append_jsonl,
    atomic_write_json,
)
from ns_rsi.checkpoint_manager import (
    CheckpointRecord,
    PowerSafeCheckpointManager,
)
from ns_rsi.failure_memory import (
    FailureEpisode,
    FailureMemory,
    MetaRSIEvolver,
    RSIStrategy,
    SecurityError,
    compute_contrastive_failure_loss,
)
from ns_rsi.resource_governor import (
    GovernorDecision,
    ResourceGovernor,
    query_nvidia_gpu_stats,
)
from ns_rsi.local_daemon import (
    DEFAULT_IMMUTABLE_KERNEL,
    BaseLocalBackend,
    DemoCPUBackend,
    HFLoRABackend,
    LocalRSIDaemon,
    RSICycleReport,
    ShadowAdapterManager,
    ShadowEvalMetrics,
    create_http_server,
)

from ns_rsi.gguf_export import (
    export_lora_to_gguf,
    inspect_gguf_file,
    map_peft_key_to_gguf,
    write_ollama_modelfile,
)

__version__ = "0.5.0"

__all__ = [
    "__version__",
    "NSRSIv2Engine",
    "GenerationStepReport",
    "atomic_write_json",
    "append_jsonl",
    # v0.4 Local Daemon exports
    "CheckpointRecord",
    "PowerSafeCheckpointManager",
    "FailureEpisode",
    "FailureMemory",
    "RSIStrategy",
    "MetaRSIEvolver",
    "SecurityError",
    "compute_contrastive_failure_loss",
    "GovernorDecision",
    "ResourceGovernor",
    "query_nvidia_gpu_stats",
    "DEFAULT_IMMUTABLE_KERNEL",
    "BaseLocalBackend",
    "DemoCPUBackend",
    "HFLoRABackend",
    "ShadowEvalMetrics",
    "RSICycleReport",
    "ShadowAdapterManager",
    "LocalRSIDaemon",
    "create_http_server",
    # v0.5 GGUF / Ollama exports
    "export_lora_to_gguf",
    "inspect_gguf_file",
    "map_peft_key_to_gguf",
    "write_ollama_modelfile",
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
