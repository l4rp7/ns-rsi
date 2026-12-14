"""NS-RSI: Null-Space Recursive Self-Improvement for Dense, Sparse MoE, and Local LLMs.

v0.6 ("Null-Space Weight Space Programming") integrates closed-form orthogonal
Weight Space Programming (`ns_rsi/wsp.py`) directly into NS-RSI:
  - `NullSpaceWSPCompiler` & `CompiledWSPBank` (sequential QR-orthogonal multi-specialist
    compilation sharing Frequent-Directions `U_ret` with `<1e-6` retention & cross-skill leak)
  - Composable Weight-Space Skill Algebra (`+a +b -c`, signed `lora_B` suppression/unlearning)
  - `WSPCircuitAtlas` & `compute_cidx_layer_weights` (`.cidx` sensitivity + MTP/nextn/router guards)
  - `fold_wsp_into_fd_nullspace`, `warm_start_peft_lora`, `select_best_alpha`, portable `.npz`
    pre-calibrated anchor packs, atomic GGUF v3 LoRA export, and CLI `ns-rsi-wsp`

Fully backward-compatible with v0.1 (`NullSpaceProjector`, `GatedRollbackController`,
`NSDenseRSIRunner`, `NSMoERSIRunner`), v0.2 (`NSRSIv2Engine`), v0.3 (`DynamicSpectralBudget`,
`AnchorKLRegularizer`, `VerificationAdvantageWeighter`), v0.4 (`LocalRSIDaemon`,
`ShadowAdapterManager`, `PowerSafeCheckpointManager`, `FailureMemory`, `ResourceGovernor`),
and v0.5 (`export_lora_to_gguf`, `write_ollama_modelfile`).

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
from ns_rsi.wsp import (
    AlphaSweepCandidate,
    AlphaTournamentResult,
    CompiledWSPBank,
    NullSpaceWSPCompiler,
    SpecialistSubspace,
    WSPCircuitAtlas,
    WSPTrunkTensor,
    compute_cidx_layer_weights,
    compute_retention_basis,
    fold_wsp_into_fd_nullspace,
    is_safe_trunk_tensor,
    project_lora_weights_to_nullspace,
    project_orthogonal,
    select_best_alpha,
    warm_start_peft_lora,
)

__version__ = "0.6.1"

__all__ = [
    "__version__",
    "NSRSIv2Engine",
    "GenerationStepReport",
    "atomic_write_json",
    "append_jsonl",
    "AlphaSweepCandidate",
    "AlphaTournamentResult",
    "CompiledWSPBank",
    "NullSpaceWSPCompiler",
    "SpecialistSubspace",
    "WSPCircuitAtlas",
    "WSPTrunkTensor",
    "compute_cidx_layer_weights",
    "compute_retention_basis",
    "fold_wsp_into_fd_nullspace",
    "is_safe_trunk_tensor",
    "project_lora_weights_to_nullspace",
    "project_orthogonal",
    "select_best_alpha",
    "warm_start_peft_lora",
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
    "export_lora_to_gguf",
    "inspect_gguf_file",
    "map_peft_key_to_gguf",
    "write_ollama_modelfile",
    "DynamicSpectralBudget",
    "LayerSpectralProfile",
    "compute_effective_rank",
    "AnchorKLRegularizer",
    "AnchorLogitSnapshot",
    "VerificationAdvantageWeighter",
    "WeightedTrace",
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
