"""NS-RSI: Null-Space Recursive Self-Improvement for Dense, Sparse MoE, and Local LLMs.

v0.7.1 ("Frontier Consumer-GPU Self-Distillation, SLR-Merge & MTP Alignment") adds
five verified 2026 research engines designed for pure standalone GGUF + universal
`.lora.gguf` post-training on 1x-2x consumer GPUs:
  - Verified On-Policy Self-Distillation (`ns_rsi/self_distill.py`): OASIS shortest
    verified scaffold (`arXiv:2609.37915`), DCE co-evolving zero-extra-VRAM teacher +
    SRCL concise rewrites (`arXiv:2609.30652`), VOPD Rao-Blackwellized verifier
    distillation (`arXiv:2611.30325`), and explicit guard against unverified forward-KL
    collapse (`arXiv:2611.38946`).
  - SLR-Merge Activation-Space Gram LoRA Merger (`ns_rsi/slr_merge.py` + `ns-rsi-merge`):
    Gradient-free activation-space QR-SVD merging (`arXiv:2612.16644`) with float64
    null-space retention projection (`arXiv:2511.11051`) and native GGUF v3 I/O.
  - Soft-MTP & Two-Stage Frozen-Backbone MTP Drafter Alignment (`ns_rsi/mtp_align.py`):
    1-line straight-through KL gradient recovery (`arXiv:2610.38331`) and frozen-backbone
    MTP alignment (`arXiv:2611.25813`, `arXiv:2610.00888`) protecting speculative speed.
  - MoE-Sieve Routing-Guided Hot-Expert Profiler (`ns_rsi/moe_sieve.py`, `arXiv:2603.24044`)
    with explicit `gguf_trunk_only=True` safeguard for 3D-packed consumer GGUFs.
  - R^3-LoRA Continual Rank-1 Direction Budget Manager (`ns_rsi/r3_budget.py`,
    `arXiv:2612.15207`) for unbounded continual cycles without plasticity death.

Fully backward-compatible with v0.1-v0.6 (`NullSpaceProjector`, `NSRSIv2Engine`,
`LocalRSIDaemon`, `export_lora_to_gguf`, `NullSpaceWSPCompiler`).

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
    read_gguf_lora_tensors,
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
from ns_rsi.self_distill import (
    DynamicCoEvolutionTeacher,
    OASISDCEDistiller,
    RolloutCandidate,
    ScaffoldSelection,
    SelfDistillConfig,
    compute_clipped_kl_loss,
    compute_srcl_concise_loss,
    compute_vopd_loss,
    format_privileged_teacher_prompt,
    select_oasis_shortest_verified_scaffold,
)
from ns_rsi.slr_merge import (
    SLRMergeReport,
    collect_layer_input_grams,
    slr_merge_adapters,
    slr_merge_gguf_files,
    slr_merge_layer_pair,
)
from ns_rsi.mtp_align import (
    DEFAULT_MTP_NAME_PATTERNS,
    MTPAcceptanceMetrics,
    MTPAlignConfig,
    TwoStageMTPAligner,
    compute_expected_block_efficiency,
    compute_soft_mtp_loss,
    freeze_backbone_unfreeze_mtp,
    measure_mtp_acceptance_rate,
    soft_mtp_ce_gradient_hook,
)
from ns_rsi.moe_sieve import (
    LayerRoutingStats,
    MoESieveProfile,
    MoESieveProfiler,
    build_moe_sieve_target_regex,
    select_hot_experts_from_counts,
)
from ns_rsi.r3_budget import (
    R3AllocationPlan,
    R3LoRABudgetManager,
    RankDirectionSlot,
)

from ns_rsi.sens_loop import (
    DivergenceScore,
    GeodesicProjectionReport,
    PoolSelectionResult,
    SENSCandidate,
    SENSConfig,
    SENSDualBranchController,
    SENSRoundReport,
    calibrate_delta_ref,
    compute_e_geodesic_projection,
    compute_support_aware_divergence,
    compute_support_aware_divergence_topk,
    normalize_task_skeleton,
    select_pool_a_opd,
    select_pool_b_rl,
)
from ns_rsi.msp_gate import (
    DEFAULT_IGNORED_HOOK_PREFIXES,
    AbstentionQueryRecord,
    ColdReplayReceipt,
    ColdReplayVerifier,
    GroupCVFold,
    GroupCVGateResult,
    HookSafeDiffReport,
    MSPSplitScorecard,
    RepairRegime,
    StructuralSnapshot,
    audit_structural_diff,
    build_group_cv_folds,
    evaluate_group_cv_gate,
    evaluate_msp_split_scorecard,
    snapshot_dict_weights,
    snapshot_torch_module,
)

__version__ = "0.8.0"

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
    "read_gguf_lora_tensors",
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
    # v0.7.0 Frontier Consumer-GPU Modules
    "RolloutCandidate",
    "ScaffoldSelection",
    "SelfDistillConfig",
    "select_oasis_shortest_verified_scaffold",
    "format_privileged_teacher_prompt",
    "compute_clipped_kl_loss",
    "compute_vopd_loss",
    "compute_srcl_concise_loss",
    "DynamicCoEvolutionTeacher",
    "OASISDCEDistiller",
    "SLRMergeReport",
    "slr_merge_layer_pair",
    "slr_merge_adapters",
    "collect_layer_input_grams",
    "slr_merge_gguf_files",
    "DEFAULT_MTP_NAME_PATTERNS",
    "MTPAlignConfig",
    "MTPAcceptanceMetrics",
    "compute_soft_mtp_loss",
    "soft_mtp_ce_gradient_hook",
    "freeze_backbone_unfreeze_mtp",
    "compute_expected_block_efficiency",
    "measure_mtp_acceptance_rate",
    "TwoStageMTPAligner",
    "LayerRoutingStats",
    "MoESieveProfile",
    "select_hot_experts_from_counts",
    "build_moe_sieve_target_regex",
    "MoESieveProfiler",
    "RankDirectionSlot",
    "R3AllocationPlan",
    "R3LoRABudgetManager",
    # v0.8.0 SENS Dual-Branch Self-Evolution & MSP Cold-Replay Gate
    "SENSConfig",
    "DivergenceScore",
    "SENSCandidate",
    "PoolSelectionResult",
    "GeodesicProjectionReport",
    "SENSRoundReport",
    "normalize_task_skeleton",
    "calibrate_delta_ref",
    "compute_support_aware_divergence",
    "compute_support_aware_divergence_topk",
    "select_pool_a_opd",
    "select_pool_b_rl",
    "compute_e_geodesic_projection",
    "SENSDualBranchController",
    "RepairRegime",
    "DEFAULT_IGNORED_HOOK_PREFIXES",
    "GroupCVFold",
    "GroupCVGateResult",
    "AbstentionQueryRecord",
    "MSPSplitScorecard",
    "StructuralSnapshot",
    "HookSafeDiffReport",
    "ColdReplayReceipt",
    "build_group_cv_folds",
    "evaluate_group_cv_gate",
    "evaluate_msp_split_scorecard",
    "snapshot_dict_weights",
    "snapshot_torch_module",
    "audit_structural_diff",
    "ColdReplayVerifier",
]
