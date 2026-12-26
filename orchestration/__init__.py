"""Orchestration subpackage for the Zinc-Ion Battery Materials Acceleration Platform (MAP)."""

from orchestration.scoring import (
    SymmetricFailureState,
    compute_cell_performance_score,
    compute_observation_score,
    compute_observations_hypervolume,
    compute_pareto_frontier_cells,
    compute_pareto_indices,
    compute_pareto_observation_ids,
    extract_pareto_vector,
    extract_symmetric_failure_state,
    infer_observation_profile,
    normalize_profile_name,
    resolve_active_symmetric_metric,
    resolve_full_cell_ee,
    score_observation,
)
from orchestration.observation_builder import (
    ReportObservationFields,
    build_observation_from_cell_result,
    extract_report_observation_fields,
)
from orchestration.configs import (
    DEFAULT_DOE_SAMPLES,
    AnalysisConfig,
    BOConfig,
    CampaignConfig,
    FormulationConfig,
    ProgressCallback,
    resolve_objectives,
)
from orchestration.snapshots import (
    export_campaign_snapshot,
    import_campaign_snapshot,
)
from orchestration.batch_evaluator import (
    SUPPORTED_CYCLER_EXTENSIONS,
    emit_progress,
    evaluate_batch,
)
from orchestration.discovery_fallback import (
    build_curated_fallback_extraction,
    run_discovery_phase,
)
from orchestration.campaign import (
    compute_campaign_pareto_hypervolume,
    sync_custom_formulation_pipeline,
)
from orchestration.orchestrator import MAPOrchestrator

__all__ = [
    "AnalysisConfig",
    "BOConfig",
    "CampaignConfig",
    "DEFAULT_DOE_SAMPLES",
    "FormulationConfig",
    "MAPOrchestrator",
    "ProgressCallback",
    "ReportObservationFields",
    "SUPPORTED_CYCLER_EXTENSIONS",
    "SymmetricFailureState",
    "build_curated_fallback_extraction",
    "build_observation_from_cell_result",
    "compute_campaign_pareto_hypervolume",
    "compute_cell_performance_score",
    "compute_observation_score",
    "compute_observations_hypervolume",
    "compute_pareto_frontier_cells",
    "compute_pareto_indices",
    "compute_pareto_observation_ids",
    "emit_progress",
    "evaluate_batch",
    "export_campaign_snapshot",
    "extract_pareto_vector",
    "extract_report_observation_fields",
    "extract_symmetric_failure_state",
    "import_campaign_snapshot",
    "infer_observation_profile",
    "normalize_profile_name",
    "resolve_active_symmetric_metric",
    "resolve_full_cell_ee",
    "resolve_objectives",
    "run_discovery_phase",
    "score_observation",
    "sync_custom_formulation_pipeline",
]
