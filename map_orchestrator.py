"""
Backward-compatible thin facade for the Autonomous MAP Orchestrator (`orchestration/*`).

All core orchestration logic now lives in cohesive, strictly typed modules under
`orchestration/`:
- `orchestration.configs`: `FormulationConfig`, `AnalysisConfig`, `BOConfig`, `CampaignConfig`
- `orchestration.discovery_fallback`: Phase 1 literature extraction loop & curated RDKit fallback
- `orchestration.batch_evaluator`: Cycler file matching, provenance hashing, & batch Phase 3 evaluation
- `orchestration.snapshots`: Portable wet-lab campaign snapshot I/O & locked constraint helpers
- `orchestration.campaign`: Lifecycle helpers & headless `sync_custom_formulation_pipeline`
- `orchestration.orchestrator`: `MAPOrchestrator` composing all phases
- `orchestration.scoring`: Canonical multi-technique scoring, Pareto frontier, & hypervolume
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

from models import CandidateMolecule, ExtractedAdditive, ExtractionResult
from optimization.concentration_anchor import (
    resolve_formulation_inputs as resolve_formulation_inputs,
)
from optimization.synthetic_oracle import (
    create_benchmark_cycler_file as create_benchmark_cycler_file,
)
from orchestration.batch_evaluator import (
    SUPPORTED_CYCLER_EXTENSIONS as SUPPORTED_CYCLER_EXTENSIONS,
    _list_supported_cycler_files as _list_supported_cycler_files,
    _resolve_cycler_file_for_vial as _resolve_cycler_file_for_vial,
    _sha256_file as _sha256_file,
    _token_matches_stem as _token_matches_stem,
    emit_progress as _emit_progress,
)
from orchestration.campaign import (
    compute_campaign_pareto_hypervolume as _compute_campaign_pareto_hypervolume,
    sync_custom_formulation_pipeline as sync_custom_formulation_pipeline,
)
from orchestration.configs import (
    DEFAULT_DOE_SAMPLES as DEFAULT_DOE_SAMPLES,
    AnalysisConfig as AnalysisConfig,
    BOConfig as BOConfig,
    CampaignConfig as CampaignConfig,
    FormulationConfig as FormulationConfig,
    ProgressCallback as ProgressCallback,
)
from orchestration.orchestrator import MAPOrchestrator as MAPOrchestrator
from orchestration.scoring import (
    compute_cell_performance_score as compute_cell_performance_score,
)
from orchestration.snapshots import (
    _build_locked_constraints as _build_locked_constraints,
    _extract_temperature_range_from_plan as _extract_temperature_range_from_plan,
    _next_sample_index as _next_sample_index,
    _slugify_token as _slugify_token,
)


def _resolve_formulation_inputs(
    extraction: Union[ExtractionResult, CandidateMolecule, ExtractedAdditive, Dict[str, Any]],
    *,
    published_conc_override: Optional[float] = None,
    published_unit_override: Optional[str] = None,
    parent_electrolyte_override: Optional[str] = None,
    additive_name_override: Optional[str] = None,
    smiles_override: Optional[str] = None,
    candidate_index: Optional[int] = None,
    esol_logs_override: Optional[float] = None,
    fallback_conc_mM: float = 15.0,
    lang: str = "en",
) -> Dict[str, Any]:
    """Delegate Phase 1 -> Phase 2 formulation input & unit resolution to `optimization.concentration_anchor`."""
    return resolve_formulation_inputs(
        extraction=extraction,
        published_conc_override=published_conc_override,
        published_unit_override=published_unit_override,
        parent_electrolyte_override=parent_electrolyte_override,
        additive_name_override=additive_name_override,
        smiles_override=smiles_override,
        candidate_index=candidate_index,
        esol_logs_override=esol_logs_override,
        fallback_conc_mM=fallback_conc_mM,
        lang=lang,
    )


__all__ = [
    "AnalysisConfig",
    "BOConfig",
    "CampaignConfig",
    "DEFAULT_DOE_SAMPLES",
    "FormulationConfig",
    "MAPOrchestrator",
    "ProgressCallback",
    "SUPPORTED_CYCLER_EXTENSIONS",
    "_build_locked_constraints",
    "_compute_campaign_pareto_hypervolume",
    "_emit_progress",
    "_extract_temperature_range_from_plan",
    "_list_supported_cycler_files",
    "_next_sample_index",
    "_resolve_cycler_file_for_vial",
    "_resolve_formulation_inputs",
    "_sha256_file",
    "_slugify_token",
    "_token_matches_stem",
    "compute_cell_performance_score",
    "create_benchmark_cycler_file",
    "resolve_formulation_inputs",
    "sync_custom_formulation_pipeline",
]
