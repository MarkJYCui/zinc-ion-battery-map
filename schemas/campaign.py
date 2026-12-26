"""End-to-end campaign schemas: formulated cell results, campaign dossiers, and wet-lab snapshots."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, SerializationInfo, field_serializer, model_validator

from schemas.common import _DictCompatModel
from schemas.electrochemistry import ElectrochemicalAnalysisReport
from schemas.formulation import (
    ConcentrationAnchor,
    DispensingSchedule,
    DoEPlan,
    FormulationConstraints,
    OptimizationObservation,
    RoboticVial,
)


class FormulatedCellResult(BaseModel):
    sample_id: str
    vial_id: str
    point_type: str = "center"
    rack_format: str = "24-vial rack"
    row: Optional[str] = None
    col: Optional[int] = None
    slot: int = Field(default=1, ge=1)
    aspiration_rate_ul_s: float = Field(default=50.0, gt=0.0, allow_inf_nan=False)
    dispense_rate_ul_s: float = Field(default=50.0, gt=0.0, allow_inf_nan=False)
    additive_conc_mM: float = Field(ge=0.0, allow_inf_nan=False)
    salt_conc_M: float = Field(ge=0.0, allow_inf_nan=False)
    target_volume_uL: Optional[float] = Field(default=None, gt=0.0, allow_inf_nan=False)
    temperature_C: Optional[float] = Field(default=None, allow_inf_nan=False)
    analysis_report: Optional[ElectrochemicalAnalysisReport] = None
    performance_score: Optional[float] = Field(default=None, allow_inf_nan=False)
    is_pareto_optimal: bool = False
    status: str = "pending_cycling"
    data_origin: Optional[str] = Field(
        default=None,
        description="Provenance tag ('experimental_file', 'synthetic_oracle', 'wet_lab', 'pending', etc.)",
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)
    iteration_round: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _sync_data_origin(self) -> FormulatedCellResult:
        if self.data_origin is None and isinstance(self.metadata, dict):
            meta_origin = self.metadata.get("data_origin")
            if meta_origin:
                self.data_origin = str(meta_origin)
        elif (
            self.data_origin is not None
            and isinstance(self.metadata, dict)
            and "data_origin" not in self.metadata
        ):
            self.metadata["data_origin"] = self.data_origin
        return self


class CampaignResult(BaseModel):
    campaign_id: str
    target_salt: str
    discovery_summary: Dict[str, Any] = Field(default_factory=dict)
    formulation_plan: DoEPlan
    formulation_plans: List[DoEPlan] = Field(default_factory=list)
    dispensing_schedule: DispensingSchedule
    dispensing_schedules: List[DispensingSchedule] = Field(default_factory=list)
    cell_results: List[FormulatedCellResult] = Field(default_factory=list)
    observations: List[OptimizationObservation] = Field(default_factory=list)
    constraints: Optional[FormulationConstraints] = None
    pareto_optimal_candidates: List[FormulatedCellResult] = Field(default_factory=list)
    pareto_sample_ids: List[str] = Field(default_factory=list)
    best_candidate: Optional[FormulatedCellResult] = None
    best_sample_id: Optional[str] = None
    output_dir: str
    created_at: Optional[str] = None
    iteration_round: int = Field(default=0, ge=0)
    total_iterations: int = Field(default=1, ge=1)
    history: List[Dict[str, Any]] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_serializer("pareto_optimal_candidates")
    def _serialize_pareto_candidates(
        self,
        value: List[FormulatedCellResult],
        info: SerializationInfo,
    ) -> List[Dict[str, Any]]:
        """Serialize Pareto candidates as slim summaries (omitting raw analysis_report/time-series)."""
        dump_mode = "json" if info.mode == "json" else "python"
        return [c.model_dump(mode=dump_mode, exclude={"analysis_report"}) for c in value]

    @field_serializer("best_candidate")
    def _serialize_best_candidate(
        self,
        value: Optional[FormulatedCellResult],
        info: SerializationInfo,
    ) -> Optional[Dict[str, Any]]:
        """Serialize best_candidate as a slim summary (omitting raw analysis_report/time-series)."""
        if value is None:
            return None
        dump_mode = "json" if info.mode == "json" else "python"
        return value.model_dump(mode=dump_mode, exclude={"analysis_report"})

    @model_validator(mode="after")
    def _sync_campaign_references(self) -> CampaignResult:
        """Preserve per-round histories and relink slim Pareto/best summaries back to canonical cell_results."""
        if not self.formulation_plans:
            self.formulation_plans = [self.formulation_plan]
        if not self.dispensing_schedules:
            self.dispensing_schedules = [self.dispensing_schedule]

        by_triple: Dict[Tuple[str, str, int], FormulatedCellResult] = {}
        by_id: Dict[str, FormulatedCellResult] = {}
        for cell in self.cell_results:
            by_triple[(cell.sample_id, cell.vial_id, cell.iteration_round)] = cell
            by_id[cell.sample_id] = cell

        def _relink(cand: FormulatedCellResult) -> FormulatedCellResult:
            matched = by_triple.get((cand.sample_id, cand.vial_id, cand.iteration_round)) or by_id.get(
                cand.sample_id
            )
            if matched is not None and (cand.analysis_report is None or matched is cand):
                return matched
            return cand

        if self.pareto_optimal_candidates:
            self.pareto_optimal_candidates = [_relink(c) for c in self.pareto_optimal_candidates]
            self.pareto_sample_ids = [c.sample_id for c in self.pareto_optimal_candidates]
        elif self.pareto_sample_ids:
            self.pareto_optimal_candidates = [
                by_id[sid] for sid in self.pareto_sample_ids if sid in by_id
            ]

        if self.best_candidate is not None:
            self.best_candidate = _relink(self.best_candidate)
            self.best_sample_id = self.best_candidate.sample_id
        elif self.best_sample_id is not None and self.best_sample_id in by_id:
            self.best_candidate = by_id[self.best_sample_id]

        if not self.observations and self.cell_results:
            self.observations = [
                OptimizationObservation.from_cell_result(c) for c in self.cell_results
            ]

        return self


class WetLabCampaignSnapshot(_DictCompatModel):
    """Portable, slim JSON snapshot for multi-week wet-lab Ask/Tell sessions (zero time-series payload)."""

    schema_version: str = "1.0"
    snapshot_type: str = "map_wetlab_campaign_snapshot"
    exported_at: Optional[str] = None
    campaign_id: str
    target_salt: str
    anchor: ConcentrationAnchor
    constraints: Optional[FormulationConstraints] = None
    observations: List[OptimizationObservation] = Field(default_factory=list)
    round_plans: List[DoEPlan] = Field(default_factory=list)
    round_schedules: List[DispensingSchedule] = Field(default_factory=list)
    objectives: List[Dict[str, Any]] = Field(default_factory=list)
    al_strategy: str = "balanced"
    iteration_round: int = Field(default=0, ge=0)
    total_iterations: int = Field(default=1, ge=1)
    history: List[Dict[str, Any]] = Field(default_factory=list)
    discovery_summary: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def existing_vials(self) -> List[RoboticVial]:
        """Return flattened robotic vials dispensed across all saved rounds."""
        vials: List[RoboticVial] = []
        seen: set[str] = set()
        for sched in self.round_schedules:
            for v in sched.vials:
                key = f"{sched.iteration_round}:{v.vial_id}:{v.sample_id or ''}"
                if key not in seen:
                    seen.add(key)
                    vials.append(v)
        return vials


DoEPlan.model_rebuild(_types_namespace={"FormulatedCellResult": FormulatedCellResult})
CampaignResult.model_rebuild()
WetLabCampaignSnapshot.model_rebuild()

__all__ = [
    "CampaignResult",
    "FormulatedCellResult",
    "WetLabCampaignSnapshot",
]
