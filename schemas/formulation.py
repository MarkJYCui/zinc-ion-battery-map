"""Phase 2 schemas: concentration anchoring, DoE/BO constraints, observations, and OT-2 dispensing."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, Field, SerializationInfo, field_serializer, field_validator, model_validator

if TYPE_CHECKING:
    from schemas.campaign import FormulatedCellResult


class ConcentrationAnchor(BaseModel):
    additive_name: str
    smiles: Optional[str] = None
    published_concentration: float = Field(ge=0.0, allow_inf_nan=False)
    published_unit: str = "mM"
    parent_electrolyte: str
    parent_salt: str
    parent_molarity: float = Field(gt=0.0, allow_inf_nan=False)
    target_electrolyte: str
    target_electrolyte_salt: str
    target_salt_molarity: float = Field(gt=0.0, allow_inf_nan=False)
    scaling_factor: float = Field(gt=0.0, allow_inf_nan=False)
    shifted_anchor_conc: float = Field(ge=0.0, allow_inf_nan=False)
    anchor_unit: str = "mM"
    min_conc: float = Field(ge=0.0, allow_inf_nan=False)
    max_conc: float = Field(ge=0.0, allow_inf_nan=False)
    solubility_limit_mM: Optional[float] = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
    )
    solubility_ceiling_mM: Optional[float] = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
    )
    is_capped_by_solubility: bool = False
    electrolyte_adjustment_rationale: str
    functional_groups: List[str] = Field(default_factory=list)
    is_baseline_unspecified: bool = Field(
        default=False,
        description="True if concentration or baseline salt was unspecified in literature/file upload",
    )
    reported_in_file: bool = Field(
        default=True,
        description="True if concentration and baseline salt were explicitly reported in uploaded file",
    )
    unit_conversion_warning: Optional[str] = Field(
        default=None,
        description="Warning recorded when reported concentration unit could not be converted to molar (mM)",
    )

    @model_validator(mode="after")
    def _validate_conc_bounds(self) -> ConcentrationAnchor:
        if self.min_conc > self.max_conc:
            raise ValueError(
                f"ConcentrationAnchor has min_conc ({self.min_conc}) > max_conc ({self.max_conc})"
            )
        return self


class DoEParameter(BaseModel):
    name: str
    display_name: str
    unit: str
    min_val: float = Field(allow_inf_nan=False)
    max_val: float = Field(allow_inf_nan=False)
    baseline_val: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_bounds(self) -> DoEParameter:
        if self.min_val > self.max_val:
            raise ValueError(
                f"DoEParameter '{self.name}' has min_val ({self.min_val}) > max_val ({self.max_val})"
            )
        return self


class FormulationPoint(BaseModel):
    sample_id: str
    additive_conc_mM: float = Field(ge=0.0, allow_inf_nan=False)
    salt_conc_M: float = Field(ge=0.0, allow_inf_nan=False)
    temperature_C: Optional[float] = Field(default=None, allow_inf_nan=False)
    point_type: str = "center"
    coordinate: Optional[str] = None


class FormulationConstraints(BaseModel):
    """Single source of truth for box, solubility, stock-volume, and OT-2 pipetting constraints."""

    additive_min_mM: float = Field(ge=0.0, allow_inf_nan=False)
    additive_max_mM: float = Field(ge=0.0, allow_inf_nan=False)
    salt_min_M: float = Field(ge=0.0, allow_inf_nan=False)
    salt_max_M: float = Field(ge=0.0, allow_inf_nan=False)
    temperature_min_C: Optional[float] = Field(default=None, allow_inf_nan=False)
    temperature_max_C: Optional[float] = Field(default=None, allow_inf_nan=False)
    solubility_ceiling_mM: Optional[float] = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Gated 80% aqueous solubility ceiling (mM); None when outside ESOL domain",
    )
    solubility_applicable: bool = Field(
        default=True,
        description="False when ESOL is inapplicable (e.g., inorganic salts, polymers, nanomaterials)",
    )
    additive_stock_conc_mM: Optional[float] = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Locked deck additive stock concentration (mM) for volumetric balance",
    )
    salt_stock_conc_M: Optional[float] = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Locked deck salt stock concentration (M) for volumetric balance",
    )
    total_volume_uL: float = Field(default=2000.0, gt=0.0, allow_inf_nan=False)
    min_pipette_uL: float = Field(default=5.0, ge=0.0, allow_inf_nan=False)
    enforce_stock_balance: bool = Field(
        default=True,
        description="Hard-enforce c_add/C_add_stock + c_salt/C_salt_stock <= 1.0 when stocks are set",
    )
    enforce_min_pipette: bool = Field(
        default=True,
        description="Hard-enforce >= min_pipette_uL (or exact 0 uL) for additive, salt, and water transfers",
    )

    @model_validator(mode="after")
    def _validate_bounds(self) -> FormulationConstraints:
        if self.additive_min_mM > self.additive_max_mM:
            raise ValueError(
                f"additive_min_mM ({self.additive_min_mM}) > additive_max_mM ({self.additive_max_mM})"
            )
        if self.salt_min_M > self.salt_max_M:
            raise ValueError(
                f"salt_min_M ({self.salt_min_M}) > salt_max_M ({self.salt_max_M})"
            )
        if (self.temperature_min_C is None) != (self.temperature_max_C is None):
            raise ValueError(
                "Both temperature_min_C and temperature_max_C must be set together or both omitted"
            )
        if (
            self.temperature_min_C is not None
            and self.temperature_max_C is not None
            and self.temperature_min_C > self.temperature_max_C
        ):
            raise ValueError(
                f"temperature_min_C ({self.temperature_min_C}) > temperature_max_C ({self.temperature_max_C})"
            )
        if self.min_pipette_uL > self.total_volume_uL:
            raise ValueError(
                f"min_pipette_uL ({self.min_pipette_uL}) cannot exceed total_volume_uL ({self.total_volume_uL})"
            )
        return self

    @property
    def effective_additive_max_mM(self) -> float:
        """Upper additive bound after applying gated solubility ceiling (if applicable)."""
        if self.solubility_applicable and self.solubility_ceiling_mM is not None:
            return min(self.additive_max_mM, self.solubility_ceiling_mM)
        return self.additive_max_mM

    @property
    def include_temperature(self) -> bool:
        """True when an active non-degenerate 3rd temperature dimension is configured."""
        return (
            self.temperature_min_C is not None
            and self.temperature_max_C is not None
            and self.temperature_max_C > self.temperature_min_C
        )

    @classmethod
    def from_anchor(
        cls,
        anchor: ConcentrationAnchor,
        salt_range: Tuple[float, float],
        *,
        temperature_range: Optional[Tuple[float, float]] = None,
        additive_stock_conc_mM: Optional[float] = None,
        salt_stock_conc_M: Optional[float] = None,
        total_volume_uL: float = 2000.0,
        min_pipette_uL: float = 5.0,
        enforce_stock_balance: bool = True,
        enforce_min_pipette: bool = True,
        solubility_applicable: Optional[bool] = None,
    ) -> FormulationConstraints:
        """Build FormulationConstraints from a Phase 2 ConcentrationAnchor and salt bounds."""
        ceil = anchor.solubility_ceiling_mM
        if ceil is not None and ceil <= 0.0:
            ceil = None
        sol_app = (ceil is not None) if solubility_applicable is None else solubility_applicable
        add_max = max(anchor.min_conc, anchor.max_conc)
        t_min = temperature_range[0] if temperature_range is not None else None
        t_max = temperature_range[1] if temperature_range is not None else None
        return cls(
            additive_min_mM=anchor.min_conc,
            additive_max_mM=add_max,
            salt_min_M=float(salt_range[0]),
            salt_max_M=float(salt_range[1]),
            temperature_min_C=t_min,
            temperature_max_C=t_max,
            solubility_ceiling_mM=ceil if sol_app else None,
            solubility_applicable=sol_app,
            additive_stock_conc_mM=additive_stock_conc_mM,
            salt_stock_conc_M=salt_stock_conc_M,
            total_volume_uL=total_volume_uL,
            min_pipette_uL=min_pipette_uL,
            enforce_stock_balance=enforce_stock_balance,
            enforce_min_pipette=enforce_min_pipette,
        )


ObservationStatus = Literal[
    "viable",
    "shorted",
    "passivated",
    "failed",
    "censored",
    "pending_cycling",
]


class OptimizationObservation(BaseModel):
    """Slim BO & wet-lab observation record (zero raw time-series payload)."""

    sample_id: str
    vial_id: Optional[str] = None
    iteration_round: int = Field(default=0, ge=0)
    additive_conc_mM: float = Field(ge=0.0, allow_inf_nan=False)
    salt_conc_M: float = Field(ge=0.0, allow_inf_nan=False)
    temperature_C: Optional[float] = Field(default=None, allow_inf_nan=False)
    objectives: Dict[str, Optional[float]] = Field(default_factory=dict)
    extra_metrics: Dict[str, Optional[float]] = Field(default_factory=dict)
    performance_score: Optional[float] = Field(default=None, allow_inf_nan=False)
    status: ObservationStatus = "viable"
    failure_mode: str = "none"
    is_viable: bool = True
    is_censored: bool = False
    censor_bound_hours: Optional[float] = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
    )
    data_origin: str = "wet_lab"
    source_filename: Optional[str] = None
    source_sha256: Optional[str] = None
    timestamp: Optional[str] = None

    @field_validator("objectives", "extra_metrics")
    @classmethod
    def _validate_metric_dicts(cls, d: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
        cleaned: Dict[str, Optional[float]] = {}
        for k, v in d.items():
            if v is None:
                cleaned[k] = None
            else:
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError(f"Metric '{k}' must be finite or None, got {v!r}")
                cleaned[k] = fv
        return cleaned

    @model_validator(mode="after")
    def _sync_censor_bound(self) -> OptimizationObservation:
        if self.is_censored and self.censor_bound_hours is None:
            lifespan = self.objectives.get("active_lifespan_hours")
            if lifespan is not None and lifespan >= 0.0:
                self.censor_bound_hours = lifespan
        return self

    @classmethod
    def from_cell_result(
        cls,
        cell: FormulatedCellResult,
        *,
        data_origin: Optional[str] = None,
        source_filename: Optional[str] = None,
        source_sha256: Optional[str] = None,
        timestamp: Optional[str] = None,
        min_viable_cycles: int = 1,
        censor_threshold_hours: Optional[float] = None,
    ) -> OptimizationObservation:
        """Convert a heavy FormulatedCellResult into a slim OptimizationObservation."""
        from orchestration.observation_builder import build_observation_from_cell_result

        return build_observation_from_cell_result(
            cell,
            data_origin=data_origin,
            source_filename=source_filename,
            source_sha256=source_sha256,
            timestamp=timestamp,
            min_viable_cycles=min_viable_cycles,
            censor_threshold_hours=censor_threshold_hours,
        )


class BOCandidateSuggestion(BaseModel):
    """Per-candidate posterior prediction and acquisition metadata from BO."""

    sample_id: str
    additive_conc_mM: float = Field(ge=0.0, allow_inf_nan=False)
    salt_conc_M: float = Field(ge=0.0, allow_inf_nan=False)
    temperature_C: Optional[float] = Field(default=None, allow_inf_nan=False)
    predicted_means: Dict[str, float] = Field(default_factory=dict)
    predicted_stds: Dict[str, float] = Field(default_factory=dict)
    viability_probability: float = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)
    acquisition_value: float = Field(default=0.0, allow_inf_nan=False)
    acquisition_name: str = "feasible_ehvi"
    point_type: str = "bo_candidate"
    is_feasible: bool = True
    rationale: str = ""

    @field_validator("predicted_means", "predicted_stds")
    @classmethod
    def _validate_prediction_dicts(cls, d: Dict[str, float]) -> Dict[str, float]:
        for k, v in d.items():
            if not math.isfinite(float(v)):
                raise ValueError(f"BO prediction '{k}' must be finite, got {v!r}")
        return d

    @field_validator("predicted_stds")
    @classmethod
    def _validate_non_negative_stds(cls, d: Dict[str, float]) -> Dict[str, float]:
        for k, v in d.items():
            if float(v) < 0.0:
                raise ValueError(f"BO std '{k}' must be non-negative, got {v!r}")
        return d


class BODiagnostics(BaseModel):
    """Round-level Bayesian Optimization surrogate and solver diagnostics.

    Stored inside DoEPlan.metadata['bo_diagnostics'].
    """

    iteration_round: int = Field(default=0, ge=0)
    strategy: str = "balanced"
    acquisition_function: str = "feasible_ehvi"
    backend: str = "sklearn_gp"
    is_cold_start: bool = False
    n_observations_total: int = Field(default=0, ge=0)
    n_observations_viable: int = Field(default=0, ge=0)
    n_observations_failed: int = Field(default=0, ge=0)
    n_observations_censored: int = Field(default=0, ge=0)
    active_objectives: List[str] = Field(default_factory=list)
    objective_directions: Dict[str, Literal["maximize", "minimize"]] = Field(default_factory=dict)
    gp_lengthscales: Dict[str, List[float]] = Field(default_factory=dict)
    gp_noise_levels: Dict[str, float] = Field(default_factory=dict)
    gp_log_marginal_likelihood: Dict[str, float] = Field(default_factory=dict)
    viability_classifier_active: bool = False
    tobit_em_iterations: int = Field(default=0, ge=0)
    pareto_hypervolume: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    best_viable_score: Optional[float] = Field(default=None, allow_inf_nan=False)
    solve_time_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    feasible_fraction: Optional[float] = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    candidates: List[BOCandidateSuggestion] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class DoEPlan(BaseModel):
    plan_id: str
    additive_name: str
    target_electrolyte_salt: str
    target_salt_default_molarity: float = Field(gt=0.0, allow_inf_nan=False)
    target_salt_molarity_range: List[float]
    method: str
    anchor: ConcentrationAnchor
    parameters: List[DoEParameter]
    formulations: List[FormulationPoint]
    electrolyte_adjustment_rationale: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    iteration_round: int = Field(default=0, ge=0)
    prior_observations: List[Union[OptimizationObservation, FormulatedCellResult]] = Field(
        default_factory=list
    )

    @field_serializer("prior_observations")
    def _serialize_prior_observations(
        self,
        value: List[Union[OptimizationObservation, FormulatedCellResult]],
        info: SerializationInfo,
    ) -> List[Dict[str, Any]]:
        from schemas.campaign import FormulatedCellResult as _FormulatedCellResult

        dump_mode = "json" if info.mode == "json" else "python"
        serialized: List[Dict[str, Any]] = []
        for item in value:
            if isinstance(item, OptimizationObservation):
                serialized.append(item.model_dump(mode=dump_mode))
            elif isinstance(item, _FormulatedCellResult):
                serialized.append(
                    OptimizationObservation.from_cell_result(item).model_dump(mode=dump_mode)
                )
            elif isinstance(item, dict):
                serialized.append(item)
        return serialized


class RoboticVial(BaseModel):
    vial_id: str
    sample_id: Optional[str] = None
    rack_format: str
    row: str
    col: int = Field(ge=1)
    additive_conc_mM: float = Field(ge=0.0, allow_inf_nan=False)
    salt_conc_M: float = Field(ge=0.0, allow_inf_nan=False)
    temperature_C: Optional[float] = Field(default=None, allow_inf_nan=False)
    target_volume_uL: float = Field(gt=0.0, allow_inf_nan=False)
    additive_stock_uL: float = Field(ge=0.0, allow_inf_nan=False)
    salt_stock_uL: float = Field(ge=0.0, allow_inf_nan=False)
    water_uL: float = Field(ge=0.0, allow_inf_nan=False)
    is_feasible: bool = Field(
        default=True,
        description="False when required stock volumes exceed target_volume_uL and dispense volumes are zeroed",
    )
    warnings: List[str] = Field(default_factory=list)
    slot: int = Field(default=1, ge=1)
    aspiration_rate_ul_s: float = Field(default=50.0, gt=0.0, allow_inf_nan=False)
    dispense_rate_ul_s: float = Field(default=50.0, gt=0.0, allow_inf_nan=False)


class DispensingSchedule(BaseModel):
    schedule_id: str
    target_electrolyte_salt: str
    electrolyte_adjustment_rationale: str
    rack_format: str
    total_vials: int = Field(ge=0)
    total_volume_per_vial_uL: float = Field(gt=0.0, allow_inf_nan=False)
    additive_stock_conc_mM: float = Field(ge=0.0, allow_inf_nan=False)
    salt_stock_conc_M: float = Field(ge=0.0, allow_inf_nan=False)
    salt_stock_name: str
    vials: List[RoboticVial]
    warnings: List[str] = Field(default_factory=list)
    requires_cosolvent_or_solid_dosing: bool = Field(
        default=False,
        description="True when required additive stock concentration exceeds aqueous ESOL saturation limit",
    )
    ot2_deck_slot: int = Field(default=1, ge=1)
    default_aspiration_rate_ul_s: float = Field(default=50.0, gt=0.0, allow_inf_nan=False)
    default_dispense_rate_ul_s: float = Field(default=50.0, gt=0.0, allow_inf_nan=False)
    created_at: Optional[str] = None
    iteration_round: int = Field(default=0, ge=0)


__all__ = [
    "BOCandidateSuggestion",
    "BODiagnostics",
    "ConcentrationAnchor",
    "DispensingSchedule",
    "DoEParameter",
    "DoEPlan",
    "FormulationConstraints",
    "FormulationPoint",
    "ObservationStatus",
    "OptimizationObservation",
    "RoboticVial",
]
