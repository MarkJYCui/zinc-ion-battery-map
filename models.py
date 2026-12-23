"""
Data schemas for the Zinc-Ion Battery Materials Acceleration Platform (MAP).
Defines Pydantic v2 models for Phase 1 literature extraction, Phase 2 DoE/BO &
robotic dispensing, Phase 3 electrochemical characterization, and end-to-end
campaign orchestration.
"""

from __future__ import annotations

from enum import Enum
import math
import re
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import (
    BaseModel,
    Field,
    SerializationInfo,
    field_serializer,
    field_validator,
    model_validator,
)


_SENTINEL_PHRASE = (
    r"(?:unspecified|not\s+reported|not\s+applicable|n/?a|none|null|unknown"
    r"|nan|[+-]?inf(?:inity)?)"
)
_SENTINEL_WHOLE_RE = re.compile(
    rf"^\s*{_SENTINEL_PHRASE}(?:\s*[/,;:\-–—]\s*{_SENTINEL_PHRASE})*\s*$",
    re.IGNORECASE,
)
_SENTINEL_LEADING_RE = re.compile(
    r"^\s*(?:unspecified|not\s+reported|not\s+applicable|n/?a|none|null|unknown)\b",
    re.IGNORECASE,
)
_THOUSANDS_RE = re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3})+)(?!\d)")
_SCI_FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def _coerce_optional_float(v: Any) -> Optional[float]:
    """Safely coerce LLM/tabular numeric inputs to finite Optional[float].

    Handles:
    - Rejects NaN / +/-inf (both float and string representations).
    - Whole-string or leading sentinel rejection ('Unspecified / Not reported',
      'N/A', 'None', 'null', 'unknown') without wiping chemical names or
      annotated strings containing those substrings (e.g. '10 mM quinone',
      '15 mM (pH unknown)').
    - Thousands-grouped integers ('1,200 h' -> 1200.0).
    - Scientific notation ('1e-3 M' -> 0.001, '2.5E+2' -> 250.0).
    """
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        val = float(v)
        return val if math.isfinite(val) else None
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        if _SENTINEL_WHOLE_RE.match(s) or _SENTINEL_LEADING_RE.match(s):
            return None
        s_norm = _THOUSANDS_RE.sub(lambda m: m.group(1).replace(",", ""), s)
        try:
            val = float(s_norm)
            return val if math.isfinite(val) else None
        except ValueError:
            m = _SCI_FLOAT_RE.search(s_norm)
            if m:
                try:
                    val = float(m.group(0))
                    return val if math.isfinite(val) else None
                except ValueError:
                    return None
            return None
    return None


class _DictCompatModel(BaseModel):
    """Pydantic model supporting dict-style lookup during Wave B-C migration."""

    def __getitem__(self, key: str) -> Any:
        if key in type(self).model_fields:
            return getattr(self, key)
        if self.model_extra and key in self.model_extra:
            return self.model_extra[key]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key in type(self).model_fields:
            val = getattr(self, key)
            if val is None and key not in self.model_fields_set:
                return default
            return val
        if self.model_extra and key in self.model_extra:
            return self.model_extra[key]
        return default

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return key in type(self).model_fields or (
            self.model_extra is not None and key in self.model_extra
        )

    def keys(self):
        return self.model_dump().keys()

    def values(self):
        return self.model_dump().values()

    def items(self):
        return self.model_dump().items()


class ElectrolyteCompatibilityDetail(BaseModel):
    salt: str = Field(
        description="Electrolyte salt system (e.g., ZnSO4, Zn(OTf)2, Zn(ClO4)2, Zn(TFSI)2, ZnCl2, Zn(CH3COO)2)"
    )
    status: str = Field(
        description="Compatibility status (e.g., 'Validated', 'Highly Compatible', 'Compatible', 'Caution / Conditional', 'Incompatible')"
    )
    expected_effectiveness: str = Field(
        description="Expected electrochemical effectiveness / performance level (e.g., 'High', 'Moderate', 'Conditional')"
    )
    notes: str = Field(
        description="Scientific rationale and mechanistic guidance for this chemistry"
    )


# Alias for convenience
ElectrolyteCompatibility = ElectrolyteCompatibilityDetail


class PaperMetadata(BaseModel):
    paper_id: str
    title: str
    authors: Optional[List[str]] = None
    year: Optional[int] = None
    venue: Optional[str] = None
    doi: Optional[str] = None
    abstract: Optional[str] = None
    open_access_pdf_url: Optional[str] = None
    citation_count: Optional[int] = Field(
        default=None,
        ge=0,
        description="Scholarly citation count reported by OpenAlex / Semantic Scholar / Europe PMC",
    )
    license: Optional[str] = Field(
        default=None,
        description="Open-access license identifier (e.g., CC-BY-4.0)",
    )
    data_origin: Optional[str] = Field(
        default=None,
        description="Provenance tag (e.g., 'openalex', 'europe_pmc', 'pdf_upload', 'verified_oa_sample')",
    )


class Concentration(BaseModel):
    value: Optional[float] = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Numerical value of the concentration",
    )
    unit: Optional[str] = Field(
        default=None,
        description="Unit of measurement (e.g., mM, M, wt%, vol%)",
    )
    raw_text: Optional[str] = Field(
        default=None,
        description="The exact text as it appeared in the paper",
    )

    @field_validator("value", mode="before")
    @classmethod
    def _validate_value(cls, v: Any) -> Optional[float]:
        return _coerce_optional_float(v)


class ZincIonBatteryContext(BaseModel):
    baseline_electrolyte: str = Field(
        default="Unspecified / Not reported",
        description="Baseline salt and concentration (e.g., 2 M ZnSO4)",
    )
    solvent: str = Field(default="H2O", description="Primary solvent (e.g., H2O)")
    electrolyte_pH: Optional[float] = Field(
        default=None,
        allow_inf_nan=False,
        description="pH of the electrolyte, critical for HER severity and zinc salt precipitation.",
    )
    anode_material: str = Field(
        default="Zn foil",
        description="Material used for anode (e.g., Zn foil)",
    )
    cathode_material: Optional[str] = Field(
        None,
        description="Material used for cathode (e.g., V2O5, MnO2)",
    )
    cell_format: str = Field(
        default="Symmetric",
        description="Type of cell assembled (e.g., Symmetric, Asymmetric, Full cell)",
    )
    temperature_celsius: Optional[float] = Field(
        None,
        allow_inf_nan=False,
        description="Testing temperature in Celsius",
    )
    separator_material: Optional[str] = Field(
        default=None,
        description="Separator type used (e.g., Glass fiber GF/A, Celgard 3501, Filter paper). Critical for avoiding confounding morphological effects.",
    )

    @field_validator("electrolyte_pH", "temperature_celsius", mode="before")
    @classmethod
    def _validate_optional_floats(cls, v: Any) -> Optional[float]:
        return _coerce_optional_float(v)


class CyclingCondition(BaseModel):
    current_density_mA_cm2: Optional[float] = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Applied current density in mA/cm2",
    )
    areal_capacity_mAh_cm2: Optional[float] = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Areal capacity in mAh/cm2",
    )
    lifespan_hours: Optional[float] = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Total lifespan achieved in hours under these specific conditions",
    )

    @field_validator("current_density_mA_cm2", "areal_capacity_mAh_cm2", "lifespan_hours", mode="before")
    @classmethod
    def _validate_cycling_floats(cls, v: Any) -> Optional[float]:
        return _coerce_optional_float(v)


class PerformanceMetrics(BaseModel):
    symmetric_cell_performance: Optional[List[CyclingCondition]] = Field(
        default=None,
        description="List of cycling conditions and their respective achieved lifespans.",
    )
    coulombic_efficiency_percent: Optional[float] = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
    )
    capacity_retention_percent: Optional[float] = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
    )
    full_cell_cycle_count: Optional[int] = Field(default=None, ge=0)
    overpotential_mV: Optional[float] = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
    )

    @field_validator("coulombic_efficiency_percent", "capacity_retention_percent", "overpotential_mV", mode="before")
    @classmethod
    def _validate_perf_floats(cls, v: Any) -> Optional[float]:
        return _coerce_optional_float(v)

    @field_validator("full_cell_cycle_count", mode="before")
    @classmethod
    def _validate_cycle_int(cls, v: Any) -> Optional[int]:
        f = _coerce_optional_float(v)
        if f is None or not math.isfinite(f):
            return None
        return int(f)


class ExtractedAdditive(BaseModel):
    name: str = Field(description="Common name of the electrolyte additive")
    iupac_name: Optional[str] = Field(None, description="Formal IUPAC name if available")
    smiles: Optional[str] = Field(None, description="SMILES string representation of the additive")
    optimal_concentration: Optional[Concentration] = Field(
        default=None,
        description="Reported optimal additive concentration",
    )
    concentration_range_tested: List[Concentration] = Field(default_factory=list)
    functional_groups: List[str] = Field(
        default_factory=list,
        description="Key functional groups (e.g., hydroxyl, amine)",
    )
    primary_mechanisms: List[str] = Field(
        default_factory=list,
        description="How the additive works (e.g., HER suppression)",
    )
    mechanism_summary: str = Field(
        default="",
        description="A brief summary of the mechanistic action",
    )
    battery_context: Optional[ZincIonBatteryContext] = None
    performance_metrics: Optional[PerformanceMetrics] = None
    confidence_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Confidence in extraction accuracy (0.0 to 1.0)",
    )
    extraction_evidence: str = Field(
        default="",
        description="Direct quote from text supporting optimal concentration",
    )
    extraction_method: Optional[str] = Field(
        default=None,
        description="Extraction backend used (e.g., 'gemini', 'heuristic', 'manual_verified')",
    )
    evidence_verified: Optional[bool] = Field(
        default=None,
        description="Whether extraction_evidence was verified verbatim against source text",
    )
    data_origin: Optional[str] = Field(
        default=None,
        description="Provenance tag for this extracted additive record",
    )


class CandidateMolecule(BaseModel):
    name: str
    smiles: str
    similarity_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    similarity_metric: str = "Tanimoto (Morgan)"
    molecular_weight: float = Field(ge=0.0, allow_inf_nan=False)
    logp: float = Field(allow_inf_nan=False)
    logs: Optional[float] = Field(
        None,
        allow_inf_nan=False,
        description="Estimated intrinsic aqueous solubility (ESOL)",
    )
    tpsa: float = Field(ge=0.0, allow_inf_nan=False)
    hbd: int = Field(ge=0)
    hba: int = Field(ge=0)
    rotatable_bonds: int = Field(ge=0)
    rationale: str
    sdl_formulation_notes: str = Field(
        default="",
        description="Aqueous solubility limits and liquid handling alerts",
    )
    parent_baseline_electrolyte: Optional[str] = Field(
        default=None,
        description="The baseline electrolyte salt and concentration used in the parent study (e.g., 2 M ZnSO4).",
    )
    electrolyte_compatibility_note: Optional[str] = Field(
        default=None,
        description="Electrochemical compatibility guidance across alternative electrolyte chemistries.",
    )
    electrolyte_compatibility_breakdown: Optional[Dict[str, ElectrolyteCompatibilityDetail]] = Field(
        default=None,
        description="Per-salt compatibility and effectiveness evaluation across all major aqueous ZIB electrolyte chemistries.",
    )
    chemical_formula: Optional[str] = Field(
        default=None,
        description="Conventional chemical formula with Unicode subscripts",
    )
    reported_concentration: Optional[float] = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Reported optimal additive concentration in mM",
    )
    reported_concentration_unit: Optional[str] = Field(
        default="mM",
        description="Unit of reported concentration",
    )
    reported_mechanisms: Optional[List[str]] = Field(
        default=None,
        description="Primary mechanisms reported in literature",
    )
    mechanism_summary: Optional[str] = Field(
        default=None,
        description="Summary of mechanistic action",
    )
    source_paper_title: Optional[str] = Field(
        default=None,
        description="Title of parent literature publication",
    )
    is_literature_additive: bool = Field(
        default=False,
        description="True if direct literature finding; False if AI-suggested novel analogue",
    )
    citation_count: int = Field(
        default=1,
        ge=0,
        description="Number of literature citations / occurrences",
    )
    parent_scaffold_name: Optional[str] = Field(
        default=None,
        description="Name of the parent literature scaffold this analogue is anchored to",
    )
    parent_scaffold_smiles: Optional[str] = Field(
        default=None,
        description="SMILES of the parent literature scaffold",
    )
    parent_scaffold_similarity: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Tanimoto similarity score to the parent literature scaffold",
    )
    ai_rationale: Optional[str] = Field(
        default=None,
        description="Dedicated chemoinformatic AI suggestion rationale",
    )
    functional_motif_rationale: Optional[str] = Field(
        default=None,
        description="Mechanistic rationale for functional groups in Zn2+ solvation/interphase",
    )
    physical_hypothesis: Optional[str] = Field(
        default=None,
        description="Physical hypothesis regarding interfacial adsorption and solubility",
    )
    provenance: Optional[str] = Field(
        default=None,
        description="Explicit candidate provenance ('uploaded', 'batch_pdf', 'online_mined', 'curated')",
    )


class ExtractionResult(BaseModel):
    paper_metadata: PaperMetadata
    additives: List[ExtractedAdditive]
    candidate_molecules: List[CandidateMolecule]
    extraction_summary: str
    source_type: str
    data_origin: Optional[str] = Field(
        default=None,
        description="Provenance tag for this extraction bundle",
    )


# =====================================================================
# Phase 2: Autonomous Design of Experiments (DoE), BO & Robotic Dispensing
# =====================================================================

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
    def _validate_conc_bounds(self) -> "ConcentrationAnchor":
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
    def _validate_bounds(self) -> "DoEParameter":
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
    allow_stock_resize: bool = Field(
        default=False,
        description="Whether stock concentrations may be resized across rounds",
    )

    @model_validator(mode="after")
    def _validate_bounds(self) -> "FormulationConstraints":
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
        allow_stock_resize: bool = False,
        solubility_applicable: Optional[bool] = None,
    ) -> "FormulationConstraints":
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
            allow_stock_resize=allow_stock_resize,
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
    def _sync_censor_bound(self) -> "OptimizationObservation":
        if self.is_censored and self.censor_bound_hours is None:
            lifespan = self.objectives.get("active_lifespan_hours")
            if lifespan is not None and lifespan >= 0.0:
                self.censor_bound_hours = lifespan
        return self

    @classmethod
    def from_cell_result(
        cls,
        cell: "FormulatedCellResult",
        *,
        data_origin: Optional[str] = None,
        source_filename: Optional[str] = None,
        source_sha256: Optional[str] = None,
        timestamp: Optional[str] = None,
        min_viable_cycles: int = 1,
        censor_threshold_hours: Optional[float] = None,
    ) -> "OptimizationObservation":
        """Convert a heavy FormulatedCellResult into a slim OptimizationObservation."""
        meta = cell.metadata or {}
        origin = (
            data_origin
            or getattr(cell, "data_origin", None)
            or str(meta.get("data_origin") or "wet_lab")
        )
        fname = source_filename or meta.get("source_filename")
        sha = source_sha256 or meta.get("source_sha256")
        ts = timestamp or meta.get("timestamp")

        report = cell.analysis_report
        if report is not None:
            fname = fname or report.file_source
            ts = ts or report.created_at

        objectives: Dict[str, Optional[float]] = {}
        extra_metrics: Dict[str, Optional[float]] = {}
        failure_mode = str(meta.get("failure_mode") or "none")
        status: ObservationStatus = "viable"
        is_viable = True
        is_censored = False
        censor_bound: Optional[float] = None

        if report is None:
            if cell.status == "pending_cycling":
                status = "pending_cycling"
                is_viable = False
            elif cell.status in {"failed", "error"}:
                status = "failed"
                is_viable = False
                if failure_mode == "none":
                    failure_mode = "failed"
            else:
                status = "viable"
                is_viable = True
        elif report.symmetric_cell is not None:
            symm = report.symmetric_cell
            act = symm.active_cycling_metrics or report.active_cycling_metrics
            tot = symm.total_test_summary or report.total_test_summary

            active_h = (
                float(act["active_lifespan_hours"])
                if act is not None and act.get("active_lifespan_hours") is not None
                else float(symm.total_lifespan_hours)
            )
            overpot_raw = (
                act.get("mean_overpotential_mv")
                if act is not None
                else symm.mean_overpotential_mv
            )
            overpot_mv = (
                float(overpot_raw)
                if overpot_raw is not None and math.isfinite(float(overpot_raw))
                else None
            )
            hyst_raw = (
                act.get("mean_hysteresis_mv")
                if act is not None
                else symm.mean_hysteresis_mv
            )
            hyst_mv = (
                float(hyst_raw)
                if hyst_raw is not None and math.isfinite(float(hyst_raw))
                else None
            )
            active_cycles = (
                int(act["active_cycles"])
                if act is not None and act.get("active_cycles") is not None
                else int(symm.total_cycles)
            )

            failure_mode = str(
                (tot.get("failure_mode") if tot is not None and tot.get("failure_mode") else None)
                or symm.failure_mode
                or "none"
            )
            failure_cycle = (
                tot.get("failure_cycle")
                if tot is not None and tot.get("failure_cycle") is not None
                else symm.failure_cycle
            )
            short_detected = bool(
                symm.short_circuit_detected
                or symm.soft_short_detected
                or (tot is not None and tot.get("short_circuit_detected"))
                or failure_mode in {"dendritic_short", "soft_short", "short_circuit"}
            )
            is_passivated = failure_mode in {"polarization_cut_off", "passivation"}
            is_cycle1_short = (failure_cycle == 1) and (short_detected or is_passivated)
            is_zero_active_failure = (active_cycles < min_viable_cycles) and (
                short_detected or is_passivated or failure_mode != "none"
            )

            if is_cycle1_short or is_zero_active_failure:
                # Mask dead-short / instant-failure overpotential so BO never exploits it
                overpot_mv = None
                hyst_mv = None
                is_viable = False
                is_censored = False
                status = "passivated" if is_passivated else "shorted"
            elif short_detected:
                is_viable = active_cycles >= min_viable_cycles and active_h > 0.0
                is_censored = False
                status = "shorted"
            elif is_passivated:
                is_viable = active_cycles >= min_viable_cycles and active_h > 0.0
                is_censored = False
                status = "passivated"
            elif failure_mode != "none":
                is_viable = False
                is_censored = False
                status = "failed"
            else:
                is_viable = active_cycles >= min_viable_cycles and active_h > 0.0
                meets_censor = (
                    active_h > 0.0
                    and (censor_threshold_hours is None or active_h >= censor_threshold_hours)
                )
                is_censored = bool(is_viable and meets_censor)
                censor_bound = active_h if is_censored else None
                status = "censored" if is_censored else ("viable" if is_viable else "failed")

            objectives["active_lifespan_hours"] = active_h if math.isfinite(active_h) else None
            objectives["mean_overpotential_mv"] = overpot_mv
            extra_metrics["mean_hysteresis_mv"] = hyst_mv
            extra_metrics["active_cycles"] = float(active_cycles)
            tot_h = float(symm.total_lifespan_hours)
            extra_metrics["total_lifespan_hours"] = tot_h if math.isfinite(tot_h) else None
            if tot is not None and tot.get("nominal_duration_hours") is not None:
                nom_h = float(tot["nominal_duration_hours"])
                extra_metrics["nominal_duration_hours"] = nom_h if math.isfinite(nom_h) else None
            if symm.failure_time_hours is not None:
                fail_h = float(symm.failure_time_hours)
                extra_metrics["failure_time_hours"] = fail_h if math.isfinite(fail_h) else None

        elif report.asymmetric_cell is not None:
            asym = report.asymmetric_cell
            objectives["average_ce_percent"] = float(asym.average_ce_percent)
            objectives["mean_nucleation_overpotential_mv"] = float(asym.mean_nucleation_overpotential_mv)
            extra_metrics["final_ce_percent"] = float(asym.final_ce_percent)
            extra_metrics["cumulative_capacity_mah_cm2"] = float(asym.cumulative_capacity_mah_cm2)
            extra_metrics["total_cycles"] = float(asym.total_cycles)
            if asym.average_ce_percent > 105.0 or asym.total_cycles < min_viable_cycles:
                is_viable = False
                status = "failed"
                failure_mode = "anomalous_ce" if asym.average_ce_percent > 105.0 else "insufficient_cycles"

        elif report.full_cell is not None:
            fc = report.full_cell
            objectives["capacity_retention_percent"] = float(fc.capacity_retention_percent)
            objectives["average_energy_efficiency_percent"] = (
                float(fc.average_energy_efficiency_percent)
                if fc.average_energy_efficiency_percent is not None
                else None
            )
            extra_metrics["initial_discharge_capacity_mah_g"] = float(fc.initial_discharge_capacity_mah_g)
            extra_metrics["final_discharge_capacity_mah_g"] = float(fc.final_discharge_capacity_mah_g)
            extra_metrics["average_coulombic_efficiency_percent"] = (
                float(fc.average_coulombic_efficiency_percent)
                if fc.average_coulombic_efficiency_percent is not None
                else None
            )
            extra_metrics["total_cycles"] = float(fc.total_cycles)
            if fc.total_cycles < min_viable_cycles:
                is_viable = False
                status = "failed"
                failure_mode = "insufficient_cycles"

        elif report.eis is not None:
            eis = report.eis
            area = report.geometry.area_cm2
            rct = eis.charge_transfer_resistance_rct_ohm
            rs = eis.solution_resistance_rs_ohm
            objectives["charge_transfer_resistance_rct_ohm"] = float(rct) if rct is not None else None
            objectives["solution_resistance_rs_ohm"] = float(rs) if rs is not None else None
            extra_metrics["asr_rct_ohm_cm2"] = float(rct * area) if rct is not None else None
            extra_metrics["asr_rs_ohm_cm2"] = float(rs * area) if rs is not None else None
            extra_metrics["characteristic_frequency_hz"] = (
                float(eis.characteristic_frequency_hz)
                if eis.characteristic_frequency_hz is not None
                else None
            )

        elif report.lsv is not None:
            lsv = report.lsv
            objectives["electrochemical_stability_window_v"] = (
                float(lsv.electrochemical_stability_window_v)
                if lsv.electrochemical_stability_window_v is not None
                else None
            )
            objectives["corrosion_current_jcorr_ma_cm2"] = (
                float(lsv.corrosion_current_jcorr_ma_cm2)
                if lsv.corrosion_current_jcorr_ma_cm2 is not None
                else None
            )
            extra_metrics["her_onset_potential_v"] = (
                float(lsv.her_onset_potential_v) if lsv.her_onset_potential_v is not None else None
            )
            extra_metrics["corrosion_potential_ecorr_v"] = (
                float(lsv.corrosion_potential_ecorr_v)
                if lsv.corrosion_potential_ecorr_v is not None
                else None
            )

        elif report.cv is not None:
            cv = report.cv
            objectives["nucleation_overpotential_mv"] = (
                float(cv.nucleation_overpotential_mv)
                if cv.nucleation_overpotential_mv is not None
                else None
            )
            objectives["peak_separation_delta_ep_mv"] = (
                float(cv.peak_separation_delta_ep_mv)
                if cv.peak_separation_delta_ep_mv is not None
                else None
            )
            extra_metrics["current_ratio_ipa_ipc"] = (
                float(cv.current_ratio_ipa_ipc) if cv.current_ratio_ipa_ipc is not None else None
            )

        perf_score = cell.performance_score
        if perf_score is not None and not math.isfinite(perf_score):
            perf_score = None

        return cls(
            sample_id=cell.sample_id,
            vial_id=cell.vial_id,
            iteration_round=cell.iteration_round,
            additive_conc_mM=cell.additive_conc_mM,
            salt_conc_M=cell.salt_conc_M,
            temperature_C=cell.temperature_C,
            objectives=objectives,
            extra_metrics=extra_metrics,
            performance_score=perf_score,
            status=status,
            failure_mode=failure_mode,
            is_viable=is_viable,
            is_censored=is_censored,
            censor_bound_hours=censor_bound,
            data_origin=origin,
            source_filename=fname,
            source_sha256=sha,
            timestamp=ts,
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
    prior_observations: List[Union[OptimizationObservation, "FormulatedCellResult"]] = Field(
        default_factory=list
    )

    @field_serializer("prior_observations")
    def _serialize_prior_observations(
        self,
        value: List[Union[OptimizationObservation, "FormulatedCellResult"]],
        info: SerializationInfo,
    ) -> List[Dict[str, Any]]:
        dump_mode = "json" if info.mode == "json" else "python"
        serialized: List[Dict[str, Any]] = []
        for item in value:
            if isinstance(item, OptimizationObservation):
                serialized.append(item.model_dump(mode=dump_mode))
            elif isinstance(item, FormulatedCellResult):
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


# =====================================================================
# Phase 3: Autonomous Electrochemical Characterization & Failure Analysis
# =====================================================================

class ElectrochemicalTechnique(str, Enum):
    GALVANOSTATIC_SYMMETRIC = "galvanostatic_symmetric"
    GALVANOSTATIC_ASYMMETRIC = "galvanostatic_asymmetric"
    GALVANOSTATIC_FULL_CELL = "galvanostatic_full_cell"
    LSV = "lsv"
    EIS = "eis"
    CV = "cv"
    UNKNOWN = "unknown"

    def __str__(self) -> str:
        return self.value


class ElectrodeGeometry(BaseModel):
    area_cm2: float = Field(default=1.13097, gt=0.0, allow_inf_nan=False)
    diameter_mm: Optional[float] = Field(default=None, gt=0.0, allow_inf_nan=False)
    active_mass_mg: Optional[float] = Field(default=None, gt=0.0, allow_inf_nan=False)
    anode_material: Optional[str] = "Zn foil"
    cathode_material: Optional[str] = None


class CyclerRawData(BaseModel):
    time_s: List[float] = Field(default_factory=list)
    voltage_v: List[float] = Field(default_factory=list)
    current_ma: List[float] = Field(default_factory=list)
    step_index: Optional[List[int]] = None
    cycle_number: Optional[List[int]] = None
    capacity_charge_mah: Optional[List[float]] = None
    capacity_discharge_mah: Optional[List[float]] = None
    frequency_hz: Optional[List[float]] = None
    z_real_ohm: Optional[List[float]] = None
    z_imag_ohm: Optional[List[float]] = None
    coulombic_efficiency: Optional[List[float]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_array_lengths(self) -> "CyclerRawData":
        ts_lengths = {
            name: len(arr)
            for name, arr in (
                ("time_s", self.time_s),
                ("voltage_v", self.voltage_v),
                ("current_ma", self.current_ma),
            )
            if len(arr) > 0
        }
        if len(set(ts_lengths.values())) > 1:
            raise ValueError(
                f"CyclerRawData time-series arrays have mismatched lengths: {ts_lengths}"
            )

        eis_lengths = {
            name: len(arr)
            for name, arr in (
                ("frequency_hz", self.frequency_hz),
                ("z_real_ohm", self.z_real_ohm),
                ("z_imag_ohm", self.z_imag_ohm),
            )
            if arr is not None and len(arr) > 0
        }
        if len(set(eis_lengths.values())) > 1:
            raise ValueError(
                f"CyclerRawData EIS arrays have mismatched lengths: {eis_lengths}"
            )
        return self


class NormalizedElectrochemicalData(BaseModel):
    time_s: List[float] = Field(default_factory=list)
    display_time: List[float] = Field(default_factory=list)
    time_unit: str = "h"
    voltage_v: List[float] = Field(default_factory=list)
    current_ma: List[float] = Field(default_factory=list)
    current_density_ma_cm2: List[float] = Field(default_factory=list)
    capacity_mah: List[float] = Field(default_factory=list)
    areal_capacity_mah_cm2: List[float] = Field(default_factory=list)
    specific_capacity_mah_g: Optional[List[float]] = None
    dq_dv: Optional[List[float]] = None
    step_index: Optional[List[int]] = None
    cycle_number: Optional[List[int]] = None
    capacity_charge_mah: Optional[List[float]] = None
    capacity_discharge_mah: Optional[List[float]] = None
    coulombic_efficiency: Optional[List[float]] = None
    rest_trimmed_seconds: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_array_lengths(self) -> "NormalizedElectrochemicalData":
        channels = (
            ("time_s", self.time_s),
            ("display_time", self.display_time),
            ("voltage_v", self.voltage_v),
            ("current_ma", self.current_ma),
            ("current_density_ma_cm2", self.current_density_ma_cm2),
            ("capacity_mah", self.capacity_mah),
            ("areal_capacity_mah_cm2", self.areal_capacity_mah_cm2),
            ("specific_capacity_mah_g", self.specific_capacity_mah_g),
            ("dq_dv", self.dq_dv),
        )
        non_empty = {
            name: len(arr) for name, arr in channels if arr is not None and len(arr) > 0
        }
        if len(set(non_empty.values())) > 1:
            raise ValueError(
                f"NormalizedElectrochemicalData arrays have mismatched lengths: {non_empty}"
            )
        return self


class SymmetricCellCycleMetric(BaseModel):
    cycle_number: int
    stripping_plateau_v: float
    plating_plateau_v: float
    overpotential_mv: float
    voltage_hysteresis_mv: float
    areal_capacity_mah_cm2: float


class ActiveCyclingMetrics(_DictCompatModel):
    mean_overpotential_mv: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    mean_hysteresis_mv: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    active_lifespan_hours: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    active_cycles: int = Field(default=0, ge=0)
    data_points: int = Field(default=0, ge=0)
    performance_score: Optional[float] = Field(default=None, allow_inf_nan=False)


class TotalTestSummary(_DictCompatModel):
    nominal_duration_hours: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    total_data_points: int = Field(default=0, ge=0)
    failure_mode: str = "none"
    failure_time_hours: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    failure_cycle: Optional[int] = Field(default=None, ge=0)
    short_circuit_detected: bool = False
    diagnostic_message: Optional[str] = None


class SymmetricCellAnalysis(BaseModel):
    technique: str = "galvanostatic_symmetric"
    total_cycles: int = Field(ge=0)
    total_lifespan_hours: float = Field(ge=0.0, allow_inf_nan=False)
    mean_overpotential_mv: float = Field(ge=0.0, allow_inf_nan=False)
    mean_hysteresis_mv: float = Field(ge=0.0, allow_inf_nan=False)
    short_circuit_detected: bool = False
    soft_short_detected: bool = False
    failure_cycle: Optional[int] = Field(default=None, ge=0)
    failure_time_hours: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    failure_mode: str = "none"
    cycle_metrics: List[SymmetricCellCycleMetric] = Field(default_factory=list)
    active_cycling_metrics: Optional[ActiveCyclingMetrics] = None
    total_test_summary: Optional[TotalTestSummary] = None


class AsymmetricHalfCellCycleMetric(BaseModel):
    cycle_number: int
    plating_capacity_mah_cm2: float
    stripping_capacity_mah_cm2: float
    coulombic_efficiency_percent: float
    nucleation_overpotential_mv: float
    plateau_overpotential_mv: float


class AsymmetricHalfCellAnalysis(BaseModel):
    technique: str = "galvanostatic_asymmetric"
    total_cycles: int = Field(ge=0)
    average_ce_percent: float
    final_ce_percent: float
    cumulative_capacity_mah_cm2: float
    mean_nucleation_overpotential_mv: float
    cycle_metrics: List[AsymmetricHalfCellCycleMetric] = Field(default_factory=list)
    anomalous_ce_detected: bool = False
    warnings: List[str] = Field(default_factory=list)


class FullCellAnalysis(BaseModel):
    technique: str = "galvanostatic_full_cell"
    initial_discharge_capacity_mah_g: float
    final_discharge_capacity_mah_g: float
    capacity_retention_percent: float
    average_coulombic_efficiency_percent: Optional[float] = None
    energy_efficiency_percent: Optional[float] = None
    average_energy_efficiency_percent: Optional[float] = None
    total_cycles: int = Field(ge=0)
    capacity_unit: str = "mAh/g"
    cycle_numbers: List[int] = Field(default_factory=list)
    discharge_capacities_mah_g: List[float] = Field(default_factory=list)
    coulombic_efficiencies: List[Optional[float]] = Field(default_factory=list)
    energy_efficiencies: List[Optional[float]] = Field(default_factory=list)
    anomalous_ce_detected: bool = False
    warnings: List[str] = Field(default_factory=list)


class LSVAnalysis(BaseModel):
    technique: str = "lsv"
    her_onset_potential_v: Optional[float] = None
    her_current_density_threshold_ma_cm2: float = 1.0
    corrosion_potential_ecorr_v: Optional[float] = None
    corrosion_current_jcorr_ma_cm2: Optional[float] = None
    tafel_slope_cathodic_mv_per_dec: Optional[float] = None
    tafel_slope_anodic_mv_per_dec: Optional[float] = None
    electrochemical_stability_window_v: Optional[float] = None


class EISAnalysis(BaseModel):
    technique: str = "eis"
    solution_resistance_rs_ohm: Optional[float] = None
    charge_transfer_resistance_rct_ohm: Optional[float] = None
    characteristic_frequency_hz: Optional[float] = None
    equivalent_circuit: str = "R(RQ)"


class CVAnalysis(BaseModel):
    technique: str = "cv"
    anodic_peak_potential_epa_v: Optional[float] = None
    cathodic_peak_potential_epc_v: Optional[float] = None
    anodic_peak_current_ipa_ma: Optional[float] = None
    cathodic_peak_current_ipc_ma: Optional[float] = None
    peak_separation_delta_ep_mv: Optional[float] = None
    current_ratio_ipa_ipc: Optional[float] = None
    plating_onset_potential_v: Optional[float] = None
    stripping_onset_potential_v: Optional[float] = None
    nucleation_overpotential_mv: Optional[float] = None


class ElectrochemicalAnalysisReport(BaseModel):
    sample_id: str
    file_source: str
    technique: ElectrochemicalTechnique
    geometry: ElectrodeGeometry
    processed_data: NormalizedElectrochemicalData
    symmetric_cell: Optional[SymmetricCellAnalysis] = None
    asymmetric_cell: Optional[AsymmetricHalfCellAnalysis] = None
    full_cell: Optional[FullCellAnalysis] = None
    lsv: Optional[LSVAnalysis] = None
    eis: Optional[EISAnalysis] = None
    cv: Optional[CVAnalysis] = None
    summary_metrics: Dict[str, Any] = Field(default_factory=dict)
    active_cycling_metrics: Optional[ActiveCyclingMetrics] = None
    total_test_summary: Optional[TotalTestSummary] = None
    visualization_html_path: Optional[str] = None
    created_at: Optional[str] = None

    @model_validator(mode="after")
    def _sync_symmetric_dual_tier_metrics(self) -> "ElectrochemicalAnalysisReport":
        if self.symmetric_cell is not None:
            if (
                self.active_cycling_metrics is None
                and self.symmetric_cell.active_cycling_metrics is not None
            ):
                self.active_cycling_metrics = self.symmetric_cell.active_cycling_metrics
            if (
                self.total_test_summary is None
                and self.symmetric_cell.total_test_summary is not None
            ):
                self.total_test_summary = self.symmetric_cell.total_test_summary
        return self


# =====================================================================
# End-to-End Campaign & Formulated Cell Results
# =====================================================================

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
    def _sync_data_origin(self) -> "FormulatedCellResult":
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
    def _sync_campaign_references(self) -> "CampaignResult":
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


DoEPlan.model_rebuild()
CampaignResult.model_rebuild()
WetLabCampaignSnapshot.model_rebuild()
