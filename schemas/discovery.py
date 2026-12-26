"""Phase 1 schemas: literature discovery, LLM additive extraction, and molecular candidates."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

from schemas.common import _coerce_optional_float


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
    status_code: Optional[str] = Field(
        default=None,
        description="Canonical language-neutral compatibility status code ('validated', 'highly_compatible', 'compatible', 'caution')",
    )
    eff_code: Optional[str] = Field(
        default=None,
        description="Canonical language-neutral expected effectiveness code ('high', 'moderate', 'conditional')",
    )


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
        default=None,
        description="Material used for cathode (e.g., V2O5, MnO2)",
    )
    cell_format: str = Field(
        default="Symmetric",
        description="Type of cell assembled (e.g., Symmetric, Asymmetric, Full cell)",
    )
    temperature_celsius: Optional[float] = Field(
        default=None,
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
    iupac_name: Optional[str] = Field(default=None, description="Formal IUPAC name if available")
    smiles: Optional[str] = Field(default=None, description="SMILES string representation of the additive")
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
        default=None,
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


__all__ = [
    "CandidateMolecule",
    "Concentration",
    "CyclingCondition",
    "ElectrolyteCompatibilityDetail",
    "ExtractedAdditive",
    "ExtractionResult",
    "PaperMetadata",
    "PerformanceMetrics",
    "ZincIonBatteryContext",
]
