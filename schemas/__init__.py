"""Modular Pydantic v2 schema package for the Zinc-Ion Battery MAP.

Organized by workflow phase:
- `schemas.common`: numeric coercion & lightweight dict-compat base model
- `schemas.discovery`: Phase 1 literature extraction & candidate molecules
- `schemas.electrochemistry`: Phase 3 cycler traces & 6-technique analysis reports
- `schemas.formulation`: Phase 2 concentration anchor, DoE/BO plans, observations & OT-2 schedules
- `schemas.campaign`: end-to-end cell results, campaign dossiers & wet-lab snapshots
"""

from __future__ import annotations

from schemas.common import _DictCompatModel, _coerce_optional_float
from schemas.discovery import (
    CandidateMolecule,
    Concentration,
    CyclingCondition,
    ElectrolyteCompatibilityDetail,
    ExtractedAdditive,
    ExtractionResult,
    PaperMetadata,
    PerformanceMetrics,
    ZincIonBatteryContext,
)
from schemas.electrochemistry import (
    ActiveCyclingMetrics,
    AsymmetricHalfCellAnalysis,
    AsymmetricHalfCellCycleMetric,
    CVAnalysis,
    CyclerRawData,
    EISAnalysis,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    FullCellAnalysis,
    LSVAnalysis,
    NormalizedElectrochemicalData,
    SymmetricCellAnalysis,
    SymmetricCellCycleMetric,
    TotalTestSummary,
)
from schemas.formulation import (
    BOCandidateSuggestion,
    BODiagnostics,
    ConcentrationAnchor,
    DispensingSchedule,
    DoEParameter,
    DoEPlan,
    FormulationConstraints,
    FormulationPoint,
    ObservationStatus,
    OptimizationObservation,
    RoboticVial,
)
from schemas.campaign import (
    CampaignResult,
    FormulatedCellResult,
    WetLabCampaignSnapshot,
)

__all__ = [
    "ActiveCyclingMetrics",
    "AsymmetricHalfCellAnalysis",
    "AsymmetricHalfCellCycleMetric",
    "BOCandidateSuggestion",
    "BODiagnostics",
    "CVAnalysis",
    "CampaignResult",
    "CandidateMolecule",
    "Concentration",
    "ConcentrationAnchor",
    "CyclerRawData",
    "CyclingCondition",
    "DispensingSchedule",
    "DoEParameter",
    "DoEPlan",
    "EISAnalysis",
    "ElectrochemicalAnalysisReport",
    "ElectrochemicalTechnique",
    "ElectrodeGeometry",
    "ElectrolyteCompatibilityDetail",
    "ExtractedAdditive",
    "ExtractionResult",
    "FormulatedCellResult",
    "FormulationConstraints",
    "FormulationPoint",
    "FullCellAnalysis",
    "LSVAnalysis",
    "NormalizedElectrochemicalData",
    "ObservationStatus",
    "OptimizationObservation",
    "PaperMetadata",
    "PerformanceMetrics",
    "RoboticVial",
    "SymmetricCellAnalysis",
    "SymmetricCellCycleMetric",
    "TotalTestSummary",
    "WetLabCampaignSnapshot",
    "ZincIonBatteryContext",
    "_DictCompatModel",
    "_coerce_optional_float",
]
