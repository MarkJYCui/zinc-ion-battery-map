"""Phase 3 schemas: electrochemical raw traces, normalized data, and technique analysis reports."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator

from schemas.common import _DictCompatModel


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
    def _validate_array_lengths(self) -> CyclerRawData:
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
    def _validate_array_lengths(self) -> NormalizedElectrochemicalData:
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
    mean_nucleation_overpotential_mv: Optional[float] = None
    cycle_metrics: List[AsymmetricHalfCellCycleMetric] = Field(default_factory=list)
    anomalous_ce_detected: bool = False
    short_circuit_detected: bool = False
    failure_mode: str = "none"
    failure_cycle: Optional[int] = Field(default=None, ge=0)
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
    failure_mode: str = "none"
    eol_80_cycle: Optional[int] = Field(default=None, ge=0)
    sudden_death_cycle: Optional[int] = Field(default=None, ge=0)
    overcharge_short_detected: bool = False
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
    cv: Optional[CVAnalysis] = None
    summary_metrics: Dict[str, Any] = Field(default_factory=dict)
    active_cycling_metrics: Optional[ActiveCyclingMetrics] = None
    total_test_summary: Optional[TotalTestSummary] = None
    visualization_html_path: Optional[str] = None
    created_at: Optional[str] = None

    @model_validator(mode="after")
    def _sync_symmetric_dual_tier_metrics(self) -> ElectrochemicalAnalysisReport:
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


__all__ = [
    "ActiveCyclingMetrics",
    "AsymmetricHalfCellAnalysis",
    "AsymmetricHalfCellCycleMetric",
    "CVAnalysis",
    "CyclerRawData",
    "ElectrochemicalAnalysisReport",
    "ElectrochemicalTechnique",
    "ElectrodeGeometry",
    "FullCellAnalysis",
    "LSVAnalysis",
    "NormalizedElectrochemicalData",
    "SymmetricCellAnalysis",
    "SymmetricCellCycleMetric",
    "TotalTestSummary",
]
