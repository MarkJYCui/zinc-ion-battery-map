"""
Autonomous Electrochemical Characterization CLI & Orchestration Engine.
Phase 3 of the Materials Acceleration Platform (MAP) for aqueous Zinc-Ion Batteries.

Usage:
    python -m analysis.analyzer_cli --file data/cycler_export.csv --technique auto --area-cm2 1.13
    python -m analysis.analyzer_cli --watch-dir ./cycler_inbox --output-json reports/summary.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar, Union

import numpy as np

from analysis.ingestion.watchdog import CyclerWatchdog
from analysis.parsers import parse_cycler_file
from analysis.processing.normalizer import ElectrochemicalNormalizer
from analysis.techniques.cv import CVAnalyzer
from analysis.techniques.galvanostatic import (
    AsymmetricCellAnalyzer,
    FullCellAnalyzer,
    SymmetricCellAnalyzer,
    compute_current_threshold,
)
from analysis.techniques.lsv import LSVAnalyzer
from analysis.visualization.plot_engine import ElectrochemicalPlotEngine
from models import (
    AsymmetricHalfCellAnalysis,
    CVAnalysis,
    CyclerRawData,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    FullCellAnalysis,
    LSVAnalysis,
    NormalizedElectrochemicalData,
    SymmetricCellAnalysis,
)
from orchestration.scoring import resolve_active_symmetric_metric, resolve_full_cell_ee

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


@dataclass(frozen=True)
class AnalysisOptions:
    """Typed option bundle for `run_analysis` (optional alternative to 15 positional/keyword args)."""

    technique_str: str = "auto"
    area_cm2: float = 1.13097
    active_mass_mg: Optional[float] = None
    drop_rest_min: Optional[float] = None
    output_json: Optional[str] = None
    output_html: Optional[str] = None
    output_dir: Optional[Union[str, Path]] = None
    no_html: bool = False
    max_time_hours: Optional[float] = None
    max_cycles: Optional[int] = None
    time_window: Optional[Sequence[float]] = None
    trim_post_failure: bool = False
    sample_id: Optional[str] = None
    file_source: Optional[str] = None
    polarization_cutoff_v: Optional[float] = None
    short_circuit_threshold_mv: Optional[float] = None
    plating_polarity: Optional[int] = None

    @classmethod
    def from_namespace(
        cls,
        parsed: argparse.Namespace,
        *,
        output_json: Optional[str] = None,
        output_html: Optional[str] = None,
    ) -> AnalysisOptions:
        return cls(
            technique_str=str(getattr(parsed, "technique", "auto")),
            area_cm2=float(getattr(parsed, "area_cm2", 1.13097)),
            active_mass_mg=getattr(parsed, "active_mass_mg", None),
            drop_rest_min=getattr(parsed, "drop_rest_min", None),
            output_json=output_json if output_json is not None else getattr(parsed, "output_json", None),
            output_html=output_html if output_html is not None else getattr(parsed, "output_html", None),
            output_dir=getattr(parsed, "output_dir", None),
            no_html=bool(getattr(parsed, "no_html", False)),
            max_time_hours=getattr(parsed, "max_time_hours", None),
            max_cycles=getattr(parsed, "max_cycles", None),
            time_window=getattr(parsed, "time_window", None),
            trim_post_failure=bool(getattr(parsed, "trim_post_failure", False)),
            polarization_cutoff_v=getattr(parsed, "polarization_cutoff_v", None),
            short_circuit_threshold_mv=getattr(parsed, "short_circuit_threshold_mv", None),
            plating_polarity=getattr(parsed, "plating_polarity", None),
        )


@dataclass(frozen=True)
class _TechniqueDispatchResult:
    symmetric_cell: Optional[SymmetricCellAnalysis] = None
    asymmetric_cell: Optional[AsymmetricHalfCellAnalysis] = None
    full_cell: Optional[FullCellAnalysis] = None
    lsv: Optional[LSVAnalysis] = None
    cv: Optional[CVAnalysis] = None
    summary_metrics: Dict[str, Any] = field(default_factory=dict)
    truncated_json_data: Optional[NormalizedElectrochemicalData] = None


def _is_galvanostatic_current(i_arr: np.ndarray[Any, Any]) -> bool:
    """Detect piecewise-constant galvanostatic current steps vs continuous potentiodynamic current."""
    abs_i = np.abs(i_arr)
    max_abs_i = float(np.max(abs_i)) if len(abs_i) > 0 else 0.0
    if max_abs_i <= 1e-9:
        return False

    active_thresh = max(1e-6, 0.05 * max_abs_i)
    active_mask = abs_i > active_thresh
    active_abs = abs_i[active_mask]
    if len(active_abs) < 4:
        return False

    mean_a = float(np.mean(active_abs))
    med_a = float(np.median(active_abs))
    std_a = float(np.std(active_abs))
    q75, q25 = np.percentile(active_abs, [75, 25])
    iqr_a = float(q75 - q25)

    if mean_a > 0 and (std_a / mean_a < 0.15 or (med_a > 0 and iqr_a / med_a < 0.15)):
        return True

    same_sign_active = active_mask[:-1] & active_mask[1:] & (np.sign(i_arr[:-1]) == np.sign(i_arr[1:]))
    if int(np.sum(same_sign_active)) >= 6:
        i0 = i_arr[:-1][same_sign_active]
        i1 = i_arr[1:][same_sign_active]
        rel_step = np.abs(i1 - i0) / np.maximum(np.maximum(np.abs(i0), np.abs(i1)), 1e-9)
        if float(np.mean(rel_step < 0.03)) >= 0.72:
            return True

    return False


def _is_triangular_voltage_scan(
    v_arr: np.ndarray[Any, Any],
    t_arr: Optional[np.ndarray[Any, Any]],
) -> bool:
    """Detect constant-scan-rate cyclic voltammetry (linear triangular dV/dt with reversals)."""
    n = len(v_arr)
    if n < 8:
        return False
    delta_v = float(np.max(v_arr) - np.min(v_arr))
    if delta_v < 0.05:
        return False

    dv = np.diff(v_arr)
    sig_mask = np.abs(dv) > max(1e-5, 1e-4 * delta_v)
    if int(np.sum(sig_mask)) < max(6, int(0.60 * len(dv))):
        return False

    sig_dv = dv[sig_mask]
    if min(float(np.mean(sig_dv > 0)), float(np.mean(sig_dv < 0))) < 0.12:
        return False

    if t_arr is not None and len(t_arr) == n:
        dt = np.diff(t_arr)
        valid_rate = sig_mask & np.isfinite(dt) & (dt > 1e-9)
        rates = np.abs(dv[valid_rate] / dt[valid_rate]) if int(np.sum(valid_rate)) >= 6 else np.abs(sig_dv)
    else:
        rates = np.abs(sig_dv)

    med_rate = float(np.median(rates))
    if med_rate <= 0.0:
        return False
    q75, q25 = np.percentile(rates, [75, 25])
    return float(q75 - q25) / med_rate < 0.35


def _is_eis_dataset(raw_data: CyclerRawData, filename_lower: str) -> bool:
    if not (raw_data.z_real_ohm is not None and len(raw_data.z_real_ohm) > 0):
        return False
    return bool(
        (raw_data.frequency_hz is not None and len(raw_data.frequency_hz) > 0)
        or (raw_data.z_imag_ohm is not None and len(raw_data.z_imag_ohm) > 0)
        or any(k in filename_lower for k in ("_eis", "-eis", ".eis", "peis", "geis"))
    )


def _is_cycle_summary_dataset(raw_data: CyclerRawData) -> bool:
    if raw_data.metadata.get("is_cycle_summary"):
        return True
    if raw_data.cycle_number is None or len(raw_data.cycle_number) < 2:
        return False
    if raw_data.capacity_discharge_mah is None and raw_data.coulombic_efficiency is None:
        return False
    if len(set(raw_data.cycle_number)) != len(raw_data.cycle_number):
        return False
    v_check = np.asarray(raw_data.voltage_v, dtype=float) if raw_data.voltage_v else np.array([])
    v_fin = v_check[np.isfinite(v_check)]
    return len(v_fin) == 0 or float(np.ptp(v_fin)) < 1e-6


def _is_monotonic_lsv(
    v_arr: np.ndarray[Any, Any],
    i_arr: np.ndarray[Any, Any],
    delta_v: float,
) -> bool:
    if delta_v <= 0.05:
        return False
    v_for_lsv = v_arr
    i_for_lsv = i_arr
    if len(v_arr) > 10:
        win = min(10, max(3, len(v_arr) // 5))
        start_idx = int(np.argmin(v_arr[:win])) if v_arr[-1] >= v_arr[0] else int(np.argmax(v_arr[:win]))
        if start_idx < len(v_arr) - 5:
            v_for_lsv = v_arr[start_idx:]
            i_for_lsv = i_arr[start_idx:]

    v_diffs = np.diff(v_for_lsv)
    act_diffs = v_diffs[np.abs(v_diffs) > max(0.0002, 1e-4 * delta_v)]
    if len(act_diffs) < 8:
        return False
    pos_ratio = float(np.sum(act_diffs > 0.0)) / len(act_diffs)
    neg_ratio = float(np.sum(act_diffs < 0.0)) / len(act_diffs)
    return (pos_ratio > 0.90 or neg_ratio > 0.90) and not _is_galvanostatic_current(i_for_lsv)


def _classify_galvanostatic_or_cv(
    v_arr: np.ndarray[Any, Any],
    min_v: float,
    max_v: float,
    delta_v: float,
    has_bipolar_i: bool,
    is_galv: bool,
) -> ElectrochemicalTechnique:
    q05, q10, q90, q95 = np.percentile(v_arr, [5, 10, 90, 95])

    if min_v < -0.002 and max_v > 0.002:
        sym_10_90 = abs(float(q90 + q10)) / max(float(q90 - q10), 1e-9)
        sym_05_95 = abs(float(q95 + q05)) / max(float(q95 - q05), 1e-9)
        sym_minmax = abs(max_v + min_v) / max(delta_v, 1e-9)

        if q10 < 0.0 < q90 and sym_10_90 < 0.35 and (sym_05_95 < 0.40 or sym_minmax < 0.40):
            return ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC
        if abs(min_v) < 0.15 and abs(max_v) < 0.15 and sym_minmax < 0.40:
            return ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC
        if not is_galv and len(v_arr) >= 8:
            return ElectrochemicalTechnique.CV
        return ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC

    if float(q05) >= -0.01 and max_v > 0.25:
        if is_galv or len(v_arr) < 8 or has_bipolar_i:
            return ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL
        return ElectrochemicalTechnique.CV

    if has_bipolar_i and max(abs(min_v), abs(max_v)) < 0.15:
        return ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC

    return ElectrochemicalTechnique.CV if delta_v >= 0.02 else ElectrochemicalTechnique.UNKNOWN


def detect_technique(raw_data: CyclerRawData) -> ElectrochemicalTechnique:
    """Infer electrochemical technique automatically from raw data profiles and signal dynamics."""
    fn = str(raw_data.metadata.get("source_file", "")).lower()

    if _is_eis_dataset(raw_data, fn):
        return ElectrochemicalTechnique.EIS
    if _is_cycle_summary_dataset(raw_data):
        return ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL

    if not raw_data.voltage_v or not raw_data.current_ma or len(raw_data.voltage_v) < 2:
        return ElectrochemicalTechnique.UNKNOWN

    v_raw = np.asarray(raw_data.voltage_v, dtype=float)
    i_raw = np.asarray(raw_data.current_ma, dtype=float)
    finite_mask = np.isfinite(v_raw) & np.isfinite(i_raw)
    if int(np.sum(finite_mask)) < 2:
        return ElectrochemicalTechnique.UNKNOWN

    v_arr = v_raw[finite_mask]
    i_arr = i_raw[finite_mask]
    t_arr: Optional[np.ndarray[Any, Any]] = None
    if raw_data.time_s and len(raw_data.time_s) == len(v_raw):
        t_cand = np.asarray(raw_data.time_s, dtype=float)[finite_mask]
        if np.all(np.isfinite(t_cand)):
            t_arr = t_cand

    min_v = float(np.min(v_arr))
    max_v = float(np.max(v_arr))
    delta_v = max_v - min_v

    i_pol_thresh = compute_current_threshold(i_arr)
    has_bipolar_i = bool(np.any(i_arr > i_pol_thresh)) and bool(np.any(i_arr < -i_pol_thresh))

    if any(k in fn for k in ("_lsv", "-lsv", ".lsv", "lsv_")) and delta_v > 0.05:
        return ElectrochemicalTechnique.LSV
    if any(k in fn for k in ("_cv", "-cv", ".cv", "cv_")) and delta_v > 0.02:
        return ElectrochemicalTechnique.CV
    if delta_v < 0.02 and not has_bipolar_i:
        return ElectrochemicalTechnique.UNKNOWN

    is_galv = _is_galvanostatic_current(i_arr)
    if _is_monotonic_lsv(v_arr, i_arr, delta_v):
        return ElectrochemicalTechnique.LSV
    if not is_galv and _is_triangular_voltage_scan(v_arr, t_arr):
        return ElectrochemicalTechnique.CV

    return _classify_galvanostatic_or_cv(v_arr, min_v, max_v, delta_v, has_bipolar_i, is_galv)


def _filter_optional_list(lst: Optional[List[_T]], indices: np.ndarray[Any, Any], n: int) -> Optional[List[_T]]:
    if lst is None or len(lst) != n:
        return lst
    return [lst[int(i)] for i in indices]


def _filter_required_list(lst: List[_T], indices: np.ndarray[Any, Any], n: int) -> List[_T]:
    if len(lst) != n:
        return lst
    return [lst[int(i)] for i in indices]


def truncate_normalized_data(
    data: NormalizedElectrochemicalData,
    max_time_hours: Optional[float] = None,
    max_cycles: Optional[int] = None,
    time_window: Optional[Union[Sequence[float], Tuple[float, float]]] = None,
) -> NormalizedElectrochemicalData:
    """Manually truncate normalized electrochemical data by time, window, or cycle count."""
    n = len(data.time_s)
    if n == 0:
        return data

    mask = np.ones(n, dtype=bool)
    t_arr = np.asarray(data.time_s, dtype=float)

    if max_time_hours is not None:
        mask = mask & (t_arr <= max_time_hours * 3600.0)
    if time_window is not None and len(time_window) == 2:
        mask = mask & (t_arr >= float(time_window[0]) * 3600.0) & (t_arr <= float(time_window[1]) * 3600.0)
    if max_cycles is not None and data.cycle_number is not None and len(data.cycle_number) == n:
        mask = mask & (np.asarray(data.cycle_number) <= max_cycles)

    if np.all(mask):
        return data

    indices = np.where(mask)[0]
    return NormalizedElectrochemicalData(
        time_s=_filter_required_list(data.time_s, indices, n),
        voltage_v=_filter_required_list(data.voltage_v, indices, n),
        current_ma=_filter_required_list(data.current_ma, indices, n),
        current_density_ma_cm2=_filter_required_list(data.current_density_ma_cm2, indices, n),
        capacity_mah=_filter_required_list(data.capacity_mah, indices, n),
        capacity_charge_mah=_filter_optional_list(data.capacity_charge_mah, indices, n),
        capacity_discharge_mah=_filter_optional_list(data.capacity_discharge_mah, indices, n),
        coulombic_efficiency=_filter_optional_list(data.coulombic_efficiency, indices, n),
        areal_capacity_mah_cm2=_filter_required_list(data.areal_capacity_mah_cm2, indices, n),
        specific_capacity_mah_g=_filter_optional_list(data.specific_capacity_mah_g, indices, n),
        dq_dv=_filter_optional_list(data.dq_dv, indices, n),
        cycle_number=_filter_optional_list(data.cycle_number, indices, n),
        step_index=_filter_optional_list(data.step_index, indices, n),
        display_time=_filter_required_list(data.display_time, indices, n),
        time_unit=data.time_unit,
        rest_trimmed_seconds=data.rest_trimmed_seconds,
        metadata=data.metadata.copy(),
    )


def _dispatch_technique_analysis(
    technique: ElectrochemicalTechnique,
    raw_data: CyclerRawData,
    normalized_data: NormalizedElectrochemicalData,
    *,
    trim_post_failure: bool,
    polarization_cutoff_v: Optional[float] = None,
    short_circuit_threshold_mv: Optional[float] = None,
    plating_polarity: Optional[int] = None,
) -> _TechniqueDispatchResult:
    if technique == ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC:
        symm_kwargs: Dict[str, Any] = {}
        if short_circuit_threshold_mv is not None:
            symm_kwargs["short_circuit_threshold_mv"] = float(short_circuit_threshold_mv)
        if polarization_cutoff_v is not None:
            symm_kwargs["polarization_cutoff_v"] = float(polarization_cutoff_v)
        symm_res = SymmetricCellAnalyzer(**symm_kwargs).analyze(normalized_data)
        active_lifespan_h = resolve_active_symmetric_metric(
            symm_res, "active_lifespan_hours", "total_lifespan_hours"
        )
        active_overpot_mv = resolve_active_symmetric_metric(
            symm_res, "mean_overpotential_mv", "mean_overpotential_mv"
        )
        active_hyst_mv = resolve_active_symmetric_metric(
            symm_res, "mean_hysteresis_mv", "mean_hysteresis_mv"
        )
        active_cycles = resolve_active_symmetric_metric(symm_res, "active_cycles", "total_cycles")
        summary_metrics: Dict[str, Any] = {
            "active_cycles": active_cycles,
            "total_cycles": symm_res.total_cycles,
            "active_lifespan_hours": active_lifespan_h,
            "lifespan_h": active_lifespan_h,
            "total_lifespan_hours": symm_res.total_lifespan_hours,
            "mean_overpotential_mv": active_overpot_mv,
            "mean_hysteresis_mv": active_hyst_mv,
            "short_circuit": symm_res.short_circuit_detected,
            "soft_short": symm_res.soft_short_detected,
            "failure_mode": symm_res.failure_mode,
            "failure_cycle": symm_res.failure_cycle,
            "failure_time_hours": symm_res.failure_time_hours,
        }
        truncated_json_data: Optional[NormalizedElectrochemicalData] = None
        if (
            trim_post_failure
            and symm_res.failure_time_hours is not None
            and (symm_res.short_circuit_detected or symm_res.failure_mode != "none")
        ):
            t_offset_h = (normalized_data.time_s[0] / 3600.0) if normalized_data.time_s else 0.0
            truncated_json_data = truncate_normalized_data(
                normalized_data,
                max_time_hours=t_offset_h + symm_res.failure_time_hours,
            )
        return _TechniqueDispatchResult(
            symmetric_cell=symm_res,
            summary_metrics=summary_metrics,
            truncated_json_data=truncated_json_data,
        )

    if technique == ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC:
        asym_kwargs: Dict[str, Any] = {}
        if plating_polarity is not None:
            asym_kwargs["plating_polarity"] = int(plating_polarity)
        if short_circuit_threshold_mv is not None:
            asym_kwargs["short_circuit_threshold_mv"] = float(short_circuit_threshold_mv)
        asymm_res = AsymmetricCellAnalyzer(**asym_kwargs).analyze(normalized_data)
        return _TechniqueDispatchResult(
            asymmetric_cell=asymm_res,
            summary_metrics={
                "total_cycles": asymm_res.total_cycles,
                "average_ce_percent": asymm_res.average_ce_percent,
                "final_ce_percent": asymm_res.final_ce_percent,
                "mean_nucleation_overpotential_mv": asymm_res.mean_nucleation_overpotential_mv,
                "anomalous_ce_detected": asymm_res.anomalous_ce_detected,
                "short_circuit_detected": asymm_res.short_circuit_detected,
                "failure_mode": asymm_res.failure_mode,
            },
        )

    if technique == ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL:
        fc_res = FullCellAnalyzer().analyze(normalized_data)
        return _TechniqueDispatchResult(
            full_cell=fc_res,
            summary_metrics={
                "total_cycles": fc_res.total_cycles,
                "capacity_unit": fc_res.capacity_unit,
                "capacity_retention_percent": fc_res.capacity_retention_percent,
                "average_ce_percent": fc_res.average_coulombic_efficiency_percent,
                "average_ee_percent": resolve_full_cell_ee(fc_res),
                "anomalous_ce_detected": fc_res.anomalous_ce_detected,
            },
        )

    if technique == ElectrochemicalTechnique.LSV:
        lsv_res = LSVAnalyzer().analyze(normalized_data)
        return _TechniqueDispatchResult(
            lsv=lsv_res,
            summary_metrics={
                "her_onset_v": lsv_res.her_onset_potential_v,
                "ecorr_v": lsv_res.corrosion_potential_ecorr_v,
                "jcorr_ma_cm2": lsv_res.corrosion_current_jcorr_ma_cm2,
                "tafel_slope_cathodic_mv_dec": lsv_res.tafel_slope_cathodic_mv_per_dec,
                "esw_v": lsv_res.electrochemical_stability_window_v,
            },
        )

    if technique == ElectrochemicalTechnique.EIS:
        # Lightweight Auto-Detect marker only; raw EIS fitting is intentionally unsupported.
        return _TechniqueDispatchResult(summary_metrics={})

    if technique == ElectrochemicalTechnique.CV:
        cv_res = CVAnalyzer().analyze(normalized_data)
        return _TechniqueDispatchResult(
            cv=cv_res,
            summary_metrics={
                "epa_v": cv_res.anodic_peak_potential_epa_v,
                "epc_v": cv_res.cathodic_peak_potential_epc_v,
                "delta_ep_mv": cv_res.peak_separation_delta_ep_mv,
                "current_ratio_ipa_ipc": cv_res.current_ratio_ipa_ipc,
                "nucleation_overpotential_mv": cv_res.nucleation_overpotential_mv,
            },
        )

    return _TechniqueDispatchResult(summary_metrics={})


def run_analysis(
    filepath: Union[str, Path],
    technique_str: str = "auto",
    area_cm2: float = 1.13097,
    active_mass_mg: Optional[float] = None,
    drop_rest_min: Optional[float] = None,
    output_json: Optional[str] = None,
    output_html: Optional[str] = None,
    output_dir: Optional[Union[str, Path]] = None,
    no_html: bool = False,
    max_time_hours: Optional[float] = None,
    max_cycles: Optional[int] = None,
    time_window: Optional[List[float]] = None,
    trim_post_failure: bool = False,
    sample_id: Optional[str] = None,
    file_source: Optional[str] = None,
    *,
    polarization_cutoff_v: Optional[float] = None,
    short_circuit_threshold_mv: Optional[float] = None,
    plating_polarity: Optional[int] = None,
    options: Optional[AnalysisOptions] = None,
) -> ElectrochemicalAnalysisReport:
    """Execute end-to-end ingestion, normalization, analysis, and dashboard generation."""
    if options is not None:
        opts = AnalysisOptions(
            technique_str=options.technique_str,
            area_cm2=options.area_cm2,
            active_mass_mg=options.active_mass_mg,
            drop_rest_min=options.drop_rest_min,
            output_json=options.output_json if options.output_json is not None else output_json,
            output_html=options.output_html if options.output_html is not None else output_html,
            output_dir=options.output_dir if options.output_dir is not None else output_dir,
            no_html=options.no_html,
            max_time_hours=options.max_time_hours,
            max_cycles=options.max_cycles,
            time_window=options.time_window,
            trim_post_failure=options.trim_post_failure,
            sample_id=options.sample_id,
            file_source=options.file_source,
            polarization_cutoff_v=(
                options.polarization_cutoff_v
                if options.polarization_cutoff_v is not None
                else polarization_cutoff_v
            ),
            short_circuit_threshold_mv=(
                options.short_circuit_threshold_mv
                if options.short_circuit_threshold_mv is not None
                else short_circuit_threshold_mv
            ),
            plating_polarity=(
                options.plating_polarity
                if options.plating_polarity is not None
                else plating_polarity
            ),
        )
    else:
        opts = AnalysisOptions(
            technique_str=technique_str,
            area_cm2=area_cm2,
            active_mass_mg=active_mass_mg,
            drop_rest_min=drop_rest_min,
            output_json=output_json,
            output_html=output_html,
            output_dir=output_dir,
            no_html=no_html,
            max_time_hours=max_time_hours,
            max_cycles=max_cycles,
            time_window=time_window,
            trim_post_failure=trim_post_failure,
            sample_id=sample_id,
            file_source=file_source,
            polarization_cutoff_v=polarization_cutoff_v,
            short_circuit_threshold_mv=short_circuit_threshold_mv,
            plating_polarity=plating_polarity,
        )

    if opts.polarization_cutoff_v is not None:
        if (
            isinstance(opts.polarization_cutoff_v, bool)
            or not math.isfinite(float(opts.polarization_cutoff_v))
            or float(opts.polarization_cutoff_v) <= 0.0
        ):
            raise ValueError(
                f"polarization_cutoff_v must be a finite positive number, got {opts.polarization_cutoff_v!r}"
            )
    if opts.short_circuit_threshold_mv is not None:
        if (
            isinstance(opts.short_circuit_threshold_mv, bool)
            or not math.isfinite(float(opts.short_circuit_threshold_mv))
            or float(opts.short_circuit_threshold_mv) < 0.0
        ):
            raise ValueError(
                f"short_circuit_threshold_mv must be a finite non-negative number, "
                f"got {opts.short_circuit_threshold_mv!r}"
            )
    if opts.plating_polarity is not None:
        if isinstance(opts.plating_polarity, bool) or opts.plating_polarity not in (-1, 1):
            raise ValueError(f"plating_polarity must be -1 or +1, got {opts.plating_polarity!r}")

    req_technique = str(opts.technique_str or "auto").strip().lower()
    if req_technique == "eis":
        raise ValueError(
            "Automated raw EIS Nyquist analysis is not supported. "
            "Fit impedance spectra in dedicated software such as ZView or RelaxIS, "
            "then enter the fitted R_ct and R_s values in Tab 3 BO Studio under the 'EIS' objective profile."
        )

    path = Path(filepath)
    logger.info("Ingesting cycler file: %s", path.name)
    raw_data = parse_cycler_file(path)

    technique = (
        detect_technique(raw_data)
        if req_technique == "auto"
        else ElectrochemicalTechnique(req_technique)
    )
    if technique == ElectrochemicalTechnique.EIS:
        logger.warning(
            "Auto-detected EIS dataset '%s': automated raw EIS Nyquist fitting is not supported. "
            "Fit equivalent circuits in ZView or RelaxIS and enter fitted R_ct/R_s in Tab 3 BO Studio.",
            path.name,
        )

    is_potentiodynamic_or_eis = technique in {
        ElectrochemicalTechnique.LSV,
        ElectrochemicalTechnique.CV,
        ElectrochemicalTechnique.EIS,
    }
    auto_trim_rest = (
        opts.drop_rest_min > 0
        if opts.drop_rest_min is not None
        else (not is_potentiodynamic_or_eis)
    )

    geometry = ElectrodeGeometry(area_cm2=opts.area_cm2, active_mass_mg=opts.active_mass_mg)
    normalized_data = ElectrochemicalNormalizer(geometry=geometry).process(
        raw_data=raw_data,
        auto_trim_rest=auto_trim_rest,
        drop_rest_min=opts.drop_rest_min,
        compute_dq_dv=not is_potentiodynamic_or_eis,
    )

    if opts.max_time_hours is not None or opts.max_cycles is not None or opts.time_window is not None:
        normalized_data = truncate_normalized_data(
            normalized_data,
            max_time_hours=opts.max_time_hours,
            max_cycles=opts.max_cycles,
            time_window=opts.time_window,
        )

    dispatched = _dispatch_technique_analysis(
        technique,
        raw_data,
        normalized_data,
        trim_post_failure=opts.trim_post_failure,
        polarization_cutoff_v=opts.polarization_cutoff_v,
        short_circuit_threshold_mv=opts.short_circuit_threshold_mv,
        plating_polarity=opts.plating_polarity,
    )

    resolved_sample_id = (
        str(opts.sample_id).strip() if opts.sample_id is not None and str(opts.sample_id).strip() else path.stem
    )
    resolved_file_source = (
        str(opts.file_source).strip()
        if opts.file_source is not None and str(opts.file_source).strip()
        else str(path.name)
    )

    report = ElectrochemicalAnalysisReport(
        sample_id=resolved_sample_id,
        file_source=resolved_file_source,
        technique=technique,
        geometry=geometry,
        processed_data=normalized_data,
        symmetric_cell=dispatched.symmetric_cell,
        asymmetric_cell=dispatched.asymmetric_cell,
        full_cell=dispatched.full_cell,
        lsv=dispatched.lsv,
        cv=dispatched.cv,
        summary_metrics=dispatched.summary_metrics,
        active_cycling_metrics=(
            dispatched.symmetric_cell.active_cycling_metrics if dispatched.symmetric_cell else None
        ),
        total_test_summary=(
            dispatched.symmetric_cell.total_test_summary if dispatched.symmetric_cell else None
        ),
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    if not opts.no_html and technique != ElectrochemicalTechnique.EIS:
        plot_engine = (
            ElectrochemicalPlotEngine(output_dir=opts.output_dir)
            if opts.output_dir
            else ElectrochemicalPlotEngine()
        )
        html_path = plot_engine.render_report(report, output_path=opts.output_html)
        report.visualization_html_path = str(html_path)

    if dispatched.truncated_json_data is not None:
        report.processed_data = dispatched.truncated_json_data

    if opts.output_json:
        out_json_path = Path(opts.output_json)
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        logger.info("JSON analysis report written to: %s", out_json_path)

    return report


def add_analysis_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_output_dir: Optional[str] = None,
    include_watch_dir: bool = True,
) -> argparse.ArgumentParser:
    """Attach canonical Phase 3 analysis CLI arguments (shared by `analyzer_cli` and `main.py run-analysis`)."""
    if include_watch_dir:
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument(
            "--file",
            "-f",
            type=str,
            help="Path to cycler export file (.csv, .txt, .mpt, .xlsx, .mpr).",
        )
        group.add_argument(
            "--watch-dir",
            "-w",
            type=str,
            help="Directory to watch for incoming cycler files.",
        )
    else:
        parser.add_argument(
            "--file",
            "-f",
            type=str,
            required=True,
            help="Path to cycler export file (.csv, .txt, .mpt, .xlsx, .mpr).",
        )

    parser.add_argument(
        "--technique",
        "-t",
        type=lambda s: str(s).strip().lower(),
        choices=(
            "auto",
            "galvanostatic_symmetric",
            "galvanostatic_asymmetric",
            "galvanostatic_full_cell",
            "lsv",
            "cv",
        ),
        default="auto",
        help="Electrochemical technique: auto, galvanostatic_symmetric, galvanostatic_asymmetric, galvanostatic_full_cell, lsv, cv.",
    )
    parser.add_argument(
        "--area-cm2",
        type=float,
        default=1.13097,
        help="Electrode active surface area in cm^2 (default: 1.13097 cm^2 for 12mm disc).",
    )
    parser.add_argument(
        "--active-mass-mg",
        type=float,
        default=None,
        help="Cathode active material mass in mg (for specific capacity in mAh/g).",
    )
    parser.add_argument(
        "--drop-rest-min",
        type=float,
        default=None,
        help="Optional manual rest period trimming duration in minutes.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=default_output_dir,
        help="Output directory for reports and Plotly HTML dashboards.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Destination path for structured JSON analysis report.",
    )
    parser.add_argument(
        "--output-html",
        type=str,
        default=None,
        help="Destination path for standalone Plotly HTML dashboard.",
    )
    parser.add_argument(
        "--no-html",
        action="store_true",
        help="Suppress HTML chart generation.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured ElectrochemicalAnalysisReport JSON directly to stdout.",
    )
    parser.add_argument(
        "--max-time-hours",
        type=float,
        default=None,
        help="Manually truncate the analysis window by elapsed time.",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Manually truncate the analysis window by cycle count.",
    )
    parser.add_argument(
        "--time-window",
        type=float,
        nargs=2,
        default=None,
        help="Analyze an explicit time slice (min_h max_h).",
    )
    parser.add_argument(
        "--trim-post-failure",
        action="store_true",
        help="Strictly crop exported time-series to pre-failure data.",
    )
    parser.add_argument(
        "--polarization-cutoff-v",
        type=float,
        default=None,
        help="Optional symmetric-cell polarization cutoff voltage in V (default: 1.0 V).",
    )
    parser.add_argument(
        "--short-circuit-threshold-mv",
        type=float,
        default=None,
        help="Optional hard short-circuit voltage threshold in mV for symmetric/asymmetric cells (default: 5.0 mV).",
    )
    parser.add_argument(
        "--plating-polarity",
        type=int,
        choices=(-1, 1),
        default=None,
        help="Optional asymmetric Zn||Cu plating current polarity: -1 (cathodic, default) or 1 (inverted leads).",
    )
    return parser


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous Electrochemical Characterization, Parsing & Analysis Engine for ZIBs."
    )
    add_analysis_arguments(parser, default_output_dir=None, include_watch_dir=True)
    return parser.parse_args(args)


def _derive_watch_output_path(
    configured_path: Optional[str],
    incoming_file: Union[str, Path],
    default_suffix: str,
) -> Optional[str]:
    """Derive a per-file output path in `--watch-dir` mode so reports never overwrite each other."""
    if not configured_path:
        return None
    raw = str(configured_path).strip()
    if not raw:
        return None
    base = Path(raw)
    stem = Path(incoming_file).stem or "sample"
    if raw.endswith(("/", "\\")) or base.is_dir() or base.suffix == "":
        return str(base / f"{stem}{default_suffix}")
    return str(base.with_name(f"{base.stem}_{stem}{base.suffix}"))


def _build_watch_callback(parsed: argparse.Namespace) -> Callable[[Path], ElectrochemicalAnalysisReport]:
    """Create a per-file analysis callback for `--watch-dir` with isolated output paths."""
    def _callback(incoming_file: Path) -> ElectrochemicalAnalysisReport:
        return run_analysis(
            filepath=incoming_file,
            technique_str=parsed.technique,
            area_cm2=parsed.area_cm2,
            active_mass_mg=parsed.active_mass_mg,
            drop_rest_min=parsed.drop_rest_min,
            output_json=_derive_watch_output_path(parsed.output_json, incoming_file, ".json"),
            output_html=_derive_watch_output_path(parsed.output_html, incoming_file, ".html"),
            output_dir=getattr(parsed, "output_dir", None),
            no_html=parsed.no_html,
            max_time_hours=parsed.max_time_hours,
            max_cycles=parsed.max_cycles,
            time_window=parsed.time_window,
            trim_post_failure=parsed.trim_post_failure,
            polarization_cutoff_v=getattr(parsed, "polarization_cutoff_v", None),
            short_circuit_threshold_mv=getattr(parsed, "short_circuit_threshold_mv", None),
            plating_polarity=getattr(parsed, "plating_polarity", None),
        )

    return _callback


def main() -> None:
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parsed = parse_args()

    if parsed.watch_dir:
        watchdog = CyclerWatchdog(
            watch_dir=parsed.watch_dir,
            callback=_build_watch_callback(parsed),
        )
        print(f"[*] Starting autonomous cycler watchdog on {parsed.watch_dir}...")
        watchdog.run_polling_loop()
        return

    report = run_analysis(
        filepath=parsed.file,
        technique_str=parsed.technique,
        area_cm2=parsed.area_cm2,
        active_mass_mg=parsed.active_mass_mg,
        drop_rest_min=parsed.drop_rest_min,
        output_json=parsed.output_json,
        output_html=parsed.output_html,
        output_dir=parsed.output_dir,
        no_html=parsed.no_html,
        max_time_hours=parsed.max_time_hours,
        max_cycles=parsed.max_cycles,
        time_window=parsed.time_window,
        trim_post_failure=parsed.trim_post_failure,
        polarization_cutoff_v=getattr(parsed, "polarization_cutoff_v", None),
        short_circuit_threshold_mv=getattr(parsed, "short_circuit_threshold_mv", None),
        plating_polarity=getattr(parsed, "plating_polarity", None),
    )

    if parsed.json:
        print(report.model_dump_json(indent=2))
        return

    print("\n============================================================")
    print(" AUTONOMOUS ZIB CHARACTERIZATION REPORT ".center(60, "="))
    print("============================================================")
    print(f"Sample ID:        {report.sample_id}")
    print(f"Technique:        {report.technique.value}")
    print(f"Source File:      {report.file_source}")
    print(f"Electrode Area:   {report.geometry.area_cm2:.4f} cm^2")
    print("\nKey Analytical Metrics:")
    if report.technique == ElectrochemicalTechnique.EIS:
        print(
            "  * Notice: Automated raw EIS Nyquist analysis is not supported. "
            "Fit spectra in ZView or RelaxIS and enter fitted R_ct/R_s in Tab 3 BO Studio."
        )
    else:
        for k, v in report.summary_metrics.items():
            print(f"  * {k}: {v}")

    if report.visualization_html_path:
        print(f"\nInteractive HTML: file:///{Path(report.visualization_html_path).resolve().as_posix()}")
    print("============================================================\n")


if __name__ == "__main__":
    main()
