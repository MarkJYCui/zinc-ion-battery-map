"""
Autonomous Electrochemical Characterization CLI & Orchestration Engine.
Phase 3 of the Materials Acceleration Platform (MAP) for aqueous Zinc-Ion Batteries.

Usage:
    python -m analysis.analyzer_cli --file data/cycler_export.csv --technique auto --area-cm2 1.13
    python -m analysis.analyzer_cli --watch-dir ./cycler_inbox --output-json reports/summary.json
"""

import sys
import json
import logging
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Tuple
import numpy as np

from models import (
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    CyclerRawData,
    NormalizedElectrochemicalData,
    ElectrochemicalAnalysisReport,
)
from analysis.parsers import parse_cycler_file
from analysis.processing.normalizer import ElectrochemicalNormalizer
from analysis.techniques.galvanostatic import (
    SymmetricCellAnalyzer,
    AsymmetricCellAnalyzer,
    FullCellAnalyzer,
)
from analysis.techniques.lsv import LSVAnalyzer
from analysis.techniques.eis import EISAnalyzer
from analysis.techniques.cv import CVAnalyzer
from analysis.visualization.plot_engine import ElectrochemicalPlotEngine
from analysis.ingestion.watchdog import CyclerWatchdog

logger = logging.getLogger(__name__)


def _is_galvanostatic_current(i_arr: np.ndarray) -> bool:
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

    # Single-rate constant-current cycling (includes alternating +/-I0 steps)
    if mean_a > 0 and (std_a / mean_a < 0.15 or (med_a > 0 and iqr_a / med_a < 0.15)):
        return True

    # Multi-rate galvanostatic cycling or CC-CV steps: high fraction of flat same-sign transitions
    same_sign_active = active_mask[:-1] & active_mask[1:] & (np.sign(i_arr[:-1]) == np.sign(i_arr[1:]))
    n_pairs = int(np.sum(same_sign_active))
    if n_pairs >= 6:
        i0 = i_arr[:-1][same_sign_active]
        i1 = i_arr[1:][same_sign_active]
        rel_step = np.abs(i1 - i0) / np.maximum(np.maximum(np.abs(i0), np.abs(i1)), 1e-9)
        flat_frac = float(np.mean(rel_step < 0.03))
        if flat_frac >= 0.72:
            return True

    return False


def _is_triangular_voltage_scan(v_arr: np.ndarray, t_arr: Optional[np.ndarray]) -> bool:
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
    pos_frac = float(np.mean(sig_dv > 0))
    neg_frac = float(np.mean(sig_dv < 0))
    # Must have both forward and reverse sweep directions
    if min(pos_frac, neg_frac) < 0.12:
        return False

    # Compute |dV/dt| if valid time exists, otherwise |dV|
    if t_arr is not None and len(t_arr) == n:
        dt = np.diff(t_arr)
        valid_rate = sig_mask & np.isfinite(dt) & (dt > 1e-9)
        rates = np.abs(dv[valid_rate] / dt[valid_rate]) if int(np.sum(valid_rate)) >= 6 else np.abs(sig_dv)
    else:
        rates = np.abs(sig_dv)

    med_rate = float(np.median(rates))
    if med_rate <= 0:
        return False
    q75, q25 = np.percentile(rates, [75, 25])
    # Triangular CV scan has nearly constant |dV/dt| across all non-vertex intervals
    return float(q75 - q25) / med_rate < 0.35


def detect_technique(raw_data: CyclerRawData) -> ElectrochemicalTechnique:
    """Infers electrochemical technique automatically from raw data profiles and signal dynamics."""
    fn = str(raw_data.metadata.get("source_file", "")).lower()

    # 1. Impedance Spectroscopy (EIS)
    if raw_data.z_real_ohm is not None and len(raw_data.z_real_ohm) > 0:
        if (
            (raw_data.frequency_hz is not None and len(raw_data.frequency_hz) > 0)
            or (raw_data.z_imag_ohm is not None and len(raw_data.z_imag_ohm) > 0)
            or any(k in fn for k in ["_eis", "-eis", ".eis", "peis", "geis"])
        ):
            return ElectrochemicalTechnique.EIS

    # 2. Cycle Summary Table (explicit flag or unique 1-row-per-cycle summary without voltage waveform)
    if raw_data.metadata.get("is_cycle_summary"):
        return ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL
    if raw_data.cycle_number is not None and len(raw_data.cycle_number) >= 2:
        if raw_data.capacity_discharge_mah is not None or raw_data.coulombic_efficiency is not None:
            is_unique_cycles = len(set(raw_data.cycle_number)) == len(raw_data.cycle_number)
            v_check = np.asarray(raw_data.voltage_v, dtype=float) if raw_data.voltage_v else np.array([])
            v_fin = v_check[np.isfinite(v_check)]
            no_voltage_waveform = len(v_fin) == 0 or float(np.ptp(v_fin)) < 1e-6
            if is_unique_cycles and no_voltage_waveform:
                return ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL

    v = raw_data.voltage_v
    i = raw_data.current_ma
    if not v or not i or len(v) < 2:
        return ElectrochemicalTechnique.UNKNOWN

    v_raw = np.asarray(v, dtype=float)
    i_raw = np.asarray(i, dtype=float)
    finite_mask = np.isfinite(v_raw) & np.isfinite(i_raw)
    if int(np.sum(finite_mask)) < 2:
        return ElectrochemicalTechnique.UNKNOWN

    v_arr = v_raw[finite_mask]
    i_arr = i_raw[finite_mask]
    t_arr: Optional[np.ndarray] = None
    if raw_data.time_s and len(raw_data.time_s) == len(v_raw):
        t_cand = np.asarray(raw_data.time_s, dtype=float)[finite_mask]
        if np.all(np.isfinite(t_cand)):
            t_arr = t_cand

    min_v = float(np.min(v_arr))
    max_v = float(np.max(v_arr))
    delta_v = max_v - min_v

    max_abs_i = float(np.max(np.abs(i_arr)))
    i_pol_thresh = min(0.005, 0.05 * max_abs_i) if max_abs_i > 0 else 0.005
    has_pos_i = bool(np.any(i_arr > i_pol_thresh))
    has_neg_i = bool(np.any(i_arr < -i_pol_thresh))
    has_bipolar_i = has_pos_i and has_neg_i

    # Explicit filename hints for potentiodynamic techniques
    if any(k in fn for k in ["_lsv", "-lsv", ".lsv", "lsv_"]) and delta_v > 0.05:
        return ElectrochemicalTechnique.LSV
    if any(k in fn for k in ["_cv", "-cv", ".cv", "cv_"]) and delta_v > 0.02:
        return ElectrochemicalTechnique.CV

    # Flat unipolar constant-potential trace (NOT a bipolar low-overpotential/shorted symmetric cell)
    if delta_v < 0.02 and not has_bipolar_i:
        return ElectrochemicalTechnique.UNKNOWN

    # Signal-dynamics discrimination: piecewise-constant current vs potentiodynamic voltage sweep
    is_galv = _is_galvanostatic_current(i_arr)

    # Check for monotonic LSV sweep (trimming brief pre-sweep settling points if present)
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
    if len(act_diffs) >= 8 and delta_v > 0.05:
        pos_ratio = float(np.sum(act_diffs > 0)) / len(act_diffs)
        neg_ratio = float(np.sum(act_diffs < 0)) / len(act_diffs)
        is_monotonic_v = pos_ratio > 0.90 or neg_ratio > 0.90
        i_varies_continuously = not _is_galvanostatic_current(i_for_lsv)
        if is_monotonic_v and i_varies_continuously:
            return ElectrochemicalTechnique.LSV

    # Check for triangular CV scan (non-constant current + linear forward/reverse V sweeps)
    if not is_galv and _is_triangular_voltage_scan(v_arr, t_arr):
        return ElectrochemicalTechnique.CV

    # Galvanostatic classification using quantile symmetry around 0 V and full-cell voltage bounds
    q05, q10, q90, q95 = np.percentile(v_arr, [5, 10, 90, 95])

    if min_v < -0.002 and max_v > 0.002:
        sym_10_90 = abs(float(q90 + q10)) / max(float(q90 - q10), 1e-9)
        sym_05_95 = abs(float(q95 + q05)) / max(float(q95 - q05), 1e-9)
        sym_minmax = abs(max_v + min_v) / max(delta_v, 1e-9)

        # Symmetric Zn||Zn (covers low-overpotential +/-8 mV, normal +/-35 mV, and passivated +/-1.25 V)
        if (q10 < 0.0 < q90 and sym_10_90 < 0.35 and (sym_05_95 < 0.40 or sym_minmax < 0.40)):
            return ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC
        if abs(min_v) < 0.15 and abs(max_v) < 0.15 and sym_minmax < 0.40:
            return ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC

        # If current is NOT piecewise-constant and not strictly symmetric, classify as CV
        if not is_galv and len(v_arr) >= 8:
            return ElectrochemicalTechnique.CV

        # Bipolar asymmetric plating/stripping (e.g. Zn||Cu: -0.04 V plate, +0.5 V strip cutoff)
        return ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC

    # Non-negative voltage window: Full Cell (e.g. Zn||V2O5 0.2-1.6 V, Zn||MnO2 0.8-1.9 V)
    if float(q05) >= -0.01 and max_v > 0.25:
        if is_galv or len(v_arr) < 8 or has_bipolar_i:
            return ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL
        return ElectrochemicalTechnique.CV

    # Low-voltage bipolar-current symmetric cell (e.g. already-shorted cell with tiny DC offset)
    if has_bipolar_i and max(abs(min_v), abs(max_v)) < 0.15:
        return ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC

    return ElectrochemicalTechnique.CV if delta_v >= 0.02 else ElectrochemicalTechnique.UNKNOWN


def truncate_normalized_data(
    data: NormalizedElectrochemicalData,
    max_time_hours: Optional[float] = None,
    max_cycles: Optional[int] = None,
    time_window: Optional[Union[List[float], Tuple[float, float]]] = None,
) -> NormalizedElectrochemicalData:
    """Manually truncates normalized electrochemical data by time, window, or cycle count."""
    n = len(data.time_s)
    if n == 0:
        return data

    mask = np.ones(n, dtype=bool)
    t_arr = np.array(data.time_s, dtype=float)

    if max_time_hours is not None:
        mask = mask & (t_arr <= max_time_hours * 3600.0)

    if time_window is not None and len(time_window) == 2:
        min_s = float(time_window[0]) * 3600.0
        max_s = float(time_window[1]) * 3600.0
        mask = mask & (t_arr >= min_s) & (t_arr <= max_s)

    if max_cycles is not None and data.cycle_number is not None and len(data.cycle_number) == n:
        c_arr = np.array(data.cycle_number)
        mask = mask & (c_arr <= max_cycles)

    if np.all(mask):
        return data

    indices = np.where(mask)[0]

    def filter_list(lst):
        if lst is None or len(lst) != n:
            return lst
        return [lst[i] for i in indices]

    return NormalizedElectrochemicalData(
        time_s=filter_list(data.time_s),
        voltage_v=filter_list(data.voltage_v),
        current_ma=filter_list(data.current_ma),
        current_density_ma_cm2=filter_list(data.current_density_ma_cm2),
        capacity_mah=filter_list(data.capacity_mah),
        capacity_charge_mah=filter_list(data.capacity_charge_mah),
        capacity_discharge_mah=filter_list(data.capacity_discharge_mah),
        coulombic_efficiency=filter_list(data.coulombic_efficiency),
        areal_capacity_mah_cm2=filter_list(data.areal_capacity_mah_cm2),
        specific_capacity_mah_g=filter_list(data.specific_capacity_mah_g),
        dq_dv=filter_list(data.dq_dv),
        cycle_number=filter_list(data.cycle_number),
        step_index=filter_list(data.step_index),
        display_time=filter_list(data.display_time),
        time_unit=data.time_unit,
        rest_trimmed_seconds=data.rest_trimmed_seconds,
        metadata=data.metadata.copy(),
    )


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
) -> ElectrochemicalAnalysisReport:
    """Executes end-to-end ingestion, normalization, analysis, and dashboard generation."""
    path = Path(filepath)
    logger.info(f"Ingesting cycler file: {path.name}")
    raw_data = parse_cycler_file(path)

    if technique_str.lower() == "auto":
        technique = detect_technique(raw_data)
    else:
        technique = ElectrochemicalTechnique(technique_str.lower())

    is_potentiodynamic_or_eis = technique in {
        ElectrochemicalTechnique.LSV,
        ElectrochemicalTechnique.CV,
        ElectrochemicalTechnique.EIS,
    }
    # A5-06: Disable automatic rest trimming for LSV, CV, and EIS; treat drop_rest_min <= 0 as disabling trimming.
    if drop_rest_min is not None:
        auto_trim_rest = drop_rest_min > 0
    else:
        auto_trim_rest = not is_potentiodynamic_or_eis

    geometry = ElectrodeGeometry(area_cm2=area_cm2, active_mass_mg=active_mass_mg)
    normalizer = ElectrochemicalNormalizer(geometry=geometry)
    normalized_data = normalizer.process(
        raw_data=raw_data,
        auto_trim_rest=auto_trim_rest,
        drop_rest_min=drop_rest_min,
        compute_dq_dv=not is_potentiodynamic_or_eis,
    )

    # Apply manual windowing overrides
    if max_time_hours is not None or max_cycles is not None or time_window is not None:
        normalized_data = truncate_normalized_data(
            normalized_data,
            max_time_hours=max_time_hours,
            max_cycles=max_cycles,
            time_window=time_window,
        )

    symm_res = None
    asymm_res = None
    fc_res = None
    lsv_res = None
    eis_res = None
    cv_res = None
    summary_metrics: Dict[str, Any] = {}
    truncated_json_data = None

    if technique == ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC:
        symm_res = SymmetricCellAnalyzer().analyze(normalized_data)
        act = symm_res.active_cycling_metrics
        active_lifespan_h = (
            act.active_lifespan_hours if act is not None else symm_res.total_lifespan_hours
        )
        active_overpot_mv = (
            act.mean_overpotential_mv if act is not None else symm_res.mean_overpotential_mv
        )
        active_hyst_mv = (
            act.mean_hysteresis_mv if act is not None else symm_res.mean_hysteresis_mv
        )
        active_cycles = act.active_cycles if act is not None else symm_res.total_cycles
        summary_metrics = {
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
        # Defer truncation to ensure the full trace is retained in the HTML report for Plotly's "Full Test" zoom.
        truncated_json_data = None
        if trim_post_failure and symm_res.failure_time_hours is not None and (symm_res.short_circuit_detected or symm_res.failure_mode != "none"):
            t_offset_h = (normalized_data.time_s[0] / 3600.0) if normalized_data.time_s else 0.0
            truncated_json_data = truncate_normalized_data(
                normalized_data,
                max_time_hours=t_offset_h + symm_res.failure_time_hours,
            )
    elif technique == ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC:
        asymm_res = AsymmetricCellAnalyzer().analyze(normalized_data)
        summary_metrics = {
            "total_cycles": asymm_res.total_cycles,
            "average_ce_percent": asymm_res.average_ce_percent,
            "final_ce_percent": asymm_res.final_ce_percent,
            "mean_nucleation_overpotential_mv": asymm_res.mean_nucleation_overpotential_mv,
            "anomalous_ce_detected": asymm_res.anomalous_ce_detected,
        }
    elif technique == ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL:
        fc_res = FullCellAnalyzer().analyze(normalized_data)
        summary_metrics = {
            "total_cycles": fc_res.total_cycles,
            "capacity_unit": fc_res.capacity_unit,
            "capacity_retention_percent": fc_res.capacity_retention_percent,
            "average_ce_percent": fc_res.average_coulombic_efficiency_percent,
            "average_ee_percent": fc_res.average_energy_efficiency_percent,
            "anomalous_ce_detected": fc_res.anomalous_ce_detected,
        }
    elif technique == ElectrochemicalTechnique.LSV:
        lsv_res = LSVAnalyzer().analyze(normalized_data)
        summary_metrics = {
            "her_onset_v": lsv_res.her_onset_potential_v,
            "ecorr_v": lsv_res.corrosion_potential_ecorr_v,
            "jcorr_ma_cm2": lsv_res.corrosion_current_jcorr_ma_cm2,
            "tafel_slope_cathodic_mv_dec": lsv_res.tafel_slope_cathodic_mv_per_dec,
            "esw_v": lsv_res.electrochemical_stability_window_v,
        }
    elif technique == ElectrochemicalTechnique.EIS:
        eis_res = EISAnalyzer().analyze_raw(raw_data)
        summary_metrics = {
            "solution_resistance_rs_ohm": eis_res.solution_resistance_rs_ohm,
            "charge_transfer_resistance_rct_ohm": eis_res.charge_transfer_resistance_rct_ohm,
            "f_apex_hz": eis_res.characteristic_frequency_hz,
        }
    elif technique == ElectrochemicalTechnique.CV:
        cv_res = CVAnalyzer().analyze(normalized_data)
        summary_metrics = {
            "epa_v": cv_res.anodic_peak_potential_epa_v,
            "epc_v": cv_res.cathodic_peak_potential_epc_v,
            "delta_ep_mv": cv_res.peak_separation_delta_ep_mv,
            "current_ratio_ipa_ipc": cv_res.current_ratio_ipa_ipc,
            "nucleation_overpotential_mv": cv_res.nucleation_overpotential_mv,
        }

    resolved_sample_id = (
        str(sample_id).strip() if sample_id is not None and str(sample_id).strip() else path.stem
    )
    resolved_file_source = (
        str(file_source).strip()
        if file_source is not None and str(file_source).strip()
        else str(path.name)
    )

    report = ElectrochemicalAnalysisReport(
        sample_id=resolved_sample_id,
        file_source=resolved_file_source,
        technique=technique,
        geometry=geometry,
        processed_data=normalized_data,
        symmetric_cell=symm_res,
        asymmetric_cell=asymm_res,
        full_cell=fc_res,
        lsv=lsv_res,
        eis=eis_res,
        cv=cv_res,
        summary_metrics=summary_metrics,
        active_cycling_metrics=symm_res.active_cycling_metrics if symm_res else None,
        total_test_summary=symm_res.total_test_summary if symm_res else None,
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    if not no_html:
        plot_engine = (
            ElectrochemicalPlotEngine(output_dir=output_dir)
            if output_dir
            else ElectrochemicalPlotEngine()
        )
        html_path = plot_engine.render_report(report, output_path=output_html)
        report.visualization_html_path = str(html_path)

    if truncated_json_data is not None:
        report.processed_data = truncated_json_data

    if output_json:
        out_json_path = Path(output_json)
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        logger.info(f"JSON analysis report written to: {out_json_path}")

    return report


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous Electrochemical Characterization, Parsing & Analysis Engine for ZIBs."
    )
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

    parser.add_argument(
        "--technique",
        "-t",
        type=str,
        default="auto",
        help="Electrochemical technique: auto, galvanostatic_symmetric, galvanostatic_asymmetric, galvanostatic_full_cell, lsv, eis, cv.",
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

    # Adaptive Failure-Aware Cycling Windowing & Overrides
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

    return parser.parse_args(args)


def main():
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parsed = parse_args()

    if parsed.watch_dir:
        watchdog = CyclerWatchdog(
            watch_dir=parsed.watch_dir,
            callback=lambda f: run_analysis(
                filepath=f,
                technique_str=parsed.technique,
                area_cm2=parsed.area_cm2,
                active_mass_mg=parsed.active_mass_mg,
                drop_rest_min=parsed.drop_rest_min,
                output_json=parsed.output_json,
                output_html=parsed.output_html,
                no_html=parsed.no_html,
                max_time_hours=parsed.max_time_hours,
                max_cycles=parsed.max_cycles,
                time_window=parsed.time_window,
                trim_post_failure=parsed.trim_post_failure,
            ),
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
        no_html=parsed.no_html,
        max_time_hours=parsed.max_time_hours,
        max_cycles=parsed.max_cycles,
        time_window=parsed.time_window,
        trim_post_failure=parsed.trim_post_failure,
    )

    print("\n============================================================")
    print(" AUTONOMOUS ZIB CHARACTERIZATION REPORT ".center(60, "="))
    print("============================================================")
    print(f"Sample ID:        {report.sample_id}")
    print(f"Technique:        {report.technique.value}")
    print(f"Source File:      {report.file_source}")
    print(f"Electrode Area:   {report.geometry.area_cm2:.4f} cm^2")
    print("\nKey Analytical Metrics:")
    for k, v in report.summary_metrics.items():
        print(f"  * {k}: {v}")

    if report.visualization_html_path:
        print(f"\nInteractive HTML: file:///{Path(report.visualization_html_path).resolve().as_posix()}")
    print("============================================================\n")


if __name__ == "__main__":
    main()
