"""Canonical report-to-observation and cell-result-to-observation extraction for ZIB MAP.

Single source of truth shared across:
- `schemas/formulation.py` (`OptimizationObservation.from_cell_result`)
- `app.py` (`_extract_tell_preview_from_report` / `_build_slim_observation_from_report`)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional

from localization import get_text
from orchestration.scoring import (
    _safe_finite_float,
    extract_symmetric_failure_state,
    is_asymmetric_anomalous_ce,
    resolve_full_cell_ee,
)
from schemas.campaign import FormulatedCellResult
from schemas.electrochemistry import ElectrochemicalAnalysisReport
from schemas.formulation import ObservationStatus, OptimizationObservation


@dataclass(frozen=True)
class ReportObservationFields:
    """Canonical technique-aware metrics, viability, censoring, and QA warnings from a Phase 3 report."""

    technique: str
    suggested_profile: str
    objectives: Dict[str, Optional[float]]
    extra_metrics: Dict[str, Optional[float]]
    status: ObservationStatus
    failure_mode: str
    is_viable: bool
    is_censored: bool
    censor_bound_hours: Optional[float]
    overpotential_masked: bool
    qa_warnings: List[str]


def _finite_product(val: Optional[float], factor: float, ndigits: int = 4) -> Optional[float]:
    if val is None:
        return None
    prod = val * factor
    if not math.isfinite(prod):
        return None
    return round(prod, ndigits)


def _extract_symmetric_fields(
    report: ElectrochemicalAnalysisReport,
    tech_str: str,
    *,
    min_viable_cycles: int,
    censor_threshold_hours: Optional[float],
    lang: str = "en",
) -> ReportObservationFields:
    symm = report.symmetric_cell
    assert symm is not None
    state = extract_symmetric_failure_state(
        symm,
        report=report,
        min_viable_cycles=min_viable_cycles,
        censor_threshold_hours=censor_threshold_hours,
    )
    qa_warnings: List[str] = []
    if state.is_instant_failure:
        if state.is_passivated:
            qa_warnings.append(get_text("qa_warn_c1_instant_passivation", lang=lang))
        elif state.short_detected:
            qa_warnings.append(get_text("qa_warn_c1_instant_short", lang=lang))
        else:
            qa_warnings.append(get_text("qa_warn_c1_instant_failure", lang=lang))
    elif state.is_passivated and state.mean_overpotential_mv is None:
        qa_warnings.append(get_text("qa_warn_passivation_missing_op", lang=lang))
    elif state.short_detected and state.mean_overpotential_mv is None:
        qa_warnings.append(get_text("qa_warn_short_masked_op", lang=lang))

    if state.active_lifespan_hours is None:
        qa_warnings.append(get_text("qa_warn_missing_active_lifespan", lang=lang))
    if state.mean_overpotential_mv is None and not state.overpotential_masked:
        qa_warnings.append(get_text("qa_warn_missing_mean_overpot", lang=lang))

    objectives: Dict[str, Optional[float]] = {
        "active_lifespan_hours": state.active_lifespan_hours,
        "mean_overpotential_mv": state.mean_overpotential_mv,
    }
    extra_metrics: Dict[str, Optional[float]] = {
        "mean_hysteresis_mv": state.mean_hysteresis_mv,
        "active_cycles": float(state.active_cycles),
        "total_lifespan_hours": _safe_finite_float(symm.total_lifespan_hours),
        "failure_time_hours": state.failure_time_hours,
    }
    if state.nominal_duration_hours is not None:
        extra_metrics["nominal_duration_hours"] = state.nominal_duration_hours

    return ReportObservationFields(
        technique=tech_str,
        suggested_profile="Zn||Zn",
        objectives=objectives,
        extra_metrics=extra_metrics,
        status=state.status,
        failure_mode=state.failure_mode,
        is_viable=state.is_viable,
        is_censored=state.is_censored,
        censor_bound_hours=state.censor_bound_hours,
        overpotential_masked=state.overpotential_masked,
        qa_warnings=qa_warnings,
    )


def _extract_asymmetric_fields(
    report: ElectrochemicalAnalysisReport,
    tech_str: str,
    *,
    min_viable_cycles: int,
    lang: str = "en",
) -> ReportObservationFields:
    asym = report.asymmetric_cell
    assert asym is not None
    avg_ce = _safe_finite_float(asym.average_ce_percent)
    nuc_op = _safe_finite_float(asym.mean_nucleation_overpotential_mv)
    final_ce = _safe_finite_float(asym.final_ce_percent)
    cum_cap = _safe_finite_float(asym.cumulative_capacity_mah_cm2)

    neg_log_ce: Optional[float] = None
    if avg_ce is not None:
        ce_clamped = min(max(avg_ce, 0.0), 99.9999)
        neg_log_ce = round(-math.log10(max(1e-6, 1.0 - ce_clamped / 100.0)), 4)

    objectives: Dict[str, Optional[float]] = {
        "average_ce_percent": avg_ce,
        "mean_nucleation_overpotential_mv": nuc_op,
    }
    extra_metrics: Dict[str, Optional[float]] = {
        "neg_log10_ce_loss": neg_log_ce,
        "final_ce_percent": final_ce,
        "cumulative_capacity_mah_cm2": cum_cap,
        "total_cycles": float(asym.total_cycles),
    }
    fail_cyc = _safe_finite_float(getattr(asym, "failure_cycle", None))
    if fail_cyc is not None:
        extra_metrics["failure_cycle"] = fail_cyc

    is_viable = True
    status: ObservationStatus = "viable"
    failure_mode = "none"
    overpotential_masked = False
    qa_warnings: List[str] = []

    asym_fm = str(getattr(asym, "failure_mode", "none") or "none").strip().lower()
    if getattr(asym, "short_circuit_detected", False) or asym_fm in {"dendritic_short", "short_circuit"}:
        is_viable = False
        status = "shorted"
        failure_mode = asym_fm if asym_fm != "none" else "dendritic_short"
        overpotential_masked = nuc_op is None
        if overpotential_masked:
            qa_warnings.append(get_text("qa_warn_asym_short_masked_nuc", lang=lang))
    elif is_asymmetric_anomalous_ce(asym):
        is_viable = False
        status = "failed"
        failure_mode = "anomalous_ce"
        qa_warnings.append(get_text("qa_warn_asym_anomalous_ce", lang=lang))
    elif asym.total_cycles < min_viable_cycles:
        is_viable = False
        status = "failed"
        failure_mode = "insufficient_cycles"
        qa_warnings.append(get_text("qa_warn_insufficient_cycles", lang=lang, min_cycles=min_viable_cycles))
    elif avg_ce is None and nuc_op is None:
        is_viable = False
        status = "failed"
        failure_mode = "missing_metrics"

    if avg_ce is None:
        qa_warnings.append(get_text("qa_warn_missing_avg_ce", lang=lang))
    if nuc_op is None and not overpotential_masked:
        qa_warnings.append(get_text("qa_warn_missing_nuc_overpot", lang=lang))
    for w in asym.warnings or []:
        if w and str(w) not in qa_warnings:
            qa_warnings.append(str(w))

    return ReportObservationFields(
        technique=tech_str,
        suggested_profile="Zn||Cu",
        objectives=objectives,
        extra_metrics=extra_metrics,
        status=status,
        failure_mode=failure_mode,
        is_viable=is_viable,
        is_censored=False,
        censor_bound_hours=None,
        overpotential_masked=overpotential_masked,
        qa_warnings=qa_warnings,
    )


def _extract_full_cell_fields(
    report: ElectrochemicalAnalysisReport,
    tech_str: str,
    *,
    min_viable_cycles: int,
    lang: str = "en",
) -> ReportObservationFields:
    fc = report.full_cell
    assert fc is not None
    ret = _safe_finite_float(fc.capacity_retention_percent)
    ee = resolve_full_cell_ee(fc)
    avg_ce = _safe_finite_float(fc.average_coulombic_efficiency_percent)
    init_cap = _safe_finite_float(fc.initial_discharge_capacity_mah_g)
    final_cap = _safe_finite_float(fc.final_discharge_capacity_mah_g)

    objectives: Dict[str, Optional[float]] = {
        "capacity_retention_percent": ret,
        "average_energy_efficiency_percent": ee,
    }
    extra_metrics: Dict[str, Optional[float]] = {
        "average_coulombic_efficiency_percent": avg_ce,
        "initial_discharge_capacity_mah_g": init_cap,
        "final_discharge_capacity_mah_g": final_cap,
        "total_cycles": float(fc.total_cycles),
    }
    eol_80 = _safe_finite_float(getattr(fc, "eol_80_cycle", None))
    if eol_80 is not None:
        extra_metrics["eol_80_cycle"] = eol_80
    sd_cyc = _safe_finite_float(getattr(fc, "sudden_death_cycle", None))
    if sd_cyc is not None:
        extra_metrics["sudden_death_cycle"] = sd_cyc

    is_viable = True
    status: ObservationStatus = "viable"
    failure_mode = "none"
    qa_warnings: List[str] = []

    fc_fm = str(getattr(fc, "failure_mode", "none") or "none").strip().lower()
    if getattr(fc, "overcharge_short_detected", False) or fc_fm in {"overcharge_short", "dendritic_short", "short_circuit"}:
        is_viable = False
        status = "shorted"
        failure_mode = fc_fm if fc_fm != "none" else "overcharge_short"
        qa_warnings.append(get_text("qa_warn_fc_overcharge_short", lang=lang))
    elif avg_ce is not None and avg_ce > 105.0:
        is_viable = False
        status = "failed"
        failure_mode = "anomalous_ce"
        qa_warnings.append(get_text("qa_warn_fc_sustained_anomalous_ce", lang=lang))
    elif fc.total_cycles < min_viable_cycles:
        is_viable = False
        status = "failed"
        failure_mode = "insufficient_cycles"
        qa_warnings.append(get_text("qa_warn_insufficient_cycles", lang=lang, min_cycles=min_viable_cycles))
    elif ret is None and ee is None:
        is_viable = False
        status = "failed"
        failure_mode = "missing_metrics"
    elif (init_cap is not None and init_cap > 0.0 and final_cap is not None and final_cap <= 0.0) or fc_fm == "sudden_death":
        is_viable = False
        status = "failed"
        failure_mode = "sudden_death"
        qa_warnings.append(get_text("qa_warn_fc_sudden_death", lang=lang))
    elif fc_fm != "none":
        failure_mode = fc_fm

    if fc.anomalous_ce_detected:
        qa_warnings.append(get_text("qa_warn_fc_anomalous_ce_detected", lang=lang))
    if ret is None:
        qa_warnings.append(get_text("qa_warn_missing_cap_retention", lang=lang))
    if ee is None:
        qa_warnings.append(get_text("qa_warn_missing_energy_eff", lang=lang))
    if avg_ce is None:
        qa_warnings.append(get_text("qa_warn_missing_avg_ce", lang=lang))
    for w in fc.warnings or []:
        if w and str(w) not in qa_warnings:
            qa_warnings.append(str(w))

    return ReportObservationFields(
        technique=tech_str,
        suggested_profile="Full Cell",
        objectives=objectives,
        extra_metrics=extra_metrics,
        status=status,
        failure_mode=failure_mode,
        is_viable=is_viable,
        is_censored=False,
        censor_bound_hours=None,
        overpotential_masked=False,
        qa_warnings=qa_warnings,
    )


def _extract_lsv_fields(
    report: ElectrochemicalAnalysisReport,
    tech_str: str,
    *,
    lang: str = "en",
) -> ReportObservationFields:
    lsv = report.lsv
    assert lsv is not None
    esw = _safe_finite_float(lsv.electrochemical_stability_window_v)
    jcorr = _safe_finite_float(lsv.corrosion_current_jcorr_ma_cm2)
    her = _safe_finite_float(lsv.her_onset_potential_v)
    ecorr = _safe_finite_float(lsv.corrosion_potential_ecorr_v)
    tafel_c = _safe_finite_float(lsv.tafel_slope_cathodic_mv_per_dec)
    tafel_a = _safe_finite_float(lsv.tafel_slope_anodic_mv_per_dec)

    objectives: Dict[str, Optional[float]] = {
        "electrochemical_stability_window_v": esw,
        "corrosion_current_jcorr_ma_cm2": jcorr,
    }
    extra_metrics: Dict[str, Optional[float]] = {
        "her_onset_potential_v": her,
        "corrosion_potential_ecorr_v": ecorr,
        "tafel_slope_cathodic_mv_per_dec": tafel_c,
        "tafel_slope_anodic_mv_per_dec": tafel_a,
    }

    is_viable = True
    status: ObservationStatus = "viable"
    failure_mode = "none"
    qa_warnings: List[str] = []

    if esw is None:
        qa_warnings.append(get_text("qa_warn_missing_esw", lang=lang))
    if jcorr is None:
        qa_warnings.append(get_text("qa_warn_missing_jcorr", lang=lang))
    if esw is None and jcorr is None and her is None:
        is_viable = False
        status = "failed"
        failure_mode = "missing_metrics"

    return ReportObservationFields(
        technique=tech_str,
        suggested_profile="LSV",
        objectives=objectives,
        extra_metrics=extra_metrics,
        status=status,
        failure_mode=failure_mode,
        is_viable=is_viable,
        is_censored=False,
        censor_bound_hours=None,
        overpotential_masked=False,
        qa_warnings=qa_warnings,
    )


def _extract_cv_fields(
    report: ElectrochemicalAnalysisReport,
    tech_str: str,
    *,
    lang: str = "en",
) -> ReportObservationFields:
    cv = report.cv
    assert cv is not None
    dep = _safe_finite_float(cv.peak_separation_delta_ep_mv)
    nuc = _safe_finite_float(cv.nucleation_overpotential_mv)
    ratio = _safe_finite_float(cv.current_ratio_ipa_ipc)
    plating_onset = _safe_finite_float(cv.plating_onset_potential_v)

    objectives: Dict[str, Optional[float]] = {
        "nucleation_overpotential_mv": nuc,
        "peak_separation_delta_ep_mv": dep,
    }
    extra_metrics: Dict[str, Optional[float]] = {
        "peak_separation_delta_ep_mv": dep,
        "nucleation_overpotential_mv": nuc,
        "current_ratio_ipa_ipc": ratio,
        "plating_onset_potential_v": plating_onset,
    }

    is_viable = True
    status: ObservationStatus = "viable"
    failure_mode = "none"
    qa_warnings: List[str] = []

    if dep is None and nuc is None:
        qa_warnings.append(get_text("qa_warn_missing_cv_peaks", lang=lang))
        is_viable = False
        status = "failed"
        failure_mode = "missing_metrics"

    return ReportObservationFields(
        technique=tech_str,
        suggested_profile="CV",
        objectives=objectives,
        extra_metrics=extra_metrics,
        status=status,
        failure_mode=failure_mode,
        is_viable=is_viable,
        is_censored=False,
        censor_bound_hours=None,
        overpotential_masked=False,
        qa_warnings=qa_warnings,
    )


def extract_report_observation_fields(
    report: ElectrochemicalAnalysisReport,
    *,
    min_viable_cycles: int = 1,
    censor_threshold_hours: Optional[float] = None,
    lang: str = "en",
) -> ReportObservationFields:
    """Extract canonical finite-sanitized metrics, viability, failure mode, censoring, and QA warnings."""
    tech_str = report.technique.value if hasattr(report.technique, "value") else str(report.technique)

    if report.symmetric_cell is not None:
        return _extract_symmetric_fields(
            report,
            tech_str,
            min_viable_cycles=min_viable_cycles,
            censor_threshold_hours=censor_threshold_hours,
            lang=lang,
        )
    if report.asymmetric_cell is not None:
        return _extract_asymmetric_fields(
            report, tech_str, min_viable_cycles=min_viable_cycles, lang=lang
        )
    if report.full_cell is not None:
        return _extract_full_cell_fields(
            report, tech_str, min_viable_cycles=min_viable_cycles, lang=lang
        )
    if report.lsv is not None:
        return _extract_lsv_fields(report, tech_str, lang=lang)
    if report.cv is not None:
        return _extract_cv_fields(report, tech_str, lang=lang)

    return ReportObservationFields(
        technique=tech_str,
        suggested_profile="Zn||Zn",
        objectives={},
        extra_metrics={},
        status="failed",
        failure_mode="unrecognized_technique",
        is_viable=False,
        is_censored=False,
        censor_bound_hours=None,
        overpotential_masked=False,
        qa_warnings=[get_text("qa_warn_unrecognized_technique", lang=lang)],
    )


def build_observation_from_cell_result(
    cell: FormulatedCellResult,
    *,
    data_origin: Optional[str] = None,
    source_filename: Optional[str] = None,
    source_sha256: Optional[str] = None,
    timestamp: Optional[str] = None,
    min_viable_cycles: int = 1,
    censor_threshold_hours: Optional[float] = None,
    lang: str = "en",
) -> OptimizationObservation:
    """Convert a heavy FormulatedCellResult into a slim, finite-sanitized OptimizationObservation."""
    meta = cell.metadata or {}
    origin = (
        data_origin
        or cell.data_origin
        or str(meta.get("data_origin") or "wet_lab")
    )
    fname: Optional[str] = source_filename or (
        str(meta["source_filename"]) if meta.get("source_filename") is not None else None
    )
    sha: Optional[str] = source_sha256 or (
        str(meta["source_sha256"]) if meta.get("source_sha256") is not None else None
    )
    ts: Optional[str] = timestamp or (
        str(meta["timestamp"]) if meta.get("timestamp") is not None else None
    )

    report = cell.analysis_report
    if report is not None:
        fname = fname or report.file_source
        ts = ts or report.created_at
        fields = extract_report_observation_fields(
            report,
            min_viable_cycles=min_viable_cycles,
            censor_threshold_hours=censor_threshold_hours,
            lang=lang,
        )
        objectives = dict(fields.objectives)
        extra_metrics = dict(fields.extra_metrics)
        status = fields.status
        is_viable = fields.is_viable
        is_censored = fields.is_censored
        censor_bound = fields.censor_bound_hours
        failure_mode = fields.failure_mode
        if failure_mode == "none" and report.symmetric_cell is None:
            meta_fm = str(meta.get("failure_mode") or "none")
            if meta_fm != "none":
                failure_mode = meta_fm
    else:
        objectives = {}
        extra_metrics = {}
        failure_mode = str(meta.get("failure_mode") or "none")
        is_censored = False
        censor_bound = None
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

    if status == "pending_cycling":
        perf_score: Optional[float] = None
    elif not is_viable:
        perf_score = 0.0
    else:
        perf_score = _safe_finite_float(cell.performance_score)

    return OptimizationObservation(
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


__all__ = [
    "ReportObservationFields",
    "build_observation_from_cell_result",
    "extract_report_observation_fields",
]
