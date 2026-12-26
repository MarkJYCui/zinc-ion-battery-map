"""Canonical multi-technique scoring, symmetric failure-state extraction, Pareto frontier,
and clamped Hypervolume computation for the ZIB Materials Acceleration Platform (MAP).

Single source of truth shared across:
- `map_orchestrator.py` (campaign scoring, Pareto frontier, round history HV)
- `models.py` (`OptimizationObservation.from_cell_result`)
- `optimization/bo_engine.py` & `optimization/doe_engine.py` (best viable merit & HV)
- `analysis/visualization/plot_engine.py` & `export_engine.py` & `analysis/analyzer_cli.py`
- `app.py` (Tab 1/3/4/5 symmetric metrics, Tell preview, BO ledger scoring & Pareto dossier)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from models import (
    ElectrochemicalAnalysisReport,
    FormulatedCellResult,
    ObservationStatus,
    OptimizationObservation,
)
from optimization.bo_engine import (
    ObjectiveSpec,
    TECHNIQUE_OBJECTIVE_PRESETS,
    compute_pareto_front,
    compute_pareto_hypervolume,
    get_default_objectives,
    infer_objectives_from_observations,
)

logger = logging.getLogger(__name__)

_SHORT_FAILURE_MODES = frozenset({"dendritic_short", "soft_short", "short_circuit"})
_PASSIVATION_FAILURE_MODES = frozenset({"polarization_cut_off", "passivation"})

# Default wet-lab right-censoring floor for symmetric Zn||Zn traces when no explicit
# censor_threshold_hours override is supplied (avoids auto-censoring short <24 h runs).
DEFAULT_SYMMETRIC_CENSOR_FLOOR_HOURS: float = 24.0

# Canonical asymmetric Zn||Cu hard CE anomaly thresholds shared across analyzer, builder, and scorer.
ASYMMETRIC_CE_HARD_CYCLE_PERCENT: float = 105.0
ASYMMETRIC_CE_HARD_AVG_PERCENT: float = 102.0

_PROFILE_ALIASES: Dict[str, str] = {
    "zn||zn": "Zn||Zn",
    "zn-zn": "Zn||Zn",
    "symmetric": "Zn||Zn",
    "galvanostatic_symmetric": "Zn||Zn",
    "zn||cu": "Zn||Cu",
    "zn-cu": "Zn||Cu",
    "zn||ti": "Zn||Cu",
    "asymmetric": "Zn||Cu",
    "galvanostatic_asymmetric": "Zn||Cu",
    "full cell": "Full Cell",
    "full_cell": "Full Cell",
    "full-cell": "Full Cell",
    "galvanostatic_full_cell": "Full Cell",
    "eis": "EIS",
    "lsv": "LSV",
    "cv": "CV",
}


def _safe_finite_float(val: Any) -> Optional[float]:
    """Convert numeric scalar to finite float, returning None for None/bool/NaN/Inf/invalid."""
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def normalize_profile_name(profile: Optional[str]) -> str:
    """Normalize a technique or BO profile string to one of the 6 canonical preset names."""
    if not profile:
        return "Zn||Zn"
    key = str(profile).strip().lower()
    return _PROFILE_ALIASES.get(key, str(profile).strip())


def resolve_active_symmetric_metric(
    symm: Any,
    field_name: str,
    fallback_attr: str,
    report: Any = None,
) -> Any:
    """Resolve symmetric active-cycling metric respecting explicit Cycle-1 masked `None` values."""
    if symm is None:
        return None
    act = getattr(symm, "active_cycling_metrics", None)
    if act is None and report is not None:
        act = getattr(report, "active_cycling_metrics", None)
    if act is not None:
        fields_set = getattr(act, "model_fields_set", None)
        if fields_set is not None:
            if field_name in fields_set:
                return getattr(act, field_name)
            if getattr(act, "active_cycles", None) == 0 and (
                getattr(symm, "short_circuit_detected", False)
                or getattr(symm, "soft_short_detected", False)
                or str(getattr(symm, "failure_mode", "none") or "none").lower() != "none"
            ):
                if field_name in ("mean_overpotential_mv", "mean_hysteresis_mv"):
                    return None
                if field_name == "active_lifespan_hours":
                    return getattr(act, "active_lifespan_hours", 0.0)
                if field_name == "active_cycles":
                    return 0
                return None
        elif isinstance(act, Mapping) and field_name in act:
            return act[field_name]
    return getattr(symm, fallback_attr, None)


@dataclass(frozen=True)
class SymmetricFailureState:
    """Canonical failure-aware extraction result for a symmetric `Zn||Zn` cell."""

    active_lifespan_hours: Optional[float]
    mean_overpotential_mv: Optional[float]
    mean_hysteresis_mv: Optional[float]
    active_cycles: int
    failure_mode: str
    failure_cycle: Optional[int]
    short_detected: bool
    is_passivated: bool
    is_cycle1_failure: bool
    is_zero_active_failure: bool
    is_instant_failure: bool
    is_viable: bool
    status: ObservationStatus
    is_censored: bool
    censor_bound_hours: Optional[float]
    overpotential_masked: bool
    nominal_duration_hours: Optional[float]
    failure_time_hours: Optional[float]


def _mapping_or_attr_get(container: Any, key: str) -> Any:
    if container is None:
        return None
    if isinstance(container, Mapping):
        return container.get(key)
    getter = getattr(container, "get", None)
    if callable(getter):
        return getter(key)
    return getattr(container, key, None)


def extract_symmetric_failure_state(
    symm: Any,
    report: Any = None,
    *,
    min_viable_cycles: int = 1,
    censor_threshold_hours: Optional[float] = None,
) -> SymmetricFailureState:
    """Extract canonical active-cycling metrics, Cycle-1 failure masking, viability, and censoring."""
    tot = getattr(symm, "total_test_summary", None)
    if tot is None and report is not None:
        tot = getattr(report, "total_test_summary", None)

    active_h = _safe_finite_float(
        resolve_active_symmetric_metric(symm, "active_lifespan_hours", "total_lifespan_hours", report=report)
    )
    overpot_mv = _safe_finite_float(
        resolve_active_symmetric_metric(symm, "mean_overpotential_mv", "mean_overpotential_mv", report=report)
    )
    hyst_mv = _safe_finite_float(
        resolve_active_symmetric_metric(symm, "mean_hysteresis_mv", "mean_hysteresis_mv", report=report)
    )
    act_cyc_f = _safe_finite_float(
        resolve_active_symmetric_metric(symm, "active_cycles", "total_cycles", report=report)
    )
    active_cycles = (
        int(act_cyc_f)
        if act_cyc_f is not None
        else int(getattr(symm, "total_cycles", 0) or 0)
    )

    tot_fm = _mapping_or_attr_get(tot, "failure_mode")
    failure_mode = str(tot_fm or getattr(symm, "failure_mode", None) or "none")
    fm_lower = failure_mode.strip().lower()

    tot_fc = _mapping_or_attr_get(tot, "failure_cycle")
    raw_fc = tot_fc if tot_fc is not None else getattr(symm, "failure_cycle", None)
    fc_f = _safe_finite_float(raw_fc)
    failure_cycle: Optional[int] = int(fc_f) if fc_f is not None else None

    short_detected = bool(
        getattr(symm, "short_circuit_detected", False)
        or getattr(symm, "soft_short_detected", False)
        or bool(_mapping_or_attr_get(tot, "short_circuit_detected"))
        or fm_lower in _SHORT_FAILURE_MODES
    )
    is_passivated = fm_lower in _PASSIVATION_FAILURE_MODES
    is_cycle1_failure = (failure_cycle == 1) and (short_detected or is_passivated)
    is_zero_active_failure = (active_cycles < min_viable_cycles) and (
        short_detected or is_passivated or fm_lower != "none"
    )
    is_instant_failure = is_cycle1_failure or is_zero_active_failure

    overpotential_masked = False
    is_censored = False
    censor_bound: Optional[float] = None
    status: ObservationStatus

    if is_instant_failure:
        overpot_mv = None
        hyst_mv = None
        overpotential_masked = True
        is_viable = False
        status = "passivated" if is_passivated else ("shorted" if short_detected else "failed")
    elif is_passivated:
        is_viable = active_cycles >= min_viable_cycles and active_h is not None and active_h > 0.0
        status = "passivated"
    elif short_detected:
        is_viable = active_cycles >= min_viable_cycles and active_h is not None and active_h > 0.0
        overpotential_masked = overpot_mv is None
        status = "shorted"
    elif fm_lower != "none":
        is_viable = False
        status = "failed"
    else:
        is_viable = active_cycles >= min_viable_cycles and active_h is not None and active_h > 0.0
        eff_censor_threshold = (
            float(censor_threshold_hours)
            if censor_threshold_hours is not None
            else DEFAULT_SYMMETRIC_CENSOR_FLOOR_HOURS
        )
        meets_censor = (
            active_h is not None
            and active_h > 0.0
            and active_h >= eff_censor_threshold
        )
        is_censored = bool(is_viable and meets_censor)
        censor_bound = active_h if is_censored else None
        status = "censored" if is_censored else ("viable" if is_viable else "failed")

    nominal_h = _safe_finite_float(_mapping_or_attr_get(tot, "nominal_duration_hours"))
    fail_time_raw = _mapping_or_attr_get(tot, "failure_time_hours")
    if fail_time_raw is None:
        fail_time_raw = getattr(symm, "failure_time_hours", None)
    failure_time_h = _safe_finite_float(fail_time_raw)

    return SymmetricFailureState(
        active_lifespan_hours=active_h,
        mean_overpotential_mv=overpot_mv,
        mean_hysteresis_mv=hyst_mv,
        active_cycles=active_cycles,
        failure_mode=failure_mode,
        failure_cycle=failure_cycle,
        short_detected=short_detected,
        is_passivated=is_passivated,
        is_cycle1_failure=is_cycle1_failure,
        is_zero_active_failure=is_zero_active_failure,
        is_instant_failure=is_instant_failure,
        is_viable=is_viable,
        status=status,
        is_censored=is_censored,
        censor_bound_hours=censor_bound,
        overpotential_masked=overpotential_masked,
        nominal_duration_hours=nominal_h,
        failure_time_hours=failure_time_h,
    )


def is_asymmetric_anomalous_ce(asym: Any) -> bool:
    """Return True if an AsymmetricHalfCellAnalysis exceeds hard CE anomaly bounds."""
    if asym is None:
        return False
    if bool(getattr(asym, "anomalous_ce_detected", False)):
        return True
    asym_fm = str(getattr(asym, "failure_mode", "none") or "none").strip().lower()
    if asym_fm == "anomalous_ce":
        return True
    avg_ce = _safe_finite_float(getattr(asym, "average_ce_percent", None))
    if avg_ce is not None and avg_ce > ASYMMETRIC_CE_HARD_AVG_PERCENT:
        return True
    short_det = bool(getattr(asym, "short_circuit_detected", False))
    fail_cyc = _safe_finite_float(getattr(asym, "failure_cycle", None))
    for metric in getattr(asym, "cycle_metrics", None) or ():
        if short_det and fail_cyc is not None and getattr(metric, "cycle_number", 0) >= int(fail_cyc):
            continue
        ce_val = _safe_finite_float(getattr(metric, "coulombic_efficiency_percent", None))
        if ce_val is not None and ce_val > ASYMMETRIC_CE_HARD_CYCLE_PERCENT:
            return True
    return False


def resolve_full_cell_ee(source: Any) -> Optional[float]:
    """Resolve Full-Cell energy efficiency (%) with canonical fallback to `energy_efficiency_percent`."""
    if source is None:
        return None
    if isinstance(source, Mapping):
        avg = _safe_finite_float(source.get("average_energy_efficiency_percent"))
        if avg is not None:
            return avg
        return _safe_finite_float(source.get("energy_efficiency_percent"))
    avg = _safe_finite_float(getattr(source, "average_energy_efficiency_percent", None))
    if avg is not None:
        return avg
    return _safe_finite_float(getattr(source, "energy_efficiency_percent", None))


def _lookup_metric(
    objectives: Mapping[str, Optional[float]],
    extra_metrics: Optional[Mapping[str, Optional[float]]],
    *keys: str,
) -> Optional[float]:
    for k in keys:
        if k in objectives and objectives[k] is not None:
            val = _safe_finite_float(objectives[k])
            if val is not None:
                return val
        if extra_metrics is not None and k in extra_metrics and extra_metrics[k] is not None:
            val = _safe_finite_float(extra_metrics[k])
            if val is not None:
                return val
    return None


def _score_zn_zn(active_h: float, overpot_mv: float) -> float:
    return round(max(0.0, active_h) / (1.0 + max(0.0, overpot_mv) / 50.0), 3)


def _score_zn_cu(ce_percent: float, nuc_mv: float) -> float:
    ce_clamped = min(max(ce_percent, 0.0), 100.0)
    return round(ce_clamped / (1.0 + max(0.0, nuc_mv) / 100.0), 3)


def _score_full_cell(retention_percent: float, ee_percent: Optional[float]) -> float:
    ret_clamped = min(max(0.0, retention_percent), 100.0)
    if ee_percent is not None:
        ee_clamped = min(max(ee_percent, 0.0), 100.0)
        return round(ret_clamped * (0.5 + 0.5 * ee_clamped / 100.0), 3)
    return round(ret_clamped, 3)


def _score_eis(rct_val: float, rs_val: Optional[float]) -> float:
    rct_pos = max(0.0, rct_val)
    rs_pos = max(0.0, rs_val) if rs_val is not None else 0.0
    return round(1000.0 / (1.0 + rct_pos + rs_pos), 3)


def _score_lsv(esw_v: float, jcorr_ma_cm2: Optional[float]) -> float:
    esw_pos = max(0.0, esw_v)
    jc_pos = max(0.0, jcorr_ma_cm2) if jcorr_ma_cm2 is not None else 0.0
    return round((esw_pos * 50.0) / (1.0 + jc_pos), 3)


def _score_cv(metric_mv: float) -> float:
    return round(100.0 / (1.0 + max(0.0, metric_mv) / 50.0), 3)


def compute_observation_score(
    profile: str,
    objectives: Mapping[str, Optional[float]],
    is_viable: bool,
    status: str,
    *,
    extra_metrics: Optional[Mapping[str, Optional[float]]] = None,
) -> Optional[float]:
    """Compute canonical technique-adapted scalar merit score across all 6 electrochemical techniques."""
    if str(status or "").strip().lower() == "pending_cycling":
        return None
    if not is_viable:
        return 0.0

    canonical = normalize_profile_name(profile)

    if canonical == "Zn||Zn":
        life = _lookup_metric(objectives, extra_metrics, "active_lifespan_hours")
        overpot = _lookup_metric(objectives, extra_metrics, "mean_overpotential_mv")
        if life is None or overpot is None:
            return None
        return _score_zn_zn(life, overpot)

    if canonical == "Zn||Cu":
        ce = _lookup_metric(objectives, extra_metrics, "average_ce_percent")
        nuc = _lookup_metric(objectives, extra_metrics, "mean_nucleation_overpotential_mv")
        if ce is None or nuc is None:
            return None
        if ce > ASYMMETRIC_CE_HARD_AVG_PERCENT:
            return 0.0
        return _score_zn_cu(ce, nuc)

    if canonical == "Full Cell":
        ret = _lookup_metric(objectives, extra_metrics, "capacity_retention_percent")
        if ret is None:
            return None
        avg_ce = _lookup_metric(objectives, extra_metrics, "average_coulombic_efficiency_percent")
        if avg_ce is not None and avg_ce > 105.0:
            return 0.0
        ee = _lookup_metric(
            objectives,
            extra_metrics,
            "average_energy_efficiency_percent",
            "energy_efficiency_percent",
        )
        return _score_full_cell(ret, ee)

    if canonical == "EIS":
        # Prefer area-specific resistance (Ohm*cm^2) matching TECHNIQUE_OBJECTIVE_PRESETS["EIS"]
        rct = _lookup_metric(
            objectives,
            extra_metrics,
            "asr_rct_ohm_cm2",
            "charge_transfer_resistance_rct_ohm",
        )
        rs = _lookup_metric(
            objectives,
            extra_metrics,
            "asr_rs_ohm_cm2",
            "solution_resistance_rs_ohm",
        )
        if rct is None:
            return None
        return _score_eis(rct, rs)

    if canonical == "LSV":
        esw = _lookup_metric(objectives, extra_metrics, "electrochemical_stability_window_v")
        if esw is None:
            return None
        jc = _lookup_metric(objectives, extra_metrics, "corrosion_current_jcorr_ma_cm2")
        return _score_lsv(esw, jc)

    if canonical == "CV":
        metric = _lookup_metric(
            objectives,
            extra_metrics,
            "nucleation_overpotential_mv",
            "peak_separation_delta_ep_mv",
        )
        if metric is None:
            return None
        return _score_cv(metric)

    return None


def compute_cell_performance_score(
    report: Optional[ElectrochemicalAnalysisReport],
) -> Optional[float]:
    """
    Canonical, NaN/None/negative-safe multi-technique performance merit scorer across all 6 techniques.

    - Symmetric (`Zn||Zn`): returns `0.0` for Cycle-1 instant shorts/passivation or zero-active-cycle
      failures or missing/non-finite metrics; otherwise `round(active_h / (1 + max(0, overpot) / 50), 3)`.
    - Asymmetric (`Zn||Cu`): `round(ce_clamped / (1 + max(0, nuc) / 100), 3)`.
    - Full Cell: retention weighted by canonical EE (`average_energy_efficiency_percent` or fallback
      `energy_efficiency_percent`), or retention alone if EE is absent.
    - LSV: `round((esw * 50) / (1 + jcorr), 3)`.
    - CV: `round(100 / (1 + max(0, nuc_or_delta_ep) / 50), 3)`.
    """
    if report is None:
        return None

    if report.symmetric_cell is not None:
        state = extract_symmetric_failure_state(report.symmetric_cell, report=report, min_viable_cycles=1)
        if (
            not state.is_viable
            or state.is_instant_failure
            or state.active_lifespan_hours is None
            or state.mean_overpotential_mv is None
        ):
            return 0.0
        return _score_zn_zn(state.active_lifespan_hours, state.mean_overpotential_mv)

    if report.asymmetric_cell is not None:
        asym = report.asymmetric_cell
        ce = _safe_finite_float(asym.average_ce_percent)
        nuc = _safe_finite_float(asym.mean_nucleation_overpotential_mv)
        asym_fm = str(getattr(asym, "failure_mode", "none") or "none").strip().lower()
        if (
            asym.total_cycles < 1
            or getattr(asym, "short_circuit_detected", False)
            or is_asymmetric_anomalous_ce(asym)
            or asym_fm != "none"
            or ce is None
            or nuc is None
        ):
            return 0.0
        return _score_zn_cu(ce, nuc)

    if report.full_cell is not None:
        fc = report.full_cell
        ret = _safe_finite_float(fc.capacity_retention_percent)
        avg_ce = _safe_finite_float(fc.average_coulombic_efficiency_percent)
        fc_fm = str(getattr(fc, "failure_mode", "none") or "none").strip().lower()
        if (
            fc.total_cycles < 1
            or ret is None
            or getattr(fc, "overcharge_short_detected", False)
            or (avg_ce is not None and avg_ce > 105.0)
            or fc_fm in {"overcharge_short", "anomalous_ce", "dendritic_short", "short_circuit", "sudden_death"}
        ):
            return 0.0
        ee = resolve_full_cell_ee(fc)
        return _score_full_cell(ret, ee)

    if report.lsv is not None:
        lsv = report.lsv
        esw = _safe_finite_float(lsv.electrochemical_stability_window_v)
        if esw is None:
            return None
        jc = _safe_finite_float(lsv.corrosion_current_jcorr_ma_cm2)
        return _score_lsv(esw, jc)

    if report.cv is not None:
        cv = report.cv
        metric = _safe_finite_float(cv.nucleation_overpotential_mv)
        if metric is None:
            metric = _safe_finite_float(cv.peak_separation_delta_ep_mv)
        if metric is None:
            return None
        return _score_cv(metric)

    return None


def infer_observation_profile(obs: OptimizationObservation) -> Optional[str]:
    """Infer canonical technique profile name from an OptimizationObservation's populated keys."""
    for tech_name in ("Zn||Zn", "Zn||Cu", "Full Cell", "EIS", "LSV", "CV"):
        specs = TECHNIQUE_OBJECTIVE_PRESETS[tech_name]
        if any(spec.extract_raw(obs) is not None for spec in specs):
            return tech_name
    if resolve_full_cell_ee(obs.objectives) is not None or resolve_full_cell_ee(obs.extra_metrics) is not None:
        return "Full Cell"
    return None


def score_observation(
    obs: OptimizationObservation,
    *,
    profile: Optional[str] = None,
    specs: Optional[Sequence[ObjectiveSpec]] = None,
) -> Optional[float]:
    """Return canonical scalar merit score for an OptimizationObservation (honoring stored score first)."""
    if str(obs.status or "").strip().lower() == "pending_cycling":
        return None
    if not obs.is_viable:
        return 0.0
    stored = _safe_finite_float(obs.performance_score)
    if stored is not None:
        return stored

    resolved_profile = normalize_profile_name(profile) if profile else infer_observation_profile(obs)
    if resolved_profile is not None:
        computed = compute_observation_score(
            resolved_profile,
            obs.objectives,
            obs.is_viable,
            obs.status,
            extra_metrics=obs.extra_metrics,
        )
        if computed is not None:
            return computed

    if specs:
        tv = specs[0].extract_transformed(obs)
        if tv is not None and math.isfinite(tv):
            return specs[0].sign * tv
    return None


# =====================================================================
# Canonical Pareto Frontier & Clamped Hypervolume
# =====================================================================

def compute_pareto_indices(vectors_max: Sequence[Sequence[float]]) -> Set[int]:
    """
    Identify indices of non-dominated maximization vectors, delegating dominance to
    `optimization.bo_engine.compute_pareto_front` ($O(n \\log n)$ 2D sweep) and preserving ties.
    """
    if not vectors_max:
        return set()

    by_dim: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    for idx, raw_vec in enumerate(vectors_max):
        arr = np.asarray(raw_vec, dtype=float)
        if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
            continue
        by_dim.setdefault(int(arr.size), []).append((idx, arr))

    pareto_indices: Set[int] = set()
    for group in by_dim.values():
        mat = np.vstack([v for _, v in group])
        front = compute_pareto_front(mat)
        if len(front) == 0:
            continue
        front_keys = {tuple(row.tolist()) for row in np.round(front, 12)}
        for orig_idx, vec in group:
            key = tuple(np.round(vec, 12).tolist())
            if key in front_keys:
                pareto_indices.add(orig_idx)
    return pareto_indices


def extract_pareto_vector(
    cell: FormulatedCellResult,
) -> Tuple[bool, Optional[Tuple[float, ...]]]:
    """
    Determine Pareto eligibility and maximization-oriented objective vector for a cell.

    Hard viability gate:
    - Any cell with `is_viable == False`, failed/shorted Cycle-1 status, missing (`None`) or
      non-finite (`NaN`/`inf`) or physically negative overpotential is NEVER Pareto-optimal.
    """
    meta = cell.metadata or {}
    if meta.get("is_viable") is False:
        return False, None
    if cell.status in {"failed", "error", "pending_cycling"}:
        return False, None

    report = cell.analysis_report
    if report is None:
        if cell.status in {"shorted", "passivated"}:
            return False, None
        score = _safe_finite_float(cell.performance_score)
        if score is None:
            return False, None
        return True, (score,)

    try:
        obs = OptimizationObservation.from_cell_result(cell)
    except (ValueError, TypeError) as exc:
        logger.debug("Skipping cell '%s' from Pareto vector extraction: %s", cell.sample_id, exc)
        return False, None
    if not obs.is_viable:
        return False, None

    if report.symmetric_cell is not None:
        state = extract_symmetric_failure_state(report.symmetric_cell, report=report, min_viable_cycles=1)
        ah = state.active_lifespan_hours
        ov = state.mean_overpotential_mv
        if ah is None or ov is None or ah <= 0.0 or ov < 0.0:
            return False, None
        return True, (ah, -ov)

    if report.asymmetric_cell is not None:
        ce = _safe_finite_float(obs.objectives.get("average_ce_percent"))
        nuc = _safe_finite_float(obs.objectives.get("mean_nucleation_overpotential_mv"))
        if ce is None or nuc is None or ce < 0.0 or nuc < 0.0:
            return False, None
        return True, (ce, -nuc)

    if report.full_cell is not None:
        ret = _safe_finite_float(obs.objectives.get("capacity_retention_percent"))
        ee = resolve_full_cell_ee(obs.objectives)
        if ee is None:
            ee = resolve_full_cell_ee(report.full_cell)
        if ret is None or ret < 0.0:
            return False, None
        if ee is not None and ee >= 0.0:
            return True, (ret, ee)
        return True, (ret,)

    if report.lsv is not None:
        esw = _safe_finite_float(obs.objectives.get("electrochemical_stability_window_v"))
        jc = _safe_finite_float(obs.objectives.get("corrosion_current_jcorr_ma_cm2"))
        if esw is None or esw < 0.0:
            return False, None
        if jc is not None and jc >= 0.0:
            return True, (esw, -jc)
        return True, (esw,)

    if report.cv is not None:
        nuc = _safe_finite_float(obs.objectives.get("nucleation_overpotential_mv"))
        dep = _safe_finite_float(obs.objectives.get("peak_separation_delta_ep_mv"))
        vals: List[float] = []
        if nuc is not None and nuc >= 0.0:
            vals.append(-nuc)
        if dep is not None and dep >= 0.0:
            vals.append(-dep)
        if not vals:
            return False, None
        return True, tuple(vals)

    score = _safe_finite_float(cell.performance_score)
    if score is not None:
        return True, (score,)
    return False, None


def compute_pareto_frontier_cells(
    cells: Sequence[FormulatedCellResult],
) -> Tuple[List[FormulatedCellResult], Optional[FormulatedCellResult]]:
    """
    Identify multi-objective Pareto-optimal cells and champion cell via `compute_pareto_front`.

    Never compares Pydantic cell instances with `==` and gates strictly against non-viable cells.
    """
    for c in cells:
        c.is_pareto_optimal = False

    eligible: List[Tuple[FormulatedCellResult, Tuple[float, ...]]] = []
    for c in cells:
        is_ok, vec = extract_pareto_vector(c)
        if is_ok and vec is not None:
            eligible.append((c, vec))

    if not eligible:
        return [], None

    pareto_idx = compute_pareto_indices([vec for _, vec in eligible])
    pareto_candidates: List[FormulatedCellResult] = []
    for idx, (cell, _) in enumerate(eligible):
        if idx in pareto_idx:
            cell.is_pareto_optimal = True
            pareto_candidates.append(cell)

    frontier = pareto_candidates if pareto_candidates else [c for c, _ in eligible]
    def _cell_sort_key(c: FormulatedCellResult) -> float:
        score = _safe_finite_float(c.performance_score)
        return score if score is not None else float("-inf")

    best_cand = max(frontier, key=_cell_sort_key)
    return pareto_candidates, best_cand


def compute_pareto_observation_ids(
    observations: Sequence[OptimizationObservation],
    *,
    profile: Optional[str] = None,
    objectives: Optional[Sequence[ObjectiveSpec]] = None,
) -> Set[str]:
    """Identify `sample_id`s of non-dominated viable observations via `compute_pareto_front`."""
    viable = [o for o in observations if str(o.status or "").lower() != "pending_cycling" and o.is_viable]
    if not viable:
        return set()

    specs: List[ObjectiveSpec]
    if objectives:
        specs = list(objectives)
    elif profile:
        specs = get_default_objectives(normalize_profile_name(profile))
    else:
        specs = infer_objectives_from_observations(viable)

    valid_obs: List[OptimizationObservation] = []
    vectors: List[List[float]] = []
    for obs in viable:
        vec: List[float] = []
        complete = True
        for spec in specs:
            raw = spec.extract_raw(obs)
            if raw is None and spec.name == "average_energy_efficiency_percent":
                raw = resolve_full_cell_ee(obs.objectives)
                if raw is None:
                    raw = resolve_full_cell_ee(obs.extra_metrics)
            if raw is None or not math.isfinite(raw):
                complete = False
                break
            vec.append(spec.sign * float(raw))
        if complete and vec:
            valid_obs.append(obs)
            vectors.append(vec)

    if not vectors:
        return set()

    pareto_idx = compute_pareto_indices(vectors)
    return {valid_obs[i].sample_id for i in pareto_idx}


def _coerce_observation_item(item: Any) -> Optional[OptimizationObservation]:
    """Coerce an OptimizationObservation, FormulatedCellResult, or observation-like dict."""
    if isinstance(item, OptimizationObservation):
        return item
    if isinstance(item, FormulatedCellResult):
        return OptimizationObservation.from_cell_result(item)
    if isinstance(item, Mapping):
        if "sample_id" in item and "additive_conc_mM" in item and "salt_conc_M" in item:
            try:
                return OptimizationObservation.model_validate(item)
            except ValueError:
                pass
        raw_objs = item.get("objectives")
        objs: Dict[str, Optional[float]] = {}
        if isinstance(raw_objs, Mapping):
            for k, v in raw_objs.items():
                objs[str(k)] = _safe_finite_float(v)
        raw_extra = item.get("extra_metrics")
        extra: Dict[str, Optional[float]] = {}
        if isinstance(raw_extra, Mapping):
            for k, v in raw_extra.items():
                extra[str(k)] = _safe_finite_float(v)
        raw_status = str(item.get("status") or "viable").strip().lower()
        valid_statuses = {"viable", "shorted", "passivated", "failed", "censored", "pending_cycling"}
        status_clean: ObservationStatus = (
            raw_status if raw_status in valid_statuses else "viable"  # type: ignore[assignment]
        )
        return OptimizationObservation(
            sample_id=str(item.get("sample_id") or "obs"),
            additive_conc_mM=max(0.0, _safe_finite_float(item.get("additive_conc_mM")) or 0.0),
            salt_conc_M=max(0.0, _safe_finite_float(item.get("salt_conc_M")) or 0.0),
            objectives=objs,
            extra_metrics=extra,
            performance_score=_safe_finite_float(item.get("performance_score")),
            status=status_clean,
            is_viable=bool(item.get("is_viable", True)),
        )
    return None


def compute_observations_hypervolume(
    observations: Sequence[Any],
    *,
    objectives: Optional[Sequence[ObjectiveSpec]] = None,
    ndigits: int = 6,
    empty_value: Optional[float] = None,
) -> Optional[float]:
    """
    Compute canonical clamped Pareto hypervolume across viable observations.

    Uses each objective's canonical `ref_value` (e.g., `0.0 h` lifespan and `250.0 mV`
    overpotential for `Zn||Zn`) clamped strictly below all observed points via
    `min(fixed_ref, col_min - 0.05 * col_span)` so high-overpotential viable cells never
    collapse to HV = 0.0 and BO diagnostics, campaign history, and convergence plots agree.
    """
    coerced: List[OptimizationObservation] = []
    for item in observations:
        obs = _coerce_observation_item(item)
        if obs is not None and str(obs.status or "").lower() != "pending_cycling" and obs.is_viable:
            coerced.append(obs)

    if not coerced:
        return empty_value

    specs: List[ObjectiveSpec] = (
        list(objectives)
        if objectives is not None and len(objectives) > 0
        else infer_objectives_from_observations(coerced)
    )
    if not specs:
        return empty_value

    rows: List[List[float]] = []
    for obs in coerced:
        vals: List[float] = []
        ok = True
        for spec in specs:
            tv = spec.extract_transformed(obs)
            if tv is None and spec.name == "average_energy_efficiency_percent":
                raw_ee = resolve_full_cell_ee(obs.objectives)
                if raw_ee is None:
                    raw_ee = resolve_full_cell_ee(obs.extra_metrics)
                if raw_ee is not None:
                    tv = spec.apply_transform(raw_ee)
            if tv is None or not math.isfinite(tv):
                ok = False
                break
            vals.append(spec.sign * tv)
        if ok and vals:
            rows.append(vals)

    if not rows:
        return empty_value

    mat = np.asarray(rows, dtype=float)
    ref = np.empty(len(specs), dtype=float)
    for j, spec in enumerate(specs):
        col_min = float(np.min(mat[:, j]))
        col_span = max(float(np.max(mat[:, j]) - col_min), 1.0)
        if spec.ref_value is not None:
            fixed_ref = spec.sign * float(spec.ref_value)
            # Clamp strictly below all observed points so viable outliers keep positive HV
            ref[j] = min(fixed_ref, col_min - 0.05 * col_span)
        else:
            ref[j] = col_min - 0.1 * col_span

    return round(float(compute_pareto_hypervolume(mat, ref)), ndigits)
