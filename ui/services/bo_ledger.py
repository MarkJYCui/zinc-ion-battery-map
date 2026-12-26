"""Pure, Streamlit-free BO ledger, Tell extraction, snapshot restore, and custom dossier services.

Extracted from `app.py` in REF-13 (`CQ1a-03`, `CQ1a-04`) to enable direct unit testing without
AST-`exec` and keep all domain/BO data transformations cleanly decoupled from Streamlit widgets.
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
import re
import tempfile
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from analysis.analyzer_cli import run_analysis
from analysis.visualization.common import hours_to_time_unit
from localization import SUPPORTED_LANGUAGES, TRANSLATIONS, get_text
from map_orchestrator import (
    MAPOrchestrator,
    _build_locked_constraints,
    sync_custom_formulation_pipeline,
)
from models import (
    BODiagnostics,
    CampaignResult,
    ConcentrationAnchor,
    DispensingSchedule,
    DoEParameter,
    DoEPlan,
    ElectrochemicalAnalysisReport,
    FormulatedCellResult,
    FormulationConstraints,
    FormulationPoint,
    ObservationStatus,
    OptimizationObservation,
    RoboticVial,
    WetLabCampaignSnapshot,
)
from optimization.bo_engine import BayesianOptimizationEngine, get_default_objectives
from optimization.concentration_anchor import (
    CANONICAL_ELECTROLYTE_PROFILES,
    ConcentrationAnchorEngine,
)
from optimization.dispenser import RoboticDispenserEngine
from orchestration.configs import DEFAULT_DOE_SAMPLES
from orchestration.observation_builder import (
    ReportObservationFields,
    extract_report_observation_fields,
)
from orchestration.scoring import (
    compute_observation_score as _canonical_compute_observation_score,
    compute_pareto_observation_ids,
    resolve_active_symmetric_metric,
)

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Canonical Option Sets, Column Specs & Regex Constants
# -----------------------------------------------------------------------------
DOE_METHOD_OPTIONS: Tuple[str, ...] = ("lhs", "ccd", "sobol", "bayesian")
AL_STRATEGY_OPTIONS: Tuple[str, ...] = ("exploration", "balanced", "refine")
RACK_FORMAT_OPTIONS: Tuple[str, ...] = ("24-vial rack", "96-well plate")
OBJECTIVE_PROFILE_OPTIONS: Tuple[str, ...] = ("Zn||Zn", "Zn||Cu", "Full Cell", "EIS", "LSV")

_DOE_METHOD_OPTIONS: List[str] = list(DOE_METHOD_OPTIONS)
_AL_STRATEGY_OPTIONS: List[str] = list(AL_STRATEGY_OPTIONS)
_RACK_FORMAT_OPTIONS: List[str] = list(RACK_FORMAT_OPTIONS)
_OBJECTIVE_PROFILE_OPTIONS: List[str] = list(OBJECTIVE_PROFILE_OPTIONS)

_SAMPLE_EXTRACTION_JSON_PATH: Path = (
    Path(__file__).resolve().parent.parent.parent / "samples" / "test_extraction.json"
)

BO_LEDGER_STATUS_CHOICES: List[str] = [
    "pending_cycling",
    "viable",
    "shorted",
    "soft_short",
    "passivated",
    "right_censored",
]
_BO_LEDGER_STATUS_CHOICES: List[str] = BO_LEDGER_STATUS_CHOICES

BO_PROFILE_COLUMN_SPECS: Dict[str, List[Tuple[str, str, str, Tuple[str, ...]]]] = {
    "Zn||Zn": [
        ("active_lifespan_hours", "Active Lifespan (h)", "%.1f", ()),
        ("mean_overpotential_mv", "Mean Overpotential (mV)", "%.1f", ()),
    ],
    "Zn||Cu": [
        ("average_ce_percent", "Average CE (%)", "%.2f", ()),
        ("mean_nucleation_overpotential_mv", "Nucleation Overpotential (mV)", "%.1f", ()),
    ],
    "Full Cell": [
        ("capacity_retention_percent", "Capacity Retention (%)", "%.1f", ()),
        ("average_energy_efficiency_percent", "Energy Efficiency (%)", "%.1f", ()),
    ],
    "EIS": [
        ("asr_rct_ohm_cm2", "Rct·A (Ω·cm²)", "%.2f", ("charge_transfer_resistance_rct_ohm",)),
        ("asr_rs_ohm_cm2", "Rs·A (Ω·cm²)", "%.2f", ("solution_resistance_rs_ohm",)),
    ],
    "LSV": [
        ("electrochemical_stability_window_v", "ESW (V)", "%.2f", ()),
        ("corrosion_current_jcorr_ma_cm2", "j_corr (mA/cm²)", "%.3f", ()),
    ],
}
_BO_PROFILE_COLUMN_SPECS = BO_PROFILE_COLUMN_SPECS

BO_PROFILE_COLUMN_LOCALE_KEYS: Dict[str, str] = {
    "active_lifespan_hours": "bo_col_active_lifespan_hours",
    "mean_overpotential_mv": "bo_col_mean_overpotential_mv",
    "average_ce_percent": "bo_col_average_ce_percent",
    "mean_nucleation_overpotential_mv": "bo_col_mean_nucleation_overpotential_mv",
    "capacity_retention_percent": "bo_col_capacity_retention_percent",
    "average_energy_efficiency_percent": "bo_col_average_energy_efficiency_percent",
    "asr_rct_ohm_cm2": "bo_col_asr_rct_ohm_cm2",
    "asr_rs_ohm_cm2": "bo_col_asr_rs_ohm_cm2",
    "electrochemical_stability_window_v": "bo_col_electrochemical_stability_window_v",
    "corrosion_current_jcorr_ma_cm2": "bo_col_corrosion_current_jcorr_ma_cm2",
}

_BO_LEDGER_STATUS_LOCALE_KEYS: Dict[str, str] = {
    "pending_cycling": "bo_status_pending_cycling",
    "viable": "bo_status_viable",
    "shorted": "bo_status_shorted",
    "soft_short": "bo_status_soft_short",
    "passivated": "bo_status_passivated",
    "right_censored": "bo_status_right_censored",
    "censored": "bo_status_right_censored",
    "failed": "bo_status_failed",
}

_LAB_RESULT_METRIC_ALIASES: Dict[str, Tuple[str, ...]] = {
    "active_lifespan_hours": ("active_lifespan_hours", "active_lifespan_h", "lifespan_h", "lifespan_hours", "lifespan"),
    "mean_overpotential_mv": ("mean_overpotential_mv", "overpotential_mv", "overpotential", "eta_mv"),
    "average_ce_percent": ("average_ce_percent", "average_ce", "ce_percent", "ce"),
    "mean_nucleation_overpotential_mv": ("mean_nucleation_overpotential_mv", "nucleation_overpotential_mv", "nucleation_mv"),
    "capacity_retention_percent": ("capacity_retention_percent", "capacity_retention", "retention_percent", "retention"),
    "average_energy_efficiency_percent": ("average_energy_efficiency_percent", "energy_efficiency_percent", "energy_efficiency", "ee_percent"),
    "asr_rct_ohm_cm2": ("asr_rct_ohm_cm2", "rct_a", "charge_transfer_resistance_rct_ohm", "rct_ohm", "rct"),
    "asr_rs_ohm_cm2": ("asr_rs_ohm_cm2", "rs_a", "solution_resistance_rs_ohm", "rs_ohm", "rs"),
    "electrochemical_stability_window_v": ("electrochemical_stability_window_v", "esw_v", "esw"),
    "corrosion_current_jcorr_ma_cm2": ("corrosion_current_jcorr_ma_cm2", "j_corr_ma_cm2", "jcorr_ma_cm2", "jcorr"),
}

_FILENAME_VIAL_TOKEN_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])(R\d+[_-]?S\d{1,3}|S\d{1,3}|[A-H](?:1[0-2]|[1-9]))(?=$|[^A-Za-z0-9])",
    re.IGNORECASE,
)

_LENGTHSCALE_SHORT_NAMES: Dict[str, str] = {
    "active_lifespan_hours": "Lifespan",
    "mean_overpotential_mv": "Overpot",
    "average_ce_percent": "CE",
    "mean_nucleation_overpotential_mv": "Nuc η",
    "capacity_retention_percent": "Retention",
    "average_energy_efficiency_percent": "EE",
}

_LENGTHSCALE_SHORT_NAME_KEYS: Dict[str, str] = {
    "active_lifespan_hours": "bo_ls_short_lifespan",
    "mean_overpotential_mv": "bo_ls_short_overpot",
    "average_ce_percent": "bo_ls_short_ce",
    "mean_nucleation_overpotential_mv": "bo_ls_short_nuc_eta",
    "capacity_retention_percent": "bo_ls_short_retention",
    "average_energy_efficiency_percent": "bo_ls_short_ee",
}

_UI_STATUS_ALIASES: Dict[str, str] = {
    "censored": "right_censored",
    "survivor": "right_censored",
    "right_censored": "right_censored",
    "pending": "pending_cycling",
    "pending_cycling": "pending_cycling",
    "": "pending_cycling",
    "short": "shorted",
    "shorted": "shorted",
    "dendritic_short": "shorted",
    "short_circuit": "shorted",
    "soft_short": "soft_short",
    "passivated": "passivated",
    "passivation": "passivated",
    "polarization_cut_off": "passivated",
    "viable": "viable",
    "completed": "viable",
    "ok": "viable",
    "stable": "viable",
}


# -----------------------------------------------------------------------------
# Pure Formatting, Numeric & Plan-Signature Utilities
# -----------------------------------------------------------------------------

def _safe_float_or_none(val: Any) -> Optional[float]:
    """Convert a scalar or table cell value to a finite float or None."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped or stripped.lower() in {"nan", "none", "null", "n/a", "-"}:
            return None
        val = stripped
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _fmt_metric(val: Any, fmt: str = ".1f", suffix: str = "") -> str:
    """Safely format an optional finite numeric metric, returning 'N/A' otherwise."""
    num = _safe_float_or_none(val)
    if num is None:
        return "N/A"
    return f"{num:{fmt}}{suffix}"


def _format_failure_mode_localized(mode: Optional[str], lang: str = "en") -> str:
    """Format an internal failure mode code cleanly via `localization.get_text` without Streamlit."""
    if not mode or mode in ("none", "None", ""):
        return get_text("failure_none", lang=lang)
    key = f"failure_{mode}"
    localized = get_text(key, lang=lang)
    if localized != key:
        return localized
    clean = str(mode).replace("_", " ").strip().title()
    if "Dendritic" in clean and "Circuit" not in clean:
        clean = "Dendritic Short Circuit"
    return clean


def get_bo_profile_column_label(
    col_key: str,
    *,
    lang: str = "en",
    default_label: Optional[str] = None,
) -> str:
    """Resolve localized UI column label for a canonical BO profile metric key."""
    loc_key = BO_PROFILE_COLUMN_LOCALE_KEYS.get(col_key)
    if loc_key:
        translated = get_text(loc_key, lang=lang)
        if translated != loc_key:
            return translated
    if default_label:
        return default_label
    return col_key.replace("_", " ").title()


def format_bo_status_label(status: Optional[str], *, lang: str = "en") -> str:
    """Format a canonical BO ledger status code for UI display in `lang`."""
    raw = str(status or "pending_cycling").strip().lower()
    loc_key = _BO_LEDGER_STATUS_LOCALE_KEYS.get(raw)
    if loc_key:
        translated = get_text(loc_key, lang=lang)
        if translated != loc_key:
            return translated
    return raw.replace("_", " ").title()


def _format_lengthscales(
    ls_map: Optional[Mapping[str, Sequence[float]]],
    *,
    lang: str = "en",
) -> str:
    """Format GP ARD lengthscale dictionary concisely for status logs & KPI cards."""
    cold_lbl = get_text("bo_cold_start_sobol_short", lang=lang)
    if not ls_map:
        return cold_lbl
    parts: List[str] = []
    for obj_key, vals in ls_map.items():
        if not vals:
            continue
        loc_key = _LENGTHSCALE_SHORT_NAME_KEYS.get(obj_key)
        if loc_key:
            lbl = get_text(loc_key, lang=lang)
        else:
            lbl = _LENGTHSCALE_SHORT_NAMES.get(obj_key, obj_key.replace("_", " ").title())
        vec_str = ", ".join(
            f"{float(v):.2f}" for v in vals if v is not None and math.isfinite(float(v))
        )
        if vec_str:
            parts.append(f"{lbl} [{vec_str}]")
    return " | ".join(parts) if parts else cold_lbl


def _hours_to_display_time_unit(hours: float, time_unit: Optional[str]) -> float:
    """Convert a duration in hours into the dataset's `display_time` axis unit."""
    return hours_to_time_unit(hours, time_unit)


def _resolve_symm_active_metric(symm: Any, field_name: str, fallback_attr: str) -> Any:
    """Resolve symmetric active-cycling metric via canonical `orchestration.scoring` helper."""
    return resolve_active_symmetric_metric(symm, field_name, fallback_attr)


def refresh_plan_prose_for_lang(
    plan: Optional[DoEPlan],
    anchor: Optional[ConcentrationAnchor],
    lang: str,
) -> None:
    """Refresh anchor rationale prose in place on language switch without mutating formulations."""
    if plan is None or anchor is None:
        return
    try:
        refreshed = ConcentrationAnchorEngine().calculate_anchor(
            additive_name=anchor.additive_name,
            published_conc_mM=float(anchor.published_concentration),
            parent_electrolyte=anchor.parent_electrolyte,
            target_electrolyte=anchor.target_electrolyte,
            smiles=anchor.smiles,
            is_baseline_unspecified=anchor.is_baseline_unspecified,
            reported_in_file=anchor.reported_in_file,
            published_unit=anchor.published_unit,
            unit_conversion_warning=anchor.unit_conversion_warning,
            lang=lang,
        )
        anchor.electrolyte_adjustment_rationale = refreshed.electrolyte_adjustment_rationale
        plan.electrolyte_adjustment_rationale = refreshed.electrolyte_adjustment_rationale
    except (ValueError, TypeError) as exc:
        logger.debug("Skipped in-place anchor rationale relocalization: %s", exc)


def build_tab3_plan_signature(
    *,
    additive_name: str,
    smiles: str,
    published_conc_mM: float,
    parent_electrolyte: str,
    target_salt: str,
    doe_method: str,
    num_doe_samples: int,
    rack_format: str,
    total_vol_ul: float,
    enforce_stock_balance: bool,
    enforce_min_pipette: bool,
) -> Tuple[Any, ...]:
    """Return the canonical 11-parameter freshness tuple for Tab 3 DoE/OT-2 plan caching."""
    return (
        str(additive_name),
        str(smiles or ""),
        round(float(published_conc_mM), 6),
        str(parent_electrolyte or "").strip(),
        str(target_salt),
        str(doe_method or "lhs").lower(),
        int(num_doe_samples),
        str(rack_format),
        round(float(total_vol_ul), 3),
        bool(enforce_stock_balance),
        bool(enforce_min_pipette),
    )


# -----------------------------------------------------------------------------
# Typed Demo Campaign Runner (replaces 17-argument signature, CQ1a-03)
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class DemoCampaignRunConfig:
    """Typed parameter bundle for isolated TemporaryDirectory Demo Mode BO runs."""

    is_demo: bool
    additive_name: Optional[str]
    published_conc_mM: float
    smiles: Optional[str]
    parent_electrolyte: str
    target_salt: str
    doe_method: str
    num_doe_samples: int
    closed_loop_iterations: int
    bo_batch_size: int
    rack_format: str
    total_volume_uL: float
    seed: int
    al_strategy: str
    enforce_stock_balance: bool
    enforce_min_pipette: bool
    progress_callback: Optional[Callable[[int, int, Dict[str, Any]], None]] = None
    lang: str = "en"


def run_demo_campaign_in_tempdir(config: DemoCampaignRunConfig) -> CampaignResult:
    """Execute Demo Mode `MAPOrchestrator` strictly inside a per-session TemporaryDirectory."""
    extraction_src = (
        str(_SAMPLE_EXTRACTION_JSON_PATH)
        if (config.is_demo and _SAMPLE_EXTRACTION_JSON_PATH.exists())
        else None
    )
    with tempfile.TemporaryDirectory(prefix="zib_map_demo_") as tmp_dir:
        orchestrator = MAPOrchestrator(output_dir=tmp_dir)
        if int(config.closed_loop_iterations) >= 2:
            result = orchestrator.run_closed_loop_campaign(
                from_extraction=extraction_src,
                additive_name=config.additive_name or None,
                published_conc_mM=float(config.published_conc_mM),
                smiles=config.smiles or None,
                parent_electrolyte=config.parent_electrolyte,
                target_salt=config.target_salt,
                doe_method=config.doe_method,
                initial_samples=int(config.num_doe_samples),
                max_iterations=int(config.closed_loop_iterations),
                samples_per_iteration=int(config.bo_batch_size),
                rack_format=config.rack_format,
                total_volume_uL=float(config.total_volume_uL),
                use_benchmark=True,
                seed=int(config.seed),
                al_strategy=config.al_strategy,
                no_html=True,
                enforce_stock_balance=bool(config.enforce_stock_balance),
                enforce_min_pipette=bool(config.enforce_min_pipette),
                progress_callback=config.progress_callback,
                lang=config.lang,
            )
        else:
            result = orchestrator.run_full_campaign(
                from_extraction=extraction_src,
                additive_name=config.additive_name or None,
                published_conc_mM=float(config.published_conc_mM),
                smiles=config.smiles or None,
                parent_electrolyte=config.parent_electrolyte,
                target_salt=config.target_salt,
                doe_method=config.doe_method,
                num_samples=int(config.num_doe_samples),
                rack_format=config.rack_format,
                total_volume_uL=float(config.total_volume_uL),
                use_benchmark=True,
                seed=int(config.seed),
                no_html=True,
                enforce_stock_balance=bool(config.enforce_stock_balance),
                enforce_min_pipette=bool(config.enforce_min_pipette),
                progress_callback=config.progress_callback,
                lang=config.lang,
            )
    result.output_dir = "in-memory (session)"
    return result


def _run_demo_campaign_in_tempdir(
    config: Optional[DemoCampaignRunConfig] = None,
    **kwargs: Any,
) -> CampaignResult:
    """Backward-compatible entry point accepting either `DemoCampaignRunConfig` or legacy kwargs."""
    if config is not None:
        return run_demo_campaign_in_tempdir(config)
    return run_demo_campaign_in_tempdir(DemoCampaignRunConfig(**kwargs))


# -----------------------------------------------------------------------------
# Wet-Lab Campaign Ledger, Observation Construction & Lab-Results CSV/XLSX Import
# -----------------------------------------------------------------------------

def _coerce_ledger_observations(raw_items: Any) -> List[OptimizationObservation]:
    """Coerce session ledger entries into validated `OptimizationObservation` objects."""
    if not raw_items:
        return []
    out: List[OptimizationObservation] = []
    for item in raw_items:
        if isinstance(item, OptimizationObservation):
            out.append(item)
        elif isinstance(item, FormulatedCellResult):
            out.append(OptimizationObservation.from_cell_result(item))
        elif isinstance(item, dict):
            try:
                out.append(OptimizationObservation.model_validate(item))
            except (ValueError, TypeError) as exc:
                logger.warning("Skipping malformed ledger observation entry: %s", exc)
    return out


def _ledger_digest(obs_list: Sequence[OptimizationObservation]) -> str:
    """Deterministic SHA-256 digest of a ledger observation sequence for change detection."""
    h = hashlib.sha256()
    for obs in obs_list:
        h.update(obs.model_dump_json().encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _obs_to_ui_status(obs: OptimizationObservation) -> str:
    """Map canonical `OptimizationObservation` fields to the 6-value Tab 3 UI status."""
    st_val = str(obs.status or "pending_cycling").strip().lower()
    fm_val = str(obs.failure_mode or "none").strip().lower()
    if st_val == "pending_cycling":
        return "pending_cycling"
    if obs.is_censored or st_val == "censored":
        return "right_censored"
    if fm_val == "soft_short":
        return "soft_short"
    if st_val == "shorted" or fm_val in {"dendritic_short", "short_circuit"}:
        return "shorted"
    if st_val == "passivated" or fm_val in {"polarization_cut_off", "passivation"}:
        return "passivated"
    if st_val == "viable" and obs.is_viable:
        return "viable"
    return "shorted"


def _compute_observation_score(
    profile: str,
    obj_vals: Mapping[str, Optional[float]],
    is_viable: bool,
    status: str,
    extra_metrics: Optional[Mapping[str, Optional[float]]] = None,
) -> Optional[float]:
    """Compute canonical technique-adapted scalar merit score via `orchestration.scoring`."""
    return _canonical_compute_observation_score(
        profile,
        obj_vals,
        is_viable,
        status,
        extra_metrics=extra_metrics,
    )


def _extract_profile_metric_value(
    obs: OptimizationObservation,
    key: str,
    fallback_keys: Tuple[str, ...],
) -> Optional[float]:
    for k in (key, *fallback_keys):
        if k in obs.objectives and obs.objectives[k] is not None:
            return _safe_float_or_none(obs.objectives[k])
        if k in obs.extra_metrics and obs.extra_metrics[k] is not None:
            return _safe_float_or_none(obs.extra_metrics[k])
    return None


def _ledger_to_editor_dataframe(
    obs_list: Sequence[OptimizationObservation],
    profile: str,
) -> pd.DataFrame:
    """Build a typed DataFrame using canonical column keys for Tab 3's Wet-Lab Campaign Ledger."""
    specs = BO_PROFILE_COLUMN_SPECS.get(profile, BO_PROFILE_COLUMN_SPECS["Zn||Zn"])
    col1_key, _, _, col1_fb = specs[0]
    col2_key, _, _, col2_fb = specs[1]

    if not obs_list:
        return pd.DataFrame({
            "sample_id": pd.Series(dtype="string"),
            "vial_id": pd.Series(dtype="string"),
            "iteration_round": pd.Series(dtype="int64"),
            "additive_conc_mM": pd.Series(dtype="float64"),
            "salt_conc_M": pd.Series(dtype="float64"),
            col1_key: pd.Series(dtype="float64"),
            col2_key: pd.Series(dtype="float64"),
            "status": pd.Series(dtype="string"),
        })

    rows: List[Dict[str, Any]] = []
    for obs in obs_list:
        rows.append({
            "sample_id": str(obs.sample_id or ""),
            "vial_id": str(obs.vial_id or ""),
            "iteration_round": int(obs.iteration_round),
            "additive_conc_mM": float(obs.additive_conc_mM),
            "salt_conc_M": float(obs.salt_conc_M),
            col1_key: _extract_profile_metric_value(obs, col1_key, col1_fb),
            col2_key: _extract_profile_metric_value(obs, col2_key, col2_fb),
            "status": _obs_to_ui_status(obs),
        })
    return pd.DataFrame(rows)


def _normalize_ui_status(ui_status: Any) -> str:
    raw_stripped = str(ui_status or "pending_cycling").strip().lower()
    raw_norm = raw_stripped.replace(" ", "_").replace("-", "_")
    if raw_norm in _UI_STATUS_ALIASES:
        return _UI_STATUS_ALIASES[raw_norm]
    for canon, loc_key in _BO_LEDGER_STATUS_LOCALE_KEYS.items():
        for lang in SUPPORTED_LANGUAGES:
            if TRANSLATIONS.get(lang, {}).get(loc_key, "").strip().lower() == raw_stripped:
                return _UI_STATUS_ALIASES.get(canon, "pending_cycling")
    return "pending_cycling"


def _resolve_status_and_masking(
    st_norm: str,
    profile: str,
    v1: Optional[float],
    v2: Optional[float],
    extra_metrics: Dict[str, Optional[float]],
) -> Tuple[ObservationStatus, str, bool, bool, Optional[float], Optional[float], Optional[float], bool]:
    """Resolve canonical status, failure mode, viability, censoring, and Cycle-1 masking."""
    if st_norm == "pending_cycling":
        return "pending_cycling", "none", False, False, None, v1, v2, False

    if st_norm == "viable":
        return "viable", "none", (v1 is not None or v2 is not None), False, None, v1, v2, False

    if st_norm == "right_censored":
        censor_bound = float(v1) if (profile == "Zn||Zn" and v1 is not None and v1 >= 0.0) else None
        return "censored", "none", (v1 is not None or v2 is not None), True, censor_bound, v1, v2, False

    obs_status: ObservationStatus = "passivated" if st_norm == "passivated" else "shorted"
    failure_mode = (
        "polarization_cut_off"
        if st_norm == "passivated"
        else ("soft_short" if st_norm == "soft_short" else "dendritic_short")
    )
    was_masked = False

    if profile == "Zn||Zn":
        if v1 is None or v1 <= 2.0:
            was_masked = v2 is not None
            v2 = None
            v1 = 0.0 if v1 is None else max(0.0, float(v1))
            extra_metrics["active_cycles"] = 0.0
            return obs_status, failure_mode, False, False, None, v1, v2, was_masked
        return obs_status, failure_mode, True, False, None, v1, v2, False

    if profile == "Zn||Cu" and st_norm in {"shorted", "soft_short"} and (v1 is None or v1 <= 0.0):
        was_masked = v2 is not None
        v2 = None
    return obs_status, failure_mode, False, False, None, v1, v2, was_masked


def _build_observation_from_row_fields(
    *,
    sample_id: str,
    vial_id: Optional[str],
    iteration_round: int,
    additive_conc_mM: float,
    salt_conc_M: float,
    obj1_val: Optional[float],
    obj2_val: Optional[float],
    ui_status: str,
    profile: str,
    base_obs: Optional[OptimizationObservation] = None,
    source_filename: Optional[str] = None,
    source_sha256: Optional[str] = None,
) -> Tuple[OptimizationObservation, bool]:
    """Build a validated `OptimizationObservation` enforcing Cycle-1 short overpotential masking."""
    specs = BO_PROFILE_COLUMN_SPECS.get(profile, BO_PROFILE_COLUMN_SPECS["Zn||Zn"])
    col1_key, col2_key = specs[0][0], specs[1][0]

    objectives = dict(base_obs.objectives) if base_obs is not None else {}
    extra_metrics = dict(base_obs.extra_metrics) if base_obs is not None else {}

    obs_status, failure_mode, is_viable, is_censored, censor_bound, v1, v2, was_masked = (
        _resolve_status_and_masking(
            _normalize_ui_status(ui_status),
            profile,
            _safe_float_or_none(obj1_val),
            _safe_float_or_none(obj2_val),
            extra_metrics,
        )
    )

    objectives[col1_key] = v1
    objectives[col2_key] = v2
    if profile == "EIS":
        if v1 is not None and "charge_transfer_resistance_rct_ohm" not in objectives:
            objectives["charge_transfer_resistance_rct_ohm"] = v1
        if v2 is not None and "solution_resistance_rs_ohm" not in objectives:
            objectives["solution_resistance_rs_ohm"] = v2

    perf_score = _compute_observation_score(profile, objectives, is_viable, obs_status)

    obs = OptimizationObservation(
        sample_id=str(sample_id).strip(),
        vial_id=str(vial_id).strip() if vial_id else None,
        iteration_round=max(0, int(iteration_round)),
        additive_conc_mM=max(0.0, float(additive_conc_mM)),
        salt_conc_M=max(0.0, float(salt_conc_M)),
        temperature_C=base_obs.temperature_C if base_obs is not None else None,
        objectives=objectives,
        extra_metrics=extra_metrics,
        performance_score=perf_score,
        status=obs_status,
        failure_mode=failure_mode,
        is_viable=is_viable,
        is_censored=is_censored,
        censor_bound_hours=censor_bound,
        data_origin=(base_obs.data_origin if base_obs is not None else "wet_lab"),
        source_filename=source_filename or (base_obs.source_filename if base_obs is not None else None),
        source_sha256=source_sha256 or (base_obs.source_sha256 if base_obs is not None else None),
        timestamp=base_obs.timestamp if base_obs is not None else None,
    )
    return obs, was_masked


def _localized_column_aliases(loc_key: Optional[str]) -> Tuple[str, ...]:
    if not loc_key:
        return ()
    return tuple(
        v
        for lang in SUPPORTED_LANGUAGES
        if (v := TRANSLATIONS.get(lang, {}).get(loc_key, "").strip())
    )


def _resolve_editor_metric_value(
    row: Any,
    df_cols: set[str],
    col_key: str,
    col_lbl: str,
    fallback_keys: Tuple[str, ...],
) -> Any:
    """Resolve an objective metric cell from canonical key with legacy/localized alias fallback."""
    canon_val = row.get(col_key) if col_key in df_cols else None
    if _safe_float_or_none(canon_val) is not None:
        return canon_val
    aliases = (
        col_lbl,
        *_localized_column_aliases(BO_PROFILE_COLUMN_LOCALE_KEYS.get(col_key)),
        *fallback_keys,
    )
    for alias in aliases:
        if alias in df_cols:
            alias_val = row.get(alias)
            if _safe_float_or_none(alias_val) is not None:
                return alias_val
    return canon_val


def _editor_dataframe_to_ledger(
    df: pd.DataFrame,
    existing_obs: Sequence[OptimizationObservation],
    profile: str,
) -> Tuple[List[OptimizationObservation], int]:
    """Convert edited Tab 3 `st.data_editor` DataFrame back into slim `OptimizationObservation`s."""
    specs = BO_PROFILE_COLUMN_SPECS.get(profile, BO_PROFILE_COLUMN_SPECS["Zn||Zn"])
    col1_key, col1_lbl, _, col1_fb = specs[0]
    col2_key, col2_lbl, _, col2_fb = specs[1]
    df_cols = {str(c) for c in df.columns}

    by_sid = {o.sample_id.strip().lower(): o for o in existing_obs if o.sample_id}
    by_vid = {o.vial_id.strip().lower(): o for o in existing_obs if o.vial_id}

    parsed: List[OptimizationObservation] = []
    masked_count = 0

    for _, row in df.iterrows():
        raw_sid = str(row.get("sample_id") or "").strip()
        raw_vid = str(row.get("vial_id") or "").strip()
        add_c = _safe_float_or_none(row.get("additive_conc_mM"))
        salt_c = _safe_float_or_none(row.get("salt_conc_M"))
        if not raw_sid and add_c is None and salt_c is None:
            continue

        sid = raw_sid or f"S{len(parsed) + 1:02d}"
        base = by_sid.get(sid.lower()) or (by_vid.get(raw_vid.lower()) if raw_vid else None)
        rnd_f = _safe_float_or_none(row.get("iteration_round"))
        rnd = int(round(rnd_f)) if rnd_f is not None else (base.iteration_round if base else 0)
        add_val = add_c if add_c is not None else (base.additive_conc_mM if base else 0.0)
        salt_val = salt_c if salt_c is not None else (base.salt_conc_M if base else 2.0)

        obs, was_masked = _build_observation_from_row_fields(
            sample_id=sid,
            vial_id=raw_vid or (base.vial_id if base else None),
            iteration_round=rnd,
            additive_conc_mM=add_val,
            salt_conc_M=salt_val,
            obj1_val=_resolve_editor_metric_value(row, df_cols, col1_key, col1_lbl, col1_fb),
            obj2_val=_resolve_editor_metric_value(row, df_cols, col2_key, col2_lbl, col2_fb),
            ui_status=str(row.get("status") or "pending_cycling").strip(),
            profile=profile,
            base_obs=base,
        )
        if was_masked:
            masked_count += 1
        parsed.append(obs)

    return parsed, masked_count


def _resolve_lab_results_columns(df_in: pd.DataFrame, profile: str) -> Dict[str, Optional[str]]:
    """Map normalized header aliases (canonical + EN/FR/ZH) from CSV/XLSX lab tables."""
    exact_cols: Dict[str, str] = {str(c).strip().lower(): str(c) for c in df_in.columns}
    norm_cols: Dict[str, str] = {
        re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_"): str(c)
        for c in df_in.columns
    }

    def _find(candidates: Sequence[str]) -> Optional[str]:
        for cand in candidates:
            low = cand.strip().lower()
            if low in exact_cols:
                return exact_cols[low]
            key = re.sub(r"[^a-z0-9]+", "_", low).strip("_")
            if key and key in norm_cols:
                return norm_cols[key]
        return None

    specs = BO_PROFILE_COLUMN_SPECS.get(profile, BO_PROFILE_COLUMN_SPECS["Zn||Zn"])
    return {
        "sid": _find(("sample_id", "sample", "id", *_localized_column_aliases("bo_col_sample_id"))),
        "vid": _find((
            "vial_id", "vial", "well", "coordinate",
            *_localized_column_aliases("bo_col_vial"),
            *_localized_column_aliases("bo_col_vial_id"),
        )),
        "rnd": _find(("iteration_round", "round", "batch", *_localized_column_aliases("bo_col_round"))),
        "add": _find((
            "additive_conc_mm", "additive_mm", "additive_conc", "conc_mm", "additive",
            *_localized_column_aliases("bo_col_additive_mm"),
        )),
        "salt": _find((
            "salt_conc_m", "salt_m", "salt_conc", "salt",
            *_localized_column_aliases("bo_col_salt_m"),
        )),
        "status": _find(("status", "outcome", "cell_status", "result", *_localized_column_aliases("bo_col_status"))),
        "obj1": _find((
            specs[0][0],
            specs[0][1],
            *_localized_column_aliases(BO_PROFILE_COLUMN_LOCALE_KEYS.get(specs[0][0])),
            *_LAB_RESULT_METRIC_ALIASES.get(specs[0][0], ()),
        )),
        "obj2": _find((
            specs[1][0],
            specs[1][1],
            *_localized_column_aliases(BO_PROFILE_COLUMN_LOCALE_KEYS.get(specs[1][0])),
            *_LAB_RESULT_METRIC_ALIASES.get(specs[1][0], ()),
        )),
    }


def _read_lab_results_dataframe(
    raw_bytes: bytes,
    filename: str,
    *,
    lang: str = "en",
) -> pd.DataFrame:
    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        df_in = pd.read_csv(io.BytesIO(raw_bytes))
    elif ext in {".xlsx", ".xls"}:
        df_in = pd.read_excel(io.BytesIO(raw_bytes))
    else:
        raise ValueError(get_text("bo_import_err_unsupported_ext", lang=lang, ext=ext))
    if df_in.empty:
        raise ValueError(get_text("bo_import_err_empty_table", lang=lang))
    return df_in


def _cell_str(row: Any, col: Optional[str]) -> str:
    if not col:
        return ""
    val = row[col]
    return str(val).strip() if pd.notna(val) else ""


def _cell_float(row: Any, col: Optional[str]) -> Optional[float]:
    return _safe_float_or_none(row[col]) if col else None


def _parse_lab_result_row(
    row: Any,
    cols: Mapping[str, Optional[str]],
    base: Optional[OptimizationObservation],
    *,
    sid_raw: str,
    vid_raw: str,
    default_sid: str,
    profile: str,
    filename: str,
    file_sha: str,
) -> Optional[Tuple[OptimizationObservation, bool]]:
    add_v = _cell_float(row, cols["add"])
    salt_v = _cell_float(row, cols["salt"])
    if base is None and (add_v is None or salt_v is None):
        return None

    obj1_v = _cell_float(row, cols["obj1"])
    obj2_v = _cell_float(row, cols["obj2"])
    raw_st = _cell_str(row, cols["status"]) or (
        "viable" if (obj1_v is not None or obj2_v is not None) else "pending_cycling"
    )
    rnd_v = _cell_float(row, cols["rnd"])
    rnd_int = int(round(rnd_v)) if rnd_v is not None else (base.iteration_round if base else 0)
    return _build_observation_from_row_fields(
        sample_id=sid_raw or (base.sample_id if base else default_sid),
        vial_id=vid_raw or (base.vial_id if base else None),
        iteration_round=rnd_int,
        additive_conc_mM=add_v if add_v is not None else (base.additive_conc_mM if base else 0.0),
        salt_conc_M=salt_v if salt_v is not None else (base.salt_conc_M if base else 2.0),
        obj1_val=obj1_v,
        obj2_val=obj2_v,
        ui_status=raw_st,
        profile=profile,
        base_obs=base,
        source_filename=filename,
        source_sha256=file_sha,
    )


def _import_lab_results_to_ledger(
    raw_bytes: bytes,
    filename: str,
    existing_obs: Sequence[OptimizationObservation],
    profile: str,
    *,
    lang: str = "en",
) -> Tuple[List[OptimizationObservation], int, int]:
    """Parse a CSV/XLSX lab-results table and merge measurements into the BO Campaign Ledger."""
    df_in = _read_lab_results_dataframe(raw_bytes, filename, lang=lang)
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    cols = _resolve_lab_results_columns(df_in, profile)

    merged = [o.model_copy(deep=True) for o in existing_obs]
    idx_by_sid = {o.sample_id.strip().lower(): i for i, o in enumerate(merged) if o.sample_id}
    idx_by_vid = {o.vial_id.strip().lower(): i for i, o in enumerate(merged) if o.vial_id}

    imported_count = 0
    masked_count = 0

    for _, row in df_in.iterrows():
        sid_raw = _cell_str(row, cols["sid"])
        vid_raw = _cell_str(row, cols["vid"])
        match_idx = idx_by_sid.get(sid_raw.lower()) if sid_raw else None
        if match_idx is None and vid_raw:
            match_idx = idx_by_vid.get(vid_raw.lower())
        base = merged[match_idx] if match_idx is not None else None

        parsed_pair = _parse_lab_result_row(
            row,
            cols,
            base,
            sid_raw=sid_raw,
            vid_raw=vid_raw,
            default_sid=f"S{len(merged) + 1:02d}",
            profile=profile,
            filename=filename,
            file_sha=file_sha,
        )
        if parsed_pair is None:
            continue
        obs, was_masked = parsed_pair
        masked_count += int(was_masked)
        if match_idx is not None:
            merged[match_idx] = obs
        else:
            idx_by_sid[obs.sample_id.lower()] = len(merged)
            if obs.vial_id:
                idx_by_vid[obs.vial_id.lower()] = len(merged)
            merged.append(obs)
        imported_count += 1

    return merged, imported_count, masked_count


# -----------------------------------------------------------------------------
# Multi-Round Plan/Schedule Merging, Constraints, Surrogate & Snapshot Restore
# -----------------------------------------------------------------------------

def _seed_pending_observations_from_schedule(
    plan: DoEPlan,
    schedule: DispensingSchedule,
) -> List[OptimizationObservation]:
    """Create 1-to-1 `pending_cycling` `OptimizationObservation`s from a plan & OT-2 schedule."""
    seeded: List[OptimizationObservation] = []
    for idx, vial in enumerate(schedule.vials):
        fp = plan.formulations[idx] if idx < len(plan.formulations) else None
        sid = (fp.sample_id if fp is not None else None) or vial.sample_id or vial.vial_id
        seeded.append(
            OptimizationObservation(
                sample_id=sid,
                vial_id=vial.vial_id,
                iteration_round=int(getattr(schedule, "iteration_round", getattr(plan, "iteration_round", 0))),
                additive_conc_mM=float(vial.additive_conc_mM),
                salt_conc_M=float(vial.salt_conc_M),
                temperature_C=vial.temperature_C,
                status="pending_cycling",
                is_viable=False,
                is_censored=False,
                data_origin="wet_lab",
            )
        )
    return seeded


def _merge_round_plans(round_plans: Sequence[DoEPlan]) -> Optional[DoEPlan]:
    """Build a cumulative `DoEPlan` spanning all formulations across Round 0..k without mutation."""
    if not round_plans:
        return None
    if len(round_plans) == 1:
        return round_plans[0].model_copy(deep=True)
    base, latest = round_plans[0], round_plans[-1]
    all_forms: List[FormulationPoint] = []
    seen_ids: set[str] = set()
    for p in round_plans:
        for f in p.formulations:
            key = f"{p.iteration_round}:{f.sample_id}"
            if key not in seen_ids:
                seen_ids.add(key)
                all_forms.append(f.model_copy(deep=True))
    merged_meta = dict(base.metadata or {})
    merged_meta.update(latest.metadata or {})
    merged_meta["cumulative_rounds"] = len(round_plans)
    return latest.model_copy(
        deep=True,
        update={
            "anchor": base.anchor.model_copy(deep=True),
            "formulations": all_forms,
            "metadata": merged_meta,
            "iteration_round": latest.iteration_round,
        },
    )


def _merge_round_schedules(
    round_schedules: Sequence[DispensingSchedule],
) -> Optional[DispensingSchedule]:
    """Build a cumulative `DispensingSchedule` spanning all vials across Round 0..k."""
    if not round_schedules:
        return None
    if len(round_schedules) == 1:
        return round_schedules[0].model_copy(deep=True)
    merged = round_schedules[0].model_copy(deep=True)
    all_vials: List[RoboticVial] = [v.model_copy(deep=True) for v in merged.vials]
    seen_vids = {v.vial_id for v in all_vials}
    all_warnings = list(merged.warnings)
    requires_cosolvent = bool(merged.requires_cosolvent_or_solid_dosing)
    max_round = int(merged.iteration_round)

    for s in round_schedules[1:]:
        max_round = max(max_round, int(s.iteration_round))
        requires_cosolvent = requires_cosolvent or bool(s.requires_cosolvent_or_solid_dosing)
        for v in s.vials:
            if v.vial_id not in seen_vids:
                seen_vids.add(v.vial_id)
                all_vials.append(v.model_copy(deep=True))
        for w in s.warnings:
            if w not in all_warnings:
                all_warnings.append(w)

    merged.vials = all_vials
    merged.total_vials = len(all_vials)
    merged.warnings = all_warnings
    merged.requires_cosolvent_or_solid_dosing = requires_cosolvent
    merged.iteration_round = max_round
    return merged


def _build_tab3_active_constraints(
    plan: DoEPlan,
    schedule: DispensingSchedule,
    enforce_stock_balance: bool,
    enforce_min_pipette: bool,
) -> FormulationConstraints:
    """Build `FormulationConstraints` aligned with Round 0 stocks and hardware toggles."""
    salt_rng = plan.target_salt_molarity_range or [1.0, 3.0]
    add_stock = (
        float(schedule.additive_stock_conc_mM)
        if schedule.additive_stock_conc_mM and float(schedule.additive_stock_conc_mM) > 0.0
        else None
    )
    salt_stock = (
        float(schedule.salt_stock_conc_M)
        if schedule.salt_stock_conc_M and float(schedule.salt_stock_conc_M) > 0.0
        else None
    )
    return _build_locked_constraints(
        anchor=plan.anchor,
        salt_range=(float(salt_rng[0]), float(salt_rng[1])),
        additive_stock_conc_mM=add_stock,
        salt_stock_conc_M=salt_stock,
        total_volume_uL=float(schedule.total_volume_per_vial_uL),
        min_pipette_uL=5.0 if enforce_min_pipette else 0.0,
        enforce_stock_balance=bool(enforce_stock_balance),
        enforce_min_pipette=bool(enforce_min_pipette),
    )


def _compute_wetlab_bo_surface(
    observations: Sequence[OptimizationObservation],
    constraints: FormulationConstraints,
    profile: str,
    strategy: str = "balanced",
    grid_size: int = 36,
) -> Dict[str, Any]:
    """Compute a 2D GP/acquisition contour surface in memory from wet-lab ledger observations."""
    objectives = get_default_objectives(profile)
    bo_eng = BayesianOptimizationEngine(
        constraints=constraints,
        objectives=objectives,
        n_restarts_optimizer=0,
    )
    bo_eng.tell(list(observations), seed=42)
    return bo_eng.predict_surface(grid_size=grid_size, strategy=strategy)


def _campaign_matches_active_plan(
    campaign_res: Optional[CampaignResult],
    anchor: ConcentrationAnchor,
    plan: DoEPlan,
    doe_method: str,
    num_doe_samples: int,
) -> bool:
    """Return True ONLY when `campaign_res` matches the active formulation plan parameters."""
    if campaign_res is None or not campaign_res.cell_results:
        return False
    base_plan = (
        campaign_res.formulation_plans[0]
        if campaign_res.formulation_plans
        else campaign_res.formulation_plan
    )
    if base_plan is None or base_plan.anchor is None:
        return False
    c_anc = base_plan.anchor
    if (c_anc.additive_name or "").strip().lower() != (anchor.additive_name or "").strip().lower():
        return False
    c_salt = (campaign_res.target_salt or c_anc.target_electrolyte_salt or "").strip()
    if c_salt != (anchor.target_electrolyte_salt or "").strip():
        return False
    if (c_anc.smiles or "").strip() != (anchor.smiles or "").strip():
        return False
    req_method = (doe_method or plan.method or "lhs").strip().lower()
    if (base_plan.method or "").strip().lower() != req_method:
        return False
    if req_method != "ccd" and len(base_plan.formulations) != int(num_doe_samples):
        return False
    return True


def _apply_snapshot_anchor_to_session(
    snap: WetLabCampaignSnapshot,
    session_state: MutableMapping[str, Any],
) -> Tuple[ConcentrationAnchor, str]:
    anc = snap.anchor
    salt = snap.target_salt or anc.target_electrolyte_salt
    meta = snap.metadata or {}

    session_state["custom_additive_name"] = anc.additive_name
    session_state["custom_smiles"] = anc.smiles or ""
    session_state["tab2_custom_additive_name_input"] = anc.additive_name
    session_state["tab2_custom_smiles_input"] = anc.smiles or ""
    session_state["selected_additive_name"] = anc.additive_name
    session_state["tab2_mol_select"] = anc.additive_name
    session_state["published_conc_input"] = float(anc.published_concentration)
    session_state["parent_electrolyte_input"] = str(anc.parent_electrolyte or "2 M ZnSO₄")
    session_state["is_active_baseline_unspecified"] = bool(anc.is_baseline_unspecified)

    session_state["selected_target_salt"] = salt
    if salt in CANONICAL_ELECTROLYTE_PROFILES:
        session_state["sidebar_target_salt_select"] = salt
        session_state["step2_target_electrolyte_select"] = salt

    if snap.al_strategy in AL_STRATEGY_OPTIONS:
        session_state["al_strategy_code"] = snap.al_strategy
    saved_prof = meta.get("bo_objective_profile")
    if saved_prof in OBJECTIVE_PROFILE_OPTIONS:
        session_state["bo_objective_profile"] = saved_prof
    if snap.constraints is not None:
        session_state["bo_enforce_stock_balance"] = bool(snap.constraints.enforce_stock_balance)
        session_state["bo_enforce_min_pipette"] = bool(snap.constraints.enforce_min_pipette)
    return anc, salt


def _restore_snapshot_diagnostics_and_surface(
    snap: WetLabCampaignSnapshot,
    round_plans: Sequence[DoEPlan],
    merged_sched: DispensingSchedule,
    restored_obs: Sequence[OptimizationObservation],
    anc: ConcentrationAnchor,
    salt: str,
    session_state: MutableMapping[str, Any],
) -> None:
    latest_diag: Optional[BODiagnostics] = None
    for p in reversed(round_plans):
        raw_d = (p.metadata or {}).get("bo_diagnostics")
        if isinstance(raw_d, dict):
            try:
                latest_diag = BODiagnostics.model_validate(raw_d)
                break
            except (ValueError, TypeError) as exc:
                logger.warning("Ignoring invalid bo_diagnostics during snapshot restore: %s", exc)
    session_state["bo_last_diagnostics"] = latest_diag

    active_cons = snap.constraints or _build_tab3_active_constraints(
        plan=round_plans[0],
        schedule=merged_sched,
        enforce_stock_balance=bool(session_state.get("bo_enforce_stock_balance", True)),
        enforce_min_pipette=bool(session_state.get("bo_enforce_min_pipette", True)),
    )
    if not restored_obs:
        session_state["bo_last_surface_data"] = None
        return

    strategy = str(session_state.get("al_strategy_code", "balanced"))
    profile = str(session_state.get("bo_objective_profile", "Zn||Zn"))
    try:
        surf = _compute_wetlab_bo_surface(
            observations=restored_obs,
            constraints=active_cons,
            profile=profile,
            strategy=strategy,
            grid_size=36,
        )
        session_state["bo_last_surface_data"] = {
            "context": (anc.additive_name.strip().lower(), salt),
            "surface_data": surf,
            "constraints": active_cons,
            "strategy": strategy,
            "profile": profile,
        }
    except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError) as exc:
        logger.warning("Failed to recompute BO surface during snapshot restore: %s", exc)
        session_state["bo_last_surface_data"] = None


def _restore_wetlab_snapshot_to_session(
    source: Any,
    session_state: MutableMapping[str, Any],
) -> WetLabCampaignSnapshot:
    """Restore a `WetLabCampaignSnapshot` into session state without touching workspace disk."""
    snap = MAPOrchestrator().import_campaign_snapshot(source)
    anc, salt = _apply_snapshot_anchor_to_session(snap, session_state)

    round_plans = list(snap.round_plans or [])
    round_schedules = list(snap.round_schedules or [])
    if round_plans:
        base_method = str(round_plans[0].method or "lhs").strip().lower()
        if base_method in DOE_METHOD_OPTIONS:
            session_state["doe_method"] = base_method
        r0_n = len(round_plans[0].formulations)
        if 3 <= r0_n <= 12:
            session_state["num_doe_samples"] = int(r0_n)
    if round_schedules:
        rf = round_schedules[-1].rack_format
        if rf in RACK_FORMAT_OPTIONS:
            session_state["rack_format"] = rf
        session_state["total_vol_ul"] = float(round_schedules[-1].total_volume_per_vial_uL)

    merged_plan = _merge_round_plans(round_plans)
    merged_sched = _merge_round_schedules(round_schedules)
    if merged_plan is None or merged_sched is None:
        _, merged_plan, merged_sched = sync_custom_formulation_pipeline(
            additive_name=anc.additive_name,
            published_conc_mM=float(anc.published_concentration),
            parent_electrolyte=anc.parent_electrolyte,
            target_electrolyte=salt,
            smiles=anc.smiles,
            doe_method=str(session_state.get("doe_method", "lhs")),
            num_samples=int(session_state.get("num_doe_samples", DEFAULT_DOE_SAMPLES)),
            rack_format=str(session_state.get("rack_format", "24-vial rack")),
            total_volume_uL=float(session_state.get("total_vol_ul", 2000.0)),
            session_state=session_state,
            update_custom=True,
            lang=str(session_state.get("app_language", "en") or "en"),
        )
        round_plans, round_schedules = [merged_plan], [merged_sched]

    session_state["bo_round_plans"] = round_plans
    session_state["bo_round_schedules"] = round_schedules
    session_state["custom_formulation_plan"] = merged_plan
    session_state["custom_dispensing_schedule"] = merged_sched
    session_state["extracted_formulation_plan"] = merged_plan
    session_state["extracted_dispensing_schedule"] = merged_sched

    restored_obs = list(snap.observations or [])
    session_state["bo_campaign_ledger"] = restored_obs
    session_state["_bo_ledger_context"] = (anc.additive_name.strip().lower(), salt)
    session_state["_bo_ledger_last_synced_digest"] = None
    session_state["_bo_ledger_base_df"] = None

    _restore_snapshot_diagnostics_and_surface(
        snap, round_plans, merged_sched, restored_obs, anc, salt, session_state
    )

    session_state["_custom_tab3_plan_sig"] = build_tab3_plan_signature(
        additive_name=anc.additive_name,
        smiles=anc.smiles or "",
        published_conc_mM=float(session_state["published_conc_input"]),
        parent_electrolyte=str(session_state["parent_electrolyte_input"]),
        target_salt=str(session_state["selected_target_salt"]),
        doe_method=str(session_state.get("doe_method", "lhs")),
        num_doe_samples=int(session_state.get("num_doe_samples", DEFAULT_DOE_SAMPLES)),
        rack_format=str(session_state.get("rack_format", "24-vial rack")),
        total_vol_ul=float(session_state.get("total_vol_ul", 2000.0)),
        enforce_stock_balance=bool(session_state.get("bo_enforce_stock_balance", True)),
        enforce_min_pipette=bool(session_state.get("bo_enforce_min_pipette", True)),
    )
    return snap


# -----------------------------------------------------------------------------
# Tab 4/5 Cycler Parsing, Filename-to-Vial Matching & BO Tell Preview/Observation
# -----------------------------------------------------------------------------

def _parse_cycler_bytes_in_temp(
    file_bytes: bytes,
    filename: str,
    technique_str: str = "auto",
) -> Tuple[Optional[ElectrochemicalAnalysisReport], Optional[str], str]:
    """Parse uploaded cycler bytes in an isolated temp file with `no_html=True`."""
    file_sha = hashlib.sha256(file_bytes).hexdigest()
    file_suffix = Path(filename).suffix or ".csv"
    clean_stem = Path(filename).stem or "sample"
    with tempfile.NamedTemporaryFile(suffix=file_suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        report = run_analysis(
            tmp_path,
            technique_str=technique_str,
            no_html=True,
            sample_id=clean_stem,
            file_source=filename,
        )
        return report, None, file_sha
    except Exception as exc:  # noqa: BLE001 — user-uploaded cycler parse boundary
        return None, str(exc), file_sha
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _count_report_data_points(
    report: ElectrochemicalAnalysisReport,
    *,
    lang: str = "en",
) -> Tuple[int, str, str]:
    """Compute `(pts_count, duration_label, duration_value_str)` safely across supported techniques."""
    dur_lbl = get_text("bo_duration_label", lang=lang)
    d = report.processed_data
    if d is None:
        return 0, dur_lbl, "N/A"
    pts_count = len(d.voltage_v or [])
    fin_t = [float(t) for t in (d.display_time or []) if _safe_float_or_none(t) is not None]
    max_dur = max(fin_t) if fin_t else 0.0
    return pts_count, dur_lbl, f"{max_dur:.1f} {d.time_unit or 'h'}"


def _normalize_sample_token(tok: str) -> str:
    """Normalize sample tokens like `'S1'` -> `'s01'` while preserving `'r1_s01'`."""
    t = tok.strip().lower().replace("-", "_")
    m_simple = re.fullmatch(r"s(\d+)", t)
    if m_simple:
        return f"s{int(m_simple.group(1)):02d}"
    m_round = re.fullmatch(r"r(\d+)_?s(\d+)", t)
    if m_round:
        return f"r{int(m_round.group(1))}_s{int(m_round.group(2)):02d}"
    return t


def _extract_filename_tokens(filename: str) -> Tuple[set[str], set[str]]:
    stem = Path(filename).stem
    raw_parts = [p for p in re.split(r"[^A-Za-z0-9]+", stem) if p]
    regex_tokens = [m.group(1) for m in _FILENAME_VIAL_TOKEN_RE.finditer(stem)]
    exact = {p.lower() for p in raw_parts} | {t.lower() for t in regex_tokens}
    norm = {_normalize_sample_token(p) for p in raw_parts} | {_normalize_sample_token(t) for t in regex_tokens}
    for i in range(len(raw_parts) - 1):
        combo = f"{raw_parts[i]}_{raw_parts[i + 1]}"
        exact.add(combo.lower())
        norm.add(_normalize_sample_token(combo))
    return exact, norm


def _collect_vial_match_candidates(
    ledger: Sequence[OptimizationObservation],
    plan: Optional[DoEPlan],
    schedule: Optional[DispensingSchedule],
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[str, str]] = set()

    def _add(sid: str, vid: str, rnd: int, add_c: float, salt_c: float, pending: bool) -> None:
        key = (sid.lower(), vid.lower())
        if key in seen_keys:
            return
        seen_keys.add(key)
        candidates.append({
            "sample_id": sid,
            "vial_id": vid,
            "iteration_round": rnd,
            "additive_conc_mM": add_c,
            "salt_conc_M": salt_c,
            "is_pending": pending,
        })

    for obs in ledger or []:
        _add(
            str(obs.sample_id or "").strip(),
            str(obs.vial_id or "").strip(),
            int(obs.iteration_round),
            float(obs.additive_conc_mM),
            float(obs.salt_conc_M),
            str(obs.status or "").lower() == "pending_cycling",
        )

    if schedule is not None and schedule.vials:
        plan_forms = list(plan.formulations) if plan is not None else []
        s_rnd = int(getattr(schedule, "iteration_round", 0))
        for idx, v in enumerate(schedule.vials):
            fp = plan_forms[idx] if idx < len(plan_forms) else None
            sid = str(v.sample_id or (fp.sample_id if fp is not None else "") or v.vial_id).strip()
            _add(sid, str(v.vial_id or "").strip(), s_rnd, float(v.additive_conc_mM), float(v.salt_conc_M), True)
    elif plan is not None and plan.formulations:
        p_rnd = int(getattr(plan, "iteration_round", 0))
        for f in plan.formulations:
            _add(str(f.sample_id or "").strip(), "", p_rnd, float(f.additive_conc_mM), float(f.salt_conc_M), True)

    return candidates


def _match_filename_to_vial(
    filename: str,
    ledger: Sequence[OptimizationObservation],
    plan: Optional[DoEPlan],
    schedule: Optional[DispensingSchedule],
) -> Optional[Dict[str, Any]]:
    """Auto-match filename tokens (`S01`, `R1_S01`, `A1`) against pending vials first."""
    exact_tokens_lower, norm_tokens = _extract_filename_tokens(filename)
    candidates = _collect_vial_match_candidates(ledger, plan, schedule)

    ordered_pools = (
        [c for c in candidates if c["is_pending"]],
        [c for c in candidates if not c["is_pending"]],
    )
    for pool in ordered_pools:
        for c in pool:
            sid = str(c["sample_id"])
            if sid and (sid.lower() in exact_tokens_lower or _normalize_sample_token(sid) in norm_tokens):
                return {**c, "matched_by": "sample_id"}
        for c in pool:
            vid = str(c["vial_id"])
            if vid and vid.lower() in exact_tokens_lower:
                return {**c, "matched_by": "vial_id"}
    return None


def _format_tell_preview_summary(
    report: ElectrochemicalAnalysisReport,
    fields: ReportObservationFields,
    pts_count: int,
    *,
    lang: str = "en",
) -> Tuple[str, str, List[Tuple[str, str]]]:
    objs, extra = fields.objectives, fields.extra_metrics

    if report.symmetric_cell is not None:
        p = _fmt_metric(objs.get("active_lifespan_hours"), ".1f", " h")
        s = (
            get_text("fig_bo_na_masked", lang=lang)
            if fields.overpotential_masked
            else _fmt_metric(objs.get("mean_overpotential_mv"), ".1f", " mV")
        )
        return p, s, [
            (get_text("bo_tell_lbl_active_lifespan", lang=lang), p),
            (get_text("bo_tell_lbl_mean_overpot", lang=lang), s),
            (
                get_text("bo_tell_lbl_failure_mode", lang=lang),
                _format_failure_mode_localized(fields.failure_mode, lang=lang),
            ),
            (
                get_text("bo_tell_lbl_viability", lang=lang),
                get_text("bo_tell_viable" if fields.is_viable else "bo_tell_non_viable", lang=lang),
            ),
        ]
    if report.asymmetric_cell is not None:
        p = _fmt_metric(objs.get("average_ce_percent"), ".2f", " %")
        s = _fmt_metric(objs.get("mean_nucleation_overpotential_mv"), ".1f", " mV")
        return p, s, [
            (get_text("bo_tell_lbl_avg_ce", lang=lang), p),
            ("−log₁₀(1 − CE/100)", _fmt_metric(extra.get("neg_log10_ce_loss"), ".3f")),
            (get_text("bo_tell_lbl_nuc_eta", lang=lang), s),
            (get_text("bo_tell_lbl_cycles", lang=lang), str(report.asymmetric_cell.total_cycles)),
        ]
    if report.full_cell is not None:
        p = _fmt_metric(objs.get("capacity_retention_percent"), ".1f", " %")
        ee = objs.get("average_energy_efficiency_percent")
        ee_suffix = get_text("bo_tell_ee_suffix", lang=lang)
        return p, _fmt_metric(ee, ".1f", ee_suffix), [
            (get_text("bo_tell_lbl_cap_retention", lang=lang), p),
            (get_text("bo_tell_lbl_energy_eff", lang=lang), _fmt_metric(ee, ".1f", " %")),
            (get_text("bo_tell_lbl_avg_ce", lang=lang), _fmt_metric(extra.get("average_coulombic_efficiency_percent"), ".2f", " %")),
            (get_text("bo_tell_lbl_cycles", lang=lang), str(report.full_cell.total_cycles)),
        ]
    if report.lsv is not None:
        p = _fmt_metric(objs.get("electrochemical_stability_window_v"), ".3f", " V")
        s = _fmt_metric(objs.get("corrosion_current_jcorr_ma_cm2"), ".4f", " mA/cm²")
        return p, s, [
            (get_text("bo_tell_lbl_esw", lang=lang), p),
            (get_text("bo_tell_lbl_jcorr", lang=lang), s),
            (get_text("bo_tell_lbl_her_onset", lang=lang), _fmt_metric(extra.get("her_onset_potential_v"), ".3f", " V")),
            (get_text("bo_tell_lbl_ecorr", lang=lang), _fmt_metric(extra.get("corrosion_potential_ecorr_v"), ".3f", " V")),
        ]
    if report.cv is not None:
        p = _fmt_metric(objs.get("peak_separation_delta_ep_mv"), ".1f", " mV")
        s = _fmt_metric(extra.get("current_ratio_ipa_ipc"), ".2f")
        return p, s, [
            (get_text("bo_tell_lbl_peak_sep", lang=lang), p),
            ("I_pa / |I_pc|", s),
            (get_text("bo_tell_lbl_nuc_eta", lang=lang), _fmt_metric(objs.get("nucleation_overpotential_mv"), ".1f", " mV")),
            (get_text("bo_tell_lbl_plating_onset", lang=lang), _fmt_metric(extra.get("plating_onset_potential_v"), ".3f", " V")),
        ]
    return "N/A", "N/A", [
        (get_text("bo_tell_lbl_technique", lang=lang), fields.technique),
        (get_text("bo_tell_lbl_data_points", lang=lang), f"{pts_count:,}"),
    ]


def _extract_tell_preview_from_report(
    report: ElectrochemicalAnalysisReport,
    *,
    lang: str = "en",
    censor_threshold_hours: Optional[float] = None,
) -> Dict[str, Any]:
    """Extract technique-aware BO objectives, censoring defaults, and QA warnings."""
    fields = extract_report_observation_fields(
        report,
        min_viable_cycles=1,
        censor_threshold_hours=censor_threshold_hours,
        lang=lang,
    )
    qa_warnings: List[str] = []
    pts_count, _, _ = _count_report_data_points(report, lang=lang)
    if pts_count == 0:
        qa_warnings.append(get_text("qa_warn_empty_trace", lang=lang))
    qa_warnings.extend(fields.qa_warnings)

    primary_summary, secondary_summary, preview_items = _format_tell_preview_summary(
        report, fields, pts_count, lang=lang
    )
    return {
        "lang": lang,
        "technique": fields.technique,
        "suggested_profile": fields.suggested_profile,
        "objectives": dict(fields.objectives),
        "extra_metrics": dict(fields.extra_metrics),
        "status": fields.status,
        "failure_mode": fields.failure_mode,
        "is_viable": fields.is_viable,
        "default_right_censored": fields.is_censored,
        "censor_bound_hours": fields.censor_bound_hours,
        "overpotential_masked": fields.overpotential_masked,
        "qa_warnings": qa_warnings,
        "preview_items": preview_items,
        "primary_summary": primary_summary,
        "secondary_summary": secondary_summary,
    }


def _build_slim_observation_from_report(
    *,
    report: ElectrochemicalAnalysisReport,
    sample_id: str,
    vial_id: Optional[str],
    iteration_round: int,
    additive_conc_mM: float,
    salt_conc_M: float,
    right_censored: bool,
    source_filename: str,
    source_sha256: str,
    active_bo_profile: str = "Zn||Zn",
    existing_obs: Optional[OptimizationObservation] = None,
) -> OptimizationObservation:
    """Build a strictly slim `OptimizationObservation` (zero raw time-series arrays)."""
    prev = _extract_tell_preview_from_report(report)
    merged_objs: Dict[str, Optional[float]] = dict(existing_obs.objectives) if existing_obs is not None else {}
    merged_extra: Dict[str, Optional[float]] = dict(existing_obs.extra_metrics) if existing_obs is not None else {}

    sugg_prof = str(prev["suggested_profile"])
    if sugg_prof in ("LSV", "CV") and sugg_prof != active_bo_profile:
        for k, v in prev["objectives"].items():
            if v is not None:
                merged_extra[k] = v
        for k, v in prev["extra_metrics"].items():
            if v is not None:
                merged_extra[k] = v
        if not merged_objs:
            merged_objs.update(prev["objectives"])
    else:
        merged_objs.update(prev["objectives"])
        merged_extra.update(prev["extra_metrics"])

    is_viable = bool(prev["is_viable"])
    obs_status: ObservationStatus = prev["status"]
    failure_mode = str(prev["failure_mode"])
    is_censored = False
    censor_bound: Optional[float] = None

    if sugg_prof == "Zn||Zn":
        if right_censored and is_viable and failure_mode == "none":
            obs_status = "censored"
            is_censored = True
            censor_bound = merged_objs.get("active_lifespan_hours")
        elif obs_status == "censored" and not right_censored:
            obs_status = "viable"
    elif right_censored and is_viable:
        is_censored = True
        obs_status = "censored"

    score_profile = sugg_prof if sugg_prof in BO_PROFILE_COLUMN_SPECS else active_bo_profile
    perf_score = _compute_observation_score(
        score_profile, merged_objs, is_viable, obs_status, extra_metrics=merged_extra
    )

    return OptimizationObservation(
        sample_id=str(sample_id).strip() or report.sample_id,
        vial_id=str(vial_id).strip() if vial_id and str(vial_id).strip() else None,
        iteration_round=max(0, int(iteration_round)),
        additive_conc_mM=max(0.0, float(additive_conc_mM)),
        salt_conc_M=max(0.0, float(salt_conc_M)),
        temperature_C=existing_obs.temperature_C if existing_obs is not None else None,
        objectives=merged_objs,
        extra_metrics=merged_extra,
        performance_score=perf_score,
        status=obs_status,
        failure_mode=failure_mode,
        is_viable=is_viable,
        is_censored=is_censored,
        censor_bound_hours=censor_bound,
        data_origin="wet_lab",
        source_filename=source_filename or report.file_source,
        source_sha256=source_sha256,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def _upsert_observations_into_ledger(
    existing_ledger: Sequence[OptimizationObservation],
    new_observations: Sequence[OptimizationObservation],
) -> List[OptimizationObservation]:
    """Upsert slim `OptimizationObservation`s into ledger matching by `sample_id` or `vial_id`."""
    merged = [o.model_copy(deep=True) for o in existing_ledger]
    idx_by_sid = {o.sample_id.strip().lower(): i for i, o in enumerate(merged) if o.sample_id}
    idx_by_vid = {o.vial_id.strip().lower(): i for i, o in enumerate(merged) if o.vial_id}

    for obs in new_observations:
        sid_k = obs.sample_id.strip().lower()
        vid_k = obs.vial_id.strip().lower() if obs.vial_id else ""
        match_i = idx_by_sid.get(sid_k)
        if match_i is None and vid_k:
            match_i = idx_by_vid.get(vid_k)
        if match_i is not None:
            merged[match_i] = obs
        else:
            match_i = len(merged)
            merged.append(obs)
        idx_by_sid[sid_k] = match_i
        if vid_k:
            idx_by_vid[vid_k] = match_i
    return merged


# -----------------------------------------------------------------------------
# Pure UI Table/Choice Builders (Supporting Tab 3 BO Studio & Tab 4 Tell Panel)
# -----------------------------------------------------------------------------

def build_ot2_vial_meta(
    bo_round_schedules: Sequence[DispensingSchedule],
    bo_ledger: Sequence[OptimizationObservation],
    campaign_res: Optional[CampaignResult],
    campaign_matches_plan: bool,
) -> Dict[str, Tuple[str, int]]:
    """Build `{vial_id: (sample_id, iteration_round)}` lookup for OT-2 tables & heatmaps."""
    vial_meta: Dict[str, Tuple[str, int]] = {}
    for s_hist in bo_round_schedules or ():
        r_idx = int(getattr(s_hist, "iteration_round", 0))
        for v_h in s_hist.vials:
            vial_meta[v_h.vial_id] = (v_h.sample_id or v_h.vial_id, r_idx)
    for obs in bo_ledger or ():
        if obs.vial_id:
            vial_meta[obs.vial_id] = (obs.sample_id, int(obs.iteration_round))
    if campaign_matches_plan and campaign_res and campaign_res.cell_results:
        for cell in campaign_res.cell_results:
            vial_meta[cell.vial_id] = (cell.sample_id, int(getattr(cell, "iteration_round", 0)))
    return vial_meta


def build_ot2_dispensing_rows(
    plan: DoEPlan,
    schedule: DispensingSchedule,
    vial_meta: Mapping[str, Tuple[str, int]],
    *,
    lang: str = "en",
) -> List[Dict[str, Any]]:
    """Format OT-2 robotic dispensing vial records for Tab 3's protocol dataframe."""
    vial_records: List[Dict[str, Any]] = []
    sched_round = int(getattr(schedule, "iteration_round", 0))
    c_sid = get_text("bo_col_sample_id", lang=lang)
    c_vial = get_text("bo_col_vial", lang=lang)
    c_round = get_text("bo_col_round", lang=lang)
    c_rc = get_text("bo_col_row_col", lang=lang)
    c_add = get_text("bo_col_additive_mm", lang=lang)
    c_salt = get_text("bo_col_salt_m", lang=lang)
    c_add_st = get_text("bo_col_add_stock_ul", lang=lang)
    c_salt_st = get_text("bo_col_salt_stock_ul", lang=lang)
    c_water = get_text("bo_col_water_diluent_ul", lang=lang)
    c_rates = get_text("bo_col_asp_disp_rate", lang=lang)
    c_feas = get_text("bo_col_feasible", lang=lang)
    c_warns = get_text("bo_col_warnings", lang=lang)
    feas_yes = get_text("bo_feasible_yes", lang=lang)
    feas_no = get_text("bo_feasible_no", lang=lang)

    for idx, v in enumerate(schedule.vials):
        fp = plan.formulations[idx] if idx < len(plan.formulations) else None
        default_sid = v.sample_id or (fp.sample_id if fp is not None else v.vial_id)
        s_id, r_num = vial_meta.get(v.vial_id, (default_sid, sched_round))
        vial_records.append({
            c_sid: s_id,
            c_vial: v.vial_id,
            c_round: f"R{r_num}",
            c_rc: f"{v.row}{v.col}",
            c_add: round(float(v.additive_conc_mM), 3),
            c_salt: round(float(v.salt_conc_M), 3),
            c_add_st: round(float(v.additive_stock_uL), 2),
            c_salt_st: round(float(v.salt_stock_uL), 2),
            c_water: round(float(v.water_uL), 2),
            c_rates: f"{v.aspiration_rate_ul_s:.0f} / {v.dispense_rate_ul_s:.0f}",
            c_feas: feas_yes if getattr(v, "is_feasible", True) else feas_no,
            c_warns: len(v.warnings),
        })
    return vial_records


def build_bo_candidates_table_rows(
    diag: BODiagnostics,
    schedule: DispensingSchedule,
    col_specs: Sequence[Tuple[str, str, str, Tuple[str, ...]]],
    *,
    lang: str = "en",
) -> List[Dict[str, Any]]:
    """Format proposed BO round candidates with predicted `μ ± σ` & `P(viable)` for Tab 3."""
    vial_by_sid = {v.sample_id: v.vial_id for v in schedule.vials if v.sample_id}
    c_sid = get_text("bo_col_sample_id", lang=lang)
    c_vial = get_text("bo_col_vial", lang=lang)
    c_add = get_text("bo_col_additive_mm", lang=lang)
    c_salt = get_text("bo_col_salt_m", lang=lang)
    c_pviab = get_text("bo_col_p_viable", lang=lang)
    c_acq = get_text("bo_col_acquisition", lang=lang)
    c_rat = get_text("bo_col_rationale", lang=lang)
    cold_lbl = get_text("bo_cold_start_sobol_short", lang=lang)

    rows: List[Dict[str, Any]] = []
    for cand in diag.candidates:
        row_d: Dict[str, Any] = {
            c_sid: cand.sample_id,
            c_vial: vial_by_sid.get(cand.sample_id, "—"),
            c_add: round(float(cand.additive_conc_mM), 3),
            c_salt: round(float(cand.salt_conc_M), 3),
        }
        for ok_key, ok_lbl, _, _ in col_specs:
            disp_lbl = get_bo_profile_column_label(ok_key, lang=lang, default_label=ok_lbl)
            pred_col = get_text("bo_col_pred_metric", lang=lang, label=disp_lbl)
            pm = cand.predicted_means.get(ok_key)
            ps = cand.predicted_stds.get(ok_key)
            if pm is not None and ps is not None:
                row_d[pred_col] = f"{float(pm):.2f} ± {float(ps):.2f}"
            elif pm is not None:
                row_d[pred_col] = f"{float(pm):.2f}"
            else:
                row_d[pred_col] = cold_lbl
        row_d[c_pviab] = f"{float(cand.viability_probability):.1%}"
        row_d[c_acq] = round(float(cand.acquisition_value), 4)
        row_d[c_rat] = cand.rationale or cand.acquisition_name
        rows.append(row_d)
    return rows


def build_tell_vial_choices(
    ledger: Sequence[OptimizationObservation],
    active_plan: Optional[DoEPlan],
    active_sched: Optional[DispensingSchedule],
    matched: Optional[Mapping[str, Any]],
    *,
    lang: str = "en",
) -> Tuple[List[Tuple[str, Optional[Dict[str, Any]]]], str]:
    """Build ordered dropdown choices and default selection for Tab 4's Tell vial matcher."""
    vial_choices: List[Tuple[str, Optional[Dict[str, Any]]]] = []
    seen_keys: set[str] = set()
    pending_lbl = get_text("bo_tell_status_pending", lang=lang)
    no_vial_lbl = get_text("bo_tell_no_vial", lang=lang)
    planned_lbl = get_text("bo_tell_status_planned", lang=lang)

    for obs in ledger:
        ck = f"{obs.sample_id}|{obs.vial_id or ''}"
        if ck in seen_keys:
            continue
        seen_keys.add(ck)
        if obs.status == "pending_cycling":
            st_tag = pending_lbl
        elif lang == "en":
            st_tag = obs.status
        else:
            st_tag = format_bo_status_label(obs.status, lang=lang)
        lbl = (
            f"{obs.sample_id} ({obs.vial_id or no_vial_lbl} • R{obs.iteration_round} • "
            f"{obs.additive_conc_mM:.2f} mM / {obs.salt_conc_M:.2f} M • {st_tag})"
        )
        vial_choices.append((
            lbl,
            {
                "sample_id": obs.sample_id,
                "vial_id": obs.vial_id or "",
                "iteration_round": int(obs.iteration_round),
                "additive_conc_mM": float(obs.additive_conc_mM),
                "salt_conc_M": float(obs.salt_conc_M),
            },
        ))

    if active_sched is not None and active_sched.vials:
        p_forms = list(active_plan.formulations) if active_plan is not None else []
        r_num = int(getattr(active_sched, "iteration_round", 0))
        for idx, v in enumerate(active_sched.vials):
            fp = p_forms[idx] if idx < len(p_forms) else None
            sid = str(v.sample_id or (fp.sample_id if fp is not None else "") or v.vial_id)
            ck = f"{sid}|{v.vial_id}"
            if ck in seen_keys:
                continue
            seen_keys.add(ck)
            lbl = f"{sid} ({v.vial_id} • R{r_num} • {v.additive_conc_mM:.2f} mM / {v.salt_conc_M:.2f} M • {planned_lbl})"
            vial_choices.append((
                lbl,
                {
                    "sample_id": sid,
                    "vial_id": v.vial_id,
                    "iteration_round": r_num,
                    "additive_conc_mM": float(v.additive_conc_mM),
                    "salt_conc_M": float(v.salt_conc_M),
                },
            ))

    adhoc_label = get_text("bo_tell_adhoc_manual", lang=lang)
    vial_choices.append((adhoc_label, None))

    default_choice_label = adhoc_label
    if matched is not None:
        m_sid = str(matched["sample_id"]).lower()
        m_vid = str(matched.get("vial_id") or "").lower()
        for lbl, meta_d in vial_choices:
            if meta_d and meta_d["sample_id"].lower() == m_sid and (not m_vid or meta_d["vial_id"].lower() == m_vid):
                default_choice_label = lbl
                break
    return vial_choices, default_choice_label


def build_batch_tell_rows(
    valid_batch: Sequence[Mapping[str, Any]],
    ledger: Sequence[OptimizationObservation],
    active_plan: Optional[DoEPlan],
    active_sched: Optional[DispensingSchedule],
    *,
    lang: str = "en",
) -> List[Dict[str, Any]]:
    """Build multi-file batch QA review rows (canonical column keys, localized values) for Tab 4."""
    def_add_b = float(active_plan.anchor.shifted_anchor_conc) if (active_plan and active_plan.anchor) else 10.0
    def_salt_b = float(active_plan.target_salt_default_molarity) if active_plan else 2.0
    ok_lbl = get_text("bo_qa_ok", lang=lang)

    rows: List[Dict[str, Any]] = []
    for item in valid_batch:
        b_fname = str(item["filename"])
        b_rep: ElectrochemicalAnalysisReport = item["report"]
        cached_prev = item.get("preview")
        if isinstance(cached_prev, Mapping) and cached_prev.get("lang") == lang:
            b_prev = cached_prev
        else:
            b_prev = _extract_tell_preview_from_report(b_rep, lang=lang)
        b_match = _match_filename_to_vial(b_fname, ledger, active_plan, active_sched)
        rows.append({
            "Commit": True,
            "Filename": b_fname,
            "Sample ID": b_match["sample_id"] if b_match else b_rep.sample_id,
            "Vial ID": b_match["vial_id"] if b_match else "",
            "Round": int(b_match["iteration_round"]) if b_match else 0,
            "Additive (mM)": round(float(b_match["additive_conc_mM"]) if b_match else def_add_b, 3),
            "Salt (M)": round(float(b_match["salt_conc_M"]) if b_match else def_salt_b, 3),
            "Technique": b_prev["suggested_profile"],
            "Primary": b_prev["primary_summary"],
            "Secondary": b_prev["secondary_summary"],
            "Right-Censored": bool(b_prev["default_right_censored"]),
            "QA Flags": "; ".join(b_prev["qa_warnings"]) if b_prev["qa_warnings"] else ok_lbl,
        })
    return rows


# -----------------------------------------------------------------------------
# Tab 5 Custom BO Campaign Dossier Builder (Decomposed from CC=101, CQ1a-03)
# -----------------------------------------------------------------------------

def _build_adhoc_wetlab_plan(
    ledger: Sequence[OptimizationObservation],
    target_salt: str,
    session_state: Mapping[str, Any],
    *,
    lang: str = "en",
) -> DoEPlan:
    fallback_add = get_text("bo_adhoc_custom_additive", lang=lang)
    add_name = str(session_state.get("custom_additive_name") or fallback_add).strip() or fallback_add
    add_smiles = str(session_state.get("custom_smiles") or "").strip() or None
    add_concs = [float(o.additive_conc_mM) for o in ledger] or [10.0]
    salt_concs = [float(o.salt_conc_M) for o in ledger] or [2.0]
    min_add, max_add = min(add_concs), max(max(add_concs), min(add_concs) + 1.0)
    min_salt, max_salt = min(salt_concs), max(max(salt_concs), min(salt_concs) + 0.5)
    salt_prof = CANONICAL_ELECTROLYTE_PROFILES.get(target_salt, CANONICAL_ELECTROLYTE_PROFILES["ZnSO4"])
    def_mol = float(salt_prof.get("default_molarity", 2.0))
    med_add = float(np.median(add_concs))

    anchor_fb = ConcentrationAnchor(
        additive_name=add_name,
        smiles=add_smiles,
        published_concentration=med_add,
        published_unit="mM",
        parent_electrolyte=f"{def_mol:.1f} M {target_salt}",
        parent_salt=target_salt,
        parent_molarity=def_mol,
        target_electrolyte=f"{def_mol:.1f} M {target_salt}",
        target_electrolyte_salt=target_salt,
        target_salt_molarity=def_mol,
        scaling_factor=1.0,
        shifted_anchor_conc=med_add,
        anchor_unit="mM",
        min_conc=min_add,
        max_conc=max_add,
        solubility_limit_mM=None,
        solubility_ceiling_mM=None,
        is_capped_by_solubility=False,
        electrolyte_adjustment_rationale=get_text("bo_adhoc_rationale", lang=lang),
    )
    fb_forms = [
        FormulationPoint(
            sample_id=o.sample_id,
            additive_conc_mM=o.additive_conc_mM,
            salt_conc_M=o.salt_conc_M,
            temperature_C=o.temperature_C,
            point_type="wet_lab",
            coordinate=o.vial_id,
        )
        for o in ledger
    ]
    return DoEPlan(
        plan_id="wetlab_bo_plan_r0",
        additive_name=add_name,
        target_electrolyte_salt=target_salt,
        target_salt_default_molarity=def_mol,
        target_salt_molarity_range=[min_salt, max_salt],
        method=str(session_state.get("doe_method", "bayesian")),
        anchor=anchor_fb,
        parameters=[
            DoEParameter(
                name="additive_conc_mM",
                display_name=f"{add_name} (mM)",
                unit="mM",
                min_val=min_add,
                max_val=max_add,
                baseline_val=med_add,
            ),
            DoEParameter(
                name="salt_conc_M",
                display_name=f"{target_salt} (M)",
                unit="M",
                min_val=min_salt,
                max_val=max_salt,
                baseline_val=def_mol,
            ),
        ],
        formulations=fb_forms,
        electrolyte_adjustment_rationale=anchor_fb.electrolyte_adjustment_rationale,
        iteration_round=0,
    )


def _build_adhoc_wetlab_schedule(
    merged_plan: DoEPlan,
    ledger: Sequence[OptimizationObservation],
    target_salt: str,
    rack_fmt: str,
    total_vol_ul: float,
    *,
    lang: str = "en",
) -> DispensingSchedule:
    try:
        return RoboticDispenserEngine().generate_schedule(
            plan=merged_plan,
            rack_format=rack_fmt,
            total_volume_uL=total_vol_ul,
            lang=lang,
        )
    except ValueError as exc:
        logger.warning(
            "Failed to generate ad-hoc dispensing schedule for '%s' (%s, %d vials): %s",
            merged_plan.additive_name,
            rack_fmt,
            len(merged_plan.formulations),
            exc,
        )
        vial_warn = get_text("bo_adhoc_vial_warn", lang=lang, error=str(exc))
        fb_vials = [
            RoboticVial(
                vial_id=o.vial_id or f"A{idx + 1}",
                sample_id=o.sample_id,
                rack_format=rack_fmt,
                row="A",
                col=idx + 1,
                additive_conc_mM=o.additive_conc_mM,
                salt_conc_M=o.salt_conc_M,
                target_volume_uL=total_vol_ul,
                additive_stock_uL=0.0,
                salt_stock_uL=0.0,
                water_uL=total_vol_ul,
                is_feasible=False,
                warnings=[vial_warn],
            )
            for idx, o in enumerate(ledger)
        ]
        max_salt_rng = merged_plan.target_salt_molarity_range[-1] if merged_plan.target_salt_molarity_range else 3.0
        return DispensingSchedule(
            schedule_id="wetlab_bo_sched_r0",
            target_electrolyte_salt=target_salt,
            electrolyte_adjustment_rationale=merged_plan.electrolyte_adjustment_rationale,
            rack_format=rack_fmt,
            total_vials=len(fb_vials),
            total_volume_per_vial_uL=total_vol_ul,
            additive_stock_conc_mM=max(100.0, merged_plan.anchor.max_conc * 5.0),
            salt_stock_conc_M=max(4.0, max_salt_rng * 1.5),
            salt_stock_name=get_text("bo_adhoc_salt_stock_name", lang=lang, salt=target_salt),
            vials=fb_vials,
            warnings=[get_text("bo_adhoc_sched_warn", lang=lang, error=str(exc))],
        )


def _build_custom_cell_results(
    recorded: Sequence[OptimizationObservation],
    merged_sched: DispensingSchedule,
    committed_reports: Mapping[str, Any],
    profile: str,
    pareto_sids: set[str],
) -> List[FormulatedCellResult]:
    vial_lookup = {v.sample_id: v for v in merged_sched.vials if v.sample_id}
    vial_by_vid = {v.vial_id: v for v in merged_sched.vials}

    cell_results: List[FormulatedCellResult] = []
    for idx, obs in enumerate(recorded):
        v_obj = vial_lookup.get(obs.sample_id) or (vial_by_vid.get(obs.vial_id) if obs.vial_id else None)
        rep_opt = committed_reports.get(obs.sample_id)
        report_clean = rep_opt if isinstance(rep_opt, ElectrochemicalAnalysisReport) else None
        score_val = (
            obs.performance_score
            if obs.performance_score is not None
            else _compute_observation_score(
                profile, obs.objectives, obs.is_viable, obs.status, extra_metrics=obs.extra_metrics
            )
        )
        cell_results.append(
            FormulatedCellResult(
                sample_id=obs.sample_id,
                vial_id=obs.vial_id or (v_obj.vial_id if v_obj is not None else f"A{idx + 1}"),
                point_type="bo_candidate" if obs.iteration_round > 0 else "doe_initial",
                rack_format=merged_sched.rack_format,
                row=v_obj.row if v_obj is not None else None,
                col=v_obj.col if v_obj is not None else None,
                slot=v_obj.slot if v_obj is not None else merged_sched.ot2_deck_slot,
                aspiration_rate_ul_s=v_obj.aspiration_rate_ul_s if v_obj is not None else merged_sched.default_aspiration_rate_ul_s,
                dispense_rate_ul_s=v_obj.dispense_rate_ul_s if v_obj is not None else merged_sched.default_dispense_rate_ul_s,
                additive_conc_mM=obs.additive_conc_mM,
                salt_conc_M=obs.salt_conc_M,
                target_volume_uL=v_obj.target_volume_uL if v_obj is not None else merged_sched.total_volume_per_vial_uL,
                temperature_C=obs.temperature_C,
                analysis_report=report_clean,
                performance_score=score_val,
                is_pareto_optimal=(obs.sample_id in pareto_sids),
                status=obs.status,
                data_origin=obs.data_origin,
                iteration_round=obs.iteration_round,
                metadata={
                    "objectives": dict(obs.objectives),
                    "extra_metrics": dict(obs.extra_metrics),
                    "failure_mode": obs.failure_mode,
                    "is_viable": obs.is_viable,
                    "is_censored": obs.is_censored,
                    "censor_bound_hours": obs.censor_bound_hours,
                    "source_filename": obs.source_filename,
                    "source_sha256": obs.source_sha256,
                    "timestamp": obs.timestamp,
                },
            )
        )
    return cell_results


def _build_custom_round_history(
    round_plans: Sequence[DoEPlan],
    recorded: Sequence[OptimizationObservation],
    cell_results: Sequence[FormulatedCellResult],
    al_strategy: str,
) -> Tuple[List[Dict[str, Any]], List[int]]:
    all_rounds = sorted(
        {int(getattr(p, "iteration_round", 0)) for p in round_plans}
        | {int(o.iteration_round) for o in recorded}
    )
    diag_by_round: Dict[int, Dict[str, Any]] = {}
    for p in round_plans:
        raw_d = (p.metadata or {}).get("bo_diagnostics")
        if isinstance(raw_d, dict):
            diag_by_round[int(getattr(p, "iteration_round", 0))] = raw_d

    history: List[Dict[str, Any]] = []
    cum_cells: List[FormulatedCellResult] = []
    for r in all_rounds:
        r_cells = [c for c in cell_results if int(c.iteration_round) == r]
        cum_cells.extend(r_cells)
        cum_viable = [
            c for c in cum_cells
            if c.metadata.get("is_viable", False) and c.performance_score is not None
        ]
        r_best = max(cum_viable, key=lambda c: float(c.performance_score or -1e9)) if cum_viable else None
        r_diag = diag_by_round.get(r, {})
        h_entry: Dict[str, Any] = {
            "iteration_round": r,
            "new_samples": len(r_cells),
            "total_cells": len(cum_cells),
            "best_sample_id": r_best.sample_id if r_best else "N/A",
            "best_score": round(float(r_best.performance_score), 3) if (r_best and r_best.performance_score is not None) else None,
            "al_strategy": r_diag.get("strategy", al_strategy),
        }
        if r_diag.get("pareto_hypervolume") is not None:
            h_entry["pareto_hypervolume"] = float(r_diag["pareto_hypervolume"])
        if r_diag.get("acquisition_function"):
            h_entry["acquisition_function"] = str(r_diag["acquisition_function"])
        history.append(h_entry)
    return history, all_rounds


def _select_best_custom_cell(cell_results: Sequence[FormulatedCellResult]) -> Optional[FormulatedCellResult]:
    viable_scored = [
        c for c in cell_results
        if c.metadata.get("is_viable", False) and c.performance_score is not None
    ]
    if viable_scored:
        return max(viable_scored, key=lambda c: float(c.performance_score or -1e9))
    scored_any = [c for c in cell_results if c.performance_score is not None]
    if scored_any:
        return max(scored_any, key=lambda c: float(c.performance_score or -1e9))
    return cell_results[0] if cell_results else None


def _build_custom_bo_campaign_result(
    session_state: Mapping[str, Any],
    *,
    lang: Optional[str] = None,
) -> Optional[CampaignResult]:
    """Build a complete in-memory `CampaignResult` BO dossier from Custom Mode session state."""
    eff_lang = str(lang or session_state.get("app_language", "en") or "en")
    ledger = _coerce_ledger_observations(session_state.get("bo_campaign_ledger", []))
    recorded = [o for o in ledger if o.status != "pending_cycling"]
    if not recorded:
        fallback = session_state.get("custom_campaign_result")
        return fallback if isinstance(fallback, CampaignResult) else None

    target_salt = str(session_state.get("selected_target_salt", "Zn(OTf)2"))
    profile = str(session_state.get("bo_objective_profile", "Zn||Zn"))
    al_strategy = str(session_state.get("al_strategy_code", "balanced"))
    rack_fmt = str(session_state.get("rack_format", "24-vial rack"))
    total_vol_ul = float(session_state.get("total_vol_ul", 2000.0))

    round_plans: List[DoEPlan] = list(session_state.get("bo_round_plans") or [])
    if not round_plans:
        p_single = session_state.get("custom_formulation_plan") or session_state.get("extracted_formulation_plan")
        round_plans = (
            [p_single]
            if p_single is not None
            else [_build_adhoc_wetlab_plan(ledger, target_salt, session_state, lang=eff_lang)]
        )

    merged_plan = _merge_round_plans(round_plans)
    assert merged_plan is not None

    round_schedules: List[DispensingSchedule] = list(session_state.get("bo_round_schedules") or [])
    if not round_schedules:
        s_single = session_state.get("custom_dispensing_schedule") or session_state.get("extracted_dispensing_schedule")
        round_schedules = (
            [s_single]
            if s_single is not None
            else [_build_adhoc_wetlab_schedule(merged_plan, ledger, target_salt, rack_fmt, total_vol_ul, lang=eff_lang)]
        )

    merged_sched = _merge_round_schedules(round_schedules)
    assert merged_sched is not None

    pareto_sids = compute_pareto_observation_ids(recorded, profile=profile)
    committed_reports = session_state.get("tab4_committed_reports") or {}
    cell_results = _build_custom_cell_results(recorded, merged_sched, committed_reports, profile, pareto_sids)
    pareto_cells = [c for c in cell_results if c.is_pareto_optimal]
    best_cell = _select_best_custom_cell(cell_results)
    history, all_rounds = _build_custom_round_history(round_plans, recorded, cell_results, al_strategy)

    active_constraints = _build_tab3_active_constraints(
        plan=round_plans[0],
        schedule=merged_sched,
        enforce_stock_balance=bool(session_state.get("bo_enforce_stock_balance", True)),
        enforce_min_pipette=bool(session_state.get("bo_enforce_min_pipette", True)),
    )
    safe_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", merged_plan.additive_name).strip("_") or "custom"
    return CampaignResult(
        campaign_id=f"wetlab_bo_{safe_slug}_{target_salt}",
        target_salt=target_salt,
        discovery_summary={
            "additive_name": merged_plan.additive_name,
            "smiles": merged_plan.anchor.smiles,
            "mode": "custom_wet_lab_bo",
        },
        formulation_plan=merged_plan,
        formulation_plans=round_plans,
        dispensing_schedule=merged_sched,
        dispensing_schedules=round_schedules,
        cell_results=cell_results,
        observations=ledger,
        constraints=active_constraints,
        pareto_optimal_candidates=pareto_cells,
        pareto_sample_ids=[c.sample_id for c in pareto_cells],
        best_candidate=best_cell,
        best_sample_id=best_cell.sample_id if best_cell else None,
        output_dir="",
        created_at=datetime.now(timezone.utc).isoformat(),
        iteration_round=max(all_rounds) if all_rounds else 0,
        total_iterations=max(1, len(all_rounds)),
        history=history,
        metadata={
            "mode": "custom_wet_lab_bo",
            "bo_objective_profile": profile,
            "al_strategy": al_strategy,
        },
    )


__all__ = [
    "AL_STRATEGY_OPTIONS",
    "BO_LEDGER_STATUS_CHOICES",
    "BO_PROFILE_COLUMN_LOCALE_KEYS",
    "BO_PROFILE_COLUMN_SPECS",
    "DOE_METHOD_OPTIONS",
    "DemoCampaignRunConfig",
    "OBJECTIVE_PROFILE_OPTIONS",
    "RACK_FORMAT_OPTIONS",
    "_AL_STRATEGY_OPTIONS",
    "_BO_LEDGER_STATUS_CHOICES",
    "_BO_PROFILE_COLUMN_SPECS",
    "_DOE_METHOD_OPTIONS",
    "_FILENAME_VIAL_TOKEN_RE",
    "_OBJECTIVE_PROFILE_OPTIONS",
    "_RACK_FORMAT_OPTIONS",
    "_SAMPLE_EXTRACTION_JSON_PATH",
    "_build_custom_bo_campaign_result",
    "_build_observation_from_row_fields",
    "_build_slim_observation_from_report",
    "_build_tab3_active_constraints",
    "_campaign_matches_active_plan",
    "_coerce_ledger_observations",
    "_compute_observation_score",
    "_compute_wetlab_bo_surface",
    "_count_report_data_points",
    "_editor_dataframe_to_ledger",
    "_extract_profile_metric_value",
    "_extract_tell_preview_from_report",
    "_fmt_metric",
    "_format_lengthscales",
    "_hours_to_display_time_unit",
    "_import_lab_results_to_ledger",
    "_ledger_digest",
    "_ledger_to_editor_dataframe",
    "_match_filename_to_vial",
    "_merge_round_plans",
    "_merge_round_schedules",
    "_normalize_sample_token",
    "_obs_to_ui_status",
    "_parse_cycler_bytes_in_temp",
    "_resolve_symm_active_metric",
    "_restore_wetlab_snapshot_to_session",
    "_run_demo_campaign_in_tempdir",
    "_safe_float_or_none",
    "_seed_pending_observations_from_schedule",
    "_upsert_observations_into_ledger",
    "build_batch_tell_rows",
    "build_bo_candidates_table_rows",
    "build_ot2_dispensing_rows",
    "build_ot2_vial_meta",
    "build_tab3_plan_signature",
    "build_tell_vial_choices",
    "format_bo_status_label",
    "get_bo_profile_column_label",
    "refresh_plan_prose_for_lang",
    "run_demo_campaign_in_tempdir",
]
