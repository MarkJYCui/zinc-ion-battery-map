"""
Autonomous Materials Acceleration Platform (MAP) for Aqueous Zinc-Ion Batteries (ZIB).
Interactive Streamlit Dashboard (app.py)

Author & Lead Developer: Mark Cui
AI Research & Coding Partner: Gemini
Development Platform: Google Antigravity & Visual Studio Code
Core Technologies: RDKit, SciPy / scikit-learn BO, Opentrons OT-2, Plotly, Streamlit, Pydantic v2
"""

import os
import sys
import re
import io
import math
import json
import time
import hashlib
import logging
import tempfile
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple, Sequence

from dotenv import load_dotenv

load_dotenv()

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, Lipinski


logger = logging.getLogger(__name__)

# Project modules & schemas
from models import (
    CampaignResult,
    FormulatedCellResult,
    ExtractionResult,
    ExtractedAdditive,
    CandidateMolecule,
    Concentration,
    ZincIonBatteryContext,
    ConcentrationAnchor,
    DoEPlan,
    FormulationPoint,
    DispensingSchedule,
    RoboticVial,
    BODiagnostics,
    WetLabCampaignSnapshot,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    NormalizedElectrochemicalData,
    CyclerRawData,
    SymmetricCellAnalysis,
    AsymmetricHalfCellAnalysis,
    FullCellAnalysis,
    LSVAnalysis,
    EISAnalysis,
    CVAnalysis,
    PaperMetadata,
    OptimizationObservation,
    FormulationConstraints,
)
from map_orchestrator import (
    MAPOrchestrator,
    _build_locked_constraints,
    create_benchmark_cycler_file,
    sync_custom_formulation_pipeline,
)
from optimization.concentration_anchor import (
    ConcentrationAnchorEngine,
    CANONICAL_ELECTROLYTE_PROFILES,
    ELECTROLYTE_SCALING_RULES,
    resolve_concentration_to_mM,
)
from optimization.doe_engine import DoEEngine
from optimization.bo_engine import (
    BayesianOptimizationEngine,
    get_default_objectives,
    infer_objectives_from_observations,
)
from optimization.dispenser import RoboticDispenserEngine
from discovery.similarity import (
    CURATED_ZIB_ADDITIVES,
    RDKitSimilarityEngine,
    SUPPORTED_SALTS,
    calculate_delaney_esol,
    compute_mol_descriptors,
    is_esol_applicable,
    detect_functional_groups,
    assess_electrolyte_compatibility,
    generate_chemoinformatic_rationale,
)
from discovery.search import SemanticScholarClient, clean_scientific_text
from discovery.extractor import PaperExtractor
from discovery.literature_engine import LiteratureDiscoveryEngine
from discovery.additive_importer import (
    parse_additive_file,
    deduplicate_and_resolve_additives,
    generate_template_csv,
    generate_template_xlsx,
)
from discovery.pubchem_client import is_valid_smiles, canonicalize_smiles
from analysis.analyzer_cli import run_analysis
from analysis.processing.math_engine import MathEngine
from analysis.visualization import (
    ElectrochemicalPlotEngine,
    create_bo_surface_figure,
    create_bo_convergence_figure,
)
from analysis.parsers.template_generators import (
    generate_template_biologic_mpt,
    generate_template_landt_csv,
    generate_template_arbin_xlsx,
)
from localization import get_text
from export_engine import (
    generate_dispensing_schedule_xlsx,
    generate_dispensing_schedule_docx,
    generate_dispensing_schedule_txt,
    generate_doe_plan_xlsx,
    generate_doe_plan_docx,
    generate_doe_plan_txt,
    generate_campaign_summary_xlsx,
    generate_campaign_summary_docx,
    generate_campaign_summary_txt,
    generate_electrochemical_dataset_csv,
    generate_electrochemical_dataset_xlsx,
    generate_mined_literature_csv,
    generate_mined_literature_xlsx,
)
from ui.styles import CUSTOM_CSS, inject_global_styles
from ui.helpers import (
    DEFAULT_DOE_SAMPLES,
    RACK_DEFAULT_VOLUME_UL,
    RACK_MAX_WELLS,
    escape_html,
    validate_doi,
    build_safe_doi_url,
    persistent_expander,
)
from ui.i18n import (
    tr,
    format_failure_mode,
    SALT_DISPLAY_MAPS,
    SALT_DISPLAY_MAP,
    FG_DISPLAY_MAP,
    format_fg_label,
    get_candidate_provenance,
)
from ui.components import (
    get_all_additives,
    get_similarity_engine,
    cached_generate_template_csv,
    cached_generate_template_xlsx,
    get_curated_molecules_df,
    render_rdkit_mol_image,
    compute_similarity_ranking,
    _apply_card_candidate,
    is_formulation_reminder_hidden,
    _render_post_extraction_reminder_dialog,
    _render_upload_popover,
    _merge_candidates_into_session,
    _render_candidate_chemical_dossier,
    render_two_tier_card_deck,
)

# -----------------------------------------------------------------------------
# Streamlit Page Configuration & Global Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Autonomous ZIB Materials Acceleration Platform (MAP)",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_global_styles()


# -----------------------------------------------------------------------------
# Cached Utility Functions & Formula Re-exports
# -----------------------------------------------------------------------------
from discovery.formula_utils import (
    CURATED_FORMULAS,
    PERIODIC_TABLE_ELEMENTS,
    KNOWN_FORMULA_ABBREVIATIONS,
    INORGANIC_METALS,
    INORGANIC_ELEMENT_PRIORITY,
    SUB_TO_DIGIT,
    DIGIT_TO_SUB,
    is_chemical_formula,
    mol_to_conventional_formula,
    normalize_formula_to_conventional,
    get_chemical_formula,
    format_chem_formula,
    normalize_condition_key,
    convert_concentration_to_mM,
    format_solubility_conc,
)


def _hash_doe_plan(plan: DoEPlan) -> str:
    return plan.model_dump_json()


def _hash_dispensing_schedule(schedule: DispensingSchedule) -> str:
    return schedule.model_dump_json()


def _hash_analysis_report(report: ElectrochemicalAnalysisReport) -> Tuple[Any, ...]:
    d = report.processed_data
    v_len = len(d.voltage_v) if (d and d.voltage_v) else 0
    v_first = d.voltage_v[0] if v_len > 0 else None
    v_mid = d.voltage_v[v_len // 2] if v_len > 0 else None
    v_last = d.voltage_v[-1] if v_len > 0 else None
    i_len = len(d.current_ma) if (d and d.current_ma) else 0
    j_len = len(d.current_density_ma_cm2) if (d and d.current_density_ma_cm2) else 0
    j_first = d.current_density_ma_cm2[0] if j_len > 0 else None
    j_last = d.current_density_ma_cm2[-1] if j_len > 0 else None
    proc_meta_json = json.dumps(d.metadata, sort_keys=True, default=str) if (d and d.metadata) else ""
    geom_json = report.geometry.model_dump_json() if report.geometry is not None else None
    tech_parts = (
        report.symmetric_cell.model_dump_json() if report.symmetric_cell is not None else None,
        report.asymmetric_cell.model_dump_json() if report.asymmetric_cell is not None else None,
        report.full_cell.model_dump_json() if report.full_cell is not None else None,
        report.lsv.model_dump_json() if report.lsv is not None else None,
        report.eis.model_dump_json() if report.eis is not None else None,
        report.cv.model_dump_json() if report.cv is not None else None,
    )
    return (
        "v7_inmemory_plot_engine",
        report.sample_id,
        report.file_source,
        str(report.technique),
        report.created_at,
        geom_json,
        v_len,
        v_first,
        v_mid,
        v_last,
        i_len,
        j_len,
        j_first,
        j_last,
        d.time_unit if d else None,
        d.rest_trimmed_seconds if d else None,
        proc_meta_json,
        json.dumps(report.summary_metrics, sort_keys=True, default=str),
        tech_parts,
    )


def _hash_campaign_result(campaign: CampaignResult) -> Tuple[Any, ...]:
    plans_hist = tuple(p.model_dump_json() for p in (campaign.formulation_plans or []))
    sched_hist = tuple(s.model_dump_json() for s in (campaign.dispensing_schedules or []))
    obs_sig = tuple(o.model_dump_json() for o in (campaign.observations or []))
    constraints_json = campaign.constraints.model_dump_json() if campaign.constraints is not None else None
    return (
        campaign.campaign_id,
        campaign.created_at,
        campaign.target_salt,
        campaign.total_iterations,
        len(campaign.cell_results),
        campaign.formulation_plan.model_dump_json(),
        campaign.dispensing_schedule.model_dump_json(),
        plans_hist,
        sched_hist,
        constraints_json,
        obs_sig,
        tuple(
            (
                c.sample_id,
                c.vial_id,
                c.iteration_round,
                c.additive_conc_mM,
                c.salt_conc_M,
                c.performance_score,
                c.is_pareto_optimal,
                c.status,
                _hash_analysis_report(c.analysis_report) if c.analysis_report is not None else None,
            )
            for c in campaign.cell_results
        ),
        json.dumps(campaign.history, sort_keys=True, default=str),
        json.dumps(campaign.metadata, sort_keys=True, default=str),
    )


EXPORT_HASH_FUNCS = {
    DoEPlan: _hash_doe_plan,
    DispensingSchedule: _hash_dispensing_schedule,
    ElectrochemicalAnalysisReport: _hash_analysis_report,
    CampaignResult: _hash_campaign_result,
}


@st.cache_data(max_entries=2, ttl="24h")
def _load_sidebar_logo_svg(svg_path_str: str) -> Optional[str]:
    """Read and minify the vector logo SVG once across reruns."""
    p = Path(svg_path_str)
    if not p.exists():
        return None
    svg_code = p.read_text(encoding="utf-8")
    return "".join(line.strip() for line in svg_code.splitlines())


@st.cache_data(max_entries=4, ttl="24h")
def cached_generate_template_biologic_mpt() -> bytes:
    return generate_template_biologic_mpt()


@st.cache_data(max_entries=4, ttl="24h")
def cached_generate_template_landt_csv() -> bytes:
    return generate_template_landt_csv()


@st.cache_data(max_entries=4, ttl="24h")
def cached_generate_template_arbin_xlsx() -> bytes:
    return generate_template_arbin_xlsx()


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_dispensing_schedule_xlsx(schedule: DispensingSchedule) -> bytes:
    return generate_dispensing_schedule_xlsx(schedule)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_dispensing_schedule_docx(schedule: DispensingSchedule) -> bytes:
    return generate_dispensing_schedule_docx(schedule)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_dispensing_schedule_txt(schedule: DispensingSchedule) -> str:
    return generate_dispensing_schedule_txt(schedule)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_dispensing_schedule_json(schedule: DispensingSchedule) -> str:
    return schedule.model_dump_json(indent=2)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_doe_plan_xlsx(plan: DoEPlan) -> bytes:
    return generate_doe_plan_xlsx(plan)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_doe_plan_docx(plan: DoEPlan) -> bytes:
    return generate_doe_plan_docx(plan)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_doe_plan_txt(plan: DoEPlan) -> str:
    return generate_doe_plan_txt(plan)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_doe_plan_json(plan: DoEPlan) -> str:
    return plan.model_dump_json(indent=2)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_electrochemical_dataset_xlsx(report: ElectrochemicalAnalysisReport) -> bytes:
    return generate_electrochemical_dataset_xlsx(report)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_electrochemical_dataset_csv(report: ElectrochemicalAnalysisReport) -> bytes:
    return generate_electrochemical_dataset_csv(report)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_campaign_summary_xlsx(campaign: CampaignResult) -> bytes:
    return generate_campaign_summary_xlsx(campaign)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_campaign_summary_docx(campaign: CampaignResult) -> bytes:
    return generate_campaign_summary_docx(campaign)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_campaign_summary_txt(campaign: CampaignResult) -> str:
    return generate_campaign_summary_txt(campaign)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_campaign_summary_json(campaign: CampaignResult) -> str:
    return campaign.model_dump_json(indent=2)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_render_analysis_report_html(report: ElectrochemicalAnalysisReport) -> str:
    """Render interactive Plotly HTML dashboard purely in memory (zero disk writes)."""
    plot_engine = ElectrochemicalPlotEngine()
    return plot_engine.render_html(report)


# -----------------------------------------------------------------------------
# Centralized Session State Initialization & Mode-Safe Sync Callbacks
# -----------------------------------------------------------------------------
_DOE_METHOD_OPTIONS = ["lhs", "ccd", "sobol", "bayesian"]
_AL_STRATEGY_OPTIONS = ["exploration", "balanced", "refine"]
_RACK_FORMAT_OPTIONS = ["24-vial rack", "96-well plate"]
_OBJECTIVE_PROFILE_OPTIONS = ["Zn||Zn", "Zn||Cu", "Full Cell", "EIS", "LSV"]


def init_session_state() -> None:
    """
    Initialize all core UI, formulation, BO, and mode-namespaced session state keys
    in one deterministic place to prevent stale keys and Demo/Custom leakage.
    """
    ss = st.session_state

    # UI & navigation state
    ss.setdefault("app_language", "en")
    if ss.get("app_language") not in ("en", "fr", "zh"):
        ss["app_language"] = "en"

    ss.setdefault("app_operating_mode", "custom")
    if ss.get("app_operating_mode") not in ("demo", "custom"):
        ss["app_operating_mode"] = "custom"

    ss.setdefault("_last_operating_mode", ss["app_operating_mode"])
    ss.setdefault("_active_tab_id", "run" if ss["app_operating_mode"] == "demo" else "discovery")
    ss.setdefault("_expander_open_states", {})
    ss.setdefault("_expander_last_labels", {})

    # Shared Target Electrolyte & Formulation/BO Configuration
    salt_keys = list(CANONICAL_ELECTROLYTE_PROFILES.keys())
    if ss.get("selected_target_salt") not in salt_keys:
        ss["selected_target_salt"] = "Zn(OTf)2" if "Zn(OTf)2" in salt_keys else salt_keys[0]

    if ss.get("doe_method") not in _DOE_METHOD_OPTIONS:
        ss["doe_method"] = "lhs"

    ss.setdefault("num_doe_samples", DEFAULT_DOE_SAMPLES)
    ss["num_doe_samples"] = int(min(max(int(ss["num_doe_samples"]), 3), 12))

    # Migrate legacy 'fastest' -> 'exploration' cleanly
    cur_al = str(ss.get("al_strategy_code", "balanced") or "balanced").strip().lower()
    if cur_al == "fastest":
        cur_al = "exploration"
    elif cur_al == "exploitation":
        cur_al = "refine"
    if cur_al not in _AL_STRATEGY_OPTIONS:
        cur_al = "balanced"
    ss["al_strategy_code"] = cur_al

    if ss.get("rack_format") not in _RACK_FORMAT_OPTIONS:
        ss["rack_format"] = "24-vial rack"

    if "total_vol_ul" not in ss:
        ss["total_vol_ul"] = RACK_DEFAULT_VOLUME_UL.get(ss["rack_format"], 2000.0)
    else:
        ss["total_vol_ul"] = float(min(max(float(ss["total_vol_ul"]), 50.0), 10000.0))

    # Unified BO batch size q (1..24) synced with legacy adaptive_samples_per_round
    if "bo_batch_size" not in ss:
        ss["bo_batch_size"] = int(ss.get("adaptive_samples_per_round", 2))
    ss["bo_batch_size"] = int(min(max(int(ss["bo_batch_size"]), 1), 24))
    ss["adaptive_samples_per_round"] = ss["bo_batch_size"]

    # Hardware feasibility guardrails (hard defaults ON per Gate Decision #5)
    ss.setdefault("bo_enforce_stock_balance", True)
    ss.setdefault("bo_enforce_min_pipette", True)

    # Custom Mode Target Objective Profile
    if ss.get("bo_objective_profile") not in _OBJECTIVE_PROFILE_OPTIONS:
        ss["bo_objective_profile"] = "Zn||Zn"

    # Demo-only simulation & literature baseline state
    ss.setdefault("closed_loop_iterations", 2)
    ss["closed_loop_iterations"] = int(min(max(int(ss["closed_loop_iterations"]), 1), 4))
    ss.setdefault("bo_oracle_seed", 42)
    ss.setdefault("published_conc_input", 15.0)
    ss.setdefault("parent_electrolyte_input", "2 M ZnSO₄")

    # Demo Mode namespace
    ss.setdefault("campaign_result", None)
    ss.setdefault("demo_formulation_plan", None)
    ss.setdefault("demo_dispensing_schedule", None)
    ss.setdefault("benchmark_analysis_report", None)

    # Custom Mode namespace
    ss.setdefault("custom_additive_name", "")
    ss.setdefault("custom_smiles", "")
    ss.setdefault("custom_formulation_plan", None)
    ss.setdefault("custom_dispensing_schedule", None)
    ss.setdefault("custom_analysis_report", None)
    ss.setdefault("custom_campaign_result", None)
    ss.setdefault("bo_campaign_ledger", [])
    ss.setdefault("bo_round_plans", [])
    ss.setdefault("bo_round_schedules", [])
    ss.setdefault("bo_last_diagnostics", None)
    ss.setdefault("bo_last_surface_data", None)
    ss.setdefault("_bo_ledger_editor_version", 0)
    ss.setdefault("_bo_ledger_context", None)
    ss.setdefault("_bo_ledger_last_synced_digest", None)
    ss.setdefault("_bo_ledger_base_df", None)
    ss.setdefault("_bo_ledger_base_profile", None)
    ss.setdefault("_demo_tab3_plan_sig", None)
    ss.setdefault("_custom_tab3_plan_sig", None)
    ss.setdefault("_bo_snapshot_upload_ver", 0)
    ss.setdefault("_bo_results_upload_ver", 0)


def _sync_mode_namespaces() -> None:
    """
    Prevent Demo <-> Custom formulation plan leakage by snapshotting and restoring
    mode-namespaced plans whenever the operating mode switches.
    """
    ss = st.session_state
    cur_mode = ss.get("app_operating_mode", "custom")
    prev_mode = ss.get("_last_operating_mode", cur_mode)
    if prev_mode == cur_mode:
        return

    if prev_mode == "demo" and cur_mode == "custom":
        # Archive Demo plan before entering Custom Mode so Demo state never leaks into Custom
        if ss.get("extracted_formulation_plan") is not None:
            ss["demo_formulation_plan"] = ss["extracted_formulation_plan"]
            ss["demo_dispensing_schedule"] = ss.get("extracted_dispensing_schedule")
        ss["extracted_formulation_plan"] = ss.get("custom_formulation_plan")
        ss["extracted_dispensing_schedule"] = ss.get("custom_dispensing_schedule")
    elif prev_mode == "custom" and cur_mode == "demo":
        # Preserve Custom plan before switching into Demo Mode
        if ss.get("custom_formulation_plan") is None and ss.get("extracted_formulation_plan") is not None:
            ss["custom_formulation_plan"] = ss["extracted_formulation_plan"]
            ss["custom_dispensing_schedule"] = ss.get("extracted_dispensing_schedule")
        ss["extracted_formulation_plan"] = ss.get("demo_formulation_plan")
        ss["extracted_dispensing_schedule"] = ss.get("demo_dispensing_schedule")

    ss["_last_operating_mode"] = cur_mode


def _on_sidebar_target_salt_change() -> None:
    """Sync Sidebar target electrolyte salt selection bidirectionally with Tab 3."""
    val = st.session_state.get("sidebar_target_salt_select")
    if val in CANONICAL_ELECTROLYTE_PROFILES:
        st.session_state["selected_target_salt"] = val
        st.session_state["step2_target_electrolyte_select"] = val


def _on_step2_target_salt_change() -> None:
    """Sync Tab 3 target electrolyte salt selection bidirectionally with Sidebar."""
    val = st.session_state.get("step2_target_electrolyte_select")
    if val in CANONICAL_ELECTROLYTE_PROFILES:
        st.session_state["selected_target_salt"] = val
        st.session_state["sidebar_target_salt_select"] = val


def _on_rack_format_change() -> None:
    """Auto-sync target vial volume (2000 µL vs 200 µL) when rack format changes."""
    rf = st.session_state.get("rack_format", "24-vial rack")
    st.session_state["total_vol_ul"] = RACK_DEFAULT_VOLUME_UL.get(rf, 2000.0)
    max_q = min(24, RACK_MAX_WELLS.get(rf, 24))
    cur_q = int(st.session_state.get("bo_batch_size", 2))
    if cur_q > max_q:
        st.session_state["bo_batch_size"] = max_q
        st.session_state["adaptive_samples_per_round"] = max_q


def _on_bo_batch_size_change() -> None:
    """Mirror canonical bo_batch_size into adaptive_samples_per_round for Demo Mode compatibility."""
    q = int(st.session_state.get("bo_batch_size", 2))
    st.session_state["adaptive_samples_per_round"] = q


def _on_sidebar_published_conc_change() -> None:
    st.session_state["published_conc_input"] = float(
        st.session_state.get("sidebar_published_conc_input", 15.0)
    )


def _on_sidebar_parent_electrolyte_change() -> None:
    st.session_state["parent_electrolyte_input"] = str(
        st.session_state.get("sidebar_parent_electrolyte_input", "2 M ZnSO₄")
    )


# -----------------------------------------------------------------------------
# Shared Tab 1 / Tab 2 Helpers: Formatting, Hashing, Gemini Settings, BO Studio
# -----------------------------------------------------------------------------
_SAMPLE_EXTRACTION_JSON_PATH = Path(__file__).resolve().parent / "samples" / "test_extraction.json"
_SAMPLE_PDF_PATH = Path(__file__).resolve().parent / "samples" / "sample_zib_paper.pdf"
_DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def _fmt_metric(val: Any, fmt: str = ".1f", suffix: str = "") -> str:
    """Safely format an optional finite numeric metric, returning 'N/A' for None/NaN/inf."""
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(num):
        return "N/A"
    return f"{num:{fmt}}{suffix}"


def _format_lengthscales(ls_map: Optional[Dict[str, List[float]]]) -> str:
    """Format GP ARD lengthscale dictionary concisely for status logs & KPI cards."""
    if not ls_map:
        return "Cold-start (Sobol)"
    parts: List[str] = []
    short_names = {
        "active_lifespan_hours": "Lifespan",
        "mean_overpotential_mv": "Overpot",
        "average_ce_percent": "CE",
        "mean_nucleation_overpotential_mv": "Nuc η",
        "capacity_retention_percent": "Retention",
        "average_energy_efficiency_percent": "EE",
    }
    for obj_key, vals in ls_map.items():
        if not vals:
            continue
        lbl = short_names.get(obj_key, obj_key.replace("_", " ").title())
        vec_str = ", ".join(
            f"{float(v):.2f}" for v in vals if v is not None and math.isfinite(float(v))
        )
        if vec_str:
            parts.append(f"{lbl} [{vec_str}]")
    return " | ".join(parts) if parts else "Cold-start (Sobol)"


def _hash_mined_records(records: List[Dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 signature of mined literature or batch PDF records."""
    h = hashlib.sha256()
    for rec in records or []:
        paper = rec.get("paper")
        p_id = (
            getattr(paper, "paper_id", None)
            or (paper.get("paper_id") if isinstance(paper, dict) else None)
            or ""
        )
        p_doi = (
            getattr(paper, "doi", None)
            or (paper.get("doi") if isinstance(paper, dict) else None)
            or ""
        )
        p_title = (
            getattr(paper, "title", None)
            or (paper.get("title") if isinstance(paper, dict) else None)
            or ""
        )
        fname = rec.get("filename") or ""
        rec_adds = rec.get("additives") or ([rec["additive"]] if rec.get("additive") is not None else [])
        add_sigs = []
        for a in rec_adds:
            if a is None:
                continue
            oc = getattr(a, "optimal_concentration", None)
            bc = getattr(a, "battery_context", None)
            add_sigs.append(
                (
                    getattr(a, "name", "") or "",
                    getattr(a, "smiles", "") or "",
                    getattr(oc, "value", None) if oc else None,
                    getattr(oc, "unit", None) if oc else None,
                    getattr(bc, "baseline_electrolyte", None) if bc else None,
                    getattr(a, "extraction_method", None),
                )
            )
        sugg = rec.get("suggested_analogue")
        sugg_sig = getattr(sugg, "name", "") if sugg is not None else ""
        h.update(
            json.dumps(
                [str(p_id), str(p_doi), str(p_title), str(fname), add_sigs, str(sugg_sig)],
                default=str,
            ).encode("utf-8")
        )
    return h.hexdigest()


def _get_active_gemini_api_key() -> Optional[str]:
    """Return the active Gemini API key, honoring explicit session-level Clear Key."""
    user_key = (st.session_state.get("gemini_api_key") or "").strip()
    if user_key:
        return user_key
    if st.session_state.get("gemini_key_cleared", False):
        return None
    env_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    return env_key or None


def _get_gemini_model_options_map() -> Dict[str, str]:
    """Return localized display label -> verified Gemini API endpoint model ID map (A3-04)."""
    return {
        tr("gemini_model_35_flash_lite"): "gemini-3.5-flash-lite",
        tr("gemini_model_31_flash_lite"): "gemini-3.1-flash-lite",
        tr("gemini_model_38_flash"): "gemini-3.8-flash",
        tr("gemini_model_31_pro"): "gemini-3.1-pro-preview",
        tr("gemini_model_4_argon"): "gemini-4-argon",
        tr("gemini_model_custom_option"): "custom",
    }


def _on_gemini_model_select_change(sel_key: str, custom_key: str) -> None:
    """Sync canonical gemini_selected_model when the model preset dropdown changes."""
    options_map = _get_gemini_model_options_map()
    chosen_lbl = st.session_state.get(sel_key)
    chosen_id = options_map.get(chosen_lbl, _DEFAULT_GEMINI_MODEL)
    if chosen_id == "custom":
        cust_val = (st.session_state.get(custom_key) or "").strip()
        if cust_val:
            st.session_state["gemini_selected_model"] = cust_val
        st.session_state["_gemini_custom_mode_active"] = True
    else:
        st.session_state["gemini_selected_model"] = chosen_id
        st.session_state["_gemini_custom_mode_active"] = False


def _on_gemini_custom_model_change(custom_key: str) -> None:
    """Sync canonical gemini_selected_model when the custom Gemini model ID text input changes."""
    cust_val = (st.session_state.get(custom_key) or "").strip()
    if cust_val:
        st.session_state["gemini_selected_model"] = cust_val
        st.session_state["_gemini_custom_mode_active"] = True


def _render_gemini_settings_popover(scope: str) -> None:
    """
    Shared Gemini API key & model settings popover for Tab 2 Online Search and Batch PDF
    (eliminates 85-line duplication, escapes HTML, validates key format before saving,
    and respects Clear Key vs GEMINI_API_KEY environment fallback).
    """
    ss = st.session_state
    active_key = _get_active_gemini_api_key()
    has_gemini = bool(active_key)

    # Normalize legacy bare 'gemini-3.1-pro' -> verified endpoint 'gemini-3.1-pro-preview'
    if ss.get("gemini_selected_model") == "gemini-3.1-pro":
        ss["gemini_selected_model"] = "gemini-3.1-pro-preview"

    options_map = _get_gemini_model_options_map()
    id_to_label = {v: k for k, v in options_map.items()}
    display_options = list(options_map.keys())
    cur_model = str(ss.get("gemini_selected_model") or _DEFAULT_GEMINI_MODEL)

    gemini_key_ver = int(ss.get("gemini_key_version", 0))
    gemini_pop_ver = int(ss.get("gemini_popover_version", 0))

    popover_label = (
        f"🔑 {tr('gemini_api_key_label')} (✅ {tr('gemini_badge_active')})"
        if has_gemini
        else f"🔑 {tr('gemini_api_key_label')}"
    )
    pop_key = f"{scope}_gemini_popover_{gemini_pop_ver}" if gemini_pop_ver > 0 else f"{scope}_gemini_popover"
    k_key = f"{scope}_gemini_api_key_input_{gemini_key_ver}" if gemini_key_ver > 0 else f"{scope}_gemini_api_key_input"
    model_sel_key = f"{scope}_gemini_model_select_{gemini_key_ver}"
    custom_model_key = f"{scope}_gemini_custom_model_input_{gemini_key_ver}"
    save_btn_key = "btn_save_online_gemini_key" if scope == "online_search" else "btn_save_batch_gemini_key"
    clear_btn_key = "btn_clear_online_gemini_key" if scope == "online_search" else "btn_clear_batch_gemini_key"
    err_state_key = f"_gemini_key_validation_error_{scope}"

    # Seed widget state before instantiation (no conflicting value=/index= arguments)
    if k_key not in ss:
        ss[k_key] = ss.get("gemini_api_key", "")

    expected_lbl = (
        tr("gemini_model_custom_option")
        if ss.get("_gemini_custom_mode_active")
        else id_to_label.get(cur_model, tr("gemini_model_custom_option"))
    )
    if ss.get(model_sel_key) not in display_options or (
        options_map.get(ss.get(model_sel_key)) != "custom"
        and options_map.get(ss.get(model_sel_key)) != cur_model
    ):
        ss[model_sel_key] = expected_lbl

    if custom_model_key not in ss:
        ss[custom_model_key] = cur_model if cur_model not in options_map.values() else ""

    with st.popover(popover_label, width="stretch", key=pop_key, help=tr("gemini_popover_button_help")):
        if has_gemini:
            safe_model = escape_html(cur_model)
            st.markdown(
                f'<div style="font-size: 0.88rem; font-weight: 600; padding: 8px 12px; '
                f'background: rgba(46, 204, 113, 0.15); border-left: 4px solid #2ecc71; '
                f'border-radius: 4px; margin-bottom: 8px; color: inherit;">'
                f'{tr("gemini_popover_active_banner", model=safe_model)}'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div style="font-size: 0.84rem; padding: 6px 10px; '
                f'background: rgba(241, 196, 15, 0.12); border-left: 4px solid #f1c40f; '
                f'border-radius: 4px; margin-bottom: 8px; color: inherit;">'
                f'{tr("gemini_popover_offline_banner")}'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.caption(tr("gemini_api_key_help"))
        st.markdown(
            f'<a href="https://aistudio.google.com/" target="_blank" rel="noopener noreferrer" '
            f'style="font-size: 0.84rem; text-decoration: none; color: #1e88e5; display: inline-block; margin-bottom: 8px;">'
            f'🔗 {escape_html(tr("get_free_gemini_key_link"))} ↗</a>',
            unsafe_allow_html=True,
        )

        entered_key = st.text_input(
            tr("gemini_api_key_label"),
            type="password",
            key=k_key,
            label_visibility="collapsed",
        )

        chosen_label = st.selectbox(
            tr("gemini_model_select_label"),
            options=display_options,
            key=model_sel_key,
            on_change=_on_gemini_model_select_change,
            args=(model_sel_key, custom_model_key),
        )
        chosen_opt_id = options_map.get(chosen_label, _DEFAULT_GEMINI_MODEL)

        if chosen_opt_id == "custom":
            st.text_input(
                tr("gemini_model_custom_label"),
                placeholder=tr("gemini_model_custom_placeholder"),
                key=custom_model_key,
                on_change=_on_gemini_custom_model_change,
                args=(custom_model_key,),
            )

        val_err = ss.get(err_state_key)
        if val_err:
            st.warning(val_err)

        st.markdown(tr("gemini_quota_card_html"), unsafe_allow_html=True)
        st.caption(f"🔒 {tr('gemini_security_notice')}")

        col_k_save, col_k_clear = st.columns(2)
        with col_k_save:
            if st.button(f"💾 {tr('btn_save_key')}", key=save_btn_key, width="stretch"):
                stripped_k = (entered_key or "").strip()
                if stripped_k:
                    if not (stripped_k.startswith("AIzaSy") and len(stripped_k) >= 30):
                        # Keep popover open, display visible validation warning, and DO NOT save invalid key
                        ss[err_state_key] = tr("invalid_gemini_key_format_error")
                        st.warning(tr("invalid_gemini_key_format_error"))
                    else:
                        ss.pop(err_state_key, None)
                        ss["gemini_api_key"] = stripped_k
                        ss["gemini_key_cleared"] = False
                        ss["gemini_popover_version"] = gemini_pop_ver + 1
                        st.toast(tr("key_saved_toast"), icon="🔑")
                        st.rerun()
                else:
                    ss.pop(err_state_key, None)
                    ss["gemini_api_key"] = ""
                    ss["gemini_key_cleared"] = True
                    ss["gemini_popover_version"] = gemini_pop_ver + 1
                    st.rerun()
        with col_k_clear:
            if st.button(f"🗑️ {tr('btn_clear_key')}", key=clear_btn_key, width="stretch"):
                ss.pop(err_state_key, None)
                ss["gemini_api_key"] = ""
                ss["gemini_key_cleared"] = True
                ss["gemini_key_version"] = gemini_key_ver + 1
                ss["gemini_popover_version"] = gemini_pop_ver + 1
                st.toast(tr("key_cleared_toast"), icon="🗑️")
                st.rerun()


def _run_demo_campaign_in_tempdir(
    *,
    is_demo: bool,
    additive_name: Optional[str],
    published_conc_mM: float,
    smiles: Optional[str],
    parent_electrolyte: str,
    target_salt: str,
    doe_method: str,
    num_doe_samples: int,
    closed_loop_iterations: int,
    bo_batch_size: int,
    rack_format: str,
    total_volume_uL: float,
    seed: int,
    al_strategy: str,
    enforce_stock_balance: bool,
    enforce_min_pipette: bool,
    progress_callback: Optional[Any] = None,
) -> CampaignResult:
    """
    Execute Demo Mode MAPOrchestrator strictly inside a per-session TemporaryDirectory
    (zero writes to shared ./campaign_results/demo_campaign or ./reports/).
    """
    extraction_src = (
        str(_SAMPLE_EXTRACTION_JSON_PATH)
        if (is_demo and _SAMPLE_EXTRACTION_JSON_PATH.exists())
        else None
    )
    with tempfile.TemporaryDirectory(prefix="zib_map_demo_") as tmp_dir:
        orchestrator = MAPOrchestrator(output_dir=tmp_dir)
        if int(closed_loop_iterations) >= 2:
            result = orchestrator.run_closed_loop_campaign(
                from_extraction=extraction_src,
                additive_name=additive_name or None,
                published_conc_mM=float(published_conc_mM),
                smiles=smiles or None,
                parent_electrolyte=parent_electrolyte,
                target_salt=target_salt,
                doe_method=doe_method,
                initial_samples=int(num_doe_samples),
                max_iterations=int(closed_loop_iterations),
                samples_per_iteration=int(bo_batch_size),
                rack_format=rack_format,
                total_volume_uL=float(total_volume_uL),
                use_benchmark=True,
                seed=int(seed),
                al_strategy=al_strategy,
                no_html=True,
                enforce_stock_balance=bool(enforce_stock_balance),
                enforce_min_pipette=bool(enforce_min_pipette),
                progress_callback=progress_callback,
            )
        else:
            result = orchestrator.run_full_campaign(
                from_extraction=extraction_src,
                additive_name=additive_name or None,
                published_conc_mM=float(published_conc_mM),
                smiles=smiles or None,
                parent_electrolyte=parent_electrolyte,
                target_salt=target_salt,
                doe_method=doe_method,
                num_samples=int(num_doe_samples),
                rack_format=rack_format,
                total_volume_uL=float(total_volume_uL),
                use_benchmark=True,
                seed=int(seed),
                no_html=True,
                enforce_stock_balance=bool(enforce_stock_balance),
                enforce_min_pipette=bool(enforce_min_pipette),
                progress_callback=progress_callback,
            )
    result.output_dir = "in-memory (session)"
    return result


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=8, ttl="30m")
def _cached_compute_bo_surface(
    campaign: CampaignResult,
    strategy: str = "balanced",
    grid_size: int = 36,
) -> Dict[str, Any]:
    """Fit ARD Matérn-5/2 GPs on campaign observations and cache the 2D surrogate surface grid."""
    obs_list = (
        list(campaign.observations)
        if campaign.observations
        else [OptimizationObservation.from_cell_result(c) for c in campaign.cell_results]
    )
    constraints = campaign.constraints
    if constraints is None and campaign.formulation_plan is not None:
        base_plan = (
            campaign.formulation_plans[0]
            if campaign.formulation_plans
            else campaign.formulation_plan
        )
        salt_rng = base_plan.target_salt_molarity_range or [0.5, 3.0]
        sched = campaign.dispensing_schedule
        constraints = FormulationConstraints.from_anchor(
            anchor=base_plan.anchor,
            salt_range=(float(salt_rng[0]), float(salt_rng[1])),
            additive_stock_conc_mM=sched.additive_stock_conc_mM if sched else None,
            salt_stock_conc_M=sched.salt_stock_conc_M if sched else None,
            total_volume_uL=sched.total_volume_per_vial_uL if sched else 2000.0,
            enforce_stock_balance=bool(sched and sched.additive_stock_conc_mM),
            enforce_min_pipette=bool(sched and sched.additive_stock_conc_mM),
        )

    evaluated = [o for o in obs_list if o.status != "pending_cycling"]
    viable = [o for o in evaluated if o.is_viable]
    censored = [o for o in evaluated if o.is_censored]
    failed = [o for o in evaluated if not o.is_viable]

    surface_data: Optional[Dict[str, Any]] = None
    gp_lengthscales: Dict[str, List[float]] = {}
    pareto_hv: Optional[float] = None

    if constraints is not None:
        objectives = infer_objectives_from_observations(viable or evaluated)
        seed = int((campaign.metadata or {}).get("oracle_seed", 42))
        bo_eng = BayesianOptimizationEngine(
            constraints=constraints,
            objectives=objectives,
            n_restarts_optimizer=0,
        )
        bo_eng.tell(obs_list, seed=seed)
        surface_data = bo_eng.predict_surface(grid_size=grid_size, strategy=strategy)
        pareto_hv = bo_eng._compute_physical_pareto_hypervolume()
        for spec_name, fgp in bo_eng._fitted_gps.items():
            try:
                from optimization.bo_engine import _extract_kernel_lengthscales
                gp_lengthscales[spec_name] = _extract_kernel_lengthscales(fgp.gp.kernel_)
            except Exception:
                pass

    # Prefer latest stored round hypervolume/lengthscales when available
    if pareto_hv is None and campaign.history:
        for h_entry in reversed(campaign.history):
            hv_v = h_entry.get("pareto_hypervolume") if isinstance(h_entry, dict) else None
            if hv_v is not None and math.isfinite(float(hv_v)):
                pareto_hv = float(hv_v)
                break

    return {
        "surface_data": surface_data,
        "constraints": constraints,
        "observations": obs_list,
        "gp_lengthscales": gp_lengthscales,
        "pareto_hypervolume": pareto_hv,
        "n_total": len(evaluated),
        "n_viable": len(viable),
        "n_censored": len(censored),
        "n_failed": len(failed),
    }


@st.fragment
def _render_tab1_bo_diagnostics_studio() -> None:
    """
    Isolated @st.fragment BO Diagnostics Studio: switching the 5 GP surrogate layers
    reruns only this panel without triggering a full-page rerun.
    """
    campaign: Optional[CampaignResult] = st.session_state.get("campaign_result")
    if campaign is None:
        return

    strategy_code = str(st.session_state.get("al_strategy_code", "balanced") or "balanced")

    st.markdown(
        f'<div class="section-title">{escape_html(tr("tab1_bo_diagnostics_title"))}</div>',
        unsafe_allow_html=True,
    )
    st.caption(tr("tab1_bo_diagnostics_desc"))

    try:
        bo_bundle = _cached_compute_bo_surface(campaign, strategy=strategy_code, grid_size=36)
    except Exception as diag_exc:
        st.error(f"Unable to compute Bayesian Optimization surrogate surface: {diag_exc}")
        return

    # Pull latest round BO diagnostics metadata (candidates & recorded ARD lengthscales)
    latest_diag: Optional[Dict[str, Any]] = None
    for p_hist in reversed(campaign.formulation_plans or [campaign.formulation_plan]):
        if p_hist and isinstance(p_hist.metadata, dict) and isinstance(p_hist.metadata.get("bo_diagnostics"), dict):
            latest_diag = p_hist.metadata["bo_diagnostics"]
            break

    ls_map = (
        bo_bundle.get("gp_lengthscales")
        or (latest_diag.get("gp_lengthscales") if latest_diag else None)
        or {}
    )
    hv_val = bo_bundle.get("pareto_hypervolume")
    if hv_val is None and latest_diag is not None:
        hv_val = latest_diag.get("pareto_hypervolume")

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        st.metric(
            tr("bo_viable_count_label"),
            f"{bo_bundle['n_viable']} / {bo_bundle['n_total']}",
            delta=f"{bo_bundle['n_censored']} right-censored" if bo_bundle["n_censored"] > 0 else None,
        )
    with col_m2:
        st.metric(
            tr("bo_hypervolume_label"),
            _fmt_metric(hv_val, ".1f"),
        )
    with col_m3:
        st.metric(
            tr("bo_lengthscales_label"),
            _format_lengthscales(ls_map),
        )

    layer_options = [
        "acquisition",
        "lifespan_mu",
        "lifespan_sigma",
        "overpotential_mu",
        "p_viable",
    ]
    layer_labels = {
        "acquisition": tr("bo_layer_acquisition"),
        "lifespan_mu": tr("bo_layer_lifespan_mu"),
        "lifespan_sigma": tr("bo_layer_lifespan_sigma"),
        "overpotential_mu": tr("bo_layer_overpotential_mu"),
        "p_viable": tr("bo_layer_p_viable"),
    }
    selected_layer = st.segmented_control(
        tr("bo_surface_layer_label"),
        options=layer_options,
        default="acquisition",
        required=True,
        format_func=lambda k: layer_labels.get(k, k),
        key="tab1_bo_surface_layer",
    )
    active_layer = selected_layer if selected_layer in layer_options else "acquisition"

    latest_candidates = latest_diag.get("candidates") if latest_diag else None
    col_surf, col_conv = st.columns([1.15, 1.0])
    with col_surf:
        fig_surface = create_bo_surface_figure(
            surface_data=bo_bundle.get("surface_data"),
            observations=bo_bundle.get("observations"),
            next_batch=latest_candidates,
            constraints=bo_bundle.get("constraints"),
            layer=active_layer,
            title=f"{layer_labels.get(active_layer, active_layer)} — {campaign.formulation_plan.additive_name}",
            height=460,
        )
        st.plotly_chart(
            fig_surface,
            width="stretch",
            alt=(
                f"2D Gaussian Process {layer_labels.get(active_layer, active_layer)} contour over "
                f"additive concentration and {campaign.target_salt} salt molarity with feasible polytope and observations"
            ),
        )
    with col_conv:
        fig_conv = create_bo_convergence_figure(
            observations=bo_bundle.get("observations"),
            history=campaign.history,
            title=tr("bo_convergence_title"),
            height=460,
        )
        st.plotly_chart(
            fig_conv,
            width="stretch",
            alt="Cumulative Pareto hypervolume and best viable merit score across closed-loop BO rounds",
        )


# -----------------------------------------------------------------------------
# Tab 3 Helpers: Plan Matching, OT-2 Unlock & Wet-Lab Ask/Tell BO Studio
# -----------------------------------------------------------------------------
_BO_LEDGER_STATUS_CHOICES: List[str] = [
    "pending_cycling",
    "viable",
    "shorted",
    "soft_short",
    "passivated",
    "right_censored",
]

_BO_PROFILE_COLUMN_SPECS: Dict[str, List[Tuple[str, str, str, Tuple[str, ...]]]] = {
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


def _safe_float_or_none(val: Any) -> Optional[float]:
    """Convert numeric cell value to finite float or None (handling NaN/blank/bool safely)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in {"nan", "none", "null", "n/a", "-"}:
            return None
        val = s
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _coerce_ledger_observations(raw_items: Any) -> List[OptimizationObservation]:
    """Coerce session_state ledger entries into validated OptimizationObservation objects."""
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
            except Exception:
                continue
    return out


def _ledger_digest(obs_list: List[OptimizationObservation]) -> str:
    """Deterministic SHA-256 digest of a ledger observation list for change detection."""
    h = hashlib.sha256()
    for obs in obs_list:
        h.update(obs.model_dump_json().encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _obs_to_ui_status(obs: OptimizationObservation) -> str:
    """Map canonical OptimizationObservation fields to the 6-value Tab 3 UI status."""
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
    obj_vals: Dict[str, Optional[float]],
    is_viable: bool,
    status: str,
) -> Optional[float]:
    """Compute a consistent technique-adapted scalar merit score for wet-lab observations."""
    if status == "pending_cycling":
        return None
    if not is_viable:
        return 0.0

    if profile == "Zn||Zn":
        life = _safe_float_or_none(obj_vals.get("active_lifespan_hours"))
        overpot = _safe_float_or_none(obj_vals.get("mean_overpotential_mv"))
        if life is None or overpot is None:
            return None
        return round(max(0.0, life) / (1.0 + max(0.0, overpot) / 50.0), 3)
    if profile == "Zn||Cu":
        ce = _safe_float_or_none(obj_vals.get("average_ce_percent"))
        nuc = _safe_float_or_none(obj_vals.get("mean_nucleation_overpotential_mv"))
        if ce is None or nuc is None:
            return None
        return round(min(max(ce, 0.0), 100.0) / (1.0 + max(0.0, nuc) / 100.0), 3)
    if profile == "Full Cell":
        ret = _safe_float_or_none(obj_vals.get("capacity_retention_percent"))
        ee = _safe_float_or_none(obj_vals.get("average_energy_efficiency_percent"))
        if ret is None:
            return None
        if ee is not None:
            return round(max(0.0, ret) * (0.5 + 0.5 * min(max(ee, 0.0), 100.0) / 100.0), 3)
        return round(max(0.0, ret), 3)
    if profile == "EIS":
        rct = _safe_float_or_none(
            obj_vals.get("asr_rct_ohm_cm2")
            if obj_vals.get("asr_rct_ohm_cm2") is not None
            else obj_vals.get("charge_transfer_resistance_rct_ohm")
        )
        rs = _safe_float_or_none(
            obj_vals.get("asr_rs_ohm_cm2")
            if obj_vals.get("asr_rs_ohm_cm2") is not None
            else obj_vals.get("solution_resistance_rs_ohm")
        )
        if rct is None:
            return None
        return round(1000.0 / (1.0 + max(0.0, rct) + max(0.0, rs or 0.0)), 3)
    if profile == "LSV":
        esw = _safe_float_or_none(obj_vals.get("electrochemical_stability_window_v"))
        jc = _safe_float_or_none(obj_vals.get("corrosion_current_jcorr_ma_cm2"))
        if esw is None:
            return None
        return round((max(0.0, esw) * 50.0) / (1.0 + max(0.0, jc or 0.0)), 3)
    return None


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
    obs_list: List[OptimizationObservation],
    profile: str,
) -> pd.DataFrame:
    """Build a typed DataFrame for Tab 3's editable Wet-Lab Campaign Ledger."""
    specs = _BO_PROFILE_COLUMN_SPECS.get(profile, _BO_PROFILE_COLUMN_SPECS["Zn||Zn"])
    col1_key, col1_lbl, _, col1_fb = specs[0]
    col2_key, col2_lbl, _, col2_fb = specs[1]

    if not obs_list:
        return pd.DataFrame({
            "sample_id": pd.Series(dtype="string"),
            "vial_id": pd.Series(dtype="string"),
            "iteration_round": pd.Series(dtype="int64"),
            "additive_conc_mM": pd.Series(dtype="float64"),
            "salt_conc_M": pd.Series(dtype="float64"),
            col1_lbl: pd.Series(dtype="float64"),
            col2_lbl: pd.Series(dtype="float64"),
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
            col1_lbl: _extract_profile_metric_value(obs, col1_key, col1_fb),
            col2_lbl: _extract_profile_metric_value(obs, col2_key, col2_fb),
            "status": _obs_to_ui_status(obs),
        })
    return pd.DataFrame(rows)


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
    """
    Build a validated OptimizationObservation from tabular fields, enforcing Cycle-1 short
    overpotential auto-masking and technique-adapted objective keys.
    Returns `(obs, overpotential_was_masked)`.
    """
    specs = _BO_PROFILE_COLUMN_SPECS.get(profile, _BO_PROFILE_COLUMN_SPECS["Zn||Zn"])
    col1_key = specs[0][0]
    col2_key = specs[1][0]

    st_norm = str(ui_status or "pending_cycling").strip().lower().replace(" ", "_").replace("-", "_")
    if st_norm in {"censored", "survivor", "right_censored"}:
        st_norm = "right_censored"
    elif st_norm in {"pending", "pending_cycling", ""}:
        st_norm = "pending_cycling"
    elif st_norm in {"short", "shorted", "dendritic_short", "short_circuit"}:
        st_norm = "shorted"
    elif st_norm == "soft_short":
        st_norm = "soft_short"
    elif st_norm in {"passivated", "passivation", "polarization_cut_off"}:
        st_norm = "passivated"
    elif st_norm in {"viable", "completed", "ok", "stable"}:
        st_norm = "viable"
    else:
        st_norm = "pending_cycling"

    v1 = _safe_float_or_none(obj1_val)
    v2 = _safe_float_or_none(obj2_val)
    was_masked = False

    objectives = dict(base_obs.objectives) if base_obs is not None else {}
    extra_metrics = dict(base_obs.extra_metrics) if base_obs is not None else {}

    obs_status: str = "pending_cycling"
    failure_mode: str = "none"
    is_viable: bool = False
    is_censored: bool = False
    censor_bound: Optional[float] = None

    if st_norm == "pending_cycling":
        obs_status = "pending_cycling"
        failure_mode = "none"
        is_viable = False
        is_censored = False
    elif st_norm == "viable":
        obs_status = "viable"
        failure_mode = "none"
        is_viable = (v1 is not None) or (v2 is not None)
        is_censored = False
    elif st_norm == "right_censored":
        obs_status = "censored"
        failure_mode = "none"
        is_viable = (v1 is not None) or (v2 is not None)
        is_censored = True
        if profile == "Zn||Zn" and v1 is not None and v1 >= 0.0:
            censor_bound = float(v1)
    elif st_norm in {"shorted", "soft_short", "passivated"}:
        obs_status = "passivated" if st_norm == "passivated" else "shorted"
        failure_mode = (
            "polarization_cut_off"
            if st_norm == "passivated"
            else ("soft_short" if st_norm == "soft_short" else "dendritic_short")
        )
        is_censored = False
        if profile == "Zn||Zn":
            # Auto-mask overpotential on Cycle-1 / instant failures (lifespan missing or <= 2.0 h)
            is_cycle1_fail = (v1 is None) or (v1 <= 2.0)
            if is_cycle1_fail:
                if v2 is not None:
                    was_masked = True
                v2 = None
                v1 = 0.0 if v1 is None else max(0.0, float(v1))
                is_viable = False
                extra_metrics["active_cycles"] = 0.0
            else:
                is_viable = True
        else:
            # Non-Zn||Zn short/passivation marks non-viable and masks instant-short nucleation η
            is_viable = False
            if profile == "Zn||Cu" and st_norm in {"shorted", "soft_short"} and (v1 is None or v1 <= 0.0):
                if v2 is not None:
                    was_masked = True
                v2 = None

    objectives[col1_key] = v1
    objectives[col2_key] = v2
    if profile == "EIS":
        # Keep raw ohm fallbacks synchronized when user edits ASR columns directly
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
        status=obs_status,  # type: ignore[arg-type]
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


def _editor_dataframe_to_ledger(
    df: pd.DataFrame,
    existing_obs: List[OptimizationObservation],
    profile: str,
) -> Tuple[List[OptimizationObservation], int]:
    """Convert edited Tab 3 st.data_editor DataFrame back into slim OptimizationObservations."""
    specs = _BO_PROFILE_COLUMN_SPECS.get(profile, _BO_PROFILE_COLUMN_SPECS["Zn||Zn"])
    col1_lbl = specs[0][1]
    col2_lbl = specs[1][1]

    by_sid = {o.sample_id.strip().lower(): o for o in existing_obs if o.sample_id}
    by_vid = {o.vial_id.strip().lower(): o for o in existing_obs if o.vial_id}

    parsed: List[OptimizationObservation] = []
    masked_count = 0

    for idx, row in df.iterrows():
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
        ui_st = str(row.get("status") or "pending_cycling").strip()

        obs, was_masked = _build_observation_from_row_fields(
            sample_id=sid,
            vial_id=raw_vid or (base.vial_id if base else None),
            iteration_round=rnd,
            additive_conc_mM=add_val,
            salt_conc_M=salt_val,
            obj1_val=row.get(col1_lbl),
            obj2_val=row.get(col2_lbl),
            ui_status=ui_st,
            profile=profile,
            base_obs=base,
        )
        if was_masked:
            masked_count += 1
        parsed.append(obs)

    return parsed, masked_count


def _import_lab_results_to_ledger(
    raw_bytes: bytes,
    filename: str,
    existing_obs: List[OptimizationObservation],
    profile: str,
) -> Tuple[List[OptimizationObservation], int, int]:
    """
    Parse a batch CSV or XLSX lab-results table and merge measurements into the BO Campaign Ledger.
    Matches rows by `sample_id` or `vial_id` (updating in place) and appends any new samples.
    """
    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        df_in = pd.read_csv(io.BytesIO(raw_bytes))
    elif ext in {".xlsx", ".xls"}:
        df_in = pd.read_excel(io.BytesIO(raw_bytes))
    else:
        raise ValueError(f"Unsupported lab-results format '{ext}'. Please upload .csv or .xlsx.")

    if df_in.empty:
        raise ValueError("Uploaded lab-results table contains zero rows.")

    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    norm_cols = {
        re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_"): c
        for c in df_in.columns
    }

    def _find_col(candidates: Sequence[str]) -> Optional[str]:
        for cand in candidates:
            key = re.sub(r"[^a-z0-9]+", "_", cand.strip().lower()).strip("_")
            if key in norm_cols:
                return norm_cols[key]
        return None

    c_sid = _find_col(["sample_id", "sample", "id"])
    c_vid = _find_col(["vial_id", "vial", "well", "coordinate"])
    c_rnd = _find_col(["iteration_round", "round", "batch"])
    c_add = _find_col(["additive_conc_mm", "additive_mm", "additive_conc", "conc_mm", "additive"])
    c_salt = _find_col(["salt_conc_m", "salt_m", "salt_conc", "salt"])
    c_status = _find_col(["status", "outcome", "cell_status", "result"])

    specs = _BO_PROFILE_COLUMN_SPECS.get(profile, _BO_PROFILE_COLUMN_SPECS["Zn||Zn"])
    alias_map: Dict[str, List[str]] = {
        "active_lifespan_hours": ["active_lifespan_hours", "active_lifespan_h", "lifespan_h", "lifespan_hours", "lifespan"],
        "mean_overpotential_mv": ["mean_overpotential_mv", "overpotential_mv", "overpotential", "eta_mv"],
        "average_ce_percent": ["average_ce_percent", "average_ce", "ce_percent", "ce"],
        "mean_nucleation_overpotential_mv": ["mean_nucleation_overpotential_mv", "nucleation_overpotential_mv", "nucleation_mv"],
        "capacity_retention_percent": ["capacity_retention_percent", "capacity_retention", "retention_percent", "retention"],
        "average_energy_efficiency_percent": ["average_energy_efficiency_percent", "energy_efficiency_percent", "energy_efficiency", "ee_percent"],
        "asr_rct_ohm_cm2": ["asr_rct_ohm_cm2", "rct_a", "charge_transfer_resistance_rct_ohm", "rct_ohm", "rct"],
        "asr_rs_ohm_cm2": ["asr_rs_ohm_cm2", "rs_a", "solution_resistance_rs_ohm", "rs_ohm", "rs"],
        "electrochemical_stability_window_v": ["electrochemical_stability_window_v", "esw_v", "esw"],
        "corrosion_current_jcorr_ma_cm2": ["corrosion_current_jcorr_ma_cm2", "j_corr_ma_cm2", "jcorr_ma_cm2", "jcorr"],
    }
    c_obj1 = _find_col([specs[0][0], specs[0][1], *alias_map.get(specs[0][0], [])])
    c_obj2 = _find_col([specs[1][0], specs[1][1], *alias_map.get(specs[1][0], [])])

    merged = [o.model_copy(deep=True) for o in existing_obs]
    idx_by_sid = {o.sample_id.strip().lower(): i for i, o in enumerate(merged) if o.sample_id}
    idx_by_vid = {o.vial_id.strip().lower(): i for i, o in enumerate(merged) if o.vial_id}

    imported_count = 0
    masked_count = 0

    for _, row in df_in.iterrows():
        sid_raw = str(row[c_sid]).strip() if c_sid and pd.notna(row[c_sid]) else ""
        vid_raw = str(row[c_vid]).strip() if c_vid and pd.notna(row[c_vid]) else ""
        match_idx = idx_by_sid.get(sid_raw.lower()) if sid_raw else None
        if match_idx is None and vid_raw:
            match_idx = idx_by_vid.get(vid_raw.lower())
        base = merged[match_idx] if match_idx is not None else None

        add_v = _safe_float_or_none(row[c_add]) if c_add else None
        salt_v = _safe_float_or_none(row[c_salt]) if c_salt else None
        if base is None and (add_v is None or salt_v is None):
            continue

        obj1_v = _safe_float_or_none(row[c_obj1]) if c_obj1 else None
        obj2_v = _safe_float_or_none(row[c_obj2]) if c_obj2 else None
        raw_st = str(row[c_status]).strip() if c_status and pd.notna(row[c_status]) else ""
        if not raw_st:
            raw_st = "viable" if (obj1_v is not None or obj2_v is not None) else "pending_cycling"

        rnd_v = _safe_float_or_none(row[c_rnd]) if c_rnd else None
        rnd_int = int(round(rnd_v)) if rnd_v is not None else (base.iteration_round if base else 0)
        sid_final = sid_raw or (base.sample_id if base else f"S{len(merged) + 1:02d}")
        vid_final = vid_raw or (base.vial_id if base else None)

        obs, was_masked = _build_observation_from_row_fields(
            sample_id=sid_final,
            vial_id=vid_final,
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
        if was_masked:
            masked_count += 1
        if match_idx is not None:
            merged[match_idx] = obs
        else:
            idx_by_sid[obs.sample_id.lower()] = len(merged)
            if obs.vial_id:
                idx_by_vid[obs.vial_id.lower()] = len(merged)
            merged.append(obs)
        imported_count += 1

    return merged, imported_count, masked_count


def _seed_pending_observations_from_schedule(
    plan: DoEPlan,
    schedule: DispensingSchedule,
) -> List[OptimizationObservation]:
    """Create 1-to-1 pending_cycling OptimizationObservations from a plan & OT-2 schedule."""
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
    """Build a cumulative DoEPlan spanning all formulations across Round 0..k without mutating inputs."""
    if not round_plans:
        return None
    if len(round_plans) == 1:
        return round_plans[0].model_copy(deep=True)
    base = round_plans[0]
    latest = round_plans[-1]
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
    """Build a cumulative DispensingSchedule spanning all vials across Round 0..k."""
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
    """Build FormulationConstraints aligned with active Round 0 stocks and sidebar hardware toggles."""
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
    observations: List[OptimizationObservation],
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
    bo_eng.tell(observations, seed=42)
    return bo_eng.predict_surface(grid_size=grid_size, strategy=strategy)


def _campaign_matches_active_plan(
    campaign_res: Optional[CampaignResult],
    anchor: ConcentrationAnchor,
    plan: DoEPlan,
    doe_method: str,
    num_doe_samples: int,
) -> bool:
    """
    Guard against Tab 3 split-brain display (A7-04): return True ONLY when `campaign_res`
    matches the active `(additive_name, target_salt, smiles, doe_method, num_samples)`.
    """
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


def _restore_wetlab_snapshot_to_session(
    source: Any,
    session_state: Any,
) -> WetLabCampaignSnapshot:
    """
    Restore a WetLabCampaignSnapshot via MAPOrchestrator.import_campaign_snapshot()
    into session state without touching workspace disk or losing multi-round history.
    """
    snap = MAPOrchestrator().import_campaign_snapshot(source)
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

    if salt in CANONICAL_ELECTROLYTE_PROFILES:
        session_state["selected_target_salt"] = salt
        session_state["sidebar_target_salt_select"] = salt
        session_state["step2_target_electrolyte_select"] = salt
    else:
        session_state["selected_target_salt"] = salt

    if snap.al_strategy in _AL_STRATEGY_OPTIONS:
        session_state["al_strategy_code"] = snap.al_strategy

    saved_prof = meta.get("bo_objective_profile")
    if saved_prof in _OBJECTIVE_PROFILE_OPTIONS:
        session_state["bo_objective_profile"] = saved_prof

    if snap.constraints is not None:
        session_state["bo_enforce_stock_balance"] = bool(snap.constraints.enforce_stock_balance)
        session_state["bo_enforce_min_pipette"] = bool(snap.constraints.enforce_min_pipette)

    round_plans = list(snap.round_plans or [])
    round_schedules = list(snap.round_schedules or [])

    if round_plans:
        base_method = str(round_plans[0].method or "lhs").strip().lower()
        if base_method in _DOE_METHOD_OPTIONS:
            session_state["doe_method"] = base_method
        r0_n = len(round_plans[0].formulations)
        if 3 <= r0_n <= 12:
            session_state["num_doe_samples"] = int(r0_n)
    if round_schedules:
        rf = round_schedules[-1].rack_format
        if rf in _RACK_FORMAT_OPTIONS:
            session_state["rack_format"] = rf
        session_state["total_vol_ul"] = float(round_schedules[-1].total_volume_per_vial_uL)

    merged_plan = _merge_round_plans(round_plans)
    merged_sched = _merge_round_schedules(round_schedules)
    if merged_plan is None or merged_sched is None:
        # Reconstruct Round 0 container from snapshot anchor if snapshot had observations only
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
        )
        round_plans = [merged_plan]
        round_schedules = [merged_sched]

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

    # Restore latest BO diagnostics and recompute 2D GP contour if available
    latest_diag: Optional[BODiagnostics] = None
    for p in reversed(round_plans):
        raw_d = (p.metadata or {}).get("bo_diagnostics")
        if isinstance(raw_d, dict):
            try:
                latest_diag = BODiagnostics.model_validate(raw_d)
                break
            except Exception:
                pass
    session_state["bo_last_diagnostics"] = latest_diag

    active_cons = snap.constraints or _build_tab3_active_constraints(
        plan=round_plans[0],
        schedule=merged_sched,
        enforce_stock_balance=bool(session_state.get("bo_enforce_stock_balance", True)),
        enforce_min_pipette=bool(session_state.get("bo_enforce_min_pipette", True)),
    )
    if restored_obs:
        try:
            surf = _compute_wetlab_bo_surface(
                observations=restored_obs,
                constraints=active_cons,
                profile=str(session_state.get("bo_objective_profile", "Zn||Zn")),
                strategy=str(session_state.get("al_strategy_code", "balanced")),
                grid_size=36,
            )
            session_state["bo_last_surface_data"] = {
                "context": (anc.additive_name.strip().lower(), salt),
                "surface_data": surf,
                "constraints": active_cons,
                "strategy": str(session_state.get("al_strategy_code", "balanced")),
                "profile": str(session_state.get("bo_objective_profile", "Zn||Zn")),
            }
        except Exception:
            session_state["bo_last_surface_data"] = None
    else:
        session_state["bo_last_surface_data"] = None

    # Stamp freshness signature so the immediate rerun preserves restored multi-round plans
    session_state["_custom_tab3_plan_sig"] = (
        anc.additive_name,
        anc.smiles or "",
        round(float(session_state["published_conc_input"]), 6),
        str(session_state["parent_electrolyte_input"]).strip(),
        str(session_state["selected_target_salt"]),
        str(session_state.get("doe_method", "lhs")).lower(),
        int(session_state.get("num_doe_samples", DEFAULT_DOE_SAMPLES)),
        str(session_state.get("rack_format", "24-vial rack")),
        round(float(session_state.get("total_vol_ul", 2000.0)), 3),
        bool(session_state.get("bo_enforce_stock_balance", True)),
        bool(session_state.get("bo_enforce_min_pipette", True)),
    )
    return snap


def _render_tab3_ot2_dispensing_section(
    *,
    plan: DoEPlan,
    schedule: DispensingSchedule,
    anchor: ConcentrationAnchor,
    selected_target_salt: str,
    campaign_res: Optional[CampaignResult],
    campaign_matches_plan: bool,
    bo_ledger: List[OptimizationObservation],
    bo_round_schedules: List[DispensingSchedule],
) -> None:
    """
    Render the unified Opentrons OT-2 Dispensing Schedule table, Rack Coordinate Heatmap,
    Liquid Handling Parameters, and Solubility/Unit/Feasibility alerts in BOTH Demo & Custom Mode.
    """
    # Map vial_id -> (sample_id, iteration_round) across multi-round campaigns or wet-lab schedules
    vial_meta: Dict[str, Tuple[str, int]] = {}
    for s_hist in bo_round_schedules or []:
        r_idx = int(getattr(s_hist, "iteration_round", 0))
        for v_h in s_hist.vials:
            vial_meta[v_h.vial_id] = (v_h.sample_id or v_h.vial_id, r_idx)
    for obs in bo_ledger or []:
        if obs.vial_id:
            vial_meta[obs.vial_id] = (obs.sample_id, int(obs.iteration_round))
    if campaign_matches_plan and campaign_res and campaign_res.cell_results:
        for c in campaign_res.cell_results:
            vial_meta[c.vial_id] = (c.sample_id, int(getattr(c, "iteration_round", 0)))

    # Prominent Unit-Conversion, Co-Solvent/Solid-Dosing, and Infeasible-Vial Alerts
    if getattr(anchor, "unit_conversion_warning", None):
        st.warning(f"⚠️ **Concentration Unit Alert:** {anchor.unit_conversion_warning}")

    if getattr(schedule, "requires_cosolvent_or_solid_dosing", False):
        st.error(
            f"🧪 **Co-Solvent or Solid Micro-Dosing Required:** Required additive stock "
            f"({schedule.additive_stock_conc_mM:g} mM) exceeds the aqueous Delaney ESOL saturation "
            f"limit for {anchor.additive_name}. Prepare a water-miscible co-solvent stock or use direct solid dosing."
        )

    infeasible_vials = [v for v in schedule.vials if not getattr(v, "is_feasible", True)]
    if infeasible_vials:
        bad_ids = ", ".join(
            f"{v.vial_id} ({v.sample_id or v.vial_id})" for v in infeasible_vials
        )
        st.error(
            f"🚫 **Infeasible OT-2 Volumetric Balance ({len(infeasible_vials)} vial(s)):** "
            f"{bad_ids} require stock volumes exceeding {schedule.total_volume_per_vial_uL:g} µL "
            f"(dispense volumes zeroed to prevent overflow). Increase stock concentration or enable "
            f"'Lock Stock Bottles (Volume Balance)' in the sidebar."
        )

    st.markdown(
        f'<div class="section-title">{escape_html(tr("sec_ot2_protocol"))}</div>',
        unsafe_allow_html=True,
    )
    vial_records: List[Dict[str, Any]] = []
    for idx, v in enumerate(schedule.vials):
        fp = plan.formulations[idx] if idx < len(plan.formulations) else None
        s_id, r_num = vial_meta.get(
            v.vial_id,
            (
                v.sample_id or (fp.sample_id if fp is not None else v.vial_id),
                int(getattr(schedule, "iteration_round", 0)),
            ),
        )
        vial_records.append({
            "Sample ID": s_id,
            "Vial": v.vial_id,
            "Round": f"R{r_num}",
            "Row/Col": f"{v.row}{v.col}",
            "Additive (mM)": round(float(v.additive_conc_mM), 3),
            "Salt (M)": round(float(v.salt_conc_M), 3),
            "Additive Stock (µL)": round(float(v.additive_stock_uL), 2),
            "Salt Stock (µL)": round(float(v.salt_stock_uL), 2),
            "Water Diluent (µL)": round(float(v.water_uL), 2),
            "Asp / Disp (µL/s)": f"{v.aspiration_rate_ul_s:.0f} / {v.dispense_rate_ul_s:.0f}",
            "Feasible": "✅ Yes" if getattr(v, "is_feasible", True) else "❌ Infeasible",
            "Warnings": len(v.warnings),
        })

    sched_h = max(175, min(380, 42 + len(vial_records) * 35))
    st.dataframe(
        pd.DataFrame(vial_records),
        hide_index=True,
        width="stretch",
        height=sched_h,
        alt=(
            f"Opentrons OT-2 robotic dispensing schedule for {anchor.additive_name} in "
            f"{selected_target_salt} showing sample-to-vial coordinates, stock volumes, and feasibility status"
        ),
    )

    # Interactive Opentrons OT-2 24-vial rack / 96-well plate layout heatmap
    st.markdown(
        f'<div class="section-title">{escape_html(tr("sec_deck_layout"))}</div>',
        unsafe_allow_html=True,
    )
    if schedule.rack_format == "24-vial rack":
        grid_rows = ["A", "B", "C", "D"]
        grid_cols = [1, 2, 3, 4, 5, 6]
    else:
        grid_rows = ["A", "B", "C", "D", "E", "F", "G", "H"]
        grid_cols = list(range(1, 13))

    vial_map = {(v.row, v.col): v for v in schedule.vials}
    z_vals: List[List[float]] = []
    text_vals: List[List[str]] = []
    custom_vals: List[List[List[Any]]] = []

    for r in grid_rows:
        z_row: List[float] = []
        t_row: List[str] = []
        c_row: List[List[Any]] = []
        for c in grid_cols:
            if (r, c) in vial_map:
                v = vial_map[(r, c)]
                s_id, r_num = vial_meta.get(
                    v.vial_id,
                    (v.sample_id or v.vial_id, int(getattr(schedule, "iteration_round", 0))),
                )
                feas_tag = "" if getattr(v, "is_feasible", True) else "<br>⚠ INFEAS"
                z_row.append(float(v.additive_stock_uL))
                t_row.append(
                    f"<b>{escape_html(v.vial_id)}</b> ({escape_html(s_id)})<br>"
                    f"R{r_num} • <b>{v.additive_stock_uL:.0f} µL</b>{feas_tag}"
                )
                c_row.append([
                    escape_html(v.vial_id),
                    escape_html(s_id),
                    f"Round {r_num}",
                    float(v.additive_conc_mM),
                    float(v.salt_conc_M),
                    float(v.additive_stock_uL),
                    float(v.salt_stock_uL),
                    float(v.water_uL),
                    float(v.aspiration_rate_ul_s),
                    float(v.dispense_rate_ul_s),
                    escape_html("; ".join(v.warnings)) if v.warnings else "None",
                ])
            else:
                z_row.append(0.0)
                t_row.append("—")
                c_row.append([
                    "Unassigned",
                    "-",
                    "Unassigned",
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    float(schedule.default_aspiration_rate_ul_s),
                    float(schedule.default_dispense_rate_ul_s),
                    "None",
                ])
        z_vals.append(z_row)
        text_vals.append(t_row)
        custom_vals.append(c_row)

    heatmap_font_size = 12 if len(grid_cols) <= 6 else 9
    fig_heatmap = go.Figure(data=go.Heatmap(
        z=z_vals,
        x=[f"Col {c}" for c in grid_cols],
        y=grid_rows,
        text=text_vals,
        texttemplate="%{text}",
        textfont={"size": heatmap_font_size, "family": "system-ui, -apple-system, sans-serif"},
        colorscale="Tealgrn",
        hoverongaps=False,
        customdata=custom_vals,
        hovertemplate=(
            "<b>Vial %{customdata[0]} (%{y}%{x})</b><br>"
            "Sample ID: %{customdata[1]} (%{customdata[2]})<br>"
            "Additive Conc: %{customdata[3]:.2f} mM<br>"
            "Salt Conc: %{customdata[4]:.2f} M<br>"
            "Additive Stock: %{customdata[5]:.1f} µL<br>"
            "Salt Stock: %{customdata[6]:.1f} µL<br>"
            "Diluent Water: %{customdata[7]:.1f} µL<br>"
            "Aspiration Rate: %{customdata[8]:.1f} µL/s<br>"
            "Dispense Rate: %{customdata[9]:.1f} µL/s<br>"
            "Warnings: %{customdata[10]}<extra></extra>"
        ),
        colorbar=dict(title="Additive Stock (µL)"),
    ))
    fig_heatmap.update_layout(
        title=dict(
            text=(
                f"<b>OT-2 Deck Coordinate Layout ({escape_html(schedule.rack_format)} — "
                f"Slot {schedule.ot2_deck_slot})</b><br><sup>Multi-Round Continuity ({len(schedule.vials)} Assigned Wells)</sup>"
            ),
            x=0.5,
            xanchor="center",
            font=dict(size=14),
        ),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(size=12),
            title=dict(text="Row", font=dict(size=13)),
            automargin=True,
        ),
        xaxis=dict(
            tickfont=dict(size=12),
            title=dict(text="Column", font=dict(size=13)),
            automargin=True,
        ),
        height=390 if len(grid_rows) == 4 else 530,
        margin=dict(l=45, r=25, t=65, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(
        fig_heatmap,
        width="stretch",
        alt=(
            f"Opentrons OT-2 {schedule.rack_format} deck coordinate heatmap showing additive stock volumes "
            f"across {len(schedule.vials)} assigned wells for {anchor.additive_name}"
        ),
    )

    # Liquid Handling Automation Callouts & Viscosity Adaptation
    st.markdown(
        f'<div class="section-title">{escape_html(tr("sec_liquid_handling"))}</div>',
        unsafe_allow_html=True,
    )
    c_rob1, c_rob2, c_rob3, c_rob4 = st.columns(4)
    with c_rob1:
        st.metric("OT-2 Deck Slot", f"Slot {schedule.ot2_deck_slot}")
    with c_rob2:
        st.metric("Aspiration Rate", f"{schedule.default_aspiration_rate_ul_s:.1f} µL/s")
    with c_rob3:
        st.metric("Dispense Rate", f"{schedule.default_dispense_rate_ul_s:.1f} µL/s")
    with c_rob4:
        is_visc = (
            schedule.default_aspiration_rate_ul_s < 40.0
            or selected_target_salt in ("ZnCl2", "Zn(TFSI)2")
        )
        st.metric("Viscosity Throttle", "50% Slow Rate (25 µL/s)" if is_visc else "Standard (50 µL/s)")

    if is_visc:
        st.info(tr("viscosity_throttle_info"))

    if schedule.warnings:
        for w in schedule.warnings:
            st.warning(f"⚠️ {w}")
    elif not infeasible_vials and not getattr(schedule, "requires_cosolvent_or_solid_dosing", False):
        st.success(tr("pipetting_success"))


@st.fragment
def _render_tab3_wetlab_bo_studio() -> None:
    """
    Isolated @st.fragment Wet-Lab Campaign Ledger & Bayesian Optimization Ask/Tell Studio:
    - Editable st.data_editor backed by st.session_state["bo_campaign_ledger"]
    - Technique-adapted objective columns (bo_objective_profile) & 6 status values
    - Auto-masking Cycle-1 short overpotentials
    - Batch CSV/XLSX lab-results import & Save/Load Campaign Snapshot (.json)
    - "Suggest Next Batch (BO)" wired to MAPOrchestrator.suggest_next_batch(...)
      respecting stock-balance + 5 uL pipette guardrails, overlaying 2D GP/acquisition
      contour, displaying per-candidate μ ± σ & P(viable) rationale, and appending Round k
      vials to free OT-2 coordinates.
    """
    ss = st.session_state
    plan: Optional[DoEPlan] = ss.get("custom_formulation_plan") or ss.get("extracted_formulation_plan")
    schedule: Optional[DispensingSchedule] = ss.get("custom_dispensing_schedule") or ss.get("extracted_dispensing_schedule")
    if plan is None or schedule is None or plan.anchor is None:
        return

    anchor = plan.anchor
    selected_target_salt = str(ss.get("selected_target_salt", anchor.target_electrolyte_salt))
    bo_objective_profile = str(ss.get("bo_objective_profile", "Zn||Zn"))
    al_strategy_code = str(ss.get("al_strategy_code", "balanced"))
    bo_batch_size = int(ss.get("bo_batch_size", 2))
    bo_enforce_stock_balance = bool(ss.get("bo_enforce_stock_balance", True))
    bo_enforce_min_pipette = bool(ss.get("bo_enforce_min_pipette", True))

    round_plans: List[DoEPlan] = list(ss.get("bo_round_plans") or [plan])
    round_schedules: List[DispensingSchedule] = list(ss.get("bo_round_schedules") or [schedule])
    base_plan = round_plans[0]
    active_constraints = _build_tab3_active_constraints(
        plan=base_plan,
        schedule=schedule,
        enforce_stock_balance=bo_enforce_stock_balance,
        enforce_min_pipette=bo_enforce_min_pipette,
    )

    with st.container(border=True):
        st.markdown(
            f'<div class="section-title" style="margin-top: 0;">{escape_html(tr("tab3_ledger_title"))}</div>',
            unsafe_allow_html=True,
        )
        st.caption(tr("tab3_ledger_desc"))

        # Sync immutable base_df ONLY on external ledger mutations (eliminates st.data_editor double-input loop)
        ledger_obs = _coerce_ledger_observations(ss.get("bo_campaign_ledger", []))
        if not ledger_obs:
            ledger_obs = _seed_pending_observations_from_schedule(plan, schedule)
            ss["bo_campaign_ledger"] = ledger_obs

        cur_digest = _ledger_digest(ledger_obs)
        if (
            ss.get("_bo_ledger_base_df") is None
            or ss.get("_bo_ledger_base_profile") != bo_objective_profile
            or cur_digest != ss.get("_bo_ledger_last_synced_digest")
        ):
            ss["_bo_ledger_base_df"] = _ledger_to_editor_dataframe(ledger_obs, bo_objective_profile)
            ss["_bo_ledger_base_profile"] = bo_objective_profile
            ss["_bo_ledger_editor_version"] = int(ss.get("_bo_ledger_editor_version", 0)) + 1
            ss["_bo_ledger_last_synced_digest"] = cur_digest

        editor_ver = int(ss.get("_bo_ledger_editor_version", 0))
        col_specs = _BO_PROFILE_COLUMN_SPECS.get(bo_objective_profile, _BO_PROFILE_COLUMN_SPECS["Zn||Zn"])
        col1_key, col1_lbl, col1_fmt, _ = col_specs[0]
        col2_key, col2_lbl, col2_fmt, _ = col_specs[1]

        editor_col_config = {
            "sample_id": st.column_config.TextColumn("Sample ID", width="small"),
            "vial_id": st.column_config.TextColumn("Vial", width="small"),
            "iteration_round": st.column_config.NumberColumn("Round", min_value=0, step=1, format="%d"),
            "additive_conc_mM": st.column_config.NumberColumn(
                f"{anchor.additive_name} (mM)", min_value=0.0, format="%.3f"
            ),
            "salt_conc_M": st.column_config.NumberColumn(
                f"{format_chem_formula(selected_target_salt)} (M)", min_value=0.0, format="%.3f"
            ),
            col1_lbl: st.column_config.NumberColumn(col1_lbl, format=col1_fmt),
            col2_lbl: st.column_config.NumberColumn(col2_lbl, format=col2_fmt),
            "status": st.column_config.SelectboxColumn(
                "Status",
                options=_BO_LEDGER_STATUS_CHOICES,
                required=True,
                help=(
                    "Cell outcome: pending_cycling, viable, shorted (Cycle-1 shorts auto-mask overpotential), "
                    "soft_short, passivated, or right_censored (survivor L ≥ T_max)."
                ),
            ),
        }

        edited_df = st.data_editor(
            ss["_bo_ledger_base_df"],
            key=f"bo_ledger_editor_v{editor_ver}_{bo_objective_profile}",
            num_rows="dynamic",
            column_config=editor_col_config,
            hide_index=True,
            width="stretch",
            alt=(
                f"Editable wet-lab Bayesian Optimization campaign ledger for {anchor.additive_name} "
                f"in {selected_target_salt} using the {bo_objective_profile} objective profile"
            ),
        )

        synced_obs, masked_count = _editor_dataframe_to_ledger(
            edited_df, ledger_obs, bo_objective_profile
        )
        ss["bo_campaign_ledger"] = synced_obs
        ss["_bo_ledger_last_synced_digest"] = _ledger_digest(synced_obs)

        # Compute live ledger KPIs
        evaluated_obs = [o for o in synced_obs if o.status != "pending_cycling"]
        viable_obs = [o for o in evaluated_obs if o.is_viable]
        censored_obs = [o for o in evaluated_obs if o.is_censored]
        failed_obs = [o for o in evaluated_obs if not o.is_viable]
        max_wells = RACK_MAX_WELLS.get(schedule.rack_format, 24)
        free_wells = max(0, max_wells - len(schedule.vials))

        c_k1, c_k2, c_k3, c_k4 = st.columns(4)
        with c_k1:
            st.metric("Observed / Total", f"{len(evaluated_obs)} / {len(synced_obs)}")
        with c_k2:
            st.metric(
                "Viable Cells",
                str(len(viable_obs)),
                delta=f"{len(censored_obs)} right-censored" if censored_obs else None,
            )
        with c_k3:
            st.metric("Shorted / Failed", str(len(failed_obs)))
        with c_k4:
            st.metric(
                "Free OT-2 Wells",
                f"{free_wells} / {max_wells}",
                delta=schedule.rack_format,
                delta_color="off",
            )

        has_masked_cycle1 = masked_count > 0 or any(
            (not o.is_viable)
            and o.status in ("shorted", "passivated")
            and o.objectives.get("mean_overpotential_mv") is None
            for o in evaluated_obs
        )
        if has_masked_cycle1:
            st.warning(f"⚠️ {tr('tab4_cycle1_short_masked_note')}")

        if len(viable_obs) < 3:
            st.info(tr("tab3_cold_start_notice", viable=len(viable_obs), needed=3))

        # Primary Action Bar: Suggest Next Batch (BO) & Save Campaign Snapshot (.json)
        snapshot_payload = MAPOrchestrator().export_campaign_snapshot(
            anchor=base_plan.anchor,
            observations=synced_obs,
            constraints=active_constraints,
            round_plans=round_plans,
            round_schedules=round_schedules,
            target_salt=selected_target_salt,
            objectives=get_default_objectives(bo_objective_profile),
            al_strategy=al_strategy_code,
            metadata={
                "bo_objective_profile": bo_objective_profile,
                "doe_method": str(ss.get("doe_method", "lhs")),
                "num_doe_samples": int(ss.get("num_doe_samples", DEFAULT_DOE_SAMPLES)),
                "bo_batch_size": bo_batch_size,
                "rack_format": schedule.rack_format,
                "total_vol_ul": float(schedule.total_volume_per_vial_uL),
            },
        )
        snapshot_json_str = json.dumps(snapshot_payload, indent=2)
        safe_snap_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", anchor.additive_name).strip("_") or "campaign"

        col_act1, col_act2 = st.columns([1.45, 1.0], vertical_alignment="center")
        with col_act1:
            suggest_clicked = st.button(
                tr("tab3_btn_suggest_next_batch"),
                key="tab3_btn_suggest_next_batch",
                type="primary",
                width="stretch",
                help=tr("tab3_btn_suggest_next_batch_help"),
            )
        with col_act2:
            st.download_button(
                f"💾 {tr('tab3_btn_save_snapshot')}",
                data=snapshot_json_str,
                file_name=f"zib_bo_snapshot_{safe_snap_slug}.json",
                mime="application/json",
                key="tab3_btn_save_campaign_snapshot",
                width="stretch",
            )

        if suggest_clicked:
            if free_wells <= 0:
                st.error(
                    f"OT-2 deck capacity reached ({len(schedule.vials)}/{max_wells} wells used in "
                    f"{schedule.rack_format}). Switch to '96-well plate' or start a new formulation round."
                )
            else:
                eff_q = min(bo_batch_size, free_wells)
                next_round = max(
                    [int(getattr(p, "iteration_round", 0)) for p in round_plans]
                    + [int(o.iteration_round) for o in synced_obs],
                    default=0,
                ) + 1
                try:
                    orch = MAPOrchestrator()
                    next_plan, next_sched, bo_diag = orch.suggest_next_batch(
                        anchor=base_plan.anchor,
                        observations=synced_obs,
                        constraints=active_constraints,
                        batch_size=eff_q,
                        al_strategy=al_strategy_code,
                        existing_vials=list(schedule.vials),
                        iteration_round=next_round,
                        seed=42 + next_round * 17,
                        rack_format=schedule.rack_format,
                        total_volume_uL=float(schedule.total_volume_per_vial_uL),
                        additive_stock_conc_mM=active_constraints.additive_stock_conc_mM,
                        salt_stock_conc_M=active_constraints.salt_stock_conc_M,
                        deck_slot=schedule.ot2_deck_slot,
                        objectives=get_default_objectives(bo_objective_profile),
                        min_pipette_uL=active_constraints.min_pipette_uL,
                    )

                    new_round_plans = list(round_plans) + [next_plan]
                    new_round_schedules = list(round_schedules) + [next_sched]
                    merged_plan = _merge_round_plans(new_round_plans)
                    merged_sched = _merge_round_schedules(new_round_schedules)

                    # Append new pending vials to campaign ledger with 1-to-1 sample_id -> vial_id mapping
                    new_pending = _seed_pending_observations_from_schedule(next_plan, next_sched)
                    existing_sids = {o.sample_id for o in synced_obs}
                    updated_ledger = list(synced_obs) + [
                        p_obs for p_obs in new_pending if p_obs.sample_id not in existing_sids
                    ]

                    surf_data = _compute_wetlab_bo_surface(
                        observations=synced_obs,
                        constraints=active_constraints,
                        profile=bo_objective_profile,
                        strategy=al_strategy_code,
                        grid_size=36,
                    )

                    ss["bo_round_plans"] = new_round_plans
                    ss["bo_round_schedules"] = new_round_schedules
                    ss["custom_formulation_plan"] = merged_plan
                    ss["custom_dispensing_schedule"] = merged_sched
                    ss["extracted_formulation_plan"] = merged_plan
                    ss["extracted_dispensing_schedule"] = merged_sched
                    ss["bo_campaign_ledger"] = updated_ledger
                    ss["_bo_ledger_last_synced_digest"] = None
                    ss["bo_last_diagnostics"] = bo_diag
                    ss["bo_last_surface_data"] = {
                        "context": (anchor.additive_name.strip().lower(), selected_target_salt),
                        "surface_data": surf_data,
                        "constraints": active_constraints,
                        "strategy": al_strategy_code,
                        "profile": bo_objective_profile,
                    }
                    st.toast(
                        f"Round {next_round}: proposed {len(next_sched.vials)} feasible formulation(s) "
                        f"on OT-2 vials {', '.join(v.vial_id for v in next_sched.vials)}.",
                        icon="🧠",
                    )
                    st.rerun(scope="app")
                except Exception as bo_exc:
                    logger.exception("Wet-lab suggest_next_batch failed")
                    st.error(f"Bayesian Optimization proposal failed: {bo_exc}")

        # Batch CSV/XLSX Lab-Results Import & Load Campaign Snapshot (.json)
        col_imp, col_snap = st.columns(2, vertical_alignment="top")
        with col_imp:
            res_ver = int(ss.get("_bo_results_upload_ver", 0))
            up_results = st.file_uploader(
                tr("tab3_import_results_label"),
                type=["csv", "xlsx"],
                key=f"tab3_ledger_results_upload_{res_ver}",
                help=tr("tab3_import_results_help"),
            )
            if up_results is not None:
                if st.button(
                    "📥 Import Lab Results into Ledger",
                    key=f"btn_tab3_import_results_{res_ver}",
                    width="stretch",
                ):
                    try:
                        updated_obs, imp_n, imp_masked = _import_lab_results_to_ledger(
                            raw_bytes=up_results.getvalue(),
                            filename=up_results.name,
                            existing_obs=synced_obs,
                            profile=bo_objective_profile,
                        )
                        ss["bo_campaign_ledger"] = updated_obs
                        ss["_bo_ledger_last_synced_digest"] = None
                        ss["_bo_results_upload_ver"] = res_ver + 1
                        msg = f"Imported {imp_n} lab result row(s) from {up_results.name}."
                        if imp_masked > 0:
                            msg += f" ({imp_masked} Cycle-1 short overpotential masked)"
                        st.toast(msg, icon="📊")
                        st.rerun()
                    except Exception as imp_exc:
                        st.error(f"Failed to import lab results: {imp_exc}")

        with col_snap:
            snap_ver = int(ss.get("_bo_snapshot_upload_ver", 0))
            up_snap = st.file_uploader(
                tr("tab3_load_snapshot_label"),
                type=["json"],
                key=f"tab3_load_snapshot_upload_{snap_ver}",
                help=tr("tab3_load_snapshot_help"),
            )
            if up_snap is not None:
                if st.button(
                    "📂 Restore Campaign Snapshot",
                    key=f"btn_tab3_restore_snapshot_{snap_ver}",
                    width="stretch",
                ):
                    try:
                        raw_txt = up_snap.getvalue().decode("utf-8")
                        restored_snap = _restore_wetlab_snapshot_to_session(raw_txt, ss)
                        ss["_bo_snapshot_upload_ver"] = snap_ver + 1
                        st.toast(
                            tr("tab3_snapshot_loaded_toast", count=len(restored_snap.observations)),
                            icon="📂",
                        )
                        st.rerun(scope="app")
                    except Exception as snap_exc:
                        st.error(f"Invalid Campaign Snapshot JSON: {snap_exc}")

        # Display Latest Proposed Batch Rationale (predicted μ ± σ & P(viable)) + 2D GP/Acquisition Contour
        last_diag: Optional[BODiagnostics] = ss.get("bo_last_diagnostics")
        last_surf_pack = ss.get("bo_last_surface_data")
        cur_ctx = (anchor.additive_name.strip().lower(), selected_target_salt)
        surf_matches = isinstance(last_surf_pack, dict) and last_surf_pack.get("context") == cur_ctx

        if last_diag is not None and surf_matches:
            st.markdown("---")
            st.markdown(f"**{escape_html(tr('tab3_bo_suggestions_title'))}** (Round {last_diag.iteration_round})")

            if last_diag.is_cold_start:
                st.info(
                    tr("tab3_cold_start_notice", viable=last_diag.n_observations_viable, needed=3)
                )

            if last_diag.candidates:
                vial_by_sid = {v.sample_id: v.vial_id for v in schedule.vials if v.sample_id}
                cand_rows: List[Dict[str, Any]] = []
                for cand in last_diag.candidates:
                    row_d: Dict[str, Any] = {
                        "Sample ID": cand.sample_id,
                        "Vial": vial_by_sid.get(cand.sample_id, "—"),
                        "Additive (mM)": round(float(cand.additive_conc_mM), 3),
                        "Salt (M)": round(float(cand.salt_conc_M), 3),
                    }
                    for ok_key, ok_lbl, _, _ in col_specs:
                        pm = cand.predicted_means.get(ok_key)
                        ps = cand.predicted_stds.get(ok_key)
                        if pm is not None and ps is not None:
                            row_d[f"Pred {ok_lbl}"] = f"{float(pm):.2f} ± {float(ps):.2f}"
                        elif pm is not None:
                            row_d[f"Pred {ok_lbl}"] = f"{float(pm):.2f}"
                        else:
                            row_d[f"Pred {ok_lbl}"] = "Cold-start (Sobol)"
                    row_d["P(viable)"] = f"{float(cand.viability_probability):.1%}"
                    row_d["Acquisition"] = round(float(cand.acquisition_value), 4)
                    row_d["Rationale"] = cand.rationale or cand.acquisition_name
                    cand_rows.append(row_d)

                st.dataframe(
                    pd.DataFrame(cand_rows),
                    hide_index=True,
                    width="stretch",
                    alt=(
                        f"Proposed Round {last_diag.iteration_round} Bayesian Optimization candidates "
                        f"with predicted posterior mean, uncertainty, viability probability, and rationale"
                    ),
                )

            # Interactive 2D GP / Acquisition Contour Overlay (isolated inside @st.fragment)
            if bo_objective_profile == "Zn||Zn":
                layer_opts = ["acquisition", "lifespan_mu", "lifespan_sigma", "overpotential_mu", "p_viable"]
                layer_lbls = {
                    "acquisition": tr("bo_layer_acquisition"),
                    "lifespan_mu": tr("bo_layer_lifespan_mu"),
                    "lifespan_sigma": tr("bo_layer_lifespan_sigma"),
                    "overpotential_mu": tr("bo_layer_overpotential_mu"),
                    "p_viable": tr("bo_layer_p_viable"),
                }
            else:
                layer_opts = ["acquisition", f"mu:{col1_key}", f"sigma:{col1_key}", f"mu:{col2_key}", "p_viable"]
                layer_lbls = {
                    "acquisition": tr("bo_layer_acquisition"),
                    f"mu:{col1_key}": f"μ({col1_lbl})",
                    f"sigma:{col1_key}": f"σ({col1_lbl})",
                    f"mu:{col2_key}": f"μ({col2_lbl})",
                    "p_viable": tr("bo_layer_p_viable"),
                }

            sel_layer_w = st.segmented_control(
                tr("bo_surface_layer_label"),
                options=layer_opts,
                default="acquisition",
                required=True,
                format_func=lambda k: layer_lbls.get(k, k),
                key=f"tab3_bo_surface_layer_{bo_objective_profile}",
            )
            active_layer = sel_layer_w if sel_layer_w in layer_opts else "acquisition"

            fig_wetlab_bo = create_bo_surface_figure(
                surface_data=last_surf_pack.get("surface_data"),
                observations=synced_obs,
                next_batch=last_diag.candidates,
                constraints=last_surf_pack.get("constraints") or active_constraints,
                layer=active_layer,
                title=(
                    f"{layer_lbls.get(active_layer, active_layer)} — "
                    f"{anchor.additive_name} in {format_chem_formula(selected_target_salt)}"
                ),
                height=440,
            )
            st.plotly_chart(
                fig_wetlab_bo,
                width="stretch",
                alt=(
                    f"2D Gaussian Process {layer_lbls.get(active_layer, active_layer)} contour for "
                    f"{anchor.additive_name} in {selected_target_salt} showing feasible stock-pipette polytope, "
                    f"recorded wet-lab cells, and proposed Round {last_diag.iteration_round} batch"
                ),
            )


init_session_state()


# -----------------------------------------------------------------------------
# Sidebar: Configuration, Automation Parameters & Project Credits
# -----------------------------------------------------------------------------
with st.sidebar:
    # Responsive Vector Logo (cached; renders crisp vector in both light and dark mode)
    logo_svg_file = Path(__file__).resolve().parent / "assets" / "logo.svg"
    logo_png_file = Path(__file__).resolve().parent / "assets" / "logo.png"
    svg_clean = _load_sidebar_logo_svg(str(logo_svg_file))
    if svg_clean:
        st.markdown(f'<div class="sidebar-logo-container">{svg_clean}</div>', unsafe_allow_html=True)
    elif logo_png_file.exists():
        st.image(str(logo_png_file), width="stretch", alt="ZIB MAP platform logo")
    else:
        st.markdown("## ⚡ **ZIB · MAP**")

    # Language Switcher (Native English, French, Chinese)
    lang_options = ["en", "fr", "zh"]
    lang_names = {
        "en": "English",
        "fr": "Français (French)",
        "zh": "中文 (Chinese)",
    }
    selected_lang = st.selectbox(
        "🌐 Language / Langue / 语言",
        lang_options,
        format_func=lambda x: lang_names.get(x, x),
        key="app_language",
        help="Select platform interface language (English, Français, 中文). Chemical formulas and scientific terms remain standard.",
    )
    cur_lang = selected_lang
    prev_rendered_lang = st.session_state.get("_last_rendered_app_language")
    lang_changed = (prev_rendered_lang is not None and prev_rendered_lang != cur_lang)
    st.session_state["_last_rendered_app_language"] = cur_lang
    st.session_state["_lang_changed_this_run"] = lang_changed
    if lang_changed:
        for _loc_wkey in (
            "app_operating_mode",
            "lit_search_sort_select",
            "lit_search_limit_select",
            "step2_target_electrolyte_select",
            "sidebar_target_salt_select",
            "step3_technique_selector",
            "step3_view_mode_radio",
            "cv_cyc_filter",
            "step2_tier1_additive_dropdown",
            "step2_tier1_bottom_dropdown",
            "tab2_suggested_additives_dropdown",
            "step2_tier2_bottom_dropdown",
            "upload_mode_radio_t1",
            "upload_mode_radio_t1_empty",
        ):
            if _loc_wkey in st.session_state:
                st.session_state[_loc_wkey] = st.session_state[_loc_wkey]

    st.markdown(f"### **{tr('sidebar_control_center')}**")
    st.caption(tr("sidebar_caption"))

    st.markdown("---")
    st.markdown(f"#### **{tr('sidebar_exp_setup')}**")

    mode_options = ["demo", "custom"]
    mode_labels = {
        "demo": tr("mode_demo"),
        "custom": tr("mode_custom"),
    }
    app_mode_key = st.radio(
        tr("sidebar_operating_mode"),
        mode_options,
        format_func=lambda x: mode_labels.get(x, x),
        help=tr("mode_demo_help"),
        key="app_operating_mode",
    )
    _sync_mode_namespaces()
    is_demo = (app_mode_key == "demo")

    # Shared Target Electrolyte Salt (synchronized bidirectionally with Tab 3)
    salt_options = list(CANONICAL_ELECTROLYTE_PROFILES.keys())
    if st.session_state.get("sidebar_target_salt_select") != st.session_state["selected_target_salt"]:
        st.session_state["sidebar_target_salt_select"] = st.session_state["selected_target_salt"]
    selected_target_salt = st.selectbox(
        tr("target_electrolyte"),
        salt_options,
        format_func=lambda s: SALT_DISPLAY_MAPS.get(cur_lang, SALT_DISPLAY_MAP).get(s, format_chem_formula(s)),
        help=tr("target_electrolyte_help"),
        key="sidebar_target_salt_select",
        on_change=_on_sidebar_target_salt_change,
    )
    st.session_state["selected_target_salt"] = selected_target_salt

    if is_demo:
        all_additives = get_all_additives()
        additive_pool_names = [a["name"] for a in all_additives]

        cur_sel_name = st.session_state.get("selected_additive_name", additive_pool_names[0])
        cur_sel_idx = additive_pool_names.index(cur_sel_name) if cur_sel_name in additive_pool_names else 0

        sidebar_sel_name = st.selectbox(
            tr("additive_to_test"),
            additive_pool_names,
            index=cur_sel_idx,
            help=tr("additive_to_test_help"),
        )
        prev_sb_widget = st.session_state.get("_last_sidebar_additive_widget")
        prev_sb_pool_len = st.session_state.get("_last_sidebar_pool_len", 0)
        st.session_state["_last_sidebar_additive_widget"] = sidebar_sel_name
        st.session_state["_last_sidebar_pool_len"] = len(additive_pool_names)
        if prev_sb_widget is None or (sidebar_sel_name != prev_sb_widget and len(additive_pool_names) == prev_sb_pool_len):
            selected_additive_name = sidebar_sel_name
            st.session_state["selected_additive_name"] = selected_additive_name
        else:
            selected_additive_name = st.session_state.get("selected_additive_name") or sidebar_sel_name
            st.session_state["selected_additive_name"] = selected_additive_name

        matching_additive = next((a for a in all_additives if a["name"] == selected_additive_name), all_additives[0])
        selected_smiles = matching_additive["smiles"]

        clamped_conc = min(max(float(st.session_state.get("published_conc_input", 15.0)), 0.01), 10000.0)
        if st.session_state.get("sidebar_published_conc_input") != clamped_conc:
            st.session_state["sidebar_published_conc_input"] = clamped_conc
        published_conc_input = st.number_input(
            tr("reported_conc"),
            min_value=0.01,
            max_value=10000.0,
            step=1.0,
            help=tr("reported_conc_help"),
            key="sidebar_published_conc_input",
            on_change=_on_sidebar_published_conc_change,
        )
        st.session_state["published_conc_input"] = published_conc_input

        cur_parent = str(st.session_state.get("parent_electrolyte_input", "2 M ZnSO₄"))
        if st.session_state.get("sidebar_parent_electrolyte_input") != cur_parent:
            st.session_state["sidebar_parent_electrolyte_input"] = cur_parent
        parent_electrolyte_input = st.text_input(
            tr("baseline_electrolyte"),
            help=tr("baseline_electrolyte_help"),
            key="sidebar_parent_electrolyte_input",
            on_change=_on_sidebar_parent_electrolyte_change,
        )
        st.session_state["parent_electrolyte_input"] = parent_electrolyte_input
    else:
        # Custom Experiment Mode: clean custom additive state + Target Objective Profile
        selected_additive_name = str(st.session_state.get("custom_additive_name", ""))
        selected_smiles = str(st.session_state.get("custom_smiles", ""))
        published_conc_input = float(st.session_state.get("published_conc_input", 15.0))
        parent_electrolyte_input = str(st.session_state.get("parent_electrolyte_input", "2 M ZnSO₄"))

        obj_profile_labels = {
            "Zn||Zn": tr("bo_obj_zn_zn"),
            "Zn||Cu": tr("bo_obj_zn_cu"),
            "Full Cell": tr("bo_obj_full_cell"),
            "EIS": tr("bo_obj_eis"),
            "LSV": tr("bo_obj_lsv"),
        }
        bo_objective_profile = st.selectbox(
            tr("bo_objective_profile"),
            _OBJECTIVE_PROFILE_OPTIONS,
            format_func=lambda k: obj_profile_labels.get(k, k),
            help=tr("bo_objective_profile_help"),
            key="bo_objective_profile",
        )

    # Unified Formulation & Bayesian Optimization Controls (Demo & Custom Modes)
    st.markdown(f"##### **{tr('opt_header')}**")

    if is_demo:
        closed_loop_iterations = st.slider(
            tr("opt_rounds"),
            min_value=1,
            max_value=4,
            step=1,
            help=tr("opt_rounds_help"),
            key="closed_loop_iterations",
        )
        bo_oracle_seed = int(
            st.number_input(
                tr("bo_oracle_seed"),
                min_value=0,
                max_value=99999,
                step=1,
                help=tr("bo_oracle_seed_help"),
                key="bo_oracle_seed",
            )
        )
    else:
        closed_loop_iterations = int(st.session_state.get("closed_loop_iterations", 2))
        bo_oracle_seed = int(st.session_state.get("bo_oracle_seed", 42))

    doe_labels = {
        "lhs": tr("doe_lhs"),
        "ccd": tr("doe_ccd"),
        "sobol": tr("doe_sobol"),
        "bayesian": tr("doe_bayesian"),
    }
    doe_method = st.selectbox(
        tr("doe_method"),
        _DOE_METHOD_OPTIONS,
        format_func=lambda x: doe_labels.get(x, x),
        help=tr("doe_method_help"),
        key="doe_method",
    )

    num_doe_samples = int(
        st.slider(
            tr("batch1_samples"),
            min_value=3,
            max_value=12,
            step=1,
            help=tr("batch1_samples_help"),
            key="num_doe_samples",
        )
    )

    al_strategy_map = {
        "exploration": tr("al_opt_exploration"),
        "balanced": tr("al_opt_balanced"),
        "refine": tr("al_opt_refine"),
    }
    show_bo_controls = (not is_demo) or (closed_loop_iterations >= 2) or (doe_method == "bayesian")
    if show_bo_controls:
        bo_batch_size = int(
            st.slider(
                tr("bo_batch_size"),
                min_value=1,
                max_value=24,
                step=1,
                help=tr("bo_batch_size_help"),
                key="bo_batch_size",
                on_change=_on_bo_batch_size_change,
            )
        )
        adaptive_samples_per_round = bo_batch_size
        st.session_state["adaptive_samples_per_round"] = adaptive_samples_per_round

        al_strategy_code = st.selectbox(
            tr("al_strategy"),
            _AL_STRATEGY_OPTIONS,
            format_func=lambda k: al_strategy_map.get(k, k),
            help=tr("al_strategy_help"),
            key="al_strategy_code",
        )
        al_strategy = al_strategy_map[al_strategy_code]
    else:
        bo_batch_size = int(st.session_state.get("bo_batch_size", 2))
        adaptive_samples_per_round = bo_batch_size
        al_strategy_code = str(st.session_state.get("al_strategy_code", "balanced"))
        al_strategy = al_strategy_map.get(al_strategy_code, tr("al_opt_balanced"))
        st.caption(tr("al_disabled_caption"))

    # Hardware & Feasibility Guardrails (Unified across Demo & Custom Modes)
    st.markdown(f"##### **{tr('bo_constraints_header')}**")
    rack_labels = {"24-vial rack": tr("rack_24"), "96-well plate": tr("rack_96")}
    rack_format = st.selectbox(
        tr("rack_format"),
        _RACK_FORMAT_OPTIONS,
        format_func=lambda x: rack_labels.get(x, x),
        help=tr("rack_format_help"),
        key="rack_format",
        on_change=_on_rack_format_change,
    )

    total_vol_ul = float(
        st.number_input(
            tr("target_volume"),
            min_value=50.0,
            max_value=10000.0,
            step=50.0,
            help=tr("target_volume_help"),
            key="total_vol_ul",
        )
    )

    bo_enforce_stock_balance = bool(
        st.toggle(
            tr("bo_enforce_stock_balance"),
            help=tr("bo_enforce_stock_balance_help"),
            key="bo_enforce_stock_balance",
        )
    )
    bo_enforce_min_pipette = bool(
        st.toggle(
            tr("bo_enforce_min_pipette"),
            help=tr("bo_enforce_min_pipette_help"),
            key="bo_enforce_min_pipette",
        )
    )

    if is_demo:
        bo_objective_profile = "Zn||Zn"

    st.markdown("---")

    # Project Credits & Tech Stack
    st.markdown(f'<div class="sidebar-section-title">👨‍🔬 {tr("credits_header")}</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="sidebar-credits-box">
        <div style="margin-bottom: 5px;"><strong>{tr("author_label")}</strong>: <strong>Mark Cui</strong></div>
        <div style="margin-bottom: 6px;">
            <div><strong>{tr("partner_label")}</strong>:</div>
            <div style="padding-left: 10px; line-height: 1.45; margin-top: 2px;">
                <div>• <strong>Gemini 3.8 Flash</strong></div>
                <div>• <strong>Gemini 3.1 Pro</strong></div>
                <div>• <strong>Gemini 4 Argon</strong></div>
            </div>
        </div>
        <div style="margin-bottom: 10px;"><strong>{tr("platform_label")}</strong>: Google Antigravity & VS Code</div>
        <div style="font-weight: 600; margin-bottom: 6px; font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.4px;">{tr("core_tech_label")}</div>
        <div class="tech-icon-grid">
            <div class="tech-pill" title="RDKit Chemoinformatics & Delaney ESOL">
                <svg viewBox="0 0 24 24" width="16" height="16" style="min-width: 16px; margin-right: 5px;"><path fill="#00A896" d="M19 19a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V9a2 2 0 0 1 .59-1.41L9 4.17V3a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v1.17l3.41 3.42A2 2 0 0 1 19 9v10zm-9-13.59L6.59 8.83A.5.5 0 0 0 6.41 9.17V19a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1V9.17a.5.5 0 0 0-.18-.34L14 5.41V4h-4v1.41z"/></svg>
                <span>RDKit</span>
            </div>
            <div class="tech-pill" title="Opentrons OT-2 Liquid Handling Automation">
                <svg viewBox="0 0 24 24" width="16" height="16" style="min-width: 16px; margin-right: 5px;"><path fill="#02C39A" d="M12 2a2 2 0 0 1 2 2v2h4a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4V4a2 2 0 0 1 2-2zm-1 6H6v4h5V8zm7 0h-5v4h5V8zM6 14v4h5v-4H6zm7 0v4h5v-4h-5z"/></svg>
                <span>OT-2</span>
            </div>
            <div class="tech-pill" title="Google Gemini LLM Literature & PDF Extraction">
                <svg viewBox="0 0 24 24" width="16" height="16" style="min-width: 16px; margin-right: 5px;"><path fill="#8E75B2" d="M12 2C12 7.52 16.48 12 22 12C16.48 12 12 16.48 12 22C12 16.48 7.52 12 2 12C7.52 12 12 7.52 12 2Z"/></svg>
                <span>Gemini AI</span>
            </div>
            <div class="tech-pill" title="NCBI PubChem REST PUG Structure & Similarity API">
                <svg viewBox="0 0 24 24" width="16" height="16" style="min-width: 16px; margin-right: 5px;"><path fill="#2B7BBA" d="M12 2l8.66 5v10L12 22l-8.66-5V7L12 2zm0 2.31L5.34 8.15v7.7L12 19.69l6.66-3.84v-7.7L12 4.31zm0 2.69a5 5 0 1 1 0 10 5 5 0 0 1 0-10zm0 2a3 3 0 1 0 0 6 3 3 0 0 0 0-6z"/></svg>
                <span>PubChem</span>
            </div>
            <div class="tech-pill" title="Plotly Interactive Visualizations">
                <svg viewBox="0 0 24 24" width="16" height="16" style="min-width: 16px; margin-right: 5px;"><path fill="#636EFA" d="M3 3v18h18v-2H5V3H3zm4 14h2v-5H7v5zm4 0h2V7h-2v10zm4 0h2v-8h-2v8z"/></svg>
                <span>Plotly</span>
            </div>
            <div class="tech-pill" title="Pydantic v2 Schema Validation">
                <svg viewBox="0 0 24 24" width="16" height="16" style="min-width: 16px; margin-right: 5px;"><path fill="#E92063" d="M12 1L3 5v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V5l-9-4zm-2 16l-4-4 1.41-1.41L10 14.17l6.59-6.59L18 9l-8 8z"/></svg>
                <span>Pydantic v2</span>
            </div>
            <div class="tech-pill" title="NumPy & Pandas Electrochemical Signal Processing">
                <svg viewBox="0 0 24 24" width="16" height="16" style="min-width: 16px; margin-right: 5px;"><path fill="#4DABCF" d="M4 4h6v6H4V4zm10 0h6v6h-6V4zM4 14h6v6H4v-6zm10 0h6v6h-6v-6z"/></svg>
                <span>NumPy / Pandas</span>
            </div>
            <div class="tech-pill" title="Streamlit Dashboard Framework">
                <svg viewBox="7 4 19 11" width="18" height="11" style="min-width: 18px; margin-right: 5px;">
                    <path fill="#FF4B4B" d="M16.8193 10.7723L13.7268 9.19202L8.35854 6.44935C8.35363 6.44461 8.34383 6.44461 8.33893 6.44461C8.14292 6.35461 7.94201 6.54409 8.01552 6.73356L10.7508 13.4775L10.7513 13.4789C10.7543 13.4856 10.7567 13.4922 10.7597 13.4988C10.8719 13.7504 11.1169 13.9057 11.3835 13.9668C11.406 13.9716 11.4221 13.9759 11.4492 13.9811C11.4761 13.9869 11.5138 13.9948 11.5462 13.9972C11.5515 13.9976 11.5564 13.9976 11.5618 13.9981H11.5658C11.5697 13.9986 11.5736 13.9986 11.5775 13.9991H11.5829C11.5863 13.9995 11.5903 13.9995 11.5937 13.9995H11.6001C11.604 14 11.6079 14 11.6118 14H22.0352C22.0768 14 22.1175 13.9981 22.1567 13.9943C22.1694 13.9929 22.1817 13.9915 22.1939 13.9901C22.1954 13.9896 22.1974 13.9896 22.1988 13.9891C22.2072 13.9882 22.2155 13.9867 22.2238 13.9853C22.2361 13.9839 22.2483 13.9815 22.2606 13.9792C22.2851 13.9739 22.2962 13.9702 22.3295 13.9591C22.3627 13.9481 22.4179 13.9287 22.4525 13.9126C22.487 13.8965 22.511 13.8811 22.5399 13.8636C22.5757 13.8418 22.6097 13.8195 22.6442 13.7945C22.6591 13.7835 22.6693 13.7764 22.68 13.7665L22.6742 13.7632L16.8193 10.7723Z"/>
                    <path fill="#BD1E2C" d="M25.2891 6.4494H25.2842L19.9139 9.19208L22.8992 13.4899L25.6277 6.73362V6.72414C25.6963 6.52519 25.4856 6.34519 25.2891 6.4494"/>
                    <path fill="#FF7C7C" d="M17.1055 5.14529C16.9683 4.95155 16.6694 4.95155 16.5371 5.14529L13.7268 9.19205L16.8194 10.7723L22.6801 13.7664C22.7169 13.7316 22.7464 13.6977 22.7776 13.6618C22.8217 13.6092 22.8629 13.5529 22.8991 13.4899L19.9139 9.19205L17.1055 5.14529Z"/>
                </svg>
                <span>Streamlit</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Main Header & Native Lazy Dashboard Navigation (Streamlit 1.68 st.tabs)
# -----------------------------------------------------------------------------
st.title(tr("app_title"))
st.markdown(
    f'<p class="hero-sub">{tr("app_hero_sub")}</p>',
    unsafe_allow_html=True,
)

# Persist reminder dismissal purely in session state (no deprecated components.v1.html)
if st.session_state.pop("sync_hide_formulation_reminder_storage", False):
    st.session_state["hide_formulation_reminder"] = True

if is_demo:
    _tab_specs = [
        ("run", tr("tab_run")),
        ("discovery", tr("tab_step1")),
        ("formulation", tr("tab_step2")),
        ("analysis", tr("tab_step3")),
        ("summary", tr("tab_summary")),
    ]
else:
    _tab_specs = [
        ("discovery", tr("tab_step1_custom")),
        ("formulation", tr("tab_step2_custom")),
        ("analysis", tr("tab_step3_custom")),
    ]
    _has_recorded_bo_obs = any(
        (o.get("status") if isinstance(o, dict) else getattr(o, "status", "pending_cycling")) != "pending_cycling"
        for o in (st.session_state.get("bo_campaign_ledger") or [])
    )
    if _has_recorded_bo_obs or st.session_state.get("custom_campaign_result") is not None:
        _tab_specs.append(("summary", tr("tab_summary_custom")))

_tab_ids = [tid for tid, _ in _tab_specs]
_tab_labels = [lbl for _, lbl in _tab_specs]
_tab_id_to_label = dict(_tab_specs)

# Native programmatic tab switching (retires DOM-scraping JS tab switcher)
if st.session_state.pop("trigger_switch_to_formulation_tab", False):
    if "formulation" in _tab_id_to_label:
        st.session_state["_active_tab_id"] = "formulation"
        st.session_state["main_active_tab"] = _tab_id_to_label["formulation"]

_pending_tab_id = st.session_state.pop("_pending_active_tab_id", None)
if _pending_tab_id and _pending_tab_id in _tab_id_to_label:
    st.session_state["_active_tab_id"] = _pending_tab_id
    st.session_state["main_active_tab"] = _tab_id_to_label[_pending_tab_id]

# Preserve logical active tab across language toggles, Demo <-> Custom mode switches,
# and dynamic Custom Tab 5 appearance (when st.tabs label tuple changes length)
_prev_tab_labels = st.session_state.get("_last_rendered_tab_labels")
if (
    st.session_state.get("main_active_tab") not in _tab_labels
    or (_prev_tab_labels is not None and tuple(_prev_tab_labels) != tuple(_tab_labels))
):
    _cur_tid = st.session_state.get("_active_tab_id")
    st.session_state["main_active_tab"] = _tab_id_to_label.get(_cur_tid, _tab_labels[0])
st.session_state["_last_rendered_tab_labels"] = list(_tab_labels)

_rendered_tabs = st.tabs(_tab_labels, key="main_active_tab", on_change="rerun")
_tab_containers = dict(zip(_tab_ids, _rendered_tabs))

for _tid, _tcont in _tab_containers.items():
    if getattr(_tcont, "open", False):
        st.session_state["_active_tab_id"] = _tid
        break

tab_run = _tab_containers.get("run")
tab_step1 = _tab_containers.get("discovery")
tab_step2 = _tab_containers.get("formulation")
tab_step3 = _tab_containers.get("analysis")
tab_summary = _tab_containers.get("summary")


# =============================================================================
# TAB 1: AUTOMATED EXPERIMENT RUN
# =============================================================================
if is_demo and tab_run is not None and tab_run.open:
    with tab_run:
        st.markdown(f"### **{tr('tab1_title')}**")
        st.markdown(tr("tab1_desc"))

        with st.container(key="tab1_run_action_row"):
            col_btn, col_info = st.columns([1.5, 2.5], vertical_alignment="center")
            with col_btn:
                run_campaign_btn = st.button(
                    tr("btn_run_campaign"),
                    key="btn_tab1_run_campaign",
                    type="primary",
                    width="stretch",
                )
            with col_info:
                round_info = (
                    f"Closed-Loop: {closed_loop_iterations} Rounds ({num_doe_samples} in Batch 1 + {bo_batch_size} in follow-up rounds)"
                    if closed_loop_iterations >= 2
                    else f"Single Pass: {num_doe_samples} points"
                )
                safe_add_setup = escape_html(selected_additive_name)
                safe_parent_setup = escape_html(format_chem_formula(parent_electrolyte_input))
                safe_target_setup = escape_html(format_chem_formula(selected_target_salt))
                safe_doe_setup = escape_html(doe_method.upper())
                safe_round_setup = escape_html(round_info)
                st.markdown(
                    f'<div class="tab1-experiment-setup-info" style="font-size: 1.0rem; line-height: 1.35; display: flex; align-items: center; min-height: 44px; margin: 0; padding: 0; color: inherit;">'
                    f'<span><strong>Experiment Setup:</strong> {safe_add_setup} ({published_conc_input:g} mM in {safe_parent_setup}) ➔ Transferred to <strong>{safe_target_setup}</strong> using {safe_doe_setup} | {safe_round_setup}.</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        status_container = st.container()

        if run_campaign_btn:
            with status_container:
                campaign_res: Optional[CampaignResult] = None
                with st.status(tr("bo_status_running"), expanded=True) as status_box:
                    progress_bar = status_box.progress(0.02, text=tr("bo_status_running"))

                    def _on_bo_progress(round_idx: int, total_rounds: int, event: Dict[str, Any]) -> None:
                        frac = float(event.get("progress_fraction", 0.05) or 0.05)
                        frac = min(max(frac, 0.01), 0.99)
                        phase = str(event.get("phase") or "")
                        stage = str(event.get("stage") or "")
                        msg = str(event.get("message") or f"Round {round_idx}/{total_rounds}...")
                        progress_bar.progress(frac, text=msg)

                        if phase == "discovery" and stage == "start":
                            status_box.write(f"📚 {msg}")
                        elif phase == "formulation" and stage == "start":
                            status_box.write(f"🧪 {msg}")
                        elif phase == "bo_propose" and stage == "complete":
                            ls_txt = _format_lengthscales(event.get("gp_lengthscales"))
                            hv_txt = _fmt_metric(event.get("pareto_hypervolume"), ".1f")
                            best_txt = _fmt_metric(event.get("best_viable_score"), ".2f")
                            acq_txt = str(event.get("acquisition_function") or event.get("al_strategy") or "BO")
                            status_box.write(
                                f"🧠 **Round {round_idx} BO Surrogate ({acq_txt}):** "
                                f"{tr('bo_lengthscales_label')}: `{ls_txt}` • "
                                f"Best Viable Score: `{best_txt}` • "
                                f"{tr('bo_hypervolume_label')}: `{hv_txt}`"
                            )
                        elif phase == "round_complete":
                            best_txt = _fmt_metric(event.get("best_score"), ".2f")
                            hv_txt = _fmt_metric(event.get("pareto_hypervolume"), ".1f")
                            n_v = event.get("n_viable", 0)
                            n_t = event.get("n_total", 0)
                            n_p = event.get("n_pareto", 0)
                            status_box.write(
                                f"✅ **Round {round_idx} Complete:** {n_v}/{n_t} viable ({n_p} Pareto-optimal) • "
                                f"Best Score: `{best_txt}` • {tr('bo_hypervolume_label')}: `{hv_txt}`"
                            )

                    try:
                        campaign_res = _run_demo_campaign_in_tempdir(
                            is_demo=is_demo,
                            additive_name=selected_additive_name or None,
                            published_conc_mM=published_conc_input,
                            smiles=selected_smiles or None,
                            parent_electrolyte=parent_electrolyte_input,
                            target_salt=selected_target_salt,
                            doe_method=doe_method,
                            num_doe_samples=num_doe_samples,
                            closed_loop_iterations=closed_loop_iterations,
                            bo_batch_size=bo_batch_size,
                            rack_format=rack_format,
                            total_volume_uL=total_vol_ul,
                            seed=bo_oracle_seed,
                            al_strategy=al_strategy_code,
                            enforce_stock_balance=bo_enforce_stock_balance,
                            enforce_min_pipette=bo_enforce_min_pipette,
                            progress_callback=_on_bo_progress,
                        )
                        st.session_state.campaign_result = campaign_res
                        st.session_state["demo_formulation_plan"] = campaign_res.formulation_plan
                        st.session_state["demo_dispensing_schedule"] = campaign_res.dispensing_schedule
                        st.session_state["extracted_formulation_plan"] = campaign_res.formulation_plan
                        st.session_state["extracted_dispensing_schedule"] = campaign_res.dispensing_schedule
                        progress_bar.progress(1.0, text=tr("bo_status_complete"))
                        status_box.update(
                            label=f"✅ {tr('bo_status_complete')}",
                            state="complete",
                            expanded=False,
                        )
                    except Exception as camp_exc:
                        logger.exception("Demo closed-loop BO campaign failed")
                        status_box.update(
                            label="❌ Autonomous BO Campaign Failed",
                            state="error",
                            expanded=True,
                        )
                        st.error(
                            f"Closed-loop Bayesian Optimization failed: {camp_exc}. "
                            "Adjust sidebar concentration, salt, or hardware constraint settings and retry."
                        )

                if is_demo and campaign_res is not None:
                    st.session_state["last_demo_campaign_modal_shown"] = True
                    st.session_state["show_formulation_reminder_modal"] = False

                    @st.dialog(title=tr("demo_campaign_modal_title"), width="large")
                    def _show_demo_campaign_modal():
                        st.markdown(tr("demo_campaign_modal_intro"))
                        st.markdown(tr("demo_campaign_modal_steps"))
                        best_cell = campaign_res.best_candidate
                        if best_cell:
                            symm_rep = best_cell.analysis_report.symmetric_cell if best_cell.analysis_report else None
                            act_m = (symm_rep.active_cycling_metrics or {}) if symm_rep else {}
                            life_h = (
                                act_m["active_lifespan_hours"]
                                if "active_lifespan_hours" in act_m
                                else (symm_rep.total_lifespan_hours if symm_rep else None)
                            )
                            overpot_mv = (
                                act_m["mean_overpotential_mv"]
                                if "mean_overpotential_mv" in act_m
                                else (symm_rep.mean_overpotential_mv if symm_rep else None)
                            )
                            pareto_lbl = (
                                tr("frontier_top")
                                if getattr(best_cell, "is_pareto_optimal", False)
                                else tr("frontier_dominated")
                            )
                            st.markdown(f"#### {tr('demo_campaign_modal_winner_header')}")
                            st.success(
                                tr(
                                    "demo_campaign_modal_winner_summary_bo",
                                    sample_id=best_cell.sample_id,
                                    vial_id=best_cell.vial_id,
                                    additive_mM=float(best_cell.additive_conc_mM or 0.0),
                                    additive_name=campaign_res.formulation_plan.additive_name,
                                    salt_M=float(best_cell.salt_conc_M or 0.0),
                                    target_salt=format_chem_formula(campaign_res.target_salt),
                                    lifespan_str=_fmt_metric(life_h, ".1f", " h"),
                                    overpot_str=_fmt_metric(overpot_mv, ".1f", " mV"),
                                    score_str=_fmt_metric(best_cell.performance_score, ".2f"),
                                    pareto_status=pareto_lbl,
                                )
                            )
                        else:
                            st.warning("No viable non-shorted formulation achieved measurable stable cycling in this run.")
                        st.info(tr("demo_campaign_modal_sidebar_tip"))
                        if st.button(
                            tr("demo_campaign_modal_close_btn"),
                            key="btn_close_demo_campaign_modal",
                            type="primary",
                            width="stretch",
                        ):
                            st.rerun()

                    _show_demo_campaign_modal()

        # If campaign has run (or load default pre-run inside isolated temp dir)
        campaign: Optional[CampaignResult] = st.session_state.campaign_result

        if campaign is None:
            st.markdown(
                f'<div class="callout-box">{tr("campaign_callout")}</div>',
                unsafe_allow_html=True,
            )
            with st.spinner("Pre-loading closed-loop Bayesian Optimization baseline..."):
                try:
                    campaign = _run_demo_campaign_in_tempdir(
                        is_demo=True,
                        additive_name=selected_additive_name or None,
                        published_conc_mM=published_conc_input,
                        smiles=selected_smiles or None,
                        parent_electrolyte=parent_electrolyte_input,
                        target_salt=selected_target_salt,
                        doe_method=doe_method,
                        num_doe_samples=num_doe_samples,
                        closed_loop_iterations=closed_loop_iterations,
                        bo_batch_size=bo_batch_size,
                        rack_format=rack_format,
                        total_volume_uL=total_vol_ul,
                        seed=bo_oracle_seed,
                        al_strategy=al_strategy_code,
                        enforce_stock_balance=bo_enforce_stock_balance,
                        enforce_min_pipette=bo_enforce_min_pipette,
                    )
                    st.session_state.campaign_result = campaign
                    st.session_state["demo_formulation_plan"] = campaign.formulation_plan
                    st.session_state["demo_dispensing_schedule"] = campaign.dispensing_schedule
                    if st.session_state.get("extracted_formulation_plan") is None:
                        st.session_state["extracted_formulation_plan"] = campaign.formulation_plan
                        st.session_state["extracted_dispensing_schedule"] = campaign.dispensing_schedule
                except Exception as preload_exc:
                    logger.exception("Demo baseline campaign preload failed")
                    st.error(
                        f"Unable to pre-load closed-loop BO baseline: {preload_exc}. "
                        "Click 'Run Autonomous Optimization Experiment' after adjusting parameters."
                    )
                    campaign = None

        if campaign:
            best: Optional[FormulatedCellResult] = campaign.best_candidate

            st.markdown(
                f'<div class="section-title">{escape_html(tr("top_formulation_title"))}</div>',
                unsafe_allow_html=True,
            )

            if best and best.analysis_report and best.analysis_report.symmetric_cell:
                symm = best.analysis_report.symmetric_cell
                active_m = symm.active_cycling_metrics or {}
                total_m = symm.total_test_summary or {}

                active_life = (
                    active_m["active_lifespan_hours"]
                    if "active_lifespan_hours" in active_m
                    else symm.total_lifespan_hours
                )
                active_overpot = (
                    active_m["mean_overpotential_mv"]
                    if "mean_overpotential_mv" in active_m
                    else symm.mean_overpotential_mv
                )
                active_cyc = (
                    active_m["active_cycles"]
                    if "active_cycles" in active_m
                    else symm.total_cycles
                )
                raw_fail_mode = (
                    total_m["failure_mode"]
                    if ("failure_mode" in total_m and total_m["failure_mode"] is not None)
                    else symm.failure_mode
                )
                fail_mode = format_failure_mode(raw_fail_mode)
                best_round = int(getattr(best, "iteration_round", 0) or 0)
                is_best_pareto = bool(getattr(best, "is_pareto_optimal", False))

                pareto_subtitle_html = (
                    f'⭐ <strong>{escape_html(tr("frontier_top"))}</strong>'
                    if is_best_pareto
                    else f'<strong>{escape_html(tr("frontier_dominated"))}</strong>'
                )

                safe_sid = escape_html(best.sample_id)
                safe_vid = escape_html(best.vial_id)
                safe_add_name = escape_html(campaign.formulation_plan.additive_name)
                safe_target_salt = escape_html(format_chem_formula(campaign.target_salt))
                safe_fail_mode = escape_html(fail_mode)
                score_disp = _fmt_metric(best.performance_score, ".2f")
                add_conc_disp = _fmt_metric(best.additive_conc_mM, ".1f", " mM")
                salt_conc_disp = _fmt_metric(best.salt_conc_M, ".2f", " M")
                life_disp = _fmt_metric(active_life, ".1f", " h")
                overpot_disp = _fmt_metric(active_overpot, ".1f", " mV")
                cyc_disp = (
                    str(int(active_cyc))
                    if (active_cyc is not None and not isinstance(active_cyc, bool))
                    else "N/A"
                )

                st.markdown(
                    f"""
                <div class="metric-card-hero">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                        <div>
                            <h3 class="hero-card-title">Sample {safe_sid} ({safe_vid}) — {escape_html(tr('top_performer'))}</h3>
                            <div class="hero-card-subtitle">
                                Discovered in <strong>Round {best_round}</strong> • {pareto_subtitle_html} • Evaluated during stable cycling (before failure)
                            </div>
                        </div>
                        <span class="badge-tag badge-gold" style="font-size: 1.0rem; padding: 8px 16px;">{escape_html(tr('overall_score'))}: {score_disp}</span>
                    </div>
                    <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px;">
                        <div>
                            <div class="hero-stat-label">{escape_html(tr('optimal_additive_conc'))}</div>
                            <div class="hero-stat-val-teal">{add_conc_disp}</div>
                            <div class="hero-stat-sub">{safe_add_name}</div>
                        </div>
                        <div>
                            <div class="hero-stat-label">{escape_html(tr('optimal_salt_conc'))}</div>
                            <div class="hero-stat-val-blue">{salt_conc_disp}</div>
                            <div class="hero-stat-sub">{safe_target_salt}</div>
                        </div>
                        <div>
                            <div class="hero-stat-label">{escape_html(tr('stable_cycling_lifespan'))}</div>
                            <div class="hero-stat-val-green">{life_disp}</div>
                            <div class="hero-stat-sub">{cyc_disp} cycles (Failure: {safe_fail_mode})</div>
                        </div>
                        <div>
                            <div class="hero-stat-label">{escape_html(tr('mean_overpotential'))}</div>
                            <div class="hero-stat-val-amber">{overpot_disp}</div>
                            <div class="hero-stat-sub">{escape_html(tr('polarization_note'))}</div>
                        </div>
                    </div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
            elif best is not None:
                st.info(
                    f"Top Candidate: **{best.sample_id}** ({best.vial_id}) — "
                    f"{_fmt_metric(best.additive_conc_mM, '.1f', ' mM')} {campaign.formulation_plan.additive_name} / "
                    f"{_fmt_metric(best.salt_conc_M, '.2f', ' M')} {format_chem_formula(campaign.target_salt)} "
                    f"(Score: {_fmt_metric(best.performance_score, '.2f')})"
                )
            else:
                st.warning(
                    "No viable winning candidate was identified in this run (all tested cells experienced early failure or lacked finite metrics)."
                )

            # Candidates Performance Matrix & Pareto Visualizer
            st.markdown(
                f'<div class="section-title">{escape_html(tr("evaluated_formulations_title"))}</div>',
                unsafe_allow_html=True,
            )

            cell_rows = []
            for cell in campaign.cell_results:
                rep = cell.analysis_report
                symm = rep.symmetric_cell if rep else None
                act = (symm.active_cycling_metrics or {}) if symm else {}
                tot = (symm.total_test_summary or {}) if symm else {}
                is_pareto = bool(getattr(cell, "is_pareto_optimal", False))
                rnd = int(getattr(cell, "iteration_round", 0) or 0)

                raw_life = (
                    act["active_lifespan_hours"]
                    if "active_lifespan_hours" in act
                    else (symm.total_lifespan_hours if symm else None)
                )
                raw_overpot = (
                    act["mean_overpotential_mv"]
                    if "mean_overpotential_mv" in act
                    else (symm.mean_overpotential_mv if symm else None)
                )
                raw_fm = (
                    tot["failure_mode"]
                    if ("failure_mode" in tot and tot["failure_mode"] is not None)
                    else (symm.failure_mode if symm else "unknown")
                )
                score_val = (
                    float(cell.performance_score)
                    if (cell.performance_score is not None and math.isfinite(float(cell.performance_score)))
                    else None
                )
                cell_rows.append({
                    "Sample ID": cell.sample_id,
                    "Vial": cell.vial_id,
                    "Optimization Round": f"Round {rnd}",
                    "Frontier Status": tr("frontier_top") if is_pareto else tr("frontier_dominated"),
                    "Additive Conc (mM)": float(cell.additive_conc_mM) if cell.additive_conc_mM is not None else None,
                    "Salt Conc (M)": float(cell.salt_conc_M) if cell.salt_conc_M is not None else None,
                    "Stable Lifespan (h)": float(raw_life) if (raw_life is not None and math.isfinite(float(raw_life))) else None,
                    "Mean Overpot (mV)": float(raw_overpot) if (raw_overpot is not None and math.isfinite(float(raw_overpot))) else None,
                    "Failure Mode": format_failure_mode(raw_fm),
                    "Performance Score": score_val,
                    "Status": cell.status,
                })
            df_cells = pd.DataFrame(cell_rows)

            col_tbl, col_chart = st.columns([1.5, 1.5])
            with col_tbl:
                if not df_cells.empty:
                    finite_scores = pd.to_numeric(df_cells["Performance Score"], errors="coerce").dropna()
                    finite_scores = finite_scores[np.isfinite(finite_scores)]
                    max_score = float(finite_scores.max()) if (not finite_scores.empty and float(finite_scores.max()) > 0.0) else 100.0
                else:
                    max_score = 100.0

                st.dataframe(
                    df_cells,
                    column_config={
                        "Performance Score": st.column_config.ProgressColumn(
                            "Performance Score",
                            help="Scoring metric: Stable Lifespan / (1 + η / 50)",
                            format="%.2f",
                            min_value=0.0,
                            max_value=max_score,
                        ),
                        "Stable Lifespan (h)": st.column_config.NumberColumn("Stable Lifespan (h)", format="%.1f h"),
                        "Mean Overpot (mV)": st.column_config.NumberColumn("Mean Overpot (mV)", format="%.1f mV"),
                        "Frontier Status": st.column_config.TextColumn(
                            "Frontier Status",
                            help="Top-performing formulations balancing lifespan and overpotential",
                        ),
                    },
                    hide_index=True,
                    width="stretch",
                    height=340,
                    alt="Evaluated electrolyte formulations with active lifespan, overpotential, failure mode, and Pareto status",
                )

            with col_chart:
                fig_pareto = go.Figure()
                round_colors = {"Round 0": "#1f77b4", "Round 1": "#2ca02c", "Round 2": "#ff7f0e", "Round 3": "#9467bd"}

                if not df_cells.empty:
                    df_plot = df_cells.copy()
                    df_plot["_x_num"] = pd.to_numeric(df_plot["Stable Lifespan (h)"], errors="coerce")
                    df_plot["_y_num"] = pd.to_numeric(df_plot["Mean Overpot (mV)"], errors="coerce")
                    df_plot["_s_num"] = pd.to_numeric(df_plot["Performance Score"], errors="coerce").fillna(0.0)
                    df_valid = df_plot[
                        np.isfinite(df_plot["_x_num"]) & np.isfinite(df_plot["_y_num"])
                    ]
                else:
                    df_valid = pd.DataFrame()

                if not df_valid.empty:
                    for r_name in df_valid["Optimization Round"].unique():
                        sub_df = df_valid[df_valid["Optimization Round"] == r_name]
                        marker_sizes = np.clip(sub_df["_s_num"] / max_score * 22.0 + 10.0, 10.0, 32.0)
                        fig_pareto.add_trace(go.Scatter(
                            x=sub_df["_x_num"],
                            y=sub_df["_y_num"],
                            mode="markers+text",
                            name=str(r_name),
                            text=sub_df["Sample ID"],
                            textposition="top center",
                            marker=dict(
                                size=marker_sizes,
                                color=round_colors.get(str(r_name), "#17becf"),
                                opacity=0.85,
                                line=dict(width=1.5, color="#2b2d42"),
                            ),
                            customdata=np.stack((
                                sub_df["Sample ID"].astype(str),
                                sub_df["Vial"].astype(str),
                                sub_df["Additive Conc (mM)"].apply(lambda v: _fmt_metric(v, ".1f")),
                                sub_df["Salt Conc (M)"].apply(lambda v: _fmt_metric(v, ".2f")),
                                sub_df["Performance Score"].apply(lambda v: _fmt_metric(v, ".2f")),
                                sub_df["Frontier Status"].astype(str),
                                sub_df["Failure Mode"].astype(str),
                            ), axis=-1),
                            hovertemplate=(
                                "<b>Sample %{customdata[0]} (%{customdata[1]})</b><br>"
                                f"Round: {escape_html(r_name)}<br>"
                                "Status: %{customdata[5]}<br>"
                                "Stable Lifespan: %{x:.1f} h<br>"
                                "Mean Overpotential: %{y:.1f} mV<br>"
                                "Performance Score: %{customdata[4]}<br>"
                                "Additive Conc: %{customdata[2]} mM<br>"
                                "Salt Conc: %{customdata[3]} M<br>"
                                "Failure Mode: %{customdata[6]}<extra></extra>"
                            ),
                        ))

                    pareto_sub = df_valid[df_valid["Frontier Status"] == tr("frontier_top")].sort_values(by="_x_num")
                    if not pareto_sub.empty:
                        fig_pareto.add_trace(go.Scatter(
                            x=pareto_sub["_x_num"],
                            y=pareto_sub["_y_num"],
                            mode="lines+markers",
                            name=tr("frontier_top"),
                            line=dict(color="#f59f00", width=2.5, dash="dot"),
                            marker=dict(symbol="star", size=14, color="#f59f00", line=dict(width=1.5, color="#b25e00")),
                            hoverinfo="skip",
                        ))

                    y_min_val = float(df_valid["_y_num"].min())
                    y_max_val = float(df_valid["_y_num"].max())
                    y_span = max(10.0, y_max_val - y_min_val)
                    y_range_pareto = [max(0.0, y_min_val - 0.12 * y_span), y_max_val + 0.18 * y_span]
                else:
                    y_range_pareto = [0.0, 100.0]
                    fig_pareto.add_annotation(
                        text="No viable cells with finite active overpotential yet.",
                        xref="paper",
                        yref="paper",
                        x=0.5,
                        y=0.5,
                        showarrow=False,
                        font=dict(size=13),
                    )

                fig_pareto.update_layout(
                    title=dict(
                        text=f"<b>{escape_html(tr('pareto_chart_title'))}</b>",
                        x=0.5,
                        xanchor="center",
                        font=dict(size=14),
                    ),
                    xaxis=dict(title=dict(text=tr("pareto_x_axis"), standoff=10), automargin=True),
                    yaxis=dict(title=tr("pareto_y_axis"), range=y_range_pareto, automargin=True),
                    legend=dict(
                        orientation="h",
                        yanchor="top",
                        y=-0.25,
                        xanchor="center",
                        x=0.5,
                    ),
                    height=465,
                    margin=dict(l=55, r=30, t=55, b=95),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(
                    fig_pareto,
                    width="stretch",
                    alt="Pareto frontier scatter of stable cycling lifespan versus mean overpotential across optimization rounds",
                )

            # Isolated @st.fragment BO Diagnostics Studio (2D GP Surface + Convergence/Hypervolume)
            _render_tab1_bo_diagnostics_studio()


# =============================================================================
# TAB 2: STEP 1 DISCOVERY & SOLUBILITY LIMITS
# =============================================================================
if tab_step1 is not None and tab_step1.open:
    with tab_step1:
        st.markdown(f"### **{tr('tab2_title' if is_demo else 'tab2_title_custom')}**")
        st.markdown(tr("tab2_desc"))

        # Surface any persistent non-molar unit conversion warning from applying an additive
        if st.session_state.get("unit_conversion_warning"):
            st.warning(st.session_state["unit_conversion_warning"])

        # Literature Input Sub-Tabs: Online Academic Search & Batch Multi-PDF Ingestion
        lit_input_tabs = st.tabs([
            f"🌐 {tr('subtab_online_search')}",
            f"📄 {tr('subtab_batch_pdf')}",
        ])

        with lit_input_tabs[0]:
            # -------------------------------------------------------------------------
            # 1. Google Scholar-Style Academic Literature Search (Titles & Abstracts)
            # -------------------------------------------------------------------------
            st.markdown(
                f'<div class="section-title">📚 {escape_html(tr("sec_literature_search_title"))}</div>',
                unsafe_allow_html=True,
            )
            st.caption(tr("sec_literature_search_desc"))
            st.info(tr("online_search_opt_notice"))

            cur_active_gemini_model = str(st.session_state.get("gemini_selected_model") or _DEFAULT_GEMINI_MODEL)
            has_online_gemini = bool(_get_active_gemini_api_key())
            if has_online_gemini:
                st.markdown(
                    f'<div style="font-size: 0.88rem; font-weight: 600; padding: 6px 12px; '
                    f'background: rgba(46, 204, 113, 0.12); border-left: 4px solid #2ecc71; '
                    f'border-radius: 4px; margin-bottom: 8px;">'
                    f'{tr("engine_status_gemini_active", model=escape_html(cur_active_gemini_model))}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div style="font-size: 0.88rem; font-weight: 600; padding: 6px 12px; '
                    f'background: rgba(241, 196, 15, 0.12); border-left: 4px solid #f1c40f; '
                    f'border-radius: 4px; margin-bottom: 8px;">'
                    f'{tr("engine_status_offline_heuristic")}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # Row 1A: Keywords Field Label and Append Checkbox
            if "lit_search_append_checkbox" not in st.session_state:
                st.session_state["lit_search_append_checkbox"] = bool(
                    st.session_state.get("lit_search_append_mode", False)
                )
            with st.container(key="lit_search_label_row"):
                col_lbl_kw, col_lbl_append, _ = st.columns(
                    [0.65, 3.15, 1.15], vertical_alignment="center"
                )
                with col_lbl_kw:
                    st.markdown(
                        f"<div class='lit-search-label'>{escape_html(tr('search_literature_label'))}</div>",
                        unsafe_allow_html=True,
                    )
                with col_lbl_append:
                    append_mode_active = st.checkbox(
                        tr("append_to_dataset_label"),
                        key="lit_search_append_checkbox",
                        help=tr("append_to_dataset_help"),
                    )
                    st.session_state["lit_search_append_mode"] = append_mode_active

            # Row 1B: Native st.form for Enter-to-Search (retires MutationObserver JS & pytest-only branch)
            if "lit_search_query_input" not in st.session_state:
                st.session_state["lit_search_query_input"] = str(
                    st.session_state.get("literature_search_query", "")
                )
            with st.form("lit_search_form", border=False):
                col_search_box, col_btn = st.columns([3.80, 1.15], vertical_alignment="center")
                with col_search_box:
                    search_query_input = st.text_input(
                        tr("search_literature_label"),
                        placeholder=tr("search_literature_placeholder"),
                        key="lit_search_query_input",
                        label_visibility="collapsed",
                    )
                with col_btn:
                    search_clicked = st.form_submit_button(
                        f"🔍 {tr('btn_search_literature')}",
                        type="primary",
                        width="stretch",
                        key="lit_search_submit_btn",
                    )

            # Row 2A: Search Parameter Labels (Sort By & Number of Literature)
            with st.container(key="lit_search_options_label_row"):
                col_lbl_sort, col_lbl_limit, _ = st.columns(
                    [1.0, 1.15, 1.55], vertical_alignment="center"
                )
                with col_lbl_sort:
                    st.markdown(
                        f"<div class='lit-search-label'>{escape_html(tr('search_sort_label'))}</div>",
                        unsafe_allow_html=True,
                    )
                with col_lbl_limit:
                    st.markdown(
                        f"<div class='lit-search-label'>{escape_html(tr('search_limit_label'))}</div>",
                        unsafe_allow_html=True,
                    )

            # Row 2B: Sort By Dropdown, Number of Literature Dropdown, and Shared Gemini Settings Popover
            col_sort, col_limit, col_gemini = st.columns([1.0, 1.15, 1.55], vertical_alignment="center")
            with col_sort:
                sort_opts = ["relevance", "date", "citations"]
                sort_lbls = {
                    "relevance": tr("sort_relevance"),
                    "date": tr("sort_date"),
                    "citations": tr("sort_citations"),
                }
                if st.session_state.get("lit_search_sort_select") not in sort_opts:
                    st.session_state["lit_search_sort_select"] = "relevance"
                search_sort = st.selectbox(
                    tr("search_sort_label"),
                    options=sort_opts,
                    format_func=lambda s: sort_lbls.get(s, s),
                    key="lit_search_sort_select",
                    label_visibility="collapsed",
                )
            with col_limit:
                search_depth_options = [25, 50, 100, 150]
                depth_labels = {
                    25: tr("depth_tier_25"),
                    50: tr("depth_tier_50"),
                    100: tr("depth_tier_100"),
                    150: tr("depth_tier_150"),
                }
                if st.session_state.get("lit_search_limit_select") not in search_depth_options:
                    st.session_state["lit_search_limit_select"] = 25
                search_limit = st.selectbox(
                    tr("search_limit_label"),
                    options=search_depth_options,
                    format_func=lambda d: depth_labels.get(d, f"{d} Papers") if isinstance(d, int) else d,
                    key="lit_search_limit_select",
                    label_visibility="collapsed",
                )
            with col_gemini:
                _render_gemini_settings_popover("online_search")

            if search_limit in [100, 150]:
                st.info(tr("deep_consensus_notice"))

            if is_demo:
                def _apply_quick_search_chip(query_str: str):
                    st.session_state["literature_search_query"] = query_str
                    st.session_state["lit_search_query_input"] = query_str
                    st.session_state["trigger_literature_search"] = True
                    st.session_state["lit_search_current_page"] = 1

                st.markdown(
                    f'<div style="font-size: 0.88rem; font-weight: 600; margin: 8px 0 4px 0; color: inherit;">'
                    f'💡 {escape_html(tr("quick_search_chips_label"))}</div>',
                    unsafe_allow_html=True,
                )
                col_c1, col_c2, col_c3, col_c4, col_c5 = st.columns(5)
                with col_c1:
                    st.button(
                        tr("chip_trehalose"),
                        key="btn_chip_trehalose",
                        width="stretch",
                        on_click=_apply_quick_search_chip,
                        args=("trehalose zinc ion battery electrolyte additive",),
                    )
                with col_c2:
                    st.button(
                        tr("chip_teabr"),
                        key="btn_chip_teabr",
                        width="stretch",
                        on_click=_apply_quick_search_chip,
                        args=("tetraethylammonium bromide zinc ion battery electrolyte additive",),
                    )
                with col_c3:
                    st.button(
                        tr("chip_sorbitol"),
                        key="btn_chip_sorbitol",
                        width="stretch",
                        on_click=_apply_quick_search_chip,
                        args=("D-sorbitol zinc ion battery electrolyte additive",),
                    )
                with col_c4:
                    st.button(
                        tr("chip_thiourea"),
                        key="btn_chip_thiourea",
                        width="stretch",
                        on_click=_apply_quick_search_chip,
                        args=("thiourea zinc ion battery electrolyte additive",),
                    )
                with col_c5:
                    st.button(
                        tr("chip_glucose"),
                        key="btn_chip_glucose",
                        width="stretch",
                        on_click=_apply_quick_search_chip,
                        args=("glucose zinc ion battery electrolyte additive",),
                    )

            is_fetch_next = st.session_state.pop("trigger_literature_fetch_next", False)
            search_triggered = search_clicked or is_fetch_next or st.session_state.pop("trigger_literature_search", False)

            if search_triggered:
                st.session_state.pop("last_extracted_notice", None)
                st.session_state.pop("bridged_additive_name", None)
                st.session_state.pop("literature_last_search_warning", None)
                st.session_state.pop("literature_last_extraction_warning", None)
                st.session_state["show_formulation_reminder_modal"] = False

                if is_fetch_next:
                    q_text = (st.session_state.get("literature_search_query") or search_query_input or "").strip()
                    is_appending = True
                    prev_off = st.session_state.get("lit_search_offset", st.session_state.get("paper_search_offset", 0))
                    query_offset = prev_off if prev_off > 0 else len(st.session_state.get("literature_search_results", []))
                    st.session_state["lit_search_offset"] = query_offset
                    st.session_state["paper_search_offset"] = query_offset
                else:
                    q_text = (search_query_input or "").strip()
                    prev_exec_q = (st.session_state.get("last_executed_lit_query") or st.session_state.get("literature_search_query") or "").strip()
                    st.session_state["literature_search_query"] = q_text
                    st.session_state["lit_search_current_page"] = 1
                    is_appending = append_mode_active
                    existing_res_len = len(st.session_state.get("literature_search_results", []))
                    if is_appending and existing_res_len > 0 and q_text.lower() == prev_exec_q.lower():
                        prev_off = st.session_state.get("lit_search_offset", st.session_state.get("paper_search_offset", 0))
                        query_offset = prev_off if prev_off >= existing_res_len else (prev_off + 25 if prev_off > 0 else max(25, existing_res_len))
                        st.session_state["lit_search_offset"] = query_offset
                        st.session_state["paper_search_offset"] = query_offset
                    else:
                        query_offset = 0
                        st.session_state["lit_search_offset"] = 0
                        st.session_state["paper_search_offset"] = 0

                existing_papers = list(st.session_state.get("literature_search_results", [])) if is_appending else []
                existing_records = list(st.session_state.get("literature_mined_records", [])) if is_appending else []

                if q_text:
                    active_gemini_key = _get_active_gemini_api_key()
                    active_model = str(st.session_state.get("gemini_selected_model") or _DEFAULT_GEMINI_MODEL)
                    with st.status(tr("mining_status_in_progress"), expanded=True) as status_box:
                        offset_label = f" (Offset: {query_offset})" if query_offset > 0 else ""
                        status_box.write(
                            f"🔍 **{tr('mining_start_query')}:** `{q_text}` ({search_limit} {tr('search_limit_papers_label')}{offset_label})"
                        )
                        lit_progress_bar = status_box.progress(0.05, text=f"📥 {tr('mining_stage_retrieval')}")

                        def _stream_milestone(batch_idx: int, total_batches: int, batch_papers: List[PaperMetadata], accum: List[PaperMetadata]):
                            p_start = (batch_idx - 1) * 25 + 1
                            p_end = p_start + len(batch_papers) - 1
                            pct = min(0.20, 0.05 + 0.15 * (len(accum) / max(search_limit, 1)))
                            lit_progress_bar.progress(
                                pct,
                                text=f"📥 {tr('batch_progress_msg', batch=batch_idx, total=total_batches, start=p_start, end=p_end)} ({len(accum)}/{search_limit})",
                            )
                            status_box.write(
                                f"📥 **{tr('batch_progress_msg', batch=batch_idx, total=total_batches, start=p_start, end=p_end)}** ({len(accum)}/{search_limit})"
                            )

                        try:
                            client = SemanticScholarClient()
                            seen_dois = {
                                (getattr(p, "doi", "") or "").lower().strip()
                                for p in existing_papers
                                if getattr(p, "doi", None)
                            }
                            seen_titles = {
                                re.sub(r'[^a-zA-Z0-9]', '', (getattr(p, "title", "") or "").lower())
                                for p in existing_papers
                            }

                            status_box.write(f"📥 **{tr('mining_stage_retrieval')}**...")
                            found = client.search_papers(
                                query=q_text,
                                limit=search_limit,
                                offset=query_offset,
                                sort=search_sort,
                                batch_size=25,
                                pause_seconds=0.3,
                                batch_callback=_stream_milestone,
                                exclude_dois=seen_dois,
                                exclude_titles=seen_titles,
                            )
                            search_warn = getattr(client, "last_search_warning", None)
                            st.session_state["literature_last_search_warning"] = search_warn
                            st.session_state["literature_last_search_status"] = getattr(client, "last_search_status", None)
                            if search_warn:
                                status_box.write(f"⚠️ {search_warn}")

                            lit_progress_bar.progress(0.20, text=f"🤖 {tr('mining_stage_extraction')}")

                            papers_to_extract = []
                            for p in found:
                                doi_k = (getattr(p, "doi", "") or "").lower().strip()
                                title_k = re.sub(r'[^a-zA-Z0-9]', '', (getattr(p, "title", "") or "").lower())
                                if doi_k and doi_k in seen_dois:
                                    continue
                                if title_k and title_k in seen_titles:
                                    continue
                                papers_to_extract.append(p)
                                if doi_k:
                                    seen_dois.add(doi_k)
                                if title_k:
                                    seen_titles.add(title_k)

                            extractor = PaperExtractor(api_key=active_gemini_key, model_name=active_model)

                            def _stream_extract(b_idx: int, total_b: int, b_papers: List[Any], accum_res: List[Any]):
                                p_start = (b_idx - 1) * 5 + 1
                                p_end = min(len(papers_to_extract), p_start + len(b_papers) - 1)
                                tot_ext = max(len(papers_to_extract), 1)
                                pct = min(0.68, 0.20 + 0.48 * (len(accum_res) / tot_ext))
                                if active_gemini_key:
                                    b_msg = f"🤖 {tr('mining_status_gemini_batch', batch=b_idx, total=total_b, start=p_start, end=p_end)} ({len(accum_res)}/{len(papers_to_extract)})"
                                else:
                                    b_msg = f"⚙️ {tr('mining_status_extracting')} (Papers {p_start}–{p_end} / {len(papers_to_extract)})..."
                                lit_progress_bar.progress(pct, text=b_msg)
                                status_box.write(b_msg)

                            if active_gemini_key:
                                status_box.write(f"🤖 **{tr('mining_stage_extraction')}**...")
                            else:
                                status_box.write(f"⚙️ **{tr('mining_status_extracting')}**...")

                            mined_records = extractor.extract_batch_from_papers(
                                papers=papers_to_extract,
                                batch_size=5,
                                batch_callback=_stream_extract,
                            )

                            if active_gemini_key and getattr(extractor, "last_batch_error", None):
                                clean_err = str(extractor.last_batch_error)[:160]
                                ext_warn_msg = tr("gemini_api_error_warning", error=clean_err)
                                st.session_state["literature_last_extraction_warning"] = ext_warn_msg
                                status_box.write(ext_warn_msg)

                            combined_records = list(existing_records) + mined_records
                            combined_found = list(existing_papers) + papers_to_extract[:len(mined_records)]

                            # Collect ALL co-additives across multi-additive papers (rec.get("additives"))
                            all_unique_additives = []
                            seen_cond_keys = set()
                            additive_to_paper_title: Dict[str, str] = {}
                            for rec in combined_records:
                                rec_paper = rec.get("paper")
                                rec_title = (
                                    getattr(rec_paper, "title", None)
                                    or (rec_paper.get("title") if isinstance(rec_paper, dict) else None)
                                    or "Mined Literature Paper"
                                )
                                rec_adds = rec.get("additives")
                                if not rec_adds:
                                    prim = rec.get("additive")
                                    rec_adds = [prim] if prim is not None else []
                                for add_obj in rec_adds:
                                    if add_obj is None or not getattr(add_obj, "name", None):
                                        continue
                                    oc = getattr(add_obj, "optimal_concentration", None)
                                    bc = getattr(add_obj, "battery_context", None)
                                    ck = normalize_condition_key(
                                        add_obj.name,
                                        getattr(oc, "value", None) if oc else None,
                                        getattr(bc, "baseline_electrolyte", None) if bc else None,
                                        unit=getattr(oc, "unit", None) if oc else None,
                                    )
                                    if ck not in seen_cond_keys:
                                        seen_cond_keys.add(ck)
                                        all_unique_additives.append(add_obj)
                                    additive_to_paper_title.setdefault(add_obj.name.lower().strip(), str(rec_title))

                            if combined_records:
                                lit_progress_bar.progress(
                                    0.72,
                                    text=f"🧪 {tr('mining_stage_pubchem')} ({len(all_unique_additives)} {tr('unique_additives_label')})...",
                                )
                                status_box.write(
                                    f"🧪 **{tr('mining_stage_pubchem')}** ({len(all_unique_additives)} {tr('unique_additives_label')})..."
                                )
                                lit_engine = LiteratureDiscoveryEngine(
                                    gemini_api_key=active_gemini_key,
                                    llm_model=active_model,
                                )

                                lit_progress_bar.progress(0.85, text=f"🧠 {tr('mining_stage_consensus')}...")
                                status_box.write(f"🧠 **{tr('mining_stage_consensus')}**...")
                                t1_cands, t2_cands = lit_engine.generate_two_tier_candidates(
                                    all_unique_additives, use_pubchem=True
                                )
                                for tc in t1_cands:
                                    tc.similarity_metric = "Direct Literature Extraction"
                                    tc.provenance = "online_mined"
                                    matched_title = additive_to_paper_title.get(
                                        tc.name.lower().strip(), "Mined Literature Paper"
                                    )
                                    tc.source_paper_title = tc.source_paper_title or matched_title
                                    tc.rationale = f"Extracted from literature paper: {matched_title}"
                                for tc2 in t2_cands:
                                    tc2.provenance = tc2.provenance or "curated"
                                _merge_candidates_into_session(
                                    t1_cands, t2_cands, prompt_on_conflict=not is_fetch_next
                                )

                                lit_progress_bar.progress(0.92, text=f"📊 {tr('mining_stage_finalizing')}...")
                                status_box.write(f"📊 **{tr('mining_stage_finalizing')}**...")
                                st.session_state["extracted_additives"] = all_unique_additives
                                st.session_state["literature_search_results"] = combined_found
                                st.session_state["literature_mined_records"] = combined_records
                                st.session_state["last_executed_lit_query"] = q_text
                                st.session_state["lit_search_offset"] = query_offset + max(search_limit, len(found))
                                st.session_state["paper_search_offset"] = st.session_state["lit_search_offset"]

                                # Cache CSV/XLSX downloads keyed by content hash (not len!)
                                rec_hash = _hash_mined_records(combined_records)
                                st.session_state["cached_mined_lit_csv"] = generate_mined_literature_csv(combined_records)
                                st.session_state["cached_mined_lit_xlsx"] = generate_mined_literature_xlsx(combined_records)
                                st.session_state["cached_mined_lit_hash"] = rec_hash

                                lit_progress_bar.progress(1.0, text=tr("mining_reassuring_render_notice"))

                                if is_fetch_next:
                                    toast_msg = tr(
                                        "mining_fetch_next_success",
                                        new_count=len(mined_records),
                                        total_papers=len(combined_found),
                                        total_additives=len(all_unique_additives),
                                    )
                                    st.toast(toast_msg, icon="📚")
                                else:
                                    if len(all_unique_additives) >= 1:
                                        first_add = all_unique_additives[0]
                                        opt_c = getattr(first_add, "optimal_concentration", None)
                                        if opt_c and getattr(opt_c, "value", None) is not None:
                                            _c_mM, _raw_v, _raw_u, _is_molar, _u_warn = resolve_concentration_to_mM(
                                                value=opt_c.value,
                                                unit=getattr(opt_c, "unit", None),
                                                smiles=getattr(first_add, "smiles", None),
                                                raw_text=getattr(opt_c, "raw_text", None),
                                                fallback_conc_mM=10.0,
                                            )
                                            if _is_molar:
                                                toast_conc = f"{_c_mM:.1f} mM"
                                            else:
                                                toast_conc = f"{_raw_v:g} {_raw_u}"
                                        else:
                                            toast_conc = "10.0 mM (default)"
                                        bc = getattr(first_add, "battery_context", None)
                                        ext_salt = (
                                            bc.baseline_electrolyte
                                            if (bc and getattr(bc, "baseline_electrolyte", None))
                                            else "Unspecified / Not reported"
                                        )
                                        st.session_state["last_extracted_notice"] = tr(
                                            "extraction_success_toast",
                                            name=first_add.name,
                                            conc=toast_conc,
                                            parent=format_chem_formula(ext_salt),
                                        )
                                        if not is_formulation_reminder_hidden():
                                            st.session_state["show_formulation_reminder_modal"] = True
                                status_box.update(
                                    label=f"✅ {tr('mining_status_complete', count=len(combined_records))} ({len(all_unique_additives)} {tr('unique_additives_label')})",
                                    state="complete",
                                    expanded=False,
                                )
                            else:
                                st.session_state["literature_search_results"] = []
                                st.session_state["literature_mined_records"] = []
                                status_box.update(
                                    label=f"ℹ️ {tr('mining_stopped_no_papers_notice')}",
                                    state="complete",
                                    expanded=True,
                                )
                        except Exception as lit_exc:
                            logger.exception("Online literature search & extraction failed")
                            status_box.update(
                                label="❌ Literature search / extraction failed",
                                state="error",
                                expanded=True,
                            )
                            st.error(
                                f"Literature search or chemical extraction encountered an error: {lit_exc}. "
                                "Please verify your network connection, API key, or search query and retry."
                            )
                else:
                    if not is_appending:
                        st.session_state["literature_search_results"] = []
                        st.session_state["literature_mined_records"] = []
                    st.warning(tr("search_query_empty_warning"))

            # Surface live search API warnings & Gemini extraction fallback notices prominently
            if st.session_state.get("literature_last_search_warning"):
                st.warning(f"⚠️ {st.session_state['literature_last_search_warning']}")
            if st.session_state.get("literature_last_extraction_warning"):
                st.warning(st.session_state["literature_last_extraction_warning"])

            # Transient toast notification if an additive was just extracted & transferred
            if "last_extracted_notice" in st.session_state:
                notice_text = st.session_state.pop("last_extracted_notice")
                st.toast(notice_text, icon="🧪")

            discovered_papers: List[PaperMetadata] = st.session_state.get("literature_search_results", [])
            mined_records: List[Dict[str, Any]] = st.session_state.get("literature_mined_records", [])

            if "literature_search_results" in st.session_state and not discovered_papers and not mined_records:
                query_val = st.session_state.get("literature_search_query", "").strip()
                if query_val:
                    st.info(tr("no_papers_found_for_query", query=query_val))

            # UI Pagination (10 Cards per Page) — never auto-triggers blocking extraction on rerun
            total_items = len(mined_records)
            if total_items > 0:
                PAGE_SIZE = 10
                total_pages = max(1, (total_items + PAGE_SIZE - 1) // PAGE_SIZE)
                current_page = st.session_state.get("lit_search_current_page", 1)
                if current_page > total_pages:
                    current_page = total_pages
                    st.session_state["lit_search_current_page"] = current_page
                if current_page < 1:
                    current_page = 1
                    st.session_state["lit_search_current_page"] = current_page

                start_idx = (current_page - 1) * PAGE_SIZE
                end_idx = min(total_items, current_page * PAGE_SIZE)

                st.markdown(
                    f'<div style="margin: 4px 0 12px 0; font-size: 0.88rem; color: inherit;">'
                    f'ℹ️ {escape_html(tr("results_count_found", count=total_items))}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # Dataset Action Bar: Download CSV, Download XLSX, Fetch Next, Reset Dataset
                cur_records_hash = _hash_mined_records(mined_records)
                cached_hash = st.session_state.get("cached_mined_lit_hash")
                if cached_hash == cur_records_hash and "cached_mined_lit_csv" in st.session_state and "cached_mined_lit_xlsx" in st.session_state:
                    csv_bytes = st.session_state["cached_mined_lit_csv"]
                    xlsx_bytes = st.session_state["cached_mined_lit_xlsx"]
                else:
                    csv_bytes = generate_mined_literature_csv(mined_records)
                    xlsx_bytes = generate_mined_literature_xlsx(mined_records)
                    st.session_state["cached_mined_lit_csv"] = csv_bytes
                    st.session_state["cached_mined_lit_xlsx"] = xlsx_bytes
                    st.session_state["cached_mined_lit_hash"] = cur_records_hash

                col_d1, col_d2, col_d3, col_d4 = st.columns([1.3, 1.3, 1.7, 0.9], vertical_alignment="center")
                q_slug = re.sub(r'[^a-zA-Z0-9]+', '_', st.session_state.get("literature_search_query", "Literature")).strip('_') or "Literature"
                with col_d1:
                    st.download_button(
                        f"📥 {tr('btn_download_lit_csv')}",
                        data=csv_bytes,
                        file_name=f"MAP_Literature_{q_slug}_{total_items}Papers.csv",
                        mime="text/csv",
                        key="btn_dl_mined_lit_csv",
                        width="stretch",
                    )
                with col_d2:
                    st.download_button(
                        f"📊 {tr('btn_download_lit_xlsx')}",
                        data=xlsx_bytes,
                        file_name=f"MAP_Literature_{q_slug}_{total_items}Papers.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key="btn_dl_mined_lit_xlsx",
                        width="stretch",
                    )
                with col_d3:
                    fetch_cnt = search_limit if isinstance(search_limit, int) else 25
                    if st.button(
                        f"➕ {tr('btn_fetch_next_papers', count=fetch_cnt)}",
                        key="btn_fetch_next_papers_top",
                        help=tr("btn_fetch_next_help"),
                        width="stretch",
                    ):
                        st.session_state["trigger_literature_fetch_next"] = True
                        st.rerun()
                with col_d4:
                    if st.button(
                        f"🗑️ {tr('btn_clear_lit_dataset')}",
                        key="btn_clear_lit_dataset_action",
                        help=tr("btn_clear_lit_dataset_help"),
                        width="stretch",
                    ):
                        st.session_state["literature_search_results"] = []
                        st.session_state["literature_mined_records"] = []
                        st.session_state["lit_search_offset"] = 0
                        st.session_state["paper_search_offset"] = 0
                        st.session_state.pop("literature_last_search_warning", None)
                        st.session_state.pop("literature_last_extraction_warning", None)
                        st.session_state.pop("cached_mined_lit_hash", None)
                        st.toast(tr("mining_dataset_reset_toast"), icon="🗑️")
                        st.rerun()

                st.markdown('<div style="margin-bottom: 8px;"></div>', unsafe_allow_html=True)

                # Navigation Controls (Top)
                col_prev, col_info, col_next = st.columns([1.2, 2.6, 1.2], vertical_alignment="center")
                with col_prev:
                    if st.button(
                        f"◀ {tr('pagination_prev')}",
                        key="lit_prev_page_top",
                        disabled=(current_page <= 1),
                        width="stretch",
                    ):
                        st.session_state["lit_search_current_page"] = current_page - 1
                        st.rerun()
                with col_info:
                    st.markdown(
                        f'<div style="text-align: center; font-weight: 600; font-size: 0.92rem; color: inherit; padding: 4px 0;">'
                        f'{escape_html(tr("pagination_page_info", page=current_page, total_pages=total_pages, start=start_idx + 1, end=end_idx, total_items=total_items))}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with col_next:
                    if st.button(
                        f"{tr('pagination_next')} ▶",
                        key="lit_next_page_top",
                        disabled=(current_page >= total_pages),
                        width="stretch",
                    ):
                        st.session_state["lit_search_current_page"] = current_page + 1
                        st.rerun()

                st.markdown('<div style="margin-bottom: 12px;"></div>', unsafe_allow_html=True)

                # Render 10 Cards for Current Page with strict HTML escaping, DOI validation, & persistent expanders
                seen_page_exp_keys: set = set()
                for idx in range(start_idx, end_idx):
                    item_rec = mined_records[idx]
                    paper = item_rec["paper"]
                    paper_additives = item_rec.get("additives") or (
                        [item_rec["additive"]] if item_rec.get("additive") is not None else []
                    )
                    ext_item = paper_additives[0] if paper_additives else None

                    authors_str = ", ".join(paper.authors) if paper.authors else "Unknown Authors"
                    venue_str = paper.venue or "Peer-Reviewed Academic Publication"
                    year_str = str(paper.year) if paper.year else "Recent"
                    is_oa = bool(paper.open_access_pdf_url)
                    doi_val = paper.doi or ""
                    valid_doi = validate_doi(doi_val)
                    safe_doi_url = build_safe_doi_url(doi_val)
                    citation_cnt = getattr(paper, "citation_count", None)

                    is_rsc = (
                        (valid_doi or "").lower().startswith("10.1039/")
                        or "royal society of chemistry" in venue_str.lower()
                        or "rsc" in venue_str.lower().split()
                    )

                    clean_title = clean_scientific_text(paper.title) or (paper.title or "Untitled Paper")
                    clean_abstract = (
                        clean_scientific_text(paper.abstract)
                        if paper.abstract
                        else tr("no_abstract_available")
                    )

                    safe_title = escape_html(clean_title)
                    safe_authors = escape_html(authors_str)
                    safe_venue = escape_html(venue_str)
                    safe_year = escape_html(year_str)

                    oa_badge = (
                        f'<span class="badge-tag badge-green">{escape_html(tr("badge_open_access"))}</span>'
                        if is_oa
                        else f'<span class="badge-tag badge-amber">{escape_html(tr("badge_subscription"))}</span>'
                    )
                    doi_badge = (
                        f'<a href="{escape_html(safe_doi_url)}" target="_blank" rel="noopener noreferrer" style="text-decoration: none;">'
                        f'<span class="badge-tag badge-teal">DOI: {escape_html(valid_doi)} ↗</span></a>'
                        if (valid_doi and safe_doi_url)
                        else ''
                    )
                    cite_badge = (
                        f'<span class="badge-tag badge-blue">Cited by {int(citation_cnt)}</span>'
                        if citation_cnt is not None
                        else ''
                    )
                    rsc_badge = (
                        f'<span class="badge-tag badge-amber" title="{escape_html(tr("rsc_abstract_notice"))}">'
                        f'⚠️ {escape_html(tr("badge_rsc_partial_abstract"))}</span>'
                        if (is_rsc and len(clean_abstract) < 300)
                        else ''
                    )

                    method_badge = ""
                    if ext_item is not None:
                        ext_method = (getattr(ext_item, "extraction_method", None) or "").strip().lower()
                        if ext_method == "heuristic":
                            method_badge = '<span class="badge-tag badge-amber">⚠️ Heuristic Fallback</span>'
                        elif ext_method == "gemini":
                            method_badge = '<span class="badge-tag badge-green">✨ Gemini AI</span>'

                    badges_html = " ".join(b for b in [oa_badge, doi_badge, cite_badge, method_badge, rsc_badge] if b)

                    if ext_item is not None:
                        safe_ext_name_html = f"<strong>{escape_html(ext_item.name)}</strong>"
                        ext_smiles = ext_item.smiles
                        ext_formula = (
                            format_chem_formula(get_chemical_formula(ext_smiles, ext_item.name))
                            if (ext_smiles or ext_item.name)
                            else ""
                        )
                        ext_formula_display = (
                            f' <span style="font-family: monospace; font-size: 0.88rem; color: #1f77b4;">({escape_html(ext_formula)})</span>'
                            if ext_formula
                            else ""
                        )

                        if ext_item.optimal_concentration and ext_item.optimal_concentration.raw_text:
                            ext_conc_html = escape_html(clean_scientific_text(ext_item.optimal_concentration.raw_text))
                        elif ext_item.optimal_concentration and ext_item.optimal_concentration.value is not None:
                            ext_conc_html = escape_html(
                                f"{ext_item.optimal_concentration.value:g} {ext_item.optimal_concentration.unit or 'mM'}"
                            )
                        else:
                            ext_conc_html = f'<span class="badge-tag badge-amber">⚠️ {escape_html(tr("card_reported_conc_unspecified"))}</span>'

                        raw_salt = (
                            ext_item.battery_context.baseline_electrolyte
                            if (ext_item.battery_context and ext_item.battery_context.baseline_electrolyte)
                            else "Unspecified / Not reported"
                        )
                        is_unspecified_salt = (
                            not raw_salt
                            or "unspecified" in str(raw_salt).lower()
                            or "not reported" in str(raw_salt).lower()
                        )
                        if is_unspecified_salt:
                            ext_salt_html = f'<span class="badge-tag badge-amber">⚠️ {escape_html(tr("baseline_salt_unspecified"))}</span>'
                        else:
                            ext_salt_html = escape_html(format_chem_formula(raw_salt))

                        ext_mech_raw = clean_scientific_text(
                            ", ".join(ext_item.primary_mechanisms)
                            if ext_item.primary_mechanisms
                            else ext_item.mechanism_summary
                        )
                        ext_mech_html = escape_html(ext_mech_raw or tr("card_mechanism_none_or_unspecified"))

                        # Render additional co-additives from multi-additive papers (rec.get("additives"))
                        co_additives_html = ""
                        if len(paper_additives) > 1:
                            co_parts = []
                            for co_a in paper_additives[1:]:
                                co_oc = getattr(co_a, "optimal_concentration", None)
                                co_c = ""
                                if co_oc and getattr(co_oc, "raw_text", None):
                                    co_c = f" ({clean_scientific_text(co_oc.raw_text)})"
                                elif co_oc and getattr(co_oc, "value", None) is not None:
                                    co_c = f" ({co_oc.value:g} {co_oc.unit or 'mM'})"
                                co_parts.append(escape_html(f"{co_a.name}{co_c}"))
                            co_additives_html = (
                                '<div style="font-size: 0.84rem; color: inherit; margin-top: 3px;">'
                                f'• <strong>Co-Additives ({len(paper_additives) - 1}):</strong> {", ".join(co_parts)}'
                                '</div>'
                            )
                    else:
                        safe_ext_name_html = f'<span class="badge-tag badge-amber">⚠️ {escape_html(tr("additive_unspecified_in_abstract"))}</span>'
                        ext_formula_display = ""
                        ext_conc_html = f'<span class="badge-tag badge-amber">⚠️ {escape_html(tr("card_reported_conc_unspecified"))}</span>'
                        salt_m = re.search(
                            r'(\d+(?:\.\d+)?\s*M)?\s*(ZnSO4|ZnSO₄|Zn\(OTf\)2|Zn\(OTf\)₂|Zn\(TFSI\)2|Zn\(TFSI\)₂|ZnCl2|ZnCl₂|Zn\(ClO4\)2|Zn\(ClO₄\)₂|Zn\(CH3COO\)2|Zn\(CH₃COO\)₂|Zn\(OAc\)2)',
                            clean_abstract,
                            re.IGNORECASE,
                        )
                        if salt_m:
                            conc_prefix = salt_m.group(1) or ""
                            ext_salt_html = escape_html(format_chem_formula(f"{conc_prefix} {salt_m.group(2)}".strip()))
                        else:
                            ext_salt_html = f'<span class="badge-tag badge-amber">⚠️ {escape_html(tr("baseline_salt_unspecified"))}</span>'
                        ext_mech_html = escape_html(tr("card_mechanism_none_or_unspecified"))
                        co_additives_html = ""

                    card_html = (
                        f'<div class="literature-paper-card">'
                        f'<div class="paper-card-title">{safe_title}</div>'
                        f'<div class="paper-card-meta">'
                        f'<strong>{safe_authors}</strong> — <em>{safe_venue}</em> ({safe_year})'
                        f'</div>'
                        f'<div style="margin-bottom: 8px;">{badges_html}</div>'
                        f'<div class="paper-analysis-box" style="margin-top: 6px; padding: 10px 14px;">'
                        f'<div style="font-size: 0.98rem; font-weight: 700; margin-bottom: 4px; color: inherit;">'
                        f'🧪 {escape_html(tr("card_extracted_additive_label"))}: {safe_ext_name_html}{ext_formula_display}'
                        f'</div>'
                        f'<div style="font-size: 0.86rem; color: inherit; margin-bottom: 3px;">'
                        f'• <strong>{escape_html(tr("card_reported_conc_label"))}:</strong> {ext_conc_html} | '
                        f'<strong>{escape_html(tr("card_baseline_salt_label"))}:</strong> {ext_salt_html}'
                        f'</div>'
                        f'<div style="font-size: 0.86rem; color: inherit;">'
                        f'• <strong>{escape_html(tr("card_mechanism_label"))}:</strong> {ext_mech_html}'
                        f'</div>'
                        f'{co_additives_html}'
                        f'</div>'
                        f'</div>'
                    )
                    st.markdown(card_html, unsafe_allow_html=True)

                    # Stable paper-ID keyed persistent_expander (survives language switches & reruns, A7-07)
                    raw_pid = (
                        str(getattr(paper, "paper_id", "") or "").strip()
                        or (valid_doi or "")
                        or hashlib.sha1((paper.title or f"paper_{idx}").encode("utf-8")).hexdigest()[:12]
                    )
                    stable_pid = re.sub(r"[^A-Za-z0-9_]+", "_", raw_pid).strip("_")[:48] or f"p_{idx}"
                    abs_exp_key = f"lit_abs_exp_{stable_pid}"
                    if abs_exp_key in seen_page_exp_keys:
                        abs_exp_key = f"{abs_exp_key}_{idx}"
                    seen_page_exp_keys.add(abs_exp_key)

                    exp_abs = persistent_expander(
                        f"📄 {tr('view_abstract_label')} — {clean_title[:65]}...",
                        state_key=abs_exp_key,
                        default_expanded=False,
                    )
                    if exp_abs.open:
                        with exp_abs:
                            if is_rsc and len(clean_abstract) < 300:
                                st.markdown(
                                    f'<div style="background-color: rgba(255, 193, 7, 0.12); border-left: 4px solid #ffc107; '
                                    f'padding: 8px 12px; margin-bottom: 10px; border-radius: 4px; font-size: 0.86rem; color: inherit;">'
                                    f'⚠️ <strong>{escape_html(tr("badge_rsc_partial_abstract"))}:</strong> {escape_html(tr("rsc_abstract_notice"))}'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                            safe_abstract_html = escape_html(clean_abstract).replace("\n", "<br>")
                            st.markdown(
                                f'<div class="paper-abstract-box">{safe_abstract_html}</div>',
                                unsafe_allow_html=True,
                            )

                    st.markdown('<div style="margin-bottom: 12px;"></div>', unsafe_allow_html=True)

                # Navigation Controls (Bottom, if total_pages > 1)
                if total_pages > 1:
                    st.markdown('<div style="margin-top: 14px;"></div>', unsafe_allow_html=True)
                    col_prev_b, col_info_b, col_next_b = st.columns([1.2, 2.6, 1.2], vertical_alignment="center")
                    with col_prev_b:
                        if st.button(
                            f"◀ {tr('pagination_prev')}",
                            key="lit_prev_page_bot",
                            disabled=(current_page <= 1),
                            width="stretch",
                        ):
                            st.session_state["lit_search_current_page"] = current_page - 1
                            st.rerun()
                    with col_info_b:
                        st.markdown(
                            f'<div style="text-align: center; font-weight: 600; font-size: 0.92rem; color: inherit; padding: 4px 0;">'
                            f'{escape_html(tr("pagination_page_info", page=current_page, total_pages=total_pages, start=start_idx + 1, end=end_idx, total_items=total_items))}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                    with col_next_b:
                        if st.button(
                            f"{tr('pagination_next')} ▶",
                            key="lit_next_page_bot",
                            disabled=(current_page >= total_pages),
                            width="stretch",
                        ):
                            st.session_state["lit_search_current_page"] = current_page + 1
                            st.rerun()

                st.markdown('<div style="margin-top: 14px;"></div>', unsafe_allow_html=True)
                col_bot_f1, col_bot_f2 = st.columns([3, 1], vertical_alignment="center")
                with col_bot_f1:
                    fetch_cnt = search_limit if isinstance(search_limit, int) else 25
                    if st.button(
                        f"➕ {tr('btn_fetch_next_papers', count=fetch_cnt)}",
                        key="btn_fetch_next_papers_bot",
                        help=tr("btn_fetch_next_help"),
                        width="stretch",
                    ):
                        st.session_state["trigger_literature_fetch_next"] = True
                        st.rerun()
                with col_bot_f2:
                    if st.button(
                        f"🗑️ {tr('btn_clear_lit_dataset')}",
                        key="btn_clear_lit_dataset_bot",
                        help=tr("btn_clear_lit_dataset_help"),
                        width="stretch",
                    ):
                        st.session_state["literature_search_results"] = []
                        st.session_state["literature_mined_records"] = []
                        st.session_state["lit_search_offset"] = 0
                        st.session_state["paper_search_offset"] = 0
                        st.session_state.pop("literature_last_search_warning", None)
                        st.session_state.pop("literature_last_extraction_warning", None)
                        st.session_state.pop("cached_mined_lit_hash", None)
                        st.toast(tr("mining_dataset_reset_toast"), icon="🗑️")
                        st.rerun()

        with lit_input_tabs[1]:
            # -------------------------------------------------------------------------
            # 2. Batch Multi-PDF Document Ingestion & Chemical Entity Extraction
            # -------------------------------------------------------------------------
            st.markdown(
                f'<div class="section-title">📄 {escape_html(tr("sec_batch_pdf_title"))}</div>',
                unsafe_allow_html=True,
            )
            st.caption(tr("sec_batch_pdf_desc"))
            st.info(tr("batch_pdf_online_opt_notice"))

            cur_active_gemini_model = str(st.session_state.get("gemini_selected_model") or _DEFAULT_GEMINI_MODEL)
            has_gemini_k = bool(_get_active_gemini_api_key())
            if has_gemini_k:
                st.markdown(
                    f'<div style="font-size: 0.88rem; font-weight: 600; padding: 6px 12px; '
                    f'background: rgba(46, 204, 113, 0.12); border-left: 4px solid #2ecc71; '
                    f'border-radius: 4px; margin-bottom: 8px;">'
                    f'{tr("engine_status_gemini_active", model=escape_html(cur_active_gemini_model))}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div style="font-size: 0.88rem; font-weight: 600; padding: 6px 12px; '
                    f'background: rgba(241, 196, 15, 0.12); border-left: 4px solid #f1c40f; '
                    f'border-radius: 4px; margin-bottom: 8px;">'
                    f'{tr("engine_status_offline_heuristic")}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            uploader_version = st.session_state.get("batch_pdf_uploader_version", 0)
            uploader_key = "upload_batch_pdf" if uploader_version == 0 else f"upload_batch_pdf_{uploader_version}"

            uploaded_pdfs = st.file_uploader(
                tr("upload_batch_pdf_label"),
                type=["pdf"],
                accept_multiple_files=True,
                key=uploader_key,
                help=tr("upload_batch_pdf_help"),
            )
            st.caption(tr("pdf_batch_guardrail_tip"))

            if uploaded_pdfs and len(uploaded_pdfs) > 25:
                st.warning(tr("pdf_batch_limit_warning", count=len(uploaded_pdfs)))

            if is_demo:
                load_sample_pdf_btn = st.button(
                    f"📑 {tr('btn_load_sample_pdf')}",
                    key="btn_load_sample_pdf",
                    width="stretch",
                    help=tr("btn_load_sample_pdf_help"),
                )
            else:
                load_sample_pdf_btn = False

            col_act1, col_act2, col_act3 = st.columns([1.15, 0.85, 1.35], vertical_alignment="center")
            with col_act1:
                batch_process_btn = st.button(
                    f"⚡ {tr('btn_process_batch_pdfs')}",
                    key="btn_process_batch_pdfs",
                    type="primary",
                    width="stretch",
                )
            with col_act2:
                clear_pdfs_btn = st.button(
                    f"🗑️ {tr('btn_clear_uploaded_pdfs')}",
                    key="btn_clear_uploaded_pdfs",
                    width="stretch",
                    help=tr("btn_clear_uploaded_pdfs_help"),
                )
            with col_act3:
                _render_gemini_settings_popover("batch_pdf")

            if clear_pdfs_btn:
                st.session_state["batch_pdf_uploader_version"] = uploader_version + 1
                st.session_state["batch_pdf_extractions"] = []
                st.session_state.pop("cached_batch_pdf_hash", None)
                if st.session_state.get("suggested_source") == "pdf_database":
                    st.session_state["mined_literature_additives"] = []
                    st.session_state["extracted_additives"] = []
                    st.session_state["ai_suggested_additives"] = []
                    st.session_state["suggested_candidates"] = []
                    st.session_state["suggested_source"] = "none"
                st.session_state["batch_pdf_cleared_toast"] = True
                st.rerun()

            if st.session_state.pop("batch_pdf_cleared_toast", False):
                st.success(f"🗑️ {tr('batch_pdf_cleared_notice')}")

            trigger_batch_process = batch_process_btn or load_sample_pdf_btn
            if trigger_batch_process:
                st.session_state.pop("bridged_additive_name", None)
                st.session_state["show_formulation_reminder_modal"] = False
                files_to_process = []
                if load_sample_pdf_btn:
                    if _SAMPLE_PDF_PATH.exists():
                        sample_bytes = _SAMPLE_PDF_PATH.read_bytes()
                        sample_stream = io.BytesIO(sample_bytes)
                        sample_stream.name = _SAMPLE_PDF_PATH.name
                        files_to_process = [sample_stream]
                    else:
                        st.error(
                            f"Benchmark sample PDF not found at `{_SAMPLE_PDF_PATH.name}`. "
                            "Please upload a research paper PDF manually."
                        )
                elif uploaded_pdfs:
                    files_to_process = list(uploaded_pdfs)

                if files_to_process:
                    progress_bar = st.progress(0.0)
                    status_text = st.empty()
                    batch_results: List[Dict[str, Any]] = []
                    extracted_additives_list: List[Any] = []
                    pdf_errors: List[str] = []
                    active_model = str(st.session_state.get("gemini_selected_model") or _DEFAULT_GEMINI_MODEL)
                    active_batch_gemini_key = _get_active_gemini_api_key()
                    extractor = PaperExtractor(api_key=active_batch_gemini_key, model_name=active_model)
                    lit_engine = LiteratureDiscoveryEngine(
                        gemini_api_key=active_batch_gemini_key,
                        llm_model=active_model,
                    )

                    # Stage 1: Parse PDFs and extract additives (NO PubChem lookup inside loop -> deduplicated!)
                    for i, pdf_item in enumerate(files_to_process):
                        fname = getattr(pdf_item, "name", f"document_{i+1}.pdf")
                        status_text.markdown(
                            f"🔄 {tr('batch_pdf_progress_text', filename=fname, current=i+1, total=len(files_to_process))}"
                        )
                        pct_step = 0.05 + 0.65 * (i / len(files_to_process))
                        progress_bar.progress(
                            pct_step,
                            text=f"🔄 {tr('batch_pdf_progress_text', filename=fname, current=i+1, total=len(files_to_process))}",
                        )

                        try:
                            raw_text = extractor.extract_text_from_pdf(pdf_item)
                            additives, summary = extractor.extract_from_text(raw_text)
                            if active_batch_gemini_key and getattr(extractor, "last_error", None):
                                pdf_errors.append(f"{fname}: Gemini fallback ({str(extractor.last_error)[:120]})")
                        except Exception as pdf_exc:
                            logger.warning("Failed to parse/extract PDF '%s': %s", fname, pdf_exc)
                            err_msg = f"Failed to parse '{fname}': {pdf_exc}"
                            pdf_errors.append(err_msg)
                            batch_results.append({
                                "filename": fname,
                                "additive": None,
                                "suggested_analogue": None,
                                "summary": err_msg,
                                "parse_error": True,
                            })
                            progress_bar.progress(0.05 + 0.65 * ((i + 1) / len(files_to_process)))
                            continue

                        if not additives:
                            batch_results.append({
                                "filename": fname,
                                "additive": None,
                                "suggested_analogue": None,
                                "summary": summary or tr("no_additive_identified_desc"),
                            })
                        else:
                            for add in additives:
                                batch_results.append({
                                    "filename": fname,
                                    "additive": add,
                                    "suggested_analogue": None,
                                    "summary": summary,
                                })
                                extracted_additives_list.append(add)

                        progress_bar.progress(0.05 + 0.65 * ((i + 1) / len(files_to_process)))

                    # Stage 2: Single deduplicated PubChem + RDKit Two-Tier lookup across unique extracted additives
                    if extracted_additives_list:
                        progress_bar.progress(0.75, text=f"🧪 {tr('mining_stage_pubchem')}...")
                        u_pdf = []
                        s_pdf_keys = set()
                        for a in extracted_additives_list:
                            if a and getattr(a, "name", None):
                                oc = getattr(a, "optimal_concentration", None)
                                bc = getattr(a, "battery_context", None)
                                ck = normalize_condition_key(
                                    a.name,
                                    getattr(oc, "value", None) if oc else None,
                                    getattr(bc, "baseline_electrolyte", None) if bc else None,
                                    unit=getattr(oc, "unit", None) if oc else None,
                                )
                                if ck not in s_pdf_keys:
                                    s_pdf_keys.add(ck)
                                    u_pdf.append(a)
                        progress_bar.progress(0.85, text=f"🧠 {tr('mining_stage_consensus')}...")
                        try:
                            t1_cands, t2_cands = lit_engine.generate_two_tier_candidates(u_pdf, use_pubchem=True)
                            for tc in t1_cands:
                                tc.similarity_metric = "Batch PDF Ingestion"
                                tc.provenance = "batch_pdf"
                                matched_fname = next(
                                    (
                                        item["filename"]
                                        for item in batch_results
                                        if item.get("additive") and item["additive"].name.lower() == tc.name.lower()
                                    ),
                                    "Batch Ingested PDF",
                                )
                                tc.rationale = f"Extracted from batch literature PDF: {matched_fname}"
                            for tc2 in t2_cands:
                                tc2.provenance = tc2.provenance or "curated"

                            # Map top Tier-2 analogue back onto each Batch PDF row without repeating PubChem calls
                            top_by_parent: Dict[str, CandidateMolecule] = {}
                            for tc2 in t2_cands:
                                p_nm = (getattr(tc2, "parent_scaffold_name", None) or "").lower().strip()
                                if p_nm and p_nm not in top_by_parent:
                                    top_by_parent[p_nm] = tc2
                            fallback_sugg = t2_cands[0] if t2_cands else None
                            for item in batch_results:
                                add_obj = item.get("additive")
                                if add_obj is not None:
                                    item["suggested_analogue"] = top_by_parent.get(
                                        add_obj.name.lower().strip(), fallback_sugg
                                    )

                            _merge_candidates_into_session(t1_cands, t2_cands)
                            st.session_state["extracted_additives"] = u_pdf
                            st.session_state["suggested_source"] = "pdf_database"
                            if len(u_pdf) >= 1 and not is_formulation_reminder_hidden():
                                st.session_state["show_formulation_reminder_modal"] = True
                        except Exception as tier_exc:
                            logger.exception("Batch PDF candidate generation failed")
                            st.error(f"Candidate structure resolution failed: {tier_exc}")
                    else:
                        st.session_state["extracted_additives"] = []
                        st.session_state["suggested_source"] = "none"

                    if pdf_errors:
                        st.error("PDF processing warnings/errors:\n- " + "\n- ".join(pdf_errors))

                    progress_bar.progress(
                        1.0,
                        text=tr("batch_pdf_success_notice", docs_count=len(files_to_process), additives_count=len(extracted_additives_list)),
                    )
                    st.session_state["batch_pdf_extractions"] = batch_results
                    status_text.markdown(
                        f"✅ {tr('batch_pdf_success_notice', docs_count=len(files_to_process), additives_count=len(extracted_additives_list))}"
                    )

            batch_saved = st.session_state.get("batch_pdf_extractions", [])
            if batch_saved:
                st.markdown(
                    f'<div class="section-title">{escape_html(tr("batch_summary_title"))}</div>',
                    unsafe_allow_html=True,
                )
                st.caption(tr("batch_summary_caption"))

                # Interactive DataFrame summary table
                summary_table_rows = []
                for item in batch_saved:
                    add = item["additive"]
                    sugg = item.get("suggested_analogue")
                    if add is not None:
                        formula = get_chemical_formula(add.smiles or "", add.name)
                        if add.optimal_concentration and add.optimal_concentration.raw_text:
                            conc_str = clean_scientific_text(add.optimal_concentration.raw_text)
                        elif add.optimal_concentration and add.optimal_concentration.value is not None:
                            conc_str = f"{add.optimal_concentration.value:g} {add.optimal_concentration.unit or 'mM'}"
                        else:
                            conc_str = tr("card_reported_conc_unspecified")

                        raw_salt = (
                            add.battery_context.baseline_electrolyte
                            if (add.battery_context and add.battery_context.baseline_electrolyte)
                            else "Unspecified / Not reported"
                        )
                        is_unspec_salt = (
                            not raw_salt
                            or "unspecified" in str(raw_salt).lower()
                            or "not reported" in str(raw_salt).lower()
                        )
                        base_salt = tr("baseline_salt_unspecified") if is_unspec_salt else raw_salt
                        mechs_str = ", ".join(add.primary_mechanisms) if add.primary_mechanisms else (add.mechanism_summary or "")
                        sugg_source = "PubChem" if (sugg and "PubChem" in sugg.similarity_metric) else "Curated"
                        sugg_str = (
                            f"{sugg.name} ({get_chemical_formula(sugg.smiles, sugg.name)}) [Sim: {sugg.similarity_score:.2f} | {sugg_source}]"
                            if sugg
                            else "—"
                        )
                        summary_table_rows.append({
                            tr("col_pdf_filename"): item["filename"],
                            tr("col_pdf_additive"): add.name,
                            tr("col_pdf_formula"): format_chem_formula(formula),
                            tr("col_pdf_concentration"): conc_str,
                            tr("col_pdf_baseline_salt"): format_chem_formula(base_salt),
                            tr("col_pdf_mechanism"): format_chem_formula(mechs_str),
                            tr("col_pdf_suggested_additive"): sugg_str,
                        })
                    else:
                        summary_table_rows.append({
                            tr("col_pdf_filename"): item["filename"],
                            tr("col_pdf_additive"): f"⚠️ {tr('no_additive_identified_title')}",
                            tr("col_pdf_formula"): "—",
                            tr("col_pdf_concentration"): "—",
                            tr("col_pdf_baseline_salt"): "—",
                            tr("col_pdf_mechanism"): "—",
                            tr("col_pdf_suggested_additive"): "—",
                        })

                st.dataframe(
                    pd.DataFrame(summary_table_rows),
                    column_config={
                        tr("col_pdf_filename"): st.column_config.TextColumn(tr("col_pdf_filename"), width="medium"),
                        tr("col_pdf_additive"): st.column_config.TextColumn(tr("col_pdf_additive"), width="medium"),
                        tr("col_pdf_formula"): st.column_config.TextColumn(tr("col_pdf_formula"), width="small"),
                        tr("col_pdf_concentration"): st.column_config.TextColumn(tr("col_pdf_concentration"), width="small"),
                        tr("col_pdf_baseline_salt"): st.column_config.TextColumn(tr("col_pdf_baseline_salt"), width="small"),
                        tr("col_pdf_mechanism"): st.column_config.TextColumn(tr("col_pdf_mechanism"), width="medium"),
                        tr("col_pdf_suggested_additive"): st.column_config.TextColumn(tr("col_pdf_suggested_additive"), width="medium"),
                    },
                    hide_index=True,
                    width="stretch",
                    height=min(240, 45 + len(summary_table_rows) * 35),
                    alt="Summary table of electrolyte additives, concentrations, baseline salts, and mechanisms extracted from uploaded PDFs",
                )

                col_b_dl1, col_b_dl2 = st.columns(2)
                batch_cache_hash = _hash_mined_records(batch_saved)
                if (
                    st.session_state.get("cached_batch_pdf_hash") == batch_cache_hash
                    and "cached_batch_pdf_csv" in st.session_state
                    and "cached_batch_pdf_xlsx" in st.session_state
                ):
                    b_csv_bytes = st.session_state["cached_batch_pdf_csv"]
                    b_xlsx_bytes = st.session_state["cached_batch_pdf_xlsx"]
                else:
                    b_csv_bytes = generate_mined_literature_csv(batch_saved)
                    b_xlsx_bytes = generate_mined_literature_xlsx(batch_saved)
                    st.session_state["cached_batch_pdf_csv"] = b_csv_bytes
                    st.session_state["cached_batch_pdf_xlsx"] = b_xlsx_bytes
                    st.session_state["cached_batch_pdf_hash"] = batch_cache_hash
                with col_b_dl1:
                    st.download_button(
                        f"📥 {tr('btn_download_batch_pdf_csv')}",
                        data=b_csv_bytes,
                        file_name=f"MAP_Batch_PDF_Summary_{len(batch_saved)}Docs.csv",
                        mime="text/csv",
                        key="btn_dl_batch_pdf_csv",
                        width="stretch",
                    )
                with col_b_dl2:
                    st.download_button(
                        f"📊 {tr('btn_download_batch_pdf_xlsx')}",
                        data=b_xlsx_bytes,
                        file_name=f"MAP_Batch_PDF_Dossier_{len(batch_saved)}Docs.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key="btn_dl_batch_pdf_xlsx",
                        width="stretch",
                    )

                # Detailed Cards with Direct "Apply as Active Additive" Action Buttons (strict HTML escaping)
                for b_idx, item in enumerate(batch_saved):
                    add = item["additive"]
                    fname = item["filename"]
                    sugg = item.get("suggested_analogue")
                    safe_fname = escape_html(fname)

                    if add is None:
                        safe_sum = escape_html(item.get("summary") or tr("no_additive_identified_desc"))
                        card_html = (
                            f'<div class="callout-box" style="border-left-color: #f7b731; margin-bottom: 12px;">'
                            f'<div style="font-size: 0.95rem; font-weight: 700; color: inherit; margin-bottom: 4px;">'
                            f'📄 <em>{safe_fname}</em> ➔ ⚠️ {escape_html(tr("no_additive_identified_title"))}'
                            f'</div>'
                            f'<div style="font-size: 0.85rem; color: inherit;">'
                            f'{safe_sum}'
                            f'</div>'
                            f'</div>'
                        )
                        st.markdown(card_html, unsafe_allow_html=True)
                        continue

                    formula = format_chem_formula(get_chemical_formula(add.smiles or "", add.name))
                    formula_disp = f" ({escape_html(formula)})" if formula else ""
                    if add.optimal_concentration and add.optimal_concentration.raw_text:
                        conc_html = escape_html(clean_scientific_text(add.optimal_concentration.raw_text))
                    elif add.optimal_concentration and add.optimal_concentration.value is not None:
                        conc_html = escape_html(
                            f"{add.optimal_concentration.value:g} {add.optimal_concentration.unit or 'mM'}"
                        )
                    else:
                        conc_html = f'<span class="badge-tag badge-amber">⚠️ {escape_html(tr("card_reported_conc_unspecified"))}</span>'

                    raw_salt = (
                        add.battery_context.baseline_electrolyte
                        if (add.battery_context and add.battery_context.baseline_electrolyte)
                        else "Unspecified / Not reported"
                    )
                    is_unspec_salt = (
                        not raw_salt
                        or "unspecified" in str(raw_salt).lower()
                        or "not reported" in str(raw_salt).lower()
                    )
                    if is_unspec_salt:
                        salt_html = f'<span class="badge-tag badge-amber">⚠️ {escape_html(tr("baseline_salt_unspecified"))}</span>'
                    else:
                        salt_html = escape_html(format_chem_formula(raw_salt))

                    mechs_str = format_chem_formula(
                        clean_scientific_text(
                            ", ".join(add.primary_mechanisms) if add.primary_mechanisms else add.mechanism_summary
                        )
                    )
                    evidence = clean_scientific_text(add.extraction_evidence or add.mechanism_summary or item.get("summary", ""))
                    pdf_ext_method = (getattr(add, "extraction_method", None) or "").strip().lower()
                    pdf_method_badge = (
                        '<span class="badge-tag badge-amber">⚠️ Heuristic Fallback</span>'
                        if pdf_ext_method == "heuristic"
                        else ('<span class="badge-tag badge-green">✨ Gemini AI</span>' if pdf_ext_method == "gemini" else "")
                    )

                    sugg_section_html = ""
                    if sugg:
                        sugg_formula = format_chem_formula(get_chemical_formula(sugg.smiles, sugg.name))
                        source_badge = (
                            '<span class="badge-tag badge-teal">PubChem Live</span>'
                            if 'PubChem' in sugg.similarity_metric
                            else '<span class="badge-tag badge-teal">Curated Database</span>'
                        )
                        sugg_esol_ok, _ = is_esol_applicable(sugg.smiles, sugg.logs) if sugg.smiles else (False, "")
                        sugg_logs_disp = f"{sugg.logs:.2f}" if (sugg.logs is not None and sugg_esol_ok) else "N/A"
                        sugg_section_html = (
                            f'<div style="margin-top: 8px; padding-top: 6px; border-top: 1px dashed rgba(128,128,128,0.3); font-size: 0.88rem;">'
                            f'✨ <strong>{escape_html(tr("suggested_analogue_card_label"))}:</strong> '
                            f'<strong>{escape_html(sugg.name)}</strong> ({escape_html(sugg_formula)}) {source_badge} '
                            f'— <span class="badge-tag badge-purple">Tanimoto: {sugg.similarity_score:.2f}</span> '
                            f'<span class="badge-tag badge-blue">Delaney ESOL LogS: {escape_html(sugg_logs_disp)}</span>'
                            f'<div style="font-size: 0.80rem; margin-top: 2px;"><em>{escape_html(clean_scientific_text(sugg.rationale or ""))}</em></div>'
                            f'</div>'
                        )

                    card_html = (
                        f'<div class="paper-analysis-box">'
                        f'<div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px;">'
                        f'<div style="font-size: 1.0rem; font-weight: 700; color: inherit;">'
                        f'📄 <em>{safe_fname}</em> ➔ <strong>{escape_html(add.name)}</strong>{formula_disp}'
                        f'</div>'
                        f'<div>{pdf_method_badge} <span class="badge-tag badge-teal">{salt_html}</span></div>'
                        f'</div>'
                        f'<div style="font-size: 0.88rem; color: inherit; margin-bottom: 4px;">'
                        f'• <strong>{escape_html(tr("extracted_optimal_conc"))}:</strong> {conc_html} | '
                        f'<strong>{escape_html(tr("extracted_baseline_salt"))}:</strong> {salt_html}'
                        f'</div>'
                        f'<div style="font-size: 0.88rem; color: inherit; margin-bottom: 6px;">'
                        f'• <strong>{escape_html(tr("extracted_mechanisms"))}:</strong> {escape_html(mechs_str)}'
                        f'</div>'
                        f'<div style="font-size: 0.82rem; color: inherit;">'
                        f'<em>{escape_html(evidence)}</em>'
                        f'</div>'
                        f'{sugg_section_html}'
                        f'</div>'
                    )
                    st.markdown(card_html, unsafe_allow_html=True)

                    col_b_act1, col_b_act2 = st.columns(2)
                    with col_b_act1:
                        if st.button(
                            f"🚀 {tr('btn_apply_pdf_additive')}: {add.name}",
                            key=f"btn_apply_pdf_{b_idx}",
                            type="primary",
                            width="stretch",
                            help=tr("btn_apply_pdf_additive_help"),
                        ):
                            ext_name = add.name
                            ext_smiles = add.smiles
                            if not ext_smiles:
                                matching = next(
                                    (a["smiles"] for a in CURATED_ZIB_ADDITIVES if a["name"].lower() == ext_name.lower()),
                                    None,
                                )
                                ext_smiles = matching or ""
                            mol_pdf = Chem.MolFromSmiles(ext_smiles, sanitize=True) if ext_smiles else None
                            if mol_pdf is not None and mol_pdf.GetNumAtoms() == 0:
                                mol_pdf = None
                            desc = compute_mol_descriptors(mol_pdf) if mol_pdf is not None else None
                            mw_pdf = desc["molecular_weight"] if desc else None
                            esol = desc["logs"] if (desc and desc.get("esol_applicable")) else None

                            has_rep_conc = bool(add.optimal_concentration and add.optimal_concentration.value is not None)
                            unit_warn_pdf: Optional[str] = None
                            if has_rep_conc:
                                ext_conc, pub_raw_pdf, pub_unit_pdf, is_molar_pdf, unit_warn_pdf = resolve_concentration_to_mM(
                                    value=add.optimal_concentration.value,
                                    unit=add.optimal_concentration.unit,
                                    smiles=ext_smiles or None,
                                    mw=mw_pdf,
                                    raw_text=add.optimal_concentration.raw_text,
                                    fallback_conc_mM=10.0,
                                )
                                if is_molar_pdf:
                                    rep_conc_val = float(ext_conc)
                                    rep_conc_unit = "mM"
                                else:
                                    # Preserve exact reported wt%/vol% on CandidateMolecule; never stamp 'mM'
                                    rep_conc_val = float(pub_raw_pdf)
                                    rep_conc_unit = pub_unit_pdf
                            else:
                                rep_conc_val = None
                                rep_conc_unit = None
                                pub_raw_pdf = 10.0
                                pub_unit_pdf = "mM"
                                is_molar_pdf = False
                                ext_conc = 10.0

                            raw_salt_apply = (
                                add.battery_context.baseline_electrolyte
                                if (add.battery_context and add.battery_context.baseline_electrolyte)
                                else "Unspecified / Not reported"
                            )
                            is_unspec_apply = (
                                not raw_salt_apply
                                or "unspecified" in str(raw_salt_apply).lower()
                                or "not reported" in str(raw_salt_apply).lower()
                            )
                            ext_salt = "2 M ZnSO4" if is_unspec_apply else format_chem_formula(raw_salt_apply)
                            cand_salt_store = "Unspecified / Not reported" if is_unspec_apply else format_chem_formula(raw_salt_apply)

                            custom_list = st.session_state.get("custom_additives", [])
                            if not any(a["name"].lower() == ext_name.lower() for a in CURATED_ZIB_ADDITIVES + custom_list):
                                custom_list.append({"name": ext_name, "smiles": ext_smiles})
                                st.session_state["custom_additives"] = custom_list

                            existing_t1 = st.session_state.get("mined_literature_additives", [])
                            found_t1 = next((c for c in existing_t1 if c.name.lower() == ext_name.lower()), None)
                            if not found_t1:
                                new_t1 = CandidateMolecule(
                                    name=ext_name,
                                    smiles=ext_smiles,
                                    similarity_score=1.0,
                                    similarity_metric="Batch PDF Ingestion",
                                    molecular_weight=desc["molecular_weight"] if desc else 0.0,
                                    logp=desc["logp"] if desc else 0.0,
                                    logs=esol,
                                    tpsa=desc["tpsa"] if desc else 0.0,
                                    hbd=desc["hbd"] if desc else 0,
                                    hba=desc["hba"] if desc else 0,
                                    rotatable_bonds=desc["rotatable_bonds"] if desc else 0,
                                    reported_concentration=rep_conc_val,
                                    reported_concentration_unit=rep_conc_unit,
                                    parent_baseline_electrolyte=cand_salt_store,
                                    is_literature_additive=True,
                                    provenance="batch_pdf",
                                    rationale=f"Extracted from batch literature PDF: {fname}",
                                )
                                existing_t1.insert(0, new_t1)
                                st.session_state["mined_literature_additives"] = existing_t1
                            else:
                                found_t1.similarity_metric = "Batch PDF Ingestion"
                                found_t1.provenance = "batch_pdf"
                                found_t1.rationale = f"Extracted from batch literature PDF: {fname}"
                                found_t1.reported_concentration = rep_conc_val
                                found_t1.reported_concentration_unit = rep_conc_unit
                                found_t1.parent_baseline_electrolyte = cand_salt_store
                                found_t1.logs = esol

                            st.session_state["active_step2_tier_tab"] = "tier1"
                            st.session_state["is_active_baseline_unspecified"] = (
                                (not has_rep_conc) or is_unspec_apply or bool(unit_warn_pdf)
                            )
                            st.session_state["tab2_mol_select"] = ext_name
                            st.session_state["_last_inspect_mol_select"] = ext_name
                            st.session_state["selected_additive_name"] = ext_name
                            st.session_state["selected_tier1_name"] = ext_name
                            for t1_i, c in enumerate(st.session_state.get("mined_literature_additives", [])):
                                if c.name.lower() == ext_name.lower():
                                    st.session_state["last_tier1_choice"] = t1_i
                                    st.session_state["last_bottom_tier1_choice"] = t1_i
                                    st.session_state["pending_tier1_choice"] = t1_i
                                    st.session_state["pending_tier1_bottom_choice"] = t1_i
                                    st.session_state["step2_tier1_current_page"] = (t1_i // 6) + 1
                                    break
                            st.session_state["custom_additive_name"] = ext_name
                            st.session_state["custom_smiles"] = ext_smiles
                            st.session_state["tab2_custom_additive_name_input"] = ext_name
                            st.session_state["tab2_custom_smiles_input"] = ext_smiles
                            st.session_state["last_suggested_choice"] = st.session_state.get("selected_suggested_idx", 0)
                            st.session_state["published_conc_input"] = float(ext_conc)
                            st.session_state["parent_electrolyte_input"] = ext_salt

                            sync_pdf_ok = False
                            try:
                                new_anchor_pdf, _, _ = sync_custom_formulation_pipeline(
                                    additive_name=ext_name,
                                    published_conc_mM=float(ext_conc),
                                    parent_electrolyte=ext_salt,
                                    target_electrolyte=selected_target_salt,
                                    smiles=ext_smiles,
                                    doe_method=doe_method,
                                    num_samples=num_doe_samples,
                                    seed=bo_oracle_seed,
                                    rack_format=rack_format,
                                    total_volume_uL=total_vol_ul,
                                    session_state=st.session_state,
                                    update_custom=(not is_demo),
                                )
                                if unit_warn_pdf:
                                    new_anchor_pdf.unit_conversion_warning = unit_warn_pdf
                                    new_anchor_pdf.published_unit = pub_unit_pdf
                                    new_anchor_pdf.published_concentration = float(pub_raw_pdf)
                                    st.session_state["unit_conversion_warning"] = unit_warn_pdf
                                else:
                                    st.session_state.pop("unit_conversion_warning", None)
                                st.session_state["bridged_additive_name"] = ext_name
                                if has_rep_conc and is_molar_pdf:
                                    toast_pdf_conc = f"{ext_conc:.1f} mM"
                                elif has_rep_conc and not is_molar_pdf:
                                    toast_pdf_conc = f"{pub_raw_pdf:g} {pub_unit_pdf} (exploratory {ext_conc:.1f} mM)"
                                else:
                                    toast_pdf_conc = f"{ext_conc:.1f} mM (assumed)"
                                st.session_state["last_extracted_notice"] = tr(
                                    "extraction_success_toast",
                                    name=ext_name,
                                    conc=toast_pdf_conc,
                                    parent=format_chem_formula(ext_salt),
                                )
                                sync_pdf_ok = True
                            except Exception as sync_exc:
                                st.error(f"Failed to synchronize formulation pipeline for '{ext_name}': {sync_exc}")
                            if sync_pdf_ok:
                                st.rerun()

                    with col_b_act2:
                        if sugg:
                            if st.button(
                                f"✨ {tr('btn_apply_suggested_pdf_additive', name=sugg.name)}",
                                key=f"btn_apply_sugg_{b_idx}",
                                width="stretch",
                                help=tr("btn_apply_suggested_pdf_additive_help"),
                            ):
                                custom_list = st.session_state.get("custom_additives", [])
                                if not any(a["name"].lower() == sugg.name.lower() for a in CURATED_ZIB_ADDITIVES + custom_list):
                                    custom_list.append({"name": sugg.name, "smiles": sugg.smiles})
                                    st.session_state["custom_additives"] = custom_list

                                has_sugg_conc = bool(add.optimal_concentration and add.optimal_concentration.value is not None)
                                unit_warn_sugg: Optional[str] = None
                                if has_sugg_conc:
                                    sugg_conc, pub_raw_s, pub_unit_s, is_molar_s, unit_warn_sugg = resolve_concentration_to_mM(
                                        value=add.optimal_concentration.value,
                                        unit=add.optimal_concentration.unit,
                                        smiles=sugg.smiles or None,
                                        mw=sugg.molecular_weight if (sugg.molecular_weight and sugg.molecular_weight > 0) else None,
                                        raw_text=add.optimal_concentration.raw_text,
                                        fallback_conc_mM=10.0,
                                    )
                                else:
                                    sugg_conc = 10.0
                                    pub_raw_s = 10.0
                                    pub_unit_s = "mM"
                                    is_molar_s = False

                                raw_salt_sugg = (
                                    add.battery_context.baseline_electrolyte
                                    if (add.battery_context and add.battery_context.baseline_electrolyte)
                                    else "Unspecified / Not reported"
                                )
                                is_unspec_sugg = (
                                    not raw_salt_sugg
                                    or "unspecified" in str(raw_salt_sugg).lower()
                                    or "not reported" in str(raw_salt_sugg).lower()
                                )
                                sugg_salt = "2 M ZnSO4" if is_unspec_sugg else format_chem_formula(raw_salt_sugg)

                                sugg.provenance = sugg.provenance or "curated"
                                existing_t2 = st.session_state.get("ai_suggested_additives", [])
                                found_t2 = next((c for c in existing_t2 if c.name.lower() == sugg.name.lower()), None)
                                if not found_t2:
                                    existing_t2.insert(0, sugg)
                                    st.session_state["ai_suggested_additives"] = existing_t2
                                    st.session_state["suggested_candidates"] = existing_t2

                                st.session_state["active_step2_tier_tab"] = "tier2"
                                st.session_state["is_active_baseline_unspecified"] = (
                                    (not has_sugg_conc) or is_unspec_sugg or bool(unit_warn_sugg)
                                )
                                st.session_state["tab2_mol_select"] = sugg.name
                                st.session_state["_last_inspect_mol_select"] = sugg.name
                                st.session_state["selected_additive_name"] = sugg.name
                                st.session_state["selected_tier2_name"] = sugg.name
                                for t2_i, c in enumerate(st.session_state.get("ai_suggested_additives", [])):
                                    if c.name.lower() == sugg.name.lower():
                                        st.session_state["last_suggested_choice"] = t2_i
                                        st.session_state["last_bottom_tier2_choice"] = t2_i
                                        st.session_state["pending_tier2_choice"] = t2_i
                                        st.session_state["pending_tier2_bottom_choice"] = t2_i
                                        st.session_state["step2_tier2_current_page"] = (t2_i // 6) + 1
                                        break
                                # Sync BOTH custom_* and tab2_custom_* widget keys (fixes A7-05 snap-back)
                                st.session_state["custom_additive_name"] = sugg.name
                                st.session_state["custom_smiles"] = sugg.smiles
                                st.session_state["tab2_custom_additive_name_input"] = sugg.name
                                st.session_state["tab2_custom_smiles_input"] = sugg.smiles
                                st.session_state["published_conc_input"] = float(sugg_conc)
                                st.session_state["parent_electrolyte_input"] = sugg_salt

                                sync_sugg_ok = False
                                try:
                                    new_anchor, _, _ = sync_custom_formulation_pipeline(
                                        additive_name=sugg.name,
                                        published_conc_mM=float(sugg_conc),
                                        parent_electrolyte=sugg_salt,
                                        target_electrolyte=selected_target_salt,
                                        smiles=sugg.smiles,
                                        doe_method=doe_method,
                                        num_samples=num_doe_samples,
                                        seed=bo_oracle_seed,
                                        rack_format=rack_format,
                                        total_volume_uL=total_vol_ul,
                                        session_state=st.session_state,
                                        update_custom=(not is_demo),
                                    )
                                    if unit_warn_sugg:
                                        new_anchor.unit_conversion_warning = unit_warn_sugg
                                        new_anchor.published_unit = pub_unit_s
                                        new_anchor.published_concentration = float(pub_raw_s)
                                        st.session_state["unit_conversion_warning"] = unit_warn_sugg
                                    else:
                                        st.session_state.pop("unit_conversion_warning", None)
                                    st.session_state["bridged_additive_name"] = sugg.name
                                    if new_anchor.solubility_ceiling_mM is not None:
                                        st.session_state["last_extracted_notice"] = tr(
                                            "suggested_additive_applied_toast",
                                            name=sugg.name,
                                            ceiling=float(new_anchor.solubility_ceiling_mM),
                                        )
                                    else:
                                        st.session_state["last_extracted_notice"] = (
                                            f"Applied suggested additive '{sugg.name}' "
                                            "(Delaney ESOL outside domain — verify solubility empirically)."
                                        )
                                    sync_sugg_ok = True
                                except Exception as sync_s_exc:
                                    st.error(f"Failed to synchronize formulation pipeline for '{sugg.name}': {sync_s_exc}")
                                if sync_sugg_ok:
                                    st.rerun()
            else:
                if is_demo:
                    st.info(tr("no_pdf_uploaded_tip"))
                else:
                    st.info(tr("no_pdf_uploaded_tip_custom"))

        if st.session_state.get("bridged_additive_name"):
            b_name = str(st.session_state.get("bridged_additive_name"))
            st.markdown('<div style="margin-top: 20px;"></div>', unsafe_allow_html=True)
            col_br1, col_br2 = st.columns([0.88, 0.12], vertical_alignment="center")
            with col_br1:
                st.info(f"✨ **{b_name}** {tr('bridged_to_step2_notice')}")
            with col_br2:
                st.markdown('<div style="height: 4px;"></div>', unsafe_allow_html=True)
                if st.button(f"✕ {tr('btn_dismiss_notice')}", key="btn_dismiss_bridged_notice", width="stretch"):
                    st.session_state.pop("bridged_additive_name", None)
                    st.rerun()

        # Post-Extraction Reminder Modal
        if st.session_state.get("show_formulation_reminder_modal") and (
            not is_formulation_reminder_hidden() or st.session_state.get("has_merge_conflict_prompt")
        ):
            _render_post_extraction_reminder_dialog(is_demo_mode=is_demo)




# =============================================================================
# TAB 3: STEP 2 FORMULATION & ROBOTIC DISPENSING
# =============================================================================
if tab_step2 is not None and tab_step2.open:
    with tab_step2:
        if not is_demo:
            st.markdown(f"### **{tr('tab3_title_custom')}**")
            st.markdown(tr("tab3_desc_custom"))
        else:
            st.markdown(f"### **{tr('tab3_title')}**")
            st.markdown(tr("tab3_desc"))

            # Step 2 Educational Explanation Guide (Demo Mode Only — persistent_expander)
            exp_demo_guide = persistent_expander(
                f"💡 {tr('step2_demo_guide_title')}",
                state_key="step2_demo_guide_exp",
                default_expanded=True,
            )
            if exp_demo_guide.open:
                with exp_demo_guide:
                    st.markdown(
                        f"""
                        <p style="font-size: 0.95rem; margin-bottom: 12px;">{tr('step2_demo_guide_intro')}</p>
                        <div style="display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-auto-rows: 1fr; gap: 10px 16px; align-items: stretch;">
                            <div style="background: rgba(31, 119, 180, 0.06); border-left: 3px solid #1f77b4; padding: 10px 14px; border-radius: 4px; height: 100%; box-sizing: border-box;">
                                <strong style="color: #1f77b4;">{tr('step2_demo_guide_step1_title')}</strong><br>
                                <span style="font-size: 0.88rem;">{tr('step2_demo_guide_step1_desc')}</span>
                            </div>
                            <div style="background: rgba(44, 160, 44, 0.06); border-left: 3px solid #2ca02c; padding: 10px 14px; border-radius: 4px; height: 100%; box-sizing: border-box;">
                                <strong style="color: #2ca02c;">{tr('step2_demo_guide_step3_title')}</strong><br>
                                <span style="font-size: 0.88rem;">{tr('step2_demo_guide_step3_desc')}</span>
                            </div>
                            <div style="background: rgba(230, 57, 70, 0.06); border-left: 3px solid #e63946; padding: 10px 14px; border-radius: 4px; height: 100%; box-sizing: border-box;">
                                <strong style="color: #e63946;">{tr('step2_demo_guide_step2_title')}</strong><br>
                                <span style="font-size: 0.88rem;">{tr('step2_demo_guide_step2_desc')}</span>
                            </div>
                            <div style="background: rgba(255, 127, 14, 0.06); border-left: 3px solid #ff7f0e; padding: 10px 14px; border-radius: 4px; height: 100%; box-sizing: border-box;">
                                <strong style="color: #ff7f0e;">{tr('step2_demo_guide_step4_title')}</strong><br>
                                <span style="font-size: 0.88rem;">{tr('step2_demo_guide_step4_desc')}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        all_additives = get_all_additives()
        mol_options = [a["name"] for a in all_additives]
        salt_options = list(CANONICAL_ELECTROLYTE_PROFILES.keys())

        if is_demo:
            st.markdown(
                f'<div style="font-size: 0.88rem; font-weight: 600; margin: 8px 0 6px 0; color: inherit;">💡 {escape_html(tr("preloaded_examples_label"))}</div>',
                unsafe_allow_html=True,
            )
            _demo_chips = [
                ("D-Sorbitol", "D-Sorbitol", "btn_demo_ex_sorbitol"),
                ("Trehalose", "Trehalose", "btn_demo_ex_trehalose"),
                ("TEABr", "Tetraethylammonium bromide", "btn_demo_ex_teabr"),
                ("Thiourea", "Thiourea", "btn_demo_ex_thiourea"),
                ("Glucose", "Glucose", "btn_demo_ex_glucose"),
            ]
            for _chip_col, (_chip_lbl, _chip_mol, _chip_key) in zip(st.columns(5), _demo_chips):
                with _chip_col:
                    if st.button(_chip_lbl, key=_chip_key, width="stretch"):
                        st.session_state["tab2_mol_select"] = _chip_mol
                        st.session_state["selected_additive_name"] = _chip_mol
                        st.session_state["published_conc_input"] = 15.0
                        st.session_state["parent_electrolyte_input"] = "2 M ZnSO₄"
                        st.session_state["is_active_baseline_unspecified"] = False
                        st.session_state["_demo_tab3_plan_sig"] = None
                        st.rerun()

            selected_target_salt = st.session_state.get("selected_target_salt", "Zn(OTf)2")

            cur_tab2_mol = st.session_state.get("tab2_mol_select", mol_options[0])
            cur_tab2_idx = mol_options.index(cur_tab2_mol) if cur_tab2_mol in mol_options else 0
            selected_mol_name = st.selectbox(
                tr("select_additive_inspect"),
                mol_options,
                index=cur_tab2_idx,
            )
            prev_inspect_mol = st.session_state.get("_last_inspect_mol_widget")
            prev_inspect_len = st.session_state.get("_last_inspect_mol_opts_len", 0)
            st.session_state["_last_inspect_mol_widget"] = selected_mol_name
            st.session_state["_last_inspect_mol_opts_len"] = len(mol_options)
            if prev_inspect_mol is None:
                if not st.session_state.get("selected_additive_name"):
                    st.session_state["tab2_mol_select"] = selected_mol_name
                    st.session_state["selected_additive_name"] = selected_mol_name
            elif selected_mol_name != prev_inspect_mol and len(mol_options) == prev_inspect_len:
                st.session_state["tab2_mol_select"] = selected_mol_name
                st.session_state["selected_additive_name"] = selected_mol_name
                for t1_i, c in enumerate(st.session_state.get("mined_literature_additives", [])):
                    if c.name.lower() == selected_mol_name.lower():
                        st.session_state["selected_tier1_name"] = c.name
                        st.session_state["last_tier1_choice"] = t1_i
                        st.session_state["last_bottom_tier1_choice"] = t1_i
                        st.session_state["pending_tier1_choice"] = t1_i
                        st.session_state["pending_tier1_bottom_choice"] = t1_i
                        st.session_state["step2_tier1_current_page"] = (t1_i // 6) + 1
                        break
                for t2_i, c in enumerate(st.session_state.get("ai_suggested_additives", [])):
                    if c.name.lower() == selected_mol_name.lower():
                        st.session_state["selected_tier2_name"] = c.name
                        st.session_state["last_suggested_choice"] = t2_i
                        st.session_state["last_bottom_tier2_choice"] = t2_i
                        st.session_state["pending_tier2_choice"] = t2_i
                        st.session_state["pending_tier2_bottom_choice"] = t2_i
                        st.session_state["step2_tier2_current_page"] = (t2_i // 6) + 1
                        break

            active_mol_name = st.session_state.get("selected_additive_name") or selected_mol_name
            target_info = next((a for a in all_additives if a["name"].lower() == active_mol_name.lower()), all_additives[0])
            target_name = target_info["name"]
            target_smiles = target_info["smiles"]
            target_formula = get_chemical_formula(target_smiles, target_name)

            render_two_tier_card_deck(
                selected_target_salt=selected_target_salt,
                doe_method=doe_method,
                num_doe_samples=num_doe_samples,
                rack_format=rack_format,
                total_vol_ul=total_vol_ul,
                published_conc_input=published_conc_input,
                parent_electrolyte_input=parent_electrolyte_input,
                is_demo=True,
            )
            published_conc_input = float(st.session_state.get("published_conc_input", published_conc_input))
            parent_electrolyte_input = st.session_state.get("parent_electrolyte_input", parent_electrolyte_input)
            if st.session_state.get("selected_additive_name") and st.session_state.get("selected_additive_name") != target_name:
                target_name = st.session_state["selected_additive_name"]
                all_additives = get_all_additives()
                target_info = next((a for a in all_additives if a["name"].lower() == target_name.lower()), None)
                target_smiles = target_info["smiles"] if target_info else st.session_state.get("custom_smiles", "")
                target_formula = get_chemical_formula(target_smiles, target_name) if target_smiles else ""
        else:
            # Custom Experiment Mode
            st.markdown(f"""
            <div class="callout-box" style="border-left-color: #02c39a; margin-bottom: 12px;">
                {tr("custom_mode_banner")}
            </div>
            """, unsafe_allow_html=True)

            selected_target_salt = st.session_state.get("selected_target_salt", "Zn(OTf)2")

            render_two_tier_card_deck(
                selected_target_salt=selected_target_salt,
                doe_method=doe_method,
                num_doe_samples=num_doe_samples,
                rack_format=rack_format,
                total_vol_ul=total_vol_ul,
                published_conc_input=published_conc_input,
                parent_electrolyte_input=parent_electrolyte_input,
                is_demo=False,
            )
            published_conc_input = float(st.session_state.get("published_conc_input", published_conc_input))
            parent_electrolyte_input = st.session_state.get("parent_electrolyte_input", parent_electrolyte_input)

            tier1_present = bool(st.session_state.get("mined_literature_additives", []))
            tier2_present = bool(st.session_state.get("ai_suggested_additives", []) or st.session_state.get("suggested_candidates", []))

            if "tab2_custom_additive_name_input" not in st.session_state:
                st.session_state["tab2_custom_additive_name_input"] = str(
                    st.session_state.get("custom_additive_name", "")
                )
            if "tab2_custom_smiles_input" not in st.session_state:
                st.session_state["tab2_custom_smiles_input"] = str(
                    st.session_state.get("custom_smiles", "")
                )

            if tier1_present or tier2_present:
                exp_manual = persistent_expander(
                    f"✏️ {tr('manual_custom_additive_override_label')}",
                    state_key="step2_manual_custom_override_exp",
                    default_expanded=False,
                )
                if exp_manual.open:
                    with exp_manual:
                        c_col1, c_col2 = st.columns(2)
                        with c_col1:
                            custom_name_val = st.text_input(
                                tr("custom_additive_name_label"),
                                key="tab2_custom_additive_name_input",
                                placeholder=tr("custom_additive_name_placeholder"),
                                help=tr("custom_additive_name_help"),
                            ).strip()
                            target_name = custom_name_val
                        with c_col2:
                            custom_smiles_val = st.text_input(
                                tr("custom_smiles_label"),
                                key="tab2_custom_smiles_input",
                                placeholder=tr("custom_smiles_placeholder"),
                                help=tr("custom_smiles_help"),
                            ).strip()
                            target_smiles = custom_smiles_val
                else:
                    target_name = str(st.session_state.get("custom_additive_name", "")).strip()
                    target_smiles = str(st.session_state.get("custom_smiles", "")).strip()
            else:
                c_col1, c_col2 = st.columns(2)
                with c_col1:
                    custom_name_val = st.text_input(
                        tr("custom_additive_name_label"),
                        key="tab2_custom_additive_name_input",
                        placeholder=tr("custom_additive_name_placeholder"),
                        help=tr("custom_additive_name_help"),
                    ).strip()
                    target_name = custom_name_val
                with c_col2:
                    custom_smiles_val = st.text_input(
                        tr("custom_smiles_label"),
                        key="tab2_custom_smiles_input",
                        placeholder=tr("custom_smiles_placeholder"),
                        help=tr("custom_smiles_help"),
                    ).strip()
                    target_smiles = custom_smiles_val

            # Mirror empty clears back into canonical custom state so clearing inputs never leaves stale values (A7-05)
            st.session_state["custom_additive_name"] = target_name
            st.session_state["custom_smiles"] = target_smiles
            if target_name:
                st.session_state["selected_additive_name"] = target_name
                st.session_state["tab2_mol_select"] = target_name
            else:
                st.session_state["selected_additive_name"] = ""
            target_formula = get_chemical_formula(target_smiles, target_name) if target_smiles else ""

        tier1_cands_present = bool(st.session_state.get("mined_literature_additives", []))
        tier2_cands_present = bool(st.session_state.get("ai_suggested_additives", []) or st.session_state.get("suggested_candidates", []))

        if target_name and not tier1_cands_present and not tier2_cands_present:
            _render_candidate_chemical_dossier(
                cand_name=target_name,
                cand_smiles=target_smiles or "",
                is_tier2=False,
                parent_electrolyte_input=parent_electrolyte_input,
                cur_lang=cur_lang,
                key_prefix="standalone",
            )
        elif not target_name and not tier1_cands_present and not tier2_cands_present:
            st.info(tr("custom_mode_step1_empty_notice"))

        if is_demo and target_smiles:
            st.markdown(
                f'<div class="section-title">{escape_html(tr("sec_additive_pool"))}</div>',
                unsafe_allow_html=True,
            )
            df_sim = compute_similarity_ranking(target_smiles)
            st.dataframe(
                df_sim,
                column_config={
                    "Candidate Molecule": st.column_config.TextColumn("Candidate Molecule", width="medium"),
                    "Chemical Formula": st.column_config.TextColumn("Chemical Formula", width="medium"),
                    "Tanimoto Similarity": st.column_config.ProgressColumn(
                        "Tanimoto Similarity",
                        format="%.3f",
                        min_value=0.0,
                        max_value=1.0,
                    ),
                    "Aqueous Saturation (mM)": st.column_config.NumberColumn(
                        "Aqueous Saturation (mM)",
                        format="%.1f mM",
                    ),
                    "80% Ceiling (mM)": st.column_config.NumberColumn(
                        "80% Ceiling (mM)",
                        format="%.1f mM",
                    ),
                    "MW (g/mol)": st.column_config.NumberColumn("MW (g/mol)", format="%.2f"),
                    "cLogP": st.column_config.NumberColumn("cLogP", format="%.2f"),
                    "Primary Functional Group": st.column_config.TextColumn("Primary Functional Group", width="medium"),
                },
                hide_index=True,
                width="stretch",
                height=280,
                alt=f"Structural Tanimoto similarity and aqueous Delaney ESOL solubility ranking relative to {target_name}",
            )

        # Use mode-namespaced formulation plan & schedule and key freshness on full 11-parameter tuple (A7-05)
        campaign_res = st.session_state.get("custom_campaign_result") if not is_demo else st.session_state.campaign_result

        if not is_demo:
            plan = st.session_state.get("custom_formulation_plan") or st.session_state.get("extracted_formulation_plan")
            schedule = st.session_state.get("custom_dispensing_schedule") or st.session_state.get("extracted_dispensing_schedule")
            anchor = plan.anchor if plan else None
        else:
            plan = st.session_state.get("demo_formulation_plan") or st.session_state.get("extracted_formulation_plan")
            schedule = st.session_state.get("demo_dispensing_schedule") or st.session_state.get("extracted_dispensing_schedule")
            anchor = plan.anchor if plan else None

        sig_key = "_demo_tab3_plan_sig" if is_demo else "_custom_tab3_plan_sig"
        active_add_for_sig = target_name or (anchor.additive_name if anchor else "")
        active_smi_for_sig = (target_smiles or "") if target_name else ((anchor.smiles or "") if anchor else "")
        active_conc_for_sig = float(published_conc_input) if target_name else (
            float(anchor.published_concentration) if anchor else float(published_conc_input)
        )
        active_parent_for_sig = str(parent_electrolyte_input or "").strip() if target_name else (
            str(anchor.parent_electrolyte or "").strip() if anchor else str(parent_electrolyte_input or "").strip()
        )
        desired_plan_sig = (
            active_add_for_sig,
            active_smi_for_sig,
            round(active_conc_for_sig, 6),
            active_parent_for_sig,
            str(selected_target_salt),
            str(doe_method).lower(),
            int(num_doe_samples),
            str(rack_format),
            round(float(total_vol_ul), 3),
            bool(bo_enforce_stock_balance),
            bool(bo_enforce_min_pipette),
        )

        # In Demo Mode, reuse campaign_res ONLY when it strictly matches the full active parameters
        demo_camp_reused = False
        if is_demo and active_add_for_sig and campaign_res is not None and campaign_res.formulation_plan is not None:
            c_base = campaign_res.formulation_plans[0] if campaign_res.formulation_plans else campaign_res.formulation_plan
            c_anc = c_base.anchor
            c_sched = campaign_res.dispensing_schedule
            c_cons = campaign_res.constraints
            if (
                _campaign_matches_active_plan(
                    campaign_res,
                    c_anc.model_copy(
                        update={
                            "additive_name": active_add_for_sig,
                            "target_electrolyte_salt": selected_target_salt,
                            "smiles": active_smi_for_sig,
                        }
                    ),
                    c_base,
                    doe_method,
                    num_doe_samples,
                )
                and abs(float(c_anc.published_concentration) - active_conc_for_sig) < 1e-4
                and c_sched.rack_format == rack_format
                and abs(float(c_sched.total_volume_per_vial_uL) - float(total_vol_ul)) < 1e-2
                and (c_cons is None or bool(c_cons.enforce_stock_balance) == bool(bo_enforce_stock_balance))
            ):
                plan = campaign_res.formulation_plan
                schedule = campaign_res.dispensing_schedule
                anchor = c_anc
                st.session_state["demo_formulation_plan"] = plan
                st.session_state["demo_dispensing_schedule"] = schedule
                st.session_state["extracted_formulation_plan"] = plan
                st.session_state["extracted_dispensing_schedule"] = schedule
                st.session_state[sig_key] = desired_plan_sig
                demo_camp_reused = True

        # Immediate synchronization whenever any of the 11 formulation/hardware parameters change (A7-05)
        needs_resync = (
            bool(active_add_for_sig)
            and (not demo_camp_reused)
            and (
                plan is None
                or schedule is None
                or anchor is None
                or st.session_state.get(sig_key) != desired_plan_sig
            )
        )
        if needs_resync:
            prev_anchor_same = (
                anchor is not None
                and anchor.additive_name.strip().lower() == active_add_for_sig.strip().lower()
                and (anchor.smiles or "").strip() == active_smi_for_sig.strip()
            )
            prev_unit_warn = getattr(anchor, "unit_conversion_warning", None) if prev_anchor_same else None
            prev_pub_unit = getattr(anchor, "published_unit", "mM") if prev_anchor_same else "mM"
            prev_unspec = getattr(anchor, "is_baseline_unspecified", False) if prev_anchor_same else bool(
                st.session_state.get("is_active_baseline_unspecified", False)
            )
            prev_reported = getattr(anchor, "reported_in_file", True) if prev_anchor_same else (not prev_unspec)

            try:
                _anc_tmp = ConcentrationAnchorEngine().calculate_anchor(
                    additive_name=active_add_for_sig,
                    published_conc_mM=active_conc_for_sig,
                    parent_electrolyte=active_parent_for_sig or "2 M ZnSO₄",
                    target_electrolyte=selected_target_salt,
                    smiles=active_smi_for_sig or None,
                    is_baseline_unspecified=prev_unspec,
                    reported_in_file=prev_reported,
                    published_unit=prev_pub_unit,
                    unit_conversion_warning=prev_unit_warn,
                )
                _salt_prof_tmp = CANONICAL_ELECTROLYTE_PROFILES.get(
                    selected_target_salt,
                    CANONICAL_ELECTROLYTE_PROFILES["ZnSO4"],
                )
                _salt_rng_tmp = (
                    float(_salt_prof_tmp["molarity_range"][0]),
                    float(_salt_prof_tmp["molarity_range"][1]),
                )
                _r0_constraints = FormulationConstraints.from_anchor(
                    anchor=_anc_tmp,
                    salt_range=_salt_rng_tmp,
                    total_volume_uL=float(total_vol_ul),
                    min_pipette_uL=5.0 if bo_enforce_min_pipette else 0.0,
                    enforce_stock_balance=bool(bo_enforce_stock_balance),
                    enforce_min_pipette=bool(bo_enforce_min_pipette),
                )
                plan = DoEEngine().create_plan(
                    anchor=_anc_tmp,
                    method=doe_method,
                    num_samples=int(num_doe_samples),
                    seed=42,
                    constraints=_r0_constraints,
                    total_volume_uL=float(total_vol_ul),
                    min_pipette_uL=5.0 if bo_enforce_min_pipette else 0.0,
                )
                schedule = RoboticDispenserEngine().generate_schedule(
                    plan=plan,
                    rack_format=rack_format,
                    total_volume_uL=float(total_vol_ul),
                    min_pipette_uL=5.0 if bo_enforce_min_pipette else 0.0,
                )
                anchor = plan.anchor
                st.session_state["extracted_formulation_plan"] = plan
                st.session_state["extracted_dispensing_schedule"] = schedule
                if is_demo:
                    st.session_state["demo_formulation_plan"] = plan
                    st.session_state["demo_dispensing_schedule"] = schedule
                else:
                    st.session_state["custom_formulation_plan"] = plan
                    st.session_state["custom_dispensing_schedule"] = schedule
                    st.session_state["bo_round_plans"] = [plan]
                    st.session_state["bo_round_schedules"] = [schedule]
                    new_ctx = (anchor.additive_name.strip().lower(), selected_target_salt)
                    prev_ctx = st.session_state.get("_bo_ledger_context")
                    cur_ledger = _coerce_ledger_observations(st.session_state.get("bo_campaign_ledger", []))
                    all_pending = all(o.status == "pending_cycling" for o in cur_ledger)
                    if prev_ctx != new_ctx or not cur_ledger or all_pending:
                        st.session_state["bo_campaign_ledger"] = _seed_pending_observations_from_schedule(plan, schedule)
                        st.session_state["_bo_ledger_context"] = new_ctx
                        st.session_state["_bo_ledger_last_synced_digest"] = None
                        st.session_state["bo_last_diagnostics"] = None
                        st.session_state["bo_last_surface_data"] = None
                    else:
                        existing_sids = {o.sample_id for o in cur_ledger}
                        extra_pending = [
                            p_o for p_o in _seed_pending_observations_from_schedule(plan, schedule)
                            if p_o.sample_id not in existing_sids
                        ]
                        if extra_pending:
                            st.session_state["bo_campaign_ledger"] = cur_ledger + extra_pending
                            st.session_state["_bo_ledger_last_synced_digest"] = None
                st.session_state[sig_key] = desired_plan_sig
            except Exception as sync_exc:
                logger.exception("Tab 3 formulation sync failed")
                st.error(f"Unable to synchronize formulation plan & OT-2 schedule: {sync_exc}")

        if plan is None or schedule is None or anchor is None:
            st.info(tr("custom_mode_step2_empty_notice"))
            if not is_demo:
                with st.container(border=True):
                    st.markdown(f"**📂 {escape_html(tr('tab3_load_snapshot_label'))}**")
                    empty_snap_ver = int(st.session_state.get("_bo_snapshot_upload_ver", 0))
                    up_empty_snap = st.file_uploader(
                        tr("tab3_load_snapshot_label"),
                        type=["json"],
                        key=f"tab3_empty_snapshot_upload_{empty_snap_ver}",
                        help=tr("tab3_load_snapshot_help"),
                        label_visibility="collapsed",
                    )
                    if up_empty_snap is not None and st.button(
                        "📂 Restore Campaign Snapshot",
                        key=f"btn_tab3_empty_restore_snapshot_{empty_snap_ver}",
                        type="primary",
                        width="content",
                    ):
                        try:
                            restored_snap = _restore_wetlab_snapshot_to_session(
                                up_empty_snap.getvalue().decode("utf-8"), st.session_state
                            )
                            st.session_state["_bo_snapshot_upload_ver"] = empty_snap_ver + 1
                            st.toast(
                                tr("tab3_snapshot_loaded_toast", count=len(restored_snap.observations)),
                                icon="📂",
                            )
                            st.rerun()
                        except Exception as snap_exc:
                            st.error(f"Invalid Campaign Snapshot JSON: {snap_exc}")
        else:
            # Prominent Consolidated Active Formulation Context Banner (Additive & Electrolytes — XSS escaped)
            chem_formula = format_chem_formula(get_chemical_formula(anchor.smiles or "", anchor.additive_name))
            safe_add_name_html = escape_html(anchor.additive_name)
            safe_chem_formula_html = escape_html(chem_formula)
            formula_html = f' <span style="font-size: 0.95rem; font-weight: 600;">({safe_chem_formula_html})</span>' if chem_formula else ""
            parent_elyte_clean = format_chem_formula(anchor.parent_electrolyte or f"{anchor.parent_molarity:.1f} M {anchor.parent_salt}")
            target_elyte_clean = format_chem_formula(anchor.target_electrolyte or f"{anchor.target_salt_molarity:.1f} M {anchor.target_electrolyte_salt}")
            safe_parent_elyte_html = escape_html(parent_elyte_clean)
            safe_target_elyte_html = escape_html(target_elyte_clean)

            banner_smiles_html = (
                f'<div class="active-banner-smiles" style="font-size: 0.82rem; margin-top: 4px; color: inherit; display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px;">'
                f'<strong style="white-space: nowrap; flex-shrink: 0;">{escape_html(tr("active_smiles_label"))}:</strong> '
                f'<code style="font-size: 0.80rem; background: rgba(128, 128, 128, 0.1); padding: 2px 6px; border-radius: 4px; word-break: break-all; overflow-wrap: anywhere;">{escape_html(anchor.smiles)}</code>'
                f'</div>'
            ) if anchor.smiles else ""

            st.markdown(
                f'<div class="section-title" style="margin-bottom: 8px;">{escape_html(tr("sec_active_additive_overview"))} &amp; {escape_html(tr("active_formulation_label"))}</div>',
                unsafe_allow_html=True,
            )

            with st.container(border=True):
                col_b_add, col_b_dropdown, col_b_transfer = st.columns([1.35, 1.25, 1.55], vertical_alignment="center")
                with col_b_add:
                    st.markdown(
                        f"""
                        <div style="padding: 2px 0; min-width: 0;">
                            <div style="font-size: 1.18rem; font-weight: 700; overflow-wrap: break-word;">
                                🧪 <strong>{safe_add_name_html}</strong>{formula_html}
                            </div>
                            {banner_smiles_html}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with col_b_dropdown:
                    st.markdown(
                        f'<div class="active-banner-target-label" style="font-size: 0.72rem; text-transform: uppercase; font-weight: 700; color: #2ca02c; margin-bottom: 3px; white-space: nowrap;">🎯 {escape_html(tr("target_electrolyte"))}</div>',
                        unsafe_allow_html=True,
                    )
                    if st.session_state.get("step2_target_electrolyte_select") != selected_target_salt and selected_target_salt in salt_options:
                        st.session_state["step2_target_electrolyte_select"] = selected_target_salt
                    step2_target_salt = st.selectbox(
                        f"🎯 {tr('target_electrolyte')}",
                        salt_options,
                        format_func=lambda s: SALT_DISPLAY_MAPS.get(cur_lang, SALT_DISPLAY_MAP).get(s, format_chem_formula(s)),
                        help=tr("target_electrolyte_step2_help"),
                        key="step2_target_electrolyte_select",
                        label_visibility="collapsed",
                        on_change=_on_step2_target_salt_change,
                    )
                    selected_target_salt = step2_target_salt
                    st.session_state["selected_target_salt"] = step2_target_salt

                # Determine if concentration and salt were explicitly reported or unspecified/assumed
                is_baseline_unspecified = False

                if getattr(anchor, "is_baseline_unspecified", False) or not getattr(anchor, "reported_in_file", True):
                    is_baseline_unspecified = True

                tier1_cands = st.session_state.get("mined_literature_additives", [])
                active_c = next((c for c in tier1_cands if c.name and c.name.strip().lower() == anchor.additive_name.strip().lower()), None)
                if active_c is not None:
                    if active_c.reported_concentration is None:
                        is_baseline_unspecified = True
                    raw_s = active_c.parent_baseline_electrolyte
                    if not raw_s or "unspecified" in str(raw_s).lower() or "not reported" in str(raw_s).lower():
                        is_baseline_unspecified = True

                batch_items = (st.session_state.get("batch_pdf_extractions", []) or []) + (st.session_state.get("batch_extracted_additives", []) or [])
                for item in batch_items:
                    add = item.get("additive")
                    if add and add.name and add.name.strip().lower() == anchor.additive_name.strip().lower():
                        if add.optimal_concentration is None or getattr(add.optimal_concentration, "value", None) is None:
                            is_baseline_unspecified = True
                        bc = getattr(add, "battery_context", None)
                        raw_s = bc.baseline_electrolyte if bc else None
                        if not raw_s or "unspecified" in str(raw_s).lower() or "not reported" in str(raw_s).lower():
                            is_baseline_unspecified = True
                        break

                tier2_cands = st.session_state.get("ai_suggested_additives", []) or st.session_state.get("suggested_candidates", [])
                active_t2 = next((c for c in tier2_cands if c.name and c.name.strip().lower() == anchor.additive_name.strip().lower()), None)
                if active_t2 is not None:
                    raw_s = active_t2.parent_baseline_electrolyte
                    if not raw_s or "unspecified" in str(raw_s).lower() or "not reported" in str(raw_s).lower():
                        is_baseline_unspecified = True

                if st.session_state.get("is_active_baseline_unspecified", False):
                    is_baseline_unspecified = True

                _parent_conc_banner_lbl = escape_html(
                    f"Assumed {anchor.published_concentration:.1f} mM"
                    if is_baseline_unspecified
                    else f"{anchor.published_concentration:.1f} mM"
                )

                with col_b_transfer:
                    st.markdown(
                        f"""
                        <div class="active-banner-transfer-row" style="display: flex; align-items: center; justify-content: flex-end; gap: 8px; flex-wrap: nowrap;">
                            <div class="active-banner-elyte-box active-banner-parent-box" style="width: fit-content; min-width: 150px; max-width: 240px; background: rgba(31, 119, 180, 0.1); border: 1px solid rgba(31, 119, 180, 0.3); border-radius: 6px; padding: 8px 12px; text-align: right; min-height: 52px; display: flex; flex-direction: column; justify-content: center; box-sizing: border-box;">
                                <div style="font-size: 0.72rem; text-transform: uppercase; font-weight: 700; white-space: nowrap; color: #1f77b4;">{escape_html(tr("parent_electrolyte_label"))}</div>
                                <div style="font-size: 0.95rem; font-weight: 700; white-space: nowrap; color: #1f77b4;">{safe_parent_elyte_html} <span style="font-size: 0.80rem; font-weight: 600; color: #1f77b4;">({_parent_conc_banner_lbl})</span></div>
                            </div>
                            <div class="active-banner-arrow" style="font-size: 1.3rem; text-align: center; flex-shrink: 0; padding: 0 2px; color: #1f77b4; font-weight: bold;">➔</div>
                            <div class="active-banner-elyte-box active-banner-target-box" style="width: fit-content; min-width: 150px; max-width: 240px; background: rgba(44, 160, 44, 0.1); border: 1px solid rgba(44, 160, 44, 0.3); border-radius: 6px; padding: 8px 12px; text-align: left; min-height: 52px; display: flex; flex-direction: column; justify-content: center; box-sizing: border-box;">
                                <div style="font-size: 0.72rem; text-transform: uppercase; font-weight: 700; white-space: nowrap; color: #2ca02c;">{escape_html(tr("target_electrolyte_label"))}</div>
                                <div style="font-size: 0.95rem; font-weight: 700; white-space: nowrap; color: #2ca02c;">{safe_target_elyte_html} <span style="font-size: 0.80rem; font-weight: 600; color: #2ca02c;">(Factor: {anchor.scaling_factor:.2f}x)</span></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            col_anc1, col_anc2, col_anc3, col_anc4 = st.columns(4)
            with col_anc1:
                if is_baseline_unspecified:
                    card_label = f"{tr('metric_assumed_baseline')}: {anchor.published_concentration:.1f} mM ({tr('standard_ref_label', salt=parent_elyte_clean)})"
                    st.metric(
                        card_label,
                        f"{anchor.published_concentration:.1f} mM",
                        f"(Standard {parent_elyte_clean} Reference)",
                        help=f"{tr('metric_assumed_baseline')}: {anchor.published_concentration:.1f} mM ({tr('standard_ref_label', salt=parent_elyte_clean)})",
                    )
                    st.markdown(
                        f'<div style="margin-top: 4px;"><span class="badge-tag badge-amber" style="font-size: 0.76rem; font-weight: 600;">⚠️ {escape_html(tr("unspecified_in_upload_tag"))}</span></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    card_label = f"{tr('metric_lit_baseline')}: {anchor.published_concentration:.1f} mM {tr('in_salt_label', salt=parent_elyte_clean)}"
                    st.metric(
                        card_label,
                        f"{anchor.published_concentration:.1f} mM",
                        f"in {parent_elyte_clean}",
                        help=f"{tr('metric_lit_baseline')}: {anchor.published_concentration:.1f} mM in {parent_elyte_clean}",
                    )
            with col_anc2:
                st.metric(tr("metric_scaling_factor"), f"{anchor.scaling_factor:.2f}x", f"Shift to {target_elyte_clean}")
            with col_anc3:
                st.metric(tr("metric_target_ref_conc"), f"{anchor.shifted_anchor_conc:.2f} mM", f"Range: [{anchor.min_conc:.1f}, {anchor.max_conc:.1f}] mM")
            with col_anc4:
                st.metric(
                    tr("metric_safety_cap"),
                    format_solubility_conc(anchor.solubility_ceiling_mM) if anchor.solubility_ceiling_mM is not None else "N/A",
                    "Capped: " + str(anchor.is_capped_by_solubility) if anchor.solubility_ceiling_mM is not None else "Outside ESOL domain",
                )

            st.markdown(
                f'<div class="callout-box"><strong>{escape_html(tr("mechanistic_scaling_label"))}</strong> '
                f'{escape_html(format_chem_formula(anchor.electrolyte_adjustment_rationale))}</div>',
                unsafe_allow_html=True,
            )

            campaign_matches_plan = _campaign_matches_active_plan(
                campaign_res, anchor, plan, doe_method, num_doe_samples
            )
            bo_round_plans_active: List[DoEPlan] = (
                list(st.session_state.get("bo_round_plans") or [plan]) if not is_demo else []
            )
            bo_round_schedules_active: List[DispensingSchedule] = (
                list(st.session_state.get("bo_round_schedules") or [schedule]) if not is_demo else []
            )
            bo_ledger_active: List[OptimizationObservation] = (
                _coerce_ledger_observations(st.session_state.get("bo_campaign_ledger", []))
                if not is_demo
                else []
            )

            col_doe_plot, col_plan_table = st.columns([1.25, 1.75])

            with col_doe_plot:
                st.markdown(
                    f'<div class="section-title">{escape_html(tr("sec_doe_space"))}</div>',
                    unsafe_allow_html=True,
                )

                _round_color_map = {
                    "Round 0 (Baseline DoE)": "#1f77b4",
                    "Round 1 (Adaptive DoE)": "#2ca02c",
                    "Round 2 (Adaptive DoE)": "#ff7f0e",
                    "Round 3 (Adaptive DoE)": "#9467bd",
                    "Round 4 (Adaptive DoE)": "#e377c2",
                    "Round 5 (Adaptive DoE)": "#17becf",
                }
                x_col_name = f"{anchor.additive_name} Conc (mM)"
                y_col_name = f"{format_chem_formula(anchor.target_electrolyte_salt)} Salt Conc (M)"

                if campaign_matches_plan and campaign_res and campaign_res.cell_results:
                    pts = []
                    for c in campaign_res.cell_results:
                        rnd = int(getattr(c, "iteration_round", 0) or 0)
                        pts.append({
                            "Sample ID": c.sample_id,
                            x_col_name: float(c.additive_conc_mM),
                            y_col_name: float(c.salt_conc_M),
                            "Optimization Round": f"Round {rnd} ({'Baseline DoE' if rnd == 0 else 'Adaptive DoE'})",
                            "Point Type": getattr(c, "point_type", "lhs"),
                            "Vial": c.vial_id,
                        })
                    pts_df = pd.DataFrame(pts)
                    doe_title_text = (
                        f"<b>DoE Multi-Round Formulation Space</b>"
                        f"<br><sup>{safe_add_name_html} in {safe_target_elyte_html} ({len(pts_df)} Formulations Evaluated)</sup>"
                    )
                    fig_doe = px.scatter(
                        pts_df,
                        x=x_col_name,
                        y=y_col_name,
                        color="Optimization Round",
                        color_discrete_map=_round_color_map,
                        text="Sample ID",
                        hover_data=["Vial", x_col_name, y_col_name, "Point Type"],
                    )
                elif (not is_demo) and len(bo_round_plans_active) >= 2:
                    vial_lookup = {v.sample_id: v.vial_id for v in schedule.vials if v.sample_id}
                    pts = []
                    for rp in bo_round_plans_active:
                        rnd = int(getattr(rp, "iteration_round", 0) or 0)
                        for f in rp.formulations:
                            pts.append({
                                "Sample ID": f.sample_id,
                                x_col_name: float(f.additive_conc_mM),
                                y_col_name: float(f.salt_conc_M),
                                "Optimization Round": f"Round {rnd} ({'Baseline DoE' if rnd == 0 else 'Adaptive DoE'})",
                                "Point Type": f.point_type,
                                "Vial": vial_lookup.get(f.sample_id, "—"),
                            })
                    pts_df = pd.DataFrame(pts)
                    doe_title_text = (
                        f"<b>Wet-Lab Multi-Round Formulation Space</b>"
                        f"<br><sup>{safe_add_name_html} in {safe_target_elyte_html} ({len(pts_df)} Formulations Across {len(bo_round_plans_active)} Rounds)</sup>"
                    )
                    fig_doe = px.scatter(
                        pts_df,
                        x=x_col_name,
                        y=y_col_name,
                        color="Optimization Round",
                        color_discrete_map=_round_color_map,
                        text="Sample ID",
                        hover_data=["Vial", x_col_name, y_col_name, "Point Type"],
                    )
                else:
                    pts_df = pd.DataFrame([
                        {
                            "Sample ID": f.sample_id,
                            x_col_name: float(f.additive_conc_mM),
                            y_col_name: float(f.salt_conc_M),
                        }
                        for f in plan.formulations
                    ])
                    doe_title_text = (
                        f"<b>{escape_html(plan.method.upper())} Formulation Matrix</b>"
                        f"<br><sup>{safe_add_name_html} in {safe_target_elyte_html} ({len(pts_df)} Points)</sup>"
                    )
                    fig_doe = px.scatter(
                        pts_df,
                        x=x_col_name,
                        y=y_col_name,
                        text="Sample ID",
                        hover_data=[x_col_name, y_col_name],
                    )

                # Collision-aware label placement & non-squashing ESOL 80% ceiling (A7-03 & A7-04)
                ref_x = float(anchor.shifted_anchor_conc)
                _salt_prof_plot = CANONICAL_ELECTROLYTE_PROFILES.get(selected_target_salt)
                ref_y = float(
                    _salt_prof_plot["default_molarity"]
                    if isinstance(_salt_prof_plot, dict) and _salt_prof_plot.get("default_molarity") is not None
                    else (anchor.target_salt_molarity or plan.target_salt_default_molarity or 2.0)
                )

                sample_xs = [float(v) for v in pts_df[x_col_name].tolist() if math.isfinite(float(v))] if not pts_df.empty else [ref_x]
                sample_ys = [float(v) for v in pts_df[y_col_name].tolist() if math.isfinite(float(v))] if not pts_df.empty else [ref_y]
                pts_x_vals = sample_xs + [ref_x]
                x_max_pts = max(pts_x_vals)
                x_min_pts = min(pts_x_vals)

                esol_cap_val: Optional[float] = (
                    float(anchor.solubility_ceiling_mM)
                    if (
                        anchor.solubility_ceiling_mM is not None
                        and math.isfinite(float(anchor.solubility_ceiling_mM))
                        and float(anchor.solubility_ceiling_mM) > 0.0
                    )
                    else None
                )
                show_esol_vline = bool(
                    esol_cap_val is not None and esol_cap_val <= 2.5 * max(x_max_pts, 1e-6)
                )

                all_x_vals = pts_x_vals + ([esol_cap_val] if show_esol_vline and esol_cap_val is not None else [])
                all_y_vals = sample_ys + [ref_y]

                x_min_val, x_max_val = min(all_x_vals), max(all_x_vals)
                y_min_val, y_max_val = min(all_y_vals), max(all_y_vals)
                x_span = max(x_max_val - x_min_val, 1e-6)
                y_span = max(y_max_val - y_min_val, 1e-6)

                x_span_pts = max(x_max_pts - x_min_pts, 1e-6)
                near_right_edge = ((x_max_pts - ref_x) / x_span_pts <= 0.15) if x_max_pts > x_min_pts else False
                near_esol_cap = bool(
                    show_esol_vline
                    and esol_cap_val is not None
                    and abs(esol_cap_val - ref_x) / max(esol_cap_val, x_span, 1e-6) <= 0.15
                )
                ref_text_pos = "middle left" if (near_right_edge or near_esol_cap) else "middle right"

                # Map plot data domain to virtual screen pixels (W=420, H=300; screen y increases downward)
                plot_w_px, plot_h_px = 420.0, 300.0
                x_pad_low = x_min_val - 0.14 * x_span
                x_pad_high = x_max_val + 0.18 * x_span
                y_pad_low = y_min_val - 0.16 * y_span
                y_pad_high = y_max_val + 0.16 * y_span
                x_dom_span = max(x_pad_high - x_pad_low, 1e-6)
                y_dom_span = max(y_pad_high - y_pad_low, 1e-6)

                def _to_screen_px(xv: float, yv: float):
                    sx = ((float(xv) - x_pad_low) / x_dom_span) * plot_w_px
                    sy = (1.0 - (float(yv) - y_pad_low) / y_dom_span) * plot_h_px
                    return sx, sy

                ref_sx, ref_sy = _to_screen_px(ref_x, ref_y)
                ref_lbl_sx = ref_sx + (-54.0 if ref_text_pos == "middle left" else 54.0)
                ref_lbl_sy = ref_sy

                # Bounding boxes: (center_x, center_y, half_width, half_height)
                placed_label_boxes = [(ref_lbl_sx, ref_lbl_sy, 50.0, 12.0)]
                all_marker_px = [_to_screen_px(x, y) for x, y in zip(sample_xs, sample_ys)] + [(ref_sx, ref_sy)]

                pixel_offset_candidates = [
                    (0, 20, False, "bottom center"),
                    (0, -20, False, "top center"),
                    (28, 0, False, "middle right"),
                    (-28, 0, False, "middle left"),
                    (24, 17, False, "bottom right"),
                    (-24, -17, False, "top left"),
                    (24, -17, False, "top right"),
                    (-24, 17, False, "bottom left"),
                    (-38, -26, True, "top left"),
                    (38, -26, True, "top right"),
                    (38, 26, True, "bottom right"),
                    (-38, 26, True, "bottom left"),
                    (0, -38, True, "top center"),
                    (0, 38, True, "bottom center"),
                    (48, 0, True, "middle right"),
                    (-48, 0, True, "middle left"),
                    (-52, -36, True, "top left"),
                    (52, -36, True, "top right"),
                    (52, 36, True, "bottom right"),
                    (-52, 36, True, "bottom left"),
                ]

                placed_cluster_pts = []
                for tr_obj in fig_doe.data:
                    tr_positions = []
                    tr_xs = list(tr_obj.x) if tr_obj.x is not None else []
                    tr_ys = list(tr_obj.y) if tr_obj.y is not None else []
                    tr_texts = list(tr_obj.text) if getattr(tr_obj, "text", None) is not None else [f"S{i+1:02d}" for i in range(len(tr_xs))]
                    tr_obj.mode = "markers"
                    tr_obj.marker.size = 10
                    tr_obj.marker.line = dict(width=1.2, color="#1e293b")

                    for px_raw, py_raw, lbl_val in zip(tr_xs, tr_ys, tr_texts):
                        psx, psy = _to_screen_px(float(px_raw), float(py_raw))
                        lbl_str = escape_html(str(lbl_val))
                        lbl_hw = max(21.0, len(str(lbl_val)) * 4.5 + 6.0)
                        lbl_hh = 11.0

                        cluster_neighbors = sum(
                            1 for (prev_sx, prev_sy) in placed_cluster_pts
                            if ((psx - prev_sx) ** 2 + (psy - prev_sy) ** 2) ** 0.5 < 24.0
                        )

                        best_cand = pixel_offset_candidates[0]
                        best_cost = float("inf")
                        for idx_cand, cand in enumerate(pixel_offset_candidates):
                            ax_c, ay_c, use_leader, pos_fb = cand
                            lx, ly = psx + ax_c, psy + ay_c
                            cost = (12.0 + idx_cand * 0.2) if (cluster_neighbors >= 1 and not use_leader) else (idx_cand * 0.35)

                            for (bx, by, bhw, bhh) in placed_label_boxes:
                                overlap_x = (lbl_hw + bhw + 6.0) - abs(lx - bx)
                                overlap_y = (lbl_hh + bhh + 5.0) - abs(ly - by)
                                if overlap_x > 0 and overlap_y > 0:
                                    cost += overlap_x * overlap_y * 50.0 + 2000.0

                            for (msx, msy) in all_marker_px:
                                overlap_mx = (lbl_hw + 9.0) - abs(lx - msx)
                                overlap_my = (lbl_hh + 9.0) - abs(ly - msy)
                                if overlap_mx > 0 and overlap_my > 0:
                                    cost += overlap_mx * overlap_my * 35.0 + 800.0

                            if lx - lbl_hw < 8.0:
                                cost += (8.0 - (lx - lbl_hw)) * 40.0
                            if lx + lbl_hw > plot_w_px - 8.0:
                                cost += ((lx + lbl_hw) - (plot_w_px - 8.0)) * 40.0
                            if ly - lbl_hh < 8.0:
                                cost += (8.0 - (ly - lbl_hh)) * 40.0
                            if ly + lbl_hh > plot_h_px - 8.0:
                                cost += ((ly + lbl_hh) - (plot_h_px - 8.0)) * 40.0

                            if cost < best_cost:
                                best_cost = cost
                                best_cand = cand

                        sel_ax, sel_ay, sel_leader, sel_pos_fb = best_cand
                        tr_positions.append(sel_pos_fb)
                        placed_label_boxes.append((psx + sel_ax, psy + sel_ay, lbl_hw, lbl_hh))
                        placed_cluster_pts.append((psx, psy))
                        show_line = bool(sel_leader or cluster_neighbors >= 1)

                        fig_doe.add_annotation(
                            x=float(px_raw),
                            y=float(py_raw),
                            xref="x",
                            yref="y",
                            text=f"<b>{lbl_str}</b>",
                            showarrow=True,
                            arrowhead=0,
                            arrowwidth=1.2 if show_line else 1.0,
                            arrowcolor="rgba(100, 116, 139, 0.75)" if show_line else "rgba(0, 0, 0, 0)",
                            ax=sel_ax,
                            ay=sel_ay,
                            axref="pixel",
                            ayref="pixel",
                            font=dict(size=11, color="#0f172a"),
                            bgcolor="rgba(255, 255, 255, 0.88)",
                            bordercolor="rgba(148, 163, 184, 0.45)",
                            borderwidth=0.8,
                            borderpad=1.5,
                        )
                    tr_obj.textposition = tr_positions if len(tr_positions) > 1 else (tr_positions[0] if tr_positions else "bottom center")

                # Add Anchor Reference Center Star (guarded against non-canonical salts)
                fig_doe.add_trace(go.Scatter(
                    x=[ref_x],
                    y=[ref_y],
                    mode="markers+text",
                    name="Reference Center",
                    text=["  ★ REFERENCE"],
                    textposition=ref_text_pos,
                    marker=dict(symbol="star", size=16, color="#d62728", line=dict(width=1.5, color="#111827")),
                ))

                # Non-squashing Delaney ESOL Saturation Ceiling marker (A7-04)
                if show_esol_vline and esol_cap_val is not None:
                    fig_doe.add_vline(
                        x=esol_cap_val,
                        line_width=2,
                        line_dash="dash",
                        line_color="#e63946",
                        annotation_text=f"ESOL 80% Cap ({format_solubility_conc(esol_cap_val)})",
                        annotation_position="top left",
                        annotation_font_color="#e63946",
                    )
                elif esol_cap_val is not None:
                    fig_doe.add_annotation(
                        xref="paper",
                        yref="paper",
                        x=0.99,
                        y=0.99,
                        xanchor="right",
                        yanchor="top",
                        showarrow=False,
                        text=f"ESOL 80% Cap: {format_solubility_conc(esol_cap_val)} (high headroom)",
                        bgcolor="rgba(249, 115, 22, 0.16)",
                        bordercolor="#f97316",
                        borderwidth=1,
                        borderpad=4,
                        font=dict(size=11),
                    )

                fig_doe.update_layout(
                    title=dict(
                        text=doe_title_text,
                        x=0.5,
                        xanchor="center",
                        y=0.95,
                        yanchor="top",
                        font=dict(size=14),
                    ),
                    xaxis=dict(title=dict(standoff=10), range=[x_pad_low, x_pad_high], automargin=True),
                    yaxis=dict(range=[y_pad_low, y_pad_high], automargin=True),
                    legend=dict(
                        orientation="h",
                        yanchor="top",
                        y=-0.25,
                        xanchor="center",
                        x=0.5,
                        title_text="",
                    ),
                    margin=dict(l=55, r=25, t=68, b=95),
                    height=465,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(
                    fig_doe,
                    width="stretch",
                    alt=(
                        f"2D electrolyte formulation space for {anchor.additive_name} in {target_elyte_clean} "
                        f"showing {len(pts_df)} planned concentrations and reference anchor"
                    ),
                )

            with col_plan_table:
                st.markdown(
                    f'<div class="section-title">{escape_html(tr("sec_doe_formulation_table"))}</div>',
                    unsafe_allow_html=True,
                )
                vial_by_sample = {v.sample_id: v.vial_id for v in schedule.vials if v.sample_id}
                doe_records: List[Dict[str, Any]] = []
                for idx_f, f in enumerate(plan.formulations):
                    fallback_vial = schedule.vials[idx_f].vial_id if idx_f < len(schedule.vials) else "—"
                    rec: Dict[str, Any] = {
                        tr("col_sample_id"): f.sample_id,
                        "Vial": vial_by_sample.get(f.sample_id, fallback_vial),
                        f"{anchor.additive_name} (mM)": round(float(f.additive_conc_mM), 3),
                        f"{format_chem_formula(anchor.target_electrolyte_salt)} (M)": round(float(f.salt_conc_M), 3),
                        tr("col_point_type"): f.point_type.upper(),
                    }
                    if f.temperature_C is not None:
                        rec[tr("col_temperature")] = f"{f.temperature_C:.1f} °C"
                    doe_records.append(rec)
                calc_table_height = max(145, min(250, 42 + len(doe_records) * 35))
                st.dataframe(
                    pd.DataFrame(doe_records),
                    hide_index=True,
                    width="stretch",
                    height=calc_table_height,
                    alt=(
                        f"Planned electrolyte formulation matrix for {anchor.additive_name} in "
                        f"{target_elyte_clean} with sample IDs, OT-2 vials, concentrations, and design point types"
                    ),
                )

                cur_lang = st.session_state.get("app_language", "en")

                # 1. Anchor & Scaling Description (XSS escaped)
                _ref_type_en = "assumed exploratory baseline" if is_baseline_unspecified else "literature baseline"
                _ref_type_fr = "référence exploratoire supposée" if is_baseline_unspecified else "référence"
                _ref_type_zh = "假设探索基准" if is_baseline_unspecified else "文献基准"
                if anchor.scaling_factor != 1.0:
                    if cur_lang == "fr":
                        anchor_desc = (
                            f"Centré à <strong>{anchor.shifted_anchor_conc:.1f} mM</strong> dans {safe_target_elyte_html} "
                            f"(obtenu par mise à l'échelle de {anchor.published_concentration:.1f} mM ({_ref_type_fr}) dans "
                            f"{safe_parent_elyte_html} par un facteur <strong>{anchor.scaling_factor:.2f}×</strong> selon la "
                            f"permittivité diélectrique, la viscosité et le nombre donneur)."
                        )
                    elif cur_lang == "zh":
                        anchor_desc = (
                            f"配方中心锚定于 {safe_target_elyte_html} 中的 <strong>{anchor.shifted_anchor_conc:.1f} mM</strong>"
                            f"（基于介电常数、动力学粘度与给体数 DN 差异，由 {safe_parent_elyte_html} 中的{_ref_type_zh} "
                            f"{anchor.published_concentration:.1f} mM 经 <strong>{anchor.scaling_factor:.2f}×</strong> 比例换算外推）。"
                        )
                    else:
                        anchor_desc = (
                            f"Centered at <strong>{anchor.shifted_anchor_conc:.1f} mM</strong> in {safe_target_elyte_html} "
                            f"(scaled from {_ref_type_en} {anchor.published_concentration:.1f} mM in {safe_parent_elyte_html} "
                            f"by <strong>{anchor.scaling_factor:.2f}×</strong> based on dielectric constant, viscosity, and donor number ratios)."
                        )
                else:
                    if cur_lang == "fr":
                        anchor_desc = (
                            f"Centré à <strong>{anchor.shifted_anchor_conc:.1f} mM</strong> dans {safe_target_elyte_html} "
                            f"(conforme à la {_ref_type_fr} {safe_parent_elyte_html} grâce aux énergies de solvatation équivalentes)."
                        )
                    elif cur_lang == "zh":
                        anchor_desc = (
                            f"配方中心锚定于 {safe_target_elyte_html} 中的 <strong>{anchor.shifted_anchor_conc:.1f} mM</strong>"
                            f"（与 {safe_parent_elyte_html} {_ref_type_zh}一致，两体系溶剂化热力学能量相当）。"
                        )
                    else:
                        anchor_desc = (
                            f"Centered at <strong>{anchor.shifted_anchor_conc:.1f} mM</strong> in {safe_target_elyte_html} "
                            f"(matching {_ref_type_en} in {safe_parent_elyte_html} due to equivalent solvation energetics)."
                        )

                # 2. Solubility Protection Description — explicit branch when solubility_ceiling_mM is None (A7-03)
                if anchor.solubility_ceiling_mM is None:
                    if cur_lang == "fr":
                        solubility_desc = (
                            f"Plage de concentration en additif : [<strong>{anchor.min_conc:.1f}</strong>, "
                            f"<strong>{anchor.max_conc:.1f} mM</strong>] ; l'estimation de solubilité aqueuse Delaney ESOL "
                            f"est <strong>N/A (hors domaine d'applicabilité ESOL — SMILES absent/invalide, sel inorganique ou polymère)</strong>. "
                            f"Vérifiez la solubilité expérimentale avant distribution."
                        )
                    elif cur_lang == "zh":
                        solubility_desc = (
                            f"添加剂浓度探索区间为 [<strong>{anchor.min_conc:.1f}</strong>, "
                            f"<strong>{anchor.max_conc:.1f} mM</strong>]；Delaney ESOL 水相溶解度预测为 "
                            f"<strong>N/A（超出 ESOL 适用域，例如缺少/无效 SMILES、无机盐或高分子聚合物）</strong>，"
                            f"高浓度配液前请进行实验溶解度核验。"
                        )
                    else:
                        solubility_desc = (
                            f"Additive concentrations range across [<strong>{anchor.min_conc:.1f}</strong>, "
                            f"<strong>{anchor.max_conc:.1f} mM</strong>]; Delaney ESOL aqueous solubility estimation is "
                            f"<strong>N/A (outside ESOL applicability domain — missing/invalid SMILES, inorganic salt, or polymer)</strong>. "
                            f"Verify physical solubility experimentally prior to high-concentration dispensing."
                        )
                else:
                    ceil_str = escape_html(format_solubility_conc(anchor.solubility_ceiling_mM))
                    if cur_lang == "fr":
                        solubility_desc = f"Plage de concentration en additif : [<strong>{anchor.min_conc:.1f}</strong>, <strong>{anchor.max_conc:.1f} mM</strong>]"
                        if anchor.is_capped_by_solubility:
                            solubility_desc += f", strictement bridée par le <strong>plafond de sécurité Delaney ESOL 80% ({ceil_str})</strong> afin d'éliminer la sursaturation locale, le relargage et la nucléation de dendrites."
                        else:
                            solubility_desc += f", restant sous le seuil théorique de saturation Delaney ESOL ({ceil_str}) pour garantir une parfaite dissolution."
                    elif cur_lang == "zh":
                        solubility_desc = f"添加剂浓度探索区间为 [<strong>{anchor.min_conc:.1f}</strong>, <strong>{anchor.max_conc:.1f} mM</strong>]"
                        if anchor.is_capped_by_solubility:
                            solubility_desc += f"，受 <strong>Delaney ESOL 80% 溶解度安全上限 ({ceil_str})</strong> 刚性约束，彻底防止高离子强度下的局部过饱和、盐析效应与析出诱发枝晶。"
                        else:
                            solubility_desc += f"，远低于 Delaney ESOL 水相饱和溶解度阈值 ({ceil_str})，确保完全分子级均相溶解。"
                    else:
                        solubility_desc = f"Additive concentrations range across [<strong>{anchor.min_conc:.1f}</strong>, <strong>{anchor.max_conc:.1f} mM</strong>]"
                        if anchor.is_capped_by_solubility:
                            solubility_desc += f", capped by the <strong>Delaney ESOL 80% safety cap ({ceil_str})</strong> to prevent localized supersaturation, salting-out, and precipitate-nucleated dendrites."
                        else:
                            solubility_desc += f", safely below the Delaney ESOL aqueous saturation threshold ({ceil_str}) to ensure complete molecular dissolution."

                # 3. Sampling Method Description (supports LHS, CCD, Sobol, Bayesian)
                _method_l = (plan.method or "lhs").strip().lower()
                _sampling_key_map = {
                    "lhs": "doe_rationale_lhs_desc",
                    "ccd": "doe_rationale_ccd_desc",
                    "sobol": "doe_rationale_sobol_desc",
                    "bayesian": "doe_rationale_bayesian_desc",
                }
                sampling_desc = escape_html(tr(_sampling_key_map.get(_method_l, "doe_rationale_lhs_desc")))

                # 4. Salt Molarity Window Description
                salt_min = plan.target_salt_molarity_range[0] if plan.target_salt_molarity_range else 1.0
                salt_max = plan.target_salt_molarity_range[1] if plan.target_salt_molarity_range else 3.0
                salt_base = plan.target_salt_default_molarity
                if cur_lang == "fr":
                    salt_desc = f"La molarité du sel varie entre [<strong>{salt_min:.1f} M</strong> et <strong>{salt_max:.1f} M</strong>] autour du niveau de référence ({salt_base:.1f} M) pour évaluer l'équilibre entre réduction de l'activité de l'eau libre et cinétique de désolvatation de l'additif."
                elif cur_lang == "zh":
                    salt_desc = f"主盐摩尔浓度在基准 ({salt_base:.1f} M) 周围的 [<strong>{salt_min:.1f} M</strong>, <strong>{salt_max:.1f} M</strong>] 窗口内变化，旨在评估自由水分子活度抑制程度与添加剂脱溶剂化动力学之间的协同竞争关系。"
                else:
                    salt_desc = f"Salt molarity spans [<strong>{salt_min:.1f} M</strong>, <strong>{salt_max:.1f} M</strong>] around baseline ({salt_base:.1f} M) to evaluate the interplay between free water activity suppression and additive desolvation kinetics."

                safe_method_badge = escape_html(plan.method.upper())
                st.markdown(
                    f"""
                    <div style="margin-top: 8px; padding: 10px 13px; background: rgba(128, 128, 128, 0.05); border: 1px solid rgba(128, 128, 128, 0.18); border-radius: 8px; font-size: 0.84rem; line-height: 1.5; color: inherit;">
                        <div style="font-weight: 700; font-size: 0.88rem; margin-bottom: 6px; display: flex; align-items: center; justify-content: space-between;">
                            <span>💡 {escape_html(tr("sec_doe_rationale_title"))}</span>
                            <span class="badge-tag badge-blue" style="font-size: 0.70rem; font-weight: 600; text-transform: uppercase;">{safe_method_badge} Design</span>
                        </div>
                        <div style="margin-bottom: 5px;">
                            <strong>🎯 {escape_html(tr("doe_rationale_anchor_label"))}:</strong> {anchor_desc}
                        </div>
                        <div style="margin-bottom: 5px;">
                            <strong>🛡️ {escape_html(tr("doe_rationale_solubility_label"))}:</strong> {solubility_desc}
                        </div>
                        <div style="margin-bottom: 5px;">
                            <strong>📊 {escape_html(tr("doe_rationale_sampling_label"))} ({safe_method_badge}):</strong> {sampling_desc}
                        </div>
                        <div>
                            <strong>⚡ {escape_html(tr("doe_rationale_salt_label"))}:</strong> {salt_desc}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Wet-Lab Campaign Ledger & "Suggest Next Batch (BO)" Studio (Custom Mode, @st.fragment)
            if not is_demo:
                _render_tab3_wetlab_bo_studio()

            # Unified OT-2 Dispensing Schedule, Rack Heatmap & Hardware Warnings (BOTH Demo & Custom Mode!)
            _render_tab3_ot2_dispensing_section(
                plan=plan,
                schedule=schedule,
                anchor=anchor,
                selected_target_salt=selected_target_salt,
                campaign_res=campaign_res,
                campaign_matches_plan=campaign_matches_plan,
                bo_ledger=bo_ledger_active,
                bo_round_schedules=bo_round_schedules_active,
            )

            # Lazy Download Center (persistent_expander + .open — OT-2 & DoE unlocked in BOTH Demo & Custom Mode!)
            exp_downloads = persistent_expander(
                f"📥 {tr('sec_download_protocol_plan')}",
                state_key="step2_downloads_exp",
                default_expanded=False,
            )
            if exp_downloads.open:
                with exp_downloads:
                    c_dl1, c_dl2 = st.columns(2)
                    with c_dl1:
                        st.markdown(f"**{tr('sec_export_protocol')}**")
                        st.download_button(
                            tr("btn_dl_dispensing_xlsx"),
                            data=cached_generate_dispensing_schedule_xlsx(schedule),
                            file_name="Opentrons_OT2_Robotic_Dispensing_Schedule.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            width="stretch",
                            key="step2_btn_dl_dispensing_xlsx",
                            help="Formatted Microsoft Excel workbook with well coordinates, liquid volumes, and robotic pipetting parameters.",
                        )
                        st.download_button(
                            tr("btn_dl_dispensing_docx"),
                            data=cached_generate_dispensing_schedule_docx(schedule),
                            file_name="Opentrons_OT2_Robotic_Dispensing_Schedule.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            width="stretch",
                            key="step2_btn_dl_dispensing_docx",
                            help="Formal Microsoft Word protocol document editable for standard laboratory operation.",
                        )
                        st.download_button(
                            tr("btn_dl_dispensing_txt"),
                            data=cached_generate_dispensing_schedule_txt(schedule),
                            file_name="Opentrons_OT2_Robotic_Dispensing_Schedule.txt",
                            mime="text/plain",
                            width="stretch",
                            key="step2_btn_dl_dispensing_txt",
                            help="Human-readable plain text protocol format editable in Notepad, Microsoft Word, or any text editor.",
                        )
                        st.download_button(
                            tr("btn_dl_dispensing"),
                            data=cached_dispensing_schedule_json(schedule),
                            file_name="Opentrons_OT2_Robotic_Dispensing_Schedule.json",
                            mime="application/json",
                            width="stretch",
                            key="step2_btn_dl_dispensing_json",
                            help="Standard JSON file for automated OT-2 robot execution.",
                        )
                    with c_dl2:
                        st.markdown(f"**{tr('sec_export_formulation')}**")
                        st.download_button(
                            tr("btn_dl_doe_xlsx"),
                            data=cached_generate_doe_plan_xlsx(plan),
                            file_name="Electrolyte_Formulation_DoE_Plan.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            width="stretch",
                            key="step2_btn_dl_doe_xlsx",
                            help="Formatted Microsoft Excel workbook with formulation matrix and concentration parameters.",
                        )
                        st.download_button(
                            tr("btn_dl_doe_docx"),
                            data=cached_generate_doe_plan_docx(plan),
                            file_name="Electrolyte_Formulation_DoE_Plan.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            width="stretch",
                            key="step2_btn_dl_doe_docx",
                            help="Formal Microsoft Word experimental design document with Delaney ESOL limits and scaling rationale.",
                        )
                        st.download_button(
                            tr("btn_dl_doe_txt"),
                            data=cached_generate_doe_plan_txt(plan),
                            file_name="Electrolyte_Formulation_DoE_Plan.txt",
                            mime="text/plain",
                            width="stretch",
                            key="step2_btn_dl_doe_txt",
                            help="Human-readable plain text formulation table editable in Notepad, Microsoft Word, or any text editor.",
                        )
                        st.download_button(
                            tr("btn_dl_doe"),
                            data=cached_doe_plan_json(plan),
                            file_name="Electrolyte_Formulation_DoE_Plan.json",
                            mime="application/json",
                            width="stretch",
                            key="step2_btn_dl_doe_json",
                            help="Standard JSON file for optimization algorithms and pipeline reproduction.",
                        )


# =============================================================================
# TAB 4: STEP 3 ELECTROCHEMICAL ANALYSIS
# =============================================================================
if tab_step3 is not None and tab_step3.open:
    with tab_step3:
        st.markdown(f"### **{tr('tab4_title' if is_demo else 'tab4_title_custom')}**")
        st.markdown(tr("tab4_desc"))

        # Style Step 3 technique selector and file uploader to align perfectly and have identical height
        st.markdown("""
        <style>
        /* Equalize label container heights and alignment */
        .st-key-uploader_step3_cycler_file label[data-testid="stWidgetLabel"],
        .st-key-step3_technique_selector label[data-testid="stWidgetLabel"],
        div[data-testid="stColumn"]:has(.st-key-uploader_step3_cycler_file) label[data-testid="stWidgetLabel"],
        div[data-testid="stColumn"]:has(.step3-technique-col) label[data-testid="stWidgetLabel"] {
            min-height: 28px !important;
            display: flex !important;
            align-items: center !important;
            margin-bottom: 4px !important;
        }

        /* Equalize heights and vertical thickness: Option A (compact 42px sleek layout) */
        .st-key-uploader_step3_cycler_file [data-testid="stFileUploaderDropzone"],
        div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"],
        div[data-testid="stColumn"]:has(.st-key-uploader_step3_cycler_file) [data-testid="stFileUploaderDropzone"],
        div[data-testid="stColumn"]:has(div[data-testid="stFileUploader"]) [data-testid="stFileUploaderDropzone"] {
            min-height: 42px !important;
            height: 42px !important;
            max-height: 42px !important;
            padding: 4px 12px !important;
            box-sizing: border-box !important;
            display: flex !important;
            flex-direction: row !important;
            align-items: center !important;
            justify-content: space-between !important;
            gap: 8px !important;
            overflow: hidden !important;
        }

        /* Compact the Browse files button inside the dropzone */
        .st-key-uploader_step3_cycler_file [data-testid="stFileUploaderDropzone"] button,
        div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] button {
            min-height: 32px !important;
            height: 32px !important;
            padding: 2px 10px !important;
            font-size: 0.85rem !important;
            line-height: 1.1 !important;
        }

        /* Compact the dropzone instructions text to single line */
        .st-key-uploader_step3_cycler_file [data-testid="stFileUploaderDropzoneInstructions"],
        div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] {
            display: flex !important;
            flex-direction: row !important;
            align-items: center !important;
            gap: 6px !important;
            font-size: 0.82rem !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
        }

        .st-key-step3_technique_selector div[data-baseweb="select"],
        .st-key-step3_technique_selector div[data-baseweb="select"] > div,
        div[data-testid="stColumn"]:has(.step3-technique-col) div[data-baseweb="select"],
        div[data-testid="stColumn"]:has(.step3-technique-col) div[data-baseweb="select"] > div {
            min-height: 42px !important;
            height: auto !important;
            max-height: none !important;
            box-sizing: border-box !important;
            display: flex !important;
            align-items: center !important;
            border-radius: 8px !important;
            font-size: 0.95rem !important;
        }

        .st-key-step3_technique_selector div[data-baseweb="select"] > div > div,
        div[data-testid="stColumn"]:has(.step3-technique-col) div[data-baseweb="select"] > div > div {
            display: flex !important;
            align-items: center !important;
            flex-wrap: wrap !important;
        }
        </style>
        """, unsafe_allow_html=True)

        col_u1, col_u2 = st.columns([2.0, 1.4], vertical_alignment="top")
        with col_u1:
            uploaded_cycler_file = st.file_uploader(
                tr("upload_cycler_label"),
                type=["mpr", "mpt", "csv", "xlsx", "xls", "dta", "txt", "dat"],
                help="Upload raw cycling files from BioLogic (.mpr, .mpt), Landt, Arbin, Gamry (.dta), or Neware.",
                key="uploader_step3_cycler_file",
            )
        with col_u2:
            technique_keys = [
                "auto",
                "galvanostatic_symmetric",
                "galvanostatic_asymmetric",
                "galvanostatic_full_cell",
                "cv",
                "lsv",
                "eis",
            ]
            technique_labels = {
                "auto": tr("technique_auto"),
                "galvanostatic_symmetric": tr("technique_symmetric"),
                "galvanostatic_asymmetric": tr("technique_asymmetric"),
                "galvanostatic_full_cell": tr("technique_full_cell"),
                "cv": tr("technique_cv"),
                "lsv": tr("technique_lsv"),
                "eis": tr("technique_eis"),
            }
            selected_technique = st.selectbox(
                tr("technique_selector_label"),
                options=technique_keys,
                format_func=lambda k: technique_labels.get(k, k),
                key="step3_technique_selector",
                help="Auto-detects technique from voltage/current profiles, or select an explicit technique to force specific analysis.",
            )
            st.markdown('<div class="step3-technique-col" style="display:none;"></div>', unsafe_allow_html=True)

        # Ingestion handler
        active_report: Optional[ElectrochemicalAnalysisReport] = None

        if uploaded_cycler_file is not None:
            file_bytes = uploaded_cycler_file.getvalue()
            file_suffix = Path(uploaded_cycler_file.name).suffix
            need_reparse = (
                st.session_state.get("uploaded_cycler_name") != uploaded_cycler_file.name
                or st.session_state.get("last_selected_technique") != selected_technique
                or st.session_state.get("custom_analysis_report") is None
            )
            if need_reparse:
                with tempfile.NamedTemporaryFile(suffix=file_suffix, delete=False) as tmp:
                    tmp.write(file_bytes)
                    tmp_path = tmp.name
                try:
                    active_report = run_analysis(tmp_path, technique_str=selected_technique)
                    st.session_state.custom_analysis_report = active_report
                    st.session_state.uploaded_cycler_name = uploaded_cycler_file.name
                    st.session_state.last_selected_technique = selected_technique
                    st.success(f"Successfully parsed and analyzed {uploaded_cycler_file.name}!")
                except Exception as e:
                    st.error(f"Error parsing uploaded file: {e}")
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
            else:
                active_report = st.session_state.get("custom_analysis_report")

        # Report resolution
        if is_demo:
            if active_report is None:
                if st.session_state.get("custom_analysis_report"):
                    active_report = st.session_state.custom_analysis_report
                elif st.session_state.get("benchmark_analysis_report"):
                    active_report = st.session_state.benchmark_analysis_report
                else:
                    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
                        tmp_path = tmp.name
                    try:
                        create_benchmark_cycler_file(tmp_path, duration_hours=100.0, short_at_hour=60.0, plateau_voltage_v=0.035)
                        active_report = run_analysis(tmp_path, technique_str="galvanostatic_symmetric")
                        st.session_state.benchmark_analysis_report = active_report
                    finally:
                        Path(tmp_path).unlink(missing_ok=True)
        else:
            # Custom Experiment Mode: only display if a custom report exists
            if active_report is None:
                active_report = st.session_state.get("custom_analysis_report")

        if active_report is None:
            st.info(tr("custom_mode_step3_empty_notice"))
        else:
            tech_str = active_report.technique.value if hasattr(active_report.technique, "value") else str(active_report.technique)
            tech_display_name = technique_labels.get(tech_str, tech_str.replace("_", " ").title())
            pts_count = len(active_report.processed_data.voltage_v) if active_report.processed_data else 0
            max_dur = max(active_report.processed_data.display_time, default=0.0) if active_report.processed_data else 0.0
            time_unit = active_report.processed_data.time_unit if active_report.processed_data else "h"

            st.markdown(f"""
            <div class="tech-file-banner">
                <span style="font-weight: 600; color: #0284c7;">📊 {tech_display_name}</span>
                <span class="banner-sep">|</span>
                <span class="banner-text">File: <code class="banner-code">{active_report.file_source}</code></span>
                <span class="banner-sep">|</span>
                <span class="banner-text">Data Points: <b class="banner-metric">{pts_count:,}</b></span>
                <span class="banner-sep">|</span>
                <span class="banner-text">Duration: <b class="banner-metric">{max_dur:.1f} {time_unit}</b></span>
            </div>
            """, unsafe_allow_html=True)

            if active_report.symmetric_cell:
                symm = active_report.symmetric_cell
                d = active_report.processed_data
                act_m = symm.active_cycling_metrics or {}
                tot_m = symm.total_test_summary or {}

                st.markdown(f'<div class="section-title">{tr("sec_two_stage_metrics")}</div>', unsafe_allow_html=True)
                col_m1, col_m2 = st.columns(2)

                with col_m1:
                    st.markdown(f"""
                    <div class="metric-card stage1-card" style="margin-bottom: 12px;">
                        <h4 class="stage1-title">{tr('stage1_header')}</h4>
                        <p class="stage-desc">{tr('stage1_desc')}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    t1_c1, t1_c2 = st.columns(2)
                    with t1_c1:
                        st.metric("Stable Lifespan", f"{act_m.get('active_lifespan_hours', symm.total_lifespan_hours):.1f} h")
                        st.metric("Active Cycles", f"{act_m.get('active_cycles', symm.total_cycles)}")
                    with t1_c2:
                        st.metric("Mean Overpotential (η)", f"{act_m.get('mean_overpotential_mv', symm.mean_overpotential_mv):.1f} mV")
                        st.metric("Mean Hysteresis (ΔV)", f"{act_m.get('mean_hysteresis_mv', symm.mean_hysteresis_mv):.1f} mV")

                with col_m2:
                    st.markdown(f"""
                    <div class="metric-card stage2-card" style="margin-bottom: 12px;">
                        <h4 class="stage2-title">{tr('stage2_header')}</h4>
                        <p class="stage-desc">{tr('stage2_desc')}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    t2_c1, t2_c2 = st.columns(2)
                    with t2_c1:
                        st.metric("Total Test Duration", f"{tot_m.get('nominal_duration_hours', symm.total_lifespan_hours):.1f} h")
                        st.metric("Failure Mode", format_failure_mode(tot_m.get('failure_mode', symm.failure_mode)))
                    with t2_c2:
                        fail_t = tot_m.get("failure_time_hours", symm.failure_time_hours)
                        st.metric("Time of Failure", f"{fail_t:.1f} h" if fail_t else "None")
                        st.metric("Short-Circuit Detected", f"{tot_m.get('short_circuit_detected', symm.short_circuit_detected)}")

                # Plotly Dual-Range Interactive Charts
                st.markdown(f'<div class="section-title">{tr("sec_cycling_profiles")}</div>', unsafe_allow_html=True)

                if is_demo:
                    col_bench_act, col_bench_choice = st.columns([1, 2.2], vertical_alignment="center")
                    with col_bench_act:
                        load_benchmark_btn = st.button(
                            tr("btn_load_benchmark"),
                            key="btn_load_benchmark_step3",
                            use_container_width=True,
                        )
                    with col_bench_choice:
                        benchmark_choice = st.radio(
                            "Benchmark Scenario",
                            ["Stable Reversible Cycling (Benchmark)", "Dendrite Short-Circuit Failure at 60 h"],
                            index=1,
                            horizontal=True,
                            label_visibility="collapsed",
                            key="benchmark_scenario_step3",
                        )

                    if load_benchmark_btn:
                        if "60 h" in benchmark_choice:
                            with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
                                tmp_path = tmp.name
                            try:
                                create_benchmark_cycler_file(tmp_path, duration_hours=100.0, short_at_hour=60.0, plateau_voltage_v=0.035)
                                new_rep = run_analysis(tmp_path, technique_str="galvanostatic_symmetric")
                                st.session_state.benchmark_analysis_report = new_rep
                                st.session_state.custom_analysis_report = None
                            finally:
                                Path(tmp_path).unlink(missing_ok=True)
                        else:
                            benchmark_csv = Path(__file__).resolve().parent / "samples" / "benchmark_zn_symmetric_cell.csv"
                            if benchmark_csv.exists():
                                new_rep = run_analysis(str(benchmark_csv), technique_str="galvanostatic_symmetric")
                                st.session_state.benchmark_analysis_report = new_rep
                                st.session_state.custom_analysis_report = None
                        st.rerun()

                view_mode_keys = ["stable", "full", "zoom"]
                view_mode_map = {
                    "stable": tr("view_stable_cycles"),
                    "full": tr("view_full_test"),
                    "zoom": tr("view_zoom_24h"),
                }
                view_mode = st.radio(
                    tr("view_window_label"),
                    view_mode_keys,
                    format_func=lambda k: view_mode_map.get(k, k),
                    horizontal=True,
                    index=0
                )

                t_fail = symm.failure_time_hours
                max_t = float(max(d.display_time)) if d.display_time else 100.0

                if view_mode == "stable" and t_fail:
                    x_range = [0, t_fail * 1.05]
                elif view_mode == "zoom":
                    x_range = [0, min(24.0, max_t)]
                else:
                    x_range = [0, max_t]

                # Voltage Profile Figure
                fig_v = go.Figure()
                fig_v.add_trace(go.Scatter(
                    x=d.display_time,
                    y=d.voltage_v,
                    mode="lines",
                    name="Cell Potential (V)",
                    line=dict(color="#1f77b4", width=1.5),
                ))

                if t_fail:
                    fig_v.add_vline(
                        x=t_fail,
                        line_width=2,
                        line_dash="dash",
                        line_color="#d62728",
                    )
                    fail_cyc_str = f" (Cycle {symm.failure_cycle})" if symm.failure_cycle else ""
                    st.markdown(
                        f'<div style="background-color: rgba(255, 235, 235, 0.96); color: #c92a2a; border: 1px solid #ffa8a8; border-left: 4px solid #e03131; border-radius: 6px; padding: 7px 12px; margin-bottom: 6px; font-size: 0.85rem; font-weight: 600;">'
                        f'⚠️ Failure Detected at {t_fail:.1f} h{fail_cyc_str} — {format_failure_mode(symm.failure_mode)}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                fig_v.update_layout(
                    title=dict(
                        text=f"{tr('chart_voltage_title')} ({active_report.file_source})",
                        x=0.5,
                        xanchor="center",
                        y=0.95,
                        yanchor="top",
                    ),
                    xaxis=dict(
                        title=dict(text="Time (hours)", standoff=14),
                        range=x_range,
                        rangeslider=dict(visible=True, thickness=0.10),
                        automargin=True,
                    ),
                    yaxis=dict(title=tr("chart_voltage_y"), automargin=True),
                    template="plotly_white",
                    height=410,
                    margin=dict(l=55, r=25, t=55, b=75),
                )
                st.plotly_chart(
                    fig_v,
                    use_container_width=True,
                    config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_symmetric_voltage_profile"}},
                )

                if symm.cycle_metrics:
                    cyc_df = pd.DataFrame([m.model_dump() for m in symm.cycle_metrics])
                    fig_cyc = go.Figure()
                    fig_cyc.add_trace(go.Scatter(
                        x=cyc_df["cycle_number"],
                        y=cyc_df["overpotential_mv"],
                        mode="lines+markers",
                        name="Overpotential η (mV)",
                        line=dict(color="#d62728", width=2),
                    ))
                    fig_cyc.add_trace(go.Scatter(
                        x=cyc_df["cycle_number"],
                        y=cyc_df["voltage_hysteresis_mv"],
                        mode="lines+markers",
                        name="Hysteresis ΔV (mV)",
                        line=dict(color="#ff7f0e", width=1.5, dash="dash"),
                    ))
                    if symm.failure_cycle:
                        fig_cyc.add_vline(
                            x=symm.failure_cycle,
                            line_width=2,
                            line_dash="dash",
                            line_color="#d62728",
                        )
                    fig_cyc.update_layout(
                        title=dict(text=tr("chart_overpotential_title"), x=0.5, xanchor="center"),
                        xaxis=dict(title=dict(text="Cycle Number", standoff=10), automargin=True),
                        yaxis=dict(title=tr("chart_overpotential_y"), automargin=True),
                        legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5),
                        template="plotly_white",
                        height=380,
                        margin=dict(l=55, r=25, t=55, b=95),
                    )
                    st.plotly_chart(
                        fig_cyc,
                        use_container_width=True,
                        config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_symmetric_cycle_metrics"}},
                    )
                pass

            elif active_report.asymmetric_cell:
                asymm = active_report.asymmetric_cell
                d = active_report.processed_data

                st.markdown(f'<div class="section-title">{tr("sec_asymmetric_metrics")}</div>', unsafe_allow_html=True)
                col_as1, col_as2, col_as3, col_as4 = st.columns(4)
                with col_as1:
                    avg_ce_str = f"{asymm.average_ce_percent:.1f} %" if asymm.average_ce_percent is not None else "N/A"
                    st.metric(tr("asymm_avg_ce"), avg_ce_str)
                with col_as2:
                    final_ce_str = f"{asymm.final_ce_percent:.1f} %" if asymm.final_ce_percent is not None else "N/A"
                    st.metric(tr("asymm_final_ce"), final_ce_str)
                with col_as3:
                    cum_cap_str = f"{asymm.cumulative_capacity_mah_cm2:.2f} mAh/cm²" if asymm.cumulative_capacity_mah_cm2 is not None else "N/A"
                    st.metric(tr("asymm_cum_cap"), cum_cap_str)
                with col_as4:
                    nuc_over_str = f"{asymm.mean_nucleation_overpotential_mv:.1f} mV" if asymm.mean_nucleation_overpotential_mv is not None else "N/A"
                    st.metric(tr("asymm_nuc_overpot"), nuc_over_str)

                fig_v = go.Figure()
                fig_v.add_trace(go.Scatter(
                    x=d.display_time,
                    y=d.voltage_v,
                    mode="lines",
                    name="Cell Potential (V)",
                    line=dict(color="#1f77b4", width=1.5),
                ))
                fig_v.update_layout(
                    title=dict(text=f"{tr('chart_voltage_title')} ({active_report.file_source})", x=0.5, xanchor="center"),
                    xaxis=dict(title=dict(text=f"Time ({d.time_unit})", standoff=14), rangeslider=dict(visible=True, thickness=0.10), automargin=True),
                    yaxis=dict(title=tr("chart_voltage_y"), automargin=True),
                    template="plotly_white",
                    height=400,
                    margin=dict(l=55, r=25, t=55, b=75),
                )
                st.plotly_chart(
                    fig_v,
                    use_container_width=True,
                    config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_asymmetric_voltage_profile"}},
                )

                if asymm.cycle_metrics:
                    as_df = pd.DataFrame([m.model_dump() for m in asymm.cycle_metrics])
                    fig_as = go.Figure()
                    fig_as.add_trace(go.Scatter(
                        x=as_df["cycle_number"],
                        y=as_df["coulombic_efficiency_percent"],
                        mode="lines+markers",
                        name="Coulombic Efficiency (%)",
                        line=dict(color="#2ca02c", width=2),
                    ))
                    fig_as.update_layout(
                        title=dict(text="Coulombic Efficiency vs Cycle Number", x=0.5, xanchor="center"),
                        xaxis=dict(title="Cycle Number", automargin=True),
                        yaxis=dict(title="Coulombic Efficiency (%)", automargin=True),
                        template="plotly_white",
                        height=340,
                        margin=dict(l=55, r=25, t=55, b=60),
                    )
                    st.plotly_chart(
                        fig_as,
                        use_container_width=True,
                        config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_asymmetric_ce_profile"}},
                    )

                pass

            elif active_report.full_cell:
                fc = active_report.full_cell
                d = active_report.processed_data

                st.markdown(f'<div class="section-title">{tr("sec_full_cell_metrics")}</div>', unsafe_allow_html=True)
                col_fc1, col_fc2, col_fc3, col_fc4, col_fc5 = st.columns(5)
                with col_fc1:
                    ret_str = f"{fc.capacity_retention_percent:.1f} %" if fc.capacity_retention_percent is not None else "N/A"
                    st.metric(tr("fc_retention"), ret_str)
                with col_fc2:
                    init_str = f"{fc.initial_discharge_capacity_mah_g:.1f} mAh/g" if fc.initial_discharge_capacity_mah_g is not None else "N/A"
                    st.metric(tr("fc_init_cap"), init_str)
                with col_fc3:
                    fin_str = f"{fc.final_discharge_capacity_mah_g:.1f} mAh/g" if fc.final_discharge_capacity_mah_g is not None else "N/A"
                    st.metric(tr("fc_final_cap"), fin_str)
                with col_fc4:
                    ce_str = f"{fc.average_coulombic_efficiency_percent:.2f} %" if fc.average_coulombic_efficiency_percent is not None else "N/A"
                    st.metric(tr("fc_avg_ce"), ce_str)
                with col_fc5:
                    ee_str = f"{fc.average_energy_efficiency_percent:.1f} %" if fc.average_energy_efficiency_percent is not None else "N/A"
                    st.metric(tr("fc_energy_eff"), ee_str)

                is_summary = d.metadata.get("is_cycle_summary", False)
                if not is_summary and len(d.voltage_v) > len(fc.cycle_numbers):
                    fig_v = go.Figure()
                    fig_v.add_trace(go.Scatter(
                        x=d.display_time,
                        y=d.voltage_v,
                        mode="lines",
                        name="Full Cell Voltage (V)",
                        line=dict(color="#1f77b4", width=1.5),
                    ))
                    fig_v.update_layout(
                        title=dict(text=f"Full Cell Galvanostatic Voltage vs Time ({active_report.file_source})", x=0.5, xanchor="center"),
                        xaxis=dict(title=dict(text=f"Time ({d.time_unit})", standoff=14), rangeslider=dict(visible=True, thickness=0.10), automargin=True),
                        yaxis=dict(title="Cell Voltage (V)", automargin=True),
                        template="plotly_white",
                        height=400,
                        margin=dict(l=55, r=25, t=55, b=75),
                    )
                    st.plotly_chart(
                        fig_v,
                        use_container_width=True,
                        config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_full_cell_voltage_profile"}},
                    )

                if fc.cycle_numbers and len(fc.cycle_numbers) >= 1:
                    fig_fc = go.Figure()
                    fig_fc.add_trace(go.Scatter(
                        x=fc.cycle_numbers,
                        y=fc.discharge_capacities_mah_g,
                        mode="lines+markers",
                        name=tr("fc_trace_capacity"),
                        marker=dict(symbol="circle", size=6, color="#1f77b4"),
                        line=dict(color="#1f77b4", width=2),
                        yaxis="y1",
                    ))
                    fig_fc.add_trace(go.Scatter(
                        x=fc.cycle_numbers,
                        y=fc.coulombic_efficiencies,
                        mode="lines+markers",
                        name=tr("fc_trace_ce"),
                        marker=dict(symbol="diamond", size=6, color="#ff7f0e"),
                        line=dict(color="#ff7f0e", width=1.5, dash="dot"),
                        yaxis="y2",
                    ))

                    min_ce = min(fc.coulombic_efficiencies) if fc.coulombic_efficiencies else 80.0
                    max_ce = max(fc.coulombic_efficiencies) if fc.coulombic_efficiencies else 100.0
                    y2_min = max(0.0, min(80.0, min_ce - 5.0))
                    y2_max = min(150.0, max(105.0, max_ce + 5.0))

                    fig_fc.update_layout(
                        title=dict(text=f"{tr('fc_chart_title')} ({active_report.file_source})", x=0.5, xanchor="center"),
                        xaxis=dict(title=dict(text=tr("fc_xaxis_cycle"), standoff=10), showgrid=True, automargin=True),
                        yaxis=dict(
                            title=tr("fc_yaxis_cap"),
                            title_font=dict(color="#1f77b4"),
                            tickfont=dict(color="#1f77b4"),
                            side="left",
                            showgrid=True,
                            automargin=True,
                        ),
                        yaxis2=dict(
                            title=tr("fc_yaxis_ce"),
                            title_font=dict(color="#ff7f0e"),
                            tickfont=dict(color="#ff7f0e"),
                            overlaying="y",
                            side="right",
                            showgrid=False,
                            range=[y2_min, y2_max],
                            automargin=True,
                        ),
                        hovermode="x unified",
                        legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5),
                        template="plotly_white",
                        height=450,
                        margin=dict(l=55, r=60, t=55, b=95),
                    )
                    st.plotly_chart(
                        fig_fc,
                        use_container_width=True,
                        config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_full_cell_capacity_ce"}},
                    )
                pass

            elif active_report.cv:
                cv = active_report.cv
                d = active_report.processed_data

                st.markdown(f'<div class="section-title">{tr("sec_cv_metrics")}</div>', unsafe_allow_html=True)
                col_cv1, col_cv2, col_cv3, col_cv4, col_cv5 = st.columns(5)
                with col_cv1:
                    epa_str = f"{cv.anodic_peak_potential_epa_v:.3f} V" if cv.anodic_peak_potential_epa_v is not None else "N/A"
                    st.metric(tr("cv_epa"), epa_str)
                with col_cv2:
                    epc_str = f"{cv.cathodic_peak_potential_epc_v:.3f} V" if cv.cathodic_peak_potential_epc_v is not None else "N/A"
                    st.metric(tr("cv_epc"), epc_str)
                with col_cv3:
                    dep_str = f"{cv.peak_separation_delta_ep_mv:.1f} mV" if cv.peak_separation_delta_ep_mv is not None else "N/A"
                    st.metric(tr("cv_delta_ep"), dep_str)
                with col_cv4:
                    ratio_str = f"{cv.current_ratio_ipa_ipc:.2f}" if cv.current_ratio_ipa_ipc is not None else "N/A"
                    st.metric(tr("cv_ratio"), ratio_str)
                with col_cv5:
                    on_plate = f"{cv.plating_onset_potential_v:.3f} V" if cv.plating_onset_potential_v is not None else "N/A"
                    st.metric(tr("cv_plating_onset"), on_plate)

                has_cyc = d.cycle_number is not None and len(d.cycle_number) == len(d.voltage_v)
                unique_cycs = sorted(list(set(d.cycle_number))) if has_cyc else []

                if len(unique_cycs) > 1:
                    cyc_opts = ["all"] + [str(c) for c in unique_cycs[:20]]
                    cyc_labels = {"all": tr("view_full_test"), **{str(c): f"Cycle {c}" for c in unique_cycs[:20]}}
                    sel_cyc = st.selectbox(
                        "Cycle Filter",
                        options=cyc_opts,
                        format_func=lambda k: cyc_labels.get(k, k),
                        key="cv_cyc_filter",
                    )
                else:
                    sel_cyc = "all"

                fig_cv = go.Figure()
                if has_cyc and sel_cyc != "all":
                    target_c = int(sel_cyc)
                    mask = [c == target_c for c in d.cycle_number]
                    sub_v = [v for v, m in zip(d.voltage_v, mask) if m]
                    sub_i = [i for i, m in zip(d.current_ma, mask) if m]
                    fig_cv.add_trace(go.Scatter(
                        x=sub_v,
                        y=sub_i,
                        mode="lines",
                        name=f"Cycle {target_c}",
                        line=dict(color="#1f77b4", width=2),
                    ))
                elif has_cyc and len(unique_cycs) > 1:
                    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
                    for c_idx, c_num in enumerate(unique_cycs[:10]):
                        mask = [c == c_num for c in d.cycle_number]
                        sub_v = [v for v, m in zip(d.voltage_v, mask) if m]
                        sub_i = [i for i, m in zip(d.current_ma, mask) if m]
                        col = colors[c_idx % len(colors)]
                        fig_cv.add_trace(go.Scatter(
                            x=sub_v,
                            y=sub_i,
                            mode="lines",
                            name=f"Cycle {c_num}",
                            line=dict(color=col, width=1.8),
                        ))
                else:
                    fig_cv.add_trace(go.Scatter(
                        x=d.voltage_v,
                        y=d.current_ma,
                        mode="lines",
                        name=tr("cv_trace_name"),
                        line=dict(color="#1f77b4", width=2),
                    ))

                if cv.anodic_peak_potential_epa_v is not None and cv.anodic_peak_current_ipa_ma is not None:
                    fig_cv.add_trace(go.Scatter(
                        x=[cv.anodic_peak_potential_epa_v],
                        y=[cv.anodic_peak_current_ipa_ma],
                        mode="markers+text",
                        name=f"E_pa ({cv.anodic_peak_potential_epa_v:.3f} V)",
                        text=["E_pa"],
                        textposition="top center",
                        marker=dict(symbol="triangle-up", size=13, color="#d62728", line=dict(width=1, color="black")),
                    ))

                if cv.cathodic_peak_potential_epc_v is not None and cv.cathodic_peak_current_ipc_ma is not None:
                    fig_cv.add_trace(go.Scatter(
                        x=[cv.cathodic_peak_potential_epc_v],
                        y=[cv.cathodic_peak_current_ipc_ma],
                        mode="markers+text",
                        name=f"E_pc ({cv.cathodic_peak_potential_epc_v:.3f} V)",
                        text=["E_pc"],
                        textposition="bottom center",
                        marker=dict(symbol="triangle-down", size=13, color="#2ca02c", line=dict(width=1, color="black")),
                    ))

                if cv.plating_onset_potential_v is not None:
                    fig_cv.add_vline(
                        x=cv.plating_onset_potential_v,
                        line_dash="dot",
                        line_color="#7f7f7f",
                        annotation_text=f"Plating Onset: {cv.plating_onset_potential_v:.3f} V",
                        annotation_position="bottom left",
                    )

                if cv.stripping_onset_potential_v is not None:
                    fig_cv.add_vline(
                        x=cv.stripping_onset_potential_v,
                        line_dash="dot",
                        line_color="#ff7f0e",
                        annotation_text=f"Stripping Onset: {cv.stripping_onset_potential_v:.3f} V",
                        annotation_position="top right",
                    )

                fig_cv.update_layout(
                    title=dict(text=f"{tr('chart_cv_title')} ({active_report.file_source})", x=0.5, xanchor="center"),
                    xaxis=dict(title=dict(text=tr("chart_cv_x"), standoff=10), automargin=True),
                    yaxis=dict(title=tr("chart_cv_y"), automargin=True),
                    legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5),
                    template="plotly_white",
                    height=450,
                    margin=dict(l=55, r=25, t=55, b=95),
                )
                st.plotly_chart(
                    fig_cv,
                    use_container_width=True,
                    config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_cyclic_voltammetry"}},
                )

            elif active_report.lsv:
                lsv = active_report.lsv
                d = active_report.processed_data

                st.markdown(f'<div class="section-title">{tr("sec_lsv_metrics")}</div>', unsafe_allow_html=True)
                col_lsv1, col_lsv2, col_lsv3, col_lsv4, col_lsv5 = st.columns(5)
                with col_lsv1:
                    ecorr_str = f"{lsv.corrosion_potential_ecorr_v:.3f} V" if lsv.corrosion_potential_ecorr_v is not None else "N/A"
                    st.metric(tr("lsv_ecorr"), ecorr_str)
                with col_lsv2:
                    jcorr_str = f"{lsv.corrosion_current_jcorr_ma_cm2:.4f} mA/cm²" if lsv.corrosion_current_jcorr_ma_cm2 is not None else "N/A"
                    st.metric(tr("lsv_jcorr"), jcorr_str)
                with col_lsv3:
                    betac_str = f"{lsv.tafel_slope_cathodic_mv_per_dec:.1f} mV/dec" if lsv.tafel_slope_cathodic_mv_per_dec is not None else "N/A"
                    st.metric(tr("lsv_beta_c"), betac_str)
                with col_lsv4:
                    betaa_str = f"{lsv.tafel_slope_anodic_mv_per_dec:.1f} mV/dec" if lsv.tafel_slope_anodic_mv_per_dec is not None else "N/A"
                    st.metric(tr("lsv_beta_a"), betaa_str)
                with col_lsv5:
                    her_str = f"{lsv.her_onset_potential_v:.3f} V" if lsv.her_onset_potential_v is not None else "N/A"
                    st.metric(tr("lsv_her_onset"), her_str)

                # Isolate active linear sweep from pre-sweep settling / OCP points
                v_arr = np.array(d.voltage_v, dtype=float)
                j_arr = np.array(d.current_density_ma_cm2, dtype=float)
                if len(v_arr) > 10:
                    if v_arr[-1] >= v_arr[0]:
                        start_idx = int(np.argmin(v_arr[: min(50, len(v_arr))]))
                    else:
                        start_idx = int(np.argmax(v_arr[: min(50, len(v_arr))]))
                    v_clean = v_arr[start_idx:].tolist()
                    j_clean = j_arr[start_idx:].tolist()
                else:
                    v_clean = d.voltage_v
                    j_clean = d.current_density_ma_cm2

                col_plot1, col_plot2 = st.columns(2)

                with col_plot1:
                    fig_lsv = go.Figure()
                    fig_lsv.add_trace(go.Scatter(
                        x=v_clean,
                        y=j_clean,
                        mode="lines",
                        name="j (mA/cm²)",
                        line=dict(color="#d62728", width=2),
                    ))
                    if lsv.corrosion_potential_ecorr_v is not None:
                        fig_lsv.add_vline(
                            x=lsv.corrosion_potential_ecorr_v,
                            line_dash="dash",
                            line_color="#1f77b4",
                            annotation_text=f"E_corr: {lsv.corrosion_potential_ecorr_v:.3f} V",
                            annotation_position="top left",
                        )
                    if lsv.her_onset_potential_v is not None:
                        fig_lsv.add_vline(
                            x=lsv.her_onset_potential_v,
                            line_dash="dot",
                            line_color="#9467bd",
                            annotation_text=f"HER: {lsv.her_onset_potential_v:.3f} V",
                            annotation_position="bottom right",
                        )
                    fig_lsv.update_layout(
                        title=dict(text=tr("chart_lsv_title"), x=0.5, xanchor="center"),
                        xaxis=dict(title=tr("chart_cv_x"), automargin=True),
                        yaxis=dict(title=tr("chart_lsv_y"), automargin=True),
                        template="plotly_white",
                        height=390,
                        margin=dict(l=55, r=25, t=55, b=60),
                    )
                    st.plotly_chart(
                        fig_lsv,
                        use_container_width=True,
                        config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_lsv_polarization"}},
                    )

                with col_plot2:
                    j_abs_arr = np.abs(np.array(j_clean, dtype=float))
                    safe_j = np.where(j_abs_arr < 1e-8, 1e-8, j_abs_arr)
                    log_j = np.log10(safe_j)

                    fig_tafel = go.Figure()
                    fig_tafel.add_trace(go.Scatter(
                        x=v_clean,
                        y=log_j.tolist(),
                        mode="lines",
                        name="log₁₀|j|",
                        line=dict(color="#9467bd", width=2),
                    ))
                    if lsv.corrosion_potential_ecorr_v is not None:
                        fig_tafel.add_vline(
                            x=lsv.corrosion_potential_ecorr_v,
                            line_dash="dash",
                            line_color="#1f77b4",
                            annotation_text=f"E_corr: {lsv.corrosion_potential_ecorr_v:.3f} V",
                            annotation_position="top left",
                        )
                    fig_tafel.update_layout(
                        title=dict(text=tr("chart_tafel_title"), x=0.5, xanchor="center"),
                        xaxis=dict(title=tr("chart_cv_x"), automargin=True),
                        yaxis=dict(title=tr("chart_tafel_y"), automargin=True),
                        template="plotly_white",
                        height=390,
                        margin=dict(l=55, r=25, t=55, b=60),
                    )
                    st.plotly_chart(
                        fig_tafel,
                        use_container_width=True,
                        config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_tafel_slope"}},
                    )

            elif active_report.eis:
                eis = active_report.eis
                d = active_report.processed_data

                st.markdown(f'<div class="section-title">{tr("sec_eis_metrics")}</div>', unsafe_allow_html=True)
                col_eis1, col_eis2, col_eis3, col_eis4 = st.columns(4)
                with col_eis1:
                    rs_str = f"{eis.solution_resistance_rs_ohm:.2f} Ω" if eis.solution_resistance_rs_ohm is not None else "N/A"
                    st.metric(tr("eis_rs"), rs_str)
                with col_eis2:
                    rct_str = f"{eis.charge_transfer_resistance_rct_ohm:.2f} Ω" if eis.charge_transfer_resistance_rct_ohm is not None else "N/A"
                    st.metric(tr("eis_rct"), rct_str)
                with col_eis3:
                    f_str = f"{eis.characteristic_frequency_hz:.1f} Hz" if eis.characteristic_frequency_hz is not None else "N/A"
                    st.metric(tr("eis_f_apex"), f_str)
                with col_eis4:
                    ckt_str = eis.equivalent_circuit or "R_s + R_ct // CPE"
                    st.metric(tr("eis_circuit"), ckt_str)

                zr = (d.metadata.get("z_real_ohm") if (hasattr(d, "metadata") and d.metadata) else None) or []
                zi = (d.metadata.get("z_imag_ohm") if (hasattr(d, "metadata") and d.metadata) else None) or []
                neg_zi = ([-z if np.mean(zi) < 0 else z for z in zi]) if len(zi) > 0 else []

                fig_nyquist = go.Figure()
                if zr and neg_zi:
                    fig_nyquist.add_trace(go.Scatter(
                        x=zr,
                        y=neg_zi,
                        mode="lines+markers",
                        name="Nyquist (-Z'' vs Z')",
                        line=dict(color="#1f77b4", width=2),
                        marker=dict(size=7, color="#1f77b4"),
                    ))

                    if eis.solution_resistance_rs_ohm is not None:
                        fig_nyquist.add_annotation(
                            x=eis.solution_resistance_rs_ohm,
                            y=0,
                            text=f"R_s ({eis.solution_resistance_rs_ohm:.1f} Ω)",
                            showarrow=True,
                            arrowhead=2,
                            arrowcolor="#2ca02c",
                            ax=0,
                            ay=-30,
                            font=dict(color="#2ca02c", size=11),
                        )

                    if eis.charge_transfer_resistance_rct_ohm is not None and neg_zi:
                        apex_idx = int(np.argmax(neg_zi))
                        apex_x = zr[apex_idx] if apex_idx < len(zr) else 0.0
                        apex_y = neg_zi[apex_idx]
                        freq_text = f"f_apex: {eis.characteristic_frequency_hz:.1f} Hz" if eis.characteristic_frequency_hz else "Apex"
                        fig_nyquist.add_annotation(
                            x=apex_x,
                            y=apex_y,
                            text=freq_text,
                            showarrow=True,
                            arrowhead=2,
                            arrowcolor="#d62728",
                            ax=30,
                            ay=-25,
                            font=dict(color="#d62728", size=11),
                        )
                else:
                    st.warning("Raw impedance spectrum data (z_real_ohm, z_imag_ohm) is missing from report metadata.")
                    fig_nyquist.add_annotation(
                        text="⚠️ Raw impedance spectrum data (z_real_ohm / z_imag_ohm) not available",
                        xref="paper",
                        yref="paper",
                        x=0.5,
                        y=0.5,
                        showarrow=False,
                        font=dict(color="#d97706", size=14),
                    )

                fig_nyquist.update_layout(
                    title=dict(text=f"{tr('chart_nyquist_title')} ({active_report.file_source})", x=0.5, xanchor="center"),
                    xaxis=dict(title=tr("chart_nyquist_x"), automargin=True),
                    yaxis=dict(
                        title=tr("chart_nyquist_y"),
                        scaleanchor="x",
                        scaleratio=1,
                        automargin=True,
                    ),
                    template="plotly_white",
                    height=480,
                    margin=dict(l=55, r=25, t=55, b=60),
                )
                st.plotly_chart(
                    fig_nyquist,
                    use_container_width=True,
                    config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_eis_nyquist"}},
                )

            else:
                d = active_report.processed_data
                v_arr = np.array(d.voltage_v) if d.voltage_v else np.array([0.0])

                st.markdown(f'<div class="section-title">{tr("sec_general_cycling_metrics")}</div>', unsafe_allow_html=True)
                col_g1, col_g2, col_g3, col_g4 = st.columns(4)
                with col_g1:
                    st.metric(tr("general_duration"), f"{max(d.display_time, default=0.0):.1f} {d.time_unit}")
                with col_g2:
                    st.metric(tr("general_data_points"), f"{len(d.voltage_v):,}")
                with col_g3:
                    st.metric(tr("general_max_v"), f"{float(np.max(v_arr)):.4f} V")
                with col_g4:
                    st.metric(tr("general_min_v"), f"{float(np.min(v_arr)):.4f} V")

                fig_gen = go.Figure()
                fig_gen.add_trace(go.Scatter(
                    x=d.display_time,
                    y=d.voltage_v,
                    mode="lines",
                    name="Potential (V)",
                    line=dict(color="#1f77b4", width=1.5),
                ))
                fig_gen.update_layout(
                    title=dict(text=f"Electrochemical Potential vs Time ({active_report.file_source})", x=0.5, xanchor="center"),
                    xaxis=dict(title=f"Time ({d.time_unit})", rangeslider=dict(visible=True), automargin=True),
                    yaxis=dict(title="Cell Potential vs Zn/Zn²⁺ (V)", automargin=True),
                    template="plotly_white",
                    height=400,
                    margin=dict(l=55, r=25, t=55, b=60),
                )
                st.plotly_chart(
                    fig_gen,
                    use_container_width=True,
                    config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_general_potential"}},
                )

                if len(d.current_ma) > 0 and any(abs(x) > 0.001 for x in d.current_ma):
                    fig_i = go.Figure()
                    fig_i.add_trace(go.Scatter(
                        x=d.display_time,
                        y=d.current_ma,
                        mode="lines",
                        name="Current (mA)",
                        line=dict(color="#ff7f0e", width=1.5),
                    ))
                    fig_i.update_layout(
                        title=dict(text=f"Applied Current vs Time ({active_report.file_source})", x=0.5, xanchor="center"),
                        xaxis=dict(title=f"Time ({d.time_unit})", automargin=True),
                        yaxis=dict(title="Current (mA)", automargin=True),
                        template="plotly_white",
                        height=300,
                        margin=dict(l=55, r=25, t=55, b=60),
                    )
                    st.plotly_chart(
                        fig_i,
                        use_container_width=True,
                        config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_general_current"}},
                    )

            # Clean Dataset Exporters (OriginLab / GraphPad Prism)
            st.markdown(f'<div class="section-title">{tr("sec_dataset_export")}</div>', unsafe_allow_html=True)
            col_dl_ds1, col_dl_ds2 = st.columns(2)
            with col_dl_ds1:
                st.download_button(
                    tr("btn_dl_dataset_xlsx"),
                    data=cached_generate_electrochemical_dataset_xlsx(active_report),
                    file_name=f"{active_report.sample_id}_Clean_Dataset.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                    key="step3_btn_dl_dataset_xlsx",
                    help=tr("help_dl_dataset_xlsx"),
                )
            with col_dl_ds2:
                st.download_button(
                    tr("btn_dl_dataset_csv"),
                    data=cached_generate_electrochemical_dataset_csv(active_report),
                    file_name=f"{active_report.sample_id}_Clean_Timeseries.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="step3_btn_dl_dataset_csv",
                    help=tr("help_dl_dataset_csv"),
                )


# =============================================================================
# TAB 5: EXPERIMENT SUMMARY & EXPORT
# =============================================================================
if tab_summary is not None and tab_summary.open:
    with tab_summary:
        st.markdown(f"### **{tr('tab5_title')}**")
        st.markdown(tr("tab5_desc"))

        if is_demo:
            campaign: Optional[CampaignResult] = st.session_state.campaign_result
        else:
            campaign: Optional[CampaignResult] = st.session_state.get("custom_campaign_result")

        if campaign:
            best = campaign.best_candidate
            best_report_html = cached_render_analysis_report_html(best.analysis_report) if (best and best.analysis_report) else None
            summary_col1, summary_col2 = st.columns(2)

            with summary_col1:
                st.markdown(f"#### **{tr('sec_campaign_metadata')}**")
                st.json({
                    "experiment_id": campaign.campaign_id,
                    "target_salt": format_chem_formula(campaign.target_salt),
                    "created_at": campaign.created_at,
                    "total_iterations": campaign.total_iterations,
                    "candidate_count": len(campaign.cell_results),
                    "optimal_balance_candidates_count": len(campaign.pareto_optimal_candidates),
                    "best_sample_id": best.sample_id if best else "N/A",
                    "best_performance_score": best.performance_score if best else 0.0,
                })

            with summary_col2:
                st.markdown(f"#### **{tr('sec_audit_trail')}**")
                st.markdown(f"""
                - **Reported Literature Baseline:** {campaign.formulation_plan.additive_name} in {format_chem_formula(campaign.formulation_plan.anchor.parent_salt)}
                - **Target Electrolyte Salt:** {format_chem_formula(campaign.target_salt)}
                - **Concentration Scaling Factor:** {campaign.formulation_plan.anchor.scaling_factor:.2f}x
                - **Optimization Rounds Executed:** {campaign.total_iterations} Round(s)
                - **Total Formulations Evaluated:** {len(campaign.cell_results)} Candidates
                - **Robotic Rack Format:** {campaign.dispensing_schedule.rack_format} ({len(campaign.dispensing_schedule.vials)} vials allocated)
                - **Deck Flow Rates:** {campaign.dispensing_schedule.default_aspiration_rate_ul_s} µL/s aspiration, {campaign.dispensing_schedule.default_dispense_rate_ul_s} µL/s dispense
                - **Delaney ESOL Capping:** {'Active (Enforced 80% Saturation Ceiling)' if campaign.formulation_plan.anchor.is_capped_by_solubility else 'Uncapped (High Solubility Margin)'}
                """)

            # Display Multi-Round Campaign History Table
            if campaign.history:
                st.markdown(f"#### **{tr('sec_seq_history')}**")
                hist_df = pd.DataFrame(campaign.history)
                st.dataframe(
                    hist_df,
                    column_config={
                        "iteration_round": st.column_config.NumberColumn("Iteration Round"),
                        "new_samples": st.column_config.NumberColumn("New Samples"),
                        "total_cells": st.column_config.NumberColumn("Total Cumulative Cells"),
                        "best_sample_id": st.column_config.TextColumn("Champion Sample"),
                        "best_score": st.column_config.NumberColumn("Champion Score", format="%.2f"),
                    },
                    hide_index=True,
                    use_container_width=True,
                )

            with st.expander(f"📥 {tr('sec_download_center')}", expanded=False):
                dl_c1, dl_c2, dl_c3, dl_c4 = st.columns(4)

                out_dir = Path(campaign.output_dir)

                with dl_c1:
                    st.markdown(
                        f'<div class="dl-center-col-header" style="min-height: 2.75rem; display: flex; align-items: flex-end; font-weight: 700; margin-bottom: 6px; line-height: 1.25;">{tr("sec_export_campaign")}</div>',
                        unsafe_allow_html=True,
                    )
                    st.download_button(
                        tr("btn_dl_campaign_xlsx"),
                        data=cached_generate_campaign_summary_xlsx(campaign),
                        file_name="Autonomous_Battery_Optimization_Laboratory_Experiment_Dossier.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                        key="tab5_btn_dl_campaign_xlsx",
                        help=tr("help_dl_campaign_xlsx"),
                    )
                    st.download_button(
                        tr("btn_dl_campaign_docx"),
                        data=cached_generate_campaign_summary_docx(campaign),
                        file_name="Autonomous_Battery_Optimization_Laboratory_Experiment_Dossier.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        use_container_width=True,
                        key="tab5_btn_dl_campaign_docx",
                        help=tr("help_dl_campaign_docx"),
                    )
                    st.download_button(
                        tr("btn_dl_campaign_txt"),
                        data=cached_generate_campaign_summary_txt(campaign),
                        file_name="Autonomous_Battery_Optimization_Laboratory_Experiment_Dossier.txt",
                        mime="text/plain",
                        use_container_width=True,
                        key="tab5_btn_dl_campaign_txt",
                        help=tr("help_dl_campaign_txt"),
                    )
                    st.download_button(
                        tr("btn_dl_campaign_summary"),
                        data=cached_campaign_summary_json(campaign),
                        file_name="Autonomous_Battery_Optimization_Experiment_Summary.json",
                        mime="application/json",
                        use_container_width=True,
                        key="tab5_btn_dl_campaign_json",
                        help=tr("help_dl_campaign_json"),
                    )

                with dl_c2:
                    st.markdown(
                        f'<div class="dl-center-col-header" style="min-height: 2.75rem; display: flex; align-items: flex-end; font-weight: 700; margin-bottom: 6px; line-height: 1.25;">{tr("sec_export_protocol")}</div>',
                        unsafe_allow_html=True,
                    )
                    st.download_button(
                        tr("btn_dl_dispensing_xlsx"),
                        data=cached_generate_dispensing_schedule_xlsx(campaign.dispensing_schedule),
                        file_name="Opentrons_OT2_Robotic_Dispensing_Schedule.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                        key="tab5_btn_dl_dispensing_xlsx",
                        help="Microsoft Excel spreadsheet of Opentrons OT-2 robotic dispensing schedule.",
                    )
                    st.download_button(
                        tr("btn_dl_dispensing_docx"),
                        data=cached_generate_dispensing_schedule_docx(campaign.dispensing_schedule),
                        file_name="Opentrons_OT2_Robotic_Dispensing_Schedule.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        use_container_width=True,
                        key="tab5_btn_dl_dispensing_docx",
                        help="Microsoft Word lab protocol for Opentrons OT-2 robot execution.",
                    )
                    st.download_button(
                        tr("btn_dl_dispensing_txt"),
                        data=cached_generate_dispensing_schedule_txt(campaign.dispensing_schedule),
                        file_name="Opentrons_OT2_Robotic_Dispensing_Schedule.txt",
                        mime="text/plain",
                        use_container_width=True,
                        key="tab5_btn_dl_dispensing_txt",
                        help="Plain text robotic dispensing schedule.",
                    )
                    st.download_button(
                        tr("btn_dl_dispensing"),
                        data=cached_dispensing_schedule_json(campaign.dispensing_schedule),
                        file_name="Opentrons_OT2_Robotic_Dispensing_Schedule.json",
                        mime="application/json",
                        use_container_width=True,
                        key="tab5_btn_dl_dispensing_json",
                        help="Standard JSON file for automated OT-2 robot execution.",
                    )
                    # Check for round 1 schedule
                    r1_sched = out_dir / "dispensing_schedule_round_1.json"
                    if r1_sched.exists():
                        st.download_button(
                            "💾 Round 1 Schedule (.json)",
                            data=r1_sched.read_text(encoding="utf-8"),
                            file_name="Opentrons_OT2_Robotic_Dispensing_Schedule_Round_1.json",
                            mime="application/json",
                            use_container_width=True,
                            key="tab5_btn_dl_dispensing_r1_json",
                        )

                with dl_c3:
                    st.markdown(
                        f'<div class="dl-center-col-header" style="min-height: 2.75rem; display: flex; align-items: flex-end; font-weight: 700; margin-bottom: 6px; line-height: 1.25;">{tr("sec_export_formulation")}</div>',
                        unsafe_allow_html=True,
                    )
                    st.download_button(
                        tr("btn_dl_doe_xlsx"),
                        data=cached_generate_doe_plan_xlsx(campaign.formulation_plan),
                        file_name="Electrolyte_Formulation_DoE_Plan.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                        key="tab5_btn_dl_doe_xlsx",
                        help="Microsoft Excel spreadsheet of formulation DoE design points.",
                    )
                    st.download_button(
                        tr("btn_dl_doe_docx"),
                        data=cached_generate_doe_plan_docx(campaign.formulation_plan),
                        file_name="Electrolyte_Formulation_DoE_Plan.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        use_container_width=True,
                        key="tab5_btn_dl_doe_docx",
                        help="Microsoft Word document of formulation DoE plan.",
                    )
                    st.download_button(
                        tr("btn_dl_doe_txt"),
                        data=cached_generate_doe_plan_txt(campaign.formulation_plan),
                        file_name="Electrolyte_Formulation_DoE_Plan.txt",
                        mime="text/plain",
                        use_container_width=True,
                        key="tab5_btn_dl_doe_txt",
                        help="Plain text formulation DoE plan.",
                    )
                    st.download_button(
                        tr("btn_dl_doe"),
                        data=cached_doe_plan_json(campaign.formulation_plan),
                        file_name="Electrolyte_Formulation_DoE_Plan.json",
                        mime="application/json",
                        use_container_width=True,
                        key="tab5_btn_dl_doe_json",
                        help="Machine JSON data of formulation DoE plan.",
                    )
                    # Check for round 1 plan
                    r1_plan = out_dir / "doe_plan_round_1.json"
                    if r1_plan.exists():
                        st.download_button(
                            "💾 Round 1 Plan (.json)",
                            data=r1_plan.read_text(encoding="utf-8"),
                            file_name="Electrolyte_Formulation_DoE_Plan_Round_1.json",
                            mime="application/json",
                            use_container_width=True,
                            key="tab5_btn_dl_doe_r1_json",
                        )

                with dl_c4:
                    st.markdown(
                        f'<div class="dl-center-col-header" style="min-height: 2.75rem; display: flex; align-items: flex-end; font-weight: 700; margin-bottom: 6px; line-height: 1.25;">{tr("sec_export_interactive")}</div>',
                        unsafe_allow_html=True,
                    )
                    if best and best.analysis_report and best_report_html:
                        st.download_button(
                            tr("btn_dl_html_dashboard"),
                            data=best_report_html,
                            file_name="Zinc_Battery_Electrochemical_Analysis_Dashboard.html",
                            mime="text/html",
                            use_container_width=True,
                            key="tab5_btn_dl_html_dashboard",
                            help="Interactive Plotly HTML standalone dashboard viewable in any web browser.",
                        )
                        st.download_button(
                            tr("btn_dl_dataset_xlsx"),
                            data=cached_generate_electrochemical_dataset_xlsx(best.analysis_report),
                            file_name=f"{best.sample_id}_Champion_Clean_Dataset.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True,
                            key="tab5_btn_dl_dataset_xlsx",
                            help=tr("help_dl_dataset_xlsx"),
                        )
                        st.download_button(
                            tr("btn_dl_dataset_csv"),
                            data=cached_generate_electrochemical_dataset_csv(best.analysis_report),
                            file_name=f"{best.sample_id}_Champion_Clean_Timeseries.csv",
                            mime="text/csv",
                            use_container_width=True,
                            key="tab5_btn_dl_dataset_csv",
                            help=tr("help_dl_dataset_csv"),
                        )

            # Embedded standalone HTML preview
            st.markdown(f'<div class="section-title">{tr("sec_html_preview")}</div>', unsafe_allow_html=True)
            if best and best.analysis_report and best_report_html:
                st.components.v1.html(best_report_html, height=650, scrolling=True)
        else:
            if is_demo:
                st.info("Run an automated experiment in Tab 1 to generate executive reports and download artifacts.")
            else:
                st.info(tr("custom_mode_summary_empty_notice"))
