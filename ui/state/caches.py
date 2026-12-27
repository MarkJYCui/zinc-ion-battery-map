"""Bounded Streamlit cache wrappers and deterministic content hashers for exports, HTML, & BO surfaces."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import streamlit as st

import export_engine
from analysis.visualization import ElectrochemicalPlotEngine
from exports.electrochemistry import BatchExportItem
from models import (
    CampaignResult,
    DispensingSchedule,
    DoEPlan,
    ElectrochemicalAnalysisReport,
    FormulationConstraints,
    OptimizationObservation,
)
from optimization.bo_engine import (
    BayesianOptimizationEngine,
    _extract_kernel_lengthscales,
    infer_objectives_from_observations,
)

logger = logging.getLogger(__name__)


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


def _paper_attr(paper: Any, attr: str) -> str:
    if paper is None:
        return ""
    if isinstance(paper, Mapping):
        return str(paper.get(attr) or "")
    return str(getattr(paper, attr, None) or "")


def _hash_mined_records(records: Sequence[Mapping[str, Any]]) -> str:
    """Compute a deterministic SHA-256 signature of mined literature or batch PDF records."""
    h = hashlib.sha256()
    for rec in records or ():
        paper = rec.get("paper")
        rec_adds = rec.get("additives") or ([rec["additive"]] if rec.get("additive") is not None else [])
        add_sigs: List[Tuple[Any, ...]] = []
        for a in rec_adds:
            if a is None:
                continue
            oc = getattr(a, "optimal_concentration", None)
            bc = getattr(a, "battery_context", None)
            add_sigs.append((
                getattr(a, "name", "") or "",
                getattr(a, "smiles", "") or "",
                getattr(oc, "value", None) if oc else None,
                getattr(oc, "unit", None) if oc else None,
                getattr(bc, "baseline_electrolyte", None) if bc else None,
                getattr(a, "extraction_method", None),
            ))
        sugg = rec.get("suggested_analogue")
        sugg_sig = str(getattr(sugg, "name", "") or "") if sugg is not None else ""
        h.update(
            json.dumps(
                [
                    _paper_attr(paper, "paper_id"),
                    _paper_attr(paper, "doi"),
                    _paper_attr(paper, "title"),
                    str(rec.get("filename") or ""),
                    add_sigs,
                    sugg_sig,
                ],
                default=str,
            ).encode("utf-8")
        )
    return h.hexdigest()


EXPORT_HASH_FUNCS: Dict[Any, Callable[[Any], Any]] = {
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


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_dispensing_schedule_xlsx(schedule: DispensingSchedule) -> bytes:
    return export_engine.generate_dispensing_schedule_xlsx(schedule)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_dispensing_schedule_docx(schedule: DispensingSchedule) -> bytes:
    return export_engine.generate_dispensing_schedule_docx(schedule)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_dispensing_schedule_txt(schedule: DispensingSchedule) -> str:
    return export_engine.generate_dispensing_schedule_txt(schedule)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_dispensing_schedule_json(schedule: DispensingSchedule) -> str:
    return schedule.model_dump_json(indent=2)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_doe_plan_xlsx(plan: DoEPlan) -> bytes:
    return export_engine.generate_doe_plan_xlsx(plan)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_doe_plan_docx(plan: DoEPlan) -> bytes:
    return export_engine.generate_doe_plan_docx(plan)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_doe_plan_txt(plan: DoEPlan) -> str:
    return export_engine.generate_doe_plan_txt(plan)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_doe_plan_json(plan: DoEPlan) -> str:
    return plan.model_dump_json(indent=2)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_electrochemical_dataset_xlsx(report: ElectrochemicalAnalysisReport) -> bytes:
    return export_engine.generate_electrochemical_dataset_xlsx(report)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_electrochemical_dataset_csv(report: ElectrochemicalAnalysisReport) -> str:
    return export_engine.generate_electrochemical_dataset_csv(report)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=8, ttl="30m")
def cached_export_batch_electrochemistry_xlsx(
    items: Sequence[BatchExportItem],
    *,
    sheet_mode: Literal["auto", "cycle_summary", "timeseries"] = "auto",
) -> bytes:
    """Generate and cache a multi-sheet batch analysis Excel workbook."""
    return export_engine.export_batch_electrochemistry_xlsx(items, sheet_mode=sheet_mode)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=8, ttl="30m")
def cached_export_batch_electrochemistry_zip(
    items: Sequence[BatchExportItem],
    *,
    include_csv: bool = True,
    include_xlsx: bool = True,
    include_batch_xlsx: bool = False,
) -> bytes:
    """Generate and cache a batch ZIP archive (batch_summary.csv + per-file datasets)."""
    return export_engine.export_batch_electrochemistry_zip(
        items,
        include_csv=include_csv,
        include_xlsx=include_xlsx,
        include_batch_xlsx=include_batch_xlsx,
    )


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_campaign_summary_xlsx(campaign: CampaignResult) -> bytes:
    return export_engine.generate_campaign_summary_xlsx(campaign)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_campaign_summary_docx(campaign: CampaignResult) -> bytes:
    return export_engine.generate_campaign_summary_docx(campaign)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_generate_campaign_summary_txt(campaign: CampaignResult) -> str:
    return export_engine.generate_campaign_summary_txt(campaign)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_campaign_summary_json(campaign: CampaignResult) -> str:
    return campaign.model_dump_json(indent=2)


@st.cache_data(hash_funcs=EXPORT_HASH_FUNCS, max_entries=16, ttl="30m")
def cached_render_analysis_report_html(report: ElectrochemicalAnalysisReport) -> str:
    """Render interactive Plotly HTML dashboard purely in memory (zero disk writes)."""
    plot_engine = ElectrochemicalPlotEngine()
    return plot_engine.render_html(report)


def _resolve_campaign_constraints(campaign: CampaignResult) -> Optional[FormulationConstraints]:
    if campaign.constraints is not None:
        return campaign.constraints
    if campaign.formulation_plan is None:
        return None
    base_plan = (
        campaign.formulation_plans[0]
        if campaign.formulation_plans
        else campaign.formulation_plan
    )
    salt_rng = base_plan.target_salt_molarity_range or [0.5, 3.0]
    sched = campaign.dispensing_schedule
    return FormulationConstraints.from_anchor(
        anchor=base_plan.anchor,
        salt_range=(float(salt_rng[0]), float(salt_rng[1])),
        additive_stock_conc_mM=sched.additive_stock_conc_mM if sched else None,
        salt_stock_conc_M=sched.salt_stock_conc_M if sched else None,
        total_volume_uL=sched.total_volume_per_vial_uL if sched else 2000.0,
        enforce_stock_balance=bool(sched and sched.additive_stock_conc_mM),
        enforce_min_pipette=bool(sched and sched.additive_stock_conc_mM),
    )


def _extract_fitted_gp_lengthscales(bo_eng: BayesianOptimizationEngine) -> Dict[str, List[float]]:
    gp_lengthscales: Dict[str, List[float]] = {}
    for spec_name, fgp in bo_eng._fitted_gps.items():
        try:
            gp_lengthscales[spec_name] = _extract_kernel_lengthscales(fgp.gp.kernel_)
        except (AttributeError, TypeError, ValueError) as exc:
            logger.debug("Failed to extract GP kernel lengthscales for '%s': %s", spec_name, exc)
    return gp_lengthscales


def _fallback_history_hypervolume(history: Sequence[Mapping[str, Any]]) -> Optional[float]:
    for h_entry in reversed(history):
        hv_v = h_entry.get("pareto_hypervolume") if isinstance(h_entry, Mapping) else None
        if hv_v is not None and math.isfinite(float(hv_v)):
            return float(hv_v)
    return None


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
    constraints = _resolve_campaign_constraints(campaign)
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
        gp_lengthscales = _extract_fitted_gp_lengthscales(bo_eng)

    if pareto_hv is None and campaign.history:
        pareto_hv = _fallback_history_hypervolume(campaign.history)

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


__all__ = [
    "EXPORT_HASH_FUNCS",
    "_cached_compute_bo_surface",
    "_hash_analysis_report",
    "_hash_campaign_result",
    "_hash_dispensing_schedule",
    "_hash_doe_plan",
    "_hash_mined_records",
    "_load_sidebar_logo_svg",
    "cached_campaign_summary_json",
    "cached_dispensing_schedule_json",
    "cached_doe_plan_json",
    "cached_export_batch_electrochemistry_xlsx",
    "cached_export_batch_electrochemistry_zip",
    "cached_generate_campaign_summary_docx",
    "cached_generate_campaign_summary_txt",
    "cached_generate_campaign_summary_xlsx",
    "cached_generate_dispensing_schedule_docx",
    "cached_generate_dispensing_schedule_txt",
    "cached_generate_dispensing_schedule_xlsx",
    "cached_generate_doe_plan_docx",
    "cached_generate_doe_plan_txt",
    "cached_generate_doe_plan_xlsx",
    "cached_generate_electrochemical_dataset_csv",
    "cached_generate_electrochemical_dataset_xlsx",
    "cached_render_analysis_report_html",
]
