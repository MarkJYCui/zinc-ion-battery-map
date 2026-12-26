"""Tab 1 (Automated Experiment Run) renderer and isolated `@st.fragment` BO Diagnostics Studio."""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from analysis.visualization import (
    create_bo_convergence_figure,
    create_bo_surface_figure,
    create_pareto_figure,
)
from discovery.formula_utils import format_chem_formula
from models import CampaignResult, FormulatedCellResult
from orchestration.observation_builder import extract_report_observation_fields
from orchestration.scoring import resolve_active_symmetric_metric
from ui.helpers import escape_html, fmt_metric as _fmt_metric
from ui.i18n import format_failure_mode, get_current_lang, tr
from ui.services.bo_ledger import (
    DemoCampaignRunConfig,
    _format_lengthscales,
    format_bo_status_label,
    run_demo_campaign_in_tempdir,
)
from ui.state import _cached_compute_bo_surface
from ui.tabs.shared import (
    SidebarContext,
    render_callout_box,
    render_experiment_setup_banner,
    render_hero_winner_card,
    render_section_title,
)

logger = logging.getLogger(__name__)

_BO_SURFACE_LAYERS: List[str] = [
    "acquisition",
    "lifespan_mu",
    "lifespan_sigma",
    "overpotential_mu",
    "p_viable",
]


@st.fragment
def _render_tab1_bo_diagnostics_studio() -> None:
    """
    Isolated `@st.fragment` BO Diagnostics Studio: switching the 5 GP surrogate layers
    reruns only this panel without triggering a full-page rerun.
    """
    campaign: Optional[CampaignResult] = st.session_state.get("campaign_result")
    if campaign is None:
        return

    strategy_code = str(st.session_state.get("al_strategy_code", "balanced") or "balanced")

    render_section_title(tr("tab1_bo_diagnostics_title"))
    st.caption(tr("tab1_bo_diagnostics_desc"))

    try:
        bo_bundle = _cached_compute_bo_surface(campaign, strategy=strategy_code, grid_size=36)
    except Exception as diag_exc:
        st.error(tr("tab1_bo_surface_error", error=diag_exc))
        return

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
            delta=(
                tr("bo_right_censored_delta", count=bo_bundle["n_censored"])
                if bo_bundle["n_censored"] > 0
                else None
            ),
        )
    with col_m2:
        st.metric(
            tr("bo_hypervolume_label"),
            _fmt_metric(hv_val, ".1f"),
        )
    with col_m3:
        st.metric(
            tr("bo_lengthscales_label"),
            _format_lengthscales(ls_map, lang=get_current_lang()),
        )

    layer_labels = {
        "acquisition": tr("bo_layer_acquisition"),
        "lifespan_mu": tr("bo_layer_lifespan_mu"),
        "lifespan_sigma": tr("bo_layer_lifespan_sigma"),
        "overpotential_mu": tr("bo_layer_overpotential_mu"),
        "p_viable": tr("bo_layer_p_viable"),
    }
    selected_layer = st.segmented_control(
        tr("bo_surface_layer_label"),
        options=_BO_SURFACE_LAYERS,
        default="acquisition",
        required=True,
        format_func=lambda k: layer_labels.get(k, k),
        key="tab1_bo_surface_layer",
    )
    active_layer = selected_layer if selected_layer in _BO_SURFACE_LAYERS else "acquisition"

    latest_candidates = latest_diag.get("candidates") if latest_diag else None
    cur_lang = get_current_lang()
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
            lang=cur_lang,
        )
        st.plotly_chart(
            fig_surface,
            width="stretch",
            alt=tr(
                "alt_bo_surface_tab1",
                layer=layer_labels.get(active_layer, active_layer),
                salt=campaign.target_salt,
            ),
        )
    with col_conv:
        fig_conv = create_bo_convergence_figure(
            observations=bo_bundle.get("observations"),
            history=campaign.history,
            title=tr("bo_convergence_title"),
            height=460,
            lang=cur_lang,
        )
        st.plotly_chart(
            fig_conv,
            width="stretch",
            alt=tr("alt_bo_convergence_tab1"),
        )


def _build_demo_campaign_config(
    ctx: SidebarContext,
    *,
    is_demo: bool,
    progress_callback: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
) -> DemoCampaignRunConfig:
    return DemoCampaignRunConfig(
        is_demo=is_demo,
        additive_name=ctx.selected_additive_name or None,
        published_conc_mM=ctx.published_conc_input,
        smiles=ctx.selected_smiles or None,
        parent_electrolyte=ctx.parent_electrolyte_input,
        target_salt=ctx.selected_target_salt,
        doe_method=ctx.doe_method,
        num_doe_samples=ctx.num_doe_samples,
        closed_loop_iterations=ctx.closed_loop_iterations,
        bo_batch_size=ctx.bo_batch_size,
        rack_format=ctx.rack_format,
        total_volume_uL=ctx.total_vol_ul,
        seed=ctx.bo_oracle_seed,
        al_strategy=ctx.al_strategy_code,
        enforce_stock_balance=ctx.bo_enforce_stock_balance,
        enforce_min_pipette=ctx.bo_enforce_min_pipette,
        progress_callback=progress_callback,
        lang=ctx.cur_lang,
    )


def _make_bo_progress_callback(
    status_box: Any,
    progress_bar: Any,
) -> Callable[[int, int, Dict[str, Any]], None]:
    cur_lang = get_current_lang()

    def _on_bo_progress(round_idx: int, total_rounds: int, event: Dict[str, Any]) -> None:
        frac = float(event.get("progress_fraction", 0.05) or 0.05)
        frac = min(max(frac, 0.01), 0.99)
        phase = str(event.get("phase") or "")
        stage = str(event.get("stage") or "")
        msg = str(
            event.get("message")
            or tr("tab1_bo_progress_fallback", round_num=round_idx, total_rounds=total_rounds)
        )
        progress_bar.progress(frac, text=msg)

        if phase == "discovery" and stage == "start":
            status_box.write(f"📚 {msg}")
        elif phase == "formulation" and stage == "start":
            status_box.write(f"🧪 {msg}")
        elif phase == "bo_propose" and stage == "complete":
            ls_txt = _format_lengthscales(event.get("gp_lengthscales"), lang=cur_lang)
            hv_txt = _fmt_metric(event.get("pareto_hypervolume"), ".1f")
            best_txt = _fmt_metric(event.get("best_viable_score"), ".2f")
            acq_txt = str(event.get("acquisition_function") or event.get("al_strategy") or "BO")
            status_box.write(
                tr(
                    "tab1_bo_surrogate_log",
                    round_num=round_idx,
                    acq=acq_txt,
                    ls_label=tr("bo_lengthscales_label"),
                    ls_val=ls_txt,
                    best_val=best_txt,
                    hv_label=tr("bo_hypervolume_label"),
                    hv_val=hv_txt,
                )
            )
        elif phase == "round_complete":
            best_txt = _fmt_metric(event.get("best_score"), ".2f")
            hv_txt = _fmt_metric(event.get("pareto_hypervolume"), ".1f")
            n_v = event.get("n_viable", 0)
            n_t = event.get("n_total", 0)
            n_p = event.get("n_pareto", 0)
            status_box.write(
                tr(
                    "tab1_bo_round_complete_log",
                    round_num=round_idx,
                    n_viable=n_v,
                    n_total=n_t,
                    n_pareto=n_p,
                    best_val=best_txt,
                    hv_label=tr("bo_hypervolume_label"),
                    hv_val=hv_txt,
                )
            )

    return _on_bo_progress


def _open_demo_campaign_modal(campaign_res: CampaignResult) -> None:
    st.session_state["last_demo_campaign_modal_shown"] = True
    st.session_state["show_formulation_reminder_modal"] = False

    @st.dialog(title=tr("demo_campaign_modal_title"), width="large")
    def _show_demo_campaign_modal() -> None:
        st.markdown(tr("demo_campaign_modal_intro"))
        st.markdown(tr("demo_campaign_modal_steps"))
        best_cell = campaign_res.best_candidate
        if best_cell:
            symm_rep = best_cell.analysis_report.symmetric_cell if best_cell.analysis_report else None
            life_h = resolve_active_symmetric_metric(
                symm_rep, "active_lifespan_hours", "total_lifespan_hours"
            )
            overpot_mv = resolve_active_symmetric_metric(
                symm_rep, "mean_overpotential_mv", "mean_overpotential_mv"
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
            st.warning(tr("tab1_modal_no_viable_warning"))
        st.info(tr("demo_campaign_modal_sidebar_tip"))
        if st.button(
            tr("demo_campaign_modal_close_btn"),
            key="btn_close_demo_campaign_modal",
            type="primary",
            width="stretch",
        ):
            st.rerun()

    _show_demo_campaign_modal()


def _execute_demo_campaign_run(ctx: SidebarContext, status_container: Any) -> None:
    with status_container:
        campaign_res: Optional[CampaignResult] = None
        with st.status(tr("bo_status_running"), expanded=True) as status_box:
            progress_bar = status_box.progress(0.02, text=tr("bo_status_running"))
            try:
                campaign_res = run_demo_campaign_in_tempdir(
                    _build_demo_campaign_config(
                        ctx,
                        is_demo=ctx.is_demo,
                        progress_callback=_make_bo_progress_callback(status_box, progress_bar),
                    )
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
                    label=f"❌ {tr('bo_status_failed_banner')}",
                    state="error",
                    expanded=True,
                )
                st.error(tr("tab1_bo_campaign_failed_error", error=camp_exc))

        if ctx.is_demo and campaign_res is not None:
            _open_demo_campaign_modal(campaign_res)


def _preload_demo_campaign(ctx: SidebarContext) -> Optional[CampaignResult]:
    render_callout_box(tr("campaign_callout"))
    with st.spinner(tr("tab1_preload_spinner")):
        try:
            campaign = run_demo_campaign_in_tempdir(
                _build_demo_campaign_config(ctx, is_demo=True)
            )
            st.session_state.campaign_result = campaign
            st.session_state["demo_formulation_plan"] = campaign.formulation_plan
            st.session_state["demo_dispensing_schedule"] = campaign.dispensing_schedule
            if st.session_state.get("extracted_formulation_plan") is None:
                st.session_state["extracted_formulation_plan"] = campaign.formulation_plan
                st.session_state["extracted_dispensing_schedule"] = campaign.dispensing_schedule
            return campaign
        except Exception as preload_exc:
            logger.exception("Demo baseline campaign preload failed")
            st.error(
                tr(
                    "tab1_preload_error",
                    error=preload_exc,
                    run_btn=tr("btn_run_campaign"),
                )
            )
            return None


def _render_top_formulation_section(campaign: CampaignResult) -> None:
    best: Optional[FormulatedCellResult] = campaign.best_candidate
    render_section_title(tr("top_formulation_title"))

    if best and best.analysis_report and best.analysis_report.symmetric_cell:
        symm = best.analysis_report.symmetric_cell
        total_m = symm.total_test_summary
        active_life = resolve_active_symmetric_metric(
            symm, "active_lifespan_hours", "total_lifespan_hours"
        )
        active_overpot = resolve_active_symmetric_metric(
            symm, "mean_overpotential_mv", "mean_overpotential_mv"
        )
        active_cyc = resolve_active_symmetric_metric(symm, "active_cycles", "total_cycles")
        raw_fail_mode = (
            total_m["failure_mode"]
            if (total_m is not None and "failure_mode" in total_m and total_m["failure_mode"] is not None)
            else symm.failure_mode
        )
        cyc_disp = (
            str(int(active_cyc))
            if (active_cyc is not None and not isinstance(active_cyc, bool))
            else "N/A"
        )
        render_hero_winner_card(
            sample_id=best.sample_id,
            vial_id=best.vial_id,
            round_num=int(getattr(best, "iteration_round", 0) or 0),
            is_pareto=bool(getattr(best, "is_pareto_optimal", False)),
            score_disp=_fmt_metric(best.performance_score, ".2f"),
            add_conc_disp=_fmt_metric(best.additive_conc_mM, ".1f", " mM"),
            additive_name=campaign.formulation_plan.additive_name,
            salt_conc_disp=_fmt_metric(best.salt_conc_M, ".2f", " M"),
            target_salt=campaign.target_salt,
            life_disp=_fmt_metric(active_life, ".1f", " h"),
            cyc_disp=cyc_disp,
            fail_mode=format_failure_mode(raw_fail_mode),
            overpot_disp=_fmt_metric(active_overpot, ".1f", " mV"),
        )
    elif best is not None:
        st.info(
            tr(
                "tab1_top_candidate_fallback_info",
                sample_id=best.sample_id,
                vial_id=best.vial_id,
                additive_conc=_fmt_metric(best.additive_conc_mM, ".1f", " mM"),
                additive_name=campaign.formulation_plan.additive_name,
                salt_conc=_fmt_metric(best.salt_conc_M, ".2f", " M"),
                target_salt=format_chem_formula(campaign.target_salt),
                score=_fmt_metric(best.performance_score, ".2f"),
            )
        )
    else:
        st.warning(tr("tab1_no_winning_candidate_warning"))


def _finite_float_or_none(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _resolve_cell_failure_mode_and_status(
    cell: FormulatedCellResult,
    obs: Any,
) -> tuple[str, str]:
    """Resolve canonical failure mode and display status for an evaluated campaign cell."""
    rep = cell.analysis_report
    symm = rep.symmetric_cell if rep else None
    tot = symm.total_test_summary if symm else None
    meta = cell.metadata or {}
    rep_fields = (
        extract_report_observation_fields(rep, min_viable_cycles=1)
        if (rep is not None and obs is None)
        else None
    )

    if tot is not None and tot.get("failure_mode") is not None:
        raw_fm = str(tot["failure_mode"])
    elif symm is not None:
        raw_fm = str(symm.failure_mode)
    elif obs is not None and getattr(obs, "failure_mode", None):
        raw_fm = str(obs.failure_mode)
    elif meta.get("failure_mode"):
        raw_fm = str(meta["failure_mode"])
    elif rep_fields is not None:
        raw_fm = str(rep_fields.failure_mode)
    else:
        raw_fm = "unknown"

    if obs is not None and getattr(obs, "status", None):
        display_status = str(obs.status)
    elif meta.get("observation_status"):
        display_status = str(meta["observation_status"])
    elif rep_fields is not None:
        display_status = str(rep_fields.status)
    else:
        display_status = str(cell.status)

    return raw_fm, display_status


def _build_evaluated_cells_df(campaign: CampaignResult) -> pd.DataFrame:
    cur_lang = get_current_lang()
    obs_by_sid = {
        str(o.sample_id): o
        for o in (campaign.observations or [])
        if getattr(o, "sample_id", None)
    }
    cell_rows: List[Dict[str, Any]] = []
    for cell in campaign.cell_results:
        symm = cell.analysis_report.symmetric_cell if cell.analysis_report else None
        obs = obs_by_sid.get(str(cell.sample_id))
        raw_fm, display_status = _resolve_cell_failure_mode_and_status(cell, obs)
        raw_life = resolve_active_symmetric_metric(
            symm, "active_lifespan_hours", "total_lifespan_hours"
        )
        raw_overpot = resolve_active_symmetric_metric(
            symm, "mean_overpotential_mv", "mean_overpotential_mv"
        )
        is_pareto = bool(getattr(cell, "is_pareto_optimal", False))
        rnd = int(getattr(cell, "iteration_round", 0) or 0)
        cell_rows.append(
            {
                "Sample ID": cell.sample_id,
                "Vial": cell.vial_id,
                "Optimization Round": tr("tab1_round_label", round_num=rnd),
                "Frontier Status": tr("frontier_top") if is_pareto else tr("frontier_dominated"),
                "Additive Conc (mM)": _finite_float_or_none(cell.additive_conc_mM),
                "Salt Conc (M)": _finite_float_or_none(cell.salt_conc_M),
                "Stable Lifespan (h)": _finite_float_or_none(raw_life),
                "Mean Overpot (mV)": _finite_float_or_none(raw_overpot),
                "Failure Mode": format_failure_mode(raw_fm),
                "Performance Score": _finite_float_or_none(cell.performance_score),
                "Status": format_bo_status_label(display_status, lang=cur_lang),
            }
        )
    return pd.DataFrame(cell_rows)


def _render_evaluated_formulations_section(campaign: CampaignResult) -> None:
    render_section_title(tr("evaluated_formulations_title"))
    df_cells = _build_evaluated_cells_df(campaign)

    col_tbl, col_chart = st.columns([1.5, 1.5])
    with col_tbl:
        if not df_cells.empty:
            finite_scores = pd.to_numeric(df_cells["Performance Score"], errors="coerce").dropna()
            finite_scores = finite_scores[np.isfinite(finite_scores)]
            max_score = (
                float(finite_scores.max())
                if (not finite_scores.empty and float(finite_scores.max()) > 0.0)
                else 100.0
            )
        else:
            max_score = 100.0

        st.dataframe(
            df_cells,
            column_config={
                "Sample ID": st.column_config.TextColumn(tr("bo_col_sample_id")),
                "Vial": st.column_config.TextColumn(tr("bo_col_vial")),
                "Optimization Round": st.column_config.TextColumn(tr("tab1_col_opt_round")),
                "Frontier Status": st.column_config.TextColumn(
                    tr("tab1_col_frontier_status"),
                    help=tr("tab1_col_frontier_status_help"),
                ),
                "Additive Conc (mM)": st.column_config.NumberColumn(
                    tr("tab1_col_additive_conc"), format="%.1f mM"
                ),
                "Salt Conc (M)": st.column_config.NumberColumn(
                    tr("tab1_col_salt_conc"), format="%.2f M"
                ),
                "Stable Lifespan (h)": st.column_config.NumberColumn(
                    tr("tab1_col_stable_lifespan"), format="%.1f h"
                ),
                "Mean Overpot (mV)": st.column_config.NumberColumn(
                    tr("tab1_col_mean_overpot"), format="%.1f mV"
                ),
                "Failure Mode": st.column_config.TextColumn(tr("tab1_col_failure_mode")),
                "Performance Score": st.column_config.ProgressColumn(
                    tr("tab1_col_perf_score"),
                    help=tr("tab1_col_perf_score_help"),
                    format="%.2f",
                    min_value=0.0,
                    max_value=max_score,
                ),
                "Status": st.column_config.TextColumn(tr("bo_col_status")),
            },
            hide_index=True,
            width="stretch",
            height=340,
            alt=tr("alt_evaluated_formulations_tab1"),
        )

    with col_chart:
        fig_pareto = create_pareto_figure(
            campaign.cell_results,
            title=f"<b>{escape_html(tr('pareto_chart_title'))}</b>",
            x_label=tr("pareto_x_axis"),
            y_label=tr("pareto_y_axis"),
            frontier_label=tr("frontier_top"),
            height=465,
            lang=get_current_lang(),
        )
        st.plotly_chart(
            fig_pareto,
            width="stretch",
            alt=tr("alt_pareto_tab1"),
        )


def render_tab1_run(ctx: SidebarContext) -> None:
    """Render Tab 1 (Automated Experiment Run) inside the open `tab_run` container."""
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
                tr(
                    "tab1_round_info_closed_loop",
                    rounds=ctx.closed_loop_iterations,
                    batch1=ctx.num_doe_samples,
                    followup=ctx.bo_batch_size,
                )
                if ctx.closed_loop_iterations >= 2
                else tr("tab1_round_info_single_pass", count=ctx.num_doe_samples)
            )
            render_experiment_setup_banner(
                additive_name=ctx.selected_additive_name,
                published_conc_mM=ctx.published_conc_input,
                parent_electrolyte=ctx.parent_electrolyte_input,
                target_salt=ctx.selected_target_salt,
                doe_method=ctx.doe_method,
                round_info=round_info,
            )

    status_container = st.container()
    if run_campaign_btn:
        _execute_demo_campaign_run(ctx, status_container)

    campaign: Optional[CampaignResult] = st.session_state.campaign_result
    if campaign is None:
        campaign = _preload_demo_campaign(ctx)

    if campaign is not None:
        _render_top_formulation_section(campaign)
        _render_evaluated_formulations_section(campaign)
        _render_tab1_bo_diagnostics_studio()


__all__ = [
    "_render_tab1_bo_diagnostics_studio",
    "render_tab1_run",
]
