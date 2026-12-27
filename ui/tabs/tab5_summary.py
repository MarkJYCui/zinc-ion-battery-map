"""Tab 5 (Experiment Summary & Unified Demo/Custom BO Dossier) renderer."""

from __future__ import annotations

from collections.abc import Mapping
import json
from typing import Any, Dict, List, Optional, cast

import pandas as pd
import streamlit as st

from analysis.visualization import create_bo_convergence_figure
from discovery.formula_utils import format_chem_formula, format_solubility_conc
from map_orchestrator import MAPOrchestrator
from models import CampaignResult, FormulatedCellResult
from optimization.bo_engine import get_default_objectives
from ui.helpers import (
    fmt_metric as _fmt_metric,
    persistent_expander,
    safe_float_or_none as _safe_float_or_none,
)
from ui.i18n import get_current_lang, get_text, tr
from ui.services.bo_ledger import _build_custom_bo_campaign_result, format_bo_status_label
from ui.state import (
    cached_campaign_summary_json,
    cached_dispensing_schedule_json,
    cached_doe_plan_json,
    cached_generate_campaign_summary_docx,
    cached_generate_campaign_summary_txt,
    cached_generate_campaign_summary_xlsx,
    cached_generate_electrochemical_dataset_csv,
    cached_generate_electrochemical_dataset_xlsx,
    cached_render_analysis_report_html,
)
from ui.tabs.shared import (
    SidebarContext,
    render_doe_download_buttons,
    render_download_col_header,
    render_ot2_download_buttons,
    render_section_title,
)


def _format_rack_format_label(rack_format: str, *, lang: Optional[str] = None) -> str:
    """Map canonical OT-2 rack format names to localized display labels."""
    eff_lang = lang or get_current_lang()
    norm = str(rack_format or "").strip().lower()
    if norm == "24-vial rack":
        return get_text("rack_24", lang=eff_lang)
    if norm == "96-well plate":
        return get_text("rack_96", lang=eff_lang)
    return str(rack_format)


def _format_history_rows(
    history: List[Dict[str, Any]],
    *,
    lang: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return a display copy of `campaign.history` with localized strategy, method, and acquisition values."""
    eff_lang = lang or get_current_lang()
    strategy_map = {
        "balanced": get_text("bo_strategy_mode_balanced", lang=eff_lang),
        "exploration": get_text("bo_strategy_mode_exploration", lang=eff_lang),
        "exploitation": get_text("bo_strategy_mode_exploitation", lang=eff_lang),
        "refine": get_text("bo_strategy_mode_exploitation", lang=eff_lang),
        "refinement": get_text("bo_strategy_mode_exploitation", lang=eff_lang),
    }
    method_map = {
        "bayesian_optimization": get_text("tab5_hist_method_bo", lang=eff_lang),
        "bo": get_text("tab5_hist_method_bo", lang=eff_lang),
        "lhs": "LHS",
        "sobol": "Sobol",
        "ccd": "CCD",
        "grid": get_text("tab5_hist_method_grid", lang=eff_lang),
        "wetlab_bo_ledger": get_text("tab5_hist_method_wetlab", lang=eff_lang),
    }
    formatted_rows: List[Dict[str, Any]] = []
    for entry in history:
        row = dict(entry)
        if "al_strategy" in row and row["al_strategy"] is not None:
            raw_s = str(row["al_strategy"]).strip()
            row["al_strategy"] = strategy_map.get(raw_s.lower(), raw_s)
        if "method" in row and row["method"] is not None:
            raw_m = str(row["method"]).strip()
            row["method"] = method_map.get(raw_m.lower(), raw_m)
        if "acquisition_function" in row and row["acquisition_function"] is not None:
            raw_a = str(row["acquisition_function"]).strip()
            if raw_a.lower() == "sobol_cold_start":
                row["acquisition_function"] = get_text("bo_cold_start_sobol_short", lang=eff_lang)
        formatted_rows.append(row)
    return formatted_rows


def _render_tab5_metadata_and_audit(campaign: CampaignResult) -> None:
    """Render Tab 5's 2-column Campaign Metadata JSON and Audit Trail summary."""
    best = campaign.best_candidate
    best_score_val = _safe_float_or_none(best.performance_score) if best else None
    anchor_c = campaign.formulation_plan.anchor
    summary_col1, summary_col2 = st.columns(2)

    with summary_col1:
        st.markdown(f"#### **{tr('sec_campaign_metadata')}**")
        st.json(
            {
                "experiment_id": campaign.campaign_id,
                "target_salt": format_chem_formula(campaign.target_salt),
                "created_at": campaign.created_at,
                "total_iterations": campaign.total_iterations,
                "candidate_count": len(campaign.cell_results),
                "optimal_balance_candidates_count": len(campaign.pareto_optimal_candidates),
                "best_sample_id": best.sample_id if best else "N/A",
                "best_performance_score": round(best_score_val, 3) if best_score_val is not None else None,
            }
        )

    with summary_col2:
        st.markdown(f"#### **{tr('sec_audit_trail')}**")
        if anchor_c is None or anchor_c.solubility_ceiling_mM is None:
            esol_status_txt = tr("tab5_esol_not_applied")
        elif anchor_c.is_capped_by_solubility:
            esol_status_txt = tr(
                "tab5_esol_active",
                ceiling=format_solubility_conc(anchor_c.solubility_ceiling_mM),
            )
        else:
            esol_status_txt = tr(
                "tab5_esol_uncapped",
                ceiling=format_solubility_conc(anchor_c.solubility_ceiling_mM),
            )

        parent_salt_disp = format_chem_formula(anchor_c.parent_salt) if anchor_c is not None else "N/A"
        scale_disp = f"{anchor_c.scaling_factor:.2f}x" if anchor_c is not None else "1.00x"
        rack_disp = _format_rack_format_label(campaign.dispensing_schedule.rack_format)
        baseline_val = tr(
            "tab5_audit_baseline_val",
            additive=campaign.formulation_plan.additive_name,
            salt=parent_salt_disp,
        )
        rounds_val = tr("tab5_audit_rounds_val", count=campaign.total_iterations)
        candidates_val = tr("tab5_audit_candidates_val", count=len(campaign.cell_results))
        rack_val = tr("tab5_audit_rack_val", rack=rack_disp, count=len(campaign.dispensing_schedule.vials))
        flow_val = tr(
            "tab5_audit_flow_rates_val",
            asp=campaign.dispensing_schedule.default_aspiration_rate_ul_s,
            disp=campaign.dispensing_schedule.default_dispense_rate_ul_s,
        )
        st.markdown(
            "\n".join(
                [
                    f"- **{tr('tab5_audit_baseline_label')}:** {baseline_val}",
                    f"- **{tr('tab5_audit_target_salt_label')}:** {format_chem_formula(campaign.target_salt)}",
                    f"- **{tr('tab5_audit_scaling_factor_label')}:** {scale_disp}",
                    f"- **{tr('tab5_audit_rounds_label')}:** {rounds_val}",
                    f"- **{tr('tab5_audit_total_formulations_label')}:** {candidates_val}",
                    f"- **{tr('tab5_audit_rack_format_label')}:** {rack_val}",
                    f"- **{tr('tab5_audit_flow_rates_label')}:** {flow_val}",
                    f"- **{tr('tab5_audit_esol_capping_label')}:** {esol_status_txt}",
                ]
            )
        )


def _render_tab5_history_and_bo_trace(campaign: CampaignResult, *, is_demo: bool) -> None:
    """Render Tab 5's multi-round history table, BO convergence chart, and Custom observations table."""
    cur_lang = get_current_lang()
    if campaign.history:
        st.markdown(f"#### **{tr('sec_seq_history')}**")
        st.dataframe(
            pd.DataFrame(_format_history_rows(campaign.history)),
            column_config={
                "iteration_round": st.column_config.NumberColumn(tr("tab5_hist_col_round")),
                "method": st.column_config.TextColumn(tr("tab5_hist_col_method")),
                "al_strategy": st.column_config.TextColumn(tr("tab5_hist_col_al_strategy")),
                "acquisition_function": st.column_config.TextColumn(tr("tab5_hist_col_acquisition")),
                "bo_solve_time_ms": st.column_config.NumberColumn(tr("tab5_hist_col_solve_time"), format="%.1f"),
                "new_samples": st.column_config.NumberColumn(tr("tab5_hist_col_new_samples")),
                "total_cells": st.column_config.NumberColumn(tr("tab5_hist_col_total_cells")),
                "n_viable": st.column_config.NumberColumn(tr("tab5_hist_col_viable_cells")),
                "n_pareto": st.column_config.NumberColumn(tr("tab5_hist_col_pareto_cells")),
                "pareto_hypervolume": st.column_config.NumberColumn(tr("bo_hypervolume_label"), format="%.4f"),
                "best_sample_id": st.column_config.TextColumn(tr("tab5_hist_col_champion_sample")),
                "best_score": st.column_config.NumberColumn(tr("tab5_hist_col_champion_score"), format="%.2f"),
            },
            hide_index=True,
            width="stretch",
            alt=tr("alt_tab5_history_table"),
        )

    if not (campaign.observations or campaign.history):
        return

    st.markdown(f"#### **{tr('tab5_bo_trace_section')}**")
    fig_tab5_conv = create_bo_convergence_figure(
        observations=campaign.observations,
        history=campaign.history,
        title=tr("bo_convergence_title"),
        height=380,
        lang=cur_lang,
    )
    st.plotly_chart(
        fig_tab5_conv,
        width="stretch",
        alt=tr("alt_bo_convergence_tab5", campaign_id=campaign.campaign_id),
    )

    if not is_demo and campaign.observations:
        yes_lbl = tr("common_yes")
        no_lbl = tr("common_no")
        manual_lbl = tr("tab5_obs_source_manual")
        obs_rows: List[Dict[str, Any]] = [
            {
                "sample_id": o.sample_id,
                "vial_id": o.vial_id or "—",
                "round": tr("tab5_obs_round_short", round_num=o.iteration_round),
                "additive_conc_mM": round(float(o.additive_conc_mM), 3),
                "salt_conc_M": round(float(o.salt_conc_M), 3),
                "status": format_bo_status_label(o.status, lang=cur_lang),
                "viable": yes_lbl if o.is_viable else no_lbl,
                "right_censored": yes_lbl if o.is_censored else no_lbl,
                "merit_score": _fmt_metric(o.performance_score, ".2f"),
                "source_file": o.source_filename or manual_lbl,
            }
            for o in campaign.observations
        ]
        st.dataframe(
            pd.DataFrame(obs_rows),
            column_config={
                "sample_id": st.column_config.TextColumn(tr("bo_col_sample_id")),
                "vial_id": st.column_config.TextColumn(tr("bo_col_vial")),
                "round": st.column_config.TextColumn(tr("bo_col_round")),
                "additive_conc_mM": st.column_config.NumberColumn(tr("bo_col_additive_mm"), format="%.3f"),
                "salt_conc_M": st.column_config.NumberColumn(tr("bo_col_salt_m"), format="%.3f"),
                "status": st.column_config.TextColumn(tr("bo_col_status")),
                "viable": st.column_config.TextColumn(tr("bo_tell_viable")),
                "right_censored": st.column_config.TextColumn(tr("bo_col_right_censored")),
                "merit_score": st.column_config.TextColumn(tr("tab5_obs_col_merit_score")),
                "source_file": st.column_config.TextColumn(tr("tab5_obs_col_source_file")),
            },
            hide_index=True,
            width="stretch",
            alt=tr("alt_tab5_custom_observations_table"),
        )


def _render_tab5_campaign_downloads(campaign: CampaignResult) -> None:
    """Render Column 1 (Full Campaign Dossier XLSX/DOCX/TXT/JSON) of Tab 5's Download Center."""
    render_download_col_header(tr("sec_export_campaign"))
    st.download_button(
        tr("btn_dl_campaign_xlsx"),
        data=cached_generate_campaign_summary_xlsx(campaign),
        file_name="Autonomous_Battery_Optimization_Laboratory_Experiment_Dossier.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
        key="tab5_btn_dl_campaign_xlsx",
        help=tr("help_dl_campaign_xlsx"),
    )
    st.download_button(
        tr("btn_dl_campaign_docx"),
        data=cached_generate_campaign_summary_docx(campaign),
        file_name="Autonomous_Battery_Optimization_Laboratory_Experiment_Dossier.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        width="stretch",
        key="tab5_btn_dl_campaign_docx",
        help=tr("help_dl_campaign_docx"),
    )
    st.download_button(
        tr("btn_dl_campaign_txt"),
        data=cached_generate_campaign_summary_txt(campaign),
        file_name="Autonomous_Battery_Optimization_Laboratory_Experiment_Dossier.txt",
        mime="text/plain",
        width="stretch",
        key="tab5_btn_dl_campaign_txt",
        help=tr("help_dl_campaign_txt"),
    )
    st.download_button(
        tr("btn_dl_campaign_summary"),
        data=cached_campaign_summary_json(campaign),
        file_name="Autonomous_Battery_Optimization_Experiment_Summary.json",
        mime="application/json",
        width="stretch",
        key="tab5_btn_dl_campaign_json",
        help=tr("help_dl_campaign_json"),
    )


def _render_tab5_protocol_column(campaign: CampaignResult) -> None:
    """Render Column 2 (OT-2 Robotic Dispensing Schedule & per-round JSONs) of Tab 5's Download Center."""
    render_download_col_header(tr("sec_export_protocol"))
    render_ot2_download_buttons(campaign.dispensing_schedule, key_prefix="tab5", compact_help=True)
    if len(campaign.dispensing_schedules) > 1:
        for r_idx, r_sched in enumerate(campaign.dispensing_schedules):
            r_num = int(getattr(r_sched, "iteration_round", r_idx))
            st.download_button(
                f"💾 {tr('tab5_btn_dl_round_schedule', round_num=r_num)}",
                data=cached_dispensing_schedule_json(r_sched),
                file_name=f"Opentrons_OT2_Robotic_Dispensing_Schedule_Round_{r_num}.json",
                mime="application/json",
                width="stretch",
                key=f"tab5_btn_dl_dispensing_r{r_num}_{r_idx}_json",
            )


def _render_tab5_formulation_column(campaign: CampaignResult, *, is_demo: bool) -> None:
    """Render Column 3 (DoE Plans, per-round JSONs, & Custom Snapshot JSON) of Tab 5's Download Center."""
    render_download_col_header(tr("sec_export_formulation"))
    render_doe_download_buttons(campaign.formulation_plan, key_prefix="tab5", compact_help=True)
    if len(campaign.formulation_plans) > 1:
        for r_idx, r_plan in enumerate(campaign.formulation_plans):
            r_num = int(getattr(r_plan, "iteration_round", r_idx))
            st.download_button(
                f"💾 {tr('tab5_btn_dl_round_plan', round_num=r_num)}",
                data=cached_doe_plan_json(r_plan),
                file_name=f"Electrolyte_Formulation_DoE_Plan_Round_{r_num}.json",
                mime="application/json",
                width="stretch",
                key=f"tab5_btn_dl_doe_r{r_num}_{r_idx}_json",
            )

    if not is_demo and campaign.formulation_plans:
        snap_anchor = campaign.formulation_plans[0].anchor or campaign.formulation_plan.anchor
        if snap_anchor is not None:
            snap_dict_t5 = MAPOrchestrator().export_campaign_snapshot(
                anchor=snap_anchor,
                observations=campaign.observations,
                constraints=campaign.constraints,
                round_plans=campaign.formulation_plans,
                round_schedules=campaign.dispensing_schedules,
                target_salt=campaign.target_salt,
                objectives=get_default_objectives(str(st.session_state.get("bo_objective_profile", "Zn||Zn"))),
                al_strategy=str(st.session_state.get("al_strategy_code", "balanced")),
                metadata=campaign.metadata,
            )
            st.download_button(
                f"💾 {tr('tab3_btn_save_snapshot')}",
                data=json.dumps(snap_dict_t5, indent=2),
                file_name=f"{campaign.campaign_id}_snapshot.json",
                mime="application/json",
                width="stretch",
                key="tab5_btn_dl_wetlab_snapshot_json",
            )


def _render_tab5_interactive_column(best: Optional[FormulatedCellResult]) -> None:
    """Render Column 4 (Interactive HTML Dashboard & Champion Clean Datasets) of Tab 5's Download Center."""
    render_download_col_header(tr("sec_export_interactive"))
    if best and best.analysis_report:
        best_html_dl = cached_render_analysis_report_html(best.analysis_report)
        st.download_button(
            tr("btn_dl_html_dashboard"),
            data=best_html_dl,
            file_name="Zinc_Battery_Electrochemical_Analysis_Dashboard.html",
            mime="text/html",
            width="stretch",
            key="tab5_btn_dl_html_dashboard",
            help=tr("help_dl_html_dashboard"),
        )
        st.download_button(
            tr("btn_dl_dataset_xlsx"),
            data=cached_generate_electrochemical_dataset_xlsx(best.analysis_report),
            file_name=f"{best.sample_id}_Champion_Clean_Dataset.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
            key="tab5_btn_dl_dataset_xlsx",
            help=tr("help_dl_dataset_xlsx"),
        )
        st.download_button(
            tr("btn_dl_dataset_csv"),
            data=cached_generate_electrochemical_dataset_csv(best.analysis_report),
            file_name=f"{best.sample_id}_Champion_Clean_Timeseries.csv",
            mime="text/csv",
            width="stretch",
            key="tab5_btn_dl_dataset_csv",
            help=tr("help_dl_dataset_csv"),
        )
    else:
        st.caption(tr("tab5_no_champion_report_caption"))


def _render_tab5_download_center(campaign: CampaignResult, *, is_demo: bool) -> None:
    """Render Tab 5's lazy `persistent_expander` 4-column Download Center."""
    st.caption(tr("tab5_download_lazy_hint"))
    exp_dl_center = persistent_expander(
        f"📥 {tr('sec_download_center')}",
        state_key="tab5_download_center",
        default_expanded=False,
    )
    if exp_dl_center.open:
        with exp_dl_center:
            dl_c1, dl_c2, dl_c3, dl_c4 = st.columns(4)
            with dl_c1:
                _render_tab5_campaign_downloads(campaign)
            with dl_c2:
                _render_tab5_protocol_column(campaign)
            with dl_c3:
                _render_tab5_formulation_column(campaign, is_demo=is_demo)
            with dl_c4:
                _render_tab5_interactive_column(campaign.best_candidate)


def render_tab5_summary(ctx: SidebarContext) -> None:
    """Render Tab 5 (Experiment Summary & Unified Demo/Custom BO Campaign Dossier)."""
    if ctx.is_demo:
        st.markdown(f"### **{tr('tab5_title')}**")
        st.markdown(tr("tab5_desc"))
        campaign: Optional[CampaignResult] = st.session_state.get("campaign_result")
    else:
        st.markdown(f"### **{tr('tab5_custom_bo_title')}**")
        st.markdown(tr("tab5_custom_bo_desc"))
        campaign = _build_custom_bo_campaign_result(
            cast(Mapping[str, Any], st.session_state),
            lang=ctx.cur_lang,
        )

    if campaign is None:
        if ctx.is_demo:
            st.info(tr("tab5_demo_empty_notice"))
        else:
            st.info(tr("custom_mode_summary_empty_notice"))
        return

    _render_tab5_metadata_and_audit(campaign)
    _render_tab5_history_and_bo_trace(campaign, is_demo=ctx.is_demo)
    _render_tab5_download_center(campaign, is_demo=ctx.is_demo)

    best = campaign.best_candidate
    if best and best.analysis_report:
        best_report_html = cached_render_analysis_report_html(best.analysis_report)
        render_section_title(tr("sec_html_preview"))
        st.iframe(
            best_report_html,
            height=650,
            width="stretch",
            alt=tr("alt_tab5_html_preview", sample_id=best.sample_id),
        )


__all__ = ["render_tab5_summary"]
