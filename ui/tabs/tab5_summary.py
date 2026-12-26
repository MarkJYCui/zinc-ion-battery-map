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
from ui.i18n import tr
from ui.services.bo_ledger import _build_custom_bo_campaign_result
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
            esol_status_txt = "Not Applied (Outside ESOL Domain / No SMILES)"
        elif anchor_c.is_capped_by_solubility:
            esol_status_txt = (
                f"Active (Enforced 80% Saturation Ceiling: {format_solubility_conc(anchor_c.solubility_ceiling_mM)})"
            )
        else:
            esol_status_txt = (
                f"Uncapped (High Solubility Margin: {format_solubility_conc(anchor_c.solubility_ceiling_mM)})"
            )

        parent_salt_disp = format_chem_formula(anchor_c.parent_salt) if anchor_c is not None else "N/A"
        scale_disp = f"{anchor_c.scaling_factor:.2f}x" if anchor_c is not None else "1.00x"
        st.markdown(
            f"""
            - **Reported Literature Baseline:** {campaign.formulation_plan.additive_name} in {parent_salt_disp}
            - **Target Electrolyte Salt:** {format_chem_formula(campaign.target_salt)}
            - **Concentration Scaling Factor:** {scale_disp}
            - **Optimization Rounds Executed:** {campaign.total_iterations} Round(s)
            - **Total Formulations Evaluated:** {len(campaign.cell_results)} Candidates
            - **Robotic Rack Format:** {campaign.dispensing_schedule.rack_format} ({len(campaign.dispensing_schedule.vials)} vials allocated)
            - **Deck Flow Rates:** {campaign.dispensing_schedule.default_aspiration_rate_ul_s} µL/s aspiration, {campaign.dispensing_schedule.default_dispense_rate_ul_s} µL/s dispense
            - **Delaney ESOL Capping:** {esol_status_txt}
            """
        )


def _render_tab5_history_and_bo_trace(campaign: CampaignResult, *, is_demo: bool) -> None:
    """Render Tab 5's multi-round history table, BO convergence chart, and Custom observations table."""
    if campaign.history:
        st.markdown(f"#### **{tr('sec_seq_history')}**")
        st.dataframe(
            pd.DataFrame(campaign.history),
            column_config={
                "iteration_round": st.column_config.NumberColumn("Iteration Round"),
                "new_samples": st.column_config.NumberColumn("New Samples"),
                "total_cells": st.column_config.NumberColumn("Total Cumulative Cells"),
                "best_sample_id": st.column_config.TextColumn("Champion Sample"),
                "best_score": st.column_config.NumberColumn("Champion Score", format="%.2f"),
            },
            hide_index=True,
            width="stretch",
            alt="Multi-round optimization history showing new samples, cumulative cells, and champion merit score per round",
        )

    if not (campaign.observations or campaign.history):
        return

    st.markdown(f"#### **{tr('tab5_bo_trace_section')}**")
    fig_tab5_conv = create_bo_convergence_figure(
        observations=campaign.observations,
        history=campaign.history,
        title=tr("bo_convergence_title"),
        height=380,
    )
    st.plotly_chart(
        fig_tab5_conv,
        width="stretch",
        alt=(
            f"Bayesian optimization convergence chart for {campaign.campaign_id} "
            f"tracking cumulative Pareto hypervolume and best viable score"
        ),
    )

    if not is_demo and campaign.observations:
        obs_rows: List[Dict[str, Any]] = [
            {
                "Sample ID": o.sample_id,
                "Vial": o.vial_id or "—",
                "Round": f"R{o.iteration_round}",
                "Additive (mM)": round(float(o.additive_conc_mM), 3),
                "Salt (M)": round(float(o.salt_conc_M), 3),
                "Status": o.status,
                "Viable": "Yes" if o.is_viable else "No",
                "Right-Censored": "Yes" if o.is_censored else "No",
                "Merit Score": _fmt_metric(o.performance_score, ".2f"),
                "Source File": o.source_filename or "Manual / Ledger",
            }
            for o in campaign.observations
        ]
        st.dataframe(
            pd.DataFrame(obs_rows),
            hide_index=True,
            width="stretch",
            alt="Recorded wet-lab BO campaign observations with status, viability, censoring flags, and source file provenance",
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
                f"💾 Round {r_num} Schedule (.json)",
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
                f"💾 Round {r_num} Plan (.json)",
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
            help="Interactive Plotly HTML standalone dashboard viewable in any web browser.",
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
        st.caption(
            "Upload and commit a raw cycler file for the champion sample in Tab 4 to enable "
            "its standalone HTML dashboard and timeseries dataset exports."
        )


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
        campaign = _build_custom_bo_campaign_result(cast(Mapping[str, Any], st.session_state))

    if campaign is None:
        if ctx.is_demo:
            st.info("Run an automated experiment in Tab 1 to generate executive reports and download artifacts.")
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
            alt=f"Interactive standalone electrochemical characterization report for champion sample {best.sample_id}",
        )


__all__ = ["render_tab5_summary"]
