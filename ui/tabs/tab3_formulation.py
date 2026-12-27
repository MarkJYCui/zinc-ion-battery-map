"""Tab 3 (Step 2: Formulation & Robotic Dispensing) renderer and Wet-Lab BO Studio."""

from __future__ import annotations

from collections.abc import MutableMapping
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple, cast

import pandas as pd
import streamlit as st

from analysis.visualization import create_bo_surface_figure, create_doe_design_figure, create_ot2_heatmap_figure
from discovery.formula_utils import format_chem_formula, format_solubility_conc, get_chemical_formula
from map_orchestrator import MAPOrchestrator, sync_custom_formulation_pipeline
from models import (
    BODiagnostics,
    CampaignResult,
    ConcentrationAnchor,
    DispensingSchedule,
    DoEPlan,
    FormulationConstraints,
    OptimizationObservation,
)
from optimization.bo_engine import get_default_objectives
from optimization.concentration_anchor import CANONICAL_ELECTROLYTE_PROFILES
from ui.components import (
    _render_candidate_chemical_dossier,
    compute_similarity_ranking,
    get_all_additives,
    get_similarity_pool_column_labels,
    render_two_tier_card_deck,
)
from ui.helpers import (
    DEFAULT_DOE_SAMPLES,
    RACK_MAX_WELLS,
    escape_html,
    escape_with_safe_bold,
    is_unspecified_text,
    persistent_expander,
)
from ui.i18n import SALT_DISPLAY_MAP, SALT_DISPLAY_MAPS, get_current_lang, tr
from ui.services.bo_ledger import (
    _BO_LEDGER_STATUS_CHOICES,
    _BO_PROFILE_COLUMN_SPECS,
    _build_tab3_active_constraints,
    _campaign_matches_active_plan,
    _coerce_ledger_observations,
    _compute_wetlab_bo_surface,
    _editor_dataframe_to_ledger,
    _import_lab_results_to_ledger,
    _ledger_digest,
    _ledger_to_editor_dataframe,
    _merge_round_plans,
    _merge_round_schedules,
    _restore_wetlab_snapshot_to_session,
    _seed_pending_observations_from_schedule,
    build_bo_candidates_table_rows,
    build_ot2_dispensing_rows,
    build_ot2_vial_meta,
    format_bo_status_label,
    get_bo_profile_column_label,
    refresh_plan_prose_for_lang,
)
from ui.state import _on_step2_target_salt_change, build_tab3_plan_signature
from ui.tabs.shared import (
    SidebarContext,
    build_active_formulation_additive_html,
    build_active_formulation_transfer_html,
    build_doe_rationale_card_html,
    render_badge_html,
    render_callout_box,
    render_demo_guide_grid,
    render_doe_download_buttons,
    render_ot2_download_buttons,
    render_section_title,
)

logger = logging.getLogger(__name__)

_DEMO_EXAMPLE_CHIPS: Tuple[Tuple[str, str, str], ...] = (
    ("D-Sorbitol", "D-Sorbitol", "btn_demo_ex_sorbitol"),
    ("Trehalose", "Trehalose", "btn_demo_ex_trehalose"),
    ("TEABr", "Tetraethylammonium bromide", "btn_demo_ex_teabr"),
    ("Thiourea", "Thiourea", "btn_demo_ex_thiourea"),
    ("Glucose", "Glucose", "btn_demo_ex_glucose"),
)

_DOE_SAMPLING_KEY_MAP: Dict[str, str] = {
    "lhs": "doe_rationale_lhs_desc",
    "ccd": "doe_rationale_ccd_desc",
    "sobol": "doe_rationale_sobol_desc",
    "bayesian": "doe_rationale_bayesian_desc",
}


# -----------------------------------------------------------------------------
# OT-2 Dispensing Schedule, Heatmap & Hardware Warnings
# -----------------------------------------------------------------------------


def _format_rack_format_label(rack_format: str) -> str:
    """Return localized display label for known OT-2 rack formats."""
    if rack_format == "24-vial rack":
        return tr("rack_24")
    if rack_format == "96-well plate":
        return tr("rack_96")
    return rack_format


def _render_ot2_dispensing_alerts(
    anchor: ConcentrationAnchor,
    schedule: DispensingSchedule,
    infeasible_vials: List[Any],
) -> None:
    """Render unit conversion, co-solvent/solid dosing, and volumetric infeasibility alerts."""
    if getattr(anchor, "unit_conversion_warning", None):
        st.warning(tr("tab3_unit_alert", warning=anchor.unit_conversion_warning))

    if getattr(schedule, "requires_cosolvent_or_solid_dosing", False):
        st.error(
            tr(
                "tab3_cosolvent_alert",
                stock_conc=f"{schedule.additive_stock_conc_mM:g}",
                additive=anchor.additive_name,
            )
        )

    if infeasible_vials:
        bad_ids = ", ".join(f"{v.vial_id} ({v.sample_id or v.vial_id})" for v in infeasible_vials)
        st.error(
            tr(
                "tab3_infeasible_balance_alert",
                count=len(infeasible_vials),
                bad_ids=bad_ids,
                total_vol=f"{schedule.total_volume_per_vial_uL:g}",
                lock_label=tr("bo_enforce_stock_balance"),
            )
        )


def _render_ot2_liquid_handling_metrics(
    schedule: DispensingSchedule,
    selected_target_salt: str,
    infeasible_vials: List[Any],
) -> None:
    """Render OT-2 deck slot, pipetting rate, viscosity throttle metrics, and schedule warnings."""
    render_section_title(tr("sec_liquid_handling"))
    c_rob1, c_rob2, c_rob3, c_rob4 = st.columns(4)
    with c_rob1:
        st.metric(tr("tab3_metric_ot2_deck_slot"), tr("tab3_metric_slot_value", slot=schedule.ot2_deck_slot))
    with c_rob2:
        st.metric(tr("tab3_metric_aspiration_rate"), f"{schedule.default_aspiration_rate_ul_s:.1f} µL/s")
    with c_rob3:
        st.metric(tr("tab3_metric_dispense_rate"), f"{schedule.default_dispense_rate_ul_s:.1f} µL/s")
    is_visc = (
        schedule.default_aspiration_rate_ul_s < 40.0
        or selected_target_salt in ("ZnCl2", "Zn(TFSI)2")
    )
    with c_rob4:
        st.metric(
            tr("tab3_metric_viscosity_throttle"),
            tr("tab3_viscosity_slow") if is_visc else tr("tab3_viscosity_standard"),
        )

    if is_visc:
        st.info(tr("viscosity_throttle_info"))

    if schedule.warnings:
        for warning_msg in schedule.warnings:
            st.warning(f"⚠️ {warning_msg}")
    elif not infeasible_vials and not getattr(schedule, "requires_cosolvent_or_solid_dosing", False):
        st.success(tr("pipetting_success"))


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
    vial_meta = build_ot2_vial_meta(bo_round_schedules, bo_ledger, campaign_res, campaign_matches_plan)
    infeasible_vials = [v for v in schedule.vials if not getattr(v, "is_feasible", True)]
    _render_ot2_dispensing_alerts(anchor, schedule, infeasible_vials)

    cur_lang = get_current_lang()
    render_section_title(tr("sec_ot2_protocol"))
    vial_records = build_ot2_dispensing_rows(plan, schedule, vial_meta, lang=cur_lang)
    sched_h = max(175, min(380, 42 + len(vial_records) * 35))
    st.dataframe(
        pd.DataFrame(vial_records),
        hide_index=True,
        width="stretch",
        height=sched_h,
        alt=tr(
            "alt_ot2_schedule_table",
            additive=anchor.additive_name,
            salt=selected_target_salt,
        ),
    )

    render_section_title(tr("sec_deck_layout"))
    rack_disp = _format_rack_format_label(schedule.rack_format)
    fig_heatmap = create_ot2_heatmap_figure(schedule, vial_meta=vial_meta, lang=cur_lang)
    st.plotly_chart(
        fig_heatmap,
        width="stretch",
        alt=tr(
            "alt_ot2_heatmap",
            rack=rack_disp,
            count=len(schedule.vials),
            additive=anchor.additive_name,
        ),
    )
    _render_ot2_liquid_handling_metrics(schedule, selected_target_salt, infeasible_vials)


# -----------------------------------------------------------------------------
# Wet-Lab Campaign Ledger & Bayesian Optimization Ask/Tell Studio (@st.fragment)
# -----------------------------------------------------------------------------


def _render_tab3_ledger_io_controls(
    ss: Any,
    synced_obs: List[OptimizationObservation],
    bo_objective_profile: str,
) -> None:
    """Render Batch CSV/XLSX lab-results uploader and Campaign Snapshot (.json) restore controls."""
    col_imp, col_snap = st.columns(2, vertical_alignment="top")
    with col_imp:
        res_ver = int(ss.get("_bo_results_upload_ver", 0))
        up_results = st.file_uploader(
            tr("tab3_import_results_label"),
            type=["csv", "xlsx"],
            key=f"tab3_ledger_results_upload_{res_ver}",
            help=tr("tab3_import_results_help"),
        )
        if up_results is not None and st.button(
            tr("tab3_btn_import_results"),
            key=f"btn_tab3_import_results_{res_ver}",
            width="stretch",
        ):
            try:
                updated_obs, imp_n, imp_masked = _import_lab_results_to_ledger(
                    raw_bytes=up_results.getvalue(),
                    filename=up_results.name,
                    existing_obs=synced_obs,
                    profile=bo_objective_profile,
                    lang=get_current_lang(),
                )
                ss["bo_campaign_ledger"] = updated_obs
                ss["_bo_ledger_last_synced_digest"] = None
                ss["_bo_results_upload_ver"] = res_ver + 1
                msg = tr("tab3_import_results_toast", count=imp_n, filename=up_results.name)
                if imp_masked > 0:
                    msg += " " + tr("tab3_import_results_masked_suffix", masked=imp_masked)
                st.toast(msg, icon="📊")
                st.rerun()
            except Exception as imp_exc:
                st.error(tr("tab3_import_results_error", error=imp_exc))

    with col_snap:
        snap_ver = int(ss.get("_bo_snapshot_upload_ver", 0))
        up_snap = st.file_uploader(
            tr("tab3_load_snapshot_label"),
            type=["json"],
            key=f"tab3_load_snapshot_upload_{snap_ver}",
            help=tr("tab3_load_snapshot_help"),
        )
        if up_snap is not None and st.button(
            tr("tab3_btn_restore_snapshot"),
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
                st.error(tr("tab3_invalid_snapshot_error", error=snap_exc))


def _render_tab3_bo_suggestions_panel(
    *,
    last_diag: BODiagnostics,
    last_surf_pack: Dict[str, Any],
    synced_obs: List[OptimizationObservation],
    schedule: DispensingSchedule,
    anchor: ConcentrationAnchor,
    selected_target_salt: str,
    bo_objective_profile: str,
    col_specs: List[Tuple[str, str, str, Tuple[str, ...]]],
    active_constraints: FormulationConstraints,
) -> None:
    """Render latest proposed BO candidates rationale table and interactive 2D GP/acquisition contour."""
    cur_lang = get_current_lang()
    col1_key, col1_lbl = col_specs[0][0], col_specs[0][1]
    col2_key, col2_lbl = col_specs[1][0], col_specs[1][1]
    col1_disp = get_bo_profile_column_label(col1_key, lang=cur_lang, default_label=col1_lbl)
    col2_disp = get_bo_profile_column_label(col2_key, lang=cur_lang, default_label=col2_lbl)

    st.markdown("---")
    st.markdown(
        f"**{escape_html(tr('tab3_bo_suggestions_title'))}** "
        f"{escape_html(tr('tab3_round_badge', round_num=last_diag.iteration_round))}"
    )

    if last_diag.is_cold_start:
        st.info(tr("tab3_cold_start_notice", viable=last_diag.n_observations_viable, needed=3))

    if last_diag.candidates:
        cand_rows = build_bo_candidates_table_rows(last_diag, schedule, col_specs, lang=cur_lang)
        st.dataframe(
            pd.DataFrame(cand_rows),
            hide_index=True,
            width="stretch",
            alt=tr("alt_bo_candidates_table", round_num=last_diag.iteration_round),
        )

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
            f"mu:{col1_key}": tr("tab3_bo_layer_mu", metric=col1_disp),
            f"sigma:{col1_key}": tr("tab3_bo_layer_sigma", metric=col1_disp),
            f"mu:{col2_key}": tr("tab3_bo_layer_mu", metric=col2_disp),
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
            f"{anchor.additive_name} {tr('in_salt_label', salt=format_chem_formula(selected_target_salt))}"
        ),
        height=440,
        lang=cur_lang,
    )
    st.plotly_chart(
        fig_wetlab_bo,
        width="stretch",
        alt=tr(
            "alt_bo_surface_tab3",
            layer=layer_lbls.get(active_layer, active_layer),
            additive=anchor.additive_name,
            salt=selected_target_salt,
            round_num=last_diag.iteration_round,
        ),
    )


def _execute_wetlab_bo_suggest_next_batch(
    *,
    ss: Any,
    base_plan: DoEPlan,
    schedule: DispensingSchedule,
    anchor: ConcentrationAnchor,
    round_plans: List[DoEPlan],
    round_schedules: List[DispensingSchedule],
    synced_obs: List[OptimizationObservation],
    active_constraints: FormulationConstraints,
    bo_batch_size: int,
    free_wells: int,
    max_wells: int,
    al_strategy_code: str,
    bo_objective_profile: str,
    selected_target_salt: str,
) -> None:
    """Invoke `MAPOrchestrator.suggest_next_batch` and persist new Round k plan, schedule & surface."""
    if free_wells <= 0:
        st.error(
            tr(
                "tab3_ot2_capacity_reached_error",
                used=len(schedule.vials),
                max_wells=max_wells,
                rack=_format_rack_format_label(schedule.rack_format),
                rack_96=tr("rack_96"),
            )
        )
        return

    eff_q = min(bo_batch_size, free_wells)
    next_round = max(
        [int(getattr(p, "iteration_round", 0)) for p in round_plans]
        + [int(o.iteration_round) for o in synced_obs],
        default=0,
    ) + 1
    base_anchor = base_plan.anchor or anchor
    try:
        next_plan, next_sched, bo_diag = MAPOrchestrator().suggest_next_batch(
            anchor=base_anchor,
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
            lang=get_current_lang(),
        )

        new_round_plans = list(round_plans) + [next_plan]
        new_round_schedules = list(round_schedules) + [next_sched]
        merged_plan = _merge_round_plans(new_round_plans)
        merged_sched = _merge_round_schedules(new_round_schedules)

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
            tr(
                "tab3_bo_proposed_toast",
                round_num=next_round,
                count=len(next_sched.vials),
                vials=", ".join(v.vial_id for v in next_sched.vials),
            ),
            icon="🧠",
        )
        st.rerun(scope="app")
    except Exception as bo_exc:
        logger.exception("Wet-lab suggest_next_batch failed")
        st.error(tr("tab3_bo_proposal_failed_error", error=bo_exc))


def _render_tab3_ledger_editor(
    ss: Any,
    plan: DoEPlan,
    schedule: DispensingSchedule,
    anchor: ConcentrationAnchor,
    selected_target_salt: str,
    bo_objective_profile: str,
    col_specs: List[Tuple[str, str, str, Tuple[str, ...]]],
) -> Tuple[List[OptimizationObservation], int]:
    """Render Tab 3's editable Wet-Lab Campaign Ledger `st.data_editor` and sync session state."""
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

    cur_lang = get_current_lang()
    editor_ver = int(ss.get("_bo_ledger_editor_version", 0))
    col1_key, col1_default_lbl, col1_fmt, _ = col_specs[0]
    col2_key, col2_default_lbl, col2_fmt, _ = col_specs[1]
    col1_disp = get_bo_profile_column_label(col1_key, lang=cur_lang, default_label=col1_default_lbl)
    col2_disp = get_bo_profile_column_label(col2_key, lang=cur_lang, default_label=col2_default_lbl)
    editor_col_config = {
        "sample_id": st.column_config.TextColumn(tr("bo_col_sample_id"), width="small"),
        "vial_id": st.column_config.TextColumn(tr("bo_col_vial"), width="small"),
        "iteration_round": st.column_config.NumberColumn(tr("bo_col_round"), min_value=0, step=1, format="%d"),
        "additive_conc_mM": st.column_config.NumberColumn(f"{anchor.additive_name} (mM)", min_value=0.0, format="%.3f"),
        "salt_conc_M": st.column_config.NumberColumn(
            f"{format_chem_formula(selected_target_salt)} (M)",
            min_value=0.0,
            format="%.3f",
        ),
        col1_key: st.column_config.NumberColumn(col1_disp, format=col1_fmt),
        col2_key: st.column_config.NumberColumn(col2_disp, format=col2_fmt),
        "status": st.column_config.SelectboxColumn(
            tr("bo_col_status"),
            options=_BO_LEDGER_STATUS_CHOICES,
            format_func=lambda s: format_bo_status_label(str(s), lang=cur_lang),
            required=True,
            help=tr("bo_col_status_help"),
        ),
    }

    edited_df = st.data_editor(
        ss["_bo_ledger_base_df"],
        key=f"bo_ledger_editor_v{editor_ver}_{bo_objective_profile}",
        num_rows="dynamic",
        column_config=editor_col_config,
        hide_index=True,
        width="stretch",
        alt=tr(
            "alt_bo_ledger_editor",
            additive=anchor.additive_name,
            salt=selected_target_salt,
            profile=bo_objective_profile,
        ),
    )

    synced_obs, masked_count = _editor_dataframe_to_ledger(edited_df, ledger_obs, bo_objective_profile)
    ss["bo_campaign_ledger"] = synced_obs
    ss["_bo_ledger_last_synced_digest"] = _ledger_digest(synced_obs)
    return synced_obs, masked_count


def _render_tab3_ledger_kpis(
    synced_obs: List[OptimizationObservation],
    masked_count: int,
    schedule: DispensingSchedule,
) -> Tuple[int, int]:
    """Render Tab 3 BO ledger KPIs, Cycle-1 short masking alert, and cold-start notice."""
    evaluated_obs = [o for o in synced_obs if o.status != "pending_cycling"]
    viable_obs = [o for o in evaluated_obs if o.is_viable]
    censored_obs = [o for o in evaluated_obs if o.is_censored]
    failed_obs = [o for o in evaluated_obs if not o.is_viable]
    max_wells = RACK_MAX_WELLS.get(schedule.rack_format, 24)
    free_wells = max(0, max_wells - len(schedule.vials))

    c_k1, c_k2, c_k3, c_k4 = st.columns(4)
    with c_k1:
        st.metric(tr("tab3_kpi_observed_total"), f"{len(evaluated_obs)} / {len(synced_obs)}")
    with c_k2:
        st.metric(
            tr("tab3_kpi_viable_cells"),
            str(len(viable_obs)),
            delta=tr("bo_right_censored_delta", count=len(censored_obs)) if censored_obs else None,
        )
    with c_k3:
        st.metric(tr("tab3_kpi_shorted_failed"), str(len(failed_obs)))
    with c_k4:
        st.metric(
            tr("tab3_kpi_free_ot2_wells"),
            f"{free_wells} / {max_wells}",
            delta=_format_rack_format_label(schedule.rack_format),
            delta_color="off",
        )

    has_masked_cycle1 = masked_count > 0 or any(
        (not o.is_viable) and o.status in ("shorted", "passivated") and o.objectives.get("mean_overpotential_mv") is None
        for o in evaluated_obs
    )
    if has_masked_cycle1:
        st.warning(f"⚠️ {tr('tab4_cycle1_short_masked_note')}")
    if len(viable_obs) < 3:
        st.info(tr("tab3_cold_start_notice", viable=len(viable_obs), needed=3))
    return free_wells, max_wells


@st.fragment
def _render_tab3_wetlab_bo_studio() -> None:
    """Isolated `@st.fragment` Wet-Lab Campaign Ledger & Bayesian Optimization Ask/Tell Studio."""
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

    round_plans: List[DoEPlan] = list(ss.get("bo_round_plans") or [plan])
    round_schedules: List[DispensingSchedule] = list(ss.get("bo_round_schedules") or [schedule])
    base_plan = round_plans[0]
    base_anchor = base_plan.anchor or anchor
    active_constraints = _build_tab3_active_constraints(
        plan=base_plan,
        schedule=schedule,
        enforce_stock_balance=bool(ss.get("bo_enforce_stock_balance", True)),
        enforce_min_pipette=bool(ss.get("bo_enforce_min_pipette", True)),
    )
    col_specs = _BO_PROFILE_COLUMN_SPECS.get(bo_objective_profile, _BO_PROFILE_COLUMN_SPECS["Zn||Zn"])

    with st.container(border=True):
        render_section_title(tr("tab3_ledger_title"), margin_top="0")
        st.caption(tr("tab3_ledger_desc"))

        synced_obs, masked_count = _render_tab3_ledger_editor(
            ss, plan, schedule, anchor, selected_target_salt, bo_objective_profile, col_specs
        )
        free_wells, max_wells = _render_tab3_ledger_kpis(synced_obs, masked_count, schedule)

        snapshot_payload = MAPOrchestrator().export_campaign_snapshot(
            anchor=base_anchor,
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
                data=json.dumps(snapshot_payload, indent=2),
                file_name=f"zib_bo_snapshot_{safe_snap_slug}.json",
                mime="application/json",
                key="tab3_btn_save_campaign_snapshot",
                width="stretch",
            )

        if suggest_clicked:
            _execute_wetlab_bo_suggest_next_batch(
                ss=ss,
                base_plan=base_plan,
                schedule=schedule,
                anchor=anchor,
                round_plans=round_plans,
                round_schedules=round_schedules,
                synced_obs=synced_obs,
                active_constraints=active_constraints,
                bo_batch_size=bo_batch_size,
                free_wells=free_wells,
                max_wells=max_wells,
                al_strategy_code=al_strategy_code,
                bo_objective_profile=bo_objective_profile,
                selected_target_salt=selected_target_salt,
            )

        _render_tab3_ledger_io_controls(ss, synced_obs, bo_objective_profile)

        last_diag: Optional[BODiagnostics] = ss.get("bo_last_diagnostics")
        last_surf_pack = ss.get("bo_last_surface_data")
        cur_ctx = (anchor.additive_name.strip().lower(), selected_target_salt)
        if last_diag is not None and isinstance(last_surf_pack, dict) and last_surf_pack.get("context") == cur_ctx:
            _render_tab3_bo_suggestions_panel(
                last_diag=last_diag,
                last_surf_pack=last_surf_pack,
                synced_obs=synced_obs,
                schedule=schedule,
                anchor=anchor,
                selected_target_salt=selected_target_salt,
                bo_objective_profile=bo_objective_profile,
                col_specs=col_specs,
                active_constraints=active_constraints,
            )


# -----------------------------------------------------------------------------
# Tab 3 Header, Mode Additive Selectors & Dossier / Similarity Panel
# -----------------------------------------------------------------------------


def _render_tab3_header(is_demo: bool) -> None:
    """Render Tab 3 heading, intro copy, and Demo Mode educational workflow guide."""
    if not is_demo:
        st.markdown(f"### **{tr('tab3_title_custom')}**")
        st.markdown(tr("tab3_desc_custom"))
        return

    st.markdown(f"### **{tr('tab3_title')}**")
    st.markdown(tr("tab3_desc"))

    exp_demo_guide = persistent_expander(
        f"💡 {tr('step2_demo_guide_title')}",
        state_key="step2_demo_guide_exp",
        default_expanded=True,
    )
    if exp_demo_guide.open:
        with exp_demo_guide:
            render_demo_guide_grid()


def _sync_demo_inspect_selection(selected_mol_name: str, mol_options: List[str]) -> None:
    """Synchronize Tab 3 Demo additive dropdown selection with Tier 1 / Tier 2 deck indices."""
    prev_inspect_mol = st.session_state.get("_last_inspect_mol_widget")
    prev_inspect_len = int(st.session_state.get("_last_inspect_mol_opts_len", 0))
    st.session_state["_last_inspect_mol_widget"] = selected_mol_name
    st.session_state["_last_inspect_mol_opts_len"] = len(mol_options)

    if prev_inspect_mol is None:
        if not st.session_state.get("selected_additive_name"):
            st.session_state["tab2_mol_select"] = selected_mol_name
            st.session_state["selected_additive_name"] = selected_mol_name
        return

    if selected_mol_name == prev_inspect_mol or len(mol_options) != prev_inspect_len:
        return

    st.session_state["tab2_mol_select"] = selected_mol_name
    st.session_state["selected_additive_name"] = selected_mol_name
    sel_lower = selected_mol_name.lower()

    for t1_i, cand in enumerate(st.session_state.get("mined_literature_additives", [])):
        if cand.name.lower() == sel_lower:
            st.session_state["selected_tier1_name"] = cand.name
            st.session_state["last_tier1_choice"] = t1_i
            st.session_state["last_bottom_tier1_choice"] = t1_i
            st.session_state["pending_tier1_choice"] = t1_i
            st.session_state["pending_tier1_bottom_choice"] = t1_i
            st.session_state["step2_tier1_current_page"] = (t1_i // 6) + 1
            break

    for t2_i, cand in enumerate(st.session_state.get("ai_suggested_additives", [])):
        if cand.name.lower() == sel_lower:
            st.session_state["selected_tier2_name"] = cand.name
            st.session_state["last_suggested_choice"] = t2_i
            st.session_state["last_bottom_tier2_choice"] = t2_i
            st.session_state["pending_tier2_choice"] = t2_i
            st.session_state["pending_tier2_bottom_choice"] = t2_i
            st.session_state["step2_tier2_current_page"] = (t2_i // 6) + 1
            break


def _render_tab3_demo_selector(
    ctx: SidebarContext,
    all_additives: List[Dict[str, Any]],
) -> Tuple[str, str, str, float, str]:
    """Render Demo Mode quick-example chips, additive inspector dropdown, and two-tier deck."""
    mol_options = [str(a["name"]) for a in all_additives]
    st.markdown(
        '<div style="font-size: 0.88rem; font-weight: 600; margin: 8px 0 6px 0; color: inherit;">'
        f'💡 {escape_html(tr("preloaded_examples_label"))}</div>',
        unsafe_allow_html=True,
    )
    for chip_col, (chip_lbl, chip_mol, chip_key) in zip(st.columns(5), _DEMO_EXAMPLE_CHIPS):
        with chip_col:
            if st.button(chip_lbl, key=chip_key, width="stretch"):
                st.session_state["tab2_mol_select"] = chip_mol
                st.session_state["selected_additive_name"] = chip_mol
                st.session_state["published_conc_input"] = 15.0
                st.session_state["parent_electrolyte_input"] = "2 M ZnSO₄"
                st.session_state["is_active_baseline_unspecified"] = False
                st.session_state["_demo_tab3_plan_sig"] = None
                st.rerun()

    selected_target_salt = str(st.session_state.get("selected_target_salt", "Zn(OTf)2"))
    cur_tab2_mol = str(st.session_state.get("tab2_mol_select", mol_options[0]))
    cur_tab2_idx = mol_options.index(cur_tab2_mol) if cur_tab2_mol in mol_options else 0
    selected_mol_name = str(
        st.selectbox(
            tr("select_additive_inspect"),
            mol_options,
            index=cur_tab2_idx,
        )
        or mol_options[0]
    )
    _sync_demo_inspect_selection(selected_mol_name, mol_options)

    active_mol_name = str(st.session_state.get("selected_additive_name") or selected_mol_name)
    target_info = next(
        (a for a in all_additives if str(a["name"]).lower() == active_mol_name.lower()),
        all_additives[0],
    )
    target_name = str(target_info["name"])
    target_smiles = str(target_info["smiles"])

    render_two_tier_card_deck(
        selected_target_salt=selected_target_salt,
        doe_method=ctx.doe_method,
        num_doe_samples=ctx.num_doe_samples,
        rack_format=ctx.rack_format,
        total_vol_ul=ctx.total_vol_ul,
        published_conc_input=ctx.published_conc_input,
        parent_electrolyte_input=ctx.parent_electrolyte_input,
        is_demo=True,
    )
    published_conc = float(st.session_state.get("published_conc_input", ctx.published_conc_input))
    parent_electrolyte = str(st.session_state.get("parent_electrolyte_input", ctx.parent_electrolyte_input))
    updated_selected = str(st.session_state.get("selected_additive_name") or "")
    if updated_selected and updated_selected != target_name:
        target_name = updated_selected
        refreshed_additives = get_all_additives()
        matched_info = next(
            (a for a in refreshed_additives if str(a["name"]).lower() == target_name.lower()),
            None,
        )
        target_smiles = str(matched_info["smiles"]) if matched_info else str(st.session_state.get("custom_smiles", ""))

    return target_name, target_smiles, selected_target_salt, published_conc, parent_electrolyte


def _render_custom_override_inputs() -> Tuple[str, str]:
    """Render Custom Mode additive name and optional SMILES text inputs in 2 columns."""
    c_col1, c_col2 = st.columns(2)
    with c_col1:
        target_name = str(
            st.text_input(
                tr("custom_additive_name_label"),
                key="tab2_custom_additive_name_input",
                placeholder=tr("custom_additive_name_placeholder"),
                help=tr("custom_additive_name_help"),
            )
            or ""
        ).strip()
    with c_col2:
        target_smiles = str(
            st.text_input(
                tr("custom_smiles_label"),
                key="tab2_custom_smiles_input",
                placeholder=tr("custom_smiles_placeholder"),
                help=tr("custom_smiles_help"),
            )
            or ""
        ).strip()
    return target_name, target_smiles


def _render_tab3_custom_selector(ctx: SidebarContext) -> Tuple[str, str, str, float, str]:
    """Render Custom Mode banner, two-tier deck, and manual custom additive override inputs."""
    render_callout_box(tr("custom_mode_banner"), border_left_color="#02c39a", margin_bottom="12px")
    selected_target_salt = str(st.session_state.get("selected_target_salt", "Zn(OTf)2"))

    render_two_tier_card_deck(
        selected_target_salt=selected_target_salt,
        doe_method=ctx.doe_method,
        num_doe_samples=ctx.num_doe_samples,
        rack_format=ctx.rack_format,
        total_vol_ul=ctx.total_vol_ul,
        published_conc_input=ctx.published_conc_input,
        parent_electrolyte_input=ctx.parent_electrolyte_input,
        is_demo=False,
    )
    published_conc = float(st.session_state.get("published_conc_input", ctx.published_conc_input))
    parent_electrolyte = str(st.session_state.get("parent_electrolyte_input", ctx.parent_electrolyte_input))

    tier1_present = bool(st.session_state.get("mined_literature_additives", []))
    tier2_present = bool(
        st.session_state.get("ai_suggested_additives", []) or st.session_state.get("suggested_candidates", [])
    )

    if "tab2_custom_additive_name_input" not in st.session_state:
        st.session_state["tab2_custom_additive_name_input"] = str(st.session_state.get("custom_additive_name", ""))
    if "tab2_custom_smiles_input" not in st.session_state:
        st.session_state["tab2_custom_smiles_input"] = str(st.session_state.get("custom_smiles", ""))

    if tier1_present or tier2_present:
        exp_manual = persistent_expander(
            f"✏️ {tr('manual_custom_additive_override_label')}",
            state_key="step2_manual_custom_override_exp",
            default_expanded=False,
        )
        if exp_manual.open:
            with exp_manual:
                target_name, target_smiles = _render_custom_override_inputs()
        else:
            target_name = str(st.session_state.get("custom_additive_name", "")).strip()
            target_smiles = str(st.session_state.get("custom_smiles", "")).strip()
    else:
        target_name, target_smiles = _render_custom_override_inputs()

    st.session_state["custom_additive_name"] = target_name
    st.session_state["custom_smiles"] = target_smiles
    if target_name:
        st.session_state["selected_additive_name"] = target_name
        st.session_state["tab2_mol_select"] = target_name
    else:
        st.session_state["selected_additive_name"] = ""

    return target_name, target_smiles, selected_target_salt, published_conc, parent_electrolyte


def _render_tab3_dossier_and_similarity(
    ctx: SidebarContext,
    target_name: str,
    target_smiles: str,
    parent_electrolyte_input: str,
) -> None:
    """Render standalone chemical dossier (when no tier deck exists) and Demo similarity pool."""
    tier1_cands_present = bool(st.session_state.get("mined_literature_additives", []))
    tier2_cands_present = bool(
        st.session_state.get("ai_suggested_additives", []) or st.session_state.get("suggested_candidates", [])
    )

    if target_name and not tier1_cands_present and not tier2_cands_present:
        _render_candidate_chemical_dossier(
            cand_name=target_name,
            cand_smiles=target_smiles or "",
            is_tier2=False,
            parent_electrolyte_input=parent_electrolyte_input,
            cur_lang=ctx.cur_lang,
            key_prefix="standalone",
        )
    elif not target_name and not tier1_cands_present and not tier2_cands_present:
        st.info(tr("custom_mode_step1_empty_notice"))

    if ctx.is_demo and target_smiles:
        render_section_title(tr("sec_additive_pool"))
        df_sim = compute_similarity_ranking(target_smiles, lang=ctx.cur_lang)
        sim_labels = get_similarity_pool_column_labels(ctx.cur_lang)
        st.dataframe(
            df_sim,
            column_config={
                "Candidate Molecule": st.column_config.TextColumn(
                    sim_labels["Candidate Molecule"], width="medium"
                ),
                "Tanimoto Similarity": st.column_config.ProgressColumn(
                    sim_labels["Tanimoto Similarity"],
                    format="%.3f",
                    min_value=0.0,
                    max_value=1.0,
                ),
                "Chemical Formula": st.column_config.TextColumn(
                    sim_labels["Chemical Formula"], width="medium"
                ),
                "Delaney ESOL (LogS)": st.column_config.NumberColumn(
                    sim_labels["Delaney ESOL (LogS)"],
                    format="%.2f",
                ),
                "Aqueous Saturation (mM)": st.column_config.NumberColumn(
                    sim_labels["Aqueous Saturation (mM)"],
                    format="%.1f mM",
                ),
                "80% Ceiling (mM)": st.column_config.NumberColumn(
                    sim_labels["80% Ceiling (mM)"],
                    format="%.1f mM",
                ),
                "MW (g/mol)": st.column_config.NumberColumn(
                    sim_labels["MW (g/mol)"], format="%.2f"
                ),
                "cLogP": st.column_config.NumberColumn(
                    sim_labels["cLogP"], format="%.2f"
                ),
                "Primary Functional Group": st.column_config.TextColumn(
                    sim_labels["Primary Functional Group"], width="medium"
                ),
            },
            hide_index=True,
            width="stretch",
            height=280,
            alt=tr("alt_similarity_pool_table", additive=target_name),
        )


# -----------------------------------------------------------------------------
# Tab 3 11-Parameter Plan Freshness & Synchronization
# -----------------------------------------------------------------------------


def _try_reuse_demo_campaign_plan(
    *,
    ctx: SidebarContext,
    campaign_res: Optional[CampaignResult],
    active_add_for_sig: str,
    active_smi_for_sig: str,
    active_conc_for_sig: float,
    selected_target_salt: str,
    desired_plan_sig: Tuple[Any, ...],
) -> Tuple[Optional[DoEPlan], Optional[DispensingSchedule], Optional[ConcentrationAnchor], bool]:
    """Reuse Demo Mode `campaign_res` plan/schedule ONLY when all active parameters strictly match."""
    if not (ctx.is_demo and active_add_for_sig and campaign_res is not None and campaign_res.formulation_plan is not None):
        return None, None, None, False

    c_base = campaign_res.formulation_plans[0] if campaign_res.formulation_plans else campaign_res.formulation_plan
    c_anc = c_base.anchor
    c_sched = campaign_res.dispensing_schedule
    c_cons = campaign_res.constraints
    if c_anc is None or c_sched is None:
        return None, None, None, False

    matches = (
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
            ctx.doe_method,
            ctx.num_doe_samples,
        )
        and abs(float(c_anc.published_concentration) - active_conc_for_sig) < 1e-4
        and c_sched.rack_format == ctx.rack_format
        and abs(float(c_sched.total_volume_per_vial_uL) - float(ctx.total_vol_ul)) < 1e-2
        and (c_cons is None or bool(c_cons.enforce_stock_balance) == bool(ctx.bo_enforce_stock_balance))
    )
    if not matches:
        return None, None, None, False

    plan = campaign_res.formulation_plan
    schedule = c_sched
    st.session_state["demo_formulation_plan"] = plan
    st.session_state["demo_dispensing_schedule"] = schedule
    st.session_state["extracted_formulation_plan"] = plan
    st.session_state["extracted_dispensing_schedule"] = schedule
    st.session_state["_demo_tab3_plan_sig"] = desired_plan_sig
    return plan, schedule, c_anc, True


def _update_custom_ledger_after_resync(
    plan: DoEPlan,
    schedule: DispensingSchedule,
    anchor: ConcentrationAnchor,
    selected_target_salt: str,
) -> None:
    """Reset or augment the Custom Mode BO ledger after a formulation pipeline resync."""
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
        return

    existing_sids = {o.sample_id for o in cur_ledger}
    extra_pending = [
        p_o
        for p_o in _seed_pending_observations_from_schedule(plan, schedule)
        if p_o.sample_id not in existing_sids
    ]
    if extra_pending:
        st.session_state["bo_campaign_ledger"] = cur_ledger + extra_pending
        st.session_state["_bo_ledger_last_synced_digest"] = None


def _resolve_active_plan_inputs(
    *,
    anchor: Optional[ConcentrationAnchor],
    target_name: str,
    target_smiles: str,
    published_conc_input: float,
    parent_electrolyte_input: str,
) -> Tuple[str, str, float, str]:
    """Resolve active additive/SMILES/concentration/parent electrolyte inputs for plan signature."""
    if target_name:
        return (
            target_name,
            target_smiles or "",
            float(published_conc_input),
            str(parent_electrolyte_input or "").strip(),
        )
    if anchor is not None:
        return (
            anchor.additive_name,
            anchor.smiles or "",
            float(anchor.published_concentration),
            str(anchor.parent_electrolyte or "").strip(),
        )
    return ("", "", float(published_conc_input), str(parent_electrolyte_input or "").strip())


def _extract_preserved_anchor_metadata(
    anchor: Optional[ConcentrationAnchor],
    active_add_for_sig: str,
    active_smi_for_sig: str,
) -> Tuple[Optional[str], str, bool, bool]:
    """Preserve unit-warning and baseline-unspecified flags when resyncing the same additive."""
    prev_anchor_same = (
        anchor is not None
        and anchor.additive_name.strip().lower() == active_add_for_sig.strip().lower()
        and (anchor.smiles or "").strip() == active_smi_for_sig.strip()
    )
    if prev_anchor_same and anchor is not None:
        return (
            getattr(anchor, "unit_conversion_warning", None),
            str(getattr(anchor, "published_unit", "mM") or "mM"),
            bool(getattr(anchor, "is_baseline_unspecified", False)),
            bool(getattr(anchor, "reported_in_file", True)),
        )
    prev_unspec = bool(st.session_state.get("is_active_baseline_unspecified", False))
    return (None, "mM", prev_unspec, not prev_unspec)


def _sync_tab3_formulation_plan(
    *,
    ctx: SidebarContext,
    campaign_res: Optional[CampaignResult],
    target_name: str,
    target_smiles: str,
    selected_target_salt: str,
    published_conc_input: float,
    parent_electrolyte_input: str,
) -> Tuple[Optional[DoEPlan], Optional[DispensingSchedule], Optional[ConcentrationAnchor]]:
    """Resolve and synchronize Tab 3's active formulation plan & OT-2 dispensing schedule."""
    plan_key = "demo_formulation_plan" if ctx.is_demo else "custom_formulation_plan"
    sched_key = "demo_dispensing_schedule" if ctx.is_demo else "custom_dispensing_schedule"
    sig_key = "_demo_tab3_plan_sig" if ctx.is_demo else "_custom_tab3_plan_sig"
    lang_sig_key = f"{sig_key}_lang"

    plan: Optional[DoEPlan] = st.session_state.get(plan_key) or st.session_state.get("extracted_formulation_plan")
    schedule: Optional[DispensingSchedule] = (
        st.session_state.get(sched_key) or st.session_state.get("extracted_dispensing_schedule")
    )
    anchor: Optional[ConcentrationAnchor] = plan.anchor if plan is not None else None

    active_add_for_sig, active_smi_for_sig, active_conc_for_sig, active_parent_for_sig = (
        _resolve_active_plan_inputs(
            anchor=anchor,
            target_name=target_name,
            target_smiles=target_smiles,
            published_conc_input=published_conc_input,
            parent_electrolyte_input=parent_electrolyte_input,
        )
    )
    desired_plan_sig = build_tab3_plan_signature(
        additive_name=active_add_for_sig,
        smiles=active_smi_for_sig,
        published_conc_mM=active_conc_for_sig,
        parent_electrolyte=active_parent_for_sig,
        target_salt=selected_target_salt,
        doe_method=ctx.doe_method,
        num_doe_samples=ctx.num_doe_samples,
        rack_format=ctx.rack_format,
        total_vol_ul=ctx.total_vol_ul,
        enforce_stock_balance=ctx.bo_enforce_stock_balance,
        enforce_min_pipette=ctx.bo_enforce_min_pipette,
    )

    reused_plan, reused_sched, reused_anchor, demo_camp_reused = _try_reuse_demo_campaign_plan(
        ctx=ctx,
        campaign_res=campaign_res,
        active_add_for_sig=active_add_for_sig,
        active_smi_for_sig=active_smi_for_sig,
        active_conc_for_sig=active_conc_for_sig,
        selected_target_salt=selected_target_salt,
        desired_plan_sig=desired_plan_sig,
    )
    if demo_camp_reused:
        if st.session_state.get(lang_sig_key) != ctx.cur_lang:
            refresh_plan_prose_for_lang(reused_plan, reused_anchor, ctx.cur_lang)
            st.session_state[lang_sig_key] = ctx.cur_lang
        return reused_plan, reused_sched, reused_anchor

    lang_changed = st.session_state.get(lang_sig_key) != ctx.cur_lang
    has_multiround_bo = (not ctx.is_demo) and len(st.session_state.get("bo_round_plans") or []) > 1
    needs_resync = bool(active_add_for_sig) and (
        plan is None
        or schedule is None
        or anchor is None
        or st.session_state.get(sig_key) != desired_plan_sig
        or (lang_changed and not has_multiround_bo)
    )
    if not needs_resync:
        if lang_changed and has_multiround_bo:
            refresh_plan_prose_for_lang(plan, anchor, ctx.cur_lang)
            st.session_state[lang_sig_key] = ctx.cur_lang
        return plan, schedule, anchor

    prev_unit_warn, prev_pub_unit, prev_unspec, prev_reported = _extract_preserved_anchor_metadata(
        anchor, active_add_for_sig, active_smi_for_sig
    )

    try:
        anchor, plan, schedule = sync_custom_formulation_pipeline(
            additive_name=active_add_for_sig,
            published_conc_mM=active_conc_for_sig,
            parent_electrolyte=active_parent_for_sig or "2 M ZnSO₄",
            target_electrolyte=selected_target_salt,
            smiles=active_smi_for_sig or None,
            doe_method=ctx.doe_method,
            num_samples=int(ctx.num_doe_samples),
            seed=42,
            rack_format=ctx.rack_format,
            total_volume_uL=float(ctx.total_vol_ul),
            session_state=cast(MutableMapping[str, Any], st.session_state),
            update_custom=(not ctx.is_demo),
            enforce_stock_balance=bool(ctx.bo_enforce_stock_balance),
            enforce_min_pipette=bool(ctx.bo_enforce_min_pipette),
            min_pipette_uL=5.0 if ctx.bo_enforce_min_pipette else 0.0,
            is_baseline_unspecified=prev_unspec,
            reported_in_file=prev_reported,
            published_unit=prev_pub_unit,
            unit_conversion_warning=prev_unit_warn,
            lang=ctx.cur_lang,
        )
        if ctx.is_demo:
            st.session_state["demo_formulation_plan"] = plan
            st.session_state["demo_dispensing_schedule"] = schedule
        else:
            _update_custom_ledger_after_resync(plan, schedule, anchor, selected_target_salt)
        st.session_state[sig_key] = desired_plan_sig
        st.session_state[lang_sig_key] = ctx.cur_lang
    except Exception as sync_exc:
        logger.exception("Tab 3 formulation sync failed")
        st.error(tr("tab3_sync_plan_error", error=sync_exc))

    return plan, schedule, anchor


def _render_tab3_empty_snapshot_restore(is_demo: bool) -> None:
    """Render Tab 3 empty state notice and Custom Mode Campaign Snapshot JSON uploader."""
    st.info(tr("custom_mode_step2_empty_notice"))
    if is_demo:
        return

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
            tr("tab3_btn_restore_snapshot"),
            key=f"btn_tab3_empty_restore_snapshot_{empty_snap_ver}",
            type="primary",
            width="content",
        ):
            try:
                restored_snap = _restore_wetlab_snapshot_to_session(
                    up_empty_snap.getvalue().decode("utf-8"),
                    cast(MutableMapping[str, Any], st.session_state),
                )
                st.session_state["_bo_snapshot_upload_ver"] = empty_snap_ver + 1
                st.toast(
                    tr("tab3_snapshot_loaded_toast", count=len(restored_snap.observations)),
                    icon="📂",
                )
                st.rerun()
            except Exception as snap_exc:
                st.error(tr("tab3_invalid_snapshot_error", error=snap_exc))


# -----------------------------------------------------------------------------
# Tab 3 Active Plan Views: Context Banner, Anchor Metrics, DoE Space & Downloads
# -----------------------------------------------------------------------------


def _is_anchor_baseline_unspecified(anchor: ConcentrationAnchor) -> bool:
    """Return True when the active anchor's baseline salt or concentration was unspecified/assumed."""
    if getattr(anchor, "is_baseline_unspecified", False) or not getattr(anchor, "reported_in_file", True):
        return True
    if st.session_state.get("is_active_baseline_unspecified", False):
        return True

    target_lower = anchor.additive_name.strip().lower()
    tier1_cands = st.session_state.get("mined_literature_additives", [])
    active_c = next((c for c in tier1_cands if c.name and c.name.strip().lower() == target_lower), None)
    if active_c is not None and (
        active_c.reported_concentration is None or is_unspecified_text(active_c.parent_baseline_electrolyte)
    ):
        return True

    for item in st.session_state.get("batch_pdf_extractions", []) or []:
        add = item.get("additive")
        if add and add.name and add.name.strip().lower() == target_lower:
            bc = getattr(add, "battery_context", None)
            if (
                add.optimal_concentration is None
                or getattr(add.optimal_concentration, "value", None) is None
                or is_unspecified_text(bc.baseline_electrolyte if bc else None)
            ):
                return True
            break

    tier2_cands = st.session_state.get("ai_suggested_additives", []) or st.session_state.get("suggested_candidates", [])
    active_t2 = next((c for c in tier2_cands if c.name and c.name.strip().lower() == target_lower), None)
    return bool(active_t2 is not None and is_unspecified_text(active_t2.parent_baseline_electrolyte))


def _render_tab3_active_context_banner(
    *,
    anchor: ConcentrationAnchor,
    selected_target_salt: str,
    cur_lang: str,
    salt_options: List[str],
    is_baseline_unspecified: bool,
) -> str:
    """Render Tab 3's consolidated Active Formulation Context Banner and Target Salt selector."""
    chem_formula = format_chem_formula(get_chemical_formula(anchor.smiles or "", anchor.additive_name))
    parent_elyte_clean = format_chem_formula(
        anchor.parent_electrolyte or f"{anchor.parent_molarity:.1f} M {anchor.parent_salt}"
    )
    target_elyte_clean = format_chem_formula(
        anchor.target_electrolyte or f"{anchor.target_salt_molarity:.1f} M {anchor.target_electrolyte_salt}"
    )
    parent_conc_lbl = (
        tr("tab3_assumed_conc_label", conc=f"{anchor.published_concentration:.1f}")
        if is_baseline_unspecified
        else f"{anchor.published_concentration:.1f} mM"
    )

    render_section_title(
        f"{tr('sec_active_additive_overview')} & {tr('active_formulation_label')}",
        margin_bottom="8px",
    )

    with st.container(border=True):
        col_b_add, col_b_dropdown, col_b_transfer = st.columns([1.35, 1.25, 1.55], vertical_alignment="center")
        with col_b_add:
            st.markdown(
                build_active_formulation_additive_html(anchor.additive_name, chem_formula, anchor.smiles),
                unsafe_allow_html=True,
            )
        with col_b_dropdown:
            st.markdown(
                '<div class="active-banner-target-label" style="font-size: 0.72rem; text-transform: uppercase; '
                f'font-weight: 700; color: #2ca02c; margin-bottom: 3px; white-space: nowrap;">🎯 '
                f'{escape_html(tr("target_electrolyte"))}</div>',
                unsafe_allow_html=True,
            )
            if (
                st.session_state.get("step2_target_electrolyte_select") != selected_target_salt
                and selected_target_salt in salt_options
            ):
                st.session_state["step2_target_electrolyte_select"] = selected_target_salt
            step2_target_salt = str(
                st.selectbox(
                    f"🎯 {tr('target_electrolyte')}",
                    salt_options,
                    format_func=lambda s: SALT_DISPLAY_MAPS.get(cur_lang, SALT_DISPLAY_MAP).get(
                        s, format_chem_formula(s)
                    ),
                    help=tr("target_electrolyte_step2_help"),
                    key="step2_target_electrolyte_select",
                    label_visibility="collapsed",
                    on_change=_on_step2_target_salt_change,
                )
                or selected_target_salt
            )
            st.session_state["selected_target_salt"] = step2_target_salt
        with col_b_transfer:
            st.markdown(
                build_active_formulation_transfer_html(
                    parent_electrolyte=parent_elyte_clean,
                    parent_conc_label=parent_conc_lbl,
                    target_electrolyte=target_elyte_clean,
                    scaling_factor=float(anchor.scaling_factor),
                ),
                unsafe_allow_html=True,
            )

    return step2_target_salt


def _render_tab3_anchor_metrics(anchor: ConcentrationAnchor, is_baseline_unspecified: bool) -> None:
    """Render the 4 anchor scaling KPI metrics and mechanistic scaling callout."""
    parent_elyte_clean = format_chem_formula(
        anchor.parent_electrolyte or f"{anchor.parent_molarity:.1f} M {anchor.parent_salt}"
    )
    target_elyte_clean = format_chem_formula(
        anchor.target_electrolyte or f"{anchor.target_salt_molarity:.1f} M {anchor.target_electrolyte_salt}"
    )

    col_anc1, col_anc2, col_anc3, col_anc4 = st.columns(4)
    with col_anc1:
        if is_baseline_unspecified:
            std_ref_lbl = f"({tr('standard_ref_label', salt=parent_elyte_clean)})"
            card_label = (
                f"{tr('metric_assumed_baseline')}: {anchor.published_concentration:.1f} mM "
                f"{std_ref_lbl}"
            )
            st.metric(
                card_label,
                f"{anchor.published_concentration:.1f} mM",
                std_ref_lbl,
                help=card_label,
            )
            badge = render_badge_html(
                f"⚠️ {tr('unspecified_in_upload_tag')}",
                "amber",
                extra_style="font-size: 0.76rem; font-weight: 600;",
            )
            st.markdown(f'<div style="margin-top: 4px;">{badge}</div>', unsafe_allow_html=True)
        else:
            in_salt_lbl = tr("in_salt_label", salt=parent_elyte_clean)
            card_label = (
                f"{tr('metric_lit_baseline')}: {anchor.published_concentration:.1f} mM "
                f"{in_salt_lbl}"
            )
            st.metric(
                card_label,
                f"{anchor.published_concentration:.1f} mM",
                in_salt_lbl,
                help=card_label,
            )
    with col_anc2:
        st.metric(
            tr("metric_scaling_factor"),
            f"{anchor.scaling_factor:.2f}x",
            tr("tab3_shift_to_salt", salt=target_elyte_clean),
        )
    with col_anc3:
        st.metric(
            tr("metric_target_ref_conc"),
            f"{anchor.shifted_anchor_conc:.2f} mM",
            tr(
                "tab3_conc_range_delta",
                min_conc=f"{anchor.min_conc:.1f}",
                max_conc=f"{anchor.max_conc:.1f}",
            ),
        )
    with col_anc4:
        esol_cap_delta = (
            (tr("tab3_esol_capped_yes") if anchor.is_capped_by_solubility else tr("tab3_esol_capped_no"))
            if anchor.solubility_ceiling_mM is not None
            else tr("esol_reason_outside_domain")
        )
        st.metric(
            tr("metric_safety_cap"),
            format_solubility_conc(anchor.solubility_ceiling_mM) if anchor.solubility_ceiling_mM is not None else "N/A",
            esol_cap_delta,
        )

    render_callout_box(
        f"<strong>{escape_html(tr('mechanistic_scaling_label'))}</strong> "
        f"{escape_html(format_chem_formula(anchor.electrolyte_adjustment_rationale))}"
    )


def _render_tab3_doe_rationale(
    plan: DoEPlan,
    anchor: ConcentrationAnchor,
    is_baseline_unspecified: bool,
) -> None:
    """Render the localized 4-pillar DoE rationale card with explicit ESOL `None` handling."""
    parent_elyte_clean = format_chem_formula(
        anchor.parent_electrolyte or f"{anchor.parent_molarity:.1f} M {anchor.parent_salt}"
    )
    target_elyte_clean = format_chem_formula(
        anchor.target_electrolyte or f"{anchor.target_salt_molarity:.1f} M {anchor.target_electrolyte_salt}"
    )
    ref_type_lbl = tr("doe_rationale_ref_exploratory" if is_baseline_unspecified else "doe_rationale_ref_literature")

    if anchor.scaling_factor != 1.0:
        anchor_desc = escape_with_safe_bold(
            tr(
                "doe_rationale_anchor_scaled",
                shifted_conc=f"{anchor.shifted_anchor_conc:.1f}",
                target_elyte=target_elyte_clean,
                ref_type=ref_type_lbl,
                pub_conc=f"{anchor.published_concentration:.1f}",
                parent_elyte=parent_elyte_clean,
                scaling_factor=f"{anchor.scaling_factor:.2f}",
            )
        )
    else:
        anchor_desc = escape_with_safe_bold(
            tr(
                "doe_rationale_anchor_matched",
                shifted_conc=f"{anchor.shifted_anchor_conc:.1f}",
                target_elyte=target_elyte_clean,
                ref_type=ref_type_lbl,
                parent_elyte=parent_elyte_clean,
            )
        )

    if anchor.solubility_ceiling_mM is None:
        solubility_desc = escape_with_safe_bold(
            tr("doe_rationale_solubility_na", min_conc=f"{anchor.min_conc:.1f}", max_conc=f"{anchor.max_conc:.1f}")
        )
    else:
        solubility_desc = escape_with_safe_bold(
            tr(
                "doe_rationale_solubility_capped" if anchor.is_capped_by_solubility else "doe_rationale_solubility_uncapped",
                min_conc=f"{anchor.min_conc:.1f}",
                max_conc=f"{anchor.max_conc:.1f}",
                ceiling=format_solubility_conc(anchor.solubility_ceiling_mM),
            )
        )

    method_l = (plan.method or "lhs").strip().lower()
    sampling_desc = escape_html(tr(_DOE_SAMPLING_KEY_MAP.get(method_l, "doe_rationale_lhs_desc")))

    salt_min = plan.target_salt_molarity_range[0] if plan.target_salt_molarity_range else 1.0
    salt_max = plan.target_salt_molarity_range[1] if plan.target_salt_molarity_range else 3.0
    salt_desc = escape_with_safe_bold(
        tr(
            "doe_rationale_salt_window",
            salt_min=f"{salt_min:.1f}",
            salt_max=f"{salt_max:.1f}",
            salt_base=f"{plan.target_salt_default_molarity:.1f}",
        )
    )

    st.markdown(
        build_doe_rationale_card_html(
            method=plan.method,
            anchor_desc_html=anchor_desc,
            solubility_desc_html=solubility_desc,
            sampling_desc_html=sampling_desc,
            salt_desc_html=salt_desc,
        ),
        unsafe_allow_html=True,
    )


def _render_tab3_doe_space_and_table(
    *,
    plan: DoEPlan,
    schedule: DispensingSchedule,
    anchor: ConcentrationAnchor,
    selected_target_salt: str,
    is_demo: bool,
    is_baseline_unspecified: bool,
    campaign_res: Optional[CampaignResult],
    campaign_matches_plan: bool,
    bo_round_plans_active: List[DoEPlan],
) -> None:
    """Render the 2-column DoE space scatter plot, planned formulation matrix, and rationale."""
    target_elyte_clean = format_chem_formula(
        anchor.target_electrolyte or f"{anchor.target_salt_molarity:.1f} M {anchor.target_electrolyte_salt}"
    )
    col_doe_plot, col_plan_table = st.columns([1.25, 1.75])

    with col_doe_plot:
        render_section_title(tr("sec_doe_space"))
        salt_prof_plot = CANONICAL_ELECTROLYTE_PROFILES.get(selected_target_salt)
        ref_salt_m = (
            float(salt_prof_plot["default_molarity"])
            if isinstance(salt_prof_plot, dict) and salt_prof_plot.get("default_molarity") is not None
            else None
        )
        salt_lbl_plot = format_chem_formula(anchor.target_electrolyte_salt)

        cur_lang = get_current_lang()
        if campaign_matches_plan and campaign_res and campaign_res.cell_results:
            n_doe_pts = len(campaign_res.cell_results)
            fig_doe = create_doe_design_figure(
                plan,
                cell_results=campaign_res.cell_results,
                target_salt_label=salt_lbl_plot,
                ref_salt_molarity=ref_salt_m,
                height=465,
                lang=cur_lang,
            )
        elif (not is_demo) and len(bo_round_plans_active) >= 2:
            n_doe_pts = sum(len(rp.formulations) for rp in bo_round_plans_active)
            fig_doe = create_doe_design_figure(
                plan,
                round_plans=bo_round_plans_active,
                schedule=schedule,
                target_salt_label=salt_lbl_plot,
                ref_salt_molarity=ref_salt_m,
                height=465,
                lang=cur_lang,
            )
        else:
            n_doe_pts = len(plan.formulations)
            fig_doe = create_doe_design_figure(
                plan,
                target_salt_label=salt_lbl_plot,
                ref_salt_molarity=ref_salt_m,
                height=465,
                lang=cur_lang,
            )

        st.plotly_chart(
            fig_doe,
            width="stretch",
            alt=tr(
                "alt_doe_space",
                additive=anchor.additive_name,
                electrolyte=target_elyte_clean,
                count=n_doe_pts,
            ),
        )

    with col_plan_table:
        render_section_title(tr("sec_doe_formulation_table"))
        vial_by_sample = {v.sample_id: v.vial_id for v in schedule.vials if v.sample_id}
        doe_records: List[Dict[str, Any]] = []
        for idx_f, form_pt in enumerate(plan.formulations):
            fallback_vial = schedule.vials[idx_f].vial_id if idx_f < len(schedule.vials) else "—"
            rec: Dict[str, Any] = {
                tr("col_sample_id"): form_pt.sample_id,
                tr("bo_col_vial"): vial_by_sample.get(form_pt.sample_id, fallback_vial),
                f"{anchor.additive_name} (mM)": round(float(form_pt.additive_conc_mM), 3),
                f"{format_chem_formula(anchor.target_electrolyte_salt)} (M)": round(float(form_pt.salt_conc_M), 3),
                tr("col_point_type"): form_pt.point_type.upper(),
            }
            if form_pt.temperature_C is not None:
                rec[tr("col_temperature")] = f"{form_pt.temperature_C:.1f} °C"
            doe_records.append(rec)

        calc_table_height = max(145, min(250, 42 + len(doe_records) * 35))
        st.dataframe(
            pd.DataFrame(doe_records),
            hide_index=True,
            width="stretch",
            height=calc_table_height,
            alt=tr(
                "alt_doe_formulation_table",
                additive=anchor.additive_name,
                electrolyte=target_elyte_clean,
            ),
        )
        _render_tab3_doe_rationale(plan, anchor, is_baseline_unspecified)


def _render_tab3_downloads_expander(plan: DoEPlan, schedule: DispensingSchedule) -> None:
    """Render Tab 3's lazy `persistent_expander` protocol & DoE download center."""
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
                render_ot2_download_buttons(schedule, key_prefix="step2", compact_help=False)
            with c_dl2:
                st.markdown(f"**{tr('sec_export_formulation')}**")
                render_doe_download_buttons(plan, key_prefix="step2", compact_help=False)


# -----------------------------------------------------------------------------
# Public Tab 3 Entrypoint
# -----------------------------------------------------------------------------


def render_tab3_formulation(ctx: SidebarContext) -> None:
    """Render Tab 3 (Step 2: Formulation, Wet-Lab BO Studio, and OT-2 Dispensing)."""
    _render_tab3_header(ctx.is_demo)

    all_additives = get_all_additives()
    salt_options = list(CANONICAL_ELECTROLYTE_PROFILES.keys())

    if ctx.is_demo:
        target_name, target_smiles, selected_target_salt, published_conc, parent_electrolyte = (
            _render_tab3_demo_selector(ctx, all_additives)
        )
    else:
        target_name, target_smiles, selected_target_salt, published_conc, parent_electrolyte = (
            _render_tab3_custom_selector(ctx)
        )

    _render_tab3_dossier_and_similarity(ctx, target_name, target_smiles, parent_electrolyte)

    campaign_res: Optional[CampaignResult] = (
        st.session_state.get("custom_campaign_result")
        if not ctx.is_demo
        else st.session_state.get("campaign_result")
    )
    plan, schedule, anchor = _sync_tab3_formulation_plan(
        ctx=ctx,
        campaign_res=campaign_res,
        target_name=target_name,
        target_smiles=target_smiles,
        selected_target_salt=selected_target_salt,
        published_conc_input=published_conc,
        parent_electrolyte_input=parent_electrolyte,
    )

    if plan is None or schedule is None or anchor is None:
        _render_tab3_empty_snapshot_restore(ctx.is_demo)
        return

    is_baseline_unspecified = _is_anchor_baseline_unspecified(anchor)
    selected_target_salt = _render_tab3_active_context_banner(
        anchor=anchor,
        selected_target_salt=selected_target_salt,
        cur_lang=ctx.cur_lang,
        salt_options=salt_options,
        is_baseline_unspecified=is_baseline_unspecified,
    )
    _render_tab3_anchor_metrics(anchor, is_baseline_unspecified)

    campaign_matches_plan = _campaign_matches_active_plan(
        campaign_res, anchor, plan, ctx.doe_method, ctx.num_doe_samples
    )
    bo_round_plans_active: List[DoEPlan] = (
        list(st.session_state.get("bo_round_plans") or [plan]) if not ctx.is_demo else []
    )
    bo_round_schedules_active: List[DispensingSchedule] = (
        list(st.session_state.get("bo_round_schedules") or [schedule]) if not ctx.is_demo else []
    )
    bo_ledger_active: List[OptimizationObservation] = (
        _coerce_ledger_observations(st.session_state.get("bo_campaign_ledger", []))
        if not ctx.is_demo
        else []
    )

    _render_tab3_doe_space_and_table(
        plan=plan,
        schedule=schedule,
        anchor=anchor,
        selected_target_salt=selected_target_salt,
        is_demo=ctx.is_demo,
        is_baseline_unspecified=is_baseline_unspecified,
        campaign_res=campaign_res,
        campaign_matches_plan=campaign_matches_plan,
        bo_round_plans_active=bo_round_plans_active,
    )

    if not ctx.is_demo:
        _render_tab3_wetlab_bo_studio()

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
    _render_tab3_downloads_expander(plan, schedule)


__all__ = [
    "_render_tab3_ot2_dispensing_section",
    "_render_tab3_wetlab_bo_studio",
    "render_tab3_formulation",
]
