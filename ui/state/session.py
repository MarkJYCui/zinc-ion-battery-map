"""Centralized Streamlit session-state initialization, mode-namespace sync, and widget callbacks."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any, Optional, Tuple, cast

import streamlit as st

from optimization.concentration_anchor import CANONICAL_ELECTROLYTE_PROFILES
from ui.helpers import DEFAULT_DOE_SAMPLES, RACK_DEFAULT_VOLUME_UL, RACK_MAX_WELLS
from ui.services.bo_ledger import (
    AL_STRATEGY_OPTIONS,
    DOE_METHOD_OPTIONS,
    OBJECTIVE_PROFILE_OPTIONS,
    RACK_FORMAT_OPTIONS,
    _AL_STRATEGY_OPTIONS,
    _DOE_METHOD_OPTIONS,
    _OBJECTIVE_PROFILE_OPTIONS,
    _RACK_FORMAT_OPTIONS,
    build_tab3_plan_signature,
)

# Widget keys whose values are preserved across EN/FR/ZH language toggles when
# `format_func` labels change on mounted or conditionally unmounted controls.
LANGUAGE_RETENTION_WIDGET_KEYS: Tuple[str, ...] = (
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
)


def _session_mapping(
    session_state: Optional[MutableMapping[str, Any]],
) -> MutableMapping[str, Any]:
    return session_state if session_state is not None else cast(MutableMapping[str, Any], st.session_state)


def _init_ui_and_formulation_state(ss: MutableMapping[str, Any]) -> None:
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

    salt_keys = list(CANONICAL_ELECTROLYTE_PROFILES.keys())
    if ss.get("selected_target_salt") not in salt_keys:
        ss["selected_target_salt"] = "Zn(OTf)2" if "Zn(OTf)2" in salt_keys else salt_keys[0]

    if ss.get("doe_method") not in DOE_METHOD_OPTIONS:
        ss["doe_method"] = "lhs"

    ss.setdefault("num_doe_samples", DEFAULT_DOE_SAMPLES)
    ss["num_doe_samples"] = int(min(max(int(ss["num_doe_samples"]), 3), 12))

    # Migrate legacy 'fastest' / 'exploitation' labels cleanly
    cur_al = str(ss.get("al_strategy_code", "balanced") or "balanced").strip().lower()
    if cur_al == "fastest":
        cur_al = "exploration"
    elif cur_al == "exploitation":
        cur_al = "refine"
    if cur_al not in AL_STRATEGY_OPTIONS:
        cur_al = "balanced"
    ss["al_strategy_code"] = cur_al

    if ss.get("rack_format") not in RACK_FORMAT_OPTIONS:
        ss["rack_format"] = "24-vial rack"

    if "total_vol_ul" not in ss:
        ss["total_vol_ul"] = RACK_DEFAULT_VOLUME_UL.get(str(ss["rack_format"]), 2000.0)
    else:
        ss["total_vol_ul"] = float(min(max(float(ss["total_vol_ul"]), 50.0), 10000.0))

    ss.setdefault("bo_batch_size", 2)
    ss["bo_batch_size"] = int(min(max(int(ss["bo_batch_size"]), 1), 24))

    ss.setdefault("bo_enforce_stock_balance", True)
    ss.setdefault("bo_enforce_min_pipette", True)

    if ss.get("bo_objective_profile") not in OBJECTIVE_PROFILE_OPTIONS:
        ss["bo_objective_profile"] = "Zn||Zn"


def _init_campaign_and_bo_state(ss: MutableMapping[str, Any]) -> None:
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

    # Tab 4 multi-file cycler ingestion & BO Tell provenance state
    ss.setdefault("uploaded_cycler_fingerprint", None)
    ss.setdefault("custom_analysis_batch", [])
    ss.setdefault("tab4_active_batch_idx", 0)
    ss.setdefault("tab4_committed_reports", {})
    ss.setdefault("_tab4_tell_last_seed_key", None)


def init_session_state(
    session_state: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Initialize all core UI, formulation, BO, and mode-namespaced session state keys."""
    ss = _session_mapping(session_state)
    _init_ui_and_formulation_state(ss)
    _init_campaign_and_bo_state(ss)


def _sync_mode_namespaces(
    session_state: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Snapshot and restore mode-namespaced plans so Demo and Custom states never leak."""
    ss = _session_mapping(session_state)
    cur_mode = ss.get("app_operating_mode", "custom")
    prev_mode = ss.get("_last_operating_mode", cur_mode)
    if prev_mode == cur_mode:
        return

    if prev_mode == "demo" and cur_mode == "custom":
        if ss.get("extracted_formulation_plan") is not None:
            ss["demo_formulation_plan"] = ss["extracted_formulation_plan"]
            ss["demo_dispensing_schedule"] = ss.get("extracted_dispensing_schedule")
        ss["extracted_formulation_plan"] = ss.get("custom_formulation_plan")
        ss["extracted_dispensing_schedule"] = ss.get("custom_dispensing_schedule")
    elif prev_mode == "custom" and cur_mode == "demo":
        if ss.get("custom_formulation_plan") is None and ss.get("extracted_formulation_plan") is not None:
            ss["custom_formulation_plan"] = ss["extracted_formulation_plan"]
            ss["custom_dispensing_schedule"] = ss.get("extracted_dispensing_schedule")
        ss["extracted_formulation_plan"] = ss.get("demo_formulation_plan")
        ss["extracted_dispensing_schedule"] = ss.get("demo_dispensing_schedule")

    ss["_last_operating_mode"] = cur_mode


sync_mode_namespaces = _sync_mode_namespaces


def retain_localized_widget_keys(
    cur_lang: str,
    session_state: Optional[MutableMapping[str, Any]] = None,
) -> bool:
    """Track language switches and retain widget values across unmounted localized controls."""
    ss = _session_mapping(session_state)
    prev_rendered_lang = ss.get("_last_rendered_app_language")
    lang_changed = prev_rendered_lang is not None and prev_rendered_lang != cur_lang
    ss["_last_rendered_app_language"] = cur_lang
    ss["_lang_changed_this_run"] = lang_changed
    if lang_changed:
        for wkey in LANGUAGE_RETENTION_WIDGET_KEYS:
            if wkey in ss:
                ss[wkey] = ss[wkey]
    return lang_changed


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
    """Auto-sync target vial volume (2000 uL vs 200 uL) and clamp `bo_batch_size`."""
    rf = str(st.session_state.get("rack_format", "24-vial rack"))
    st.session_state["total_vol_ul"] = RACK_DEFAULT_VOLUME_UL.get(rf, 2000.0)
    max_q = min(24, RACK_MAX_WELLS.get(rf, 24))
    cur_q = int(st.session_state.get("bo_batch_size", 2))
    if cur_q > max_q:
        st.session_state["bo_batch_size"] = max_q


def _on_sidebar_published_conc_change() -> None:
    st.session_state["published_conc_input"] = float(
        st.session_state.get("sidebar_published_conc_input", 15.0)
    )


def _on_sidebar_parent_electrolyte_change() -> None:
    st.session_state["parent_electrolyte_input"] = str(
        st.session_state.get("sidebar_parent_electrolyte_input", "2 M ZnSO₄")
    )


__all__ = [
    "AL_STRATEGY_OPTIONS",
    "DOE_METHOD_OPTIONS",
    "LANGUAGE_RETENTION_WIDGET_KEYS",
    "OBJECTIVE_PROFILE_OPTIONS",
    "RACK_FORMAT_OPTIONS",
    "_AL_STRATEGY_OPTIONS",
    "_DOE_METHOD_OPTIONS",
    "_OBJECTIVE_PROFILE_OPTIONS",
    "_RACK_FORMAT_OPTIONS",
    "_on_rack_format_change",
    "_on_sidebar_parent_electrolyte_change",
    "_on_sidebar_published_conc_change",
    "_on_sidebar_target_salt_change",
    "_on_step2_target_salt_change",
    "_sync_mode_namespaces",
    "build_tab3_plan_signature",
    "init_session_state",
    "retain_localized_widget_keys",
    "sync_mode_namespaces",
]
