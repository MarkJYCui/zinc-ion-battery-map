"""
Autonomous Materials Acceleration Platform (MAP) for Aqueous Zinc-Ion Batteries (ZIB).
Thin Streamlit Dashboard Entrypoint Shell (app.py)

Author & Lead Developer: Mark Cui
AI Research & Coding Partner: Gemini
Development Platform: Google Antigravity & Visual Studio Code
Core Technologies: RDKit, SciPy / scikit-learn BO, Opentrons OT-2, Plotly, Streamlit, Pydantic v2
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from dotenv import load_dotenv
import streamlit as st

from ui.i18n import tr
from ui.state import init_session_state
from ui.styles import inject_global_styles
from ui.tabs import (
    render_sidebar,
    render_tab1_run,
    render_tab2_discovery,
    render_tab3_formulation,
    render_tab4_analysis,
    render_tab5_summary,
)

load_dotenv()

# -----------------------------------------------------------------------------
# Streamlit Page Configuration, Global Styling & Session State Bootstrap
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title=tr("app_page_title"),
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_global_styles()
init_session_state()

# -----------------------------------------------------------------------------
# Sidebar: Configuration & Automation Parameters
# -----------------------------------------------------------------------------
sidebar_ctx = render_sidebar()
st.set_page_config(page_title=tr("app_page_title"))

# -----------------------------------------------------------------------------
# Main Header & Native Lazy Dashboard Navigation (Streamlit 1.68 st.tabs)
# -----------------------------------------------------------------------------
st.title(tr("app_title"))
st.markdown(
    f'<p class="hero-sub">{tr("app_hero_sub")}</p>',
    unsafe_allow_html=True,
)

if sidebar_ctx.is_demo:
    _tab_specs: List[Tuple[str, str]] = [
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
_tab_id_to_label: Dict[str, str] = dict(_tab_specs)

# Native programmatic tab switching (retires DOM-scraping JS tab switcher)
if st.session_state.pop("trigger_switch_to_formulation_tab", False):
    if "formulation" in _tab_id_to_label:
        st.session_state["_active_tab_id"] = "formulation"
        st.session_state["main_active_tab"] = _tab_id_to_label["formulation"]

_pending_tab_id = st.session_state.pop("_pending_active_tab_id", None)
if isinstance(_pending_tab_id, str) and _pending_tab_id in _tab_id_to_label:
    st.session_state["_active_tab_id"] = _pending_tab_id
    st.session_state["main_active_tab"] = _tab_id_to_label[_pending_tab_id]

# Preserve logical active tab across language toggles, Demo <-> Custom mode switches,
# and dynamic Custom Tab 5 appearance (when st.tabs label tuple changes length)
_prev_tab_labels = st.session_state.get("_last_rendered_tab_labels")
if (
    st.session_state.get("main_active_tab") not in _tab_labels
    or (_prev_tab_labels is not None and tuple(_prev_tab_labels) != tuple(_tab_labels))
):
    _cur_tid = str(st.session_state.get("_active_tab_id") or "")
    st.session_state["main_active_tab"] = _tab_id_to_label.get(_cur_tid, _tab_labels[0])
st.session_state["_last_rendered_tab_labels"] = list(_tab_labels)

_rendered_tabs = st.tabs(_tab_labels, key="main_active_tab", on_change="rerun")
_tab_containers = dict(zip(_tab_ids, _rendered_tabs))

for _tid, _tcont in _tab_containers.items():
    if getattr(_tcont, "open", False):
        st.session_state["_active_tab_id"] = _tid
        break

# -----------------------------------------------------------------------------
# Lazy Tab Dispatch (Only the currently open tab executes)
# -----------------------------------------------------------------------------
tab_run = _tab_containers.get("run")
tab_step1 = _tab_containers.get("discovery")
tab_step2 = _tab_containers.get("formulation")
tab_step3 = _tab_containers.get("analysis")
tab_summary = _tab_containers.get("summary")

if sidebar_ctx.is_demo and tab_run is not None and tab_run.open:
    with tab_run:
        render_tab1_run(sidebar_ctx)

if tab_step1 is not None and tab_step1.open:
    with tab_step1:
        render_tab2_discovery(sidebar_ctx)

if tab_step2 is not None and tab_step2.open:
    with tab_step2:
        render_tab3_formulation(sidebar_ctx)

if tab_step3 is not None and tab_step3.open:
    with tab_step3:
        render_tab4_analysis(sidebar_ctx)

if tab_summary is not None and tab_summary.open:
    with tab_summary:
        render_tab5_summary(sidebar_ctx)
