"""Sidebar configuration, mode switching, BO/hardware controls, and credits renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import streamlit as st

from discovery.formula_utils import format_chem_formula
from optimization.concentration_anchor import CANONICAL_ELECTROLYTE_PROFILES
from ui.components import get_all_additives
from ui.i18n import SALT_DISPLAY_MAP, SALT_DISPLAY_MAPS, tr
from ui.state import (
    _AL_STRATEGY_OPTIONS,
    _DOE_METHOD_OPTIONS,
    _OBJECTIVE_PROFILE_OPTIONS,
    _RACK_FORMAT_OPTIONS,
    _load_sidebar_logo_svg,
    _on_rack_format_change,
    _on_sidebar_parent_electrolyte_change,
    _on_sidebar_published_conc_change,
    _on_sidebar_target_salt_change,
    _sync_mode_namespaces,
    retain_localized_widget_keys,
)
from ui.tabs.shared import SidebarContext, render_sidebar_credits_card

_DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent.parent.parent / "assets"
_LANG_OPTIONS: Tuple[str, ...] = ("en", "fr", "zh")
_LANG_NAMES = {
    "en": "English",
    "fr": "Français (French)",
    "zh": "中文 (Chinese)",
}
_MODE_OPTIONS: Tuple[str, ...] = ("demo", "custom")


def _render_sidebar_logo(assets_dir: Path) -> None:
    """Render responsive vector logo SVG (or PNG/text fallback) at the top of the sidebar."""
    logo_svg_file = assets_dir / "logo.svg"
    logo_png_file = assets_dir / "logo.png"
    svg_clean = _load_sidebar_logo_svg(str(logo_svg_file))
    if svg_clean:
        st.markdown(f'<div class="sidebar-logo-container">{svg_clean}</div>', unsafe_allow_html=True)
    elif logo_png_file.exists():
        st.image(str(logo_png_file), width="stretch", alt="ZIB MAP platform logo")
    else:
        st.markdown("## ⚡ **ZIB · MAP**")


def _render_sidebar_language_and_mode() -> Tuple[str, str, bool]:
    """Render language selector, control-center header, and Demo/Custom mode radio."""
    selected_lang = str(
        st.selectbox(
            "🌐 Language / Langue / 语言",
            list(_LANG_OPTIONS),
            format_func=lambda x: _LANG_NAMES.get(x, x),
            key="app_language",
            help=(
                "Select platform interface language (English, Français, 中文). "
                "Chemical formulas and scientific terms remain standard."
            ),
        )
        or "en"
    )
    retain_localized_widget_keys(selected_lang)

    st.markdown(f"### **{tr('sidebar_control_center')}**")
    st.caption(tr("sidebar_caption"))
    st.markdown("---")
    st.markdown(f"#### **{tr('sidebar_exp_setup')}**")

    mode_labels = {
        "demo": tr("mode_demo"),
        "custom": tr("mode_custom"),
    }
    app_mode_key = str(
        st.radio(
            tr("sidebar_operating_mode"),
            list(_MODE_OPTIONS),
            format_func=lambda x: mode_labels.get(x, x),
            help=tr("mode_demo_help"),
            key="app_operating_mode",
        )
        or "custom"
    )
    _sync_mode_namespaces()
    return selected_lang, app_mode_key, (app_mode_key == "demo")


def _render_sidebar_target_salt(cur_lang: str) -> str:
    """Render shared Target Electrolyte Salt selectbox synchronized bidirectionally with Tab 3."""
    salt_options = list(CANONICAL_ELECTROLYTE_PROFILES.keys())
    if st.session_state.get("sidebar_target_salt_select") != st.session_state["selected_target_salt"]:
        st.session_state["sidebar_target_salt_select"] = st.session_state["selected_target_salt"]
    selected_target_salt = str(
        st.selectbox(
            tr("target_electrolyte"),
            salt_options,
            format_func=lambda s: SALT_DISPLAY_MAPS.get(cur_lang, SALT_DISPLAY_MAP).get(
                s, format_chem_formula(s)
            ),
            help=tr("target_electrolyte_help"),
            key="sidebar_target_salt_select",
            on_change=_on_sidebar_target_salt_change,
        )
        or salt_options[0]
    )
    st.session_state["selected_target_salt"] = selected_target_salt
    return selected_target_salt


def _render_sidebar_demo_additive_inputs() -> Tuple[str, str, float, str]:
    """Render Demo Mode additive selector, reported concentration, and baseline electrolyte inputs."""
    all_additives = get_all_additives()
    additive_pool_names = [str(a["name"]) for a in all_additives]

    cur_sel_name = str(st.session_state.get("selected_additive_name", additive_pool_names[0]))
    cur_sel_idx = additive_pool_names.index(cur_sel_name) if cur_sel_name in additive_pool_names else 0

    sidebar_sel_name = str(
        st.selectbox(
            tr("additive_to_test"),
            additive_pool_names,
            index=cur_sel_idx,
            help=tr("additive_to_test_help"),
        )
        or additive_pool_names[0]
    )
    prev_sb_widget = st.session_state.get("_last_sidebar_additive_widget")
    prev_sb_pool_len = int(st.session_state.get("_last_sidebar_pool_len", 0))
    st.session_state["_last_sidebar_additive_widget"] = sidebar_sel_name
    st.session_state["_last_sidebar_pool_len"] = len(additive_pool_names)
    if prev_sb_widget is None or (
        sidebar_sel_name != prev_sb_widget and len(additive_pool_names) == prev_sb_pool_len
    ):
        selected_additive_name = sidebar_sel_name
    else:
        selected_additive_name = str(st.session_state.get("selected_additive_name") or sidebar_sel_name)
    st.session_state["selected_additive_name"] = selected_additive_name

    matching_additive = next(
        (a for a in all_additives if a["name"] == selected_additive_name),
        all_additives[0],
    )
    selected_smiles = str(matching_additive["smiles"])

    clamped_conc = min(max(float(st.session_state.get("published_conc_input", 15.0)), 0.01), 10000.0)
    if st.session_state.get("sidebar_published_conc_input") != clamped_conc:
        st.session_state["sidebar_published_conc_input"] = clamped_conc
    published_conc_input = float(
        st.number_input(
            tr("reported_conc"),
            min_value=0.01,
            max_value=10000.0,
            step=1.0,
            help=tr("reported_conc_help"),
            key="sidebar_published_conc_input",
            on_change=_on_sidebar_published_conc_change,
        )
    )
    st.session_state["published_conc_input"] = published_conc_input

    cur_parent = str(st.session_state.get("parent_electrolyte_input", "2 M ZnSO₄"))
    if st.session_state.get("sidebar_parent_electrolyte_input") != cur_parent:
        st.session_state["sidebar_parent_electrolyte_input"] = cur_parent
    parent_electrolyte_input = str(
        st.text_input(
            tr("baseline_electrolyte"),
            help=tr("baseline_electrolyte_help"),
            key="sidebar_parent_electrolyte_input",
            on_change=_on_sidebar_parent_electrolyte_change,
        )
    )
    st.session_state["parent_electrolyte_input"] = parent_electrolyte_input
    return selected_additive_name, selected_smiles, published_conc_input, parent_electrolyte_input


def _render_sidebar_custom_objective_profile() -> str:
    """Render Custom Mode BO objective profile selector."""
    obj_profile_labels = {
        "Zn||Zn": tr("bo_obj_zn_zn"),
        "Zn||Cu": tr("bo_obj_zn_cu"),
        "Full Cell": tr("bo_obj_full_cell"),
        "EIS": tr("bo_obj_eis"),
        "LSV": tr("bo_obj_lsv"),
    }
    return str(
        st.selectbox(
            tr("bo_objective_profile"),
            list(_OBJECTIVE_PROFILE_OPTIONS),
            format_func=lambda k: obj_profile_labels.get(k, k),
            help=tr("bo_objective_profile_help"),
            key="bo_objective_profile",
        )
        or "Zn||Zn"
    )


def _render_sidebar_opt_controls(is_demo: bool) -> Tuple[int, int, str, int, int, str]:
    """Render unified DoE & Bayesian Optimization controls across Demo and Custom modes."""
    st.markdown(f"##### **{tr('opt_header')}**")

    if is_demo:
        closed_loop_iterations = int(
            st.slider(
                tr("opt_rounds"),
                min_value=1,
                max_value=4,
                step=1,
                help=tr("opt_rounds_help"),
                key="closed_loop_iterations",
            )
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
    doe_method = str(
        st.selectbox(
            tr("doe_method"),
            list(_DOE_METHOD_OPTIONS),
            format_func=lambda x: doe_labels.get(x, x),
            help=tr("doe_method_help"),
            key="doe_method",
        )
        or "lhs"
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
            )
        )
        al_strategy_code = str(
            st.selectbox(
                tr("al_strategy"),
                list(_AL_STRATEGY_OPTIONS),
                format_func=lambda k: al_strategy_map.get(k, k),
                help=tr("al_strategy_help"),
                key="al_strategy_code",
            )
            or "balanced"
        )
    else:
        bo_batch_size = int(st.session_state.get("bo_batch_size", 2))
        al_strategy_code = str(st.session_state.get("al_strategy_code", "balanced"))
        st.caption(tr("al_disabled_caption"))

    return (
        closed_loop_iterations,
        bo_oracle_seed,
        doe_method,
        num_doe_samples,
        bo_batch_size,
        al_strategy_code,
    )


def _render_sidebar_hardware_controls() -> Tuple[str, float, bool, bool]:
    """Render unified OT-2 rack format, target volume, and feasibility guardrail toggles."""
    st.markdown(f"##### **{tr('bo_constraints_header')}**")
    rack_labels = {"24-vial rack": tr("rack_24"), "96-well plate": tr("rack_96")}
    rack_format = str(
        st.selectbox(
            tr("rack_format"),
            list(_RACK_FORMAT_OPTIONS),
            format_func=lambda x: rack_labels.get(x, x),
            help=tr("rack_format_help"),
            key="rack_format",
            on_change=_on_rack_format_change,
        )
        or "24-vial rack"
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
    return rack_format, total_vol_ul, bo_enforce_stock_balance, bo_enforce_min_pipette


def render_sidebar(*, assets_dir: Optional[Path] = None) -> SidebarContext:
    """Render the unified ZIB MAP sidebar and return its typed `SidebarContext` snapshot."""
    resolved_assets = assets_dir if assets_dir is not None else _DEFAULT_ASSETS_DIR
    with st.sidebar:
        _render_sidebar_logo(resolved_assets)
        cur_lang, app_mode_key, is_demo = _render_sidebar_language_and_mode()
        selected_target_salt = _render_sidebar_target_salt(cur_lang)

        if is_demo:
            (
                selected_additive_name,
                selected_smiles,
                published_conc_input,
                parent_electrolyte_input,
            ) = _render_sidebar_demo_additive_inputs()
            bo_objective_profile = "Zn||Zn"
        else:
            selected_additive_name = str(st.session_state.get("custom_additive_name", ""))
            selected_smiles = str(st.session_state.get("custom_smiles", ""))
            published_conc_input = float(st.session_state.get("published_conc_input", 15.0))
            parent_electrolyte_input = str(st.session_state.get("parent_electrolyte_input", "2 M ZnSO₄"))
            bo_objective_profile = _render_sidebar_custom_objective_profile()

        (
            closed_loop_iterations,
            bo_oracle_seed,
            doe_method,
            num_doe_samples,
            bo_batch_size,
            al_strategy_code,
        ) = _render_sidebar_opt_controls(is_demo)

        (
            rack_format,
            total_vol_ul,
            bo_enforce_stock_balance,
            bo_enforce_min_pipette,
        ) = _render_sidebar_hardware_controls()

        st.markdown("---")
        render_sidebar_credits_card()

    return SidebarContext(
        cur_lang=cur_lang,
        app_mode_key=app_mode_key,
        is_demo=is_demo,
        selected_target_salt=selected_target_salt,
        selected_additive_name=selected_additive_name,
        selected_smiles=selected_smiles,
        published_conc_input=published_conc_input,
        parent_electrolyte_input=parent_electrolyte_input,
        bo_objective_profile=bo_objective_profile,
        closed_loop_iterations=closed_loop_iterations,
        bo_oracle_seed=bo_oracle_seed,
        doe_method=doe_method,
        num_doe_samples=num_doe_samples,
        bo_batch_size=bo_batch_size,
        al_strategy_code=al_strategy_code,
        rack_format=rack_format,
        total_vol_ul=total_vol_ul,
        bo_enforce_stock_balance=bo_enforce_stock_balance,
        bo_enforce_min_pipette=bo_enforce_min_pipette,
    )


__all__ = ["render_sidebar"]
