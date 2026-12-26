"""Shared typed UI context, badge/banner formatters, pagination, and HTML card renderers.

Consolidates repeated inline HTML/CSS templates and multi-format download blocks across
the Sidebar and Tabs 1–5 while enforcing strict HTML escaping, validated external links
(`rel="noopener noreferrer"`), and theme-adaptive classes defined in `ui/styles.py`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import Any, Literal, Optional, Tuple

import streamlit as st

from discovery.formula_utils import format_chem_formula, get_chemical_formula
from discovery.search import clean_scientific_text
from discovery.similarity import is_esol_applicable
from models import DispensingSchedule, DoEPlan
from ui.helpers import build_safe_doi_url, escape_html, is_unspecified_text, validate_doi
from ui.i18n import tr
from ui.state import (
    cached_dispensing_schedule_json,
    cached_doe_plan_json,
    cached_generate_dispensing_schedule_docx,
    cached_generate_dispensing_schedule_txt,
    cached_generate_dispensing_schedule_xlsx,
    cached_generate_doe_plan_docx,
    cached_generate_doe_plan_txt,
    cached_generate_doe_plan_xlsx,
)

BadgeVariant = Literal["teal", "blue", "amber", "green", "gold", "purple"]

_ABSTRACT_SALT_RE = re.compile(
    r"(\d+(?:\.\d+)?\s*M)?\s*"
    r"(ZnSO4|ZnSO₄|Zn\(OTf\)2|Zn\(OTf\)₂|Zn\(TFSI\)2|Zn\(TFSI\)₂|"
    r"ZnCl2|ZnCl₂|Zn\(ClO4\)2|Zn\(ClO₄\)₂|Zn\(CH3COO\)2|Zn\(CH₃COO\)₂|Zn\(OAc\)2)",
    re.IGNORECASE,
)

# (label, tooltip, viewBox, width, height, ((fill, d), ...))
_SIDEBAR_TECH_PILLS: Tuple[
    Tuple[str, str, str, int, int, Tuple[Tuple[str, str], ...]],
    ...,
] = (
    (
        "RDKit",
        "RDKit Chemoinformatics & Delaney ESOL",
        "0 0 24 24",
        16,
        16,
        (
            (
                "#00A896",
                "M19 19a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V9a2 2 0 0 1 .59-1.41L9 4.17V3a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v1.17l3.41 3.42A2 2 0 0 1 19 9v10zm-9-13.59L6.59 8.83A.5.5 0 0 0 6.41 9.17V19a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1V9.17a.5.5 0 0 0-.18-.34L14 5.41V4h-4v1.41z",
            ),
        ),
    ),
    (
        "OT-2",
        "Opentrons OT-2 Liquid Handling Automation",
        "0 0 24 24",
        16,
        16,
        (
            (
                "#02C39A",
                "M12 2a2 2 0 0 1 2 2v2h4a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4V4a2 2 0 0 1 2-2zm-1 6H6v4h5V8zm7 0h-5v4h5V8zM6 14v4h5v-4H6zm7 0v4h5v-4h-5z",
            ),
        ),
    ),
    (
        "Gemini AI",
        "Google Gemini LLM Literature & PDF Extraction",
        "0 0 24 24",
        16,
        16,
        (
            (
                "#8E75B2",
                "M12 2C12 7.52 16.48 12 22 12C16.48 12 12 16.48 12 22C12 16.48 7.52 12 2 12C7.52 12 12 7.52 12 2Z",
            ),
        ),
    ),
    (
        "PubChem",
        "NCBI PubChem REST PUG Structure & Similarity API",
        "0 0 24 24",
        16,
        16,
        (
            (
                "#2B7BBA",
                "M12 2l8.66 5v10L12 22l-8.66-5V7L12 2zm0 2.31L5.34 8.15v7.7L12 19.69l6.66-3.84v-7.7L12 4.31zm0 2.69a5 5 0 1 1 0 10 5 5 0 0 1 0-10zm0 2a3 3 0 1 0 0 6 3 3 0 0 0 0-6z",
            ),
        ),
    ),
    (
        "Plotly",
        "Plotly Interactive Visualizations",
        "0 0 24 24",
        16,
        16,
        (
            (
                "#636EFA",
                "M3 3v18h18v-2H5V3H3zm4 14h2v-5H7v5zm4 0h2V7h-2v10zm4 0h2v-8h-2v8z",
            ),
        ),
    ),
    (
        "Pydantic v2",
        "Pydantic v2 Schema Validation",
        "0 0 24 24",
        16,
        16,
        (
            (
                "#E92063",
                "M12 1L3 5v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V5l-9-4zm-2 16l-4-4 1.41-1.41L10 14.17l6.59-6.59L18 9l-8 8z",
            ),
        ),
    ),
    (
        "NumPy / Pandas",
        "NumPy & Pandas Electrochemical Signal Processing",
        "0 0 24 24",
        16,
        16,
        (
            (
                "#4DABCF",
                "M4 4h6v6H4V4zm10 0h6v6h-6V4zM4 14h6v6H4v-6zm10 0h6v6h-6v-6z",
            ),
        ),
    ),
    (
        "Streamlit",
        "Streamlit Dashboard Framework",
        "7 4 19 11",
        18,
        11,
        (
            (
                "#FF4B4B",
                "M16.8193 10.7723L13.7268 9.19202L8.35854 6.44935C8.35363 6.44461 8.34383 6.44461 8.33893 6.44461C8.14292 6.35461 7.94201 6.54409 8.01552 6.73356L10.7508 13.4775L10.7513 13.4789C10.7543 13.4856 10.7567 13.4922 10.7597 13.4988C10.8719 13.7504 11.1169 13.9057 11.3835 13.9668C11.406 13.9716 11.4221 13.9759 11.4492 13.9811C11.4761 13.9869 11.5138 13.9948 11.5462 13.9972C11.5515 13.9976 11.5564 13.9976 11.5618 13.9981H11.5658C11.5697 13.9986 11.5736 13.9986 11.5775 13.9991H11.5829C11.5863 13.9995 11.5903 13.9995 11.5937 13.9995H11.6001C11.604 14 11.6079 14 11.6118 14H22.0352C22.0768 14 22.1175 13.9981 22.1567 13.9943C22.1694 13.9929 22.1817 13.9915 22.1939 13.9901C22.1954 13.9896 22.1974 13.9896 22.1988 13.9891C22.2072 13.9882 22.2155 13.9867 22.2238 13.9853C22.2361 13.9839 22.2483 13.9815 22.2606 13.9792C22.2851 13.9739 22.2962 13.9702 22.3295 13.9591C22.3627 13.9481 22.4179 13.9287 22.4525 13.9126C22.487 13.8965 22.511 13.8811 22.5399 13.8636C22.5757 13.8418 22.6097 13.8195 22.6442 13.7945C22.6591 13.7835 22.6693 13.7764 22.68 13.7665L22.6742 13.7632L16.8193 10.7723Z",
            ),
            (
                "#BD1E2C",
                "M25.2891 6.4494H25.2842L19.9139 9.19208L22.8992 13.4899L25.6277 6.73362V6.72414C25.6963 6.52519 25.4856 6.34519 25.2891 6.4494",
            ),
            (
                "#FF7C7C",
                "M17.1055 5.14529C16.9683 4.95155 16.6694 4.95155 16.5371 5.14529L13.7268 9.19205L16.8194 10.7723L22.6801 13.7664C22.7169 13.7316 22.7464 13.6977 22.7776 13.6618C22.8217 13.6092 22.8629 13.5529 22.8991 13.4899L19.9139 9.19205L17.1055 5.14529Z",
            ),
        ),
    ),
)


@dataclass(frozen=True)
class SidebarContext:
    """Typed snapshot of sidebar configuration consumed by dashboard tabs."""

    cur_lang: str
    app_mode_key: str
    is_demo: bool
    selected_target_salt: str
    selected_additive_name: str
    selected_smiles: str
    published_conc_input: float
    parent_electrolyte_input: str
    bo_objective_profile: str
    closed_loop_iterations: int
    bo_oracle_seed: int
    doe_method: str
    num_doe_samples: int
    bo_batch_size: int
    al_strategy_code: str
    rack_format: str
    total_vol_ul: float
    bo_enforce_stock_balance: bool
    bo_enforce_min_pipette: bool


@dataclass(frozen=True)
class PaperCardView:
    """Escaped HTML and derived metadata for rendering a Tab 2 literature paper card."""

    card_html: str
    clean_title: str
    clean_abstract: str
    is_rsc_short: bool
    valid_doi: Optional[str]


_DEMO_GUIDE_CARDS: Tuple[Tuple[str, str, str, str], ...] = (
    ("rgba(31, 119, 180, 0.06)", "#1f77b4", "step2_demo_guide_step1_title", "step2_demo_guide_step1_desc"),
    ("rgba(44, 160, 44, 0.06)", "#2ca02c", "step2_demo_guide_step3_title", "step2_demo_guide_step3_desc"),
    ("rgba(230, 57, 70, 0.06)", "#e63946", "step2_demo_guide_step2_title", "step2_demo_guide_step2_desc"),
    ("rgba(255, 127, 14, 0.06)", "#ff7f0e", "step2_demo_guide_step4_title", "step2_demo_guide_step4_desc"),
)


def render_section_title(
    title: str,
    *,
    icon_prefix: str = "",
    margin_top: Optional[str] = None,
    margin_bottom: Optional[str] = None,
) -> None:
    """Render a standardized `.section-title` header with escaped text."""
    prefix = f"{escape_html(icon_prefix)} " if icon_prefix else ""
    style_parts: list[str] = []
    if margin_top is not None:
        style_parts.append(f"margin-top: {margin_top};")
    if margin_bottom is not None:
        style_parts.append(f"margin-bottom: {margin_bottom};")
    style_attr = f' style="{" ".join(style_parts)}"' if style_parts else ""
    st.markdown(
        f'<div class="section-title"{style_attr}>{prefix}{escape_html(title)}</div>',
        unsafe_allow_html=True,
    )


def render_lit_search_field_label(label: str) -> None:
    """Render a compact aligned label above Tab 2 online literature search controls."""
    st.markdown(
        f"<div class='lit-search-label'>{escape_html(label)}</div>",
        unsafe_allow_html=True,
    )


def render_badge_html(
    text: str,
    variant: BadgeVariant = "teal",
    *,
    title: Optional[str] = None,
    extra_style: Optional[str] = None,
) -> str:
    """Return an escaped `.badge-tag` span string."""
    title_attr = f' title="{escape_html(title)}"' if title else ""
    style_attr = f' style="{extra_style}"' if extra_style else ""
    return f'<span class="badge-tag badge-{variant}"{title_attr}{style_attr}>{escape_html(text)}</span>'


def format_extraction_method_badge(method: Optional[str]) -> str:
    """Return an extraction provenance badge for `'heuristic'` or `'gemini'` methods."""
    normalized = (method or "").strip().lower()
    if normalized == "heuristic":
        return render_badge_html("⚠️ Heuristic Fallback", "amber")
    if normalized == "gemini":
        return render_badge_html("✨ Gemini AI", "green")
    return ""


def format_reported_concentration_html(opt_conc: Any) -> str:
    """Format an extracted additive's reported concentration with safe escaping or amber badge."""
    if opt_conc is not None and getattr(opt_conc, "raw_text", None):
        return escape_html(clean_scientific_text(opt_conc.raw_text))
    if opt_conc is not None and getattr(opt_conc, "value", None) is not None:
        unit = getattr(opt_conc, "unit", None) or "mM"
        return escape_html(f"{opt_conc.value:g} {unit}")
    return render_badge_html(f"⚠️ {tr('card_reported_conc_unspecified')}", "amber")


def format_baseline_salt_html(raw_salt: Optional[str]) -> str:
    """Format an extracted baseline electrolyte salt with chemical subscripts or amber badge."""
    if is_unspecified_text(raw_salt):
        return render_badge_html(f"⚠️ {tr('baseline_salt_unspecified')}", "amber")
    return escape_html(format_chem_formula(str(raw_salt)))


def render_inline_notice_banner(
    html_body: str,
    *,
    variant: Literal["amber", "green"] = "amber",
    font_size: str = "0.86rem",
    padding: str = "8px 12px",
    bold: bool = False,
    margin_bottom: str = "8px",
    bg_alpha: Optional[float] = None,
) -> None:
    """Render a left-accented inline notice banner (used for Gemini status and RSC warnings)."""
    if variant == "green":
        alpha = bg_alpha if bg_alpha is not None else 0.12
        bg_css = f"rgba(46, 204, 113, {alpha})"
        border_color = "#2ecc71"
    else:
        alpha = bg_alpha if bg_alpha is not None else 0.12
        bg_css = f"rgba(241, 196, 15, {alpha})"
        border_color = "#f1c40f"
    weight_css = "font-weight: 600; " if bold else ""
    st.markdown(
        f'<div style="font-size: {font_size}; {weight_css}padding: {padding}; '
        f'background: {bg_css}; border-left: 4px solid {border_color}; '
        f'border-radius: 4px; margin-bottom: {margin_bottom}; color: inherit;">{html_body}</div>',
        unsafe_allow_html=True,
    )


def render_callout_box(
    html_body: str,
    *,
    border_left_color: Optional[str] = None,
    margin_bottom: Optional[str] = None,
) -> None:
    """Render a `.callout-box` container with optional inline border/margin overrides."""
    style_parts = []
    if border_left_color:
        style_parts.append(f"border-left-color: {border_left_color};")
    if margin_bottom:
        style_parts.append(f"margin-bottom: {margin_bottom};")
    style_attr = f' style="{" ".join(style_parts)}"' if style_parts else ""
    st.markdown(f'<div class="callout-box"{style_attr}>{html_body}</div>', unsafe_allow_html=True)


def render_external_link(url: str, label: str, *, icon: str = "🔗") -> None:
    """Render a safe `target="_blank" rel="noopener noreferrer"` external hyperlink."""
    safe_url = escape_html(url)
    safe_label = escape_html(label)
    prefix = f"{escape_html(icon)} " if icon else ""
    st.markdown(
        f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer" '
        f'style="font-size: 0.84rem; text-decoration: none; color: #1e88e5; display: inline-block; margin-bottom: 8px;">'
        f"{prefix}{safe_label} ↗</a>",
        unsafe_allow_html=True,
    )


def render_gemini_status_banner(has_gemini: bool, cur_model: str, *, popover_style: bool = False) -> None:
    """Render shared Gemini online/offline status banner for Tab 2 & settings popover."""
    safe_model = escape_html(cur_model)
    if has_gemini:
        msg = tr(
            "gemini_popover_active_banner" if popover_style else "engine_status_gemini_active",
            model=safe_model,
        )
        render_inline_notice_banner(
            msg,
            variant="green",
            font_size="0.88rem",
            padding="8px 12px" if popover_style else "6px 12px",
            bold=True,
            bg_alpha=0.15 if popover_style else 0.12,
        )
    else:
        msg = tr("gemini_popover_offline_banner" if popover_style else "engine_status_offline_heuristic")
        render_inline_notice_banner(
            msg,
            variant="amber",
            font_size="0.84rem" if popover_style else "0.88rem",
            padding="6px 10px" if popover_style else "6px 12px",
            bold=not popover_style,
            bg_alpha=0.12,
        )


def build_sidebar_credits_html() -> str:
    """Build the data-driven Sidebar Credits & Core Tech Stack card HTML."""
    pill_parts = []
    for label, tooltip, view_box, width, height, paths in _SIDEBAR_TECH_PILLS:
        paths_html = "".join(f'<path fill="{fill}" d="{d}"/>' for fill, d in paths)
        pill_parts.append(
            f'<div class="tech-pill" title="{escape_html(tooltip)}">'
            f'<svg viewBox="{view_box}" width="{width}" height="{height}" '
            f'style="min-width: {width}px; margin-right: 5px;">{paths_html}</svg>'
            f"<span>{escape_html(label)}</span>"
            f"</div>"
        )
    pills_html = "".join(pill_parts)
    return (
        '<div class="sidebar-credits-box">'
        f'<div style="margin-bottom: 5px;"><strong>{escape_html(tr("author_label"))}</strong>: <strong>Mark Cui</strong></div>'
        '<div style="margin-bottom: 6px;">'
        f'<div><strong>{escape_html(tr("partner_label"))}</strong>:</div>'
        '<div style="padding-left: 10px; line-height: 1.45; margin-top: 2px;">'
        "<div>• <strong>Gemini 3.8 Flash</strong></div>"
        "<div>• <strong>Gemini 3.1 Pro</strong></div>"
        "<div>• <strong>Gemini 4 Argon</strong></div>"
        "</div>"
        "</div>"
        f'<div style="margin-bottom: 10px;"><strong>{escape_html(tr("platform_label"))}</strong>: Google Antigravity &amp; VS Code</div>'
        f'<div style="font-weight: 600; margin-bottom: 6px; font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.4px;">'
        f'{escape_html(tr("core_tech_label"))}</div>'
        f'<div class="tech-icon-grid">{pills_html}</div>'
        "</div>"
    )


def render_sidebar_credits_card() -> None:
    """Render the Sidebar Project Credits & Core Technologies card."""
    header_txt = tr("credits_header")
    prefix = "" if header_txt.startswith("👨‍🔬") else "👨‍🔬 "
    st.markdown(
        f'<div class="sidebar-section-title">{prefix}{escape_html(header_txt)}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(build_sidebar_credits_html(), unsafe_allow_html=True)


def render_experiment_setup_banner(
    *,
    additive_name: str,
    published_conc_mM: float,
    parent_electrolyte: str,
    target_salt: str,
    doe_method: str,
    round_info: str,
) -> None:
    """Render the Tab 1 Experiment Setup summary inline alongside the Run button."""
    safe_add = escape_html(additive_name)
    safe_parent = escape_html(format_chem_formula(parent_electrolyte))
    safe_target = escape_html(format_chem_formula(target_salt))
    safe_doe = escape_html(doe_method.upper())
    safe_round = escape_html(round_info)
    st.markdown(
        '<div class="tab1-experiment-setup-info" '
        'style="font-size: 1.0rem; line-height: 1.35; display: flex; align-items: center; '
        'min-height: 44px; margin: 0; padding: 0; color: inherit;">'
        f"<span><strong>Experiment Setup:</strong> {safe_add} ({published_conc_mM:g} mM in {safe_parent}) "
        f"➔ Transferred to <strong>{safe_target}</strong> using {safe_doe} | {safe_round}.</span>"
        "</div>",
        unsafe_allow_html=True,
    )


def build_hero_winner_card_html(
    *,
    sample_id: str,
    vial_id: str,
    round_num: int,
    is_pareto: bool,
    score_disp: str,
    add_conc_disp: str,
    additive_name: str,
    salt_conc_disp: str,
    target_salt: str,
    life_disp: str,
    cyc_disp: str,
    fail_mode: str,
    overpot_disp: str,
) -> str:
    """Build the escaped Tab 1 Top Performer hero metric card HTML."""
    pareto_subtitle_html = (
        f'⭐ <strong>{escape_html(tr("frontier_top"))}</strong>'
        if is_pareto
        else f'<strong>{escape_html(tr("frontier_dominated"))}</strong>'
    )
    score_badge = render_badge_html(
        f"{tr('overall_score')}: {score_disp}",
        "gold",
        extra_style="font-size: 1.0rem; padding: 8px 16px;",
    )
    stats = (
        (tr("optimal_additive_conc"), "teal", add_conc_disp, escape_html(additive_name)),
        (tr("optimal_salt_conc"), "blue", salt_conc_disp, escape_html(format_chem_formula(target_salt))),
        (
            tr("stable_cycling_lifespan"),
            "green",
            life_disp,
            f"{escape_html(cyc_disp)} cycles (Failure: {escape_html(fail_mode)})",
        ),
        (tr("mean_overpotential"), "amber", overpot_disp, escape_html(tr("polarization_note"))),
    )
    stats_html = "".join(
        f'<div><div class="hero-stat-label">{escape_html(lbl)}</div>'
        f'<div class="hero-stat-val-{color}">{escape_html(val)}</div>'
        f'<div class="hero-stat-sub">{sub}</div></div>'
        for lbl, color, val, sub in stats
    )
    return (
        '<div class="metric-card-hero">'
        '<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">'
        "<div>"
        f'<h3 class="hero-card-title">Sample {escape_html(sample_id)} ({escape_html(vial_id)}) — '
        f'{escape_html(tr("top_performer"))}</h3>'
        '<div class="hero-card-subtitle">'
        f"Discovered in <strong>Round {int(round_num)}</strong> • {pareto_subtitle_html} • "
        "Evaluated during stable cycling (before failure)"
        "</div>"
        "</div>"
        f"{score_badge}"
        "</div>"
        f'<div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px;">{stats_html}</div>'
        "</div>"
    )


def render_hero_winner_card(
    *,
    sample_id: str,
    vial_id: str,
    round_num: int,
    is_pareto: bool,
    score_disp: str,
    add_conc_disp: str,
    additive_name: str,
    salt_conc_disp: str,
    target_salt: str,
    life_disp: str,
    cyc_disp: str,
    fail_mode: str,
    overpot_disp: str,
) -> None:
    """Render the Tab 1 Top Performer hero metric card."""
    st.markdown(
        build_hero_winner_card_html(
            sample_id=sample_id,
            vial_id=vial_id,
            round_num=round_num,
            is_pareto=is_pareto,
            score_disp=score_disp,
            add_conc_disp=add_conc_disp,
            additive_name=additive_name,
            salt_conc_disp=salt_conc_disp,
            target_salt=target_salt,
            life_disp=life_disp,
            cyc_disp=cyc_disp,
            fail_mode=fail_mode,
            overpot_disp=overpot_disp,
        ),
        unsafe_allow_html=True,
    )


def render_pagination_bar(
    *,
    current_page: int,
    total_pages: int,
    start_idx: int,
    end_idx: int,
    total_items: int,
    prev_key: str,
    next_key: str,
    state_page_key: str,
) -> None:
    """Render a shared Previous / Page Info / Next pagination bar preserving widget keys."""
    col_prev, col_info, col_next = st.columns([1.2, 2.6, 1.2], vertical_alignment="center")
    with col_prev:
        if st.button(
            f"◀ {tr('pagination_prev')}",
            key=prev_key,
            disabled=(current_page <= 1),
            width="stretch",
        ):
            st.session_state[state_page_key] = current_page - 1
            st.rerun()
    with col_info:
        page_info = tr(
            "pagination_page_info",
            page=current_page,
            total_pages=total_pages,
            start=start_idx + 1,
            end=end_idx,
            total_items=total_items,
        )
        st.markdown(
            '<div style="text-align: center; font-weight: 600; font-size: 0.92rem; color: inherit; padding: 4px 0;">'
            f"{escape_html(page_info)}</div>",
            unsafe_allow_html=True,
        )
    with col_next:
        if st.button(
            f"{tr('pagination_next')} ▶",
            key=next_key,
            disabled=(current_page >= total_pages),
            width="stretch",
        ):
            st.session_state[state_page_key] = current_page + 1
            st.rerun()


def _build_paper_badges_html(
    *,
    is_oa: bool,
    valid_doi: Optional[str],
    safe_doi_url: Optional[str],
    citation_cnt: Any,
    ext_item: Any,
    is_rsc_short: bool,
) -> str:
    oa_badge = (
        render_badge_html(tr("badge_open_access"), "green")
        if is_oa
        else render_badge_html(tr("badge_subscription"), "amber")
    )
    doi_badge = (
        f'<a href="{escape_html(safe_doi_url)}" target="_blank" rel="noopener noreferrer" style="text-decoration: none;">'
        f"{render_badge_html(f'DOI: {valid_doi} ↗', 'teal')}</a>"
        if (valid_doi and safe_doi_url)
        else ""
    )
    cite_badge = render_badge_html(f"Cited by {int(citation_cnt)}", "blue") if citation_cnt is not None else ""
    method_badge = (
        format_extraction_method_badge(getattr(ext_item, "extraction_method", None))
        if ext_item is not None
        else ""
    )
    rsc_badge = (
        render_badge_html(
            f"⚠️ {tr('badge_rsc_partial_abstract')}",
            "amber",
            title=tr("rsc_abstract_notice"),
        )
        if is_rsc_short
        else ""
    )
    return " ".join(b for b in (oa_badge, doi_badge, cite_badge, method_badge, rsc_badge) if b)


def _build_co_additives_html(paper_additives: Sequence[Any]) -> str:
    if len(paper_additives) <= 1:
        return ""
    co_parts = []
    for co_a in paper_additives[1:]:
        co_oc = getattr(co_a, "optimal_concentration", None)
        co_c = ""
        if co_oc is not None and getattr(co_oc, "raw_text", None):
            co_c = f" ({clean_scientific_text(co_oc.raw_text)})"
        elif co_oc is not None and getattr(co_oc, "value", None) is not None:
            co_c = f" ({co_oc.value:g} {getattr(co_oc, 'unit', None) or 'mM'})"
        co_parts.append(escape_html(f"{co_a.name}{co_c}"))
    return (
        '<div style="font-size: 0.84rem; color: inherit; margin-top: 3px;">'
        f'• <strong>Co-Additives ({len(paper_additives) - 1}):</strong> {", ".join(co_parts)}'
        "</div>"
    )


def _build_paper_extraction_block_html(paper_additives: Sequence[Any], clean_abstract: str) -> str:
    ext_item = paper_additives[0] if paper_additives else None
    if ext_item is not None:
        safe_ext_name_html = f"<strong>{escape_html(ext_item.name)}</strong>"
        ext_smiles = getattr(ext_item, "smiles", None) or ""
        ext_formula = (
            format_chem_formula(get_chemical_formula(ext_smiles, ext_item.name))
            if (ext_smiles or ext_item.name)
            else ""
        )
        ext_formula_display = (
            f' <span style="font-family: monospace; font-size: 0.88rem; color: #1f77b4;">'
            f"({escape_html(ext_formula)})</span>"
            if ext_formula
            else ""
        )
        ext_conc_html = format_reported_concentration_html(getattr(ext_item, "optimal_concentration", None))
        bc = getattr(ext_item, "battery_context", None)
        raw_salt = (
            bc.baseline_electrolyte
            if (bc is not None and getattr(bc, "baseline_electrolyte", None))
            else "Unspecified / Not reported"
        )
        ext_salt_html = format_baseline_salt_html(raw_salt)
        ext_mech_raw = clean_scientific_text(
            ", ".join(ext_item.primary_mechanisms) if ext_item.primary_mechanisms else ext_item.mechanism_summary
        )
        ext_mech_html = escape_html(ext_mech_raw or tr("card_mechanism_none_or_unspecified"))
        co_additives_html = _build_co_additives_html(paper_additives)
    else:
        safe_ext_name_html = render_badge_html(f"⚠️ {tr('additive_unspecified_in_abstract')}", "amber")
        ext_formula_display = ""
        ext_conc_html = render_badge_html(f"⚠️ {tr('card_reported_conc_unspecified')}", "amber")
        salt_m = _ABSTRACT_SALT_RE.search(clean_abstract)
        if salt_m:
            conc_prefix = salt_m.group(1) or ""
            ext_salt_html = escape_html(format_chem_formula(f"{conc_prefix} {salt_m.group(2)}".strip()))
        else:
            ext_salt_html = render_badge_html(f"⚠️ {tr('baseline_salt_unspecified')}", "amber")
        ext_mech_html = escape_html(tr("card_mechanism_none_or_unspecified"))
        co_additives_html = ""

    return (
        '<div class="paper-analysis-box" style="margin-top: 6px; padding: 10px 14px;">'
        '<div style="font-size: 0.98rem; font-weight: 700; margin-bottom: 4px; color: inherit;">'
        f'🧪 {escape_html(tr("col_pdf_additive"))}: {safe_ext_name_html}{ext_formula_display}'
        "</div>"
        '<div style="font-size: 0.86rem; color: inherit; margin-bottom: 3px;">'
        f'• <strong>{escape_html(tr("card_reported_conc"))}:</strong> {ext_conc_html} | '
        f'<strong>{escape_html(tr("card_baseline_salt"))}:</strong> {ext_salt_html}'
        "</div>"
        '<div style="font-size: 0.86rem; color: inherit;">'
        f'• <strong>{escape_html(tr("card_mechanism_label"))}:</strong> {ext_mech_html}'
        "</div>"
        f"{co_additives_html}"
        "</div>"
    )


def build_literature_paper_card_view(
    *,
    paper: Any,
    paper_additives: Sequence[Any],
) -> PaperCardView:
    """Build escaped HTML card & derived metadata for a Tab 2 mined literature paper."""
    authors_str = ", ".join(paper.authors) if getattr(paper, "authors", None) else "Unknown Authors"
    venue_str = getattr(paper, "venue", None) or "Peer-Reviewed Academic Publication"
    year_str = str(paper.year) if getattr(paper, "year", None) else "Recent"
    is_oa = bool(getattr(paper, "open_access_pdf_url", None))
    doi_val = getattr(paper, "doi", None) or ""
    valid_doi = validate_doi(doi_val)
    safe_doi_url = build_safe_doi_url(doi_val)
    citation_cnt = getattr(paper, "citation_count", None)

    is_rsc = (
        (valid_doi or "").lower().startswith("10.1039/")
        or "royal society of chemistry" in venue_str.lower()
        or "rsc" in venue_str.lower().split()
    )
    clean_title = (
        clean_scientific_text(getattr(paper, "title", None))
        or str(getattr(paper, "title", None) or "Untitled Paper")
    )
    raw_abstract = getattr(paper, "abstract", None)
    clean_abstract = (
        (clean_scientific_text(raw_abstract) or str(raw_abstract))
        if raw_abstract
        else tr("no_abstract_available")
    )
    is_rsc_short = is_rsc and len(clean_abstract) < 300

    ext_item = paper_additives[0] if paper_additives else None
    badges_html = _build_paper_badges_html(
        is_oa=is_oa,
        valid_doi=valid_doi,
        safe_doi_url=safe_doi_url,
        citation_cnt=citation_cnt,
        ext_item=ext_item,
        is_rsc_short=is_rsc_short,
    )
    extraction_html = _build_paper_extraction_block_html(paper_additives, clean_abstract)
    card_html = (
        '<div class="literature-paper-card">'
        f'<div class="paper-card-title">{escape_html(clean_title)}</div>'
        '<div class="paper-card-meta">'
        f"<strong>{escape_html(authors_str)}</strong> — <em>{escape_html(venue_str)}</em> ({escape_html(year_str)})"
        "</div>"
        f'<div style="margin-bottom: 8px;">{badges_html}</div>'
        f"{extraction_html}"
        "</div>"
    )
    return PaperCardView(
        card_html=card_html,
        clean_title=clean_title,
        clean_abstract=clean_abstract,
        is_rsc_short=is_rsc_short,
        valid_doi=valid_doi,
    )


def _build_suggested_analogue_html(sugg: Any) -> str:
    if sugg is None:
        return ""
    sugg_formula = format_chem_formula(get_chemical_formula(sugg.smiles, sugg.name))
    source_label = "PubChem Live" if "PubChem" in (sugg.similarity_metric or "") else "Curated Database"
    source_badge = render_badge_html(source_label, "teal")
    sugg_esol_ok, _ = is_esol_applicable(sugg.smiles, sugg.logs) if sugg.smiles else (False, "")
    sugg_logs_disp = f"{sugg.logs:.2f}" if (sugg.logs is not None and sugg_esol_ok) else "N/A"
    sim_badge = render_badge_html(f"Tanimoto: {sugg.similarity_score:.2f}", "purple")
    esol_badge = render_badge_html(f"Delaney ESOL LogS: {sugg_logs_disp}", "blue")
    rationale = escape_html(clean_scientific_text(sugg.rationale or ""))
    return (
        '<div style="margin-top: 8px; padding-top: 6px; border-top: 1px dashed rgba(128,128,128,0.3); font-size: 0.88rem;">'
        f'✨ <strong>{escape_html(tr("suggested_analogue_card_label"))}:</strong> '
        f"<strong>{escape_html(sugg.name)}</strong> ({escape_html(sugg_formula)}) {source_badge} "
        f"— {sim_badge} {esol_badge}"
        f'<div style="font-size: 0.80rem; margin-top: 2px;"><em>{rationale}</em></div>'
        "</div>"
    )


def build_batch_pdf_card_html(
    *,
    filename: str,
    additive: Any,
    suggested_analogue: Any,
    summary: str,
) -> str:
    """Build escaped HTML card for a Tab 2 Batch PDF extraction item (with or without additive)."""
    safe_fname = escape_html(filename)
    if additive is None:
        safe_sum = escape_html(summary or tr("no_additive_identified_desc"))
        return (
            '<div class="callout-box" style="border-left-color: #f7b731; margin-bottom: 12px;">'
            '<div style="font-size: 0.95rem; font-weight: 700; color: inherit; margin-bottom: 4px;">'
            f'📄 <em>{safe_fname}</em> ➔ ⚠️ {escape_html(tr("no_additive_identified_title"))}'
            "</div>"
            f'<div style="font-size: 0.85rem; color: inherit;">{safe_sum}</div>'
            "</div>"
        )

    formula = format_chem_formula(get_chemical_formula(additive.smiles or "", additive.name))
    formula_disp = f" ({escape_html(formula)})" if formula else ""
    conc_html = format_reported_concentration_html(getattr(additive, "optimal_concentration", None))
    bc = getattr(additive, "battery_context", None)
    raw_salt = (
        bc.baseline_electrolyte
        if (bc is not None and getattr(bc, "baseline_electrolyte", None))
        else "Unspecified / Not reported"
    )
    salt_html = format_baseline_salt_html(raw_salt)
    mechs_str = format_chem_formula(
        clean_scientific_text(
            ", ".join(additive.primary_mechanisms) if additive.primary_mechanisms else additive.mechanism_summary
        )
        or ""
    )
    evidence = clean_scientific_text(additive.extraction_evidence or additive.mechanism_summary or summary)
    pdf_method_badge = format_extraction_method_badge(getattr(additive, "extraction_method", None))
    sugg_section_html = _build_suggested_analogue_html(suggested_analogue)

    return (
        '<div class="paper-analysis-box">'
        '<div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px;">'
        '<div style="font-size: 1.0rem; font-weight: 700; color: inherit;">'
        f"📄 <em>{safe_fname}</em> ➔ <strong>{escape_html(additive.name)}</strong>{formula_disp}"
        "</div>"
        f'<div>{pdf_method_badge} <span class="badge-tag badge-teal">{salt_html}</span></div>'
        "</div>"
        '<div style="font-size: 0.88rem; color: inherit; margin-bottom: 4px;">'
        f'• <strong>{escape_html(tr("extracted_optimal_conc"))}:</strong> {conc_html} | '
        f'<strong>{escape_html(tr("extracted_baseline_salt"))}:</strong> {salt_html}'
        "</div>"
        '<div style="font-size: 0.88rem; color: inherit; margin-bottom: 6px;">'
        f'• <strong>{escape_html(tr("extracted_mechanisms"))}:</strong> {escape_html(mechs_str)}'
        "</div>"
        f'<div style="font-size: 0.82rem; color: inherit;"><em>{escape_html(evidence)}</em></div>'
        f"{sugg_section_html}"
        "</div>"
    )


def build_demo_guide_grid_html() -> str:
    """Build the 2x2 Demo Mode educational formulation workflow guide HTML."""
    cards_html = "".join(
        f'<div style="background: {bg}; border-left: 3px solid {accent}; padding: 10px 14px; '
        f'border-radius: 4px; height: 100%; box-sizing: border-box;">'
        f'<strong style="color: {accent};">{escape_html(tr(title_key))}</strong><br>'
        f'<span style="font-size: 0.88rem;">{escape_html(tr(desc_key))}</span>'
        "</div>"
        for bg, accent, title_key, desc_key in _DEMO_GUIDE_CARDS
    )
    return (
        f'<p style="font-size: 0.95rem; margin-bottom: 12px;">{escape_html(tr("step2_demo_guide_intro"))}</p>'
        '<div style="display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); '
        'grid-auto-rows: 1fr; gap: 10px 16px; align-items: stretch;">'
        f"{cards_html}"
        "</div>"
    )


def render_demo_guide_grid() -> None:
    """Render the Tab 3 Demo Mode 4-step educational workflow guide."""
    st.markdown(build_demo_guide_grid_html(), unsafe_allow_html=True)


def build_active_formulation_additive_html(
    additive_name: str,
    chem_formula: str,
    smiles: Optional[str],
) -> str:
    """Build the left additive overview column of Tab 3's Active Formulation Context Banner."""
    safe_name = escape_html(additive_name)
    formula_html = (
        f' <span style="font-size: 0.95rem; font-weight: 600;">({escape_html(chem_formula)})</span>'
        if chem_formula
        else ""
    )
    smiles_html = (
        '<div class="active-banner-smiles" style="font-size: 0.82rem; margin-top: 4px; color: inherit; '
        'display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px;">'
        f'<strong style="white-space: nowrap; flex-shrink: 0;">{escape_html(tr("active_smiles_label"))}:</strong> '
        '<code style="font-size: 0.80rem; background: rgba(128, 128, 128, 0.1); padding: 2px 6px; '
        f'border-radius: 4px; word-break: break-all; overflow-wrap: anywhere;">{escape_html(smiles)}</code>'
        "</div>"
        if smiles
        else ""
    )
    return (
        '<div style="padding: 2px 0; min-width: 0;">'
        '<div style="font-size: 1.18rem; font-weight: 700; overflow-wrap: break-word;">'
        f"🧪 <strong>{safe_name}</strong>{formula_html}"
        "</div>"
        f"{smiles_html}"
        "</div>"
    )


def build_active_formulation_transfer_html(
    *,
    parent_electrolyte: str,
    parent_conc_label: str,
    target_electrolyte: str,
    scaling_factor: float,
) -> str:
    """Build the right electrolyte-transfer banner of Tab 3's Active Formulation Context Banner."""
    safe_parent = escape_html(parent_electrolyte)
    safe_conc = escape_html(parent_conc_label)
    safe_target = escape_html(target_electrolyte)
    return (
        '<div class="active-banner-transfer-row" style="display: flex; align-items: center; '
        'justify-content: flex-end; gap: 8px; flex-wrap: nowrap;">'
        '<div class="active-banner-elyte-box active-banner-parent-box" style="width: fit-content; '
        "min-width: 150px; max-width: 240px; background: rgba(31, 119, 180, 0.1); "
        "border: 1px solid rgba(31, 119, 180, 0.3); border-radius: 6px; padding: 8px 12px; "
        "text-align: right; min-height: 52px; display: flex; flex-direction: column; "
        'justify-content: center; box-sizing: border-box;">'
        '<div style="font-size: 0.72rem; text-transform: uppercase; font-weight: 700; white-space: nowrap; '
        f'color: #1f77b4;">{escape_html(tr("parent_electrolyte_label"))}</div>'
        '<div style="font-size: 0.95rem; font-weight: 700; white-space: nowrap; color: #1f77b4;">'
        f'{safe_parent} <span style="font-size: 0.80rem; font-weight: 600; color: #1f77b4;">({safe_conc})</span>'
        "</div>"
        "</div>"
        '<div class="active-banner-arrow" style="font-size: 1.3rem; text-align: center; flex-shrink: 0; '
        'padding: 0 2px; color: #1f77b4; font-weight: bold;">➔</div>'
        '<div class="active-banner-elyte-box active-banner-target-box" style="width: fit-content; '
        "min-width: 150px; max-width: 240px; background: rgba(44, 160, 44, 0.1); "
        "border: 1px solid rgba(44, 160, 44, 0.3); border-radius: 6px; padding: 8px 12px; "
        "text-align: left; min-height: 52px; display: flex; flex-direction: column; "
        'justify-content: center; box-sizing: border-box;">'
        '<div style="font-size: 0.72rem; text-transform: uppercase; font-weight: 700; white-space: nowrap; '
        f'color: #2ca02c;">{escape_html(tr("target_electrolyte_label"))}</div>'
        '<div style="font-size: 0.95rem; font-weight: 700; white-space: nowrap; color: #2ca02c;">'
        f'{safe_target} <span style="font-size: 0.80rem; font-weight: 600; color: #2ca02c;">'
        f"(Factor: {scaling_factor:.2f}x)</span>"
        "</div>"
        "</div>"
        "</div>"
    )


def build_doe_rationale_card_html(
    *,
    method: str,
    anchor_desc_html: str,
    solubility_desc_html: str,
    sampling_desc_html: str,
    salt_desc_html: str,
) -> str:
    """Build Tab 3's 4-pillar DoE rationale card HTML."""
    safe_method_badge = escape_html(method.upper())
    return (
        '<div style="margin-top: 8px; padding: 10px 13px; background: rgba(128, 128, 128, 0.05); '
        'border: 1px solid rgba(128, 128, 128, 0.18); border-radius: 8px; font-size: 0.84rem; '
        'line-height: 1.5; color: inherit;">'
        '<div style="font-weight: 700; font-size: 0.88rem; margin-bottom: 6px; display: flex; '
        'align-items: center; justify-content: space-between;">'
        f'<span>💡 {escape_html(tr("sec_doe_rationale_title"))}</span>'
        '<span class="badge-tag badge-blue" style="font-size: 0.70rem; font-weight: 600; '
        f'text-transform: uppercase;">{safe_method_badge} Design</span>'
        "</div>"
        '<div style="margin-bottom: 5px;">'
        f'<strong>🎯 {escape_html(tr("doe_rationale_anchor_label"))}:</strong> {anchor_desc_html}'
        "</div>"
        '<div style="margin-bottom: 5px;">'
        f'<strong>🛡️ {escape_html(tr("doe_rationale_solubility_label"))}:</strong> {solubility_desc_html}'
        "</div>"
        '<div style="margin-bottom: 5px;">'
        f'<strong>📊 {escape_html(tr("doe_rationale_sampling_label"))} ({safe_method_badge}):</strong> '
        f"{sampling_desc_html}"
        "</div>"
        "<div>"
        f'<strong>⚡ {escape_html(tr("doe_rationale_salt_label"))}:</strong> {salt_desc_html}'
        "</div>"
        "</div>"
    )


def build_tech_file_banner_html(
    *,
    tech_display_name: str,
    file_source: str,
    points_count: int,
    dur_label: str,
    dur_display: str,
) -> str:
    """Build Tab 4's theme-adaptive `.tech-file-banner` metadata strip HTML."""
    return (
        '<div class="tech-file-banner">'
        f'<span style="font-weight: 600; color: #0284c7;">📊 {escape_html(tech_display_name)}</span>'
        '<span class="banner-sep">|</span>'
        f'<span class="banner-text">File: <code class="banner-code">{escape_html(file_source)}</code></span>'
        '<span class="banner-sep">|</span>'
        f'<span class="banner-text">Data Points: <b class="banner-metric">{points_count:,}</b></span>'
        '<span class="banner-sep">|</span>'
        f'<span class="banner-text">{escape_html(dur_label)}: '
        f'<b class="banner-metric">{escape_html(dur_display)}</b></span>'
        "</div>"
    )


def render_tech_file_banner(
    *,
    tech_display_name: str,
    file_source: str,
    points_count: int,
    dur_label: str,
    dur_display: str,
) -> None:
    """Render Tab 4's `.tech-file-banner` metadata strip."""
    st.markdown(
        build_tech_file_banner_html(
            tech_display_name=tech_display_name,
            file_source=file_source,
            points_count=points_count,
            dur_label=dur_label,
            dur_display=dur_display,
        ),
        unsafe_allow_html=True,
    )


def render_stage_metric_card(stage: Literal[1, 2], title: str, desc: str) -> None:
    """Render a Tab 4 symmetric-cell Stage 1 or Stage 2 metric card header."""
    st.markdown(
        f'<div class="metric-card stage{stage}-card" style="margin-bottom: 12px;">'
        f'<h4 class="stage{stage}-title">{escape_html(title)}</h4>'
        f'<p class="stage-desc">{escape_html(desc)}</p>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_download_col_header(title: str) -> None:
    """Render an aligned `.dl-center-col-header` title in Tab 5's 4-column Download Center."""
    st.markdown(
        '<div class="dl-center-col-header" style="min-height: 2.75rem; display: flex; '
        'align-items: flex-end; font-weight: 700; margin-bottom: 6px; line-height: 1.25;">'
        f"{escape_html(title)}</div>",
        unsafe_allow_html=True,
    )


def render_ot2_download_buttons(
    schedule: DispensingSchedule,
    *,
    key_prefix: str,
    compact_help: bool = False,
) -> None:
    """Render the shared 4-format Opentrons OT-2 dispensing schedule download buttons."""
    st.download_button(
        tr("btn_dl_dispensing_xlsx"),
        data=cached_generate_dispensing_schedule_xlsx(schedule),
        file_name="Opentrons_OT2_Robotic_Dispensing_Schedule.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
        key=f"{key_prefix}_btn_dl_dispensing_xlsx",
        help=(
            "Microsoft Excel spreadsheet of Opentrons OT-2 robotic dispensing schedule."
            if compact_help
            else "Formatted Microsoft Excel workbook with well coordinates, liquid volumes, and robotic pipetting parameters."
        ),
    )
    st.download_button(
        tr("btn_dl_dispensing_docx"),
        data=cached_generate_dispensing_schedule_docx(schedule),
        file_name="Opentrons_OT2_Robotic_Dispensing_Schedule.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        width="stretch",
        key=f"{key_prefix}_btn_dl_dispensing_docx",
        help=(
            "Microsoft Word lab protocol for Opentrons OT-2 robot execution."
            if compact_help
            else "Formal Microsoft Word protocol document editable for standard laboratory operation."
        ),
    )
    st.download_button(
        tr("btn_dl_dispensing_txt"),
        data=cached_generate_dispensing_schedule_txt(schedule),
        file_name="Opentrons_OT2_Robotic_Dispensing_Schedule.txt",
        mime="text/plain",
        width="stretch",
        key=f"{key_prefix}_btn_dl_dispensing_txt",
        help=(
            "Plain text robotic dispensing schedule."
            if compact_help
            else "Human-readable plain text protocol format editable in Notepad, Microsoft Word, or any text editor."
        ),
    )
    st.download_button(
        tr("btn_dl_dispensing"),
        data=cached_dispensing_schedule_json(schedule),
        file_name="Opentrons_OT2_Robotic_Dispensing_Schedule.json",
        mime="application/json",
        width="stretch",
        key=f"{key_prefix}_btn_dl_dispensing_json",
        help="Standard JSON file for automated OT-2 robot execution.",
    )


def render_doe_download_buttons(
    plan: DoEPlan,
    *,
    key_prefix: str,
    compact_help: bool = False,
) -> None:
    """Render the shared 4-format Electrolyte Formulation DoE Plan download buttons."""
    st.download_button(
        tr("btn_dl_doe_xlsx"),
        data=cached_generate_doe_plan_xlsx(plan),
        file_name="Electrolyte_Formulation_DoE_Plan.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
        key=f"{key_prefix}_btn_dl_doe_xlsx",
        help=(
            "Microsoft Excel spreadsheet of formulation DoE design points."
            if compact_help
            else "Formatted Microsoft Excel workbook with formulation matrix and concentration parameters."
        ),
    )
    st.download_button(
        tr("btn_dl_doe_docx"),
        data=cached_generate_doe_plan_docx(plan),
        file_name="Electrolyte_Formulation_DoE_Plan.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        width="stretch",
        key=f"{key_prefix}_btn_dl_doe_docx",
        help=(
            "Microsoft Word document of formulation DoE plan."
            if compact_help
            else "Formal Microsoft Word experimental design document with Delaney ESOL limits and scaling rationale."
        ),
    )
    st.download_button(
        tr("btn_dl_doe_txt"),
        data=cached_generate_doe_plan_txt(plan),
        file_name="Electrolyte_Formulation_DoE_Plan.txt",
        mime="text/plain",
        width="stretch",
        key=f"{key_prefix}_btn_dl_doe_txt",
        help=(
            "Plain text formulation DoE plan."
            if compact_help
            else "Human-readable plain text formulation table editable in Notepad, Microsoft Word, or any text editor."
        ),
    )
    st.download_button(
        tr("btn_dl_doe"),
        data=cached_doe_plan_json(plan),
        file_name="Electrolyte_Formulation_DoE_Plan.json",
        mime="application/json",
        width="stretch",
        key=f"{key_prefix}_btn_dl_doe_json",
        help=(
            "Machine JSON data of formulation DoE plan."
            if compact_help
            else "Standard JSON file for optimization algorithms and pipeline reproduction."
        ),
    )


__all__ = [
    "BadgeVariant",
    "PaperCardView",
    "SidebarContext",
    "build_active_formulation_additive_html",
    "build_active_formulation_transfer_html",
    "build_batch_pdf_card_html",
    "build_demo_guide_grid_html",
    "build_doe_rationale_card_html",
    "build_hero_winner_card_html",
    "build_literature_paper_card_view",
    "build_sidebar_credits_html",
    "build_tech_file_banner_html",
    "format_baseline_salt_html",
    "format_extraction_method_badge",
    "format_reported_concentration_html",
    "render_badge_html",
    "render_callout_box",
    "render_demo_guide_grid",
    "render_doe_download_buttons",
    "render_download_col_header",
    "render_experiment_setup_banner",
    "render_external_link",
    "render_gemini_status_banner",
    "render_hero_winner_card",
    "render_inline_notice_banner",
    "render_lit_search_field_label",
    "render_ot2_download_buttons",
    "render_pagination_bar",
    "render_section_title",
    "render_sidebar_credits_card",
    "render_stage_metric_card",
    "render_tech_file_banner",
]
