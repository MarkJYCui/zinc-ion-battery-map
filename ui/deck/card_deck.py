"""Parameterized Two-Tier Paginated Candidate Card Deck for Step 2."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import streamlit as st

from discovery.formula_utils import format_chem_formula, format_solubility_conc, get_chemical_formula
from discovery.search import clean_scientific_text
from discovery.similarity import is_esol_applicable, localize_candidate_compatibility_note
from localization import get_text
from models import CandidateMolecule
from ui.deck.candidate_state import (
    PAGE_SIZE,
    TierName,
    _load_verified_demo_candidates,
    _resolve_candidate_concentration_mM,
    apply_candidate_to_session,
    format_tier_option,
    get_tier_candidates,
    remove_candidate_at,
    resolve_tier_dropdown_index,
    seed_tier_dropdown_state,
    set_tier_candidates,
    sync_tier_selection_state,
)
from ui.deck.dialogs import _render_edit_additive_popover, _render_upload_popover
from ui.deck.dossier import _render_candidate_chemical_dossier
from ui.helpers import (
    DEFAULT_DOE_SAMPLES,
    compute_esol_saturation_bounds,
    escape_html,
    is_unspecified_text,
    persistent_expander,
)
from ui.i18n import get_candidate_provenance, tr


@dataclass(frozen=True)
class _DeckFormulationParams:
    selected_target_salt: str
    doe_method: str
    num_doe_samples: int
    rack_format: str
    total_vol_ul: float
    published_conc_input: float
    parent_electrolyte_input: str
    is_demo: bool
    cur_lang: str


@dataclass(frozen=True)
class _TopDropdownMeta:
    widget_key: str
    pending_key: str
    last_key: str
    top_flag: str
    label_key: str
    help_key: str


_TOP_DROPDOWN_META: Dict[TierName, _TopDropdownMeta] = {
    "tier1": _TopDropdownMeta(
        "step2_tier1_additive_dropdown", "pending_tier1_choice", "last_tier1_choice",
        "_tier1_top_changed_this_run", "select_tier1_dropdown_label",
        "help_select_tier1_top",
    ),
    "tier2": _TopDropdownMeta(
        "tab2_suggested_additives_dropdown", "pending_tier2_choice", "last_suggested_choice",
        "_tier2_top_changed_this_run", "select_tier2_dropdown_label",
        "help_select_tier2_top",
    ),
}

_UPLOAD_CITATION_RE = re.compile(
    r"^User uploaded additive\.\s*Reported in (\d+) citation\(s\)\.(?:\s*Highly cited chemistry \((\d+)x mentions\)\.)?$",
    re.IGNORECASE,
)


def _localize_tier1_rationale(cand: CandidateMolecule, cur_lang: str) -> str:
    """Dynamically localize known session-cached Tier 1 provenance rationales for `cur_lang`."""
    raw = str(cand.rationale or "").strip()
    if raw.startswith("Extracted from literature paper:"):
        title = raw.split(":", 1)[1].strip() or str(cand.source_paper_title or "")
        return get_text("card_rationale_extracted_paper", lang=cur_lang, title=title)
    if raw.startswith("Extracted from batch literature PDF:"):
        fname = raw.split(":", 1)[1].strip()
        return get_text("card_rationale_extracted_pdf", lang=cur_lang, filename=fname)
    if raw.startswith("Direct literature finding:"):
        has_salt = bool(cand.parent_baseline_electrolyte) and not is_unspecified_text(cand.parent_baseline_electrolyte)
        salt_disp = format_chem_formula(cand.parent_baseline_electrolyte or "") if has_salt else ""
        if cand.reported_concentration is not None and has_salt:
            conc_str = f"{cand.reported_concentration:g} {cand.reported_concentration_unit or 'mM'}"
            return get_text(
                "card_rationale_direct_finding_conc_salt",
                lang=cur_lang, name=cand.name, conc=conc_str, salt=salt_disp,
            )
        if has_salt:
            return get_text("card_rationale_direct_finding_salt", lang=cur_lang, name=cand.name, salt=salt_disp)
        return get_text("card_rationale_direct_finding", lang=cur_lang, name=cand.name)
    m_up = _UPLOAD_CITATION_RE.match(raw)
    if m_up:
        base = get_text("card_rationale_uploaded_citations", lang=cur_lang, count=int(m_up.group(1)))
        if m_up.group(2):
            return f"{base} {get_text('card_rationale_highly_cited', lang=cur_lang, count=int(m_up.group(2)))}"
        return base
    return raw


def _render_pagination_bar(tier: TierName, total_items: int, page_size: int = PAGE_SIZE) -> Tuple[int, int]:
    page_key = f"step2_{tier}_current_page"
    total_pages = max(1, (total_items + page_size - 1) // page_size)
    raw_page = st.session_state.get(page_key, 1)
    curr_page = max(1, min(total_pages, int(raw_page) if isinstance(raw_page, int) else 1))
    if st.session_state.get(page_key) != curr_page and page_key in st.session_state:
        st.session_state[page_key] = curr_page

    start_idx, end_idx = (curr_page - 1) * page_size, min(total_items, curr_page * page_size)
    col_p, col_i, col_n = st.columns([1.2, 2.6, 1.2], vertical_alignment="center")
    with col_p:
        if st.button(f"◀ {tr('pagination_prev')}", key=f"{tier}_prev_page", disabled=(curr_page <= 1), width="stretch"):
            st.session_state[page_key] = curr_page - 1
            st.rerun()
    with col_i:
        info = tr("pagination_page_info", page=curr_page, total_pages=total_pages, start=start_idx + 1, end=end_idx, total_items=total_items)
        st.markdown(f'<div style="text-align: center; font-weight: 600; font-size: 0.90rem; color: inherit; padding: 4px 0;">{escape_html(info)}</div>', unsafe_allow_html=True)
    with col_n:
        if st.button(f"{tr('pagination_next')} ▶", key=f"{tier}_next_page", disabled=(curr_page >= total_pages), width="stretch"):
            st.session_state[page_key] = curr_page + 1
            st.rerun()
    return start_idx, end_idx


def _format_card_esol_html(cand: CandidateMolecule) -> Tuple[str, str]:
    has_esol, _ = is_esol_applicable(cand.smiles, cand.logs)
    sat_mm, cap_mm = compute_esol_saturation_bounds(cand.logs, esol_applicable=has_esol)
    if sat_mm is not None and cap_mm is not None:
        return escape_html(format_solubility_conc(sat_mm)), f'<span style="color: #2ca02c; font-weight: 600;">{escape_html(format_solubility_conc(cap_mm))}</span>'
    return "<em>N/A</em>", "<em>N/A</em>"


def _build_tier1_card_parts(cand: CandidateMolecule, is_active: bool, cur_lang: str, esol_disp: str, safety_disp: str) -> Tuple[str, str, str]:
    _, p_label, p_badge, p_icon = get_candidate_provenance(cand, lang=cur_lang)
    prov_badge = f'<span class="badge-tag {escape_html(p_badge)}">{escape_html(p_icon)} {escape_html(p_label)}</span>'
    active_badge = (
        f'<span class="badge-tag badge-green">✅ {escape_html(tr("card_active_badge"))}</span>'
        if is_active else f'<span class="badge-tag badge-teal">📚 {escape_html(tr("tier_tested_badge"))}</span>'
    )
    conc_disp = (
        f'<span style="font-weight: 600;">{cand.reported_concentration:g} {escape_html(cand.reported_concentration_unit or "mM")}</span>'
        if cand.reported_concentration is not None
        else f'<span class="badge-tag badge-amber">⚠️ {escape_html(tr("card_reported_conc_unspecified"))}</span>'
    )
    base_salt = cand.parent_baseline_electrolyte or ""
    salt_disp = (
        f'<span class="badge-tag badge-amber">⚠️ {escape_html(tr("baseline_salt_unspecified"))}</span>'
        if is_unspecified_text(base_salt)
        else f'<span style="font-weight: 600;">{escape_html(format_chem_formula(base_salt))}</span>'
    )
    raw_m = ", ".join(cand.reported_mechanisms) if cand.reported_mechanisms else (cand.mechanism_summary or "")
    mechs_disp = (
        f'<em>{escape_html(tr("card_mechanism_none_or_unspecified"))}</em>'
        if is_unspecified_text(raw_m) else f"<em>{escape_html(clean_scientific_text(raw_m))}</em>"
    )
    rationale_disp = _localize_tier1_rationale(cand, cur_lang)
    body = (
        f'<div style="font-size: 0.86rem; color: inherit; margin-bottom: 2px;">• <strong>{escape_html(tr("card_reported_conc"))}:</strong> {conc_disp} | <strong>{escape_html(tr("card_baseline_salt"))}:</strong> {salt_disp}</div>'
        f'<div style="font-size: 0.86rem; color: inherit; margin-bottom: 2px;">• <strong>{escape_html(tr("card_delaney_esol"))}:</strong> {esol_disp} | <strong>{escape_html(tr("card_safety_cap"))}:</strong> {safety_disp}</div>'
        f'<div class="candidate-card-clamp" style="font-size: 0.82rem; color: inherit; margin-bottom: 2px;">• <strong>{escape_html(tr("card_mechanisms"))}:</strong> {mechs_disp}</div>'
        f'<div class="candidate-card-clamp" style="font-size: 0.82rem; color: inherit;">• <strong>{escape_html(tr("card_provenance_label"))}:</strong> {prov_badge} — <em>{escape_html(clean_scientific_text(rationale_disp))}</em></div>'
    )
    return ("#2ecc71" if is_active else "#1f77b4"), f"{prov_badge}{active_badge}", body


def _build_tier2_card_parts(
    cand: CandidateMolecule, is_active: bool, cur_lang: str, esol_disp: str, safety_disp: str,
) -> Tuple[str, str, str]:
    badges = (
        f'<span class="badge-tag badge-green">✅ {escape_html(tr("card_active_badge"))}</span>'
        if is_active else f'<span class="badge-tag badge-purple">✨ {escape_html(tr("tier_untested_badge"))}</span>'
    )
    sim = cand.similarity_score if cand.similarity_score is not None else 0.5
    source_lbl = (
        get_text("tier2_source_pubchem", lang=cur_lang)
        if "PubChem" in (cand.similarity_metric or "")
        else get_text("tier2_source_curated", lang=cur_lang)
    )
    compat = localize_candidate_compatibility_note(cand, lang=cur_lang)
    body = (
        f'<div style="font-size: 0.86rem; color: inherit; margin-bottom: 2px;">• <strong>{escape_html(tr("card_tanimoto_similarity"))}:</strong> <span class="badge-tag badge-purple">{sim:.2f}</span> | <strong>{escape_html(tr("card_provenance_label"))}:</strong> <span class="badge-tag badge-blue">{escape_html(source_lbl)}</span></div>'
        f'<div style="font-size: 0.86rem; color: inherit; margin-bottom: 2px;">• <strong>{escape_html(tr("card_delaney_esol"))}:</strong> {esol_disp} | <strong>{escape_html(tr("card_safety_cap"))}:</strong> {safety_disp}</div>'
        f'<div class="candidate-card-clamp" style="font-size: 0.82rem; color: inherit;">• <strong>{escape_html(tr("card_compat"))}:</strong> <em>{escape_html(clean_scientific_text(compat))}</em></div>'
    )
    return ("#2ecc71" if is_active else "#9b59b6"), badges, body


def _build_candidate_card_html(tier: TierName, cand: CandidateMolecule, *, is_active: bool, cur_lang: str) -> str:
    fmt_f = format_chem_formula(cand.chemical_formula or get_chemical_formula(cand.smiles, cand.name))
    f_disp = f' <span style="font-family: monospace; font-size: 0.88rem; color: #1f77b4;">({escape_html(fmt_f)})</span>' if fmt_f else ""
    esol_disp, safety_disp = _format_card_esol_html(cand)
    border, badges, body = (
        _build_tier1_card_parts(cand, is_active, cur_lang, esol_disp, safety_disp)
        if tier == "tier1"
        else _build_tier2_card_parts(cand, is_active, cur_lang, esol_disp, safety_disp)
    )
    return (
        f'<div class="paper-analysis-box candidate-card-deck-box" style="border-left: 4px solid {border};">'
        f'<div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; margin-bottom: 4px;">'
        f'<div class="candidate-card-clamp" style="font-size: 1.0rem; font-weight: 700; color: inherit; min-width: 0; flex: 1 1 auto; overflow-wrap: break-word;">🧪 <strong>{escape_html(cand.name)}</strong>{f_disp}</div>'
        f'<div style="display: flex; gap: 4px; align-items: center; flex-shrink: 0; white-space: nowrap;">{badges}</div>'
        f"</div>{body}</div>"
    )


def _render_candidate_card_grid(tier: TierName, candidates: List[CandidateMolecule], params: _DeckFormulationParams) -> None:
    deck_exp = persistent_expander(
        f"🃏 {tr('view_card_deck_label')} ({len(candidates)} {tr('candidates_label')})",
        state_key=f"step2_{tier}_card_deck_expander", default_expanded=False,
    )
    if not deck_exp.open:
        return
    btn_prefix = "btn_formulate_t1" if tier == "tier1" else "btn_formulate_t2"
    with deck_exp:
        start_idx, end_idx = _render_pagination_bar(tier, len(candidates))
        st.space("small")
        col_grid = st.columns(2)
        cur_active = str(st.session_state.get("selected_additive_name", "")).lower()
        for i, idx in enumerate(range(start_idx, end_idx)):
            cand = candidates[idx]
            with col_grid[i % 2]:
                is_active = bool(cand.name and cur_active and cand.name.lower() == cur_active)
                st.markdown(_build_candidate_card_html(tier, cand, is_active=is_active, cur_lang=params.cur_lang), unsafe_allow_html=True)
                if st.button(
                    f"🧪 {tr('btn_use_this_additive')}: {cand.name}", key=f"{btn_prefix}_{idx}",
                    type="primary" if not is_active else "secondary", width="stretch",
                    help=tr("help_use_this_additive", name=cand.name),
                ):
                    sync_tier_selection_state(tier, idx, cand.name, set_selected_additive=(tier == "tier1"))
                    apply_candidate_to_session(
                        cand, params.selected_target_salt, params.doe_method, params.num_doe_samples,
                        params.rack_format, params.total_vol_ul, params.published_conc_input, params.parent_electrolyte_input,
                    )


def _needs_tier_active_sync(tier: TierName, picked: CandidateMolecule, other_cands: List[CandidateMolecule]) -> bool:
    active_low = str(st.session_state.get("selected_additive_name") or "").strip().lower()
    if tier == "tier2":
        return st.session_state.get("active_step2_tier_tab") == "tier2" and (
            "last_suggested_choice" not in st.session_state or not active_low or active_low != picked.name.strip().lower()
        )
    if st.session_state.get("active_step2_tier_tab", "tier1") != "tier1":
        return False
    sel_t2 = str(st.session_state.get("selected_tier2_name") or "").strip().lower()
    t2_names = {c.name.strip().lower() for c in other_cands if c.name}
    return (
        st.session_state.get("last_tier1_choice") is None
        or not active_low
        or active_low in t2_names
        or bool(sel_t2 and active_low == sel_t2 and picked.name.strip().lower() != sel_t2)
    )


def _sync_top_dropdown_selection(
    tier: TierName, choice: int, cur_idx: int, candidates: List[CandidateMolecule],
    other_cands: List[CandidateMolecule], *, switched_to_this: bool, switched_to_other: bool,
    params: _DeckFormulationParams,
) -> None:
    meta = _TOP_DROPDOWN_META[tier]
    is_t1, picked = (tier == "tier1"), candidates[choice]
    prev = st.session_state.get(meta.last_key) if is_t1 else st.session_state.get(meta.last_key, cur_idx)
    changed = (prev is not None and prev != choice) if is_t1 else (prev != choice and meta.last_key in st.session_state)

    needs_sync = _needs_tier_active_sync(tier, picked, other_cands)
    if switched_to_other or not (changed or switched_to_this or needs_sync):
        st.session_state[meta.last_key] = choice
        st.session_state[f"selected_{tier}_name"] = picked.name
        return

    if changed:
        st.session_state[meta.top_flag] = True
    apply_candidate_to_session(
        picked, params.selected_target_salt, params.doe_method, params.num_doe_samples,
        params.rack_format, params.total_vol_ul,
        15.0 if is_t1 else params.published_conc_input,
        "2 M ZnSO4" if is_t1 else params.parent_electrolyte_input,
        show_toast=False if is_t1 else not (switched_to_this or needs_sync),
        trigger_rerun=(changed or switched_to_this) if is_t1 else True,
        tier=tier, tier_idx=choice, set_pending_top=False, set_pending_bottom=True,
        update_page=(changed or f"step2_{tier}_current_page" not in st.session_state) if is_t1 else True,
        unspecified_salt_fallback="2 M ZnSO4" if is_t1 else None, clear_reminder_modal=not is_t1,
    )


def _render_tier_dropdown(
    tier: TierName, candidates: List[CandidateMolecule], other_cands: List[CandidateMolecule], *,
    switched_to_this: bool, switched_to_other: bool, params: _DeckFormulationParams,
) -> Optional[int]:
    meta = _TOP_DROPDOWN_META[tier]
    is_t1 = tier == "tier1"
    cur_idx = resolve_tier_dropdown_index(tier, candidates)
    seed_tier_dropdown_state(meta.widget_key, meta.pending_key, cur_idx, len(candidates))

    u_conc = tr("card_reported_conc_unspecified") if is_t1 else ""
    u_salt = tr("baseline_salt_unspecified") if is_t1 else ""

    def _draw_select() -> Optional[int]:
        return st.selectbox(
            tr(meta.label_key), range(len(candidates)),
            format_func=lambda i: format_tier_option(tier, candidates[i], cur_lang=params.cur_lang, unspec_conc_label=u_conc, unspec_salt_label=u_salt),
            index=None, key=meta.widget_key, help=tr(meta.help_key),
        )

    cols = st.columns([3.1, 0.95, 0.95], vertical_alignment="bottom") if is_t1 else None
    if cols is not None:
        with cols[0]:
            choice = _draw_select()
    else:
        choice = _draw_select()

    if choice is None:
        raw_prev = st.session_state.get(meta.last_key, cur_idx)
        remove_candidate_at(
            tier, raw_prev if isinstance(raw_prev, int) else cur_idx,
            selected_target_salt=params.selected_target_salt, doe_method=params.doe_method,
            num_doe_samples=params.num_doe_samples, rack_format=params.rack_format,
            total_vol_ul=params.total_vol_ul, published_conc_input=params.published_conc_input,
            parent_electrolyte_input=params.parent_electrolyte_input, is_demo=params.is_demo,
        )
        return None

    _sync_top_dropdown_selection(
        tier, choice, cur_idx, candidates, other_cands,
        switched_to_this=switched_to_this, switched_to_other=switched_to_other, params=params,
    )
    if cols is not None:
        with cols[1]:
            _render_edit_additive_popover(
                candidates, choice, selected_target_salt=params.selected_target_salt,
                doe_method=params.doe_method, num_doe_samples=params.num_doe_samples,
                rack_format=params.rack_format, total_vol_ul=params.total_vol_ul,
            )
        with cols[2]:
            _render_upload_popover(key_suffix="t1", width="stretch")
    return choice


def _render_tier1_empty_state(is_demo: bool) -> None:
    st.session_state.pop("step2_tier1_additive_dropdown", None)
    st.session_state.pop("step2_tier1_bottom_dropdown", None)
    st.info(tr("no_tier1_additives_info"))
    if is_demo:
        demo_btns = [
            (f"⚡ {tr('btn_load_sample_candidates')}", "btn_load_sample_candidates_t1", False),
            (f"💡 {tr('suggested_example_banner')}", "btn_preview_sample_suggestions_t1", True),
        ]
        for col, (lbl, key, preview) in zip(st.columns([1.5, 2.5]), demo_btns):
            with col:
                if st.button(lbl, key=key, width="stretch"):
                    t1_c, t2_c, _ = _load_verified_demo_candidates(include_curated_preview=preview)
                    set_tier_candidates("tier1", t1_c)
                    set_tier_candidates("tier2", t2_c)
                    st.rerun()
    _render_upload_popover(key_suffix="t1_empty", width="content")


def _render_tier_tab(
    tier: TierName, candidates: List[CandidateMolecule], other_cands: List[CandidateMolecule], *,
    switched_to_this: bool, switched_to_other: bool, params: _DeckFormulationParams,
) -> None:
    is_t1 = tier == "tier1"
    if is_t1:
        st.caption(tr("tier1_caption"))
        if not candidates:
            _render_tier1_empty_state(params.is_demo)
            return
    else:
        if st.session_state.get("suggested_source") == "pdf_database":
            st.markdown(f'<div style="font-size: 0.88rem; font-weight: 600; margin: 4px 0 2px 0; color: inherit;">{escape_html(tr("sec_suggested_additives_db"))}</div>', unsafe_allow_html=True)
            st.caption(tr("suggested_additive_notice_db"))
        else:
            st.caption(tr("tier2_caption"))
        if not candidates:
            st.session_state.pop("tab2_suggested_additives_dropdown", None)
            st.session_state.pop("step2_tier2_bottom_dropdown", None)
            st.info(tr("no_tier2_additives_info"))
            st.caption(f"💡 {tr('tier2_guidance_upload_in_tier1')}")
            return

    choice = _render_tier_dropdown(
        tier, candidates, other_cands, switched_to_this=switched_to_this,
        switched_to_other=switched_to_other, params=params,
    )
    if choice is None:
        return

    picked = candidates[choice]
    if is_t1:
        with st.container(key="tier1_exploratory_notice_slot"):
            if picked.reported_concentration is None:
                st.caption(f"💡 {tr('exploratory_anchor_notice', conc=15.0)}")
            else:
                _, _, is_molar, unit_warn = _resolve_candidate_concentration_mM(
                    picked, fallback_conc_mM=10.0, lang=params.cur_lang,
                )
                if not is_molar and unit_warn:
                    st.warning(unit_warn)

    _render_candidate_card_grid(tier, candidates, params)
    _render_candidate_chemical_dossier(
        cand_name=picked.name, cand_smiles=picked.smiles or "", is_tier2=not is_t1,
        cand_obj=picked, parent_electrolyte_input=picked.parent_baseline_electrolyte or params.parent_electrolyte_input,
        cur_lang=params.cur_lang, key_prefix=tier,
    )


def render_two_tier_card_deck(
    selected_target_salt: str,
    doe_method: str = "lhs",
    num_doe_samples: int = DEFAULT_DOE_SAMPLES,
    rack_format: str = "24-vial rack",
    total_vol_ul: float = 2000.0,
    published_conc_input: float = 15.0,
    parent_electrolyte_input: str = "2 M ZnSO4",
    is_demo: bool = False,
    cur_lang: Optional[str] = None,
) -> None:
    """Render Two-Tier Paginated Card Deck in Step 2 separating mined literature additives and AI analogues."""
    resolved_lang = cur_lang or str(st.session_state.get("app_language", "en") or "en")
    tier1_cands, tier2_cands = get_tier_candidates("tier1"), get_tier_candidates("tier2")
    params = _DeckFormulationParams(
        selected_target_salt, doe_method, num_doe_samples, rack_format,
        total_vol_ul, published_conc_input, parent_electrolyte_input, is_demo, resolved_lang,
    )

    st.markdown(f'<div class="section-title">🧪 {escape_html(tr("sec_step2_additive_selection"))}</div>', unsafe_allow_html=True)
    st.caption(tr("sec_step2_additive_selection_desc"))

    t1_lbl, t2_lbl = f"📚 {tr('tier1_title')} ({len(tier1_cands)})", f"✨ {tr('tier2_title')} ({len(tier2_cands)})"
    cur_val, prev_val = st.session_state.get("step2_tier_tabs"), st.session_state.get("_last_step2_tier_tabs_val")
    user_clicked = cur_val in (t1_lbl, t2_lbl) and prev_val in (t1_lbl, t2_lbl) and cur_val != prev_val
    if user_clicked:
        st.session_state["active_step2_tier_tab"] = "tier2" if cur_val == t2_lbl else "tier1"
    else:
        st.session_state["step2_tier_tabs"] = t2_lbl if st.session_state.get("active_step2_tier_tab", "tier1") == "tier2" else t1_lbl

    with st.container(key="step2_two_tier_tabs_container"):
        tier_tabs = st.tabs([t1_lbl, t2_lbl], key="step2_tier_tabs", on_change="rerun")

    st.session_state["_last_step2_tier_tabs_val"] = st.session_state.get("step2_tier_tabs")
    cur_tab = st.session_state.get("active_step2_tier_tab", "tier1")
    switched_t1, switched_t2 = user_clicked and cur_tab == "tier1", user_clicked and cur_tab == "tier2"

    # Both tabs remain mounted simultaneously; heavy grids/drawers stay lazy-gated on `persistent_expander.open`.
    with tier_tabs[0]:
        _render_tier_tab("tier1", tier1_cands, tier2_cands, switched_to_this=switched_t1, switched_to_other=switched_t2, params=params)
    with tier_tabs[1]:
        _render_tier_tab("tier2", tier2_cands, tier1_cands, switched_to_this=switched_t2, switched_to_other=switched_t1, params=params)
