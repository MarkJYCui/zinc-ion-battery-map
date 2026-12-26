"""Decomposed Step 2 Candidate Chemical Dossier, AI Rationale, Compatibility, and ESOL Guardrail."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
from rdkit import Chem

from discovery.formula_utils import format_chem_formula, format_solubility_conc, get_chemical_formula
from discovery.similarity import (
    assess_electrolyte_compatibility,
    calculate_delaney_esol,
    detect_functional_groups,
    generate_chemoinformatic_rationale,
    is_esol_applicable,
    resolve_compatibility_status_code,
)
from localization import get_text
from models import CandidateMolecule
from ui.deck.candidate_state import (
    TierName,
    apply_candidate_to_session,
    format_tier_option,
    get_tier_candidates,
    remove_candidate_at,
    resolve_tier_dropdown_index,
    seed_tier_dropdown_state,
    session_formulation_defaults,
    sync_tier_selection_state,
)
from ui.helpers import compute_esol_saturation_bounds, escape_html, escape_with_safe_bold, persistent_expander
from ui.i18n import format_fg_label, tr


@dataclass(frozen=True)
class _DossierChemData:
    mol_obj: Any = None
    img: Any = None
    desc: Optional[Dict[str, Any]] = None
    fg_list: Tuple[str, ...] = ()
    cand_formula: str = ""
    esol_val: Optional[float] = None
    theor_sat_mm: Optional[float] = None
    hard_ceiling_mm: Optional[float] = None
    esol_ok: bool = False
    esol_reason: str = ""


_BOTTOM_SELECTOR_META: Dict[TierName, Tuple[str, str, str, str, str, str]] = {
    "tier1": (
        "step2_tier1_bottom_dropdown", "pending_tier1_bottom_choice", "last_bottom_tier1_choice",
        "_tier1_top_changed_this_run", "select_tier1_dropdown_label",
        "help_select_tier1_bottom",
    ),
    "tier2": (
        "step2_tier2_bottom_dropdown", "pending_tier2_bottom_choice", "last_bottom_tier2_choice",
        "_tier2_top_changed_this_run", "select_tier2_dropdown_label",
        "help_select_tier2_bottom",
    ),
}


def _compute_dossier_chem_data(
    cand_name: str, cand_smiles: str, cand_obj: Optional[CandidateMolecule], cur_lang: str = "en",
) -> _DossierChemData:
    cand_formula = get_chemical_formula(cand_smiles, cand_name) if cand_smiles else ""
    default_reason = get_text("esol_reason_valid_smiles", lang=cur_lang)
    if not cand_smiles:
        return _DossierChemData(cand_formula=cand_formula, esol_reason=default_reason)
    mol_obj = Chem.MolFromSmiles(cand_smiles)
    if mol_obj is None:
        st.warning(tr("invalid_smiles_warning"))
        return _DossierChemData(cand_formula=cand_formula, esol_reason=default_reason)

    from ui.components import get_similarity_engine, render_rdkit_mol_image

    img = render_rdkit_mol_image(cand_smiles, width=380, height=200)
    desc = get_similarity_engine().calculate_descriptors(cand_smiles)
    fg_list = tuple(detect_functional_groups(mol_obj))

    if cand_obj and cand_obj.logs is not None and cand_obj.logs > -10:
        raw_esol: Optional[float] = cand_obj.logs
    elif desc and desc.get("logs") is not None:
        raw_esol = float(desc["logs"])
    else:
        raw_esol = calculate_delaney_esol(mol_obj)

    esol_ok, esol_reason = is_esol_applicable(mol_obj, raw_esol, lang=cur_lang)
    theor_sat_mm, hard_ceiling_mm = compute_esol_saturation_bounds(raw_esol, esol_applicable=esol_ok)
    esol_val = float(raw_esol) if (theor_sat_mm is not None and raw_esol is not None) else None
    return _DossierChemData(
        mol_obj, img, desc, fg_list, cand_formula, esol_val, theor_sat_mm, hard_ceiling_mm, esol_ok, esol_reason,
    )


def _render_structure_descriptors(
    cand_name: str, cand_smiles: str, chem: _DossierChemData, cur_lang: str,
) -> None:
    st.markdown(f'<div class="section-title">{escape_html(tr("sec_structure_descriptors"))}</div>', unsafe_allow_html=True)
    if chem.img is not None:
        caption = (
            tr("dossier_chem_formula_caption", name=cand_name, formula=format_chem_formula(chem.cand_formula))
            if chem.cand_formula
            else cand_name
        )
        st.image(chem.img, caption=caption, alt=tr("alt_mol_structure_2d", name=cand_name), width="stretch")
    elif not cand_smiles:
        st.info(f"🧪 **{cand_name}** — {tr('no_structure_provided_notice')}")

    if chem.fg_list:
        fg_badges = "".join(
            f'<span class="badge-tag badge-teal" style="font-size: 0.90rem; font-weight: 600; padding: 4px 10px; margin-right: 6px; margin-bottom: 4px; display: inline-block;">'
            f"{escape_html(format_fg_label(fg, cur_lang))}</span>"
            for fg in chem.fg_list
        )
        st.markdown(
            f'<div style="margin: 6px 0 10px 0; padding: 8px 12px; background: rgba(128, 128, 128, 0.05); border: 1px solid rgba(128, 128, 128, 0.15); border-radius: 6px; font-size: 0.92rem; line-height: 1.5; color: inherit;">'
            f'<div style="font-weight: 700; margin-bottom: 4px; font-size: 0.90rem; text-transform: uppercase; letter-spacing: 0.3px;">{escape_html(tr("functional_groups_label"))}</div>'
            f"<div>{fg_badges}</div></div>",
            unsafe_allow_html=True,
        )

    if not chem.desc:
        return
    d = chem.desc
    tiles = [
        (tr("metric_mw_label"), f"{d['molecular_weight']:.2f}", "g/mol"),
        (tr("metric_clogp_label"), f"{d['logp']:.2f}", ""),
        (tr("metric_rot_bonds_label"), f"{d['rotatable_bonds']}", ""),
        (tr("metric_tpsa_label"), f"{d['tpsa']:.1f}", "Å²"),
        (tr("metric_hbd_label"), f"{d.get('hbd', 0)}", ""),
        (tr("metric_hba_label"), f"{d.get('hba', 0)}", ""),
    ]
    tile_html = "".join(
        f'<div style="background: rgba(128, 128, 128, 0.06); border: 1px solid rgba(128, 128, 128, 0.15); border-radius: 5px; padding: 4px 8px;">'
        f'<div style="font-size: 0.68rem; font-weight: 600; text-transform: uppercase; color: inherit;">{escape_html(lbl)}</div>'
        f'<div style="font-size: 0.85rem; font-weight: 700; color: inherit;">{val}'
        f'{f" <span style=\"font-size: 0.70rem; font-weight: normal;\">{unit}</span>" if unit else ""}</div></div>'
        for lbl, val, unit in tiles
    )
    st.markdown(
        f'<div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 8px;">{tile_html}</div>',
        unsafe_allow_html=True,
    )


def _is_active_tier2_rationale_target(
    cand_name: str, is_tier2: bool, cand_obj: Optional[CandidateMolecule], key_prefix: str,
) -> bool:
    if not (is_tier2 and cand_name) or (cand_obj is not None and cand_obj.is_literature_additive):
        return False
    custom_in = str(st.session_state.get("tab2_custom_additive_name_input", "")).strip().lower()
    t2_names = {c.name.lower() for c in get_tier_candidates("tier2") if not c.is_literature_additive}
    cand_low = cand_name.lower()
    if key_prefix != "tier2":
        active = custom_in or cand_low
        return active in t2_names if active else True
    t1_pool = get_tier_candidates("tier1")
    if custom_in and not t1_pool and custom_in not in t2_names:
        return False
    return cand_low in t2_names


def _render_ai_rationale_card(
    cand_name: str, cand_smiles: str, cand_obj: Optional[CandidateMolecule],
    chem: _DossierChemData, cur_lang: str,
) -> None:
    parent_name = getattr(cand_obj, "parent_scaffold_name", None) if cand_obj else None
    if not parent_name:
        t1_pool = get_tier_candidates("tier1")
        if t1_pool:
            from ui.components import get_similarity_engine

            sim_eng = get_similarity_engine()
            best_t1 = max(
                t1_pool,
                key=lambda t1: float(sim_eng.compute_tanimoto(t1.smiles, cand_smiles) or 0.0)
                if (t1.smiles and cand_smiles)
                else 0.0,
            )
            parent_name = best_t1.name
        else:
            parent_name = tr("fallback_literature_scaffold")

    sim_score = (getattr(cand_obj, "similarity_score", None) if cand_obj else None) or 0.85
    rat = generate_chemoinformatic_rationale(
        cand_name=cand_name, cand_mol=chem.mol_obj, parent_name=parent_name,
        similarity_score=sim_score, logs=chem.esol_val, lang=cur_lang,
    )
    rows = [
        (tr("rationale_parent_anchor_label"), rat["parent_anchor"], "11px"),
        (tr("rationale_functional_motifs_label"), rat["functional_motifs"], "11px"),
        (tr("rationale_physical_hypothesis_label"), rat["physical_hypothesis"], "0px"),
    ]
    rows_html = "".join(
        f'<div style="background: rgba(155, 89, 182, 0.04); border: 1px solid rgba(155, 89, 182, 0.15); border-radius: 6px; padding: 12px 16px; margin-bottom: {mb}; font-size: 0.96rem; line-height: 1.60; color: inherit;">'
        f"• <strong>{escape_html(lbl)}:</strong> {escape_with_safe_bold(body)}</div>"
        for lbl, body, mb in rows
    )
    st.markdown(
        f'<div style="background: rgba(155, 89, 182, 0.06); border: 1px solid rgba(155, 89, 182, 0.28); border-left: 4px solid #9b59b6; border-radius: 7px; padding: 16px 18px; margin-top: 10px; margin-bottom: 8px;">'
        f'<div style="font-size: 1.05rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.3px; color: #8e44ad; margin-bottom: 12px; display: flex; align-items: center; gap: 6px;">'
        f'<span>💡</span> <span>{escape_html(tr("ai_suggestion_rationale_title"))}</span></div>{rows_html}</div>',
        unsafe_allow_html=True,
    )


def _render_compatibility_panel(
    cand_name: str, mol_obj: Any, parent_electrolyte_input: str, cur_lang: str, key_prefix: str,
) -> None:
    st.markdown(f'<div class="section-title">{escape_html(tr("multi_electrolyte_comp"))}</div>', unsafe_allow_html=True)
    _, comp_dict = assess_electrolyte_compatibility(mol_obj, baseline_electrolyte=parent_electrolyte_input, lang=cur_lang)
    st.caption(tr("compat_table_tip"))

    c_salt, c_stat, c_eff, c_mech = tr("salt_system_col"), tr("compat_status_col"), tr("exp_eff_col"), tr("mech_rationale_col")
    comp_rows = [
        {c_salt: format_chem_formula(salt), c_stat: d.status, c_eff: d.expected_effectiveness, c_mech: format_chem_formula(d.notes)}
        for salt, d in comp_dict.items()
    ]
    st.dataframe(
        pd.DataFrame(comp_rows),
        column_config={
            c_salt: st.column_config.TextColumn(c_salt, width="small"),
            c_stat: st.column_config.TextColumn(c_stat, width="medium"),
            c_eff: st.column_config.TextColumn(c_eff, width="small"),
            c_mech: st.column_config.TextColumn(c_mech, width="large", help=tr("compat_mech_cell_help")),
        },
        hide_index=True, width="stretch",
        alt=tr("alt_compat_table", name=cand_name),
        key=f"df_compat_{key_prefix}",
    )

    rationale_exp = persistent_expander(
        f"🔬 {tr('detailed_rationale_expander')}",
        state_key=f"step2_{key_prefix}_detailed_rationale_expander", default_expanded=False,
    )
    if not rationale_exp.open:
        return
    with rationale_exp:
        for salt, d in comp_dict.items():
            s_code = resolve_compatibility_status_code(d)
            badge = (
                "badge-teal"
                if s_code in ("validated", "highly_compatible")
                else ("badge-amber" if s_code == "caution" else "badge-blue")
            )
            st.markdown(
                f'<div style="margin-bottom: 8px; padding: 10px 14px; border-radius: 7px; border: 1px solid rgba(128, 128, 128, 0.2); background: rgba(128, 128, 128, 0.06); color: inherit;">'
                f'<div style="display: flex; align-items: center; margin-bottom: 5px;">'
                f'<strong style="font-size: 0.95rem; margin-right: 8px; color: inherit;">{escape_html(format_chem_formula(salt))}</strong>'
                f'<span class="badge-tag {badge}">{escape_html(d.status)}</span>'
                f'<span class="badge-tag badge-blue" style="margin-left: 4px;">{escape_html(d.expected_effectiveness)}</span></div>'
                f'<div style="font-size: 0.90rem; line-height: 1.50; color: inherit;">{escape_html(format_chem_formula(d.notes))}</div></div>',
                unsafe_allow_html=True,
            )


def _build_esol_tooltip_html(hard_ceiling_mm: Optional[float]) -> str:
    body = tr("esol_callout_body", ceiling=hard_ceiling_mm if hard_ceiling_mm is not None else 0.0)
    if hard_ceiling_mm is None:
        body = body.replace("(0.0 mM)", "(N/A)")
    txt = re.sub(r"</?(?:strong|em|b|i)\b[^>]*>", "", f"{tr('esol_callout_title')} {body}", flags=re.IGNORECASE)
    txt = re.sub(r"(?:<br\s*/?>\s*){2,}", " __ESOL_PARA__ ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<br\s*/?>", " __ESOL_BR__ ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", txt)).strip())
    return (
        escape_html(txt)
        .replace(" __ESOL_PARA__ ", "&#10;&#10;").replace("__ESOL_PARA__", "&#10;&#10;")
        .replace(" __ESOL_BR__ ", "&#10;").replace("__ESOL_BR__", "&#10;")
    )


def _render_bottom_tier_selector(
    tier: TierName, cand_name: str, parent_electrolyte_input: str, cur_lang: str,
) -> None:
    candidates = get_tier_candidates(tier)
    if not candidates:
        return
    widget_key, pending_key, last_key, top_flag, lbl_key, help_key = _BOTTOM_SELECTOR_META[tier]
    is_t1 = tier == "tier1"
    cur_idx = resolve_tier_dropdown_index(tier, candidates, fallback_name=cand_name)
    seed_tier_dropdown_state(widget_key, pending_key, cur_idx, len(candidates))

    u_conc = tr("card_reported_conc_unspecified") if is_t1 else ""
    u_salt = tr("baseline_salt_unspecified") if is_t1 else ""
    bot_choice = st.selectbox(
        f"{'🎯' if is_t1 else '✨'} {tr(lbl_key)}", options=range(len(candidates)),
        format_func=lambda i: format_tier_option(tier, candidates[i], cur_lang=cur_lang, unspec_conc_label=u_conc, unspec_salt_label=u_salt),
        index=None, key=widget_key, help=tr(help_key),
    )
    prev_bot = st.session_state.get(last_key, cur_idx)
    if st.session_state.pop(top_flag, False):
        st.session_state[last_key] = cur_idx
    elif bot_choice is None:
        remove_candidate_at(tier, prev_bot if isinstance(prev_bot, int) else cur_idx, parent_electrolyte_input=parent_electrolyte_input)
    elif bot_choice != prev_bot and last_key in st.session_state:
        picked = candidates[bot_choice]
        sync_tier_selection_state(tier, bot_choice, picked.name, set_pending_top=True, set_pending_bottom=False, set_selected_additive=is_t1)
        s_salt, s_doe, s_n, s_rack, s_vol, s_conc = session_formulation_defaults()
        apply_candidate_to_session(
            picked, s_salt, s_doe, s_n, s_rack, s_vol, s_conc,
            picked.parent_baseline_electrolyte or parent_electrolyte_input,
        )
    else:
        st.session_state[last_key] = bot_choice


def _render_esol_guardrail_section(
    chem: _DossierChemData, *, cand_name: str, is_tier2: bool,
    parent_electrolyte_input: str, cur_lang: str, key_prefix: str,
) -> None:
    st.markdown(
        f'<div class="section-title" style="display: flex; align-items: center; gap: 8px; margin-top: 10px;">'
        f'<span>{escape_html(tr("sec_solubility_protection"))}</span>'
        f'<span title="{_build_esol_tooltip_html(chem.hard_ceiling_mm)}" style="cursor: help; font-size: 0.85rem; font-weight: normal; color: #1f77b4;" aria-label="{escape_html(tr("aria_delaney_esol_explanation"))}">(?)</span></div>',
        unsafe_allow_html=True,
    )
    if not is_tier2 and key_prefix == "tier1":
        _render_bottom_tier_selector("tier1", cand_name, parent_electrolyte_input, cur_lang)
    elif is_tier2 and key_prefix == "tier2":
        _render_bottom_tier_selector("tier2", cand_name, parent_electrolyte_input, cur_lang)

    if chem.esol_ok and chem.esol_val is not None and chem.theor_sat_mm is not None and chem.hard_ceiling_mm is not None:
        metrics: List[Tuple[str, str, str]] = [
            (tr("metric_esol_logs"), f"{chem.esol_val:.2f} LogS", tr("metric_intrinsic_solubility")),
            (tr("metric_theor_sat"), format_solubility_conc(chem.theor_sat_mm), tr("metric_formula_math")),
            (tr("metric_safety_cap_max"), format_solubility_conc(chem.hard_ceiling_mm), tr("metric_calc_safety")),
            (tr("metric_precip_protection"), tr("metric_active_enforced"), tr("metric_deterministic_cap")),
        ]
    else:
        metrics = [
            (tr(k), "N/A", chem.esol_reason)
            for k in ("metric_esol_logs", "metric_theor_sat", "metric_safety_cap_max", "metric_precip_protection")
        ]
    for col, (lbl, val, delta) in zip(st.columns(4), metrics):
        with col:
            st.metric(lbl, val, delta)


def _render_candidate_chemical_dossier(
    cand_name: str,
    cand_smiles: str,
    is_tier2: bool = False,
    cand_obj: Optional[CandidateMolecule] = None,
    parent_electrolyte_input: str = "2 M ZnSO4",
    cur_lang: str = "en",
    key_prefix: str = "cand",
) -> None:
    """Render 2D Structure, compact RDKit descriptors, AI Rationale card, and electrolyte compatibility."""
    if not cand_name and not cand_smiles:
        st.info(tr("custom_mode_step1_empty_notice"))
        return
    chem = _compute_dossier_chem_data(cand_name, cand_smiles, cand_obj, cur_lang=cur_lang)
    col_mol1, col_mol2 = st.columns([1.25, 1.75])
    with col_mol1:
        with st.container(height=880, border=False):
            _render_structure_descriptors(cand_name, cand_smiles, chem, cur_lang)
            if _is_active_tier2_rationale_target(cand_name, is_tier2, cand_obj, key_prefix):
                _render_ai_rationale_card(cand_name, cand_smiles, cand_obj, chem, cur_lang)
    with col_mol2:
        with st.container(height=880, border=False):
            _render_compatibility_panel(cand_name, chem.mol_obj, parent_electrolyte_input, cur_lang, key_prefix)
    _render_esol_guardrail_section(
        chem, cand_name=cand_name, is_tier2=is_tier2,
        parent_electrolyte_input=parent_electrolyte_input, cur_lang=cur_lang, key_prefix=key_prefix,
    )
