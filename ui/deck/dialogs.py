"""Step 2 modal dialogs and interactive Upload / Edit popovers."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

import streamlit as st
from rdkit import Chem

from discovery.additive_importer import deduplicate_and_resolve_additives, parse_additive_file
from discovery.formula_utils import get_chemical_formula
from discovery.literature_engine import LiteratureDiscoveryEngine
from discovery.pubchem_client import canonicalize_smiles, is_valid_smiles
from discovery.similarity import assess_electrolyte_compatibility, compute_mol_descriptors
from models import CandidateMolecule
from optimization.concentration_anchor import resolve_concentration_to_mM
from ui.deck.candidate_state import (
    _EDIT_UNIT_OPTIONS,
    _apply_modal_merge_choice,
    _condition_key,
    _ensure_candidate_provenance,
    apply_candidate_to_session,
    get_tier_candidates,
    session_formulation_defaults,
    set_tier_candidates,
    sync_tier_selection_state,
)
from ui.helpers import escape_html, is_unspecified_text
from ui.i18n import tr

logger = logging.getLogger(__name__)


def is_formulation_reminder_hidden() -> bool:
    """Return True if user previously opted out via 'Do not show this reminder again'."""
    if st.session_state.get("hide_formulation_reminder", False):
        return True
    try:
        if hasattr(st, "context") and hasattr(st.context, "cookies"):
            if st.context.cookies.get("map_hide_formulation_reminder") == "true":
                st.session_state["hide_formulation_reminder"] = True
                return True
    except (AttributeError, RuntimeError, KeyError) as exc:
        logger.debug("Unable to read reminder cookie from st.context.cookies: %s", exc)
    return False


def _close_reminder_modal(
    merge_choice: Optional[str], dont_show: bool, *, switch_tab: bool = False,
) -> None:
    _apply_modal_merge_choice(merge_choice)
    if dont_show:
        st.session_state["hide_formulation_reminder"] = True
    st.session_state["has_merge_conflict_prompt"] = False
    st.session_state["show_formulation_reminder_modal"] = False
    if switch_tab:
        st.session_state["trigger_switch_to_formulation_tab"] = True


def _render_post_extraction_reminder_dialog(is_demo_mode: bool = True) -> None:
    """Render the post-extraction reminder modal using native `@st.dialog`."""
    del is_demo_mode
    has_conflict = bool(st.session_state.get("has_merge_conflict_prompt"))
    if is_formulation_reminder_hidden() and not has_conflict:
        return

    def _on_dismiss() -> None:
        _close_reminder_modal(None, bool(st.session_state.get("chk_dont_show_formulation_reminder")))

    title = tr("modal_merge_conflict_title") if has_conflict else tr("modal_extraction_complete_title")

    @st.dialog(title=title, width="medium", on_dismiss=_on_dismiss)
    def _dialog_content() -> None:
        dont_show = False
        merge_choice: Optional[str] = None
        if has_conflict:
            prior_t1 = st.session_state.get("_prior_existing_t1_cands", [])
            new_t1 = st.session_state.get("_pending_extracted_t1_cands", [])
            st.info(tr("modal_merge_conflict_notice", existing_count=len(prior_t1), new_count=len(new_t1)))
            merge_choice = st.radio(
                tr("modal_merge_mode_label"),
                options=[tr("upload_mode_append"), tr("upload_mode_replace")],
                index=0, horizontal=True, key="modal_extraction_merge_mode_radio",
            )
            st.space("small")
        else:
            with st.container(key="modal_reminder_body_slot"):
                st.markdown(tr("modal_extraction_complete_body"))
                st.space("small")
            dont_show = st.checkbox(
                tr("modal_dont_show_again"), key="chk_dont_show_formulation_reminder",
                help="Do not show this workflow tip again in this session",
            )
            st.space("small")

        confirm_lbl = tr("modal_btn_confirm_merge") if has_conflict else tr("modal_btn_got_it")
        col_l, col_r = st.columns([1.0, 1.4], vertical_alignment="center")
        with col_l:
            if st.button(confirm_lbl, key="btn_reminder_modal_got_it", width="stretch"):
                _close_reminder_modal(merge_choice, dont_show)
                st.rerun()
        with col_r:
            if st.button(tr("modal_btn_go_formulation"), type="primary", key="btn_reminder_modal_go_formulation", width="stretch"):
                _close_reminder_modal(merge_choice, dont_show, switch_tab=True)
                st.rerun()

    _dialog_content()


def _merge_uploaded_candidates(imported: List[CandidateMolecule], up_mode: str) -> List[CandidateMolecule]:
    if up_mode in ("replace", tr("upload_mode_replace")):
        return list(imported)
    existing = get_tier_candidates("tier1")
    ex_keys: Dict[str, CandidateMolecule] = {_condition_key(c): c for c in existing}
    combined = list(existing)
    for ic in imported:
        ckey = _condition_key(ic)
        if ckey in ex_keys:
            ex_cand = ex_keys[ckey]
            ex_cand.citation_count += getattr(ic, "citation_count", 1)
            if "citation(s)" in ex_cand.rationale:
                ex_cand.rationale = re.sub(
                    r"Reported in \d+ citation\(s\)", f"Reported in {ex_cand.citation_count} citation(s)", ex_cand.rationale,
                )
        else:
            combined.append(ic)
            ex_keys[ckey] = ic
    return combined


def _commit_uploaded_candidates(raw_recs: List[Dict[str, Any]], *, up_mode: str, resolve_pubchem: bool) -> None:
    progress_box = st.empty()
    progress_bar = progress_box.progress(0.0, text=tr("import_progress_init"))

    def _progress_cb(cur: int, total: int, name: str) -> None:
        progress_bar.progress(min(1.0, max(0.0, cur / max(total, 1))), text=tr("import_progress_step", cur=cur, total=total, name=name))

    with st.spinner(tr("import_progress_init")):
        imported, _stats = deduplicate_and_resolve_additives(
            raw_recs, max_limit=5000, resolve_pubchem=resolve_pubchem, progress_callback=_progress_cb,
        )
    progress_box.empty()

    for ic in imported:
        ic.provenance = "uploaded"
    combined_t1 = _merge_uploaded_candidates(imported, up_mode)
    set_tier_candidates("tier1", combined_t1)

    new_t2: List[CandidateMolecule] = []
    try:
        _, new_t2 = LiteratureDiscoveryEngine().generate_two_tier_candidates(combined_t1[:15], use_pubchem=False)
        if new_t2:
            for t2_c in new_t2:
                t2_c.provenance = t2_c.provenance or "curated"
            set_tier_candidates("tier2", new_t2)
    except (ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
        logger.warning("Tier 2 analogue regeneration failed after upload: %s", exc)

    if not imported:
        st.session_state["last_extracted_notice"] = tr("toast_imported_success", count=0)
        st.rerun()
        return

    first_c = imported[0]
    t1_idx = next((i for i, c in enumerate(combined_t1) if c.name.lower() == first_c.name.lower()), 0)
    t2_name = new_t2[0].name if new_t2 else str(st.session_state.get("selected_tier2_name", ""))
    sync_tier_selection_state("tier2", 0, t2_name, set_active_tab=False)

    s_salt, s_doe, s_n, s_rack, s_vol, _ = session_formulation_defaults()
    parent_el = (
        first_c.parent_baseline_electrolyte
        if first_c.parent_baseline_electrolyte and not is_unspecified_text(first_c.parent_baseline_electrolyte)
        else "2 M ZnSO4"
    )
    apply_candidate_to_session(
        first_c, s_salt, s_doe, s_n, s_rack, s_vol, 15.0, parent_el,
        tier="tier1", tier_idx=t1_idx,
    )


def _render_upload_popover(
    key_suffix: str = "t1", width: Literal["stretch", "content"] = "stretch",
) -> None:
    """Render the Standalone Custom Additive List Upload popover with multi-format parsing and templates."""
    from ui.components import cached_generate_template_csv, cached_generate_template_xlsx

    with st.popover(
        f"📤 {tr('btn_upload_additives')}", width=width, key=f"upload_additives_popover_{key_suffix}",
        help="Import up to 5,000 additives from .csv, .tsv, .xlsx, .txt, .json, or .sdf with auto-deduplication",
    ):
        st.markdown(
            f'<div style="font-size: 0.96rem; font-weight: 700; margin-bottom: 2px;">📤 {escape_html(tr("upload_additives_title"))}</div>',
            unsafe_allow_html=True,
        )
        st.caption(tr("upload_additives_desc"))
        st.info(f"⚡ {tr('upload_capacity_notice')}")
        with st.container(border=True):
            st.markdown(tr("upload_format_guidance"))

        col_csv, col_xlsx = st.columns(2)
        with col_csv:
            st.download_button(
                f"📥 {tr('dl_csv_template')}", data=cached_generate_template_csv(),
                file_name="zib_additives_template.csv", mime="text/csv",
                width="stretch", key=f"btn_dl_csv_template_{key_suffix}",
            )
        with col_xlsx:
            st.download_button(
                f"📥 {tr('dl_xlsx_template')}", data=cached_generate_template_xlsx(),
                file_name="zib_additives_template.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch", key=f"btn_dl_xlsx_template_{key_suffix}",
            )

        uploaded = st.file_uploader(
            tr("upload_file_prompt"), type=["csv", "tsv", "xlsx", "txt", "json", "sdf"],
            key=f"uploader_step2_additives_{key_suffix}",
        )
        up_labels = {"append": tr("upload_mode_append"), "replace": tr("upload_mode_replace")}
        up_mode = st.radio(
            "Import Mode", ["append", "replace"], index=0, format_func=lambda x: up_labels.get(x, x),
            horizontal=True, label_visibility="collapsed", key=f"upload_mode_radio_{key_suffix}",
        )
        resolve_pc = st.checkbox(
            tr("resolve_pubchem_checkbox"), value=True, help=tr("resolve_pubchem_help"),
            key=f"chk_resolve_pubchem_upload_{key_suffix}",
        )
        if uploaded is None:
            return
        raw_recs, notices = parse_additive_file(uploaded.getvalue(), uploaded.name)
        for notice in notices:
            st.caption(f"ℹ️ {notice}")
        if not raw_recs:
            st.warning("No valid additive records found. Please ensure the file has an 'Additive Name' column or uses our template.")
            return
        st.success(f"✅ Found {len(raw_recs)} records in file.")
        if st.button(f"🚀 {tr('btn_import_additives')}", type="primary", width="stretch", key=f"btn_commit_upload_additives_{key_suffix}"):
            _commit_uploaded_candidates(raw_recs, up_mode=up_mode, resolve_pubchem=resolve_pc)


def _validate_edit_smiles(raw_smiles: str) -> Tuple[bool, Optional[str], Any]:
    if not raw_smiles:
        return True, None, None
    if not is_valid_smiles(raw_smiles):
        return False, None, None
    can_smi = canonicalize_smiles(raw_smiles)
    mol = Chem.MolFromSmiles(can_smi, sanitize=True) if can_smi else None
    return (False, None, None) if (mol is None or mol.GetNumAtoms() == 0) else (True, can_smi, mol)


def _apply_edit_to_candidate(
    cand: CandidateMolecule, *, edit_name: str, edit_salt: str, edit_conc: float,
    edit_unit: str, raw_smiles: str, can_smi: Optional[str], mol: Any,
    edit_formula: str, edit_mechs: str,
) -> None:
    cand.name = edit_name.strip() or cand.name
    cand.parent_baseline_electrolyte = edit_salt.strip() or "2 M ZnSO4"
    cand.reported_concentration = float(edit_conc)
    cand.reported_concentration_unit = edit_unit
    _ensure_candidate_provenance(cand)

    if raw_smiles and can_smi and mol is not None:
        cand.smiles = can_smi
        desc = compute_mol_descriptors(mol)
        if desc is not None:
            cand.molecular_weight = float(desc["molecular_weight"])
            cand.logp = float(desc["logp"])
            cand.logs = float(desc["logs"]) if desc.get("logs") is not None else None
            cand.tpsa = float(desc["tpsa"])
            cand.hbd, cand.hba, cand.rotatable_bonds = int(desc["hbd"]), int(desc["hba"]), int(desc["rotatable_bonds"])
        cand.electrolyte_compatibility_note, cand.electrolyte_compatibility_breakdown = assess_electrolyte_compatibility(
            mol, baseline_electrolyte=cand.parent_baseline_electrolyte,
        )
    elif not raw_smiles:
        cand.smiles, cand.logs = "", None

    if edit_formula.strip():
        cand.chemical_formula = edit_formula.strip()
    elif cand.smiles:
        cand.chemical_formula = get_chemical_formula(cand.smiles, cand.name)

    mechs = [m.strip() for m in re.split(r"[,;]", edit_mechs) if m.strip()] if edit_mechs.strip() else []
    cand.reported_mechanisms = mechs
    cand.mechanism_summary = ", ".join(mechs) if mechs else "Unspecified / Not reported"


def _render_edit_form_fields(
    cand: CandidateMolecule, idx: int,
) -> Tuple[str, str, float, str, str, str, str]:
    edit_name = st.text_input(tr("edit_additive_name_label"), value=cand.name, key=f"edit_name_in_{idx}")
    cur_salt = cand.parent_baseline_electrolyte or "2 M ZnSO4"
    edit_salt = st.text_input(
        tr("baseline_electrolyte"), value="2 M ZnSO4" if is_unspecified_text(cur_salt) else cur_salt,
        help="e.g. 2 M ZnSO4, 1 M Zn(OTf)2, 3 M Zn(OTf)2, 0.5 M Zn(ClO4)2", key=f"edit_salt_in_{idx}",
    )
    orig_unit = (cand.reported_concentration_unit or "mM").strip() or "mM"
    unit_opts = list(_EDIT_UNIT_OPTIONS)
    if orig_unit not in unit_opts:
        unit_opts.insert(0, orig_unit)
    cur_conc = max(float(cand.reported_concentration), 0.0) if cand.reported_concentration is not None else 15.0

    col_ec, col_eu = st.columns([1.8, 1.0], vertical_alignment="bottom")
    with col_ec:
        conc_lbl = re.sub(r"\(mM\)", f"({orig_unit})", tr("edit_concentration_label")) if orig_unit != "mM" else tr("edit_concentration_label")
        edit_conc = st.number_input(conc_lbl, value=cur_conc, min_value=0.0, max_value=1_000_000.0, step=1.0, key=f"edit_conc_in_{idx}")
    with col_eu:
        edit_unit = st.selectbox("Unit", options=unit_opts, index=unit_opts.index(orig_unit), key=f"edit_unit_in_{idx}")

    mw_val = cand.molecular_weight if (cand.molecular_weight and cand.molecular_weight > 0) else None
    _, _, _, is_molar, warn = resolve_concentration_to_mM(value=edit_conc, unit=edit_unit, smiles=cand.smiles or None, mw=mw_val, fallback_conc_mM=10.0)
    if not is_molar and warn:
        st.warning(warn)

    edit_smiles = st.text_input(tr("edit_smiles_label"), value=cand.smiles or "", key=f"edit_smiles_in_{idx}")
    edit_formula = st.text_input(tr("col_pdf_formula"), value=cand.chemical_formula or "", key=f"edit_formula_in_{idx}")
    cur_mechs = ", ".join(cand.reported_mechanisms) if cand.reported_mechanisms else (cand.mechanism_summary or "")
    edit_mechs = st.text_input(
        tr("edit_mechanisms_label"), value="" if is_unspecified_text(cur_mechs) else cur_mechs,
        placeholder="e.g. Solvation sheath modulation, Dendrite suppression", key=f"edit_mechs_in_{idx}",
    )
    return edit_name, edit_salt, float(edit_conc), edit_unit, edit_smiles, edit_formula, edit_mechs


def _render_edit_additive_popover(
    tier1_candidates: List[CandidateMolecule], t1_choice: int, *,
    selected_target_salt: str, doe_method: str, num_doe_samples: int,
    rack_format: str, total_vol_ul: float,
) -> None:
    """Render the Tier 1 Edit Additive popover with SMILES validation, ESOL gating, and rename retention."""
    picked_cand = tier1_candidates[t1_choice]
    with st.popover(f"✏️ {tr('btn_edit_additive')}", width="stretch"):
        st.markdown(
            f'<div style="font-size: 0.96rem; font-weight: 700; margin-bottom: 2px;">✏️ {escape_html(tr("edit_additive_title"))}</div>',
            unsafe_allow_html=True,
        )
        st.caption(tr("edit_additive_desc"))
        edit_name, edit_salt, edit_conc, edit_unit, edit_smiles, edit_formula, edit_mechs = _render_edit_form_fields(
            picked_cand, t1_choice,
        )
        if not st.button(f"💾 {tr('btn_save_changes')}", key=f"btn_save_edit_{t1_choice}", type="primary", width="stretch"):
            return

        raw_smiles = edit_smiles.strip()
        is_ok, can_smi, mol = _validate_edit_smiles(raw_smiles)
        if not is_ok:
            st.error(tr("invalid_smiles_warning"))
            return

        updated_c = tier1_candidates[t1_choice]
        old_name = updated_c.name
        _apply_edit_to_candidate(
            updated_c, edit_name=edit_name, edit_salt=edit_salt, edit_conc=edit_conc, edit_unit=edit_unit,
            raw_smiles=raw_smiles, can_smi=can_smi, mol=mol, edit_formula=edit_formula, edit_mechs=edit_mechs,
        )
        tier1_candidates[t1_choice] = updated_c
        set_tier_candidates("tier1", tier1_candidates)

        toast_msg = tr(
            "toast_additive_updated", name=updated_c.name,
            salt=updated_c.parent_baseline_electrolyte or "2 M ZnSO4", conc=f"{updated_c.reported_concentration:g}",
        )
        if edit_unit != "mM":
            toast_msg = toast_msg.replace(" mM)", f" {edit_unit})")

        apply_candidate_to_session(
            updated_c, selected_target_salt, doe_method, num_doe_samples, rack_format, total_vol_ul, 15.0,
            updated_c.parent_baseline_electrolyte or "2 M ZnSO4", show_toast=False, trigger_rerun=True,
            tier="tier1", tier_idx=t1_choice, replace_custom_name=old_name,
            unspecified_salt_fallback="2 M ZnSO4", custom_notice=toast_msg, clear_reminder_modal=False,
        )
