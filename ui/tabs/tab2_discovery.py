"""Tab 2 (Step 1 Discovery & Solubility Limits) renderer, Gemini popover, and Batch PDF ingestion."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
import hashlib
import io
import logging
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Literal, Optional, Tuple, cast

import pandas as pd
from rdkit import Chem
import streamlit as st

from discovery.extractor import PaperExtractor
from discovery.formula_utils import (
    format_chem_formula,
    get_chemical_formula,
    normalize_condition_key,
)
from discovery.literature_engine import LiteratureDiscoveryEngine
from discovery.search import SemanticScholarClient, clean_scientific_text
from discovery.similarity import CURATED_ZIB_ADDITIVES, compute_mol_descriptors
from export_engine import generate_mined_literature_csv, generate_mined_literature_xlsx
from models import CandidateMolecule, PaperMetadata
from optimization.concentration_anchor import resolve_concentration_to_mM
from ui.components import (
    _merge_candidates_into_session,
    _render_post_extraction_reminder_dialog,
    apply_candidate_to_session,
    is_formulation_reminder_hidden,
)
from ui.helpers import escape_html, is_unspecified_text, persistent_expander
from ui.i18n import tr
from ui.state import _hash_mined_records
from ui.tabs.shared import (
    SidebarContext,
    build_batch_pdf_card_html,
    build_literature_paper_card_view,
    render_external_link,
    render_gemini_status_banner,
    render_inline_notice_banner,
    render_lit_search_field_label,
    render_pagination_bar,
    render_section_title,
)

logger = logging.getLogger(__name__)

_SAMPLE_PDF_PATH = Path(__file__).resolve().parent.parent.parent / "samples" / "sample_zib_paper.pdf"
_DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
_ONLINE_PAGE_SIZE = 10

_LEGACY_GEMINI_MODEL_MIGRATIONS: Dict[str, str] = {
    "gemini-4-argon": "gemini-4-carbon",
    "gemini-3.1-pro": "gemini-4-neon",
    "gemini-3.1-pro-preview": "gemini-4-neon",
    "gemini-3.8-flash": "gemini-helium",
    "gemini-2.5-flash": "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite": "gemini-3.5-flash-lite",
    "gemini-2.5-pro": "gemini-4-neon",
}

_QUICK_SEARCH_CHIPS: Tuple[Tuple[str, str, str], ...] = (
    ("chip_trehalose", "btn_chip_trehalose", "trehalose zinc ion battery electrolyte additive"),
    ("chip_teabr", "btn_chip_teabr", "tetraethylammonium bromide zinc ion battery electrolyte additive"),
    ("chip_sorbitol", "btn_chip_sorbitol", "D-sorbitol zinc ion battery electrolyte additive"),
    ("chip_thiourea", "btn_chip_thiourea", "thiourea zinc ion battery electrolyte additive"),
    ("chip_glucose", "btn_chip_glucose", "glucose zinc ion battery electrolyte additive"),
)


# -----------------------------------------------------------------------------
# Shared Gemini API Key & Model Settings Popover
# -----------------------------------------------------------------------------

def _get_active_gemini_api_key() -> Optional[str]:
    """Return the active Gemini API key, honoring explicit session-level Clear Key."""
    user_key = str(st.session_state.get("gemini_api_key") or "").strip()
    if user_key:
        return user_key
    if st.session_state.get("gemini_key_cleared", False):
        return None
    env_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    return env_key or None


def _migrate_legacy_gemini_model(raw_model: Any) -> str:
    """Auto-migrate deprecated or removed Gemini preset IDs to active equivalents."""
    model_id = str(raw_model or "").strip()
    if not model_id:
        return _DEFAULT_GEMINI_MODEL
    lowered = model_id.lower()
    if lowered in _LEGACY_GEMINI_MODEL_MIGRATIONS:
        return _LEGACY_GEMINI_MODEL_MIGRATIONS[lowered]
    if lowered.startswith("gemini-2.5-pro"):
        return "gemini-4-neon"
    if lowered.startswith("gemini-2.5-"):
        return _DEFAULT_GEMINI_MODEL
    return model_id


def _get_active_gemini_model(ss: Optional[MutableMapping[str, Any]] = None) -> str:
    """Return active Gemini model ID, migrating legacy/deprecated session selections in-place."""
    state_map = ss if ss is not None else cast(MutableMapping[str, Any], st.session_state)
    raw_val = state_map.get("gemini_selected_model")
    if not raw_val:
        return _DEFAULT_GEMINI_MODEL
    migrated = _migrate_legacy_gemini_model(raw_val)
    if migrated != raw_val:
        state_map["gemini_selected_model"] = migrated
    return migrated


def _get_gemini_model_options_map() -> Dict[str, str]:
    """Return localized display label -> verified Gemini API endpoint model ID map."""
    return {
        tr("gemini_model_35_flash_lite"): "gemini-3.5-flash-lite",
        tr("gemini_model_31_flash_lite"): "gemini-3.1-flash-lite",
        tr("gemini_model_helium"): "gemini-helium",
        tr("gemini_model_4_neon"): "gemini-4-neon",
        tr("gemini_model_4_carbon"): "gemini-4-carbon",
        tr("gemini_model_custom_option"): "custom",
    }


def _on_gemini_model_select_change(sel_key: str, custom_key: str) -> None:
    """Sync canonical `gemini_selected_model` when the model preset dropdown changes."""
    options_map = _get_gemini_model_options_map()
    chosen_lbl = str(st.session_state.get(sel_key) or "")
    chosen_id = options_map.get(chosen_lbl, _DEFAULT_GEMINI_MODEL)
    if chosen_id == "custom":
        cust_val = str(st.session_state.get(custom_key) or "").strip()
        if cust_val:
            st.session_state["gemini_selected_model"] = cust_val
        st.session_state["_gemini_custom_mode_active"] = True
    else:
        st.session_state["gemini_selected_model"] = chosen_id
        st.session_state["_gemini_custom_mode_active"] = False


def _on_gemini_custom_model_change(custom_key: str) -> None:
    """Sync canonical `gemini_selected_model` when the custom model ID text input changes."""
    cust_val = str(st.session_state.get(custom_key) or "").strip()
    if cust_val:
        st.session_state["gemini_selected_model"] = cust_val
        st.session_state["_gemini_custom_mode_active"] = True


def _seed_gemini_popover_state(
    scope: str,
    ss: MutableMapping[str, Any],
    options_map: Dict[str, str],
    cur_model: str,
) -> Dict[str, Any]:
    """Derive scope-stable Gemini popover widget keys and seed session state before mount."""
    id_to_label = {v: k for k, v in options_map.items()}
    display_options = list(options_map.keys())
    gemini_key_ver = int(ss.get("gemini_key_version", 0))
    gemini_pop_ver = int(ss.get("gemini_popover_version", 0))

    pop_key = f"{scope}_gemini_popover_{gemini_pop_ver}" if gemini_pop_ver > 0 else f"{scope}_gemini_popover"
    k_key = f"{scope}_gemini_api_key_input_{gemini_key_ver}" if gemini_key_ver > 0 else f"{scope}_gemini_api_key_input"
    model_sel_key = f"{scope}_gemini_model_select_{gemini_key_ver}"
    custom_model_key = f"{scope}_gemini_custom_model_input_{gemini_key_ver}"
    save_btn_key = "btn_save_online_gemini_key" if scope == "online_search" else "btn_save_batch_gemini_key"
    clear_btn_key = "btn_clear_online_gemini_key" if scope == "online_search" else "btn_clear_batch_gemini_key"
    err_state_key = f"_gemini_key_validation_error_{scope}"

    if k_key not in ss:
        ss[k_key] = ss.get("gemini_api_key", "")

    expected_lbl = (
        tr("gemini_model_custom_option")
        if ss.get("_gemini_custom_mode_active")
        else id_to_label.get(cur_model, tr("gemini_model_custom_option"))
    )
    cur_sel_lbl = ss.get(model_sel_key)
    if cur_sel_lbl not in display_options or (
        options_map.get(str(cur_sel_lbl)) != "custom"
        and options_map.get(str(cur_sel_lbl)) != cur_model
    ):
        ss[model_sel_key] = expected_lbl

    if custom_model_key not in ss:
        ss[custom_model_key] = cur_model if cur_model not in options_map.values() else ""

    return {
        "display_options": display_options,
        "gemini_key_ver": gemini_key_ver,
        "gemini_pop_ver": gemini_pop_ver,
        "pop_key": pop_key,
        "k_key": k_key,
        "model_sel_key": model_sel_key,
        "custom_model_key": custom_model_key,
        "save_btn_key": save_btn_key,
        "clear_btn_key": clear_btn_key,
        "err_state_key": err_state_key,
    }


def _handle_gemini_key_save(
    ss: MutableMapping[str, Any],
    entered_key: str,
    err_state_key: str,
    gemini_pop_ver: int,
) -> None:
    """Validate and save (or clear if blank) a session Gemini API key."""
    stripped_k = (entered_key or "").strip()
    if stripped_k:
        if not (stripped_k.startswith("AIzaSy") and len(stripped_k) >= 30):
            ss[err_state_key] = tr("invalid_gemini_key_format_error")
            st.warning(tr("invalid_gemini_key_format_error"))
            return
        ss.pop(err_state_key, None)
        ss["gemini_api_key"] = stripped_k
        ss["gemini_key_cleared"] = False
        ss["gemini_popover_version"] = gemini_pop_ver + 1
        st.toast(tr("key_saved_toast"), icon="🔑")
        st.rerun()
        return

    ss.pop(err_state_key, None)
    ss["gemini_api_key"] = ""
    ss["gemini_key_cleared"] = True
    ss["gemini_popover_version"] = gemini_pop_ver + 1
    st.rerun()


def _handle_gemini_key_clear(
    ss: MutableMapping[str, Any],
    err_state_key: str,
    gemini_key_ver: int,
    gemini_pop_ver: int,
) -> None:
    """Clear the session Gemini API key and suppress environment fallback until re-saved."""
    ss.pop(err_state_key, None)
    ss["gemini_api_key"] = ""
    ss["gemini_key_cleared"] = True
    ss["gemini_key_version"] = gemini_key_ver + 1
    ss["gemini_popover_version"] = gemini_pop_ver + 1
    st.toast(tr("key_cleared_toast"), icon="🗑️")
    st.rerun()


def _render_gemini_settings_popover(scope: str) -> None:
    """Shared Gemini API key & model settings popover for Tab 2 Online Search and Batch PDF."""
    ss: MutableMapping[str, Any] = cast(MutableMapping[str, Any], st.session_state)
    has_gemini = bool(_get_active_gemini_api_key())

    cur_model = _get_active_gemini_model(ss)
    options_map = _get_gemini_model_options_map()
    state = _seed_gemini_popover_state(scope, ss, options_map, cur_model)

    popover_label = (
        f"🔑 {tr('gemini_api_key_label')} (✅ {tr('gemini_badge_active')})"
        if has_gemini
        else f"🔑 {tr('gemini_api_key_label')}"
    )

    with st.popover(
        popover_label,
        width="stretch",
        key=state["pop_key"],
        help=tr("gemini_popover_button_help"),
    ):
        render_gemini_status_banner(has_gemini, cur_model, popover_style=True)
        st.caption(tr("gemini_api_key_help"))
        render_external_link("https://aistudio.google.com/", tr("get_free_gemini_key_link"))

        entered_key = str(
            st.text_input(
                tr("gemini_api_key_label"),
                type="password",
                key=state["k_key"],
                label_visibility="collapsed",
            )
            or ""
        )

        chosen_label = str(
            st.selectbox(
                tr("gemini_model_select_label"),
                options=state["display_options"],
                key=state["model_sel_key"],
                on_change=_on_gemini_model_select_change,
                args=(state["model_sel_key"], state["custom_model_key"]),
            )
            or ""
        )
        if options_map.get(chosen_label, _DEFAULT_GEMINI_MODEL) == "custom":
            st.text_input(
                tr("gemini_model_custom_label"),
                placeholder=tr("gemini_model_custom_placeholder"),
                key=state["custom_model_key"],
                on_change=_on_gemini_custom_model_change,
                args=(state["custom_model_key"],),
            )

        val_err = ss.get(state["err_state_key"])
        if val_err:
            st.warning(str(val_err))

        st.markdown(tr("gemini_quota_card_html"), unsafe_allow_html=True)
        st.caption(f"🔒 {tr('gemini_security_notice')}")

        col_k_save, col_k_clear = st.columns(2)
        with col_k_save:
            if st.button(f"💾 {tr('btn_save_key')}", key=state["save_btn_key"], width="stretch"):
                _handle_gemini_key_save(ss, entered_key, state["err_state_key"], state["gemini_pop_ver"])
        with col_k_clear:
            if st.button(f"🗑️ {tr('btn_clear_key')}", key=state["clear_btn_key"], width="stretch"):
                _handle_gemini_key_clear(
                    ss, state["err_state_key"], state["gemini_key_ver"], state["gemini_pop_ver"]
                )


# -----------------------------------------------------------------------------
# Unified Batch PDF Apply Helpers (CQ1a-05)
# -----------------------------------------------------------------------------

def _compute_batch_pdf_descriptors(
    smiles: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[float], Optional[float]]:
    """Compute RDKit descriptors, MW, and ESOL-gated `logs` (`None` outside domain)."""
    mol_pdf = Chem.MolFromSmiles(smiles, sanitize=True) if smiles else None
    if mol_pdf is not None and mol_pdf.GetNumAtoms() == 0:
        mol_pdf = None
    desc = compute_mol_descriptors(mol_pdf) if mol_pdf is not None else None
    mw_pdf = float(desc["molecular_weight"]) if desc else None
    esol = float(desc["logs"]) if (desc and desc.get("esol_applicable") and desc.get("logs") is not None) else None
    return desc, mw_pdf, esol


def _resolve_batch_pdf_conc_and_salt(
    add: Any,
    *,
    smiles: str,
    mw: Optional[float],
) -> Dict[str, Any]:
    """Resolve Batch PDF additive concentration (preserving wt%/non-molar units) & baseline salt."""
    cur_lang = str(st.session_state.get("app_language", "en") or "en")
    has_rep_conc = bool(add.optimal_concentration and add.optimal_concentration.value is not None)
    unit_warn: Optional[str] = None
    warn_meta: Optional[Dict[str, Any]] = None
    if has_rep_conc:
        ext_conc, pub_raw, pub_unit, is_molar, unit_warn = resolve_concentration_to_mM(
            value=add.optimal_concentration.value,
            unit=add.optimal_concentration.unit,
            smiles=smiles or None,
            mw=mw,
            raw_text=add.optimal_concentration.raw_text,
            fallback_conc_mM=10.0,
            lang=cur_lang,
        )
        if unit_warn:
            warn_meta = {
                "value": add.optimal_concentration.value,
                "unit": add.optimal_concentration.unit,
                "smiles": smiles or None,
                "mw": mw,
                "raw_text": add.optimal_concentration.raw_text,
                "fallback_conc_mM": 10.0,
            }
        rep_conc_val: Optional[float] = float(ext_conc) if is_molar else float(pub_raw)
        rep_conc_unit: Optional[str] = "mM" if is_molar else pub_unit
    else:
        ext_conc, pub_raw, pub_unit, is_molar = 10.0, 10.0, "mM", False
        rep_conc_val, rep_conc_unit = None, None

    raw_salt = (
        add.battery_context.baseline_electrolyte
        if (add.battery_context and add.battery_context.baseline_electrolyte)
        else "Unspecified / Not reported"
    )
    is_unspec = is_unspecified_text(raw_salt)
    ext_salt = "2 M ZnSO4" if is_unspec else format_chem_formula(raw_salt)
    cand_salt_store = "Unspecified / Not reported" if is_unspec else format_chem_formula(raw_salt)
    return {
        "has_rep_conc": has_rep_conc,
        "ext_conc": ext_conc,
        "pub_raw": pub_raw,
        "pub_unit": pub_unit,
        "is_molar": is_molar,
        "unit_warn": unit_warn,
        "warn_meta": warn_meta,
        "rep_conc_val": rep_conc_val,
        "rep_conc_unit": rep_conc_unit,
        "ext_salt": ext_salt,
        "cand_salt_store": cand_salt_store,
    }


def _upsert_batch_pdf_tier1_candidate(
    *,
    ext_name: str,
    ext_smiles: str,
    fname: str,
    desc: Optional[Dict[str, Any]],
    esol: Optional[float],
    parsed: Dict[str, Any],
) -> Tuple[CandidateMolecule, int]:
    """Insert or update a Batch PDF Tier 1 candidate in `mined_literature_additives`."""
    existing_t1: List[CandidateMolecule] = list(st.session_state.get("mined_literature_additives", []))
    found_t1 = next((c for c in existing_t1 if c.name.lower() == ext_name.lower()), None)
    rationale = f"Extracted from batch literature PDF: {fname}"
    if found_t1 is None:
        target_t1 = CandidateMolecule(
            name=ext_name,
            smiles=ext_smiles,
            similarity_score=1.0,
            similarity_metric="Batch PDF Ingestion",
            molecular_weight=desc["molecular_weight"] if desc else 0.0,
            logp=desc["logp"] if desc else 0.0,
            logs=esol,
            tpsa=desc["tpsa"] if desc else 0.0,
            hbd=desc["hbd"] if desc else 0,
            hba=desc["hba"] if desc else 0,
            rotatable_bonds=desc["rotatable_bonds"] if desc else 0,
            reported_concentration=parsed["rep_conc_val"],
            reported_concentration_unit=parsed["rep_conc_unit"],
            parent_baseline_electrolyte=parsed["cand_salt_store"],
            is_literature_additive=True,
            provenance="batch_pdf",
            rationale=rationale,
        )
        existing_t1.insert(0, target_t1)
        st.session_state["mined_literature_additives"] = existing_t1
        return target_t1, 0

    found_t1.similarity_metric = "Batch PDF Ingestion"
    found_t1.provenance = "batch_pdf"
    found_t1.rationale = rationale
    found_t1.reported_concentration = parsed["rep_conc_val"]
    found_t1.reported_concentration_unit = parsed["rep_conc_unit"]
    found_t1.parent_baseline_electrolyte = parsed["cand_salt_store"]
    found_t1.logs = esol
    return found_t1, existing_t1.index(found_t1)


def _commit_batch_pdf_candidate(
    *,
    cand: CandidateMolecule,
    tier: Literal["tier1", "tier2"],
    tier_idx: int,
    parsed: Dict[str, Any],
    selected_target_salt: str,
    doe_method: str,
    num_doe_samples: int,
    bo_oracle_seed: int,
    rack_format: str,
    total_vol_ul: float,
    is_demo: bool,
    show_toast: bool,
    custom_notice: Optional[str] = None,
    esol_none_notice: Optional[str] = None,
) -> None:
    """Shared Batch PDF Apply commit path delegating to `apply_candidate_to_session`."""
    try:
        new_anchor, _, _ = apply_candidate_to_session(
            cand=cand,
            selected_target_salt=selected_target_salt,
            doe_method=doe_method,
            num_doe_samples=num_doe_samples,
            rack_format=rack_format,
            total_vol_ul=total_vol_ul,
            published_conc_input=10.0,
            parent_electrolyte_input=parsed["cand_salt_store"],
            show_toast=show_toast,
            trigger_rerun=False,
            tier=tier,
            tier_idx=tier_idx,
            unspecified_salt_fallback="2 M ZnSO4",
            seed=bo_oracle_seed,
            update_custom=(not is_demo),
            custom_notice=custom_notice,
            clear_reminder_modal=False,
        )
        eff_warn = parsed["unit_warn"] or new_anchor.unit_conversion_warning
        if eff_warn:
            new_anchor.unit_conversion_warning = eff_warn
            new_anchor.published_unit = parsed["pub_unit"]
            new_anchor.published_concentration = float(parsed["pub_raw"])
            st.session_state["unit_conversion_warning"] = eff_warn
            if parsed.get("warn_meta"):
                st.session_state["_unit_conversion_warning_meta"] = parsed["warn_meta"]
            else:
                st.session_state.pop("_unit_conversion_warning_meta", None)
        else:
            st.session_state.pop("unit_conversion_warning", None)
            st.session_state.pop("_unit_conversion_warning_meta", None)
        st.session_state["bridged_additive_name"] = cand.name
        if esol_none_notice and new_anchor.solubility_ceiling_mM is None:
            st.session_state["last_extracted_notice"] = esol_none_notice
    except Exception as sync_exc:
        logger.warning("Batch PDF formulation pipeline sync failed for '%s': %s", cand.name, sync_exc)
        st.error(tr("batch_pdf_sync_failed_error", name=cand.name, error=str(sync_exc)))
        return
    st.rerun()


def _apply_batch_pdf_additive(
    *,
    add: Any,
    fname: str,
    selected_target_salt: str,
    doe_method: str,
    num_doe_samples: int,
    bo_oracle_seed: int,
    rack_format: str,
    total_vol_ul: float,
    is_demo: bool,
) -> None:
    """Apply an extracted Batch PDF additive onto Step 2 via unified `apply_candidate_to_session`."""
    ext_name = str(add.name)
    ext_smiles = str(
        add.smiles
        or next(
            (a["smiles"] for a in CURATED_ZIB_ADDITIVES if a["name"].lower() == ext_name.lower()),
            "",
        )
    )
    desc, mw_pdf, esol = _compute_batch_pdf_descriptors(ext_smiles)
    parsed = _resolve_batch_pdf_conc_and_salt(add, smiles=ext_smiles, mw=mw_pdf)
    target_t1, t1_idx = _upsert_batch_pdf_tier1_candidate(
        ext_name=ext_name,
        ext_smiles=ext_smiles,
        fname=fname,
        desc=desc,
        esol=esol,
        parsed=parsed,
    )

    if parsed["has_rep_conc"] and parsed["is_molar"]:
        toast_conc = f"{parsed['ext_conc']:.1f} mM"
    elif parsed["has_rep_conc"]:
        toast_conc = tr(
            "conc_nonmolar_exploratory",
            val=f"{parsed['pub_raw']:g}",
            unit=parsed["pub_unit"],
            fallback=f"{parsed['ext_conc']:.1f}",
        )
    else:
        toast_conc = tr("conc_assumed_label", val=f"{parsed['ext_conc']:.1f}")
    toast_notice = tr(
        "extraction_success_toast",
        name=ext_name,
        conc=toast_conc,
        parent=format_chem_formula(parsed["ext_salt"]),
    )

    _commit_batch_pdf_candidate(
        cand=target_t1,
        tier="tier1",
        tier_idx=t1_idx,
        parsed=parsed,
        selected_target_salt=selected_target_salt,
        doe_method=doe_method,
        num_doe_samples=num_doe_samples,
        bo_oracle_seed=bo_oracle_seed,
        rack_format=rack_format,
        total_vol_ul=total_vol_ul,
        is_demo=is_demo,
        show_toast=False,
        custom_notice=toast_notice,
    )


def _apply_batch_pdf_suggested(
    *,
    add: Any,
    sugg: CandidateMolecule,
    selected_target_salt: str,
    doe_method: str,
    num_doe_samples: int,
    bo_oracle_seed: int,
    rack_format: str,
    total_vol_ul: float,
    is_demo: bool,
) -> None:
    """Apply a Batch PDF Tier-2 suggested analogue via unified `apply_candidate_to_session`."""
    mw_s = sugg.molecular_weight if (sugg.molecular_weight and sugg.molecular_weight > 0) else None
    parsed = _resolve_batch_pdf_conc_and_salt(add, smiles=sugg.smiles or "", mw=mw_s)

    sugg.provenance = sugg.provenance or "curated"
    existing_t2: List[CandidateMolecule] = list(st.session_state.get("ai_suggested_additives", []))
    found_t2 = next((c for c in existing_t2 if c.name.lower() == sugg.name.lower()), None)
    if found_t2 is None:
        existing_t2.insert(0, sugg)
        st.session_state["ai_suggested_additives"] = existing_t2
        st.session_state["suggested_candidates"] = existing_t2
        t2_idx = 0
    else:
        t2_idx = existing_t2.index(found_t2)

    cand_for_apply = sugg.model_copy(
        update={
            "reported_concentration": parsed["rep_conc_val"],
            "reported_concentration_unit": parsed["rep_conc_unit"],
            "parent_baseline_electrolyte": parsed["cand_salt_store"],
        }
    )
    _commit_batch_pdf_candidate(
        cand=cand_for_apply,
        tier="tier2",
        tier_idx=t2_idx,
        parsed=parsed,
        selected_target_salt=selected_target_salt,
        doe_method=doe_method,
        num_doe_samples=num_doe_samples,
        bo_oracle_seed=bo_oracle_seed,
        rack_format=rack_format,
        total_vol_ul=total_vol_ul,
        is_demo=is_demo,
        show_toast=True,
        esol_none_notice=tr("suggested_additive_applied_esol_outside", name=sugg.name),
    )


# -----------------------------------------------------------------------------
# Shared Content-Hash Export Cache & Dataset Reset Helpers
# -----------------------------------------------------------------------------

def _get_cached_mined_exports(
    records: List[Dict[str, Any]],
    *,
    hash_key: str,
    csv_key: str,
    xlsx_key: str,
) -> Tuple[str, bytes]:
    cur_hash = _hash_mined_records(records)
    if (
        st.session_state.get(hash_key) == cur_hash
        and csv_key in st.session_state
        and xlsx_key in st.session_state
    ):
        return str(st.session_state[csv_key]), bytes(st.session_state[xlsx_key])

    csv_data = generate_mined_literature_csv(records)
    xlsx_bytes = generate_mined_literature_xlsx(records)
    st.session_state[csv_key] = csv_data
    st.session_state[xlsx_key] = xlsx_bytes
    st.session_state[hash_key] = cur_hash
    return csv_data, xlsx_bytes


def _reset_online_literature_dataset() -> None:
    st.session_state["literature_search_results"] = []
    st.session_state["literature_mined_records"] = []
    st.session_state["lit_search_offset"] = 0
    st.session_state["paper_search_offset"] = 0
    st.session_state.pop("literature_last_search_warning", None)
    st.session_state.pop("literature_last_extraction_warning", None)
    st.session_state.pop("cached_mined_lit_hash", None)
    st.toast(tr("mining_dataset_reset_toast"), icon="🗑️")
    st.rerun()


# -----------------------------------------------------------------------------
# Sub-Tab 1: Online Academic Literature Search
# -----------------------------------------------------------------------------

def _apply_quick_search_chip(query_str: str) -> None:
    st.session_state["literature_search_query"] = query_str
    st.session_state["lit_search_query_input"] = query_str
    st.session_state["trigger_literature_search"] = True
    st.session_state["lit_search_current_page"] = 1


def _render_quick_search_chips() -> None:
    st.markdown(
        '<div style="font-size: 0.88rem; font-weight: 600; margin: 8px 0 4px 0; color: inherit;">'
        f'💡 {escape_html(tr("quick_search_chips_label"))}</div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(len(_QUICK_SEARCH_CHIPS))
    for col, (lbl_key, btn_key, query_str) in zip(cols, _QUICK_SEARCH_CHIPS):
        with col:
            st.button(
                tr(lbl_key),
                key=btn_key,
                width="stretch",
                on_click=_apply_quick_search_chip,
                args=(query_str,),
            )


def _render_online_search_controls(is_demo: bool) -> Tuple[str, bool, str, int, bool]:
    """Render Online Literature Search form, sort/limit controls, Gemini popover, and Demo chips."""
    render_section_title(tr("sec_literature_search_title"), icon_prefix="📚")
    st.caption(tr("sec_literature_search_desc"))
    st.info(tr("online_search_opt_notice"))

    cur_active_gemini_model = _get_active_gemini_model()
    render_gemini_status_banner(bool(_get_active_gemini_api_key()), cur_active_gemini_model)

    if "lit_search_append_checkbox" not in st.session_state:
        st.session_state["lit_search_append_checkbox"] = bool(
            st.session_state.get("lit_search_append_mode", False)
        )
    with st.container(key="lit_search_label_row"):
        col_lbl_kw, col_lbl_append, _ = st.columns([0.65, 3.15, 1.15], vertical_alignment="center")
        with col_lbl_kw:
            render_lit_search_field_label(tr("search_literature_label"))
        with col_lbl_append:
            append_mode_active = bool(
                st.checkbox(
                    tr("append_to_dataset_label"),
                    key="lit_search_append_checkbox",
                    help=tr("append_to_dataset_help"),
                )
            )
            st.session_state["lit_search_append_mode"] = append_mode_active

    if "lit_search_query_input" not in st.session_state:
        st.session_state["lit_search_query_input"] = str(
            st.session_state.get("literature_search_query", "")
        )
    with st.form("lit_search_form", border=False):
        col_search_box, col_btn = st.columns([3.80, 1.15], vertical_alignment="center")
        with col_search_box:
            search_query_input = str(
                st.text_input(
                    tr("search_literature_label"),
                    placeholder=tr("search_literature_placeholder"),
                    key="lit_search_query_input",
                    label_visibility="collapsed",
                )
                or ""
            )
        with col_btn:
            search_clicked = bool(
                st.form_submit_button(
                    f"🔍 {tr('btn_search_literature')}",
                    type="primary",
                    width="stretch",
                    key="lit_search_submit_btn",
                )
            )

    with st.container(key="lit_search_options_label_row"):
        col_lbl_sort, col_lbl_limit, _ = st.columns([1.0, 1.15, 1.55], vertical_alignment="center")
        with col_lbl_sort:
            render_lit_search_field_label(tr("search_sort_label"))
        with col_lbl_limit:
            render_lit_search_field_label(tr("search_limit_label"))

    col_sort, col_limit, col_gemini = st.columns([1.0, 1.15, 1.55], vertical_alignment="center")
    with col_sort:
        sort_opts = ["relevance", "date", "citations"]
        sort_lbls = {
            "relevance": tr("sort_relevance"),
            "date": tr("sort_date"),
            "citations": tr("sort_citations"),
        }
        if st.session_state.get("lit_search_sort_select") not in sort_opts:
            st.session_state["lit_search_sort_select"] = "relevance"
        search_sort = str(
            st.selectbox(
                tr("search_sort_label"),
                options=sort_opts,
                format_func=lambda s: sort_lbls.get(s, s),
                key="lit_search_sort_select",
                label_visibility="collapsed",
            )
            or "relevance"
        )
    with col_limit:
        search_depth_options = [25, 50, 100, 150]
        depth_labels = {
            25: tr("depth_tier_25"),
            50: tr("depth_tier_50"),
            100: tr("depth_tier_100"),
            150: tr("depth_tier_150"),
        }
        if st.session_state.get("lit_search_limit_select") not in search_depth_options:
            st.session_state["lit_search_limit_select"] = 25
        raw_limit = st.selectbox(
            tr("search_limit_label"),
            options=search_depth_options,
            format_func=lambda d: depth_labels.get(d, f"{d} {tr('search_limit_papers_label')}"),
            key="lit_search_limit_select",
            label_visibility="collapsed",
        )
        search_limit = int(raw_limit) if raw_limit is not None else 25
    with col_gemini:
        _render_gemini_settings_popover("online_search")

    if search_limit in (100, 150):
        st.info(tr("deep_consensus_notice"))

    if is_demo:
        _render_quick_search_chips()

    return search_query_input, append_mode_active, search_sort, search_limit, search_clicked


def _resolve_search_query_and_offset(
    search_query_input: str,
    append_mode_active: bool,
    is_fetch_next: bool,
) -> Tuple[str, bool, int]:
    """Compute effective query text, append mode, and pagination offset for literature search."""
    if is_fetch_next:
        q_text = str(st.session_state.get("literature_search_query") or search_query_input or "").strip()
        prev_off = int(st.session_state.get("lit_search_offset", st.session_state.get("paper_search_offset", 0)))
        query_offset = prev_off if prev_off > 0 else len(st.session_state.get("literature_search_results", []))
        st.session_state["lit_search_offset"] = query_offset
        st.session_state["paper_search_offset"] = query_offset
        return q_text, True, query_offset

    q_text = (search_query_input or "").strip()
    prev_exec_q = str(
        st.session_state.get("last_executed_lit_query")
        or st.session_state.get("literature_search_query")
        or ""
    ).strip()
    st.session_state["literature_search_query"] = q_text
    st.session_state["lit_search_current_page"] = 1
    existing_res_len = len(st.session_state.get("literature_search_results", []))
    if append_mode_active and existing_res_len > 0 and q_text.lower() == prev_exec_q.lower():
        prev_off = int(st.session_state.get("lit_search_offset", st.session_state.get("paper_search_offset", 0)))
        query_offset = (
            prev_off
            if prev_off >= existing_res_len
            else (prev_off + 25 if prev_off > 0 else max(25, existing_res_len))
        )
    else:
        query_offset = 0
    st.session_state["lit_search_offset"] = query_offset
    st.session_state["paper_search_offset"] = query_offset
    return q_text, append_mode_active, query_offset


def _dedup_papers_for_extraction(
    found: Sequence[PaperMetadata],
    seen_dois: set[str],
    seen_titles: set[str],
) -> List[PaperMetadata]:
    papers_to_extract: List[PaperMetadata] = []
    for p in found:
        doi_k = (getattr(p, "doi", "") or "").lower().strip()
        title_k = re.sub(r"[^a-zA-Z0-9]", "", (getattr(p, "title", "") or "").lower())
        if doi_k and doi_k in seen_dois:
            continue
        if title_k and title_k in seen_titles:
            continue
        papers_to_extract.append(p)
        if doi_k:
            seen_dois.add(doi_k)
        if title_k:
            seen_titles.add(title_k)
    return papers_to_extract


def _collect_unique_additives_from_records(
    combined_records: Sequence[Mapping[str, Any]],
) -> Tuple[List[Any], Dict[str, str]]:
    """Collect deduplicated co-additives across multi-additive paper records."""
    all_unique_additives: List[Any] = []
    seen_cond_keys: set[str] = set()
    additive_to_paper_title: Dict[str, str] = {}
    for rec in combined_records:
        rec_paper = rec.get("paper")
        rec_title = (
            getattr(rec_paper, "title", None)
            or (rec_paper.get("title") if isinstance(rec_paper, Mapping) else None)
            or "Mined Literature Paper"
        )
        rec_adds = rec.get("additives")
        if not rec_adds:
            prim = rec.get("additive")
            rec_adds = [prim] if prim is not None else []
        for add_obj in rec_adds:
            if add_obj is None or not getattr(add_obj, "name", None):
                continue
            oc = getattr(add_obj, "optimal_concentration", None)
            bc = getattr(add_obj, "battery_context", None)
            ck = normalize_condition_key(
                add_obj.name,
                getattr(oc, "value", None) if oc else None,
                getattr(bc, "baseline_electrolyte", None) if bc else None,
                unit=getattr(oc, "unit", None) if oc else None,
            )
            if ck not in seen_cond_keys:
                seen_cond_keys.add(ck)
                all_unique_additives.append(add_obj)
            additive_to_paper_title.setdefault(str(add_obj.name).lower().strip(), str(rec_title))
    return all_unique_additives, additive_to_paper_title


def _build_first_extracted_notice(first_add: Any) -> str:
    cur_lang = str(st.session_state.get("app_language", "en") or "en")
    opt_c = getattr(first_add, "optimal_concentration", None)
    if opt_c and getattr(opt_c, "value", None) is not None:
        c_mm, raw_v, raw_u, is_molar, _ = resolve_concentration_to_mM(
            value=opt_c.value,
            unit=getattr(opt_c, "unit", None),
            smiles=getattr(first_add, "smiles", None),
            raw_text=getattr(opt_c, "raw_text", None),
            fallback_conc_mM=10.0,
            lang=cur_lang,
        )
        toast_conc = f"{c_mm:.1f} mM" if is_molar else f"{raw_v:g} {raw_u}"
    else:
        toast_conc = tr("conc_default_label", val="10.0")
    bc = getattr(first_add, "battery_context", None)
    raw_salt = (
        bc.baseline_electrolyte
        if (bc and getattr(bc, "baseline_electrolyte", None))
        else "Unspecified / Not reported"
    )
    parent_disp = (
        tr("baseline_salt_unspecified")
        if is_unspecified_text(raw_salt)
        else format_chem_formula(raw_salt)
    )
    return tr(
        "extraction_success_toast",
        name=first_add.name,
        conc=toast_conc,
        parent=parent_disp,
    )


def _finalize_online_search_results(
    *,
    q_text: str,
    query_offset: int,
    search_limit: int,
    found_count: int,
    is_fetch_next: bool,
    mined_records: List[Dict[str, Any]],
    combined_found: List[PaperMetadata],
    combined_records: List[Dict[str, Any]],
    active_gemini_key: Optional[str],
    active_model: str,
    status_box: Any,
    lit_progress_bar: Any,
) -> None:
    if not combined_records:
        st.session_state["literature_search_results"] = []
        st.session_state["literature_mined_records"] = []
        status_box.update(
            label=f"ℹ️ {tr('mining_stopped_no_papers_notice')}",
            state="complete",
            expanded=True,
        )
        return

    all_unique_additives, additive_to_paper_title = _collect_unique_additives_from_records(combined_records)
    lit_progress_bar.progress(
        0.72,
        text=f"🧪 {tr('mining_stage_pubchem')} ({len(all_unique_additives)} {tr('unique_additives_label')})...",
    )
    status_box.write(
        f"🧪 **{tr('mining_stage_pubchem')}** ({len(all_unique_additives)} {tr('unique_additives_label')})..."
    )
    lit_engine = LiteratureDiscoveryEngine(
        gemini_api_key=active_gemini_key,
        llm_model=active_model,
    )

    lit_progress_bar.progress(0.85, text=f"🧠 {tr('mining_stage_consensus')}...")
    status_box.write(f"🧠 **{tr('mining_stage_consensus')}**...")
    t1_cands, t2_cands = lit_engine.generate_two_tier_candidates(all_unique_additives, use_pubchem=True)
    for tc in t1_cands:
        tc.similarity_metric = "Direct Literature Extraction"
        tc.provenance = "online_mined"
        matched_title = additive_to_paper_title.get(tc.name.lower().strip(), "Mined Literature Paper")
        tc.source_paper_title = tc.source_paper_title or matched_title
        tc.rationale = f"Extracted from literature paper: {matched_title}"
    for tc2 in t2_cands:
        tc2.provenance = tc2.provenance or "curated"
    _merge_candidates_into_session(t1_cands, t2_cands, prompt_on_conflict=not is_fetch_next)

    lit_progress_bar.progress(0.92, text=f"📊 {tr('mining_stage_finalizing')}...")
    status_box.write(f"📊 **{tr('mining_stage_finalizing')}**...")
    st.session_state["literature_search_results"] = combined_found
    st.session_state["literature_mined_records"] = combined_records
    st.session_state["last_executed_lit_query"] = q_text
    st.session_state["lit_search_offset"] = query_offset + max(search_limit, found_count)
    st.session_state["paper_search_offset"] = st.session_state["lit_search_offset"]

    _get_cached_mined_exports(
        combined_records,
        hash_key="cached_mined_lit_hash",
        csv_key="cached_mined_lit_csv",
        xlsx_key="cached_mined_lit_xlsx",
    )
    lit_progress_bar.progress(1.0, text=tr("mining_reassuring_render_notice"))

    if is_fetch_next:
        st.toast(
            tr(
                "mining_fetch_next_success",
                new_count=len(mined_records),
                total_papers=len(combined_found),
                total_additives=len(all_unique_additives),
            ),
            icon="📚",
        )
    elif all_unique_additives:
        st.session_state["last_extracted_notice"] = _build_first_extracted_notice(all_unique_additives[0])
        if not is_formulation_reminder_hidden():
            st.session_state["show_formulation_reminder_modal"] = True

    status_box.update(
        label=(
            f"✅ {tr('mining_status_complete', count=len(combined_records))} "
            f"({len(all_unique_additives)} {tr('unique_additives_label')})"
        ),
        state="complete",
        expanded=False,
    )


def _execute_online_literature_search(
    *,
    q_text: str,
    is_appending: bool,
    is_fetch_next: bool,
    query_offset: int,
    search_limit: int,
    search_sort: str,
) -> None:
    existing_papers: List[PaperMetadata] = (
        list(st.session_state.get("literature_search_results", [])) if is_appending else []
    )
    existing_records: List[Dict[str, Any]] = (
        list(st.session_state.get("literature_mined_records", [])) if is_appending else []
    )
    if not q_text:
        if not is_appending:
            st.session_state["literature_search_results"] = []
            st.session_state["literature_mined_records"] = []
        st.warning(tr("search_query_empty_warning"))
        return

    active_gemini_key = _get_active_gemini_api_key()
    active_model = _get_active_gemini_model()
    with st.status(tr("mining_status_in_progress"), expanded=True) as status_box:
        offset_label = f" ({tr('mining_offset_label', offset=query_offset)})" if query_offset > 0 else ""
        status_box.write(
            f"🔍 **{tr('mining_start_query')}:** `{q_text}` "
            f"({search_limit} {tr('search_limit_papers_label')}{offset_label})"
        )
        lit_progress_bar = status_box.progress(0.05, text=f"📥 {tr('mining_stage_retrieval')}")

        def _stream_milestone(
            batch_idx: int,
            total_batches: int,
            batch_papers: List[PaperMetadata],
            accum: List[PaperMetadata],
        ) -> None:
            p_start = (batch_idx - 1) * 25 + 1
            p_end = p_start + len(batch_papers) - 1
            pct = min(0.20, 0.05 + 0.15 * (len(accum) / max(search_limit, 1)))
            msg = tr("batch_progress_msg", batch=batch_idx, total=total_batches, start=p_start, end=p_end)
            lit_progress_bar.progress(pct, text=f"📥 {msg} ({len(accum)}/{search_limit})")
            status_box.write(f"📥 **{msg}** ({len(accum)}/{search_limit})")

        try:
            client = SemanticScholarClient()
            seen_dois = {
                (getattr(p, "doi", "") or "").lower().strip()
                for p in existing_papers
                if getattr(p, "doi", None)
            }
            seen_titles = {
                re.sub(r"[^a-zA-Z0-9]", "", (getattr(p, "title", "") or "").lower())
                for p in existing_papers
            }

            status_box.write(f"📥 **{tr('mining_stage_retrieval')}**...")
            found = client.search_papers(
                query=q_text,
                limit=search_limit,
                offset=query_offset,
                sort=search_sort,
                batch_size=25,
                pause_seconds=0.3,
                batch_callback=_stream_milestone,
                exclude_dois=seen_dois,
                exclude_titles=seen_titles,
            )
            search_warn = getattr(client, "last_search_warning", None)
            st.session_state["literature_last_search_warning"] = search_warn
            if search_warn:
                status_box.write(f"⚠️ {search_warn}")

            stage2_bar_txt = (
                f"🤖 {tr('mining_stage_extraction')}"
                if active_gemini_key
                else f"⚙️ {tr('mining_stage_extracting')}"
            )
            lit_progress_bar.progress(0.20, text=stage2_bar_txt)
            papers_to_extract = _dedup_papers_for_extraction(found, seen_dois, seen_titles)
            extractor = PaperExtractor(api_key=active_gemini_key, model_name=active_model)

            def _stream_extract(
                b_idx: int,
                total_b: int,
                b_papers: List[Any],
                accum_res: List[Any],
            ) -> None:
                p_start = (b_idx - 1) * 5 + 1
                p_end = min(len(papers_to_extract), p_start + len(b_papers) - 1)
                tot_ext = max(len(papers_to_extract), 1)
                pct = min(0.68, 0.20 + 0.48 * (len(accum_res) / tot_ext))
                if active_gemini_key:
                    b_msg = (
                        f"🤖 {tr('mining_status_gemini_batch', batch=b_idx, total=total_b, start=p_start, end=p_end)} "
                        f"({len(accum_res)}/{len(papers_to_extract)})"
                    )
                else:
                    papers_rng = tr("mining_papers_range", start=p_start, end=p_end, total=len(papers_to_extract))
                    b_msg = f"⚙️ {tr('mining_status_extracting')} ({papers_rng})..."
                lit_progress_bar.progress(pct, text=b_msg)
                status_box.write(b_msg)

            stage_msg = (
                f"🤖 **{tr('mining_stage_extraction')}**..."
                if active_gemini_key
                else f"⚙️ **{tr('mining_stage_extracting')}**..."
            )
            status_box.write(stage_msg)
            mined_records = extractor.extract_batch_from_papers(
                papers=papers_to_extract,
                batch_size=5,
                batch_callback=_stream_extract,
            )

            if active_gemini_key and getattr(extractor, "last_batch_error", None):
                clean_err = str(extractor.last_batch_error)[:160]
                ext_warn_msg = tr("gemini_api_error_warning", error=clean_err)
                st.session_state["literature_last_extraction_warning"] = ext_warn_msg
                status_box.write(ext_warn_msg)

            _finalize_online_search_results(
                q_text=q_text,
                query_offset=query_offset,
                search_limit=search_limit,
                found_count=len(found),
                is_fetch_next=is_fetch_next,
                mined_records=mined_records,
                combined_found=existing_papers + papers_to_extract[: len(mined_records)],
                combined_records=existing_records + mined_records,
                active_gemini_key=active_gemini_key,
                active_model=active_model,
                status_box=status_box,
                lit_progress_bar=lit_progress_bar,
            )
        except Exception as lit_exc:
            logger.exception("Online literature search & extraction failed")
            status_box.update(
                label=f"❌ {tr('mining_failed_status_label')}",
                state="error",
                expanded=True,
            )
            st.error(tr("mining_failed_error_body", error=str(lit_exc)))


def _render_online_search_page_cards(
    mined_records: Sequence[Mapping[str, Any]],
    start_idx: int,
    end_idx: int,
) -> None:
    seen_page_exp_keys: set[str] = set()
    for idx in range(start_idx, end_idx):
        item_rec = mined_records[idx]
        paper = item_rec["paper"]
        paper_additives = item_rec.get("additives") or (
            [item_rec["additive"]] if item_rec.get("additive") is not None else []
        )
        card_view = build_literature_paper_card_view(paper=paper, paper_additives=paper_additives)
        st.markdown(card_view.card_html, unsafe_allow_html=True)

        raw_pid = (
            str(getattr(paper, "paper_id", "") or "").strip()
            or (card_view.valid_doi or "")
            or hashlib.sha1((getattr(paper, "title", None) or f"paper_{idx}").encode("utf-8")).hexdigest()[:12]
        )
        stable_pid = re.sub(r"[^A-Za-z0-9_]+", "_", raw_pid).strip("_")[:48] or f"p_{idx}"
        abs_exp_key = f"lit_abs_exp_{stable_pid}"
        if abs_exp_key in seen_page_exp_keys:
            abs_exp_key = f"{abs_exp_key}_{idx}"
        seen_page_exp_keys.add(abs_exp_key)

        exp_abs = persistent_expander(
            f"📄 {tr('view_abstract_label')} — {card_view.clean_title[:65]}...",
            state_key=abs_exp_key,
            default_expanded=False,
        )
        if exp_abs.open:
            with exp_abs:
                if card_view.is_rsc_short:
                    render_inline_notice_banner(
                        f'⚠️ <strong>{escape_html(tr("badge_rsc_partial_abstract"))}:</strong> '
                        f'{escape_html(tr("rsc_abstract_notice"))}',
                        variant="amber",
                        font_size="0.86rem",
                        padding="8px 12px",
                        margin_bottom="10px",
                    )
                safe_abstract_html = escape_html(card_view.clean_abstract).replace("\n", "<br>")
                st.markdown(f'<div class="paper-abstract-box">{safe_abstract_html}</div>', unsafe_allow_html=True)

        st.space(12)


def _render_online_search_results(search_limit: int) -> None:
    if st.session_state.get("literature_last_search_warning"):
        st.warning(f"⚠️ {st.session_state['literature_last_search_warning']}")
    if st.session_state.get("literature_last_extraction_warning"):
        st.warning(str(st.session_state["literature_last_extraction_warning"]))

    if "last_extracted_notice" in st.session_state:
        st.toast(str(st.session_state.pop("last_extracted_notice")), icon="🧪")

    discovered_papers: List[PaperMetadata] = st.session_state.get("literature_search_results", [])
    mined_records: List[Dict[str, Any]] = st.session_state.get("literature_mined_records", [])

    if "literature_search_results" in st.session_state and not discovered_papers and not mined_records:
        query_val = str(st.session_state.get("literature_search_query", "")).strip()
        if query_val:
            st.info(tr("no_papers_found_for_query", query=query_val))

    total_items = len(mined_records)
    if total_items <= 0:
        return

    total_pages = max(1, (total_items + _ONLINE_PAGE_SIZE - 1) // _ONLINE_PAGE_SIZE)
    current_page = min(max(int(st.session_state.get("lit_search_current_page", 1)), 1), total_pages)
    st.session_state["lit_search_current_page"] = current_page
    start_idx = (current_page - 1) * _ONLINE_PAGE_SIZE
    end_idx = min(total_items, current_page * _ONLINE_PAGE_SIZE)

    st.markdown(
        '<div style="margin: 4px 0 12px 0; font-size: 0.88rem; color: inherit;">'
        f'ℹ️ {escape_html(tr("results_count_found", count=total_items))}</div>',
        unsafe_allow_html=True,
    )

    csv_data, xlsx_bytes = _get_cached_mined_exports(
        mined_records,
        hash_key="cached_mined_lit_hash",
        csv_key="cached_mined_lit_csv",
        xlsx_key="cached_mined_lit_xlsx",
    )
    q_slug = (
        re.sub(r"[^a-zA-Z0-9]+", "_", str(st.session_state.get("literature_search_query", "Literature"))).strip("_")
        or "Literature"
    )
    fetch_cnt = search_limit if isinstance(search_limit, int) else 25

    col_d1, col_d2, col_d3, col_d4 = st.columns([1.3, 1.3, 1.7, 0.9], vertical_alignment="center")
    with col_d1:
        st.download_button(
            f"📥 {tr('btn_download_lit_csv')}",
            data=csv_data,
            file_name=f"MAP_Literature_{q_slug}_{total_items}Papers.csv",
            mime="text/csv",
            key="btn_dl_mined_lit_csv",
            width="stretch",
        )
    with col_d2:
        st.download_button(
            f"📊 {tr('btn_download_lit_xlsx')}",
            data=xlsx_bytes,
            file_name=f"MAP_Literature_{q_slug}_{total_items}Papers.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="btn_dl_mined_lit_xlsx",
            width="stretch",
        )
    with col_d3:
        if st.button(
            f"➕ {tr('btn_fetch_next_papers', count=fetch_cnt)}",
            key="btn_fetch_next_papers_top",
            help=tr("btn_fetch_next_help"),
            width="stretch",
        ):
            st.session_state["trigger_literature_fetch_next"] = True
            st.rerun()
    with col_d4:
        if st.button(
            f"🗑️ {tr('btn_clear_lit_dataset')}",
            key="btn_clear_lit_dataset_action",
            help=tr("btn_clear_lit_dataset_help"),
            width="stretch",
        ):
            _reset_online_literature_dataset()

    st.space(8)
    render_pagination_bar(
        current_page=current_page,
        total_pages=total_pages,
        start_idx=start_idx,
        end_idx=end_idx,
        total_items=total_items,
        prev_key="lit_prev_page_top",
        next_key="lit_next_page_top",
        state_page_key="lit_search_current_page",
    )
    st.space(12)

    _render_online_search_page_cards(mined_records, start_idx, end_idx)

    if total_pages > 1:
        st.space(14)
        render_pagination_bar(
            current_page=current_page,
            total_pages=total_pages,
            start_idx=start_idx,
            end_idx=end_idx,
            total_items=total_items,
            prev_key="lit_prev_page_bot",
            next_key="lit_next_page_bot",
            state_page_key="lit_search_current_page",
        )

    st.space(14)
    col_bot_f1, col_bot_f2 = st.columns([3, 1], vertical_alignment="center")
    with col_bot_f1:
        if st.button(
            f"➕ {tr('btn_fetch_next_papers', count=fetch_cnt)}",
            key="btn_fetch_next_papers_bot",
            help=tr("btn_fetch_next_help"),
            width="stretch",
        ):
            st.session_state["trigger_literature_fetch_next"] = True
            st.rerun()
    with col_bot_f2:
        if st.button(
            f"🗑️ {tr('btn_clear_lit_dataset')}",
            key="btn_clear_lit_dataset_bot",
            help=tr("btn_clear_lit_dataset_help"),
            width="stretch",
        ):
            _reset_online_literature_dataset()


def _render_online_search_subtab(ctx: SidebarContext) -> None:
    search_query_input, append_mode_active, search_sort, search_limit, search_clicked = (
        _render_online_search_controls(ctx.is_demo)
    )
    is_fetch_next = bool(st.session_state.pop("trigger_literature_fetch_next", False))
    search_triggered = (
        search_clicked
        or is_fetch_next
        or bool(st.session_state.pop("trigger_literature_search", False))
    )
    if search_triggered:
        st.session_state.pop("last_extracted_notice", None)
        st.session_state.pop("bridged_additive_name", None)
        st.session_state.pop("literature_last_search_warning", None)
        st.session_state.pop("literature_last_extraction_warning", None)
        st.session_state["show_formulation_reminder_modal"] = False

        q_text, is_appending, query_offset = _resolve_search_query_and_offset(
            search_query_input, append_mode_active, is_fetch_next
        )
        _execute_online_literature_search(
            q_text=q_text,
            is_appending=is_appending,
            is_fetch_next=is_fetch_next,
            query_offset=query_offset,
            search_limit=search_limit,
            search_sort=search_sort,
        )

    _render_online_search_results(search_limit)


# -----------------------------------------------------------------------------
# Sub-Tab 2: Batch Multi-PDF Ingestion & Chemical Entity Extraction
# -----------------------------------------------------------------------------

def _resolve_batch_pdf_inputs(load_sample_pdf_btn: bool, uploaded_pdfs: Any) -> List[Any]:
    if load_sample_pdf_btn:
        if _SAMPLE_PDF_PATH.exists():
            sample_stream = io.BytesIO(_SAMPLE_PDF_PATH.read_bytes())
            sample_stream.name = _SAMPLE_PDF_PATH.name
            return [sample_stream]
        st.error(tr("batch_pdf_sample_not_found_error", filename=_SAMPLE_PDF_PATH.name))
        return []
    if uploaded_pdfs:
        return list(uploaded_pdfs)
    return []


def _extract_batch_pdf_files(
    files_to_process: Sequence[Any],
    extractor: PaperExtractor,
    active_batch_gemini_key: Optional[str],
    progress_bar: Any,
    status_text: Any,
) -> Tuple[List[Dict[str, Any]], List[Any], List[str]]:
    batch_results: List[Dict[str, Any]] = []
    extracted_additives_list: List[Any] = []
    pdf_errors: List[str] = []
    total_files = len(files_to_process)

    for i, pdf_item in enumerate(files_to_process):
        fname = str(getattr(pdf_item, "name", f"document_{i + 1}.pdf"))
        prog_msg = f"🔄 {tr('batch_pdf_progress_text', filename=fname, current=i + 1, total=total_files)}"
        status_text.markdown(prog_msg)
        progress_bar.progress(0.05 + 0.65 * (i / total_files), text=prog_msg)

        try:
            raw_text = extractor.extract_text_from_pdf(pdf_item)
            additives, summary = extractor.extract_from_text(raw_text)
            if active_batch_gemini_key and getattr(extractor, "last_error", None):
                pdf_errors.append(
                    tr("batch_pdf_gemini_fallback_error", filename=fname, error=str(extractor.last_error)[:120])
                )
        except Exception as pdf_exc:
            logger.warning("Failed to parse/extract PDF '%s': %s", fname, pdf_exc)
            err_msg = tr("batch_pdf_parse_failed_error", filename=fname, error=str(pdf_exc))
            pdf_errors.append(err_msg)
            batch_results.append(
                {
                    "filename": fname,
                    "additive": None,
                    "suggested_analogue": None,
                    "summary": err_msg,
                    "parse_error": True,
                }
            )
            progress_bar.progress(0.05 + 0.65 * ((i + 1) / total_files))
            continue

        if not additives:
            batch_results.append(
                {
                    "filename": fname,
                    "additive": None,
                    "suggested_analogue": None,
                    "summary": summary or tr("no_additive_identified_desc"),
                }
            )
        else:
            for add in additives:
                batch_results.append(
                    {
                        "filename": fname,
                        "additive": add,
                        "suggested_analogue": None,
                        "summary": summary,
                    }
                )
                extracted_additives_list.append(add)

        progress_bar.progress(0.05 + 0.65 * ((i + 1) / total_files))

    return batch_results, extracted_additives_list, pdf_errors


def _resolve_batch_pdf_two_tier(
    extracted_additives_list: Sequence[Any],
    batch_results: List[Dict[str, Any]],
    lit_engine: LiteratureDiscoveryEngine,
    progress_bar: Any,
) -> None:
    if not extracted_additives_list:
        st.session_state["suggested_source"] = "none"
        return

    progress_bar.progress(0.75, text=f"🧪 {tr('mining_stage_pubchem')}...")
    u_pdf: List[Any] = []
    s_pdf_keys: set[str] = set()
    for a in extracted_additives_list:
        if a and getattr(a, "name", None):
            oc = getattr(a, "optimal_concentration", None)
            bc = getattr(a, "battery_context", None)
            ck = normalize_condition_key(
                a.name,
                getattr(oc, "value", None) if oc else None,
                getattr(bc, "baseline_electrolyte", None) if bc else None,
                unit=getattr(oc, "unit", None) if oc else None,
            )
            if ck not in s_pdf_keys:
                s_pdf_keys.add(ck)
                u_pdf.append(a)

    progress_bar.progress(0.85, text=f"🧠 {tr('mining_stage_consensus')}...")
    try:
        t1_cands, t2_cands = lit_engine.generate_two_tier_candidates(u_pdf, use_pubchem=True)
        for tc in t1_cands:
            tc.similarity_metric = "Batch PDF Ingestion"
            tc.provenance = "batch_pdf"
            matched_fname = next(
                (
                    str(item["filename"])
                    for item in batch_results
                    if item.get("additive") and item["additive"].name.lower() == tc.name.lower()
                ),
                "Batch Ingested PDF",
            )
            tc.rationale = f"Extracted from batch literature PDF: {matched_fname}"
        for tc2 in t2_cands:
            tc2.provenance = tc2.provenance or "curated"

        top_by_parent: Dict[str, CandidateMolecule] = {}
        for tc2 in t2_cands:
            p_nm = (getattr(tc2, "parent_scaffold_name", None) or "").lower().strip()
            if p_nm and p_nm not in top_by_parent:
                top_by_parent[p_nm] = tc2
        fallback_sugg = t2_cands[0] if t2_cands else None
        for item in batch_results:
            add_obj = item.get("additive")
            if add_obj is not None:
                item["suggested_analogue"] = top_by_parent.get(add_obj.name.lower().strip(), fallback_sugg)

        _merge_candidates_into_session(t1_cands, t2_cands)
        st.session_state["suggested_source"] = "pdf_database"
        if u_pdf and not is_formulation_reminder_hidden():
            st.session_state["show_formulation_reminder_modal"] = True
    except Exception as tier_exc:
        logger.exception("Batch PDF candidate generation failed")
        st.error(tr("batch_pdf_resolution_failed_error", error=str(tier_exc)))


def _build_batch_pdf_summary_rows(batch_saved: Sequence[Mapping[str, Any]]) -> List[Dict[str, str]]:
    summary_table_rows: List[Dict[str, str]] = []
    for item in batch_saved:
        add = item["additive"]
        sugg = item.get("suggested_analogue")
        if add is not None:
            formula = get_chemical_formula(add.smiles or "", add.name)
            if add.optimal_concentration and add.optimal_concentration.raw_text:
                conc_str = clean_scientific_text(add.optimal_concentration.raw_text) or str(
                    add.optimal_concentration.raw_text
                )
            elif add.optimal_concentration and add.optimal_concentration.value is not None:
                conc_str = f"{add.optimal_concentration.value:g} {add.optimal_concentration.unit or 'mM'}"
            else:
                conc_str = tr("card_reported_conc_unspecified")

            raw_salt = (
                add.battery_context.baseline_electrolyte
                if (add.battery_context and add.battery_context.baseline_electrolyte)
                else "Unspecified / Not reported"
            )
            base_salt = tr("baseline_salt_unspecified") if is_unspecified_text(raw_salt) else raw_salt
            mechs_str = ", ".join(add.primary_mechanisms) if add.primary_mechanisms else (add.mechanism_summary or "")
            sugg_source = (
                tr("batch_pdf_source_pubchem")
                if (sugg and "PubChem" in sugg.similarity_metric)
                else tr("batch_pdf_source_curated")
            )
            sim_lbl = tr("tier2_option_sim_label")
            sugg_str = (
                f"{sugg.name} ({get_chemical_formula(sugg.smiles, sugg.name)}) "
                f"[{sim_lbl}: {sugg.similarity_score:.2f} | {sugg_source}]"
                if sugg
                else "—"
            )
            summary_table_rows.append(
                {
                    tr("col_pdf_filename"): str(item["filename"]),
                    tr("col_pdf_additive"): str(add.name),
                    tr("col_pdf_formula"): format_chem_formula(formula),
                    tr("col_pdf_concentration"): conc_str,
                    tr("col_pdf_baseline_salt"): format_chem_formula(base_salt),
                    tr("col_pdf_mechanism"): format_chem_formula(mechs_str),
                    tr("col_pdf_suggested_additive"): sugg_str,
                }
            )
        else:
            summary_table_rows.append(
                {
                    tr("col_pdf_filename"): str(item["filename"]),
                    tr("col_pdf_additive"): f"⚠️ {tr('no_additive_identified_title')}",
                    tr("col_pdf_formula"): "—",
                    tr("col_pdf_concentration"): "—",
                    tr("col_pdf_baseline_salt"): "—",
                    tr("col_pdf_mechanism"): "—",
                    tr("col_pdf_suggested_additive"): "—",
                }
            )
    return summary_table_rows


def _render_batch_pdf_results(batch_saved: List[Dict[str, Any]], ctx: SidebarContext) -> None:
    render_section_title(tr("batch_summary_title"))
    st.caption(tr("batch_summary_caption"))

    summary_table_rows = _build_batch_pdf_summary_rows(batch_saved)
    st.dataframe(
        pd.DataFrame(summary_table_rows),
        column_config={
            tr("col_pdf_filename"): st.column_config.TextColumn(tr("col_pdf_filename"), width="medium"),
            tr("col_pdf_additive"): st.column_config.TextColumn(tr("col_pdf_additive"), width="medium"),
            tr("col_pdf_formula"): st.column_config.TextColumn(tr("col_pdf_formula"), width="small"),
            tr("col_pdf_concentration"): st.column_config.TextColumn(tr("col_pdf_concentration"), width="small"),
            tr("col_pdf_baseline_salt"): st.column_config.TextColumn(tr("col_pdf_baseline_salt"), width="small"),
            tr("col_pdf_mechanism"): st.column_config.TextColumn(tr("col_pdf_mechanism"), width="medium"),
            tr("col_pdf_suggested_additive"): st.column_config.TextColumn(
                tr("col_pdf_suggested_additive"), width="medium"
            ),
        },
        hide_index=True,
        width="stretch",
        height=min(240, 45 + len(summary_table_rows) * 35),
        alt=tr("alt_batch_pdf_summary_table"),
    )

    b_csv_data, b_xlsx_bytes = _get_cached_mined_exports(
        batch_saved,
        hash_key="cached_batch_pdf_hash",
        csv_key="cached_batch_pdf_csv",
        xlsx_key="cached_batch_pdf_xlsx",
    )
    col_b_dl1, col_b_dl2 = st.columns(2)
    with col_b_dl1:
        st.download_button(
            f"📥 {tr('btn_download_batch_pdf_csv')}",
            data=b_csv_data,
            file_name=f"MAP_Batch_PDF_Summary_{len(batch_saved)}Docs.csv",
            mime="text/csv",
            key="btn_dl_batch_pdf_csv",
            width="stretch",
        )
    with col_b_dl2:
        st.download_button(
            f"📊 {tr('btn_download_batch_pdf_xlsx')}",
            data=b_xlsx_bytes,
            file_name=f"MAP_Batch_PDF_Dossier_{len(batch_saved)}Docs.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="btn_dl_batch_pdf_xlsx",
            width="stretch",
        )

    for b_idx, item in enumerate(batch_saved):
        add = item["additive"]
        fname = str(item["filename"])
        sugg = item.get("suggested_analogue")
        st.markdown(
            build_batch_pdf_card_html(
                filename=fname,
                additive=add,
                suggested_analogue=sugg,
                summary=str(item.get("summary") or ""),
            ),
            unsafe_allow_html=True,
        )
        if add is None:
            continue

        col_b_act1, col_b_act2 = st.columns(2)
        with col_b_act1:
            if st.button(
                f"🚀 {tr('btn_apply_pdf_additive')}: {add.name}",
                key=f"btn_apply_pdf_{b_idx}",
                type="primary",
                width="stretch",
                help=tr("btn_apply_pdf_additive_help"),
            ):
                _apply_batch_pdf_additive(
                    add=add,
                    fname=fname,
                    selected_target_salt=ctx.selected_target_salt,
                    doe_method=ctx.doe_method,
                    num_doe_samples=ctx.num_doe_samples,
                    bo_oracle_seed=ctx.bo_oracle_seed,
                    rack_format=ctx.rack_format,
                    total_vol_ul=ctx.total_vol_ul,
                    is_demo=ctx.is_demo,
                )
        with col_b_act2:
            if sugg and st.button(
                f"✨ {tr('btn_apply_suggested_pdf_additive', name=sugg.name)}",
                key=f"btn_apply_sugg_{b_idx}",
                width="stretch",
                help=tr("btn_apply_suggested_pdf_additive_help"),
            ):
                _apply_batch_pdf_suggested(
                    add=add,
                    sugg=sugg,
                    selected_target_salt=ctx.selected_target_salt,
                    doe_method=ctx.doe_method,
                    num_doe_samples=ctx.num_doe_samples,
                    bo_oracle_seed=ctx.bo_oracle_seed,
                    rack_format=ctx.rack_format,
                    total_vol_ul=ctx.total_vol_ul,
                    is_demo=ctx.is_demo,
                )


def _render_batch_pdf_subtab(ctx: SidebarContext) -> None:
    render_section_title(tr("sec_batch_pdf_title"), icon_prefix="📄")
    st.caption(tr("sec_batch_pdf_desc"))
    st.info(tr("batch_pdf_online_opt_notice"))

    cur_active_gemini_model = _get_active_gemini_model()
    render_gemini_status_banner(bool(_get_active_gemini_api_key()), cur_active_gemini_model)

    uploader_version = int(st.session_state.get("batch_pdf_uploader_version", 0))
    uploader_key = "upload_batch_pdf" if uploader_version == 0 else f"upload_batch_pdf_{uploader_version}"

    uploaded_pdfs = st.file_uploader(
        tr("upload_batch_pdf_label"),
        type=["pdf"],
        accept_multiple_files=True,
        key=uploader_key,
        help=tr("upload_batch_pdf_help"),
    )
    st.caption(tr("pdf_batch_guardrail_tip"))

    if uploaded_pdfs and len(uploaded_pdfs) > 25:
        st.warning(tr("pdf_batch_limit_warning", count=len(uploaded_pdfs)))

    load_sample_pdf_btn = (
        bool(
            st.button(
                f"📑 {tr('btn_load_sample_pdf')}",
                key="btn_load_sample_pdf",
                width="stretch",
                help=tr("btn_load_sample_pdf_help"),
            )
        )
        if ctx.is_demo
        else False
    )

    col_act1, col_act2, col_act3 = st.columns([1.15, 0.85, 1.35], vertical_alignment="center")
    with col_act1:
        batch_process_btn = bool(
            st.button(
                f"⚡ {tr('btn_process_batch_pdfs')}",
                key="btn_process_batch_pdfs",
                type="primary",
                width="stretch",
            )
        )
    with col_act2:
        clear_pdfs_btn = bool(
            st.button(
                f"🗑️ {tr('btn_clear_uploaded_pdfs')}",
                key="btn_clear_uploaded_pdfs",
                width="stretch",
                help=tr("btn_clear_uploaded_pdfs_help"),
            )
        )
    with col_act3:
        _render_gemini_settings_popover("batch_pdf")

    if clear_pdfs_btn:
        st.session_state["batch_pdf_uploader_version"] = uploader_version + 1
        st.session_state["batch_pdf_extractions"] = []
        st.session_state.pop("cached_batch_pdf_hash", None)
        if st.session_state.get("suggested_source") == "pdf_database":
            st.session_state["mined_literature_additives"] = []
            st.session_state["ai_suggested_additives"] = []
            st.session_state["suggested_candidates"] = []
            st.session_state["suggested_source"] = "none"
        st.session_state["batch_pdf_cleared_toast"] = True
        st.rerun()

    if st.session_state.pop("batch_pdf_cleared_toast", False):
        st.success(f"🗑️ {tr('batch_pdf_cleared_notice')}")

    if batch_process_btn or load_sample_pdf_btn:
        st.session_state.pop("bridged_additive_name", None)
        st.session_state["show_formulation_reminder_modal"] = False
        files_to_process = _resolve_batch_pdf_inputs(load_sample_pdf_btn, uploaded_pdfs)
        if files_to_process:
            progress_bar = st.progress(0.0)
            status_text = st.empty()
            active_model = _get_active_gemini_model()
            active_batch_gemini_key = _get_active_gemini_api_key()
            extractor = PaperExtractor(api_key=active_batch_gemini_key, model_name=active_model)
            lit_engine = LiteratureDiscoveryEngine(
                gemini_api_key=active_batch_gemini_key,
                llm_model=active_model,
            )
            batch_results, extracted_additives_list, pdf_errors = _extract_batch_pdf_files(
                files_to_process, extractor, active_batch_gemini_key, progress_bar, status_text
            )
            _resolve_batch_pdf_two_tier(extracted_additives_list, batch_results, lit_engine, progress_bar)
            if pdf_errors:
                st.error(tr("batch_pdf_warnings_header") + "\n- " + "\n- ".join(pdf_errors))
            done_msg = tr(
                "batch_pdf_success_notice",
                docs_count=len(files_to_process),
                additives_count=len(extracted_additives_list),
            )
            progress_bar.progress(1.0, text=done_msg)
            st.session_state["batch_pdf_extractions"] = batch_results
            status_text.markdown(f"✅ {done_msg}")

    batch_saved: List[Dict[str, Any]] = st.session_state.get("batch_pdf_extractions", [])
    if batch_saved:
        _render_batch_pdf_results(batch_saved, ctx)
    else:
        st.info(tr("no_pdf_uploaded_tip" if ctx.is_demo else "no_pdf_uploaded_tip_custom"))


# -----------------------------------------------------------------------------
# Tab 2 Top-Level Entrypoint
# -----------------------------------------------------------------------------

def render_tab2_discovery(ctx: SidebarContext) -> None:
    """Render Tab 2 (Step 1 Discovery & Solubility Limits) inside the open `tab_step1` container."""
    st.markdown(f"### **{tr('tab2_title' if ctx.is_demo else 'tab2_title_custom')}**")
    st.markdown(tr("tab2_desc"))

    if st.session_state.get("unit_conversion_warning"):
        warn_meta = st.session_state.get("_unit_conversion_warning_meta")
        if isinstance(warn_meta, Mapping):
            cur_lang = str(st.session_state.get("app_language", "en") or "en")
            _, _, _, _, localized_warn = resolve_concentration_to_mM(
                value=warn_meta.get("value"),
                unit=warn_meta.get("unit"),
                smiles=warn_meta.get("smiles"),
                mw=warn_meta.get("mw"),
                raw_text=warn_meta.get("raw_text"),
                fallback_conc_mM=float(warn_meta.get("fallback_conc_mM", 10.0)),
                lang=cur_lang,
            )
            if localized_warn:
                st.session_state["unit_conversion_warning"] = localized_warn
        st.warning(str(st.session_state["unit_conversion_warning"]))

    lit_input_tabs = st.tabs(
        [
            f"🌐 {tr('subtab_online_search')}",
            f"📄 {tr('subtab_batch_pdf')}",
        ]
    )
    with lit_input_tabs[0]:
        _render_online_search_subtab(ctx)
    with lit_input_tabs[1]:
        _render_batch_pdf_subtab(ctx)

    if st.session_state.get("bridged_additive_name"):
        b_name = str(st.session_state.get("bridged_additive_name"))
        st.space(20)
        col_br1, col_br2 = st.columns([0.88, 0.12], vertical_alignment="center")
        with col_br1:
            st.info(f"✨ **{b_name}** {tr('bridged_to_step2_notice')}")
        with col_br2:
            st.space(4)
            if st.button(f"✕ {tr('btn_dismiss_notice')}", key="btn_dismiss_bridged_notice", width="stretch"):
                st.session_state.pop("bridged_additive_name", None)
                st.rerun()

    if st.session_state.get("show_formulation_reminder_modal") and (
        not is_formulation_reminder_hidden() or st.session_state.get("has_merge_conflict_prompt")
    ):
        _render_post_extraction_reminder_dialog(is_demo_mode=ctx.is_demo)


__all__ = [
    "_LEGACY_GEMINI_MODEL_MIGRATIONS",
    "_apply_batch_pdf_additive",
    "_apply_batch_pdf_suggested",
    "_commit_batch_pdf_candidate",
    "_compute_batch_pdf_descriptors",
    "_get_active_gemini_api_key",
    "_get_active_gemini_model",
    "_get_gemini_model_options_map",
    "_migrate_legacy_gemini_model",
    "_render_gemini_settings_popover",
    "_resolve_batch_pdf_conc_and_salt",
    "_upsert_batch_pdf_tier1_candidate",
    "render_tab2_discovery",
]
