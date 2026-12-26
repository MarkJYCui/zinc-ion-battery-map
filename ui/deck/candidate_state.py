"""Canonical Step 2 candidate state, provenance, concentration, demo loader, and pipeline sync."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, MutableMapping, Optional, Sequence, Tuple, cast

import streamlit as st

from discovery.formula_utils import format_chem_formula, get_chemical_formula, normalize_condition_key
from discovery.literature_engine import LiteratureDiscoveryEngine
from discovery.similarity import CURATED_ZIB_ADDITIVES
from localization import get_text
from map_orchestrator import sync_custom_formulation_pipeline
from models import CandidateMolecule, ConcentrationAnchor, DispensingSchedule, DoEPlan, ExtractionResult
from optimization.concentration_anchor import resolve_concentration_to_mM
from ui.helpers import DEFAULT_DOE_SAMPLES, is_unspecified_text
from ui.i18n import format_similarity_metric, get_candidate_provenance, infer_candidate_provenance_key, tr

logger = logging.getLogger(__name__)

TierName = Literal["tier1", "tier2"]
PAGE_SIZE: int = 6
_VALID_PROVENANCES: frozenset[str] = frozenset({"uploaded", "batch_pdf", "online_mined", "curated"})
_VERIFIED_SAMPLE_EXTRACTION_PATH: Path = (
    Path(__file__).resolve().parent.parent.parent / "samples" / "test_extraction.json"
)
_EDIT_UNIT_OPTIONS: List[str] = ["mM", "M", "µM", "g/L", "mg/mL", "mg/L", "ppm", "wt%", "vol%", "mol%", "m"]


@dataclass(frozen=True)
class _TierStateSpec:
    name_key: str
    last_top_key: str
    last_bot_key: str
    pending_top_key: str
    pending_bot_key: str
    page_key: str
    clear_keys: Tuple[str, ...]
    extra_idx_key: Optional[str] = None


_TIER_SPECS: Dict[TierName, _TierStateSpec] = {
    "tier1": _TierStateSpec(
        name_key="selected_tier1_name",
        last_top_key="last_tier1_choice",
        last_bot_key="last_bottom_tier1_choice",
        pending_top_key="pending_tier1_choice",
        pending_bot_key="pending_tier1_bottom_choice",
        page_key="step2_tier1_current_page",
        clear_keys=(
            "pending_tier1_choice", "pending_tier1_bottom_choice", "last_tier1_choice",
            "last_bottom_tier1_choice", "selected_tier1_name", "step2_tier1_current_page",
        ),
    ),
    "tier2": _TierStateSpec(
        name_key="selected_tier2_name",
        last_top_key="last_suggested_choice",
        last_bot_key="last_bottom_tier2_choice",
        pending_top_key="pending_tier2_choice",
        pending_bot_key="pending_tier2_bottom_choice",
        page_key="step2_tier2_current_page",
        clear_keys=(
            "pending_tier2_choice", "pending_tier2_bottom_choice", "selected_suggested_idx",
            "last_suggested_choice", "last_bottom_tier2_choice", "selected_tier2_name",
            "step2_tier2_current_page",
        ),
        extra_idx_key="selected_suggested_idx",
    ),
}


def _condition_key(cand: CandidateMolecule) -> str:
    return normalize_condition_key(
        cand.name, cand.reported_concentration, cand.parent_baseline_electrolyte,
        unit=cand.reported_concentration_unit,
    )


def _ensure_candidate_provenance(
    cand: CandidateMolecule, default_provenance: Optional[str] = None,
) -> CandidateMolecule:
    """Ensure a CandidateMolecule carries an explicit canonical provenance value."""
    cand.provenance = infer_candidate_provenance_key(cand, default_provenance=default_provenance)
    return cand


def _resolve_candidate_concentration_mM(
    cand: CandidateMolecule, fallback_conc_mM: float = 10.0, lang: str = "en",
) -> Tuple[float, str, bool, Optional[str]]:
    """Resolve reported concentration to mM without coercing non-molar units."""
    if cand.reported_concentration is None:
        return (float(fallback_conc_mM), "mM", False, None)
    mw_val = cand.molecular_weight if (cand.molecular_weight and cand.molecular_weight > 0) else None
    conc_mM, _pub, pub_unit, is_molar, unit_warn = resolve_concentration_to_mM(
        value=cand.reported_concentration, unit=cand.reported_concentration_unit,
        smiles=cand.smiles or None, mw=mw_val, fallback_conc_mM=float(fallback_conc_mM), lang=lang,
    )
    return (float(conc_mM), pub_unit, bool(is_molar), unit_warn)


def _load_sample_bundle_candidates() -> Tuple[List[CandidateMolecule], List[CandidateMolecule], List[Any]]:
    t1_cands: List[CandidateMolecule] = []
    t2_cands: List[CandidateMolecule] = []
    extracted: List[Any] = []
    if not _VERIFIED_SAMPLE_EXTRACTION_PATH.exists():
        return t1_cands, t2_cands, extracted
    try:
        bundle = ExtractionResult.model_validate(
            json.loads(_VERIFIED_SAMPLE_EXTRACTION_PATH.read_text(encoding="utf-8"))
        )
        extracted = list(bundle.additives)
        for cand in bundle.candidate_molecules:
            copy = cand.model_copy(deep=True)
            if copy.is_literature_additive:
                copy.provenance = copy.provenance or "online_mined"
                t1_cands.append(copy)
            else:
                copy.provenance = copy.provenance or "curated"
                t2_cands.append(copy)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Failed to load verified sample extraction bundle: %s", exc)
    return t1_cands, t2_cands, extracted


def _load_verified_demo_candidates(
    include_curated_preview: bool = False,
) -> Tuple[List[CandidateMolecule], List[CandidateMolecule], List[Any]]:
    """Load verified CC BY 4.0 demo candidates from `samples/test_extraction.json` and/or curated scaffolds."""
    t1_cands, t2_cands, extracted = _load_sample_bundle_candidates()
    if not include_curated_preview and t1_cands:
        return t1_cands, t2_cands, extracted

    curated_seeds = ["D-Sorbitol", "Trehalose", "Thiourea"]
    cur_t1, cur_t2 = LiteratureDiscoveryEngine().generate_two_tier_candidates(curated_seeds, use_pubchem=False)
    existing_t1_keys = {_condition_key(c) for c in t1_cands}
    for cand in cur_t1:
        cand.provenance = "curated"
        if (ckey := _condition_key(cand)) not in existing_t1_keys:
            t1_cands.append(cand)
            existing_t1_keys.add(ckey)

    t1_names = {c.name.lower() for c in t1_cands}
    existing_t2 = {c.name.lower() for c in t2_cands}
    for cand in cur_t2:
        cand.provenance = "curated"
        low = cand.name.lower()
        if low not in existing_t2 and low not in t1_names:
            t2_cands.append(cand)
            existing_t2.add(low)
    if not extracted:
        extracted = list(curated_seeds)
    return t1_cands, t2_cands, extracted


def get_all_additives() -> List[Dict[str, str]]:
    """Return all available additive candidates including dynamically extracted ones."""
    pool: List[Dict[str, str]] = list(CURATED_ZIB_ADDITIVES)
    raw = st.session_state.get("custom_additives", []) if hasattr(st, "session_state") else []
    for item in (raw if isinstance(raw, list) else []):
        low = str(item.get("name", "")).lower()
        if low and not any(a["name"].lower() == low for a in pool):
            pool.append(item)
    return pool


def get_tier_candidates(tier: TierName) -> List[CandidateMolecule]:
    if tier == "tier1":
        raw = st.session_state.get("mined_literature_additives", [])
        return list(raw) if isinstance(raw, list) else []
    raw = st.session_state.get("ai_suggested_additives", []) or st.session_state.get("suggested_candidates", [])
    return list(raw) if isinstance(raw, list) else []


def set_tier_candidates(tier: TierName, candidates: List[CandidateMolecule]) -> None:
    if tier == "tier1":
        st.session_state["mined_literature_additives"] = candidates
    else:
        st.session_state["ai_suggested_additives"] = candidates
        st.session_state["suggested_candidates"] = candidates


def session_formulation_defaults() -> Tuple[str, str, int, str, float, float]:
    """Read current Step 2 formulation runtime parameters from `st.session_state`."""
    return (
        str(st.session_state.get("selected_target_salt", "Zn(OTf)2")),
        str(st.session_state.get("doe_method", "lhs")),
        int(st.session_state.get("num_doe_samples", DEFAULT_DOE_SAMPLES)),
        str(st.session_state.get("rack_format", "24-vial rack")),
        float(st.session_state.get("total_vol_ul", 2000.0)),
        float(st.session_state.get("published_conc_input", 15.0)),
    )


def sync_tier_selection_state(
    tier: TierName,
    idx: int,
    name: str,
    *,
    set_pending_top: bool = True,
    set_pending_bottom: bool = True,
    set_active_tab: bool = True,
    set_selected_additive: bool = False,
    update_page: bool = True,
) -> None:
    """Centralize Tier 1 / Tier 2 index, page, pending choice, and name state updates."""
    spec = _TIER_SPECS[tier]
    if set_active_tab:
        st.session_state["active_step2_tier_tab"] = tier
    st.session_state[spec.name_key] = name
    st.session_state[spec.last_top_key] = idx
    st.session_state[spec.last_bot_key] = idx
    if spec.extra_idx_key:
        st.session_state[spec.extra_idx_key] = idx
    if set_pending_top:
        st.session_state[spec.pending_top_key] = idx
    if set_pending_bottom:
        st.session_state[spec.pending_bot_key] = idx
    if update_page or spec.page_key not in st.session_state:
        st.session_state[spec.page_key] = (idx // PAGE_SIZE) + 1
    if set_selected_additive:
        st.session_state["selected_additive_name"] = name


def resolve_tier_dropdown_index(
    tier: TierName, candidates: Sequence[CandidateMolecule], *, fallback_name: str = "",
) -> int:
    if not candidates:
        return 0
    spec = _TIER_SPECS[tier]
    active = str(
        st.session_state.get(spec.name_key)
        or fallback_name
        or (st.session_state.get("selected_additive_name", "") if tier == "tier1" else "")
    )
    if active:
        low = active.lower()
        for idx, cand in enumerate(candidates):
            if cand.name.lower() == low:
                return idx
    if tier == "tier2":
        raw_idx = st.session_state.get("selected_suggested_idx", 0)
        if isinstance(raw_idx, int) and 0 <= raw_idx < len(candidates):
            return raw_idx
    return 0


def seed_tier_dropdown_state(widget_key: str, pending_key: str, default_idx: int, total: int) -> None:
    if pending_key in st.session_state:
        st.session_state[widget_key] = st.session_state.pop(pending_key)
    elif widget_key not in st.session_state or (
        isinstance(st.session_state[widget_key], int) and not (0 <= st.session_state[widget_key] < total)
    ):
        st.session_state[widget_key] = default_idx
    elif st.session_state.get("_lang_changed_this_run"):
        st.session_state[widget_key] = st.session_state[widget_key]


def format_tier_option(
    tier: TierName, cand: CandidateMolecule, *, cur_lang: str,
    unspec_conc_label: str = "", unspec_salt_label: str = "",
) -> str:
    formula_str = format_chem_formula(cand.chemical_formula or get_chemical_formula(cand.smiles, cand.name))
    f_disp = f" ({formula_str})" if formula_str else ""
    if tier == "tier1":
        c_disp = (
            f"{cand.reported_concentration:g} {cand.reported_concentration_unit or 'mM'}"
            if cand.reported_concentration is not None
            else (unspec_conc_label or tr("card_reported_conc_unspecified"))
        )
        raw_salt = cand.parent_baseline_electrolyte or ""
        s_disp = (
            (unspec_salt_label or tr("baseline_salt_unspecified"))
            if is_unspecified_text(raw_salt)
            else format_chem_formula(raw_salt)
        )
        _, p_label, _, p_icon = get_candidate_provenance(cand, lang=cur_lang)
        return f"{cand.name}{f_disp} — {c_disp} [{s_disp}] [{p_icon} {p_label}]"
    sim = cand.similarity_score if cand.similarity_score is not None else 0.5
    sim_lbl = get_text("tier2_option_sim_label", lang=cur_lang)
    metric_disp = format_similarity_metric(cand.similarity_metric, lang=cur_lang)
    return f"{cand.name}{f_disp} — {sim_lbl}: {sim:.2f} [{metric_disp}]"


def _resolve_candidate_smiles(cand: CandidateMolecule) -> str:
    if cand.smiles:
        return cand.smiles
    low = cand.name.lower()
    base = re.sub(r"\s*\([^)]*\)\s*$", "", cand.name).strip().lower()
    match = next((a["smiles"] for a in CURATED_ZIB_ADDITIVES if a["name"].lower() in (low, base)), None)
    return match or ""


def _sync_custom_additives_pool(name: str, smiles: str, *, replace_name: Optional[str] = None) -> None:
    raw = st.session_state.get("custom_additives", [])
    custom_list: List[Dict[str, str]] = list(raw) if isinstance(raw, list) else []
    replaced = False
    if replace_name:
        old_low = replace_name.lower()
        for entry in custom_list:
            if str(entry.get("name", "")).lower() == old_low:
                entry["name"], entry["smiles"], replaced = name, smiles, True
    if not replaced and not any(
        a["name"].lower() == name.lower() for a in list(CURATED_ZIB_ADDITIVES) + custom_list
    ):
        custom_list.append({"name": name, "smiles": smiles})
    st.session_state["custom_additives"] = custom_list


def _sync_active_additive_mirrors(name: str, smiles: str) -> None:
    for key in (
        "tab2_mol_select", "_last_inspect_mol_widget", "_last_sidebar_additive_widget",
        "selected_additive_name", "custom_additive_name", "tab2_custom_additive_name_input",
    ):
        st.session_state[key] = name
    st.session_state["custom_smiles"] = smiles
    st.session_state["tab2_custom_smiles_input"] = smiles


def apply_candidate_to_session(
    cand: CandidateMolecule,
    selected_target_salt: str,
    doe_method: str = "lhs",
    num_doe_samples: int = DEFAULT_DOE_SAMPLES,
    rack_format: str = "24-vial rack",
    total_vol_ul: float = 2000.0,
    published_conc_input: float = 15.0,
    parent_electrolyte_input: str = "2 M ZnSO4",
    show_toast: bool = True,
    trigger_rerun: bool = True,
    *,
    tier: Optional[TierName] = None,
    tier_idx: Optional[int] = None,
    set_pending_top: bool = True,
    set_pending_bottom: bool = True,
    update_page: bool = True,
    replace_custom_name: Optional[str] = None,
    unspecified_salt_fallback: Optional[str] = None,
    seed: int = 42,
    update_custom: bool = True,
    custom_notice: Optional[str] = None,
    clear_reminder_modal: bool = True,
) -> Tuple[ConcentrationAnchor, DoEPlan, DispensingSchedule]:
    """Unified Step 2 candidate synchronizer for Card Deck, Dropdowns, Edit Save, and Batch Apply."""
    c_name, c_smiles = cand.name, _resolve_candidate_smiles(cand)
    _sync_custom_additives_pool(c_name, c_smiles, replace_name=replace_custom_name)
    if tier is not None and tier_idx is not None:
        sync_tier_selection_state(
            tier, tier_idx, c_name, set_pending_top=set_pending_top,
            set_pending_bottom=set_pending_bottom, update_page=update_page,
        )
    _sync_active_additive_mirrors(c_name, c_smiles)

    cur_lang = str(st.session_state.get("app_language", "en") or "en")
    safe_fallback = float(published_conc_input) if (published_conc_input and float(published_conc_input) > 0.0) else 15.0
    if cand.reported_concentration is not None:
        c_conc, pub_unit, is_molar_conv, unit_warn = _resolve_candidate_concentration_mM(
            cand, fallback_conc_mM=10.0, lang=cur_lang,
        )
    else:
        c_conc, pub_unit, is_molar_conv, unit_warn = safe_fallback, "mM", False, None

    raw_parent = cand.parent_baseline_electrolyte or parent_electrolyte_input
    is_unspec_parent = is_unspecified_text(raw_parent)
    fallback_salt = unspecified_salt_fallback if unspecified_salt_fallback is not None else selected_target_salt
    c_salt = fallback_salt if is_unspec_parent else format_chem_formula(raw_parent)

    st.session_state["is_active_baseline_unspecified"] = (
        cand.reported_concentration is None or not is_molar_conv or is_unspec_parent
    )
    st.session_state["published_conc_input"] = float(c_conc)
    st.session_state["parent_electrolyte_input"] = c_salt

    new_anchor, plan, schedule = sync_custom_formulation_pipeline(
        additive_name=c_name, published_conc_mM=float(c_conc), parent_electrolyte=c_salt,
        target_electrolyte=selected_target_salt, smiles=c_smiles, doe_method=doe_method,
        num_samples=num_doe_samples, seed=seed, rack_format=rack_format, total_volume_uL=total_vol_ul,
        session_state=cast(MutableMapping[str, Any], st.session_state), update_custom=update_custom,
        lang=cur_lang,
    )
    if unit_warn:
        new_anchor.unit_conversion_warning = unit_warn
        new_anchor.published_unit = pub_unit
    if clear_reminder_modal:
        st.session_state["show_formulation_reminder_modal"] = False

    if custom_notice is not None:
        st.session_state["last_extracted_notice"] = custom_notice
    elif show_toast:
        ceil = new_anchor.solubility_ceiling_mM
        notice = tr("suggested_additive_applied_toast", name=c_name, ceiling=ceil if ceil is not None else 0.0)
        st.session_state["last_extracted_notice"] = notice if ceil is not None else notice.replace("(0.0 mM)", "(N/A)")

    if trigger_rerun:
        st.rerun()
    return new_anchor, plan, schedule


def _apply_card_candidate(
    cand: CandidateMolecule,
    selected_target_salt: str,
    doe_method: str = "lhs",
    num_doe_samples: int = DEFAULT_DOE_SAMPLES,
    rack_format: str = "24-vial rack",
    total_vol_ul: float = 2000.0,
    published_conc_input: float = 15.0,
    parent_electrolyte_input: str = "2 M ZnSO4",
    show_toast: bool = True,
    trigger_rerun: bool = True,
) -> Tuple[ConcentrationAnchor, DoEPlan, DispensingSchedule]:
    """Synchronize an additive candidate with Step 2 formulation, DoE plan, and OT-2 schedule."""
    return apply_candidate_to_session(
        cand, selected_target_salt, doe_method, num_doe_samples, rack_format,
        total_vol_ul, published_conc_input, parent_electrolyte_input, show_toast, trigger_rerun,
    )


def remove_candidate_at(
    tier: TierName,
    rem_idx: Optional[int],
    *,
    selected_target_salt: Optional[str] = None,
    doe_method: Optional[str] = None,
    num_doe_samples: Optional[int] = None,
    rack_format: Optional[str] = None,
    total_vol_ul: Optional[float] = None,
    published_conc_input: Optional[float] = None,
    parent_electrolyte_input: str = "2 M ZnSO4",
    is_demo: bool = False,
) -> None:
    """Remove a Tier 1 or Tier 2 candidate at `rem_idx` and re-sync the active formulation."""
    cands = get_tier_candidates(tier)
    if not cands:
        return
    idx = 0 if (rem_idx is None or not (0 <= rem_idx < len(cands))) else rem_idx
    cands.pop(idx)
    set_tier_candidates(tier, cands)

    s_salt, s_doe, s_n, s_rack, s_vol, s_conc = session_formulation_defaults()
    eff_salt, eff_doe = selected_target_salt or s_salt, doe_method or s_doe
    eff_n = int(num_doe_samples) if num_doe_samples is not None else s_n
    eff_rack = rack_format or s_rack
    eff_vol = float(total_vol_ul) if total_vol_ul is not None else s_vol
    eff_conc = float(published_conc_input) if published_conc_input is not None else s_conc

    if cands:
        new_idx = min(idx, len(cands) - 1)
        next_c = cands[new_idx]
        sync_tier_selection_state(
            tier, new_idx, next_c.name, set_active_tab=False, set_selected_additive=(tier == "tier1"),
        )
        apply_candidate_to_session(
            next_c, eff_salt, eff_doe, eff_n, eff_rack, eff_vol, eff_conc,
            next_c.parent_baseline_electrolyte or parent_electrolyte_input,
        )
        return

    for key in _TIER_SPECS[tier].clear_keys:
        st.session_state.pop(key, None)
    if tier == "tier1":
        t2_list = get_tier_candidates("tier2")
        if t2_list:
            next_t2 = t2_list[0]
            st.session_state["selected_tier2_name"] = next_t2.name
            apply_candidate_to_session(
                next_t2, eff_salt, eff_doe, eff_n, eff_rack, eff_vol, eff_conc,
                next_t2.parent_baseline_electrolyte or parent_electrolyte_input,
            )
            return
        if not is_demo:
            for k in (
                "selected_additive_name", "custom_additive_name", "custom_smiles",
                "tab2_custom_additive_name_input", "tab2_custom_smiles_input",
            ):
                st.session_state[k] = ""
            st.session_state.pop("custom_formulation_plan", None)
            st.session_state.pop("custom_dispensing_schedule", None)
        st.session_state.pop("extracted_formulation_plan", None)
        st.session_state.pop("extracted_dispensing_schedule", None)
    st.rerun()


def _apply_modal_merge_choice(selected_mode: Optional[str] = None) -> None:
    """Apply Append vs Replace modal choice without popping mounted outer widget keys."""
    if not st.session_state.get("has_merge_conflict_prompt"):
        return
    mode = selected_mode or st.session_state.get("modal_extraction_merge_mode_radio")
    if mode == tr("upload_mode_replace"):
        new_t1 = [_ensure_candidate_provenance(c) for c in st.session_state.get("_pending_extracted_t1_cands", [])]
        new_t2 = [_ensure_candidate_provenance(c, "curated") for c in st.session_state.get("_pending_extracted_t2_cands", [])]
        set_tier_candidates("tier1", new_t1)
        set_tier_candidates("tier2", new_t2)
        if new_t1:
            sync_tier_selection_state("tier1", 0, new_t1[0].name, set_active_tab=False, set_selected_additive=True)
        if new_t2:
            sync_tier_selection_state("tier2", 0, new_t2[0].name, set_active_tab=False)
    else:
        merged_t1 = [_ensure_candidate_provenance(c) for c in st.session_state.get("_merged_extracted_t1_cands", [])]
        merged_t2 = [_ensure_candidate_provenance(c, "curated") for c in st.session_state.get("_merged_extracted_t2_cands", [])]
        set_tier_candidates("tier1", merged_t1)
        set_tier_candidates("tier2", merged_t2)


def _merge_tier1_lists(
    existing_t1: List[CandidateMolecule], t1_norm: List[CandidateMolecule],
) -> Tuple[List[CandidateMolecule], bool]:
    new_keys = {_condition_key(tc) for tc in t1_norm}
    ex_keys = {_condition_key(c): c for c in existing_t1}
    has_distinct = any(k not in new_keys for k in ex_keys)
    if not existing_t1:
        return list(t1_norm), False
    merged = list(existing_t1)
    for tc in t1_norm:
        ckey = _condition_key(tc)
        if ckey not in ex_keys:
            merged.insert(0, tc)
            ex_keys[ckey] = tc
        else:
            existing_item = ex_keys[ckey]
            metric_tc = getattr(tc, "similarity_metric", "") or ""
            if metric_tc in ("Direct Literature Extraction", "Batch PDF Ingestion") or getattr(
                tc, "provenance", None
            ) in ("batch_pdf", "online_mined"):
                existing_item.similarity_metric = metric_tc
                existing_item.rationale = tc.rationale
                if getattr(tc, "provenance", None):
                    existing_item.provenance = tc.provenance
    return merged, has_distinct


def _merge_candidates_into_session(
    t1_new: List[Any], t2_new: List[Any],
    prompt_on_conflict: bool = True, provenance: Optional[str] = None,
) -> None:
    """Merge discovered/extracted candidates into session state, staging Append-vs-Replace conflicts."""
    t1_norm = [_ensure_candidate_provenance(tc, default_provenance=provenance) for tc in (t1_new or [])]
    t2_norm = [_ensure_candidate_provenance(tc, default_provenance="curated") for tc in (t2_new or [])]

    if st.session_state.get("has_merge_conflict_prompt") and st.session_state.get("_prior_existing_t1_cands"):
        existing_t1: List[CandidateMolecule] = list(st.session_state.get("_prior_existing_t1_cands", []))
        existing_t2: List[CandidateMolecule] = list(st.session_state.get("_prior_existing_t2_cands", []))
    else:
        existing_t1, existing_t2 = get_tier_candidates("tier1"), get_tier_candidates("tier2")

    merged_t1, has_distinct = _merge_tier1_lists(existing_t1, t1_norm)
    ex_t2_names = {c.name.lower() for c in existing_t2}
    merged_t2 = list(existing_t2)
    for tc in t2_norm:
        if tc.name.lower() not in ex_t2_names:
            merged_t2.insert(0, tc)
            ex_t2_names.add(tc.name.lower())

    set_tier_candidates("tier1", merged_t1)
    set_tier_candidates("tier2", merged_t2)

    if has_distinct and t1_norm and prompt_on_conflict:
        st.session_state["_prior_existing_t1_cands"] = existing_t1
        st.session_state["_prior_existing_t2_cands"] = existing_t2
        st.session_state["_pending_extracted_t1_cands"] = list(t1_norm)
        st.session_state["_pending_extracted_t2_cands"] = list(t2_norm)
        st.session_state["_merged_extracted_t1_cands"] = list(merged_t1)
        st.session_state["_merged_extracted_t2_cands"] = list(merged_t2)
        st.session_state["has_merge_conflict_prompt"] = True
        st.session_state["show_formulation_reminder_modal"] = True
        st.session_state.pop("modal_extraction_merge_mode_radio", None)
    else:
        st.session_state["has_merge_conflict_prompt"] = False
