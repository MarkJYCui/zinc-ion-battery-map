"""Backward-compatible UI Components Facade & Bounded RDKit/Template Caches."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.DataStructs import TanimotoSimilarity

try:
    from rdkit.Chem import Draw as _RDKitDraw
except ImportError:
    _RDKitDraw = None

Draw: Any = _RDKitDraw

from discovery.additive_importer import generate_template_csv, generate_template_xlsx
from discovery.formula_utils import get_chemical_formula
from discovery.similarity import RDKitSimilarityEngine, get_morgan_fingerprint, is_esol_applicable
from localization import get_text
from ui.deck.candidate_state import (
    PAGE_SIZE,
    _EDIT_UNIT_OPTIONS,
    _VALID_PROVENANCES,
    _VERIFIED_SAMPLE_EXTRACTION_PATH,
    _apply_card_candidate,
    _apply_modal_merge_choice,
    _ensure_candidate_provenance,
    _load_verified_demo_candidates,
    _merge_candidates_into_session,
    _resolve_candidate_concentration_mM,
    apply_candidate_to_session,
    get_all_additives,
    remove_candidate_at,
)
from ui.deck.card_deck import render_two_tier_card_deck
from ui.deck.dialogs import (
    _render_edit_additive_popover,
    _render_post_extraction_reminder_dialog,
    _render_upload_popover,
    is_formulation_reminder_hidden,
)
from ui.deck.dossier import _render_candidate_chemical_dossier
from ui.helpers import compute_esol_saturation_bounds, escape_with_safe_bold as _escape_with_safe_bold
from ui.i18n import format_fg_label

logger = logging.getLogger(__name__)

SIMILARITY_POOL_COLUMN_SPECS: Tuple[Tuple[str, str], ...] = (
    ("Candidate Molecule", "sim_col_candidate_molecule"),
    ("Tanimoto Similarity", "sim_col_tanimoto_similarity"),
    ("Chemical Formula", "sim_col_chemical_formula"),
    ("Delaney ESOL (LogS)", "sim_col_delaney_esol"),
    ("Aqueous Saturation (mM)", "sim_col_aqueous_saturation"),
    ("80% Ceiling (mM)", "sim_col_esol_ceiling_80"),
    ("MW (g/mol)", "sim_col_mw"),
    ("cLogP", "sim_col_clogp"),
    ("Primary Functional Group", "sim_col_primary_fg"),
)


def get_similarity_pool_column_labels(lang: str = "en") -> Dict[str, str]:
    """Return localized display labels for all 9 Curated Similarity Pool columns."""
    return {col_key: get_text(loc_key, lang=lang) for col_key, loc_key in SIMILARITY_POOL_COLUMN_SPECS}


def _pool_item_esol(item: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    desc = item["descriptors"]
    esol = desc.get("logs") if desc else None
    esol_ok = bool(desc.get("esol_applicable")) and esol is not None if desc else False
    if not esol_ok and esol is not None:
        esol_ok, _ = is_esol_applicable(item["mol"], esol)
    sat_mm, ceiling_mm = compute_esol_saturation_bounds(esol, esol_applicable=esol_ok)
    return (esol if esol_ok else None), sat_mm, ceiling_mm


@st.cache_resource(max_entries=1, ttl=3600)
def get_similarity_engine() -> RDKitSimilarityEngine:
    """Return a cached singleton RDKitSimilarityEngine with precomputed pool descriptors."""
    return RDKitSimilarityEngine()


@st.cache_data(max_entries=4, ttl=3600)
def cached_generate_template_csv() -> bytes:
    return generate_template_csv()


@st.cache_data(max_entries=4, ttl=3600)
def cached_generate_template_xlsx() -> bytes:
    return generate_template_xlsx()


@st.cache_data(max_entries=12, ttl=3600)
def get_curated_molecules_df(lang: str = "en") -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for item in get_similarity_engine().pool_mols:
        desc, fg = item["descriptors"], item["functional_groups"]
        esol, sat_mm, ceiling_mm = _pool_item_esol(item)
        fg_labels = (
            [format_fg_label(g, lang=lang) for g in fg] if fg else [format_fg_label("general", lang=lang)]
        )
        rows.append({
            "Name": item["name"],
            "Chemical Formula": get_chemical_formula(item["smiles"], item["name"]),
            "ESOL LogS": esol,
            "Saturation (mM)": sat_mm,
            "80% Ceiling (mM)": ceiling_mm,
            "MW (g/mol)": desc["molecular_weight"] if desc else 0.0,
            "cLogP": desc["logp"] if desc else 0.0,
            "TPSA (Å²)": desc["tpsa"] if desc else 0.0,
            "HBD": desc["hbd"] if desc else 0,
            "HBA": desc["hba"] if desc else 0,
            "Rotatable Bonds": desc["rotatable_bonds"] if desc else 0,
            "Functional Groups": ", ".join(fg_labels),
        })
    return pd.DataFrame(rows)


@st.cache_data(max_entries=256, ttl=3600)
def render_rdkit_mol_image(smiles: str, width: int = 420, height: int = 240) -> Any:
    if Draw is None or not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        return Draw.MolToImage(mol, size=(width, height)) if mol is not None else None
    except (ValueError, RuntimeError, TypeError) as exc:
        logger.debug("RDKit 2D image rendering failed for SMILES %r: %s", smiles, exc)
        return None


@st.cache_data(max_entries=128, ttl=3600)
def compute_similarity_ranking(target_smiles: str, lang: str = "en") -> pd.DataFrame:
    target_mol = Chem.MolFromSmiles(target_smiles)
    if target_mol is None:
        return pd.DataFrame()
    target_fp = get_morgan_fingerprint(target_mol, standardize_core=False)
    records: List[Dict[str, Any]] = []
    for item in get_similarity_engine().pool_mols:
        desc, fg = item["descriptors"], item["functional_groups"]
        esol, sat_mm, ceiling_mm = _pool_item_esol(item)
        primary_fg_key = fg[0] if fg else "general"
        records.append({
            "Candidate Molecule": item["name"],
            "Tanimoto Similarity": round(float(TanimotoSimilarity(target_fp, item["fp"])), 4),
            "Chemical Formula": get_chemical_formula(item["smiles"], item["name"]),
            "Delaney ESOL (LogS)": esol,
            "Aqueous Saturation (mM)": sat_mm,
            "80% Ceiling (mM)": ceiling_mm,
            "MW (g/mol)": desc["molecular_weight"] if desc else 0.0,
            "cLogP": desc["logp"] if desc else 0.0,
            "Primary Functional Group": format_fg_label(primary_fg_key, lang=lang),
        })
    return pd.DataFrame(records).sort_values(by="Tanimoto Similarity", ascending=False).reset_index(drop=True)


__all__ = [
    "PAGE_SIZE", "_EDIT_UNIT_OPTIONS", "_VALID_PROVENANCES", "_VERIFIED_SAMPLE_EXTRACTION_PATH",
    "SIMILARITY_POOL_COLUMN_SPECS", "get_similarity_pool_column_labels",
    "_escape_with_safe_bold", "_ensure_candidate_provenance", "_resolve_candidate_concentration_mM",
    "_load_verified_demo_candidates", "get_all_additives", "get_similarity_engine",
    "cached_generate_template_csv", "cached_generate_template_xlsx", "get_curated_molecules_df",
    "render_rdkit_mol_image", "compute_similarity_ranking", "apply_candidate_to_session",
    "remove_candidate_at", "_apply_card_candidate", "_apply_modal_merge_choice",
    "_merge_candidates_into_session", "is_formulation_reminder_hidden",
    "_render_post_extraction_reminder_dialog", "_render_upload_popover",
    "_render_edit_additive_popover", "_render_candidate_chemical_dossier", "render_two_tier_card_deck",
]
