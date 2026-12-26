"""
Declarative Multi-Electrolyte Compatibility Matrix & Localized Chemoinformatic Rationale.

Stores canonical status/effectiveness codes (``status_code`` / ``eff_code``) alongside
``locales/{en,fr,zh}.json``-backed mechanistic notes and summaries while preserving
backward-compatible ``COMPATIBILITY_MATRIX`` and ``lang="en"`` defaults.
"""

from __future__ import annotations

import math
from typing import Any, Dict, FrozenSet, Optional, Sequence, Tuple

from rdkit import Chem

from discovery.chem.descriptors import (
    _ESOL_MAX_LOGS,
    _ESOL_MIN_LOGS,
    calculate_delaney_esol,
    detect_functional_groups,
    is_esol_applicable,
)
from discovery.chem.registry import SUPPORTED_SALTS
from discovery.chem.salt_parser import normalize_baseline_salt
from localization import SUPPORTED_LANGUAGES, get_text
from models import ElectrolyteCompatibilityDetail

PRIMARY_GROUP_PRIORITY: Tuple[str, ...] = (
    "polyol",
    "amide_urea",
    "thiocarbonyl",
    "quaternary_ammonium",
    "sulfoxide",
    "ether_polyether",
    "carboxylate",
)
_ZNSO4_VALIDATED_GROUPS: FrozenSet[str] = frozenset(PRIMARY_GROUP_PRIORITY)
_VALID_STATUS_CODES: FrozenSet[str] = frozenset({"validated", "highly_compatible", "compatible", "caution"})

_SALT_KEY_SLUGS: Dict[str, str] = {
    "ZnSO4": "znso4",
    "Zn(OTf)2": "znotf2",
    "Zn(ClO4)2": "znclo42",
    "Zn(TFSI)2": "zntfsi2",
    "ZnCl2": "zncl2",
    "Zn(CH3COO)2": "znch3coo2",
}

# Canonical compatibility matrix codes: primary_group -> salt -> (status_code, eff_code)
COMPATIBILITY_MATRIX_CODES: Dict[str, Dict[str, Tuple[str, str]]] = {
    "polyol": {
        "ZnSO4": ("highly_compatible", "high"),
        "Zn(OTf)2": ("highly_compatible", "high"),
        "Zn(ClO4)2": ("highly_compatible", "high"),
        "Zn(TFSI)2": ("highly_compatible", "high"),
        "ZnCl2": ("compatible", "moderate"),
        "Zn(CH3COO)2": ("compatible", "moderate"),
    },
    "amide_urea": {
        "ZnSO4": ("highly_compatible", "high"),
        "Zn(OTf)2": ("highly_compatible", "high"),
        "Zn(ClO4)2": ("highly_compatible", "high"),
        "Zn(TFSI)2": ("highly_compatible", "high"),
        "ZnCl2": ("highly_compatible", "high"),
        "Zn(CH3COO)2": ("compatible", "moderate"),
    },
    "thiocarbonyl": {
        "ZnSO4": ("highly_compatible", "high"),
        "Zn(OTf)2": ("highly_compatible", "high"),
        "Zn(ClO4)2": ("compatible", "moderate"),
        "Zn(TFSI)2": ("compatible", "moderate"),
        "ZnCl2": ("caution", "conditional"),
        "Zn(CH3COO)2": ("compatible", "moderate"),
    },
    "quaternary_ammonium": {
        "ZnSO4": ("highly_compatible", "high"),
        "Zn(OTf)2": ("highly_compatible", "high"),
        "Zn(ClO4)2": ("highly_compatible", "high"),
        "Zn(TFSI)2": ("caution", "conditional"),
        "ZnCl2": ("compatible", "moderate"),
        "Zn(CH3COO)2": ("compatible", "moderate"),
    },
    "sulfoxide": {
        "ZnSO4": ("highly_compatible", "high"),
        "Zn(OTf)2": ("highly_compatible", "high"),
        "Zn(ClO4)2": ("highly_compatible", "high"),
        "Zn(TFSI)2": ("highly_compatible", "high"),
        "ZnCl2": ("compatible", "moderate"),
        "Zn(CH3COO)2": ("compatible", "moderate"),
    },
    "ether_polyether": {
        "ZnSO4": ("highly_compatible", "high"),
        "Zn(OTf)2": ("highly_compatible", "high"),
        "Zn(ClO4)2": ("highly_compatible", "high"),
        "Zn(TFSI)2": ("highly_compatible", "high"),
        "ZnCl2": ("compatible", "moderate"),
        "Zn(CH3COO)2": ("compatible", "moderate"),
    },
    "carboxylate": {
        "ZnSO4": ("highly_compatible", "high"),
        "Zn(OTf)2": ("highly_compatible", "high"),
        "Zn(ClO4)2": ("compatible", "moderate"),
        "Zn(TFSI)2": ("compatible", "moderate"),
        "ZnCl2": ("caution", "conditional"),
        "Zn(CH3COO)2": ("highly_compatible", "high"),
    },
    "general": {
        "ZnSO4": ("compatible", "moderate"),
        "Zn(OTf)2": ("compatible", "moderate"),
        "Zn(ClO4)2": ("compatible", "moderate"),
        "Zn(TFSI)2": ("compatible", "moderate"),
        "ZnCl2": ("compatible", "moderate"),
        "Zn(CH3COO)2": ("compatible", "moderate"),
    },
}

# Backward-compatible English matrix view: primary_group -> salt -> (status, expected_effectiveness, notes)
COMPATIBILITY_MATRIX: Dict[str, Dict[str, Tuple[str, str, str]]] = {
    group: {
        salt: (
            get_text(f"compat_status_{status_code}", lang="en"),
            get_text(f"compat_eff_{eff_code}", lang="en"),
            get_text(f"compat_note_{group}_{_SALT_KEY_SLUGS[salt]}", lang="en"),
        )
        for salt, (status_code, eff_code) in salt_map.items()
    }
    for group, salt_map in COMPATIBILITY_MATRIX_CODES.items()
}


def _build_known_generated_compat_summaries() -> FrozenSet[str]:
    summary_keys = (
        [f"compat_summary_znso4_{grp}" for grp in COMPATIBILITY_MATRIX_CODES]
        + [f"compat_summary_salt_{slug}" for salt, slug in _SALT_KEY_SLUGS.items() if salt != "ZnSO4"]
        + ["compat_summary_unspecified", "compat_default_fallback", "compat_unassessed_no_structure"]
    )
    known = {"Baseline unassessed", "Unassessed (chemical structure not provided)", "Compatible across zinc salt systems"}
    for lang in SUPPORTED_LANGUAGES:
        for key in summary_keys:
            known.add(get_text(key, lang=lang))
    return frozenset(known)


_KNOWN_GENERATED_COMPAT_SUMMARIES: FrozenSet[str] = _build_known_generated_compat_summaries()


def select_primary_group(groups: Sequence[str]) -> str:
    """Return the dominant electrochemical functional group according to mechanistic priority."""
    for candidate in PRIMARY_GROUP_PRIORITY:
        if candidate in groups:
            return candidate
    return "general"


def resolve_compatibility_status_code(detail: ElectrolyteCompatibilityDetail) -> str:
    """Return canonical status_code ('validated'|'highly_compatible'|'compatible'|'caution')."""
    raw_code = (detail.status_code or "").strip().lower()
    if raw_code in _VALID_STATUS_CODES:
        return raw_code
    status_str = (detail.status or "").strip()
    if any(status_str == get_text("compat_status_validated", lang=lg) for lg in SUPPORTED_LANGUAGES):
        return "validated"
    if any(status_str == get_text("compat_status_highly_compatible", lang=lg) for lg in SUPPORTED_LANGUAGES):
        return "highly_compatible"
    if "Caution" in status_str or any(
        status_str == get_text("compat_status_caution", lang=lg) for lg in SUPPORTED_LANGUAGES
    ):
        return "caution"
    return "compatible"


def assess_electrolyte_compatibility(
    mol: Any,
    baseline_electrolyte: Optional[str] = None,
    lang: str = "en",
) -> Tuple[str, Dict[str, ElectrolyteCompatibilityDetail]]:
    """
    Evaluate compatibility and expected electrochemical effectiveness across all
    6 major aqueous ZIB electrolyte chemistries via ``COMPATIBILITY_MATRIX_CODES``
    and localized ``locales/*.json`` entries.

    Returns:
        ``(electrolyte_compatibility_note, electrolyte_compatibility_breakdown)``
    """
    resolved_lang = (lang or "en").strip().lower()
    primary = select_primary_group(detect_functional_groups(mol))
    baseline_salt = normalize_baseline_salt(baseline_electrolyte)
    salt_codes = COMPATIBILITY_MATRIX_CODES[primary]

    breakdown: Dict[str, ElectrolyteCompatibilityDetail] = {}
    for salt in SUPPORTED_SALTS:
        if salt == baseline_salt:
            status_code, eff_code = "validated", "high"
            if salt == "ZnSO4" and primary in _ZNSO4_VALIDATED_GROUPS:
                notes = get_text(f"compat_val_znso4_{primary}", lang=resolved_lang)
            else:
                notes = get_text(f"compat_val_other_{primary}", lang=resolved_lang, salt=salt)
        else:
            status_code, eff_code = salt_codes[salt]
            notes = get_text(f"compat_note_{primary}_{_SALT_KEY_SLUGS[salt]}", lang=resolved_lang)

        breakdown[salt] = ElectrolyteCompatibilityDetail(
            salt=salt,
            status=get_text(f"compat_status_{status_code}", lang=resolved_lang),
            expected_effectiveness=get_text(f"compat_eff_{eff_code}", lang=resolved_lang),
            notes=notes,
            status_code=status_code,
            eff_code=eff_code,
        )

    if baseline_salt == "ZnSO4":
        note = get_text(f"compat_summary_znso4_{primary}", lang=resolved_lang)
    elif baseline_salt is not None and baseline_salt in _SALT_KEY_SLUGS:
        note = get_text(f"compat_summary_salt_{_SALT_KEY_SLUGS[baseline_salt]}", lang=resolved_lang)
    else:
        note = get_text("compat_summary_unspecified", lang=resolved_lang)

    return note, breakdown


def localize_candidate_compatibility_note(cand: Any, *, lang: str = "en") -> str:
    """Dynamically localize a session-cached candidate's compatibility summary for `lang`."""
    resolved_lang = (lang or "en").strip().lower()
    raw_note = str(getattr(cand, "electrolyte_compatibility_note", None) or "").strip()
    raw_smiles = str(getattr(cand, "smiles", None) or "").strip()
    baseline = getattr(cand, "parent_baseline_electrolyte", None)

    mol = Chem.MolFromSmiles(raw_smiles) if raw_smiles else None
    if mol is not None and int(mol.GetNumAtoms()) == 0:
        mol = None

    if raw_note and raw_note not in _KNOWN_GENERATED_COMPAT_SUMMARIES and resolved_lang == "en":
        return raw_note
    if mol is not None:
        note, _ = assess_electrolyte_compatibility(mol, baseline_electrolyte=baseline, lang=resolved_lang)
        return note
    if raw_note == "Unassessed (chemical structure not provided)":
        return get_text("compat_unassessed_no_structure", lang=resolved_lang)
    if raw_note and raw_note not in _KNOWN_GENERATED_COMPAT_SUMMARIES:
        return raw_note
    return get_text("compat_default_fallback", lang=resolved_lang)


def generate_chemoinformatic_rationale(
    cand_name: str,
    cand_mol: Optional[Any],
    parent_name: str,
    similarity_score: float,
    logs: Optional[float] = None,
    lang: str = "en",
) -> Dict[str, str]:
    """
    Generate localized chemoinformatic rationale for Tier 2 AI-suggested novel analogues
    using ``localization.py`` translation keys across EN/FR/ZH.

    Strictly gates Delaney ESOL saturation statements on ``is_esol_applicable`` so ionic salts,
    zwitterions, inorganics, gases, and macromolecules never emit unphysical saturation figures.
    """
    resolved_lang = (lang or "en").strip().lower()
    groups = detect_functional_groups(cand_mol, name=cand_name) if (cand_mol or cand_name) else ["general"]
    primary = select_primary_group(groups)

    esol_ok = False
    esol_reason = get_text("esol_reason_outside_domain", lang=resolved_lang)
    valid_logs: Optional[float] = None
    if cand_mol is not None:
        esol_ok, esol_reason = is_esol_applicable(cand_mol, logs, lang=resolved_lang)
        if esol_ok:
            valid_logs = logs if logs is not None else calculate_delaney_esol(cand_mol)
            if valid_logs is None:
                esol_ok = False
    elif logs is not None and math.isfinite(float(logs)) and _ESOL_MIN_LOGS < float(logs) <= _ESOL_MAX_LOGS:
        esol_ok = True
        valid_logs = float(logs)

    theor_sat_mm: Optional[float] = None
    hard_ceil_mm: Optional[float] = None
    if esol_ok and valid_logs is not None:
        theor_sat_mm = round((10.0 ** valid_logs) * 1000.0, 1)
        hard_ceil_mm = round(0.80 * theor_sat_mm, 1)

    anchor_txt = get_text(
        "rationale_anchored_to",
        lang=resolved_lang,
        parent=parent_name,
        score=f"{similarity_score:.2f}",
    )
    motif_txt = get_text(f"fg_rationale_{primary}", lang=resolved_lang)

    if not esol_ok or valid_logs is None or theor_sat_mm is None or hard_ceil_mm is None:
        hypo_txt = get_text(
            "hypothesis_esol_outside",
            lang=resolved_lang,
            parent=parent_name,
            reason=esol_reason,
        )
    elif valid_logs > 1.0:
        hypo_txt = get_text(
            "hypothesis_ultra_high_solubility",
            lang=resolved_lang,
            parent=parent_name,
        )
    elif valid_logs > -2.0:
        hypo_txt = get_text(
            "hypothesis_high_solubility",
            lang=resolved_lang,
            parent=parent_name,
            ceiling=theor_sat_mm,
        )
    else:
        hypo_txt = get_text(
            "hypothesis_esol_capped",
            lang=resolved_lang,
            parent=parent_name,
            ceiling=hard_ceil_mm,
        )

    full_txt = f"{anchor_txt} {motif_txt} {hypo_txt}"
    return {
        "parent_anchor": anchor_txt,
        "functional_motifs": motif_txt,
        "physical_hypothesis": hypo_txt,
        "full_rationale": full_txt,
    }


__all__ = [
    "COMPATIBILITY_MATRIX",
    "COMPATIBILITY_MATRIX_CODES",
    "PRIMARY_GROUP_PRIORITY",
    "assess_electrolyte_compatibility",
    "generate_chemoinformatic_rationale",
    "localize_candidate_compatibility_note",
    "resolve_compatibility_status_code",
    "select_primary_group",
]
