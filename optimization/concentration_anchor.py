"""
Electrolyte-Aware Concentration Anchoring Engine for Zinc-Ion Batteries (ZIB).
Module 2: Autonomous Design of Experiments (DoE) & Robotic Dispensing.

Dynamically shifts additive anchor concentrations, establishes realistic exploration
windows, and enforces aqueous solubility ceilings (Delaney ESOL) when transferring
literature-reported additives to alternative electrolyte chemistries.
Also provides the canonical Phase 1 -> Phase 2 formulation input & unit resolver.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple, Union

from rdkit import Chem
from rdkit.Chem import Descriptors

from core.formulation_utils import validate_finite_float
from discovery.chem.salt_parser import parse_salt_with_molarity
from discovery.formula_utils import parse_and_convert_concentration
from discovery.similarity import (
    calculate_delaney_esol,
    detect_functional_groups,
    is_esol_applicable,
)
from localization import get_text
from models import (
    CandidateMolecule,
    ConcentrationAnchor,
    ExtractedAdditive,
    ExtractionResult,
)

logger = logging.getLogger(__name__)

# Maximum physical aqueous solubility bound matching Delaney ESOL domain (pure water ~55.5 M -> log10 ~ 1.744)
_ESOL_MIN_LOGS = -10.0
_ESOL_MAX_LOGS = 1.74

CANONICAL_ELECTROLYTE_PROFILES: Dict[str, Dict[str, Any]] = {
    "ZnSO4": {
        "salt_name": "ZnSO4",
        "display_name": "Zinc Sulfate (Standard Baseline)",
        "default_molarity": 2.0,
        "molarity_range": [1.0, 3.0],
        "default_stock_molarity": 3.5,
        "anion_type": "sulfate",
        "description": "Conventional baseline chemistry; prone to basic zinc sulfate (BZS) byproduct passivation.",
    },
    "Zn(OTf)2": {
        "salt_name": "Zn(OTf)2",
        "display_name": "Zinc Trifluoromethanesulfonate / Triflate",
        "default_molarity": 1.0,
        "molarity_range": [0.5, 2.5],
        "default_stock_molarity": 3.0,
        "anion_type": "triflate",
        "description": "Fluorinated interphase chemistry; bulky OTf⁻ anions decompose to form ZnF₂-rich protective SEI.",
    },
    "Zn(ClO4)2": {
        "salt_name": "Zn(ClO4)2",
        "display_name": "Zinc Perchlorate",
        "default_molarity": 2.0,
        "molarity_range": [1.0, 3.5],
        "default_stock_molarity": 4.0,
        "anion_type": "perchlorate",
        "description": "Weakly coordinating anion enabling ultrafast Zn²⁺ desolvation kinetics and high rate capability.",
    },
    "Zn(TFSI)2": {
        "salt_name": "Zn(TFSI)2",
        "display_name": "Zinc Bis(trifluoromethanesulfonyl)imide (WiSE)",
        "default_molarity": 4.0,
        "molarity_range": [2.0, 7.5],
        "default_stock_molarity": 8.0,
        "anion_type": "tfsi",
        "description": "Water-in-salt / high-concentration fluorinated electrolyte; wide electrochemical stability window.",
    },
    "ZnCl2": {
        "salt_name": "ZnCl2",
        "display_name": "Zinc Chloride (Concentrated / Complexation)",
        "default_molarity": 5.0,
        "molarity_range": [2.0, 10.0],
        "default_stock_molarity": 12.0,
        "anion_type": "chloride",
        "description": "High ionic strength, chlorozinc complexation ([ZnCl₄]²⁻); prone to EDL compaction and high viscosity.",
    },
    "Zn(CH3COO)2": {
        "salt_name": "Zn(CH3COO)2",
        "display_name": "Zinc Acetate (Buffer)",
        "default_molarity": 1.0,
        "molarity_range": [0.5, 1.8],
        "default_stock_molarity": 2.0,
        "anion_type": "acetate",
        "description": "Mild pH-buffered electrolyte (~5-6); suppresses HER while maintaining stable complexation equilibrium (<= 1.8 M keeps room-temperature 2.0 M stock feasible).",
    },
}

DEMAND_RATIOS: Dict[str, float] = {
    "ZnSO4": 1.0,
    "Zn(OTf)2": 0.7,
    "Zn(ClO4)2": 0.9,
    "Zn(TFSI)2": 0.6,
    "ZnCl2": 1.2,
    "Zn(CH3COO)2": 0.9,
}

ELECTROLYTE_SCALING_RULES: Dict[str, Dict[str, Any]] = {
    "polyol": {
        "Zn(OTf)2": {
            "factor": 0.7,
            "rationale": (
                "Synergistic OTf⁻ solvation participation: Bulky triflate anions reconstruct the inner Zn²⁺ "
                "solvation sheath and promote in situ ZnF₂ interphase formation, reducing the required polyol additive dosage by ~30%."
            ),
        },
        "Zn(TFSI)2": {
            "trace_factor": 0.6,
            "cosolvent_factor": 0.8,
            "rationale_trace": (
                "Water-in-salt (WiSE) Zn(TFSI)₂ regime: Free water activity is severely constrained (~1.8 H₂O:Zn²⁺), "
                "drastically decreasing the quantity of bulk water molecules needing additive solvation coordination."
            ),
            "rationale_cosolvent": (
                "Co-solvent WiSE regime: Formulates hybrid organic-aqueous solvate; moderate concentration "
                "reduction to maintain broad electrochemical stability window."
            ),
        },
        "ZnCl2": {
            "factor": 1.2,
            "rationale": (
                "Rich chlorozinc complex anions ([ZnCl₄]²⁻) increase solution viscosity; moderate polyol dosage "
                "elevation promotes uniform fluidic transport and suppresses dendritic growth."
            ),
        },
        "Zn(ClO4)2": {
            "factor": 0.9,
            "rationale": (
                "Weakly coordinating perchlorate anions induce ultra-fast desolvation kinetics; polyol regulates "
                "water activity without impeding charge-transfer dynamics."
            ),
        },
        "Zn(CH3COO)2": {
            "factor": 0.9,
            "rationale": (
                "Acetate buffer stabilizes electrolyte pH (~5–6); polyol coordinates residual free water while "
                "respecting buffer equilibrium."
            ),
        },
    },
    "quaternary_ammonium": {
        "ZnCl2": {
            "factor": 1.75,
            "rationale": (
                "High ionic strength in concentrated ZnCl₂ (5.0 M) drastically compacts the electrical double "
                "layer (EDL). A 1.75x multiplier is applied to maintain effective dynamic electrostatic shielding against dendrites."
            ),
        },
        "Zn(TFSI)2": {
            "factor": 0.5,
            "rationale": (
                "Precipitation risk alert: Bulky organic quaternary ammonium cations readily form insoluble "
                "hydrophobic [NR₄][TFSI] ion pairs with fluorinated TFSI⁻ anions; applying conservative 0.5x dosage "
                "and requiring experimental solubility verification (Delaney ESOL does not model ionic salts)."
            ),
        },
        "Zn(OTf)2": {
            "factor": 0.85,
            "rationale": (
                "Synergistic electrostatic shielding and OTf⁻ decomposition to form a robust organic-fluoride hybrid protective layer."
            ),
        },
        "Zn(ClO4)2": {
            "factor": 1.0,
            "rationale": "Dynamic electrostatic shielding balances non-coordinating perchlorate rapid tip growth.",
        },
        "Zn(CH3COO)2": {
            "factor": 1.0,
            "rationale": "Electrostatic shielding functions stably within acetate buffer matrix.",
        },
    },
    "thiocarbonyl": {
        "ZnCl2": {
            "factor": 1.5,
            "rationale": (
                "Competitive adsorption compensation: High nucleophilic Cl⁻ anion concentration competitively "
                "adsorbs on Zn (002) facets. A 1.5x additive multiplier is required to maintain preferential thiocarbonyl surface anchoring."
            ),
        },
        "Zn(OTf)2": {
            "factor": 0.8,
            "rationale": (
                "Dual interfacial protection: Thiocarbonyl sulfur adsorption directs planar (002) plating while "
                "OTf⁻ reduction generates a thin fluorinated interphase."
            ),
        },
        "Zn(TFSI)2": {
            "factor": 0.7,
            "rationale": "Interfacial leveling in fluorinated WiSE; lower free water allows reduced dosage.",
        },
        "Zn(ClO4)2": {
            "factor": 1.0,
            "rationale": "Thiocarbonyl moderates rapid deposition flux induced by non-coordinating ClO₄⁻ anions.",
        },
        "Zn(CH3COO)2": {
            "factor": 1.0,
            "rationale": "Thiocarbonyl operates harmoniously with acetate buffer without altering surface coordination.",
        },
    },
    "amide_urea": {
        "ZnCl2": {
            "factor": 1.2,
            "rationale": (
                "Intercalates into chlorozinc speciation network; forms deep eutectic solvates that reduce viscosity "
                "and eliminate dendrite initiation."
            ),
        },
        "Zn(TFSI)2": {
            "factor": 0.75,
            "rationale": (
                "Deep eutectic coordination with TFSI⁻ further suppresses free water activity, widening the cathodic "
                "electrochemical stability window."
            ),
        },
        "Zn(OTf)2": {
            "factor": 0.85,
            "rationale": "Amide carbonyl coordination works synergistically with OTf⁻ decomposition into a dense hybrid SEI.",
        },
        "Zn(ClO4)2": {
            "factor": 0.9,
            "rationale": "Carbonyl dipole regulates electric field and coordinates Zn²⁺, balancing perchlorate fast desolvation.",
        },
        "Zn(CH3COO)2": {
            "factor": 1.0,
            "rationale": "Amide co-exists stably with acetate buffer equilibrium.",
        },
    },
    "sulfoxide": {
        "ZnCl2": {
            "factor": 1.2,
            "rationale": "Sulfoxide coordinates Zn²⁺ in chlorozinc network to reduce viscosity.",
        },
        "Zn(OTf)2": {
            "factor": 0.8,
            "rationale": "Sulfoxide modifies solvation sheath synergistically with OTf⁻ anions.",
        },
        "Zn(TFSI)2": {
            "factor": 0.7,
            "rationale": "Sulfoxide binds residual free water in WiSE electrolyte.",
        },
        "Zn(ClO4)2": {
            "factor": 1.0,
            "rationale": "Standard solvation coordination alongside ClO₄⁻.",
        },
        "Zn(CH3COO)2": {
            "factor": 1.0,
            "rationale": "Functions stably with acetate buffer.",
        },
    },
}

_SCALING_RULE_LOCALE_KEYS: Dict[Tuple[str, str], str] = {
    ("polyol", "Zn(OTf)2"): "anchor_rule_polyol_znotf2",
    ("polyol", "ZnCl2"): "anchor_rule_polyol_zncl2",
    ("polyol", "Zn(ClO4)2"): "anchor_rule_polyol_znclo42",
    ("polyol", "Zn(CH3COO)2"): "anchor_rule_polyol_znch3coo2",
    ("quaternary_ammonium", "ZnCl2"): "anchor_rule_quaternary_ammonium_zncl2",
    ("quaternary_ammonium", "Zn(TFSI)2"): "anchor_rule_quaternary_ammonium_zntfsi2",
    ("quaternary_ammonium", "Zn(OTf)2"): "anchor_rule_quaternary_ammonium_znotf2",
    ("quaternary_ammonium", "Zn(ClO4)2"): "anchor_rule_quaternary_ammonium_znclo42",
    ("quaternary_ammonium", "Zn(CH3COO)2"): "anchor_rule_quaternary_ammonium_znch3coo2",
    ("thiocarbonyl", "ZnCl2"): "anchor_rule_thiocarbonyl_zncl2",
    ("thiocarbonyl", "Zn(OTf)2"): "anchor_rule_thiocarbonyl_znotf2",
    ("thiocarbonyl", "Zn(TFSI)2"): "anchor_rule_thiocarbonyl_zntfsi2",
    ("thiocarbonyl", "Zn(ClO4)2"): "anchor_rule_thiocarbonyl_znclo42",
    ("thiocarbonyl", "Zn(CH3COO)2"): "anchor_rule_thiocarbonyl_znch3coo2",
    ("amide_urea", "ZnCl2"): "anchor_rule_amide_urea_zncl2",
    ("amide_urea", "Zn(TFSI)2"): "anchor_rule_amide_urea_zntfsi2",
    ("amide_urea", "Zn(OTf)2"): "anchor_rule_amide_urea_znotf2",
    ("amide_urea", "Zn(ClO4)2"): "anchor_rule_amide_urea_znclo42",
    ("amide_urea", "Zn(CH3COO)2"): "anchor_rule_amide_urea_znch3coo2",
    ("sulfoxide", "ZnCl2"): "anchor_rule_sulfoxide_zncl2",
    ("sulfoxide", "Zn(OTf)2"): "anchor_rule_sulfoxide_znotf2",
    ("sulfoxide", "Zn(TFSI)2"): "anchor_rule_sulfoxide_zntfsi2",
    ("sulfoxide", "Zn(ClO4)2"): "anchor_rule_sulfoxide_znclo42",
    ("sulfoxide", "Zn(CH3COO)2"): "anchor_rule_sulfoxide_znch3coo2",
}

_PROFILE_DEFAULT_MOLARITIES: Dict[str, float] = {
    salt: float(cfg["default_molarity"]) for salt, cfg in CANONICAL_ELECTROLYTE_PROFILES.items()
}


def parse_salt_string(electrolyte_str: str) -> Tuple[str, float]:
    """Parse an electrolyte string into canonical zinc salt key and molarity (M)."""
    return parse_salt_with_molarity(
        electrolyte_str,
        default_molarities=_PROFILE_DEFAULT_MOLARITIES,
    )


def is_unspecified_electrolyte(val: Optional[str]) -> bool:
    """Return True if a baseline electrolyte string is missing or represents an unspecified placeholder."""
    if not val or not isinstance(val, str):
        return True
    low = val.strip().lower()
    return (not low) or ("unspecified" in low) or ("not reported" in low) or (low in {"none", "n/a", "unknown"})


def resolve_concentration_to_mM(
    value: Any,
    unit: Optional[str] = None,
    *,
    smiles: Optional[str] = None,
    mw: Optional[float] = None,
    raw_text: Optional[str] = None,
    fallback_conc_mM: float = 10.0,
    lang: str = "en",
) -> Tuple[float, float, str, bool, Optional[str]]:
    """Convert a reported additive concentration into mM using MW-aware conversion.

    Never silently relabels unconvertible non-molar units (`wt%`, `vol%`, molal `m`, `mg/mL` without MW)
    as `mM`: returns the original value & unit for honest provenance reporting alongside an explicit
    warning and safe fallback `conc_mM`.

    Returns:
        `(conc_mM, published_value, published_unit, is_molar_converted, warning_msg)`
    """
    resolved_lang = (lang or "en").strip().lower()
    valid_mw: Optional[float] = None
    if mw is not None and not isinstance(mw, bool):
        try:
            mw_f = float(mw)
            if math.isfinite(mw_f) and mw_f > 0.0:
                valid_mw = mw_f
        except (ValueError, TypeError):
            valid_mw = None

    if valid_mw is None and smiles:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None and mol.GetNumAtoms() > 0:
                mw_calc = float(Descriptors.MolWt(mol))
                if math.isfinite(mw_calc) and mw_calc > 0.0:
                    valid_mw = mw_calc
        except (TypeError, ValueError, RuntimeError) as exc:
            logger.debug("RDKit MW calculation failed for SMILES %r: %s", smiles, exc)
            valid_mw = None

    conv_val, conv_unit, is_molar = parse_and_convert_concentration(
        value=value,
        unit=unit,
        mw=valid_mw,
        raw_text=raw_text,
    )

    if conv_val is None:
        return (float(fallback_conc_mM), float(fallback_conc_mM), "mM", False, None)

    if is_molar:
        if conv_val > 0.0:
            return (float(conv_val), float(conv_val), "mM", True, None)
        warn = get_text(
            "conc_unit_warn_zero",
            lang=resolved_lang,
            fallback=f"{fallback_conc_mM:g}",
        )
        return (float(fallback_conc_mM), 0.0, "mM", False, warn)

    warn = get_text(
        "conc_unit_warn_unconvertible",
        lang=resolved_lang,
        unit=conv_unit,
        val=f"{conv_val:g}",
        fallback=f"{fallback_conc_mM:g}",
    )
    logger.warning(warn)
    return (float(fallback_conc_mM), float(conv_val), conv_unit, False, warn)


# =====================================================================
# Canonical Phase 1 -> Phase 2 Input Resolver (shared with orchestrator & CLI)
# =====================================================================

_RawExtractedFields = Tuple[
    str,              # additive_name
    Optional[str],    # smiles
    Optional[float],  # mw
    str,              # parent_electrolyte
    bool,             # has_reported_salt
    Any,              # raw_conc_value
    Optional[str],    # raw_conc_unit
    Optional[str],    # raw_conc_text
    Optional[float],  # esol_logs
]


def _extract_from_additive(additive: ExtractedAdditive) -> _RawExtractedFields:
    raw_val: Any = None
    raw_unit: Optional[str] = None
    raw_text: Optional[str] = None
    if additive.optimal_concentration is not None and additive.optimal_concentration.value is not None:
        raw_val = additive.optimal_concentration.value
        raw_unit = additive.optimal_concentration.unit
        raw_text = additive.optimal_concentration.raw_text
    elif additive.concentration_range_tested:
        c0 = additive.concentration_range_tested[0]
        if c0.value is not None:
            raw_val = c0.value
            raw_unit = c0.unit
            raw_text = c0.raw_text

    parent_elyte = "2 M ZnSO4"
    has_salt = False
    if additive.battery_context is not None and not is_unspecified_electrolyte(
        additive.battery_context.baseline_electrolyte
    ):
        parent_elyte = str(additive.battery_context.baseline_electrolyte)
        has_salt = True

    return additive.name, additive.smiles, None, parent_elyte, has_salt, raw_val, raw_unit, raw_text, None


def _extract_from_candidate(candidate: CandidateMolecule) -> _RawExtractedFields:
    mw = candidate.molecular_weight if candidate.molecular_weight > 0.0 else None
    parent_elyte = "2 M ZnSO4"
    has_salt = False
    if not is_unspecified_electrolyte(candidate.parent_baseline_electrolyte):
        parent_elyte = str(candidate.parent_baseline_electrolyte)
        has_salt = True
    raw_val = candidate.reported_concentration
    raw_unit = candidate.reported_concentration_unit if raw_val is not None else None
    return candidate.name, candidate.smiles, mw, parent_elyte, has_salt, raw_val, raw_unit, None, candidate.logs


def _extract_from_extraction_result(
    extraction: ExtractionResult,
    *,
    additive_index: int = 0,
    candidate_index: Optional[int] = None,
    additive_name_override: Optional[str] = None,
) -> _RawExtractedFields:
    if not extraction.additives and not extraction.candidate_molecules:
        raise ValueError("ExtractionResult contains no additives or candidate molecules.")

    if extraction.additives:
        if additive_index < 0 or additive_index >= len(extraction.additives):
            raise IndexError(
                f"additive_index {additive_index} out of range (found {len(extraction.additives)} additives)."
            )
        base = _extract_from_additive(extraction.additives[additive_index])
        base_name, base_smiles, base_mw, base_parent, base_has_salt, base_val, base_unit, base_text, base_esol = base
        if not base_smiles or base_mw is None:
            match_c = next(
                (c for c in extraction.candidate_molecules if c.name.lower() == base_name.lower()),
                None,
            )
            if match_c is not None:
                base_smiles = base_smiles or match_c.smiles
                if match_c.molecular_weight > 0.0:
                    base_mw = match_c.molecular_weight
    else:
        idx0 = 0 if candidate_index is None else candidate_index
        if idx0 < 0 or idx0 >= len(extraction.candidate_molecules):
            raise IndexError(
                f"candidate_index {idx0} out of range ({len(extraction.candidate_molecules)} candidates available)."
            )
        return _extract_from_candidate(extraction.candidate_molecules[idx0])

    if candidate_index is not None:
        if candidate_index < 0 or candidate_index >= len(extraction.candidate_molecules):
            raise IndexError(
                f"candidate_index {candidate_index} out of range "
                f"({len(extraction.candidate_molecules)} candidates available)."
            )
        c_name, c_smiles, c_mw, c_parent, c_has_salt, c_val, c_unit, _, c_esol = _extract_from_candidate(
            extraction.candidate_molecules[candidate_index]
        )
        return (
            c_name,
            c_smiles,
            c_mw,
            c_parent if c_has_salt else base_parent,
            c_has_salt or base_has_salt,
            c_val if c_val is not None else base_val,
            c_unit if c_val is not None else base_unit,
            None if c_val is not None else base_text,
            c_esol if c_esol is not None else base_esol,
        )

    if additive_name_override:
        ov_low = additive_name_override.strip().lower()
        matched_cand = next((c for c in extraction.candidate_molecules if c.name.lower() == ov_low), None)
        if matched_cand is not None:
            c_name, c_smiles, c_mw, c_parent, c_has_salt, c_val, c_unit, _, c_esol = _extract_from_candidate(
                matched_cand
            )
            return (
                c_name,
                c_smiles,
                c_mw,
                c_parent if c_has_salt else base_parent,
                c_has_salt or base_has_salt,
                c_val if c_val is not None else base_val,
                c_unit if c_val is not None else base_unit,
                None if c_val is not None else base_text,
                c_esol if c_esol is not None else base_esol,
            )
        matched_add = next((a for a in extraction.additives if a.name.lower() == ov_low), None)
        if matched_add is not None:
            a_name, a_smiles, a_mw, a_parent, a_has_salt, a_val, a_unit, a_text, a_esol = _extract_from_additive(
                matched_add
            )
            return (
                a_name,
                a_smiles,
                a_mw,
                a_parent if a_has_salt else base_parent,
                a_has_salt or base_has_salt,
                a_val if a_val is not None else base_val,
                a_unit if a_val is not None else base_unit,
                a_text if a_val is not None else base_text,
                a_esol,
            )
        return str(additive_name_override), None, None, base_parent, base_has_salt, base_val, base_unit, base_text, None

    return base_name, base_smiles, base_mw, base_parent, base_has_salt, base_val, base_unit, base_text, base_esol


def _extract_from_dict(payload: Dict[str, Any]) -> _RawExtractedFields:
    additive_name = str(payload.get("name") or payload.get("additive_name") or "Unknown Additive")
    smiles_val = payload.get("smiles")
    smiles = str(smiles_val) if smiles_val is not None else None

    mw: Optional[float] = None
    raw_mw = payload.get("molecular_weight", payload.get("mw"))
    if raw_mw is not None and not isinstance(raw_mw, bool):
        try:
            mw_f = float(raw_mw)
            if math.isfinite(mw_f) and mw_f > 0.0:
                mw = mw_f
        except (TypeError, ValueError):
            mw = None

    esol_logs: Optional[float] = None
    if payload.get("logs") is not None:
        try:
            logs_f = float(payload["logs"])
            if math.isfinite(logs_f):
                esol_logs = logs_f
        except (TypeError, ValueError):
            esol_logs = None

    raw_val: Any = None
    raw_unit: Optional[str] = None
    raw_text: Optional[str] = None
    opt_c = payload.get("optimal_concentration")
    if isinstance(opt_c, dict) and opt_c.get("value") is not None:
        raw_val = opt_c.get("value")
        raw_unit = opt_c.get("unit")
        raw_text = opt_c.get("raw_text")
    elif opt_c is not None and not isinstance(opt_c, dict):
        raw_val = opt_c
        raw_unit = payload.get("unit")
    elif payload.get("reported_concentration") is not None:
        raw_val = payload.get("reported_concentration")
        raw_unit = payload.get("reported_concentration_unit") or payload.get("unit")
    elif payload.get("published_concentration") is not None:
        raw_val = payload.get("published_concentration")
        raw_unit = payload.get("published_unit") or payload.get("unit") or "mM"
    elif payload.get("published_conc_mM") is not None:
        raw_val = payload.get("published_conc_mM")
        raw_unit = payload.get("published_unit") or "mM"

    parent_elyte = "2 M ZnSO4"
    has_salt = False
    b_ctx = payload.get("battery_context")
    if isinstance(b_ctx, dict) and not is_unspecified_electrolyte(b_ctx.get("baseline_electrolyte")):
        parent_elyte = str(b_ctx["baseline_electrolyte"])
        has_salt = True
    elif not is_unspecified_electrolyte(payload.get("parent_electrolyte")):
        parent_elyte = str(payload["parent_electrolyte"])
        has_salt = True
    elif not is_unspecified_electrolyte(payload.get("parent_baseline_electrolyte")):
        parent_elyte = str(payload["parent_baseline_electrolyte"])
        has_salt = True

    return additive_name, smiles, mw, parent_elyte, has_salt, raw_val, raw_unit, raw_text, esol_logs


def resolve_formulation_inputs(
    extraction: Union[ExtractionResult, CandidateMolecule, ExtractedAdditive, Dict[str, Any]],
    *,
    published_conc_override: Optional[float] = None,
    published_unit_override: Optional[str] = None,
    parent_electrolyte_override: Optional[str] = None,
    additive_name_override: Optional[str] = None,
    smiles_override: Optional[str] = None,
    additive_index: int = 0,
    candidate_index: Optional[int] = None,
    esol_logs_override: Optional[float] = None,
    fallback_conc_mM: float = 10.0,
    lang: str = "en",
) -> Dict[str, Any]:
    """
    Single canonical Phase 1 -> Phase 2 MW-aware input & unit resolver shared across
    `ConcentrationAnchorEngine`, `MAPOrchestrator`, and `optimization.planner_cli`.
    """
    if (
        isinstance(extraction, dict)
        and ("additives" in extraction or "candidate_molecules" in extraction)
        and "paper_metadata" in extraction
    ):
        extraction = ExtractionResult.model_validate(extraction)

    if isinstance(extraction, ExtractionResult):
        fields = _extract_from_extraction_result(
            extraction,
            additive_index=additive_index,
            candidate_index=candidate_index,
            additive_name_override=additive_name_override,
        )
    elif isinstance(extraction, ExtractedAdditive):
        fields = _extract_from_additive(extraction)
    elif isinstance(extraction, CandidateMolecule):
        fields = _extract_from_candidate(extraction)
    elif isinstance(extraction, dict):
        fields = _extract_from_dict(extraction)
    else:
        raise TypeError(f"Unsupported extraction input type: {type(extraction).__name__}")

    (
        additive_name,
        smiles,
        mw,
        parent_electrolyte,
        has_reported_salt,
        raw_conc_value,
        raw_conc_unit,
        raw_conc_text,
        extracted_esol,
    ) = fields
    resolved_esol_override = esol_logs_override if esol_logs_override is not None else extracted_esol

    if additive_name_override is not None:
        additive_name = str(additive_name_override)
    if smiles_override is not None:
        smiles = str(smiles_override)
        mw = None
    if parent_electrolyte_override is not None and not is_unspecified_electrolyte(parent_electrolyte_override):
        parent_electrolyte = str(parent_electrolyte_override)
        has_reported_salt = True

    if published_conc_override is not None:
        conc_reported = True
        if published_unit_override and published_unit_override.strip().lower() != "mm":
            conc_mM, pub_raw, pub_unit, is_molar, unit_warn = resolve_concentration_to_mM(
                published_conc_override,
                published_unit_override,
                smiles=smiles,
                mw=mw,
                fallback_conc_mM=fallback_conc_mM,
                lang=lang,
            )
        else:
            conc_mM = float(published_conc_override)
            pub_raw = conc_mM
            pub_unit = "mM"
            is_molar = True
            unit_warn = None
    elif raw_conc_value is not None:
        conc_reported = True
        conc_mM, pub_raw, pub_unit, is_molar, unit_warn = resolve_concentration_to_mM(
            raw_conc_value,
            raw_conc_unit,
            smiles=smiles,
            mw=mw,
            raw_text=raw_conc_text,
            fallback_conc_mM=fallback_conc_mM,
            lang=lang,
        )
    else:
        conc_reported = False
        conc_mM = float(fallback_conc_mM)
        pub_raw = float(fallback_conc_mM)
        pub_unit = "mM"
        is_molar = False
        unit_warn = None

    has_valid_conc = conc_reported and is_molar and (unit_warn is None)
    is_unspec = not (has_valid_conc and has_reported_salt)

    return {
        "additive_name": additive_name or "Unknown Additive",
        "smiles": smiles,
        "published_conc_mM": conc_mM,
        "published_concentration_raw": pub_raw,
        "published_unit": pub_unit,
        "is_molar_converted": is_molar,
        "unit_conversion_warning": unit_warn,
        "is_baseline_unspecified": is_unspec,
        "reported_in_file": not is_unspec,
        "parent_electrolyte": parent_electrolyte,
        "esol_logs_override": resolved_esol_override,
    }


def _round_solubility(val_mM: float) -> float:
    """Round positive solubility values without collapsing ultra-low solubilities to 0.0 mM."""
    if val_mM < 0.01:
        return round(val_mM, 6)
    return round(val_mM, 3)


def _compute_esol_bounds(
    mol: Any,
    esol_logs_override: Optional[float],
    *,
    lang: str = "en",
) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    """Compute Delaney ESOL saturation limit & 80% safety ceiling (with domain-gating note)."""
    if mol is not None:
        esol_ok, esol_reason = is_esol_applicable(mol, esol_logs_override, lang=lang)
        if esol_ok:
            logs = esol_logs_override if esol_logs_override is not None else calculate_delaney_esol(mol)
            if logs is not None and math.isfinite(float(logs)):
                raw_sat = math.pow(10.0, float(logs) + 3.0)
                return _round_solubility(raw_sat), _round_solubility(0.8 * raw_sat), None
            return None, None, None
        return (
            None,
            None,
            get_text("anchor_note_esol_na", lang=lang, reason=esol_reason),
        )

    if esol_logs_override is not None and _ESOL_MIN_LOGS < float(esol_logs_override) <= _ESOL_MAX_LOGS:
        raw_sat = math.pow(10.0, float(esol_logs_override) + 3.0)
        return _round_solubility(raw_sat), _round_solubility(0.8 * raw_sat), None
    return None, None, None


def _validate_anchor_inputs(
    published_conc_mM: float,
    ratio_min: float,
    ratio_max: float,
    esol_logs_override: Optional[float],
) -> Tuple[float, float, float]:
    """Validate finite anchor inputs via canonical `core.formulation_utils.validate_finite_float`."""
    conc_f = validate_finite_float(published_conc_mM, "published_conc_mM", allow_zero=False)
    try:
        r_min = validate_finite_float(ratio_min, "ratio_min", allow_zero=True)
        r_max = validate_finite_float(ratio_max, "ratio_max", allow_zero=False)
    except ValueError as exc:
        raise ValueError(
            f"Invalid exploration ratios: require 0 <= ratio_min < ratio_max (got {ratio_min!r}, {ratio_max!r})"
        ) from exc
    if r_min >= r_max:
        raise ValueError(
            f"Invalid exploration ratios: require 0 <= ratio_min < ratio_max (got {ratio_min!r}, {ratio_max!r})"
        )
    if esol_logs_override is not None:
        if isinstance(esol_logs_override, bool) or not math.isfinite(float(esol_logs_override)):
            raise ValueError(f"esol_logs_override must be finite, got {esol_logs_override!r}")
    return conc_f, r_min, r_max


def _parse_optional_smiles(smiles: Optional[str]) -> Any:
    """Safely parse optional SMILES into an RDKit Mol with narrowed exception logging."""
    if not smiles or not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is not None and mol.GetNumAtoms() == 0:
            return None
        return mol
    except (TypeError, ValueError, RuntimeError) as exc:
        logger.warning("Failed to parse SMILES '%s': %s", smiles, exc)
        return None


class ConcentrationAnchorEngine:
    """Dynamically calculates concentration anchors for alternative electrolyte chemistries."""

    def __init__(self) -> None:
        self.profiles = CANONICAL_ELECTROLYTE_PROFILES
        self.scaling_rules = ELECTROLYTE_SCALING_RULES

    def get_canonical_profiles(self) -> Dict[str, Any]:
        """Return canonical electrolyte profiles dictionary."""
        return self.profiles

    def _get_salt_demand(
        self,
        primary_fg: str,
        salt: str,
        conc_mM: float,
        *,
        lang: str = "en",
    ) -> Tuple[float, Optional[str]]:
        if salt == "ZnSO4":
            return 1.0, None
        if primary_fg in self.scaling_rules and salt in self.scaling_rules[primary_fg]:
            rule = self.scaling_rules[primary_fg][salt]
            if "factor" in rule:
                loc_key = _SCALING_RULE_LOCALE_KEYS.get((primary_fg, salt))
                rat = get_text(loc_key, lang=lang) if loc_key else rule.get("rationale")
                return float(rule["factor"]), rat
            if primary_fg == "polyol" and salt == "Zn(TFSI)2":
                if conc_mM < 100.0:
                    return float(rule["trace_factor"]), get_text("anchor_rule_polyol_zntfsi2_trace", lang=lang)
                return float(rule["cosolvent_factor"]), get_text("anchor_rule_polyol_zntfsi2_cosolvent", lang=lang)
        return DEMAND_RATIOS.get(salt, 1.0), None

    def _resolve_scaling_and_rationale(
        self,
        *,
        primary_fg: str,
        parent_electrolyte: str,
        parent_salt: str,
        parent_molarity: float,
        target_salt: str,
        target_molarity: float,
        published_conc_mM: float,
        lang: str = "en",
    ) -> Tuple[float, str]:
        """Compute cross-salt concentration scaling multiplier and mechanistic rationale."""
        parent_demand, _ = self._get_salt_demand(primary_fg, parent_salt, published_conc_mM, lang=lang)
        target_demand, r_target = self._get_salt_demand(primary_fg, target_salt, published_conc_mM, lang=lang)
        scaling_factor = round(target_demand / parent_demand, 4)

        if parent_salt == target_salt:
            if abs(parent_molarity - target_molarity) < 0.1:
                return (
                    1.0,
                    get_text(
                        "anchor_rationale_same_match",
                        lang=lang,
                        parent_electrolyte=parent_electrolyte,
                    ),
                )
            return (
                1.0,
                get_text(
                    "anchor_rationale_same_salt_shift",
                    lang=lang,
                    target_salt=target_salt,
                    parent_molarity=f"{parent_molarity:g}",
                    target_molarity=f"{target_molarity:g}",
                ),
            )

        if parent_salt == "ZnSO4":
            if r_target:
                return scaling_factor, r_target
            return (
                scaling_factor,
                get_text(
                    "anchor_rationale_general_from_znso4",
                    lang=lang,
                    parent_salt=parent_salt,
                    target_salt=target_salt,
                ),
            )

        if target_salt == "ZnSO4":
            if parent_salt == "Zn(OTf)2":
                return (
                    scaling_factor,
                    get_text("anchor_rationale_to_znso4_from_znotf2", lang=lang, scaling_factor=scaling_factor),
                )
            if parent_salt == "ZnCl2":
                return (
                    scaling_factor,
                    get_text("anchor_rationale_to_znso4_from_zncl2", lang=lang, scaling_factor=scaling_factor),
                )
            if parent_salt == "Zn(TFSI)2":
                return (
                    scaling_factor,
                    get_text("anchor_rationale_to_znso4_from_zntfsi2", lang=lang, scaling_factor=scaling_factor),
                )
            return (
                scaling_factor,
                get_text(
                    "anchor_rationale_to_znso4_other",
                    lang=lang,
                    parent_salt=parent_salt,
                    scaling_factor=scaling_factor,
                    target_demand=target_demand,
                    parent_demand=parent_demand,
                ),
            )

        fg_label = primary_fg
        if (lang or "en").strip().lower() != "en":
            fg_key = f"fg_name_{primary_fg}"
            fg_loc = get_text(fg_key, lang=lang)
            if fg_loc != fg_key:
                fg_label = fg_loc
        return (
            scaling_factor,
            get_text(
                "anchor_rationale_cross_salt",
                lang=lang,
                parent_salt=parent_salt,
                target_salt=target_salt,
                target_demand=target_demand,
                parent_demand=parent_demand,
                scaling_factor=scaling_factor,
                fg_label=fg_label,
            ),
        )

    def calculate_anchor(
        self,
        additive_name: str,
        published_conc_mM: float,
        parent_electrolyte: str = "2 M ZnSO4",
        target_electrolyte: str = "1 M Zn(OTf)2",
        smiles: Optional[str] = None,
        ratio_min: float = 0.2,
        ratio_max: float = 3.0,
        esol_logs_override: Optional[float] = None,
        is_baseline_unspecified: bool = False,
        reported_in_file: bool = True,
        published_unit: str = "mM",
        published_concentration_raw: Optional[float] = None,
        unit_conversion_warning: Optional[str] = None,
        *,
        lang: str = "en",
    ) -> ConcentrationAnchor:
        """Calculate electrolyte-adjusted concentration anchor and exploration bounds."""
        published_conc_mM, ratio_min, ratio_max = _validate_anchor_inputs(
            published_conc_mM, ratio_min, ratio_max, esol_logs_override
        )

        parent_salt, parent_molarity = parse_salt_string(parent_electrolyte)
        target_salt, target_molarity = parse_salt_string(target_electrolyte)

        mol = _parse_optional_smiles(smiles)

        functional_groups: List[str] = detect_functional_groups(mol, name=additive_name)
        primary_fg = next(
            (fg for fg in ("quaternary_ammonium", "thiocarbonyl", "amide_urea", "sulfoxide", "polyol") if fg in functional_groups),
            "general",
        )

        scaling_factor, rationale = self._resolve_scaling_and_rationale(
            primary_fg=primary_fg,
            parent_electrolyte=parent_electrolyte,
            parent_salt=parent_salt,
            parent_molarity=parent_molarity,
            target_salt=target_salt,
            target_molarity=target_molarity,
            published_conc_mM=published_conc_mM,
            lang=lang,
        )

        shifted_anchor_conc = round(published_conc_mM * scaling_factor, 4)
        solubility_limit_mM, solubility_ceiling_mM, esol_note = _compute_esol_bounds(
            mol, esol_logs_override, lang=lang
        )
        if esol_note:
            rationale += esol_note

        raw_max_conc = round(ratio_max * shifted_anchor_conc, 4)
        is_capped = False
        if solubility_ceiling_mM is not None and (
            raw_max_conc > solubility_ceiling_mM or shifted_anchor_conc > solubility_ceiling_mM
        ):
            is_capped = True
            rationale += get_text("anchor_note_esol_capped", lang=lang, ceiling=solubility_ceiling_mM)
            if shifted_anchor_conc > solubility_ceiling_mM:
                shifted_anchor_conc = solubility_ceiling_mM
            max_conc = min(raw_max_conc, solubility_ceiling_mM)
        else:
            max_conc = raw_max_conc

        min_conc = round(ratio_min * shifted_anchor_conc, 4)
        if max_conc > 0.0 and min_conc >= max_conc:
            min_conc = round(max_conc * (ratio_min / ratio_max), 4)
            if min_conc >= max_conc:
                min_conc = round(max_conc * 0.5, 6)

        if "quaternary_ammonium" in functional_groups and target_salt == "Zn(TFSI)2":
            rationale += get_text("anchor_alert_quat_tfsi", lang=lang)

        if unit_conversion_warning:
            rationale += get_text("anchor_note_unit_warning", lang=lang, warning=unit_conversion_warning)

        pub_val_record = (
            float(published_concentration_raw)
            if published_concentration_raw is not None
            else published_conc_mM
        )

        return ConcentrationAnchor(
            additive_name=additive_name,
            smiles=smiles,
            published_concentration=pub_val_record,
            published_unit=published_unit,
            parent_electrolyte=parent_electrolyte,
            parent_salt=parent_salt,
            parent_molarity=parent_molarity,
            target_electrolyte=target_electrolyte,
            target_electrolyte_salt=target_salt,
            target_salt_molarity=target_molarity,
            scaling_factor=scaling_factor,
            shifted_anchor_conc=shifted_anchor_conc,
            anchor_unit="mM",
            min_conc=min_conc,
            max_conc=max_conc,
            solubility_limit_mM=solubility_limit_mM,
            solubility_ceiling_mM=solubility_ceiling_mM,
            is_capped_by_solubility=is_capped,
            electrolyte_adjustment_rationale=rationale.strip(),
            functional_groups=functional_groups,
            is_baseline_unspecified=is_baseline_unspecified,
            reported_in_file=reported_in_file,
            unit_conversion_warning=unit_conversion_warning,
        )

    def _anchor_from_resolved(
        self,
        resolved: Dict[str, Any],
        *,
        target_electrolyte: str,
        ratio_min: float,
        ratio_max: float,
        lang: str = "en",
    ) -> ConcentrationAnchor:
        return self.calculate_anchor(
            additive_name=resolved["additive_name"],
            published_conc_mM=resolved["published_conc_mM"],
            parent_electrolyte=resolved["parent_electrolyte"],
            target_electrolyte=target_electrolyte,
            smiles=resolved["smiles"],
            ratio_min=ratio_min,
            ratio_max=ratio_max,
            esol_logs_override=resolved["esol_logs_override"],
            is_baseline_unspecified=resolved["is_baseline_unspecified"],
            reported_in_file=resolved["reported_in_file"],
            published_unit=resolved["published_unit"],
            published_concentration_raw=resolved["published_concentration_raw"],
            unit_conversion_warning=resolved["unit_conversion_warning"],
            lang=lang,
        )

    def anchor_from_extracted_additive(
        self,
        additive: ExtractedAdditive,
        target_electrolyte: str = "1 M Zn(OTf)2",
        fallback_conc_mM: float = 10.0,
        ratio_min: float = 0.2,
        ratio_max: float = 3.0,
        *,
        lang: str = "en",
    ) -> ConcentrationAnchor:
        """Direct Phase 1 -> Phase 2 handoff: calculate ConcentrationAnchor from an ExtractedAdditive."""
        resolved = resolve_formulation_inputs(additive, fallback_conc_mM=fallback_conc_mM, lang=lang)
        return self._anchor_from_resolved(
            resolved, target_electrolyte=target_electrolyte, ratio_min=ratio_min, ratio_max=ratio_max, lang=lang
        )

    def anchor_from_candidate_molecule(
        self,
        candidate: CandidateMolecule,
        target_electrolyte: str = "1 M Zn(OTf)2",
        parent_conc_mM: Optional[float] = None,
        parent_electrolyte: Optional[str] = None,
        ratio_min: float = 0.2,
        ratio_max: float = 3.0,
        fallback_conc_mM: float = 10.0,
        *,
        lang: str = "en",
    ) -> ConcentrationAnchor:
        """Direct Phase 1 -> Phase 2 handoff: calculate ConcentrationAnchor for a CandidateMolecule."""
        effective_fallback = float(parent_conc_mM) if parent_conc_mM is not None else float(fallback_conc_mM)
        resolved = resolve_formulation_inputs(
            candidate,
            parent_electrolyte_override=parent_electrolyte,
            fallback_conc_mM=effective_fallback,
            lang=lang,
        )
        return self._anchor_from_resolved(
            resolved, target_electrolyte=target_electrolyte, ratio_min=ratio_min, ratio_max=ratio_max, lang=lang
        )

    def anchor_from_extraction_result(
        self,
        extraction: ExtractionResult,
        target_electrolyte: str = "1 M Zn(OTf)2",
        additive_index: int = 0,
        candidate_index: Optional[int] = None,
        ratio_min: float = 0.2,
        ratio_max: float = 3.0,
        *,
        lang: str = "en",
    ) -> ConcentrationAnchor:
        """Complete Phase 1 -> Phase 2 handoff: calculate ConcentrationAnchor from an ExtractionResult."""
        resolved = resolve_formulation_inputs(
            extraction,
            additive_index=additive_index,
            candidate_index=candidate_index,
            fallback_conc_mM=10.0,
            lang=lang,
        )
        return self._anchor_from_resolved(
            resolved, target_electrolyte=target_electrolyte, ratio_min=ratio_min, ratio_max=ratio_max, lang=lang
        )
