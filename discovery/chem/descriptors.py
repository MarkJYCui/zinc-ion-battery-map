"""
RDKit Molecular Standardization, Fingerprints, Functional Groups & Domain-Gated Delaney ESOL.
Extracted from ``discovery/similarity.py`` into ``discovery/chem/descriptors.py``.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from localization import get_text

logger = logging.getLogger("RDKitSimilarityEngine")

# Shared modern RDKit Morgan fingerprint generator (zero deprecation warnings, chirality-aware)
_MORGAN_GEN: Any = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=True
)
_LARGEST_FRAG_CHOOSER: Any = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER: Any = rdMolStandardize.Uncharger()
_STANDARDIZE_LOCK = threading.Lock()

# RDKit SMARTS patterns for key electrochemical functional groups
FG_PATTERNS: Dict[str, Any] = {
    "polyol": Chem.MolFromSmarts("[OX2H]"),
    "urea": Chem.MolFromSmarts("[NX3][CX3](=[OX1])[NX3]"),
    "amide": Chem.MolFromSmarts("[CX3](=[OX1])[NX3]"),
    "thiocarbonyl": Chem.MolFromSmarts("[CX3]=[SX1]"),
    "thioamide": Chem.MolFromSmarts("[NX3][CX3](=[SX1])"),
    "quaternary_ammonium": Chem.MolFromSmarts("[NX4+]"),
    "sulfoxide": Chem.MolFromSmarts("[$([#6][SX3](=[OX1])[#6]),$([#6][S+;X3][O-])]"),
    "ether": Chem.MolFromSmarts("[OD2]([#6])[#6]"),
    "carboxylate": Chem.MolFromSmarts("[CX3](=O)[OX2H1,O-]"),
}

# Pre-compiled word-bounded name heuristics for functional group fallback
_FG_NAME_HEURISTICS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "polyol",
        re.compile(r"\b(?:sorbitol|mannitol|glycerol|glycol|glucose|xylitol|trehalose|sucrose|fructose|maltose)\b"),
    ),
    ("thiocarbonyl", re.compile(r"\b(?:thiourea|thioacetamide|thiocarbonyl)\b")),
    (
        "quaternary_ammonium",
        re.compile(r"\b(?:ammonium|choline|betaine|tba|tma|tea|teabr|tbabr|tmabr|tpabr|ctab)\b"),
    ),
    (
        "amide_urea",
        re.compile(r"\b(?:urea|acrylamide|polyacrylamide|formamide|acetamide|dimethylpropyleneurea|imidazolidinone|dmi|du)\b"),
    ),
    (
        "ether_polyether",
        re.compile(r"\b(?:ether|polyether|glyme|diglyme|triglyme|tetraglyme|dme|dioxolane|peg|peo|crown)\b"),
    ),
    (
        "carboxylate",
        re.compile(r"\b(?:citrate|citric|succinic|succinate|acetate|edta|malate|tartrate|oxalate|gluconate|lactate|benzoate)\b"),
    ),
)

# SMARTS for aqueous zwitterion detection on neutral-drawn organic molecules
# (alpha/beta/gamma amino acids, Good's buffers such as HEPES/MES, taurine, neutral EDTA)
_ZWITTERION_BASIC_AMINE_SMARTS: Any = Chem.MolFromSmarts(
    "[NX3;H2,H1,H0;!$(NC=[O,S,N]);!$(NS(=O)=O);!$([N]c);!$(N[N,O]);!$([N+])]"
)
_ZWITTERION_GUANIDINE_SMARTS: Any = Chem.MolFromSmarts("[NX3][CX3](=[NX2])[NX3]")
_ZWITTERION_ACIDIC_OH_SMARTS: Any = Chem.MolFromSmarts(
    "[$([CX3](=O)[OX2H1]),$([SX4](=O)(=O)[OX2H1]),$([PX4](=O)([OX2H1]))]"
)

# Volatile small gases & simple inorganic carbon species outside Delaney ESOL's drug-like organic domain
_ESOL_EXCLUDED_GASES: FrozenSet[str] = frozenset({
    "C",            # methane
    "CC",           # ethane
    "C=C",          # ethene
    "C#C",          # acetylene
    "CCC",          # propane
    "C=CC",         # propene
    "CCCC",         # butane
    "CC(C)C",       # isobutane
    "O=C=O",        # carbon dioxide
    "[C-]#[O+]",    # carbon monoxide
    "C=O",          # formaldehyde
    "C#N",          # hydrogen cyanide
    "S=C=S",        # carbon disulfide
    "FC(F)(F)F",    # tetrafluoromethane
})

_ESOL_ALLOWED_ATOMIC_NUMS: Set[int] = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}
_ESOL_MAX_MW_DA: float = 600.0
_ESOL_MAX_LOGS: float = 1.74  # Strictly below pure water molarity (~55.5 M -> log10(55.5) ≈ 1.744)
_ESOL_MIN_LOGS: float = -10.0


def standardize_organic_core(mol: Any) -> Any:
    """
    Standardize an organic molecule to its desalted, uncharged parent core via
    RDKit LargestFragmentChooser + Uncharger (e.g., Sodium citrate -> Citric Acid).
    Purely inorganic compounds (no carbon) are returned unchanged.
    """
    if mol is None or int(mol.GetNumAtoms()) == 0:
        return mol
    if not any(int(a.GetAtomicNum()) == 6 for a in mol.GetAtoms()):
        return mol
    try:
        with _STANDARDIZE_LOCK:
            largest = _LARGEST_FRAG_CHOOSER.choose(mol)
            if largest is None or int(largest.GetNumAtoms()) == 0:
                return mol
            if not any(int(a.GetAtomicNum()) == 6 for a in largest.GetAtoms()):
                return mol
            uncharged = _UNCHARGER.uncharge(largest)
            if uncharged is not None and int(uncharged.GetNumAtoms()) > 0:
                return uncharged
            return largest
    except (RuntimeError, ValueError, TypeError) as exc:
        logger.debug("Organic core standardization failed; keeping original mol: %s", exc)
        return mol


def get_morgan_fingerprint(mol: Any, standardize_core: bool = False) -> Any:
    """Generate a 2048-bit chirality-aware Morgan fingerprint (radius=2) using MorganGenerator."""
    target = standardize_organic_core(mol) if standardize_core else mol
    return _MORGAN_GEN.GetFingerprint(target)


def calculate_esol(logp: float, mw: float, n_rot: int, aromatic_prop: float) -> float:
    """
    Calculate estimated aqueous solubility (LogS) using the Delaney equation.
    Includes boundary clipping and finiteness guards to prevent math overflows.
    """
    if not (
        math.isfinite(float(logp))
        and math.isfinite(float(mw))
        and math.isfinite(float(n_rot))
        and math.isfinite(float(aromatic_prop))
    ):
        return -20.0

    clamped_logp = max(min(float(logp), 50.0), -50.0)
    clamped_mw = max(min(float(mw), 5000.0), 1.0)
    clamped_nrot = max(min(int(n_rot), 100), 0)
    clamped_ap = max(min(float(aromatic_prop), 1.0), 0.0)

    c_intercept = 0.16
    c_logp = -0.63
    c_mw = -0.0062
    c_rot = 0.066
    c_ap = -0.74

    try:
        log_s = (
            c_intercept
            + (c_logp * clamped_logp)
            + (c_mw * clamped_mw)
            + (c_rot * clamped_nrot)
            + (c_ap * clamped_ap)
        )
        if not math.isfinite(log_s):
            return -20.0
        return max(min(log_s, 20.0), -20.0)
    except (OverflowError, ValueError):
        return -20.0


def get_aromatic_proportion(mol: Any) -> float:
    """
    Safely calculate the proportion of heavy atoms that are aromatic.
    Prevents division-by-zero for molecules with 0 heavy atoms.
    """
    if mol is None:
        return 0.0

    num_heavy_atoms = int(mol.GetNumHeavyAtoms())
    if num_heavy_atoms == 0:
        return 0.0

    num_aromatic_atoms = sum(
        1 for atom in mol.GetAtoms() if bool(atom.GetIsAromatic())
    )
    return float(num_aromatic_atoms) / float(num_heavy_atoms)


def calculate_delaney_esol(
    mol: Any,
    mw: Optional[float] = None,
    n_rot: Optional[int] = None,
    aromatic_prop: Optional[float] = None,
) -> Optional[float]:
    """
    Calculate raw Estimated Solubility (ESOL) using the Delaney equation.
    Supports either passing an RDKit Mol object, a SMILES string, or direct descriptors
    (logp, mw, n_rot, aromatic_prop).
    Returns None on None, blank/invalid SMILES, or 0-atom Mol objects.
    Callers exposing ESOL scientifically MUST gate results via ``is_esol_applicable``.
    """
    if mw is not None and n_rot is not None and aromatic_prop is not None:
        return calculate_esol(float(mol), mw, n_rot, aromatic_prop)
    if mol is None:
        return None
    try:
        if isinstance(mol, str):
            s = mol.strip()
            if not s:
                return None
            mol = Chem.MolFromSmiles(s, sanitize=True)
            if mol is None:
                return None
        if int(mol.GetNumAtoms()) == 0:
            return None
        clogp = float(Descriptors.MolLogP(mol))
        mw_val = float(Descriptors.MolWt(mol))
        rb = int(Descriptors.NumRotatableBonds(mol))
        ap = get_aromatic_proportion(mol)

        logs = calculate_esol(clogp, mw_val, rb, ap)
        if not math.isfinite(logs):
            return None
        return round(logs, 3)
    except (RuntimeError, ValueError, TypeError, OverflowError) as exc:
        logger.warning("Failed to calculate ESOL: %s", exc)
        return None


def _is_neutral_aqueous_zwitterion(mol: Any) -> bool:
    """
    Detect neutral-drawn organic molecules that ionize into zwitterions in aqueous
    ZIB electrolytes (pH ~3-6), such as alpha-amino acids (Glycine, Alanine, Proline, etc.),
    aminosulfonate Good's buffers (HEPES, MES, taurine), and neutral-drawn EDTA.
    """
    has_acid = bool(mol.HasSubstructMatch(_ZWITTERION_ACIDIC_OH_SMARTS))
    if not has_acid:
        return False
    return bool(
        mol.HasSubstructMatch(_ZWITTERION_BASIC_AMINE_SMARTS)
        or mol.HasSubstructMatch(_ZWITTERION_GUANIDINE_SMARTS)
    )


def _check_multicomponent_esol(mol: Any, lang: str = "en") -> Optional[str]:
    frags = Chem.GetMolFrags(mol, asMols=True)
    if len(frags) <= 1:
        return None
    has_ionic_frag = any(
        int(Chem.GetFormalCharge(f)) != 0
        or any(int(a.GetFormalCharge()) != 0 for a in f.GetAtoms())
        for f in frags
    )
    if has_ionic_frag:
        return get_text("esol_reason_ionic_salt", lang=lang)
    non_water = [f for f in frags if str(Chem.MolToSmiles(f, canonical=True)) != "O"]
    if len(non_water) == 1 and len(non_water) < len(frags):
        return get_text("esol_reason_neutral_hydrate", lang=lang)
    return get_text("esol_reason_multicomponent", lang=lang)


def _check_composition_and_charge_esol(mol: Any, lang: str = "en") -> Optional[str]:
    atoms = list(mol.GetAtoms())
    if not any(int(a.GetAtomicNum()) == 6 for a in atoms):
        return get_text("esol_reason_inorganic", lang=lang)
    if any(int(a.GetAtomicNum()) not in _ESOL_ALLOWED_ATOMIC_NUMS for a in atoms):
        return get_text("esol_reason_metal_inorganic", lang=lang)
    if int(Chem.GetFormalCharge(mol)) != 0:
        return get_text("esol_reason_charged_ion", lang=lang)

    for atom in atoms:
        fc = int(atom.GetFormalCharge())
        if fc != 0:
            has_bonded_countercharge = any(
                (int(nbr.GetFormalCharge()) * fc) < 0 for nbr in atom.GetNeighbors()
            )
            if not has_bonded_countercharge:
                return get_text("esol_reason_zwitterion_ionic", lang=lang)

    canon_no_iso = str(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False))
    if canon_no_iso in _ESOL_EXCLUDED_GASES:
        return get_text("esol_reason_volatile_gas", lang=lang)
    atom_nums = {int(a.GetAtomicNum()) for a in atoms}
    if atom_nums.issubset({1, 6}) and sum(1 for a in atoms if int(a.GetAtomicNum()) == 6) <= 4:
        return get_text("esol_reason_light_hydrocarbon", lang=lang)

    if _is_neutral_aqueous_zwitterion(mol):
        return get_text("esol_reason_aqueous_zwitterion", lang=lang)
    return None


def is_esol_applicable(mol: Any, logs: Optional[float] = None, lang: str = "en") -> Tuple[bool, str]:
    """
    Check whether a molecule falls strictly within Delaney ESOL's scientific applicability domain:
    1. Valid, RDKit-parseable structure with > 0 atoms and > 0 heavy atoms.
    2. Single-component (distinguishing ionic salts from neutral water hydrates & mixtures).
    3. Neutral, metal-free organic molecule (contains carbon, net formal charge 0,
       no spatially separated ionic/zwitterionic formal charges).
    4. Not a volatile C1-C4 gas or simple inorganic carbon oxide (CH4, C2H6, CO, CO2, CH2O).
    5. Not a neutral-drawn aqueous zwitterion (alpha-amino acids, HEPES, MES, taurine).
    6. Small-molecule MW <= 600 Da (Delaney 2004 drug-like organic domain).
    7. Estimated LogS within physical aqueous bounds (-10.0 < LogS <= 1.74, below pure water 55.5 M).
    """
    resolved_lang = (lang or "en").strip().lower()
    if mol is None:
        return False, get_text("esol_reason_valid_smiles", lang=resolved_lang)
    if isinstance(mol, str):
        s = mol.strip()
        if not s:
            return False, get_text("esol_reason_valid_smiles", lang=resolved_lang)
        mol = Chem.MolFromSmiles(s, sanitize=True)
        if mol is None:
            return False, get_text("esol_reason_valid_smiles", lang=resolved_lang)

    try:
        if int(mol.GetNumAtoms()) == 0 or int(mol.GetNumHeavyAtoms()) == 0:
            return False, get_text("esol_reason_outside_domain", lang=resolved_lang)

        multi_err = _check_multicomponent_esol(mol, lang=resolved_lang)
        if multi_err is not None:
            return False, multi_err

        comp_err = _check_composition_and_charge_esol(mol, lang=resolved_lang)
        if comp_err is not None:
            return False, comp_err

        mw = float(Descriptors.MolWt(mol))
        if not math.isfinite(mw) or mw > _ESOL_MAX_MW_DA:
            return False, get_text("esol_reason_high_mw", lang=resolved_lang, mw=mw)

        esol_val = logs if logs is not None else calculate_delaney_esol(mol)
        if esol_val is None or not math.isfinite(float(esol_val)):
            return False, get_text("esol_reason_outside_domain", lang=resolved_lang)
        if float(esol_val) <= _ESOL_MIN_LOGS:
            return False, get_text("esol_reason_logs_too_low", lang=resolved_lang)
        if float(esol_val) > _ESOL_MAX_LOGS:
            return False, get_text("esol_reason_logs_exceeds_water", lang=resolved_lang)

        return True, ""
    except (RuntimeError, ValueError, TypeError, OverflowError) as exc:
        logger.debug("ESOL applicability check failed: %s", exc)
        return False, get_text("esol_reason_outside_domain", lang=resolved_lang)


def compute_mol_descriptors(mol: Any, lang: str = "en") -> Dict[str, Any]:
    """
    Single source of truth for RDKit physicochemical descriptors and domain-gated Delaney ESOL.
    Shared by RDKitSimilarityEngine and additive_importer to guarantee consistent HBD/HBA and ESOL.
    """
    raw_logs = calculate_delaney_esol(mol)
    esol_ok, esol_reason = is_esol_applicable(mol, raw_logs, lang=lang)
    return {
        "molecular_weight": round(float(Descriptors.MolWt(mol)), 2),
        "logp": round(float(Descriptors.MolLogP(mol)), 2),
        "logs": raw_logs if esol_ok else None,
        "esol_applicable": esol_ok,
        "esol_reason": esol_reason,
        "tpsa": round(float(rdMolDescriptors.CalcTPSA(mol)), 2),
        "hbd": int(rdMolDescriptors.CalcNumLipinskiHBD(mol)),
        "hba": int(rdMolDescriptors.CalcNumLipinskiHBA(mol)),
        "rotatable_bonds": int(Descriptors.NumRotatableBonds(mol)),
    }


def detect_functional_groups(mol: Optional[Any], name: str = "") -> List[str]:
    """Identify key electrochemical functional groups present in a candidate molecule."""
    if not mol and not name:
        return []

    groups: List[str] = []
    if mol is not None:
        oh_matches = len(mol.GetSubstructMatches(FG_PATTERNS["polyol"]))
        carb_matches = len(mol.GetSubstructMatches(FG_PATTERNS["carboxylate"]))
        aliphatic_oh_count = max(0, oh_matches - carb_matches)
        if aliphatic_oh_count >= 2:
            groups.append("polyol")
        elif aliphatic_oh_count == 1:
            groups.append("alcohol")

        if bool(mol.HasSubstructMatch(FG_PATTERNS["urea"])) or bool(mol.HasSubstructMatch(FG_PATTERNS["amide"])):
            groups.append("amide_urea")

        if bool(mol.HasSubstructMatch(FG_PATTERNS["thiocarbonyl"])) or bool(
            mol.HasSubstructMatch(FG_PATTERNS["thioamide"])
        ):
            groups.append("thiocarbonyl")

        if bool(mol.HasSubstructMatch(FG_PATTERNS["quaternary_ammonium"])):
            groups.append("quaternary_ammonium")

        if bool(mol.HasSubstructMatch(FG_PATTERNS["sulfoxide"])):
            groups.append("sulfoxide")

        if bool(mol.HasSubstructMatch(FG_PATTERNS["ether"])):
            if "polyol" not in groups or int(mol.GetRingInfo().NumRings()) == 0:
                groups.append("ether_polyether")

        if carb_matches > 0:
            groups.append("carboxylate")

    if name:
        n_lower = name.lower()
        for group_name, pattern in _FG_NAME_HEURISTICS:
            if group_name not in groups and pattern.search(n_lower):
                groups.append(group_name)

    if not groups:
        groups.append("general")

    return groups


__all__ = [
    "FG_PATTERNS",
    "_ESOL_ALLOWED_ATOMIC_NUMS",
    "_ESOL_EXCLUDED_GASES",
    "_ESOL_MAX_LOGS",
    "_ESOL_MAX_MW_DA",
    "_ESOL_MIN_LOGS",
    "_is_neutral_aqueous_zwitterion",
    "calculate_delaney_esol",
    "calculate_esol",
    "compute_mol_descriptors",
    "detect_functional_groups",
    "get_aromatic_proportion",
    "get_morgan_fingerprint",
    "is_esol_applicable",
    "standardize_organic_core",
]
