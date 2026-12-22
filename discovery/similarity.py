# ----------------------------------------------------------------------
# Portions of this file incorporate ideas, algorithms, or code adapted
# from ChemCrow (https://github.com/ur-whitelab/chemcrow-public)
# Copyright (c) ChemCrow Contributors. Licensed under the MIT License.
# See third_party_licenses/ChemCrow-LICENSE.txt for the full license text.
# ----------------------------------------------------------------------

"""
RDKit Similarity & Electrolyte Compatibility Reasoner.
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Finds structurally similar candidate molecules using Morgan fingerprints and Tanimoto similarity.
Evaluates estimated aqueous solubility limits (ESOL) strictly inside its applicability domain.
Provides multi-electrolyte electrochemical compatibility reasoning across 6 major aqueous ZIB salts:
1. ZnSO4 (standard baseline)
2. Zn(OTf)2 (fluorinated interphase)
3. Zn(ClO4)2 (weak coordination / fast kinetics)
4. Zn(TFSI)2 (water-in-salt / wide potential window)
5. ZnCl2 (concentrated / complexation)
6. Zn(CH3COO)2 (acetate buffer)
"""

import logging
import math
import re
import threading
from typing import List, Optional, Dict, Any, Tuple
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.DataStructs import TanimotoSimilarity
from models import CandidateMolecule, ElectrolyteCompatibilityDetail

try:
    from discovery.pubchem_client import (
        PubChemClient,
        is_non_small_molecule,
        is_valid_smiles,
        canonicalize_smiles,
    )
except ImportError:
    try:
        from pubchem_client import (
            PubChemClient,
            is_non_small_molecule,
            is_valid_smiles,
            canonicalize_smiles,
        )
    except ImportError:
        PubChemClient = None
        is_non_small_molecule = lambda _name: False
        is_valid_smiles = lambda _s: False
        canonicalize_smiles = lambda _s: None

logger = logging.getLogger("RDKitSimilarityEngine")

# Shared modern RDKit Morgan fingerprint generator (zero deprecation warnings, chirality-aware)
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=True
)
_LARGEST_FRAG_CHOOSER = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()
_STANDARDIZE_LOCK = threading.Lock()

# Curated reference library of validated ZIB additives for SDL candidate exploration.
# Deduplicated by canonical structure; polydisperse polymers are flagged explicitly with
# is_polymer=True and empty SMILES (never represented by misleading small-molecule proxies).
DEFAULT_POOL: List[Dict[str, Any]] = [
    {"name": "D-Sorbitol", "smiles": "O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO"},
    {"name": "D-Mannitol", "smiles": "O[C@@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO"},
    {"name": "Glucose", "smiles": "OC[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O"},
    {"name": "Polyacrylamide (PAM)", "smiles": "", "is_polymer": True, "entity_class": "polymer"},
    {"name": "Polyethylene Glycol (PEG)", "smiles": "", "is_polymer": True, "entity_class": "polymer"},
    {"name": "Thiourea", "smiles": "C(=S)(N)N"},
    {"name": "Urea", "smiles": "C(=O)(N)N"},
    {"name": "Ethylene Glycol", "smiles": "OCCO"},
    {"name": "Glycerol", "smiles": "OCC(O)CO"},
    {"name": "Ascorbic Acid", "smiles": "O=C1O[C@H]([C@@H](O)CO)C(O)=C1O"},
    {"name": "Tetramethylammonium bromide", "smiles": "C[N+](C)(C)C.[Br-]"},
    {"name": "Tetrapropylammonium bromide", "smiles": "CCC[N+](CCC)(CCC)CCC.[Br-]"},
    {"name": "Tetrabutylammonium bromide", "smiles": "CCCC[N+](CCCC)(CCCC)CCCC.[Br-]"},
    {"name": "Trehalose", "smiles": "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O"},
    {"name": "Tetraethylammonium bromide", "smiles": "CC[N+](CC)(CC)CC.[Br-]"},
    {"name": "Choline chloride", "smiles": "C[N+](C)(C)CCO.[Cl-]"},
    {"name": "Dimethyl sulfoxide", "smiles": "CS(=O)C"},
    {"name": "Disodium EDTA", "smiles": "C(CN(CC(=O)O)CC(=O)[O-])N(CC(=O)O)CC(=O)[O-].[Na+].[Na+]"},
    {"name": "Copper disodium ethylenediaminetetraacetate", "smiles": "[Na+].[Na+].[Cu+2].[O-]C(=O)CN(CCN(CC(=O)[O-])CC(=O)[O-])CC(=O)[O-]"},
    {"name": "N,N′-dimethylpropyleneurea", "smiles": "CN1CCCN(C)C1=O"},
    {"name": "1,3-Dimethyl-2-imidazolidinone", "smiles": "CN1CCN(C)C1=O"},
    {"name": "Copper(II) sulfate", "smiles": "[Cu+2].[O-]S(=O)(=O)[O-]"},
    {"name": "Manganese(II) sulfate", "smiles": "[Mn+2].[O-]S(=O)(=O)[O-]"},
    {"name": "Sodium citrate", "smiles": "[Na+].[Na+].[Na+].C(C(=O)[O-])C(CC(=O)[O-])(C(=O)[O-])O"},
    {"name": "Citric Acid", "smiles": "C(C(=O)O)C(CC(=O)O)(C(=O)O)O"},
    {"name": "Succinic Acid", "smiles": "C(CC(=O)O)C(=O)O"},
    {"name": "Cetyltrimethylammonium bromide", "smiles": "CCCCCCCCCCCCCCCC[N+](C)(C)C.[Br-]"},
    {"name": "Sodium dodecyl sulfate", "smiles": "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]"},
    {"name": "Betaine", "smiles": "C[N+](C)(C)CC(=O)[O-]"},
]

CURATED_ZIB_ADDITIVES = DEFAULT_POOL

SUPPORTED_SALTS = [
    "ZnSO4",
    "Zn(OTf)2",
    "Zn(ClO4)2",
    "Zn(TFSI)2",
    "ZnCl2",
    "Zn(CH3COO)2",
]

# RDKit SMARTS patterns for key electrochemical functional groups
FG_PATTERNS = {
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

# SMARTS for aqueous zwitterion detection on neutral-drawn organic molecules
# (alpha/beta/gamma amino acids, Good's buffers such as HEPES/MES, taurine, neutral EDTA)
_ZWITTERION_BASIC_AMINE_SMARTS = Chem.MolFromSmarts(
    "[NX3;H2,H1,H0;!$(NC=[O,S,N]);!$(NS(=O)=O);!$([N]c);!$(N[N,O]);!$([N+])]"
)
_ZWITTERION_GUANIDINE_SMARTS = Chem.MolFromSmarts("[NX3][CX3](=[NX2])[NX3]")
_ZWITTERION_ACIDIC_OH_SMARTS = Chem.MolFromSmarts(
    "[$([CX3](=O)[OX2H1]),$([SX4](=O)(=O)[OX2H1]),$([PX4](=O)([OX2H1]))]"
)

# Volatile small gases & simple inorganic carbon species outside Delaney ESOL's drug-like organic domain
_ESOL_EXCLUDED_GASES = frozenset({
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

_ESOL_ALLOWED_ATOMIC_NUMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}
_ESOL_MAX_MW_DA = 600.0
_ESOL_MAX_LOGS = 1.74  # Strictly below pure water molarity (~55.5 M -> log10(55.5) ≈ 1.744)
_ESOL_MIN_LOGS = -10.0


def standardize_organic_core(mol: Chem.Mol) -> Chem.Mol:
    """
    Standardize an organic molecule to its desalted, uncharged parent core via
    RDKit LargestFragmentChooser + Uncharger (e.g., Sodium citrate -> Citric Acid).
    Purely inorganic compounds (no carbon) are returned unchanged.
    """
    if mol is None or mol.GetNumAtoms() == 0:
        return mol
    if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
        return mol
    try:
        with _STANDARDIZE_LOCK:
            largest = _LARGEST_FRAG_CHOOSER.choose(mol)
            if largest is None or largest.GetNumAtoms() == 0:
                return mol
            if not any(a.GetAtomicNum() == 6 for a in largest.GetAtoms()):
                return mol
            uncharged = _UNCHARGER.uncharge(largest)
            if uncharged is not None and uncharged.GetNumAtoms() > 0:
                return uncharged
            return largest
    except Exception:
        return mol


def get_morgan_fingerprint(mol: Chem.Mol, standardize_core: bool = False):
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

    # 1. Clip inputs to realistic physical boundaries
    clamped_logp = max(min(float(logp), 50.0), -50.0)
    clamped_mw = max(min(float(mw), 5000.0), 1.0)
    clamped_nrot = max(min(int(n_rot), 100), 0)
    clamped_ap = max(min(float(aromatic_prop), 1.0), 0.0)

    # 2. Standard Delaney Equation coefficients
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


compute_delaney_logs = calculate_esol


def get_aromatic_proportion(mol: Chem.Mol) -> float:
    """
    Safely calculate the proportion of heavy atoms that are aromatic.
    Prevents division-by-zero for molecules with 0 heavy atoms.
    """
    if mol is None:
        return 0.0

    num_heavy_atoms = mol.GetNumHeavyAtoms()
    if num_heavy_atoms == 0:
        return 0.0

    num_aromatic_atoms = sum(
        1 for atom in mol.GetAtoms() if atom.GetIsAromatic()
    )

    return num_aromatic_atoms / num_heavy_atoms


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
        return calculate_esol(mol, mw, n_rot, aromatic_prop)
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
        if mol.GetNumAtoms() == 0:
            return None
        clogp = Descriptors.MolLogP(mol)
        mw_val = Descriptors.MolWt(mol)
        rb = Descriptors.NumRotatableBonds(mol)
        ap = get_aromatic_proportion(mol)

        logs = calculate_esol(clogp, mw_val, rb, ap)
        if not math.isfinite(logs):
            return None
        return round(logs, 3)
    except Exception as e:
        logger.warning(f"Failed to calculate ESOL: {e}")
        return None


def _is_neutral_aqueous_zwitterion(mol: Chem.Mol) -> bool:
    """
    Detect neutral-drawn organic molecules that ionize into zwitterions in aqueous
    ZIB electrolytes (pH ~3-6), such as alpha-amino acids (Glycine, Alanine, Proline, etc.),
    aminosulfonate Good's buffers (HEPES, MES, taurine), and neutral-drawn EDTA.
    """
    has_acid = mol.HasSubstructMatch(_ZWITTERION_ACIDIC_OH_SMARTS)
    if not has_acid:
        return False
    has_base = (
        mol.HasSubstructMatch(_ZWITTERION_BASIC_AMINE_SMARTS)
        or mol.HasSubstructMatch(_ZWITTERION_GUANIDINE_SMARTS)
    )
    return has_base


def is_esol_applicable(mol: Any, logs: Optional[float] = None) -> Tuple[bool, str]:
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

    Returns:
        (is_applicable, reason_if_not_applicable)
    """
    if mol is None:
        return False, "Valid SMILES required"
    if isinstance(mol, str):
        s = mol.strip()
        if not s:
            return False, "Valid SMILES required"
        mol = Chem.MolFromSmiles(s, sanitize=True)
        if mol is None:
            return False, "Valid SMILES required"

    try:
        if mol.GetNumAtoms() == 0 or mol.GetNumHeavyAtoms() == 0:
            return False, "Outside ESOL domain"

        frags = Chem.GetMolFrags(mol, asMols=True)
        if len(frags) > 1:
            has_ionic_frag = any(
                Chem.GetFormalCharge(f) != 0 or any(a.GetFormalCharge() != 0 for a in f.GetAtoms())
                for f in frags
            )
            if has_ionic_frag:
                return False, "Ionic salt (outside ESOL domain)"
            non_water = [f for f in frags if Chem.MolToSmiles(f, canonical=True) != "O"]
            if len(non_water) == 1 and len(non_water) < len(frags):
                return False, "Neutral hydrate (outside ESOL domain)"
            return False, "Multi-component mixture (outside ESOL domain)"

        atoms = list(mol.GetAtoms())
        has_carbon = any(a.GetAtomicNum() == 6 for a in atoms)
        if not has_carbon:
            return False, "Inorganic species (outside ESOL domain)"

        if any(a.GetAtomicNum() not in _ESOL_ALLOWED_ATOMIC_NUMS for a in atoms):
            return False, "Metal / inorganic species (outside ESOL domain)"

        if Chem.GetFormalCharge(mol) != 0:
            return False, "Charged ion (outside ESOL domain)"

        for atom in atoms:
            fc = atom.GetFormalCharge()
            if fc != 0:
                has_bonded_countercharge = any((nbr.GetFormalCharge() * fc) < 0 for nbr in atom.GetNeighbors())
                if not has_bonded_countercharge:
                    return False, "Zwitterion / ionic species (outside ESOL domain)"

        # Reject volatile C1-C4 gases & inorganic carbon oxides (CH4, C2H6, CO, CO2, CH2O, etc.)
        canon_no_iso = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        if canon_no_iso in _ESOL_EXCLUDED_GASES:
            return False, "Volatile gas / inorganic carbon species (outside ESOL domain)"
        atom_nums = {a.GetAtomicNum() for a in atoms}
        if atom_nums.issubset({1, 6}) and sum(1 for a in atoms if a.GetAtomicNum() == 6) <= 4:
            return False, "Volatile gas / light hydrocarbon (outside ESOL domain)"

        # Reject neutral-drawn aqueous zwitterions (amino acids, HEPES, MES, taurine)
        if _is_neutral_aqueous_zwitterion(mol):
            return False, "Aqueous zwitterion / amphoteric species (outside ESOL domain)"

        # Reject high-MW macromolecules outside Delaney's small-molecule training regime
        mw = float(Descriptors.MolWt(mol))
        if not math.isfinite(mw) or mw > _ESOL_MAX_MW_DA:
            return False, f"High-MW macromolecule ({mw:.1f} Da > 600 Da, outside ESOL domain)"

        esol_val = logs if logs is not None else calculate_delaney_esol(mol)
        if esol_val is None or not math.isfinite(float(esol_val)):
            return False, "Outside ESOL domain"
        if float(esol_val) <= _ESOL_MIN_LOGS:
            return False, "Outside ESOL domain (predicted LogS <= -10.0)"
        if float(esol_val) > _ESOL_MAX_LOGS:
            return False, "Outside ESOL domain (predicted solubility exceeds physical water molarity limit)"

        return True, ""
    except Exception:
        return False, "Outside ESOL domain"


def compute_mol_descriptors(mol: Chem.Mol) -> Dict[str, Any]:
    """
    Single source of truth for RDKit physicochemical descriptors and domain-gated Delaney ESOL.
    Shared by RDKitSimilarityEngine and additive_importer to guarantee consistent HBD/HBA and ESOL.
    """
    raw_logs = calculate_delaney_esol(mol)
    esol_ok, esol_reason = is_esol_applicable(mol, raw_logs)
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


def detect_functional_groups(mol: Optional[Chem.Mol], name: str = "") -> List[str]:
    """Identify key electrochemical functional groups present in a candidate molecule."""
    if not mol and not name:
        return []

    groups: List[str] = []
    if mol:
        # Polyol / alcohol: check aliphatic hydroxyl groups
        oh_matches = len(mol.GetSubstructMatches(FG_PATTERNS["polyol"]))
        carb_matches = len(mol.GetSubstructMatches(FG_PATTERNS["carboxylate"]))
        aliphatic_oh_count = max(0, oh_matches - carb_matches)
        if aliphatic_oh_count >= 2:
            groups.append("polyol")
        elif aliphatic_oh_count == 1:
            groups.append("alcohol")

        # Amide or Urea
        if mol.HasSubstructMatch(FG_PATTERNS["urea"]) or mol.HasSubstructMatch(FG_PATTERNS["amide"]):
            groups.append("amide_urea")

        # Thiocarbonyl or Thioamide
        if mol.HasSubstructMatch(FG_PATTERNS["thiocarbonyl"]) or mol.HasSubstructMatch(FG_PATTERNS["thioamide"]):
            groups.append("thiocarbonyl")

        # Quaternary ammonium
        if mol.HasSubstructMatch(FG_PATTERNS["quaternary_ammonium"]):
            groups.append("quaternary_ammonium")

        # Sulfoxide
        if mol.HasSubstructMatch(FG_PATTERNS["sulfoxide"]):
            groups.append("sulfoxide")

        # Ether / polyether (include oligo-ethers alongside alcohol/polyol; pure ethers get primary='ether_polyether')
        if mol.HasSubstructMatch(FG_PATTERNS["ether"]):
            # Exclude pyranose/furanose ring acetals of carbohydrates that are already classified as polyols
            if "polyol" not in groups or mol.GetRingInfo().NumRings() == 0:
                groups.append("ether_polyether")

        # Carboxylate
        if carb_matches > 0:
            groups.append("carboxylate")

    # Word-bounded name heuristics (prevents false positives like 'Stomach acid' -> 'tma' or 'Thiourea' -> 'urea')
    if name:
        n_lower = name.lower()
        if "polyol" not in groups and re.search(
            r"\b(?:sorbitol|mannitol|glycerol|glycol|glucose|xylitol|trehalose|sucrose|fructose|maltose)\b",
            n_lower,
        ):
            groups.append("polyol")
        if "thiocarbonyl" not in groups and re.search(
            r"\b(?:thiourea|thioacetamide|thiocarbonyl)\b",
            n_lower,
        ):
            groups.append("thiocarbonyl")
        if "quaternary_ammonium" not in groups and re.search(
            r"\b(?:ammonium|choline|betaine|tba|tma|tea|teabr|tbabr|tmabr|tpabr|ctab)\b",
            n_lower,
        ):
            groups.append("quaternary_ammonium")
        if "amide_urea" not in groups and re.search(
            r"\b(?:urea|acrylamide|polyacrylamide|formamide|acetamide|dimethylpropyleneurea|imidazolidinone|dmi|du)\b",
            n_lower,
        ):
            groups.append("amide_urea")
        if "ether_polyether" not in groups and re.search(
            r"\b(?:ether|polyether|glyme|diglyme|triglyme|tetraglyme|dme|dioxolane|peg|peo|crown)\b",
            n_lower,
        ):
            groups.append("ether_polyether")
        if "carboxylate" not in groups and re.search(
            r"\b(?:citrate|citric|succinic|succinate|acetate|edta|malate|tartrate|oxalate|gluconate|lactate|benzoate)\b",
            n_lower,
        ):
            groups.append("carboxylate")

    if not groups:
        groups.append("general")

    return groups


_SALT_MATCH_RULES: List[Tuple[str, re.Pattern]] = [
    ("Zn(OTf)2", re.compile(r"ZN\s*\(\s*(?:OTF|CF3SO3)\s*\)\s*2|CF3SO3|TRIFLUOROMETHANESULFONATE|TRIFLATE|\bOTF\b")),
    ("Zn(TFSI)2", re.compile(r"ZN\s*\(\s*TFSI\s*\)\s*2|BIS\s*\(\s*TRIFLUOROMETHANESULFONYL\s*\)\s*IMIDE|N\s*\(\s*SO2CF3\s*\)\s*2|\bTFSI\b")),
    ("Zn(ClO4)2", re.compile(r"ZN\s*\(\s*CLO4\s*\)\s*2|PERCHLORATE|\bCLO4\b")),
    ("Zn(CH3COO)2", re.compile(r"ZN\s*\(\s*(?:CH3COO|CH3CO2|OAC|AC)\s*\)\s*2|CH3COO|CH3CO2|ACETATE|\bOAC\b")),
    ("ZnCl2", re.compile(r"\bZNCL2\b|ZINC\s+CHLORIDE|\bCHLORIDE\b")),
    ("ZnSO4", re.compile(r"\bZNSO4\b|ZINC\s+SULPH?ATE|\bSULPH?ATE\b")),
]


def normalize_baseline_salt(baseline_electrolyte: Optional[str]) -> Optional[str]:
    """
    Parse raw baseline electrolyte string into one of the 6 canonical ZIB salt names.
    When multiple salts are mentioned (e.g., '2 M Zn(OTf)2 vs ZnSO4'), selects the
    earliest-mentioned salt rather than unconditionally letting ZnSO4 override it.
    """
    if not baseline_electrolyte:
        return None
    sub_map = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁺⁻", "0123456789+-")
    b_upper = baseline_electrolyte.strip().translate(sub_map).upper()
    if not b_upper or "UNSPECIFIED" in b_upper or "NOT REPORTED" in b_upper:
        return None

    best_salt: Optional[str] = None
    best_pos: Optional[int] = None
    for canonical, pattern in _SALT_MATCH_RULES:
        m = pattern.search(b_upper)
        if m is not None:
            pos = m.start()
            if best_pos is None or pos < best_pos:
                best_pos = pos
                best_salt = canonical
    return best_salt


def assess_electrolyte_compatibility(
    mol: Chem.Mol,
    baseline_electrolyte: Optional[str] = None
) -> Tuple[str, Dict[str, ElectrolyteCompatibilityDetail]]:
    """
    Evaluates compatibility and expected electrochemical effectiveness across all
    6 major aqueous ZIB electrolyte chemistries based on the candidate's functional groups.

    Returns:
        (electrolyte_compatibility_note, electrolyte_compatibility_breakdown)
    """
    groups = detect_functional_groups(mol)
    baseline_salt = normalize_baseline_salt(baseline_electrolyte)

    # Prioritize dominant functional group for mechanistic profile
    if "polyol" in groups:
        primary = "polyol"
    elif "amide_urea" in groups:
        primary = "amide_urea"
    elif "thiocarbonyl" in groups:
        primary = "thiocarbonyl"
    elif "quaternary_ammonium" in groups:
        primary = "quaternary_ammonium"
    elif "sulfoxide" in groups:
        primary = "sulfoxide"
    elif "ether_polyether" in groups:
        primary = "ether_polyether"
    elif "carboxylate" in groups:
        primary = "carboxylate"
    else:
        primary = "general"

    breakdown: Dict[str, ElectrolyteCompatibilityDetail] = {}

    if primary == "polyol":
        for salt in SUPPORTED_SALTS:
            if salt == baseline_salt:
                status = "Validated"
                eff = "High"
                notes = (
                    "Validated for sulfate chemistry; reconstructs Zn²⁺ solvation sheath by displacing active water, "
                    "suppresses byproduct basic zinc sulfate (BZS) passivation, and elevates HER overpotential for uniform (002) deposition."
                    if salt == "ZnSO4" else
                    f"Validated baseline in {salt} chemistry; modulates solvation structure and elevates HER overpotential."
                )
            elif salt == "ZnSO4":
                status = "Highly Compatible"
                eff = "High"
                notes = "Reconstructs Zn²⁺ solvation sheath by displacing active water, suppresses byproduct basic zinc sulfate (BZS) passivation, and elevates HER overpotential for uniform (002) deposition."
            elif salt == "Zn(OTf)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Theoretically compatible with Zn(OTf)2 due to neutral non-ionic solvation sheath modulation; works synergistically with bulky OTf- anions to promote in situ ZnF2-rich SEI while displacing coordinated water."
            elif salt == "Zn(ClO4)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Weakly coordinating ClO4- enables rapid Zn²⁺ desolvation kinetics; neutral polyols modulate water activity and suppress HER without impeding the ultrafast charge transfer kinetics of perchlorate."
            elif salt == "Zn(TFSI)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "In water-in-salt (WiSE) or concentrated Zn(TFSI)2 systems, polyols bind residual free water molecules, expanding the electrochemical stability window (ESW > 2.2 V) and suppressing water splitting."
            elif salt == "ZnCl2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Concentrated ZnCl2 exhibits rich chlorozinc complex anions ([ZnCl4]2-); polyols intercalate into the complex network to reduce solution viscosity, though high acidity at elevated ZnCl2 concentrations must be monitored."
            elif salt == "Zn(CH3COO)2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Acetate buffers electrolyte pH (~5-6); polyols synergistically regulate Zn²⁺ nucleation morphology without perturbing the mild acetate buffer equilibrium."
            breakdown[salt] = ElectrolyteCompatibilityDetail(
                salt=salt,
                status=status,
                expected_effectiveness=eff,
                notes=notes,
            )

    elif primary == "amide_urea":
        for salt in SUPPORTED_SALTS:
            if salt == baseline_salt:
                status = "Validated"
                eff = "High"
                notes = (
                    "Validated for sulfate chemistry; carbonyl O coordinates Zn²⁺ preferentially over H2O, "
                    "disrupting water hydrogen bonding, eliminating BZS accumulation, and mitigating hydrogen evolution."
                    if salt == "ZnSO4" else
                    f"Validated baseline in {salt} chemistry; strong carbonyl dipole reconstructs Zn²⁺ coordination sphere."
                )
            elif salt == "ZnSO4":
                status = "Highly Compatible"
                eff = "High"
                notes = "Carbonyl O coordinates Zn²⁺ preferentially over H2O, disrupting water hydrogen bonding, eliminating BZS accumulation, and mitigating hydrogen evolution."
            elif salt == "Zn(OTf)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Strongly compatible; amide coordination reconstructs the Zn²⁺ sheath alongside OTf- to promote a stable, compact fluoride/organic hybrid interphase."
            elif salt == "Zn(ClO4)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Amide carbonyls moderate the electric field and coordinate Zn²⁺, balancing the ultra-rapid desolvation of weakly coordinating ClO4- to prevent localized runaway dendrites."
            elif salt == "Zn(TFSI)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Amides readily participate in deep eutectic solvents (DES) or hybrid solvates with Zn(TFSI)2, significantly suppressing free water activity and widening the cathodic stability window."
            elif salt == "ZnCl2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Readily forms low-temperature deep eutectic electrolytes (e.g., ZnCl2-urea DES), altering [ZnClx(H2O)y]2-x speciation, lowering freezing point, and inhibiting dendrites."
            elif salt == "Zn(CH3COO)2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Co-exists stably with acetate anions, contributing solvation sheath modulation while acetate maintains mild pH buffering."
            breakdown[salt] = ElectrolyteCompatibilityDetail(
                salt=salt,
                status=status,
                expected_effectiveness=eff,
                notes=notes,
            )

    elif primary == "thiocarbonyl":
        for salt in SUPPORTED_SALTS:
            if salt == baseline_salt:
                status = "Validated"
                eff = "High"
                notes = (
                    "Validated for sulfate chemistry; adsorbs strongly via soft sulfur on Zn (002) facets, "
                    "regulating 2D zinc ion diffusion and suppressing parasitic HER and BZS formation."
                    if salt == "ZnSO4" else
                    f"Validated baseline in {salt} chemistry; sulfur interfacial adsorption guides planar Zn deposition."
                )
            elif salt == "ZnSO4":
                status = "Highly Compatible"
                eff = "High"
                notes = "Adsorbs strongly via soft sulfur on Zn (002) facets, regulating 2D zinc ion diffusion and suppressing parasitic HER and BZS formation."
            elif salt == "Zn(OTf)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Synergistic dual-protection mechanism: sulfur interfacial adsorption directs smooth planar plating while OTf- reduction generates a fluorinated SEI."
            elif salt == "Zn(ClO4)2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Interfacial thiocarbonyl adsorption acts as a kinetic regulator, moderating the rapid deposition flux induced by non-coordinating ClO4- anions."
            elif salt == "Zn(TFSI)2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Acts effectively as an interfacial adsorption leveler; retains surface-directing capability in fluorinated WiSE formulations."
            elif salt == "ZnCl2":
                status = "Caution / Conditional"
                eff = "Conditional"
                notes = "High nucleophilic Cl- anion concentrations competitively adsorb on the Zn surface, potentially displacing thiocarbonyl ligands; concentration optimization is required to maintain effective surface coverage."
            elif salt == "Zn(CH3COO)2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Operates effectively under acetate's buffered pH; sulfur adsorption guides planar zinc deposition without interfering with acetate coordination."
            breakdown[salt] = ElectrolyteCompatibilityDetail(
                salt=salt,
                status=status,
                expected_effectiveness=eff,
                notes=notes,
            )

    elif primary == "quaternary_ammonium":
        for salt in SUPPORTED_SALTS:
            if salt == baseline_salt:
                status = "Validated"
                eff = "High"
                notes = (
                    "Validated for sulfate chemistry; classic dynamic electrostatic shielding layer (DESL); "
                    "selectively adsorbs at electric-field concentrations to eliminate dendrite initiation."
                    if salt == "ZnSO4" else
                    f"Validated baseline in {salt} chemistry; dynamic electrostatic shielding repels dendrite-forming Zn²⁺ accumulation."
                )
            elif salt == "ZnSO4":
                status = "Highly Compatible"
                eff = "High"
                notes = "Classic dynamic electrostatic shielding layer (DESL); selectively adsorbs at electric-field concentrations to eliminate dendrite initiation."
            elif salt == "Zn(OTf)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Cationic shielding operates synergistically with OTf- anion decomposition, creating a dual electrostatic and fluorinated interphase barrier against dendrites."
            elif salt == "Zn(ClO4)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Counteracts perchlorate's high ionic conductivity and fast kinetics by preventing localized charge clustering and rapid tip growth."
            elif salt == "Zn(TFSI)2":
                status = "Caution / Conditional"
                eff = "Conditional"
                notes = "Bulky organic quaternary ammonium cations may form low-solubility hydrophobic ion pairs [NR4][TFSI] with bulky TFSI- anions, risking phase separation or precipitation; verify solubility limits before robotic formulation."
            elif salt == "ZnCl2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Electrostatic shielding is active, but high ionic strength in concentrated ZnCl2 compacts the electric double layer (EDL); additive dosage may need upward adjustment to sustain effective shielding."
            elif salt == "Zn(CH3COO)2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Fully compatible with acetate buffer electrolytes; electrostatic shielding functions without altering bulk electrolyte equilibrium."
            breakdown[salt] = ElectrolyteCompatibilityDetail(
                salt=salt,
                status=status,
                expected_effectiveness=eff,
                notes=notes,
            )

    elif primary == "sulfoxide":
        for salt in SUPPORTED_SALTS:
            if salt == baseline_salt:
                status = "Validated"
                eff = "High"
                notes = (
                    "Validated for sulfate chemistry; high Gutmann donor number S=O coordinates Zn²⁺ preferentially, "
                    "replaces inner-sphere water, lowers water activity, suppresses hydrogen evolution, and eliminates basic zinc sulfate precipitation."
                    if salt == "ZnSO4" else
                    f"Validated baseline in {salt} chemistry; strong donor coordination modulates primary solvation sheath."
                )
            elif salt == "ZnSO4":
                status = "Highly Compatible"
                eff = "High"
                notes = "High Gutmann donor number S=O coordinates Zn²⁺ preferentially, replaces inner-sphere water, lowers water activity, suppresses hydrogen evolution, and eliminates basic zinc sulfate precipitation."
            elif salt == "Zn(OTf)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Hybrid sulfoxide-triflate solvation suppresses water reactivity while assisting OTf- anion participation in the inner sheath to form a robust ZnF2-rich interphase."
            elif salt == "Zn(ClO4)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Strongly coordinates Zn²⁺ in non-coordinating ClO4- electrolytes, providing robust solvation protection and wide electrochemical stability windows without compromising rate capability."
            elif salt == "Zn(TFSI)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Highly effective in hybrid water-in-salt / molecular co-solvent electrolytes; depresses electrolyte freezing point, widens the voltage window beyond 2.5 V, and suppresses water reduction."
            elif salt == "ZnCl2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Modulates [ZnClx(H2O)y]2-x coordination and lowers solution viscosity; however, strong Zn²⁺-sulfoxide coordination alters chlorozincate equilibrium and should be dosed cautiously."
            elif salt == "Zn(CH3COO)2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Synergistically modulates solvation with acetate ligands, lowering water activity while maintaining stable pH buffering."
            breakdown[salt] = ElectrolyteCompatibilityDetail(
                salt=salt,
                status=status,
                expected_effectiveness=eff,
                notes=notes,
            )

    elif primary == "ether_polyether":
        for salt in SUPPORTED_SALTS:
            if salt == baseline_salt:
                status = "Validated"
                eff = "High"
                notes = (
                    "Validated for sulfate chemistry; flexible Lewis-basic ether oxygens chelate Zn²⁺ gently, "
                    "reducing active water coordination and smoothing interfacial desolvation without excessive polarization."
                    if salt == "ZnSO4" else
                    f"Validated baseline in {salt} chemistry; flexible ether oxygen coordination moderates Zn²⁺ solvation and transport."
                )
            elif salt == "ZnSO4":
                status = "Highly Compatible"
                eff = "High"
                notes = "Flexible Lewis-basic ether oxygens chelate Zn²⁺ gently, displacing inner-sphere water, suppressing BZS flakes, and smoothing interfacial desolvation."
            elif salt == "Zn(OTf)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Neutral ether/glyme ligands co-solvate Zn²⁺ alongside bulky OTf- anions, lowering water activity and fostering a compact ZnF2-rich protective interphase."
            elif salt == "Zn(ClO4)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Weak-to-moderate ether chelation tempers the rapid desolvation kinetics of ClO4-, promoting uniform planar Zn nucleation."
            elif salt == "Zn(TFSI)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Glyme and polyether ligands integrate seamlessly into concentrated Zn(TFSI)2 electrolytes, depressing free water activity and expanding the electrochemical stability window."
            elif salt == "ZnCl2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Ether oxygens help dissociate bulky chlorozincate clusters and lower viscosity; confirm phase miscibility at very high ZnCl2 concentrations."
            elif salt == "Zn(CH3COO)2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Non-ionic ether coordination operates cleanly alongside mild acetate pH buffering without perturbing bulk salt solubility."
            breakdown[salt] = ElectrolyteCompatibilityDetail(
                salt=salt,
                status=status,
                expected_effectiveness=eff,
                notes=notes,
            )

    elif primary == "carboxylate":
        for salt in SUPPORTED_SALTS:
            if salt == baseline_salt:
                status = "Validated"
                eff = "High"
                notes = (
                    "Validated for sulfate chemistry; chelating carboxylate groups coordinate Zn²⁺ strongly, "
                    "buffer interfacial pH to suppress basic zinc sulfate (BZS) precipitation, and guide compact SEI formation."
                    if salt == "ZnSO4" else
                    f"Validated baseline in {salt} chemistry; carboxylate chelation regulates Zn²⁺ flux and buffers interfacial pH."
                )
            elif salt == "ZnSO4":
                status = "Highly Compatible"
                eff = "High"
                notes = "Chelating carboxylate groups coordinate Zn²⁺ strongly, buffer local pH to inhibit basic zinc sulfate (BZS) flakes, and promote dense organic-inorganic SEI formation."
            elif salt == "Zn(OTf)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Carboxylate interfacial chelation works synergistically with OTf- anion reduction to form a hybrid organic-ZnF2 protective interphase."
            elif salt == "Zn(ClO4)2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Strong carboxylate chelation moderates fast ClO4- deposition kinetics and stabilizes local pH near the zinc interface."
            elif salt == "Zn(TFSI)2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Coordinates Zn²⁺ and buffers interfacial pH in TFSI- systems; verify multivalent carboxylate salt solubility in concentrated WiSE formulations."
            elif salt == "ZnCl2":
                status = "Caution / Conditional"
                eff = "Conditional"
                notes = "Highly acidic concentrated ZnCl2 electrolytes protonate weak carboxylates and excess Cl- competes for Zn²⁺ coordination; verify pH stability and solubility limits."
            elif salt == "Zn(CH3COO)2":
                status = "Highly Compatible"
                eff = "High"
                notes = "Shares native carboxylate ligand chemistry with acetate buffer, providing seamless pH stabilization and uniform Zn nucleation."
            breakdown[salt] = ElectrolyteCompatibilityDetail(
                salt=salt,
                status=status,
                expected_effectiveness=eff,
                notes=notes,
            )

    else:
        for salt in SUPPORTED_SALTS:
            if salt == baseline_salt:
                status = "Validated"
                eff = "High"
                notes = f"Validated baseline in {salt} chemistry; confirms experimental efficacy in reported cell format."
            elif salt == "ZnSO4":
                status = "Compatible"
                eff = "Moderate"
                notes = "Standard aqueous baseline; observe whether additive prevents basic zinc sulfate (BZS) passivating flakes and stabilizes plating overpotentials."
            elif salt == "Zn(OTf)2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Triflate electrolyte; assess interfacial synergy with in situ formed ZnF2-rich protective interphase."
            elif salt == "Zn(ClO4)2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Perchlorate system with weakly coordinated ClO4-; check compatibility with high desolvation rate and fast mass transport."
            elif salt == "Zn(TFSI)2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Water-in-salt / concentrated TFSI- regime; evaluate compatibility with expanded electrochemical stability window and solubility in high-concentration salt."
            elif salt == "ZnCl2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Concentrated chloride complexation; evaluate stability against chlorozinc coordination and acidic solution environments."
            elif salt == "Zn(CH3COO)2":
                status = "Compatible"
                eff = "Moderate"
                notes = "Acetate buffer system; evaluate additive interaction with weakly acidic pH environment and acetate ligands."
            breakdown[salt] = ElectrolyteCompatibilityDetail(
                salt=salt,
                status=status,
                expected_effectiveness=eff,
                notes=notes,
            )

    # Synthesize unified cross-chemistry guidance note
    if baseline_salt == "ZnSO4":
        note = "Validated for sulfate chemistry; verify compatibility before using in other electrolytes"
        if primary == "polyol":
            note += "; theoretically compatible with Zn(OTf)2 due to neutral non-ionic solvation sheath modulation."
        elif primary == "amide_urea":
            note += "; theoretically compatible with Zn(OTf)2 and Zn(ClO4)2 due to strong carbonyl coordination."
        elif primary == "thiocarbonyl":
            note += "; theoretically compatible with Zn(OTf)2; exercise caution in ZnCl2 due to competitive Cl- adsorption."
        elif primary == "quaternary_ammonium":
            note += "; theoretically compatible with Zn(OTf)2; caution with Zn(TFSI)2 due to possible ion-pair precipitation."
        elif primary == "sulfoxide":
            note += "; theoretically compatible with Zn(OTf)2, Zn(ClO4)2, and Zn(TFSI)2 via strong donor coordination."
        elif primary == "ether_polyether":
            note += "; theoretically compatible with Zn(OTf)2, Zn(ClO4)2, and Zn(TFSI)2 via flexible ether oxygen coordination."
        elif primary == "carboxylate":
            note += "; theoretically compatible with Zn(OTf)2 and Zn(CH3COO)2 via chelating pH-buffering coordination; exercise caution in acidic ZnCl2."
        else:
            note += "; evaluate electrolyte-specific solvation and interphase behavior."
    elif baseline_salt == "Zn(OTf)2":
        note = "Validated for triflate chemistry; verify compatibility before using in other electrolytes; monitor basic zinc sulfate (BZS) suppression in sulfate chemistries."
    elif baseline_salt == "Zn(ClO4)2":
        note = "Validated for perchlorate chemistry; verify compatibility before using in other electrolytes."
    elif baseline_salt == "Zn(TFSI)2":
        note = "Validated for TFSI chemistry (water-in-salt); verify compatibility before using in other electrolytes."
    elif baseline_salt == "ZnCl2":
        note = "Validated for zinc chloride chemistry; verify compatibility before using in other electrolytes."
    elif baseline_salt == "Zn(CH3COO)2":
        note = "Validated for acetate chemistry; verify compatibility before using in other electrolytes."
    else:
        note = "Parent electrolyte not specified; verify baseline salt compatibility (e.g., 2 M ZnSO4) prior to SDL execution."

    return note, breakdown


# Module-level cache for precomputed default pool fingerprints & descriptors
_DEFAULT_POOL_CACHE_LOCK = threading.Lock()
_DEFAULT_POOL_COMPILED: Optional[List[Dict[str, Any]]] = None


def _compile_pool_items(pool: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    compiled: List[Dict[str, Any]] = []
    seen_canon = set()
    for item in pool:
        if item.get("is_polymer"):
            continue
        smi = (item.get("smiles") or "").strip()
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi, sanitize=True)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        canon_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if canon_smiles in seen_canon:
            continue
        seen_canon.add(canon_smiles)
        fp = get_morgan_fingerprint(mol, standardize_core=False)
        core_fp = get_morgan_fingerprint(mol, standardize_core=True)
        functional_groups = detect_functional_groups(mol, name=item.get("name", ""))
        descriptors = compute_mol_descriptors(mol)
        compiled.append({
            "name": item["name"],
            "smiles": smi,
            "canon_smiles": canon_smiles,
            "mol": mol,
            "fp": fp,
            "core_fp": core_fp,
            "functional_groups": functional_groups,
            "descriptors": descriptors,
        })
    return compiled


def _get_default_pool_compiled() -> List[Dict[str, Any]]:
    global _DEFAULT_POOL_COMPILED
    with _DEFAULT_POOL_CACHE_LOCK:
        if _DEFAULT_POOL_COMPILED is None:
            _DEFAULT_POOL_COMPILED = _compile_pool_items(DEFAULT_POOL)
        return _DEFAULT_POOL_COMPILED


class RDKitSimilarityEngine:
    def __init__(
        self,
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        pubchem_client: Optional[Any] = None,
    ):
        self._using_default_pool = candidate_pool is None
        self.candidate_pool = candidate_pool if candidate_pool is not None else DEFAULT_POOL
        self._descriptors_cache: Dict[str, Dict[str, Any]] = {}
        self._fp_cache: Dict[Tuple[str, bool], Any] = {}
        if pubchem_client is not None:
            self.pubchem_client = pubchem_client
        elif PubChemClient is not None:
            self.pubchem_client = PubChemClient()
        else:
            self.pubchem_client = None

        if self._using_default_pool:
            self.pool_mols = list(_get_default_pool_compiled())
        else:
            self.pool_mols = _compile_pool_items(self.candidate_pool)

        for entry in self.pool_mols:
            canon = entry["canon_smiles"]
            raw_smi = entry["smiles"]
            self._descriptors_cache[canon] = entry["descriptors"]
            self._descriptors_cache[raw_smi] = entry["descriptors"]
            self._fp_cache[(canon, False)] = entry["fp"]
            self._fp_cache[(canon, True)] = entry["core_fp"]

    @staticmethod
    def _compute_mol_descriptors(mol: Chem.Mol) -> Dict[str, Any]:
        """Compute physicochemical descriptors and domain-gated Delaney ESOL from an RDKit Mol."""
        return compute_mol_descriptors(mol)

    def calculate_descriptors(self, smiles: str) -> Optional[Dict[str, Any]]:
        """Calculate physicochemical descriptors (with gated ESOL) for a given SMILES string."""
        if not smiles or not isinstance(smiles, str) or not smiles.strip():
            logger.warning(f"Invalid SMILES string for descriptor calculation: {smiles}")
            return None
        s = smiles.strip()
        cached = self._descriptors_cache.get(s)
        if cached is not None:
            return dict(cached)

        mol = Chem.MolFromSmiles(s, sanitize=True)
        if mol is None or mol.GetNumAtoms() == 0:
            logger.warning(f"Invalid SMILES string for descriptor calculation: {smiles}")
            return None

        canon_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        cached_canon = self._descriptors_cache.get(canon_smiles)
        if cached_canon is not None:
            self._descriptors_cache[s] = cached_canon
            return dict(cached_canon)

        desc = self._compute_mol_descriptors(mol)
        self._descriptors_cache[s] = desc
        self._descriptors_cache[canon_smiles] = desc
        return dict(desc)

    def _get_fp_for_smiles(self, smiles: str, standardize_core: bool = False):
        if not smiles or not isinstance(smiles, str) or not smiles.strip():
            return None
        mol = Chem.MolFromSmiles(smiles.strip(), sanitize=True)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        cache_key = (canon, bool(standardize_core))
        fp = self._fp_cache.get(cache_key)
        if fp is None:
            fp = get_morgan_fingerprint(mol, standardize_core=standardize_core)
            self._fp_cache[cache_key] = fp
        return fp

    def compute_tanimoto(
        self,
        smiles1: str,
        smiles2: str,
        standardize_core: bool = False,
    ) -> Optional[float]:
        """
        Compute chirality-aware Morgan Fingerprint (radius=2, 2048-bit) Tanimoto similarity.
        When ``standardize_core=True``, organic salts/ions are desalted & uncharged first
        (LargestFragmentChooser + Uncharger) so e.g. Sodium citrate matches Citric Acid (1.0).
        """
        fp1 = self._get_fp_for_smiles(smiles1, standardize_core=standardize_core)
        fp2 = self._get_fp_for_smiles(smiles2, standardize_core=standardize_core)
        if fp1 is None or fp2 is None:
            logger.warning(f"Invalid SMILES string for Tanimoto computation: {smiles1}, {smiles2}")
            return None
        return float(TanimotoSimilarity(fp1, fp2))

    def resolve_chemical_name_to_smiles(self, name: str) -> Optional[str]:
        """
        Attempt to resolve a chemical name to a valid SMILES string.
        Blocks nanomaterials/polymers/minerals (returning None), checks the curated pool
        and common aliases (including stripped parentheticals), then queries PubChem.
        """
        if not name or not isinstance(name, str) or not name.strip():
            return None

        cleaned_name = name.strip()

        # 0. Explicit blocklist for nanomaterials, polydisperse polymers, and minerals -> None
        if is_non_small_molecule(cleaned_name):
            return None

        cleaned_lower = cleaned_name.lower()

        # Candidate query variants: full name, base name before trailing (...), and inner (...)
        variants: List[str] = [cleaned_lower]
        m_paren = re.match(r"^(.*?)\s*\(([^()]+)\)\s*$", cleaned_name)
        base_name_raw: Optional[str] = None
        if m_paren:
            base_name_raw = m_paren.group(1).strip()
            inner_raw = m_paren.group(2).strip()
            if base_name_raw and base_name_raw.lower() not in variants:
                variants.append(base_name_raw.lower())
            if inner_raw and inner_raw.lower() not in variants:
                variants.append(inner_raw.lower())

        # 1. Curated pool lookup (skipping flagged polymer / empty-SMILES entries)
        for v in variants:
            for item in self.candidate_pool:
                if item.get("is_polymer") or not (item.get("smiles") or "").strip():
                    continue
                if item["name"].lower() == v:
                    return item["smiles"]

        # 2. Known common aliases lookup for fast offline resilience
        alias_map = {
            "edta-cuna2": "[Na+].[Na+].[Cu+2].[O-]C(=O)CN(CCN(CC(=O)[O-])CC(=O)[O-])CC(=O)[O-]",
            "copper disodium ethylenediaminetetraacetate": "[Na+].[Na+].[Cu+2].[O-]C(=O)CN(CCN(CC(=O)[O-])CC(=O)[O-])CC(=O)[O-]",
            "edta-2na": "C(CN(CC(=O)O)CC(=O)[O-])N(CC(=O)O)CC(=O)[O-].[Na+].[Na+]",
            "disodium edta": "C(CN(CC(=O)O)CC(=O)[O-])N(CC(=O)O)CC(=O)[O-].[Na+].[Na+]",
            "du": "CN1CCCN(C)C1=O",
            "n,n0-dimethylpropyleneurea": "CN1CCCN(C)C1=O",
            "n,n'-dimethylpropyleneurea": "CN1CCCN(C)C1=O",
            "n,n′-dimethylpropyleneurea": "CN1CCCN(C)C1=O",
            "dmi": "CN1CCN(C)C1=O",
            "1,3-dimethyl-2-imidazolidinone": "CN1CCN(C)C1=O",
            "cuso4": "[Cu+2].[O-]S(=O)(=O)[O-]",
            "cuso₄": "[Cu+2].[O-]S(=O)(=O)[O-]",
            "copper sulfate": "[Cu+2].[O-]S(=O)(=O)[O-]",
            "copper(ii) sulfate": "[Cu+2].[O-]S(=O)(=O)[O-]",
            "mnso4": "[Mn+2].[O-]S(=O)(=O)[O-]",
            "mnso₄": "[Mn+2].[O-]S(=O)(=O)[O-]",
            "manganese sulfate": "[Mn+2].[O-]S(=O)(=O)[O-]",
            "manganese(ii) sulfate": "[Mn+2].[O-]S(=O)(=O)[O-]",
            "sc": "[Na+].[Na+].[Na+].C(C(=O)[O-])C(CC(=O)[O-])(C(=O)[O-])O",
            "sodium citrate": "[Na+].[Na+].[Na+].C(C(=O)[O-])C(CC(=O)[O-])(C(=O)[O-])O",
            "trisodium citrate": "[Na+].[Na+].[Na+].C(C(=O)[O-])C(CC(=O)[O-])(C(=O)[O-])O",
            "teabr": "CC[N+](CC)(CC)CC.[Br-]",
            "tmabr": "C[N+](C)(C)C.[Br-]",
            "tpabr": "CCC[N+](CCC)(CCC)CCC.[Br-]",
            "tbabr": "CCCC[N+](CCCC)(CCCC)CCCC.[Br-]",
            "ctab": "CCCCCCCCCCCCCCCC[N+](C)(C)C.[Br-]",
            "sds": "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]",
            "dmso": "CS(=O)C",
        }
        for v in variants:
            if v in alias_map:
                return alias_map[v]

        # 3. PubChem query fallback (full name, then parenthetical-stripped base name)
        if self.pubchem_client:
            query_names = [cleaned_name]
            if base_name_raw and base_name_raw not in query_names:
                query_names.append(base_name_raw)
            for qn in query_names:
                try:
                    smi = self.pubchem_client.name_to_smiles(qn)
                    if smi:
                        mol = Chem.MolFromSmiles(smi, sanitize=True)
                        if mol is not None and mol.GetNumAtoms() > 0:
                            return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                except Exception as e:
                    logger.debug(f"PubChem name resolution failed for '{qn}': {e}")

        return None

    def find_similar_candidates(
        self,
        query_smiles: str,
        top_n: int = 5,
        threshold: float = 0.15,
        baseline_electrolyte: Optional[str] = None,
        use_pubchem: bool = True,
        parent_name: Optional[str] = None,
        standardize_core: bool = False,
        allow_fallback: bool = False,
    ) -> List[CandidateMolecule]:
        """
        Rank molecules based on chirality-aware Morgan fingerprint Tanimoto similarity.
        Optionally searches NCBI PubChem dynamically for structural analogues (ChemCrow approach)
        and integrates them with the curated reference library.
        Computes domain-gated ESOL aqueous solubility and evaluates cross-electrolyte compatibility.

        Args:
            standardize_core: If True, compare desalted/uncharged organic parent cores.
            allow_fallback: If False (default), strictly respect ``threshold`` and return []
                when no candidate meets ``sim >= threshold``. If True, return top available
                candidates annotated explicitly as ``(below threshold fallback)``.
        """
        if not query_smiles or not isinstance(query_smiles, str) or not query_smiles.strip():
            logger.error(f"Invalid SMILES provided for similarity search: {query_smiles}")
            return []

        query_mol = Chem.MolFromSmiles(query_smiles.strip(), sanitize=True)
        if query_mol is None or query_mol.GetNumAtoms() == 0:
            logger.error(f"Invalid SMILES provided for similarity search: {query_smiles}")
            return []

        query_canon_smi = Chem.MolToSmiles(query_mol, canonical=True, isomericSmiles=True)
        query_fp = get_morgan_fingerprint(query_mol, standardize_core=standardize_core)
        fp_field = "core_fp" if standardize_core else "fp"
        metric_suffix = ", Core-Standardized" if standardize_core else ""

        candidates_to_score = []

        # 1. From curated reference pool
        for item in self.pool_mols:
            sim = float(TanimotoSimilarity(query_fp, item[fp_field]))
            cand_canon = item["canon_smiles"]
            if cand_canon != query_canon_smi and (
                not parent_name or item["name"].strip().lower() != parent_name.strip().lower()
            ):
                if sim >= 1.0:
                    sim = 0.99
                candidates_to_score.append({
                    "name": item["name"],
                    "smiles": item["smiles"],
                    "canon_smiles": cand_canon,
                    "mol": item["mol"],
                    "descriptors": item["descriptors"],
                    "functional_groups": item["functional_groups"],
                    "sim": sim,
                    "source": "Curated DB",
                    "metric": f"Tanimoto (Morgan R=2, Curated DB{metric_suffix})",
                })

        # 2. Dynamic PubChem fast 2D similarity search (ChemCrow inspired)
        if use_pubchem and self.pubchem_client:
            try:
                pubchem_cutoff = max(70, min(95, int(threshold * 100)))
                pubchem_hits = self.pubchem_client.search_similar_compounds(
                    query_smiles=query_smiles,
                    threshold=pubchem_cutoff,
                    max_records=15,
                )
                for hit in pubchem_hits:
                    h_smi = hit.get("smiles")
                    if not h_smi:
                        continue
                    h_mol = Chem.MolFromSmiles(h_smi, sanitize=True)
                    if h_mol is None or h_mol.GetNumAtoms() == 0:
                        continue
                    h_canon = Chem.MolToSmiles(h_mol, canonical=True, isomericSmiles=True)
                    if h_canon == query_canon_smi:
                        continue

                    h_fp = get_morgan_fingerprint(h_mol, standardize_core=standardize_core)
                    h_sim = float(TanimotoSimilarity(query_fp, h_fp))
                    if h_sim >= 1.0:
                        h_sim = 0.99

                    candidates_to_score.append({
                        "name": hit.get("name") or f"PubChem CID {hit.get('cid')}",
                        "smiles": h_smi,
                        "canon_smiles": h_canon,
                        "mol": h_mol,
                        "sim": h_sim,
                        "source": "PubChem Live",
                        "metric": f"Tanimoto (Morgan R=2, PubChem Live{metric_suffix})",
                    })
            except Exception as e:
                logger.warning(f"Dynamic PubChem similarity search encountered an error: {e}")

        # Deduplicate candidates by canonical SMILES (keeping highest similarity score, prioritizing curated name if equal)
        unique_cands: Dict[str, Dict[str, Any]] = {}
        for c in candidates_to_score:
            c_canon = c.get("canon_smiles") or Chem.MolToSmiles(c["mol"], canonical=True, isomericSmiles=True)
            if c_canon not in unique_cands:
                unique_cands[c_canon] = c
            else:
                existing = unique_cands[c_canon]
                if c["sim"] > existing["sim"]:
                    unique_cands[c_canon] = c
                elif c["sim"] == existing["sim"] and existing["source"] != "Curated DB" and c["source"] == "Curated DB":
                    unique_cands[c_canon] = c

        scored_list = list(unique_cands.values())
        scored_list.sort(key=lambda x: x["sim"], reverse=True)

        filtered_matches = [c for c in scored_list if c["sim"] >= threshold]
        used_fallback = False
        if filtered_matches:
            top_matches = filtered_matches[:top_n]
        elif allow_fallback:
            top_matches = scored_list[:top_n]
            used_fallback = True
        else:
            return []

        results = []
        for item in top_matches:
            mol = item["mol"]
            sim = item["sim"]
            desc = item.get("descriptors") or self._compute_mol_descriptors(mol)

            mw = desc["molecular_weight"]
            logp = desc["logp"]
            logs = desc["logs"]  # Already domain-gated (None when outside ESOL domain)
            esol_reason = desc.get("esol_reason", "")
            tpsa = desc["tpsa"]
            hbd = desc["hbd"]
            hba = desc["hba"]
            rot_bonds = desc["rotatable_bonds"]

            if logs is None:
                solubility_warning = (
                    f"Outside ESOL domain ({esol_reason or 'non-neutral/ionic/inorganic/macromolecular species'}): "
                    "verify experimental aqueous solubility before automated liquid handling."
                )
            elif logs < -4.0:
                solubility_warning = "WARNING: Low intrinsic solubility (LogS < -4). Requires heated stirring or co-solvent during SDL dispensing."
            elif logs > 1.0:
                solubility_warning = "Highly water-soluble (ESOL LogS > 1.0 upper extrapolation regime); confirm stock solubility and viscosity experimentally."
            else:
                solubility_warning = "Aqueous solubility limits optimal for automated liquid handling."

            source_tag = f" [{item['source']}]" if "source" in item else ""
            metric_str = item.get("metric", "Tanimoto (Morgan R=2)")
            if used_fallback or sim < threshold:
                metric_str = f"{metric_str} (below threshold fallback)"
                rationale = (
                    f"Below-threshold fallback analogue (Tanimoto similarity: {sim:.2f} < {threshold:.2f}){source_tag}. "
                    f"Features functional motifs ({hbd} H-bond donors, {hba} acceptors)."
                )
            else:
                rationale = (
                    f"Tanimoto similarity of {sim:.2f} to target{source_tag}. "
                    f"Shares structural motifs with {hbd} H-bond donors and {hba} acceptors."
                )

            # Electrochemical compatibility reasoning across 6 major ZIB electrolyte salts
            compat_note, compat_breakdown = assess_electrolyte_compatibility(
                mol=mol,
                baseline_electrolyte=baseline_electrolyte,
            )

            parent_scaffold_name = parent_name or "Literature Reference Scaffold"
            chemo_rationale = generate_chemoinformatic_rationale(
                cand_name=item["name"],
                cand_mol=mol,
                parent_name=parent_scaffold_name,
                similarity_score=sim,
                logs=logs,
                lang="en",
            )

            cand = CandidateMolecule(
                name=item["name"],
                smiles=item["smiles"],
                similarity_score=sim,
                similarity_metric=metric_str,
                molecular_weight=mw,
                logp=logp,
                logs=logs,
                tpsa=tpsa,
                hbd=hbd,
                hba=hba,
                rotatable_bonds=rot_bonds,
                rationale=rationale,
                sdl_formulation_notes=solubility_warning,
                parent_baseline_electrolyte=baseline_electrolyte,
                electrolyte_compatibility_note=compat_note,
                electrolyte_compatibility_breakdown=compat_breakdown,
                parent_scaffold_name=parent_scaffold_name,
                parent_scaffold_smiles=query_smiles,
                parent_scaffold_similarity=sim,
                ai_rationale=chemo_rationale["full_rationale"],
                functional_motif_rationale=chemo_rationale["functional_motifs"],
                physical_hypothesis=chemo_rationale["physical_hypothesis"],
            )
            results.append(cand)

        return results


def generate_chemoinformatic_rationale(
    cand_name: str,
    cand_mol: Optional[Chem.Mol],
    parent_name: str,
    similarity_score: float,
    logs: Optional[float] = None,
    lang: str = "en",
) -> Dict[str, str]:
    """
    Generate structured chemoinformatic rationale for Tier 2 AI-suggested novel analogues.
    Strictly gates Delaney ESOL saturation statements on ``is_esol_applicable`` so ionic salts,
    zwitterions, inorganics, gases, and macromolecules never emit unphysical saturation figures.
    """
    groups = detect_functional_groups(cand_mol, name=cand_name) if (cand_mol or cand_name) else ["general"]

    # Gate ESOL strictly on applicability domain
    esol_ok = False
    esol_reason = "Outside ESOL domain"
    valid_logs: Optional[float] = None
    if cand_mol is not None:
        esol_ok, esol_reason = is_esol_applicable(cand_mol, logs)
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

    if lang == "zh":
        anchor_txt = f"锚定于文献已验证母体骨架 **{parent_name}**（Tanimoto 结构相似度：**{similarity_score:.2f}**）。"
        if "polyol" in groups:
            motif_txt = "富含多羟基 (-OH) 亲锌基序，能有效置换配位水分子重构 Zn²⁺ 初级溶剂化鞘层，打断活性氢键网络，抑制碱式硫酸锌 (BZS) 钝化并提升析氢反应 (HER) 过电位。"
        elif "amide_urea" in groups:
            motif_txt = "具有高偶极矩极性羰基/酰胺基团，优先于活性自由水与 Zn²⁺ 配位，改变内层溶剂化配位几何结构并抑制寄生析氢反应 (HER)。"
        elif "thiocarbonyl" in groups:
            motif_txt = "软硫供体原子在 Zn (002) 晶面表现出特异性亲锌吸附，引导 Zn²⁺ 二维表面均匀扩散并抑制枝晶尖端生长。"
        elif "quaternary_ammonium" in groups:
            motif_txt = "带正电的季铵基阳离子在微突起尖端建立动态自愈合静电屏蔽层，将后续 Zn²⁺ 通量重定向至平坦凹面，实现平面均匀沉积。"
        elif "sulfoxide" in groups:
            motif_txt = "高极性 S=O 亚砜基序配位进入 Zn²⁺ 内溶剂化鞘层，高效排斥自由水分子并拓宽电解液的电化学稳定窗口。"
        elif "ether_polyether" in groups:
            motif_txt = "柔性醚氧连接提供适度的路易斯碱性配位 Zn²⁺，平滑电解液-电极界面离子传输且不增加过高的去溶剂化能垒。"
        elif "carboxylate" in groups:
            motif_txt = "螯合羧酸基团引导均匀的 Zn²⁺ 界面定向迁移，并促进原位构建致密的有机-无机复合固态电解质界面膜 (SEI)。"
        else:
            motif_txt = "极性功能基序降低去溶剂化活化能垒，优化电极表面电场均匀分布，并平抑界面电荷转移极化。"

        if not esol_ok or valid_logs is None or theor_sat_mm is None or hard_ceil_mm is None:
            hypo_txt = (
                f"保留源自母体 {parent_name} 的关键 Zn²⁺ 界面调控机制；该物种超出 Delaney ESOL 适用域"
                f"（Outside ESOL domain：{esol_reason}），自动化移液前请实验验证实际水相溶解度上限。"
            )
        elif valid_logs > 1.0:
            hypo_txt = (
                f"在继承母体 {parent_name} 亲锌界面吸附与溶剂化调控特性的同时，属于极高水溶性小分子"
                "（ESOL LogS > 1.0，>10 M 高溶解度外推区间）；配液前请实验确认母液溶解度与黏度。"
            )
        elif valid_logs > -2.0:
            hypo_txt = (
                f"在继承母体 {parent_name} 亲锌界面吸附与溶剂化调控特性的同时，保持优异的水相溶解度"
                f"（理论饱和度 {theor_sat_mm:.1f} mM），消除自动化移液通道沉淀析出隐患并抑制晶核引发的枝晶短路。"
            )
        else:
            hypo_txt = (
                f"保留源自母体 {parent_name} 的关键 Zn²⁺ 界面配位特征，并通过严格执行 Delaney ESOL 80% 溶解度安全上限"
                f"（{hard_ceil_mm:.1f} mM），在保证强界面吸附的同时确保自动化移液安全性。"
            )

    elif lang == "fr":
        anchor_txt = f"Ancré sur l'échafaudage de la littérature **{parent_name}** (Similarité de Tanimoto : **{similarity_score:.2f}**)."
        if "polyol" in groups:
            motif_txt = "Les motifs hydroxyles (-OH) denses modulent la gaine de solvatation primaire de Zn²⁺ en déplaçant l'eau coordonnée, perturbant les réseaux hydrogène et supprimant la passivation par le sulfate basique de zinc (BZS)."
        elif "amide_urea" in groups:
            motif_txt = "Les motifs donneurs carbonyles et azotés polarisés se coordinent préférentiellement à Zn²⁺ par rapport à l'eau active, reconstruisant la sphère de coordination interne et augmentant la surtension de dégagement d'hydrogène (HER)."
        elif "thiocarbonyl" in groups:
            motif_txt = "Les motifs donneurs de soufre mous présentent une forte adsorption zincophile sur les facettes cristallines Zn (002), guidant une diffusion bidimensionnelle uniforme des ions zinc et supprimant la propagation dendritique."
        elif "quaternary_ammonium" in groups:
            motif_txt = "Les têtes cationiques d'ammonium quaternaire établissent un bouclier électrostatique dynamique sur les protubérances de zinc, repoussant le flux de Zn²⁺ vers les creux pour un dépôt planaire homogène."
        elif "sulfoxide" in groups:
            motif_txt = "Les motifs sulfoxydes S=O hautement polaires coordinent Zn²⁺ dans la sphère interne de solvatation, remplaçant l'eau libre et élargissant la fenêtre de stabilité électrochimique de l'électrolyte."
        elif "ether_polyether" in groups:
            motif_txt = "Les liaisons éther oxygène flexibles fournissent une basicité de Lewis modérée pour coordonner Zn²⁺, fluidifiant le transport ionique interfacial sans pénalité excessive de désolvatation."
        elif "carboxylate" in groups:
            motif_txt = "Les motifs carboxylates chélatants guident une migration interfaciale uniforme de Zn²⁺ et favorisent la formation in situ d'une interphase protectrice composite organique-inorganique (SEI)."
        else:
            motif_txt = "Les motifs fonctionnels polaires abaissent l'énergie d'activation de désolvatation, optimisent la distribution du champ électrique interfacial et modèrent la cinétique de transfert de charge."

        if not esol_ok or valid_logs is None or theor_sat_mm is None or hard_ceil_mm is None:
            hypo_txt = (
                f"Maintient la coordination interfaciale issue de {parent_name} ; toutefois, cette espèce est hors du domaine "
                f"d'applicabilité Delaney ESOL (Outside ESOL domain : {esol_reason}) — vérifier la solubilité aqueuse expérimentalement."
            )
        elif valid_logs > 1.0:
            hypo_txt = (
                f"Préserve la régulation interfaciale de {parent_name} avec une solubilité aqueuse très élevée "
                "(ESOL LogS > 1.0, >10 M en régime d'extrapolation) ; confirmer la viscosité et la solubilité mère expérimentalement."
            )
        elif valid_logs > -2.0:
            hypo_txt = (
                f"Préserve l'adsorption interfaciale zincophile et la régulation de solvatation de {parent_name} tout en garantissant "
                f"une haute solubilité aqueuse (saturation théorique de {theor_sat_mm:.1f} mM) pour éliminer les précipitations en canaux de pipetage."
            )
        else:
            hypo_txt = (
                f"Maintient la coordination interfaciale essentielle avec Zn²⁺ issue de {parent_name} tout en appliquant "
                f"un plafond de sécurité Delaney ESOL de 80% ({hard_ceil_mm:.1f} mM) pour concilier forte adsorption et sécurité de distribution."
            )

    else:
        anchor_txt = f"Anchored to literature scaffold **{parent_name}** (Tanimoto Similarity: **{similarity_score:.2f}**)."
        if "polyol" in groups:
            motif_txt = "Dense hydroxyl (-OH) motifs modulate the primary Zn²⁺ solvation sheath by displacing coordinated water molecules, disrupting hydrogen-bonding networks, and suppressing basic zinc sulfate (BZS) byproduct passivation."
        elif "amide_urea" in groups:
            motif_txt = "Polarized carbonyl and nitrogen donor motifs coordinate Zn²⁺ preferentially over active water, reconstructing the inner coordination sphere and elevating the hydrogen evolution (HER) overpotential."
        elif "thiocarbonyl" in groups:
            motif_txt = "Soft sulfur donor motifs exhibit strong zincophilic adsorption on Zn (002) crystal facets, directing uniform 2D zinc ion diffusion and suppressing dendrite propagation."
        elif "quaternary_ammonium" in groups:
            motif_txt = "Cationic quaternary ammonium heads establish a dynamic electrostatic shield on zinc protuberances, repelling incoming Zn²⁺ toward planar valleys for uniform deposition."
        elif "sulfoxide" in groups:
            motif_txt = "Highly polar S=O sulfoxide motifs coordinate Zn²⁺ into the inner solvation shell, replacing free water molecules and broadening the electrolyte electrochemical stability window."
        elif "ether_polyether" in groups:
            motif_txt = "Flexible ether oxygen linkages provide moderate Lewis basicity to coordinate Zn²⁺, smoothing interfacial ion transport without excessive desolvation activation penalty."
        elif "carboxylate" in groups:
            motif_txt = "Chelating carboxylate groups guide uniform Zn²⁺ interfacial migration and promote in situ organic-inorganic composite protective interphase (SEI) formation."
        else:
            motif_txt = "Polar functional motifs lower desolvation activation energy, optimize interfacial electric field distribution, and moderate charge transfer kinetics."

        if not esol_ok or valid_logs is None or theor_sat_mm is None or hard_ceil_mm is None:
            hypo_txt = (
                f"Maintains interfacial regulation motifs from {parent_name}; Outside ESOL domain ({esol_reason}) — "
                "verify experimental aqueous solubility limits before automated liquid dispensing."
            )
        elif valid_logs > 1.0:
            hypo_txt = (
                f"Preserves the zincophilic interfacial adsorption and solvation structure of {parent_name} with very high aqueous solubility "
                "(ESOL LogS > 1.0 / >10 M upper extrapolation regime); confirm stock solubility and viscosity experimentally before dispensing."
            )
        elif valid_logs > -2.0:
            hypo_txt = (
                f"Preserves the zincophilic interfacial adsorption and solvation structure of {parent_name} while maintaining favorable aqueous solubility "
                f"({theor_sat_mm:.1f} mM theoretical saturation) to eliminate pipetting channel precipitation and inhibit crystal-nucleated dendrites."
            )
        else:
            hypo_txt = (
                f"Maintains essential interfacial coordination with Zn²⁺ from {parent_name} while enforcing an 80% Delaney ESOL safety ceiling "
                f"({hard_ceil_mm:.1f} mM) to balance strong surface adsorption with automated liquid dispensing safety."
            )

    full_txt = f"{anchor_txt} {motif_txt} {hypo_txt}"
    return {
        "parent_anchor": anchor_txt,
        "functional_motifs": motif_txt,
        "physical_hypothesis": hypo_txt,
        "full_rationale": full_txt,
    }
