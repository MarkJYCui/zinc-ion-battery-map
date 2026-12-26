"""
Chemical Formula Detection, Hill/Inorganic Ordering & Conventional Unicode Formatting.
Extracted from ``discovery/formula_utils.py`` into ``discovery/chem/formula_parser.py``.
"""

from __future__ import annotations

from collections import Counter
import logging
import re
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from rdkit import Chem

from discovery.chem.registry import CURATED_FORMULAS
from discovery.text_formatting import (
    apply_formula_unicode_replacements,
    clean_scientific_text,
)

logger = logging.getLogger(__name__)

PERIODIC_TABLE_ELEMENTS: Set[str] = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
}

KNOWN_FORMULA_ABBREVIATIONS: Set[str] = {
    "GO", "rGO", "CNT", "MXene", "OTf", "TFSI", "FSI", "OAc", "Ac", "DU", "DMI", "SDS", "CTAB", "EDTA",
}

# Ligand abbreviations that may legitimately appear inside salt formulas (e.g., LiTFSI, Zn(OTf)2)
_LIGAND_ABBREVIATIONS: Tuple[str, ...] = ("TFSI", "OTf", "OAc", "FSI", "Ac")

# Common chemical/battery/polymer acronyms that happen to parse as periodic-table element sequences
# (e.g., PVP -> V + P2, PC -> P + C, PS -> P + S) and must NEVER be scrambled into inorganic formulas.
_NON_FORMULA_ACRONYMS: FrozenSet[str] = frozenset({
    "PVP", "PVA", "PAM", "PEG", "PEO", "PAA", "PAN", "PBI", "PBS", "CBS", "CMC",
    "PVC", "PVDF", "PTFE", "PC", "PS", "CS", "SN", "CN", "SC", "EC", "DMC", "DEC",
    "EMC", "FEC", "VC", "DME", "THF", "DMF", "DMSO", "NMP", "HMPA", "HEPES", "MES",
    "MOPS", "PIPES", "TRIS", "AcOH", "EtOH", "MeOH", "iPrOH", "BuOH", "TEABr", "TBABr",
    "TMABr", "TPABr", "SDBS", "CNTs", "MWCNT", "SWCNT",
})

INORGANIC_METALS: Set[str] = {
    "Li", "Na", "K", "Rb", "Cs", "Fr",
    "Be", "Mg", "Ca", "Sr", "Ba", "Ra",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Al", "Ga", "In", "Tl", "Sn", "Pb", "Bi",
    "La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Th", "Pa", "U",
}

INORGANIC_ELEMENT_PRIORITY: Dict[str, int] = {
    "Li": 10, "Na": 11, "K": 12, "Rb": 13, "Cs": 14,
    "Be": 15, "Mg": 16, "Ca": 17, "Sr": 18, "Ba": 19,
    "Sc": 20, "Ti": 21, "V": 22, "Cr": 23, "Mn": 24,
    "Fe": 25, "Co": 26, "Ni": 27, "Cu": 28, "Zn": 29,
    "Al": 30, "Ga": 31, "In": 32, "Sn": 33, "Pb": 34, "Bi": 35,
    "Ag": 36, "Cd": 37, "Zr": 38, "Nb": 39, "Mo": 40, "Pd": 41, "Pt": 42, "Au": 43,
    "B": 52, "C": 53, "Si": 54, "N": 55, "P": 56, "As": 57, "S": 58, "Se": 60,
    "O": 75, "H": 80,
    "F": 90, "Cl": 92, "Br": 94, "I": 96,
}

SUB_TO_DIGIT = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
SUPER_TO_ASCII = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
DIGIT_TO_SUB = str.maketrans("0123456789+-", "₀₁₂₃₄₅₆₇₈₉⁺⁻")
DIGIT_ONLY_TO_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

_HYDRATE_SPLIT_RE: re.Pattern[str] = re.compile(r"([·•])")
_HYDRATE_LEAD_RE: re.Pattern[str] = re.compile(r"^(\d+|x)(?=[A-Z(])")
_SUB_DIGIT_RE: re.Pattern[str] = re.compile(r"([A-Za-z)\]])(\d+)(?![+-])")
_HYPHEN_PROSE_RE: re.Pattern[str] = re.compile(r"-[A-Za-z]|\d+-[a-zA-Z]")
_HYDRATE_X_RE: re.Pattern[str] = re.compile(r"[·•]x(?=[A-Z])")
_LOWER_RUN_RE: re.Pattern[str] = re.compile(r"[a-z]{2,}")
_NON_ELEM_STRIP_RE: re.Pattern[str] = re.compile(r"[\d₀-₉()\[\]{}+^·•.*²³⁺⁻/\\=\-]")
_ELEM_TOKEN_RE: re.Pattern[str] = re.compile(r"[A-Z][a-z]?")
_FORMULA_PAIR_RE: re.Pattern[str] = re.compile(r"([A-Z][a-z]?)([₀₁₂₃₄₅₆₇₈₉\d]*)")
_TRAILING_PAREN_STRIP_RE: re.Pattern[str] = re.compile(r"\s*\([^)]*\)\s*$")

# Lowercase lookup cache built from CURATED_FORMULAS
_CURATED_FORMULAS_LOWER: Dict[str, str] = {k.lower(): v for k, v in CURATED_FORMULAS.items()}
_CURATED_FORMULA_VALUES: FrozenSet[str] = frozenset(CURATED_FORMULAS.values())


def _has_ligand_abbreviation(s: str) -> bool:
    """Return True if formula string contains an embedded battery ligand abbreviation."""
    for ab in ("TFSI", "OTf", "OAc", "FSI"):
        if ab in s:
            return True
    return "(Ac)" in s or "AcO" in s


def _sub_digit_match(m: re.Match[str]) -> str:
    return m.group(1) + m.group(2).translate(DIGIT_ONLY_TO_SUB)


def _subscript_structured_formula(formula: str) -> str:
    """
    Convert ASCII stoichiometry digits inside parenthesized formulas, ligand-salt formulas,
    or hydrates (e.g. 'Zn(CF3SO3)2', 'Al2(SO4)3', '(NH4)2SO4', 'CuSO4·5H2O', 'Zn(TFSI)2')
    into Unicode subscripts while preserving parentheses, ligand tokens, and hydrate multipliers.
    """
    parts = _HYDRATE_SPLIT_RE.split(formula)
    out_parts: List[str] = []
    for idx, part in enumerate(parts):
        if part in ("·", "•"):
            out_parts.append("·")
            continue
        prefix = ""
        body = part
        if idx > 0:
            m_lead = _HYDRATE_LEAD_RE.match(body)
            if m_lead:
                prefix = m_lead.group(1)
                body = body[len(prefix) :]
        body_sub = _SUB_DIGIT_RE.sub(_sub_digit_match, body)
        out_parts.append(prefix + body_sub)
    return "".join(out_parts)


def _has_balanced_parens(s: str) -> bool:
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def is_chemical_formula(s: str) -> bool:
    """Check if a string represents an actual chemical formula rather than a chemical name or acronym."""
    if not s or not isinstance(s, str):
        return False
    s_clean = s.strip()
    if not s_clean or s_clean in _NON_FORMULA_ACRONYMS:
        return False
    if s_clean in KNOWN_FORMULA_ABBREVIATIONS or s_clean in _CURATED_FORMULA_VALUES:
        return True
    if " " in s_clean or "," in s_clean or ";" in s_clean:
        return False
    if _HYPHEN_PROSE_RE.search(s_clean):
        return False

    temp = s_clean
    for ab in ("TFSI", "OTf", "OAc", "FSI"):
        temp = temp.replace(ab, "")
    temp = temp.replace("(Ac)", "")
    temp = _HYDRATE_X_RE.sub("·", temp)

    if _LOWER_RUN_RE.search(temp) or not _has_balanced_parens(s_clean):
        return False

    stripped = _NON_ELEM_STRIP_RE.sub("", temp)
    if not stripped:
        return _has_ligand_abbreviation(s_clean)
    tokens = _ELEM_TOKEN_RE.findall(stripped)
    if "".join(tokens) != stripped:
        return False
    return all(tok in PERIODIC_TABLE_ELEMENTS for tok in tokens)


def _render_ordered_counts(ordered: List[str], atom_counts: Dict[str, int]) -> str:
    raw = "".join(f"{el}{atom_counts[el] if atom_counts[el] > 1 else ''}" for el in ordered)
    return raw.translate(DIGIT_ONLY_TO_SUB)


def _order_organic_or_carbide(elements: List[str], atom_counts: Dict[str, int]) -> str:
    """Order metal-free carbon-containing formulas (Hill system or binary SiC/B4C carbides)."""
    if "H" not in elements and len(elements) == 2 and ("Si" in elements or "B" in elements):
        metalloid = "Si" if "Si" in elements else "B"
        return _render_ordered_counts([metalloid, "C"], atom_counts)
    ordered = ["C"]
    if "H" in elements:
        ordered.append("H")
    ordered.extend(sorted(e for e in elements if e not in ("C", "H")))
    return _render_ordered_counts(ordered, atom_counts)


def _order_metal_compound(elements: List[str], atom_counts: Dict[str, int]) -> str:
    """Order metal salts, hydroxides, bicarbonates, hydrogen-oxoanions, and organometallics."""
    metals = sorted(
        (e for e in elements if e in INORGANIC_METALS),
        key=lambda e: INORGANIC_ELEMENT_PRIORITY.get(e, 25),
    )
    non_metals = [e for e in elements if e not in INORGANIC_METALS]
    nm_set = set(non_metals)

    if nm_set == {"C", "H", "O"} and atom_counts["C"] == 1 and atom_counts["H"] == 1 and atom_counts["O"] == 3:
        ordered = metals + ["H", "C", "O"]
    elif "C" in nm_set:
        ordered_nm: List[str] = ["C"]
        if "H" in nm_set:
            ordered_nm.append("H")
        ordered_nm.extend(sorted(e for e in non_metals if e not in ("C", "H")))
        ordered = metals + ordered_nm
    elif nm_set == {"H", "O"}:
        ordered = metals + ["O", "H"]
    elif "H" in nm_set and "O" in nm_set and any(c in nm_set for c in ("P", "S", "As", "Se", "B")):
        central = sorted(
            (e for e in non_metals if e not in ("H", "O")),
            key=lambda e: INORGANIC_ELEMENT_PRIORITY.get(e, 60),
        )
        ordered = metals + ["H"] + central + ["O"]
    else:
        ordered = metals + sorted(non_metals, key=lambda e: INORGANIC_ELEMENT_PRIORITY.get(e, 85))
    return _render_ordered_counts(ordered, atom_counts)


def _order_inorganic_nonmetal(elements: List[str], atom_counts: Dict[str, int]) -> str:
    """Order metal-free, carbon-free inorganic compounds (ammonia, ammonium salts, oxacids)."""
    elem_set = set(elements)
    if elem_set == {"N", "H"}:
        return _render_ordered_counts(["N", "H"], atom_counts)

    if (
        "N" in elem_set
        and "H" in elem_set
        and atom_counts["H"] >= 4 * atom_counts["N"]
        and any(x in elem_set for x in ("F", "Cl", "Br", "I", "S", "O", "P"))
    ):
        if (
            elem_set == {"N", "H", "S", "O"}
            and atom_counts["N"] == 2
            and atom_counts["H"] == 8
            and atom_counts["S"] == 1
            and atom_counts["O"] == 4
        ):
            return "(NH₄)₂SO₄"
        other = sorted(
            (e for e in elements if e not in ("N", "H")),
            key=lambda e: INORGANIC_ELEMENT_PRIORITY.get(e, 90),
        )
        return _render_ordered_counts(["N", "H"] + other, atom_counts)

    if "H" in elem_set and len(elements) > 1:
        other_elems = [e for e in elements if e != "H"]
        if "O" in other_elems and any(h in other_elems for h in ("Cl", "Br", "I", "F")):
            halogens = [e for e in other_elems if e in ("F", "Cl", "Br", "I")]
            rest = [e for e in other_elems if e not in ("F", "Cl", "Br", "I", "O")]
            ordered = ["H"] + sorted(rest, key=lambda e: INORGANIC_ELEMENT_PRIORITY.get(e, 60)) + halogens + ["O"]
        else:
            ordered = ["H"] + sorted(other_elems, key=lambda e: INORGANIC_ELEMENT_PRIORITY.get(e, 80))
        return _render_ordered_counts(ordered, atom_counts)

    ordered = sorted(elements, key=lambda e: INORGANIC_ELEMENT_PRIORITY.get(e, 80))
    return _render_ordered_counts(ordered, atom_counts)


def _order_and_format_counts(atom_counts: Dict[str, int]) -> str:
    """Order elemental counts into conventional organic/inorganic formula with Unicode subscripts."""
    elements = [el for el, cnt in atom_counts.items() if cnt > 0]
    if not elements:
        return ""
    has_metal = any(el in INORGANIC_METALS for el in elements)
    if has_metal:
        return _order_metal_compound(elements, atom_counts)
    if "C" in elements:
        return _order_organic_or_carbide(elements, atom_counts)
    return _order_inorganic_nonmetal(elements, atom_counts)


def mol_to_conventional_formula(mol: Any) -> str:
    """
    Convert an RDKit Mol object to a conventional chemical formula.
    - Pure organic molecules: Hill system (C, then H, then alphabetical).
    - Inorganic compounds and metal salts: Cation/metal first (Li, Na, K, Zn, etc.),
      followed by hydrogen-oxoanions (KH2PO4, NaHCO3), central nonmetals (N, P, S),
      oxygen (O), hydrogen (H), halogens (Cl, Br, I, F).
    """
    if mol is None:
        return ""
    atom_counts: Dict[str, int] = Counter()
    for atom in mol.GetAtoms():
        sym = str(atom.GetSymbol())
        atom_counts[sym] += 1
        h_on_atom = int(atom.GetTotalNumHs())
        if h_on_atom > 0:
            atom_counts["H"] += h_on_atom
    return _order_and_format_counts(atom_counts)


def normalize_formula_to_conventional(raw_formula: str) -> str:
    """
    Universally convert any alphabetical Hill formula string (e.g., 'ClLi', 'ClNa', 'Cl2Zn', 'O4SZn', 'MgSO4')
    into conventional IUPAC chemical notation ('LiCl', 'NaCl', 'ZnCl₂', 'ZnSO₄', 'MgSO₄').
    Preserves ligand abbreviations (LiTFSI, Zn(OTf)2), parenthesized formulas (Al2(SO4)3, (NH4)2SO4),
    and hydrates (CuSO4·5H2O). If raw_formula is not a chemical formula (e.g., chemical name or acronym
    like PVP/PC), returns it unchanged without mangling.
    """
    if not raw_formula:
        return ""
    clean_raw = raw_formula.strip()
    if clean_raw in _NON_FORMULA_ACRONYMS:
        return clean_raw
    if clean_raw in CURATED_FORMULAS:
        return CURATED_FORMULAS[clean_raw]
    if not is_chemical_formula(clean_raw):
        return clean_raw

    if (
        _has_ligand_abbreviation(clean_raw)
        or "(" in clean_raw
        or ")" in clean_raw
        or "·" in clean_raw
        or "•" in clean_raw
    ):
        return _subscript_structured_formula(clean_raw)

    tokens = _FORMULA_PAIR_RE.findall(clean_raw)
    if not tokens or "".join(t[0] + t[1] for t in tokens) != clean_raw:
        return clean_raw
    if not all(el in PERIODIC_TABLE_ELEMENTS for el, _ in tokens):
        return clean_raw

    counts: Dict[str, int] = {}
    for el, c_str in tokens:
        c_val = int(c_str.translate(SUB_TO_DIGIT)) if c_str else 1
        counts[el] = counts.get(el, 0) + c_val

    return _order_and_format_counts(counts)


def get_chemical_formula(smiles: Optional[str] = None, name: Optional[str] = None) -> str:
    """Return conventional standard chemical / molecular formula with Unicode subscripts."""
    if name:
        stripped_name = name.strip()
        if stripped_name in CURATED_FORMULAS:
            return CURATED_FORMULAS[stripped_name]
        name_lower = stripped_name.lower()
        curated_hit = _CURATED_FORMULAS_LOWER.get(name_lower)
        if curated_hit is not None:
            return curated_hit
        clean_base = _TRAILING_PAREN_STRIP_RE.sub("", stripped_name).strip()
        if clean_base and clean_base.lower() != name_lower:
            base_hit = _CURATED_FORMULAS_LOWER.get(clean_base.lower())
            if base_hit is not None:
                return base_hit
        if is_chemical_formula(stripped_name):
            norm = normalize_formula_to_conventional(stripped_name)
            if norm:
                return norm
    if smiles:
        try:
            mol = Chem.MolFromSmiles(smiles.strip())
            if mol is not None and int(mol.GetNumAtoms()) > 0:
                return mol_to_conventional_formula(mol)
        except (RuntimeError, ValueError, TypeError) as exc:
            logger.debug("RDKit formula derivation failed for SMILES %r: %s", smiles, exc)
    return ""


def format_chem_formula(formula: str) -> str:
    """Convert chemical formulas and electrolyte notation to proper Unicode subscripts and superscripts."""
    if not formula:
        return formula
    raw_str = str(formula)
    stripped = raw_str.strip()

    if stripped in _NON_FORMULA_ACRONYMS:
        return raw_str

    res = clean_scientific_text(raw_str) or raw_str
    if is_chemical_formula(res):
        norm = normalize_formula_to_conventional(res)
        if norm and norm != res:
            res = norm

    return apply_formula_unicode_replacements(res)


__all__ = [
    "DIGIT_ONLY_TO_SUB",
    "DIGIT_TO_SUB",
    "INORGANIC_ELEMENT_PRIORITY",
    "INORGANIC_METALS",
    "KNOWN_FORMULA_ABBREVIATIONS",
    "PERIODIC_TABLE_ELEMENTS",
    "SUB_TO_DIGIT",
    "SUPER_TO_ASCII",
    "_LIGAND_ABBREVIATIONS",
    "_NON_FORMULA_ACRONYMS",
    "_order_and_format_counts",
    "format_chem_formula",
    "get_chemical_formula",
    "is_chemical_formula",
    "mol_to_conventional_formula",
    "normalize_formula_to_conventional",
]
