"""
Chemical Formula and Conventional Notation Utilities.
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Converts SMILES, RDKit Mols, and common chemical names into conventional IUPAC
chemical formulas using Unicode subscripts (e.g., C₁₂H₂₂O₁₁, LiCl, ZnSO₄).
"""

from collections import Counter
import math
import re
from typing import Dict, Any, Optional, Tuple
from rdkit import Chem
try:
    from discovery.search import clean_scientific_text
except ImportError:
    from search import clean_scientific_text

CURATED_FORMULAS: Dict[str, str] = {
    "D-Sorbitol": "C₆H₁₄O₆",
    "D-Mannitol": "C₆H₁₄O₆",
    "Glucose": "C₆H₁₂O₆",
    "Polyacrylamide": "(C₃H₅NO)ₙ",
    "Polyacrylamide (PAM)": "(C₃H₅NO)ₙ",
    "PAM": "(C₃H₅NO)ₙ",
    "Polyethylene Glycol": "(C₂H₄O)ₙ",
    "Polyethylene Glycol (PEG)": "(C₂H₄O)ₙ",
    "Polyethylene glycol": "(C₂H₄O)ₙ",
    "Polyethylene glycol (PEG)": "(C₂H₄O)ₙ",
    "PEG": "(C₂H₄O)ₙ",
    "Polyvinylpyrrolidone": "(C₆H₉NO)ₙ",
    "Polyvinylpyrrolidone (PVP)": "(C₆H₉NO)ₙ",
    "PVP": "(C₆H₉NO)ₙ",
    "Polyvinyl alcohol": "(C₂H₄O)ₙ",
    "Polyvinyl alcohol (PVA)": "(C₂H₄O)ₙ",
    "PVA": "(C₂H₄O)ₙ",
    "Thiourea": "CH₄N₂S",
    "Urea": "CH₄N₂O",
    "Ethylene Glycol": "C₂H₆O₂",
    "Glycerol": "C₃H₈O₃",
    "Ascorbic Acid": "C₆H₈O₆",
    "Tetramethylammonium bromide": "(CH₃)₄NBr",
    "Tetrapropylammonium bromide": "(C₃H₇)₄NBr",
    "Tetrabutylammonium bromide": "(C₄H₉)₄NBr",
    "Choline chloride": "C₅H₁₄ClNO",
    "Dimethyl sulfoxide": "(CH₃)₂SO",
    "Trehalose": "C₁₂H₂₂O₁₁",
    "TEABr": "(C₂H₅)₄NBr",
    "Tetraethylammonium bromide": "(C₂H₅)₄NBr",
    "Succinic Acid": "C₄H₆O₄",
    "Citric Acid": "C₆H₈O₇",
    "Phosphonoglycolic acid": "C₂H₅O₆P",
    "phosphonoglycolic acid": "C₂H₅O₆P",
    "N,N'-methylenebis(acrylamide)": "C₇H₁₀N₂O₂",
    "N,N′-methylenebis(acrylamide)": "C₇H₁₀N₂O₂",
    "methylenebisacrylamide": "C₇H₁₀N₂O₂",
    "Hyaluronic acid": "(C₁₄H₂₁NO₁₁)ₙ",
    "hyaluronic acid": "(C₁₄H₂₁NO₁₁)ₙ",
    "PEG-200": "H(C₂H₄O)₄OH",
    "Copper disodium ethylenediaminetetraacetate (EDTA-CuNa2)": "C₁₀H₁₂CuN₂Na₂O₈",
    "Copper disodium ethylenediaminetetraacetate": "C₁₀H₁₂CuN₂Na₂O₈",
    "EDTA-CuNa2": "C₁₀H₁₂CuN₂Na₂O₈",
    "Disodium EDTA (EDTA-2Na)": "C₁₀H₁₄N₂Na₂O₈",
    "Disodium EDTA": "C₁₀H₁₄N₂Na₂O₈",
    "N,N′-dimethylpropyleneurea (DU)": "C₆H₁₂N₂O",
    "N,N′-dimethylpropyleneurea": "C₆H₁₂N₂O",
    "N,N0-dimethylpropyleneurea (DU)": "C₆H₁₂N₂O",
    "DU": "C₆H₁₂N₂O",
    "1,3-Dimethyl-2-imidazolidinone (DMI)": "C₅H₁₀N₂O",
    "1,3-Dimethyl-2-imidazolidinone": "C₅H₁₀N₂O",
    "Copper(II) sulfate (CuSO₄)": "CuSO₄",
    "Copper(II) sulfate": "CuSO₄",
    "CuSO4": "CuSO₄",
    "CuSO₄": "CuSO₄",
    "Manganese(II) sulfate (MnSO₄)": "MnSO₄",
    "Manganese(II) sulfate": "MnSO₄",
    "MnSO4": "MnSO₄",
    "MnSO₄": "MnSO₄",
    "Sodium citrate (SC)": "Na₃C₆H₅O₇",
    "Sodium citrate": "Na₃C₆H₅O₇",
    "Trisodium citrate": "Na₃C₆H₅O₇",
    "Cetyltrimethylammonium bromide (CTAB)": "C₁₉H₄₂BrN",
    "Cetyltrimethylammonium bromide": "C₁₉H₄₂BrN",
    "CTAB": "C₁₉H₄₂BrN",
    "Sodium dodecyl sulfate (SDS)": "NaC₁₂H₂₅SO₄",
    "Sodium dodecyl sulfate": "NaC₁₂H₂₅SO₄",
    "SDS": "NaC₁₂H₂₅SO₄",
    "Betaine": "C₅H₁₁NO₂",
    "Graphene oxide": "GO",
    "Graphene Oxide": "GO",
    "graphene oxide": "GO",
    "GO": "GO",
    "Reduced graphene oxide": "rGO",
    "Reduced graphene oxide (rGO)": "rGO",
    "rGO": "rGO",
    "Carbon nanotubes": "CNT",
    "CNT": "CNT",
    "MXene": "MXene",
    "Ti3C2Tx": "Ti₃C₂Tₓ",
    # Universal Conventional Inorganic & Battery Salts
    "LiTFSI": "LiTFSI",
    "NaTFSI": "NaTFSI",
    "KTFSI": "KTFSI",
    "Zn(TFSI)2": "Zn(TFSI)₂",
    "Zn(OTf)2": "Zn(OTf)₂",
    "Zn(CF3SO3)2": "Zn(CF₃SO₃)₂",
    "Zn(OAc)2": "Zn(OAc)₂",
    "Zn(CH3COO)2": "Zn(CH₃COO)₂",
    "Zn(ClO4)2": "Zn(ClO₄)₂",
    "ZnSO4": "ZnSO₄",
    "Lithium chloride": "LiCl",
    "Lithium chloride (LiCl)": "LiCl",
    "LiCl": "LiCl",
    "Sodium chloride": "NaCl",
    "Sodium chloride (NaCl)": "NaCl",
    "NaCl": "NaCl",
    "Potassium chloride": "KCl",
    "Potassium chloride (KCl)": "KCl",
    "KCl": "KCl",
    "Zinc chloride": "ZnCl₂",
    "Zinc chloride (ZnCl2)": "ZnCl₂",
    "Zinc chloride (ZnCl₂)": "ZnCl₂",
    "ZnCl2": "ZnCl₂",
    "ZnCl₂": "ZnCl₂",
    "Magnesium sulfate": "MgSO₄",
    "Magnesium sulfate (MgSO4)": "MgSO₄",
    "Magnesium sulfate (MgSO₄)": "MgSO₄",
    "MgSO4": "MgSO₄",
    "MgSO₄": "MgSO₄",
    "Sodium fluoride": "NaF",
    "Sodium fluoride (NaF)": "NaF",
    "NaF": "NaF",
    "Potassium bromide": "KBr",
    "Potassium bromide (KBr)": "KBr",
    "KBr": "KBr",
    "Lithium iodide": "LiI",
    "Lithium iodide (LiI)": "LiI",
    "LiI": "LiI",
    "Lithium bromide": "LiBr",
    "Lithium bromide (LiBr)": "LiBr",
    "LiBr": "LiBr",
    "Ammonium chloride": "NH₄Cl",
    "Ammonium chloride (NH4Cl)": "NH₄Cl",
    "NH4Cl": "NH₄Cl",
    "Ammonium sulfate": "(NH₄)₂SO₄",
    "(NH4)2SO4": "(NH₄)₂SO₄",
    "Calcium chloride": "CaCl₂",
    "Calcium chloride (CaCl2)": "CaCl₂",
    "CaCl2": "CaCl₂",
    "Barium chloride": "BaCl₂",
    "BaCl2": "BaCl₂",
    "Nickel sulfate": "NiSO₄",
    "NiSO4": "NiSO₄",
    "Cobalt sulfate": "CoSO₄",
    "CoSO4": "CoSO₄",
    "Iron(II) sulfate": "FeSO₄",
    "FeSO4": "FeSO₄",
    "2-(N-morpholino)ethanesulfonic acid": "C₆H₁₃NO₄S",
    "2-(N-morpholino)ethanesulfonic acid (MES)": "C₆H₁₃NO₄S",
    "MES": "C₆H₁₃NO₄S",
}

PERIODIC_TABLE_ELEMENTS = {
    'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
    'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca',
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr',
    'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn',
    'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd',
    'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb',
    'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th',
    'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm'
}

KNOWN_FORMULA_ABBREVIATIONS = {'GO', 'rGO', 'CNT', 'MXene', 'OTf', 'TFSI', 'FSI', 'OAc', 'Ac', 'DU', 'DMI', 'SDS', 'CTAB', 'EDTA'}

# Ligand abbreviations that may legitimately appear inside salt formulas (e.g., LiTFSI, Zn(OTf)2)
_LIGAND_ABBREVIATIONS = ('TFSI', 'OTf', 'OAc', 'FSI', 'Ac')

# Common chemical/battery/polymer acronyms that happen to parse as periodic-table element sequences
# (e.g., PVP -> V + P2, PC -> P + C, PS -> P + S) and must NEVER be scrambled into inorganic formulas.
_NON_FORMULA_ACRONYMS = frozenset({
    'PVP', 'PVA', 'PAM', 'PEG', 'PEO', 'PAA', 'PAN', 'PBI', 'PBS', 'CBS', 'CMC',
    'PVC', 'PVDF', 'PTFE', 'PC', 'PS', 'CS', 'SN', 'CN', 'SC', 'EC', 'DMC', 'DEC',
    'EMC', 'FEC', 'VC', 'DME', 'THF', 'DMF', 'DMSO', 'NMP', 'HMPA', 'HEPES', 'MES',
    'MOPS', 'PIPES', 'TRIS', 'AcOH', 'EtOH', 'MeOH', 'iPrOH', 'BuOH', 'TEABr', 'TBABr',
    'TMABr', 'TPABr', 'SDBS', 'CNTs', 'MWCNT', 'SWCNT',
})

INORGANIC_METALS = {
    'Li', 'Na', 'K', 'Rb', 'Cs', 'Fr',
    'Be', 'Mg', 'Ca', 'Sr', 'Ba', 'Ra',
    'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
    'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
    'Al', 'Ga', 'In', 'Tl', 'Sn', 'Pb', 'Bi',
    'La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
    'Th', 'Pa', 'U'
}

INORGANIC_ELEMENT_PRIORITY = {
    'Li': 10, 'Na': 11, 'K': 12, 'Rb': 13, 'Cs': 14,
    'Be': 15, 'Mg': 16, 'Ca': 17, 'Sr': 18, 'Ba': 19,
    'Sc': 20, 'Ti': 21, 'V': 22, 'Cr': 23, 'Mn': 24,
    'Fe': 25, 'Co': 26, 'Ni': 27, 'Cu': 28, 'Zn': 29,
    'Al': 30, 'Ga': 31, 'In': 32, 'Sn': 33, 'Pb': 34, 'Bi': 35,
    'Ag': 36, 'Cd': 37, 'Zr': 38, 'Nb': 39, 'Mo': 40, 'Pd': 41, 'Pt': 42, 'Au': 43,
    'B': 52, 'C': 53, 'Si': 54, 'N': 55, 'P': 56, 'As': 57, 'S': 58, 'Se': 60,
    'O': 75, 'H': 80,
    'F': 90, 'Cl': 92, 'Br': 94, 'I': 96
}

SUB_TO_DIGIT = str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789')
SUPER_TO_ASCII = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻', '0123456789+-')
DIGIT_TO_SUB = str.maketrans('0123456789+-', '₀₁₂₃₄₅₆₇₈₉⁺⁻')
DIGIT_ONLY_TO_SUB = str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉')


def _has_ligand_abbreviation(s: str) -> bool:
    """Return True if formula string contains an embedded battery ligand abbreviation."""
    for ab in ('TFSI', 'OTf', 'OAc', 'FSI'):
        if ab in s:
            return True
    if '(Ac)' in s or 'AcO' in s:
        return True
    return False


def _subscript_structured_formula(formula: str) -> str:
    """
    Convert ASCII stoichiometry digits inside parenthesized formulas, ligand-salt formulas,
    or hydrates (e.g. 'Zn(CF3SO3)2', 'Al2(SO4)3', '(NH4)2SO4', 'CuSO4·5H2O', 'Zn(TFSI)2')
    into Unicode subscripts while preserving parentheses, ligand tokens, and hydrate multipliers.
    """
    parts = re.split(r'([·•])', formula)
    out_parts = []
    for idx, part in enumerate(parts):
        if part in ('·', '•'):
            out_parts.append('·')
            continue
        # Preserve leading integer hydrate multiplier after a dot (e.g. '5H2O' -> '5' + 'H₂O')
        prefix = ''
        body = part
        if idx > 0:
            m_lead = re.match(r'^(\d+|x)(?=[A-Z(])', body)
            if m_lead:
                prefix = m_lead.group(1)
                body = body[len(prefix):]

        # Subscript digits directly following an element letter or closing parenthesis/bracket,
        # without touching charge superscripts like 2+ or 2-
        def _sub_match(m: re.Match) -> str:
            return m.group(1) + m.group(2).translate(DIGIT_ONLY_TO_SUB)

        body_sub = re.sub(r'([A-Za-z)\]])(\d+)(?![+-])', _sub_match, body)
        out_parts.append(prefix + body_sub)
    return ''.join(out_parts)


def is_chemical_formula(s: str) -> bool:
    """Check if a string represents an actual chemical formula rather than a chemical name or acronym."""
    if not s or not isinstance(s, str):
        return False
    s_clean = s.strip()
    if not s_clean:
        return False
    if s_clean in _NON_FORMULA_ACRONYMS:
        return False
    if s_clean in KNOWN_FORMULA_ABBREVIATIONS or s_clean in CURATED_FORMULAS.values():
        return True
    if ' ' in s_clean or ',' in s_clean or ';' in s_clean:
        return False
    # Reject hyphenated prose or IUPAC locant prefixes like 'Cl-rich', 'F-doped', 'I-V', '2-propanol'
    if re.search(r'-[A-Za-z]', s_clean) or re.search(r'\d+-[a-zA-Z]', s_clean):
        return False

    # Preserve hydrate marker 'x' (as in ·xH2O) and known ligand abbreviations
    temp = s_clean
    for ab in ('TFSI', 'OTf', 'OAc', 'FSI'):
        temp = temp.replace(ab, '')
    temp = temp.replace('(Ac)', '')
    temp = re.sub(r'[·•]x(?=[A-Z])', '·', temp)

    if re.search(r'[a-z]{2,}', temp):
        return False

    # Validate balanced parentheses if present
    depth = 0
    for ch in s_clean:
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth < 0:
                return False
    if depth != 0:
        return False

    stripped = re.sub(r'[\d₀-₉()\[\]{}+^·•.*²³⁺⁻/\\=\-]', '', temp)
    if not stripped:
        return _has_ligand_abbreviation(s_clean)
    tokens = re.findall(r'[A-Z][a-z]?', stripped)
    if ''.join(tokens) != stripped:
        return False
    return all(tok in PERIODIC_TABLE_ELEMENTS for tok in tokens)


def _order_and_format_counts(atom_counts: Dict[str, int]) -> str:
    """Order elemental counts into conventional organic/inorganic formula with Unicode subscripts."""
    elements = [el for el, cnt in atom_counts.items() if cnt > 0]
    if not elements:
        return ''
    has_carbon = 'C' in elements
    has_metal = any(el in INORGANIC_METALS for el in elements)

    def fmt_elem(el: str, count: int) -> str:
        c_str = str(count) if count > 1 else ''
        return f'{el}{c_str}'

    # Case 1: Pure organic molecule or binary inorganic carbide (has Carbon, no Metal)
    if has_carbon and not has_metal:
        # Inorganic carbides like SiC, B4C (no hydrogen, metalloid + carbon)
        if 'H' not in elements and len(elements) == 2 and ('Si' in elements or 'B' in elements):
            metalloid = 'Si' if 'Si' in elements else 'B'
            raw = fmt_elem(metalloid, atom_counts[metalloid]) + fmt_elem('C', atom_counts['C'])
            return raw.translate(DIGIT_ONLY_TO_SUB)
        ordered = ['C']
        if 'H' in elements:
            ordered.append('H')
        for el in sorted(e for e in elements if e not in ('C', 'H')):
            ordered.append(el)
        raw = ''.join(fmt_elem(el, atom_counts[el]) for el in ordered)
        return raw.translate(DIGIT_ONLY_TO_SUB)

    # Case 2: Metal-containing compound (inorganic salt, acid salt, hydroxide, or organometallic)
    if has_metal:
        metals = sorted(
            [e for e in elements if e in INORGANIC_METALS],
            key=lambda e: INORGANIC_ELEMENT_PRIORITY.get(e, 25),
        )
        non_metals = [e for e in elements if e not in INORGANIC_METALS]
        nm_set = set(non_metals)

        # Metal bicarbonates (e.g., NaHCO3, KHCO3)
        if nm_set == {'C', 'H', 'O'} and atom_counts['C'] == 1 and atom_counts['H'] == 1 and atom_counts['O'] == 3:
            ordered = metals + ['H', 'C', 'O']
        elif has_carbon:
            ordered_nm = []
            if 'C' in non_metals:
                ordered_nm.append('C')
            if 'H' in non_metals:
                ordered_nm.append('H')
            for el in sorted(e for e in non_metals if e not in ('C', 'H')):
                ordered_nm.append(el)
            ordered = metals + ordered_nm
        elif nm_set == {'H', 'O'}:
            # Metal hydroxides (e.g., NaOH, KOH)
            ordered = metals + ['O', 'H']
        elif 'H' in nm_set and 'O' in nm_set and any(c in nm_set for c in ('P', 'S', 'As', 'Se', 'B')):
            # Inorganic hydrogen-oxoanion salts (e.g., KH2PO4, NaH2PO4, Na2HPO4, NaHSO4)
            central = sorted(
                [e for e in non_metals if e not in ('H', 'O')],
                key=lambda e: INORGANIC_ELEMENT_PRIORITY.get(e, 60),
            )
            ordered = metals + ['H'] + central + ['O']
        else:
            ordered = metals + sorted(non_metals, key=lambda e: INORGANIC_ELEMENT_PRIORITY.get(e, 85))

        raw = ''.join(fmt_elem(el, atom_counts[el]) for el in ordered)
        return raw.translate(DIGIT_ONLY_TO_SUB)

    # Case 3: Inorganic non-metal compound (no Metal, no Carbon)
    elem_set = set(elements)

    # Pure nitrogen hydrides (NH3, N2H4)
    if elem_set == {'N', 'H'}:
        ordered = ['N', 'H']
    # Ammonium salts (e.g., NH4Cl, NH4Br, (NH4)2SO4) — requires H/N >= 4 (excludes HNO3 where H/N = 1!)
    elif (
        'N' in elem_set
        and 'H' in elem_set
        and atom_counts['H'] >= 4 * atom_counts['N']
        and any(x in elem_set for x in ('F', 'Cl', 'Br', 'I', 'S', 'O', 'P'))
    ):
        if atom_counts['N'] == 2 and atom_counts['H'] == 8 and elem_set == {'N', 'H', 'S', 'O'} and atom_counts['S'] == 1 and atom_counts['O'] == 4:
            return '(NH₄)₂SO₄'
        other = sorted(
            [e for e in elements if e not in ('N', 'H')],
            key=lambda e: INORGANIC_ELEMENT_PRIORITY.get(e, 90),
        )
        ordered = ['N', 'H'] + other
    # Mineral acids & oxacids (HCl, HNO3, H2SO4, H3PO4, H3BO3, HClO4, H2O)
    elif 'H' in elem_set and len(elements) > 1:
        other_elems = [e for e in elements if e != 'H']
        if 'O' in other_elems and any(h in other_elems for h in ('Cl', 'Br', 'I', 'F')):
            # Halic / perhalic acids (HClO4, HIO3): H -> halogen -> O
            halogens = [e for e in other_elems if e in ('F', 'Cl', 'Br', 'I')]
            rest = [e for e in other_elems if e not in ('F', 'Cl', 'Br', 'I', 'O')]
            ordered = ['H'] + sorted(rest, key=lambda e: INORGANIC_ELEMENT_PRIORITY.get(e, 60)) + halogens + ['O']
        else:
            ordered = ['H'] + sorted(other_elems, key=lambda e: INORGANIC_ELEMENT_PRIORITY.get(e, 80))
    else:
        ordered = sorted(elements, key=lambda e: INORGANIC_ELEMENT_PRIORITY.get(e, 80))

    raw = ''.join(fmt_elem(el, atom_counts[el]) for el in ordered)
    return raw.translate(DIGIT_ONLY_TO_SUB)


def mol_to_conventional_formula(mol: Any) -> str:
    """
    Convert an RDKit Mol object to a conventional chemical formula.
    - Pure organic molecules: Hill system (C, then H, then alphabetical).
    - Inorganic compounds and metal salts: Cation/metal first (Li, Na, K, Zn, etc.),
      followed by hydrogen-oxoanions (KH2PO4, NaHCO3), central nonmetals (N, P, S),
      oxygen (O), hydrogen (H), halogens (Cl, Br, I, F).
    """
    if mol is None:
        return ''
    atom_counts: Dict[str, int] = Counter()
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        atom_counts[sym] += 1
        h_on_atom = atom.GetTotalNumHs()
        if h_on_atom > 0:
            atom_counts['H'] += h_on_atom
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
        return ''
    clean_raw = raw_formula.strip()
    if clean_raw in _NON_FORMULA_ACRONYMS:
        return clean_raw
    if clean_raw in CURATED_FORMULAS:
        return CURATED_FORMULAS[clean_raw]
    if not is_chemical_formula(clean_raw):
        return clean_raw

    # Preserve ligand-containing, parenthesized, or hydrate formulas structurally (subscript only)
    if (
        _has_ligand_abbreviation(clean_raw)
        or '(' in clean_raw
        or ')' in clean_raw
        or '·' in clean_raw
        or '•' in clean_raw
    ):
        return _subscript_structured_formula(clean_raw)

    tokens = re.findall(r'([A-Z][a-z]?)([₀₁₂₃₄₅₆₇₈₉\d]*)', clean_raw)
    if not tokens or ''.join(t[0] + t[1] for t in tokens) != clean_raw:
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
        for k, v in CURATED_FORMULAS.items():
            if k.lower() == name_lower:
                return v
        clean_base = re.sub(r'\s*\([^)]*\)\s*$', '', stripped_name).strip()
        if clean_base and clean_base.lower() != name_lower:
            for k, v in CURATED_FORMULAS.items():
                if k.lower() == clean_base.lower():
                    return v
        if is_chemical_formula(stripped_name):
            norm = normalize_formula_to_conventional(stripped_name)
            if norm:
                return norm
    if smiles:
        try:
            mol = Chem.MolFromSmiles(smiles.strip())
            if mol and mol.GetNumAtoms() > 0:
                return mol_to_conventional_formula(mol)
        except Exception:
            pass
    return ""


def format_chem_formula(formula: str) -> str:
    """Convert chemical formulas and electrolyte notation to proper Unicode subscripts and superscripts."""
    if not formula:
        return formula
    raw_str = str(formula)
    stripped = raw_str.strip()

    # Protect non-formula chemical acronyms (PVP, PC, AcOH, etc.) from being mangled
    if stripped in _NON_FORMULA_ACRONYMS:
        return raw_str

    res = clean_scientific_text(raw_str)
    if is_chemical_formula(res):
        norm = normalize_formula_to_conventional(res)
        if norm and norm != res:
            res = norm

    # Explicit structural / multi-character compound replacements (safe exact tokens)
    exact_replacements = [
        ("[ZnClx(H2O)y]2-x", "[ZnClₓ(H₂O)ᵧ]²⁻ˣ"),
        ("[ZnCl4]2-", "[ZnCl₄]²⁻"),
        ("[ZnCl4]^2-", "[ZnCl₄]²⁻"),
        ("[NR4][TFSI]", "[NR₄][TFSI⁻]"),
        ("[NR4]", "[NR₄]"),
        ("Zn4SO4(OH)6·xH2O", "Zn₄SO₄(OH)₆·xH₂O"),
        ("Zn4SO4(OH)6", "Zn₄SO₄(OH)₆"),
        ("Zn(OH)2", "Zn(OH)₂"),
        ("Zn5(OH)8Cl2·H2O", "Zn₅(OH)₈Cl₂·H₂O"),
        ("Zn5(OH)8Cl2", "Zn₅(OH)₈Cl₂"),
        ("ZnF2-rich", "ZnF₂-rich"),
        ("ZnF2", "ZnF₂"),
        ("V2O5", "V₂O₅"),
        ("MnO2", "MnO₂"),
        ("NH4V4O10", "NH₄V₄O₁₀"),
        ("Na3V2(PO4)3", "Na₃V₂(PO₄)₃"),
        ("H2O2", "H₂O₂"),
        ("H2O", "H₂O"),
        ("Zn4SO4", "Zn₄SO₄"),
        ("Zn(CF3SO3)2", "Zn(CF₃SO₃)₂"),
        ("Zn(CF3SO3)₂", "Zn(CF₃SO₃)₂"),
        ("Zn(CH3COO)2", "Zn(CH₃COO)₂"),
        ("Zn(CH3COO)₂", "Zn(CH₃COO)₂"),
        ("Zn(CH₃COO)2", "Zn(CH₃COO)₂"),
        ("Zn(OAc)2", "Zn(OAc)₂"),
        ("Zn(ClO4)2", "Zn(ClO₄)₂"),
        ("Zn(ClO4)₂", "Zn(ClO₄)₂"),
        ("Zn(ClO₄)2", "Zn(ClO₄)₂"),
        ("Zn(TFSI)2", "Zn(TFSI)₂"),
        ("Zn(OTf)2", "Zn(OTf)₂"),
        ("ZnSO4", "ZnSO₄"),
        ("ZnCl2", "ZnCl₂"),
        ("CuSO4", "CuSO₄"),
        ("MnSO4", "MnSO₄"),
        ("NiSO4", "NiSO₄"),
        ("CoSO4", "CoSO₄"),
        ("FeSO4", "FeSO₄"),
        ("MgSO4", "MgSO₄"),
        ("Al2(SO4)3", "Al₂(SO₄)₃"),
        ("Al2(SO₄)₃", "Al₂(SO₄)₃"),
        ("Mg(NO3)2", "Mg(NO₃)₂"),
        ("(NH4)2SO4", "(NH₄)₂SO₄"),
        ("NH4Cl", "NH₄Cl"),
        ("CaCl2", "CaCl₂"),
        ("BaCl2", "BaCl₂"),
    ]
    for old, new in exact_replacements:
        res = res.replace(old, new)

    # Word-bounded ion and diatomic replacements (NEVER corrupts 'Cl-rich', 'F-doped', 'I-V curve', 'Br-substituted')
    boundary_patterns = [
        (r'Zn\s*\^?2\s*\+', 'Zn²⁺'),
        (r'Zn\s*2\s*\^\s*\+', 'Zn²⁺'),
        (r'(?<![A-Za-z0-9])Cu\s*\^?2\+(?![A-Za-z0-9])', 'Cu²⁺'),
        (r'(?<![A-Za-z0-9])Mn\s*\^?2\+(?![A-Za-z0-9])', 'Mn²⁺'),
        (r'(?<![A-Za-z0-9])Ni\s*\^?2\+(?![A-Za-z0-9])', 'Ni²⁺'),
        (r'(?<![A-Za-z0-9])Co\s*\^?2\+(?![A-Za-z0-9])', 'Co²⁺'),
        (r'(?<![A-Za-z0-9])Fe\s*\^?2\+(?![A-Za-z0-9])', 'Fe²⁺'),
        (r'(?<![A-Za-z0-9])Fe\s*\^?3\+(?![A-Za-z0-9])', 'Fe³⁺'),
        (r'(?<![A-Za-z0-9])(Li|Na|K|H)\+(?![A-Za-z0-9])', r'\1⁺'),
        (r'(?<![A-Za-z0-9])(OH|Cl|Br|I|F)-(?![A-Za-z0-9])', r'\1⁻'),
        (r'(?<![A-Za-z0-9])SO[4₄](?:\^?2-|\s+2-)(?![A-Za-z0-9])', 'SO₄²⁻'),
        (r'(?<![A-Za-z0-9])ClO[4₄](?:\^-|\s*-)(?![A-Za-z0-9])', 'ClO₄⁻'),
        (r'(?<![A-Za-z0-9])TFSI(?:\^-|\s*-)(?![A-Za-z0-9])', 'TFSI⁻'),
        (r'(?<![A-Za-z0-9])OTf(?:\^-|\s*-)(?![A-Za-z0-9])', 'OTf⁻'),
        (r'(?<![A-Za-z0-9])CH[3₃]COO(?:\^-|\s*-)(?![A-Za-z0-9])', 'CH₃COO⁻'),
        (r'(?<![A-Za-z0-9])OAc(?:\^-|\s*-)(?![A-Za-z0-9])', 'OAc⁻'),
        (r'(?<![A-Za-z0-9])H2(?![A-Za-z0-9])', 'H₂'),
        (r'(?<![A-Za-z0-9])O2(?![A-Za-z0-9])', 'O₂'),
        (r'(?<![A-Za-z0-9])SO4(?![A-Za-z0-9])', 'SO₄'),
        (r'\bZn\s*\(\s*CH\s*[3₃]\s*COO\s*\)\s*[2₂]', 'Zn(CH₃COO)₂'),
        (r'\bZn\s*\(\s*CF\s*[3₃]\s*SO\s*[3₃]\s*\)\s*[2₂]', 'Zn(CF₃SO₃)₂'),
        (r'\bZn\s*\(\s*ClO\s*[4₄]\s*\)\s*[2₂]', 'Zn(ClO₄)₂'),
        (r'(?<![A-Za-z0-9])CH3COO(?![A-Za-z0-9])', 'CH₃COO'),
        (r'(?<![A-Za-z0-9])ClO4(?![A-Za-z0-9])', 'ClO₄'),
    ]
    for pat, repl in boundary_patterns:
        res = re.sub(pat, repl, res)

    return res


def _canonicalize_condition_salt(raw_salt: str) -> str:
    """
    Canonicalize a baseline electrolyte string for condition-aware deduplication:
    - Translates Unicode subscripts/superscripts to ASCII first ('2 M ZnSO₄' == '2 M ZnSO4')
    - Distinguishes case-sensitive 'M' (molar) vs 'mM' (millimolar) vs 'm' (molal)
    - Canonicalizes all 6 ZIB salts & aliases (including Zn(CF3SO3)2 -> znotf2, Zn(OAc)2 -> znch3coo2)
    - Never silently invents a default molarity when molarity is omitted ('ZnSO4' != '2 M ZnSO4')
    - Preserves multi-salt co-electrolytes distinctly ('20 m LiTFSI + 1 m Zn(TFSI)2')
    """
    s = str(raw_salt or '').strip()
    if not s or 'unspecified' in s.lower() or 'not reported' in s.lower():
        return 'unspecified'

    s_ascii = s.translate(SUB_TO_DIGIT).translate(SUPER_TO_ASCII)

    # Multi-salt mixtures joined by '+' or '/' (e.g. '20 m LiTFSI + 1 m Zn(TFSI)2')
    if '+' in s_ascii:
        parts = [_canonicalize_condition_salt(p) for p in s_ascii.split('+') if p.strip()]
        return '+'.join(sorted(parts))

    # Extract concentration + case-sensitive unit BEFORE lowercasing
    conc_token = ''
    m_conc = re.search(
        r'(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\s*(mM|M|m|mol\s*/\s*L|mol\s*L-1|mol\s*/\s*kg|mol\s*kg-1)\b',
        s_ascii,
    )
    if m_conc:
        num_str = f"{float(m_conc.group(1)):g}"
        u_raw = re.sub(r'\s+', '', m_conc.group(2))
        if u_raw in ('M', 'mol/L', 'molL-1'):
            conc_token = f"{num_str}M"
        elif u_raw == 'mM':
            conc_token = f"{num_str}mM"
        elif u_raw in ('m', 'mol/kg', 'molkg-1'):
            conc_token = f"{num_str}m"
        else:
            conc_token = f"{num_str}{u_raw}"

    # Remove the leading concentration token before matching salt identity
    salt_body = s_ascii
    if m_conc:
        salt_body = (s_ascii[:m_conc.start()] + ' ' + s_ascii[m_conc.end():]).strip()

    clean_salt = re.sub(r'[\s_\-\(\)\[\]/\\.,;:\"\'#]', '', salt_body.lower())

    # Canonicalize all 6 standard ZIB salts & common aliases
    canonical_salt: Optional[str] = None
    if 'znso4' in clean_salt or 'zincsulfate' in clean_salt or 'zincsulphate' in clean_salt:
        canonical_salt = 'znso4'
    elif (
        'znotf' in clean_salt
        or 'zncf3so3' in clean_salt
        or 'cf3so3' in clean_salt
        or 'triflate' in clean_salt
        or 'trifluoromethanesulfonate' in clean_salt
    ):
        canonical_salt = 'znotf2'
    elif 'zntfsi' in clean_salt or 'bis(trifluoromethanesulfonyl)imide' in salt_body.lower():
        canonical_salt = 'zntfsi2'
    elif 'litfsi' in clean_salt:
        canonical_salt = 'litfsi'
    elif 'tfsi' in clean_salt:
        canonical_salt = 'zntfsi2'
    elif 'znclo4' in clean_salt or 'perchlorate' in clean_salt:
        canonical_salt = 'znclo42'
    elif 'zncl2' in clean_salt or 'zincchloride' in clean_salt:
        canonical_salt = 'zncl2'
    elif (
        'znch3coo' in clean_salt
        or 'znch3co2' in clean_salt
        or 'znoac' in clean_salt
        or 'znac2' in clean_salt
        or 'zincacetate' in clean_salt
        or 'acetate' in clean_salt
    ):
        canonical_salt = 'znch3coo2'

    if canonical_salt is not None:
        return f"{conc_token}{canonical_salt}"
    return f"{conc_token}{clean_salt}" if clean_salt else (conc_token or 'unspecified')


def normalize_condition_key(
    name: str,
    conc: Optional[float] = None,
    salt: Optional[str] = None,
    unit: Optional[str] = None,
) -> str:
    """
    Generate a canonical condition-aware compound key:
    (Normalized Chemical Name, Sub-mM-Preserving Concentration + Unit, Normalized Baseline Salt).

    Treats identical additive names with different concentrations (e.g., 0.01 mM vs 0.04 mM,
    10 mM vs 50 mM), different units (2.0 wt% vs 2.0 mM), or different baseline electrolytes
    (2 M ZnSO4 vs 1 M Zn(OTf)2, 2 M ZnSO4 vs 2 m ZnSO4) as distinct formulation chemistries,
    while unifying equivalent representations ('2 M ZnSO₄' == '2 M ZnSO4',
    '1 M Zn(CF3SO3)2' == '1 M Zn(OTf)2', '1 M Zn(OAc)2' == '1 M Zn(CH3COO)2').
    """
    clean_name = re.sub(r'[\s_\-\(\)\[\]/\\.,;:\"\'#]', '', str(name or '').lower())

    # Normalize concentration with sub-mM precision and canonical unit
    if conc is None or isinstance(conc, bool) or str(conc).strip().lower() in ("", "none", "unspecified", "not reported", "nan"):
        conc_key = "unspecified"
    else:
        try:
            f_val = float(conc)
            if not math.isfinite(f_val) or f_val < 0.0:
                conc_key = "unspecified"
            else:
                norm_u = (unit or "mM").strip() or "mM"
                u_low = norm_u.lower().replace(" ", "")
                if norm_u == "mM" or u_low in ("millimolar", "mmol/l"):
                    u_key = "mM"
                elif u_low in ("wt%", "wt.%", "weight%", "w/w%", "w/w"):
                    u_key = "wt%"
                elif u_low in ("vol%", "vol.%", "volume%", "v/v%", "v/v"):
                    u_key = "vol%"
                elif u_low in ("mol%", "mol.%"):
                    u_key = "mol%"
                else:
                    u_key = norm_u
                val_str = f"{f_val:.4g}"
                conc_key = f"{val_str}:{u_key}"
        except (ValueError, TypeError):
            conc_key = "unspecified"

    clean_salt = _canonicalize_condition_salt(salt or "")
    return f"{clean_name}::{conc_key}::{clean_salt}"


_NUM_RE_STR = r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?'
_RANGE_RE = re.compile(
    rf'^\s*{_NUM_RE_STR}\s*[-–—~]\s*\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*(.*)$'
)
_UNIT_PREFIX_RE = re.compile(
    r'^(?:'
    r'(?:m|µ|μ|u|n)?mol\s*(?:/|\s+)\s*(?:dm\s*(?:-?3|⁻³|³)|L\s*(?:-?1|⁻¹)?|l\s*(?:-?1|⁻¹)?|liter|litre|kg\s*(?:-?1|⁻¹)?)'
    r'|(?:mg|µg|μg|ug|g)\s*(?:/|\s+)\s*(?:mL\s*(?:-?1|⁻¹)?|ml\s*(?:-?1|⁻¹)?|dm\s*(?:-?3|⁻³|³)|L\s*(?:-?1|⁻¹)?|l\s*(?:-?1|⁻¹)?)'
    r'|(?:wt|weight|vol|volume|mol|w/w|v/v)\s*\.?\s*%'
    r'|w/w|v/v'
    r'|millimolar|micromolar|nanomolar|mmolar|molar|molal'
    r'|mM|µM|μM|uM|nM|M|m|mm|µm|μm|um|nm|ppm|ppb'
    r')(?=$|[\s,;)\]])',
)
_NUM_AND_REST_RE = re.compile(rf'(?<![A-Za-z0-9_.])({_NUM_RE_STR})\s*(.*)$')


def _normalize_unit_glyphs(raw_u: str) -> str:
    u_norm = (
        raw_u.replace("⁻¹", "-1")
        .replace("⁻³", "-3")
        .replace("³", "3")
        .replace("¹", "1")
        .replace("·", " ")
        .replace("⋅", " ")
        .replace("•", " ")
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
    )
    return re.sub(r'\s+', ' ', u_norm).strip()


def _extract_unit_token(tail: str) -> str:
    """Extract a recognized concentration unit starting at the beginning of ``tail`` (never digits)."""
    if not tail:
        return ""
    t = _normalize_unit_glyphs(tail)
    if not t or t[0].isdigit():
        return ""
    m = _UNIT_PREFIX_RE.match(t)
    if m:
        return m.group(0).strip()
    # Fallback: single non-digit unit token without capturing trailing chemical words
    m_tok = re.match(r'^([a-zA-Zµμ%][a-zA-Zµμ%/\-\.]*)', t)
    if m_tok:
        return m_tok.group(1).strip()
    return ""


def parse_and_convert_concentration(
    value: Any,
    unit: Optional[str] = None,
    mw: Optional[float] = None,
    raw_text: Optional[str] = None,
) -> Tuple[Optional[float], str, bool]:
    """
    Parse and convert a reported additive concentration value and unit into millimolar (mM).

    Returns ``(converted_value, canonical_unit, is_molar_mM)``:
    - ``is_molar_mM`` is ``True`` ONLY when ``converted_value`` is a finite non-negative
      molar concentration in ``mM`` (natively ``mM``, or converted from ``M``, ``µM``, ``nM``,
      or mass/volume ``g/L``, ``mg/mL``, ``mg/L``, ``µg/mL``, ``ppm`` with ``mw > 0``).
    - ``is_molar_mM`` is ``False`` for unconvertible units (``wt%``, ``vol%``, ``mol%``,
      molal ``m`` / ``mol/kg``, length ``mm``/``µm``/``nm``, mass/volume without MW,
      unknown units) and for rejected inputs (``None``, ``NaN``, ``inf``, negative values,
      or ambiguous ranges like ``'5-10 mM'``).
    """
    val: Optional[float] = None
    raw_u: str = (unit or "").strip()

    # Validate MW if provided
    valid_mw: Optional[float] = None
    if mw is not None and not isinstance(mw, bool):
        try:
            mw_f = float(mw)
            if math.isfinite(mw_f) and mw_f > 0.0:
                valid_mw = mw_f
        except (ValueError, TypeError):
            valid_mw = None

    # Helper to parse string scalar + optional trailing unit
    def _parse_str_value(s_in: str) -> Tuple[Optional[float], str]:
        s_clean = s_in.strip()
        if not s_clean or s_clean.lower() in ("none", "null", "unspecified", "not reported", "n/a", "nan", "inf", "-inf", "+inf"):
            return None, ""
        # Reject ambiguous ranges like '5-10 mM' or '5–10 mM'
        if _RANGE_RE.match(s_clean):
            return None, ""
        try:
            f_direct = float(s_clean)
            if not math.isfinite(f_direct) or f_direct < 0.0:
                return None, ""
            return f_direct, ""
        except ValueError:
            pass
        m = _NUM_AND_REST_RE.search(s_clean)
        if not m:
            return None, ""
        try:
            f_parsed = float(m.group(1))
        except ValueError:
            return None, ""
        if not math.isfinite(f_parsed) or f_parsed < 0.0:
            return None, ""
        extracted_u = _extract_unit_token(m.group(2))
        return f_parsed, extracted_u

    if value is None or isinstance(value, bool):
        if raw_text and isinstance(raw_text, str):
            rt_s = raw_text.strip()
            if rt_s and "unspecified" not in rt_s.lower() and "not reported" not in rt_s.lower():
                val, ext_u = _parse_str_value(rt_s)
                if val is None:
                    return (None, raw_u or "mM", False)
                if not raw_u and ext_u:
                    raw_u = ext_u
            else:
                return (None, raw_u or "mM", False)
        else:
            return (None, raw_u or "mM", False)
    elif isinstance(value, (int, float)):
        val = float(value)
        if not math.isfinite(val) or val < 0.0:
            return (None, raw_u or "mM", False)
    else:
        val, ext_u = _parse_str_value(str(value))
        if val is None:
            return (None, raw_u or "mM", False)
        if not raw_u and ext_u:
            raw_u = ext_u

    if val is None or not math.isfinite(val) or val < 0.0:
        return (None, raw_u or "mM", False)

    # Check raw_text for an explicit unit when unit is missing or defaulted to 'mM'
    if raw_text and isinstance(raw_text, str):
        rt_clean = raw_text.strip()
        if rt_clean and "unspecified" not in rt_clean.lower() and "not reported" not in rt_clean.lower():
            if _RANGE_RE.match(rt_clean):
                return (None, raw_u or "mM", False)
            if not raw_u or (
                raw_u == "mM"
                and not re.search(r'(?<![A-Za-z])(?:mM|mmol|millimol)', rt_clean)
            ):
                m_rt = _NUM_AND_REST_RE.search(rt_clean)
                if m_rt:
                    rt_unit = _extract_unit_token(m_rt.group(2))
                    if rt_unit:
                        raw_u = rt_unit

    if not raw_u:
        return (round(val, 9), "mM", True)

    u_case = _normalize_unit_glyphs(raw_u)
    u_low = u_case.lower()

    # 1. Millimolar (case-sensitive 'mM' vs length 'mm'; case-insensitive for spelled-out 'mmol/L', 'millimolar')
    if (
        u_case == "mM"
        or u_low in ("millimolar", "mmolar", "mmol/l", "mmol l-1", "mmol/dm3", "mmol dm-3", "mmol l", "mmol/liter", "mmol/litre")
        or re.match(r'^mmol\s*(?:/|\s+)\s*(?:l|dm|liter|litre)\s*(?:-1|-3|3)?\b', u_low)
    ):
        return (round(val, 9), "mM", True)

    # Reject length unit 'mm' (millimeters) explicitly as non-molar
    if u_case == "mm":
        return (round(val, 9), "mm", False)

    # 2. Molar (case-sensitive 'M' vs molal 'm'; case-insensitive for 'molar', 'mol/L', 'mol L-1', 'mol/dm3')
    if (
        u_case == "M"
        or u_low in ("molar", "mol/l", "mol l-1", "mol/dm3", "mol dm-3", "mol l", "mol/liter", "mol/litre")
        or re.match(r'^mol\s*(?:/|\s+)\s*(?:l|dm|liter|litre)\s*(?:-1|-3|3)?\b', u_low)
    ):
        return (round(val * 1000.0, 9), "mM", True)

    # Molality ('m', 'molal', 'mol/kg', 'mol kg-1') -> NOT molar (requires solution density & salt mass)
    if (
        u_case == "m"
        or u_low in ("molal", "mol/kg", "mol kg-1", "mol/kg-1")
        or re.match(r'^mol\s*(?:/|\s+)\s*kg\s*(?:-1)?\b', u_low)
    ):
        return (round(val, 9), "m" if u_case == "m" else "mol/kg", False)

    # 3. Micromolar (case-sensitive 'uM'/'µM'/'μM' vs length 'um'/'µm'/'μm')
    if (
        u_case in ("uM", "µM", "μM")
        or u_low in ("micromolar", "umol/l", "µmol/l", "μmol/l", "umol l-1", "µmol l-1", "μmol l-1", "umol/dm3", "µmol/dm3", "μmol/dm3", "umol dm-3", "µmol dm-3", "μmol dm-3")
        or re.match(r'^[uµμ]mol\s*(?:/|\s+)\s*(?:l|dm|liter|litre)\s*(?:-1|-3|3)?\b', u_low)
    ):
        return (round(val / 1000.0, 9), "mM", True)

    if u_case in ("um", "µm", "μm"):
        return (round(val, 9), u_case, False)

    # 4. Nanomolar (case-sensitive 'nM' vs length 'nm')
    if (
        u_case == "nM"
        or u_low in ("nanomolar", "nmol/l", "nmol l-1", "nmol/dm3", "nmol dm-3")
        or re.match(r'^nmol\s*(?:/|\s+)\s*(?:l|dm|liter|litre)\s*(?:-1|-3|3)?\b', u_low)
    ):
        return (round(val / 1_000_000.0, 9), "mM", True)

    if u_case == "nm":
        return (round(val, 9), "nm", False)

    # 5. Gram per liter / mg per mL (g/L, mg/mL -> mM when MW > 0)
    if (
        u_low in ("g/l", "g l-1", "g/dm3", "g dm-3", "mg/ml", "mg ml-1")
        or re.match(r'^(?:g\s*(?:/|\s+)\s*(?:l|dm)|mg\s*(?:/|\s+)\s*ml)\s*(?:-1|-3|3)?\b', u_low)
    ):
        if valid_mw is not None:
            return (round((val / valid_mw) * 1000.0, 9), "mM", True)
        return (round(val, 9), "mg/mL" if "mg" in u_low else "g/L", False)

    # 6. Milligram per liter / µg per mL (mg/L, µg/mL -> mM when MW > 0)
    if (
        u_low in ("mg/l", "mg l-1", "mg/dm3", "mg dm-3", "ug/ml", "µg/ml", "μg/ml", "ug ml-1", "µg ml-1", "μg ml-1")
        or re.match(r'^(?:mg\s*(?:/|\s+)\s*(?:l|dm)|[uµμ]g\s*(?:/|\s+)\s*ml)\s*(?:-1|-3|3)?\b', u_low)
    ):
        if valid_mw is not None:
            return (round(val / valid_mw, 9), "mM", True)
        orig_u = "µg/mL" if re.match(r'^[uµμ]g', u_low) else "mg/L"
        return (round(val, 9), orig_u, False)

    # 7. Parts per million (aqueous dilute ppm ≈ mg/L -> mM when MW > 0)
    if u_low == "ppm":
        if valid_mw is not None:
            return (round(val / valid_mw, 9), "mM", True)
        return (round(val, 9), "ppm", False)

    # 8. Weight / Volume / Mole percent (unconvertible to molarity without density/stoichiometry)
    if u_low in ("wt%", "wt %", "wt.%", "weight%", "weight %", "w/w%", "w/w"):
        return (round(val, 9), "wt%", False)
    if u_low in ("vol%", "vol %", "vol.%", "volume%", "volume %", "v/v%", "v/v"):
        return (round(val, 9), "vol%", False)
    if u_low in ("mol%", "mol %", "mol.%"):
        return (round(val, 9), "mol%", False)

    return (round(val, 9), u_case, False)


def convert_concentration_to_mM(
    value: Any,
    unit: Optional[str] = None,
    mw: Optional[float] = None,
    raw_text: Optional[str] = None,
    *,
    strict_molar: bool = False,
) -> Tuple[Optional[float], str]:
    """
    Convert a reported additive concentration value and unit into millimolar (mM).
    - Molar units ('M', 'mol/L', 'mol L-1', 'mol·L⁻¹', 'mol dm-3', 'molar') -> value * 1000.0 mM
    - Millimolar units ('mM', 'mmol/L', 'mmol L-1', 'mmol dm-3', 'millimolar') -> value mM
    - Micromolar units ('µM', 'uM', 'µmol/L', 'umol L-1') -> value / 1000.0 mM
    - Nanomolar units ('nM', 'nmol/L', 'nmol L-1') -> value / 1e6 mM
    - Mass units ('g/L', 'mg/mL') -> (value / mw) * 1000.0 mM when mw > 0
    - Trace mass units ('mg/L', 'µg/mL', 'ppm') -> (value / mw) mM when mw > 0

    Returns ``(converted_value, canonical_unit)``.
    When ``strict_molar=True``, returns ``(None, canonical_unit)`` whenever the input unit
    cannot be converted to molarity (e.g., ``wt%``, ``vol%``, molal ``m``, ``mm``, or mass
    concentration without MW), preventing callers from treating non-molar numbers as ``mM``.
    For full provenance including an explicit ``is_molar`` boolean, use
    ``parse_and_convert_concentration(...)``.
    """
    conv_val, conv_unit, is_molar = parse_and_convert_concentration(
        value=value, unit=unit, mw=mw, raw_text=raw_text
    )
    if strict_molar and not is_molar:
        return (None, conv_unit)
    return (conv_val, conv_unit)


def format_solubility_conc(val_mm: Optional[float], threshold_mm: float = 100.0) -> str:
    """
    Format a concentration value (in mM) for display.
    Values >= threshold_mm (default 100.0 mM = 0.1 M) are converted to M (e.g., '0.12 M', '1.50 M').
    Values < threshold_mm are displayed in mM (e.g., '15.0 mM', '85.0 mM').
    Rejects non-finite (NaN/inf) and negative inputs cleanly as 'N/A'.
    """
    if val_mm is None or isinstance(val_mm, bool):
        return "N/A"
    try:
        v = float(val_mm)
    except (ValueError, TypeError):
        return str(val_mm)
    if not math.isfinite(v) or v < 0.0:
        return "N/A"
    if v >= threshold_mm:
        return f"{v / 1000.0:.2f} M"
    return f"{v:.1f} mM"
