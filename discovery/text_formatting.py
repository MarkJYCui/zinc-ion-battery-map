"""
Pre-Compiled Scientific Text & Chemical Formula Unicode Formatters.
Consolidates regex-heavy scientific notation cleanup previously living in
``discovery/search.py::clean_scientific_text`` and ``discovery/formula_utils.py::format_chem_formula``.

All regular expressions are compiled once at import time for high-throughput
abstract, PDF, and formula normalization.
"""

from __future__ import annotations

import re
from typing import Callable, Optional, Tuple, Union

_Replacement = Union[str, Callable[[re.Match[str]], str]]

_SUB_DIGITS = str.maketrans("0123456789+-xynm", "₀₁₂₃₄₅₆₇₈₉₊₋ₓᵧₙₘ")
_SUP_DIGITS = str.maketrans("0123456789+-–—−xynm", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁻⁻ˣʸⁿᵐ")


def _repl_sub_tag(m: re.Match[str]) -> str:
    return m.group(1).translate(_SUB_DIGITS)


def _repl_sup_tag(m: re.Match[str]) -> str:
    return m.group(1).translate(_SUP_DIGITS)


def _repl_negative_exponent(m: re.Match[str]) -> str:
    return f"{m.group(1)}⁻{m.group(2).translate(_SUP_DIGITS)}"


def _repl_paren_ligand_count(m: re.Match[str]) -> str:
    return f"{m.group(1)}{m.group(2).translate(_SUB_DIGITS)}"


def _repl_halometalate(m: re.Match[str]) -> str:
    return f"{m.group(1)}{m.group(2)}{m.group(3).translate(_SUB_DIGITS)}"


def _repl_bracket_num_charge(m: re.Match[str]) -> str:
    return f"]{m.group(1).translate(_SUP_DIGITS)}{m.group(2).translate(_SUP_DIGITS)}"


def _repl_bracket_sign_charge(m: re.Match[str]) -> str:
    return f"]{m.group(1).translate(_SUP_DIGITS)}"


def _repl_cho_formula(m: re.Match[str]) -> str:
    return (
        f"C{m.group(1).translate(_SUB_DIGITS)}"
        f"H{m.group(2).translate(_SUB_DIGITS)}"
        f"O{m.group(3).translate(_SUB_DIGITS)}"
    )


def _repl_three_elem_formula(m: re.Match[str]) -> str:
    return (
        f"{m.group(1)}{m.group(2).translate(_SUB_DIGITS)}"
        f"{m.group(3)}{m.group(4).translate(_SUB_DIGITS)}"
        f"{m.group(5)}{m.group(6).translate(_SUB_DIGITS)}"
    )


def _repl_two_elem_formula(m: re.Match[str]) -> str:
    return (
        f"{m.group(1)}{m.group(2).translate(_SUB_DIGITS)}"
        f"{m.group(3)}{m.group(4).translate(_SUB_DIGITS)}"
    )


# Ordered tuple of pre-compiled regex rules for clean_scientific_text.
_CLEAN_SCIENTIFIC_RULES: Tuple[Tuple[re.Pattern[str], _Replacement], ...] = (
    # Strip leading 'Abstract' or 'ABSTRACT' keyword, including optional punctuation or HTML tags
    (
        re.compile(
            r"^\s*(?:<p[^>]*>)?\s*(?:<(?:b|strong|em|i)>)?\s*(?i:abstract)\b\s*"
            r"(?:</(?:b|strong|em|i)>)?\s*(?:[:.\-–—−*#]+|\n|\r|\t|\s{2,})\s*"
            r"(?:</(?:b|strong|em|i)>)?\s*(?:</p>)?\s*"
        ),
        "",
    ),
    # 0. HTML <sub>, <sup>, and escaped &lt;sub&gt;, &lt;sup&gt; -> Unicode
    (
        re.compile(
            r"(?:&lt;|<)sub(?:&gt;|>)\s*([0-9+\-xynm]+)\s*(?:&lt;|<)/sub(?:&gt;|>)",
            flags=re.IGNORECASE,
        ),
        _repl_sub_tag,
    ),
    (
        re.compile(
            r"(?:&lt;|<)sup(?:&gt;|>)\s*([0-9+\-–—−xynm]+)\s*(?:&lt;|<)/sup(?:&gt;|>)",
            flags=re.IGNORECASE,
        ),
        _repl_sup_tag,
    ),
    # 1. Scientific units formatting with negative/positive exponents & dash variations
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*(mA|mAh)\s*/?\s*cm\s*[-–—−]?\s*2\b"), r"\1 \2/cm²"),
    (re.compile(r"\bmA\s*cm\s*[-–—−]\s*2\b"), "mA/cm²"),
    (re.compile(r"\bmA\s*/\s*cm\s*2\b"), "mA/cm²"),
    (re.compile(r"\bmA\s*cm\s*\^\s*[-–—−]?2\b"), "mA/cm²"),
    (re.compile(r"\bmA/cm2\b"), "mA/cm²"),
    (re.compile(r"\bmAh\s*g\s*[-–—−]\s*1\b"), "mAh/g"),
    (re.compile(r"\bmAh\s*/\s*g\b"), "mAh/g"),
    (re.compile(r"\bmAh\s*cm\s*[-–—−]\s*2\b"), "mAh/cm²"),
    (re.compile(r"\bmAh/cm2\b"), "mAh/cm²"),
    (re.compile(r"\bmS\s*cm\s*[-–—−]\s*1\b"), "mS cm⁻¹"),
    (re.compile(r"\bS\s*cm\s*[-–—−]\s*1\b"), "S cm⁻¹"),
    (re.compile(r"\bW\s*kg\s*[-–—−]\s*1\b"), "W kg⁻¹"),
    (re.compile(r"\bWh\s*kg\s*[-–—−]\s*1\b"), "Wh kg⁻¹"),
    (re.compile(r"\bWh\s*L\s*[-–—−]\s*1\b"), "Wh L⁻¹"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s*(g|mg|kg|mol|mmol)\s+L\s*(?:\^[-–—−]?|[-–—−])\s*1\b"), r"\1 \2 L⁻¹"),
    (re.compile(r"\b(g|mg|kg|mol|mmol)\s+L\s*(?:\^[-–—−]?|[-–—−])\s*1\b"), r"\1 L⁻¹"),
    (re.compile(r"\bL\s*(?:\^[-–—−]?|[-–—−])\s*1\b"), "L⁻¹"),
    (re.compile(r"\bcm\s*[-–—−]\s*2\b"), "cm⁻²"),
    (re.compile(r"\bcm\s*[-–—−]\s*3\b"), "cm⁻³"),
    (re.compile(r"\bg\s*[-–—−]\s*1\b"), "g⁻¹"),
    (re.compile(r"\bs\s*[-–—−]\s*1\b"), "s⁻¹"),
    (re.compile(r"\bh\s*[-–—−]\s*1\b"), "h⁻¹"),
    (re.compile(r"°\s*C\b"), "°C"),
    (re.compile(r"\b(cm|m|mm|nm|µm|dm)\^?3\b"), r"\1³"),
    (re.compile(r"\b(cm|m|mm|nm|µm|dm)\^?2\b"), r"\1²"),
    (
        re.compile(r"\b(cm|mm|nm|µm|dm|mAh|mol|mmol|min|mS)\b\s*(?:\^[-–—−]?|[-–—−])\s*([1234])\b"),
        _repl_negative_exponent,
    ),
    # 2. Cell notation & crystallographic facets
    (re.compile(r"\(\s*(\d{3,4})\s*\)"), r"(\1)"),
    (re.compile(r"Zn\s*/\s*/\s*"), "Zn//"),
    (re.compile(r"//\s*([A-Za-zαβγδε])"), r"//\1"),
    # 3. Greek phase prefixes
    (re.compile(r"([αβγδεληθλ])\s*[-–—]\s*"), r"\1-"),
    (re.compile(r"([αβγδεληθλ])\s+MnO\s*2\b"), r"\1-MnO₂"),
    # 4. Vanadates & complex oxides
    (re.compile(r"\b(NH\s*4|NH4|NH₄)\s*(V\s*4\s*O\s*10|V4O10|V₄O₁₀)\b"), "NH₄V₄O₁₀"),
    (re.compile(r"\b(NH\s*4|NH4|NH₄)\s*(V\s*3\s*O\s*8|V3O8|V₃O₈)\b"), "NH₄V₃O₈"),
    (re.compile(r"\(\s*(NH\s*4|NH4|NH₄)\s*\)\s*2\s*(V\s*6\s*O\s*16|V6O16|V₆O₁₆)\b"), "(NH₄)₂V₆O₁₆"),
    (re.compile(r"\b(Na|K|Li|Zn|Ca|Mg)\s*V\s*3\s*O\s*8\b"), r"\g<1>V₃O₈"),
    (re.compile(r"\b(Na|K|Li|Zn|Ca|Mg)V3O8\b"), r"\g<1>V₃O₈"),
    # 5. Quaternary / alkyl ammonium sulfates, salts & cations
    (re.compile(r"\(\s*(TBA|TEA|TMA)\s*\)\s*2\s*SO\s*4\b"), r"(\g<1>)₂SO₄"),
    (re.compile(r"\(\s*(TBA|TEA|TMA)\s*\)2SO4\b"), r"(\g<1>)₂SO₄"),
    (re.compile(r"\b(TBA|TEA|TMA)\s*2\s*SO\s*4\b"), r"\g<1>₂SO₄"),
    (re.compile(r"\b(TBA|TEA|TMA)2SO4\b"), r"\g<1>₂SO₄"),
    (re.compile(r"\b(TBA|TEA|TMA)\s*\+(?!\+)"), r"\g<1>⁺"),
    (re.compile(r"\(\s*NH\s*4\s*\)\s*2\s*SO\s*4\b"), "(NH₄)₂SO₄"),
    (re.compile(r"\(\s*NH4\s*\)2SO4\b"), "(NH₄)₂SO₄"),
    (re.compile(r"\bNH\s*4\s*Cl\b"), "NH₄Cl"),
    (re.compile(r"\bNH4Cl\b"), "NH₄Cl"),
    (re.compile(r"\bNH\s*4\s*F\b"), "NH₄F"),
    (re.compile(r"\bNH4F\b"), "NH₄F"),
    (re.compile(r"\bNH\s*4\s*OTf\b"), "NH₄OTf"),
    (re.compile(r"\bNH4OTf\b"), "NH₄OTf"),
    (re.compile(r"\bNH\s*4\s*TFSI\b"), "NH₄TFSI"),
    (re.compile(r"\bNH4TFSI\b"), "NH₄TFSI"),
    (re.compile(r"\bNH\s*4\s*\+(?!\+)"), "NH₄⁺"),
    (re.compile(r"\bNH4\+(?!\+)"), "NH₄⁺"),
    (re.compile(r"\bNH\s*4\b"), "NH₄"),
    (re.compile(r"\bNH\s*3\b"), "NH₃"),
    (re.compile(r"\bNH3\b"), "NH₃"),
    (re.compile(r"\[\s*NR\s*4\s*\]\s*\[\s*TFSI\s*\]"), "[NR₄][TFSI⁻]"),
    (re.compile(r"\[\s*NR\s*4\s*\]"), "[NR₄]"),
    (re.compile(r"\bNR\s*4\b"), "NR₄"),
    # 6. Aqua ligands, hydrates & coordination complexes
    (re.compile(r"\bOH\s*2\b"), "OH₂"),
    (re.compile(r"\(OH\s*2\)"), "(OH₂)"),
    (re.compile(r"\(OH2\)"), "(OH₂)"),
    (re.compile(r"([·.•*]?\s*[xny\d]*\s*)H\s*2\s*O\b"), r"\g<1>H₂O"),
    (re.compile(r"([·.•*]?\s*[xny\d]*\s*)H2O\b"), r"\g<1>H₂O"),
    (re.compile(r"\s*[·.•*]\s*([xny\d]+)?\s*H₂O\b"), r"·\g<1>H₂O"),
    (re.compile(r"\bZn\s*\(\s*CF\s*[3₃]\s*SO\s*[3₃]\s*\)\s*[2₂]\b"), "Zn(CF₃SO₃)₂"),
    (re.compile(r"\bZn\s*\(\s*CH\s*[3₃]\s*CO\s*[2₂]\s*\)\s*[2₂]\b"), "Zn(CH₃CO₂)₂"),
    (re.compile(r"\bZn\s*\(\s*CH\s*[3₃]\s*COO\s*\)\s*[2₂]\b"), "Zn(CH₃COO)₂"),
    (re.compile(r"\bZn\s*\(\s*OAc\s*\)\s*[2₂]\b"), "Zn(OAc)₂"),
    (re.compile(r"\bZn\s*\(\s*ClO\s*[4₄]\s*\)\s*[2₂]\b"), "Zn(ClO₄)₂"),
    (re.compile(r"\bZn\s*\(\s*OTf\s*\)\s*[2₂]\b"), "Zn(OTf)₂"),
    (re.compile(r"\bZn\s*\(\s*TFSI\s*\)\s*[2₂]\b"), "Zn(TFSI)₂"),
    (
        re.compile(
            r"(\((?:H₂O|H2O|OH₂|OH2|OH|SO₄|SO4|TFSI|OTf|ClO₄|ClO4|CF₃SO₃|OAc|CH₃COO|CH3COO|CH₃CO₂|NH₃|NH3|CN|[A-Za-z0-9]+)\))\s*(\d+)"
        ),
        _repl_paren_ligand_count,
    ),
    (re.compile(r"(\([A-Za-z0-9₀-₉]+\)[₀-₉]+)\s+(\([A-Za-z0-9₀-₉]+\))"), r"\1\2"),
    (re.compile(r"\b(Zn|Fe|Cu|Co|Ni|Mn|Al|Cr)(Cl|Br|I|F|CN|SCN)\s*(\d+)\b"), _repl_halometalate),
    (re.compile(r"\]\s*\^?(\d+)\s*(\+|[-–—])"), _repl_bracket_num_charge),
    (re.compile(r"\]\s*\^?(\+|[-–—])"), _repl_bracket_sign_charge),
    (re.compile(r"\[\s+"), "["),
    (re.compile(r"\s+\]"), "]"),
    # 7. Transition metal oxides, MXenes & chalcogenides
    (re.compile(r"([αβγδεληθλ]-MnO|MnO)\s*2\b"), r"\g<1>₂"),
    (re.compile(r"\bTi\s*3\s*C\s*2\s*T\s*x\b"), "Ti₃C₂Tₓ"),
    (re.compile(r"\bTi3C2Tx\b"), "Ti₃C₂Tₓ"),
    (re.compile(r"\b(Zn|Li|Mg|Na|K)Mn\s*2\s*O\s*4\b"), r"\g<1>Mn₂O₄"),
    (re.compile(r"\b(Zn|Li|Mg|Na|K)Mn2O4\b"), r"\g<1>Mn₂O₄"),
    (re.compile(r"\b(Zn|Mg|Ca|Fe|Ni|Co)\s*3\s*\(\s*PO\s*4\s*\)\s*2\b"), r"\g<1>₃(PO₄)₂"),
    (re.compile(r"\b(Zn|Mg|Ca|Fe|Ni|Co)3\(PO4\)2\b"), r"\g<1>₃(PO₄)₂"),
    (re.compile(r"\bV\s*2\s*O\s*5\b"), "V₂O₅"),
    (re.compile(r"\bV2O5\b"), "V₂O₅"),
    (re.compile(r"\b(Ti|Si|Sn|Ce|Zr|Mo|W)O\s*2\b"), r"\g<1>O₂"),
    (re.compile(r"\b(Ti|Si|Sn|Ce|Zr|Mo|W)O2\b"), r"\g<1>O₂"),
    (re.compile(r"\b(Mo|W)O\s*3\b"), r"\g<1>O₃"),
    (re.compile(r"\b(Mo|W)O3\b"), r"\g<1>O₃"),
    (re.compile(r"\b(Mo|W)S\s*2\b"), r"\g<1>S₂"),
    (re.compile(r"\b(Mo|W)S2\b"), r"\g<1>S₂"),
    # 8. Lithium & metal oxides and carbonates
    (re.compile(r"\b(Li|Na|K|Rb|Cs|Cu|Ag)\s*2\s*O\b"), r"\g<1>₂O"),
    (re.compile(r"\b(Li|Na|K|Rb|Cs|Cu|Ag)2O\b"), r"\g<1>₂O"),
    (re.compile(r"\b(Li|Na|K|Rb|Cs)\s*2\s*CO\s*3\b"), r"\g<1>₂CO₃"),
    (re.compile(r"\b(Li|Na|K|Rb|Cs)2CO3\b"), r"\g<1>₂CO₃"),
    (re.compile(r"\b(Zn|Ca|Mg|Fe|Ba|Sr|Mn|Co|Ni|Cu|Pb|Cd)\s*CO\s*3\b"), r"\g<1>CO₃"),
    (re.compile(r"\b(Zn|Ca|Mg|Fe|Ba|Sr|Mn|Co|Ni|Cu|Pb|Cd)CO3\b"), r"\g<1>CO₃"),
    # 9. Anions & cations with charges
    (re.compile(r"\bO\s*[2₂]\s*\^?2\s*[-–—](?=[,\s.:;!?)]|$)"), "O₂²⁻"),
    (re.compile(r"\bO\s*[2₂]\s*[-–—](?=[,\s.:;!?)]|$)"), "O₂⁻"),
    (re.compile(r"\b(Cl|F|Br|I|OH|e)\s*[-–—](?=[,\s.:;!?)]|$)"), r"\g<1>⁻"),
    (re.compile(r"\bH\s*\+(?=[,\s.:;!?)]|$)"), "H⁺"),
    (re.compile(r"Zn\s*\^?2\s*\+(?!\+)"), "Zn²⁺"),
    (re.compile(r"Zn\s*2\s*\^\s*\+(?!\+)"), "Zn²⁺"),
    (re.compile(r"\bZn\s*2\s*\+(?!\+)"), "Zn²⁺"),
    (re.compile(r"\bZn\s*\+(?!\+)"), "Zn⁺"),
    (re.compile(r"\b(Cu|Fe|Mg|Ca|Ni|Co|Mn|Sn|Pb)\s*\^?2\s*\+(?!\+)"), r"\g<1>²⁺"),
    (re.compile(r"\b(Fe|Al|In|Ga)\s*\^?3\s*\+(?!\+)"), r"\g<1>³⁺"),
    (re.compile(r"\b(Li|Na|K|Rb|Cs|Ag)\s*\+(?!\+)"), r"\g<1>⁺"),
    (re.compile(r"\bCF\s*[3₃]\s*SO\s*[3₃]\s*[-–—](?=[,\s.:;!?)]|$)"), "CF₃SO₃⁻"),
    (re.compile(r"\bSO\s*4\s*\^?2\s*[-–—](?![-–—])"), "SO₄²⁻"),
    (re.compile(r"\bSO4\s*\^?2[-–—](?![-–—])"), "SO₄²⁻"),
    (re.compile(r"\bSO42[-–—](?![-–—])"), "SO₄²⁻"),
    (re.compile(r"\bClO\s*4\s*[-–—](?![-–—])"), "ClO₄⁻"),
    (re.compile(r"\bClO4\s*[-–—](?![-–—])"), "ClO₄⁻"),
    (re.compile(r"\bClO4[-–—](?![-–—])"), "ClO₄⁻"),
    (re.compile(r"\bNO\s*3\s*[-–—](?![-–—])"), "NO₃⁻"),
    (re.compile(r"\bNO3\s*[-–—](?![-–—])"), "NO₃⁻"),
    (re.compile(r"\bNO3[-–—](?![-–—])"), "NO₃⁻"),
    (re.compile(r"\bPO\s*4\s*\^?3\s*[-–—](?![-–—])"), "PO₄³⁻"),
    (re.compile(r"\bPO4\s*\^?3[-–—](?![-–—])"), "PO₄³⁻"),
    (re.compile(r"\bPO43[-–—](?![-–—])"), "PO₄³⁻"),
    (re.compile(r"\bCO\s*3\s*\^?2\s*[-–—](?![-–—])"), "CO₃²⁻"),
    (re.compile(r"\bCO3\s*\^?2[-–—](?![-–—])"), "CO₃²⁻"),
    (re.compile(r"\b(TFSI|OTf)\s*[-–—](?![-–—])"), r"\g<1>⁻"),
    # 10. Common zinc & metal salts, complexes, BZS, water/gases, generic organic formulas
    (re.compile(r"\b(Zn|Na2|K2|Li2|Mg|Ca|Cu|Fe|Ni|Co|Mn)SO\s*4\b"), r"\g<1>SO₄"),
    (re.compile(r"\b(Na|K|Li|Rb|Cs)\s*2\s*SO\s*4\b"), r"\g<1>₂SO₄"),
    (re.compile(r"\b(Na|K|Li|Rb|Cs)2SO4\b"), r"\g<1>₂SO₄"),
    (re.compile(r"\b(Zn|Mg|Ca|Cu|Fe|Ni|Co|Mn)SO4\b"), r"\g<1>SO₄"),
    (re.compile(r"\b(Zn|Mg|Ca|Cu|Fe|Sn|Ni|Co|Mn|Pb)\s*Cl\s*2\b"), r"\g<1>Cl₂"),
    (re.compile(r"\b(Zn|Mg|Ca|Cu|Fe|Sn|Ni|Co|Mn|Pb)Cl2\b"), r"\g<1>Cl₂"),
    (re.compile(r"\b(Zn|Mg|Ca|Cu|Fe|Ni|Co)\s*F\s*2\b"), r"\g<1>F₂"),
    (re.compile(r"\b(Zn|Mg|Ca|Cu|Fe|Ni|Co)F2\b"), r"\g<1>F₂"),
    (re.compile(r"\b(Zn|Mg|Ca|Cu|Fe|Ni|Co)\s*Br\s*2\b"), r"\g<1>Br₂"),
    (re.compile(r"\b(Zn|Mg|Ca|Cu|Fe|Ni|Co)Br2\b"), r"\g<1>Br₂"),
    (re.compile(r"\b(Zn|Mg|Ca|Cu|Fe|Ni|Co)\s*I\s*2\b"), r"\g<1>I₂"),
    (re.compile(r"\b(Zn|Mg|Ca|Cu|Fe|Ni|Co)I2\b"), r"\g<1>I₂"),
    (re.compile(r"\[\s*ZnCl\s*4\s*\]\s*\^?2\s*[-–—](?![-–—])"), "[ZnCl₄]²⁻"),
    (re.compile(r"\[\s*ZnCl4\s*\]\s*\^?2\s*[-–—](?![-–—])"), "[ZnCl₄]²⁻"),
    (re.compile(r"\[\s*ZnCl\s*x\s*\(\s*H\s*2\s*O\s*\)\s*y\s*\]\s*2\s*-\s*x"), "[ZnClₓ(H₂O)ᵧ]²⁻ˣ"),
    (re.compile(r"\[ZnClx\(H2O\)y\]2-x"), "[ZnClₓ(H₂O)ᵧ]²⁻ˣ"),
    (re.compile(r"\bAl\s*2\s*\(\s*SO\s*4\s*\)\s*3\b"), "Al₂(SO₄)₃"),
    (re.compile(r"\bAl2\(SO4\)3\b"), "Al₂(SO₄)₃"),
    (re.compile(r"(?<![A-Za-z0-9])CF3SO3(?![A-Za-z0-9])"), "CF₃SO₃"),
    (re.compile(r"(?<![A-Za-z0-9])ClO4(?![A-Za-z0-9])"), "ClO₄"),
    (re.compile(r"(?<![A-Za-z0-9])CH3COO(?![A-Za-z0-9])"), "CH₃COO"),
    (re.compile(r"(?<![A-Za-z0-9])CH3CO2(?![A-Za-z0-9])"), "CH₃CO₂"),
    (re.compile(r"\bZn\s*[4₄]\s*SO\s*[4₄]\s*\(\s*OH\s*\)\s*[6₆]"), "Zn₄SO₄(OH)₆"),
    (re.compile(r"\bZn\s*[4₄]\s*SO\s*[4₄]"), "Zn₄SO₄"),
    (re.compile(r"\bZn\s*[5₅]\s*\(\s*OH\s*\)\s*[8₈]\s*Cl\s*[2₂]"), "Zn₅(OH)₈Cl₂"),
    (re.compile(r"\bH\s*2\s*O\b"), "H₂O"),
    (re.compile(r"\bH2O\b"), "H₂O"),
    (re.compile(r"\bH\s*2\s*O\s*2\b"), "H₂O₂"),
    (re.compile(r"\bH2O2\b"), "H₂O₂"),
    (re.compile(r"\bH\s*2\s*SO\s*4\b"), "H₂SO₄"),
    (re.compile(r"\bH2SO4\b"), "H₂SO₄"),
    (re.compile(r"\bCO\s*2\b"), "CO₂"),
    (re.compile(r"\bCO2\b"), "CO₂"),
    (re.compile(r"\bO\s*2\b"), "O₂"),
    (re.compile(r"\bO2\b"), "O₂"),
    (re.compile(r"\bH\s*2\b"), "H₂"),
    (re.compile(r"\bH2\b"), "H₂"),
    (re.compile(r"\bN\s*2\b"), "N₂"),
    (re.compile(r"\bN2\b"), "N₂"),
    (re.compile(r"(?<![A-Za-z0-9])SO\s*4(?![A-Za-z0-9])"), "SO₄"),
    (re.compile(r"(?<![A-Za-z0-9])SO4(?![A-Za-z0-9])"), "SO₄"),
    (re.compile(r"\bC\s*(\d+)\s*H\s*(\d+)\s*O\s*(\d+)\b"), _repl_cho_formula),
    (re.compile(r"\bC(\d+)H(\d+)O(\d+)\b"), _repl_cho_formula),
    (
        re.compile(r"\b([A-Z][a-z]?)\s*(\d+)\s*([A-Z][a-z]?)\s*(\d+)\s*([A-Z][a-z]?)\s*(\d+)\b"),
        _repl_three_elem_formula,
    ),
    (re.compile(r"\b([A-Z][a-z]?)\s*(\d+)\s*([A-Z][a-z]?)\s*(\d+)\b"), _repl_two_elem_formula),
    (re.compile(r"\s+([,.:;!?])"), r"\1"),
)

# Exact structural replacements and pre-compiled word-bounded ion/formula rules
# shared with discovery/chem/formula_parser.py::format_chem_formula.
EXACT_FORMULA_REPLACEMENTS: Tuple[Tuple[str, str], ...] = (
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
)

_BOUNDARY_FORMULA_RULES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Zn\s*\^?2\s*\+"), "Zn²⁺"),
    (re.compile(r"Zn\s*2\s*\^\s*\+"), "Zn²⁺"),
    (re.compile(r"(?<![A-Za-z0-9])Cu\s*\^?2\+(?![A-Za-z0-9])"), "Cu²⁺"),
    (re.compile(r"(?<![A-Za-z0-9])Mn\s*\^?2\+(?![A-Za-z0-9])"), "Mn²⁺"),
    (re.compile(r"(?<![A-Za-z0-9])Ni\s*\^?2\+(?![A-Za-z0-9])"), "Ni²⁺"),
    (re.compile(r"(?<![A-Za-z0-9])Co\s*\^?2\+(?![A-Za-z0-9])"), "Co²⁺"),
    (re.compile(r"(?<![A-Za-z0-9])Fe\s*\^?2\+(?![A-Za-z0-9])"), "Fe²⁺"),
    (re.compile(r"(?<![A-Za-z0-9])Fe\s*\^?3\+(?![A-Za-z0-9])"), "Fe³⁺"),
    (re.compile(r"(?<![A-Za-z0-9])(Li|Na|K|H)\+(?![A-Za-z0-9])"), r"\1⁺"),
    (re.compile(r"(?<![A-Za-z0-9])(OH|Cl|Br|I|F)-(?![A-Za-z0-9])"), r"\1⁻"),
    (re.compile(r"(?<![A-Za-z0-9])SO[4₄](?:\^?2-|\s+2-)(?![A-Za-z0-9])"), "SO₄²⁻"),
    (re.compile(r"(?<![A-Za-z0-9])ClO[4₄](?:\^-|\s*-)(?![A-Za-z0-9])"), "ClO₄⁻"),
    (re.compile(r"(?<![A-Za-z0-9])TFSI(?:\^-|\s*-)(?![A-Za-z0-9])"), "TFSI⁻"),
    (re.compile(r"(?<![A-Za-z0-9])OTf(?:\^-|\s*-)(?![A-Za-z0-9])"), "OTf⁻"),
    (re.compile(r"(?<![A-Za-z0-9])CH[3₃]COO(?:\^-|\s*-)(?![A-Za-z0-9])"), "CH₃COO⁻"),
    (re.compile(r"(?<![A-Za-z0-9])OAc(?:\^-|\s*-)(?![A-Za-z0-9])"), "OAc⁻"),
    (re.compile(r"(?<![A-Za-z0-9])H2(?![A-Za-z0-9])"), "H₂"),
    (re.compile(r"(?<![A-Za-z0-9])O2(?![A-Za-z0-9])"), "O₂"),
    (re.compile(r"(?<![A-Za-z0-9])SO4(?![A-Za-z0-9])"), "SO₄"),
    (re.compile(r"\bZn\s*\(\s*CH\s*[3₃]\s*COO\s*\)\s*[2₂]"), "Zn(CH₃COO)₂"),
    (re.compile(r"\bZn\s*\(\s*CF\s*[3₃]\s*SO\s*[3₃]\s*\)\s*[2₂]"), "Zn(CF₃SO₃)₂"),
    (re.compile(r"\bZn\s*\(\s*ClO\s*[4₄]\s*\)\s*[2₂]"), "Zn(ClO₄)₂"),
    (re.compile(r"(?<![A-Za-z0-9])CH3COO(?![A-Za-z0-9])"), "CH₃COO"),
    (re.compile(r"(?<![A-Za-z0-9])ClO4(?![A-Za-z0-9])"), "ClO₄"),
)


def clean_scientific_text(text: Optional[str]) -> Optional[str]:
    """
    Format academic literature text to pure Unicode standard scientific notation:
    1. Subscripts for chemical formulas (e.g., TBA₂SO₄, ZnSO₄, Zn(CF₃SO₃)₂, H₂O, α-MnO₂).
    2. Superscripts for charges (e.g., Zn²⁺, Cl⁻, O₂⁻, [ZnCl₄]²⁻).
    3. Superscripts and proper slashes for units (e.g., 2 mA/cm², 1 g L⁻¹).
    4. Normalizes crystallographic facets (e.g., (002), (0002)) and cell notations (e.g., Zn//Zn, Zn//NH₄V₄O₁₀).
    5. Cleans coordination complexes, aqua ligands, hydrates, and lithium/metal carbonates/oxides.

    Strictly pure Unicode text normalization — does NOT inject HTML escaping (&lt;, &gt;, <br>)
    or Markdown/LaTeX backslash escaping (\\$); UI/HTML rendering layers own escaping.
    """
    if not text:
        return text

    t = text
    for pattern, replacement in _CLEAN_SCIENTIFIC_RULES:
        t = pattern.sub(replacement, t)
    return t


def apply_formula_unicode_replacements(text: str) -> str:
    """Apply exact structural and word-bounded ion/formula Unicode replacements."""
    res = text
    for old, new in EXACT_FORMULA_REPLACEMENTS:
        if old in res:
            res = res.replace(old, new)
    for pattern, repl in _BOUNDARY_FORMULA_RULES:
        res = pattern.sub(repl, res)
    return res


__all__ = [
    "EXACT_FORMULA_REPLACEMENTS",
    "apply_formula_unicode_replacements",
    "clean_scientific_text",
]
