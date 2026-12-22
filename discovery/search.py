"""
Open-Access Academic Search Client (Semantic Scholar, OpenAlex & Europe PMC).
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Queries open-access academic literature for zinc-ion battery electrolyte additives.
Features transparent fallback from Semantic Scholar to OpenAlex when unauthenticated
rate limits (HTTP 429) are encountered, plus bounded parallel Europe PMC abstract recovery.
Never fabricates papers or DOIs when live APIs fail or exhaust results.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

from models import PaperMetadata

logger = logging.getLogger(__name__)

_DEFAULT_MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB hard cap for downloaded OA PDFs
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_VERIFIED_SAMPLES_PATH = (
    Path(__file__).resolve().parent.parent / "samples" / "test_abstracts.json"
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

    # Strip leading 'Abstract' or 'ABSTRACT' keyword, including optional colons, dashes, periods, or formatting tags
    t = re.sub(
        r'^\s*(?:<p[^>]*>)?\s*(?:<(?:b|strong|em|i)>)?\s*(?i:abstract)\b\s*(?:</(?:b|strong|em|i)>)?\s*(?:[:.\-–—−*#]+|\n|\r|\t|\s{2,})\s*(?:</(?:b|strong|em|i)>)?\s*(?:</p>)?\s*',
        '',
        t,
    )

    sub_digits = str.maketrans("0123456789+-xynm", "₀₁₂₃₄₅₆₇₈₉₊₋ₓᵧₙₘ")
    sup_digits = str.maketrans("0123456789+-–—−xynm", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁻⁻ˣʸⁿᵐ")

    # 0. Convert existing HTML <sub>, <sup>, and escaped &lt;sub&gt;, &lt;sup&gt; into Unicode subscripts/superscripts
    t = re.sub(
        r'(?:&lt;|<)sub(?:&gt;|>)\s*([0-9+\-xynm]+)\s*(?:&lt;|<)/sub(?:&gt;|>)',
        lambda m: m.group(1).translate(sub_digits),
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(
        r'(?:&lt;|<)sup(?:&gt;|>)\s*([0-9+\-–—−xynm]+)\s*(?:&lt;|<)/sup(?:&gt;|>)',
        lambda m: m.group(1).translate(sup_digits),
        t,
        flags=re.IGNORECASE,
    )

    # 1. Scientific units formatting with negative exponents & dash variations (hyphen, en-dash, em-dash, unicode minus)
    t = re.sub(r'\b(\d+(?:\.\d+)?)\s*(mA|mAh)\s*/?\s*cm\s*[-–—−]?\s*2\b', r'\1 \2/cm²', t)
    t = re.sub(r'\bmA\s*cm\s*[-–—−]\s*2\b', 'mA/cm²', t)
    t = re.sub(r'\bmA\s*/\s*cm\s*2\b', 'mA/cm²', t)
    t = re.sub(r'\bmA\s*cm\s*\^\s*[-–—−]?2\b', 'mA/cm²', t)
    t = re.sub(r'\bmA/cm2\b', 'mA/cm²', t)
    t = re.sub(r'\bmAh\s*g\s*[-–—−]\s*1\b', 'mAh/g', t)
    t = re.sub(r'\bmAh\s*/\s*g\b', 'mAh/g', t)
    t = re.sub(r'\bmAh\s*cm\s*[-–—−]\s*2\b', 'mAh/cm²', t)
    t = re.sub(r'\bmAh/cm2\b', 'mAh/cm²', t)
    t = re.sub(r'\bmS\s*cm\s*[-–—−]\s*1\b', 'mS cm⁻¹', t)
    t = re.sub(r'\bS\s*cm\s*[-–—−]\s*1\b', 'S cm⁻¹', t)
    t = re.sub(r'\bW\s*kg\s*[-–—−]\s*1\b', 'W kg⁻¹', t)
    t = re.sub(r'\bWh\s*kg\s*[-–—−]\s*1\b', 'Wh kg⁻¹', t)
    t = re.sub(r'\bWh\s*L\s*[-–—−]\s*1\b', 'Wh L⁻¹', t)
    t = re.sub(r'\b(\d+(?:\.\d+)?)\s*(g|mg|kg|mol|mmol)\s+L\s*(?:\^[-–—−]?|[-–—−])\s*1\b', r'\1 \2 L⁻¹', t)
    t = re.sub(r'\b(g|mg|kg|mol|mmol)\s+L\s*(?:\^[-–—−]?|[-–—−])\s*1\b', r'\1 L⁻¹', t)
    t = re.sub(r'\bL\s*(?:\^[-–—−]?|[-–—−])\s*1\b', 'L⁻¹', t)
    t = re.sub(r'\bcm\s*[-–—−]\s*2\b', 'cm⁻²', t)
    t = re.sub(r'\bcm\s*[-–—−]\s*3\b', 'cm⁻³', t)
    t = re.sub(r'\bg\s*[-–—−]\s*1\b', 'g⁻¹', t)
    t = re.sub(r'\bs\s*[-–—−]\s*1\b', 's⁻¹', t)
    t = re.sub(r'\bh\s*[-–—−]\s*1\b', 'h⁻¹', t)
    t = re.sub(r'°\s*C\b', '°C', t)

    # Unit positive superscripts (e.g. cm3 -> cm³, m2 -> m², mm3 -> mm³, nm2 -> nm², µm3 -> µm³)
    t = re.sub(r'\b(cm|m|mm|nm|µm|dm)\^?3\b', r'\1³', t)
    t = re.sub(r'\b(cm|m|mm|nm|µm|dm)\^?2\b', r'\1²', t)

    # Unit negative superscripts with any dash (e.g., cm -2, cm −2, mm -1, mAh cm -2)
    def repl_negative_exponent(m):
        unit = m.group(1)
        digits = m.group(2)
        return f"{unit}⁻{digits.translate(sup_digits)}"

    t = re.sub(
        r'\b(cm|mm|nm|µm|dm|mAh|mol|mmol|min|mS)\b\s*(?:\^[-–—−]?|[-–—−])\s*([1234])\b',
        repl_negative_exponent,
        t,
    )

    # 2. Cell notation & crystallographic facets
    t = re.sub(r'\(\s*(\d{3,4})\s*\)', r'(\1)', t)
    t = re.sub(r'Zn\s*/\s*/\s*', 'Zn//', t)
    t = re.sub(r'//\s*([A-Za-zαβγδε])', r'//\1', t)

    # 3. Greek phase prefixes: e.g. α - MnO 2 or α- MnO 2 -> α-MnO₂
    t = re.sub(r'([αβγδεληθλ])\s*[-–—]\s*', r'\1-', t)
    t = re.sub(r'([αβγδεληθλ])\s+MnO\s*2\b', r'\1-MnO₂', t)

    # 4. Vanadates & complex oxides (e.g. Zn//NH₄V₄O₁₀, NH₄V₃O₈)
    t = re.sub(r'\b(NH\s*4|NH4|NH₄)\s*(V\s*4\s*O\s*10|V4O10|V₄O₁₀)\b', 'NH₄V₄O₁₀', t)
    t = re.sub(r'\b(NH\s*4|NH4|NH₄)\s*(V\s*3\s*O\s*8|V3O8|V₃O₈)\b', 'NH₄V₃O₈', t)
    t = re.sub(r'\(\s*(NH\s*4|NH4|NH₄)\s*\)\s*2\s*(V\s*6\s*O\s*16|V6O16|V₆O₁₆)\b', '(NH₄)₂V₆O₁₆', t)
    t = re.sub(r'\b(Na|K|Li|Zn|Ca|Mg)\s*V\s*3\s*O\s*8\b', r'\g<1>V₃O₈', t)
    t = re.sub(r'\b(Na|K|Li|Zn|Ca|Mg)V3O8\b', r'\g<1>V₃O₈', t)

    # 5. Quaternary / alkyl ammonium sulfates, salts & cations
    t = re.sub(r'\(\s*(TBA|TEA|TMA)\s*\)\s*2\s*SO\s*4\b', r'(\g<1>)₂SO₄', t)
    t = re.sub(r'\(\s*(TBA|TEA|TMA)\s*\)2SO4\b', r'(\g<1>)₂SO₄', t)
    t = re.sub(r'\b(TBA|TEA|TMA)\s*2\s*SO\s*4\b', r'\g<1>₂SO₄', t)
    t = re.sub(r'\b(TBA|TEA|TMA)2SO4\b', r'\g<1>₂SO₄', t)
    t = re.sub(r'\b(TBA|TEA|TMA)\s*\+(?!\+)', r'\g<1>⁺', t)
    t = re.sub(r'\(\s*NH\s*4\s*\)\s*2\s*SO\s*4\b', r'(NH₄)₂SO₄', t)
    t = re.sub(r'\(\s*NH4\s*\)2SO4\b', r'(NH₄)₂SO₄', t)
    t = re.sub(r'\bNH\s*4\s*Cl\b', 'NH₄Cl', t)
    t = re.sub(r'\bNH4Cl\b', 'NH₄Cl', t)
    t = re.sub(r'\bNH\s*4\s*F\b', 'NH₄F', t)
    t = re.sub(r'\bNH4F\b', 'NH₄F', t)
    t = re.sub(r'\bNH\s*4\s*OTf\b', 'NH₄OTf', t)
    t = re.sub(r'\bNH4OTf\b', 'NH₄OTf', t)
    t = re.sub(r'\bNH\s*4\s*TFSI\b', 'NH₄TFSI', t)
    t = re.sub(r'\bNH4TFSI\b', 'NH₄TFSI', t)
    t = re.sub(r'\bNH\s*4\s*\+(?!\+)', 'NH₄⁺', t)
    t = re.sub(r'\bNH4\+(?!\+)', 'NH₄⁺', t)
    t = re.sub(r'\bNH\s*4\b', 'NH₄', t)
    t = re.sub(r'\bNH\s*3\b', 'NH₃', t)
    t = re.sub(r'\bNH3\b', 'NH₃', t)
    t = re.sub(r'\[\s*NR\s*4\s*\]\s*\[\s*TFSI\s*\]', '[NR₄][TFSI⁻]', t)
    t = re.sub(r'\[\s*NR\s*4\s*\]', '[NR₄]', t)
    t = re.sub(r'\bNR\s*4\b', 'NR₄', t)

    # 6. Aqua ligands & Coordination complexes
    t = re.sub(r'\bOH\s*2\b', 'OH₂', t)
    t = re.sub(r'\(OH\s*2\)', '(OH₂)', t)
    t = re.sub(r'\(OH2\)', '(OH₂)', t)

    # Hydrates: ·xH2O, xH2O, ·7H2O, etc.
    t = re.sub(r'([·.•*]?\s*[xny\d]*\s*)H\s*2\s*O\b', r'\g<1>H₂O', t)
    t = re.sub(r'([·.•*]?\s*[xny\d]*\s*)H2O\b', r'\g<1>H₂O', t)
    t = re.sub(r'\s*[·.•*]\s*([xny\d]+)?\s*H₂O\b', r'·\g<1>H₂O', t)

    # Explicit zinc triflate / acetate complexes before generic parenthetical subscripting
    t = re.sub(r'\bZn\s*\(\s*CF\s*[3₃]\s*SO\s*[3₃]\s*\)\s*[2₂]\b', 'Zn(CF₃SO₃)₂', t)
    t = re.sub(r'\bZn\s*\(\s*CH\s*[3₃]\s*CO\s*[2₂]\s*\)\s*[2₂]\b', 'Zn(CH₃CO₂)₂', t)
    t = re.sub(r'\bZn\s*\(\s*CH\s*[3₃]\s*COO\s*\)\s*[2₂]\b', 'Zn(CH₃COO)₂', t)
    t = re.sub(r'\bZn\s*\(\s*OAc\s*\)\s*[2₂]\b', 'Zn(OAc)₂', t)
    t = re.sub(r'\bZn\s*\(\s*ClO\s*[4₄]\s*\)\s*[2₂]\b', 'Zn(ClO₄)₂', t)
    t = re.sub(r'\bZn\s*\(\s*OTf\s*\)\s*[2₂]\b', 'Zn(OTf)₂', t)
    t = re.sub(r'\bZn\s*\(\s*TFSI\s*\)\s*[2₂]\b', 'Zn(TFSI)₂', t)

    # Ligand numbers after closing parenthesis: e.g. (H₂O) 4 -> (H₂O)₄, (OH₂) 6 -> (OH₂)₆, (TFSI) 2 -> (TFSI)₂
    t = re.sub(
        r'(\((?:H₂O|H2O|OH₂|OH2|OH|SO₄|SO4|TFSI|OTf|ClO₄|ClO4|CF₃SO₃|OAc|CH₃COO|CH3COO|CH₃CO₂|NH₃|NH3|CN|[A-Za-z0-9]+)\))\s*(\d+)',
        lambda m: f'{m.group(1)}{m.group(2).translate(sub_digits)}',
        t,
    )

    # Ligands followed by another ligand parenthesis: (H₂O)₄ (SF) -> (H₂O)₄(SF)
    t = re.sub(r'(\([A-Za-z0-9₀-₉]+\)[₀-₉]+)\s+(\([A-Za-z0-9₀-₉]+\))', r'\1\2', t)

    # Ligands and halometalates inside brackets: ZnCl4 -> ZnCl₄, ZnBr4 -> ZnBr₄, ZnI4 -> ZnI₄
    t = re.sub(
        r'\b(Zn|Fe|Cu|Co|Ni|Mn|Al|Cr)(Cl|Br|I|F|CN|SCN)\s*(\d+)\b',
        lambda m: f'{m.group(1)}{m.group(2)}{m.group(3).translate(sub_digits)}',
        t,
    )

    # Square bracket complex charges: e.g. ]2+, ] 2+, ]^2+, ]2-, ] 2-
    t = re.sub(
        r'\]\s*\^?(\d+)\s*(\+|[-–—])',
        lambda m: f']{m.group(1).translate(sup_digits)}{m.group(2).translate(sup_digits)}',
        t,
    )
    t = re.sub(
        r'\]\s*\^?(\+|[-–—])',
        lambda m: f']{m.group(1).translate(sup_digits)}',
        t,
    )

    # Inside square brackets: remove spaces around brackets
    t = re.sub(r'\[\s+', '[', t)
    t = re.sub(r'\s+\]', ']', t)

    # 7. Transition metal oxides, MXenes & chalcogenides
    t = re.sub(r'([αβγδεληθλ]-MnO|MnO)\s*2\b', r'\g<1>₂', t)
    t = re.sub(r'\bTi\s*3\s*C\s*2\s*T\s*x\b', 'Ti₃C₂Tₓ', t)
    t = re.sub(r'\bTi3C2Tx\b', 'Ti₃C₂Tₓ', t)
    t = re.sub(r'\b(Zn|Li|Mg|Na|K)Mn\s*2\s*O\s*4\b', r'\g<1>Mn₂O₄', t)
    t = re.sub(r'\b(Zn|Li|Mg|Na|K)Mn2O4\b', r'\g<1>Mn₂O₄', t)
    t = re.sub(r'\b(Zn|Mg|Ca|Fe|Ni|Co)\s*3\s*\(\s*PO\s*4\s*\)\s*2\b', r'\g<1>₃(PO₄)₂', t)
    t = re.sub(r'\b(Zn|Mg|Ca|Fe|Ni|Co)3\(PO4\)2\b', r'\g<1>₃(PO₄)₂', t)
    t = re.sub(r'\bV\s*2\s*O\s*5\b', 'V₂O₅', t)
    t = re.sub(r'\bV2O5\b', 'V₂O₅', t)
    t = re.sub(r'\b(Ti|Si|Sn|Ce|Zr|Mo|W)O\s*2\b', r'\g<1>O₂', t)
    t = re.sub(r'\b(Ti|Si|Sn|Ce|Zr|Mo|W)O2\b', r'\g<1>O₂', t)
    t = re.sub(r'\b(Mo|W)O\s*3\b', r'\g<1>O₃', t)
    t = re.sub(r'\b(Mo|W)O3\b', r'\g<1>O₃', t)
    t = re.sub(r'\b(Mo|W)S\s*2\b', r'\g<1>S₂', t)
    t = re.sub(r'\b(Mo|W)S2\b', r'\g<1>S₂', t)

    # 8. Lithium & metal oxides, carbonates, and slashes
    t = re.sub(r'\b(Li|Na|K|Rb|Cs|Cu|Ag)\s*2\s*O\b', r'\g<1>₂O', t)
    t = re.sub(r'\b(Li|Na|K|Rb|Cs|Cu|Ag)2O\b', r'\g<1>₂O', t)
    t = re.sub(r'\b(Li|Na|K|Rb|Cs)\s*2\s*CO\s*3\b', r'\g<1>₂CO₃', t)
    t = re.sub(r'\b(Li|Na|K|Rb|Cs)2CO3\b', r'\g<1>₂CO₃', t)
    t = re.sub(r'\b(Zn|Ca|Mg|Fe|Ba|Sr|Mn|Co|Ni|Cu|Pb|Cd)\s*CO\s*3\b', r'\g<1>CO₃', t)
    t = re.sub(r'\b(Zn|Ca|Mg|Fe|Ba|Sr|Mn|Co|Ni|Cu|Pb|Cd)CO3\b', r'\g<1>CO₃', t)

    # 9. Anions & cations with charges, en-dash, em-dash, hyphen
    # Halides, superoxide/peroxide & simple anions: Cl -, Cl –, F -, Br -, I -, OH -, O2-, e -
    t = re.sub(r'\bO\s*[2₂]\s*\^?2\s*[-–—](?=[,\s.:;!?)]|$)', 'O₂²⁻', t)
    t = re.sub(r'\bO\s*[2₂]\s*[-–—](?=[,\s.:;!?)]|$)', 'O₂⁻', t)
    t = re.sub(r'\b(Cl|F|Br|I|OH|e)\s*[-–—](?=[,\s.:;!?)]|$)', r'\g<1>⁻', t)
    t = re.sub(r'\bH\s*\+(?=[,\s.:;!?)]|$)', 'H⁺', t)

    # Multivalent metal cations
    t = re.sub(r'Zn\s*\^?2\s*\+(?!\+)', 'Zn²⁺', t)
    t = re.sub(r'Zn\s*2\s*\^\s*\+(?!\+)', 'Zn²⁺', t)
    t = re.sub(r'\bZn\s*2\s*\+(?!\+)', 'Zn²⁺', t)
    t = re.sub(r'\bZn\s*\+(?!\+)', 'Zn⁺', t)
    t = re.sub(r'\b(Cu|Fe|Mg|Ca|Ni|Co|Mn|Sn|Pb)\s*\^?2\s*\+(?!\+)', r'\g<1>²⁺', t)
    t = re.sub(r'\b(Fe|Al|In|Ga)\s*\^?3\s*\+(?!\+)', r'\g<1>³⁺', t)
    t = re.sub(r'\b(Li|Na|K|Rb|Cs|Ag)\s*\+(?!\+)', r'\g<1>⁺', t)

    # Polyatomic anions
    t = re.sub(r'\bCF\s*[3₃]\s*SO\s*[3₃]\s*[-–—](?=[,\s.:;!?)]|$)', 'CF₃SO₃⁻', t)
    t = re.sub(r'\bSO\s*4\s*\^?2\s*[-–—](?![-–—])', 'SO₄²⁻', t)
    t = re.sub(r'\bSO4\s*\^?2[-–—](?![-–—])', 'SO₄²⁻', t)
    t = re.sub(r'\bSO42[-–—](?![-–—])', 'SO₄²⁻', t)
    t = re.sub(r'\bClO\s*4\s*[-–—](?![-–—])', 'ClO₄⁻', t)
    t = re.sub(r'\bClO4\s*[-–—](?![-–—])', 'ClO₄⁻', t)
    t = re.sub(r'\bClO4[-–—](?![-–—])', 'ClO₄⁻', t)
    t = re.sub(r'\bNO\s*3\s*[-–—](?![-–—])', 'NO₃⁻', t)
    t = re.sub(r'\bNO3\s*[-–—](?![-–—])', 'NO₃⁻', t)
    t = re.sub(r'\bNO3[-–—](?![-–—])', 'NO₃⁻', t)
    t = re.sub(r'\bPO\s*4\s*\^?3\s*[-–—](?![-–—])', 'PO₄³⁻', t)
    t = re.sub(r'\bPO4\s*\^?3[-–—](?![-–—])', 'PO₄³⁻', t)
    t = re.sub(r'\bPO43[-–—](?![-–—])', 'PO₄³⁻', t)
    t = re.sub(r'\bCO\s*3\s*\^?2\s*[-–—](?![-–—])', 'CO₃²⁻', t)
    t = re.sub(r'\bCO3\s*\^?2[-–—](?![-–—])', 'CO₃²⁻', t)
    t = re.sub(r'\b(TFSI|OTf)\s*[-–—](?![-–—])', r'\g<1>⁻', t)

    # 10. Common zinc & metal salts
    t = re.sub(r'\b(Zn|Na2|K2|Li2|Mg|Ca|Cu|Fe|Ni|Co|Mn)SO\s*4\b', r'\g<1>SO₄', t)
    t = re.sub(r'\b(Na|K|Li|Rb|Cs)\s*2\s*SO\s*4\b', r'\g<1>₂SO₄', t)
    t = re.sub(r'\b(Na|K|Li|Rb|Cs)2SO4\b', r'\g<1>₂SO₄', t)
    t = re.sub(r'\b(Zn|Mg|Ca|Cu|Fe|Ni|Co|Mn)SO4\b', r'\g<1>SO₄', t)
    t = re.sub(r'\b(Zn|Mg|Ca|Cu|Fe|Sn|Ni|Co|Mn|Pb)\s*Cl\s*2\b', r'\g<1>Cl₂', t)
    t = re.sub(r'\b(Zn|Mg|Ca|Cu|Fe|Sn|Ni|Co|Mn|Pb)Cl2\b', r'\g<1>Cl₂', t)
    t = re.sub(r'\b(Zn|Mg|Ca|Cu|Fe|Ni|Co)\s*F\s*2\b', r'\g<1>F₂', t)
    t = re.sub(r'\b(Zn|Mg|Ca|Cu|Fe|Ni|Co)F2\b', r'\g<1>F₂', t)
    t = re.sub(r'\b(Zn|Mg|Ca|Cu|Fe|Ni|Co)\s*Br\s*2\b', r'\g<1>Br₂', t)
    t = re.sub(r'\b(Zn|Mg|Ca|Cu|Fe|Ni|Co)Br2\b', r'\g<1>Br₂', t)
    t = re.sub(r'\b(Zn|Mg|Ca|Cu|Fe|Ni|Co)\s*I\s*2\b', r'\g<1>I₂', t)
    t = re.sub(r'\b(Zn|Mg|Ca|Cu|Fe|Ni|Co)I2\b', r'\g<1>I₂', t)

    # Complexes & salts with parentheses
    t = re.sub(r'\[\s*ZnCl\s*4\s*\]\s*\^?2\s*[-–—](?![-–—])', '[ZnCl₄]²⁻', t)
    t = re.sub(r'\[\s*ZnCl4\s*\]\s*\^?2\s*[-–—](?![-–—])', '[ZnCl₄]²⁻', t)
    t = re.sub(r'\[\s*ZnCl\s*x\s*\(\s*H\s*2\s*O\s*\)\s*y\s*\]\s*2\s*-\s*x', '[ZnClₓ(H₂O)ᵧ]²⁻ˣ', t)
    t = re.sub(r'\[ZnClx\(H2O\)y\]2-x', '[ZnClₓ(H₂O)ᵧ]²⁻ˣ', t)

    t = re.sub(r'\bAl\s*2\s*\(\s*SO\s*4\s*\)\s*3\b', 'Al₂(SO₄)₃', t)
    t = re.sub(r'\bAl2\(SO4\)3\b', 'Al₂(SO₄)₃', t)

    # Standalone and ionic ClO4 / CH3COO / CF3SO3
    t = re.sub(r'(?<![A-Za-z0-9])CF3SO3(?![A-Za-z0-9])', 'CF₃SO₃', t)
    t = re.sub(r'(?<![A-Za-z0-9])ClO4(?![A-Za-z0-9])', 'ClO₄', t)
    t = re.sub(r'(?<![A-Za-z0-9])CH3COO(?![A-Za-z0-9])', 'CH₃COO', t)
    t = re.sub(r'(?<![A-Za-z0-9])CH3CO2(?![A-Za-z0-9])', 'CH₃CO₂', t)

    # Basic zinc salt & coordination (e.g. Zn4SO4(OH)6, Zn4SO4(OH)₆, Zn4SO4, Zn5(OH)8Cl2)
    t = re.sub(r'\bZn\s*[4₄]\s*SO\s*[4₄]\s*\(\s*OH\s*\)\s*[6₆]', 'Zn₄SO₄(OH)₆', t)
    t = re.sub(r'\bZn\s*[4₄]\s*SO\s*[4₄]', 'Zn₄SO₄', t)
    t = re.sub(r'\bZn\s*[5₅]\s*\(\s*OH\s*\)\s*[8₈]\s*Cl\s*[2₂]', 'Zn₅(OH)₈Cl₂', t)

    # Water, hydrogen, oxygen, nitrogen, CO2
    t = re.sub(r'\bH\s*2\s*O\b', 'H₂O', t)
    t = re.sub(r'\bH2O\b', 'H₂O', t)
    t = re.sub(r'\bH\s*2\s*O\s*2\b', 'H₂O₂', t)
    t = re.sub(r'\bH2O2\b', 'H₂O₂', t)
    t = re.sub(r'\bH\s*2\s*SO\s*4\b', 'H₂SO₄', t)
    t = re.sub(r'\bH2SO4\b', 'H₂SO₄', t)
    t = re.sub(r'\bCO\s*2\b', 'CO₂', t)
    t = re.sub(r'\bCO2\b', 'CO₂', t)
    t = re.sub(r'\bO\s*2\b', 'O₂', t)
    t = re.sub(r'\bO2\b', 'O₂', t)
    t = re.sub(r'\bH\s*2\b', 'H₂', t)
    t = re.sub(r'\bH2\b', 'H₂', t)
    t = re.sub(r'\bN\s*2\b', 'N₂', t)
    t = re.sub(r'\bN2\b', 'N₂', t)

    # Clean remaining standalone SO4 -> SO₄
    t = re.sub(r'(?<![A-Za-z0-9])SO\s*4(?![A-Za-z0-9])', 'SO₄', t)
    t = re.sub(r'(?<![A-Za-z0-9])SO4(?![A-Za-z0-9])', 'SO₄', t)

    # Generic organic formula: e.g. C 12 H 22 O 11 -> C₁₂H₂₂O₁₁
    t = re.sub(
        r'\bC\s*(\d+)\s*H\s*(\d+)\s*O\s*(\d+)\b',
        lambda m: f"C{m.group(1).translate(sub_digits)}H{m.group(2).translate(sub_digits)}O{m.group(3).translate(sub_digits)}",
        t,
    )
    t = re.sub(
        r'\bC(\d+)H(\d+)O(\d+)\b',
        lambda m: f"C{m.group(1).translate(sub_digits)}H{m.group(2).translate(sub_digits)}O{m.group(3).translate(sub_digits)}",
        t,
    )

    # General pattern for any chemical formula token separated by spaces before digits:
    t = re.sub(
        r'\b([A-Z][a-z]?)\s*(\d+)\s*([A-Z][a-z]?)\s*(\d+)\s*([A-Z][a-z]?)\s*(\d+)\b',
        lambda m: f"{m.group(1)}{m.group(2).translate(sub_digits)}{m.group(3)}{m.group(4).translate(sub_digits)}{m.group(5)}{m.group(6).translate(sub_digits)}",
        t,
    )
    t = re.sub(
        r'\b([A-Z][a-z]?)\s*(\d+)\s*([A-Z][a-z]?)\s*(\d+)\b',
        lambda m: f"{m.group(1)}{m.group(2).translate(sub_digits)}{m.group(3)}{m.group(4).translate(sub_digits)}",
        t,
    )

    # Clean remaining spaces before trailing punctuation if any
    t = re.sub(r'\s+([,.:;!?])', r'\1', t)

    return t


def load_verified_sample_papers(
    samples_path: Optional[Path] = None,
) -> List[PaperMetadata]:
    """
    Load verified Gold Open Access (CC-BY-4.0) ZIB sample papers from
    ``samples/test_abstracts.json``.

    Never fabricates papers, authors, or DOIs; returns ``[]`` if the verified
    sample bundle is absent or unreadable.
    """
    target_path = Path(samples_path) if samples_path is not None else _VERIFIED_SAMPLES_PATH
    if not target_path.is_file():
        return []
    try:
        raw_items = json.loads(target_path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning(f"Failed to read verified OA sample papers from {target_path}: {e}")
        return []
    if not isinstance(raw_items, list):
        return []

    papers: List[PaperMetadata] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        rec = dict(item)
        if rec.get("title"):
            rec["title"] = clean_scientific_text(str(rec["title"]).strip())
        if rec.get("abstract"):
            rec["abstract"] = clean_scientific_text(str(rec["abstract"]).strip())
        rec.setdefault("data_origin", "verified_oa_sample")
        try:
            papers.append(PaperMetadata.model_validate(rec))
        except Exception as e:
            logger.debug(f"Skipping invalid verified sample record: {e}")
    return papers


# Verified CC-BY-4.0 sample papers (strictly real OA records from samples/test_abstracts.json;
# NEVER injected into live SemanticScholarClient.search_papers results).
VERIFIED_SAMPLE_PAPERS: List[PaperMetadata] = load_verified_sample_papers()

# Backward-compatible export alias for demo UI modules (strictly verified OA papers, zero fabrication).
OFFLINE_SAMPLE_PAPERS: List[PaperMetadata] = VERIFIED_SAMPLE_PAPERS


def get_offline_sample_papers(
    query: str = "",
    limit: int = 25,
    sort: str = "relevance",
    offset: int = 0,
) -> List[PaperMetadata]:
    """
    Rank and slice ONLY the verified CC-BY-4.0 sample papers loaded from
    ``samples/test_abstracts.json``.

    Never synthesizes fabricated papers or placeholder DOIs, and is NEVER called
    by ``SemanticScholarClient.search_papers``.
    """
    pool = [p.model_copy(deep=True) for p in VERIFIED_SAMPLE_PAPERS]
    safe_offset = max(0, int(offset or 0))
    safe_limit = max(0, int(limit or 0))
    if not pool or safe_limit <= 0 or safe_offset >= len(pool):
        return []

    if query and query.strip() and query != SemanticScholarClient.DEFAULT_QUERY:
        raw_terms = [t.lower().strip('"\'.,;()[]') for t in query.split() if len(t) > 1]
        scored = []
        for p in pool:
            title_l = (p.title or "").lower()
            abs_l = (p.abstract or "").lower()
            text = f"{title_l} {abs_l}"
            score = sum(2 if t in title_l else (1 if t in text else 0) for t in raw_terms)
            scored.append((score, p))
        scored.sort(key=lambda x: x[0], reverse=True)
        pool = [p for _, p in scored]

    if sort == "date":
        pool.sort(key=lambda p: p.year or 0, reverse=True)
    elif sort == "citations":
        pool.sort(key=lambda p: p.citation_count or 0, reverse=True)

    return pool[safe_offset : safe_offset + safe_limit]


def _build_openalex_year_filter(year: Optional[str]) -> Optional[str]:
    """Translate Semantic Scholar style year strings ('2023', '2020-2024', '2021-', '-2023') to OpenAlex filter syntax."""
    if not year or not str(year).strip():
        return None
    y_str = str(year).strip()
    m_single = re.fullmatch(r'(\d{4})', y_str)
    if m_single:
        return f"publication_year:{m_single.group(1)}"
    m_range = re.fullmatch(r'(\d{4})\s*-\s*(\d{4})', y_str)
    if m_range:
        start_y, end_y = int(m_range.group(1)), int(m_range.group(2))
        if start_y <= end_y:
            return f"publication_year:{start_y}-{end_y}"
        return f"publication_year:{end_y}-{start_y}"
    m_from = re.fullmatch(r'(\d{4})\s*-', y_str)
    if m_from:
        return f"publication_year:>{int(m_from.group(1)) - 1}"
    m_to = re.fullmatch(r'-\s*(\d{4})', y_str)
    if m_to:
        return f"publication_year:<{int(m_to.group(1)) + 1}"
    return None


def _is_safe_https_download_url(url: str) -> Tuple[bool, str]:
    """Validate that a PDF download URL uses HTTPS and does not point to loopback/private/link-local hosts."""
    if not url or not isinstance(url, str):
        return False, "Empty download URL"
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False, "Malformed URL"
    if parsed.scheme.lower() != "https":
        return False, f"Disallowed URL scheme '{parsed.scheme}'; only https:// is permitted"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "Missing hostname in URL"
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        return False, f"Disallowed local host '{host}'"
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            return False, f"Disallowed non-public IP '{host}'"
    except ValueError:
        pass
    return True, ""


def _coerce_non_negative_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        iv = int(val)
        return iv if iv >= 0 else None
    except (ValueError, TypeError):
        return None


class SemanticScholarClient:
    """
    Search client with primary support for Semantic Scholar and
    transparent fallback to OpenAlex when unauthenticated rate limits occur.

    Returns ONLY authentic API results plus explicit status/warning metadata
    (``last_search_status`` / ``last_search_warning``) when APIs fail or exhaust results.
    """

    SEMANTIC_SCHOLAR_BASE = "https://api.semanticscholar.org/graph/v1"
    OPENALEX_BASE = "https://api.openalex.org/works"
    EUROPEPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    DEFAULT_QUERY = '"zinc-ion battery" "electrolyte additive"'
    SEARCH_FIELDS = "paperId,title,abstract,authors,year,venue,externalIds,openAccessPdf,citationCount"

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout_seconds: int = 15,
        session: Optional[requests.Session] = None,
        mailto: Optional[str] = None,
        max_retries: int = 2,
        backoff_base: float = 0.5,
        epmc_max_papers: int = 10,
        epmc_total_budget_seconds: float = 10.0,
    ):
        self.api_key = api_key or os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
        self.timeout = timeout_seconds
        self.session = session or requests.Session()
        self.mailto = (
            mailto
            or os.environ.get("MAP_CONTACT_EMAIL")
            or os.environ.get("OPENALEX_MAILTO")
            or None
        )
        self.max_retries = max(0, int(max_retries))
        self.backoff_base = max(0.0, float(backoff_base))
        self.epmc_max_papers = max(0, int(epmc_max_papers))
        self.epmc_total_budget_seconds = max(0.5, float(epmc_total_budget_seconds))
        self.last_search_status: Dict[str, Any] = {
            "status": "idle",
            "sources_used": [],
            "warnings": [],
            "errors": {},
            "requested_limit": 0,
            "returned_count": 0,
        }
        self.last_search_warning: Optional[str] = None

    def _get_headers(self, include_api_key: bool = True) -> Dict[str, str]:
        if self.mailto:
            ua = f"Autonomous-MAP-DiscoveryEngine/1.0 (Zinc-Ion Battery SDL; mailto:{self.mailto})"
        else:
            ua = "Autonomous-MAP-DiscoveryEngine/1.0 (Zinc-Ion Battery SDL)"
        headers = {"User-Agent": ua}
        if include_api_key and self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    def _request_with_retry(
        self,
        url: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        stream: bool = False,
        retry_on_429: bool = True,
        max_retries: Optional[int] = None,
    ) -> requests.Response:
        """Execute a GET request on the shared session with bounded exponential backoff on transient failures."""
        retries = self.max_retries if max_retries is None else max(0, int(max_retries))
        req_timeout = self.timeout if timeout is None else timeout
        last_exc: Optional[Exception] = None

        for attempt in range(retries + 1):
            try:
                resp = self.session.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=req_timeout,
                    stream=stream,
                )
                status = getattr(resp, "status_code", 200)
                should_retry = (
                    status in _RETRYABLE_STATUS_CODES
                    and (status != 429 or retry_on_429)
                    and attempt < retries
                )
                if should_retry:
                    retry_after_hdr = (getattr(resp, "headers", None) or {}).get("Retry-After")
                    delay = self.backoff_base * (2 ** attempt)
                    if retry_after_hdr:
                        try:
                            delay = min(5.0, max(0.0, float(retry_after_hdr)))
                        except (ValueError, TypeError):
                            pass
                    if delay > 0:
                        time.sleep(delay)
                    continue
                return resp
            except requests.exceptions.RequestException as exc:
                last_exc = exc
                if attempt < retries:
                    delay = self.backoff_base * (2 ** attempt)
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise

        if last_exc is not None:
            raise last_exc
        raise requests.exceptions.RequestException(f"Request failed for {url}")

    def _fetch_europepmc_abstract(
        self,
        doi: str,
        timeout: Optional[float] = None,
    ) -> Optional[str]:
        """
        Lightweight fallback query to the Europe PMC REST API to recover full abstracts
        when a paper (especially RSC 10.1039/ DOIs) has a missing or short abstract (< 300 chars).
        Uses properly parameterized ``params=`` to safely encode special characters in DOIs.
        """
        if not doi or not str(doi).strip():
            return None
        clean_doi = re.sub(
            r'^https?://(?:dx\.)?doi\.org/',
            '',
            str(doi).strip(),
            flags=re.IGNORECASE,
        ).replace('"', '').strip()
        if not clean_doi:
            return None

        params = {
            "query": f'DOI:"{clean_doi}"',
            "resultType": "core",
            "format": "json",
        }
        try:
            response = self._request_with_retry(
                self.EUROPEPMC_SEARCH_URL,
                params=params,
                headers=self._get_headers(include_api_key=False),
                timeout=min(self.timeout, timeout if timeout is not None else 4.0),
                max_retries=1,
            )
            if getattr(response, "status_code", 0) == 200:
                data = response.json()
                if isinstance(data, dict):
                    results = data.get("resultList", {}).get("result", [])
                    if isinstance(results, list) and results:
                        for item in results:
                            if not isinstance(item, dict):
                                continue
                            abs_text = item.get("abstractText")
                            if abs_text and isinstance(abs_text, str):
                                stripped_html = re.sub(r'<[^>]+>', ' ', abs_text)
                                cleaned = clean_scientific_text(stripped_html)
                                if cleaned and cleaned.strip():
                                    return cleaned.strip()
        except Exception as e:
            logger.debug(f"Europe PMC abstract recovery skipped for DOI {clean_doi}: {e}")
        return None

    def _recover_short_abstracts_parallel(
        self,
        batch_papers: List[PaperMetadata],
        warnings_list: List[str],
    ) -> None:
        """
        Concurrently recover missing or short abstracts (< 300 chars) via Europe PMC,
        bounded by ``epmc_max_papers`` and a strict total wall-clock budget.
        """
        if self.epmc_max_papers <= 0:
            return

        targets: List[PaperMetadata] = []
        for p in batch_papers:
            curr_abs = (p.abstract or "").strip()
            if p.doi and len(curr_abs) < 300:
                targets.append(p)
                if len(targets) >= self.epmc_max_papers:
                    break

        if not targets:
            return

        deadline = time.monotonic() + self.epmc_total_budget_seconds
        max_workers = min(4, len(targets))
        per_req_timeout = min(self.timeout, max(1.0, self.epmc_total_budget_seconds / 2.0), 4.0)

        executor = ThreadPoolExecutor(max_workers=max_workers)
        try:
            future_to_paper = {
                executor.submit(self._fetch_europepmc_abstract, p.doi, per_req_timeout): p
                for p in targets
            }
            pending = set(future_to_paper.keys())
            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    for fut in pending:
                        fut.cancel()
                    warnings_list.append(
                        f"Europe PMC abstract recovery reached its {self.epmc_total_budget_seconds:.1f}s time budget; "
                        f"skipped {len(pending)} remaining abstract lookup(s)."
                    )
                    break
                done, pending = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
                if not done:
                    for fut in pending:
                        fut.cancel()
                    warnings_list.append(
                        f"Europe PMC abstract recovery reached its {self.epmc_total_budget_seconds:.1f}s time budget; "
                        f"skipped {len(pending)} remaining abstract lookup(s)."
                    )
                    break
                for fut in done:
                    p = future_to_paper[fut]
                    try:
                        recovered_abs = fut.result()
                        curr_abs = (p.abstract or "").strip()
                        if recovered_abs and len(recovered_abs) > len(curr_abs):
                            p.abstract = recovered_abs
                    except Exception as e:
                        logger.debug(f"Europe PMC worker error for {p.doi}: {e}")
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def search_papers(
        self,
        query: str = DEFAULT_QUERY,
        limit: int = 25,
        offset: int = 0,
        year: Optional[str] = None,
        sort: str = "relevance",
        batch_size: int = 25,
        pause_seconds: float = 0.3,
        batch_callback: Optional[Any] = None,
        exclude_dois: Optional[Any] = None,
        exclude_titles: Optional[Any] = None,
    ) -> List[PaperMetadata]:
        """
        Search for authentic academic papers matching the query string using polite micro-batches.
        Attempts Semantic Scholar first; if rate-limited (HTTP 429) or insufficient hits are
        returned, transparently supplements/falls back to OpenAlex.

        NEVER fabricates papers or injects offline sample records when APIs fail or exhaust
        results. Inspect ``self.last_search_status`` / ``self.last_search_warning`` for
        explicit diagnostics on errors or partial coverage.
        """
        safe_limit = max(0, int(limit or 0))
        safe_offset = max(0, int(offset or 0))
        safe_batch_size = max(1, int(batch_size or 25))

        warnings_list: List[str] = []
        errors_map: Dict[str, str] = {}
        sources_used: List[str] = []

        self.last_search_status = {
            "status": "ok",
            "sources_used": sources_used,
            "warnings": warnings_list,
            "errors": errors_map,
            "requested_limit": safe_limit,
            "returned_count": 0,
        }
        self.last_search_warning = None

        if safe_limit == 0:
            self.last_search_status["status"] = "empty"
            return []

        papers: List[PaperMetadata] = []
        seen_dois = {str(d).lower().strip() for d in (exclude_dois or []) if d}
        seen_titles = {
            re.sub(r'[^a-zA-Z0-9]', '', str(t).lower()) if not str(t).isalnum() else str(t).lower()
            for t in (exclude_titles or [])
            if t
        }

        num_batches = max(1, (safe_limit + safe_batch_size - 1) // safe_batch_size)
        next_oa_page_cursor = (safe_offset // safe_batch_size) + 1
        s2_succeeded_any = False
        oa_succeeded_any = False

        for b in range(1, num_batches + 1):
            batch_limit = min(safe_batch_size, safe_limit - len(papers))
            if batch_limit <= 0:
                break
            batch_offset = safe_offset + (b - 1) * safe_batch_size

            if b > 1 and pause_seconds > 0:
                time.sleep(pause_seconds)

            batch_papers: List[PaperMetadata] = []

            # 1. Try Semantic Scholar
            self._last_s2_error: Optional[str] = None
            s2_papers = self._search_semantic_scholar(
                query=query,
                limit=batch_limit,
                offset=batch_offset,
                year=year,
                sort=sort,
            )
            if self._last_s2_error:
                errors_map["semantic_scholar"] = self._last_s2_error
            else:
                s2_succeeded_any = True
                if s2_papers and "semantic_scholar" not in sources_used:
                    sources_used.append("semantic_scholar")

            for p in s2_papers:
                doi_k = (p.doi or "").lower().strip()
                title_k = re.sub(r'[^a-zA-Z0-9]', '', (p.title or "").lower())
                if doi_k and doi_k in seen_dois:
                    continue
                if title_k and title_k in seen_titles:
                    continue
                batch_papers.append(p)
                if doi_k:
                    seen_dois.add(doi_k)
                if title_k:
                    seen_titles.add(title_k)
                if len(batch_papers) >= batch_limit:
                    break

            # 2. If Semantic Scholar returned fewer unique unseen papers than batch_limit, supplement with OpenAlex
            if len(batch_papers) < batch_limit:
                remaining = batch_limit - len(batch_papers)
                oa_page = max((batch_offset // safe_batch_size) + 1, next_oa_page_cursor)
                logger.info(
                    f"Querying OpenAlex (batch {b}/{num_batches}, page {oa_page}, need {remaining} more)..."
                )
                self._last_oa_error: Optional[str] = None
                oa_papers = self._search_openalex(
                    query=query,
                    limit=max(remaining, batch_limit),
                    sort=sort,
                    page=oa_page,
                    year=year,
                )
                next_oa_page_cursor = oa_page + 1
                if self._last_oa_error:
                    errors_map["openalex"] = self._last_oa_error
                else:
                    oa_succeeded_any = True
                    if oa_papers and "openalex" not in sources_used:
                        sources_used.append("openalex")

                for op in oa_papers:
                    op_doi = (op.doi or "").lower().strip()
                    op_title = re.sub(r'[^a-zA-Z0-9]', '', (op.title or "").lower())
                    if op_doi and op_doi in seen_dois:
                        continue
                    if op_title and op_title in seen_titles:
                        continue
                    batch_papers.append(op)
                    if op_doi:
                        seen_dois.add(op_doi)
                    if op_title:
                        seen_titles.add(op_title)
                    if len(batch_papers) >= batch_limit:
                        break

                # 2a. Advance subsequent OpenAlex pages if dedup left open slots while live APIs have results
                extra_pages_tried = 0
                last_oa_had_results = len(oa_papers) > 0
                while (
                    len(batch_papers) < batch_limit
                    and (last_oa_had_results or len(s2_papers) > 0)
                    and extra_pages_tried < 4
                ):
                    if not last_oa_had_results and extra_pages_tried > 0:
                        break
                    extra_pages_tried += 1
                    extra_oa_papers = self._search_openalex(
                        query=query,
                        limit=50,
                        sort=sort,
                        page=next_oa_page_cursor,
                        year=year,
                    )
                    next_oa_page_cursor += 1
                    last_oa_had_results = len(extra_oa_papers) > 0
                    if not extra_oa_papers:
                        break
                    if "openalex" not in sources_used:
                        sources_used.append("openalex")
                    for op in extra_oa_papers:
                        op_doi = (op.doi or "").lower().strip()
                        op_title = re.sub(r'[^a-zA-Z0-9]', '', (op.title or "").lower())
                        if op_doi and op_doi in seen_dois:
                            continue
                        if op_title and op_title in seen_titles:
                            continue
                        batch_papers.append(op)
                        if op_doi:
                            seen_dois.add(op_doi)
                        if op_title:
                            seen_titles.add(op_title)
                        if len(batch_papers) >= batch_limit:
                            break

            # 2b. Recover missing or short abstracts (< 300 chars) via bounded parallel Europe PMC calls
            self._recover_short_abstracts_parallel(batch_papers, warnings_list)

            # Note: titles and abstracts are already cleaned ONCE at parse/recovery time (A3-07).
            for p in batch_papers:
                papers.append(p)
                if len(papers) >= safe_limit:
                    break

            if batch_callback is not None:
                try:
                    batch_callback(b, num_batches, batch_papers, papers)
                except Exception as cb_err:
                    logger.debug(f"batch_callback exception: {cb_err}")

            if len(papers) >= safe_limit:
                break
            # Stop paging early if both APIs returned zero new results in this batch
            if not batch_papers:
                break

        result = papers[:safe_limit]
        self.last_search_status["returned_count"] = len(result)

        if errors_map:
            if not result and not s2_succeeded_any and not oa_succeeded_any:
                self.last_search_status["status"] = "error"
                warnings_list.append(
                    "All live literature APIs failed ("
                    + "; ".join(f"{k}: {v}" for k, v in errors_map.items())
                    + "). Returned 0 papers (no fabricated offline papers injected)."
                )
            elif len(result) < safe_limit:
                self.last_search_status["status"] = "partial"
                warnings_list.append(
                    f"Returned {len(result)}/{safe_limit} authentic papers; upstream error(s): "
                    + "; ".join(f"{k}: {v}" for k, v in errors_map.items())
                )
        elif not result:
            self.last_search_status["status"] = "empty"
            warnings_list.append(
                f"Live literature APIs returned 0 matching papers for query '{query}'."
            )
        elif len(result) < safe_limit:
            self.last_search_status["status"] = "partial"
            warnings_list.append(
                f"Live literature APIs exhausted available unseen results ({len(result)}/{safe_limit} returned)."
            )
        else:
            self.last_search_status["status"] = "ok"

        self.last_search_warning = " | ".join(warnings_list) if warnings_list else None
        return result

    def _search_semantic_scholar(
        self,
        query: str,
        limit: int,
        offset: int,
        year: Optional[str],
        sort: str = "relevance",
    ) -> List[PaperMetadata]:
        url = f"{self.SEMANTIC_SCHOLAR_BASE}/paper/search"
        params: Dict[str, Any] = {
            "query": query,
            "limit": min(max(1, limit), 100),
            "offset": max(0, offset),
            "fields": self.SEARCH_FIELDS,
        }
        if year:
            params["year"] = year
        if sort == "date":
            params["sort"] = "publicationDate:desc"
        elif sort == "citations":
            params["sort"] = "citationCount:desc"

        try:
            response = self._request_with_retry(
                url,
                params=params,
                headers=self._get_headers(include_api_key=True),
                timeout=self.timeout,
                # On unauthenticated 429, fall back immediately to OpenAlex rather than stalling
                retry_on_429=bool(self.api_key),
            )
            status = getattr(response, "status_code", 200)
            if status >= 400:
                self._last_s2_error = f"HTTP {status}"
                logger.warning(f"Semantic Scholar API HTTP {status}: rate limited or unavailable.")
                return []
            response.raise_for_status()
            data = response.json()
            return self._parse_semantic_scholar_response(data)

        except requests.exceptions.HTTPError as http_err:
            status = http_err.response.status_code if http_err.response is not None else "Unknown"
            self._last_s2_error = f"HTTP {status}"
            logger.warning(f"Semantic Scholar API HTTP {status}: rate limited or unavailable.")
            return []
        except requests.exceptions.RequestException as req_err:
            self._last_s2_error = str(req_err)
            logger.warning(f"Semantic Scholar network request failed: {req_err}")
            return []
        except Exception as e:
            self._last_s2_error = str(e)
            logger.error(f"Unexpected error querying Semantic Scholar: {e}")
            return []

    def _search_openalex(
        self,
        query: str,
        limit: int,
        sort: str = "relevance",
        page: int = 1,
        year: Optional[str] = None,
    ) -> List[PaperMetadata]:
        """Query OpenAlex works API as a primary/fallback open-access academic search engine."""
        openalex_sort = "relevance_score:desc"
        if sort == "date":
            openalex_sort = "publication_date:desc"
        elif sort == "citations":
            openalex_sort = "cited_by_count:desc"

        year_filter = _build_openalex_year_filter(year)
        filters = ["has_abstract:true"]
        if year_filter:
            filters.append(year_filter)

        params: Dict[str, Any] = {
            "search": query,
            "filter": ",".join(filters),
            "per_page": min(max(1, limit), 50),
            "page": max(1, page),
            "sort": openalex_sort,
        }
        if self.mailto:
            params["mailto"] = self.mailto

        headers = self._get_headers(include_api_key=False)
        try:
            response = self._request_with_retry(
                self.OPENALEX_BASE,
                params=params,
                headers=headers,
                timeout=self.timeout,
                retry_on_429=True,
            )
            status = getattr(response, "status_code", 200)
            if status >= 400:
                self._last_oa_error = f"HTTP {status}"
                logger.warning(f"OpenAlex API HTTP {status}")
                return []
            response.raise_for_status()
            data = response.json()
            results = self._parse_openalex_response(data)
            if results:
                return results

            # If no results with has_abstract:true, retry WITHOUT has_abstract while preserving sort & year filter
            params_no_filter: Dict[str, Any] = {
                "search": query,
                "per_page": min(max(1, limit), 50),
                "page": max(1, page),
                "sort": openalex_sort,
            }
            if year_filter:
                params_no_filter["filter"] = year_filter
            if self.mailto:
                params_no_filter["mailto"] = self.mailto

            fallback_resp = self._request_with_retry(
                self.OPENALEX_BASE,
                params=params_no_filter,
                headers=headers,
                timeout=self.timeout,
                retry_on_429=True,
            )
            fb_status = getattr(fallback_resp, "status_code", 200)
            if fb_status >= 400:
                self._last_oa_error = f"HTTP {fb_status}"
                return []
            fallback_resp.raise_for_status()
            return self._parse_openalex_response(fallback_resp.json())
        except Exception as e:
            self._last_oa_error = str(e)
            logger.warning(f"OpenAlex search failed: {e}")
            return []

    def _parse_semantic_scholar_response(self, response_data: Dict[str, Any]) -> List[PaperMetadata]:
        if not isinstance(response_data, dict):
            return []
        items = response_data.get("data") or []
        if not isinstance(items, list) or not items:
            return []

        results: List[PaperMetadata] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            paper_id = item.get("paperId")
            title = item.get("title")
            if not paper_id or not title:
                continue

            authors_data = item.get("authors") or []
            authors = [
                a.get("name")
                for a in authors_data
                if isinstance(a, dict) and a.get("name")
            ]

            external_ids = item.get("externalIds") or {}
            doi = external_ids.get("DOI") if isinstance(external_ids, dict) else None

            oa_data = item.get("openAccessPdf") or {}
            pdf_url = oa_data.get("url") if isinstance(oa_data, dict) else None

            raw_abstract = item.get("abstract")
            clean_abs = clean_scientific_text(raw_abstract) if raw_abstract else None

            paper = PaperMetadata(
                paper_id=str(paper_id),
                title=clean_scientific_text(str(title).strip()) or str(title).strip(),
                authors=authors,
                year=_coerce_non_negative_int(item.get("year")),
                venue=item.get("venue"),
                doi=doi,
                open_access_pdf_url=pdf_url,
                abstract=clean_abs,
                citation_count=_coerce_non_negative_int(item.get("citationCount")),
                data_origin="semantic_scholar",
            )
            results.append(paper)

        return results

    def _parse_openalex_response(self, response_data: Dict[str, Any]) -> List[PaperMetadata]:
        if not isinstance(response_data, dict):
            return []
        items = response_data.get("results") or []
        if not isinstance(items, list) or not items:
            return []

        results: List[PaperMetadata] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_id = item.get("id") or ""
            paper_id = str(raw_id).replace("https://openalex.org/", "").strip()
            title = item.get("title")
            if not paper_id or not title:
                continue

            authorships = item.get("authorships") or []
            authors = [
                a.get("author", {}).get("display_name")
                for a in authorships
                if isinstance(a, dict)
                and isinstance(a.get("author"), dict)
                and a["author"].get("display_name")
            ]

            doi = item.get("doi")
            if isinstance(doi, str):
                doi = re.sub(r'^https?://(?:dx\.)?doi\.org/', '', doi.strip(), flags=re.IGNORECASE) or None
            else:
                doi = None

            oa = item.get("open_access") or {}
            primary_loc = item.get("primary_location") or {}
            best_oa = item.get("best_oa_location") or {}
            pdf_url = (
                (oa.get("oa_url") if isinstance(oa, dict) else None)
                or (primary_loc.get("pdf_url") if isinstance(primary_loc, dict) else None)
                or (best_oa.get("pdf_url") if isinstance(best_oa, dict) else None)
            )
            license_id = (
                (primary_loc.get("license") if isinstance(primary_loc, dict) else None)
                or (best_oa.get("license") if isinstance(best_oa, dict) else None)
            )

            # Reconstruct abstract from inverted index if present
            abstract = None
            inv = item.get("abstract_inverted_index")
            if isinstance(inv, dict) and inv:
                wp = [
                    (pos, w)
                    for w, poss in inv.items()
                    if isinstance(poss, list)
                    for pos in poss
                ]
                if wp:
                    wp.sort(key=lambda x: x[0])
                    abstract = clean_scientific_text(" ".join(str(w) for _, w in wp))

            source_data = (
                (primary_loc.get("source") or {})
                if isinstance(primary_loc, dict)
                else {}
            )
            venue = source_data.get("display_name") if isinstance(source_data, dict) else None

            paper = PaperMetadata(
                paper_id=paper_id,
                title=clean_scientific_text(str(title).strip()) or str(title).strip(),
                authors=authors,
                year=_coerce_non_negative_int(item.get("publication_year")),
                venue=venue,
                doi=doi,
                open_access_pdf_url=pdf_url,
                abstract=abstract,
                citation_count=_coerce_non_negative_int(item.get("cited_by_count")),
                license=str(license_id) if license_id else None,
                data_origin="openalex",
            )
            results.append(paper)

        return results

    def download_open_access_pdf(
        self,
        paper: PaperMetadata,
        output_path: str,
        max_bytes: int = _DEFAULT_MAX_PDF_BYTES,
    ) -> bool:
        """
        Safely download an open-access PDF from an HTTPS URL, validating:
        - ``https://`` scheme and non-private/non-loopback host (initial & redirected URL)
        - Non-HTML content type and ``%PDF-`` magic header
        - Strict maximum byte cap (default 25 MB)
        - Atomic destination write (never leaves corrupt HTML/partial files at ``output_path``)
        """
        url = (paper.open_access_pdf_url or "").strip() if paper else ""
        if not url:
            logger.warning(f"No open access PDF URL for paper: {getattr(paper, 'title', 'Unknown')}")
            return False

        ok_url, reason = _is_safe_https_download_url(url)
        if not ok_url:
            logger.warning(f"Rejected PDF download URL '{url}': {reason}")
            return False

        max_cap = max(1024, int(max_bytes))
        tmp_path: Optional[str] = None
        try:
            response = self._request_with_retry(
                url,
                headers=self._get_headers(include_api_key=False),
                timeout=max(self.timeout, 30),
                stream=True,
                max_retries=1,
            )
            response.raise_for_status()

            final_url = getattr(response, "url", None)
            if isinstance(final_url, str) and final_url.strip():
                ok_final, final_reason = _is_safe_https_download_url(final_url)
                if not ok_final:
                    logger.warning(f"Rejected redirected PDF URL '{final_url}': {final_reason}")
                    return False

            resp_headers = getattr(response, "headers", None) or {}
            content_type = str(resp_headers.get("Content-Type") or "").lower()
            if any(bad in content_type for bad in ("text/html", "application/xhtml+xml")):
                logger.warning(f"Rejected non-PDF Content-Type '{content_type}' from {url}")
                return False

            content_length = resp_headers.get("Content-Length")
            if content_length is not None:
                try:
                    if int(content_length) > max_cap:
                        logger.warning(
                            f"Rejected PDF download exceeding max size ({content_length} > {max_cap} bytes): {url}"
                        )
                        return False
                except (ValueError, TypeError):
                    pass

            out_parent = os.path.dirname(os.path.abspath(output_path)) or "."
            os.makedirs(out_parent, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=".dl_pdf_", suffix=".tmp", dir=out_parent)
            total_bytes = 0
            header_buf = bytearray()
            header_checked = False

            with os.fdopen(fd, "wb") as tmp_file:
                for chunk in response.iter_content(chunk_size=8192):
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > max_cap:
                        logger.warning(
                            f"Aborted PDF download exceeding {max_cap} bytes from {url}"
                        )
                        tmp_file.close()
                        os.unlink(tmp_path)
                        tmp_path = None
                        return False
                    if not header_checked:
                        header_buf.extend(chunk)
                        if len(header_buf) >= 5:
                            if not bytes(header_buf[:5]).startswith(b"%PDF-"):
                                logger.warning(
                                    f"Rejected non-PDF payload (missing %PDF- magic header) from {url}"
                                )
                                tmp_file.close()
                                os.unlink(tmp_path)
                                tmp_path = None
                                return False
                            header_checked = True
                    tmp_file.write(chunk)

            if not header_checked:
                # Stream shorter than 5 bytes or empty
                if not bytes(header_buf).startswith(b"%PDF-"):
                    logger.warning(f"Rejected empty/invalid PDF payload from {url}")
                    if tmp_path and os.path.exists(tmp_path):
                        os.unlink(tmp_path)
                    tmp_path = None
                    return False

            os.replace(tmp_path, output_path)
            tmp_path = None
            logger.info(f"Downloaded verified PDF ({total_bytes} bytes) to {output_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to download PDF from {url}: {e}")
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            return False


# Alias for backward compatibility
PaperSearchService = SemanticScholarClient
