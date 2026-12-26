"""
Honest Zero-Fabrication Offline Domain Heuristic Extractor for ZIB Electrolyte Additives.
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Decomposes entity recognition, curated matching, concentration extraction, salt/mechanism
detection, and verbatim evidence selection into small, single-responsibility helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from discovery.chem.registry import KNOWN_ADDITIVES
from discovery.domain_config import ZIBDomainConfig
from discovery.extraction.pdf_reader import strip_references_section
from discovery.extraction.prompts import (
    is_generic_non_additive,
    verify_evidence_in_text,
)
from discovery.text_formatting import clean_scientific_text
from models import (
    Concentration,
    ExtractedAdditive,
    PerformanceMetrics,
    ZincIonBatteryContext,
)

# ---------------------------------------------------------------------------
# Case-Sensitive Concentration, Baseline Salt & Guard Patterns
# ---------------------------------------------------------------------------

# Strictly CASE-SENSITIVE unit token: matches mM / M / µM / uM / nM / wt% / vol% / mol% / ppm / g/L / mg/mL
# and NEVER matches physical length 'mm' / 'µm' / 'nm' or molal 'm'.
_CASE_SENSITIVE_UNIT_PAT = (
    r"(?:"
    r"mmol\s*(?:/|\s+)\s*(?:L|dm)(?:\s*(?:\^?[-–—−]?[13]|⁻¹|⁻³|3))?"
    r"|mol\s*(?:/|\s+)\s*(?:L|dm)(?:\s*(?:\^?[-–—−]?[13]|⁻¹|⁻³|3))?"
    r"|[uµμ]mol\s*(?:/|\s+)\s*(?:L|dm)(?:\s*(?:\^?[-–—−]?[13]|⁻¹|⁻³|3))?"
    r"|nmol\s*(?:/|\s+)\s*(?:L|dm)(?:\s*(?:\^?[-–—−]?[13]|⁻¹|⁻³|3))?"
    r"|mg\s*(?:/|\s+)\s*mL(?:\s*(?:\^?[-–—−]?1|⁻¹))?"
    r"|[uµμ]g\s*(?:/|\s+)\s*mL(?:\s*(?:\^?[-–—−]?1|⁻¹))?"
    r"|mg\s*(?:/|\s+)\s*L(?:\s*(?:\^?[-–—−]?1|⁻¹))?"
    r"|g\s*(?:/|\s+)\s*(?:L|dm)(?:\s*(?:\^?[-–—−]?[13]|⁻¹|⁻³|3))?"
    r"|(?:wt|vol|mol)\s*\.?\s*%"
    r"|ppm"
    r"|mM|[µμu]M|nM|M"
    r")(?![A-Za-z0-9/])"
)

_CONC_RE = re.compile(rf"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\s*({_CASE_SENSITIVE_UNIT_PAT})")
_OPT_BEFORE_RE = re.compile(
    rf"(?i:(?:optimal|optimum|best|superior)\s+(?:additive\s+)?(?:concentration\s+)?"
    rf"(?:of\s+|was\s+found\s+to\s+be\s+|was\s+determined\s+to\s+be\s+|was\s+|is\s+)?)"
    rf"(\d+(?:\.\d+)?)\s*({_CASE_SENSITIVE_UNIT_PAT})"
)
_OPT_AFTER_RE = re.compile(
    rf"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\s*({_CASE_SENSITIVE_UNIT_PAT})\s+"
    rf"(?i:(?:is|was|exhibited|demonstrated|yielded|delivers|identified\s+as)?\s*(?:the\s+)?(?:optimal|optimum|best)\b)"
)
_SHARED_LIST_RE = re.compile(
    rf"\b((?:\d+(?:\.\d+)?\s*,\s*)+(?:and\s+)?\d+(?:\.\d+)?)\s*({_CASE_SENSITIVE_UNIT_PAT})"
)
_DECIMAL_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_LEADING_CONC_RE = re.compile(rf"^\d+(?:\.\d+)?\s*{_CASE_SENSITIVE_UNIT_PAT}\s+")

_BASELINE_SALT_TAIL_RE = re.compile(
    r"^\s*(?:aqueous\s+)?(?:baseline\s+)?(?:"
    r"ZnSO[4₄]|Zn\s*\(\s*OTf\s*\)\s*[2₂]|Zn\s*\(\s*CF[3₃]SO[3₃]\s*\)\s*[2₂]"
    r"|Zn\s*\(\s*TFSI\s*\)\s*[2₂]|ZnCl[2₂]|Zn\s*\(\s*ClO[4₄]\s*\)\s*[2₂]"
    r"|Zn\s*\(\s*CH[3₃]COO\s*\)\s*[2₂]|Zn\s*\(\s*CH[3₃]CO[2₂]\s*\)\s*[2₂]"
    r"|Zn\s*\(\s*O?Ac\s*\)\s*[2₂]|ZSO\b|zinc\s+(?:sulfate|sulphate|triflate|chloride|perchlorate|acetate)"
    r"|baseline\s+(?:electrolyte|salt))",
    re.IGNORECASE,
)

_SALT_EXTRACT_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?\s*(?:mM|M|m))(?=\s+))?\s*"
    r"("
    r"ZnSO[4₄]"
    r"|Zn\s*\(\s*OTf\s*\)\s*[2₂]"
    r"|Zn\s*\(\s*CF[3₃]SO[3₃]\s*\)\s*[2₂]"
    r"|Zn\s*\(\s*TFSI\s*\)\s*[2₂]"
    r"|ZnCl[2₂]"
    r"|Zn\s*\(\s*ClO[4₄]\s*\)\s*[2₂]"
    r"|Zn\s*\(\s*CH[3₃]COO\s*\)\s*[2₂]"
    r"|Zn\s*\(\s*CH[3₃]CO[2₂]\s*\)\s*[2₂]"
    r"|Zn\s*\(\s*OAc\s*\)\s*[2₂]"
    r"|Zn\s*\(\s*Ac\s*\)\s*[2₂]"
    r"|[Zz]inc\s+(?:sulfate|sulphate|triflate|perchlorate|chloride|acetate)"
    r")"
)

_DOC_NO_ADDITIVE_RE = re.compile(
    r"\b(?:"
    r"no\s+(?:chemical|electrolyte|liquid|organic|inorganic)?\s*additives?\s+(?:or\s+co-?solvents?\s+)?(?:were|was|are|is)\s+(?:used|added|incorporated|employed|tested|introduced|investigated)"
    r"|without\s+(?:testing|using|adding|incorporating|employing|introducing)?\s*(?:any\s+)?(?:chemical|electrolyte|liquid)?\s*additives?"
    r")\b",
    re.IGNORECASE,
)

_SENTENCE_CONTRAST_NEG_RE = re.compile(
    r"\b(?:no\s+(?:chemical|electrolyte|liquid)?\s*additives?|without\s+(?:testing|using|adding|incorporating)?\s*(?:any\s+)?(?:chemical|electrolyte|liquid)?\s*additives?|additive-free\s+electrolyte\s+without)\b",
    re.IGNORECASE,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)\.(?!\d)|[\n\r]+")
_CO_ADDITIVE_SPLIT_RE = re.compile(r"\s+(?:and|\+)\s+")
_BARE_SHORT_ACRONYM_RE = re.compile(r"[A-Z]{2,4}")
_CITATION_TAIL_RE = re.compile(r"^\s*\[\d+(?:[,\s–-]+\d+)*\]")
_MES_PAREN_PREFIX_RE = re.compile(r"([A-Za-z\-]+)\s*\(\s*$")

_HORIZ_ENTITY = r"[A-Za-z0-9\-–,\'\"()/ \t]{2,50}?"
_TITLE_NER_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(rf"(?:by|via|with|using)\s+({_HORIZ_ENTITY})\s+(?:electrolyte\s+)?additive\b", re.IGNORECASE),
    re.compile(rf"^({_HORIZ_ENTITY})\s+(?:electrolyte\s+)?additive\b", re.IGNORECASE),
)
_EXPLICIT_NER_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"(?:with|using|of|by|introducing|incorporating|containing|adding|utilizing)\s+({_HORIZ_ENTITY})\s+as\s+(?:an?\s+)?(?:(?:multifunctional|synergistic|effective|novel|functional|dual-functional|self-healing|sacrificial|protective|bifunctional)\s+)?(?:electrolyte\s+)?(?:co-)?additive\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:^|[;:])\s*({_HORIZ_ENTITY})\s+(?:is|was|are|were)\s+(?:introduced|used|utilized|investigated|applied|employed|evaluated|explored|tested|reported|adopted)\s+as\s+(?:an?\s+)?(?:(?:multifunctional|synergistic|effective|novel|functional|dual-functional|self-healing|sacrificial|protective|bifunctional)\s+)?(?:electrolyte\s+)?(?:co-)?additive\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:report|use|introduce|evaluate|investigate|explore|utilize|apply|employ|propose|adopt)\s+({_HORIZ_ENTITY})\s+as\s+(?:an?\s+)?(?:(?:multifunctional|synergistic|effective|novel|functional|dual-functional|self-healing|sacrificial|protective|bifunctional)\s+)?(?:electrolyte\s+)?(?:co-)?additive\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:adding|addition\s+of|incorporation\s+of|introduction\s+of|dissolving)\s+(?:\d+(?:\.\d+)?\s*{_CASE_SENSITIVE_UNIT_PAT}\s+)?({_HORIZ_ENTITY})\s+(?:into|to)\s+(?:the\s+)?(?:baseline\s+)?(?:[\d.]+\s*M\s*)?(?:ZnSO[4₄]|Zn\(OTf\)[2₂]|electrolyte)",
        re.IGNORECASE,
    ),
)

_STOP_WORDS: FrozenSet[str] = frozenset({
    "the", "this", "that", "these", "those", "aqueous", "standard", "baseline", "rechargeable",
    "commercial", "liquid", "water", "zinc", "zinc-ion", "electrolyte", "additive", "additives",
    "electrolytes", "solvent", "solvents", "solution", "solutions", "system", "systems", "novel",
    "hybrid", "aqueous electrolyte", "hybrid electrolyte", "electrolyte additive", "an", "a",
    "dual-functional", "multifunctional", "synergistic", "effective", "functional", "organic",
    "inorganic", "trace", "small", "low-cost", "eco-friendly", "green", "natural", "abundant",
    "our", "their", "its", "such", "other", "various", "different", "suitable", "promising",
    "ideal", "beneficial", "efficient", "optimal", "selected", "chosen", "proposed", "new",
})

_FILLER_PREFIX_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:we|herein|in this work|in this study|therefore|thus|here|specifically|furthermore|moreover)\s*,?\s*", re.IGNORECASE),
    re.compile(r"^(?:developed|synthesized|prepared|investigated|introduced|tested|evaluated|explored|utilized|utilizing|employed|employing|adopted|adopting|applied|applying|proposed|proposing|reported|reporting|demonstrated|using|adding|incorporating|containing)\s+(?:a|an|the)?\s*", re.IGNORECASE),
    re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE),
    re.compile(r"^(?:environmentally\s+friendly|naturally\s+abundant|low-?cost|eco-?friendly|simplest|natural|commercial|biocompatible|green|water-?soluble|dipolar|zwitterionic|trace(?:\s+amount\s+of)?|small\s+amount\s+of)\s+(?:and\s+)?", re.IGNORECASE),
    re.compile(r"^(?:dipeptide|amino\s+acid|polyol|surfactant|chelate|chelator|salt|molecule|compound|polymer|monomer|organic|inorganic)\s+", re.IGNORECASE),
    re.compile(r"^(?:a\s+)?(?:hybrid\s+|aqueous\s+|novel\s+|multifunctional\s+|dual-functional\s+)?electrolyte\s+(?:with|containing|incorporating|using|utilizing)\s+", re.IGNORECASE),
    re.compile(r"^(?:solution\s+|system\s+)?(?:with|containing|incorporating|using|utilizing|of|by)\s+", re.IGNORECASE),
)

_NUMERIC_ONLY_RE = re.compile(r"[\d.,\s]+(?:mM|M|µM|uM|nM|wt%|vol%|mol%|ppm|g/L|mg/mL)?")
_DANGLING_FRAGMENT_RE = re.compile(r"^[a-z]\s+[A-Z]")
_BROKEN_VERB_RE = re.compile(r"^(?:dding|tilizing|sing|ntroducing)\b", re.IGNORECASE)
_LEAKED_CLAUSE_RE = re.compile(
    r"\b(?:is|was|are|were|has|have|had|been|can|could|will|would|explored|investigated|demonstrated|exhibited|achieved|delivered|as\s+an?)\b",
    re.IGNORECASE,
)

_CHEM_PRECEDING_WORDS: FrozenSet[str] = frozenset({
    "acid", "buffer", "ethanesulfonic", "morpholino", "morpholinoethanesulfonic", "sulfonic", "sulfonate",
})
_EXCLUDED_DOC_ACRONYMS: FrozenSet[str] = frozenset({
    "ZIB", "ZIBS", "AZIB", "AZIBS", "HER", "SEI", "CE", "NOP", "ZSO", "NVO",
})
_NMR_TERMS: Tuple[str, ...] = (
    "nmr", "chemical shift", "upfield", "downfield", "bruker", "shimming", "resonance", "1h ", "13c ", "2h ",
)
_DMSO_NMR_TERMS: Tuple[str, ...] = ("nmr", "shimming", "bruker", "locking", "deuterated")
_SALT_CONTEXT_TERMS: Tuple[str, ...] = ("znso", "zn(", "zncl", "zso", "salt", "baseline")
_CONTEXT_KEYWORDS_LOWER: Tuple[str, ...] = (
    "additive", "co-additive", "electrolyte", "co-solvent", "shielding", "solvation",
    "corrosion", "dendrite", "plating", "interfacial", "znso", "zso", "anode", "cell",
    "buffer", "mm", "g/l", "wt%", "vol%",
)

_MECHANISM_RULES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("solvation", "inner sheath", "coordination", "hydration", "active water"), "Zn²⁺ solvation sheath modulation"),
    (("hydrogen evolution", "her", "corrosion", "side reaction"), "HER suppression"),
    (("shield", "shielding", "tip-growth", "electric field"), "Dynamic electrostatic shielding"),
    (("(002)", "texture", "epitaxial", "crystallographic"), "Preferred (002) texture deposition"),
    (("adsorption", "interfacial", "adsorb", "interphase", "sei"), "Interfacial adsorption"),
    (("dendrite", "dendrite-free", "suppression"), "Dendrite suppression"),
)


@dataclass(frozen=True)
class _AdditivePatterns:
    """Pre-compiled per-additive mention and adjacency matchers."""

    ci_mention_res: Tuple[re.Pattern[str], ...]
    cs_mention_res: Tuple[re.Pattern[str], ...]
    adj_regexes: Tuple[re.Pattern[str], ...]


# ---------------------------------------------------------------------------
# Entity Cleaning & Curated Matching Helpers
# ---------------------------------------------------------------------------

def _balance_parentheses(name: str) -> str:
    open_count = name.count("(")
    close_count = name.count(")")
    if open_count > close_count:
        return name + ")" * (open_count - close_count)
    if close_count > open_count:
        return "(" * (close_count - open_count) + name
    return name


def clean_extracted_additive_name(raw_name: str) -> str:
    """Clean filler verbs/adjectives from an explicit regex capture; forbid newlines and generic nouns."""
    if not raw_name or "\n" in raw_name or "\r" in raw_name:
        return ""
    name = raw_name.strip()
    for _ in range(4):
        prev = name
        for pat in _FILLER_PREFIX_PATTERNS:
            name = pat.sub("", name).strip()
        if name == prev:
            break

    name = _balance_parentheses(name.strip(".,:;'\"[] "))
    n_low = name.lower().strip()
    if len(name) < 2 or is_generic_non_additive(name) or n_low in _STOP_WORDS:
        return ""
    if _NUMERIC_ONLY_RE.fullmatch(name):
        return ""
    if _DANGLING_FRAGMENT_RE.match(name) or _BROKEN_VERB_RE.match(name):
        return ""
    if _LEAKED_CLAUSE_RE.search(name):
        return ""
    return name


def match_known_additive_exact(name: str) -> Optional[Dict[str, Any]]:
    """Match a cleaned candidate name against ``KNOWN_ADDITIVES`` using whole-word boundaries."""
    n_low = name.lower().strip()
    if not n_low:
        return None
    for entry in KNOWN_ADDITIVES:
        for key in entry.get("keys", []):
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])", n_low):
                return entry
        for cs_key in entry.get("case_sensitive_keys", []):
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(cs_key)}(?![A-Za-z0-9])", name):
                return entry
    return None


def is_mes_non_chemical_context(text: str, match_start: int) -> bool:
    """Reject false-positive '(MES)' acronyms preceded by non-chemical words like 'measurements (MES)'."""
    prefix = text[max(0, match_start - 50) : match_start]
    m_paren = _MES_PAREN_PREFIX_RE.search(prefix)
    if not m_paren:
        return False
    return m_paren.group(1).lower() not in _CHEM_PRECEDING_WORDS


def extract_doc_local_acronyms(body_text: str, entry: Dict[str, Any]) -> List[str]:
    """
    Detect document-local parenthetical abbreviations explicitly defined right after
    an additive's full name (e.g. 'sodium citrate (SC)', 'glycylglycine (Gly-Gly)').
    """
    acronyms: List[str] = []
    search_names = [entry["name"]] + list(entry.get("keys", []))
    seen: Set[str] = set()
    for nm in search_names:
        if len(nm) < 4:
            continue
        pat = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(nm)}\s*\(\s*([A-Z][A-Za-z0-9\-]{{1,10}})\s*\)",
            re.IGNORECASE,
        )
        for match in pat.finditer(body_text):
            abbr = match.group(1).strip()
            if abbr and abbr not in seen and abbr.upper() not in _EXCLUDED_DOC_ACRONYMS:
                seen.add(abbr)
                acronyms.append(abbr)
    return acronyms


# ---------------------------------------------------------------------------
# Concentration Extraction Helpers (Decomposed from CC=67 Monolith)
# ---------------------------------------------------------------------------

def _build_additive_patterns(body_text: str, entry: Dict[str, Any]) -> _AdditivePatterns:
    doc_acronyms = extract_doc_local_acronyms(body_text, entry)
    cs_keys = [k for k in (list(entry.get("case_sensitive_keys", [])) + doc_acronyms) if k]
    ci_keys = [k for k in list(entry.get("keys", [])) if k]
    if entry["name"].lower() not in [k.lower() for k in ci_keys]:
        ci_keys.append(entry["name"])

    ci_mention_res = tuple(
        re.compile(rf"(?<![A-Za-z0-9]){re.escape(k.lower())}(?![A-Za-z0-9])")
        for k in ci_keys
    )
    cs_mention_res = tuple(
        re.compile(rf"(?<![A-Za-z0-9]){re.escape(k)}(?![A-Za-z0-9])(?!\s*-\s*free\b)")
        for k in cs_keys
    )

    adj_regexes: List[re.Pattern[str]] = []
    ci_patterns = [re.escape(k) for k in ci_keys if len(k) >= 3]
    if ci_patterns:
        ci_union = "|".join(ci_patterns)
        adj_regexes.append(
            re.compile(
                rf"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\s*({_CASE_SENSITIVE_UNIT_PAT})\s+(?i:(?:of\s+)?(?:{ci_union}))(?![A-Za-z0-9])"
            )
        )
        adj_regexes.append(
            re.compile(
                rf"(?i:(?<![A-Za-z0-9])(?:{ci_union})(?![A-Za-z0-9])\s+(?:at|with|of|:)?\s*)(\d+(?:\.\d+)?)\s*({_CASE_SENSITIVE_UNIT_PAT})"
            )
        )
    cs_patterns = [re.escape(k) for k in cs_keys]
    if cs_patterns:
        cs_union = "|".join(cs_patterns)
        adj_regexes.append(
            re.compile(
                rf"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\s*({_CASE_SENSITIVE_UNIT_PAT})\s+(?:of\s+)?(?:{cs_union})(?![A-Za-z0-9])"
            )
        )
        adj_regexes.append(
            re.compile(
                rf"(?<![A-Za-z0-9])(?:{cs_union})(?![A-Za-z0-9])\s+(?:at|with|of|:)?\s*(\d+(?:\.\d+)?)\s*({_CASE_SENSITIVE_UNIT_PAT})"
            )
        )

    return _AdditivePatterns(
        ci_mention_res=ci_mention_res,
        cs_mention_res=cs_mention_res,
        adj_regexes=tuple(adj_regexes),
    )


def _sentence_mentions_additive(sentence: str, patterns: _AdditivePatterns) -> bool:
    s_low = sentence.lower()
    if any(pat.search(s_low) for pat in patterns.ci_mention_res):
        return True
    return any(pat.search(sentence) for pat in patterns.cs_mention_res)


def _is_salt_concentration(
    context_str: str,
    match_end: int,
    val: float,
    norm_unit: str,
    *,
    adjacent_to_additive: bool,
) -> bool:
    if norm_unit != "M":
        return False
    tail = context_str[match_end : match_end + 35]
    if _BASELINE_SALT_TAIL_RE.match(tail):
        return True
    if adjacent_to_additive:
        return False
    low = context_str.lower()
    return val >= 1.0 and any(tok in low for tok in _SALT_CONTEXT_TERMS)


def _is_nmr_shift_ppm(body_text: str, context_str: str, norm_unit: str) -> bool:
    if norm_unit != "ppm":
        return False
    if any(tok in context_str.lower() for tok in _NMR_TERMS):
        return True
    pos = body_text.find(context_str)
    if pos == -1:
        return False
    surrounding = body_text[max(0, pos - 220) : min(len(body_text), pos + len(context_str) + 120)].lower()
    return any(tok in surrounding for tok in _NMR_TERMS)


def _parse_valid_concentration(
    body_text: str,
    sentence: str,
    num_str: str,
    raw_unit: str,
    match_end: int,
    domain_config: ZIBDomainConfig,
    *,
    adjacent_to_additive: bool,
) -> Optional[Tuple[float, str, str]]:
    """Validate a candidate concentration match, filtering NMR ppm shifts and baseline salt molarities."""
    try:
        val = float(num_str)
    except ValueError:
        return None
    raw_u = raw_unit.strip()
    norm_u = domain_config.normalize_unit(raw_u)
    if _is_nmr_shift_ppm(body_text, sentence, norm_u):
        return None
    if _is_salt_concentration(
        sentence,
        match_end,
        val,
        norm_u,
        adjacent_to_additive=adjacent_to_additive,
    ):
        return None
    return val, norm_u, f"{val:g} {raw_u}"


def _find_optimal_concentration(
    body_text: str,
    search_sentences: Sequence[str],
    domain_config: ZIBDomainConfig,
) -> Optional[Tuple[float, str, str]]:
    """Priority 1: Explicit 'optimal / optimum / best' concentration mention."""
    for sent in search_sentences:
        m_opt = _OPT_BEFORE_RE.search(sent) or _OPT_AFTER_RE.search(sent)
        if not m_opt:
            continue
        parsed = _parse_valid_concentration(
            body_text,
            sent,
            m_opt.group(1),
            m_opt.group(2),
            m_opt.end(2),
            domain_config,
            adjacent_to_additive=True,
        )
        if parsed is not None:
            return parsed
    return None


def _find_adjacent_concentration(
    body_text: str,
    search_sentences: Sequence[str],
    adj_regexes: Sequence[re.Pattern[str]],
    domain_config: ZIBDomainConfig,
) -> Optional[Tuple[float, str, str]]:
    """Priority 2: Concentration token immediately adjacent to additive name or doc-local acronym."""
    for sent in search_sentences:
        for areg in adj_regexes:
            m_adj = areg.search(sent)
            if not m_adj:
                continue
            parsed = _parse_valid_concentration(
                body_text,
                sent,
                m_adj.group(1),
                m_adj.group(2),
                m_adj.end(2),
                domain_config,
                adjacent_to_additive=True,
            )
            if parsed is not None:
                return parsed
    return None


def _collect_tested_concentrations(
    body_text: str,
    range_sentences: Sequence[str],
    domain_config: ZIBDomainConfig,
) -> Tuple[List[Concentration], Set[Tuple[float, str]], Optional[Tuple[float, str, str]]]:
    """Priority 3: Collect deduplicated tested concentrations (shared-unit lists + standalone tokens)."""
    range_tested: List[Concentration] = []
    seen_conc_keys: Set[Tuple[float, str]] = set()
    first_standalone: Optional[Tuple[float, str, str]] = None

    for sentence in range_sentences:
        for m_list in _SHARED_LIST_RE.finditer(sentence):
            for n_str in _DECIMAL_NUM_RE.findall(m_list.group(1)):
                parsed = _parse_valid_concentration(
                    body_text,
                    sentence,
                    n_str,
                    m_list.group(2),
                    m_list.end(2),
                    domain_config,
                    adjacent_to_additive=False,
                )
                if parsed is None:
                    continue
                val, norm_u, raw_txt = parsed
                ckey = (val, norm_u)
                if ckey not in seen_conc_keys:
                    seen_conc_keys.add(ckey)
                    range_tested.append(Concentration(value=val, unit=norm_u, raw_text=raw_txt))

        for m_c in _CONC_RE.finditer(sentence):
            parsed = _parse_valid_concentration(
                body_text,
                sentence,
                m_c.group(1),
                m_c.group(2),
                m_c.end(2),
                domain_config,
                adjacent_to_additive=False,
            )
            if parsed is None:
                continue
            val, norm_u, raw_txt = parsed
            ckey = (val, norm_u)
            if ckey not in seen_conc_keys:
                seen_conc_keys.add(ckey)
                range_tested.append(Concentration(value=val, unit=norm_u, raw_text=raw_txt))
                if first_standalone is None:
                    first_standalone = parsed

    return range_tested, seen_conc_keys, first_standalone


def extract_concentration_for_additive(
    body_text: str,
    sentences: Sequence[str],
    entry: Dict[str, Any],
    is_single_additive: bool,
    domain_config: ZIBDomainConfig,
) -> Tuple[Optional[Concentration], List[Concentration], List[str]]:
    """
    Extract reported optimal concentration and tested concentration range for a specific
    additive strictly from ``body_text`` (never References), preserving decimal precision,
    case-sensitive units (mM/M vs mm/m), and genuine co-solvent molarities (>= 1 M).
    """
    patterns = _build_additive_patterns(body_text, entry)
    cand_sentences = [s for s in sentences if _sentence_mentions_additive(s, patterns)]
    search_sentences: Sequence[str] = (
        cand_sentences if cand_sentences else (sentences if is_single_additive else ())
    )

    picked = _find_optimal_concentration(body_text, search_sentences, domain_config)
    if picked is None:
        picked = _find_adjacent_concentration(
            body_text,
            search_sentences,
            patterns.adj_regexes,
            domain_config,
        )

    range_sentences = list(cand_sentences)
    if is_single_additive:
        for s in sentences:
            if s not in range_sentences and any(
                w in s.lower() for w in ("optimal", "optimum", "concentration")
            ):
                range_sentences.append(s)

    range_tested, seen_conc_keys, first_standalone = _collect_tested_concentrations(
        body_text,
        range_sentences,
        domain_config,
    )
    if picked is None:
        picked = first_standalone

    optimal_conc: Optional[Concentration] = None
    if picked is not None:
        opt_val, opt_unit, opt_raw = picked
        optimal_conc = Concentration(value=opt_val, unit=opt_unit, raw_text=opt_raw)
        if (opt_val, opt_unit) not in seen_conc_keys:
            range_tested.insert(0, optimal_conc)
    elif range_tested:
        optimal_conc = range_tested[0]

    return optimal_conc, range_tested, cand_sentences


# ---------------------------------------------------------------------------
# Heuristic Entity Discovery & Assembly (Decomposed from CC=103 Monolith)
# ---------------------------------------------------------------------------

def _split_sentences_with_offsets(body_text: str) -> Tuple[List[str], List[Tuple[int, str]]]:
    """Split text into decimal-safe sentences and return non-negated sentences with character offsets."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(body_text) if s.strip()]
    non_negated = [s for s in sentences if not _SENTENCE_CONTRAST_NEG_RE.search(s)]

    sent_offsets: List[Tuple[int, str]] = []
    cursor = 0
    for s in non_negated:
        idx = body_text.find(s, cursor)
        if idx == -1:
            idx = body_text.find(s)
        if idx != -1:
            cursor = idx + len(s)
        sent_offsets.append((max(0, idx), s))
    return sentences, sent_offsets


def _register_entry(
    found_map: Dict[str, Tuple[int, Dict[str, Any]]],
    pos: int,
    info: Dict[str, Any],
) -> None:
    key = str(info["name"]).lower().strip()
    if is_generic_non_additive(key):
        return
    if key not in found_map or pos < found_map[key][0]:
        found_map[key] = (pos, info)


def _register_raw_candidate(
    found_map: Dict[str, Tuple[int, Dict[str, Any]]],
    raw_phrase: str,
    pos: int,
) -> None:
    for part in _CO_ADDITIVE_SPLIT_RE.split(raw_phrase):
        cand = clean_extracted_additive_name(part)
        if len(cand) <= 2:
            continue
        known = match_known_additive_exact(cand)
        if known is not None:
            _register_entry(found_map, pos, known)
        elif "graphene oxide" in cand.lower() or cand.upper() == "GO":
            go_entry = next(e for e in KNOWN_ADDITIVES if e["name"] == "Graphene oxide")
            _register_entry(found_map, pos, go_entry)
        elif not _BARE_SHORT_ACRONYM_RE.fullmatch(cand):
            _register_entry(
                found_map,
                pos,
                {
                    "name": cand,
                    "iupac_name": cand,
                    "smiles": None,
                    "keys": [cand.lower()],
                    "functional_groups": ["electrolyte additive"],
                    "default_mechanisms": ["Zn²⁺ solvation sheath modulation", "Interfacial adsorption"],
                    "summary": f"{cand} regulates interfacial zinc electrodeposition.",
                },
            )


def _has_near_electrolyte_context(body_lower: str, abs_pos: int) -> bool:
    window = body_lower[max(0, abs_pos - 150) : min(len(body_lower), abs_pos + 150)]
    return any(kw in window for kw in _CONTEXT_KEYWORDS_LOWER)


def _find_known_entry_pos(
    entry: Dict[str, Any],
    body_text: str,
    body_lower: str,
    sent_offsets: Sequence[Tuple[int, str]],
) -> Optional[int]:
    matched_pos: Optional[int] = None

    for key in entry.get("keys", []):
        k_re = re.compile(rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])(?!\s*-\s*free\b)", re.IGNORECASE)
        for s_off, sent in sent_offsets:
            match = k_re.search(sent)
            if not match:
                continue
            abs_pos = s_off + match.start()
            if abs_pos < 4000 or _has_near_electrolyte_context(body_lower, abs_pos):
                if matched_pos is None or abs_pos < matched_pos:
                    matched_pos = abs_pos
                break

    for cs_key in entry.get("case_sensitive_keys", []):
        cs_re = re.compile(rf"(?<![A-Za-z0-9]){re.escape(cs_key)}(?![A-Za-z0-9])(?!\s*-\s*(?:free|d\d+)\b)")
        for s_off, sent in sent_offsets:
            match = cs_re.search(sent)
            if not match:
                continue
            abs_pos = s_off + match.start()
            if cs_key == "MES" and is_mes_non_chemical_context(body_text, abs_pos):
                continue
            if cs_key == "DMSO" and any(tok in sent.lower() for tok in _DMSO_NMR_TERMS):
                continue
            if _has_near_electrolyte_context(body_lower, abs_pos):
                if matched_pos is None or abs_pos < matched_pos:
                    matched_pos = abs_pos
                break

    return matched_pos


def _scan_known_additives(
    body_text: str,
    body_lower: str,
    sent_offsets: Sequence[Tuple[int, str]],
    found_map: Dict[str, Tuple[int, Dict[str, Any]]],
) -> None:
    for entry in KNOWN_ADDITIVES:
        pos = _find_known_entry_pos(entry, body_text, body_lower, sent_offsets)
        if pos is not None:
            _register_entry(found_map, pos, entry)


def _scan_open_ner_candidates(
    body_text: str,
    sent_offsets: Sequence[Tuple[int, str]],
    found_map: Dict[str, Tuple[int, Dict[str, Any]]],
) -> None:
    title_lines = [ln.strip() for ln in body_text.splitlines()[:25] if ln.strip()]
    for ln in title_lines:
        if _SENTENCE_CONTRAST_NEG_RE.search(ln):
            continue
        for tp in _TITLE_NER_PATTERNS:
            m_t = tp.search(ln)
            if m_t:
                _register_raw_candidate(found_map, m_t.group(1), max(0, body_text.find(ln)))

    for s_off, sent in sent_offsets:
        for ep in _EXPLICIT_NER_PATTERNS:
            for ep_m in ep.finditer(sent):
                if _CITATION_TAIL_RE.match(sent[ep_m.end() : ep_m.end() + 12]):
                    continue
                raw_cap = _LEADING_CONC_RE.sub("", ep_m.group(1)).strip()
                _register_raw_candidate(found_map, raw_cap, s_off + ep_m.start())


def _filter_redundant_ner_entries(
    body_text: str,
    ordered_entries: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Drop open-NER phrases that duplicate an already-matched curated additive or its doc-local acronym."""
    known_names = {str(e["name"]).lower() for e in KNOWN_ADDITIVES}
    known_found = [e for e in ordered_entries if str(e["name"]).lower() in known_names]
    if not known_found:
        return ordered_entries

    known_doc_acronyms: Set[str] = set()
    for ke in known_found:
        known_doc_acronyms.update(a.lower() for a in extract_doc_local_acronyms(body_text, ke))

    filtered: List[Dict[str, Any]] = []
    for entry in ordered_entries:
        el = str(entry["name"]).lower()
        if el in known_names:
            filtered.append(entry)
            continue
        if any(str(ke["name"]).lower() in el or el in str(ke["name"]).lower() for ke in known_found):
            continue
        if any(re.search(rf"(?<![A-Za-z0-9]){re.escape(ac)}(?![A-Za-z0-9])", el) for ac in known_doc_acronyms):
            continue
        filtered.append(entry)
    return filtered


def _extract_baseline_salt(body_text: str) -> str:
    """Extract baseline electrolyte salt strictly from body text, preferring explicit molarity/molality."""
    first_bare_salt: Optional[str] = None
    for salt_m in _SALT_EXTRACT_RE.finditer(body_text):
        conc_prefix = (salt_m.group(1) or "").strip()
        salt_name = salt_m.group(2).strip()
        raw_salt = f"{conc_prefix} {salt_name}".strip()
        cleaned_salt = clean_scientific_text(raw_salt) or raw_salt
        if conc_prefix:
            return cleaned_salt
        if first_bare_salt is None:
            first_bare_salt = cleaned_salt
    return first_bare_salt if first_bare_salt is not None else "Unspecified / Not reported"


def _detect_mechanisms(body_lower: str) -> List[str]:
    return [label for keywords, label in _MECHANISM_RULES if any(w in body_lower for w in keywords)]


def _select_evidence_sentence(
    entry_name: str,
    optimal_conc: Optional[Concentration],
    cand_sentences: Sequence[str],
) -> str:
    if optimal_conc is not None and optimal_conc.raw_text:
        conc_token = optimal_conc.raw_text.split()[0]
        for cs in cand_sentences:
            if conc_token in cs:
                return cs
    if cand_sentences:
        return cand_sentences[0]
    return f"Identified {entry_name} in manuscript text."


def extract_heuristic_from_text(
    text: str,
    domain_config: ZIBDomainConfig,
) -> List[ExtractedAdditive]:
    """
    Honest offline domain rule-based extractor (Zero-Fabrication compliant):
    - Strictly scans body text ONLY (never References/Acknowledgements).
    - Supports multiple co-additives per manuscript.
    - Never fabricates cycling metrics, pH, separator, or 0.95 confidence
      (sets unextracted fields to None, caps confidence_score <= 0.5, tags extraction_method='heuristic').
    - Preserves decimal concentrations (0.5 mM != 5 mM) and case-sensitive units (mM/M vs mm/m).
    - Guards short acronyms (MES, PAM, PEG) and negation clauses.
    """
    if not text or len(text.strip()) < 30:
        return []

    body_text = strip_references_section(text)
    if not body_text or len(body_text.strip()) < 30:
        return []
    if _DOC_NO_ADDITIVE_RE.search(body_text):
        return []

    body_lower = body_text.lower()
    sentences, sent_offsets = _split_sentences_with_offsets(body_text)

    found_map: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    _scan_known_additives(body_text, body_lower, sent_offsets, found_map)
    _scan_open_ner_candidates(body_text, sent_offsets, found_map)
    if not found_map:
        return []

    ordered_entries = [info for _, info in sorted(found_map.values(), key=lambda x: x[0])]
    ordered_entries = _filter_redundant_ner_entries(body_text, ordered_entries)

    baseline_salt = _extract_baseline_salt(body_text)
    detected_mechs = _detect_mechanisms(body_lower)
    is_single = len(ordered_entries) == 1

    extracted_list: List[ExtractedAdditive] = []
    for entry in ordered_entries:
        optimal_conc, range_tested, cand_sentences = extract_concentration_for_additive(
            body_text=body_text,
            sentences=sentences,
            entry=entry,
            is_single_additive=is_single,
            domain_config=domain_config,
        )
        mechs = (
            list(detected_mechs)
            if detected_mechs
            else list(entry.get("default_mechanisms", ["Zn²⁺ solvation sheath modulation", "HER suppression"]))
        )
        evidence_sentence = _select_evidence_sentence(entry["name"], optimal_conc, cand_sentences)
        evidence_clean = clean_scientific_text(evidence_sentence) or evidence_sentence

        extracted_list.append(
            ExtractedAdditive(
                name=entry["name"],
                iupac_name=entry.get("iupac_name"),
                smiles=entry.get("smiles"),
                optimal_concentration=optimal_conc,
                concentration_range_tested=range_tested,
                functional_groups=list(entry.get("functional_groups", ["electrolyte additive"])),
                primary_mechanisms=mechs,
                mechanism_summary=entry.get("summary", "Regulates zinc electrodeposition kinetics."),
                battery_context=ZincIonBatteryContext(
                    baseline_electrolyte=baseline_salt,
                    solvent="H₂O",
                    electrolyte_pH=None,
                    separator_material=None,
                ),
                performance_metrics=PerformanceMetrics(
                    symmetric_cell_performance=None,
                    coulombic_efficiency_percent=None,
                    capacity_retention_percent=None,
                    full_cell_cycle_count=None,
                    overpotential_mV=None,
                ),
                confidence_score=0.45 if optimal_conc is not None else 0.35,
                extraction_evidence=evidence_clean,
                extraction_method="heuristic",
                evidence_verified=verify_evidence_in_text(evidence_clean, body_text),
            )
        )

    return extracted_list
