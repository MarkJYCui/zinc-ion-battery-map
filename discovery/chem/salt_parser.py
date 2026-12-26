"""
Unified ZIB Electrolyte Salt Parser & Normalizer.
Single source of truth consolidating salt parsing previously duplicated across:
- ``discovery/domain_config.py::normalize_salt``
- ``discovery/similarity.py::normalize_baseline_salt``
- ``discovery/formula_utils.py::_canonicalize_condition_salt``
- ``optimization/concentration_anchor.py::parse_salt_string``
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Dict, Mapping, Optional, Tuple

DEFAULT_SALT_MOLARITIES: Dict[str, float] = {
    "ZnSO4": 2.0,
    "Zn(OTf)2": 1.0,
    "Zn(ClO4)2": 2.0,
    "Zn(TFSI)2": 4.0,
    "ZnCl2": 5.0,
    "Zn(CH3COO)2": 1.0,
}

_CONDITION_SALT_KEYS: Dict[str, str] = {
    "ZnSO4": "znso4",
    "Zn(OTf)2": "znotf2",
    "Zn(ClO4)2": "znclo42",
    "Zn(TFSI)2": "zntfsi2",
    "ZnCl2": "zncl2",
    "Zn(CH3COO)2": "znch3coo2",
}

# Translate Unicode subscripts/superscripts/dashes/dots without altering ASCII '+' separators.
_SALT_UNICODE_TRANS = str.maketrans(
    "₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻−–—·⋅•",
    "01234567890123456789+----   ",
)
_COMPACT_STRIP_RE: re.Pattern[str] = re.compile(r'[\s_\-\(\)\[\]/\\.,;:"\'#]')
_MULTI_SALT_SPLIT_RE: re.Pattern[str] = re.compile(r"(?<![0-9²³])\s*\+\s*(?=[0-9A-Za-z(])")
_CLAUSE_SPLIT_RE: re.Pattern[str] = re.compile(r"\s*(?:\+|;|,|\bvs\.?\b)\s*", re.IGNORECASE)

# Explicit zinc salt patterns (highest precedence; earliest match wins across mixed strings)
_EXPLICIT_ZN_SALT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("ZnSO4", re.compile(r"\bzn\s*so4\b|\bzinc\s+sul(?:f|ph)ate\b", re.IGNORECASE)),
    (
        "Zn(OTf)2",
        re.compile(
            r"\bzn\s*\(\s*(?:otf|cf3so3)\s*\)\s*2\b|\bzinc\s+(?:trifluoromethanesulfonate|triflate)\b",
            re.IGNORECASE,
        ),
    ),
    ("Zn(ClO4)2", re.compile(r"\bzn\s*\(\s*clo4\s*\)\s*2\b|\bzinc\s+perchlorate\b", re.IGNORECASE)),
    (
        "Zn(TFSI)2",
        re.compile(
            r"\bzn\s*\(\s*tfsi\s*\)\s*2\b|\bzinc\s+bis\s*\(\s*trifluoromethanesulfonyl\s*\)\s*imide\b",
            re.IGNORECASE,
        ),
    ),
    ("ZnCl2", re.compile(r"\bzn\s*cl2\b|\bzinc\s+chloride\b", re.IGNORECASE)),
    (
        "Zn(CH3COO)2",
        re.compile(
            r"\bzn\s*\(\s*(?:ch3coo|ch3co2|oac|ac)\s*\)\s*2\b|\bzinc\s+acetate\b",
            re.IGNORECASE,
        ),
    ),
)

# Fallback anion/generic patterns when 'Zn'/'Zinc' prefix is omitted
_GENERIC_SALT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("ZnSO4", re.compile(r"\bsul(?:f|ph)ate\b", re.IGNORECASE)),
    ("Zn(OTf)2", re.compile(r"\b(?:trifluoromethanesulfonate|triflate|cf3so3|otf)\b", re.IGNORECASE)),
    ("Zn(ClO4)2", re.compile(r"\b(?:perchlorate|clo4)\b", re.IGNORECASE)),
    (
        "Zn(TFSI)2",
        re.compile(
            r"\b(?:bis\s*\(\s*trifluoromethanesulfonyl\s*\)\s*imide|n\s*\(\s*so2cf3\s*\)\s*2|tfsi)\b",
            re.IGNORECASE,
        ),
    ),
    ("ZnCl2", re.compile(r"\bchloride\b", re.IGNORECASE)),
    ("Zn(CH3COO)2", re.compile(r"\b(?:acetate|ch3coo|ch3co2|oac)\b", re.IGNORECASE)),
)

# Case-sensitive concentration token inside salt strings:
# distinguishes 'M' (molar) vs 'mM' (millimolar) vs 'm' (molal) and spelled-out forms.
_SALT_CONC_RE: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\s*"
    r"(mM|M(?![A-Za-z])|m(?![A-Za-z])"
    r"|[mM]olar\b|[mM]olal\b"
    r"|[mM]ol\s*(?:/|\s+)\s*(?:[lL](?:-1)?|dm\s*(?:-?3)|kg(?:-1)?)\b)"
)

_NON_ZN_TFSI_RE: re.Pattern[str] = re.compile(r"\b(?:li|na|k)\s*tfsi\b", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedSalt:
    """Structured representation of a parsed ZIB baseline electrolyte string."""

    canonical_salt: Optional[str]
    conc_value: Optional[float]
    conc_unit: Optional[str]
    is_multi_salt: bool = False
    is_unspecified: bool = False
    raw_salt_body: str = ""
    parts: Tuple[ParsedSalt, ...] = ()


def _normalize_salt_conc_unit(raw_unit: str) -> str:
    u_clean = " ".join(raw_unit.strip().split())
    u_low = u_clean.lower().replace(" ", "")
    if u_clean == "mM":
        return "mM"
    if u_clean == "M" or u_low in ("molar", "mol/l", "moll-1", "moldm3", "moldm-3", "mol/dm3", "mol/dm-3"):
        return "M"
    if u_clean == "m":
        return "m"
    if u_low in ("molal", "mol/kg", "molkg-1"):
        return "mol/kg"
    return u_clean


def _find_earliest_salt(
    text: str,
    patterns: Tuple[Tuple[str, re.Pattern[str]], ...],
) -> Tuple[Optional[str], Optional[re.Match[str]]]:
    best_salt: Optional[str] = None
    best_match: Optional[re.Match[str]] = None
    for salt_key, pat in patterns:
        m = pat.search(text)
        if m is not None and (best_match is None or m.start() < best_match.start()):
            best_salt = salt_key
            best_match = m
    return best_salt, best_match


def _extract_conc_for_clause(
    text: str,
    salt_match: Optional[re.Match[str]],
) -> Tuple[Optional[float], Optional[str], str]:
    """Extract concentration (value, unit) associated with the matched salt clause and remaining salt body."""
    if salt_match is not None:
        cursor = 0
        target_clause = text
        rel_salt_pos = salt_match.start()
        for sep_m in _CLAUSE_SPLIT_RE.finditer(text):
            if cursor <= salt_match.start() < sep_m.start():
                target_clause = text[cursor : sep_m.start()]
                rel_salt_pos = salt_match.start() - cursor
                break
            cursor = sep_m.end()
        else:
            target_clause = text[cursor:]
            rel_salt_pos = max(0, salt_match.start() - cursor)

        clause_matches = list(_SALT_CONC_RE.finditer(target_clause))
        if clause_matches:
            preceding = [m for m in clause_matches if m.end() <= rel_salt_pos]
            chosen = preceding[-1] if preceding else clause_matches[0]
            val = float(chosen.group(1))
            if math.isfinite(val) and val >= 0.0:
                unit = _normalize_salt_conc_unit(chosen.group(2))
                body = (target_clause[: chosen.start()] + " " + target_clause[chosen.end() :]).strip()
                return val, unit, body
        return None, None, target_clause.strip()

    m_any = _SALT_CONC_RE.search(text)
    if m_any is not None:
        val = float(m_any.group(1))
        if math.isfinite(val) and val >= 0.0:
            unit = _normalize_salt_conc_unit(m_any.group(2))
            body = (text[: m_any.start()] + " " + text[m_any.end() :]).strip()
            return val, unit, body
    return None, None, text.strip()


def _parse_single_clause(clause_ascii: str) -> Tuple[ParsedSalt, bool]:
    """Parse a single salt clause; returns ``(ParsedSalt, matched_explicit_zn_salt)``."""
    stripped = clause_ascii.strip()
    if not stripped:
        return ParsedSalt(None, None, None, is_unspecified=True), False

    salt, salt_match = _find_earliest_salt(stripped, _EXPLICIT_ZN_SALT_PATTERNS)
    explicit_zn = salt is not None

    if salt is None:
        # Guard against non-Zn TFSI co-salts (e.g. '20 m LiTFSI') being misidentified as Zn(TFSI)2
        if not _NON_ZN_TFSI_RE.search(stripped):
            salt, salt_match = _find_earliest_salt(stripped, _GENERIC_SALT_PATTERNS)

    conc_val, conc_unit, body = _extract_conc_for_clause(stripped, salt_match)
    return (
        ParsedSalt(
            canonical_salt=salt,
            conc_value=conc_val,
            conc_unit=conc_unit,
            is_multi_salt=False,
            is_unspecified=False,
            raw_salt_body=body,
        ),
        explicit_zn,
    )


def parse_salt(raw_electrolyte: Optional[str]) -> ParsedSalt:
    """
    Parse a raw ZIB electrolyte string into structured ``ParsedSalt`` metadata:
    ``(canonical_salt, conc_value, conc_unit, is_multi_salt, is_unspecified, raw_salt_body, parts)``.
    """
    if not raw_electrolyte or not isinstance(raw_electrolyte, str):
        return ParsedSalt(None, None, None, is_unspecified=True)

    raw_clean = raw_electrolyte.strip()
    raw_low = raw_clean.lower()
    if not raw_clean or "unspecified" in raw_low or "not reported" in raw_low:
        return ParsedSalt(None, None, None, is_unspecified=True)

    # Split multi-salt co-electrolytes joined by ASCII '+' BEFORE translating Unicode superscripts
    raw_parts = [p.strip() for p in _MULTI_SALT_SPLIT_RE.split(raw_clean) if p.strip()]
    if len(raw_parts) > 1:
        parsed_parts: list[Tuple[ParsedSalt, bool]] = [
            _parse_single_clause(p.translate(_SALT_UNICODE_TRANS)) for p in raw_parts
        ]
        # Prefer first clause naming an explicit Zn salt, else first clause with any canonical salt
        chosen: Optional[ParsedSalt] = None
        for part, is_explicit in parsed_parts:
            if is_explicit:
                chosen = part
                break
        if chosen is None:
            for part, _ in parsed_parts:
                if part.canonical_salt is not None:
                    chosen = part
                    break
        if chosen is None:
            chosen = parsed_parts[0][0]
        return ParsedSalt(
            canonical_salt=chosen.canonical_salt,
            conc_value=chosen.conc_value,
            conc_unit=chosen.conc_unit,
            is_multi_salt=True,
            is_unspecified=False,
            raw_salt_body=chosen.raw_salt_body,
            parts=tuple(p for p, _ in parsed_parts),
        )

    s_ascii = raw_clean.translate(_SALT_UNICODE_TRANS)
    parsed_single, _ = _parse_single_clause(s_ascii)
    return parsed_single


def normalize_baseline_salt(baseline_electrolyte: Optional[str]) -> Optional[str]:
    """
    Parse a raw baseline electrolyte string into one of the 6 canonical ZIB salt names
    (``ZnSO4``, ``Zn(OTf)2``, ``Zn(ClO4)2``, ``Zn(TFSI)2``, ``ZnCl2``, ``Zn(CH3COO)2``),
    or ``None`` when unspecified/unrecognized.
    """
    parsed = parse_salt(baseline_electrolyte)
    return parsed.canonical_salt


def normalize_salt_label(raw_salt: Optional[str]) -> str:
    """
    Normalize a raw baseline electrolyte string into canonical ZIB salt notation,
    preserving any explicitly reported molarity/molality without fabricating a
    default concentration (used by ``ZIBDomainConfig.normalize_salt``).
    """
    if not raw_salt or not str(raw_salt).strip():
        return "Unspecified / Not reported"
    raw_str = str(raw_salt).strip()
    parsed = parse_salt(raw_str)
    if parsed.is_unspecified:
        return "Unspecified / Not reported"
    if parsed.canonical_salt is None:
        return raw_str
    if parsed.conc_value is not None and parsed.conc_unit:
        return f"{parsed.conc_value:g} {parsed.conc_unit} {parsed.canonical_salt}"
    return parsed.canonical_salt


def _format_condition_part(part: ParsedSalt) -> str:
    if part.is_unspecified:
        return "unspecified"

    conc_token = ""
    if part.conc_value is not None and part.conc_unit:
        num_str = f"{part.conc_value:g}"
        if part.conc_unit == "M":
            conc_token = f"{num_str}M"
        elif part.conc_unit == "mM":
            conc_token = f"{num_str}mM"
        elif part.conc_unit in ("m", "mol/kg"):
            conc_token = f"{num_str}m"
        else:
            conc_token = f"{num_str}{part.conc_unit}"

    if part.canonical_salt is not None:
        return f"{conc_token}{_CONDITION_SALT_KEYS[part.canonical_salt]}"

    compact_body = _COMPACT_STRIP_RE.sub("", part.raw_salt_body.lower())
    if "litfsi" in compact_body:
        return f"{conc_token}litfsi"
    if compact_body:
        return f"{conc_token}{compact_body}"
    return conc_token or "unspecified"


def canonicalize_condition_salt(raw_salt: Optional[str]) -> str:
    """
    Canonicalize a baseline electrolyte string for condition-aware deduplication:
    - Translates Unicode subscripts/superscripts to ASCII first ('2 M ZnSO₄' == '2 M ZnSO4')
    - Distinguishes case-sensitive 'M' (molar) vs 'mM' (millimolar) vs 'm' (molal)
    - Canonicalizes all 6 ZIB salts & aliases
    - Never fabricates a default molarity when molarity is omitted
    - Preserves multi-salt co-electrolytes distinctly ('20 m LiTFSI + 1 m Zn(TFSI)2')
    """
    parsed = parse_salt(str(raw_salt or ""))
    if parsed.is_unspecified:
        return "unspecified"
    if parsed.is_multi_salt and parsed.parts:
        return "+".join(sorted(_format_condition_part(p) for p in parsed.parts))
    return _format_condition_part(parsed)


def parse_salt_with_molarity(
    electrolyte_str: Optional[str],
    default_molarities: Optional[Mapping[str, float]] = None,
) -> Tuple[str, float]:
    """
    Parse an electrolyte string into ``(canonical_zinc_salt, molarity_M)``.
    Falls back to ``('ZnSO4', 2.0)`` when unspecified/unrecognized and to the canonical
    salt's default molarity when only molality (``m``) or no molarity is reported.
    """
    defaults = default_molarities if default_molarities is not None else DEFAULT_SALT_MOLARITIES
    if not electrolyte_str or not isinstance(electrolyte_str, str) or not electrolyte_str.strip():
        return ("ZnSO4", float(defaults.get("ZnSO4", 2.0)))

    parsed = parse_salt(electrolyte_str)
    salt = parsed.canonical_salt or "ZnSO4"
    if (
        parsed.conc_value is not None
        and math.isfinite(parsed.conc_value)
        and parsed.conc_value > 0.0
        and parsed.conc_unit == "M"
    ):
        return (salt, float(parsed.conc_value))
    return (salt, float(defaults.get(salt, DEFAULT_SALT_MOLARITIES.get(salt, 2.0))))


__all__ = [
    "DEFAULT_SALT_MOLARITIES",
    "ParsedSalt",
    "canonicalize_condition_salt",
    "normalize_baseline_salt",
    "normalize_salt_label",
    "parse_salt",
    "parse_salt_with_molarity",
]
