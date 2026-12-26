"""
Unified Concentration Unit Normalization, Molarity (mM) Conversion & Condition Keys.
Single source of truth shared by ``discovery/formula_utils.py`` and
``discovery/domain_config.py::ZIBDomainConfig.normalize_unit``.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Optional, Tuple

from discovery.chem.salt_parser import canonicalize_condition_salt

_NUM_RE_STR = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_RANGE_RE: re.Pattern[str] = re.compile(
    rf"^\s*{_NUM_RE_STR}\s*[-–—~]\s*\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*(.*)$"
)
_UNIT_PREFIX_RE: re.Pattern[str] = re.compile(
    r"^(?:"
    r"(?:m|µ|μ|u|n)?mol\s*(?:/|\s+)\s*(?:dm\s*(?:-?3|⁻³|³)|L\s*(?:-?1|⁻¹)?|l\s*(?:-?1|⁻¹)?|liter|litre|kg\s*(?:-?1|⁻¹)?)"
    r"|(?:mg|µg|μg|ug|g)\s*(?:/|\s+)\s*(?:mL\s*(?:-?1|⁻¹)?|ml\s*(?:-?1|⁻¹)?|dm\s*(?:-?3|⁻³|³)|L\s*(?:-?1|⁻¹)?|l\s*(?:-?1|⁻¹)?)"
    r"|(?:wt|weight|vol|volume|mol|w/w|v/v)\s*\.?\s*%"
    r"|w/w|v/v"
    r"|millimolar|micromolar|nanomolar|mmolar|molar|molal"
    r"|mM|µM|μM|uM|nM|M|m|mm|µm|μm|um|nm|ppm|ppb"
    r")(?=$|[\s,;)\]])"
)
_NUM_AND_REST_RE: re.Pattern[str] = re.compile(rf"(?<![A-Za-z0-9_.])({_NUM_RE_STR})\s*(.*)$")
_FALLBACK_UNIT_TOK_RE: re.Pattern[str] = re.compile(r"^([a-zA-Zµμ%][a-zA-Zµμ%/\-\.]*)")
_EXPLICIT_MM_RE: re.Pattern[str] = re.compile(r"(?<![A-Za-z])(?:mM|mmol|millimol)")
_COND_NAME_STRIP_RE: re.Pattern[str] = re.compile(r'[\s_\-\(\)\[\]/\\.,;:"\'#]')
_WHITESPACE_RE: re.Pattern[str] = re.compile(r"\s+")

# Pre-compiled unit alias regexes for verbose slash/space notation
_UNIT_REGEX_MAP: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^mmol\s*(?:/|\s+)\s*(?:l|dm|liter|litre)\s*(?:-1|-3|3)?\b"), "mM"),
    (re.compile(r"^mol\s*(?:/|\s+)\s*(?:l|dm|liter|litre)\s*(?:-1|-3|3)?\b"), "M"),
    (re.compile(r"^mol\s*(?:/|\s+)\s*kg\s*(?:-1)?\b"), "mol/kg"),
    (re.compile(r"^[uµμ]mol\s*(?:/|\s+)\s*(?:l|dm|liter|litre)\s*(?:-1|-3|3)?\b"), "µM"),
    (re.compile(r"^nmol\s*(?:/|\s+)\s*(?:l|dm|liter|litre)\s*(?:-1|-3|3)?\b"), "nM"),
    (re.compile(r"^mg\s*(?:/|\s+)\s*ml\s*(?:-1)?\b"), "mg/mL"),
    (re.compile(r"^g\s*(?:/|\s+)\s*(?:l|dm)\s*(?:-1|-3|3)?\b"), "g/L"),
    (re.compile(r"^mg\s*(?:/|\s+)\s*(?:l|dm)\s*(?:-1|-3|3)?\b"), "mg/L"),
    (re.compile(r"^[uµμ]g\s*(?:/|\s+)\s*ml\s*(?:-1)?\b"), "µg/mL"),
)

# Exact lowercase unit aliases (evaluated AFTER case-sensitive length/molal/molar guards)
_UNIT_LOWER_ALIASES: Dict[str, str] = {
    "millimolar": "mM",
    "mmolar": "mM",
    "mmol/l": "mM",
    "mmol l-1": "mM",
    "mmol/dm3": "mM",
    "mmol dm-3": "mM",
    "mmol l": "mM",
    "mmol/liter": "mM",
    "mmol/litre": "mM",
    "molar": "M",
    "mol/l": "M",
    "mol l-1": "M",
    "mol/dm3": "M",
    "mol dm-3": "M",
    "mol l": "M",
    "mol/liter": "M",
    "mol/litre": "M",
    "molal": "mol/kg",
    "mol/kg": "mol/kg",
    "mol kg-1": "mol/kg",
    "mol/kg-1": "mol/kg",
    "micromolar": "µM",
    "umol/l": "µM",
    "µmol/l": "µM",
    "μmol/l": "µM",
    "umol l-1": "µM",
    "µmol l-1": "µM",
    "μmol l-1": "µM",
    "umol/dm3": "µM",
    "µmol/dm3": "µM",
    "μmol/dm3": "µM",
    "umol dm-3": "µM",
    "µmol dm-3": "µM",
    "μmol dm-3": "µM",
    "nanomolar": "nM",
    "nmol/l": "nM",
    "nmol l-1": "nM",
    "nmol/dm3": "nM",
    "nmol dm-3": "nM",
    "g/l": "g/L",
    "g l-1": "g/L",
    "g/dm3": "g/L",
    "g dm-3": "g/L",
    "mg/ml": "mg/mL",
    "mg ml-1": "mg/mL",
    "mg/l": "mg/L",
    "mg l-1": "mg/L",
    "mg/dm3": "mg/L",
    "mg dm-3": "mg/L",
    "ug/ml": "µg/mL",
    "µg/ml": "µg/mL",
    "μg/ml": "µg/mL",
    "ug ml-1": "µg/mL",
    "µg ml-1": "µg/mL",
    "μg ml-1": "µg/mL",
    "ppm": "ppm",
    "ppb": "ppb",
    "wt%": "wt%",
    "wt %": "wt%",
    "wt.%": "wt%",
    "weight%": "wt%",
    "weight %": "wt%",
    "w/w%": "wt%",
    "w/w": "wt%",
    "vol%": "vol%",
    "vol %": "vol%",
    "vol.%": "vol%",
    "volume%": "vol%",
    "volume %": "vol%",
    "v/v%": "vol%",
    "v/v": "vol%",
    "mol%": "mol%",
    "mol %": "mol%",
    "mol.%": "mol%",
}

_CASE_SENSITIVE_UNITS: Dict[str, str] = {
    "mm": "mm",
    "m": "m",
    "um": "um",
    "µm": "µm",
    "μm": "μm",
    "nm": "nm",
    "mM": "mM",
    "M": "M",
    "uM": "µM",
    "µM": "µM",
    "μM": "µM",
    "nM": "nM",
}

_MOLAR_MULTIPLIERS_TO_MM: Dict[str, float] = {
    "mM": 1.0,
    "M": 1000.0,
    "µM": 1e-3,
    "nM": 1e-6,
}

# Multiplier applied to (value / mw) to yield mM for dilute aqueous mass-concentration units
_MASS_MW_MULTIPLIERS_TO_MM: Dict[str, float] = {
    "g/L": 1000.0,
    "mg/mL": 1000.0,
    "mg/L": 1.0,
    "µg/mL": 1.0,
    "ppm": 1.0,
    "ppb": 1e-3,
}

_NULL_STRINGS = frozenset({"", "none", "null", "unspecified", "not reported", "n/a", "nan", "inf", "-inf", "+inf"})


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
    return _WHITESPACE_RE.sub(" ", u_norm).strip()


def normalize_unit(raw_unit: Optional[str], *, default: str = "mM") -> str:
    """
    Normalize a raw concentration unit string to its canonical abbreviation while strictly
    preserving case-sensitive distinctions between molar (``M``) vs molal (``m``),
    millimolar (``mM``) vs millimeter (``mm``), micromolar (``µM``) vs micrometer (``µm``),
    and nanomolar (``nM``) vs nanometer (``nm``).
    """
    if raw_unit is None or not str(raw_unit).strip():
        return default

    u_case = _normalize_unit_glyphs(str(raw_unit))
    if not u_case:
        return default

    exact_case = _CASE_SENSITIVE_UNITS.get(u_case)
    if exact_case is not None:
        return exact_case

    u_low = u_case.lower()
    exact_low = _UNIT_LOWER_ALIASES.get(u_low)
    if exact_low is not None:
        return exact_low

    for pat, canonical in _UNIT_REGEX_MAP:
        if pat.match(u_low):
            return canonical

    return u_case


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
    m_tok = _FALLBACK_UNIT_TOK_RE.match(t)
    if m_tok:
        return m_tok.group(1).strip()
    return ""


def _parse_valid_mw(mw: Optional[float]) -> Optional[float]:
    if mw is None or isinstance(mw, bool):
        return None
    try:
        mw_f = float(mw)
    except (ValueError, TypeError):
        return None
    return mw_f if math.isfinite(mw_f) and mw_f > 0.0 else None


def _parse_str_scalar_and_unit(s_in: str) -> Tuple[Optional[float], str]:
    s_clean = s_in.strip()
    if s_clean.lower() in _NULL_STRINGS or _RANGE_RE.match(s_clean):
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
    return f_parsed, _extract_unit_token(m.group(2))


def _resolve_value_and_raw_unit(
    value: Any,
    unit: Optional[str],
    raw_text: Optional[str],
) -> Tuple[Optional[float], str]:
    """Extract a finite non-negative scalar value and best raw unit string from inputs."""
    raw_u = (unit or "").strip()
    val: Optional[float] = None

    if value is None or isinstance(value, bool):
        if raw_text and isinstance(raw_text, str):
            rt_s = raw_text.strip()
            if rt_s and "unspecified" not in rt_s.lower() and "not reported" not in rt_s.lower():
                val, ext_u = _parse_str_scalar_and_unit(rt_s)
                if not raw_u and ext_u:
                    raw_u = ext_u
    elif isinstance(value, (int, float)):
        f_val = float(value)
        if math.isfinite(f_val) and f_val >= 0.0:
            val = f_val
    else:
        val, ext_u = _parse_str_scalar_and_unit(str(value))
        if not raw_u and ext_u:
            raw_u = ext_u

    if val is None:
        return None, raw_u or "mM"

    # Inspect raw_text for an explicit unit when unit is missing or defaulted to 'mM'
    if raw_text and isinstance(raw_text, str):
        rt_clean = raw_text.strip()
        if rt_clean and "unspecified" not in rt_clean.lower() and "not reported" not in rt_clean.lower():
            if _RANGE_RE.match(rt_clean):
                return None, raw_u or "mM"
            if not raw_u or (raw_u == "mM" and not _EXPLICIT_MM_RE.search(rt_clean)):
                m_rt = _NUM_AND_REST_RE.search(rt_clean)
                if m_rt:
                    rt_unit = _extract_unit_token(m_rt.group(2))
                    if rt_unit:
                        raw_u = rt_unit

    return val, raw_u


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
      or mass/volume ``g/L``, ``mg/mL``, ``mg/L``, ``µg/mL``, ``ppm``, ``ppb`` with ``mw > 0``).
    - ``is_molar_mM`` is ``False`` for unconvertible units (``wt%``, ``vol%``, ``mol%``,
      molal ``m`` / ``mol/kg``, length ``mm``/``µm``/``nm``, mass/volume without MW,
      unknown units) and for rejected inputs (``None``, ``NaN``, ``inf``, negative values,
      or ambiguous ranges like ``'5-10 mM'``).
    """
    valid_mw = _parse_valid_mw(mw)
    val, raw_u = _resolve_value_and_raw_unit(value, unit, raw_text)
    if val is None:
        return (None, raw_u or "mM", False)

    if not raw_u:
        return (round(val, 9), "mM", True)

    canon_u = normalize_unit(raw_u, default="")
    if not canon_u:
        return (round(val, 9), "mM", True)

    molar_mult = _MOLAR_MULTIPLIERS_TO_MM.get(canon_u)
    if molar_mult is not None:
        return (round(val * molar_mult, 9), "mM", True)

    mass_mult = _MASS_MW_MULTIPLIERS_TO_MM.get(canon_u)
    if mass_mult is not None:
        if valid_mw is not None:
            return (round((val / valid_mw) * mass_mult, 9), "mM", True)
        return (round(val, 9), canon_u, False)

    return (round(val, 9), canon_u, False)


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
    Returns ``(converted_value, canonical_unit)``.
    When ``strict_molar=True``, returns ``(None, canonical_unit)`` whenever the input unit
    cannot be converted to molarity.
    """
    conv_val, conv_unit, is_molar = parse_and_convert_concentration(
        value=value, unit=unit, mw=mw, raw_text=raw_text
    )
    if strict_molar and not is_molar:
        return (None, conv_unit)
    return (conv_val, conv_unit)


def normalize_condition_key(
    name: str,
    conc: Optional[float] = None,
    salt: Optional[str] = None,
    unit: Optional[str] = None,
) -> str:
    """
    Generate a canonical condition-aware compound key:
    (Normalized Chemical Name, Sub-mM-Preserving Concentration + Unit, Normalized Baseline Salt).
    """
    clean_name = _COND_NAME_STRIP_RE.sub("", str(name or "").lower())

    if conc is None or isinstance(conc, bool) or str(conc).strip().lower() in (
        "", "none", "unspecified", "not reported", "nan"
    ):
        conc_key = "unspecified"
    else:
        try:
            f_val = float(conc)
            if not math.isfinite(f_val) or f_val < 0.0:
                conc_key = "unspecified"
            else:
                u_key = normalize_unit(unit or "mM", default="mM")
                conc_key = f"{f_val:.4g}:{u_key}"
        except (ValueError, TypeError):
            conc_key = "unspecified"

    clean_salt = canonicalize_condition_salt(salt or "")
    return f"{clean_name}::{conc_key}::{clean_salt}"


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


__all__ = [
    "convert_concentration_to_mM",
    "format_solubility_conc",
    "normalize_condition_key",
    "normalize_unit",
    "parse_and_convert_concentration",
]
