"""Shared numeric safety, CSV formula-injection neutralization, DOI normalization,
and human-readable formatting helpers for all export and visualization builders.
"""

from __future__ import annotations

import math
import numbers
import re
from typing import Any, List, Optional, Sequence, Tuple, TypeGuard

from exports.openxml import xml_clean

_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)+", re.IGNORECASE)
_PLAIN_NEG_NUMBER_RE = re.compile(r"^-\d+(?:\.\d+)?$")


def is_finite_number(val: Any) -> TypeGuard[int | float]:
    """Return True iff `val` is a non-boolean finite real number."""
    if val is None or isinstance(val, bool):
        return False
    if isinstance(val, (int, float, numbers.Real)):
        try:
            return math.isfinite(float(val))
        except (TypeError, ValueError, OverflowError):
            return False
    return False


def round_or_na(val: Any, ndigits: int = 2, default: Any = "N/A") -> Any:
    """Return rounded finite float or `default` when None/NaN/Inf."""
    if not is_finite_number(val):
        return default
    return round(float(val), ndigits)


def fmt_num(
    val: Any,
    fmt: str = ".2f",
    suffix: str = "",
    default: str = "N/A",
) -> str:
    """None-safe and NaN/Inf-safe numeric string formatter."""
    if not is_finite_number(val):
        return default
    return f"{float(val):{fmt}}{suffix}"


def preserve_val(val: Any) -> Any:
    """Preserve numeric 0 / 0.0 while mapping only None or non-finite floats to empty string."""
    if val is None:
        return ""
    if isinstance(val, float) and not math.isfinite(val):
        return ""
    return val


def normalize_doi_and_url(raw_doi: Any) -> Tuple[str, str]:
    """Strip existing DOI URL / 'doi:' prefixes so DOI URLs are never double-prefixed."""
    text = str(raw_doi or "").strip()
    if not text:
        return "", ""
    clean_doi = _DOI_PREFIX_RE.sub("", text).strip()
    if not clean_doi:
        return "", ""
    return clean_doi, f"https://doi.org/{clean_doi}"


def neutralize_csv_cell(val: Any) -> Any:
    """
    Neutralize spreadsheet CSV formula injection (`=`, `+`, `-`, `@`, `\\t`, `\\r`)
    while preserving genuine numeric values (including negative floats like `-0.035`).
    """
    if val is None:
        return ""
    if is_finite_number(val):
        return val
    if isinstance(val, float):
        return ""
    s = xml_clean(val)
    if not s:
        return s
    first = s[0]
    if first in ("=", "+", "@", "\t", "\r"):
        return f"'{s}"
    if first == "-" and not _PLAIN_NEG_NUMBER_RE.match(s):
        return f"'{s}"
    return s


def neutralize_csv_row(row: Sequence[Any]) -> List[Any]:
    """Apply `neutralize_csv_cell` across every cell in a CSV row."""
    return [neutralize_csv_cell(c) for c in row]


def format_failure_mode(mode: Optional[str]) -> str:
    """Format raw machine failure mode token into publication-grade human phrasing without underscores."""
    if not mode or str(mode).strip().lower() in ("none", "", "null", "n/a"):
        return "None"
    clean = str(mode).replace("_", " ").strip().title()
    if "Dendritic" in clean and "Circuit" not in clean:
        clean = "Dendritic Short Circuit"
    return clean


# Backward-compatible underscore aliases
_is_finite_number = is_finite_number
_round_or_na = round_or_na
_fmt_num = fmt_num
_preserve_val = preserve_val
_normalize_doi_and_url = normalize_doi_and_url
_neutralize_csv_cell = neutralize_csv_cell
_neutralize_csv_row = neutralize_csv_row
_format_failure_mode = format_failure_mode

__all__ = [
    "fmt_num",
    "format_failure_mode",
    "is_finite_number",
    "neutralize_csv_cell",
    "neutralize_csv_row",
    "normalize_doi_and_url",
    "preserve_val",
    "round_or_na",
    "_fmt_num",
    "_format_failure_mode",
    "_is_finite_number",
    "_neutralize_csv_cell",
    "_neutralize_csv_row",
    "_normalize_doi_and_url",
    "_preserve_val",
    "_round_or_na",
]
