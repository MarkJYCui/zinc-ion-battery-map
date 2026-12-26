"""
Shared UI security, numeric/text formatting, ESOL bounds, DOI validation,
and persistent expander helpers for the Autonomous ZIB MAP Streamlit Dashboard.
"""

from __future__ import annotations

import html
import math
import re
from typing import Any, Literal, Optional, Tuple, Union
from urllib.parse import quote

import streamlit as st

DEFAULT_DOE_SAMPLES: int = 3
RACK_DEFAULT_VOLUME_UL: dict[str, float] = {
    "24-vial rack": 2000.0,
    "96-well plate": 200.0,
}
RACK_MAX_WELLS: dict[str, int] = {
    "24-vial rack": 24,
    "96-well plate": 96,
}

_DOI_PREFIX_RE = re.compile(
    r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)",
    re.IGNORECASE,
)
_DOI_STRICT_RE = re.compile(r"^10\.\d{4,9}/[^\s\"'<>\\]+$")
_SAFE_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def escape_html(val: Any) -> str:
    """Safely escape untrusted values for HTML text and attribute interpolation."""
    if val is None:
        return ""
    return html.escape(str(val), quote=True)


def escape_with_safe_bold(text: Any) -> str:
    """Escape untrusted text for HTML interpolation, then promote markdown `**bold**` safely."""
    escaped = escape_html(text)
    return _SAFE_BOLD_RE.sub(r"<strong>\1</strong>", escaped)


def safe_float_or_none(val: Any) -> Optional[float]:
    """Convert a scalar or table cell value to a finite float or None (handling NaN/blank/bool safely)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped or stripped.lower() in {"nan", "none", "null", "n/a", "-"}:
            return None
        val = stripped
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def fmt_metric(val: Any, fmt: str = ".1f", suffix: str = "") -> str:
    """Safely format an optional finite numeric metric, returning `'N/A'` for None/NaN/inf/bool."""
    num = safe_float_or_none(val)
    if num is None:
        return "N/A"
    return f"{num:{fmt}}{suffix}"


def is_unspecified_text(val: Any) -> bool:
    """Return True when a field is None, blank, or denotes an unspecified/not-reported value."""
    if val is None:
        return True
    text = str(val).strip().lower()
    return not text or "unspecified" in text or "not reported" in text


def compute_esol_saturation_bounds(
    logs: Optional[float],
    *,
    esol_applicable: bool = True,
    safety_fraction: float = 0.80,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute `(theoretical_saturation_mM, safety_ceiling_mM)` from Delaney ESOL `LogS`.

    Returns `(None, None)` when outside the ESOL applicability domain or when `logs`
    is None, non-finite, or overflows floating-point exponentiation.
    """
    if not esol_applicable:
        return (None, None)
    logs_num = safe_float_or_none(logs)
    if logs_num is None:
        return (None, None)
    try:
        sat_mm = round((10.0 ** logs_num) * 1000.0, 1)
    except OverflowError:
        return (None, None)
    if not math.isfinite(sat_mm):
        return (None, None)
    ceiling_mm = round(float(safety_fraction) * sat_mm, 1)
    return (sat_mm, ceiling_mm)


def validate_doi(doi: Any) -> Optional[str]:
    """
    Validate and normalize a DOI string strictly against `^10.\\d{4,9}/\\S+$`.
    Rejects whitespace, quotes, HTML brackets, backslashes, control characters,
    and non-DOI schemes such as `javascript:`.
    Returns the normalized bare DOI (e.g. '10.3390/batteries10030097') or None.
    """
    if not doi or not isinstance(doi, str):
        return None
    cleaned = _DOI_PREFIX_RE.sub("", doi.strip()).strip()
    if not cleaned or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return None
    if not _DOI_STRICT_RE.fullmatch(cleaned):
        return None
    return cleaned


def build_safe_doi_url(doi: Any) -> Optional[str]:
    """Return a strictly validated HTTPS doi.org URL or None if the DOI is invalid."""
    norm = validate_doi(doi)
    if not norm:
        return None
    encoded = quote(norm, safe="/:.-_()")
    return f"https://doi.org/{encoded}"


def _mirror_expander_state(state_key: str) -> None:
    """Callback mirroring the expander widget's live boolean into persistent session storage."""
    store: dict[str, bool] = st.session_state.setdefault("_expander_open_states", {})
    if state_key in st.session_state:
        store[state_key] = bool(st.session_state[state_key])


def persistent_expander(
    label: str,
    state_key: str,
    default_expanded: bool = False,
    *,
    icon: Optional[str] = None,
    type: Literal["default", "compact", "step"] = "default",
    width: Union[Literal["stretch"], int] = "stretch",
) -> Any:
    """
    Streamlit 1.68 persistent expander wrapper preserving user open/closed state
    across language switches, dynamic label updates, upstream reruns, and conditional
    tab unmounting/remounting (`if tab.open:`).

    Uses a stable `key`, constant `expanded=False` (preventing element_id churn),
    and an `on_change` callback mirroring into `st.session_state["_expander_open_states"]`.
    Returns an `ExpanderContainer` with a live boolean `.open` property for lazy rendering.
    """
    store: dict[str, bool] = st.session_state.setdefault("_expander_open_states", {})
    label_store: dict[str, str] = st.session_state.setdefault("_expander_last_labels", {})

    if state_key not in store:
        store[state_key] = bool(default_expanded)

    prev_label = label_store.get(state_key)
    label_changed = prev_label is not None and prev_label != label
    label_store[state_key] = label

    if state_key not in st.session_state or label_changed:
        st.session_state[state_key] = bool(store[state_key])
    else:
        store[state_key] = bool(st.session_state[state_key])

    return st.expander(
        label,
        expanded=False,
        key=state_key,
        icon=icon,
        type=type,
        width=width,
        on_change=_mirror_expander_state,
        args=(state_key,),
    )
