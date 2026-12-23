"""
Shared UI security, DOI validation, state persistence, and expander helpers
for the Autonomous ZIB MAP Streamlit Dashboard.
"""

from __future__ import annotations

import html
import re
from typing import Any, Optional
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


def escape_html(val: Any) -> str:
    """Safely escape untrusted values for HTML text and attribute interpolation."""
    if val is None:
        return ""
    return html.escape(str(val), quote=True)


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
    store = st.session_state.setdefault("_expander_open_states", {})
    if state_key in st.session_state:
        store[state_key] = bool(st.session_state[state_key])


def persistent_expander(
    label: str,
    state_key: str,
    default_expanded: bool = False,
    *,
    icon: Optional[str] = None,
    type: str = "default",
    width: Any = "stretch",
) -> Any:
    """
    Streamlit 1.68 persistent expander wrapper preserving user open/closed state
    across language switches, dynamic label updates, upstream reruns, and conditional
    tab unmounting/remounting (`if tab.open:`).

    Uses a stable `key`, constant `expanded=False` (preventing element_id churn),
    and an `on_change` callback mirroring into `st.session_state["_expander_open_states"]`.
    Returns an `ExpanderContainer` with a live boolean `.open` property for lazy rendering.
    """
    store = st.session_state.setdefault("_expander_open_states", {})
    label_store = st.session_state.setdefault("_expander_last_labels", {})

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
