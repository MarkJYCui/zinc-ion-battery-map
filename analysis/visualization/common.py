"""Shared security, JSON sanitization, unit-conversion, decimation, EIS normalization,
and theme-agnostic Plotly layout helpers for `analysis/visualization/*`.
"""

from __future__ import annotations

import html
import json
import math
import numbers
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, TypeGuard, Union

import numpy as np
import plotly.graph_objects as go

from analysis.techniques.eis import (
    find_eis_semicircle_apex_index,
    normalize_eis_arrays as _eis_normalize_arrays,
)
from exports.formatting import format_failure_mode as format_failure_mode_label
from models import ElectrochemicalAnalysisReport

MAX_PLOT_POINTS = 10000
_MAX_PLOT_POINTS = MAX_PLOT_POINTS


def esc(val: Any) -> str:
    """HTML-escape any dynamic interpolation with attribute-quote safety."""
    if val is None:
        return ""
    return html.escape(str(val), quote=True)


def is_finite_num(val: Any) -> TypeGuard[int | float]:
    """Return True iff `val` is a non-boolean finite real number (including NumPy scalars)."""
    if val is None or isinstance(val, bool):
        return False
    if isinstance(val, (int, float, np.number, numbers.Real)):
        try:
            return math.isfinite(float(val))
        except (TypeError, ValueError, OverflowError):
            return False
    return False


def fmt_num(
    val: Any,
    fmt: str = ".2f",
    suffix: str = "",
    default: str = "N/A",
) -> str:
    """None-safe and NaN/Inf-safe numeric formatter returning `default` on missing values."""
    if not is_finite_num(val):
        return default
    return f"{float(val):{fmt}}{suffix}"


def fmt_int(val: Any, default: str = "N/A") -> str:
    """None-safe integer formatter returning `default` on missing values."""
    if not is_finite_num(val):
        return default
    return f"{int(round(float(val)))}"


def sanitize_filename_stem(raw: Any, default: str = "sample") -> str:
    """Restrict generated dashboard filename stems to a strict safe allowlist."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or ""))
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned.strip("._-")
    return cleaned or default


def sanitize_json_payload(obj: Any) -> Any:
    """Recursively convert NumPy types and replace NaN/Inf floats with None for strict JSON."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, np.ndarray):
        return [sanitize_json_payload(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_json_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_payload(v) for v in obj]
    return obj


def safe_json_for_script(obj: Any) -> str:
    """Serialize an object to strict RFC-8259 JSON safe for embedding inside <script> tags."""
    payload = sanitize_json_payload(obj)
    raw = json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return (
        raw.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def hours_to_time_unit(hours: float, time_unit: Optional[str]) -> float:
    """Convert a duration in hours into the dataset's `display_time` axis unit."""
    unit = (time_unit or "h").strip().lower()
    if unit in ("s", "sec", "secs", "second", "seconds"):
        return float(hours) * 3600.0
    if unit in ("min", "mins", "minute", "minutes"):
        return float(hours) * 60.0
    if unit in ("d", "day", "days"):
        return float(hours) / 24.0
    return float(hours)


def decimate_xy_minmax(
    x_seq: Optional[Union[Sequence[Any], np.ndarray[Any, Any]]],
    y_seq: Optional[Union[Sequence[Any], np.ndarray[Any, Any]]],
    max_pts: int = MAX_PLOT_POINTS,
) -> Tuple[List[float], List[float], bool]:
    """
    Vectorized NumPy min/max envelope decimation preserving spikes and chronological order.

    Filters out non-finite (`NaN`/`Inf`) pairs before binning so `NaN` entries never mask
    short-circuit drops or passivation spikes and never leak invalid JSON literals.

    Returns:
        `(plot_x, plot_y, use_webgl)` where `use_webgl` is True whenever the finite series
        exceeded `max_pts` and was decimated.
    """
    if x_seq is None or y_seq is None or len(x_seq) == 0 or len(y_seq) == 0:
        return [], [], False

    n_raw = min(len(x_seq), len(y_seq))
    if n_raw == 0:
        return [], [], False

    try:
        x_arr: np.ndarray[Any, Any] = np.asarray(x_seq[:n_raw], dtype=float)
        y_arr: np.ndarray[Any, Any] = np.asarray(y_seq[:n_raw], dtype=float)
    except (TypeError, ValueError):
        xs: List[float] = []
        ys: List[float] = []
        for xv, yv in zip(x_seq[:n_raw], y_seq[:n_raw]):
            if is_finite_num(xv) and is_finite_num(yv):
                xs.append(float(xv))
                ys.append(float(yv))
        x_arr = np.asarray(xs, dtype=float)
        y_arr = np.asarray(ys, dtype=float)

    fin = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_fin = x_arr[fin]
    y_fin = y_arr[fin]
    n_fin = len(y_fin)
    if n_fin == 0:
        return [], [], False

    if n_fin <= max_pts:
        return [float(v) for v in x_fin.tolist()], [float(v) for v in y_fin.tolist()], False

    n_bins = max(1, int(max_pts) // 2)
    bin_w = n_fin // n_bins
    if bin_w < 2:
        return [float(v) for v in x_fin.tolist()], [float(v) for v in y_fin.tolist()], True

    main_n = n_bins * bin_w
    y_2d = y_fin[:main_n].reshape(n_bins, bin_w)
    min_local = np.argmin(y_2d, axis=1)
    max_local = np.argmax(y_2d, axis=1)
    offsets = np.arange(n_bins, dtype=np.int64) * bin_w
    idx_min = offsets + min_local
    idx_max = offsets + max_local

    first = np.minimum(idx_min, idx_max)
    second = np.maximum(idx_min, idx_max)
    pairs = np.column_stack((first, second)).ravel()

    if main_n < n_fin:
        tail = y_fin[main_n:]
        t_min = main_n + int(np.argmin(tail))
        t_max = main_n + int(np.argmax(tail))
        tail_idx = [t_min, t_max] if t_min <= t_max else [t_max, t_min]
        pairs = np.concatenate((pairs, np.asarray(tail_idx, dtype=np.int64)))

    keep_mask = np.empty(len(pairs), dtype=bool)
    keep_mask[0] = True
    if len(pairs) > 1:
        keep_mask[1:] = pairs[1:] != pairs[:-1]
    sel = pairs[keep_mask]

    return [float(v) for v in x_fin[sel].tolist()], [float(v) for v in y_fin[sel].tolist()], True


def extract_normalized_eis_arrays(
    report: ElectrochemicalAnalysisReport,
) -> Tuple[List[float], List[float], List[float]]:
    """
    Extract and normalize EIS Nyquist arrays `(Z', -Z'', freq_hz)` by delegating directly
    to `analysis.techniques.eis.normalize_eis_arrays(..., min_points=1)`.
    """
    d = report.processed_data
    meta = d.metadata if (hasattr(d, "metadata") and isinstance(d.metadata, dict)) else {}
    zr_raw = meta.get("z_real_ohm") or []
    zi_raw = meta.get("z_imag_ohm") or []
    freq_raw = meta.get("frequency_hz") or []
    if not zr_raw or not zi_raw:
        return [], [], []

    n = min(len(zr_raw), len(zi_raw))
    freq_slice: Optional[Sequence[Any]] = freq_raw[:n] if len(freq_raw) >= n else None
    zr, neg_zi, freq, has_freq = _eis_normalize_arrays(
        freq_slice,
        zr_raw[:n],
        zi_raw[:n],
        sign_convention=meta.get("z_imag_sign_convention"),
        min_points=1,
    )
    if len(zr) == 0:
        return [], [], []
    return (
        [float(v) for v in zr.tolist()],
        [float(v) for v in neg_zi.tolist()],
        [float(v) for v in freq.tolist()] if has_freq else [],
    )


def resolve_eis_apex_index(
    zr: Sequence[float],
    neg_zi: Sequence[float],
    freq: Sequence[float],
    eis: Any,
) -> Optional[int]:
    """
    Locate the high/mid-frequency semicircle apex index, preferring exact match to
    `eis.characteristic_frequency_hz` and delegating peak detection to
    `analysis.techniques.eis.find_eis_semicircle_apex_index`.
    """
    n = len(zr)
    if n == 0 or len(neg_zi) != n:
        return None

    if (
        eis is not None
        and is_finite_num(getattr(eis, "characteristic_frequency_hz", None))
        and float(eis.characteristic_frequency_hz) > 0.0
        and len(freq) == n
    ):
        f_arr = np.asarray(freq, dtype=float)
        pos_mask = f_arr > 0.0
        if np.any(pos_mask):
            target_log_f = math.log10(float(eis.characteristic_frequency_hz))
            diffs = np.full(n, np.inf, dtype=float)
            diffs[pos_mask] = np.abs(np.log10(f_arr[pos_mask]) - target_log_f)
            return int(np.argmin(diffs))

    return find_eis_semicircle_apex_index(neg_zi)


def apply_theme_agnostic_layout(
    fig: go.Figure,
    *,
    title: str,
    xaxis: Dict[str, Any],
    yaxis: Dict[str, Any],
    height: int = 420,
    margin: Optional[Dict[str, int]] = None,
    **extra: Any,
) -> go.Figure:
    """Apply consistent theme-agnostic transparent layout (Streamlit Light/Dark safe)."""
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis=xaxis,
        yaxis=yaxis,
        height=height,
        margin=margin or dict(l=55, r=25, t=55, b=60),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        **extra,
    )
    return fig


def figure_to_dashboard_spec(
    div_id: str,
    fig: go.Figure,
    *,
    toolbar_html: str = "",
) -> Dict[str, Any]:
    """Convert a theme-agnostic `go.Figure` into a standalone HTML dashboard plot spec."""
    raw = fig.to_plotly_json()
    layout = dict(raw.get("layout") or {})
    layout.pop("height", None)
    layout.pop("template", None)
    layout["paper_bgcolor"] = "#ffffff"
    layout["plot_bgcolor"] = "#ffffff"
    spec: Dict[str, Any] = {
        "div_id": div_id,
        "data": list(raw.get("data") or []),
        "layout": layout,
    }
    if toolbar_html:
        spec["toolbar_html"] = toolbar_html
    return spec


# Backward-compatible underscore aliases
_esc = esc
_is_finite_num = is_finite_num
_fmt_num = fmt_num
_fmt_int = fmt_int
_sanitize_filename_stem = sanitize_filename_stem
_sanitize_json_payload = sanitize_json_payload
_safe_json_for_script = safe_json_for_script
_hours_to_time_unit = hours_to_time_unit
_decimate_xy_minmax = decimate_xy_minmax
_format_failure_mode_label = format_failure_mode_label
_normalize_eis_arrays = extract_normalized_eis_arrays
_find_eis_semicircle_apex_index = resolve_eis_apex_index

__all__ = [
    "MAX_PLOT_POINTS",
    "apply_theme_agnostic_layout",
    "decimate_xy_minmax",
    "esc",
    "extract_normalized_eis_arrays",
    "figure_to_dashboard_spec",
    "fmt_int",
    "fmt_num",
    "format_failure_mode_label",
    "hours_to_time_unit",
    "is_finite_num",
    "resolve_eis_apex_index",
    "safe_json_for_script",
    "sanitize_filename_stem",
    "sanitize_json_payload",
    "_MAX_PLOT_POINTS",
    "_decimate_xy_minmax",
    "_esc",
    "_find_eis_semicircle_apex_index",
    "_fmt_int",
    "_fmt_num",
    "_format_failure_mode_label",
    "_hours_to_time_unit",
    "_is_finite_num",
    "_normalize_eis_arrays",
    "_safe_json_for_script",
    "_sanitize_filename_stem",
    "_sanitize_json_payload",
]
