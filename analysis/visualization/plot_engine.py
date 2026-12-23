"""
Interactive Plotly HTML Visualization Engine for Zinc-Ion Battery Characterization
and Constrained Multi-Objective Bayesian Optimization.

Generates hardened, self-contained HTML dashboards (both in-memory via `render_html`
and on-disk via `render_report`) as well as theme-agnostic Plotly Figure factories
for Streamlit Light/Dark mode compatibility.
"""

from __future__ import annotations

import html
import json
import math
import numbers
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import plotly.graph_objects as go
from scipy.signal import find_peaks

from analysis.processing.math_engine import MathEngine
from core.formulation_utils import compute_polytope_vertices
from models import (
    BOCandidateSuggestion,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    FormulatedCellResult,
    FormulationConstraints,
    FormulationPoint,
    NormalizedElectrochemicalData,
    OptimizationObservation,
)


# -----------------------------------------------------------------------------
# Shared Security, Formatting, Unit-Conversion & Decimation Helpers
# -----------------------------------------------------------------------------

_MAX_PLOT_POINTS = 10000


def _esc(val: Any) -> str:
    """HTML-escape any dynamic interpolation with attribute-quote safety."""
    if val is None:
        return ""
    return html.escape(str(val), quote=True)


def _is_finite_num(val: Any) -> bool:
    """Return True iff `val` is a non-boolean finite real number."""
    if val is None or isinstance(val, bool):
        return False
    if isinstance(val, (int, float, np.number, numbers.Real)):
        try:
            return math.isfinite(float(val))
        except (TypeError, ValueError, OverflowError):
            return False
    return False


def _fmt_num(
    val: Any,
    fmt: str = ".2f",
    suffix: str = "",
    default: str = "N/A",
) -> str:
    """None-safe and NaN/Inf-safe numeric formatter returning `default` on missing values."""
    if not _is_finite_num(val):
        return default
    return f"{float(val):{fmt}}{suffix}"


def _fmt_int(val: Any, default: str = "N/A") -> str:
    """None-safe integer formatter returning `default` on missing values."""
    if not _is_finite_num(val):
        return default
    return f"{int(round(float(val)))}"


def _sanitize_filename_stem(raw: Any, default: str = "sample") -> str:
    """Restrict generated dashboard filename stems to a strict safe allowlist."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or ""))
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned.strip("._-")
    return cleaned or default


def _sanitize_json_payload(obj: Any) -> Any:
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
        return [_sanitize_json_payload(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_payload(v) for v in obj]
    return obj


def _safe_json_for_script(obj: Any) -> str:
    """Serialize an object to strict RFC-8259 JSON safe for embedding inside <script> tags."""
    payload = _sanitize_json_payload(obj)
    raw = json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return (
        raw.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _hours_to_time_unit(hours: float, time_unit: Optional[str]) -> float:
    """Convert a duration in hours into the dataset's `display_time` axis unit."""
    unit = (time_unit or "h").strip().lower()
    if unit in ("s", "sec", "secs", "second", "seconds"):
        return float(hours) * 3600.0
    if unit in ("min", "mins", "minute", "minutes"):
        return float(hours) * 60.0
    if unit in ("d", "day", "days"):
        return float(hours) / 24.0
    return float(hours)


def _decimate_xy_minmax(
    x_seq: Optional[Sequence[Any]],
    y_seq: Optional[Sequence[Any]],
    max_pts: int = _MAX_PLOT_POINTS,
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
        x_arr = np.asarray(x_seq[:n_raw], dtype=float)
        y_arr = np.asarray(y_seq[:n_raw], dtype=float)
    except (TypeError, ValueError):
        # Fallback for sequences containing None or mixed types
        xs: List[float] = []
        ys: List[float] = []
        for xv, yv in zip(x_seq[:n_raw], y_seq[:n_raw]):
            if _is_finite_num(xv) and _is_finite_num(yv):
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
        return x_fin.tolist(), y_fin.tolist(), False

    n_bins = max(1, int(max_pts) // 2)
    bin_w = n_fin // n_bins
    if bin_w < 2:
        return x_fin.tolist(), y_fin.tolist(), True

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

    # Remove adjacent duplicate indices (e.g., constant bin where min_idx == max_idx)
    keep_mask = np.empty(len(pairs), dtype=bool)
    keep_mask[0] = True
    if len(pairs) > 1:
        keep_mask[1:] = pairs[1:] != pairs[:-1]
    sel = pairs[keep_mask]

    return x_fin[sel].tolist(), y_fin[sel].tolist(), True


def _resolve_active_symmetric_metric(symm: Any, field_name: str, fallback_attr: str) -> Any:
    """Resolve active-cycling metric respecting explicit Cycle-1 masked `None` values."""
    if symm is None:
        return None
    act = getattr(symm, "active_cycling_metrics", None)
    if act is not None:
        fields_set = getattr(act, "model_fields_set", None)
        if fields_set is not None:
            if field_name in fields_set:
                return getattr(act, field_name)
            if getattr(act, "active_cycles", None) == 0 and (
                getattr(symm, "short_circuit_detected", False)
                or getattr(symm, "soft_short_detected", False)
                or str(getattr(symm, "failure_mode", "none") or "none").lower() != "none"
            ):
                return None
        elif isinstance(act, dict) and field_name in act:
            return act[field_name]
    return getattr(symm, fallback_attr, None)


def _format_failure_mode_label(mode: Optional[str]) -> str:
    """Format machine failure mode tokens cleanly without underscores."""
    if not mode or str(mode).strip().lower() in ("none", "", "null", "n/a"):
        return "None"
    clean = str(mode).replace("_", " ").strip().title()
    if "Dendritic" in clean and "Circuit" not in clean:
        return "Dendritic Short Circuit"
    return clean


def _normalize_eis_arrays(
    report: ElectrochemicalAnalysisReport,
) -> Tuple[List[float], List[float], List[float]]:
    """
    Extract and normalize EIS Nyquist arrays `(Z', -Z'', freq_hz)` consistently across
    HTML dashboard and Plotly Figure renderers.

    Honors parser `metadata["z_imag_sign_convention"]` (`"negative_imag"` vs `"positive_imag"`),
    falling back to `O(N)` `np.median(zi) < 0` check, filters non-finite points, and sorts
    by descending frequency when frequency data matches array length.
    """
    d = report.processed_data
    meta = d.metadata if (hasattr(d, "metadata") and isinstance(d.metadata, dict)) else {}
    zr_raw = meta.get("z_real_ohm") or []
    zi_raw = meta.get("z_imag_ohm") or []
    freq_raw = meta.get("frequency_hz") or []

    if not zr_raw or not zi_raw:
        return [], [], []

    n = min(len(zr_raw), len(zi_raw))
    zr = np.asarray(zr_raw[:n], dtype=float)
    zi = np.asarray(zi_raw[:n], dtype=float)
    has_freq = len(freq_raw) >= n and n > 0
    freq = np.asarray(freq_raw[:n], dtype=float) if has_freq else np.array([], dtype=float)

    if has_freq:
        fin = np.isfinite(zr) & np.isfinite(zi) & np.isfinite(freq)
        zr = zr[fin]
        zi = zi[fin]
        freq = freq[fin]
    else:
        fin = np.isfinite(zr) & np.isfinite(zi)
        zr = zr[fin]
        zi = zi[fin]

    if len(zr) == 0:
        return [], [], []

    sign_conv = meta.get("z_imag_sign_convention")
    if sign_conv == "negative_imag":
        neg_zi = zi.copy()
    elif sign_conv == "positive_imag":
        neg_zi = -zi
    else:
        neg_zi = -zi if float(np.median(zi)) < 0.0 else zi.copy()
    neg_zi = np.where(neg_zi == 0.0, 0.0, neg_zi)

    if has_freq and len(freq) == len(zr):
        order = np.argsort(freq)[::-1]
        zr = zr[order]
        neg_zi = neg_zi[order]
        freq = freq[order]

    return zr.tolist(), neg_zi.tolist(), freq.tolist() if has_freq else []


def _find_eis_semicircle_apex_index(
    zr: Sequence[float],
    neg_zi: Sequence[float],
    freq: Sequence[float],
    eis: Any,
) -> Optional[int]:
    """
    Locate the high/mid-frequency semicircle apex index, robust to tall low-frequency
    Warburg diffusion tails.
    """
    n = len(zr)
    if n == 0 or len(neg_zi) != n:
        return None

    # Prefer exact match to EISAnalyzer's fitted characteristic_frequency_hz when frequencies exist
    if (
        eis is not None
        and _is_finite_num(getattr(eis, "characteristic_frequency_hz", None))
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

    neg_arr = np.asarray(neg_zi, dtype=float)

    # Skip leading HF inductive loop (neg_zi <= 0) if present
    start_idx = 0
    hf_limit = max(1, min(n - 1, n // 2 + 1))
    for k in range(hf_limit):
        if neg_arr[k] <= 0.0 < neg_arr[k + 1]:
            start_idx = k + 1
            break

    cap = neg_arr[start_idx:]
    if len(cap) >= 3:
        cap_span = float(np.max(cap) - np.min(cap))
        prom = max(0.03 * cap_span, 1e-6)
        peaks, _ = find_peaks(cap, prominence=prom)
        if len(peaks) > 0:
            return start_idx + int(peaks[0])
        interior_peaks = [
            k
            for k in range(1, len(cap) - 1)
            if cap[k] >= cap[k - 1]
            and cap[k] >= cap[k + 1]
            and (cap[k] > cap[k - 1] or cap[k] > cap[k + 1])
        ]
        if interior_peaks:
            return start_idx + interior_peaks[0]

    return start_idx + int(np.argmax(cap)) if len(cap) > 0 else 0


# -----------------------------------------------------------------------------
# Main Electrochemical & Bayesian Optimization Plot Engine
# -----------------------------------------------------------------------------

class ElectrochemicalPlotEngine:
    """Renders standalone interactive electrochemical analysis dashboards and BO figures."""

    def __init__(self, output_dir: Union[str, Path] = "reports"):
        # Defer directory creation until render_report() actually writes to disk (A6-07)
        self.output_dir = Path(output_dir)

    def render_html(self, report: ElectrochemicalAnalysisReport) -> str:
        """Render an interactive HTML dashboard completely in memory (zero disk writes)."""
        tech_val = report.technique.value if hasattr(report.technique, "value") else str(report.technique)
        try:
            tech = ElectrochemicalTechnique(tech_val) if isinstance(tech_val, str) else tech_val
        except ValueError:
            tech = report.technique

        if tech == ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC:
            return self._render_symmetric_dashboard(report)
        if tech == ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC:
            return self._render_asymmetric_dashboard(report)
        if tech == ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL:
            return self._render_full_cell_dashboard(report)
        if tech == ElectrochemicalTechnique.LSV:
            return self._render_lsv_dashboard(report)
        if tech == ElectrochemicalTechnique.EIS:
            return self._render_eis_dashboard(report)
        if tech == ElectrochemicalTechnique.CV:
            return self._render_cv_dashboard(report)
        return self._render_generic_dashboard(report)

    def render_report(
        self,
        report: ElectrochemicalAnalysisReport,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Render and save an interactive HTML dashboard with path-traversal protection."""
        tech_val = report.technique.value if hasattr(report.technique, "value") else str(report.technique)
        if output_path is None:
            safe_name = _sanitize_filename_stem(report.sample_id, default="sample")
            safe_tech = _sanitize_filename_stem(tech_val, default="analysis")
            base_dir = self.output_dir.resolve()
            out_file = (base_dir / f"{safe_name}_{safe_tech}_dashboard.html").resolve()
            if not out_file.is_relative_to(base_dir):
                raise ValueError(f"Resolved dashboard path escapes output_dir: {out_file}")
        else:
            out_file = Path(output_path)

        html_content = self.render_html(report)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html_content, encoding="utf-8")
        return out_file

    def _render_symmetric_dashboard(self, report: ElectrochemicalAnalysisReport) -> str:
        d = report.processed_data
        symm = report.symmetric_cell
        t_unit = d.time_unit or "h"

        # Vectorized NaN-safe min/max decimation & WebGL switch for >10k points (A6-08)
        plot_x, plot_y, use_gl = _decimate_xy_minmax(d.display_time, d.voltage_v, max_pts=_MAX_PLOT_POINTS)

        trace_v = {
            "x": plot_x,
            "y": plot_y,
            "type": "scattergl" if use_gl else "scatter",
            "mode": "lines",
            "name": "Voltage (V)",
            "line": {"color": "#1f77b4", "width": 1.5},
        }

        cyc_nums = [m.cycle_number for m in symm.cycle_metrics] if symm else []
        overpots = [m.overpotential_mv for m in symm.cycle_metrics] if symm else []
        hyst = [m.voltage_hysteresis_mv for m in symm.cycle_metrics] if symm else []

        trace_overpot = {
            "x": cyc_nums,
            "y": overpots,
            "type": "scatter",
            "mode": "lines+markers",
            "name": "Overpotential η (mV)",
            "line": {"color": "#d62728", "width": 2},
        }

        trace_hyst = {
            "x": cyc_nums,
            "y": hyst,
            "type": "scatter",
            "mode": "lines+markers",
            "name": "Hysteresis ΔV (mV)",
            "line": {"color": "#ff7f0e", "width": 1.5, "dash": "dash"},
        }

        # Drive status badge from ALL failure modes (never green STABLE on soft_short / passivation)
        tts = symm.total_test_summary if symm else None
        raw_fail_mode = (
            (tts.get("failure_mode") if tts is not None else None)
            or (symm.failure_mode if symm else "none")
        )
        fail_mode_l = str(raw_fail_mode or "none").strip().lower()

        if symm is None:
            status_badge = "<span style='color: #6c757d; font-weight: bold;'>NO DIAGNOSTIC DATA</span>"
        elif symm.short_circuit_detected or fail_mode_l in ("dendritic_short", "short_circuit"):
            status_badge = "<span style='color: #d9534f; font-weight: bold;'>DENDRITIC SHORT-CIRCUIT DETECTED</span>"
        elif symm.soft_short_detected or fail_mode_l == "soft_short":
            status_badge = "<span style='color: #d97706; font-weight: bold;'>SOFT SHORT-CIRCUIT DETECTED</span>"
        elif fail_mode_l in ("polarization_cut_off", "passivation"):
            status_badge = "<span style='color: #c92a2a; font-weight: bold;'>POLARIZATION CUT-OFF / PASSIVATION DETECTED</span>"
        elif fail_mode_l not in ("none", "", "null", "n/a"):
            status_badge = (
                f"<span style='color: #d9534f; font-weight: bold;'>"
                f"CELL FAILURE DETECTED ({_esc(_format_failure_mode_label(raw_fail_mode).upper())})"
                f"</span>"
            )
        else:
            status_badge = "<span style='color: #5cb85c; font-weight: bold;'>STABLE REVERSIBLE CYCLING</span>"

        # Adaptive Failure-Aware Cycling Windowing in display_time's actual unit (A6-05)
        xaxis_vt: Dict[str, Any] = {
            "title": {"text": f"Time ({t_unit})", "standoff": 14},
            "rangeslider": {"visible": True},
            "automargin": True,
        }

        shapes: List[Dict[str, Any]] = []
        diag_banner_html = ""

        has_failure = symm is not None and (
            symm.failure_time_hours is not None
            and (
                symm.short_circuit_detected
                or symm.soft_short_detected
                or fail_mode_l not in ("none", "", "null", "n/a")
            )
        )

        finite_t = [float(t) for t in d.display_time if _is_finite_num(t)] if d.display_time else []
        max_t = max(finite_t) if finite_t else 0.0

        if has_failure and symm is not None and _is_finite_num(symm.failure_time_hours):
            t_fail_h = float(symm.failure_time_hours)
            t_fail_display = _hours_to_time_unit(t_fail_h, t_unit)
            buffer_h = max(min(5.0, 0.25 * max(t_fail_h, 0.1)), 0.05 * t_fail_h)
            buffer_display = _hours_to_time_unit(buffer_h, t_unit)
            t_window_max = (
                min(round(t_fail_display + buffer_display, 4), max_t)
                if max_t > 0.0
                else round(t_fail_display + buffer_display, 4)
            )
            xaxis_vt["range"] = [0, t_window_max]

            shapes.append({
                "type": "line",
                "x0": t_fail_display,
                "x1": t_fail_display,
                "y0": 0,
                "y1": 1,
                "yref": "paper",
                "line": {"color": "#d62728", "width": 2, "dash": "dash"},
            })

            diag_text = tts.get("diagnostic_message") if tts is not None else None
            if not diag_text:
                cyc_str = f"Cycle {symm.failure_cycle}" if symm.failure_cycle is not None else "Cycle N/A"
                if symm.short_circuit_detected or fail_mode_l in ("dendritic_short", "short_circuit"):
                    diag_text = f"Dendrite Short-Circuit Detected at {t_fail_h:.2f} h ({cyc_str}) - Potential < 5 mV"
                elif symm.soft_short_detected or fail_mode_l == "soft_short":
                    diag_text = f"Soft Short-Circuit Detected at {t_fail_h:.2f} h ({cyc_str})"
                elif fail_mode_l in ("polarization_cut_off", "passivation"):
                    diag_text = f"Polarization Cut-Off / Passivation Detected at {t_fail_h:.2f} h ({cyc_str})"
                else:
                    diag_text = (
                        f"Failure Detected at {t_fail_h:.2f} h ({cyc_str}) - "
                        f"Mode: {_format_failure_mode_label(raw_fail_mode)}"
                    )

            diag_banner_html = f'<div class="plot-diag-banner">⚠️ {_esc(diag_text)}</div>'
        else:
            t_window_max = max_t

        init_24h_display = _hours_to_time_unit(24.0, t_unit)
        init_24h_max = round(min(init_24h_display, max_t), 4) if max_t > 0.0 else round(init_24h_display, 4)
        max_t_js = round(max_t, 4)

        if has_failure:
            toolbar_buttons_html = (
                f'<button type="button" class="plot-range-btn active" '
                f"onclick=\"setPlotVtRange(this, 'plot_vt', [0, {t_window_max}], false)\">0 to Failure (Auto)</button>\n"
                f'                <button type="button" class="plot-range-btn" '
                f"onclick=\"setPlotVtRange(this, 'plot_vt', [0, {max_t_js}], true)\">Full Test</button>\n"
                f'                <button type="button" class="plot-range-btn" '
                f"onclick=\"setPlotVtRange(this, 'plot_vt', [0, {init_24h_max}], false)\">Initial 24h</button>"
            )
        else:
            toolbar_buttons_html = (
                f'<button type="button" class="plot-range-btn active" '
                f"onclick=\"setPlotVtRange(this, 'plot_vt', [0, {max_t_js}], true)\">Full Test (Auto)</button>\n"
                f'                <button type="button" class="plot-range-btn" '
                f"onclick=\"setPlotVtRange(this, 'plot_vt', [0, {init_24h_max}], false)\">Initial 24h</button>"
            )

        toolbar_html = f"""
        <div class="plot-toolbar-wrapper">
            <div class="plot-toolbar" role="group" aria-label="Time Range Selector">
                {toolbar_buttons_html}
            </div>
            {diag_banner_html}
        </div>
        """

        # Use median active |j| in title (fixes negative cathodic-first or 0.00 rest titles)
        curr_dens = 0.0
        if d.current_density_ma_cm2:
            j_arr = np.asarray(
                [float(v) for v in d.current_density_ma_cm2 if _is_finite_num(v)],
                dtype=float,
            )
            if len(j_arr) > 0:
                abs_j = np.abs(j_arr)
                active_j = abs_j[abs_j > 1e-4]
                curr_dens = float(np.median(active_j)) if len(active_j) > 0 else float(np.median(abs_j))

        layout_vt: Dict[str, Any] = {
            "title": {
                "text": f"Galvanostatic Voltage Profile ({curr_dens:.2f} mA/cm²)",
                "x": 0.5,
                "xanchor": "center",
                "y": 0.95,
                "yanchor": "top",
            },
            "xaxis": xaxis_vt,
            "yaxis": {"title": "Cell Potential vs Zn/Zn²⁺ (V)", "automargin": True},
            "template": "plotly_white",
            "margin": {"t": 55, "b": 75, "l": 65, "r": 30},
        }
        if shapes:
            layout_vt["shapes"] = shapes

        plots = [
            {
                "div_id": "plot_vt",
                "toolbar_html": toolbar_html,
                "data": [trace_v],
                "layout": layout_vt,
            },
            {
                "div_id": "plot_overpot",
                "data": [trace_overpot, trace_hyst],
                "layout": {
                    "title": {
                        "text": "Zinc Stripping/Plating Overpotential & Hysteresis Evolution",
                        "x": 0.5,
                        "xanchor": "center",
                    },
                    "xaxis": {"title": {"text": "Cycle Number", "standoff": 10}, "automargin": True},
                    "yaxis": {"title": "Overpotential / Hysteresis (mV)", "automargin": True},
                    "legend": {
                        "orientation": "h",
                        "yanchor": "top",
                        "y": -0.25,
                        "xanchor": "center",
                        "x": 0.5,
                    },
                    "margin": {"t": 55, "b": 95, "l": 65, "r": 30},
                    "template": "plotly_white",
                },
            },
        ]

        # Surface active_cycling_metrics alongside total test duration (None-safe)
        act_h = _resolve_active_symmetric_metric(symm, "active_lifespan_hours", "total_lifespan_hours")
        act_cyc = _resolve_active_symmetric_metric(symm, "active_cycles", "total_cycles")
        act_op = _resolve_active_symmetric_metric(symm, "mean_overpotential_mv", "mean_overpotential_mv")
        act_hyst = _resolve_active_symmetric_metric(symm, "mean_hysteresis_mv", "mean_hysteresis_mv")
        tot_h = symm.total_lifespan_hours if symm is not None else None
        tot_cyc = symm.total_cycles if symm is not None else None
        area_val = report.geometry.area_cm2 if report.geometry is not None else None

        summary_html = f"""
        <div class="metrics-card">
            <h3>Diagnostic Performance Summary</h3>
            <p><strong>Cell Status:</strong> {status_badge}</p>
            <p><strong>Active Cycling Lifespan:</strong> {_esc(_fmt_num(act_h, '.2f', ' h'))} ({_esc(_fmt_int(act_cyc))} active cycles)</p>
            <p><strong>Total Test Duration:</strong> {_esc(_fmt_num(tot_h, '.2f', ' h'))} ({_esc(_fmt_int(tot_cyc))} total cycles)</p>
            <p><strong>Mean Overpotential (η):</strong> {_esc(_fmt_num(act_op, '.2f', ' mV'))}</p>
            <p><strong>Mean Hysteresis (ΔV):</strong> {_esc(_fmt_num(act_hyst, '.2f', ' mV'))}</p>
            <p><strong>Active Area:</strong> {_esc(_fmt_num(area_val, '.3f', ' cm²'))}</p>
        </div>
        """

        return self._generate_html_container(report, summary_html, plots)

    def _render_asymmetric_dashboard(self, report: ElectrochemicalAnalysisReport) -> str:
        d = report.processed_data
        asymm = report.asymmetric_cell

        cyc_nums = [m.cycle_number for m in asymm.cycle_metrics] if asymm else []
        ces = [m.coulombic_efficiency_percent for m in asymm.cycle_metrics] if asymm else []
        nucs = [m.nucleation_overpotential_mv for m in asymm.cycle_metrics] if asymm else []

        trace_ce = {
            "x": cyc_nums,
            "y": ces,
            "type": "scatter",
            "mode": "lines+markers",
            "name": "Coulombic Efficiency (%)",
            "line": {"color": "#2ca02c", "width": 2},
        }

        trace_nuc = {
            "x": cyc_nums,
            "y": nucs,
            "type": "scatter",
            "mode": "lines+markers",
            "name": "Nucleation Overpotential (mV)",
            "line": {"color": "#9467bd", "width": 1.5, "dash": "dash"},
        }

        plot_x, plot_y, use_gl = _decimate_xy_minmax(d.display_time, d.voltage_v, max_pts=_MAX_PLOT_POINTS)
        trace_v = {
            "x": plot_x,
            "y": plot_y,
            "type": "scattergl" if use_gl else "scatter",
            "mode": "lines",
            "name": "Voltage (V)",
            "line": {"color": "#1f77b4"},
        }

        valid_ces = [float(v) for v in ces if _is_finite_num(v)]
        ce_max = max(105.0, max(valid_ces) + 5.0) if valid_ces else 105.0

        plots = [
            {
                "div_id": "plot_ce",
                "data": [trace_ce],
                "layout": {
                    "title": {
                        "text": "Coulombic Efficiency (CE) Retention across Plating/Stripping Cycles",
                        "x": 0.5,
                        "xanchor": "center",
                    },
                    "xaxis": {"title": "Cycle Number", "automargin": True},
                    "yaxis": {"title": "Coulombic Efficiency (%)", "range": [0, min(150.0, ce_max)], "automargin": True},
                    "margin": {"t": 55, "b": 60, "l": 65, "r": 30},
                    "template": "plotly_white",
                },
            },
            {
                "div_id": "plot_nuc",
                "data": [trace_nuc],
                "layout": {
                    "title": {
                        "text": "Zinc Nucleation Overpotential Evolution",
                        "x": 0.5,
                        "xanchor": "center",
                    },
                    "xaxis": {"title": "Cycle Number", "automargin": True},
                    "yaxis": {"title": "Nucleation Overpotential (mV)", "automargin": True},
                    "margin": {"t": 55, "b": 60, "l": 65, "r": 30},
                    "template": "plotly_white",
                },
            },
            {
                "div_id": "plot_vt",
                "data": [trace_v],
                "layout": {
                    "title": {
                        "text": "Asymmetric Cell Plating/Stripping Profiles",
                        "x": 0.5,
                        "xanchor": "center",
                    },
                    "xaxis": {"title": f"Time ({d.time_unit})", "automargin": True},
                    "yaxis": {"title": "Potential vs Zn/Zn²⁺ (V)", "automargin": True},
                    "margin": {"t": 55, "b": 60, "l": 65, "r": 30},
                    "template": "plotly_white",
                },
            },
        ]

        warn_html = ""
        if asymm and asymm.warnings:
            joined = "; ".join(asymm.warnings)
            warn_html = f'<p style="color:#c92a2a;"><strong>Warnings:</strong> {_esc(joined)}</p>'

        summary_html = f"""
        <div class="metrics-card">
            <h3>Asymmetric Plating/Stripping Metrics</h3>
            <p><strong>Average CE:</strong> {_esc(_fmt_num(asymm.average_ce_percent if asymm else None, '.2f', '%'))}</p>
            <p><strong>Final CE:</strong> {_esc(_fmt_num(asymm.final_ce_percent if asymm else None, '.2f', '%'))}</p>
            <p><strong>Mean Nucleation Overpotential:</strong> {_esc(_fmt_num(asymm.mean_nucleation_overpotential_mv if asymm else None, '.2f', ' mV'))}</p>
            <p><strong>Cumulative Plating Capacity:</strong> {_esc(_fmt_num(asymm.cumulative_capacity_mah_cm2 if asymm else None, '.2f', ' mAh/cm²'))}</p>
            {warn_html}
        </div>
        """

        return self._generate_html_container(report, summary_html, plots)

    def _render_full_cell_dashboard(self, report: ElectrochemicalAnalysisReport) -> str:
        d = report.processed_data
        fc = report.full_cell
        cap_unit = (fc.capacity_unit if (fc and fc.capacity_unit) else "mAh/g")

        ce_series = [
            float(v) if _is_finite_num(v) else None
            for v in (fc.coulombic_efficiencies if (fc and fc.coulombic_efficiencies) else [])
        ]
        valid_ces = [v for v in ce_series if v is not None]

        trace_cap = {
            "x": fc.cycle_numbers if fc else [],
            "y": fc.discharge_capacities_mah_g if fc else [],
            "type": "scatter",
            "mode": "lines+markers",
            "name": f"Discharge Capacity ({cap_unit})",
            "line": {"color": "#1f77b4", "width": 2},
            "marker": {"symbol": "circle", "size": 6, "color": "#1f77b4"},
            "yaxis": "y1",
        }

        trace_ce = {
            "x": fc.cycle_numbers if fc else [],
            "y": ce_series,
            "type": "scatter",
            "mode": "lines+markers",
            "name": "Coulombic Efficiency (%)",
            "line": {"color": "#ff7f0e", "width": 1.5, "dash": "dot"},
            "marker": {"symbol": "diamond", "size": 6, "color": "#ff7f0e"},
            "yaxis": "y2",
        }

        min_ce = min(valid_ces) if valid_ces else 80.0
        max_ce = max(valid_ces) if valid_ces else 100.0
        y2_min = max(0.0, min(80.0, min_ce - 5.0))
        y2_max = min(150.0, max(105.0, max_ce + 5.0))

        plots = [
            {
                "div_id": "plot_cap",
                "data": [trace_cap, trace_ce],
                "layout": {
                    "title": {
                        "text": "Full Cell Specific Capacity & Coulombic Efficiency vs Cycle",
                        "x": 0.5,
                        "xanchor": "center",
                    },
                    "xaxis": {"title": {"text": "Cycle Number", "standoff": 10}, "showgrid": True, "automargin": True},
                    "yaxis": {"title": f"Discharge Capacity ({cap_unit})", "side": "left", "showgrid": True, "automargin": True},
                    "yaxis2": {
                        "title": "Coulombic Efficiency (%)",
                        "overlaying": "y",
                        "side": "right",
                        "showgrid": False,
                        "range": [y2_min, y2_max],
                        "automargin": True,
                    },
                    "hovermode": "x unified",
                    "legend": {"orientation": "h", "yanchor": "top", "y": -0.25, "xanchor": "center", "x": 0.5},
                    "margin": {"t": 60, "b": 95, "l": 65, "r": 65},
                    "template": "plotly_white",
                },
            },
        ]

        is_summary = bool(d.metadata.get("is_cycle_summary", False)) if d.metadata else False
        if not is_summary and len(d.voltage_v) > (len(fc.cycle_numbers) if fc else 1):
            plot_x, plot_y, use_gl = _decimate_xy_minmax(d.display_time, d.voltage_v, max_pts=_MAX_PLOT_POINTS)
            trace_v = {
                "x": plot_x,
                "y": plot_y,
                "type": "scattergl" if use_gl else "scatter",
                "mode": "lines",
                "name": "Cell Voltage (V)",
                "line": {"color": "#1f77b4"},
            }
            plots.append({
                "div_id": "plot_vt",
                "data": [trace_v],
                "layout": {
                    "title": {
                        "text": "Full Cell Galvanostatic Voltage Curve",
                        "x": 0.5,
                        "xanchor": "center",
                    },
                    "xaxis": {"title": f"Time ({d.time_unit})", "automargin": True},
                    "yaxis": {"title": "Cell Voltage (V)", "automargin": True},
                    "margin": {"t": 55, "b": 60, "l": 65, "r": 30},
                    "template": "plotly_white",
                },
            })

        ee_val = None
        if fc is not None:
            ee_val = (
                fc.average_energy_efficiency_percent
                if fc.average_energy_efficiency_percent is not None
                else fc.energy_efficiency_percent
            )
        warn_html = ""
        if fc and fc.warnings:
            warn_html = f'<p style="color:#c92a2a;"><strong>Warnings:</strong> {_esc("; ".join(fc.warnings))}</p>'

        summary_html = f"""
        <div class="metrics-card">
            <h3>Full Cell Performance Summary</h3>
            <p><strong>Initial Capacity:</strong> {_esc(_fmt_num(fc.initial_discharge_capacity_mah_g if fc else None, '.2f', f' {cap_unit}'))}</p>
            <p><strong>Final Capacity:</strong> {_esc(_fmt_num(fc.final_discharge_capacity_mah_g if fc else None, '.2f', f' {cap_unit}'))}</p>
            <p><strong>Capacity Retention:</strong> {_esc(_fmt_num(fc.capacity_retention_percent if fc else None, '.2f', '%'))}</p>
            <p><strong>Average CE:</strong> {_esc(_fmt_num(fc.average_coulombic_efficiency_percent if fc else None, '.2f', '%'))}</p>
            <p><strong>Average EE:</strong> {_esc(_fmt_num(ee_val, '.2f', '%'))}</p>
            {warn_html}
        </div>
        """

        return self._generate_html_container(report, summary_html, plots)

    def _render_lsv_dashboard(self, report: ElectrochemicalAnalysisReport) -> str:
        d = report.processed_data
        lsv = report.lsv

        v_plot, j_plot, use_gl = _decimate_xy_minmax(d.voltage_v, d.current_density_ma_cm2, max_pts=_MAX_PLOT_POINTS)
        trace_type = "scattergl" if use_gl else "scatter"

        trace_j = {
            "x": v_plot,
            "y": j_plot,
            "type": trace_type,
            "mode": "lines",
            "name": "Linear Polarization j (mA/cm²)",
            "line": {"color": "#d62728", "width": 2},
        }

        j_abs = np.abs(np.asarray(j_plot, dtype=float)) if j_plot else np.array([], dtype=float)
        log_j = np.round(np.log10(np.maximum(j_abs, 1e-8)), 4).tolist() if len(j_abs) > 0 else []

        trace_tafel = {
            "x": v_plot,
            "y": log_j,
            "type": trace_type,
            "mode": "lines",
            "name": "log₁₀ |j| (mA/cm²)",
            "line": {"color": "#9467bd", "width": 2},
        }

        plots = [
            {
                "div_id": "plot_lsv",
                "data": [trace_j],
                "layout": {
                    "title": {
                        "text": "Linear Sweep Voltammetry (LSV) Polarization Curve",
                        "x": 0.5,
                        "xanchor": "center",
                    },
                    "xaxis": {"title": "Potential vs Zn/Zn²⁺ (V)", "automargin": True},
                    "yaxis": {"title": "Current Density j (mA/cm²)", "automargin": True},
                    "margin": {"t": 55, "b": 60, "l": 65, "r": 30},
                    "template": "plotly_white",
                },
            },
            {
                "div_id": "plot_tafel",
                "data": [trace_tafel],
                "layout": {
                    "title": {
                        "text": "Tafel Kinetics Plot (log₁₀ |j| vs Potential)",
                        "x": 0.5,
                        "xanchor": "center",
                    },
                    "xaxis": {"title": "Potential vs Zn/Zn²⁺ (V)", "automargin": True},
                    "yaxis": {"title": "log₁₀ |j| (mA/cm²)", "automargin": True},
                    "margin": {"t": 55, "b": 60, "l": 65, "r": 30},
                    "template": "plotly_white",
                },
            },
        ]

        her_str = _fmt_num(lsv.her_onset_potential_v if lsv else None, ".4f", " V")
        her_thr_str = _fmt_num(lsv.her_current_density_threshold_ma_cm2 if lsv else None, ".2f", " mA/cm²")
        her_line = f"{her_str} (at {her_thr_str})" if her_str != "N/A" else "N/A"

        summary_html = f"""
        <div class="metrics-card">
            <h3>HER Overpotential &amp; Corrosion Kinetics</h3>
            <p><strong>HER Onset Potential:</strong> {_esc(her_line)}</p>
            <p><strong>Corrosion Potential (E_corr):</strong> {_esc(_fmt_num(lsv.corrosion_potential_ecorr_v if lsv else None, '.4f', ' V'))}</p>
            <p><strong>Corrosion Current (j_corr):</strong> {_esc(_fmt_num(lsv.corrosion_current_jcorr_ma_cm2 if lsv else None, '.5f', ' mA/cm²'))}</p>
            <p><strong>Cathodic Tafel Slope (β_c):</strong> {_esc(_fmt_num(lsv.tafel_slope_cathodic_mv_per_dec if lsv else None, '.2f', ' mV/dec'))}</p>
            <p><strong>Anodic Tafel Slope (β_a):</strong> {_esc(_fmt_num(lsv.tafel_slope_anodic_mv_per_dec if lsv else None, '.2f', ' mV/dec'))}</p>
            <p><strong>Electrochemical Stability Window:</strong> {_esc(_fmt_num(lsv.electrochemical_stability_window_v if lsv else None, '.3f', ' V'))}</p>
        </div>
        """

        return self._generate_html_container(report, summary_html, plots)

    def _render_eis_dashboard(self, report: ElectrochemicalAnalysisReport) -> str:
        eis = report.eis
        zr, neg_zi, freq = _normalize_eis_arrays(report)

        trace_nyquist = {
            "x": zr,
            "y": neg_zi,
            "type": "scatter",
            "mode": "lines+markers",
            "name": "Nyquist (-Z'' vs Z')",
            "line": {"color": "#1f77b4", "width": 2},
        }

        annotations: List[Dict[str, Any]] = []
        if zr and neg_zi:
            if eis is not None and _is_finite_num(eis.solution_resistance_rs_ohm):
                annotations.append({
                    "x": float(eis.solution_resistance_rs_ohm),
                    "y": 0.0,
                    "text": f"R_s ({float(eis.solution_resistance_rs_ohm):.1f} Ω)",
                    "showarrow": True,
                    "arrowhead": 2,
                    "arrowcolor": "#2ca02c",
                    "ax": 0,
                    "ay": -30,
                    "font": {"color": "#2ca02c", "size": 11},
                })
            if eis is not None and _is_finite_num(eis.charge_transfer_resistance_rct_ohm):
                apex_idx = _find_eis_semicircle_apex_index(zr, neg_zi, freq, eis)
                if apex_idx is not None and apex_idx < len(zr):
                    freq_text = (
                        f"f_apex: {float(eis.characteristic_frequency_hz):.1f} Hz"
                        if _is_finite_num(eis.characteristic_frequency_hz)
                        else "Semicircle Apex"
                    )
                    annotations.append({
                        "x": zr[apex_idx],
                        "y": neg_zi[apex_idx],
                        "text": freq_text,
                        "showarrow": True,
                        "arrowhead": 2,
                        "arrowcolor": "#d62728",
                        "ax": 30,
                        "ay": -25,
                        "font": {"color": "#d62728", "size": 11},
                    })
        else:
            annotations.append({
                "text": "Warning: Raw impedance spectrum arrays (z_real_ohm, z_imag_ohm) are missing.",
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"color": "#d62728", "size": 13},
            })

        layout_nyquist: Dict[str, Any] = {
            "title": {
                "text": "Nyquist Impedance Spectrum",
                "x": 0.5,
                "xanchor": "center",
            },
            "xaxis": {"title": "Z' (Ω)", "automargin": True},
            "yaxis": {"title": "-Z'' (Ω)", "scaleanchor": "x", "scaleratio": 1, "automargin": True},
            "margin": {"t": 55, "b": 60, "l": 65, "r": 30},
            "template": "plotly_white",
        }
        if annotations:
            layout_nyquist["annotations"] = annotations

        plots = [
            {
                "div_id": "plot_nyquist",
                "data": [trace_nyquist] if (zr and neg_zi) else [],
                "layout": layout_nyquist,
            }
        ]

        eq_circuit = (eis.equivalent_circuit if (eis and eis.equivalent_circuit) else "R_s + R_ct // CPE")
        summary_html = f"""
        <div class="metrics-card">
            <h3>Impedance Spectroscopy Equivalent Circuit</h3>
            <p><strong>Equivalent Circuit:</strong> {_esc(eq_circuit)}</p>
            <p><strong>Solution Resistance (R_s):</strong> {_esc(_fmt_num(eis.solution_resistance_rs_ohm if eis else None, '.3f', ' Ω'))}</p>
            <p><strong>Charge-Transfer Resistance (R_ct):</strong> {_esc(_fmt_num(eis.charge_transfer_resistance_rct_ohm if eis else None, '.3f', ' Ω'))}</p>
            <p><strong>Characteristic Frequency:</strong> {_esc(_fmt_num(eis.characteristic_frequency_hz if eis else None, '.2f', ' Hz'))}</p>
        </div>
        """

        return self._generate_html_container(report, summary_html, plots)

    def _render_cv_dashboard(self, report: ElectrochemicalAnalysisReport) -> str:
        d = report.processed_data
        cv = report.cv

        v_plot, i_plot, use_gl = _decimate_xy_minmax(d.voltage_v, d.current_ma, max_pts=_MAX_PLOT_POINTS)
        trace_cv = {
            "x": v_plot,
            "y": i_plot,
            "type": "scattergl" if use_gl else "scatter",
            "mode": "lines",
            "name": "Cyclic Voltammogram",
            "line": {"color": "#ff7f0e", "width": 2},
        }

        traces = [trace_cv]
        if cv and _is_finite_num(cv.anodic_peak_potential_epa_v) and _is_finite_num(cv.anodic_peak_current_ipa_ma):
            traces.append({
                "x": [float(cv.anodic_peak_potential_epa_v)],
                "y": [float(cv.anodic_peak_current_ipa_ma)],
                "type": "scatter",
                "mode": "markers+text",
                "name": f"E_pa ({float(cv.anodic_peak_potential_epa_v):.3f} V)",
                "text": ["E_pa"],
                "textposition": "top center",
                "marker": {"symbol": "triangle-up", "size": 12, "color": "#d62728"},
            })
        if cv and _is_finite_num(cv.cathodic_peak_potential_epc_v) and _is_finite_num(cv.cathodic_peak_current_ipc_ma):
            traces.append({
                "x": [float(cv.cathodic_peak_potential_epc_v)],
                "y": [float(cv.cathodic_peak_current_ipc_ma)],
                "type": "scatter",
                "mode": "markers+text",
                "name": f"E_pc ({float(cv.cathodic_peak_potential_epc_v):.3f} V)",
                "text": ["E_pc"],
                "textposition": "bottom center",
                "marker": {"symbol": "triangle-down", "size": 12, "color": "#1f77b4"},
            })

        plots = [
            {
                "div_id": "plot_cv",
                "data": traces,
                "layout": {
                    "title": {
                        "text": "Zinc Cyclic Voltammetry (CV) Curve",
                        "x": 0.5,
                        "xanchor": "center",
                    },
                    "xaxis": {"title": {"text": "Potential vs Zn/Zn²⁺ (V)", "standoff": 10}, "automargin": True},
                    "yaxis": {"title": "Current (mA)", "automargin": True},
                    "legend": {
                        "orientation": "h",
                        "yanchor": "top",
                        "y": -0.25,
                        "xanchor": "center",
                        "x": 0.5,
                    },
                    "margin": {"t": 55, "b": 95, "l": 65, "r": 30},
                    "template": "plotly_white",
                },
            }
        ]

        epa_str = _fmt_num(cv.anodic_peak_potential_epa_v if cv else None, ".4f", " V")
        ipa_str = _fmt_num(cv.anodic_peak_current_ipa_ma if cv else None, ".3f", " mA")
        anodic_disp = f"{epa_str} ({ipa_str})" if epa_str != "N/A" else "N/A"

        epc_str = _fmt_num(cv.cathodic_peak_potential_epc_v if cv else None, ".4f", " V")
        ipc_str = _fmt_num(cv.cathodic_peak_current_ipc_ma if cv else None, ".3f", " mA")
        cathodic_disp = f"{epc_str} ({ipc_str})" if epc_str != "N/A" else "N/A"

        summary_html = f"""
        <div class="metrics-card">
            <h3>Cyclic Voltammetry Reversibility Metrics</h3>
            <p><strong>Anodic Peak (E_pa):</strong> {_esc(anodic_disp)}</p>
            <p><strong>Cathodic Peak (E_pc):</strong> {_esc(cathodic_disp)}</p>
            <p><strong>Peak Separation (ΔE_p):</strong> {_esc(_fmt_num(cv.peak_separation_delta_ep_mv if cv else None, '.2f', ' mV'))}</p>
            <p><strong>Current Ratio (I_pa / |I_pc|):</strong> {_esc(_fmt_num(cv.current_ratio_ipa_ipc if cv else None, '.3f'))}</p>
            <p><strong>Plating Onset Potential:</strong> {_esc(_fmt_num(cv.plating_onset_potential_v if cv else None, '.4f', ' V'))}</p>
        </div>
        """

        return self._generate_html_container(report, summary_html, plots)

    # -------------------------------------------------------------------------
    # Interactive Plotly Figure Factories (Electrochemical Techniques)
    # -------------------------------------------------------------------------

    @staticmethod
    def create_cv_figure(report: ElectrochemicalAnalysisReport) -> go.Figure:
        """Create interactive Plotly Figure for Cyclic Voltammetry with anodic/cathodic peak markers."""
        d = report.processed_data
        cv = report.cv
        v_plot, i_plot, use_gl = _decimate_xy_minmax(d.voltage_v, d.current_ma, max_pts=_MAX_PLOT_POINTS)
        scatter_cls = go.Scattergl if use_gl else go.Scatter

        fig = go.Figure()
        fig.add_trace(scatter_cls(
            x=v_plot,
            y=i_plot,
            mode="lines",
            name="Cyclic Voltammogram",
            line=dict(color="#1f77b4", width=2),
        ))
        if cv and _is_finite_num(cv.anodic_peak_potential_epa_v) and _is_finite_num(cv.anodic_peak_current_ipa_ma):
            fig.add_trace(go.Scatter(
                x=[float(cv.anodic_peak_potential_epa_v)],
                y=[float(cv.anodic_peak_current_ipa_ma)],
                mode="markers+text",
                name=f"E_pa ({float(cv.anodic_peak_potential_epa_v):.3f} V)",
                text=["E_pa"],
                textposition="top center",
                marker=dict(symbol="triangle-up", size=13, color="#d62728", line=dict(width=1, color="black")),
            ))
        if cv and _is_finite_num(cv.cathodic_peak_potential_epc_v) and _is_finite_num(cv.cathodic_peak_current_ipc_ma):
            fig.add_trace(go.Scatter(
                x=[float(cv.cathodic_peak_potential_epc_v)],
                y=[float(cv.cathodic_peak_current_ipc_ma)],
                mode="markers+text",
                name=f"E_pc ({float(cv.cathodic_peak_potential_epc_v):.3f} V)",
                text=["E_pc"],
                textposition="bottom center",
                marker=dict(symbol="triangle-down", size=13, color="#2ca02c", line=dict(width=1, color="black")),
            ))
        if cv and _is_finite_num(cv.plating_onset_potential_v):
            fig.add_vline(
                x=float(cv.plating_onset_potential_v),
                line_dash="dot",
                line_color="#7f7f7f",
                annotation_text=f"Plating Onset: {float(cv.plating_onset_potential_v):.3f} V",
                annotation_position="bottom left",
            )
        if cv and _is_finite_num(cv.stripping_onset_potential_v):
            fig.add_vline(
                x=float(cv.stripping_onset_potential_v),
                line_dash="dot",
                line_color="#ff7f0e",
                annotation_text=f"Stripping Onset: {float(cv.stripping_onset_potential_v):.3f} V",
                annotation_position="top right",
            )
        fig.update_layout(
            title=dict(text=f"Cyclic Voltammogram ({_esc(report.file_source)})", x=0.5, xanchor="center"),
            xaxis=dict(title=dict(text="Cell Potential vs Zn/Zn²⁺ (V)", standoff=10), automargin=True),
            yaxis=dict(title="Current (mA)", automargin=True),
            legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5),
            height=450,
            margin=dict(l=55, r=25, t=55, b=95),
        )
        return fig

    @staticmethod
    def create_lsv_figures(report: ElectrochemicalAnalysisReport) -> Tuple[go.Figure, go.Figure]:
        """Create dual interactive Plotly figures for LSV: polarization curve and Tafel slope kinetics."""
        d = report.processed_data
        lsv = report.lsv

        # Preserve full finite sweep without noisy 50-point slicing (A6-05) and decimate >10k pts (A6-08)
        v_plot, j_plot, use_gl = _decimate_xy_minmax(d.voltage_v, d.current_density_ma_cm2, max_pts=_MAX_PLOT_POINTS)
        scatter_cls = go.Scattergl if use_gl else go.Scatter

        # 1. Polarization curve (j vs V)
        fig_lsv = go.Figure()
        fig_lsv.add_trace(scatter_cls(
            x=v_plot,
            y=j_plot,
            mode="lines",
            name="j (mA/cm²)",
            line=dict(color="#d62728", width=2),
        ))
        if lsv and _is_finite_num(lsv.corrosion_potential_ecorr_v):
            fig_lsv.add_vline(
                x=float(lsv.corrosion_potential_ecorr_v),
                line_dash="dash",
                line_color="#1f77b4",
                annotation_text=f"E_corr: {float(lsv.corrosion_potential_ecorr_v):.3f} V",
                annotation_position="top left",
            )
        if lsv and _is_finite_num(lsv.her_onset_potential_v):
            fig_lsv.add_vline(
                x=float(lsv.her_onset_potential_v),
                line_dash="dot",
                line_color="#9467bd",
                annotation_text=f"HER: {float(lsv.her_onset_potential_v):.3f} V",
                annotation_position="bottom right",
            )
        fig_lsv.update_layout(
            title=dict(text="LSV Polarization Curve (j vs V)", x=0.5, xanchor="center"),
            xaxis=dict(title="Potential vs Zn/Zn²⁺ (V)", automargin=True),
            yaxis=dict(title="Current Density j (mA/cm²)", automargin=True),
            height=400,
            margin=dict(l=55, r=25, t=55, b=60),
        )

        # 2. Tafel slope plot (log10|j| vs V)
        j_abs = np.abs(np.asarray(j_plot, dtype=float)) if j_plot else np.array([], dtype=float)
        log_j = np.log10(np.maximum(j_abs, 1e-8)).tolist() if len(j_abs) > 0 else []

        fig_tafel = go.Figure()
        fig_tafel.add_trace(scatter_cls(
            x=v_plot,
            y=log_j,
            mode="lines",
            name="log₁₀ |j| (mA/cm²)",
            line=dict(color="#9467bd", width=2),
        ))
        if lsv and _is_finite_num(lsv.corrosion_potential_ecorr_v):
            fig_tafel.add_vline(
                x=float(lsv.corrosion_potential_ecorr_v),
                line_dash="dash",
                line_color="#1f77b4",
                annotation_text=f"E_corr: {float(lsv.corrosion_potential_ecorr_v):.3f} V",
                annotation_position="top left",
            )
        fig_tafel.update_layout(
            title=dict(text="Tafel Slope Kinetics (log₁₀|j| vs V)", x=0.5, xanchor="center"),
            xaxis=dict(title="Potential vs Zn/Zn²⁺ (V)", automargin=True),
            yaxis=dict(title="log₁₀ |j| (mA/cm²)", automargin=True),
            height=400,
            margin=dict(l=55, r=25, t=55, b=60),
        )

        return fig_lsv, fig_tafel

    @staticmethod
    def create_eis_figure(report: ElectrochemicalAnalysisReport) -> go.Figure:
        """Create interactive Nyquist plot with strict 1:1 aspect ratio and semicircle-apex f_apex anchor."""
        eis = report.eis
        zr, neg_zi, freq = _normalize_eis_arrays(report)

        fig = go.Figure()
        if zr and neg_zi:
            hover_text = [
                f"f = {f_val:.2f} Hz" if f_val < 1000 else f"f = {f_val / 1000.0:.2f} kHz"
                for f_val in freq
            ] if len(freq) == len(zr) else None
            fig.add_trace(go.Scatter(
                x=zr,
                y=neg_zi,
                mode="lines+markers",
                name="Nyquist (-Z'' vs Z')",
                text=hover_text,
                line=dict(color="#1f77b4", width=2),
                marker=dict(size=7, color="#1f77b4"),
            ))

            if eis is not None and _is_finite_num(eis.solution_resistance_rs_ohm):
                fig.add_annotation(
                    x=float(eis.solution_resistance_rs_ohm),
                    y=0.0,
                    text=f"R_s ({float(eis.solution_resistance_rs_ohm):.1f} Ω)",
                    showarrow=True,
                    arrowhead=2,
                    arrowcolor="#2ca02c",
                    ax=0,
                    ay=-30,
                    font=dict(color="#2ca02c", size=11),
                )

            if eis is not None and _is_finite_num(eis.charge_transfer_resistance_rct_ohm) and neg_zi:
                apex_idx = _find_eis_semicircle_apex_index(zr, neg_zi, freq, eis)
                if apex_idx is not None and apex_idx < len(zr):
                    apex_x = zr[apex_idx]
                    apex_y = neg_zi[apex_idx]
                    freq_text = (
                        f"f_apex: {float(eis.characteristic_frequency_hz):.1f} Hz"
                        if _is_finite_num(eis.characteristic_frequency_hz)
                        else "Semicircle Apex"
                    )
                    fig.add_annotation(
                        x=apex_x,
                        y=apex_y,
                        text=freq_text,
                        showarrow=True,
                        arrowhead=2,
                        arrowcolor="#d62728",
                        ax=30,
                        ay=-25,
                        font=dict(color="#d62728", size=11),
                    )
        else:
            fig.add_annotation(
                text="Warning: Raw impedance spectrum arrays (z_real_ohm, z_imag_ohm) are missing.",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(color="#d62728", size=13),
            )

        fig.update_layout(
            title=dict(text=f"Nyquist Impedance Spectrum ({_esc(report.file_source)})", x=0.5, xanchor="center"),
            xaxis=dict(title="Z' (Ω)", automargin=True),
            yaxis=dict(
                title="-Z'' (Ω)",
                scaleanchor="x",
                scaleratio=1,
                automargin=True,
            ),
            height=480,
            margin=dict(l=55, r=25, t=55, b=60),
        )
        return fig

    @staticmethod
    def create_dqdv_figure(
        report: ElectrochemicalAnalysisReport,
        window_length: int = 15,
        polyorder: int = 3,
        max_cycles: int = 8,
    ) -> go.Figure:
        """
        Create differential capacity dQ/dV vs V plot split cleanly by cycle and
        charge/discharge half-cycle (no cross-cycle scribbles), preferring
        specific capacity (mAh/g) when available.
        """
        d = report.processed_data
        n = len(d.voltage_v)

        if d.specific_capacity_mah_g and len(d.specific_capacity_mah_g) == n:
            cap_data = d.specific_capacity_mah_g
            y_label = "dQ/dV (mAh/(g·V))"
        elif d.areal_capacity_mah_cm2 and len(d.areal_capacity_mah_cm2) == n:
            cap_data = d.areal_capacity_mah_cm2
            y_label = "dQ/dV (mAh/(V·cm²))"
        else:
            cap_data = d.capacity_mah
            y_label = "dQ/dV (mAh/V)"

        # Use precomputed per-half-cycle dQ/dV from normalizer when default smoothing params match
        use_precomputed = (
            d.dq_dv is not None
            and len(d.dq_dv) == n
            and window_length == 15
            and polyorder == 3
        )
        if use_precomputed:
            dq_vals = list(d.dq_dv)
            if d.metadata and d.metadata.get("dq_dv_unit"):
                y_label = f"dQ/dV ({d.metadata['dq_dv_unit']})"
        elif d.current_ma and len(d.current_ma) == n:
            dq_vals = MathEngine.compute_per_half_cycle_dq_dv(
                voltage_v=d.voltage_v,
                capacity_mah=cap_data,
                current_ma=d.current_ma,
                step_index=d.step_index,
                cycle_number=d.cycle_number,
                window_length=window_length,
                polyorder=polyorder,
            )
        else:
            dq_vals = MathEngine.compute_dq_dv_savgol(
                voltage_v=d.voltage_v,
                capacity_mah=cap_data,
                window_length=window_length,
                polyorder=polyorder,
            )

        fig = go.Figure()

        if n == 0 or len(dq_vals) != n:
            fig.update_layout(
                title=dict(text=f"Differential Capacity Analysis dQ/dV ({_esc(report.file_source)})", x=0.5, xanchor="center"),
                xaxis=dict(title="Cell Potential vs Zn/Zn²⁺ (V)", automargin=True),
                yaxis=dict(title=y_label, automargin=True),
                height=400,
                margin=dict(l=55, r=25, t=55, b=60),
            )
            return fig

        v_arr = np.asarray(d.voltage_v, dtype=float)
        dq_arr = np.asarray(dq_vals, dtype=float)
        i_arr = np.asarray(d.current_ma, dtype=float) if (d.current_ma and len(d.current_ma) == n) else np.zeros(n, dtype=float)

        # Segment active half-cycles by current polarity, step_index, and cycle_number
        pol = np.where(i_arr > 0.005, 1, np.where(i_arr < -0.005, -1, 0))
        if n > 1:
            boundary = pol[:-1] != pol[1:]
            if d.step_index is not None and len(d.step_index) == n:
                s_arr = np.asarray(d.step_index)
                boundary = boundary | (s_arr[:-1] != s_arr[1:])
            if d.cycle_number is not None and len(d.cycle_number) == n:
                c_arr = np.asarray(d.cycle_number)
                boundary = boundary | (c_arr[:-1] != c_arr[1:])
            transitions = np.where(boundary)[0]
            bounds = [0] + (transitions + 1).tolist() + [n]
        else:
            bounds = [0, n]

        segments: List[Tuple[int, int, int, int]] = []  # (start, end, cycle_num, polarity)
        inferred_cyc = 1
        prev_active_pol = 0
        for s_idx, e_idx in zip(bounds[:-1], bounds[1:]):
            if e_idx - s_idx < 3:
                continue
            seg_pol = int(pol[s_idx + (e_idx - s_idx) // 2])
            if d.current_ma and seg_pol == 0:
                continue
            if d.cycle_number is not None and len(d.cycle_number) == n:
                cyc_val = int(d.cycle_number[s_idx + (e_idx - s_idx) // 2])
            else:
                if prev_active_pol != 0 and seg_pol != 0 and seg_pol == 1 and prev_active_pol == -1:
                    inferred_cyc += 1
                cyc_val = inferred_cyc
            if seg_pol != 0:
                prev_active_pol = seg_pol
            segments.append((s_idx, e_idx, cyc_val, seg_pol))

        if len(segments) <= 1:
            # Single continuous sweep (e.g., 1 half-cycle): preserve single Savitzky-Golay trace
            if len(segments) == 1:
                s0, e0, _, _ = segments[0]
                vx, dy, use_gl = _decimate_xy_minmax(v_arr[s0:e0], dq_arr[s0:e0], max_pts=_MAX_PLOT_POINTS)
            else:
                vx, dy, use_gl = _decimate_xy_minmax(v_arr, dq_arr, max_pts=_MAX_PLOT_POINTS)
            scatter_cls = go.Scattergl if use_gl else go.Scatter
            fig.add_trace(scatter_cls(
                x=vx,
                y=dy,
                mode="lines",
                name="dQ/dV (Savitzky-Golay)",
                line=dict(color="#2ca02c", width=1.8),
            ))
        else:
            unique_cycles = sorted({seg[2] for seg in segments})
            if len(unique_cycles) > max_cycles:
                pick_idx = np.unique(np.linspace(0, len(unique_cycles) - 1, max_cycles).round().astype(int))
                selected_cycles = {unique_cycles[i] for i in pick_idx}
            else:
                selected_cycles = set(unique_cycles)

            palette = [
                "#1f77b4", "#d62728", "#2ca02c", "#9467bd",
                "#ff7f0e", "#17becf", "#e377c2", "#8c564b",
            ]
            cyc_color_map = {c: palette[idx % len(palette)] for idx, c in enumerate(sorted(selected_cycles))}
            grouped: Dict[Tuple[int, int], Tuple[List[Optional[float]], List[Optional[float]]]] = {}
            per_seg_budget = max(500, _MAX_PLOT_POINTS // max(1, len(selected_cycles) * 2))

            for s_idx, e_idx, cyc_val, seg_pol in segments:
                if cyc_val not in selected_cycles:
                    continue
                vx, dy, _ = _decimate_xy_minmax(v_arr[s_idx:e_idx], dq_arr[s_idx:e_idx], max_pts=per_seg_budget)
                if not vx:
                    continue
                key = (cyc_val, seg_pol)
                if key not in grouped:
                    grouped[key] = ([], [])
                else:
                    grouped[key][0].append(None)
                    grouped[key][1].append(None)
                grouped[key][0].extend(vx)
                grouped[key][1].extend(dy)

            total_pts = sum(len(xs) for xs, _ in grouped.values())
            scatter_cls = go.Scattergl if total_pts > _MAX_PLOT_POINTS else go.Scatter
            for (cyc_val, seg_pol), (xs, ys) in sorted(grouped.items()):
                branch_lbl = "Charge" if seg_pol > 0 else ("Discharge" if seg_pol < 0 else "Sweep")
                dash_style = "solid" if seg_pol >= 0 else "dash"
                fig.add_trace(scatter_cls(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name=f"Cycle {cyc_val} ({branch_lbl})",
                    line=dict(color=cyc_color_map.get(cyc_val, "#2ca02c"), width=1.8, dash=dash_style),
                ))

        fig.update_layout(
            title=dict(text=f"Differential Capacity Analysis dQ/dV ({_esc(report.file_source)})", x=0.5, xanchor="center"),
            xaxis=dict(title="Cell Potential vs Zn/Zn²⁺ (V)", automargin=True),
            yaxis=dict(title=y_label, automargin=True),
            legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
            height=420,
            margin=dict(l=55, r=25, t=55, b=85),
        )
        return fig

    # -------------------------------------------------------------------------
    # Theme-Agnostic Bayesian Optimization Figure Factories (Streamlit Light/Dark Safe)
    # -------------------------------------------------------------------------

    @staticmethod
    def create_bo_surface_figure(
        surface_data: Optional[Dict[str, Any]],
        observations: Optional[Sequence[Union[OptimizationObservation, FormulatedCellResult, Dict[str, Any]]]] = None,
        next_batch: Optional[Sequence[Union[FormulationPoint, BOCandidateSuggestion, Dict[str, Any]]]] = None,
        constraints: Optional[FormulationConstraints] = None,
        layer: str = "acquisition",
        objective_name: Optional[str] = None,
        title: Optional[str] = None,
        height: int = 480,
    ) -> go.Figure:
        """
        Render a theme-agnostic 2D GP Surrogate & Acquisition Surface (`Additive mM x Salt M`).

        Supports layers:
          - `"acquisition"` (default): Feasibility-weighted acquisition landscape α_feas(x)
          - `"lifespan_mu"` (or `"mu"` / `"mu:<obj>"`): GP posterior mean μ(x)
          - `"lifespan_sigma"` (or `"sigma"` / `"sigma:<obj>"`): GP epistemic std σ(x)
          - `"overpotential_mu"` / `"overpotential_sigma"`: Overpotential (or minimizing obj) posterior
          - `"p_viable"`: Viability classifier probability P(viable | x)

        Overlays:
          - Linear stock-volume + 5 µL pipetting feasibility polygon
          - Non-squashing Delaney ESOL 80% ceiling marker (vline only when <= 2.5x x-range, else corner badge)
          - Status-coded observed points (`viable`, `right_censored`, `shorted`, `passivated`, `failed`, `pending_cycling`)
          - Proposed next BO batch (`next_batch`)

        Note: Intentionally omits hardcoded `template="plotly_white"` so Streamlit Light/Dark
        themes style axes, text, and grids cleanly.
        """
        fig = go.Figure()
        sdata = surface_data or {}

        add_grid = np.asarray(sdata.get("additive_grid_mM", []), dtype=float)
        salt_grid = np.asarray(sdata.get("salt_grid_M", []), dtype=float)
        feas_mask = sdata.get("feasible_mask")
        feas_arr = np.asarray(feas_mask, dtype=bool) if feas_mask is not None else None

        mu_map = sdata.get("mu") or {}
        sigma_map = sdata.get("sigma") or {}
        obj_dirs = sdata.get("objective_directions") or {}

        def _pick_objective(pref_keys: Sequence[str], direction_hint: Optional[str] = None) -> Optional[str]:
            if objective_name and (objective_name in mu_map or objective_name in sigma_map):
                return objective_name
            for k in pref_keys:
                if k in mu_map or k in sigma_map:
                    return k
            if direction_hint:
                for k, d_dir in obj_dirs.items():
                    if d_dir == direction_hint and (k in mu_map or k in sigma_map):
                        return k
            keys = list(mu_map.keys()) or list(sigma_map.keys())
            return keys[0] if keys else None

        layer_l = (layer or "acquisition").strip().lower()
        z_raw: Optional[np.ndarray] = None
        cbar_title = "Acquisition α_feas(x)"
        colorscale: Union[str, List[Any]] = "Viridis"
        zmin: Optional[float] = None
        zmax: Optional[float] = None
        default_title = "Bayesian Optimization Acquisition Landscape"

        if layer_l == "acquisition":
            if sdata.get("acquisition") is not None:
                z_raw = np.asarray(sdata["acquisition"], dtype=float)
            cbar_title = "Acquisition α_feas(x)"
            colorscale = "Viridis"
            default_title = "BO Acquisition Landscape α_feas(x)"
        elif layer_l == "p_viable":
            if sdata.get("p_viable") is not None:
                z_raw = np.asarray(sdata["p_viable"], dtype=float)
            cbar_title = "P(viable | x)"
            colorscale = "RdYlGn"
            zmin, zmax = 0.0, 1.0
            default_title = "Viability Classifier Surface P(viable | x)"
        elif layer_l.startswith("mu:") or layer_l in ("lifespan_mu", "mu"):
            obj_k = layer.split(":", 1)[1] if ":" in layer else _pick_objective(
                ["active_lifespan_hours", "average_ce_percent", "capacity_retention_percent", "electrochemical_stability_window_v"],
                direction_hint="maximize",
            )
            if obj_k and obj_k in mu_map:
                z_raw = np.asarray(mu_map[obj_k], dtype=float)
                label_k = obj_k.replace("_", " ").title()
                cbar_title = f"μ({label_k})"
                default_title = f"GP Posterior Mean — {label_k}"
            else:
                cbar_title = "Lifespan μ (h)"
                default_title = "GP Posterior Mean (Surrogate Pending)"
            colorscale = "Viridis"
        elif layer_l.startswith("sigma:") or layer_l in ("lifespan_sigma", "sigma"):
            obj_k = layer.split(":", 1)[1] if ":" in layer else _pick_objective(
                ["active_lifespan_hours", "average_ce_percent", "capacity_retention_percent", "electrochemical_stability_window_v"],
                direction_hint="maximize",
            )
            if obj_k and obj_k in sigma_map:
                z_raw = np.asarray(sigma_map[obj_k], dtype=float)
                label_k = obj_k.replace("_", " ").title()
                cbar_title = f"σ({label_k})"
                default_title = f"GP Epistemic Uncertainty — {label_k}"
            else:
                cbar_title = "Uncertainty σ"
                default_title = "GP Epistemic Uncertainty (Surrogate Pending)"
            colorscale = "Cividis"
        elif layer_l in ("overpotential_mu", "overpotential_sigma"):
            is_sig = layer_l.endswith("sigma")
            obj_k = _pick_objective(
                [
                    "mean_overpotential_mv",
                    "mean_nucleation_overpotential_mv",
                    "charge_transfer_resistance_rct_ohm",
                    "corrosion_current_jcorr_ma_cm2",
                ],
                direction_hint="minimize",
            )
            source_map = sigma_map if is_sig else mu_map
            if obj_k and obj_k in source_map:
                z_raw = np.asarray(source_map[obj_k], dtype=float)
                label_k = obj_k.replace("_", " ").title()
                sym = "σ" if is_sig else "μ"
                cbar_title = f"{sym}({label_k})"
                default_title = f"GP Posterior {'Uncertainty' if is_sig else 'Mean'} — {label_k}"
            else:
                cbar_title = "Overpotential (mV)"
                default_title = "GP Overpotential Surface (Surrogate Pending)"
            colorscale = "Cividis" if is_sig else "Plasma_r"
        else:
            if sdata.get("acquisition") is not None:
                z_raw = np.asarray(sdata["acquisition"], dtype=float)

        # Render 2D contour/heatmap surface (masking infeasible domain cleanly)
        if z_raw is not None and len(add_grid) > 0 and len(salt_grid) > 0 and z_raw.size > 0:
            z_plot = z_raw.astype(float).copy()
            if feas_arr is not None and feas_arr.shape == z_plot.shape:
                z_plot = np.where(feas_arr, z_plot, np.nan)
            # Replace non-finite values with None for clean Plotly gaps
            z_list = [
                [float(v) if math.isfinite(float(v)) else None for v in row]
                for row in z_plot
            ]
            contour_kwargs: Dict[str, Any] = dict(
                x=add_grid.tolist(),
                y=salt_grid.tolist(),
                z=z_list,
                colorscale=colorscale,
                contours=dict(coloring="heatmap", showlines=True),
                line=dict(width=0.6, color="rgba(255,255,255,0.28)"),
                colorbar=dict(title=dict(text=cbar_title, side="right")),
                connectgaps=False,
                name=cbar_title,
                hovertemplate=(
                    "Additive: %{x:.2f} mM<br>"
                    "Salt: %{y:.2f} M<br>"
                    f"{cbar_title}: %{{z:.3g}}<extra></extra>"
                ),
            )
            if zmin is not None and zmax is not None:
                contour_kwargs["zmin"] = zmin
                contour_kwargs["zmax"] = zmax
            fig.add_trace(go.Contour(**contour_kwargs))

        # Overlay linear stock-volume + 5 uL feasibility polytope outline
        if constraints is not None:
            try:
                verts = compute_polytope_vertices(constraints)
                if len(verts) >= 3:
                    pts_2d = np.unique(np.round(verts[:, :2], 8), axis=0)
                    if len(pts_2d) >= 3:
                        cx, cy = float(np.mean(pts_2d[:, 0])), float(np.mean(pts_2d[:, 1]))
                        angles = np.arctan2(pts_2d[:, 1] - cy, pts_2d[:, 0] - cx)
                        order = np.argsort(angles)
                        poly = pts_2d[order]
                        poly_x = poly[:, 0].tolist() + [float(poly[0, 0])]
                        poly_y = poly[:, 1].tolist() + [float(poly[0, 1])]
                        fig.add_trace(go.Scatter(
                            x=poly_x,
                            y=poly_y,
                            mode="lines",
                            name="Feasible Polytope (Stock + Pipette)",
                            line=dict(color="#38bdf8", width=2.2, dash="dash"),
                            hoverinfo="skip",
                        ))
            except Exception:
                pass

        # Determine active x-range for non-squashing ESOL ceiling annotation
        x_candidates: List[float] = []
        if len(add_grid) > 0:
            x_candidates.extend([float(np.nanmin(add_grid)), float(np.nanmax(add_grid))])
        if constraints is not None:
            x_candidates.extend([float(constraints.additive_min_mM), float(constraints.effective_additive_max_mM)])

        # Overlay status-coded observations
        status_styles: Dict[str, Dict[str, Any]] = {
            "viable": {"label": "Viable", "color": "#10b981", "symbol": "circle", "size": 10},
            "right_censored": {"label": "Right-Censored (Survivor)", "color": "#0ea5e9", "symbol": "triangle-right", "size": 12},
            "shorted": {"label": "Shorted", "color": "#ef4444", "symbol": "x", "size": 11},
            "passivated": {"label": "Passivated", "color": "#f59e0b", "symbol": "diamond", "size": 11},
            "failed": {"label": "Failed", "color": "#dc2626", "symbol": "x", "size": 10},
            "pending_cycling": {"label": "Pending Cycling", "color": "#94a3b8", "symbol": "circle-open", "size": 9},
        }
        grouped_obs: Dict[str, Dict[str, List[Any]]] = {
            k: {"x": [], "y": [], "text": []} for k in status_styles
        }

        for obs in observations or []:
            if isinstance(obs, FormulatedCellResult):
                obs_obj = OptimizationObservation.from_cell_result(obs)
                o_dict = obs_obj.model_dump()
            elif isinstance(obs, OptimizationObservation):
                o_dict = obs.model_dump()
            elif isinstance(obs, dict):
                o_dict = obs
            else:
                continue

            x_val = o_dict.get("additive_conc_mM")
            y_val = o_dict.get("salt_conc_M")
            if not (_is_finite_num(x_val) and _is_finite_num(y_val)):
                continue
            x_f, y_f = float(x_val), float(y_val)
            x_candidates.append(x_f)

            raw_status = str(o_dict.get("status") or "viable").strip().lower()
            raw_fm = str(o_dict.get("failure_mode") or "none").strip().lower()
            is_cens = bool(o_dict.get("is_censored", False))
            is_viab = bool(o_dict.get("is_viable", True))

            if raw_status == "pending_cycling":
                bucket = "pending_cycling"
            elif is_cens or raw_status in ("censored", "right_censored"):
                bucket = "right_censored"
            elif raw_status == "shorted" or raw_fm in ("dendritic_short", "soft_short", "short_circuit"):
                bucket = "shorted"
            elif raw_status == "passivated" or raw_fm in ("polarization_cut_off", "passivation"):
                bucket = "passivated"
            elif not is_viab or raw_status == "failed":
                bucket = "failed"
            else:
                bucket = "viable"

            sid = _esc(o_dict.get("sample_id") or "Sample")
            rnd = o_dict.get("iteration_round", 0)
            objs = o_dict.get("objectives") or {}
            obj_parts = []
            for ok, ov in objs.items():
                val_str = _fmt_num(ov, ".2f") if ov is not None else "N/A (masked)"
                obj_parts.append(f"{ok}: {val_str}")
            score_str = _fmt_num(o_dict.get("performance_score"), ".3f")
            hover = (
                f"<b>{sid}</b> (Round {rnd})<br>"
                f"Additive: {x_f:.2f} mM | Salt: {y_f:.2f} M<br>"
                f"Status: {status_styles[bucket]['label']}<br>"
                f"Score: {score_str}"
                + (f"<br>{'<br>'.join(obj_parts)}" if obj_parts else "")
            )
            grouped_obs[bucket]["x"].append(x_f)
            grouped_obs[bucket]["y"].append(y_f)
            grouped_obs[bucket]["text"].append(hover)

        for bucket, style in status_styles.items():
            pts = grouped_obs[bucket]
            if not pts["x"]:
                continue
            fig.add_trace(go.Scatter(
                x=pts["x"],
                y=pts["y"],
                mode="markers",
                name=style["label"],
                text=pts["text"],
                hovertemplate="%{text}<extra></extra>",
                marker=dict(
                    symbol=style["symbol"],
                    size=style["size"],
                    color=style["color"],
                    line=dict(color="#111827", width=1.0),
                ),
            ))

        # Overlay proposed next batch candidates
        batch_x: List[float] = []
        batch_y: List[float] = []
        batch_hover: List[str] = []
        for cand in next_batch or []:
            if isinstance(cand, (FormulationPoint, BOCandidateSuggestion)):
                cd = cand.model_dump()
            elif isinstance(cand, dict):
                cd = cand
            else:
                continue
            cx_v = cd.get("additive_conc_mM")
            cy_v = cd.get("salt_conc_M")
            if not (_is_finite_num(cx_v) and _is_finite_num(cy_v)):
                continue
            cx_f, cy_f = float(cx_v), float(cy_v)
            x_candidates.append(cx_f)
            batch_x.append(cx_f)
            batch_y.append(cy_f)

            sid = _esc(cd.get("sample_id") or "Candidate")
            lines = [f"<b>Proposed: {sid}</b>", f"Additive: {cx_f:.2f} mM | Salt: {cy_f:.2f} M"]
            p_means = cd.get("predicted_means") or {}
            p_stds = cd.get("predicted_stds") or {}
            for pk, pm in p_means.items():
                ps = p_stds.get(pk)
                if _is_finite_num(pm) and _is_finite_num(ps):
                    lines.append(f"{pk}: {float(pm):.2f} ± {float(ps):.2f}")
                elif _is_finite_num(pm):
                    lines.append(f"{pk}: {float(pm):.2f}")
            if _is_finite_num(cd.get("viability_probability")):
                lines.append(f"P(viable): {float(cd['viability_probability']):.2%}")
            if _is_finite_num(cd.get("acquisition_value")):
                lines.append(f"Acquisition: {float(cd['acquisition_value']):.4g}")
            batch_hover.append("<br>".join(lines))

        if batch_x:
            fig.add_trace(go.Scatter(
                x=batch_x,
                y=batch_y,
                mode="markers",
                name="Proposed Next Batch (BO)",
                text=batch_hover,
                hovertemplate="%{text}<extra></extra>",
                marker=dict(
                    symbol="star",
                    size=15,
                    color="#facc15",
                    line=dict(color="#111827", width=1.4),
                ),
            ))

        # Non-squashing Delaney ESOL 80% ceiling marker (A7-04 / A6 BO notes)
        if (
            constraints is not None
            and constraints.solubility_applicable
            and _is_finite_num(constraints.solubility_ceiling_mM)
        ):
            esol_cap = float(constraints.solubility_ceiling_mM)
            x_max_ref = max(x_candidates) if x_candidates else float(constraints.additive_max_mM)
            if esol_cap <= 2.5 * max(x_max_ref, 1e-6):
                fig.add_vline(
                    x=esol_cap,
                    line_dash="dot",
                    line_color="#f97316",
                    line_width=2,
                    annotation_text=f"ESOL 80% Cap ({esol_cap:.1f} mM)",
                    annotation_position="top left",
                )
            else:
                fig.add_annotation(
                    xref="paper",
                    yref="paper",
                    x=0.99,
                    y=0.99,
                    xanchor="right",
                    yanchor="top",
                    showarrow=False,
                    text=f"ESOL 80% Cap: {esol_cap:.0f} mM (high headroom)",
                    bgcolor="rgba(249, 115, 22, 0.16)",
                    bordercolor="#f97316",
                    borderwidth=1,
                    borderpad=4,
                    font=dict(size=11),
                )

        if len(fig.data) == 0:
            fig.add_annotation(
                text="No BO surrogate surface or observations available yet.",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=13),
            )

        fig.update_layout(
            title=dict(text=title or default_title, x=0.5, xanchor="center"),
            xaxis=dict(title="Additive Concentration (mM)", automargin=True),
            yaxis=dict(title="Electrolyte Salt Concentration (M)", automargin=True),
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
            height=height,
            margin=dict(l=60, r=30, t=55, b=95),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    @staticmethod
    def create_bo_convergence_figure(
        observations: Optional[Sequence[Union[OptimizationObservation, FormulatedCellResult, Dict[str, Any]]]] = None,
        hypervolume_history: Optional[Sequence[Union[float, Dict[str, Any]]]] = None,
        history: Optional[Sequence[Dict[str, Any]]] = None,
        title: Optional[str] = None,
        height: int = 420,
    ) -> go.Figure:
        """
        Render theme-agnostic BO convergence chart tracking cumulative Pareto Hypervolume
        and Best Viable Merit Score per round, annotated with right-censored survivor and
        failure/short counts.

        Note: Intentionally omits hardcoded `template="plotly_white"` for Streamlit Light/Dark
        theme compatibility.
        """
        fig = go.Figure()

        # Normalize observations
        norm_obs: List[Dict[str, Any]] = []
        for obs in observations or []:
            if isinstance(obs, FormulatedCellResult):
                norm_obs.append(OptimizationObservation.from_cell_result(obs).model_dump())
            elif isinstance(obs, OptimizationObservation):
                norm_obs.append(obs.model_dump())
            elif isinstance(obs, dict):
                norm_obs.append(obs)

        rounds_set = set()
        obs_by_round: Dict[int, List[Dict[str, Any]]] = {}
        for o in norm_obs:
            if str(o.get("status") or "").lower() == "pending_cycling":
                continue
            r = int(o.get("iteration_round", 0))
            rounds_set.add(r)
            obs_by_round.setdefault(r, []).append(o)

        # Parse explicit hypervolume_history or campaign history
        hv_by_round: Dict[int, Optional[float]] = {}
        score_by_round: Dict[int, Optional[float]] = {}

        if hypervolume_history:
            for idx, item in enumerate(hypervolume_history):
                if isinstance(item, dict):
                    r = int(item.get("iteration_round", item.get("round", idx)))
                    hv_v = item.get("pareto_hypervolume", item.get("hypervolume"))
                    sc_v = item.get("best_score", item.get("best_viable_score"))
                    rounds_set.add(r)
                    if _is_finite_num(hv_v):
                        hv_by_round[r] = float(hv_v)
                    if _is_finite_num(sc_v):
                        score_by_round[r] = float(sc_v)
                elif _is_finite_num(item):
                    rounds_set.add(idx)
                    hv_by_round[idx] = float(item)

        if history:
            for idx, h in enumerate(history):
                if not isinstance(h, dict):
                    continue
                r = int(h.get("iteration_round", idx))
                rounds_set.add(r)
                if r not in hv_by_round and _is_finite_num(h.get("pareto_hypervolume")):
                    hv_by_round[r] = float(h["pareto_hypervolume"])
                if r not in score_by_round and _is_finite_num(h.get("best_score", h.get("best_viable_score"))):
                    score_by_round[r] = float(h.get("best_score", h.get("best_viable_score")))

        sorted_rounds = sorted(rounds_set)
        if not sorted_rounds:
            fig.add_annotation(
                text="No completed BO optimization rounds available yet.",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=13),
            )
            fig.update_layout(
                title=dict(text=title or "BO Convergence & Pareto Hypervolume", x=0.5, xanchor="center"),
                xaxis=dict(title="Optimization Round", automargin=True),
                yaxis=dict(title="Cumulative Pareto Hypervolume", automargin=True),
                height=height,
                margin=dict(l=60, r=60, t=55, b=80),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            return fig

        # Compute cumulative best viable merit and fallback 2D HV from observations when not supplied
        cum_best_scores: List[Optional[float]] = []
        cum_hvs: List[Optional[float]] = []
        round_censored_counts: Dict[int, int] = {}
        round_failed_counts: Dict[int, int] = {}

        running_best: Optional[float] = None
        running_hv: Optional[float] = None
        cum_obs_so_far: List[Dict[str, Any]] = []

        for r in sorted_rounds:
            r_obs = obs_by_round.get(r, [])
            cum_obs_so_far.extend(r_obs)
            cens_n = sum(
                1 for o in r_obs
                if bool(o.get("is_censored", False)) or str(o.get("status", "")).lower() in ("censored", "right_censored")
            )
            fail_n = sum(
                1 for o in r_obs
                if (not bool(o.get("is_viable", True)))
                or str(o.get("status", "")).lower() in ("shorted", "passivated", "failed")
            )
            round_censored_counts[r] = cens_n
            round_failed_counts[r] = fail_n

            # Best viable merit score
            if r in score_by_round and score_by_round[r] is not None:
                cand_best = score_by_round[r]
                running_best = cand_best if running_best is None else max(running_best, cand_best)
            else:
                viable_scores = [
                    float(o["performance_score"])
                    for o in r_obs
                    if bool(o.get("is_viable", True)) and _is_finite_num(o.get("performance_score"))
                ]
                if viable_scores:
                    r_best = max(viable_scores)
                    running_best = r_best if running_best is None else max(running_best, r_best)
            cum_best_scores.append(running_best)

            # Cumulative Pareto hypervolume
            if r in hv_by_round and hv_by_round[r] is not None:
                cand_hv = hv_by_round[r]
                running_hv = cand_hv if running_hv is None else max(running_hv, cand_hv)
            else:
                # Compute simple 2D (lifespan, -overpotential) hypervolume over viable observations with both finite
                pts_2d: List[Tuple[float, float]] = []
                for o in cum_obs_so_far:
                    if not bool(o.get("is_viable", True)):
                        continue
                    objs = o.get("objectives") or {}
                    lh = objs.get("active_lifespan_hours")
                    op = objs.get("mean_overpotential_mv")
                    if _is_finite_num(lh) and _is_finite_num(op):
                        pts_2d.append((max(0.0, float(lh)), max(0.0, 500.0 - float(op))))
                if pts_2d:
                    # 2D hypervolume wrt reference (0.0, 0.0)
                    pts_sorted = sorted(pts_2d, key=lambda p: (-p[0], -p[1]))
                    hv_val = 0.0
                    max_y = 0.0
                    for px, py in pts_sorted:
                        if py > max_y:
                            hv_val += px * (py - max_y)
                            max_y = py
                    running_hv = round(hv_val, 4)
            cum_hvs.append(running_hv)

        round_labels = [f"R{r}" for r in sorted_rounds]

        if any(v is not None for v in cum_hvs):
            fig.add_trace(go.Scatter(
                x=round_labels,
                y=cum_hvs,
                mode="lines+markers",
                name="Cumulative Pareto Hypervolume",
                line=dict(color="#0ea5e9", width=2.5),
                marker=dict(size=9, symbol="circle"),
                yaxis="y1",
            ))

        if any(v is not None for v in cum_best_scores):
            fig.add_trace(go.Scatter(
                x=round_labels,
                y=cum_best_scores,
                mode="lines+markers",
                name="Best Viable Merit Score",
                line=dict(color="#10b981", width=2.5, dash="dash"),
                marker=dict(size=9, symbol="diamond"),
                yaxis="y2",
            ))

        # Annotate rounds that contain right-censored survivors or failed/shorted cells
        annotations: List[Dict[str, Any]] = []
        for idx, r in enumerate(sorted_rounds):
            tags = []
            if round_censored_counts.get(r, 0) > 0:
                tags.append(f"{round_censored_counts[r]} censored")
            if round_failed_counts.get(r, 0) > 0:
                tags.append(f"{round_failed_counts[r]} failed")
            if not tags:
                continue
            y_anchor = cum_hvs[idx]
            yref = "y"
            if y_anchor is None:
                y_anchor = cum_best_scores[idx]
                yref = "y2"
            if y_anchor is None:
                continue
            annotations.append({
                "x": round_labels[idx],
                "y": y_anchor,
                "yref": yref,
                "text": " | ".join(tags),
                "showarrow": True,
                "arrowhead": 2,
                "ax": 0,
                "ay": -28,
                "font": {"size": 10},
                "bgcolor": "rgba(245, 158, 11, 0.16)",
                "bordercolor": "#f59e0b",
                "borderwidth": 1,
                "borderpad": 3,
            })

        fig.update_layout(
            title=dict(text=title or "BO Convergence: Cumulative Hypervolume & Best Viable Merit", x=0.5, xanchor="center"),
            xaxis=dict(title="Optimization Round", automargin=True),
            yaxis=dict(title="Cumulative Pareto Hypervolume", side="left", automargin=True),
            yaxis2=dict(
                title="Best Viable Merit Score",
                overlaying="y",
                side="right",
                showgrid=False,
                automargin=True,
            ),
            annotations=annotations,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
            height=height,
            margin=dict(l=60, r=65, t=55, b=85),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    # -------------------------------------------------------------------------
    # Generic Dashboard & Hardened Single-Payload HTML Container
    # -------------------------------------------------------------------------

    def _render_generic_dashboard(self, report: ElectrochemicalAnalysisReport) -> str:
        d = report.processed_data
        plot_x, plot_y, use_gl = _decimate_xy_minmax(d.display_time, d.voltage_v, max_pts=_MAX_PLOT_POINTS)

        trace_v = {
            "x": plot_x,
            "y": plot_y,
            "type": "scattergl" if use_gl else "scatter",
            "mode": "lines",
            "name": "Voltage (V)",
        }

        plots = [
            {
                "div_id": "plot_gen",
                "data": [trace_v],
                "layout": {
                    "title": "Electrochemical Time Series",
                    "xaxis": {"title": f"Time ({d.time_unit})"},
                    "yaxis": {"title": "Voltage (V)"},
                    "template": "plotly_white",
                },
            }
        ]

        return self._generate_html_container(report, "", plots)

    def _generate_html_container(
        self,
        report: ElectrochemicalAnalysisReport,
        summary_card_html: str,
        plots: List[Dict[str, Any]],
    ) -> str:
        plot_divs: List[str] = []
        spec_objects: List[Dict[str, Any]] = []

        for p in plots:
            div_id = _sanitize_filename_stem(p["div_id"], default="plot_div")
            toolbar = p.get("toolbar_html", "")
            if toolbar:
                plot_divs.append(
                    f'<div class="plot-box">{toolbar}'
                    f'<div id="{div_id}" style="min-height: 430px; width: 100%;"></div></div>'
                )
            else:
                plot_divs.append(f'<div id="{div_id}" class="plot-box"></div>')
            spec_objects.append({
                "divId": div_id,
                "data": p["data"],
                "layout": p["layout"],
            })

        divs_html = "\n".join(plot_divs)
        # Embed each plot spec ONCE in __MAP_PLOT_SPECS__ with </script> breakout protection (A6-02 & A6-08)
        specs_json = _safe_json_for_script(spec_objects)

        tech_val = report.technique.value if hasattr(report.technique, "value") else str(report.technique)
        esc_sample_id = _esc(report.sample_id)
        esc_tech = _esc(tech_val)
        esc_file_source = _esc(report.file_source)
        esc_created_at = _esc(report.created_at if report.created_at else "N/A")

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ZIB Characterization Report - {esc_sample_id}</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            margin: 0;
            padding: 24px;
            background-color: #f8f9fa;
            color: #212529;
        }}
        .header {{
            background: linear-gradient(135deg, #1f4037, #99f2c8);
            color: white;
            padding: 20px 30px;
            border-radius: 8px;
            margin-bottom: 24px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .header h1 {{ margin: 0 0 8px 0; font-size: 24px; }}
        .header p {{ margin: 0; opacity: 0.9; font-size: 14px; }}
        .metrics-card {{
            background: white;
            border: 1px solid #e9ecef;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 24px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        }}
        .metrics-card h3 {{ margin-top: 0; color: #1f4037; border-bottom: 2px solid #e9ecef; padding-bottom: 8px; }}
        .plot-container {{ display: flex; flex-direction: column; gap: 24px; }}
        .plot-box {{
            background: white;
            border: 1px solid #e9ecef;
            border-radius: 8px;
            padding: 16px;
            min-height: 450px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        }}
        .plot-toolbar-wrapper {{
            display: flex;
            flex-direction: column;
            gap: 8px;
            margin-bottom: 8px;
        }}
        .plot-toolbar {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            align-items: center;
        }}
        .plot-diag-banner {{
            background-color: #fff5f5;
            color: #c92a2a;
            border: 1px solid #ffa8a8;
            border-left: 4px solid #e03131;
            border-radius: 6px;
            padding: 7px 12px;
            font-size: 12.5px;
            font-weight: 600;
            line-height: 1.4;
            word-break: break-word;
        }}
        .plot-offline-notice {{
            padding: 24px;
            color: #6c757d;
            text-align: center;
            font-size: 14px;
        }}
        .plot-range-btn {{
            background: #f1f5f9;
            color: #000000;
            border: 1px solid #cbd5e1;
            border-radius: 5px;
            padding: 5px 12px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            white-space: nowrap;
            transition: background 0.15s ease, border-color 0.15s ease;
        }}
        .plot-range-btn:hover {{
            background: #e2e8f0;
            border-color: #94a3b8;
        }}
        .plot-range-btn.active {{
            background: #0284c7;
            color: #ffffff;
            border-color: #0284c7;
        }}
        /* Prevent SVG legend clipPath from truncating legend labels when rendered inside hidden tabs */
        .js-plotly-plot .legend .scrollbox,
        .plotly .legend .scrollbox,
        .js-plotly-plot g.legend {{
            clip-path: none !important;
            overflow: visible !important;
        }}
        .footer {{
            margin-top: 40px;
            text-align: center;
            font-size: 12px;
            color: #6c757d;
        }}
    </style>
</head>
<body>
    <svg id="__plotly_bbox_probe_svg__" style="position:fixed;top:-9999px;left:-9999px;width:200px;height:40px;visibility:hidden;pointer-events:none;">
        <text id="__plotly_bbox_probe_text__" font-size="12">Overpotential Hysteresis</text>
    </svg>
    <div class="header">
        <h1>Autonomous ZIB Electrochemical Characterization Report</h1>
        <p><strong>Sample ID:</strong> {esc_sample_id} | <strong>Technique:</strong> {esc_tech} | <strong>Source:</strong> {esc_file_source}</p>
    </div>

    {summary_card_html}

    <div class="plot-container">
        {divs_html}
    </div>

    <script>
        var __MAP_PLOT_SPECS__ = {specs_json};

        function setPlotVtRange(btn, divId, rangeArr, autoRange) {{
            if (btn && btn.parentElement) {{
                var btns = btn.parentElement.querySelectorAll('.plot-range-btn');
                for (var i = 0; i < btns.length; i++) {{
                    btns[i].classList.remove('active');
                }}
                btn.classList.add('active');
            }}
            if (typeof Plotly !== 'undefined') {{
                if (autoRange) {{
                    Plotly.relayout(divId, {{'xaxis.range': rangeArr, 'xaxis.autorange': true}});
                }} else {{
                    Plotly.relayout(divId, {{'xaxis.range': rangeArr, 'xaxis.autorange': false}});
                }}
            }}
        }}

        function canMeasureSvgText() {{
            try {{
                if (window.frameElement) {{
                    var fr = window.frameElement.getBoundingClientRect();
                    if (fr.width <= 10 || fr.height <= 10) {{
                        return false;
                    }}
                }}
            }} catch (e) {{}}
            var firstPlot = document.querySelector('[id^="plot_"]');
            if (!firstPlot || firstPlot.offsetWidth <= 50) return false;
            var probe = document.getElementById('__plotly_bbox_probe_text__');
            if (probe && probe.getBBox) {{
                try {{
                    var bb = probe.getBBox();
                    if (!bb || bb.width <= 10) return false;
                }} catch (e) {{
                    return false;
                }}
            }}
            return true;
        }}

        function repairSvgLegendsInDom() {{
            var allPlots = document.querySelectorAll('[id^="plot_"]');
            for (var p = 0; p < allPlots.length; p++) {{
                var el = allPlots[p];
                var clipRects = el.querySelectorAll('clipPath[id*="legend"] rect');
                for (var c = 0; c < clipRects.length; c++) {{
                    clipRects[c].setAttribute('width', '2400');
                    clipRects[c].setAttribute('height', '400');
                }}
                var clipNodes = el.querySelectorAll('g.legend, g.legend .scrollbox');
                for (var cn = 0; cn < clipNodes.length; cn++) {{
                    clipNodes[cn].removeAttribute('clip-path');
                }}
                var legend = el.querySelector('g.legend');
                if (!legend) continue;
                var traces = legend.querySelectorAll('g.traces');
                if (!traces || traces.length < 2) continue;

                var cursorX = 0;
                var baseRowY = null;
                var changed = false;

                for (var i = 0; i < traces.length; i++) {{
                    var tr = traces[i];
                    var tf = tr.getAttribute('transform') || 'translate(0, 14.5)';
                    var m = tf.match(/translate\\(\\s*([0-9.\\-]+)[\\s,]+([0-9.\\-]+)/);
                    var curX = m ? parseFloat(m[1]) : 0;
                    var curY = m ? parseFloat(m[2]) : 14.5;
                    if (baseRowY === null) baseRowY = curY;

                    var txtNode = tr.querySelector('text.legendtext');
                    var txtStr = txtNode ? (txtNode.textContent || '').trim() : '';
                    var measuredW = 0;
                    if (txtNode) {{
                        try {{
                            if (txtNode.getComputedTextLength) {{
                                measuredW = Math.max(measuredW, txtNode.getComputedTextLength());
                            }}
                        }} catch (e) {{}}
                        try {{
                            if (txtNode.getBBox) {{
                                measuredW = Math.max(measuredW, txtNode.getBBox().width);
                            }}
                        }} catch (e) {{}}
                    }}
                    var minCharW = txtStr.length * 7.4;
                    var effectiveTextW = Math.max(measuredW, minCharW, 60);
                    var itemW = Math.ceil(effectiveTextW + 58);

                    var toggleRect = tr.querySelector('rect.legendtoggle');
                    if (toggleRect) {{
                        toggleRect.setAttribute('width', String(Math.ceil(effectiveTextW + 48)));
                    }}

                    if (i > 0 && Math.abs(curY - baseRowY) < 12) {{
                        if (curX < cursorX - 2) {{
                            curX = cursorX;
                            tr.setAttribute('transform', 'translate(' + curX + ',' + baseRowY + ')');
                            changed = true;
                        }}
                    }}
                    cursorX = curX + itemW;
                }}

                var totalLegendW = Math.max(cursorX, 180);
                var bgRect = legend.querySelector('rect.bg');
                if (bgRect) {{
                    var oldBgW = parseFloat(bgRect.getAttribute('width') || '0');
                    if (oldBgW < totalLegendW) {{
                        bgRect.setAttribute('width', String(totalLegendW));
                        changed = true;
                    }}
                }}

                if (changed) {{
                    var legTf = legend.getAttribute('transform') || '';
                    var lm = legTf.match(/translate\\(\\s*([0-9.\\-]+)[\\s,]+([0-9.\\-]+)/);
                    var legY = lm ? parseFloat(lm[2]) : 0;
                    var dragRect = el.querySelector('.nsewdrag');
                    var plotLeft = dragRect ? parseFloat(dragRect.getAttribute('x') || '65') : 65;
                    var plotW = dragRect ? parseFloat(dragRect.getAttribute('width') || '0') : 0;
                    if (plotW <= 50) {{
                        plotW = Math.max(200, (el.clientWidth || 650) - 95);
                    }}
                    var plotCenter = plotLeft + plotW / 2;
                    var newLegX = Math.max(10, Math.round(plotCenter - totalLegendW / 2));
                    legend.setAttribute('transform', 'translate(' + newLegX + ',' + legY + ')');
                }}
            }}
        }}

        function hasCollapsedLegendOrBBox() {{
            for (var i = 0; i < __MAP_PLOT_SPECS__.length; i++) {{
                var el = document.getElementById(__MAP_PLOT_SPECS__[i].divId);
                if (!el) continue;
                var traces = el.querySelectorAll('g.legend g.traces');
                if (traces && traces.length >= 2) {{
                    var bg = el.querySelector('g.legend rect.bg');
                    var bgW = bg ? parseFloat(bg.getAttribute('width') || '0') : 0;
                    if (bgW < 220) return true;
                    var tr1 = traces[1].getAttribute('transform') || '';
                    var m = tr1.match(/translate\\(\\s*([0-9.\\-]+)/);
                    if (m && parseFloat(m[1]) < 150) {{
                        return true;
                    }}
                }}
            }}
            return false;
        }}

        function attachAfterPlotListeners() {{
            var allPlots = document.querySelectorAll('[id^="plot_"]');
            for (var i = 0; i < allPlots.length; i++) {{
                var el = allPlots[i];
                if (el && typeof el.on === 'function' && !el.__hasLegendRepairListener__) {{
                    el.__hasLegendRepairListener__ = true;
                    el.on('plotly_afterplot', function() {{
                        repairSvgLegendsInDom();
                    }});
                }}
            }}
        }}

        function renderAllPlotsFromSpecs(purgeFirst) {{
            if (typeof Plotly === 'undefined') {{
                for (var k = 0; k < __MAP_PLOT_SPECS__.length; k++) {{
                    var fallbackEl = document.getElementById(__MAP_PLOT_SPECS__[k].divId);
                    if (fallbackEl && !fallbackEl.innerHTML) {{
                        fallbackEl.innerHTML = '<div class="plot-offline-notice">Interactive Plotly.js library could not be loaded (offline environment).</div>';
                    }}
                }}
                return;
            }}
            if (purgeFirst && Plotly.Drawing && Plotly.Drawing.savedBBoxes) {{
                Plotly.Drawing.savedBBoxes = {{}};
            }}
            for (var i = 0; i < __MAP_PLOT_SPECS__.length; i++) {{
                var spec = __MAP_PLOT_SPECS__[i];
                var el = document.getElementById(spec.divId);
                if (!el) continue;
                try {{
                    if (purgeFirst) {{
                        Plotly.purge(el);
                    }}
                    var layoutCopy = Object.assign({{}}, spec.layout);
                    Plotly.newPlot(el, spec.data, layoutCopy, {{responsive: true}});
                }} catch (e) {{}}
            }}
            attachAfterPlotListeners();
            repairSvgLegendsInDom();
        }}

        function rebuildAllPlotsClean() {{
            renderAllPlotsFromSpecs(true);
        }}

        var __initialVisible__ = canMeasureSvgText();
        renderAllPlotsFromSpecs(false);

        var __replottedWhenVisible__ = __initialVisible__ && !hasCollapsedLegendOrBBox();
        var __lastContainerWidth__ = 0;
        var __pollTimer__ = null;
        var __pollTicks__ = 0;

        function stopPollTimer() {{
            if (__pollTimer__ !== null) {{
                clearInterval(__pollTimer__);
                __pollTimer__ = null;
            }}
        }}

        function checkAndRepairPlots() {{
            repairSvgLegendsInDom();
            if (!canMeasureSvgText()) return;
            var firstPlot = document.querySelector('[id^="plot_"]');
            var curW = firstPlot ? firstPlot.offsetWidth : 0;
            if (!__replottedWhenVisible__ || hasCollapsedLegendOrBBox()) {{
                __lastContainerWidth__ = curW;
                __replottedWhenVisible__ = true;
                rebuildAllPlotsClean();
            }} else if (__lastContainerWidth__ > 0 && Math.abs(curW - __lastContainerWidth__) > 15) {{
                __lastContainerWidth__ = curW;
                if (typeof Plotly !== 'undefined' && Plotly.Plots && Plotly.Plots.resize) {{
                    for (var i = 0; i < __MAP_PLOT_SPECS__.length; i++) {{
                        var el = document.getElementById(__MAP_PLOT_SPECS__[i].divId);
                        if (el) {{
                            try {{ Plotly.Plots.resize(el); }} catch (e) {{}}
                        }}
                    }}
                }}
            }} else if (__lastContainerWidth__ === 0) {{
                __lastContainerWidth__ = curW;
            }}
            repairSvgLegendsInDom();
            if (__replottedWhenVisible__ && !hasCollapsedLegendOrBBox()) {{
                stopPollTimer();
            }}
        }}

        if (!__replottedWhenVisible__) {{
            __pollTimer__ = setInterval(function() {{
                __pollTicks__ += 1;
                checkAndRepairPlots();
                if (__pollTicks__ >= 150) {{
                    stopPollTimer();
                }}
            }}, 200);
        }}

        window.addEventListener('resize', function() {{
            setTimeout(checkAndRepairPlots, 80);
        }});

        if (typeof ResizeObserver !== 'undefined') {{
            var ro = new ResizeObserver(function() {{
                checkAndRepairPlots();
            }});
            var plotNodes = document.querySelectorAll('[id^="plot_"]');
            for (var j = 0; j < plotNodes.length; j++) {{
                ro.observe(plotNodes[j]);
            }}
        }}
    </script>

    <div class="footer">
        Materials Acceleration Platform (MAP) for Aqueous Zinc-Ion Batteries • Generated autonomously on {esc_created_at}
    </div>
</body>
</html>
"""


# Convenient top-level functional exports
create_cv_figure = ElectrochemicalPlotEngine.create_cv_figure
create_lsv_figures = ElectrochemicalPlotEngine.create_lsv_figures
create_eis_figure = ElectrochemicalPlotEngine.create_eis_figure
create_dqdv_figure = ElectrochemicalPlotEngine.create_dqdv_figure
create_bo_surface_figure = ElectrochemicalPlotEngine.create_bo_surface_figure
create_bo_convergence_figure = ElectrochemicalPlotEngine.create_bo_convergence_figure
