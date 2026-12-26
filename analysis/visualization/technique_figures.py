"""Theme-agnostic, decimated & WebGL-enabled Plotly figure builders for all electrochemical
techniques (`CV`, `LSV`, `EIS`, `dQ/dV`, `Symmetric`, `Asymmetric`, `Full Cell`, `Generic`)
and Tab 3/4 experimental design charts (`DoE Design`, `OT-2 Deck Heatmap`, `Pareto Frontier`).

Reuses:
- `analysis.visualization.common.{decimate_xy_minmax,extract_normalized_eis_arrays,resolve_eis_apex_index}`
- `analysis.processing.math_engine.MathEngine.segment_half_cycle_bounds`
- `orchestration.scoring.{resolve_active_symmetric_metric,resolve_full_cell_ee}`
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go

from analysis.processing.math_engine import MathEngine
from analysis.visualization.common import (
    MAX_PLOT_POINTS,
    apply_theme_agnostic_layout,
    decimate_xy_minmax,
    esc,
    extract_normalized_eis_arrays,
    fmt_num,
    format_failure_mode_label,
    hours_to_time_unit,
    is_finite_num,
    resolve_eis_apex_index,
)
from models import (
    DispensingSchedule,
    DoEPlan,
    ElectrochemicalAnalysisReport,
    FormulatedCellResult,
)
from orchestration.scoring import resolve_active_symmetric_metric


# -----------------------------------------------------------------------------
# Core Technique Plotly Builders (CV, LSV, EIS, dQ/dV)
# -----------------------------------------------------------------------------

def create_cv_figure(
    report: ElectrochemicalAnalysisReport,
    *,
    title: Optional[str] = None,
    height: int = 450,
    trace_color: str = "#1f77b4",
) -> go.Figure:
    """Create theme-agnostic Plotly Figure for Cyclic Voltammetry with peaks & onset vlines."""
    d = report.processed_data
    cv = report.cv
    v_plot, i_plot, use_gl = decimate_xy_minmax(d.voltage_v, d.current_ma, max_pts=MAX_PLOT_POINTS)
    scatter_cls = go.Scattergl if use_gl else go.Scatter

    fig = go.Figure()
    fig.add_trace(scatter_cls(
        x=v_plot,
        y=i_plot,
        mode="lines",
        name="Cyclic Voltammogram",
        line=dict(color=trace_color, width=2),
    ))
    if cv and is_finite_num(cv.anodic_peak_potential_epa_v) and is_finite_num(cv.anodic_peak_current_ipa_ma):
        fig.add_trace(go.Scatter(
            x=[float(cv.anodic_peak_potential_epa_v)],
            y=[float(cv.anodic_peak_current_ipa_ma)],
            mode="markers+text",
            name=f"E_pa ({float(cv.anodic_peak_potential_epa_v):.3f} V)",
            text=["E_pa"],
            textposition="top center",
            marker=dict(symbol="triangle-up", size=13, color="#d62728", line=dict(width=1, color="black")),
        ))
    if cv and is_finite_num(cv.cathodic_peak_potential_epc_v) and is_finite_num(cv.cathodic_peak_current_ipc_ma):
        fig.add_trace(go.Scatter(
            x=[float(cv.cathodic_peak_potential_epc_v)],
            y=[float(cv.cathodic_peak_current_ipc_ma)],
            mode="markers+text",
            name=f"E_pc ({float(cv.cathodic_peak_potential_epc_v):.3f} V)",
            text=["E_pc"],
            textposition="bottom center",
            marker=dict(symbol="triangle-down", size=13, color="#2ca02c", line=dict(width=1, color="black")),
        ))
    if cv and is_finite_num(cv.plating_onset_potential_v):
        fig.add_vline(
            x=float(cv.plating_onset_potential_v),
            line_dash="dot",
            line_color="#7f7f7f",
            annotation_text=f"Plating Onset: {float(cv.plating_onset_potential_v):.3f} V",
            annotation_position="bottom left",
        )
    if cv and is_finite_num(cv.stripping_onset_potential_v):
        fig.add_vline(
            x=float(cv.stripping_onset_potential_v),
            line_dash="dot",
            line_color="#ff7f0e",
            annotation_text=f"Stripping Onset: {float(cv.stripping_onset_potential_v):.3f} V",
            annotation_position="top right",
        )
    return apply_theme_agnostic_layout(
        fig,
        title=title or f"Cyclic Voltammogram ({esc(report.file_source)})",
        xaxis=dict(title=dict(text="Cell Potential vs Zn/Zn²⁺ (V)", standoff=10), automargin=True),
        yaxis=dict(title="Current (mA)", automargin=True),
        legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5),
        height=height,
        margin=dict(l=55, r=25, t=55, b=95),
    )


def create_lsv_figures(
    report: ElectrochemicalAnalysisReport,
    *,
    lsv_title: Optional[str] = None,
    tafel_title: Optional[str] = None,
    height: int = 400,
) -> Tuple[go.Figure, go.Figure]:
    """Create dual theme-agnostic Plotly figures for LSV polarization and Tafel kinetics."""
    d = report.processed_data
    lsv = report.lsv

    v_plot, j_plot, use_gl = decimate_xy_minmax(d.voltage_v, d.current_density_ma_cm2, max_pts=MAX_PLOT_POINTS)
    scatter_cls = go.Scattergl if use_gl else go.Scatter

    fig_lsv = go.Figure()
    fig_lsv.add_trace(scatter_cls(
        x=v_plot,
        y=j_plot,
        mode="lines",
        name="j (mA/cm²)",
        line=dict(color="#d62728", width=2),
    ))
    if lsv and is_finite_num(lsv.corrosion_potential_ecorr_v):
        fig_lsv.add_vline(
            x=float(lsv.corrosion_potential_ecorr_v),
            line_dash="dash",
            line_color="#1f77b4",
            annotation_text=f"E_corr: {float(lsv.corrosion_potential_ecorr_v):.3f} V",
            annotation_position="top left",
        )
    if lsv and is_finite_num(lsv.her_onset_potential_v):
        fig_lsv.add_vline(
            x=float(lsv.her_onset_potential_v),
            line_dash="dot",
            line_color="#9467bd",
            annotation_text=f"HER: {float(lsv.her_onset_potential_v):.3f} V",
            annotation_position="bottom right",
        )
    apply_theme_agnostic_layout(
        fig_lsv,
        title=lsv_title or "LSV Polarization Curve (j vs V)",
        xaxis=dict(title="Potential vs Zn/Zn²⁺ (V)", automargin=True),
        yaxis=dict(title="Current Density j (mA/cm²)", automargin=True),
        height=height,
        margin=dict(l=55, r=25, t=55, b=60),
    )

    j_abs = np.abs(np.asarray(j_plot, dtype=float)) if j_plot else np.array([], dtype=float)
    log_j = [float(x) for x in np.round(np.log10(np.maximum(j_abs, 1e-8)), 4).tolist()] if len(j_abs) > 0 else []

    fig_tafel = go.Figure()
    fig_tafel.add_trace(scatter_cls(
        x=v_plot,
        y=log_j,
        mode="lines",
        name="log₁₀ |j| (mA/cm²)",
        line=dict(color="#9467bd", width=2),
    ))
    if lsv and is_finite_num(lsv.corrosion_potential_ecorr_v):
        fig_tafel.add_vline(
            x=float(lsv.corrosion_potential_ecorr_v),
            line_dash="dash",
            line_color="#1f77b4",
            annotation_text=f"E_corr: {float(lsv.corrosion_potential_ecorr_v):.3f} V",
            annotation_position="top left",
        )
    apply_theme_agnostic_layout(
        fig_tafel,
        title=tafel_title or "Tafel Slope Kinetics (log₁₀|j| vs V)",
        xaxis=dict(title="Potential vs Zn/Zn²⁺ (V)", automargin=True),
        yaxis=dict(title="log₁₀ |j| (mA/cm²)", automargin=True),
        height=height,
        margin=dict(l=55, r=25, t=55, b=60),
    )
    return fig_lsv, fig_tafel


def create_eis_figure(
    report: ElectrochemicalAnalysisReport,
    *,
    title: Optional[str] = None,
    height: int = 480,
) -> go.Figure:
    """Create theme-agnostic Nyquist plot with 1:1 aspect ratio and semicircle-apex anchor."""
    eis = report.eis
    zr, neg_zi, freq = extract_normalized_eis_arrays(report)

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

        if eis is not None and is_finite_num(eis.solution_resistance_rs_ohm):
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

        if eis is not None and is_finite_num(eis.charge_transfer_resistance_rct_ohm):
            apex_idx = resolve_eis_apex_index(zr, neg_zi, freq, eis)
            if apex_idx is not None and apex_idx < len(zr):
                freq_text = (
                    f"f_apex: {float(eis.characteristic_frequency_hz):.1f} Hz"
                    if is_finite_num(eis.characteristic_frequency_hz)
                    else "Semicircle Apex"
                )
                fig.add_annotation(
                    x=zr[apex_idx],
                    y=neg_zi[apex_idx],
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

    return apply_theme_agnostic_layout(
        fig,
        title=title or f"Nyquist Impedance Spectrum ({esc(report.file_source)})",
        xaxis=dict(title="Z' (Ω)", automargin=True),
        yaxis=dict(title="-Z'' (Ω)", scaleanchor="x", scaleratio=1, automargin=True),
        height=height,
        margin=dict(l=55, r=25, t=55, b=60),
    )


def create_dqdv_figure(
    report: ElectrochemicalAnalysisReport,
    window_length: int = 15,
    polyorder: int = 3,
    max_cycles: int = 8,
) -> go.Figure:
    """
    Create differential capacity dQ/dV vs V plot split cleanly by cycle and charge/discharge
    half-cycle via `MathEngine.segment_half_cycle_bounds`.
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

    use_precomputed = (
        d.dq_dv is not None
        and len(d.dq_dv) == n
        and window_length == 15
        and polyorder == 3
    )
    if use_precomputed and d.dq_dv is not None:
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
        return apply_theme_agnostic_layout(
            fig,
            title=f"Differential Capacity Analysis dQ/dV ({esc(report.file_source)})",
            xaxis=dict(title="Cell Potential vs Zn/Zn²⁺ (V)", automargin=True),
            yaxis=dict(title=y_label, automargin=True),
            height=400,
        )

    v_arr = np.asarray(d.voltage_v, dtype=float)
    dq_arr = np.asarray(dq_vals, dtype=float)
    has_current = bool(d.current_ma and len(d.current_ma) == n)
    current_seq: Sequence[float] = d.current_ma if has_current else [0.0] * n
    pol, bounds = MathEngine.segment_half_cycle_bounds(
        current_seq,
        step_index=d.step_index,
        cycle_number=d.cycle_number,
        current_threshold_ma=0.005,
    )

    segments: List[Tuple[int, int, int, int]] = []
    inferred_cyc = 1
    prev_active_pol = 0
    for s_idx, e_idx in zip(bounds[:-1], bounds[1:]):
        if e_idx - s_idx < 3:
            continue
        seg_pol = int(pol[s_idx + (e_idx - s_idx) // 2])
        if has_current and seg_pol == 0:
            continue
        if d.cycle_number is not None and len(d.cycle_number) == n:
            cyc_val = int(d.cycle_number[s_idx + (e_idx - s_idx) // 2])
        else:
            if prev_active_pol != 0 and seg_pol == 1 and prev_active_pol == -1:
                inferred_cyc += 1
            cyc_val = inferred_cyc
        if seg_pol != 0:
            prev_active_pol = seg_pol
        segments.append((s_idx, e_idx, cyc_val, seg_pol))

    if len(segments) <= 1:
        if len(segments) == 1:
            s0, e0, _, _ = segments[0]
            vx, dy, use_gl = decimate_xy_minmax(v_arr[s0:e0], dq_arr[s0:e0], max_pts=MAX_PLOT_POINTS)
        else:
            vx, dy, use_gl = decimate_xy_minmax(v_arr, dq_arr, max_pts=MAX_PLOT_POINTS)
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
            selected_cycles = {unique_cycles[int(i)] for i in pick_idx}
        else:
            selected_cycles = set(unique_cycles)

        palette = [
            "#1f77b4", "#d62728", "#2ca02c", "#9467bd",
            "#ff7f0e", "#17becf", "#e377c2", "#8c564b",
        ]
        cyc_color_map = {c: palette[idx % len(palette)] for idx, c in enumerate(sorted(selected_cycles))}
        grouped: Dict[Tuple[int, int], Tuple[List[Optional[float]], List[Optional[float]]]] = {}
        per_seg_budget = max(500, MAX_PLOT_POINTS // max(1, len(selected_cycles) * 2))

        for s_idx, e_idx, cyc_val, seg_pol in segments:
            if cyc_val not in selected_cycles:
                continue
            vx, dy, _ = decimate_xy_minmax(v_arr[s_idx:e_idx], dq_arr[s_idx:e_idx], max_pts=per_seg_budget)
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
        scatter_cls = go.Scattergl if total_pts > MAX_PLOT_POINTS else go.Scatter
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

    return apply_theme_agnostic_layout(
        fig,
        title=f"Differential Capacity Analysis dQ/dV ({esc(report.file_source)})",
        xaxis=dict(title="Cell Potential vs Zn/Zn²⁺ (V)", automargin=True),
        yaxis=dict(title=y_label, automargin=True),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        height=420,
        margin=dict(l=55, r=25, t=55, b=85),
    )


# -----------------------------------------------------------------------------
# Decimated Galvanostatic & Generic Plotly Builders (Tab 4 & HTML Dashboards)
# -----------------------------------------------------------------------------

def compute_symmetric_window_info(report: ElectrochemicalAnalysisReport) -> Dict[str, Any]:
    """Compute unit-aligned symmetric window bounds, median active |j|, and failure metadata."""
    d = report.processed_data
    symm = report.symmetric_cell
    t_unit = d.time_unit or "h"

    tts = symm.total_test_summary if symm else None
    raw_fail_mode = (
        (tts.get("failure_mode") if tts is not None else None)
        or (symm.failure_mode if symm else "none")
    )
    fail_mode_l = str(raw_fail_mode or "none").strip().lower()
    has_failure = symm is not None and (
        symm.failure_time_hours is not None
        and (
            symm.short_circuit_detected
            or symm.soft_short_detected
            or fail_mode_l not in ("none", "", "null", "n/a")
        )
    )

    finite_t = [float(t) for t in d.display_time if is_finite_num(t)] if d.display_time else []
    max_t = max(finite_t) if finite_t else 0.0

    t_fail_display: Optional[float] = None
    t_window_max = max_t
    if has_failure and symm is not None and is_finite_num(symm.failure_time_hours):
        t_fail_h = float(symm.failure_time_hours)
        t_fail_display = hours_to_time_unit(t_fail_h, t_unit)
        buffer_h = max(min(5.0, 0.25 * max(t_fail_h, 0.1)), 0.05 * t_fail_h)
        buffer_display = hours_to_time_unit(buffer_h, t_unit)
        t_window_max = (
            min(round(t_fail_display + buffer_display, 4), max_t)
            if max_t > 0.0
            else round(t_fail_display + buffer_display, 4)
        )

    init_24h_display = hours_to_time_unit(24.0, t_unit)
    init_24h_max = round(min(init_24h_display, max_t), 4) if max_t > 0.0 else round(init_24h_display, 4)

    curr_dens = 0.0
    if d.current_density_ma_cm2:
        j_arr = np.asarray([float(v) for v in d.current_density_ma_cm2 if is_finite_num(v)], dtype=float)
        if len(j_arr) > 0:
            abs_j = np.abs(j_arr)
            active_j = abs_j[abs_j > 1e-4]
            curr_dens = float(np.median(active_j)) if len(active_j) > 0 else float(np.median(abs_j))

    return {
        "t_unit": t_unit,
        "raw_fail_mode": raw_fail_mode,
        "fail_mode_l": fail_mode_l,
        "has_failure": has_failure,
        "max_t": max_t,
        "t_fail_display": t_fail_display,
        "t_window_max": t_window_max,
        "init_24h_max": init_24h_max,
        "curr_dens": curr_dens,
    }


def create_symmetric_figures(
    report: ElectrochemicalAnalysisReport,
    *,
    view_mode: str = "stable",
    max_points: int = MAX_PLOT_POINTS,
    voltage_title: Optional[str] = None,
    cycle_title: Optional[str] = None,
    voltage_trace_name: str = "Voltage (V)",
    include_empty_cycle_fig: bool = False,
) -> Tuple[go.Figure, Optional[go.Figure]]:
    """
    Create theme-agnostic, decimated WebGL Plotly figures for Symmetric `Zn||Zn` cycling:
    `(fig_voltage, fig_cycle_metrics)`.
    """
    d = report.processed_data
    symm = report.symmetric_cell
    info = compute_symmetric_window_info(report)
    t_unit = str(info["t_unit"])
    t_fail_disp: Optional[float] = info["t_fail_display"]
    max_t = float(info["max_t"])

    plot_x, plot_y, use_gl = decimate_xy_minmax(d.display_time, d.voltage_v, max_pts=max_points)
    scatter_cls = go.Scattergl if use_gl else go.Scatter

    fig_v = go.Figure()
    fig_v.add_trace(scatter_cls(
        x=plot_x,
        y=plot_y,
        mode="lines",
        name=voltage_trace_name,
        line=dict(color="#1f77b4", width=1.5),
    ))

    xaxis_cfg: Dict[str, Any] = {
        "title": {"text": f"Time ({esc(t_unit)})", "standoff": 14},
        "rangeslider": {"visible": True},
        "automargin": True,
    }
    if view_mode == "stable" and t_fail_disp is not None:
        xaxis_cfg["range"] = [0, info["t_window_max"]]
    elif view_mode == "zoom":
        xaxis_cfg["range"] = [0, info["init_24h_max"]]
    elif view_mode == "full" and max_t > 0.0:
        xaxis_cfg["range"] = [0, max_t]

    if t_fail_disp is not None:
        fig_v.add_vline(x=t_fail_disp, line_width=2, line_dash="dash", line_color="#d62728")

    apply_theme_agnostic_layout(
        fig_v,
        title=voltage_title or f"Galvanostatic Voltage Profile ({info['curr_dens']:.2f} mA/cm²)",
        xaxis=xaxis_cfg,
        yaxis=dict(title="Cell Potential vs Zn/Zn²⁺ (V)", automargin=True),
        height=410,
        margin=dict(l=65, r=30, t=55, b=75),
    )

    cyc_metrics = symm.cycle_metrics if symm else []
    if not cyc_metrics and not include_empty_cycle_fig:
        return fig_v, None

    cyc_nums = [m.cycle_number for m in cyc_metrics]
    overpots = [m.overpotential_mv for m in cyc_metrics]
    hyst = [m.voltage_hysteresis_mv for m in cyc_metrics]

    fig_cyc = go.Figure()
    fig_cyc.add_trace(go.Scatter(
        x=cyc_nums,
        y=overpots,
        mode="lines+markers",
        name="Overpotential η (mV)",
        line=dict(color="#d62728", width=2),
    ))
    fig_cyc.add_trace(go.Scatter(
        x=cyc_nums,
        y=hyst,
        mode="lines+markers",
        name="Hysteresis ΔV (mV)",
        line=dict(color="#ff7f0e", width=1.5, dash="dash"),
    ))
    if symm is not None and symm.failure_cycle is not None and cyc_nums:
        fig_cyc.add_vline(x=symm.failure_cycle, line_width=2, line_dash="dash", line_color="#d62728")

    apply_theme_agnostic_layout(
        fig_cyc,
        title=cycle_title or "Zinc Stripping/Plating Overpotential & Hysteresis Evolution",
        xaxis=dict(title=dict(text="Cycle Number", standoff=10), automargin=True),
        yaxis=dict(title="Overpotential / Hysteresis (mV)", automargin=True),
        legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5),
        height=380,
        margin=dict(l=65, r=30, t=55, b=95),
    )
    return fig_v, fig_cyc


def create_asymmetric_figures(
    report: ElectrochemicalAnalysisReport,
    *,
    max_points: int = MAX_PLOT_POINTS,
    voltage_title: Optional[str] = None,
    ce_title: Optional[str] = None,
    nuc_title: Optional[str] = None,
    voltage_trace_name: str = "Voltage (V)",
    include_empty_cycle_figs: bool = False,
) -> Tuple[go.Figure, Optional[go.Figure], Optional[go.Figure]]:
    """
    Create theme-agnostic, decimated WebGL Plotly figures for Asymmetric `Zn||Cu` half-cells:
    `(fig_voltage, fig_ce, fig_nucleation)`.
    """
    d = report.processed_data
    asymm = report.asymmetric_cell
    t_unit = d.time_unit or "h"

    plot_x, plot_y, use_gl = decimate_xy_minmax(d.display_time, d.voltage_v, max_pts=max_points)
    scatter_cls = go.Scattergl if use_gl else go.Scatter

    fig_v = go.Figure()
    fig_v.add_trace(scatter_cls(
        x=plot_x,
        y=plot_y,
        mode="lines",
        name=voltage_trace_name,
        line=dict(color="#1f77b4", width=1.5),
    ))
    apply_theme_agnostic_layout(
        fig_v,
        title=voltage_title or "Asymmetric Cell Plating/Stripping Profiles",
        xaxis=dict(title=f"Time ({esc(t_unit)})", rangeslider=dict(visible=True, thickness=0.10), automargin=True),
        yaxis=dict(title="Potential vs Zn/Zn²⁺ (V)", automargin=True),
        height=400,
        margin=dict(l=65, r=30, t=55, b=60),
    )

    cyc_metrics = asymm.cycle_metrics if asymm else []
    if not cyc_metrics and not include_empty_cycle_figs:
        return fig_v, None, None

    cyc_nums = [m.cycle_number for m in cyc_metrics]
    ces = [m.coulombic_efficiency_percent for m in cyc_metrics]
    nucs = [m.nucleation_overpotential_mv for m in cyc_metrics]

    valid_ces = [float(v) for v in ces if is_finite_num(v)]
    ce_max = max(105.0, max(valid_ces) + 5.0) if valid_ces else 105.0

    fig_ce = go.Figure()
    fig_ce.add_trace(go.Scatter(
        x=cyc_nums,
        y=ces,
        mode="lines+markers",
        name="Coulombic Efficiency (%)",
        line=dict(color="#2ca02c", width=2),
    ))
    apply_theme_agnostic_layout(
        fig_ce,
        title=ce_title or "Coulombic Efficiency (CE) Retention across Plating/Stripping Cycles",
        xaxis=dict(title="Cycle Number", automargin=True),
        yaxis=dict(title="Coulombic Efficiency (%)", range=[0, min(150.0, ce_max)], automargin=True),
        height=350,
        margin=dict(l=65, r=30, t=55, b=60),
    )

    fig_nuc = go.Figure()
    fig_nuc.add_trace(go.Scatter(
        x=cyc_nums,
        y=nucs,
        mode="lines+markers",
        name="Nucleation Overpotential (mV)",
        line=dict(color="#9467bd", width=1.5, dash="dash"),
    ))
    apply_theme_agnostic_layout(
        fig_nuc,
        title=nuc_title or "Zinc Nucleation Overpotential Evolution",
        xaxis=dict(title="Cycle Number", automargin=True),
        yaxis=dict(title="Nucleation Overpotential (mV)", automargin=True),
        height=350,
        margin=dict(l=65, r=30, t=55, b=60),
    )
    return fig_v, fig_ce, fig_nuc


def create_full_cell_figures(
    report: ElectrochemicalAnalysisReport,
    *,
    max_points: int = MAX_PLOT_POINTS,
    capacity_title: Optional[str] = None,
    voltage_title: Optional[str] = None,
    capacity_trace_name: Optional[str] = None,
    ce_trace_name: str = "Coulombic Efficiency (%)",
    voltage_trace_name: str = "Cell Voltage (V)",
) -> Tuple[go.Figure, Optional[go.Figure]]:
    """
    Create theme-agnostic Plotly figures for Full-Cell cycling:
    `(fig_capacity_ce, fig_voltage_or_none)` with decimated WebGL voltage trace.
    """
    d = report.processed_data
    fc = report.full_cell
    cap_unit = (fc.capacity_unit if (fc and fc.capacity_unit) else "mAh/g")

    ce_series: List[Optional[float]] = [
        float(v) if is_finite_num(v) else None
        for v in (fc.coulombic_efficiencies if (fc and fc.coulombic_efficiencies) else [])
    ]
    valid_ces = [v for v in ce_series if v is not None]
    min_ce = min(valid_ces) if valid_ces else 80.0
    max_ce = max(valid_ces) if valid_ces else 100.0
    y2_min = max(0.0, min(80.0, min_ce - 5.0))
    y2_max = min(150.0, max(105.0, max_ce + 5.0))

    fig_cap = go.Figure()
    fig_cap.add_trace(go.Scatter(
        x=fc.cycle_numbers if fc else [],
        y=fc.discharge_capacities_mah_g if fc else [],
        mode="lines+markers",
        name=capacity_trace_name or f"Discharge Capacity ({cap_unit})",
        line=dict(color="#1f77b4", width=2),
        marker=dict(symbol="circle", size=6, color="#1f77b4"),
        yaxis="y1",
    ))
    fig_cap.add_trace(go.Scatter(
        x=fc.cycle_numbers if fc else [],
        y=ce_series,
        mode="lines+markers",
        name=ce_trace_name,
        line=dict(color="#ff7f0e", width=1.5, dash="dot"),
        marker=dict(symbol="diamond", size=6, color="#ff7f0e"),
        yaxis="y2",
    ))
    apply_theme_agnostic_layout(
        fig_cap,
        title=capacity_title or "Full Cell Specific Capacity & Coulombic Efficiency vs Cycle",
        xaxis=dict(title=dict(text="Cycle Number", standoff=10), showgrid=True, automargin=True),
        yaxis=dict(title=f"Discharge Capacity ({cap_unit})", side="left", showgrid=True, automargin=True),
        yaxis2=dict(
            title="Coulombic Efficiency (%)",
            overlaying="y",
            side="right",
            showgrid=False,
            range=[y2_min, y2_max],
            automargin=True,
        ),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5),
        height=450,
        margin=dict(l=65, r=65, t=60, b=95),
    )

    is_summary = bool(d.metadata.get("is_cycle_summary", False)) if d.metadata else False
    fig_v: Optional[go.Figure] = None
    if not is_summary and len(d.voltage_v) > (len(fc.cycle_numbers) if fc else 1):
        plot_x, plot_y, use_gl = decimate_xy_minmax(d.display_time, d.voltage_v, max_pts=max_points)
        scatter_cls = go.Scattergl if use_gl else go.Scatter
        fig_v = go.Figure()
        fig_v.add_trace(scatter_cls(
            x=plot_x,
            y=plot_y,
            mode="lines",
            name=voltage_trace_name,
            line=dict(color="#1f77b4", width=1.5),
        ))
        apply_theme_agnostic_layout(
            fig_v,
            title=voltage_title or "Full Cell Galvanostatic Voltage Curve",
            xaxis=dict(title=f"Time ({esc(d.time_unit or 'h')})", rangeslider=dict(visible=True, thickness=0.10), automargin=True),
            yaxis=dict(title="Cell Voltage (V)", automargin=True),
            height=400,
            margin=dict(l=65, r=30, t=55, b=60),
        )

    return fig_cap, fig_v


def create_generic_figures(
    report: ElectrochemicalAnalysisReport,
    *,
    max_points: int = MAX_PLOT_POINTS,
    voltage_title: Optional[str] = None,
    current_title: Optional[str] = None,
    voltage_trace_name: str = "Voltage (V)",
) -> Tuple[go.Figure, Optional[go.Figure]]:
    """Create decimated WebGL generic potential and optional current time-series figures."""
    d = report.processed_data
    t_unit = d.time_unit or "h"

    vx, vy, use_gl_v = decimate_xy_minmax(d.display_time, d.voltage_v, max_pts=max_points)
    v_cls = go.Scattergl if use_gl_v else go.Scatter
    fig_v = go.Figure()
    fig_v.add_trace(v_cls(
        x=vx,
        y=vy,
        mode="lines",
        name=voltage_trace_name,
        line=dict(color="#1f77b4", width=1.5),
    ))
    apply_theme_agnostic_layout(
        fig_v,
        title=voltage_title or "Electrochemical Time Series",
        xaxis=dict(title=f"Time ({esc(t_unit)})", rangeslider=dict(visible=True), automargin=True),
        yaxis=dict(title="Voltage (V)", automargin=True),
        height=400,
    )

    fig_i: Optional[go.Figure] = None
    if d.current_ma and any(is_finite_num(x) and abs(float(x)) > 0.001 for x in d.current_ma):
        ix, iy, use_gl_i = decimate_xy_minmax(d.display_time, d.current_ma, max_pts=max_points)
        i_cls = go.Scattergl if use_gl_i else go.Scatter
        fig_i = go.Figure()
        fig_i.add_trace(i_cls(
            x=ix,
            y=iy,
            mode="lines",
            name="Current (mA)",
            line=dict(color="#ff7f0e", width=1.5),
        ))
        apply_theme_agnostic_layout(
            fig_i,
            title=current_title or f"Applied Current vs Time ({esc(report.file_source)})",
            xaxis=dict(title=f"Time ({esc(t_unit)})", automargin=True),
            yaxis=dict(title="Current (mA)", automargin=True),
            height=300,
        )

    return fig_v, fig_i


# -----------------------------------------------------------------------------
# Tab 3/4 Experimental Design & Campaign Trade-Off Figures
# -----------------------------------------------------------------------------

_DOE_ROUND_COLORS: Dict[int, str] = {
    0: "#1f77b4",
    1: "#2ca02c",
    2: "#ff7f0e",
    3: "#9467bd",
    4: "#17becf",
}

_LABEL_OFFSET_CANDIDATES: Tuple[Tuple[int, int, bool, str], ...] = (
    (0, 20, False, "bottom center"),
    (0, -20, False, "top center"),
    (28, 0, False, "middle right"),
    (-28, 0, False, "middle left"),
    (24, 17, False, "bottom right"),
    (-24, -17, False, "top left"),
    (24, -17, False, "top right"),
    (-24, 17, False, "bottom left"),
    (-38, -26, True, "top left"),
    (38, -26, True, "top right"),
    (38, 26, True, "bottom right"),
    (-38, 26, True, "bottom left"),
    (0, -38, True, "top center"),
    (0, 38, True, "bottom center"),
    (48, 0, True, "middle right"),
    (-48, 0, True, "middle left"),
    (-52, -36, True, "top left"),
    (52, -36, True, "top right"),
    (52, 36, True, "bottom right"),
    (-52, 36, True, "bottom left"),
)


def _solve_doe_label_placements(
    fig: go.Figure,
    x_pad_low: float,
    x_pad_high: float,
    y_pad_low: float,
    y_pad_high: float,
    ref_x: float,
    ref_y: float,
    ref_text_pos: str,
    sample_xs: Sequence[float],
    sample_ys: Sequence[float],
) -> None:
    """Place collision-free annotation callouts for DoE scatter points in virtual screen space."""
    plot_w_px, plot_h_px = 420.0, 300.0
    x_dom_span = max(x_pad_high - x_pad_low, 1e-6)
    y_dom_span = max(y_pad_high - y_pad_low, 1e-6)

    def _to_px(xv: float, yv: float) -> Tuple[float, float]:
        sx = ((float(xv) - x_pad_low) / x_dom_span) * plot_w_px
        sy = (1.0 - (float(yv) - y_pad_low) / y_dom_span) * plot_h_px
        return sx, sy

    ref_sx, ref_sy = _to_px(ref_x, ref_y)
    ref_lbl_sx = ref_sx + (-54.0 if ref_text_pos == "middle left" else 54.0)
    placed_boxes: List[Tuple[float, float, float, float]] = [(ref_lbl_sx, ref_sy, 50.0, 12.0)]
    all_marker_px = [_to_px(x, y) for x, y in zip(sample_xs, sample_ys)] + [(ref_sx, ref_sy)]
    placed_cluster_pts: List[Tuple[float, float]] = []

    for tr_obj in fig.data:
        tr_xs = list(tr_obj.x) if tr_obj.x is not None else []
        tr_ys = list(tr_obj.y) if tr_obj.y is not None else []
        raw_texts = getattr(tr_obj, "text", None)
        tr_texts = list(raw_texts) if raw_texts is not None else [f"S{i + 1:02d}" for i in range(len(tr_xs))]
        tr_obj.mode = "markers"
        tr_obj.marker.size = 10
        tr_obj.marker.line = dict(width=1.2, color="#1e293b")
        tr_positions: List[str] = []

        for px_raw, py_raw, lbl_val in zip(tr_xs, tr_ys, tr_texts):
            psx, psy = _to_px(float(px_raw), float(py_raw))
            lbl_str = esc(str(lbl_val))
            lbl_hw = max(21.0, len(str(lbl_val)) * 4.5 + 6.0)
            lbl_hh = 11.0
            cluster_neighbors = sum(
                1 for (prev_sx, prev_sy) in placed_cluster_pts
                if math.hypot(psx - prev_sx, psy - prev_sy) < 24.0
            )

            best_cand = _LABEL_OFFSET_CANDIDATES[0]
            best_cost = float("inf")
            for idx_cand, cand in enumerate(_LABEL_OFFSET_CANDIDATES):
                ax_c, ay_c, use_leader, _ = cand
                lx, ly = psx + ax_c, psy + ay_c
                cost = (12.0 + idx_cand * 0.2) if (cluster_neighbors >= 1 and not use_leader) else (idx_cand * 0.35)

                for (bx, by, bhw, bhh) in placed_boxes:
                    ox = (lbl_hw + bhw + 6.0) - abs(lx - bx)
                    oy = (lbl_hh + bhh + 5.0) - abs(ly - by)
                    if ox > 0 and oy > 0:
                        cost += ox * oy * 50.0 + 2000.0

                for (msx, msy) in all_marker_px:
                    omx = (lbl_hw + 9.0) - abs(lx - msx)
                    omy = (lbl_hh + 9.0) - abs(ly - msy)
                    if omx > 0 and omy > 0:
                        cost += omx * omy * 35.0 + 800.0

                if lx - lbl_hw < 8.0:
                    cost += (8.0 - (lx - lbl_hw)) * 40.0
                if lx + lbl_hw > plot_w_px - 8.0:
                    cost += ((lx + lbl_hw) - (plot_w_px - 8.0)) * 40.0
                if ly - lbl_hh < 8.0:
                    cost += (8.0 - (ly - lbl_hh)) * 40.0
                if ly + lbl_hh > plot_h_px - 8.0:
                    cost += ((ly + lbl_hh) - (plot_h_px - 8.0)) * 40.0

                if cost < best_cost:
                    best_cost = cost
                    best_cand = cand

            sel_ax, sel_ay, sel_leader, sel_pos_fb = best_cand
            tr_positions.append(sel_pos_fb)
            placed_boxes.append((psx + sel_ax, psy + sel_ay, lbl_hw, lbl_hh))
            placed_cluster_pts.append((psx, psy))
            show_line = bool(sel_leader or cluster_neighbors >= 1)

            fig.add_annotation(
                x=float(px_raw),
                y=float(py_raw),
                xref="x",
                yref="y",
                text=f"<b>{lbl_str}</b>",
                showarrow=True,
                arrowhead=0,
                arrowwidth=1.2 if show_line else 1.0,
                arrowcolor="rgba(100, 116, 139, 0.75)" if show_line else "rgba(0, 0, 0, 0)",
                ax=sel_ax,
                ay=sel_ay,
                axref="pixel",
                ayref="pixel",
                font=dict(size=11, color="#0f172a"),
                bgcolor="rgba(255, 255, 255, 0.88)",
                bordercolor="rgba(148, 163, 184, 0.45)",
                borderwidth=0.8,
                borderpad=1.5,
            )
        tr_obj.textposition = tr_positions if len(tr_positions) > 1 else (tr_positions[0] if tr_positions else "bottom center")


def create_doe_design_figure(
    plan: DoEPlan,
    *,
    cell_results: Optional[Sequence[FormulatedCellResult]] = None,
    round_plans: Optional[Sequence[DoEPlan]] = None,
    schedule: Optional[DispensingSchedule] = None,
    target_salt_label: Optional[str] = None,
    ref_salt_molarity: Optional[float] = None,
    title: Optional[str] = None,
    height: int = 465,
) -> go.Figure:
    """
    Create a theme-agnostic 2D DoE Formulation Space scatter figure with collision-free
    callout labels, reference center star, and non-squashing Delaney ESOL 80% ceiling.
    """
    anchor = plan.anchor
    salt_lbl = target_salt_label or anchor.target_electrolyte_salt
    x_label = f"{anchor.additive_name} Conc (mM)"
    y_label = f"{salt_lbl} Salt Conc (M)"

    grouped_pts: Dict[int, List[Tuple[str, float, float, str, str]]] = {}
    if cell_results:
        for c in cell_results:
            rnd = int(getattr(c, "iteration_round", 0) or 0)
            grouped_pts.setdefault(rnd, []).append((
                c.sample_id,
                float(c.additive_conc_mM),
                float(c.salt_conc_M),
                str(getattr(c, "point_type", "lhs")),
                str(c.vial_id),
            ))
        default_title = (
            f"<b>DoE Multi-Round Formulation Space</b>"
            f"<br><sup>{esc(anchor.additive_name)} in {esc(salt_lbl)} ({len(cell_results)} Formulations Evaluated)</sup>"
        )
    elif round_plans and len(round_plans) >= 2:
        vial_lookup = {v.sample_id: v.vial_id for v in (schedule.vials if schedule else []) if v.sample_id}
        total_n = 0
        for rp in round_plans:
            rnd = int(getattr(rp, "iteration_round", 0) or 0)
            for f in rp.formulations:
                grouped_pts.setdefault(rnd, []).append((
                    f.sample_id,
                    float(f.additive_conc_mM),
                    float(f.salt_conc_M),
                    str(f.point_type),
                    vial_lookup.get(f.sample_id, "—"),
                ))
                total_n += 1
        default_title = (
            f"<b>Wet-Lab Multi-Round Formulation Space</b>"
            f"<br><sup>{esc(anchor.additive_name)} in {esc(salt_lbl)} ({total_n} Formulations Across {len(round_plans)} Rounds)</sup>"
        )
    else:
        for f in plan.formulations:
            grouped_pts.setdefault(0, []).append((
                f.sample_id,
                float(f.additive_conc_mM),
                float(f.salt_conc_M),
                str(f.point_type),
                "—",
            ))
        default_title = (
            f"<b>{esc(plan.method.upper())} Formulation Matrix</b>"
            f"<br><sup>{esc(anchor.additive_name)} in {esc(salt_lbl)} ({len(plan.formulations)} Points)</sup>"
        )

    fig = go.Figure()
    sample_xs: List[float] = []
    sample_ys: List[float] = []
    for rnd in sorted(grouped_pts.keys()):
        pts = grouped_pts[rnd]
        xs = [p[1] for p in pts]
        ys = [p[2] for p in pts]
        labels = [p[0] for p in pts]
        custom = [[p[4], p[3]] for p in pts]
        sample_xs.extend([x for x in xs if math.isfinite(x)])
        sample_ys.extend([y for y in ys if math.isfinite(y)])
        rnd_name = f"Round {rnd} ({'Baseline DoE' if rnd == 0 else 'Adaptive DoE'})"
        fig.add_trace(go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            name=rnd_name,
            text=labels,
            customdata=custom,
            marker=dict(
                size=10,
                color=_DOE_ROUND_COLORS.get(rnd, "#17becf"),
                line=dict(width=1.2, color="#1e293b"),
            ),
            hovertemplate=(
                "<b>%{text}</b><br>"
                f"{esc(x_label)}: %{{x:.2f}}<br>"
                f"{esc(y_label)}: %{{y:.2f}}<br>"
                "Vial: %{customdata[0]} | Type: %{customdata[1]}<extra></extra>"
            ),
        ))

    ref_x = float(anchor.shifted_anchor_conc)
    ref_y = float(
        ref_salt_molarity
        if ref_salt_molarity is not None
        else (anchor.target_salt_molarity or plan.target_salt_default_molarity or 2.0)
    )
    pts_x_vals = (sample_xs or [ref_x]) + [ref_x]
    pts_y_vals = (sample_ys or [ref_y]) + [ref_y]
    x_min_pts, x_max_pts = min(pts_x_vals), max(pts_x_vals)

    esol_cap_val: Optional[float] = (
        float(anchor.solubility_ceiling_mM)
        if (is_finite_num(anchor.solubility_ceiling_mM) and float(anchor.solubility_ceiling_mM) > 0.0)
        else None
    )
    show_esol_vline = bool(esol_cap_val is not None and esol_cap_val <= 2.5 * max(x_max_pts, 1e-6))

    all_x_vals = pts_x_vals + ([esol_cap_val] if show_esol_vline and esol_cap_val is not None else [])
    x_min_val, x_max_val = min(all_x_vals), max(all_x_vals)
    y_min_val, y_max_val = min(pts_y_vals), max(pts_y_vals)
    x_span = max(x_max_val - x_min_val, 1e-6)
    y_span = max(y_max_val - y_min_val, 1e-6)

    x_span_pts = max(x_max_pts - x_min_pts, 1e-6)
    near_right_edge = ((x_max_pts - ref_x) / x_span_pts <= 0.15) if x_max_pts > x_min_pts else False
    near_esol_cap = bool(
        show_esol_vline
        and esol_cap_val is not None
        and abs(esol_cap_val - ref_x) / max(esol_cap_val, x_span, 1e-6) <= 0.15
    )
    ref_text_pos = "middle left" if (near_right_edge or near_esol_cap) else "middle right"

    x_pad_low = x_min_val - 0.14 * x_span
    x_pad_high = x_max_val + 0.18 * x_span
    y_pad_low = y_min_val - 0.16 * y_span
    y_pad_high = y_max_val + 0.16 * y_span

    _solve_doe_label_placements(
        fig, x_pad_low, x_pad_high, y_pad_low, y_pad_high, ref_x, ref_y, ref_text_pos, sample_xs, sample_ys
    )

    fig.add_trace(go.Scatter(
        x=[ref_x],
        y=[ref_y],
        mode="markers+text",
        name="Reference Center",
        text=["  ★ REFERENCE"],
        textposition=ref_text_pos,
        marker=dict(symbol="star", size=16, color="#d62728", line=dict(width=1.5, color="#111827")),
    ))

    if show_esol_vline and esol_cap_val is not None:
        fig.add_vline(
            x=esol_cap_val,
            line_width=2,
            line_dash="dash",
            line_color="#e63946",
            annotation_text=f"ESOL 80% Cap ({esol_cap_val:.1f} mM)",
            annotation_position="top left",
            annotation_font_color="#e63946",
        )
    elif esol_cap_val is not None:
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.99,
            y=0.99,
            xanchor="right",
            yanchor="top",
            showarrow=False,
            text=f"ESOL 80% Cap: {esol_cap_val:.0f} mM (high headroom)",
            bgcolor="rgba(249, 115, 22, 0.16)",
            bordercolor="#f97316",
            borderwidth=1,
            borderpad=4,
            font=dict(size=11),
        )

    return apply_theme_agnostic_layout(
        fig,
        title=title or default_title,
        xaxis=dict(title=dict(text=x_label, standoff=10), range=[x_pad_low, x_pad_high], automargin=True),
        yaxis=dict(title=y_label, range=[y_pad_low, y_pad_high], automargin=True),
        legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5, title_text=""),
        height=height,
        margin=dict(l=55, r=25, t=68, b=95),
    )


def create_ot2_heatmap_figure(
    schedule: DispensingSchedule,
    *,
    vial_meta: Optional[Dict[str, Tuple[str, int]]] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """Create theme-agnostic Opentrons OT-2 24-vial rack / 96-well plate layout heatmap."""
    if schedule.rack_format == "24-vial rack":
        grid_rows = ["A", "B", "C", "D"]
        grid_cols = [1, 2, 3, 4, 5, 6]
    else:
        grid_rows = ["A", "B", "C", "D", "E", "F", "G", "H"]
        grid_cols = list(range(1, 13))

    vial_map = {(v.row, v.col): v for v in schedule.vials}
    meta_lookup = vial_meta or {}
    z_vals: List[List[float]] = []
    text_vals: List[List[str]] = []
    custom_vals: List[List[List[Any]]] = []

    for r in grid_rows:
        z_row: List[float] = []
        t_row: List[str] = []
        c_row: List[List[Any]] = []
        for c in grid_cols:
            if (r, c) in vial_map:
                v = vial_map[(r, c)]
                s_id, r_num = meta_lookup.get(
                    v.vial_id,
                    (v.sample_id or v.vial_id, int(getattr(schedule, "iteration_round", 0))),
                )
                feas_tag = "" if getattr(v, "is_feasible", True) else "<br>⚠ INFEAS"
                z_row.append(float(v.additive_stock_uL))
                t_row.append(
                    f"<b>{esc(v.vial_id)}</b> ({esc(s_id)})<br>"
                    f"R{r_num} • <b>{v.additive_stock_uL:.0f} µL</b>{feas_tag}"
                )
                c_row.append([
                    esc(v.vial_id),
                    esc(s_id),
                    f"Round {r_num}",
                    float(v.additive_conc_mM),
                    float(v.salt_conc_M),
                    float(v.additive_stock_uL),
                    float(v.salt_stock_uL),
                    float(v.water_uL),
                    float(v.aspiration_rate_ul_s),
                    float(v.dispense_rate_ul_s),
                    esc("; ".join(v.warnings)) if v.warnings else "None",
                ])
            else:
                z_row.append(0.0)
                t_row.append("—")
                c_row.append([
                    "Unassigned", "-", "Unassigned",
                    0.0, 0.0, 0.0, 0.0, 0.0,
                    float(schedule.default_aspiration_rate_ul_s),
                    float(schedule.default_dispense_rate_ul_s),
                    "None",
                ])
        z_vals.append(z_row)
        text_vals.append(t_row)
        custom_vals.append(c_row)

    heatmap_font_size = 12 if len(grid_cols) <= 6 else 9
    fig = go.Figure(data=go.Heatmap(
        z=z_vals,
        x=[f"Col {c}" for c in grid_cols],
        y=grid_rows,
        text=text_vals,
        texttemplate="%{text}",
        textfont={"size": heatmap_font_size, "family": "system-ui, -apple-system, sans-serif"},
        colorscale="Tealgrn",
        hoverongaps=False,
        customdata=custom_vals,
        hovertemplate=(
            "<b>Vial %{customdata[0]} (%{y}%{x})</b><br>"
            "Sample ID: %{customdata[1]} (%{customdata[2]})<br>"
            "Additive Conc: %{customdata[3]:.2f} mM<br>"
            "Salt Conc: %{customdata[4]:.2f} M<br>"
            "Additive Stock: %{customdata[5]:.1f} µL<br>"
            "Salt Stock: %{customdata[6]:.1f} µL<br>"
            "Diluent Water: %{customdata[7]:.1f} µL<br>"
            "Aspiration Rate: %{customdata[8]:.1f} µL/s<br>"
            "Dispense Rate: %{customdata[9]:.1f} µL/s<br>"
            "Warnings: %{customdata[10]}<extra></extra>"
        ),
        colorbar=dict(title="Additive Stock (µL)"),
    ))
    default_title = (
        f"<b>OT-2 Deck Coordinate Layout ({esc(schedule.rack_format)} — Slot {schedule.ot2_deck_slot})</b>"
        f"<br><sup>Multi-Round Continuity ({len(schedule.vials)} Assigned Wells)</sup>"
    )
    return apply_theme_agnostic_layout(
        fig,
        title=title or default_title,
        xaxis=dict(tickfont=dict(size=12), title=dict(text="Column", font=dict(size=13)), automargin=True),
        yaxis=dict(autorange="reversed", tickfont=dict(size=12), title=dict(text="Row", font=dict(size=13)), automargin=True),
        height=390 if len(grid_rows) == 4 else 530,
        margin=dict(l=45, r=25, t=65, b=40),
    )


def create_pareto_figure(
    cells: Sequence[FormulatedCellResult],
    *,
    title: Optional[str] = None,
    x_label: str = "Active Lifespan (h)",
    y_label: str = "Mean Overpotential (mV)",
    frontier_label: str = "Pareto Frontier",
    height: int = 465,
) -> go.Figure:
    """Create theme-agnostic multi-objective Pareto frontier scatter figure across campaign rounds."""
    round_colors = {"Round 0": "#1f77b4", "Round 1": "#2ca02c", "Round 2": "#ff7f0e", "Round 3": "#9467bd"}
    valid_rows: List[Dict[str, Any]] = []

    for c in cells:
        rep = c.analysis_report
        symm = rep.symmetric_cell if rep is not None else None
        raw_x: Any = None
        raw_y: Any = None
        fm_raw: Optional[str] = None
        if symm is not None:
            raw_x = resolve_active_symmetric_metric(symm, "active_lifespan_hours", "total_lifespan_hours", report=rep)
            raw_y = resolve_active_symmetric_metric(symm, "mean_overpotential_mv", "mean_overpotential_mv", report=rep)
            tts = symm.total_test_summary
            fm_raw = (tts.get("failure_mode") if tts is not None and tts.get("failure_mode") else None) or symm.failure_mode
        else:
            meta = getattr(c, "metadata", None) or {}
            raw_objs = meta.get("objectives") if isinstance(meta, dict) else None
            objs: Dict[str, Any] = raw_objs if isinstance(raw_objs, dict) else {}
            raw_x = objs.get("active_lifespan_hours")
            raw_y = objs.get("mean_overpotential_mv")
            fm_raw = meta.get("failure_mode") if isinstance(meta, dict) else None

        if not (is_finite_num(raw_x) and is_finite_num(raw_y)):
            continue
        score = float(c.performance_score) if is_finite_num(c.performance_score) else 0.0
        rnd = int(getattr(c, "iteration_round", 0) or 0)
        valid_rows.append({
            "round_name": f"Round {rnd}",
            "sample_id": c.sample_id,
            "vial_id": c.vial_id,
            "x": float(raw_x),
            "y": float(raw_y),
            "score": score,
            "add_mM": fmt_num(c.additive_conc_mM, ".1f"),
            "salt_M": fmt_num(c.salt_conc_M, ".2f"),
            "score_str": fmt_num(c.performance_score, ".2f"),
            "is_pareto": bool(c.is_pareto_optimal),
            "status_str": frontier_label if c.is_pareto_optimal else "Evaluated",
            "failure_mode": format_failure_mode_label(fm_raw),
        })

    fig = go.Figure()
    if valid_rows:
        max_score = max((r["score"] for r in valid_rows), default=1.0)
        if max_score <= 0.0:
            max_score = 1.0

        seen_rounds: List[str] = []
        for r in valid_rows:
            if r["round_name"] not in seen_rounds:
                seen_rounds.append(r["round_name"])

        for r_name in seen_rounds:
            sub = [r for r in valid_rows if r["round_name"] == r_name]
            sizes = [float(np.clip(r["score"] / max_score * 22.0 + 10.0, 10.0, 32.0)) for r in sub]
            custom = [
                [r["sample_id"], r["vial_id"], r["add_mM"], r["salt_M"], r["score_str"], r["status_str"], r["failure_mode"]]
                for r in sub
            ]
            fig.add_trace(go.Scatter(
                x=[r["x"] for r in sub],
                y=[r["y"] for r in sub],
                mode="markers+text",
                name=r_name,
                text=[r["sample_id"] for r in sub],
                textposition="top center",
                marker=dict(
                    size=sizes,
                    color=round_colors.get(r_name, "#17becf"),
                    opacity=0.85,
                    line=dict(width=1.5, color="#2b2d42"),
                ),
                customdata=custom,
                hovertemplate=(
                    "<b>Sample %{customdata[0]} (%{customdata[1]})</b><br>"
                    f"Round: {esc(r_name)}<br>"
                    "Status: %{customdata[5]}<br>"
                    "Stable Lifespan: %{x:.1f} h<br>"
                    "Mean Overpotential: %{y:.1f} mV<br>"
                    "Performance Score: %{customdata[4]}<br>"
                    "Additive Conc: %{customdata[2]} mM<br>"
                    "Salt Conc: %{customdata[3]} M<br>"
                    "Failure Mode: %{customdata[6]}<extra></extra>"
                ),
            ))

        pareto_pts = sorted((r for r in valid_rows if r["is_pareto"]), key=lambda r: r["x"])
        if pareto_pts:
            fig.add_trace(go.Scatter(
                x=[r["x"] for r in pareto_pts],
                y=[r["y"] for r in pareto_pts],
                mode="lines+markers",
                name=frontier_label,
                line=dict(color="#f59f00", width=2.5, dash="dot"),
                marker=dict(symbol="star", size=14, color="#f59f00", line=dict(width=1.5, color="#b25e00")),
                hoverinfo="skip",
            ))

        y_min_val = min(r["y"] for r in valid_rows)
        y_max_val = max(r["y"] for r in valid_rows)
        y_span = max(10.0, y_max_val - y_min_val)
        y_range = [max(0.0, y_min_val - 0.12 * y_span), y_max_val + 0.18 * y_span]
    else:
        y_range = [0.0, 100.0]
        fig.add_annotation(
            text="No viable cells with finite active overpotential yet.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13),
        )

    return apply_theme_agnostic_layout(
        fig,
        title=title or "<b>Multi-Objective Pareto Trade-Off Frontier</b>",
        xaxis=dict(title=dict(text=x_label, standoff=10), automargin=True),
        yaxis=dict(title=y_label, range=y_range, automargin=True),
        legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5),
        height=height,
        margin=dict(l=55, r=30, t=55, b=95),
    )


__all__ = [
    "compute_symmetric_window_info",
    "create_asymmetric_figures",
    "create_cv_figure",
    "create_doe_design_figure",
    "create_dqdv_figure",
    "create_eis_figure",
    "create_full_cell_figures",
    "create_generic_figures",
    "create_lsv_figures",
    "create_ot2_heatmap_figure",
    "create_pareto_figure",
    "create_symmetric_figures",
]
