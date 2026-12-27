"""Multi-file overlay Plotly figure builders for side-by-side electrochemical comparison.

Supports all 5 active electrochemical analysis techniques:
- `galvanostatic_symmetric`: overpotential vs. cycle (or voltage envelope vs. time) with failure markers
- `galvanostatic_asymmetric`: Coulombic efficiency (%) vs. cycle with failure markers
- `galvanostatic_full_cell`: discharge specific capacity & retention (%) vs. cycle with EoL-80% markers
- `lsv`: polarization curves (current density vs. potential) with `E_corr` and HER onset markers
- `cv`: cyclic voltammograms (current density vs. potential, representative/final cycle)

All figures use theme-agnostic transparent backgrounds (`apply_theme_agnostic_layout`),
colorblind-safe Okabe-Ito / Tol palettes, `decimate_xy_minmax` WebGL acceleration on
dense traces, and trilingual (`en` / `fr` / `zh`) localization with optional `labels` overrides.
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analysis.visualization.common import (
    MAX_PLOT_POINTS,
    apply_theme_agnostic_layout,
    decimate_xy_minmax,
    esc,
    fmt_num,
    format_failure_mode_label,
    is_finite_num,
)
from localization import TRANSLATIONS, get_text
from models import (
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    FullCellAnalysis,
)
from orchestration.scoring import resolve_active_symmetric_metric

ComparisonItem = Tuple[str, ElectrochemicalAnalysisReport]

# Colorblind-safe Okabe-Ito (first 6) + Paul Tol muted extensions (next 4)
COMPARISON_PALETTE: Tuple[str, ...] = (
    "#0072B2",  # Blue
    "#D55E00",  # Vermillion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#332288",  # Indigo
    "#882255",  # Wine
    "#44AA99",  # Teal
    "#999933",  # Olive
)

_DASH_STYLES: Tuple[str, ...] = ("solid", "dash", "dot", "dashdot")

SUPPORTED_COMPARISON_TECHNIQUES: Tuple[str, ...] = (
    ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC.value,
    ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC.value,
    ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL.value,
    ElectrochemicalTechnique.LSV.value,
    ElectrochemicalTechnique.CV.value,
)

_COMPARISON_FALLBACK_STRINGS: Dict[str, Dict[str, str]] = {
    "en": {
        "fig_cmp_symm_title": "Symmetric Cell Overpotential Comparison",
        "fig_cmp_symm_voltage_title": "Symmetric Cell Voltage Profile Comparison",
        "fig_cmp_asym_title": "Asymmetric Half-Cell Coulombic Efficiency Comparison",
        "fig_cmp_fc_title": "Full-Cell Specific Capacity & Retention Comparison",
        "fig_cmp_fc_cap_title": "Full-Cell Specific Capacity Comparison",
        "fig_cmp_fc_ret_title": "Full-Cell Capacity Retention Comparison",
        "fig_cmp_fc_cap_sub": "Discharge Capacity",
        "fig_cmp_fc_ret_sub": "Capacity Retention (%)",
        "fig_cmp_fc_ret_y": "Capacity Retention (%)",
        "fig_cmp_lsv_title": "LSV Polarization Curve Comparison",
        "fig_cmp_cv_title": "Cyclic Voltammogram Comparison (Representative Cycle)",
        "fig_cmp_empty": "No plottable data available for the selected files.",
        "fig_cmp_failure_label": "Failure",
        "fig_cmp_lifespan_label": "Active Lifespan",
        "fig_cmp_cycle_label": "Cycle",
        "fig_cmp_eol_80_ref": "80% Retention (EoL)",
        "fig_cmp_eol_80_marker": "EoL-80% Cycle",
        "fig_cmp_ecorr_marker": "E_corr",
        "fig_cmp_her_marker": "HER Onset",
    },
    "fr": {
        "fig_cmp_symm_title": "Comparaison des Surtensions (Cellules Symétriques)",
        "fig_cmp_symm_voltage_title": "Comparaison des Profils de Tension (Symétriques)",
        "fig_cmp_asym_title": "Comparaison du Rendement Coulombien (Demi-Cellules)",
        "fig_cmp_fc_title": "Comparaison Capacité Spécifique et Rétention (Cellules Complètes)",
        "fig_cmp_fc_cap_title": "Comparaison de la Capacité Spécifique (Cellules Complètes)",
        "fig_cmp_fc_ret_title": "Comparaison de la Rétention de Capacité (Cellules Complètes)",
        "fig_cmp_fc_cap_sub": "Capacité de Décharge",
        "fig_cmp_fc_ret_sub": "Rétention de Capacité (%)",
        "fig_cmp_fc_ret_y": "Rétention de Capacité (%)",
        "fig_cmp_lsv_title": "Comparaison des Courbes de Polarisation LSV",
        "fig_cmp_cv_title": "Comparaison des Voltammogrammes Cycliques (Cycle Représentatif)",
        "fig_cmp_empty": "Aucune donnée traçable disponible pour les fichiers sélectionnés.",
        "fig_cmp_failure_label": "Défaillance",
        "fig_cmp_lifespan_label": "Durée de Vie Active",
        "fig_cmp_cycle_label": "Cycle",
        "fig_cmp_eol_80_ref": "Rétention 80 % (Fin de Vie)",
        "fig_cmp_eol_80_marker": "Cycle EoL-80 %",
        "fig_cmp_ecorr_marker": "E_corr",
        "fig_cmp_her_marker": "Début HER",
    },
    "zh": {
        "fig_cmp_symm_title": "对称电池过电位多文件对比",
        "fig_cmp_symm_voltage_title": "对称电池电压曲线多文件对比",
        "fig_cmp_asym_title": "半电池库仑效率多文件对比",
        "fig_cmp_fc_title": "全电池比容量与容量保持率多文件对比",
        "fig_cmp_fc_cap_title": "全电池放电比容量多文件对比",
        "fig_cmp_fc_ret_title": "全电池容量保持率多文件对比",
        "fig_cmp_fc_cap_sub": "放电比容量",
        "fig_cmp_fc_ret_sub": "容量保持率 (%)",
        "fig_cmp_fc_ret_y": "容量保持率 (%)",
        "fig_cmp_lsv_title": "LSV 极化曲线多文件对比",
        "fig_cmp_cv_title": "循环伏安曲线多文件对比（代表性循环）",
        "fig_cmp_empty": "所选文件中暂无可绘制的数据。",
        "fig_cmp_failure_label": "失效",
        "fig_cmp_lifespan_label": "有效寿命",
        "fig_cmp_cycle_label": "循环圈数",
        "fig_cmp_eol_80_ref": "80% 容量保持率（寿命终点）",
        "fig_cmp_eol_80_marker": "80% 保持率圈数",
        "fig_cmp_ecorr_marker": "腐蚀电位 E_corr",
        "fig_cmp_her_marker": "析氢起始电位 HER",
    },
}


# -----------------------------------------------------------------------------
# Shared Helpers
# -----------------------------------------------------------------------------

def _resolve_label(
    key: str,
    *,
    lang: str = "en",
    labels: Optional[Mapping[str, str]] = None,
    **kwargs: Any,
) -> str:
    """Resolve localized string from explicit `labels` override, `locales/*.json`, or fallback."""
    template: Optional[str] = None
    if labels is not None and key in labels:
        template = str(labels[key])
    elif key in TRANSLATIONS.get(lang, {}) or key in TRANSLATIONS.get("en", {}):
        return get_text(key, lang=lang, **kwargs)
    else:
        lang_map = _COMPARISON_FALLBACK_STRINGS.get(lang, _COMPARISON_FALLBACK_STRINGS["en"])
        template = lang_map.get(key, _COMPARISON_FALLBACK_STRINGS["en"].get(key, key))

    if kwargs and template is not None:
        try:
            return template.format(**kwargs)
        except (KeyError, ValueError, IndexError, TypeError):
            return template
    return template if template is not None else key


def _normalize_technique(technique: Union[str, ElectrochemicalTechnique]) -> str:
    """Normalize technique enum or string identifier into canonical lowercase token."""
    raw = technique.value if isinstance(technique, ElectrochemicalTechnique) else str(technique or "")
    return raw.strip().lower()


def _assign_item_styles(
    items: Sequence[ComparisonItem],
) -> List[Tuple[str, ElectrochemicalAnalysisReport, str, str]]:
    """Assign distinct colorblind-safe colors, dash styles, and unique display labels per item."""
    styled: List[Tuple[str, ElectrochemicalAnalysisReport, str, str]] = []
    seen_counts: Dict[str, int] = {}
    for idx, (raw_label, report) in enumerate(items):
        if report is None:
            continue
        base_label = (
            str(raw_label).strip()
            if raw_label is not None and str(raw_label).strip()
            else (report.file_source or report.sample_id or f"Sample {idx + 1}")
        )
        seen_counts[base_label] = seen_counts.get(base_label, 0) + 1
        disp_label = base_label if seen_counts[base_label] == 1 else f"{base_label} (#{seen_counts[base_label]})"
        color_idx = len(styled)
        color = COMPARISON_PALETTE[color_idx % len(COMPARISON_PALETTE)]
        dash = _DASH_STYLES[(color_idx // len(COMPARISON_PALETTE)) % len(_DASH_STYLES)]
        styled.append((disp_label, report, color, dash))
    return styled


def _build_empty_comparison_figure(
    *,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    message: str,
    height: int = 440,
) -> go.Figure:
    """Return a clean theme-agnostic empty-state Plotly figure with centered notice."""
    fig = go.Figure()
    fig.add_annotation(
        text=esc(message),
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="#6b7280"),
    )
    return apply_theme_agnostic_layout(
        fig,
        title=title,
        xaxis=dict(title=xaxis_title, visible=True, automargin=True),
        yaxis=dict(title=yaxis_title, visible=True, automargin=True),
        height=height,
        margin=dict(l=60, r=25, t=55, b=60),
    )


def _legend_layout_bottom() -> Dict[str, Any]:
    return dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5)


def _make_series_trace(
    *,
    x: Sequence[float],
    y: Sequence[float],
    use_gl: bool,
    label: str,
    color: str,
    dash: str,
    hovertemplate: str,
    kind: str = "series",
    allow_markers: bool = False,
    showlegend: bool = True,
    line_width: float = 2.0,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Any:
    """Build a consistent `Scatter` / `Scattergl` overlay series trace."""
    scatter_cls = go.Scattergl if use_gl else go.Scatter
    trace_mode = "lines+markers" if (allow_markers and not use_gl and len(x) <= 80) else "lines"
    meta: Dict[str, Any] = {"label": label, "kind": kind}
    if extra_meta:
        meta.update(extra_meta)
    kwargs: Dict[str, Any] = dict(
        x=x,
        y=y,
        mode=trace_mode,
        name=label,
        legendgroup=label,
        showlegend=showlegend,
        line=dict(color=color, width=line_width, dash=dash),
        hovertemplate=hovertemplate,
        meta=meta,
    )
    if trace_mode == "lines+markers":
        kwargs["marker"] = dict(size=5, color=color)
    return scatter_cls(**kwargs)


def _make_marker_trace(
    *,
    x: float,
    y: float,
    name: str,
    label: str,
    color: str,
    symbol: str,
    hovertemplate: str,
    kind: str,
    size: int = 11,
) -> go.Scatter:
    """Build an on-curve diagnostic event marker (`failure`, `eol_80`, `E_corr`, `HER`)."""
    return go.Scatter(
        x=[x],
        y=[y],
        mode="markers",
        name=name,
        legendgroup=label,
        showlegend=False,
        marker=dict(symbol=symbol, size=size, color=color, line=dict(width=1.4, color="#111827")),
        hovertemplate=hovertemplate,
        meta={"label": label, "kind": kind},
    )


def _finalize_comparison_figure(
    fig: go.Figure,
    *,
    title: str,
    x_title: str,
    y_title: str,
    height: int,
    hovermode: str = "x unified",
    y_range: Optional[List[float]] = None,
) -> go.Figure:
    yaxis_cfg: Dict[str, Any] = dict(title=y_title, automargin=True)
    if y_range is not None:
        yaxis_cfg["range"] = y_range
    return apply_theme_agnostic_layout(
        fig,
        title=title,
        xaxis=dict(title=dict(text=x_title, standoff=10), automargin=True),
        yaxis=yaxis_cfg,
        legend=_legend_layout_bottom(),
        hovermode=hovermode,
        height=height,
        margin=dict(l=65, r=25, t=55, b=95),
    )


def _extract_current_density(report: ElectrochemicalAnalysisReport) -> List[float]:
    """Return current density (mA/cm²), falling back to `current_ma / area_cm2` when needed."""
    d = report.processed_data
    n_v = len(d.voltage_v) if d.voltage_v else 0
    if d.current_density_ma_cm2 and (n_v == 0 or len(d.current_density_ma_cm2) == n_v):
        if any(is_finite_num(v) for v in d.current_density_ma_cm2):
            return list(d.current_density_ma_cm2)
    area = (
        float(report.geometry.area_cm2)
        if (report.geometry and is_finite_num(report.geometry.area_cm2) and float(report.geometry.area_cm2) > 0)
        else 1.0
    )
    return [float(c) / area if is_finite_num(c) else float("nan") for c in (d.current_ma or [])]


def _extract_time_hours(report: ElectrochemicalAnalysisReport) -> List[float]:
    """Convert a report's time axis to hours for uniform multi-file overlay comparison."""
    d = report.processed_data
    if d.time_s and any(is_finite_num(t) for t in d.time_s):
        return [float(t) / 3600.0 if is_finite_num(t) else float("nan") for t in d.time_s]
    unit = (d.time_unit or "h").strip().lower()
    scale = {"s": 1.0 / 3600.0, "sec": 1.0 / 3600.0, "min": 1.0 / 60.0, "d": 24.0}.get(unit, 1.0)
    return [float(t) * scale if is_finite_num(t) else float("nan") for t in (d.display_time or [])]


def _nearest_point_for_x(
    xs: Sequence[float],
    ys: Sequence[float],
    target_x: float,
) -> Optional[Tuple[float, float]]:
    """Return `(x, y)` from finite `(xs, ys)` closest in `x` to `target_x`."""
    best: Optional[Tuple[float, float]] = None
    best_dist = float("inf")
    for xv, yv in zip(xs, ys):
        if is_finite_num(xv) and is_finite_num(yv):
            dist = abs(float(xv) - target_x)
            if dist < best_dist:
                best_dist = dist
                best = (float(xv), float(yv))
    return best


def _select_cv_cycle_xy(
    report: ElectrochemicalAnalysisReport,
    cycle_selection: Union[str, int] = "final",
) -> Tuple[List[float], List[float], Optional[int]]:
    """Extract representative/final CV cycle `(voltage_v, current_density_ma_cm2, cycle_num)`."""
    d = report.processed_data
    voltages = list(d.voltage_v or [])
    j_vals = _extract_current_density(report)
    n = min(len(voltages), len(j_vals))
    if n == 0:
        return [], [], None
    voltages, j_vals = voltages[:n], j_vals[:n]

    if not d.cycle_number or len(d.cycle_number) < n or cycle_selection == "all":
        return voltages, j_vals, None

    cycle_buckets: Dict[int, List[int]] = {}
    for idx in range(n):
        c_raw = d.cycle_number[idx]
        if is_finite_num(c_raw):
            cycle_buckets.setdefault(int(round(float(c_raw))), []).append(idx)
    if not cycle_buckets:
        return voltages, j_vals, None

    unique_cycles = sorted(cycle_buckets)
    if isinstance(cycle_selection, int) and not isinstance(cycle_selection, bool):
        target_cycle = cycle_selection if cycle_selection in cycle_buckets else unique_cycles[-1]
    elif str(cycle_selection).strip().lower() == "first":
        target_cycle = unique_cycles[0]
    else:
        target_cycle = unique_cycles[-1]
        if len(unique_cycles) > 1:
            med_len = int(statistics.median(len(cycle_buckets[c]) for c in unique_cycles))
            if len(cycle_buckets[target_cycle]) < max(5, med_len // 4):
                target_cycle = unique_cycles[-2]

    chosen_idxs = cycle_buckets[target_cycle]
    return [voltages[i] for i in chosen_idxs], [j_vals[i] for i in chosen_idxs], target_cycle


def _extract_full_cell_series(
    fc: FullCellAnalysis,
) -> Tuple[List[int], List[float], List[Optional[float]]]:
    """Return finite `(cycles, discharge_capacities, retention_percents)` for a full-cell report."""
    n = min(len(fc.cycle_numbers), len(fc.discharge_capacities_mah_g))
    cycles: List[int] = []
    caps: List[float] = []
    for idx in range(n):
        c_num, cap_val = fc.cycle_numbers[idx], fc.discharge_capacities_mah_g[idx]
        if is_finite_num(c_num) and is_finite_num(cap_val):
            cycles.append(int(round(float(c_num))))
            caps.append(float(cap_val))
    if not cycles:
        return [], [], []

    ref_cap: Optional[float] = None
    if is_finite_num(fc.initial_discharge_capacity_mah_g) and float(fc.initial_discharge_capacity_mah_g) > 0:
        ref_cap = float(fc.initial_discharge_capacity_mah_g)
    else:
        ref_cap = next((c_val for c_val in caps if c_val > 0), None)

    retentions: List[Optional[float]] = [
        round((100.0 * c_val / ref_cap), 2) if (ref_cap is not None and ref_cap > 0) else None
        for c_val in caps
    ]
    return cycles, caps, retentions


# -----------------------------------------------------------------------------
# 1. Galvanostatic Symmetric Comparison
# -----------------------------------------------------------------------------

def _build_symmetric_voltage_comparison(
    styled_items: Sequence[Tuple[str, ElectrochemicalAnalysisReport, str, str]],
    *,
    lang: str,
    labels: Optional[Mapping[str, str]],
    title: Optional[str],
    height: int,
    show_failure_markers: bool,
    max_points: int,
) -> go.Figure:
    eff_title = title or _resolve_label("fig_cmp_symm_voltage_title", lang=lang, labels=labels)
    x_title = _resolve_label("fig_axis_time", lang=lang, labels=labels, unit="h")
    y_title = _resolve_label("chart_voltage_y", lang=lang, labels=labels)
    fail_lbl = _resolve_label("fig_cmp_failure_label", lang=lang, labels=labels)

    fig = go.Figure()
    plotted = 0
    for disp_label, report, color, dash in styled_items:
        xs, ys, use_gl = decimate_xy_minmax(_extract_time_hours(report), report.processed_data.voltage_v, max_pts=max_points)
        if not xs:
            continue
        plotted += 1
        fig.add_trace(
            _make_series_trace(
                x=xs,
                y=ys,
                use_gl=use_gl,
                label=disp_label,
                color=color,
                dash=dash,
                line_width=1.6,
                hovertemplate=f"<b>{esc(disp_label)}</b><br>{esc(x_title)}: %{{x:.2f}}<br>{esc(y_title)}: %{{y:.4f}}<extra></extra>",
            )
        )
        symm = report.symmetric_cell
        if show_failure_markers and symm is not None:
            tts = symm.total_test_summary
            f_time = tts.get("failure_time_hours") if tts is not None and tts.get("failure_time_hours") is not None else symm.failure_time_hours
            if is_finite_num(f_time):
                nearest = _nearest_point_for_x(xs, ys, float(f_time))
                fm_raw = (tts.get("failure_mode") if tts is not None and tts.get("failure_mode") else None) or symm.failure_mode
                fm_txt = format_failure_mode_label(fm_raw, lang=lang)
                fig.add_trace(
                    _make_marker_trace(
                        x=float(f_time),
                        y=nearest[1] if nearest is not None else 0.0,
                        name=f"{disp_label} ({fail_lbl})",
                        label=disp_label,
                        color=color,
                        symbol="x",
                        kind="failure_marker",
                        hovertemplate=f"<b>{esc(disp_label)}</b><br>{esc(fail_lbl)}: {esc(fm_txt)} @ {float(f_time):.1f} h<extra></extra>",
                    )
                )

    if plotted == 0:
        return _build_empty_comparison_figure(
            title=eff_title,
            xaxis_title=x_title,
            yaxis_title=y_title,
            message=_resolve_label("fig_cmp_empty", lang=lang, labels=labels),
            height=height,
        )
    return _finalize_comparison_figure(fig, title=eff_title, x_title=x_title, y_title=y_title, height=height, hovermode="closest")


def create_symmetric_comparison_figure(
    items: Sequence[ComparisonItem],
    *,
    lang: str = "en",
    labels: Optional[Mapping[str, str]] = None,
    title: Optional[str] = None,
    height: int = 440,
    mode: Literal["overpotential", "voltage_envelope"] = "overpotential",
    show_failure_markers: bool = True,
    max_points: int = MAX_PLOT_POINTS,
) -> go.Figure:
    """Overlay symmetric Zn||Zn overpotential vs. cycle (or voltage vs. time) with failure markers."""
    styled = _assign_item_styles(items)
    if mode == "voltage_envelope":
        return _build_symmetric_voltage_comparison(
            styled, lang=lang, labels=labels, title=title, height=height,
            show_failure_markers=show_failure_markers, max_points=max_points,
        )

    eff_title = title or _resolve_label("fig_cmp_symm_title", lang=lang, labels=labels)
    x_title = _resolve_label("fc_xaxis_cycle", lang=lang, labels=labels)
    y_title = _resolve_label("fig_symm_trace_overpot", lang=lang, labels=labels)
    fail_lbl = _resolve_label("fig_cmp_failure_label", lang=lang, labels=labels)
    life_lbl = _resolve_label("fig_cmp_lifespan_label", lang=lang, labels=labels)

    fig = go.Figure()
    plotted = 0
    for disp_label, report, color, dash in styled:
        symm = report.symmetric_cell
        cyc_metrics = symm.cycle_metrics if symm is not None else []
        xs, ys, use_gl = decimate_xy_minmax(
            [m.cycle_number for m in cyc_metrics],
            [m.overpotential_mv for m in cyc_metrics],
            max_pts=max_points,
        )
        if not xs:
            continue
        plotted += 1
        act_life = resolve_active_symmetric_metric(symm, "active_lifespan_hours", "total_lifespan_hours") if symm else None
        life_note = f"<br>{esc(life_lbl)}: {fmt_num(act_life, '.1f', ' h')}" if is_finite_num(act_life) else ""
        fig.add_trace(
            _make_series_trace(
                x=xs,
                y=ys,
                use_gl=use_gl,
                label=disp_label,
                color=color,
                dash=dash,
                allow_markers=True,
                hovertemplate=f"<b>{esc(disp_label)}</b><br>{esc(x_title)}: %{{x}}<br>{esc(y_title)}: %{{y:.2f}}{life_note}<extra></extra>",
            )
        )
        if show_failure_markers and symm is not None and symm.failure_cycle is not None:
            nearest = _nearest_point_for_x(xs, ys, float(symm.failure_cycle))
            if nearest is not None:
                tts = symm.total_test_summary
                fm_raw = (tts.get("failure_mode") if tts is not None and tts.get("failure_mode") else None) or symm.failure_mode
                fm_txt = format_failure_mode_label(fm_raw, lang=lang)
                f_time = tts.get("failure_time_hours") if tts is not None and tts.get("failure_time_hours") is not None else symm.failure_time_hours
                time_suffix = f" ({float(f_time):.1f} h)" if is_finite_num(f_time) else ""
                fig.add_trace(
                    _make_marker_trace(
                        x=nearest[0],
                        y=nearest[1],
                        name=f"{disp_label} ({fail_lbl})",
                        label=disp_label,
                        color=color,
                        symbol="x",
                        kind="failure_marker",
                        hovertemplate=f"<b>{esc(disp_label)}</b><br>{esc(fail_lbl)}: {esc(fm_txt)}{esc(time_suffix)}<br>{esc(x_title)}: %{{x}}<extra></extra>",
                    )
                )

    if plotted == 0:
        return _build_empty_comparison_figure(
            title=eff_title,
            xaxis_title=x_title,
            yaxis_title=y_title,
            message=_resolve_label("fig_cmp_empty", lang=lang, labels=labels),
            height=height,
        )
    return _finalize_comparison_figure(fig, title=eff_title, x_title=x_title, y_title=y_title, height=height)


# -----------------------------------------------------------------------------
# 2. Galvanostatic Asymmetric Comparison (CE % vs. Cycle)
# -----------------------------------------------------------------------------

def _extract_asymmetric_ce_xy(report: ElectrochemicalAnalysisReport) -> Tuple[List[float], List[float]]:
    """Extract finite `(cycle_number, ce_percent)` pairs from asymmetric analysis or processed data."""
    asym = report.asymmetric_cell
    if asym is not None and asym.cycle_metrics:
        return (
            [float(m.cycle_number) for m in asym.cycle_metrics],
            [float(m.coulombic_efficiency_percent) for m in asym.cycle_metrics],
        )
    d = report.processed_data
    if d.cycle_number and d.coulombic_efficiency:
        xs: List[float] = []
        ys: List[float] = []
        seen: set[int] = set()
        for c_raw, ce_raw in zip(d.cycle_number, d.coulombic_efficiency):
            if is_finite_num(c_raw) and is_finite_num(ce_raw):
                c_int = int(round(float(c_raw)))
                if c_int not in seen:
                    seen.add(c_int)
                    xs.append(float(c_int))
                    ys.append(float(ce_raw))
        return xs, ys
    return [], []


def create_asymmetric_comparison_figure(
    items: Sequence[ComparisonItem],
    *,
    lang: str = "en",
    labels: Optional[Mapping[str, str]] = None,
    title: Optional[str] = None,
    height: int = 440,
    show_failure_markers: bool = True,
    max_points: int = MAX_PLOT_POINTS,
) -> go.Figure:
    """Overlay asymmetric half-cell Coulombic efficiency (%) vs. cycle across files."""
    styled = _assign_item_styles(items)
    eff_title = title or _resolve_label("fig_cmp_asym_title", lang=lang, labels=labels)
    x_title = _resolve_label("fc_xaxis_cycle", lang=lang, labels=labels)
    y_title = _resolve_label("fc_yaxis_ce", lang=lang, labels=labels)
    fail_lbl = _resolve_label("fig_cmp_failure_label", lang=lang, labels=labels)

    fig = go.Figure()
    all_ces: List[float] = []
    plotted = 0
    for disp_label, report, color, dash in styled:
        raw_x, raw_y = _extract_asymmetric_ce_xy(report)
        xs, ys, use_gl = decimate_xy_minmax(raw_x, raw_y, max_pts=max_points)
        if not xs:
            continue
        plotted += 1
        all_ces.extend(ys)
        fig.add_trace(
            _make_series_trace(
                x=xs,
                y=ys,
                use_gl=use_gl,
                label=disp_label,
                color=color,
                dash=dash,
                allow_markers=True,
                hovertemplate=f"<b>{esc(disp_label)}</b><br>{esc(x_title)}: %{{x}}<br>{esc(y_title)}: %{{y:.2f}}%<extra></extra>",
            )
        )
        asym = report.asymmetric_cell
        if show_failure_markers and asym is not None and asym.failure_cycle is not None:
            nearest = _nearest_point_for_x(xs, ys, float(asym.failure_cycle))
            if nearest is not None:
                fm_txt = format_failure_mode_label(asym.failure_mode, lang=lang)
                fig.add_trace(
                    _make_marker_trace(
                        x=nearest[0],
                        y=nearest[1],
                        name=f"{disp_label} ({fail_lbl})",
                        label=disp_label,
                        color=color,
                        symbol="x",
                        kind="failure_marker",
                        hovertemplate=f"<b>{esc(disp_label)}</b><br>{esc(fail_lbl)}: {esc(fm_txt)}<br>{esc(x_title)}: %{{x}}<extra></extra>",
                    )
                )

    if plotted == 0:
        return _build_empty_comparison_figure(
            title=eff_title,
            xaxis_title=x_title,
            yaxis_title=y_title,
            message=_resolve_label("fig_cmp_empty", lang=lang, labels=labels),
            height=height,
        )

    ce_max = max(105.0, max(all_ces) + 5.0) if all_ces else 105.0
    fig.add_hline(y=100.0, line_dash="dot", line_color="#9ca3af", line_width=1)
    return _finalize_comparison_figure(
        fig, title=eff_title, x_title=x_title, y_title=y_title, height=height, y_range=[0.0, min(150.0, ce_max)]
    )


# -----------------------------------------------------------------------------
# 3. Galvanostatic Full-Cell Comparison (Specific Capacity & Retention vs. Cycle)
# -----------------------------------------------------------------------------

def _resolve_full_cell_capacity_unit(
    styled_items: Sequence[Tuple[str, ElectrochemicalAnalysisReport, str, str]],
) -> str:
    units: List[str] = []
    for _, report, _, _ in styled_items:
        fc = report.full_cell
        if fc is not None and fc.capacity_unit:
            u = str(fc.capacity_unit).strip()
            if u and u not in units:
                units.append(u)
    return " / ".join(units) if units else "mAh/g"


def _add_trace_panel(fig: go.Figure, trace: Any, *, is_dual: bool, col: int) -> None:
    if is_dual:
        fig.add_trace(trace, row=1, col=col)
    else:
        fig.add_trace(trace)


def create_full_cell_comparison_figure(
    items: Sequence[ComparisonItem],
    *,
    lang: str = "en",
    labels: Optional[Mapping[str, str]] = None,
    title: Optional[str] = None,
    height: int = 460,
    mode: Literal["both", "capacity", "retention"] = "both",
    show_eol_markers: bool = True,
    max_points: int = MAX_PLOT_POINTS,
) -> go.Figure:
    """Overlay full-cell discharge specific capacity and/or capacity retention (%) vs. cycle."""
    styled = _assign_item_styles(items)
    cap_unit = _resolve_full_cell_capacity_unit(styled)
    x_title = _resolve_label("fc_xaxis_cycle", lang=lang, labels=labels)
    cap_y_title = _resolve_label("fig_fc_discharge_cap", lang=lang, labels=labels, unit=cap_unit)
    ret_y_title = _resolve_label("fig_cmp_fc_ret_y", lang=lang, labels=labels)
    eol_ref_lbl = _resolve_label("fig_cmp_eol_80_ref", lang=lang, labels=labels)
    eol_mark_lbl = _resolve_label("fig_cmp_eol_80_marker", lang=lang, labels=labels)

    title_key = {"both": "fig_cmp_fc_title", "capacity": "fig_cmp_fc_cap_title", "retention": "fig_cmp_fc_ret_title"}.get(mode, "fig_cmp_fc_title")
    eff_title = title or _resolve_label(title_key, lang=lang, labels=labels)

    series_rows: List[Tuple[str, FullCellAnalysis, str, str, List[int], List[float], List[Optional[float]]]] = []
    for disp_label, report, color, dash in styled:
        if report.full_cell is not None:
            cycles, caps, rets = _extract_full_cell_series(report.full_cell)
            if cycles:
                series_rows.append((disp_label, report.full_cell, color, dash, cycles, caps, rets))

    if not series_rows:
        return _build_empty_comparison_figure(
            title=eff_title,
            xaxis_title=x_title,
            yaxis_title=ret_y_title if mode == "retention" else cap_y_title,
            message=_resolve_label("fig_cmp_empty", lang=lang, labels=labels),
            height=height,
        )

    is_dual = mode == "both"
    fig = (
        make_subplots(
            rows=1,
            cols=2,
            horizontal_spacing=0.11,
            subplot_titles=(
                _resolve_label("fig_cmp_fc_cap_sub", lang=lang, labels=labels),
                _resolve_label("fig_cmp_fc_ret_sub", lang=lang, labels=labels),
            ),
        )
        if is_dual
        else go.Figure()
    )

    for disp_label, fc, color, dash, cycles, caps, rets in series_rows:
        item_unit = fc.capacity_unit or cap_unit
        if mode in ("both", "capacity"):
            cx, cy, use_gl = decimate_xy_minmax(cycles, caps, max_pts=max_points)
            _add_trace_panel(
                fig,
                _make_series_trace(
                    x=cx,
                    y=cy,
                    use_gl=use_gl,
                    label=disp_label,
                    color=color,
                    dash=dash,
                    kind="capacity",
                    allow_markers=True,
                    showlegend=True,
                    hovertemplate=f"<b>{esc(disp_label)}</b><br>{esc(x_title)}: %{{x}}<br>{esc(cap_y_title)}: %{{y:.2f}} {esc(item_unit)}<extra></extra>",
                ),
                is_dual=is_dual,
                col=1,
            )

        if mode in ("both", "retention"):
            ret_pairs = [(c, r) for c, r in zip(cycles, rets) if r is not None]
            if ret_pairs:
                rx_raw, ry_raw = zip(*ret_pairs)
                rx, ry, use_gl_r = decimate_xy_minmax(rx_raw, ry_raw, max_pts=max_points)
                _add_trace_panel(
                    fig,
                    _make_series_trace(
                        x=rx,
                        y=ry,
                        use_gl=use_gl_r,
                        label=disp_label,
                        color=color,
                        dash=dash,
                        kind="retention",
                        allow_markers=True,
                        showlegend=(not is_dual),
                        hovertemplate=f"<b>{esc(disp_label)}</b><br>{esc(x_title)}: %{{x}}<br>{esc(ret_y_title)}: %{{y:.1f}}%<extra></extra>",
                    ),
                    is_dual=is_dual,
                    col=2,
                )
                if show_eol_markers and fc.eol_80_cycle is not None:
                    nearest_ret = _nearest_point_for_x(rx, ry, float(fc.eol_80_cycle))
                    if nearest_ret is not None:
                        _add_trace_panel(
                            fig,
                            _make_marker_trace(
                                x=nearest_ret[0],
                                y=nearest_ret[1],
                                name=f"{disp_label} ({eol_mark_lbl})",
                                label=disp_label,
                                color=color,
                                symbol="x",
                                kind="eol_marker",
                                hovertemplate=f"<b>{esc(disp_label)}</b><br>{esc(eol_mark_lbl)}: %{{x}} (%{{y:.1f}}%)<extra></extra>",
                            ),
                            is_dual=is_dual,
                            col=2,
                        )

    if is_dual:
        fig.add_hline(y=80.0, line_dash="dash", line_color="#9ca3af", line_width=1, annotation_text=eol_ref_lbl, annotation_position="bottom right", row=1, col=2)
        return apply_theme_agnostic_layout(
            fig,
            title=eff_title,
            xaxis=dict(title=dict(text=x_title, standoff=10), automargin=True),
            yaxis=dict(title=cap_y_title, automargin=True),
            xaxis2=dict(title=dict(text=x_title, standoff=10), automargin=True),
            yaxis2=dict(title=ret_y_title, automargin=True),
            legend=_legend_layout_bottom(),
            hovermode="x unified",
            height=height,
            margin=dict(l=65, r=30, t=75, b=95),
        )

    if mode == "retention":
        fig.add_hline(y=80.0, line_dash="dash", line_color="#9ca3af", line_width=1, annotation_text=eol_ref_lbl, annotation_position="bottom right")
        return _finalize_comparison_figure(fig, title=eff_title, x_title=x_title, y_title=ret_y_title, height=height)
    return _finalize_comparison_figure(fig, title=eff_title, x_title=x_title, y_title=cap_y_title, height=height)


# -----------------------------------------------------------------------------
# 4. LSV Polarization Curve Comparison
# -----------------------------------------------------------------------------

def create_lsv_comparison_figure(
    items: Sequence[ComparisonItem],
    *,
    lang: str = "en",
    labels: Optional[Mapping[str, str]] = None,
    title: Optional[str] = None,
    height: int = 440,
    show_markers: bool = True,
    max_points: int = MAX_PLOT_POINTS,
) -> go.Figure:
    """Overlay LSV polarization curves (`j` vs. `V`) with optional `E_corr` and HER onset markers."""
    styled = _assign_item_styles(items)
    eff_title = title or _resolve_label("fig_cmp_lsv_title", lang=lang, labels=labels)
    x_title = _resolve_label("fig_potential_vs_zn", lang=lang, labels=labels)
    y_title = _resolve_label("chart_lsv_y", lang=lang, labels=labels)
    ecorr_lbl = _resolve_label("fig_cmp_ecorr_marker", lang=lang, labels=labels)
    her_lbl = _resolve_label("fig_cmp_her_marker", lang=lang, labels=labels)

    fig = go.Figure()
    plotted = 0
    for disp_label, report, color, dash in styled:
        xs, ys, use_gl = decimate_xy_minmax(report.processed_data.voltage_v, _extract_current_density(report), max_pts=max_points)
        if not xs:
            continue
        plotted += 1
        fig.add_trace(
            _make_series_trace(
                x=xs,
                y=ys,
                use_gl=use_gl,
                label=disp_label,
                color=color,
                dash=dash,
                hovertemplate=f"<b>{esc(disp_label)}</b><br>{esc(x_title)}: %{{x:.4f}} V<br>{esc(y_title)}: %{{y:.4f}}<extra></extra>",
            )
        )
        lsv = report.lsv
        if show_markers and lsv is not None:
            if is_finite_num(lsv.corrosion_potential_ecorr_v):
                ecorr_x = float(lsv.corrosion_potential_ecorr_v)
                nearest = _nearest_point_for_x(xs, ys, ecorr_x)
                jcorr_note = (
                    f"<br>j_corr: {float(lsv.corrosion_current_jcorr_ma_cm2):.4f} mA/cm²"
                    if is_finite_num(lsv.corrosion_current_jcorr_ma_cm2)
                    else ""
                )
                fig.add_trace(
                    _make_marker_trace(
                        x=ecorr_x,
                        y=nearest[1] if nearest is not None else 0.0,
                        name=f"{disp_label} ({ecorr_lbl})",
                        label=disp_label,
                        color=color,
                        symbol="diamond",
                        size=10,
                        kind="ecorr_marker",
                        hovertemplate=f"<b>{esc(disp_label)}</b><br>{esc(ecorr_lbl)}: {ecorr_x:.4f} V{jcorr_note}<extra></extra>",
                    )
                )
            if is_finite_num(lsv.her_onset_potential_v):
                her_x = float(lsv.her_onset_potential_v)
                nearest_h = _nearest_point_for_x(xs, ys, her_x)
                fig.add_trace(
                    _make_marker_trace(
                        x=her_x,
                        y=nearest_h[1] if nearest_h is not None else float(lsv.her_current_density_threshold_ma_cm2),
                        name=f"{disp_label} ({her_lbl})",
                        label=disp_label,
                        color=color,
                        symbol="triangle-down",
                        size=10,
                        kind="her_marker",
                        hovertemplate=f"<b>{esc(disp_label)}</b><br>{esc(her_lbl)}: {her_x:.4f} V<extra></extra>",
                    )
                )

    if plotted == 0:
        return _build_empty_comparison_figure(
            title=eff_title,
            xaxis_title=x_title,
            yaxis_title=y_title,
            message=_resolve_label("fig_cmp_empty", lang=lang, labels=labels),
            height=height,
        )
    return _finalize_comparison_figure(fig, title=eff_title, x_title=x_title, y_title=y_title, height=height, hovermode="closest")


# -----------------------------------------------------------------------------
# 5. CV Cyclic Voltammogram Comparison (Representative / Final Cycle)
# -----------------------------------------------------------------------------

def create_cv_comparison_figure(
    items: Sequence[ComparisonItem],
    *,
    lang: str = "en",
    labels: Optional[Mapping[str, str]] = None,
    title: Optional[str] = None,
    height: int = 440,
    cycle_selection: Union[str, int] = "final",
    max_points: int = MAX_PLOT_POINTS,
) -> go.Figure:
    """Overlay cyclic voltammograms (`j` vs. `V`) using each file's representative/final cycle."""
    styled = _assign_item_styles(items)
    eff_title = title or _resolve_label("fig_cmp_cv_title", lang=lang, labels=labels)
    x_title = _resolve_label("chart_voltage_y", lang=lang, labels=labels)
    y_title = _resolve_label("chart_lsv_y", lang=lang, labels=labels)
    cyc_lbl = _resolve_label("fig_cmp_cycle_label", lang=lang, labels=labels)

    fig = go.Figure()
    plotted = 0
    for disp_label, report, color, dash in styled:
        v_raw, j_raw, sel_cycle = _select_cv_cycle_xy(report, cycle_selection=cycle_selection)
        xs, ys, use_gl = decimate_xy_minmax(v_raw, j_raw, max_pts=max_points)
        if not xs:
            continue
        plotted += 1
        cyc_note = f"<br>{esc(cyc_lbl)}: {sel_cycle}" if sel_cycle is not None else ""
        fig.add_trace(
            _make_series_trace(
                x=xs,
                y=ys,
                use_gl=use_gl,
                label=disp_label,
                color=color,
                dash=dash,
                hovertemplate=f"<b>{esc(disp_label)}</b>{cyc_note}<br>{esc(x_title)}: %{{x:.4f}} V<br>{esc(y_title)}: %{{y:.4f}}<extra></extra>",
                extra_meta={"selected_cycle": sel_cycle},
            )
        )

    if plotted == 0:
        return _build_empty_comparison_figure(
            title=eff_title,
            xaxis_title=x_title,
            yaxis_title=y_title,
            message=_resolve_label("fig_cmp_empty", lang=lang, labels=labels),
            height=height,
        )
    return _finalize_comparison_figure(fig, title=eff_title, x_title=x_title, y_title=y_title, height=height, hovermode="closest")


# -----------------------------------------------------------------------------
# Unified Technique Comparison Dispatcher
# -----------------------------------------------------------------------------

def build_technique_comparison_figure(
    technique: Union[str, ElectrochemicalTechnique],
    items: Sequence[ComparisonItem],
    *,
    lang: str = "en",
    labels: Optional[Mapping[str, str]] = None,
    title: Optional[str] = None,
    height: int = 440,
    **kwargs: Any,
) -> go.Figure:
    """Dispatch multi-file overlay comparison figure construction for any of the 5 techniques."""
    tech_norm = _normalize_technique(technique)
    if tech_norm == ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC.value:
        return create_symmetric_comparison_figure(items, lang=lang, labels=labels, title=title, height=height, **kwargs)
    if tech_norm == ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC.value:
        return create_asymmetric_comparison_figure(items, lang=lang, labels=labels, title=title, height=height, **kwargs)
    if tech_norm == ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL.value:
        return create_full_cell_comparison_figure(items, lang=lang, labels=labels, title=title, height=height, **kwargs)
    if tech_norm == ElectrochemicalTechnique.LSV.value:
        return create_lsv_comparison_figure(items, lang=lang, labels=labels, title=title, height=height, **kwargs)
    if tech_norm == ElectrochemicalTechnique.CV.value:
        return create_cv_comparison_figure(items, lang=lang, labels=labels, title=title, height=height, **kwargs)
    raise ValueError(
        f"Unsupported technique for multi-file comparison figure: {tech_norm!r}. "
        f"Supported techniques: {', '.join(SUPPORTED_COMPARISON_TECHNIQUES)}."
    )


__all__ = [
    "COMPARISON_PALETTE",
    "ComparisonItem",
    "SUPPORTED_COMPARISON_TECHNIQUES",
    "build_technique_comparison_figure",
    "create_asymmetric_comparison_figure",
    "create_cv_comparison_figure",
    "create_full_cell_comparison_figure",
    "create_lsv_comparison_figure",
    "create_symmetric_comparison_figure",
]
