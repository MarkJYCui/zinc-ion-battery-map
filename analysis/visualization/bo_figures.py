"""Theme-agnostic Bayesian Optimization Plotly figure builders (`surface` & `convergence`).

Decomposes `create_bo_surface_figure` (previously CC=108) and `create_bo_convergence_figure`
(previously CC=59) into small focused helpers, narrows & logs polytope overlay exceptions
(closing `CQ3-08`), and delegates fallback hypervolume to canonical `orchestration.scoring`.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import plotly.graph_objects as go

from analysis.visualization.common import (
    apply_theme_agnostic_layout,
    esc,
    fmt_num,
    is_finite_num,
)
from core.formulation_utils import compute_polytope_vertices
from localization import get_text
from models import (
    BOCandidateSuggestion,
    FormulatedCellResult,
    FormulationConstraints,
    FormulationPoint,
    OptimizationObservation,
)
from orchestration.scoring import compute_observations_hypervolume

logger = logging.getLogger(__name__)

_OBS_STATUS_STYLES: Dict[str, Dict[str, Any]] = {
    "viable": {"label": "Viable", "label_key": "fig_bo_status_viable", "color": "#10b981", "symbol": "circle", "size": 10},
    "right_censored": {"label": "Right-Censored (Survivor)", "label_key": "fig_bo_status_right_censored", "color": "#0ea5e9", "symbol": "triangle-right", "size": 12},
    "shorted": {"label": "Shorted", "label_key": "fig_bo_status_shorted", "color": "#ef4444", "symbol": "x", "size": 11},
    "passivated": {"label": "Passivated", "label_key": "fig_bo_status_passivated", "color": "#f59e0b", "symbol": "diamond", "size": 11},
    "failed": {"label": "Failed", "label_key": "fig_bo_status_failed", "color": "#dc2626", "symbol": "x", "size": 10},
    "pending_cycling": {"label": "Pending Cycling", "label_key": "fig_bo_status_pending_cycling", "color": "#94a3b8", "symbol": "circle-open", "size": 9},
}

_MAXIMIZE_PREF_KEYS: Tuple[str, ...] = (
    "active_lifespan_hours",
    "average_ce_percent",
    "capacity_retention_percent",
    "electrochemical_stability_window_v",
)
_MINIMIZE_PREF_KEYS: Tuple[str, ...] = (
    "mean_overpotential_mv",
    "mean_nucleation_overpotential_mv",
    "charge_transfer_resistance_rct_ohm",
    "corrosion_current_jcorr_ma_cm2",
)


# -----------------------------------------------------------------------------
# BO Surface Helpers
# -----------------------------------------------------------------------------

def _pick_surface_objective(
    objective_name: Optional[str],
    mu_map: Dict[str, Any],
    sigma_map: Dict[str, Any],
    obj_dirs: Dict[str, Any],
    pref_keys: Sequence[str],
    direction_hint: Optional[str] = None,
) -> Optional[str]:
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


def _format_bo_objective_label(obj_key: str, lang: str = "en") -> str:
    """Resolve localized display label for a canonical BO objective key."""
    loc_key = f"fig_bo_obj_{obj_key}"
    translated = get_text(loc_key, lang=lang)
    if translated != loc_key:
        return translated
    return obj_key.replace("_", " ").title()


def _resolve_surface_layer(
    sdata: Dict[str, Any],
    layer: str,
    objective_name: Optional[str],
    *,
    lang: str = "en",
) -> Tuple[Optional[np.ndarray[Any, Any]], str, Union[str, List[Any]], Optional[float], Optional[float], str]:
    mu_map = sdata.get("mu") or {}
    sigma_map = sdata.get("sigma") or {}
    obj_dirs = sdata.get("objective_directions") or {}
    layer_l = (layer or "acquisition").strip().lower()

    if layer_l == "acquisition":
        z_raw = np.asarray(sdata["acquisition"], dtype=float) if sdata.get("acquisition") is not None else None
        return (
            z_raw,
            get_text("fig_bo_cbar_acquisition", lang=lang),
            "Viridis",
            None,
            None,
            get_text("fig_bo_title_acquisition", lang=lang),
        )

    if layer_l == "p_viable":
        z_raw = np.asarray(sdata["p_viable"], dtype=float) if sdata.get("p_viable") is not None else None
        return (
            z_raw,
            get_text("fig_bo_cbar_p_viable", lang=lang),
            "RdYlGn",
            0.0,
            1.0,
            get_text("fig_bo_title_p_viable", lang=lang),
        )

    if layer_l.startswith("mu:") or layer_l in ("lifespan_mu", "mu"):
        obj_k = (
            layer.split(":", 1)[1]
            if ":" in layer
            else _pick_surface_objective(objective_name, mu_map, sigma_map, obj_dirs, _MAXIMIZE_PREF_KEYS, "maximize")
        )
        if obj_k and obj_k in mu_map:
            label_k = _format_bo_objective_label(obj_k, lang=lang)
            return (
                np.asarray(mu_map[obj_k], dtype=float),
                f"μ({label_k})",
                "Viridis",
                None,
                None,
                get_text("fig_bo_title_gp_mean", lang=lang, label=label_k),
            )
        return (
            None,
            get_text("fig_bo_cbar_lifespan_mu_pending", lang=lang),
            "Viridis",
            None,
            None,
            get_text("fig_bo_title_gp_mean_pending", lang=lang),
        )

    if layer_l.startswith("sigma:") or layer_l in ("lifespan_sigma", "sigma"):
        obj_k = (
            layer.split(":", 1)[1]
            if ":" in layer
            else _pick_surface_objective(objective_name, mu_map, sigma_map, obj_dirs, _MAXIMIZE_PREF_KEYS, "maximize")
        )
        if obj_k and obj_k in sigma_map:
            label_k = _format_bo_objective_label(obj_k, lang=lang)
            return (
                np.asarray(sigma_map[obj_k], dtype=float),
                f"σ({label_k})",
                "Cividis",
                None,
                None,
                get_text("fig_bo_title_gp_uncertainty", lang=lang, label=label_k),
            )
        return (
            None,
            get_text("fig_bo_cbar_uncertainty_pending", lang=lang),
            "Cividis",
            None,
            None,
            get_text("fig_bo_title_gp_uncertainty_pending", lang=lang),
        )

    if layer_l in ("overpotential_mu", "overpotential_sigma"):
        is_sig = layer_l.endswith("sigma")
        obj_k = _pick_surface_objective(objective_name, mu_map, sigma_map, obj_dirs, _MINIMIZE_PREF_KEYS, "minimize")
        source_map = sigma_map if is_sig else mu_map
        colorscale = "Cividis" if is_sig else "Plasma_r"
        if obj_k and obj_k in source_map:
            label_k = _format_bo_objective_label(obj_k, lang=lang)
            sym = "σ" if is_sig else "μ"
            title_key = "fig_bo_title_gp_post_uncertainty" if is_sig else "fig_bo_title_gp_mean"
            return (
                np.asarray(source_map[obj_k], dtype=float),
                f"{sym}({label_k})",
                colorscale,
                None,
                None,
                get_text(title_key, lang=lang, label=label_k),
            )
        return (
            None,
            get_text("fig_bo_cbar_overpotential_pending", lang=lang),
            colorscale,
            None,
            None,
            get_text("fig_bo_title_overpotential_pending", lang=lang),
        )

    z_raw = np.asarray(sdata["acquisition"], dtype=float) if sdata.get("acquisition") is not None else None
    return (
        z_raw,
        get_text("fig_bo_cbar_acquisition", lang=lang),
        "Viridis",
        None,
        None,
        get_text("fig_bo_title_acquisition_fallback", lang=lang),
    )


def _add_surface_contour_trace(
    fig: go.Figure,
    add_grid: np.ndarray[Any, Any],
    salt_grid: np.ndarray[Any, Any],
    z_raw: Optional[np.ndarray[Any, Any]],
    feas_arr: Optional[np.ndarray[Any, Any]],
    cbar_title: str,
    colorscale: Union[str, List[Any]],
    zmin: Optional[float],
    zmax: Optional[float],
    *,
    lang: str = "en",
) -> None:
    if z_raw is None or len(add_grid) == 0 or len(salt_grid) == 0 or z_raw.size == 0:
        return
    z_plot = z_raw.astype(float).copy()
    if feas_arr is not None and feas_arr.shape == z_plot.shape:
        z_plot = np.where(feas_arr, z_plot, np.nan)
    z_list = [
        [float(v) if math.isfinite(float(v)) else None for v in row]
        for row in z_plot
    ]
    add_lbl = esc(get_text("fig_bo_hover_additive", lang=lang))
    salt_lbl = esc(get_text("fig_bo_hover_salt", lang=lang))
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
            f"{add_lbl}: %{{x:.2f}} mM<br>"
            f"{salt_lbl}: %{{y:.2f}} M<br>"
            f"{esc(cbar_title)}: %{{z:.3g}}<extra></extra>"
        ),
    )
    if zmin is not None and zmax is not None:
        contour_kwargs["zmin"] = zmin
        contour_kwargs["zmax"] = zmax
    fig.add_trace(go.Contour(**contour_kwargs))


def _add_polytope_overlay(
    fig: go.Figure,
    constraints: Optional[FormulationConstraints],
    *,
    lang: str = "en",
) -> None:
    """Overlay linear stock-volume + 5 uL feasibility polytope outline with narrowed logging."""
    if constraints is None:
        return
    try:
        verts = compute_polytope_vertices(constraints)
    except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
        logger.debug("Skipping BO feasibility polytope overlay: %s", exc)
        return

    if len(verts) < 3:
        return
    pts_2d = np.unique(np.round(verts[:, :2], 8), axis=0)
    if len(pts_2d) < 3:
        return
    cx, cy = float(np.mean(pts_2d[:, 0])), float(np.mean(pts_2d[:, 1]))
    angles = np.arctan2(pts_2d[:, 1] - cy, pts_2d[:, 0] - cx)
    poly = pts_2d[np.argsort(angles)]
    poly_x = [float(v) for v in poly[:, 0].tolist()] + [float(poly[0, 0])]
    poly_y = [float(v) for v in poly[:, 1].tolist()] + [float(poly[0, 1])]
    fig.add_trace(go.Scatter(
        x=poly_x,
        y=poly_y,
        mode="lines",
        name=get_text("fig_bo_polytope_legend", lang=lang),
        line=dict(color="#38bdf8", width=2.2, dash="dash"),
        hoverinfo="skip",
    ))


def _coerce_obs_dict(obs: Union[OptimizationObservation, FormulatedCellResult, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if isinstance(obs, FormulatedCellResult):
        return OptimizationObservation.from_cell_result(obs).model_dump()
    if isinstance(obs, OptimizationObservation):
        return obs.model_dump()
    if isinstance(obs, dict):
        return obs
    return None


def _classify_observation_bucket(o_dict: Dict[str, Any]) -> str:
    raw_status = str(o_dict.get("status") or "viable").strip().lower()
    raw_fm = str(o_dict.get("failure_mode") or "none").strip().lower()
    is_cens = bool(o_dict.get("is_censored", False))
    is_viab = bool(o_dict.get("is_viable", True))

    if raw_status == "pending_cycling":
        return "pending_cycling"
    if is_cens or raw_status in ("censored", "right_censored"):
        return "right_censored"
    if raw_status == "shorted" or raw_fm in ("dendritic_short", "soft_short", "short_circuit"):
        return "shorted"
    if raw_status == "passivated" or raw_fm in ("polarization_cut_off", "passivation"):
        return "passivated"
    if not is_viab or raw_status == "failed":
        return "failed"
    return "viable"


def _add_observation_traces(
    fig: go.Figure,
    observations: Optional[Sequence[Union[OptimizationObservation, FormulatedCellResult, Dict[str, Any]]]],
    x_candidates: List[float],
    *,
    lang: str = "en",
) -> None:
    status_labels = {
        k: get_text(str(style["label_key"]), lang=lang)
        for k, style in _OBS_STATUS_STYLES.items()
    }
    sample_fb = get_text("fig_bo_sample_fallback", lang=lang)
    add_lbl = esc(get_text("fig_bo_hover_additive", lang=lang))
    salt_lbl = esc(get_text("fig_bo_hover_salt", lang=lang))
    status_lbl = esc(get_text("fig_bo_hover_status", lang=lang))
    score_lbl = esc(get_text("fig_bo_hover_score", lang=lang))
    na_masked = esc(get_text("fig_bo_na_masked", lang=lang))

    grouped: Dict[str, Dict[str, List[Any]]] = {
        k: {"x": [], "y": [], "text": []} for k in _OBS_STATUS_STYLES
    }
    for obs in observations or []:
        o_dict = _coerce_obs_dict(obs)
        if o_dict is None:
            continue
        x_val = o_dict.get("additive_conc_mM")
        y_val = o_dict.get("salt_conc_M")
        if not (is_finite_num(x_val) and is_finite_num(y_val)):
            continue
        x_f, y_f = float(x_val), float(y_val)
        x_candidates.append(x_f)

        bucket = _classify_observation_bucket(o_dict)
        sid = esc(o_dict.get("sample_id") or sample_fb)
        rnd = o_dict.get("iteration_round", 0)
        rnd_txt = esc(get_text("fig_round_label", lang=lang, rnd=rnd))
        objs = o_dict.get("objectives") or {}
        obj_parts = [
            f"{esc(_format_bo_objective_label(str(ok), lang=lang))}: "
            f"{fmt_num(ov, '.2f') if ov is not None else na_masked}"
            for ok, ov in objs.items()
        ]
        score_str = fmt_num(o_dict.get("performance_score"), ".3f")
        hover = (
            f"<b>{sid}</b> ({rnd_txt})<br>"
            f"{add_lbl}: {x_f:.2f} mM | {salt_lbl}: {y_f:.2f} M<br>"
            f"{status_lbl}: {esc(status_labels[bucket])}<br>"
            f"{score_lbl}: {score_str}"
            + (f"<br>{'<br>'.join(obj_parts)}" if obj_parts else "")
        )
        grouped[bucket]["x"].append(x_f)
        grouped[bucket]["y"].append(y_f)
        grouped[bucket]["text"].append(hover)

    for bucket, style in _OBS_STATUS_STYLES.items():
        pts = grouped[bucket]
        if not pts["x"]:
            continue
        fig.add_trace(go.Scatter(
            x=pts["x"],
            y=pts["y"],
            mode="markers",
            name=status_labels[bucket],
            text=pts["text"],
            hovertemplate="%{text}<extra></extra>",
            marker=dict(
                symbol=style["symbol"],
                size=style["size"],
                color=style["color"],
                line=dict(color="#111827", width=1.0),
            ),
        ))


def _add_next_batch_trace(
    fig: go.Figure,
    next_batch: Optional[Sequence[Union[FormulationPoint, BOCandidateSuggestion, Dict[str, Any]]]],
    x_candidates: List[float],
    *,
    lang: str = "en",
) -> None:
    batch_x: List[float] = []
    batch_y: List[float] = []
    batch_hover: List[str] = []
    cand_fb = get_text("fig_bo_candidate_fallback", lang=lang)
    add_lbl = esc(get_text("fig_bo_hover_additive", lang=lang))
    salt_lbl = esc(get_text("fig_bo_hover_salt", lang=lang))
    p_viab_lbl = esc(get_text("fig_bo_hover_p_viable", lang=lang))
    acq_lbl = esc(get_text("fig_bo_hover_acquisition", lang=lang))

    for cand in next_batch or []:
        if isinstance(cand, (FormulationPoint, BOCandidateSuggestion)):
            cd = cand.model_dump()
        elif isinstance(cand, dict):
            cd = cand
        else:
            continue
        cx_v = cd.get("additive_conc_mM")
        cy_v = cd.get("salt_conc_M")
        if not (is_finite_num(cx_v) and is_finite_num(cy_v)):
            continue
        cx_f, cy_f = float(cx_v), float(cy_v)
        x_candidates.append(cx_f)
        batch_x.append(cx_f)
        batch_y.append(cy_f)

        raw_sid = str(cd.get("sample_id") or cand_fb)
        prop_hdr = esc(get_text("fig_bo_hover_proposed", lang=lang, sid=raw_sid))
        lines = [f"<b>{prop_hdr}</b>", f"{add_lbl}: {cx_f:.2f} mM | {salt_lbl}: {cy_f:.2f} M"]
        p_means = cd.get("predicted_means") or {}
        p_stds = cd.get("predicted_stds") or {}
        for pk, pm in p_means.items():
            ps = p_stds.get(pk)
            pk_lbl = esc(_format_bo_objective_label(str(pk), lang=lang))
            if is_finite_num(pm) and is_finite_num(ps):
                lines.append(f"{pk_lbl}: {float(pm):.2f} ± {float(ps):.2f}")
            elif is_finite_num(pm):
                lines.append(f"{pk_lbl}: {float(pm):.2f}")
        if is_finite_num(cd.get("viability_probability")):
            lines.append(f"{p_viab_lbl}: {float(cd['viability_probability']):.2%}")
        if is_finite_num(cd.get("acquisition_value")):
            lines.append(f"{acq_lbl}: {float(cd['acquisition_value']):.4g}")
        batch_hover.append("<br>".join(lines))

    if batch_x:
        fig.add_trace(go.Scatter(
            x=batch_x,
            y=batch_y,
            mode="markers",
            name=get_text("fig_bo_next_batch_legend", lang=lang),
            text=batch_hover,
            hovertemplate="%{text}<extra></extra>",
            marker=dict(
                symbol="star",
                size=15,
                color="#facc15",
                line=dict(color="#111827", width=1.4),
            ),
        ))


def _add_esol_ceiling_marker(
    fig: go.Figure,
    constraints: Optional[FormulationConstraints],
    x_candidates: Sequence[float],
    *,
    lang: str = "en",
) -> None:
    if (
        constraints is None
        or not constraints.solubility_applicable
        or not is_finite_num(constraints.solubility_ceiling_mM)
    ):
        return
    esol_cap = float(constraints.solubility_ceiling_mM)
    x_max_ref = max(x_candidates) if x_candidates else float(constraints.additive_max_mM)
    if esol_cap <= 2.5 * max(x_max_ref, 1e-6):
        fig.add_vline(
            x=esol_cap,
            line_dash="dot",
            line_color="#f97316",
            line_width=2,
            annotation_text=get_text("fig_esol_cap_vline", lang=lang, cap=esol_cap),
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
            text=get_text("fig_esol_cap_headroom", lang=lang, cap=esol_cap),
            bgcolor="rgba(249, 115, 22, 0.16)",
            bordercolor="#f97316",
            borderwidth=1,
            borderpad=4,
            font=dict(size=11),
        )


def create_bo_surface_figure(
    surface_data: Optional[Dict[str, Any]],
    observations: Optional[Sequence[Union[OptimizationObservation, FormulatedCellResult, Dict[str, Any]]]] = None,
    next_batch: Optional[Sequence[Union[FormulationPoint, BOCandidateSuggestion, Dict[str, Any]]]] = None,
    constraints: Optional[FormulationConstraints] = None,
    layer: str = "acquisition",
    objective_name: Optional[str] = None,
    title: Optional[str] = None,
    height: int = 480,
    lang: str = "en",
) -> go.Figure:
    """Render a theme-agnostic 2D GP Surrogate & Acquisition Surface (`Additive mM x Salt M`)."""
    fig = go.Figure()
    sdata = surface_data or {}

    add_grid = np.asarray(sdata.get("additive_grid_mM", []), dtype=float)
    salt_grid = np.asarray(sdata.get("salt_grid_M", []), dtype=float)
    feas_mask = sdata.get("feasible_mask")
    feas_arr = np.asarray(feas_mask, dtype=bool) if feas_mask is not None else None

    z_raw, cbar_title, colorscale, zmin, zmax, default_title = _resolve_surface_layer(
        sdata, layer, objective_name, lang=lang
    )
    _add_surface_contour_trace(
        fig, add_grid, salt_grid, z_raw, feas_arr, cbar_title, colorscale, zmin, zmax, lang=lang
    )
    _add_polytope_overlay(fig, constraints, lang=lang)

    x_candidates: List[float] = []
    if len(add_grid) > 0:
        x_candidates.extend([float(np.nanmin(add_grid)), float(np.nanmax(add_grid))])
    if constraints is not None:
        x_candidates.extend([float(constraints.additive_min_mM), float(constraints.effective_additive_max_mM)])

    _add_observation_traces(fig, observations, x_candidates, lang=lang)
    _add_next_batch_trace(fig, next_batch, x_candidates, lang=lang)
    _add_esol_ceiling_marker(fig, constraints, x_candidates, lang=lang)

    if len(fig.data) == 0:
        fig.add_annotation(
            text=get_text("fig_bo_surface_empty", lang=lang),
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13),
        )

    return apply_theme_agnostic_layout(
        fig,
        title=title or default_title,
        xaxis=dict(title=get_text("fig_bo_xaxis_additive", lang=lang), automargin=True),
        yaxis=dict(title=get_text("fig_bo_yaxis_salt", lang=lang), automargin=True),
        height=height,
        margin=dict(l=60, r=30, t=55, b=95),
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
    )


# -----------------------------------------------------------------------------
# BO Convergence Helpers
# -----------------------------------------------------------------------------

def _collect_convergence_inputs(
    observations: Optional[Sequence[Union[OptimizationObservation, FormulatedCellResult, Dict[str, Any]]]],
    hypervolume_history: Optional[Sequence[Union[float, Dict[str, Any]]]],
    history: Optional[Sequence[Dict[str, Any]]],
) -> Tuple[List[int], Dict[int, List[Dict[str, Any]]], Dict[int, Optional[float]], Dict[int, Optional[float]]]:
    rounds_set: set[int] = set()
    obs_by_round: Dict[int, List[Dict[str, Any]]] = {}
    for obs in observations or []:
        o_dict = _coerce_obs_dict(obs)
        if o_dict is None or str(o_dict.get("status") or "").lower() == "pending_cycling":
            continue
        r = int(o_dict.get("iteration_round", 0))
        rounds_set.add(r)
        obs_by_round.setdefault(r, []).append(o_dict)

    hv_by_round: Dict[int, Optional[float]] = {}
    score_by_round: Dict[int, Optional[float]] = {}

    for idx, item in enumerate(hypervolume_history or []):
        if isinstance(item, dict):
            raw_r = item.get("iteration_round", item.get("round", idx))
            r = int(raw_r) if raw_r is not None else idx
            hv_v = item.get("pareto_hypervolume", item.get("hypervolume"))
            sc_v = item.get("best_score", item.get("best_viable_score"))
            rounds_set.add(r)
            if is_finite_num(hv_v):
                hv_by_round[r] = float(hv_v)
            if is_finite_num(sc_v):
                score_by_round[r] = float(sc_v)
        elif is_finite_num(item):
            rounds_set.add(idx)
            hv_by_round[idx] = float(item)

    for idx, h in enumerate(history or []):
        if not isinstance(h, dict):
            continue
        raw_hr = h.get("iteration_round", idx)
        r = int(raw_hr) if raw_hr is not None else idx
        rounds_set.add(r)
        hv_h = h.get("pareto_hypervolume")
        if r not in hv_by_round and is_finite_num(hv_h):
            hv_by_round[r] = float(hv_h)
        sc_h = h.get("best_score", h.get("best_viable_score"))
        if r not in score_by_round and is_finite_num(sc_h):
            score_by_round[r] = float(sc_h)

    return sorted(rounds_set), obs_by_round, hv_by_round, score_by_round


def _compute_convergence_series(
    sorted_rounds: Sequence[int],
    obs_by_round: Dict[int, List[Dict[str, Any]]],
    hv_by_round: Dict[int, Optional[float]],
    score_by_round: Dict[int, Optional[float]],
) -> Tuple[List[Optional[float]], List[Optional[float]], Dict[int, int], Dict[int, int]]:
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
        round_censored_counts[r] = sum(
            1 for o in r_obs
            if bool(o.get("is_censored", False)) or str(o.get("status", "")).lower() in ("censored", "right_censored")
        )
        round_failed_counts[r] = sum(
            1 for o in r_obs
            if (not bool(o.get("is_viable", True)))
            or str(o.get("status", "")).lower() in ("shorted", "passivated", "failed")
        )

        if r in score_by_round and score_by_round[r] is not None:
            cand_best = score_by_round[r]
            if cand_best is not None:
                running_best = cand_best if running_best is None else max(running_best, cand_best)
        else:
            viable_scores = [
                float(o["performance_score"])
                for o in r_obs
                if bool(o.get("is_viable", True)) and is_finite_num(o.get("performance_score"))
            ]
            if viable_scores:
                r_best = max(viable_scores)
                running_best = r_best if running_best is None else max(running_best, r_best)
        cum_best_scores.append(running_best)

        if r in hv_by_round and hv_by_round[r] is not None:
            cand_hv = hv_by_round[r]
            if cand_hv is not None:
                running_hv = cand_hv if running_hv is None else max(running_hv, cand_hv)
        else:
            hv_val = compute_observations_hypervolume(cum_obs_so_far, ndigits=4, empty_value=None)
            if hv_val is not None:
                running_hv = hv_val if running_hv is None else max(running_hv, hv_val)
        cum_hvs.append(running_hv)

    return cum_hvs, cum_best_scores, round_censored_counts, round_failed_counts


def _build_convergence_annotations(
    sorted_rounds: Sequence[int],
    round_labels: Sequence[str],
    cum_hvs: Sequence[Optional[float]],
    cum_best_scores: Sequence[Optional[float]],
    round_censored_counts: Dict[int, int],
    round_failed_counts: Dict[int, int],
    *,
    lang: str = "en",
) -> List[Dict[str, Any]]:
    annotations: List[Dict[str, Any]] = []
    for idx, r in enumerate(sorted_rounds):
        tags: List[str] = []
        if round_censored_counts.get(r, 0) > 0:
            tags.append(get_text("fig_bo_conv_censored_tag", lang=lang, count=round_censored_counts[r]))
        if round_failed_counts.get(r, 0) > 0:
            tags.append(get_text("fig_bo_conv_failed_tag", lang=lang, count=round_failed_counts[r]))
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
    return annotations


def create_bo_convergence_figure(
    observations: Optional[Sequence[Union[OptimizationObservation, FormulatedCellResult, Dict[str, Any]]]] = None,
    hypervolume_history: Optional[Sequence[Union[float, Dict[str, Any]]]] = None,
    history: Optional[Sequence[Dict[str, Any]]] = None,
    title: Optional[str] = None,
    height: int = 420,
    lang: str = "en",
) -> go.Figure:
    """Render theme-agnostic BO convergence chart tracking cumulative HV & Best Viable Merit."""
    fig = go.Figure()
    xaxis_title = get_text("fig_bo_conv_xaxis", lang=lang)
    hv_label = get_text("fig_bo_conv_trace_hv", lang=lang)
    best_label = get_text("fig_bo_conv_trace_best", lang=lang)

    sorted_rounds, obs_by_round, hv_by_round, score_by_round = _collect_convergence_inputs(
        observations, hypervolume_history, history
    )
    if not sorted_rounds:
        fig.add_annotation(
            text=get_text("fig_bo_conv_empty", lang=lang),
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13),
        )
        return apply_theme_agnostic_layout(
            fig,
            title=title or get_text("fig_bo_conv_title_empty", lang=lang),
            xaxis=dict(title=xaxis_title, automargin=True),
            yaxis=dict(title=hv_label, automargin=True),
            height=height,
            margin=dict(l=60, r=60, t=55, b=80),
        )

    cum_hvs, cum_best_scores, round_censored_counts, round_failed_counts = _compute_convergence_series(
        sorted_rounds, obs_by_round, hv_by_round, score_by_round
    )
    round_labels = [f"R{r}" for r in sorted_rounds]

    if any(v is not None for v in cum_hvs):
        fig.add_trace(go.Scatter(
            x=round_labels,
            y=cum_hvs,
            mode="lines+markers",
            name=hv_label,
            line=dict(color="#0ea5e9", width=2.5),
            marker=dict(size=9, symbol="circle"),
            yaxis="y1",
        ))
    if any(v is not None for v in cum_best_scores):
        fig.add_trace(go.Scatter(
            x=round_labels,
            y=cum_best_scores,
            mode="lines+markers",
            name=best_label,
            line=dict(color="#10b981", width=2.5, dash="dash"),
            marker=dict(size=9, symbol="diamond"),
            yaxis="y2",
        ))

    annotations = _build_convergence_annotations(
        sorted_rounds,
        round_labels,
        cum_hvs,
        cum_best_scores,
        round_censored_counts,
        round_failed_counts,
        lang=lang,
    )
    return apply_theme_agnostic_layout(
        fig,
        title=title or get_text("fig_bo_conv_title", lang=lang),
        xaxis=dict(title=xaxis_title, automargin=True),
        yaxis=dict(title=hv_label, side="left", automargin=True),
        yaxis2=dict(
            title=best_label,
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
    )


__all__ = [
    "create_bo_convergence_figure",
    "create_bo_surface_figure",
]
