"""Thin backward-compatible facade for `analysis/visualization/*`.

Preserves `ElectrochemicalPlotEngine` (monkeypatched by `tests/conftest.py` and directly
invoked on `_render_full_cell_dashboard` in `tests/test_analysis.py`), `_decimate_xy_minmax`,
and all electrochemical / BO / Tab 3 & 4 Plotly figure factories.
"""

from __future__ import annotations

from analysis.visualization.bo_figures import (
    create_bo_convergence_figure,
    create_bo_surface_figure,
)
from analysis.visualization.common import (
    _MAX_PLOT_POINTS,
    _decimate_xy_minmax,
    _esc,
    _fmt_int,
    _fmt_num,
    _format_failure_mode_label,
    _hours_to_time_unit,
    _is_finite_num,
    _safe_json_for_script,
    _sanitize_filename_stem,
    _sanitize_json_payload,
)
from analysis.visualization.comparison_figures import (
    COMPARISON_PALETTE,
    SUPPORTED_COMPARISON_TECHNIQUES,
    build_technique_comparison_figure,
    create_asymmetric_comparison_figure,
    create_cv_comparison_figure,
    create_full_cell_comparison_figure,
    create_lsv_comparison_figure,
    create_symmetric_comparison_figure,
)
from analysis.visualization.html_dashboards import ElectrochemicalPlotEngine
from analysis.visualization.technique_figures import (
    create_asymmetric_figures,
    create_cv_figure,
    create_doe_design_figure,
    create_dqdv_figure,
    create_full_cell_figures,
    create_generic_figures,
    create_lsv_figures,
    create_ot2_heatmap_figure,
    create_pareto_figure,
    create_symmetric_figures,
)

__all__ = [
    "COMPARISON_PALETTE",
    "ElectrochemicalPlotEngine",
    "SUPPORTED_COMPARISON_TECHNIQUES",
    "build_technique_comparison_figure",
    "create_cv_figure",
    "create_cv_comparison_figure",
    "create_lsv_figures",
    "create_lsv_comparison_figure",
    "create_dqdv_figure",
    "create_bo_surface_figure",
    "create_bo_convergence_figure",
    "create_symmetric_figures",
    "create_symmetric_comparison_figure",
    "create_asymmetric_figures",
    "create_asymmetric_comparison_figure",
    "create_full_cell_figures",
    "create_full_cell_comparison_figure",
    "create_generic_figures",
    "create_doe_design_figure",
    "create_ot2_heatmap_figure",
    "create_pareto_figure",
    "_MAX_PLOT_POINTS",
    "_decimate_xy_minmax",
    "_esc",
    "_fmt_int",
    "_fmt_num",
    "_format_failure_mode_label",
    "_hours_to_time_unit",
    "_is_finite_num",
    "_safe_json_for_script",
    "_sanitize_filename_stem",
    "_sanitize_json_payload",
]
