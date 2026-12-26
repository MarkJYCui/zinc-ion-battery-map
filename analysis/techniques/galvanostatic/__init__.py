"""
Galvanostatic Cycling Analysis for Aqueous Zinc-Ion Batteries (ZIB).
Backward-compatible package facade over `common`, `symmetric`, `asymmetric`, and `full_cell`.
"""

from __future__ import annotations

from analysis.techniques.galvanostatic.asymmetric import AsymmetricCellAnalyzer
from analysis.techniques.galvanostatic.common import (
    DEFAULT_ELECTRODE_AREA_CM2,
    _infer_cycles_from_polarity,
    _integrate_energy_segments,
    _split_contiguous_runs,
    compute_current_threshold,
    format_anomalous_ce_warning,
    normalize_ce_series,
    resolve_electrode_area,
    segment_polarity_half_cycles,
)
from analysis.techniques.galvanostatic.full_cell import FullCellAnalyzer
from analysis.techniques.galvanostatic.symmetric import SymmetricCellAnalyzer

__all__ = [
    "AsymmetricCellAnalyzer",
    "DEFAULT_ELECTRODE_AREA_CM2",
    "FullCellAnalyzer",
    "SymmetricCellAnalyzer",
    "_infer_cycles_from_polarity",
    "_integrate_energy_segments",
    "_split_contiguous_runs",
    "compute_current_threshold",
    "format_anomalous_ce_warning",
    "normalize_ce_series",
    "resolve_electrode_area",
    "segment_polarity_half_cycles",
]
