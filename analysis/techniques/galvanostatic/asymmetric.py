"""Zn||Cu / Zn||Ti asymmetric half-cell Coulombic Efficiency & nucleation analyzer."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from analysis.processing.math_engine import MathEngine
from analysis.techniques.galvanostatic.common import (
    compute_current_threshold,
    format_anomalous_ce_warning,
    resolve_electrode_area,
    segment_polarity_half_cycles,
)
from models import (
    AsymmetricHalfCellAnalysis,
    AsymmetricHalfCellCycleMetric,
    NormalizedElectrochemicalData,
)


def _compute_segment_delta_q(
    data: NormalizedElectrochemicalData,
    t_arr: np.ndarray[Any, Any],
    i_arr: np.ndarray[Any, Any],
    areal_q: np.ndarray[Any, Any],
    area: float,
    start: int,
    end: int,
    pol: int,
) -> float:
    """
    Compute contiguous step areal capacity delta (mAh/cm²) for a plating or stripping segment:
    1. Polarity-matched raw discharge/charge capacity.
    2. Alternate raw capacity column (for inverted cycler labels).
    3. Normalized `areal_capacity_mah_cm2`.
    4. Numerical trapezoidal integration `∫ |I| dt / 3600 / area`.
    """
    t_seg = t_arr[start:end].tolist()
    i_seg = i_arr[start:end].tolist()

    primary_raw = data.capacity_discharge_mah if pol == -1 else data.capacity_charge_mah
    alt_raw = data.capacity_charge_mah if pol == -1 else data.capacity_discharge_mah

    for raw_col in (primary_raw, alt_raw):
        if raw_col is not None and len(raw_col) == len(t_arr):
            val, method = MathEngine.compute_step_capacity_delta(
                time_s=t_seg,
                current_ma=i_seg,
                raw_capacity=raw_col[start:end],
            )
            if method == "delta":
                return val / area

    if len(areal_q) == len(t_arr):
        val, method = MathEngine.compute_step_capacity_delta(
            time_s=t_seg,
            current_ma=i_seg,
            raw_capacity=areal_q[start:end].tolist(),
        )
        if method == "delta":
            return val

    val, _ = MathEngine.compute_step_capacity_delta(
        time_s=t_seg,
        current_ma=i_seg,
        raw_capacity=None,
    )
    return val / area


def _compute_plating_overpotentials(
    plate_v: np.ndarray[Any, Any],
    plating_polarity: int,
) -> Optional[Tuple[float, float]]:
    """Return `(nucleation_overpotential_mv, plateau_overpotential_mv)` for a plating half-cycle."""
    span = len(plate_v)
    early_v = plate_v[: max(3, span // 4)]
    mid_start = span // 4
    mid_end = max(mid_start + 1, 3 * span // 4)
    mid_v = plate_v[mid_start:mid_end]

    early_fin = early_v[np.isfinite(early_v)]
    mid_fin = mid_v[np.isfinite(mid_v)]
    if len(early_fin) == 0 or len(mid_fin) == 0:
        return None

    v_plateau = float(np.median(mid_fin))
    if plating_polarity == -1:
        # Standard cathodic plating: nucleation dip is MORE NEGATIVE than growth plateau
        nucleation_mv = max(0.0, (v_plateau - float(np.min(early_fin))) * 1000.0)
    else:
        # Inverted-lead plating: nucleation overshoot is MORE POSITIVE than growth plateau
        nucleation_mv = max(0.0, (float(np.max(early_fin)) - v_plateau) * 1000.0)
    return nucleation_mv, abs(v_plateau) * 1000.0


class AsymmetricCellAnalyzer:
    """Evaluates zinc plating/stripping Coulombic Efficiency (CE) on foreign substrate (Cu, Ti)."""

    def __init__(self, plating_polarity: int = -1) -> None:
        if plating_polarity not in (-1, 1):
            raise ValueError(f"plating_polarity must be -1 or +1, got {plating_polarity!r}")
        self.plating_polarity = int(plating_polarity)
        self.stripping_polarity = -self.plating_polarity

    def analyze(self, data: NormalizedElectrochemicalData) -> AsymmetricHalfCellAnalysis:
        v_arr = np.asarray(data.voltage_v, dtype=float)
        i_arr = np.asarray(data.current_ma, dtype=float)
        t_arr = np.asarray(data.time_s, dtype=float)
        areal_q = np.asarray(data.areal_capacity_mah_cm2, dtype=float)

        area = resolve_electrode_area(data, strict=True)

        if len(v_arr) < 2 or len(i_arr) != len(v_arr):
            return AsymmetricHalfCellAnalysis(
                total_cycles=0,
                average_ce_percent=0.0,
                final_ce_percent=0.0,
                cumulative_capacity_mah_cm2=0.0,
                mean_nucleation_overpotential_mv=0.0,
                cycle_metrics=[],
            )

        i_thresh = compute_current_threshold(i_arr)
        half_cycles = segment_polarity_half_cycles(i_arr, i_thresh)

        metrics: List[AsymmetricHalfCellCycleMetric] = []
        anomalous_ce_cycles: List[int] = []
        cycle_idx = 1
        i_half = 0

        while i_half < len(half_cycles) - 1:
            pol1, start1, end1 = half_cycles[i_half]
            pol2, start2, end2 = half_cycles[i_half + 1]

            if pol1 != self.plating_polarity or pol2 != self.stripping_polarity:
                i_half += 1
                continue

            overpots = _compute_plating_overpotentials(v_arr[start1:end1], self.plating_polarity)
            if overpots is None:
                i_half += 2
                continue
            nucleation_mv, plateau_mv = overpots

            q_plate = _compute_segment_delta_q(
                data, t_arr, i_arr, areal_q, area, start1, end1, self.plating_polarity
            )
            q_strip = _compute_segment_delta_q(
                data, t_arr, i_arr, areal_q, area, start2, end2, self.stripping_polarity
            )

            ce_percent = max(0.0, (q_strip / q_plate * 100.0)) if q_plate > 0.0 else 0.0
            ce_rounded = round(ce_percent, 2)
            if ce_rounded > 100.0:
                anomalous_ce_cycles.append(cycle_idx)

            metrics.append(
                AsymmetricHalfCellCycleMetric(
                    cycle_number=cycle_idx,
                    plating_capacity_mah_cm2=round(q_plate, 4),
                    stripping_capacity_mah_cm2=round(q_strip, 4),
                    coulombic_efficiency_percent=ce_rounded,
                    nucleation_overpotential_mv=round(nucleation_mv, 2),
                    plateau_overpotential_mv=round(plateau_mv, 2),
                )
            )
            cycle_idx += 1
            i_half += 2

        warnings: List[str] = []
        anomalous_ce_detected = len(anomalous_ce_cycles) > 0
        if anomalous_ce_detected:
            max_ce = max(m.coulombic_efficiency_percent for m in metrics)
            warnings.append(
                format_anomalous_ce_warning(
                    anomalous_ce_cycles,
                    max_ce=max_ce,
                    detail="check substrate corrosion, parasitic side reactions, or inverted cycler lead polarity.",
                )
            )

        avg_ce = float(np.mean([m.coulombic_efficiency_percent for m in metrics])) if metrics else 0.0
        final_ce = metrics[-1].coulombic_efficiency_percent if metrics else 0.0
        cum_cap = float(np.sum([m.plating_capacity_mah_cm2 for m in metrics])) if metrics else 0.0
        mean_nuc = float(np.mean([m.nucleation_overpotential_mv for m in metrics])) if metrics else 0.0

        return AsymmetricHalfCellAnalysis(
            total_cycles=len(metrics),
            average_ce_percent=round(avg_ce, 2),
            final_ce_percent=round(final_ce, 2),
            cumulative_capacity_mah_cm2=round(cum_cap, 4),
            mean_nucleation_overpotential_mv=round(mean_nuc, 2),
            cycle_metrics=metrics,
            anomalous_ce_detected=anomalous_ce_detected,
            warnings=warnings,
        )


__all__ = ["AsymmetricCellAnalyzer"]
