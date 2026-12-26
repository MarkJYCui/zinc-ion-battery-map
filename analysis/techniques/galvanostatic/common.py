"""Shared galvanostatic analysis primitives for symmetric, asymmetric, and full-cell ZIBs."""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from analysis.processing.rest_detector import compute_adaptive_current_threshold
from models import NormalizedElectrochemicalData

DEFAULT_ELECTRODE_AREA_CM2: float = 1.13097


def compute_current_threshold(
    i_arr: np.ndarray[Any, Any],
    default_ma: float = 0.005,
    rel_fraction: float = 0.05,
    active_rel_fraction: float = 0.005,
) -> float:
    """
    Compute adaptive non-zero current threshold (mA).
    Scales as `min(max(default_ma, active_rel_fraction * p95_active_I), rel_fraction * p95_active_I)`
    so high-current ADC leakage during rest is ignored while micro-cell currents are preserved.
    """
    return compute_adaptive_current_threshold(
        i_arr,
        default_ma=default_ma,
        rel_fraction=rel_fraction,
        active_rel_fraction=active_rel_fraction,
    )


def segment_polarity_half_cycles(
    i_arr: np.ndarray[Any, Any],
    i_thresh: float,
) -> List[Tuple[int, int, int]]:
    """
    Segment a current trace into contiguous non-zero polarity half-cycles.
    Coalesces isolated 1-sample `I=0`/NaN dropouts sandwiched between identical polarities
    so single-sample cycler glitches do not fragment a half-cycle.
    Returns list of `(polarity, start_idx, end_idx_exclusive)` where polarity is `+1` or `-1`.
    """
    n = len(i_arr)
    if n < 2:
        return []

    polarity = np.where(
        np.isfinite(i_arr) & (i_arr > i_thresh),
        1,
        np.where(np.isfinite(i_arr) & (i_arr < -i_thresh), -1, 0),
    )
    if n >= 3:
        single_gap = (polarity[1:-1] == 0) & (polarity[:-2] != 0) & (polarity[:-2] == polarity[2:])
        if np.any(single_gap):
            polarity = polarity.copy()
            polarity[1:-1] = np.where(single_gap, polarity[:-2], polarity[1:-1])

    transitions = np.where(polarity[:-1] != polarity[1:])[0]
    bounds = [0] + (transitions + 1).tolist() + [n]

    half_cycles: List[Tuple[int, int, int]] = []
    for s_start, s_end in zip(bounds[:-1], bounds[1:]):
        if s_end - s_start < 2:
            continue
        seg_pol = int(polarity[s_start + (s_end - s_start) // 2])
        if seg_pol != 0:
            half_cycles.append((seg_pol, int(s_start), int(s_end)))
    return half_cycles


def resolve_electrode_area(
    data: NormalizedElectrochemicalData,
    default_area_cm2: float = DEFAULT_ELECTRODE_AREA_CM2,
    *,
    strict: bool = True,
) -> float:
    """
    Resolve positive electrode geometric area (cm²) consistently across galvanostatic analyzers.
    Checks `metadata["area_cm2"]` first, falls back to `capacity_mah / areal_capacity_mah_cm2`,
    and defaults to `default_area_cm2`.
    """
    if "area_cm2" in data.metadata and data.metadata["area_cm2"] is not None:
        raw = data.metadata["area_cm2"]
        try:
            cand_area = float(raw)
        except (TypeError, ValueError):
            cand_area = float("nan")
        else:
            if math.isfinite(cand_area) and cand_area > 0.0:
                return cand_area
            if strict:
                raise ValueError(f"Electrode area_cm2 must be positive, got {cand_area!r}")

    if (
        len(data.capacity_mah) > 0
        and len(data.areal_capacity_mah_cm2) > 0
        and data.areal_capacity_mah_cm2[-1] > 1e-6
        and data.capacity_mah[-1] > 1e-6
    ):
        ratio = float(data.capacity_mah[-1] / data.areal_capacity_mah_cm2[-1])
        if math.isfinite(ratio) and ratio > 0.0:
            return ratio

    return float(default_area_cm2)


def normalize_ce_series(
    raw_ces: Sequence[Any],
    cycle_numbers: Optional[Sequence[int]] = None,
    *,
    fractional_median_threshold: float = 1.5,
    fractional_point_threshold: float = 1.05,
) -> Tuple[List[Optional[float]], List[int]]:
    """
    Normalize a raw CE sequence to percentage units (0..100+%), scaling fractional inputs
    (e.g. `0.992 -> 99.2`) strictly when the series median indicates fractional representation,
    preserving low percentage failure cycles (e.g. `0.8%`, `1.02%`) without 100x inflation,
    preserving `None` for missing/non-finite entries, and returning
    `(normalized_ces, anomalous_cycle_numbers_gt_100)`.

    Note: `fractional_point_threshold` is retained for backward call-signature compatibility.
    """
    _ = fractional_point_threshold
    finite_raw: List[float] = []
    for c in raw_ces:
        if c is None:
            continue
        try:
            cf = float(c)
        except (TypeError, ValueError):
            continue
        if math.isfinite(cf) and cf > 0.0:
            finite_raw.append(cf)

    is_fractional = bool(finite_raw) and float(np.median(finite_raw)) <= fractional_median_threshold
    normalized: List[Optional[float]] = []
    anomalous_cycles: List[int] = []

    for idx, c in enumerate(raw_ces):
        if c is None:
            normalized.append(None)
            continue
        try:
            c_val = float(c)
        except (TypeError, ValueError):
            normalized.append(None)
            continue
        if not math.isfinite(c_val):
            normalized.append(None)
            continue
        if is_fractional:
            c_val *= 100.0
        c_rounded = round(max(0.0, c_val), 2)
        if c_rounded > 100.0:
            cyc_label = cycle_numbers[idx] if (cycle_numbers is not None and idx < len(cycle_numbers)) else idx + 1
            anomalous_cycles.append(int(cyc_label))
        normalized.append(c_rounded)

    return normalized, anomalous_cycles


def format_anomalous_ce_warning(
    anomalous_cycles: Sequence[int],
    max_ce: Optional[float] = None,
    *,
    detail: str = "",
) -> str:
    """Build a consistent diagnostic warning message for cycles with CE > 100%."""
    count = len(anomalous_cycles)
    first_cyc = anomalous_cycles[0]
    if max_ce is not None:
        base = (
            f"Anomalous CE > 100% detected on {count} cycle(s) "
            f"(max {max_ce:.2f}%, first at Cycle {first_cyc})"
        )
    else:
        base = f"Anomalous CE > 100% detected on {count} cycle(s) (first at Cycle {first_cyc})"
    return f"{base}: {detail}" if detail else f"{base}."


def _split_contiguous_runs(indices: np.ndarray[Any, Any]) -> List[np.ndarray[Any, Any]]:
    """Split a sorted 1D array of integer sample indices into contiguous index runs."""
    if len(indices) == 0:
        return []
    breaks = np.where(np.diff(indices) != 1)[0] + 1
    return [run for run in np.split(indices, breaks) if len(run) > 0]


def _integrate_energy_segments(
    v_arr: np.ndarray[Any, Any],
    i_arr: np.ndarray[Any, Any],
    t_arr: np.ndarray[Any, Any],
    runs: Sequence[np.ndarray[Any, Any]],
) -> float:
    """Integrate V * |I| dt strictly within contiguous same-polarity segments (no rest-gap bridging)."""
    total_e = 0.0
    for run in runs:
        if len(run) < 2:
            continue
        t_seg = t_arr[run]
        v_seg = v_arr[run]
        i_abs = np.abs(i_arr[run])
        dt = np.diff(t_seg)
        p = v_seg * i_abs
        avg_p = 0.5 * (p[:-1] + p[1:])
        valid = np.isfinite(dt) & (dt > 0.0) & np.isfinite(avg_p)
        if np.any(valid):
            total_e += float(np.sum(avg_p[valid] * dt[valid]))
    return total_e


def _infer_cycles_from_polarity(
    i_arr: np.ndarray[Any, Any],
    i_thresh: float = 0.005,
) -> np.ndarray[Any, Any]:
    """Infer 1-based cycle numbers from current polarity transitions when cycle_number is absent."""
    n = len(i_arr)
    cycles = np.ones(n, dtype=int)
    if n == 0:
        return cycles

    pol = np.where(
        np.isfinite(i_arr) & (i_arr > i_thresh),
        1,
        np.where(np.isfinite(i_arr) & (i_arr < -i_thresh), -1, 0),
    )
    non_zero = np.where(pol != 0)[0]
    if len(non_zero) == 0:
        return cycles

    first_pol = int(pol[non_zero[0]])
    curr_cyc = 1
    seen_opposite = False

    for idx in range(n):
        p = int(pol[idx])
        if p == -first_pol:
            seen_opposite = True
        elif p == first_pol and seen_opposite:
            curr_cyc += 1
            seen_opposite = False
        cycles[idx] = curr_cyc

    return cycles


__all__ = [
    "DEFAULT_ELECTRODE_AREA_CM2",
    "_infer_cycles_from_polarity",
    "_integrate_energy_segments",
    "_split_contiguous_runs",
    "compute_current_threshold",
    "format_anomalous_ce_warning",
    "normalize_ce_series",
    "resolve_electrode_area",
    "segment_polarity_half_cycles",
]
