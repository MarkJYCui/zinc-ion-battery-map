"""
Smart Rest-Period Auto-Detection and Trimming for Battery Cycler Ingestion.
Automatically detects and removes leading Open Circuit Voltage (OCV) rest steps
and re-zeros time to begin precisely at the initiation of galvanostatic cycling.
"""

import logging
import math
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

from models import CyclerRawData

logger = logging.getLogger(__name__)


def compute_adaptive_current_threshold(
    current_ma: Union[Sequence[float], np.ndarray[Any, Any]],
    default_ma: float = 0.005,
    rel_fraction: float = 0.05,
    active_rel_fraction: float = 0.005,
) -> float:
    """
    Compute an adaptive rest/active current threshold (mA).

    - Scales up as `max(default_ma, active_rel_fraction * p95_active_I)` on high-current
      tests so µA-level ADC leakage during OCV rest (e.g. 10 µA on a 5 mA test) is
      classified as rest rather than active cycling.
    - Bounds from above by `rel_fraction * p95_active_I` for micro-cells (< 0.1 mA)
      so low-current cycling is preserved.
    - Uses adjacent-pair minima (`min(|I[k]|, |I[k+1]|)`) so isolated 1-sample relay
      or ADC spikes cannot distort the estimated active current scale.
    """
    arr = np.asarray(current_ma, dtype=float)
    fin_abs = np.abs(arr[np.isfinite(arr)])
    if len(fin_abs) == 0:
        return float(default_ma)

    max_abs_i = float(np.max(fin_abs))
    if max_abs_i <= 1e-4:
        return float(default_ma)

    if len(fin_abs) >= 2:
        pair_min = np.minimum(fin_abs[:-1], fin_abs[1:])
        sustained_max = float(np.max(pair_min))
    else:
        pair_min = fin_abs
        sustained_max = max_abs_i

    if sustained_max > 1e-4:
        active_band = pair_min[pair_min >= rel_fraction * sustained_max]
        ref_i = float(np.percentile(active_band, 95)) if len(active_band) > 0 else sustained_max
    else:
        active_band = fin_abs[fin_abs >= rel_fraction * max_abs_i]
        ref_i = float(np.percentile(active_band, 95)) if len(active_band) > 0 else max_abs_i

    if ref_i <= 1e-4:
        return float(default_ma)

    scaled = max(float(default_ma), float(active_rel_fraction) * ref_i)
    return float(min(scaled, float(rel_fraction) * ref_i))


def _find_first_sustained_active_idx(
    time_s: Sequence[float],
    current_ma: Sequence[float],
    threshold_ma: float,
    required_run: int,
) -> Optional[int]:
    """Return the starting index of the first contiguous run of `required_run` finite active samples."""
    req = max(1, int(required_run))
    run_len = 0
    run_start = 0
    for idx, (t_val, curr_val) in enumerate(zip(time_s, current_ma)):
        t_f = float(t_val)
        c_f = float(curr_val)
        if math.isfinite(t_f) and math.isfinite(c_f) and abs(c_f) > threshold_ma:
            if run_len == 0:
                run_start = idx
            run_len += 1
            if run_len >= req:
                return run_start
        else:
            run_len = 0
    return None


class RestDetector:
    """Detects initial OCV rest period and trims leading non-cycling data."""

    @staticmethod
    def compute_adaptive_threshold(
        current_ma: Union[Sequence[float], np.ndarray[Any, Any]],
        default_ma: float = 0.005,
        rel_fraction: float = 0.05,
        active_rel_fraction: float = 0.005,
    ) -> float:
        """Compute adaptive rest current threshold (mA) for a cycler current trace."""
        return compute_adaptive_current_threshold(
            current_ma,
            default_ma=default_ma,
            rel_fraction=rel_fraction,
            active_rel_fraction=active_rel_fraction,
        )

    @staticmethod
    def detect_rest_steps(
        current_ma: Sequence[float],
        current_threshold_ma: Optional[float] = None,
    ) -> list[bool]:
        """Classify each point as rest or cycling based on finite current magnitude."""
        thresh = (
            compute_adaptive_current_threshold(current_ma)
            if current_threshold_ma is None
            else float(current_threshold_ma)
        )
        return [
            (not math.isfinite(float(c))) or abs(float(c)) <= thresh
            for c in current_ma
        ]

    @staticmethod
    def trim_initial_rest(
        raw_data: CyclerRawData,
        current_threshold_ma: Optional[float] = None,
        drop_rest_min: Optional[float] = None,
        min_active_run: int = 3,
    ) -> Tuple[CyclerRawData, float]:
        """
        Identify initial rest period and return trimmed CyclerRawData with time zeroed.

        Semantics for `drop_rest_min`:
        - `None`: auto-detect leading rest where `|I| <= threshold` (using adaptive scaling
          when `current_threshold_ma is None`) and require a sustained run of consecutive
          finite active samples (`>= 2-3`) so 1-sample relay spikes do not defeat trimming.
        - `<= 0`: explicitly disable rest trimming and return `raw_data` unchanged.
        - `> 0`: trim points whose elapsed time `t - t0 < drop_rest_min * 60`;
          if `drop_rest_min` exceeds total duration, preserve data and attach a warning.
        """
        n_points = len(raw_data.time_s)
        if n_points == 0:
            return raw_data, 0.0

        # Explicit 0 (or negative) disables rest trimming
        if drop_rest_min is not None and drop_rest_min <= 0:
            return raw_data, 0.0

        t0 = float(raw_data.time_s[0])
        cutoff_idx: Optional[int] = None

        if drop_rest_min is not None and drop_rest_min > 0:
            cutoff_seconds = float(drop_rest_min) * 60.0
            for idx, t in enumerate(raw_data.time_s):
                if (float(t) - t0) >= cutoff_seconds:
                    cutoff_idx = idx
                    break
            if cutoff_idx is None:
                duration_s = max(0.0, float(raw_data.time_s[-1]) - t0)
                warning_msg = (
                    f"Requested drop_rest_min={drop_rest_min:g} min ({cutoff_seconds:.1f} s) "
                    f"exceeds total test duration ({duration_s:.1f} s); no points were trimmed."
                )
                logger.warning(warning_msg)
                warned_meta = dict(raw_data.metadata)
                warned_meta["rest_trim_warning"] = warning_msg
                warned_data = raw_data.model_copy(update={"metadata": warned_meta})
                return warned_data, 0.0
        else:
            thresh = (
                compute_adaptive_current_threshold(raw_data.current_ma)
                if current_threshold_ma is None
                else float(current_threshold_ma)
            )
            req = max(1, int(min_active_run))
            cutoff_idx = _find_first_sustained_active_idx(
                raw_data.time_s, raw_data.current_ma, thresh, req
            )
            if cutoff_idx is None and req > 2:
                # Fallback for compact 2-point active steps while still rejecting 1-pt relay spikes
                cutoff_idx = _find_first_sustained_active_idx(
                    raw_data.time_s, raw_data.current_ma, thresh, 2
                )
            if cutoff_idx is None:
                cutoff_idx = 0

        if cutoff_idx == 0:
            return raw_data, 0.0

        t_cut = float(raw_data.time_s[cutoff_idx])
        trimmed_seconds = max(0.0, t_cut - t0)
        zeroed_time = [float(t) - t_cut for t in raw_data.time_s[cutoff_idx:]]

        metadata = dict(raw_data.metadata)
        metadata["trimmed_rest_seconds"] = trimmed_seconds
        metadata["trimmed_points_count"] = cutoff_idx

        trimmed_data = CyclerRawData(
            time_s=zeroed_time,
            voltage_v=raw_data.voltage_v[cutoff_idx:],
            current_ma=raw_data.current_ma[cutoff_idx:],
            step_index=raw_data.step_index[cutoff_idx:] if raw_data.step_index is not None else None,
            cycle_number=raw_data.cycle_number[cutoff_idx:] if raw_data.cycle_number is not None else None,
            capacity_charge_mah=(
                raw_data.capacity_charge_mah[cutoff_idx:]
                if raw_data.capacity_charge_mah is not None
                else None
            ),
            capacity_discharge_mah=(
                raw_data.capacity_discharge_mah[cutoff_idx:]
                if raw_data.capacity_discharge_mah is not None
                else None
            ),
            coulombic_efficiency=(
                raw_data.coulombic_efficiency[cutoff_idx:]
                if raw_data.coulombic_efficiency is not None
                else None
            ),
            frequency_hz=raw_data.frequency_hz[cutoff_idx:] if raw_data.frequency_hz is not None else None,
            z_real_ohm=raw_data.z_real_ohm[cutoff_idx:] if raw_data.z_real_ohm is not None else None,
            z_imag_ohm=raw_data.z_imag_ohm[cutoff_idx:] if raw_data.z_imag_ohm is not None else None,
            metadata=metadata,
        )

        return trimmed_data, trimmed_seconds
