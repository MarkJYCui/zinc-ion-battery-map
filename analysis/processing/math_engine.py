"""
Mathematical signal processing engine for battery characterization.
Computes numerical capacity integration Q = ∫I dt, differential capacity dQ/dV,
and smoothing filters using pure NumPy.

Portions of this code are adapted from:
- ampworks: BSD 3-Clause License, Copyright (c) 2025, Alliance for Energy Innovation, LLC
  (See third_party_licenses/ampworks_LICENSE.txt)
- cellpy: MIT License, Copyright (c) 2016-2026 cellpy developers
  (See third_party_licenses/cellpy_LICENSE.txt)
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np


def _differentiate_with_safe_dv(
    v_smooth: np.ndarray[Any, Any],
    q_smooth: np.ndarray[Any, Any],
    min_delta_v: float,
) -> np.ndarray[Any, Any]:
    """Compute directional `dQ/dV` with zero-division clamping (`|dv| >= min_delta_v`)."""
    dv = np.gradient(v_smooth)
    dq = np.gradient(q_smooth)
    safe_dv = np.where(
        np.abs(dv) < min_delta_v,
        np.where(dv >= 0.0, min_delta_v, -min_delta_v),
        dv,
    )
    return np.asarray(dq / safe_dv, dtype=float)


class MathEngine:
    """Numerical processing methods for electrochemical data."""

    @staticmethod
    def calculate_plateau_median_std(values: Sequence[float]) -> Tuple[float, float]:
        """Compute median and standard deviation of plateau voltage points."""
        if not values:
            return 0.0, 0.0
        arr = np.asarray(values, dtype=float)
        finite = arr[np.isfinite(arr)]
        if len(finite) == 0:
            return 0.0, 0.0
        return float(np.median(finite)), float(np.std(finite))

    @staticmethod
    def integrate_capacity(time_s: Sequence[float], current_ma: Sequence[float]) -> Tuple[List[float], float, float]:
        """Integrate current over time via trapezoidal rule to calculate cumulative capacity."""
        if not time_s or not current_ma or len(time_s) != len(current_ma):
            return [], 0.0, 0.0

        t = np.asarray(time_s, dtype=float)
        i = np.asarray(current_ma, dtype=float)

        dt = np.diff(t)
        dt = np.where((~np.isfinite(dt)) | (dt <= 0.0), 0.0, dt)

        avg_i = (i[:-1] + i[1:]) / 2.0
        dq = np.where(np.isfinite(avg_i), avg_i * dt / 3600.0, 0.0)  # mAh

        total_charge = float(np.sum(np.where(dq > 0.0, dq, 0.0)))
        total_discharge = float(np.sum(np.where(dq < 0.0, -dq, 0.0)))
        cum_q = np.insert(np.cumsum(np.abs(dq)), 0, 0.0)
        return [float(x) for x in cum_q], total_charge, total_discharge

    @staticmethod
    def integrate_segment_trapezoid(time_s: Sequence[float], current_ma: Sequence[float]) -> float:
        """
        Numerically integrate |I| dt / 3600 via trapezoidal rule for a segment or step.
        Guards against negative/non-finite dt and zero length while preserving high-frequency dt.
        """
        if len(time_s) < 2 or len(current_ma) < 2:
            return 0.0

        t = np.asarray(time_s, dtype=float)
        i = np.asarray(current_ma, dtype=float)
        dt = np.diff(t)
        dt = np.where((~np.isfinite(dt)) | (dt <= 0.0), 0.0, dt)
        avg_i = (np.abs(i[:-1]) + np.abs(i[1:])) / 2.0
        return float(np.sum(np.where(np.isfinite(avg_i), avg_i * dt / 3600.0, 0.0)))

    @staticmethod
    def unroll_capacity_resets(capacity_series: Sequence[float]) -> List[float]:
        """
        Unroll a capacity column that resets to zero at step/cycle boundaries
        into continuous monotonic throughput (ampworks _ah_wh_throughput algorithm).
        """
        if not capacity_series:
            return []

        arr = np.asarray(capacity_series, dtype=float)
        if len(arr) == 1:
            return [max(0.0, float(arr[0]))]

        pos_diffs = np.maximum(np.diff(arr), 0.0)
        cum = np.insert(np.cumsum(pos_diffs), 0, 0.0)
        return [float(x) for x in cum]

    @classmethod
    def compute_step_capacity_delta(
        cls,
        time_s: Sequence[float],
        current_ma: Sequence[float],
        raw_capacity: Optional[Sequence[float]] = None,
        expected_polarity: Optional[int] = None,
    ) -> Tuple[float, str]:
        """
        Compute true capacity delta ΔQ for a step or half-cycle using first-principles.

        1. If `raw_capacity` is provided, finite, and monotonic non-decreasing (`diffs >= -1e-5`),
           return `(ΔQ, 'delta')`. On step-reset columns where `Q` resets to 0 before the step
           and logs `Q[0] ≈ I * dt > 0` after the first interval, preserve that first interval's
           capacity (`ΔQ = Q_end`) instead of dropping it via `Q_end - Q_start`.
        2. Otherwise fall back to numerical trapezoidal integration `∫ |I| dt / 3600` (`'trapezoidal_integral'`),
           using an adaptive current threshold so micro-cells (`< 5 µA`) are not zeroed out.

        Note: `expected_polarity` is retained for backward call-signature compatibility.
        """
        _ = expected_polarity
        if len(time_s) < 2 or len(current_ma) < 2:
            return 0.0, "insufficient_data"

        t_arr = np.asarray(time_s, dtype=float)
        i_arr = np.asarray(current_ma, dtype=float)
        fin_i = np.abs(i_arr[np.isfinite(i_arr)])
        mean_abs_i = float(np.mean(fin_i)) if len(fin_i) > 0 else 0.0
        if len(fin_i) >= 2:
            sustained_i = float(np.max(np.minimum(fin_i[:-1], fin_i[1:])))
        elif len(fin_i) == 1:
            sustained_i = float(fin_i[0])
        else:
            sustained_i = 0.0
        # Adaptive activity floor: ~5 uA on mA-scale cells, scaling down to 5% of sustained |I|
        # (with a 1 nA hardware floor) so micro-cells (< 5 uA) are preserved while rest stays zero.
        if sustained_i > 1e-6:
            active_thresh_ma = max(1e-6, min(0.005, 0.05 * sustained_i))
        else:
            active_thresh_ma = 0.005
        active_current = mean_abs_i > active_thresh_ma

        if raw_capacity is not None and len(raw_capacity) == len(time_s):
            q_arr = np.asarray(raw_capacity, dtype=float)
            if np.all(np.isfinite(q_arr)):
                diffs = np.diff(q_arr)
                is_monotonic = bool(np.all(diffs >= -1e-5))
                base_delta = float(q_arr[-1] - q_arr[0])
                if is_monotonic and base_delta > 1e-9:
                    pos_diffs = diffs[diffs > 1e-12]
                    step_ref = (
                        max(float(np.median(pos_diffs)), float(pos_diffs[0]))
                        if len(pos_diffs) > 0
                        else base_delta
                    )
                    first_t_zero = math.isfinite(float(t_arr[0])) and float(t_arr[0]) <= 0.0
                    is_step_reset_first = (
                        q_arr[0] > 0.0
                        and q_arr[0] <= 1.5 * step_ref
                        and (len(q_arr) >= 3 or first_t_zero)
                    )
                    delta_q = float(q_arr[-1]) if is_step_reset_first else base_delta
                    ndigits = 6 if delta_q >= 1e-3 else 9
                    return round(delta_q, ndigits), "delta"
                if not active_current:
                    return 0.0, "zero_current"

        return cls.integrate_segment_trapezoid(time_s, current_ma), "trapezoidal_integral"

    @staticmethod
    def smooth_signal(y: Union[Sequence[float], np.ndarray[Any, Any]], window_size: int = 5) -> np.ndarray[Any, Any]:
        """Apply zero-phase centered moving average smoothing filter (handles even windows cleanly)."""
        arr = np.asarray(y, dtype=float)
        if len(arr) == 0 or window_size <= 1:
            return arr.copy()

        if window_size % 2 == 0:
            kernel = np.ones(window_size + 1, dtype=float)
            kernel[0] = 0.5
            kernel[-1] = 0.5
            kernel /= float(window_size)
            pad_size = window_size // 2
        else:
            kernel = np.ones(window_size, dtype=float) / float(window_size)
            pad_size = window_size // 2

        padded = np.pad(arr, pad_size, mode="edge")
        smoothed = np.convolve(padded, kernel, mode="valid")
        return np.asarray(smoothed[: len(arr)], dtype=float)

    @classmethod
    def savitzky_golay_filter(
        cls,
        y: Union[Sequence[float], np.ndarray[Any, Any]],
        window_length: int = 15,
        polyorder: int = 3,
        deriv: int = 0,
        delta: float = 1.0,
    ) -> np.ndarray[Any, Any]:
        """
        Pure NumPy Savitzky-Golay 1D filtering with true odd-reflection boundary padding.
        Fits local polynomials of degree `polyorder` via linear least squares.
        """
        if deriv < 0:
            raise ValueError(f"deriv must be non-negative, got {deriv}")
        if polyorder < 0:
            raise ValueError(f"polyorder must be non-negative, got {polyorder}")
        if deriv > polyorder:
            raise ValueError(f"deriv ({deriv}) must be <= polyorder ({polyorder})")
        if not math.isfinite(delta) or delta == 0.0:
            raise ValueError(f"delta must be a non-zero finite float, got {delta!r}")

        arr = np.asarray(y, dtype=float)
        if len(arr) < 3:
            return arr.copy() if deriv == 0 else np.zeros_like(arr)

        if window_length < 3:
            window_length = 3
        if window_length % 2 == 0:
            window_length += 1
        if window_length > len(arr):
            window_length = len(arr) if len(arr) % 2 != 0 else len(arr) - 1
        if window_length <= polyorder:
            polyorder = max(0, window_length - 1)
        if window_length < 3:
            return arr.copy() if deriv == 0 else np.zeros_like(arr)
        if deriv > polyorder:
            return np.zeros_like(arr)

        m = (window_length - 1) // 2
        x = np.arange(-m, m + 1, dtype=float)
        a_mat = x[:, None] ** np.arange(polyorder + 1)
        pinv = np.linalg.pinv(a_mat)
        weights = (pinv[deriv] * math.factorial(deriv)) / (delta**deriv)

        pad_left = 2.0 * arr[0] - arr[1 : m + 1][::-1] if len(arr) > m else np.full(m, arr[0])
        pad_right = 2.0 * arr[-1] - arr[-m - 1 : -1][::-1] if len(arr) > m else np.full(m, arr[-1])
        padded = np.concatenate([pad_left, arr, pad_right])
        return np.asarray(np.convolve(padded, weights[::-1], mode="valid"), dtype=float)

    @staticmethod
    def segment_half_cycle_bounds(
        current_ma: Sequence[float],
        step_index: Optional[Sequence[int]] = None,
        cycle_number: Optional[Sequence[int]] = None,
        current_threshold_ma: float = 0.005,
    ) -> Tuple[np.ndarray[Any, Any], List[int]]:
        """
        Segment half-cycle boundaries by current polarity, `step_index`, and `cycle_number`.
        Returns `(polarity_array, boundary_indices)` reusable across dQ/dV and visualization.
        """
        n = len(current_ma)
        i_arr = np.asarray(current_ma, dtype=float)
        pol = np.where(i_arr > current_threshold_ma, 1, np.where(i_arr < -current_threshold_ma, -1, 0))
        if n < 2:
            return pol, [0, n]

        boundary_mask = pol[:-1] != pol[1:]
        if step_index is not None and len(step_index) == n:
            s_arr = np.asarray(step_index)
            boundary_mask = boundary_mask | (s_arr[:-1] != s_arr[1:])
        if cycle_number is not None and len(cycle_number) == n:
            c_arr = np.asarray(cycle_number)
            boundary_mask = boundary_mask | (c_arr[:-1] != c_arr[1:])

        transitions = np.where(boundary_mask)[0]
        return pol, [0] + (transitions + 1).tolist() + [n]

    @classmethod
    def _differentiate_half_cycle_segment(
        cls,
        v_seg: np.ndarray[Any, Any],
        q_seg: np.ndarray[Any, Any],
        window_length: int,
        polyorder: int,
        min_delta_v: float,
    ) -> Optional[np.ndarray[Any, Any]]:
        seg_len = len(v_seg)
        if not (np.all(np.isfinite(v_seg)) and np.all(np.isfinite(q_seg))):
            return None
        if float(np.ptp(v_seg)) < min_delta_v:
            return None

        seg_win = min(window_length, seg_len if seg_len % 2 != 0 else seg_len - 1)
        if seg_win < 3:
            return None
        seg_poly = min(polyorder, seg_win - 1)

        dv_steps = np.diff(v_seg)
        sig_steps = dv_steps[np.abs(dv_steps) > min_delta_v * 0.1]
        net_dv = float(v_seg[-1] - v_seg[0])
        mono_ratio = 0.0
        if len(sig_steps) > 0:
            pos_frac = float(np.sum(sig_steps > 0.0)) / len(sig_steps)
            mono_ratio = max(pos_frac, 1.0 - pos_frac)

        if abs(net_dv) >= 5.0 * min_delta_v and mono_ratio >= 0.70:
            order = np.argsort(v_seg)
            v_unique, inv = np.unique(v_seg[order], return_inverse=True)
            if len(v_unique) >= 5:
                q_unique = np.bincount(inv, weights=q_seg[order]) / np.bincount(inv)
                v_min_u, v_max_u = float(v_unique[0]), float(v_unique[-1])
                dv_grid = (v_max_u - v_min_u) / float(seg_len - 1)
                if dv_grid >= 1e-6:
                    v_grid = np.linspace(v_min_u, v_max_u, seg_len)
                    q_grid = np.interp(v_grid, v_unique, q_unique)
                    deriv_poly = max(1, seg_poly)
                    if seg_win <= deriv_poly:
                        deriv_poly = max(1, seg_win - 1)
                    dq_dv_grid = cls.savitzky_golay_filter(
                        q_grid,
                        window_length=seg_win,
                        polyorder=deriv_poly,
                        deriv=1,
                        delta=dv_grid,
                    )
                    return np.asarray(np.interp(v_seg, v_grid, dq_dv_grid), dtype=float)

        return np.asarray(
            cls.compute_dq_dv_savgol(
                voltage_v=v_seg.tolist(),
                capacity_mah=q_seg.tolist(),
                window_length=seg_win,
                polyorder=seg_poly,
                min_delta_v=min_delta_v,
            ),
            dtype=float,
        )

    @classmethod
    def compute_per_half_cycle_dq_dv(
        cls,
        voltage_v: Sequence[float],
        capacity_mah: Sequence[float],
        current_ma: Sequence[float],
        step_index: Optional[Sequence[int]] = None,
        cycle_number: Optional[Sequence[int]] = None,
        current_threshold_ma: float = 0.005,
        window_length: int = 15,
        polyorder: int = 3,
        min_delta_v: float = 0.001,
    ) -> List[float]:
        """Compute clean per-half-cycle differential capacity dQ/dV across multi-cycle data."""
        n = len(voltage_v)
        if n < 3 or len(capacity_mah) != n or len(current_ma) != n:
            return [0.0] * n

        v_arr = np.asarray(voltage_v, dtype=float)
        q_arr = np.asarray(capacity_mah, dtype=float)
        pol, seg_bounds = cls.segment_half_cycle_bounds(
            current_ma, step_index=step_index, cycle_number=cycle_number, current_threshold_ma=current_threshold_ma
        )
        dq_dv_out = np.zeros(n, dtype=float)

        for start, end in zip(seg_bounds[:-1], seg_bounds[1:]):
            seg_len = end - start
            if seg_len < 5 or int(pol[start + seg_len // 2]) == 0:
                continue
            seg_res = cls._differentiate_half_cycle_segment(
                v_arr[start:end],
                q_arr[start:end] - q_arr[start],
                window_length=window_length,
                polyorder=polyorder,
                min_delta_v=min_delta_v,
            )
            if seg_res is not None:
                dq_dv_out[start:end] = np.where(np.isfinite(seg_res), seg_res, 0.0)

        return [float(x) for x in dq_dv_out]

    @classmethod
    def compute_dq_dv_savgol(
        cls,
        voltage_v: Sequence[float],
        capacity_mah: Sequence[float],
        window_length: int = 15,
        polyorder: int = 3,
        min_delta_v: float = 0.001,
    ) -> List[float]:
        """Calculate differential capacity dQ/dV with Savitzky-Golay pre- and post-smoothing."""
        if len(voltage_v) < 3 or len(voltage_v) != len(capacity_mah):
            return [0.0] * len(voltage_v)

        v_smooth = cls.savitzky_golay_filter(voltage_v, window_length=window_length, polyorder=polyorder)
        q_smooth = cls.savitzky_golay_filter(capacity_mah, window_length=window_length, polyorder=polyorder)
        raw_dq_dv = _differentiate_with_safe_dv(v_smooth, q_smooth, min_delta_v)
        dq_dv_smooth = cls.savitzky_golay_filter(raw_dq_dv, window_length=window_length, polyorder=polyorder)
        return [float(x) for x in dq_dv_smooth]

    @classmethod
    def compute_dq_dv(
        cls,
        voltage_v: Sequence[float],
        capacity_mah: Sequence[float],
        window_size: int = 5,
        min_delta_v: float = 0.001,
        filter_type: str = "moving_average",
        polyorder: int = 3,
        window_length: Optional[int] = None,
    ) -> List[float]:
        """Calculate differential capacity dQ/dV with noise suppression and smoothing."""
        effective_window = window_length if window_length is not None else window_size
        if filter_type.lower() in ("savgol", "savitzky_golay"):
            return cls.compute_dq_dv_savgol(
                voltage_v=voltage_v,
                capacity_mah=capacity_mah,
                window_length=effective_window,
                polyorder=polyorder,
                min_delta_v=min_delta_v,
            )

        if len(voltage_v) < 3 or len(voltage_v) != len(capacity_mah):
            return [0.0] * len(voltage_v)

        v_smooth = cls.smooth_signal(voltage_v, window_size=window_size)
        q_smooth = cls.smooth_signal(capacity_mah, window_size=window_size)
        dq_dv = _differentiate_with_safe_dv(v_smooth, q_smooth, min_delta_v)
        dq_dv_smoothed = cls.smooth_signal(dq_dv, window_size=window_size)
        return [float(x) for x in dq_dv_smoothed]
