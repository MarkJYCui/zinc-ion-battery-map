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

import math
from typing import List, Tuple, Optional, Union
import numpy as np


class MathEngine:
    """Numerical processing methods for electrochemical data."""

    @staticmethod
    def calculate_plateau_median_std(values: List[float]) -> Tuple[float, float]:
        """Compute median and standard deviation of plateau voltage points."""
        if not values:
            return 0.0, 0.0
        arr = np.asarray(values, dtype=float)
        finite = arr[np.isfinite(arr)]
        if len(finite) == 0:
            return 0.0, 0.0
        return float(np.median(finite)), float(np.std(finite))

    @staticmethod
    def integrate_capacity(time_s: List[float], current_ma: List[float]) -> Tuple[List[float], float, float]:
        """Integrate current over time via trapezoidal rule to calculate cumulative capacity."""
        if not time_s or not current_ma or len(time_s) != len(current_ma):
            return [], 0.0, 0.0

        t = np.asarray(time_s, dtype=float)
        i = np.asarray(current_ma, dtype=float)

        dt = np.diff(t)
        # Guard against negative/non-finite dt while preserving high-frequency (<1e-5 s) sampling
        dt = np.where((~np.isfinite(dt)) | (dt <= 0.0), 0.0, dt)

        avg_i = (i[:-1] + i[1:]) / 2.0
        dq = np.where(np.isfinite(avg_i), avg_i * dt / 3600.0, 0.0)  # mAh

        charge_dq = np.where(dq > 0, dq, 0.0)
        discharge_dq = np.where(dq < 0, -dq, 0.0)

        total_charge = float(np.sum(charge_dq))
        total_discharge = float(np.sum(discharge_dq))

        abs_dq = np.abs(dq)
        cum_q = np.insert(np.cumsum(abs_dq), 0, 0.0)

        return cum_q.tolist(), total_charge, total_discharge

    @staticmethod
    def integrate_segment_trapezoid(time_s: List[float], current_ma: List[float]) -> float:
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
        q_mah = float(np.sum(np.where(np.isfinite(avg_i), avg_i * dt / 3600.0, 0.0)))
        return q_mah

    @staticmethod
    def unroll_capacity_resets(capacity_series: List[float]) -> List[float]:
        """
        Unroll a capacity column that resets to zero at step/cycle boundaries
        into continuous monotonic throughput (ampworks _ah_wh_throughput algorithm).
        Handles both resetting cyclers (Landt/BioLogic) and pre-accumulated cyclers (Arbin).
        """
        if not capacity_series:
            return []

        arr = np.array(capacity_series, dtype=float)
        if len(arr) == 1:
            return [max(0.0, float(arr[0]))]

        diffs = np.diff(arr)
        # Discard negative drops (resets back to zero) and accumulate only forward increments
        pos_diffs = np.maximum(diffs, 0.0)
        cum = np.insert(np.cumsum(pos_diffs), 0, 0.0)
        return cum.tolist()

    @classmethod
    def compute_step_capacity_delta(
        cls,
        time_s: List[float],
        current_ma: List[float],
        raw_capacity: Optional[List[float]] = None,
        expected_polarity: Optional[int] = None,
    ) -> Tuple[float, str]:
        """
        Compute true capacity delta ΔQ for a step or half-cycle using first-principles.
        
        Methodology inspired by ampworks (_ah_wh) and cellpy (cap_mod_normal):
        1. If raw_capacity is provided, finite, and monotonic non-decreasing over the step
           (diffs >= -1e-5), compute ΔQ = Q_end - Q_start.
        2. If raw_capacity is missing, corrupt, non-monotonic, or zero while current flows,
           fall back to numerical trapezoidal integration: ∫ |I| dt / 3600 (mAh).
           
        Returns:
            Tuple[float, str]: (delta_q_mah, method) where method is 'delta' or 'trapezoidal_integral'.
        """
        if len(time_s) < 2 or len(current_ma) < 2:
            return 0.0, "insufficient_data"

        # Check if raw_capacity is valid and monotonic
        if raw_capacity is not None and len(raw_capacity) == len(time_s):
            q_arr = np.array(raw_capacity, dtype=float)
            if np.all(np.isfinite(q_arr)):
                diffs = np.diff(q_arr)
                # Allow tiny floating-point noise (-1e-5)
                is_monotonic = bool(np.all(diffs >= -1e-5))
                delta_q = float(q_arr[-1] - q_arr[0])

                # Check if current is actively flowing (> 0.005 mA)
                i_arr = np.array(current_ma, dtype=float)
                active_current = bool(np.mean(np.abs(i_arr)) > 0.005)

                if is_monotonic and delta_q > 1e-6:
                    return round(delta_q, 6), "delta"
                elif not active_current:
                    # Current was zero (rest step)
                    return 0.0, "zero_current"

        # Fallback to numerical trapezoidal integration
        fallback_q = cls.integrate_segment_trapezoid(time_s, current_ma)
        return fallback_q, "trapezoidal_integral"

    @staticmethod
    def smooth_signal(y: Union[List[float], np.ndarray], window_size: int = 5) -> np.ndarray:
        """Apply zero-phase centered moving average smoothing filter (handles even windows cleanly)."""
        arr = np.asarray(y, dtype=float)
        if len(arr) == 0 or window_size <= 1:
            return arr.copy()

        if window_size % 2 == 0:
            # Centered symmetric kernel of effective width `window_size` (zero phase shift)
            kernel = np.ones(window_size + 1, dtype=float)
            kernel[0] = 0.5
            kernel[-1] = 0.5
            kernel /= float(window_size)
            pad_size = window_size // 2
        else:
            kernel = np.ones(window_size, dtype=float) / float(window_size)
            pad_size = window_size // 2

        padded = np.pad(arr, pad_size, mode='edge')
        smoothed = np.convolve(padded, kernel, mode='valid')
        return smoothed[: len(arr)]

    @classmethod
    def savitzky_golay_filter(
        cls,
        y: Union[List[float], np.ndarray],
        window_length: int = 15,
        polyorder: int = 3,
        deriv: int = 0,
        delta: float = 1.0,
    ) -> np.ndarray:
        """
        Pure NumPy Savitzky-Golay 1D filtering with true odd-reflection boundary padding.
        Fits local polynomials of degree `polyorder` via linear least squares.
        Inspired by cellpy.ica (MIT License) and ampworks.dqdv (BSD 3-Clause License).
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

        # Window length must be odd and >= 3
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
        # Vandermonde matrix: cols are x^0, x^1, ..., x^polyorder
        a_mat = x[:, None] ** np.arange(polyorder + 1)
        pinv = np.linalg.pinv(a_mat)
        weights = (pinv[deriv] * math.factorial(deriv)) / (delta ** deriv)

        # True odd (point) reflection preserves boundary slope on both increasing and decreasing curves
        pad_left = 2.0 * arr[0] - arr[1 : m + 1][::-1] if len(arr) > m else np.full(m, arr[0])
        pad_right = 2.0 * arr[-1] - arr[-m - 1 : -1][::-1] if len(arr) > m else np.full(m, arr[-1])
        padded = np.concatenate([pad_left, arr, pad_right])
        smoothed = np.convolve(padded, weights[::-1], mode="valid")
        return smoothed

    @classmethod
    def compute_per_half_cycle_dq_dv(
        cls,
        voltage_v: List[float],
        capacity_mah: List[float],
        current_ma: List[float],
        step_index: Optional[List[int]] = None,
        cycle_number: Optional[List[int]] = None,
        current_threshold_ma: float = 0.005,
        window_length: int = 15,
        polyorder: int = 3,
        min_delta_v: float = 0.001,
    ) -> List[float]:
        """
        Compute clean per-half-cycle differential capacity dQ/dV across multi-cycle data.
        Segments active charge and discharge half-cycles by current polarity, step_index,
        and cycle_number so turnaround transitions and rest steps never bleed into dQ/dV.
        Uses uniform voltage-grid Savitzky-Golay differentiation on monotonic branches
        (positive dQ/dV on charge, negative dQ/dV on discharge) and per-segment Savitzky-Golay
        fallback on flat/non-monotonic branches.
        """
        n = len(voltage_v)
        if n < 3 or len(capacity_mah) != n or len(current_ma) != n:
            return [0.0] * n

        v_arr = np.asarray(voltage_v, dtype=float)
        q_arr = np.asarray(capacity_mah, dtype=float)
        i_arr = np.asarray(current_ma, dtype=float)

        pol = np.where(i_arr > current_threshold_ma, 1, np.where(i_arr < -current_threshold_ma, -1, 0))
        boundary_mask = pol[:-1] != pol[1:]
        if step_index is not None and len(step_index) == n:
            s_arr = np.asarray(step_index)
            boundary_mask = boundary_mask | (s_arr[:-1] != s_arr[1:])
        if cycle_number is not None and len(cycle_number) == n:
            c_arr = np.asarray(cycle_number)
            boundary_mask = boundary_mask | (c_arr[:-1] != c_arr[1:])

        transitions = np.where(boundary_mask)[0]
        seg_bounds = [0] + (transitions + 1).tolist() + [n]

        dq_dv_out = np.zeros(n, dtype=float)

        for start, end in zip(seg_bounds[:-1], seg_bounds[1:]):
            seg_len = end - start
            if seg_len < 5:
                continue

            seg_pol = int(pol[start + seg_len // 2])
            if seg_pol == 0:
                continue

            v_seg = v_arr[start:end]
            q_seg = q_arr[start:end] - q_arr[start]
            if not (np.all(np.isfinite(v_seg)) and np.all(np.isfinite(q_seg))):
                continue

            v_span = float(np.ptp(v_seg))
            if v_span < min_delta_v:
                continue

            seg_win = min(window_length, seg_len if seg_len % 2 != 0 else seg_len - 1)
            if seg_win < 3:
                continue
            seg_poly = min(polyorder, seg_win - 1)

            # Check if branch voltage is predominantly monotonic for voltage-grid differentiation
            dv_steps = np.diff(v_seg)
            sig_steps = dv_steps[np.abs(dv_steps) > min_delta_v * 0.1]
            net_dv = float(v_seg[-1] - v_seg[0])
            mono_ratio = 0.0
            if len(sig_steps) > 0:
                pos_frac = float(np.sum(sig_steps > 0)) / len(sig_steps)
                mono_ratio = max(pos_frac, 1.0 - pos_frac)

            seg_res: Optional[np.ndarray] = None
            if abs(net_dv) >= 5.0 * min_delta_v and mono_ratio >= 0.70:
                order = np.argsort(v_seg)
                v_sorted = v_seg[order]
                q_sorted = q_seg[order]
                v_unique, inv = np.unique(v_sorted, return_inverse=True)
                if len(v_unique) >= 5:
                    q_sum = np.bincount(inv, weights=q_sorted)
                    q_cnt = np.bincount(inv)
                    q_unique = q_sum / q_cnt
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
                        seg_res = np.interp(v_seg, v_grid, dq_dv_grid)

            if seg_res is None:
                seg_res = np.asarray(
                    cls.compute_dq_dv_savgol(
                        voltage_v=v_seg.tolist(),
                        capacity_mah=q_seg.tolist(),
                        window_length=seg_win,
                        polyorder=seg_poly,
                        min_delta_v=min_delta_v,
                    ),
                    dtype=float,
                )

            dq_dv_out[start:end] = np.where(np.isfinite(seg_res), seg_res, 0.0)

        return dq_dv_out.tolist()

    @classmethod
    def compute_dq_dv_savgol(
        cls,
        voltage_v: List[float],
        capacity_mah: List[float],
        window_length: int = 15,
        polyorder: int = 3,
        min_delta_v: float = 0.001,
    ) -> List[float]:
        """
        Calculate differential capacity dQ/dV with Savitzky-Golay smoothing.
        Inspired by cellpy.ica and ampworks.dqdv conventions.
        Pre-smoothes V and Q to suppress high-frequency digitization jitter, computes
        dQ/dV derivative, and applies Savitzky-Golay post-smoothing to reveal electrochemical
        phase transition peaks and degradation features.
        """
        if len(voltage_v) < 3 or len(voltage_v) != len(capacity_mah):
            return [0.0] * len(voltage_v)

        v = np.array(voltage_v, dtype=float)
        q = np.array(capacity_mah, dtype=float)

        # Pre-smooth voltage and capacity series
        v_smooth = cls.savitzky_golay_filter(v, window_length=window_length, polyorder=polyorder)
        q_smooth = cls.savitzky_golay_filter(q, window_length=window_length, polyorder=polyorder)

        dv = np.gradient(v_smooth)
        dq = np.gradient(q_smooth)

        # Guard against division by zero and maintain correct directional sign
        safe_dv = np.where(
            np.abs(dv) < min_delta_v,
            np.where(dv >= 0, min_delta_v, -min_delta_v),
            dv,
        )

        raw_dq_dv = dq / safe_dv
        # Post-smooth dQ/dV
        dq_dv_smooth = cls.savitzky_golay_filter(raw_dq_dv, window_length=window_length, polyorder=polyorder)

        return dq_dv_smooth.tolist()

    @classmethod
    def compute_dq_dv(
        cls,
        voltage_v: List[float],
        capacity_mah: List[float],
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

        v = np.array(voltage_v, dtype=float)
        q = np.array(capacity_mah, dtype=float)

        v_smooth = cls.smooth_signal(v, window_size=window_size)
        q_smooth = cls.smooth_signal(q, window_size=window_size)

        dv = np.gradient(v_smooth)
        dq = np.gradient(q_smooth)

        # Guard against division by zero and maintain correct directional sign when dv == 0
        safe_dv = np.where(np.abs(dv) < min_delta_v, 
                           np.where(dv >= 0, min_delta_v, -min_delta_v), 
                           dv)

        dq_dv = dq / safe_dv
        dq_dv_smoothed = cls.smooth_signal(dq_dv, window_size=window_size)

        return dq_dv_smoothed.tolist()
