"""Zn||Zn symmetric cell galvanostatic plating/stripping analyzer."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, List, Optional, Tuple

import numpy as np

from analysis.techniques.galvanostatic.common import (
    compute_current_threshold,
    resolve_electrode_area,
    segment_polarity_half_cycles,
)
from models import (
    ActiveCyclingMetrics,
    NormalizedElectrochemicalData,
    SymmetricCellAnalysis,
    SymmetricCellCycleMetric,
    TotalTestSummary,
)

_DIFF_MAD_SCALE: float = 0.67448975 * math.sqrt(2.0)
_MAD_NORMAL_SCALE: float = 1.4826

# Dual-baseline & self-normalized flat-curve resistive short constants
_RESISTIVE_MIN_BASELINE_MV: float = 15.0
_STANDALONE_COLLAPSE_RATIO: float = 0.40  # >= 60% voltage drop standalone
_MODERATE_DROP_RATIO: float = 0.80  # >= 20% voltage drop paired with flat ohmic waveform
_SHARP_LOCAL_TRANSITION_RATIO: float = 0.75  # >= 25% sharp step below local baseline
_MIN_SHAPE_SAMPLES: int = 8
_MIN_BASELINE_SHAPE_VAR: float = 0.06  # Healthy baseline must exhibit plating/stripping curvature
_FLAT_SHAPE_VAR_MAX: float = 0.075  # Absolute ohmic square-wave macro-variation ceiling
_FLATNESS_SCORE_MIN: float = 0.65  # >= 65% loss of normal waveform curvature vs self baseline
_TRANSITION_FLATNESS_MIN: float = 0.45  # Partial curvature loss during bridge formation
_MAX_TRANSITION_HALF_CYCLES: int = 4  # Lookback window (<= 2 cycles) for bridge stabilization
_POST_COND_MAX_SPAN: float = 0.10  # Max 3-cycle relative span to freeze post-conditioning baseline
_POST_COND_MAX_DESCENT: float = 0.06  # Prevent freezing while SEI conditioning is actively descending


@dataclass(frozen=True)
class _TraceWindows:
    """Immutable trace arrays and half-cycle plateau boundaries for one analysis run."""

    v_arr: np.ndarray[Any, Any]
    i_arr: np.ndarray[Any, Any]
    t_arr: np.ndarray[Any, Any]
    t_start: float
    pols: np.ndarray[Any, Any]
    starts: np.ndarray[Any, Any]
    ends: np.ndarray[Any, Any]
    p_froms: np.ndarray[Any, Any]
    p_tos: np.ndarray[Any, Any]


@dataclass
class _BaselineState:
    """Dual-baseline (local rolling + frozen post-conditioning) and failure-run tracker."""

    healthy_flucts_mv: List[float] = field(default_factory=list)
    healthy_etas_mv: List[float] = field(default_factory=list)
    initial_healthy_etas_mv: List[float] = field(default_factory=list)
    post_cond_etas_mv: List[float] = field(default_factory=list)
    frozen_eta_mv: Optional[float] = None
    healthy_shapes: List[float] = field(default_factory=list)
    post_cond_shapes: List[float] = field(default_factory=list)
    frozen_shape: Optional[float] = None
    healthy_mids_v: List[float] = field(default_factory=list)
    healthy_i_ma: Optional[float] = None

    collapsed_half_run: int = 0
    collapsed_run_onset: Optional[Tuple[int, int, str]] = None
    flat_half_run: int = 0
    flat_run_onset: Optional[Tuple[int, int, str]] = None
    transition_half_run: int = 0
    transition_run_onset: Optional[Tuple[int, int]] = None
    runaway_half_run: int = 0
    runaway_run_onset: Optional[Tuple[int, int, str]] = None

    def reset_rate_dependent(self, new_i_ma: float) -> None:
        """Reset rate-dependent rolling and frozen baselines on a current-density step change."""
        self.healthy_etas_mv.clear()
        self.initial_healthy_etas_mv.clear()
        self.post_cond_etas_mv.clear()
        self.frozen_eta_mv = None
        self.healthy_shapes.clear()
        self.post_cond_shapes.clear()
        self.frozen_shape = None
        self.healthy_flucts_mv.clear()
        self.collapsed_half_run = 0
        self.collapsed_run_onset = None
        self.reset_flat_tracking()
        self.runaway_half_run = 0
        self.runaway_run_onset = None
        self.healthy_i_ma = new_i_ma

    def reset_flat_tracking(self) -> None:
        self.flat_half_run = 0
        self.flat_run_onset = None
        self.transition_half_run = 0
        self.transition_run_onset = None

    def local_eta_mv(self) -> float:
        return float(np.median(self.healthy_etas_mv[-5:])) if self.healthy_etas_mv else 0.0

    def dual_ref_eta_mv(self) -> float:
        local_eta = self.local_eta_mv()
        if self.frozen_eta_mv is not None:
            return max(local_eta, self.frozen_eta_mv)
        return local_eta

    def dual_ref_shape(self) -> float:
        local_shape = float(np.median(self.healthy_shapes[-5:])) if self.healthy_shapes else 0.0
        if self.frozen_shape is not None:
            return max(local_shape, self.frozen_shape)
        return local_shape

    def update_healthy(
        self,
        *,
        cycle_idx: int,
        overpotential_mv: float,
        amp1_mv: float,
        amp2_mv: float,
        v_mid_cycle: float,
        dc_ref_v: float,
        v_strip_fluct_v: float,
        v_plate_fluct_v: float,
        shape1: Optional[float],
        shape2: Optional[float],
        cyc_i_med: float,
        halves_same_j: bool,
    ) -> None:
        if self.healthy_i_ma is None and halves_same_j:
            self.healthy_i_ma = cyc_i_med

        init_ref = min(self.initial_healthy_etas_mv) if self.initial_healthy_etas_mv else overpotential_mv
        if not self.initial_healthy_etas_mv:
            # On fast Cycle-1 passivation ramps, anchor to the lower half-cycle amplitude
            seed_eta = (
                min(amp1_mv, overpotential_mv)
                if amp2_mv > 1.3 * max(amp1_mv, 1e-6)
                else overpotential_mv
            )
            self.initial_healthy_etas_mv.append(seed_eta)
        elif len(self.initial_healthy_etas_mv) < 3 and overpotential_mv <= 1.5 * init_ref:
            self.initial_healthy_etas_mv.append(overpotential_mv)

        local_eta = self.local_eta_mv()
        if not self.healthy_etas_mv or (
            overpotential_mv >= 0.5 * local_eta and overpotential_mv <= 2.5 * init_ref
        ):
            self.healthy_etas_mv.append(overpotential_mv)
        if not self.healthy_mids_v or abs(v_mid_cycle - dc_ref_v) <= max(
            0.010, 0.35 * (overpotential_mv / 1000.0)
        ):
            self.healthy_mids_v.append(v_mid_cycle)
        if cycle_idx > 3:
            self.healthy_flucts_mv.append(max(v_strip_fluct_v, v_plate_fluct_v) * 1000.0)

        cyc_shapes = [s for s in (shape1, shape2) if s is not None]
        if cyc_shapes:
            cyc_shape = float(np.median(cyc_shapes))
            self.healthy_shapes.append(cyc_shape)
            if cycle_idx >= 2:
                self.post_cond_shapes.append(cyc_shape)

        # Freeze post-conditioning baseline once 3 consecutive clean post-Cycle-1 cycles settle
        if cycle_idx >= 2:
            self.post_cond_etas_mv.append(overpotential_mv)
            if self.frozen_eta_mv is None and len(self.post_cond_etas_mv) >= 3:
                window = self.post_cond_etas_mv[-3:]
                w_med = float(np.median(window))
                if (
                    w_med > 0.0
                    and (max(window) - min(window)) / w_med <= _POST_COND_MAX_SPAN
                    and (window[0] - window[-1]) / w_med <= _POST_COND_MAX_DESCENT
                ):
                    self.frozen_eta_mv = w_med
                    if len(self.post_cond_shapes) >= 3:
                        self.frozen_shape = float(np.median(self.post_cond_shapes[-3:]))


@dataclass
class _FailureTracker:
    """Chronological first-failure state machine for symmetric cells."""

    short_detected: bool = False
    soft_short_detected: bool = False
    failure_cycle: Optional[int] = None
    failure_time_h: Optional[float] = None
    failure_onset_s: Optional[float] = None
    failure_mode: Optional[str] = None
    failure_reason: Optional[str] = None
    failure_detail: Optional[str] = None

    def lock_first(
        self,
        mode: str,
        cyc_num: int,
        onset_idx: int,
        t_arr: np.ndarray[Any, Any],
        t_start: float,
        *,
        reason: Optional[str] = None,
        detail: Optional[str] = None,
    ) -> None:
        if self.failure_mode is not None:
            return
        self.failure_mode = mode
        self.failure_reason = reason
        self.failure_detail = detail
        self.failure_cycle = cyc_num
        if 0 <= onset_idx < len(t_arr) and math.isfinite(float(t_arr[onset_idx])):
            self.failure_onset_s = float(t_arr[onset_idx])
        else:
            self.failure_onset_s = t_start
        self.failure_time_h = round(max(0.0, (self.failure_onset_s - t_start) / 3600.0), 2)

    def record_events(
        self,
        cyc_num: int,
        hard_onset_idx: Optional[int],
        pass_onset_idx: Optional[int],
        soft_onset_idx: Optional[int],
        t_arr: np.ndarray[Any, Any],
        t_start: float,
        *,
        hard_cyc_num: Optional[int] = None,
        pass_cyc_num: Optional[int] = None,
        hard_reason: str = "hard_short",
        hard_detail: Optional[str] = None,
        pass_reason: str = "cutoff",
        pass_detail: Optional[str] = None,
    ) -> None:
        h_cyc = cyc_num if hard_cyc_num is None else hard_cyc_num
        p_cyc = cyc_num if pass_cyc_num is None else pass_cyc_num

        # Mid-plateau hard short is NOT a soft short, and never mutate soft_short_detected
        # once passivation failure is already locked or locking on this cycle.
        if hard_onset_idx is not None:
            self.short_detected = True
        elif (
            soft_onset_idx is not None
            and pass_onset_idx is None
            and self.failure_mode != "polarization_cut_off"
        ):
            self.soft_short_detected = True

        if self.failure_mode is not None:
            return

        if hard_onset_idx is not None and pass_onset_idx is not None:
            if hard_onset_idx <= pass_onset_idx:
                self.lock_first(
                    "dendritic_short",
                    h_cyc,
                    hard_onset_idx,
                    t_arr,
                    t_start,
                    reason=hard_reason,
                    detail=hard_detail,
                )
            else:
                self.lock_first(
                    "polarization_cut_off",
                    p_cyc,
                    pass_onset_idx,
                    t_arr,
                    t_start,
                    reason=pass_reason,
                    detail=pass_detail,
                )
        elif hard_onset_idx is not None:
            self.lock_first(
                "dendritic_short",
                h_cyc,
                hard_onset_idx,
                t_arr,
                t_start,
                reason=hard_reason,
                detail=hard_detail,
            )
        elif pass_onset_idx is not None:
            self.lock_first(
                "polarization_cut_off",
                p_cyc,
                pass_onset_idx,
                t_arr,
                t_start,
                reason=pass_reason,
                detail=pass_detail,
            )
        elif soft_onset_idx is not None:
            self.lock_first("soft_short", cyc_num, soft_onset_idx, t_arr, t_start, reason="soft_short")


def _compute_detrended_fluctuation_v(fin: np.ndarray[Any, Any]) -> float:
    """
    Compute robust detrended high-frequency fluctuation (V) inside a plateau window.

    Uses median-centered first-difference MAD combined with quadratic/linear-detrended
    residual MAD (when the residual genuinely oscillates with multiple sign reversals),
    so smooth monotonic passivation ramps (linear or curved), single-sample spikes, and
    single mid-plateau step drops produce near-zero fluctuation while genuine soft-short
    micro-oscillations (alternating, noisy, or bursty) are captured reliably.
    """
    n = len(fin)
    if n < 2:
        return 0.0

    diffs = np.diff(fin)
    d_centered = diffs - float(np.median(diffs))
    diff_mad = float(np.median(np.abs(d_centered))) / _DIFF_MAD_SCALE
    if n < 4:
        return diff_mad

    deg = 2 if n >= 6 else 1
    x = np.linspace(-1.0, 1.0, n)
    try:
        coeffs = np.polyfit(x, fin, deg)
        residual = fin - np.polyval(coeffs, x)
    except (np.linalg.LinAlgError, ValueError):
        return diff_mad

    res_centered = residual - float(np.median(residual))
    res_mad = _MAD_NORMAL_SCALE * float(np.median(np.abs(res_centered)))

    # Require repeated zero-crossings before promoting residual MAD over first-diff MAD
    # so a single clean step transition (e.g. partial short drop) is not mislabelled as oscillation.
    nz = residual[np.abs(residual) > 1e-6]
    n_flips = int(np.sum(nz[:-1] * nz[1:] < 0.0)) if len(nz) >= 2 else 0
    min_flips = max(3, min(4, n // 3))
    if n_flips >= min_flips:
        return max(diff_mad, res_mad)
    return diff_mad


def _extract_plateau_stats(
    v_arr: np.ndarray[Any, Any],
    p_from: int,
    p_to: int,
    start: int,
    end: int,
) -> Optional[Tuple[float, float]]:
    """Return `(median_v, detrended_fluct_v)` for a half-cycle plateau window with full-segment fallback."""
    plat = v_arr[p_from:p_to]
    fin = plat[np.isfinite(plat)]
    if len(fin) == 0:
        full = v_arr[start:end]
        fin = full[np.isfinite(full)]
    if len(fin) == 0:
        return None
    return float(np.median(fin)), _compute_detrended_fluctuation_v(fin)


def _compute_plateau_windows(
    half_cycles: List[Tuple[int, int, int]],
) -> Tuple[
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
]:
    if not half_cycles:
        empty = np.array([], dtype=int)
        return empty, empty, empty, empty, empty
    hc_arr = np.array(half_cycles, dtype=int)
    pols, starts, ends = hc_arr[:, 0], hc_arr[:, 1], hc_arr[:, 2]
    spans = ends - starts
    p_froms = starts + (0.2 * spans).astype(int)
    p_tos = np.minimum(np.maximum(starts + (0.8 * spans).astype(int), p_froms + 1), ends)
    return pols, starts, ends, p_froms, p_tos


def _segment_median_abs_current(i_arr: np.ndarray[Any, Any], start: int, end: int) -> float:
    seg = i_arr[start:end]
    fin = np.abs(seg[np.isfinite(seg)])
    return float(np.median(fin)) if len(fin) > 0 else 0.0


def _first_exceedance_idx(
    v_arr: np.ndarray[Any, Any],
    start: int,
    end: int,
    thresh_v: float,
    dc_offset_v: float = 0.0,
) -> int:
    seg = v_arr[start:end]
    hits = np.where(np.isfinite(seg) & (np.abs(seg - dc_offset_v) >= thresh_v))[0]
    return int(start + hits[0]) if len(hits) > 0 else int(start)


def _compute_half_cycle_shape_variation(
    v_arr: np.ndarray[Any, Any],
    start: int,
    end: int,
    dc_offset_v: float = 0.0,
) -> Optional[float]:
    """
    Compute dimensionless macro-waveform shape variation `(p95 - p05) / plateau_median`
    on 3-point interior-median-filtered `|V - dc_offset_v|`.

    Filtering with a 3-point interior median removes single-sample relay-switch glitches
    and ADC outliers while preserving multi-sample nucleation peaks and concentration-
    polarization arches. Returns `None` when fewer than 8 finite points exist or plateau
    magnitude is near zero.
    """
    seg = v_arr[start:end]
    fin = seg[np.isfinite(seg)]
    if len(fin) < _MIN_SHAPE_SAMPLES:
        return None
    amp = np.abs(fin - dc_offset_v)
    amp_med = np.median(np.column_stack((amp[:-2], amp[1:-1], amp[2:])), axis=1)
    m = len(amp_med)
    p_lo = int(0.2 * m)
    p_hi = max(int(0.8 * m), p_lo + 1)
    plat_med = float(np.median(amp_med[p_lo:p_hi]))
    if plat_med < 1e-6:
        plat_med = float(np.median(amp_med))
    if plat_med < 1e-6:
        return None
    q05, q95 = np.percentile(amp_med, [5.0, 95.0])
    return float(max(0.0, (q95 - q05) / plat_med))


def _has_sustained_runaway_tail(
    v_arr: np.ndarray[Any, Any],
    start: int,
    end: int,
    thresh_v: float,
    dc_offset_v: float = 0.0,
) -> bool:
    """Return True if the last >= 2 consecutive finite samples of a half-cycle exceed `thresh_v`."""
    seg = v_arr[start:end]
    fin = np.abs(seg[np.isfinite(seg)] - dc_offset_v)
    return len(fin) >= 2 and bool(fin[-1] >= thresh_v and fin[-2] >= thresh_v)


class SymmetricCellAnalyzer:
    """Evaluates zinc plating/stripping reversibility and lifetime in symmetric cells."""

    def __init__(
        self,
        short_circuit_threshold_mv: float = 5.0,
        polarization_cutoff_v: float = 1.0,
        noise_threshold_factor: float = 3.0,
    ) -> None:
        self.short_mv = float(short_circuit_threshold_mv)
        self.cutoff_v = float(polarization_cutoff_v)
        self.noise_factor = float(noise_threshold_factor)

    @staticmethod
    def _resolve_active_current_density(
        data: NormalizedElectrochemicalData,
        i_arr: np.ndarray[Any, Any],
        i_thresh: float,
    ) -> Optional[float]:
        """Return median active current density magnitude (mA/cm²) if determinable."""
        active_mask = np.isfinite(i_arr) & (np.abs(i_arr) > i_thresh)
        if not np.any(active_mask):
            return None

        if len(data.current_density_ma_cm2) == len(i_arr):
            j_arr = np.asarray(data.current_density_ma_cm2, dtype=float)
            j_act = np.abs(j_arr[active_mask & np.isfinite(j_arr)])
            if len(j_act) > 0:
                val = float(np.median(j_act))
                if math.isfinite(val) and val > 0.0:
                    return val

        area_cm2 = resolve_electrode_area(data, strict=False)
        if area_cm2 > 0.0:
            val = float(np.median(np.abs(i_arr[active_mask]))) / area_cm2
            if math.isfinite(val) and val > 0.0:
                return val
        return None

    def _effective_short_threshold_mv(self, j_active_ma_cm2: Optional[float]) -> float:
        """Adapt hard-short voltage floor smoothly for ultra-low current densities (|j| < 0.2 mA/cm²)."""
        if j_active_ma_cm2 is not None and 0.0 < j_active_ma_cm2 < 0.2:
            scaled = self.short_mv * (j_active_ma_cm2 / 0.2)
            return float(min(self.short_mv, max(0.5, scaled)))
        return float(self.short_mv)

    @staticmethod
    def _find_sustained_short_onset(
        v_arr: np.ndarray[Any, Any],
        seg_start: int,
        p_from: int,
        p_to: int,
        seg_end: int,
        short_thresh_v: float,
        *,
        dc_offset_v: float = 0.0,
        allow_whole_plateau: bool = True,
    ) -> Optional[int]:
        """
        Detect a sustained hard short inside a half-cycle and return its exact onset index.
        Decoupled from plateau fluctuation so mid-plateau hard drops are never masked as soft shorts,
        while ignoring isolated 1-2 point micro-oscillation crossings.
        """
        if allow_whole_plateau:
            plat = v_arr[p_from:p_to]
            plat_fin = plat[np.isfinite(plat)]
            if len(plat_fin) > 0 and float(np.median(np.abs(plat_fin - dc_offset_v))) < short_thresh_v:
                seg = v_arr[seg_start:seg_end]
                low = np.where(np.isfinite(seg) & (np.abs(seg - dc_offset_v) < short_thresh_v))[0]
                return int(seg_start + low[0]) if len(low) > 0 else int(seg_start)

        scan_start = max(seg_start, p_from)
        if seg_end - scan_start < 2:
            return None

        seg_idx = np.arange(scan_start, seg_end)
        seg_v = v_arr[seg_idx]
        fin_mask = np.isfinite(seg_v)
        fin_idx = seg_idx[fin_mask]
        fin_abs = np.abs(seg_v[fin_mask] - dc_offset_v)
        n_fin = len(fin_abs)
        if n_fin < 2:
            return None

        below = fin_abs < short_thresh_v
        if not np.any(below):
            return None
        if not allow_whole_plateau and bool(np.all(below)):
            return None

        min_run = 2 if n_fin < 6 else max(3, min(5, n_fin // 4))
        long_run_thresh = max(4, int(0.30 * n_fin))

        padded = np.concatenate(([False], below, [False]))
        diffs = np.diff(padded.astype(int))
        run_starts = np.where(diffs == 1)[0]
        run_ends = np.where(diffs == -1)[0]

        for r_start, r_end in zip(run_starts, run_ends):
            run_len = int(r_end - r_start)
            if run_len < min_run:
                continue
            tail_frac = float(np.mean(below[r_start:]))
            if run_len >= long_run_thresh or tail_frac >= 0.80:
                return int(fin_idx[r_start])

        return None

    @staticmethod
    def _find_passivation_onset(
        v_arr: np.ndarray[Any, Any],
        seg_start: int,
        seg_end: int,
        cutoff_v: float,
        *,
        is_final_segment: bool = False,
    ) -> Optional[int]:
        """
        Detect sustained polarization cutoff exceedance (`|V| >= cutoff_v`).
        Requires >= 2 consecutive finite samples at or above `cutoff_v`, OR a single final-sample
        cycler abort (the last active sample of the trace, or the last sample of a half-cycle
        immediately preceded by elevated polarization `|V| >= 0.5 * cutoff_v`).
        """
        if seg_end <= seg_start:
            return None
        seg_idx = np.arange(seg_start, seg_end)
        seg_v = v_arr[seg_idx]
        fin_mask = np.isfinite(seg_v)
        fin_idx = seg_idx[fin_mask]
        fin_abs = np.abs(seg_v[fin_mask])
        n_fin = len(fin_abs)
        if n_fin == 0:
            return None

        above = fin_abs >= cutoff_v
        if not np.any(above):
            return None

        # Sustained exceedance: >= 2 consecutive finite points at/above cutoff_v
        if n_fin >= 2:
            consec = np.where(above[:-1] & above[1:])[0]
            if len(consec) > 0:
                return int(fin_idx[int(consec[0])])

        # Final-sample cycler abort: last sample hit cutoff_v on final active segment or ramp step-abort
        if bool(above[-1]):
            if is_final_segment:
                return int(fin_idx[-1])
            if n_fin >= 2 and float(fin_abs[-2]) >= 0.5 * cutoff_v:
                return int(fin_idx[-1])

        return None

    def _empty_analysis(self, total_lifespan_h: float, total_points: int) -> SymmetricCellAnalysis:
        empty_active = ActiveCyclingMetrics(
            mean_overpotential_mv=None,
            mean_hysteresis_mv=None,
            active_lifespan_hours=0.0,
            active_cycles=0,
            data_points=0,
            performance_score=0.0,
        )
        empty_summary = TotalTestSummary(
            nominal_duration_hours=total_lifespan_h,
            total_data_points=total_points,
            failure_mode="none",
            diagnostic_message="Insufficient cycling data",
        )
        return SymmetricCellAnalysis(
            total_cycles=0,
            total_lifespan_hours=total_lifespan_h,
            mean_overpotential_mv=0.0,
            mean_hysteresis_mv=0.0,
            short_circuit_detected=False,
            soft_short_detected=False,
            failure_cycle=None,
            failure_time_hours=None,
            failure_mode="none",
            cycle_metrics=[],
            active_cycling_metrics=empty_active,
            total_test_summary=empty_summary,
        )

    def _detect_soft_short_onset(
        self,
        cycle_idx: int,
        v_strip_fluct_v: float,
        v_plate_fluct_v: float,
        overpotential_mv: float,
        healthy_flucts_mv: List[float],
        healthy_etas_mv: List[float],
        idx1: int,
        idx2: int,
        s_idx: int,
        starts: np.ndarray[Any, Any],
        has_hard_or_pass: bool,
        passivation_locked: bool,
    ) -> Optional[int]:
        if has_hard_or_pass or passivation_locked:
            return None

        s_fluct_mv = v_strip_fluct_v * 1000.0
        p_fluct_mv = v_plate_fluct_v * 1000.0
        factor_scale = self.noise_factor / 3.0

        # Early cycles (1-3): enforce an absolute/relative noise cap so violent Cycle 1-3
        # soft shorts trigger immediately and never poison the healthy noise baseline.
        if cycle_idx <= 3:
            early_cap_mv = max(10.0, 0.30 * overpotential_mv) * factor_scale
            s_early = s_fluct_mv > early_cap_mv
            p_early = p_fluct_mv > early_cap_mv
            if s_early or p_early:
                first_noisy_idx = (
                    (idx1 if s_early else idx2) if idx1 == s_idx else (idx1 if p_early else idx2)
                )
                return int(starts[first_noisy_idx])
            healthy_flucts_mv.append(max(s_fluct_mv, p_fluct_mv))
            return None

        baseline_eta_mv = float(np.median(healthy_etas_mv)) if healthy_etas_mv else overpotential_mv
        raw_noise_mv = float(np.median(healthy_flucts_mv)) if healthy_flucts_mv else 0.0
        robust_noise_mv = min(raw_noise_mv, max(2.0, 0.06 * baseline_eta_mv))
        soft_thresh_mv = max(
            2.5 * factor_scale,
            0.12 * baseline_eta_mv * factor_scale,
            robust_noise_mv * self.noise_factor,
        )
        s_noisy = s_fluct_mv > soft_thresh_mv
        p_noisy = p_fluct_mv > soft_thresh_mv
        if not (s_noisy or p_noisy):
            return None
        first_noisy_idx = (idx1 if s_noisy else idx2) if idx1 == s_idx else (idx1 if p_noisy else idx2)
        return int(starts[first_noisy_idx])

    def _build_active_metrics(
        self,
        cycle_metrics: List[SymmetricCellCycleMetric],
        tracker: _FailureTracker,
        mean_overpotential: float,
        mean_hysteresis: float,
        active_bounds_h: float,
        active_total_pts: int,
        t_arr: np.ndarray[Any, Any],
        t_start: float,
        t_active_start: float,
    ) -> ActiveCyclingMetrics:
        if tracker.failure_cycle is not None and tracker.failure_cycle > 0:
            active_cycles_list = [m for m in cycle_metrics if m.cycle_number < tracker.failure_cycle]
            if not active_cycles_list:
                # Cycle-1 instant failure: mask overpotential so BO never exploits dead shorts
                return ActiveCyclingMetrics(
                    mean_overpotential_mv=None,
                    mean_hysteresis_mv=None,
                    active_lifespan_hours=0.0,
                    active_cycles=0,
                    data_points=0,
                    performance_score=0.0,
                )
            active_overpot = round(float(np.mean([m.overpotential_mv for m in active_cycles_list])), 2)
            active_hyst = round(float(np.mean([m.voltage_hysteresis_mv for m in active_cycles_list])), 2)
            cutoff_s = (
                tracker.failure_onset_s
                if tracker.failure_onset_s is not None
                else (t_start + (tracker.failure_time_h if tracker.failure_time_h is not None else active_bounds_h) * 3600.0)
            )
            active_lifespan = round(max(0.0, (cutoff_s - t_active_start) / 3600.0), 2)
            active_pts = (
                int(np.sum(np.isfinite(t_arr) & (t_arr >= t_active_start) & (t_arr <= cutoff_s)))
                if len(t_arr) > 0
                else 0
            )
            return ActiveCyclingMetrics(
                mean_overpotential_mv=active_overpot,
                mean_hysteresis_mv=active_hyst,
                active_lifespan_hours=active_lifespan,
                active_cycles=len(active_cycles_list),
                data_points=active_pts,
                performance_score=round(active_lifespan / (1.0 + active_overpot / 50.0), 3),
            )

        if cycle_metrics:
            active_overpot = round(mean_overpotential, 2)
            return ActiveCyclingMetrics(
                mean_overpotential_mv=active_overpot,
                mean_hysteresis_mv=round(mean_hysteresis, 2),
                active_lifespan_hours=active_bounds_h,
                active_cycles=len(cycle_metrics),
                data_points=active_total_pts,
                performance_score=round(active_bounds_h / (1.0 + active_overpot / 50.0), 3),
            )

        return ActiveCyclingMetrics(
            mean_overpotential_mv=None,
            mean_hysteresis_mv=None,
            active_lifespan_hours=0.0,
            active_cycles=0,
            data_points=0,
            performance_score=0.0,
        )

    def _build_diagnostic_message(
        self,
        tracker: _FailureTracker,
        effective_short_mv: float,
    ) -> str:
        ft = tracker.failure_time_h if tracker.failure_time_h is not None else 0.0
        if tracker.failure_mode == "dendritic_short":
            if tracker.failure_reason == "resistive_short":
                detail = f" - {tracker.failure_detail}" if tracker.failure_detail else ""
                return (
                    f"Dendrite Short-Circuit Detected (Resistive/Partial Short) at {ft:.1f} h "
                    f"(Cycle {tracker.failure_cycle}){detail}"
                )
            return (
                f"Dendrite Short-Circuit Detected at {ft:.1f} h "
                f"(Cycle {tracker.failure_cycle}) - Potential < {effective_short_mv:.1f} mV"
            )
        if tracker.failure_mode == "soft_short":
            prog_note = " (progressed to hard short later)" if tracker.short_detected else ""
            return (
                f"Soft-Short / Voltage Micro-Oscillation Detected at {ft:.1f} h "
                f"(Cycle {tracker.failure_cycle}){prog_note}"
            )
        if tracker.failure_mode == "polarization_cut_off":
            if tracker.failure_reason == "runaway":
                detail = f" - {tracker.failure_detail}" if tracker.failure_detail else ""
                return (
                    f"Polarization Cutoff Exceeded (Overpotential Runaway / Passivation) at {ft:.1f} h "
                    f"(Cycle {tracker.failure_cycle}){detail}"
                )
            return (
                f"Polarization Cutoff Exceeded (Byproduct Passivation) at {ft:.1f} h "
                f"(Cycle {tracker.failure_cycle}) - Potential >= {self.cutoff_v:.1f} V"
            )
        return "Stable cycling completed without failure"

    def _resolve_dc_reference(
        self,
        tw: _TraceWindows,
        idx1: int,
        idx2: int,
        v_strip_med: float,
        v_plate_med: float,
        overpotential_mv: float,
        v_mid_cycle: float,
        effective_short_mv: float,
        short_thresh_v: float,
        healthy_mids_v: List[float],
    ) -> float:
        if healthy_mids_v:
            return float(np.median(healthy_mids_v[-5:]))

        # Cycle 1 DC-offset guard: suppress single-polarity flat near-0V plateau when
        # paired opposite-polarity plateau is large and DC-centered amplitude is healthy.
        if (
            overpotential_mv >= max(2.0 * effective_short_mv, 10.0)
            and max(abs(v_strip_med), abs(v_plate_med)) >= 3.0 * short_thresh_v
        ):
            mid_drop_1 = self._find_sustained_short_onset(
                tw.v_arr, int(tw.starts[idx1]), int(tw.p_froms[idx1]),
                int(tw.p_tos[idx1]), int(tw.ends[idx1]), short_thresh_v, allow_whole_plateau=False,
            )
            mid_drop_2 = self._find_sustained_short_onset(
                tw.v_arr, int(tw.starts[idx2]), int(tw.p_froms[idx2]),
                int(tw.p_tos[idx2]), int(tw.ends[idx2]), short_thresh_v, allow_whole_plateau=False,
            )
            if mid_drop_1 is None and mid_drop_2 is None:
                return v_mid_cycle
        return 0.0

    def _detect_hard_short_in_cycle(
        self,
        tw: _TraceWindows,
        idx1: int,
        idx2: int,
        overpotential_mv: float,
        effective_short_mv: float,
        short_thresh_v: float,
        dc_ref_v: float,
    ) -> Optional[int]:
        for h_idx in (idx1, idx2):
            onset = self._find_sustained_short_onset(
                tw.v_arr, int(tw.starts[h_idx]), int(tw.p_froms[h_idx]),
                int(tw.p_tos[h_idx]), int(tw.ends[h_idx]), short_thresh_v, dc_offset_v=dc_ref_v,
            )
            if onset is not None:
                return onset
        if overpotential_mv < effective_short_mv:
            cyc_v = tw.v_arr[int(tw.starts[idx1]) : int(tw.ends[idx2])]
            low_pts = np.where(np.isfinite(cyc_v) & (np.abs(cyc_v - dc_ref_v) < short_thresh_v))[0]
            return int(tw.starts[idx1] + low_pts[0]) if len(low_pts) > 0 else int(tw.starts[idx1])
        return None

    def _find_drop_onset_idx(
        self, tw: _TraceWindows, h_idx: int, thresh_v: float, dc_ref_v: float
    ) -> int:
        drop_idx = self._find_sustained_short_onset(
            tw.v_arr, int(tw.starts[h_idx]), int(tw.p_froms[h_idx]),
            int(tw.p_tos[h_idx]), int(tw.ends[h_idx]), thresh_v, dc_offset_v=dc_ref_v,
        )
        return int(drop_idx) if drop_idx is not None else int(tw.starts[h_idx])

    def _evaluate_resistive_short_half(
        self,
        *,
        tw: _TraceWindows,
        cycle_idx: int,
        h_idx: int,
        h_amp_mv: float,
        h_shape: Optional[float],
        ref_eta_mv: float,
        local_eta_mv: float,
        ref_shape: float,
        state: _BaselineState,
        dc_ref_v: float,
    ) -> Tuple[Optional[Tuple[int, int, str]], bool]:
        """Evaluate one constant-|j| half-cycle for standalone >=60% collapse or flat ohmic short."""
        is_anomalous = False
        locked: Optional[Tuple[int, int, str]] = None

        # 1) Standalone >= 60% voltage collapse against dual baseline
        collapse_thresh_mv = _STANDALONE_COLLAPSE_RATIO * ref_eta_mv
        if h_amp_mv <= collapse_thresh_mv:
            is_anomalous = True
            if state.collapsed_half_run == 0:
                onset_i = self._find_drop_onset_idx(tw, h_idx, collapse_thresh_mv / 1000.0, dc_ref_v)
                drop_pct = max(0.0, (1.0 - h_amp_mv / ref_eta_mv) * 100.0)
                detail_msg = (
                    f"Overpotential collapsed {drop_pct:.0f}% ({ref_eta_mv:.1f} -> {h_amp_mv:.1f} mV)"
                )
                state.collapsed_run_onset = (cycle_idx, onset_i, detail_msg)
            state.collapsed_half_run += 1
            if state.collapsed_half_run >= 2 and state.collapsed_run_onset is not None:
                locked = state.collapsed_run_onset
        else:
            state.collapsed_half_run = 0
            state.collapsed_run_onset = None

        # 2) Moderate voltage drop (>= 20%) + self-normalized flat ohmic square wave
        mod_thresh_mv = _MODERATE_DROP_RATIO * ref_eta_mv
        if ref_shape < _MIN_BASELINE_SHAPE_VAR or h_shape is None or h_amp_mv > mod_thresh_mv:
            state.reset_flat_tracking()
            return locked, is_anomalous

        flatness = 1.0 - min(1.0, h_shape / ref_shape)
        is_flat = (h_shape <= _FLAT_SHAPE_VAR_MAX) and (flatness >= _FLATNESS_SCORE_MIN)
        is_transition = (flatness >= _TRANSITION_FLATNESS_MIN) or (
            h_amp_mv <= _SHARP_LOCAL_TRANSITION_RATIO * local_eta_mv
            and (state.frozen_eta_mv is not None or cycle_idx >= 4)
        )

        if is_flat:
            is_anomalous = True
            if state.flat_half_run == 0:
                drop_pct = max(0.0, (1.0 - h_amp_mv / ref_eta_mv) * 100.0)
                detail_msg = (
                    f"Overpotential dropped {drop_pct:.0f}% "
                    f"({ref_eta_mv:.1f} -> {h_amp_mv:.1f} mV) with flat ohmic square-wave profile "
                    f"(flatness {flatness * 100.0:.0f}%)"
                )
                if (
                    state.transition_run_onset is not None
                    and 0 < state.transition_half_run <= _MAX_TRANSITION_HALF_CYCLES
                ):
                    onset_cyc, onset_i = state.transition_run_onset
                else:
                    onset_cyc = cycle_idx
                    onset_i = self._find_drop_onset_idx(tw, h_idx, mod_thresh_mv / 1000.0, dc_ref_v)
                state.flat_run_onset = (onset_cyc, onset_i, detail_msg)
            state.flat_half_run += 1
            if locked is None and state.flat_half_run >= 2 and state.flat_run_onset is not None:
                locked = state.flat_run_onset
        elif is_transition:
            state.flat_half_run = 0
            state.flat_run_onset = None
            if state.transition_half_run == 0 or state.transition_half_run > _MAX_TRANSITION_HALF_CYCLES:
                onset_i = self._find_drop_onset_idx(tw, h_idx, mod_thresh_mv / 1000.0, dc_ref_v)
                state.transition_run_onset = (cycle_idx, onset_i)
                state.transition_half_run = 1
            else:
                state.transition_half_run += 1
            if (
                state.transition_half_run <= _MAX_TRANSITION_HALF_CYCLES
                and (state.frozen_eta_mv is not None or flatness >= _TRANSITION_FLATNESS_MIN)
            ):
                is_anomalous = True
        else:
            state.reset_flat_tracking()

        return locked, is_anomalous

    def _evaluate_resistive_short_in_cycle(
        self,
        *,
        tw: _TraceWindows,
        cycle_idx: int,
        idx1: int,
        idx2: int,
        amp1_mv: float,
        amp2_mv: float,
        shape1: Optional[float],
        shape2: Optional[float],
        same_rate_as_baseline: bool,
        hard_onset_idx: Optional[int],
        state: _BaselineState,
        dc_ref_v: float,
    ) -> Tuple[int, Optional[int], str, Optional[str], bool]:
        ref_eta_mv = state.dual_ref_eta_mv()
        if (
            hard_onset_idx is not None
            or not same_rate_as_baseline
            or len(state.healthy_etas_mv) < 2
            or ref_eta_mv < _RESISTIVE_MIN_BASELINE_MV
        ):
            state.collapsed_half_run = 0
            state.collapsed_run_onset = None
            state.reset_flat_tracking()
            return cycle_idx, hard_onset_idx, "hard_short", None, False

        local_eta_mv = state.local_eta_mv()
        ref_shape = state.dual_ref_shape()
        hard_cyc_num = cycle_idx
        hard_reason = "hard_short"
        hard_detail: Optional[str] = None
        is_anomalous = False

        for h_idx, h_amp_mv, h_shape in ((idx1, amp1_mv, shape1), (idx2, amp2_mv, shape2)):
            locked, half_anomalous = self._evaluate_resistive_short_half(
                tw=tw, cycle_idx=cycle_idx, h_idx=h_idx, h_amp_mv=h_amp_mv, h_shape=h_shape,
                ref_eta_mv=ref_eta_mv, local_eta_mv=local_eta_mv, ref_shape=ref_shape,
                state=state, dc_ref_v=dc_ref_v,
            )
            if half_anomalous:
                is_anomalous = True
            if locked is not None and hard_onset_idx is None:
                hard_cyc_num, hard_onset_idx, hard_detail = locked
                hard_reason = "resistive_short"

        return hard_cyc_num, hard_onset_idx, hard_reason, hard_detail, is_anomalous

    def _evaluate_passivation_in_cycle(
        self,
        *,
        tw: _TraceWindows,
        cycle_idx: int,
        idx1: int,
        idx2: int,
        amp1_mv: float,
        amp2_mv: float,
        same_rate_as_baseline: bool,
        runaway_abs_mv: float,
        state: _BaselineState,
        dc_ref_v: float,
    ) -> Tuple[int, Optional[int], str, Optional[str], bool]:
        n_halves = len(tw.pols)
        pass_cyc_num = cycle_idx
        pass_reason = "cutoff"
        pass_detail: Optional[str] = None
        pass_onset_idx = self._find_passivation_onset(
            tw.v_arr, int(tw.starts[idx1]), int(tw.ends[idx1]), self.cutoff_v,
            is_final_segment=(idx1 == n_halves - 1),
        )
        if pass_onset_idx is None:
            pass_onset_idx = self._find_passivation_onset(
                tw.v_arr, int(tw.starts[idx2]), int(tw.ends[idx2]), self.cutoff_v,
                is_final_segment=(idx2 == n_halves - 1),
            )

        if pass_onset_idx is not None or not same_rate_as_baseline or not state.initial_healthy_etas_mv:
            state.runaway_half_run = 0
            state.runaway_run_onset = None
            return pass_cyc_num, pass_onset_idx, pass_reason, pass_detail, False

        is_running_away = False
        initial_eta_mv = float(min(state.initial_healthy_etas_mv))
        runaway_thresh_mv = max(runaway_abs_mv, 5.0 * initial_eta_mv)
        runaway_thresh_v = runaway_thresh_mv / 1000.0
        for h_idx, h_amp_mv in ((idx1, amp1_mv), (idx2, amp2_mv)):
            if h_amp_mv >= runaway_thresh_mv:
                is_running_away = True
                if state.runaway_half_run == 0:
                    onset_i = _first_exceedance_idx(
                        tw.v_arr, int(tw.starts[h_idx]), int(tw.ends[h_idx]), runaway_thresh_v, dc_ref_v
                    )
                    growth_x = h_amp_mv / max(initial_eta_mv, 1e-6)
                    detail_msg = f"Overpotential grew {growth_x:.1f}x ({initial_eta_mv:.1f} -> {h_amp_mv:.1f} mV)"
                    state.runaway_run_onset = (cycle_idx, onset_i, detail_msg)
                state.runaway_half_run += 1
                if state.runaway_half_run >= 2 and pass_onset_idx is None and state.runaway_run_onset is not None:
                    pass_cyc_num, pass_onset_idx, pass_detail = state.runaway_run_onset
                    pass_reason = "runaway"
            elif h_amp_mv >= 0.70 * runaway_thresh_mv and _has_sustained_runaway_tail(
                tw.v_arr, int(tw.starts[h_idx]), int(tw.ends[h_idx]), runaway_thresh_v, dc_ref_v
            ):
                is_running_away = True
                if state.runaway_half_run == 0:
                    onset_i = _first_exceedance_idx(
                        tw.v_arr, int(tw.starts[h_idx]), int(tw.ends[h_idx]), runaway_thresh_v, dc_ref_v
                    )
                    growth_x = runaway_thresh_mv / max(initial_eta_mv, 1e-6)
                    detail_msg = (
                        f"Overpotential grew >={growth_x:.1f}x ({initial_eta_mv:.1f} -> >={runaway_thresh_mv:.1f} mV)"
                    )
                    state.runaway_run_onset = (cycle_idx, onset_i, detail_msg)
                    state.runaway_half_run = 1
            else:
                state.runaway_half_run = 0
                state.runaway_run_onset = None

        return pass_cyc_num, pass_onset_idx, pass_reason, pass_detail, is_running_away

    def _audit_skipped_half_cycle(
        self,
        *,
        tw: _TraceWindows,
        cycle_idx: int,
        h_idx: int,
        short_thresh_v: float,
        state: _BaselineState,
        tracker: _FailureTracker,
    ) -> None:
        if tracker.failure_mode is not None:
            return
        dc_skip = float(np.median(state.healthy_mids_v[-5:])) if state.healthy_mids_v else 0.0
        skip_hard = self._find_sustained_short_onset(
            tw.v_arr, int(tw.starts[h_idx]), int(tw.p_froms[h_idx]),
            int(tw.p_tos[h_idx]), int(tw.ends[h_idx]), short_thresh_v, dc_offset_v=dc_skip,
        )
        skip_pass = self._find_passivation_onset(
            tw.v_arr, int(tw.starts[h_idx]), int(tw.ends[h_idx]), self.cutoff_v,
            is_final_segment=(h_idx == len(tw.pols) - 1),
        )
        if skip_hard is not None or skip_pass is not None:
            tracker.record_events(cycle_idx, skip_hard, skip_pass, None, tw.t_arr, tw.t_start)

    def _evaluate_trailing_half_cycle(
        self,
        *,
        tw: _TraceWindows,
        cycle_idx: int,
        t_idx: int,
        short_thresh_v: float,
        runaway_abs_mv: float,
        state: _BaselineState,
        tracker: _FailureTracker,
    ) -> None:
        dc_tail = float(np.median(state.healthy_mids_v[-5:])) if state.healthy_mids_v else 0.0
        t_hard_cyc, t_hard_reason, t_hard_detail = cycle_idx, "hard_short", None
        hard_onset_idx = self._find_sustained_short_onset(
            tw.v_arr, int(tw.starts[t_idx]), int(tw.p_froms[t_idx]),
            int(tw.p_tos[t_idx]), int(tw.ends[t_idx]), short_thresh_v, dc_offset_v=dc_tail,
        )
        t_pass_cyc, t_pass_reason, t_pass_detail = cycle_idx, "cutoff", None
        pass_onset_idx = self._find_passivation_onset(
            tw.v_arr, int(tw.starts[t_idx]), int(tw.ends[t_idx]), self.cutoff_v, is_final_segment=True
        )

        tail_stats = _extract_plateau_stats(
            tw.v_arr, int(tw.p_froms[t_idx]), int(tw.p_tos[t_idx]), int(tw.starts[t_idx]), int(tw.ends[t_idx])
        )
        tail_i_med = _segment_median_abs_current(tw.i_arr, int(tw.starts[t_idx]), int(tw.ends[t_idx]))
        tail_same_rate = (
            state.healthy_i_ma is not None
            and state.healthy_i_ma > 0.0
            and 0.85 <= (tail_i_med / state.healthy_i_ma) <= 1.15
        )
        if tail_stats is not None and tail_same_rate:
            tail_amp_mv = abs(tail_stats[0] - dc_tail) * 1000.0
            ref_eta_mv = state.dual_ref_eta_mv()
            if (
                hard_onset_idx is None
                and len(state.healthy_etas_mv) >= 2
                and ref_eta_mv >= _RESISTIVE_MIN_BASELINE_MV
            ):
                tail_shape = _compute_half_cycle_shape_variation(
                    tw.v_arr, int(tw.starts[t_idx]), int(tw.ends[t_idx]), dc_tail
                )
                locked, _ = self._evaluate_resistive_short_half(
                    tw=tw, cycle_idx=cycle_idx, h_idx=t_idx, h_amp_mv=tail_amp_mv, h_shape=tail_shape,
                    ref_eta_mv=ref_eta_mv, local_eta_mv=state.local_eta_mv(),
                    ref_shape=state.dual_ref_shape(), state=state, dc_ref_v=dc_tail,
                )
                if locked is not None:
                    t_hard_cyc, hard_onset_idx, t_hard_detail = locked
                    t_hard_reason = "resistive_short"

            if (
                pass_onset_idx is None
                and state.runaway_half_run == 1
                and state.runaway_run_onset is not None
                and state.initial_healthy_etas_mv
            ):
                runaway_thresh_mv = max(runaway_abs_mv, 5.0 * float(min(state.initial_healthy_etas_mv)))
                if tail_amp_mv >= runaway_thresh_mv:
                    t_pass_cyc, pass_onset_idx, t_pass_detail = state.runaway_run_onset
                    t_pass_reason = "runaway"

        tracker.record_events(
            cycle_idx, hard_onset_idx, pass_onset_idx, None, tw.t_arr, tw.t_start,
            hard_cyc_num=t_hard_cyc, pass_cyc_num=t_pass_cyc,
            hard_reason=t_hard_reason, hard_detail=t_hard_detail,
            pass_reason=t_pass_reason, pass_detail=t_pass_detail,
        )

    def analyze(self, data: NormalizedElectrochemicalData) -> SymmetricCellAnalysis:
        v_arr = np.asarray(data.voltage_v, dtype=float)
        i_arr = np.asarray(data.current_ma, dtype=float)
        t_arr = np.asarray(data.time_s, dtype=float)
        areal_q = np.asarray(data.areal_capacity_mah_cm2, dtype=float)

        finite_t = t_arr[np.isfinite(t_arr)]
        t_start = float(finite_t[0]) if len(finite_t) > 0 else 0.0
        t_end = float(finite_t[-1]) if len(finite_t) > 0 else 0.0
        total_lifespan_h = round(max(0.0, (t_end - t_start) / 3600.0), 2)

        if len(v_arr) < 2 or len(i_arr) != len(v_arr):
            return self._empty_analysis(total_lifespan_h, len(t_arr))

        i_thresh = compute_current_threshold(i_arr)
        half_cycles = segment_polarity_half_cycles(i_arr, i_thresh)
        pols, starts, ends, p_froms, p_tos = _compute_plateau_windows(half_cycles)
        tw = _TraceWindows(v_arr, i_arr, t_arr, t_start, pols, starts, ends, p_froms, p_tos)

        # Compute active cycling time bounds strictly excluding leading and trailing OCV rest
        t_active_start, t_active_end = t_start, t_end
        if len(starts) > 0:
            active_slice = t_arr[int(starts[0]) : int(ends[-1])]
            active_fin_t = active_slice[np.isfinite(active_slice)]
            if len(active_fin_t) > 0:
                t_active_start = float(active_fin_t[0])
                t_active_end = float(active_fin_t[-1])
        active_bounds_h = round(max(0.0, (t_active_end - t_active_start) / 3600.0), 2)
        active_total_pts = (
            int(np.sum(np.isfinite(t_arr) & (t_arr >= t_active_start) & (t_arr <= t_active_end)))
            if len(t_arr) > 0
            else 0
        )

        j_active_ma_cm2 = self._resolve_active_current_density(data, i_arr, i_thresh)
        effective_short_mv = self._effective_short_threshold_mv(j_active_ma_cm2)
        short_thresh_v = effective_short_mv / 1000.0
        runaway_abs_mv = min(350.0, 0.5 * self.cutoff_v * 1000.0)

        cycle_metrics: List[SymmetricCellCycleMetric] = []
        state = _BaselineState()
        tracker = _FailureTracker()
        n_halves = len(pols)

        cycle_idx = 1
        i_half = 0
        while i_half < n_halves - 1:
            if pols[i_half] == pols[i_half + 1]:
                self._audit_skipped_half_cycle(
                    tw=tw, cycle_idx=cycle_idx, h_idx=i_half,
                    short_thresh_v=short_thresh_v, state=state, tracker=tracker,
                )
                i_half += 1
                continue

            idx1, idx2 = i_half, i_half + 1
            s_idx, p_idx = (idx1, idx2) if pols[idx1] > 0 else (idx2, idx1)

            strip_stats = _extract_plateau_stats(
                v_arr, int(p_froms[s_idx]), int(p_tos[s_idx]), int(starts[s_idx]), int(ends[s_idx])
            )
            plate_stats = _extract_plateau_stats(
                v_arr, int(p_froms[p_idx]), int(p_tos[p_idx]), int(starts[p_idx]), int(ends[p_idx])
            )
            if strip_stats is None or plate_stats is None:
                cycle_idx += 1
                i_half += 2
                continue

            v_strip_med, v_strip_fluct = strip_stats
            v_plate_med, v_plate_fluct = plate_stats
            overpotential_mv = abs(v_strip_med - v_plate_med) / 2.0 * 1000.0
            hysteresis_mv = abs(v_strip_med - v_plate_med) * 1000.0
            v_mid_cycle = 0.5 * (v_strip_med + v_plate_med)

            if (
                len(areal_q) == len(v_arr)
                and math.isfinite(float(areal_q[ends[idx2] - 1]))
                and math.isfinite(float(areal_q[starts[idx1]]))
            ):
                half_q = float(abs(areal_q[ends[idx2] - 1] - areal_q[starts[idx1]])) / 2.0
            else:
                half_q = 0.0

            cycle_metrics.append(
                SymmetricCellCycleMetric(
                    cycle_number=cycle_idx,
                    stripping_plateau_v=round(v_strip_med, 4),
                    plating_plateau_v=round(v_plate_med, 4),
                    overpotential_mv=round(overpotential_mv, 2),
                    voltage_hysteresis_mv=round(hysteresis_mv, 2),
                    areal_capacity_mah_cm2=round(half_q, 4),
                )
            )

            # Track per-half-cycle applied current magnitude to enforce constant-|j| guards
            i_med1 = _segment_median_abs_current(i_arr, int(starts[idx1]), int(ends[idx1]))
            i_med2 = _segment_median_abs_current(i_arr, int(starts[idx2]), int(ends[idx2]))
            cyc_i_med = 0.5 * (i_med1 + i_med2)
            halves_same_j = (
                i_med1 > 0.0 and i_med2 > 0.0 and abs(i_med1 - i_med2) <= 0.15 * max(i_med1, i_med2)
            )
            same_rate_as_baseline = (
                halves_same_j
                and state.healthy_i_ma is not None
                and state.healthy_i_ma > 0.0
                and 0.85 <= (cyc_i_med / state.healthy_i_ma) <= 1.15
            )
            if state.healthy_i_ma is not None and halves_same_j and not same_rate_as_baseline:
                state.reset_rate_dependent(cyc_i_med)

            dc_ref_v = self._resolve_dc_reference(
                tw, idx1, idx2, v_strip_med, v_plate_med, overpotential_mv,
                v_mid_cycle, effective_short_mv, short_thresh_v, state.healthy_mids_v,
            )
            hard_onset_idx = self._detect_hard_short_in_cycle(
                tw, idx1, idx2, overpotential_mv, effective_short_mv, short_thresh_v, dc_ref_v
            )

            v1_med = v_strip_med if idx1 == s_idx else v_plate_med
            v2_med = v_plate_med if idx1 == s_idx else v_strip_med
            amp1_mv = abs(v1_med - dc_ref_v) * 1000.0
            amp2_mv = abs(v2_med - dc_ref_v) * 1000.0
            shape1 = _compute_half_cycle_shape_variation(v_arr, int(starts[idx1]), int(ends[idx1]), dc_ref_v)
            shape2 = _compute_half_cycle_shape_variation(v_arr, int(starts[idx2]), int(ends[idx2]), dc_ref_v)

            hard_cyc_num, hard_onset_idx, hard_reason, hard_detail, is_collapsing = (
                self._evaluate_resistive_short_in_cycle(
                    tw=tw, cycle_idx=cycle_idx, idx1=idx1, idx2=idx2,
                    amp1_mv=amp1_mv, amp2_mv=amp2_mv, shape1=shape1, shape2=shape2,
                    same_rate_as_baseline=same_rate_as_baseline, hard_onset_idx=hard_onset_idx,
                    state=state, dc_ref_v=dc_ref_v,
                )
            )
            pass_cyc_num, pass_onset_idx, pass_reason, pass_detail, is_running_away = (
                self._evaluate_passivation_in_cycle(
                    tw=tw, cycle_idx=cycle_idx, idx1=idx1, idx2=idx2,
                    amp1_mv=amp1_mv, amp2_mv=amp2_mv, same_rate_as_baseline=same_rate_as_baseline,
                    runaway_abs_mv=runaway_abs_mv, state=state, dc_ref_v=dc_ref_v,
                )
            )
            soft_onset_idx = self._detect_soft_short_onset(
                cycle_idx=cycle_idx, v_strip_fluct_v=v_strip_fluct, v_plate_fluct_v=v_plate_fluct,
                overpotential_mv=overpotential_mv, healthy_flucts_mv=state.healthy_flucts_mv,
                healthy_etas_mv=state.healthy_etas_mv, idx1=idx1, idx2=idx2, s_idx=s_idx, starts=starts,
                has_hard_or_pass=(hard_onset_idx is not None or pass_onset_idx is not None),
                passivation_locked=(tracker.failure_mode == "polarization_cut_off"),
            )

            tracker.record_events(
                cycle_idx, hard_onset_idx, pass_onset_idx, soft_onset_idx, t_arr, t_start,
                hard_cyc_num=hard_cyc_num, pass_cyc_num=pass_cyc_num,
                hard_reason=hard_reason, hard_detail=hard_detail,
                pass_reason=pass_reason, pass_detail=pass_detail,
            )

            if (
                hard_onset_idx is None
                and pass_onset_idx is None
                and soft_onset_idx is None
                and not is_collapsing
                and not is_running_away
            ):
                state.update_healthy(
                    cycle_idx=cycle_idx, overpotential_mv=overpotential_mv,
                    amp1_mv=amp1_mv, amp2_mv=amp2_mv, v_mid_cycle=v_mid_cycle, dc_ref_v=dc_ref_v,
                    v_strip_fluct_v=v_strip_fluct, v_plate_fluct_v=v_plate_fluct,
                    shape1=shape1, shape2=shape2, cyc_i_med=cyc_i_med, halves_same_j=halves_same_j,
                )

            cycle_idx += 1
            i_half += 2

        if tracker.failure_mode is None and i_half == n_halves - 1:
            self._evaluate_trailing_half_cycle(
                tw=tw, cycle_idx=cycle_idx, t_idx=i_half,
                short_thresh_v=short_thresh_v, runaway_abs_mv=runaway_abs_mv,
                state=state, tracker=tracker,
            )

        mean_overpotential = (
            float(np.mean([m.overpotential_mv for m in cycle_metrics])) if cycle_metrics else 0.0
        )
        mean_hysteresis = (
            float(np.mean([m.voltage_hysteresis_mv for m in cycle_metrics])) if cycle_metrics else 0.0
        )
        active_metrics = self._build_active_metrics(
            cycle_metrics,
            tracker,
            mean_overpotential,
            mean_hysteresis,
            active_bounds_h,
            active_total_pts,
            t_arr,
            t_start,
            t_active_start,
        )
        resolved_mode = tracker.failure_mode if tracker.failure_mode else "none"
        total_summary = TotalTestSummary(
            nominal_duration_hours=total_lifespan_h,
            total_data_points=len(t_arr),
            failure_mode=resolved_mode,
            failure_time_hours=tracker.failure_time_h,
            failure_cycle=tracker.failure_cycle,
            short_circuit_detected=tracker.short_detected,
            diagnostic_message=self._build_diagnostic_message(tracker, effective_short_mv),
        )

        return SymmetricCellAnalysis(
            total_cycles=len(cycle_metrics),
            total_lifespan_hours=total_lifespan_h,
            mean_overpotential_mv=round(mean_overpotential, 2),
            mean_hysteresis_mv=round(mean_hysteresis, 2),
            short_circuit_detected=tracker.short_detected,
            soft_short_detected=tracker.soft_short_detected,
            failure_cycle=tracker.failure_cycle,
            failure_time_hours=tracker.failure_time_h,
            failure_mode=resolved_mode,
            cycle_metrics=cycle_metrics,
            active_cycling_metrics=active_metrics,
            total_test_summary=total_summary,
        )


__all__ = ["SymmetricCellAnalyzer"]
