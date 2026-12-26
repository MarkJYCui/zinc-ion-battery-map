"""Zn||Zn symmetric cell galvanostatic plating/stripping analyzer."""

from __future__ import annotations

from dataclasses import dataclass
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

        # Compute active cycling time bounds strictly excluding leading and trailing OCV rest
        t_active_start = t_start
        t_active_end = t_end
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
        healthy_flucts_mv: List[float] = []
        healthy_etas_mv: List[float] = []
        initial_healthy_etas_mv: List[float] = []
        healthy_mids_v: List[float] = []
        healthy_i_ma: Optional[float] = None

        collapsed_half_run = 0
        collapsed_run_onset: Optional[Tuple[int, int, str]] = None
        runaway_half_run = 0
        runaway_run_onset: Optional[Tuple[int, int, str]] = None

        tracker = _FailureTracker()
        n_halves = len(pols)

        cycle_idx = 1
        i_half = 0
        while i_half < n_halves - 1:
            if pols[i_half] == pols[i_half + 1]:
                # Audit skipped same-polarity sub-segment before advancing so shorts/passivation inside it are never missed
                if tracker.failure_mode is None:
                    dc_skip = float(np.median(healthy_mids_v[-5:])) if healthy_mids_v else 0.0
                    skip_hard = self._find_sustained_short_onset(
                        v_arr,
                        int(starts[i_half]),
                        int(p_froms[i_half]),
                        int(p_tos[i_half]),
                        int(ends[i_half]),
                        short_thresh_v,
                        dc_offset_v=dc_skip,
                    )
                    skip_pass = self._find_passivation_onset(
                        v_arr,
                        int(starts[i_half]),
                        int(ends[i_half]),
                        self.cutoff_v,
                        is_final_segment=(i_half == n_halves - 1),
                    )
                    if skip_hard is not None or skip_pass is not None:
                        tracker.record_events(
                            cycle_idx, skip_hard, skip_pass, None, t_arr, t_start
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
                i_med1 > 0.0
                and i_med2 > 0.0
                and abs(i_med1 - i_med2) <= 0.15 * max(i_med1, i_med2)
            )
            same_rate_as_baseline = (
                halves_same_j
                and healthy_i_ma is not None
                and healthy_i_ma > 0.0
                and 0.85 <= (cyc_i_med / healthy_i_ma) <= 1.15
            )
            if healthy_i_ma is not None and halves_same_j and not same_rate_as_baseline:
                # Rate-capability step change detected: reset rate-dependent rolling baselines
                healthy_etas_mv.clear()
                initial_healthy_etas_mv.clear()
                healthy_flucts_mv.clear()
                collapsed_half_run = 0
                collapsed_run_onset = None
                runaway_half_run = 0
                runaway_run_onset = None
                healthy_i_ma = cyc_i_med

            # Determine DC-offset reference for hard-short checks
            if healthy_mids_v:
                rolling_dc_v = float(np.median(healthy_mids_v[-5:]))
                dc_ref_v = rolling_dc_v
            else:
                # Cycle 1 DC-offset guard: suppress single-polarity flat near-0V plateau when
                # paired opposite-polarity plateau is large and DC-centered amplitude is healthy.
                dc_ref_v = 0.0
                if (
                    overpotential_mv >= max(2.0 * effective_short_mv, 10.0)
                    and max(abs(v_strip_med), abs(v_plate_med)) >= 3.0 * short_thresh_v
                ):
                    mid_drop_1 = self._find_sustained_short_onset(
                        v_arr,
                        int(starts[idx1]),
                        int(p_froms[idx1]),
                        int(p_tos[idx1]),
                        int(ends[idx1]),
                        short_thresh_v,
                        allow_whole_plateau=False,
                    )
                    mid_drop_2 = self._find_sustained_short_onset(
                        v_arr,
                        int(starts[idx2]),
                        int(p_froms[idx2]),
                        int(p_tos[idx2]),
                        int(ends[idx2]),
                        short_thresh_v,
                        allow_whole_plateau=False,
                    )
                    if mid_drop_1 is None and mid_drop_2 is None:
                        dc_ref_v = v_mid_cycle

            hard_cyc_num = cycle_idx
            hard_reason = "hard_short"
            hard_detail: Optional[str] = None
            hard_onset_idx = self._find_sustained_short_onset(
                v_arr,
                int(starts[idx1]),
                int(p_froms[idx1]),
                int(p_tos[idx1]),
                int(ends[idx1]),
                short_thresh_v,
                dc_offset_v=dc_ref_v,
            )
            if hard_onset_idx is None:
                hard_onset_idx = self._find_sustained_short_onset(
                    v_arr,
                    int(starts[idx2]),
                    int(p_froms[idx2]),
                    int(p_tos[idx2]),
                    int(ends[idx2]),
                    short_thresh_v,
                    dc_offset_v=dc_ref_v,
                )
            if hard_onset_idx is None and overpotential_mv < effective_short_mv:
                cyc_v = v_arr[int(starts[idx1]) : int(ends[idx2])]
                low_pts = np.where(np.isfinite(cyc_v) & (np.abs(cyc_v - dc_ref_v) < short_thresh_v))[0]
                hard_onset_idx = (
                    int(starts[idx1] + low_pts[0]) if len(low_pts) > 0 else int(starts[idx1])
                )

            v1_med = v_strip_med if idx1 == s_idx else v_plate_med
            v2_med = v_plate_med if idx1 == s_idx else v_strip_med
            amp1_mv = abs(v1_med - dc_ref_v) * 1000.0
            amp2_mv = abs(v2_med - dc_ref_v) * 1000.0

            # Constant-|j| resistive / partial ohmic short check (>= 60% sustained drop over >= 2 half-cycles)
            rolling_eta_mv = float(np.median(healthy_etas_mv[-5:])) if healthy_etas_mv else 0.0
            is_collapsing = False
            if (
                hard_onset_idx is None
                and same_rate_as_baseline
                and len(healthy_etas_mv) >= 2
                and rolling_eta_mv >= 15.0
            ):
                collapse_thresh_mv = 0.40 * rolling_eta_mv
                collapse_thresh_v = collapse_thresh_mv / 1000.0
                for h_idx, h_amp_mv in ((idx1, amp1_mv), (idx2, amp2_mv)):
                    if h_amp_mv <= collapse_thresh_mv:
                        is_collapsing = True
                        if collapsed_half_run == 0:
                            drop_idx = self._find_sustained_short_onset(
                                v_arr,
                                int(starts[h_idx]),
                                int(p_froms[h_idx]),
                                int(p_tos[h_idx]),
                                int(ends[h_idx]),
                                collapse_thresh_v,
                                dc_offset_v=dc_ref_v,
                            )
                            onset_i = int(drop_idx) if drop_idx is not None else int(starts[h_idx])
                            drop_pct = max(0.0, (1.0 - h_amp_mv / rolling_eta_mv) * 100.0)
                            detail_msg = (
                                f"Overpotential collapsed {drop_pct:.0f}% "
                                f"({rolling_eta_mv:.1f} -> {h_amp_mv:.1f} mV)"
                            )
                            collapsed_run_onset = (cycle_idx, onset_i, detail_msg)
                        collapsed_half_run += 1
                        if collapsed_half_run >= 2 and hard_onset_idx is None and collapsed_run_onset is not None:
                            hard_cyc_num, hard_onset_idx, hard_detail = collapsed_run_onset
                            hard_reason = "resistive_short"
                    else:
                        collapsed_half_run = 0
                        collapsed_run_onset = None
            else:
                collapsed_half_run = 0
                collapsed_run_onset = None

            # Passivation check: sustained |V| >= cutoff_v OR constant-|j| sustained >5x runaway above threshold
            pass_cyc_num = cycle_idx
            pass_reason = "cutoff"
            pass_detail: Optional[str] = None
            pass_onset_idx = self._find_passivation_onset(
                v_arr,
                int(starts[idx1]),
                int(ends[idx1]),
                self.cutoff_v,
                is_final_segment=(idx1 == n_halves - 1),
            )
            if pass_onset_idx is None:
                pass_onset_idx = self._find_passivation_onset(
                    v_arr,
                    int(starts[idx2]),
                    int(ends[idx2]),
                    self.cutoff_v,
                    is_final_segment=(idx2 == n_halves - 1),
                )

            is_running_away = False
            if pass_onset_idx is None and same_rate_as_baseline and initial_healthy_etas_mv:
                initial_eta_mv = float(min(initial_healthy_etas_mv))
                runaway_thresh_mv = max(runaway_abs_mv, 5.0 * initial_eta_mv)
                runaway_thresh_v = runaway_thresh_mv / 1000.0
                for h_idx, h_amp_mv in ((idx1, amp1_mv), (idx2, amp2_mv)):
                    if h_amp_mv >= runaway_thresh_mv:
                        is_running_away = True
                        if runaway_half_run == 0:
                            onset_i = _first_exceedance_idx(
                                v_arr, int(starts[h_idx]), int(ends[h_idx]), runaway_thresh_v, dc_ref_v
                            )
                            growth_x = h_amp_mv / max(initial_eta_mv, 1e-6)
                            detail_msg = (
                                f"Overpotential grew {growth_x:.1f}x "
                                f"({initial_eta_mv:.1f} -> {h_amp_mv:.1f} mV)"
                            )
                            runaway_run_onset = (cycle_idx, onset_i, detail_msg)
                        runaway_half_run += 1
                        if runaway_half_run >= 2 and pass_onset_idx is None and runaway_run_onset is not None:
                            pass_cyc_num, pass_onset_idx, pass_detail = runaway_run_onset
                            pass_reason = "runaway"
                    elif (
                        h_amp_mv >= 0.70 * runaway_thresh_mv
                        and _has_sustained_runaway_tail(
                            v_arr, int(starts[h_idx]), int(ends[h_idx]), runaway_thresh_v, dc_ref_v
                        )
                    ):
                        # Exponential ramp crossed runaway_thresh_v in this half-cycle's tail;
                        # count as onset=1 so sustained exceedance in the next half-cycle locks cleanly.
                        is_running_away = True
                        if runaway_half_run == 0:
                            onset_i = _first_exceedance_idx(
                                v_arr, int(starts[h_idx]), int(ends[h_idx]), runaway_thresh_v, dc_ref_v
                            )
                            growth_x = runaway_thresh_mv / max(initial_eta_mv, 1e-6)
                            detail_msg = (
                                f"Overpotential grew >={growth_x:.1f}x "
                                f"({initial_eta_mv:.1f} -> >={runaway_thresh_mv:.1f} mV)"
                            )
                            runaway_run_onset = (cycle_idx, onset_i, detail_msg)
                            runaway_half_run = 1
                    else:
                        runaway_half_run = 0
                        runaway_run_onset = None
            else:
                runaway_half_run = 0
                runaway_run_onset = None

            soft_onset_idx = self._detect_soft_short_onset(
                cycle_idx=cycle_idx,
                v_strip_fluct_v=v_strip_fluct,
                v_plate_fluct_v=v_plate_fluct,
                overpotential_mv=overpotential_mv,
                healthy_flucts_mv=healthy_flucts_mv,
                healthy_etas_mv=healthy_etas_mv,
                idx1=idx1,
                idx2=idx2,
                s_idx=s_idx,
                starts=starts,
                has_hard_or_pass=(hard_onset_idx is not None or pass_onset_idx is not None),
                passivation_locked=(tracker.failure_mode == "polarization_cut_off"),
            )

            tracker.record_events(
                cycle_idx,
                hard_onset_idx,
                pass_onset_idx,
                soft_onset_idx,
                t_arr,
                t_start,
                hard_cyc_num=hard_cyc_num,
                pass_cyc_num=pass_cyc_num,
                hard_reason=hard_reason,
                hard_detail=hard_detail,
                pass_reason=pass_reason,
                pass_detail=pass_detail,
            )

            # Update rolling healthy references only on clean, non-failing, non-anomalous cycles
            if (
                hard_onset_idx is None
                and pass_onset_idx is None
                and soft_onset_idx is None
                and not is_collapsing
                and not is_running_away
            ):
                if healthy_i_ma is None and halves_same_j:
                    healthy_i_ma = cyc_i_med
                init_ref = min(initial_healthy_etas_mv) if initial_healthy_etas_mv else overpotential_mv
                if not initial_healthy_etas_mv:
                    # On fast Cycle-1 passivation ramps, anchor to the lower half-cycle amplitude
                    seed_eta = min(amp1_mv, overpotential_mv) if amp2_mv > 1.3 * max(amp1_mv, 1e-6) else overpotential_mv
                    initial_healthy_etas_mv.append(seed_eta)
                elif len(initial_healthy_etas_mv) < 3 and overpotential_mv <= 1.5 * init_ref:
                    initial_healthy_etas_mv.append(overpotential_mv)

                if not healthy_etas_mv or (
                    overpotential_mv >= 0.5 * rolling_eta_mv and overpotential_mv <= 2.5 * init_ref
                ):
                    healthy_etas_mv.append(overpotential_mv)
                if not healthy_mids_v or abs(v_mid_cycle - dc_ref_v) <= max(0.010, 0.35 * (overpotential_mv / 1000.0)):
                    healthy_mids_v.append(v_mid_cycle)
                if cycle_idx > 3:
                    healthy_flucts_mv.append(max(v_strip_fluct, v_plate_fluct) * 1000.0)

            cycle_idx += 1
            i_half += 2

        # Check trailing unpaired half-cycle for cycler-aborted passivation, hard short, or sustained collapse/runaway
        if tracker.failure_mode is None and i_half == n_halves - 1:
            t_idx = i_half
            dc_tail = float(np.median(healthy_mids_v[-5:])) if healthy_mids_v else 0.0
            t_hard_cyc = cycle_idx
            t_hard_reason = "hard_short"
            t_hard_detail: Optional[str] = None
            hard_onset_idx = self._find_sustained_short_onset(
                v_arr,
                int(starts[t_idx]),
                int(p_froms[t_idx]),
                int(p_tos[t_idx]),
                int(ends[t_idx]),
                short_thresh_v,
                dc_offset_v=dc_tail,
            )
            t_pass_cyc = cycle_idx
            t_pass_reason = "cutoff"
            t_pass_detail: Optional[str] = None
            pass_onset_idx = self._find_passivation_onset(
                v_arr,
                int(starts[t_idx]),
                int(ends[t_idx]),
                self.cutoff_v,
                is_final_segment=True,
            )

            tail_stats = _extract_plateau_stats(
                v_arr, int(p_froms[t_idx]), int(p_tos[t_idx]), int(starts[t_idx]), int(ends[t_idx])
            )
            tail_i_med = _segment_median_abs_current(i_arr, int(starts[t_idx]), int(ends[t_idx]))
            tail_same_rate = (
                healthy_i_ma is not None
                and healthy_i_ma > 0.0
                and 0.85 <= (tail_i_med / healthy_i_ma) <= 1.15
            )
            if tail_stats is not None and tail_same_rate:
                tail_amp_mv = abs(tail_stats[0] - dc_tail) * 1000.0
                rolling_eta_mv = float(np.median(healthy_etas_mv[-5:])) if healthy_etas_mv else 0.0
                if (
                    hard_onset_idx is None
                    and collapsed_half_run == 1
                    and collapsed_run_onset is not None
                    and rolling_eta_mv >= 15.0
                    and tail_amp_mv <= 0.40 * rolling_eta_mv
                ):
                    t_hard_cyc, hard_onset_idx, t_hard_detail = collapsed_run_onset
                    t_hard_reason = "resistive_short"
                if (
                    pass_onset_idx is None
                    and runaway_half_run == 1
                    and runaway_run_onset is not None
                    and initial_healthy_etas_mv
                ):
                    runaway_thresh_mv = max(runaway_abs_mv, 5.0 * float(min(initial_healthy_etas_mv)))
                    if tail_amp_mv >= runaway_thresh_mv:
                        t_pass_cyc, pass_onset_idx, t_pass_detail = runaway_run_onset
                        t_pass_reason = "runaway"

            tracker.record_events(
                cycle_idx,
                hard_onset_idx,
                pass_onset_idx,
                None,
                t_arr,
                t_start,
                hard_cyc_num=t_hard_cyc,
                pass_cyc_num=t_pass_cyc,
                hard_reason=t_hard_reason,
                hard_detail=t_hard_detail,
                pass_reason=t_pass_reason,
                pass_detail=t_pass_detail,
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
