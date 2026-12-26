"""Zn||Zn symmetric cell galvanostatic plating/stripping analyzer."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, List, Optional, Tuple

import numpy as np

from analysis.techniques.galvanostatic.common import (
    compute_current_threshold,
    segment_polarity_half_cycles,
)
from models import (
    ActiveCyclingMetrics,
    NormalizedElectrochemicalData,
    SymmetricCellAnalysis,
    SymmetricCellCycleMetric,
    TotalTestSummary,
)


@dataclass
class _FailureTracker:
    """Chronological first-failure state machine for symmetric cells."""

    short_detected: bool = False
    soft_short_detected: bool = False
    failure_cycle: Optional[int] = None
    failure_time_h: Optional[float] = None
    failure_onset_s: Optional[float] = None
    failure_mode: Optional[str] = None

    def lock_first(
        self,
        mode: str,
        cyc_num: int,
        onset_idx: int,
        t_arr: np.ndarray[Any, Any],
        t_start: float,
    ) -> None:
        if self.failure_mode is not None:
            return
        self.failure_mode = mode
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
    ) -> None:
        # Mid-plateau hard short is NOT a soft short
        if hard_onset_idx is not None:
            self.short_detected = True
        elif soft_onset_idx is not None:
            self.soft_short_detected = True

        if self.failure_mode is not None:
            return

        if hard_onset_idx is not None and pass_onset_idx is not None:
            if hard_onset_idx <= pass_onset_idx:
                self.lock_first("dendritic_short", cyc_num, hard_onset_idx, t_arr, t_start)
            else:
                self.lock_first("polarization_cut_off", cyc_num, pass_onset_idx, t_arr, t_start)
        elif hard_onset_idx is not None:
            self.lock_first("dendritic_short", cyc_num, hard_onset_idx, t_arr, t_start)
        elif pass_onset_idx is not None:
            self.lock_first("polarization_cut_off", cyc_num, pass_onset_idx, t_arr, t_start)
        elif soft_onset_idx is not None:
            self.lock_first("soft_short", cyc_num, soft_onset_idx, t_arr, t_start)


def _extract_plateau_stats(
    v_arr: np.ndarray[Any, Any],
    p_from: int,
    p_to: int,
    start: int,
    end: int,
) -> Optional[Tuple[float, float]]:
    """Return `(median_v, std_v)` for a half-cycle plateau window with full-segment fallback."""
    plat = v_arr[p_from:p_to]
    fin = plat[np.isfinite(plat)]
    if len(fin) == 0:
        full = v_arr[start:end]
        fin = full[np.isfinite(full)]
    if len(fin) == 0:
        return None
    return float(np.median(fin)), float(np.std(fin))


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
    def _find_sustained_short_onset(
        v_arr: np.ndarray[Any, Any],
        seg_start: int,
        p_from: int,
        p_to: int,
        seg_end: int,
        short_thresh_v: float,
    ) -> Optional[int]:
        """
        Detect a sustained hard short inside a half-cycle and return its exact onset index.
        Decoupled from plateau standard deviation so mid-plateau hard drops are never masked as soft shorts,
        while ignoring isolated 1-2 point micro-oscillation crossings.
        """
        plat = v_arr[p_from:p_to]
        plat_fin = plat[np.isfinite(plat)]
        if len(plat_fin) > 0 and float(np.median(np.abs(plat_fin))) < short_thresh_v:
            seg = v_arr[seg_start:seg_end]
            low = np.where(np.isfinite(seg) & (np.abs(seg) < short_thresh_v))[0]
            return int(seg_start + low[0]) if len(low) > 0 else int(seg_start)

        scan_start = max(seg_start, p_from)
        if seg_end - scan_start < 2:
            return None

        seg_idx = np.arange(scan_start, seg_end)
        seg_v = v_arr[seg_idx]
        fin_mask = np.isfinite(seg_v)
        fin_idx = seg_idx[fin_mask]
        fin_abs = np.abs(seg_v[fin_mask])
        n_fin = len(fin_abs)
        if n_fin < 2:
            return None

        below = fin_abs < short_thresh_v
        if not np.any(below):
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
    ) -> Optional[int]:
        """Detect peak polarization cutoff exceedance (|V| >= cutoff_v) anywhere in the half-cycle."""
        if seg_end <= seg_start:
            return None
        seg_idx = np.arange(seg_start, seg_end)
        seg_v = v_arr[seg_idx]
        hits = seg_idx[np.isfinite(seg_v) & (np.abs(seg_v) >= cutoff_v)]
        return int(hits[0]) if len(hits) > 0 else None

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
        v_strip_std: float,
        v_plate_std: float,
        healthy_stds_mv: List[float],
        idx1: int,
        idx2: int,
        s_idx: int,
        starts: np.ndarray[Any, Any],
        has_hard_or_pass: bool,
    ) -> Optional[int]:
        if cycle_idx <= 3:
            if not has_hard_or_pass:
                healthy_stds_mv.append(max(v_strip_std, v_plate_std) * 1000.0)
            return None

        baseline_std_mv = float(np.median(healthy_stds_mv)) if healthy_stds_mv else 0.0
        soft_thresh_mv = max(5.0 * self.noise_factor, baseline_std_mv * self.noise_factor)
        s_noisy = (v_strip_std * 1000.0) > soft_thresh_mv
        p_noisy = (v_plate_std * 1000.0) > soft_thresh_mv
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
        total_lifespan_h: float,
        t_arr: np.ndarray[Any, Any],
        t_start: float,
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
            active_lifespan = (
                round(tracker.failure_time_h, 2)
                if tracker.failure_time_h is not None
                else total_lifespan_h
            )
            cutoff_s = (
                tracker.failure_onset_s
                if tracker.failure_onset_s is not None
                else (t_start + active_lifespan * 3600.0)
            )
            active_pts = int(np.sum(np.isfinite(t_arr) & (t_arr <= cutoff_s))) if len(t_arr) > 0 else 0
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
                active_lifespan_hours=total_lifespan_h,
                active_cycles=len(cycle_metrics),
                data_points=len(t_arr),
                performance_score=round(total_lifespan_h / (1.0 + active_overpot / 50.0), 3),
            )

        return ActiveCyclingMetrics(
            mean_overpotential_mv=None,
            mean_hysteresis_mv=None,
            active_lifespan_hours=0.0,
            active_cycles=0,
            data_points=0,
            performance_score=0.0,
        )

    def _build_diagnostic_message(self, tracker: _FailureTracker) -> str:
        ft = tracker.failure_time_h if tracker.failure_time_h is not None else 0.0
        if tracker.failure_mode == "dendritic_short":
            return (
                f"Dendrite Short-Circuit Detected at {ft:.1f} h "
                f"(Cycle {tracker.failure_cycle}) - Potential < {self.short_mv:.1f} mV"
            )
        if tracker.failure_mode == "soft_short":
            prog_note = " (progressed to hard short later)" if tracker.short_detected else ""
            return (
                f"Soft-Short / Voltage Micro-Oscillation Detected at {ft:.1f} h "
                f"(Cycle {tracker.failure_cycle}){prog_note}"
            )
        if tracker.failure_mode == "polarization_cut_off":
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

        short_thresh_v = self.short_mv / 1000.0
        cycle_metrics: List[SymmetricCellCycleMetric] = []
        healthy_stds_mv: List[float] = []
        tracker = _FailureTracker()

        cycle_idx = 1
        i_half = 0
        while i_half < len(pols) - 1:
            if pols[i_half] == pols[i_half + 1]:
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
                i_half += 2
                continue

            v_strip_med, v_strip_std = strip_stats
            v_plate_med, v_plate_std = plate_stats
            overpotential_mv = abs(v_strip_med - v_plate_med) / 2.0 * 1000.0
            hysteresis_mv = abs(v_strip_med - v_plate_med) * 1000.0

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

            hard_onset_idx = self._find_sustained_short_onset(
                v_arr, int(starts[idx1]), int(p_froms[idx1]), int(p_tos[idx1]), int(ends[idx1]), short_thresh_v
            )
            if hard_onset_idx is None:
                hard_onset_idx = self._find_sustained_short_onset(
                    v_arr, int(starts[idx2]), int(p_froms[idx2]), int(p_tos[idx2]), int(ends[idx2]), short_thresh_v
                )
            if hard_onset_idx is None and overpotential_mv < self.short_mv:
                cyc_v = v_arr[int(starts[idx1]) : int(ends[idx2])]
                low_pts = np.where(np.isfinite(cyc_v) & (np.abs(cyc_v) < short_thresh_v))[0]
                hard_onset_idx = (
                    int(starts[idx1] + low_pts[0]) if len(low_pts) > 0 else int(starts[idx1])
                )

            pass_onset_idx = self._find_passivation_onset(
                v_arr, int(starts[idx1]), int(ends[idx1]), self.cutoff_v
            )
            if pass_onset_idx is None:
                pass_onset_idx = self._find_passivation_onset(
                    v_arr, int(starts[idx2]), int(ends[idx2]), self.cutoff_v
                )

            soft_onset_idx = self._detect_soft_short_onset(
                cycle_idx=cycle_idx,
                v_strip_std=v_strip_std,
                v_plate_std=v_plate_std,
                healthy_stds_mv=healthy_stds_mv,
                idx1=idx1,
                idx2=idx2,
                s_idx=s_idx,
                starts=starts,
                has_hard_or_pass=(hard_onset_idx is not None or pass_onset_idx is not None),
            )

            tracker.record_events(cycle_idx, hard_onset_idx, pass_onset_idx, soft_onset_idx, t_arr, t_start)
            cycle_idx += 1
            i_half += 2

        # Check trailing unpaired half-cycle for cycler-aborted passivation or hard short
        if tracker.failure_mode is None and i_half == len(pols) - 1:
            t_idx = i_half
            hard_onset_idx = self._find_sustained_short_onset(
                v_arr, int(starts[t_idx]), int(p_froms[t_idx]), int(p_tos[t_idx]), int(ends[t_idx]), short_thresh_v
            )
            pass_onset_idx = self._find_passivation_onset(
                v_arr, int(starts[t_idx]), int(ends[t_idx]), self.cutoff_v
            )
            tracker.record_events(cycle_idx, hard_onset_idx, pass_onset_idx, None, t_arr, t_start)

        mean_overpotential = (
            float(np.mean([m.overpotential_mv for m in cycle_metrics])) if cycle_metrics else 0.0
        )
        mean_hysteresis = (
            float(np.mean([m.voltage_hysteresis_mv for m in cycle_metrics])) if cycle_metrics else 0.0
        )
        active_metrics = self._build_active_metrics(
            cycle_metrics, tracker, mean_overpotential, mean_hysteresis, total_lifespan_h, t_arr, t_start
        )
        resolved_mode = tracker.failure_mode if tracker.failure_mode else "none"
        total_summary = TotalTestSummary(
            nominal_duration_hours=total_lifespan_h,
            total_data_points=len(t_arr),
            failure_mode=resolved_mode,
            failure_time_hours=tracker.failure_time_h,
            failure_cycle=tracker.failure_cycle,
            short_circuit_detected=tracker.short_detected,
            diagnostic_message=self._build_diagnostic_message(tracker),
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
