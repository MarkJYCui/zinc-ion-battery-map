"""
Galvanostatic Cycling Analysis for Aqueous Zinc-Ion Batteries (ZIB).
Analyzes:
1. Zn||Zn symmetric cells (overpotential, hysteresis, lifetime, dendrite hard/soft-short & passivation detection).
2. Zn||Cu / Zn||Ti asymmetric half-cells (Coulombic Efficiency CE, signed nucleation overpotential).
3. Zn||Cathode full cells (capacity retention, rate capability, CE, and contiguous-segment Energy Efficiency).
"""

import math
from typing import List, Optional, Dict, Any, Tuple
import numpy as np

from models import (
    NormalizedElectrochemicalData,
    SymmetricCellCycleMetric,
    ActiveCyclingMetrics,
    TotalTestSummary,
    SymmetricCellAnalysis,
    AsymmetricHalfCellCycleMetric,
    AsymmetricHalfCellAnalysis,
    FullCellAnalysis,
)
from analysis.processing.math_engine import MathEngine


def _split_contiguous_runs(indices: np.ndarray) -> List[np.ndarray]:
    """Split a sorted 1D array of integer sample indices into contiguous index runs."""
    if len(indices) == 0:
        return []
    breaks = np.where(np.diff(indices) != 1)[0] + 1
    return [run for run in np.split(indices, breaks) if len(run) > 0]


def _integrate_energy_segments(
    v_arr: np.ndarray,
    i_arr: np.ndarray,
    t_arr: np.ndarray,
    runs: List[np.ndarray],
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


def _infer_cycles_from_polarity(i_arr: np.ndarray, i_thresh: float = 0.005) -> np.ndarray:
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


class SymmetricCellAnalyzer:
    """Evaluates zinc plating/stripping reversibility and lifetime in symmetric cells."""

    def __init__(
        self,
        short_circuit_threshold_mv: float = 5.0,
        polarization_cutoff_v: float = 1.0,
        noise_threshold_factor: float = 3.0,
    ):
        self.short_mv = float(short_circuit_threshold_mv)
        self.cutoff_v = float(polarization_cutoff_v)
        self.noise_factor = float(noise_threshold_factor)

    @staticmethod
    def _find_sustained_short_onset(
        v_arr: np.ndarray,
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
        # 1. Entire plateau already collapsed below short threshold
        plat = v_arr[p_from:p_to]
        plat_fin = plat[np.isfinite(plat)]
        if len(plat_fin) > 0 and float(np.median(np.abs(plat_fin))) < short_thresh_v:
            seg = v_arr[seg_start:seg_end]
            low = np.where(np.isfinite(seg) & (np.abs(seg) < short_thresh_v))[0]
            return int(seg_start + low[0]) if len(low) > 0 else int(seg_start)

        # 2. Sustained mid-plateau or late-step drop from p_from to seg_end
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

        # Locate contiguous True runs in `below`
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
        v_arr: np.ndarray,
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
                total_data_points=len(t_arr),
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

        fin_i = i_arr[np.isfinite(i_arr)]
        max_abs_i = float(np.max(np.abs(fin_i))) if len(fin_i) > 0 else 0.0
        i_thresh = min(0.005, 0.05 * max_abs_i) if max_abs_i > 0 else 0.005

        polarity = np.where(
            np.isfinite(i_arr) & (i_arr > i_thresh),
            1,
            np.where(np.isfinite(i_arr) & (i_arr < -i_thresh), -1, 0),
        )
        transitions = np.where(polarity[:-1] != polarity[1:])[0]
        segment_indices = [0] + (transitions + 1).tolist() + [len(v_arr)]

        cycle_metrics: List[SymmetricCellCycleMetric] = []
        short_detected = False
        soft_short_detected = False
        failure_cycle: Optional[int] = None
        failure_time_h: Optional[float] = None
        failure_onset_s: Optional[float] = None
        failure_mode: Optional[str] = None

        half_cycles: List[Tuple[int, int, int]] = []
        for s_start, s_end in zip(segment_indices[:-1], segment_indices[1:]):
            if s_end - s_start < 2:
                continue
            seg_pol = int(polarity[s_start + (s_end - s_start) // 2])
            if seg_pol != 0:
                half_cycles.append((seg_pol, int(s_start), int(s_end)))

        if len(half_cycles) > 0:
            hc_arr = np.array(half_cycles, dtype=int)
            pols, starts, ends = hc_arr[:, 0], hc_arr[:, 1], hc_arr[:, 2]
            spans = ends - starts
            p_froms = starts + (0.2 * spans).astype(int)
            p_tos = np.maximum(starts + (0.8 * spans).astype(int), p_froms + 1)
            p_tos = np.minimum(p_tos, ends)
        else:
            pols = starts = ends = p_froms = p_tos = np.array([], dtype=int)

        short_thresh_v = self.short_mv / 1000.0
        healthy_stds_mv: List[float] = []

        def _lock_failure(mode: str, cyc_num: int, onset_idx: int) -> None:
            nonlocal failure_mode, failure_cycle, failure_onset_s, failure_time_h
            if failure_mode is not None:
                return
            failure_mode = mode
            failure_cycle = cyc_num
            if 0 <= onset_idx < len(t_arr) and math.isfinite(float(t_arr[onset_idx])):
                failure_onset_s = float(t_arr[onset_idx])
            else:
                failure_onset_s = t_start
            failure_time_h = round(max(0.0, (failure_onset_s - t_start) / 3600.0), 2)

        cycle_idx = 1
        i_half = 0
        while i_half < len(pols) - 1:
            if pols[i_half] != pols[i_half + 1]:
                idx1, idx2 = i_half, i_half + 1
                if pols[idx1] > 0:
                    s_idx, p_idx = idx1, idx2
                else:
                    p_idx, s_idx = idx1, idx2

                # NaN-safe plateau extraction avoiding transition zero-crossings
                v_strip_raw = v_arr[p_froms[s_idx] : p_tos[s_idx]]
                v_plate_raw = v_arr[p_froms[p_idx] : p_tos[p_idx]]
                v_strip = v_strip_raw[np.isfinite(v_strip_raw)]
                v_plate = v_plate_raw[np.isfinite(v_plate_raw)]

                if len(v_strip) == 0:
                    full_s = v_arr[starts[s_idx] : ends[s_idx]]
                    v_strip = full_s[np.isfinite(full_s)]
                if len(v_plate) == 0:
                    full_p = v_arr[starts[p_idx] : ends[p_idx]]
                    v_plate = full_p[np.isfinite(full_p)]

                if len(v_strip) == 0 or len(v_plate) == 0:
                    i_half += 2
                    continue

                v_strip_med = float(np.median(v_strip))
                v_strip_std = float(np.std(v_strip))
                v_plate_med = float(np.median(v_plate))
                v_plate_std = float(np.std(v_plate))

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

                # 1. Sustained hard dendrite short check (chronological across idx1 then idx2, decoupled from soft_short)
                hard_onset_idx = self._find_sustained_short_onset(
                    v_arr, starts[idx1], p_froms[idx1], p_tos[idx1], ends[idx1], short_thresh_v
                )
                if hard_onset_idx is None:
                    hard_onset_idx = self._find_sustained_short_onset(
                        v_arr, starts[idx2], p_froms[idx2], p_tos[idx2], ends[idx2], short_thresh_v
                    )
                if hard_onset_idx is None and overpotential_mv < self.short_mv:
                    cyc_v = v_arr[starts[idx1] : ends[idx2]]
                    low_pts = np.where(np.isfinite(cyc_v) & (np.abs(cyc_v) < short_thresh_v))[0]
                    hard_onset_idx = (
                        int(starts[idx1] + low_pts[0]) if len(low_pts) > 0 else int(starts[idx1])
                    )

                # 2. Peak passivation cutoff check (chronological across full half-cycles)
                pass_onset_idx = self._find_passivation_onset(
                    v_arr, starts[idx1], ends[idx1], self.cutoff_v
                )
                if pass_onset_idx is None:
                    pass_onset_idx = self._find_passivation_onset(
                        v_arr, starts[idx2], ends[idx2], self.cutoff_v
                    )

                # 3. Soft-short voltage micro-oscillation check wired to noise_threshold_factor
                is_soft_short = False
                soft_onset_idx: Optional[int] = None
                if cycle_idx > 3:
                    baseline_std_mv = float(np.median(healthy_stds_mv)) if healthy_stds_mv else 0.0
                    soft_thresh_mv = max(
                        5.0 * self.noise_factor,
                        baseline_std_mv * self.noise_factor,
                    )
                    s_noisy = (v_strip_std * 1000.0) > soft_thresh_mv
                    p_noisy = (v_plate_std * 1000.0) > soft_thresh_mv
                    if s_noisy or p_noisy:
                        is_soft_short = True
                        if idx1 == s_idx:
                            first_noisy_idx = idx1 if s_noisy else idx2
                        else:
                            first_noisy_idx = idx1 if p_noisy else idx2
                        soft_onset_idx = int(starts[first_noisy_idx])
                elif hard_onset_idx is None and pass_onset_idx is None:
                    healthy_stds_mv.append(max(v_strip_std, v_plate_std) * 1000.0)

                # Update cumulative detection flags (mid-plateau hard short is NOT a soft short)
                if hard_onset_idx is not None:
                    short_detected = True
                elif is_soft_short:
                    soft_short_detected = True

                # Lock FIRST failure event chronologically without ever overwriting an earlier failure
                if failure_mode is None:
                    if hard_onset_idx is not None and pass_onset_idx is not None:
                        if hard_onset_idx <= pass_onset_idx:
                            _lock_failure("dendritic_short", cycle_idx, hard_onset_idx)
                        else:
                            _lock_failure("polarization_cut_off", cycle_idx, pass_onset_idx)
                    elif hard_onset_idx is not None:
                        _lock_failure("dendritic_short", cycle_idx, hard_onset_idx)
                    elif pass_onset_idx is not None:
                        _lock_failure("polarization_cut_off", cycle_idx, pass_onset_idx)
                    elif is_soft_short and soft_onset_idx is not None:
                        _lock_failure("soft_short", cycle_idx, soft_onset_idx)

                cycle_idx += 1
                i_half += 2
            else:
                i_half += 1

        # Check trailing unpaired half-cycle for cycler-aborted passivation or hard short
        if failure_mode is None and i_half == len(pols) - 1:
            t_idx = i_half
            hard_onset_idx = self._find_sustained_short_onset(
                v_arr, starts[t_idx], p_froms[t_idx], p_tos[t_idx], ends[t_idx], short_thresh_v
            )
            pass_onset_idx = self._find_passivation_onset(
                v_arr, starts[t_idx], ends[t_idx], self.cutoff_v
            )
            if hard_onset_idx is not None:
                short_detected = True
            if hard_onset_idx is not None and pass_onset_idx is not None:
                if hard_onset_idx <= pass_onset_idx:
                    _lock_failure("dendritic_short", cycle_idx, hard_onset_idx)
                else:
                    _lock_failure("polarization_cut_off", cycle_idx, pass_onset_idx)
            elif hard_onset_idx is not None:
                _lock_failure("dendritic_short", cycle_idx, hard_onset_idx)
            elif pass_onset_idx is not None:
                _lock_failure("polarization_cut_off", cycle_idx, pass_onset_idx)

        mean_overpotential = (
            float(np.mean([m.overpotential_mv for m in cycle_metrics])) if cycle_metrics else 0.0
        )
        mean_hysteresis = (
            float(np.mean([m.voltage_hysteresis_mv for m in cycle_metrics]))
            if cycle_metrics
            else 0.0
        )

        # Dual-tier metrics calculation (strictly isolating pre-failure healthy cycling)
        active_overpot: Optional[float]
        active_hyst: Optional[float]
        if failure_cycle is not None and failure_cycle > 0:
            active_cycles_list = [m for m in cycle_metrics if m.cycle_number < failure_cycle]
            if not active_cycles_list:
                # Cycle-1 instant failure (0 active cycles): mask overpotential so BO never exploits dead shorts
                active_overpot = None
                active_hyst = None
                active_lifespan = 0.0
                active_pts = 0
                active_count = 0
                performance_score = 0.0
            else:
                active_overpot = round(
                    float(np.mean([m.overpotential_mv for m in active_cycles_list])), 2
                )
                active_hyst = round(
                    float(np.mean([m.voltage_hysteresis_mv for m in active_cycles_list])), 2
                )
                active_lifespan = (
                    round(failure_time_h, 2) if failure_time_h is not None else total_lifespan_h
                )
                cutoff_s = (
                    failure_onset_s
                    if failure_onset_s is not None
                    else (t_start + active_lifespan * 3600.0)
                )
                active_pts = (
                    int(np.sum(np.isfinite(t_arr) & (t_arr <= cutoff_s))) if len(t_arr) > 0 else 0
                )
                active_count = len(active_cycles_list)
                performance_score = round(active_lifespan / (1.0 + active_overpot / 50.0), 3)
        elif cycle_metrics:
            active_overpot = round(mean_overpotential, 2)
            active_hyst = round(mean_hysteresis, 2)
            active_lifespan = total_lifespan_h
            active_pts = len(t_arr)
            active_count = len(cycle_metrics)
            performance_score = round(active_lifespan / (1.0 + active_overpot / 50.0), 3)
        else:
            active_overpot = None
            active_hyst = None
            active_lifespan = 0.0
            active_pts = 0
            active_count = 0
            performance_score = 0.0

        active_metrics = ActiveCyclingMetrics(
            mean_overpotential_mv=active_overpot,
            mean_hysteresis_mv=active_hyst,
            active_lifespan_hours=active_lifespan,
            active_cycles=active_count,
            data_points=active_pts,
            performance_score=performance_score,
        )

        # Diagnostic message driven strictly by the locked first failure mode
        if failure_mode == "dendritic_short":
            diag_msg = (
                f"Dendrite Short-Circuit Detected at {failure_time_h:.1f} h "
                f"(Cycle {failure_cycle}) - Potential < {self.short_mv:.1f} mV"
            )
        elif failure_mode == "soft_short":
            prog_note = " (progressed to hard short later)" if short_detected else ""
            diag_msg = (
                f"Soft-Short / Voltage Micro-Oscillation Detected at {failure_time_h:.1f} h "
                f"(Cycle {failure_cycle}){prog_note}"
            )
        elif failure_mode == "polarization_cut_off":
            diag_msg = (
                f"Polarization Cutoff Exceeded (Byproduct Passivation) at {failure_time_h:.1f} h "
                f"(Cycle {failure_cycle}) - Potential >= {self.cutoff_v:.1f} V"
            )
        else:
            diag_msg = "Stable cycling completed without failure"

        total_summary = TotalTestSummary(
            nominal_duration_hours=total_lifespan_h,
            total_data_points=len(t_arr),
            failure_mode=failure_mode if failure_mode else "none",
            failure_time_hours=failure_time_h,
            failure_cycle=failure_cycle,
            short_circuit_detected=short_detected,
            diagnostic_message=diag_msg,
        )

        return SymmetricCellAnalysis(
            total_cycles=len(cycle_metrics),
            total_lifespan_hours=total_lifespan_h,
            mean_overpotential_mv=round(mean_overpotential, 2),
            mean_hysteresis_mv=round(mean_hysteresis, 2),
            short_circuit_detected=short_detected,
            soft_short_detected=soft_short_detected,
            failure_cycle=failure_cycle,
            failure_time_hours=failure_time_h,
            failure_mode=failure_mode if failure_mode else "none",
            cycle_metrics=cycle_metrics,
            active_cycling_metrics=active_metrics,
            total_test_summary=total_summary,
        )


class AsymmetricCellAnalyzer:
    """Evaluates zinc plating/stripping Coulombic Efficiency (CE) on foreign substrate (Cu, Ti)."""

    def __init__(self, plating_polarity: int = -1):
        if plating_polarity not in (-1, 1):
            raise ValueError(f"plating_polarity must be -1 or +1, got {plating_polarity!r}")
        self.plating_polarity = int(plating_polarity)
        self.stripping_polarity = -self.plating_polarity

    def analyze(self, data: NormalizedElectrochemicalData) -> AsymmetricHalfCellAnalysis:
        v_arr = np.asarray(data.voltage_v, dtype=float)
        i_arr = np.asarray(data.current_ma, dtype=float)
        t_arr = np.asarray(data.time_s, dtype=float)
        areal_q = np.asarray(data.areal_capacity_mah_cm2, dtype=float)

        # Determine effective positive electrode area
        area = 1.13097
        if "area_cm2" in data.metadata and data.metadata["area_cm2"] is not None:
            try:
                cand_area = float(data.metadata["area_cm2"])
                if math.isfinite(cand_area) and cand_area > 0.0:
                    area = cand_area
                else:
                    raise ValueError(f"Electrode area_cm2 must be positive, got {cand_area!r}")
            except (TypeError, ValueError) as exc:
                if "must be positive" in str(exc):
                    raise
        elif (
            len(data.capacity_mah) > 0
            and len(data.areal_capacity_mah_cm2) > 0
            and data.areal_capacity_mah_cm2[-1] > 1e-6
            and data.capacity_mah[-1] > 1e-6
        ):
            area = float(data.capacity_mah[-1] / data.areal_capacity_mah_cm2[-1])

        if len(v_arr) < 2 or len(i_arr) != len(v_arr):
            return AsymmetricHalfCellAnalysis(
                total_cycles=0,
                average_ce_percent=0.0,
                final_ce_percent=0.0,
                cumulative_capacity_mah_cm2=0.0,
                mean_nucleation_overpotential_mv=0.0,
                cycle_metrics=[],
            )

        fin_i = i_arr[np.isfinite(i_arr)]
        max_abs_i = float(np.max(np.abs(fin_i))) if len(fin_i) > 0 else 0.0
        i_thresh = min(0.005, 0.05 * max_abs_i) if max_abs_i > 0 else 0.005

        polarity = np.where(
            np.isfinite(i_arr) & (i_arr < -i_thresh),
            -1,
            np.where(np.isfinite(i_arr) & (i_arr > i_thresh), 1, 0),
        )
        transitions = np.where(polarity[:-1] != polarity[1:])[0]
        segments = [0] + (transitions + 1).tolist() + [len(v_arr)]

        half_cycles: List[Tuple[int, int, int]] = []
        for s_start, s_end in zip(segments[:-1], segments[1:]):
            if s_end - s_start < 2:
                continue
            pol = int(polarity[s_start + (s_end - s_start) // 2])
            if pol != 0:
                half_cycles.append((pol, int(s_start), int(s_end)))

        def _get_segment_delta_q(start: int, end: int, pol: int) -> float:
            """
            Compute true contiguous step capacity delta ΔQ for a plating or stripping segment.
            1. Try polarity-matched raw discharge/charge capacity.
            2. Try alternate raw capacity column if cycler labels are inverted.
            3. Try areal_capacity_mah_cm2.
            4. Fallback to numerical trapezoidal integration: ∫ |I| dt / 3600 / area.
            """
            t_seg = t_arr[start:end].tolist()
            i_seg = i_arr[start:end].tolist()

            primary_raw = (
                data.capacity_discharge_mah if pol == -1 else data.capacity_charge_mah
            )
            if primary_raw is not None and len(primary_raw) == len(t_arr):
                val, method = MathEngine.compute_step_capacity_delta(
                    time_s=t_seg,
                    current_ma=i_seg,
                    raw_capacity=primary_raw[start:end],
                    expected_polarity=pol,
                )
                if method == "delta":
                    return val / area

            alt_raw = (
                data.capacity_charge_mah if pol == -1 else data.capacity_discharge_mah
            )
            if alt_raw is not None and len(alt_raw) == len(t_arr):
                val, method = MathEngine.compute_step_capacity_delta(
                    time_s=t_seg,
                    current_ma=i_seg,
                    raw_capacity=alt_raw[start:end],
                    expected_polarity=pol,
                )
                if method == "delta":
                    return val / area

            if len(areal_q) == len(t_arr):
                val, method = MathEngine.compute_step_capacity_delta(
                    time_s=t_seg,
                    current_ma=i_seg,
                    raw_capacity=areal_q[start:end].tolist(),
                    expected_polarity=pol,
                )
                if method == "delta":
                    return val

            val, _ = MathEngine.compute_step_capacity_delta(
                time_s=t_seg,
                current_ma=i_seg,
                raw_capacity=None,
                expected_polarity=pol,
            )
            return val / area

        metrics: List[AsymmetricHalfCellCycleMetric] = []
        anomalous_ce_cycles: List[int] = []
        cycle_idx = 1
        i_half = 0
        while i_half < len(half_cycles) - 1:
            pol1, start1, end1 = half_cycles[i_half]
            pol2, start2, end2 = half_cycles[i_half + 1]

            if pol1 == self.plating_polarity and pol2 == self.stripping_polarity:
                plate_v = v_arr[start1:end1]
                span = len(plate_v)
                early_v = plate_v[: max(3, span // 4)]
                mid_start = span // 4
                mid_end = max(mid_start + 1, 3 * span // 4)
                mid_v = plate_v[mid_start:mid_end]

                early_fin = early_v[np.isfinite(early_v)]
                mid_fin = mid_v[np.isfinite(mid_v)]
                if len(early_fin) == 0 or len(mid_fin) == 0:
                    i_half += 2
                    continue

                v_plateau = float(np.median(mid_fin))
                if self.plating_polarity == -1:
                    # Standard cathodic plating: nucleation dip is MORE NEGATIVE than growth plateau
                    v_dip = float(np.min(early_fin))
                    nucleation_overpotential_mv = max(0.0, (v_plateau - v_dip) * 1000.0)
                else:
                    # Inverted-lead plating: nucleation overshoot is MORE POSITIVE than growth plateau
                    v_peak = float(np.max(early_fin))
                    nucleation_overpotential_mv = max(0.0, (v_peak - v_plateau) * 1000.0)
                plateau_overpotential_mv = abs(v_plateau) * 1000.0

                q_plate = _get_segment_delta_q(start1, end1, self.plating_polarity)
                q_strip = _get_segment_delta_q(start2, end2, self.stripping_polarity)

                ce_percent = max(0.0, (q_strip / q_plate * 100.0)) if q_plate > 0 else 0.0
                ce_rounded = round(ce_percent, 2)
                if ce_rounded > 100.0:
                    anomalous_ce_cycles.append(cycle_idx)

                metrics.append(
                    AsymmetricHalfCellCycleMetric(
                        cycle_number=cycle_idx,
                        plating_capacity_mah_cm2=round(q_plate, 4),
                        stripping_capacity_mah_cm2=round(q_strip, 4),
                        coulombic_efficiency_percent=ce_rounded,
                        nucleation_overpotential_mv=round(nucleation_overpotential_mv, 2),
                        plateau_overpotential_mv=round(plateau_overpotential_mv, 2),
                    )
                )
                cycle_idx += 1
                i_half += 2
            else:
                i_half += 1

        warnings: List[str] = []
        anomalous_ce_detected = len(anomalous_ce_cycles) > 0
        if anomalous_ce_detected:
            max_ce = max(m.coulombic_efficiency_percent for m in metrics)
            warnings.append(
                f"Anomalous CE > 100% detected on {len(anomalous_ce_cycles)} cycle(s) "
                f"(max {max_ce:.2f}%, first at Cycle {anomalous_ce_cycles[0]}): "
                f"check substrate corrosion, parasitic side reactions, or inverted cycler lead polarity."
            )

        avg_ce = (
            float(np.mean([m.coulombic_efficiency_percent for m in metrics])) if metrics else 0.0
        )
        final_ce = metrics[-1].coulombic_efficiency_percent if metrics else 0.0
        cum_cap = (
            float(np.sum([m.plating_capacity_mah_cm2 for m in metrics])) if metrics else 0.0
        )
        mean_nuc = (
            float(np.mean([m.nucleation_overpotential_mv for m in metrics])) if metrics else 0.0
        )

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


class FullCellAnalyzer:
    """Evaluates capacity retention, rate performance, CE, and Energy Efficiency in aqueous ZIB full cells."""

    def analyze(self, data: NormalizedElectrochemicalData) -> FullCellAnalysis:
        cycle_nums: List[int] = []
        q_discharges: List[float] = []
        ces: List[Optional[float]] = []
        energy_efficiencies: List[Optional[float]] = []
        warnings: List[str] = []
        anomalous_ce_detected = False

        capacity_is_specific = bool(data.metadata.get("capacity_is_specific", False))
        active_mass_mg_raw = data.metadata.get("active_mass_mg")
        active_mass_mg: Optional[float] = None
        if active_mass_mg_raw is not None:
            try:
                mass_val = float(active_mass_mg_raw)
                if math.isfinite(mass_val) and mass_val > 0.0:
                    active_mass_mg = mass_val
            except (TypeError, ValueError):
                pass

        area_cm2 = 1.13097
        if "area_cm2" in data.metadata and data.metadata["area_cm2"] is not None:
            try:
                area_val = float(data.metadata["area_cm2"])
                if math.isfinite(area_val) and area_val > 0.0:
                    area_cm2 = area_val
            except (TypeError, ValueError):
                pass

        is_summary = bool(data.metadata.get("is_cycle_summary")) or (
            data.coulombic_efficiency is not None
            and data.cycle_number is not None
            and len(data.coulombic_efficiency) == len(data.cycle_number)
            and len(data.cycle_number) > 0
            and len(data.cycle_number) == len(set(data.cycle_number))
        )

        capacity_unit = "mAh/g"

        if is_summary:
            cycle_nums = (
                [int(c) for c in data.cycle_number]
                if data.cycle_number
                else list(range(1, len(data.time_s) + 1))
            )

            if capacity_is_specific or active_mass_mg is not None:
                capacity_unit = "mAh/g"
            else:
                capacity_unit = "mAh"

            if getattr(data, "specific_capacity_mah_g", None):
                q_discharges = [
                    round(float(q), 2) if (q is not None and math.isfinite(float(q))) else 0.0
                    for q in data.specific_capacity_mah_g
                ]
            elif getattr(data, "capacity_discharge_mah", None):
                q_discharges = [
                    round(float(q), 2) if (q is not None and math.isfinite(float(q))) else 0.0
                    for q in data.capacity_discharge_mah
                ]
            elif getattr(data, "capacity_mah", None):
                q_discharges = [
                    round(float(q), 2) if (q is not None and math.isfinite(float(q))) else 0.0
                    for q in data.capacity_mah
                ]
            elif "summary_capacity" in data.metadata:
                q_discharges = [
                    round(float(q), 2) if (q is not None and math.isfinite(float(q))) else 0.0
                    for q in data.metadata["summary_capacity"]
                ]
            else:
                q_discharges = [0.0] * len(cycle_nums)

            # Extract CE cleanly without fabricating 99.5% when absent
            raw_ces: Optional[List[Any]] = None
            if getattr(data, "coulombic_efficiency", None):
                raw_ces = list(data.coulombic_efficiency)
            elif "summary_coulombic_efficiency" in data.metadata:
                raw_ces = list(data.metadata["summary_coulombic_efficiency"])
            elif (
                getattr(data, "capacity_charge_mah", None)
                and len(data.capacity_charge_mah) == len(q_discharges)
            ):
                raw_ces = []
                for qd, qc in zip(q_discharges, data.capacity_charge_mah):
                    if qc is not None and math.isfinite(float(qc)) and float(qc) > 0:
                        raw_ces.append((qd / float(qc)) * 100.0)
                    else:
                        raw_ces.append(None)

            if raw_ces is not None:
                finite_raw = [
                    float(c)
                    for c in raw_ces
                    if c is not None and math.isfinite(float(c)) and float(c) > 0.0
                ]
                is_fractional = bool(finite_raw) and float(np.median(finite_raw)) <= 1.5
                ces = []
                anomalous_summary_cycles: List[int] = []
                for idx_c, c in enumerate(raw_ces):
                    if c is None:
                        ces.append(None)
                        continue
                    c_val = float(c)
                    if not math.isfinite(c_val):
                        ces.append(None)
                        continue
                    if is_fractional or (0.0 < c_val <= 1.05):
                        c_val *= 100.0
                    c_rounded = round(max(0.0, c_val), 2)
                    if c_rounded > 100.0:
                        cyc_label = cycle_nums[idx_c] if idx_c < len(cycle_nums) else idx_c + 1
                        anomalous_summary_cycles.append(cyc_label)
                    ces.append(c_rounded)
                if anomalous_summary_cycles:
                    anomalous_ce_detected = True
                    warnings.append(
                        f"Anomalous CE > 100% detected on {len(anomalous_summary_cycles)} cycle(s) "
                        f"(first at Cycle {anomalous_summary_cycles[0]})."
                    )
            else:
                ces = []

            energy_efficiencies = []

        elif len(data.voltage_v) > 0:
            v_arr = np.asarray(data.voltage_v, dtype=float)
            i_arr = np.asarray(data.current_ma, dtype=float)
            t_arr = np.asarray(data.time_s, dtype=float)

            fin_i = i_arr[np.isfinite(i_arr)]
            max_abs_i = float(np.max(np.abs(fin_i))) if len(fin_i) > 0 else 0.0
            i_thresh = min(0.005, 0.05 * max_abs_i) if max_abs_i > 0 else 0.005

            if data.cycle_number is not None and len(data.cycle_number) == len(v_arr):
                c_arr = np.asarray(data.cycle_number, dtype=int)
            else:
                # Infer cycles from current polarity transitions when cycle_number is absent
                c_arr = _infer_cycles_from_polarity(i_arr, i_thresh=i_thresh)

            # Determine capacity basis, unit tag, and conversion scales cleanly
            if capacity_is_specific:
                cap_source = (
                    data.specific_capacity_mah_g
                    if data.specific_capacity_mah_g
                    else data.areal_capacity_mah_cm2
                )
                capacity_unit = "mAh/g"
                raw_scale = 1.0  # raw capacity_charge/discharge already in mAh/g
                trapz_scale = (
                    1000.0 / active_mass_mg if active_mass_mg is not None else 1.0 / area_cm2
                )
            elif active_mass_mg is not None:
                cap_source = (
                    data.specific_capacity_mah_g
                    if data.specific_capacity_mah_g
                    else data.areal_capacity_mah_cm2
                )
                capacity_unit = "mAh/g"
                raw_scale = 1000.0 / active_mass_mg
                trapz_scale = 1000.0 / active_mass_mg
            elif data.specific_capacity_mah_g:
                cap_source = data.specific_capacity_mah_g
                capacity_unit = "mAh/g"
                if (
                    data.capacity_mah
                    and len(data.capacity_mah) == len(cap_source)
                    and data.capacity_mah[-1] > 1e-6
                    and cap_source[-1] > 1e-6
                ):
                    raw_scale = float(cap_source[-1] / data.capacity_mah[-1])
                else:
                    raw_scale = 1.0
                trapz_scale = raw_scale
            else:
                cap_source = data.areal_capacity_mah_cm2
                capacity_unit = "mAh/cm²"
                raw_scale = 1.0 / area_cm2
                trapz_scale = 1.0 / area_cm2

            def _compute_polarity_capacity(
                runs: List[np.ndarray],
                raw_col: Optional[List[float]],
                expected_pol: int,
            ) -> float:
                total_q = 0.0
                for run in runs:
                    if len(run) < 2:
                        continue
                    t_seg = t_arr[run].tolist()
                    i_seg = i_arr[run].tolist()
                    raw_seg = (
                        [raw_col[int(k)] for k in run]
                        if raw_col is not None and len(raw_col) == len(v_arr)
                        else None
                    )
                    val, method = MathEngine.compute_step_capacity_delta(
                        time_s=t_seg,
                        current_ma=i_seg,
                        raw_capacity=raw_seg,
                        expected_polarity=expected_pol,
                    )
                    if method == "delta":
                        total_q += val * raw_scale
                    else:
                        if cap_source is not None and len(cap_source) == len(v_arr):
                            cap_seg = [cap_source[int(k)] for k in run]
                            val_c, meth_c = MathEngine.compute_step_capacity_delta(
                                time_s=t_seg,
                                current_ma=i_seg,
                                raw_capacity=cap_seg,
                                expected_polarity=expected_pol,
                            )
                            if meth_c == "delta":
                                total_q += val_c
                                continue
                        total_q += val * trapz_scale
                return total_q

            cycles = sorted(int(c) for c in set(c_arr.tolist()) if int(c) >= 0)

            # Check whether the dataset exhibits bidirectional cycling (has real discharge steps)
            has_any_disch = bool(np.any(np.isfinite(i_arr) & (i_arr < -i_thresh)))
            has_any_chg = bool(np.any(np.isfinite(i_arr) & (i_arr > i_thresh)))
            is_bidirectional = has_any_disch and has_any_chg

            cycle_records: List[Dict[str, Any]] = []
            anomalous_ce_cycles: List[int] = []

            for cyc in cycles:
                mask = c_arr == cyc
                disch_idx = np.where(mask & np.isfinite(i_arr) & (i_arr < -i_thresh))[0]
                chg_idx = np.where(mask & np.isfinite(i_arr) & (i_arr > i_thresh))[0]

                disch_runs = [r for r in _split_contiguous_runs(disch_idx) if len(r) >= 2]
                chg_runs = [r for r in _split_contiguous_runs(chg_idx) if len(r) >= 2]

                has_disch = len(disch_runs) > 0
                has_chg = len(chg_runs) > 0

                # Discharge capacity strictly across contiguous discharge segments
                q_disch = 0.0
                if has_disch:
                    q_disch = _compute_polarity_capacity(
                        disch_runs, data.capacity_discharge_mah, expected_pol=-1
                    )
                elif not is_bidirectional and cap_source is not None and len(cap_source) == len(v_arr):
                    # Unipolar/summary-style fallback when dataset has no negative current anywhere
                    cyc_cap = [
                        float(cap_source[idx])
                        for idx, m in enumerate(mask)
                        if m and math.isfinite(float(cap_source[idx]))
                    ]
                    if cyc_cap:
                        q_disch = (
                            max(cyc_cap) - min(cyc_cap)
                            if max(cyc_cap) > min(cyc_cap)
                            else cyc_cap[0]
                        )

                # Charge capacity strictly across contiguous charge segments
                q_chg = 0.0
                if has_chg:
                    q_chg = _compute_polarity_capacity(
                        chg_runs, data.capacity_charge_mah, expected_pol=1
                    )

                # Coulombic Efficiency (never silently clamped to 100%, NaN-safe for sparse CE)
                ce: Optional[float] = None
                if q_chg > 0.0 and q_disch > 0.0:
                    ce_raw = (q_disch / q_chg) * 100.0
                    ce = round(max(0.0, ce_raw), 2)
                elif (
                    data.coulombic_efficiency is not None
                    and len(data.coulombic_efficiency) == len(v_arr)
                ):
                    cyc_ces = []
                    for idx, m in enumerate(mask):
                        if not m:
                            continue
                        val = data.coulombic_efficiency[idx]
                        if val is not None and math.isfinite(float(val)) and float(val) > 0.0:
                            c_f = float(val)
                            if c_f <= 1.05:
                                c_f *= 100.0
                            cyc_ces.append(c_f)
                    if cyc_ces:
                        ce = round(float(np.mean(cyc_ces)), 2)

                # Energy Efficiency integrated strictly over contiguous same-polarity segments
                ee_e_thresh = min(0.001, i_thresh)
                ee_chg_idx = np.where(mask & np.isfinite(i_arr) & (i_arr > ee_e_thresh))[0]
                ee_disch_idx = np.where(mask & np.isfinite(i_arr) & (i_arr < -ee_e_thresh))[0]
                ee_chg_runs = [r for r in _split_contiguous_runs(ee_chg_idx) if len(r) >= 2]
                ee_disch_runs = [r for r in _split_contiguous_runs(ee_disch_idx) if len(r) >= 2]

                ee: Optional[float] = 0.0
                if ee_chg_runs and ee_disch_runs:
                    e_chg = _integrate_energy_segments(v_arr, i_arr, t_arr, ee_chg_runs)
                    e_disch = _integrate_energy_segments(v_arr, i_arr, t_arr, ee_disch_runs)
                    if e_chg > 0.0:
                        ee = round(max(0.0, (e_disch / e_chg) * 100.0), 2)

                cycle_records.append(
                    {
                        "cyc": cyc,
                        "q_disch": round(q_disch, 2),
                        "q_chg": round(q_chg, 2),
                        "ce": ce,
                        "ee": ee,
                        "has_chg": has_chg,
                        "has_disch": has_disch,
                    }
                )

            # Exclude incomplete trailing half-cycle when prior complete bidirectional cycles exist
            if is_bidirectional and len(cycle_records) >= 2:
                complete_prior = [
                    r for r in cycle_records[:-1] if r["has_chg"] and r["has_disch"]
                ]
                last_rec = cycle_records[-1]
                if complete_prior and not (last_rec["has_chg"] and last_rec["has_disch"]):
                    excluded_cyc = last_rec["cyc"]
                    cycle_records = cycle_records[:-1]
                    warnings.append(
                        f"Excluded incomplete trailing half-cycle (Cycle {excluded_cyc}) "
                        f"from capacity retention and CE summaries."
                    )

            for rec in cycle_records:
                cycle_nums.append(rec["cyc"])
                q_discharges.append(rec["q_disch"])
                ces.append(rec["ce"])
                energy_efficiencies.append(rec["ee"])
                if rec["ce"] is not None and rec["ce"] > 100.0:
                    anomalous_ce_cycles.append(rec["cyc"])

            if anomalous_ce_cycles:
                anomalous_ce_detected = True
                max_ce = max(c for c in ces if c is not None)
                warnings.append(
                    f"Anomalous CE > 100% detected on {len(anomalous_ce_cycles)} cycle(s) "
                    f"(max {max_ce:.2f}%, first at Cycle {anomalous_ce_cycles[0]})."
                )
        else:
            cycle_nums = []
            q_discharges = []
            ces = []
            energy_efficiencies = []

        valid_qs = [q for q in q_discharges if q > 0.0]
        init_q = valid_qs[0] if valid_qs else (q_discharges[0] if q_discharges else 0.0)
        final_q = valid_qs[-1] if valid_qs else (q_discharges[-1] if q_discharges else 0.0)
        retention = (final_q / init_q * 100.0) if init_q > 0 else 0.0

        valid_ces = [c for c in ces if c is not None and math.isfinite(c)]
        avg_ce: Optional[float] = (
            round(float(np.mean(valid_ces)), 2) if valid_ces else None
        )

        valid_ees = [
            e for e in energy_efficiencies if e is not None and math.isfinite(e) and e > 0.0
        ]
        avg_ee = round(float(np.mean(valid_ees)), 2) if valid_ees else 0.0
        final_ee = (
            valid_ees[-1]
            if valid_ees
            else (
                energy_efficiencies[-1]
                if energy_efficiencies and energy_efficiencies[-1] is not None
                else 0.0
            )
        )

        return FullCellAnalysis(
            initial_discharge_capacity_mah_g=init_q,
            final_discharge_capacity_mah_g=final_q,
            capacity_retention_percent=round(retention, 2),
            average_coulombic_efficiency_percent=avg_ce,
            energy_efficiency_percent=final_ee,
            average_energy_efficiency_percent=avg_ee,
            total_cycles=len(cycle_nums),
            capacity_unit=capacity_unit,
            cycle_numbers=cycle_nums,
            discharge_capacities_mah_g=q_discharges,
            coulombic_efficiencies=ces,
            energy_efficiencies=energy_efficiencies,
            anomalous_ce_detected=anomalous_ce_detected,
            warnings=warnings,
        )
