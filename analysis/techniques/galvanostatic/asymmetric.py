"""Zn||Cu / Zn||Ti asymmetric half-cell Coulombic Efficiency & nucleation analyzer."""

from __future__ import annotations

from dataclasses import dataclass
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

# Unified Zn||Cu CE anomaly thresholds:
# - 100.5% < cycle CE <= 105.0% (with avg <= 102.0%): soft single-cycle jitter warning (still viable)
# - max cycle CE > 105.0% OR average CE > 102.0%: hard anomaly (non-viable, failure_mode="anomalous_ce")
ASYMMETRIC_CE_SOFT_WARN_PERCENT: float = 100.5
ASYMMETRIC_CE_HARD_CYCLE_PERCENT: float = 105.0
ASYMMETRIC_CE_HARD_AVG_PERCENT: float = 102.0


@dataclass(frozen=True)
class _AsymmetricCycleDiag:
    cycle_number: int
    q_plate: float
    q_strip: float
    ce_percent: float
    plate_dur_s: float
    strip_dur_s: float
    plate_med_mv: float
    strip_mid_mv: float
    strip_end_mv: float
    mean_j_ma_cm2: float
    is_final_segment: bool
    is_shorted: bool
    short_reason: Optional[str]


def _compute_segment_delta_q(
    data: NormalizedElectrochemicalData,
    t_arr: np.ndarray[Any, Any],
    i_arr: np.ndarray[Any, Any],
    areal_q: np.ndarray[Any, Any],
    area: float,
    start: int,
    end: int,
    pol: int,
    *,
    ignore_raw_capacity: bool = False,
) -> float:
    """
    Compute contiguous step areal capacity delta (mAh/cm²) for a plating or stripping segment:
    1. When `ignore_raw_capacity` is True (e.g. normalizer flagged corrupt manufacturer capacity
       and fell back to `capacity_mode == "numerical_trapezoidal"`), integrate `∫ |I| dt / 3600 / area` directly.
    2. Otherwise prefer polarity-matched raw discharge/charge capacity, alternate raw capacity,
       normalized `areal_capacity_mah_cm2`, and finally numerical trapezoidal integration.
    """
    t_seg = t_arr[start:end].tolist()
    i_seg = i_arr[start:end].tolist()

    if ignore_raw_capacity:
        val, _ = MathEngine.compute_step_capacity_delta(
            time_s=t_seg,
            current_ma=i_seg,
            raw_capacity=None,
        )
        return val / area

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


def _compute_stripping_voltage_stats(
    strip_v: np.ndarray[Any, Any],
) -> Tuple[float, float, np.ndarray[Any, Any]]:
    """Return `(mid_abs_mv, end_abs_mv, finite_abs_v)` for a stripping half-cycle."""
    fin = strip_v[np.isfinite(strip_v)]
    if len(fin) == 0:
        return 0.0, 0.0, np.asarray([], dtype=float)
    abs_v = np.abs(fin)
    n = len(abs_v)
    mid_lo = int(n * 0.2)
    mid_hi = max(mid_lo + 1, int(n * 0.8))
    mid_mv = float(np.median(abs_v[mid_lo:mid_hi])) * 1000.0
    tail_len = max(1, n // 10)
    end_mv = float(np.max(abs_v[-tail_len:])) * 1000.0
    return mid_mv, end_mv, abs_v


def _has_sustained_low_voltage(
    abs_v: np.ndarray[Any, Any],
    thresh_v: float,
    *,
    min_fraction: float = 0.50,
    min_run: int = 3,
) -> bool:
    """True if `|V| < thresh_v` holds across a sustained fraction or contiguous run of finite points."""
    if len(abs_v) == 0:
        return False
    low = abs_v < thresh_v
    if float(np.mean(low)) >= min_fraction:
        return True
    if len(abs_v) >= min_run:
        run = 0
        req = max(min_run, int(np.ceil(0.35 * len(abs_v))))
        for flag in low:
            if flag:
                run += 1
                if run >= req:
                    return True
            else:
                run = 0
    return False


def _detect_asymmetric_cycle_short(
    plate_v: np.ndarray[Any, Any],
    strip_abs_v: np.ndarray[Any, Any],
    *,
    plate_med_mv: float,
    strip_mid_mv: float,
    strip_end_mv: float,
    ce_percent: float,
    mean_j_ma_cm2: float,
    short_thresh_v: float,
    healthy_plate_mvs: List[float],
    healthy_strip_end_mvs: List[float],
    healthy_strip_mid_mvs: List[float],
    healthy_js: List[float],
) -> Optional[str]:
    """Detect dead/ohmic or partial resistive short-circuit in a Zn||Cu plating/stripping cycle."""
    eff_short_v = short_thresh_v
    if 0.0 < mean_j_ma_cm2 < 0.2:
        eff_short_v = min(short_thresh_v, max(0.001, short_thresh_v * (mean_j_ma_cm2 / 0.2)))

    plate_fin = np.abs(plate_v[np.isfinite(plate_v)])
    if len(plate_fin) > 0:
        p_lo = int(len(plate_fin) * 0.2)
        p_hi = max(p_lo + 1, int(len(plate_fin) * 0.8))
        plate_mid_abs = plate_fin[p_lo:p_hi]
    else:
        plate_mid_abs = np.asarray([], dtype=float)

    if len(strip_abs_v) > 0:
        s_lo = int(len(strip_abs_v) * 0.2)
        s_hi = max(s_lo + 1, int(len(strip_abs_v) * 0.8))
        strip_mid_abs = strip_abs_v[s_lo:s_hi]
        strip_tail_abs = strip_abs_v[len(strip_abs_v) // 2 :]
    else:
        strip_mid_abs = np.asarray([], dtype=float)
        strip_tail_abs = np.asarray([], dtype=float)

    plate_hard_short = _has_sustained_low_voltage(plate_mid_abs, eff_short_v)
    strip_no_cutoff = strip_end_mv < 50.0
    strip_hard_short = strip_no_cutoff and (
        _has_sustained_low_voltage(strip_mid_abs, eff_short_v)
        or _has_sustained_low_voltage(strip_tail_abs, eff_short_v)
    )

    if plate_hard_short and strip_hard_short:
        return f"sustained |V| < {eff_short_v * 1000.0:.1f} mV across plating and stripping"
    if plate_hard_short and strip_no_cutoff:
        return f"sustained plating |V| < {eff_short_v * 1000.0:.1f} mV with missing stripping cutoff rise"
    if strip_hard_short:
        return f"sustained stripping |V| < {eff_short_v * 1000.0:.1f} mV with missing stripping cutoff rise"

    # Resistive dead-short without stripping voltage rise at normal current density (>= 0.5 mA/cm²)
    strip_max_mv = float(np.max(strip_abs_v)) * 1000.0 if len(strip_abs_v) > 0 else 0.0
    if mean_j_ma_cm2 >= 0.5 and plate_med_mv < 10.0 and strip_max_mv < 15.0 and ce_percent >= 95.0:
        return "low-polarization flat voltage (<15 mV) with missing stripping voltage rise"

    # Constant-|j| relative polarization collapse (>= 60% drop) + missing stripping cutoff rise
    if len(healthy_plate_mvs) >= 2 and healthy_js:
        base_j = float(np.median(healthy_js))
        same_rate = base_j <= 0.0 or (0.5 * base_j <= mean_j_ma_cm2 <= 2.0 * base_j)
        base_plate = float(np.median(healthy_plate_mvs))
        base_strip_end = float(np.median(healthy_strip_end_mvs)) if healthy_strip_end_mvs else 0.0
        base_strip_mid = float(np.median(healthy_strip_mid_mvs)) if healthy_strip_mid_mvs else 0.0
        if same_rate and base_plate >= 15.0 and plate_med_mv <= 0.40 * base_plate:
            strip_collapsed = (
                (base_strip_end >= 100.0 and strip_end_mv < 50.0)
                or (base_strip_mid >= 15.0 and strip_mid_mv <= 0.40 * base_strip_mid and strip_end_mv < 50.0)
            )
            if strip_collapsed:
                return (
                    f"polarization collapse ({base_plate:.1f} -> {plate_med_mv:.1f} mV) "
                    f"with missing stripping voltage rise"
                )

    return None


class AsymmetricCellAnalyzer:
    """Evaluates zinc plating/stripping Coulombic Efficiency (CE) on foreign substrate (Cu, Ti)."""

    def __init__(
        self,
        plating_polarity: int = -1,
        short_circuit_threshold_mv: float = 5.0,
    ) -> None:
        if plating_polarity not in (-1, 1):
            raise ValueError(f"plating_polarity must be -1 or +1, got {plating_polarity!r}")
        self.plating_polarity = int(plating_polarity)
        self.stripping_polarity = -self.plating_polarity
        self.short_thresh_v = max(0.0, float(short_circuit_threshold_mv)) / 1000.0

    def analyze(self, data: NormalizedElectrochemicalData) -> AsymmetricHalfCellAnalysis:
        v_arr = np.asarray(data.voltage_v, dtype=float)
        i_arr = np.asarray(data.current_ma, dtype=float)
        t_arr = np.asarray(data.time_s, dtype=float)
        areal_q = np.asarray(data.areal_capacity_mah_cm2, dtype=float)

        area = resolve_electrode_area(data, strict=True)
        ignore_raw_cap = str(data.metadata.get("capacity_mode") or "") == "numerical_trapezoidal"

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
        cycle_diags: List[_AsymmetricCycleDiag] = []
        healthy_plate_mvs: List[float] = []
        healthy_strip_end_mvs: List[float] = []
        healthy_strip_mid_mvs: List[float] = []
        healthy_js: List[float] = []
        first_short_cycle: Optional[int] = None
        first_short_reason: Optional[str] = None
        cycle_idx = 1
        i_half = 0

        while i_half < len(half_cycles) - 1:
            pol1, start1, end1 = half_cycles[i_half]
            pol2, start2, end2 = half_cycles[i_half + 1]

            if pol1 != self.plating_polarity or pol2 != self.stripping_polarity:
                i_half += 1
                continue

            plate_v = v_arr[start1:end1]
            strip_v = v_arr[start2:end2]
            overpots = _compute_plating_overpotentials(plate_v, self.plating_polarity)
            if overpots is None:
                i_half += 2
                continue
            nucleation_mv, plateau_mv = overpots
            strip_mid_mv, strip_end_mv, strip_abs_v = _compute_stripping_voltage_stats(strip_v)

            q_plate = _compute_segment_delta_q(
                data,
                t_arr,
                i_arr,
                areal_q,
                area,
                start1,
                end1,
                self.plating_polarity,
                ignore_raw_capacity=ignore_raw_cap,
            )
            q_strip = _compute_segment_delta_q(
                data,
                t_arr,
                i_arr,
                areal_q,
                area,
                start2,
                end2,
                self.stripping_polarity,
                ignore_raw_capacity=ignore_raw_cap,
            )

            ce_percent = max(0.0, (q_strip / q_plate * 100.0)) if q_plate > 0.0 else 0.0
            ce_rounded = round(ce_percent, 2)

            plate_i_fin = np.abs(i_arr[start1:end1][np.isfinite(i_arr[start1:end1])])
            mean_j = float(np.median(plate_i_fin)) / area if len(plate_i_fin) > 0 else 0.0

            short_reason = _detect_asymmetric_cycle_short(
                plate_v,
                strip_abs_v,
                plate_med_mv=plateau_mv,
                strip_mid_mv=strip_mid_mv,
                strip_end_mv=strip_end_mv,
                ce_percent=ce_rounded,
                mean_j_ma_cm2=mean_j,
                short_thresh_v=self.short_thresh_v,
                healthy_plate_mvs=healthy_plate_mvs,
                healthy_strip_end_mvs=healthy_strip_end_mvs,
                healthy_strip_mid_mvs=healthy_strip_mid_mvs,
                healthy_js=healthy_js,
            )
            is_shorted = short_reason is not None
            if is_shorted and first_short_cycle is None:
                first_short_cycle = cycle_idx
                first_short_reason = short_reason
            elif not is_shorted and first_short_cycle is None:
                healthy_plate_mvs.append(plateau_mv)
                healthy_strip_end_mvs.append(strip_end_mv)
                healthy_strip_mid_mvs.append(strip_mid_mv)
                if mean_j > 0.0:
                    healthy_js.append(mean_j)

            plate_dur_s = max(0.0, float(t_arr[end1 - 1] - t_arr[start1]))
            strip_dur_s = max(0.0, float(t_arr[end2 - 1] - t_arr[start2]))
            is_final_seg = (i_half + 2) == len(half_cycles)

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
            cycle_diags.append(
                _AsymmetricCycleDiag(
                    cycle_number=cycle_idx,
                    q_plate=q_plate,
                    q_strip=q_strip,
                    ce_percent=ce_rounded,
                    plate_dur_s=plate_dur_s,
                    strip_dur_s=strip_dur_s,
                    plate_med_mv=plateau_mv,
                    strip_mid_mv=strip_mid_mv,
                    strip_end_mv=strip_end_mv,
                    mean_j_ma_cm2=mean_j,
                    is_final_segment=is_final_seg,
                    is_shorted=is_shorted,
                    short_reason=short_reason,
                )
            )
            cycle_idx += 1
            i_half += 2

        warnings: List[str] = []
        cap_sanity_warn = data.metadata.get("capacity_sanity_warning")
        if cap_sanity_warn:
            warnings.append(str(cap_sanity_warn))

        # Exclude truncated/incomplete final stripping half-cycle (unless it represents a real short)
        if len(cycle_diags) >= 2:
            last_d = cycle_diags[-1]
            if last_d.is_final_segment and not last_d.is_shorted:
                prior = [d for d in cycle_diags[:-1] if not d.is_shorted][-5:]
                if prior:
                    med_plate_q = float(np.median([d.q_plate for d in prior]))
                    med_strip_q = float(np.median([d.q_strip for d in prior]))
                    med_strip_dur = float(np.median([d.strip_dur_s for d in prior]))
                    med_end_v = float(np.median([d.strip_end_mv for d in prior]))
                    med_mid_v = float(np.median([d.strip_mid_mv for d in prior]))

                    plate_normal = med_plate_q <= 0.0 or last_d.q_plate >= 0.50 * med_plate_q
                    prior_has_cutoff_rise = med_end_v >= 150.0 and (med_end_v - med_mid_v) >= 50.0
                    is_truncated = False
                    if plate_normal and prior_has_cutoff_rise:
                        missed_cutoff = last_d.strip_end_mv < min(med_end_v - 100.0, 0.70 * med_end_v)
                        short_strip = (
                            (med_strip_q > 0.0 and last_d.q_strip < 0.80 * med_strip_q)
                            or (med_strip_dur > 0.0 and last_d.strip_dur_s < 0.80 * med_strip_dur)
                        )
                        is_truncated = missed_cutoff and short_strip
                    elif plate_normal and not prior_has_cutoff_rise:
                        is_truncated = (
                            med_strip_q > 0.0
                            and last_d.q_strip < 0.50 * med_strip_q
                            and (med_strip_dur <= 0.0 or last_d.strip_dur_s < 0.50 * med_strip_dur)
                        )

                    if is_truncated:
                        dropped_cyc = last_d.cycle_number
                        metrics = metrics[:-1]
                        cycle_diags = cycle_diags[:-1]
                        warnings.append(
                            f"Excluded truncated/incomplete final stripping half-cycle "
                            f"(Cycle {dropped_cyc}, CE={last_d.ce_percent:.2f}%) from CE summaries."
                        )

        short_circuit_detected = first_short_cycle is not None
        failure_mode = "dendritic_short" if short_circuit_detected else "none"
        if short_circuit_detected and first_short_cycle is not None:
            reason_txt = f" ({first_short_reason})" if first_short_reason else ""
            warnings.append(
                f"Dendritic short-circuit detected at Cycle {first_short_cycle}{reason_txt}: "
                f"post-short CE and nucleation metrics are invalid."
            )

        summary_metrics = (
            [m for m in metrics if m.cycle_number < first_short_cycle]
            if (short_circuit_detected and first_short_cycle is not None)
            else metrics
        )

        avg_ce = (
            round(float(np.mean([m.coulombic_efficiency_percent for m in summary_metrics])), 2)
            if summary_metrics
            else 0.0
        )
        hard_anomalous_cycles = [
            m.cycle_number
            for m in summary_metrics
            if m.coulombic_efficiency_percent > ASYMMETRIC_CE_HARD_CYCLE_PERCENT
        ]
        soft_jitter_cycles = [
            m.cycle_number
            for m in summary_metrics
            if ASYMMETRIC_CE_SOFT_WARN_PERCENT
            < m.coulombic_efficiency_percent
            <= ASYMMETRIC_CE_HARD_CYCLE_PERCENT
        ]
        anomalous_ce_detected = bool(
            summary_metrics
            and (len(hard_anomalous_cycles) > 0 or avg_ce > ASYMMETRIC_CE_HARD_AVG_PERCENT)
        )
        if anomalous_ce_detected:
            if not short_circuit_detected:
                failure_mode = "anomalous_ce"
            max_ce = max(m.coulombic_efficiency_percent for m in summary_metrics)
            flagged_cycles = (
                hard_anomalous_cycles
                or soft_jitter_cycles
                or [m.cycle_number for m in summary_metrics if m.coulombic_efficiency_percent > 100.0]
            )
            warnings.append(
                format_anomalous_ce_warning(
                    flagged_cycles,
                    max_ce=max_ce,
                    detail="check substrate corrosion, parasitic side reactions, or inverted cycler lead polarity.",
                )
            )
        elif soft_jitter_cycles:
            max_soft_ce = max(
                m.coulombic_efficiency_percent
                for m in summary_metrics
                if m.cycle_number in soft_jitter_cycles
            )
            warnings.append(
                f"Mild CE jitter (100.5%–105%) on {len(soft_jitter_cycles)} cycle(s) "
                f"(max {max_soft_ce:.2f}%, first at Cycle {soft_jitter_cycles[0]}): "
                f"cell remains viable; verify capacity integration or residual Zn stripping."
            )

        final_ce = round(summary_metrics[-1].coulombic_efficiency_percent, 2) if summary_metrics else 0.0
        cum_cap = (
            round(float(np.sum([m.plating_capacity_mah_cm2 for m in summary_metrics])), 4)
            if summary_metrics
            else 0.0
        )
        mean_nuc: Optional[float]
        if short_circuit_detected and not summary_metrics:
            # Cycle-1 dead short: mask nucleation overpotential (None) to prevent 0.0 mV BO exploit
            mean_nuc = None
        elif summary_metrics:
            mean_nuc = round(float(np.mean([m.nucleation_overpotential_mv for m in summary_metrics])), 2)
        else:
            mean_nuc = 0.0

        return AsymmetricHalfCellAnalysis(
            total_cycles=len(metrics),
            average_ce_percent=avg_ce,
            final_ce_percent=final_ce,
            cumulative_capacity_mah_cm2=cum_cap,
            mean_nucleation_overpotential_mv=mean_nuc,
            cycle_metrics=metrics,
            anomalous_ce_detected=anomalous_ce_detected,
            short_circuit_detected=short_circuit_detected,
            failure_mode=failure_mode,
            failure_cycle=first_short_cycle,
            warnings=warnings,
        )


__all__ = ["AsymmetricCellAnalyzer"]
