"""Zn||Cathode full-cell galvanostatic capacity retention, CE, and Energy Efficiency analyzer."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from analysis.processing.math_engine import MathEngine
from analysis.techniques.galvanostatic.common import (
    _infer_cycles_from_polarity,
    _integrate_energy_segments,
    _split_contiguous_runs,
    compute_current_threshold,
    format_anomalous_ce_warning,
    normalize_ce_series,
    resolve_electrode_area,
)
from models import FullCellAnalysis, NormalizedElectrochemicalData


@dataclass(frozen=True)
class _CapacityBasis:
    cap_source: Optional[List[float]]
    capacity_unit: str
    raw_scale: float
    trapz_scale: float


@dataclass(frozen=True)
class _CycleSeriesResult:
    cycle_nums: List[int]
    q_discharges: List[float]
    ces: List[Optional[float]]
    energy_efficiencies: List[Optional[float]]
    capacity_unit: str
    anomalous_ce_detected: bool
    warnings: List[str]


def _resolve_active_mass_mg(metadata: Dict[str, Any]) -> Optional[float]:
    raw = metadata.get("active_mass_mg")
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if (math.isfinite(val) and val > 0.0) else None


def _is_summary_dataset(data: NormalizedElectrochemicalData) -> bool:
    return bool(data.metadata.get("is_cycle_summary")) or (
        data.coulombic_efficiency is not None
        and data.cycle_number is not None
        and len(data.coulombic_efficiency) == len(data.cycle_number)
        and len(data.cycle_number) > 0
        and len(data.cycle_number) == len(set(data.cycle_number))
    )


def _round_finite_capacities(values: Sequence[Any]) -> List[float]:
    return [
        round(float(q), 2) if (q is not None and math.isfinite(float(q))) else 0.0
        for q in values
    ]


def _resolve_capacity_basis(
    data: NormalizedElectrochemicalData,
    *,
    capacity_is_specific: bool,
    active_mass_mg: Optional[float],
    area_cm2: float,
) -> _CapacityBasis:
    if capacity_is_specific:
        cap_source = data.specific_capacity_mah_g if data.specific_capacity_mah_g else data.areal_capacity_mah_cm2
        trapz_scale = (1000.0 / active_mass_mg) if active_mass_mg is not None else (1.0 / area_cm2)
        return _CapacityBasis(cap_source=cap_source, capacity_unit="mAh/g", raw_scale=1.0, trapz_scale=trapz_scale)

    if active_mass_mg is not None:
        cap_source = data.specific_capacity_mah_g if data.specific_capacity_mah_g else data.areal_capacity_mah_cm2
        scale = 1000.0 / active_mass_mg
        return _CapacityBasis(cap_source=cap_source, capacity_unit="mAh/g", raw_scale=scale, trapz_scale=scale)

    if data.specific_capacity_mah_g:
        cap_source = data.specific_capacity_mah_g
        if (
            data.capacity_mah
            and len(data.capacity_mah) == len(cap_source)
            and data.capacity_mah[-1] > 1e-6
            and cap_source[-1] > 1e-6
        ):
            raw_scale = float(cap_source[-1] / data.capacity_mah[-1])
        else:
            raw_scale = 1.0
        return _CapacityBasis(cap_source=cap_source, capacity_unit="mAh/g", raw_scale=raw_scale, trapz_scale=raw_scale)

    inv_area = 1.0 / area_cm2
    return _CapacityBasis(
        cap_source=data.areal_capacity_mah_cm2,
        capacity_unit="mAh/cm²",
        raw_scale=inv_area,
        trapz_scale=inv_area,
    )


def _compute_polarity_capacity(
    runs: Sequence[np.ndarray[Any, Any]],
    raw_col: Optional[List[float]],
    t_arr: np.ndarray[Any, Any],
    i_arr: np.ndarray[Any, Any],
    n_points: int,
    basis: _CapacityBasis,
    *,
    ignore_raw_capacity: bool = False,
) -> float:
    total_q = 0.0
    for run in runs:
        if len(run) < 2:
            continue
        t_seg = t_arr[run].tolist()
        i_seg = i_arr[run].tolist()
        if ignore_raw_capacity:
            val_t, _ = MathEngine.compute_step_capacity_delta(
                time_s=t_seg,
                current_ma=i_seg,
                raw_capacity=None,
            )
            total_q += val_t * basis.trapz_scale
            continue
        raw_seg = (
            [raw_col[int(k)] for k in run]
            if raw_col is not None and len(raw_col) == n_points
            else None
        )
        val, method = MathEngine.compute_step_capacity_delta(
            time_s=t_seg,
            current_ma=i_seg,
            raw_capacity=raw_seg,
        )
        if method == "delta":
            total_q += val * basis.raw_scale
            continue
        if basis.cap_source is not None and len(basis.cap_source) == n_points:
            cap_seg = [basis.cap_source[int(k)] for k in run]
            val_c, meth_c = MathEngine.compute_step_capacity_delta(
                time_s=t_seg,
                current_ma=i_seg,
                raw_capacity=cap_seg,
            )
            if meth_c == "delta":
                total_q += val_c
                continue
        total_q += val * basis.trapz_scale
    return total_q


class FullCellAnalyzer:
    """Evaluates capacity retention, rate performance, CE, and Energy Efficiency in aqueous ZIB full cells."""

    def _analyze_summary_mode(
        self,
        data: NormalizedElectrochemicalData,
        *,
        capacity_is_specific: bool,
        active_mass_mg: Optional[float],
    ) -> _CycleSeriesResult:
        cycle_nums = (
            [int(c) for c in data.cycle_number]
            if data.cycle_number
            else list(range(1, len(data.time_s) + 1))
        )
        capacity_unit = "mAh/g" if (capacity_is_specific or active_mass_mg is not None) else "mAh"

        if data.specific_capacity_mah_g:
            q_discharges = _round_finite_capacities(data.specific_capacity_mah_g)
        elif data.capacity_discharge_mah:
            q_discharges = _round_finite_capacities(data.capacity_discharge_mah)
        elif data.capacity_mah:
            q_discharges = _round_finite_capacities(data.capacity_mah)
        elif "summary_capacity" in data.metadata:
            q_discharges = _round_finite_capacities(data.metadata["summary_capacity"])
        else:
            q_discharges = [0.0] * len(cycle_nums)

        raw_ces: Optional[List[Any]] = None
        ce_already_percent = False
        if data.coulombic_efficiency:
            raw_ces = list(data.coulombic_efficiency)
        elif "summary_coulombic_efficiency" in data.metadata:
            raw_ces = list(data.metadata["summary_coulombic_efficiency"])
        elif data.capacity_charge_mah and len(data.capacity_charge_mah) == len(q_discharges):
            # Divide strictly unit-matched discharge & charge columns (never mAh/g / mAh).
            qd_basis: Optional[Sequence[Any]] = None
            if (
                data.capacity_discharge_mah
                and len(data.capacity_discharge_mah) == len(data.capacity_charge_mah)
            ):
                qd_basis = data.capacity_discharge_mah
            elif (
                capacity_is_specific
                and data.specific_capacity_mah_g
                and len(data.specific_capacity_mah_g) == len(data.capacity_charge_mah)
            ):
                qd_basis = data.specific_capacity_mah_g
            elif (
                not capacity_is_specific
                and data.capacity_mah
                and len(data.capacity_mah) == len(data.capacity_charge_mah)
            ):
                qd_basis = data.capacity_mah

            if qd_basis is not None:
                ce_already_percent = True
                raw_ces = []
                for qd_raw, qc_raw in zip(qd_basis, data.capacity_charge_mah):
                    if qd_raw is None or qc_raw is None:
                        raw_ces.append(None)
                        continue
                    qd_f = float(qd_raw)
                    qc_f = float(qc_raw)
                    if math.isfinite(qd_f) and math.isfinite(qc_f) and qc_f > 0.0:
                        raw_ces.append(max(0.0, (qd_f / qc_f) * 100.0))
                    else:
                        raw_ces.append(None)

        warnings: List[str] = []
        anomalous_ce_detected = False
        ces: List[Optional[float]] = []
        if raw_ces is not None:
            ces, anomalous_cycles = normalize_ce_series(
                raw_ces,
                cycle_numbers=cycle_nums,
                fractional_median_threshold=0.0 if ce_already_percent else 1.5,
            )
            if anomalous_cycles:
                anomalous_ce_detected = True
                warnings.append(format_anomalous_ce_warning(anomalous_cycles))

        return _CycleSeriesResult(
            cycle_nums=cycle_nums,
            q_discharges=q_discharges,
            ces=ces,
            energy_efficiencies=[],
            capacity_unit=capacity_unit,
            anomalous_ce_detected=anomalous_ce_detected,
            warnings=warnings,
        )

    def _evaluate_timeseries_cycle(
        self,
        cyc: int,
        mask: np.ndarray[Any, Any],
        data: NormalizedElectrochemicalData,
        v_arr: np.ndarray[Any, Any],
        i_arr: np.ndarray[Any, Any],
        t_arr: np.ndarray[Any, Any],
        i_thresh: float,
        is_bidirectional: bool,
        basis: _CapacityBasis,
        *,
        ignore_raw_capacity: bool = False,
    ) -> Dict[str, Any]:
        n_points = len(v_arr)
        disch_idx = np.where(mask & np.isfinite(i_arr) & (i_arr < -i_thresh))[0]
        chg_idx = np.where(mask & np.isfinite(i_arr) & (i_arr > i_thresh))[0]
        disch_runs = [r for r in _split_contiguous_runs(disch_idx) if len(r) >= 2]
        chg_runs = [r for r in _split_contiguous_runs(chg_idx) if len(r) >= 2]
        has_disch = len(disch_runs) > 0
        has_chg = len(chg_runs) > 0

        q_disch = 0.0
        if has_disch:
            q_disch = _compute_polarity_capacity(
                disch_runs,
                data.capacity_discharge_mah,
                t_arr,
                i_arr,
                n_points,
                basis,
                ignore_raw_capacity=ignore_raw_capacity,
            )
        elif not is_bidirectional and basis.cap_source is not None and len(basis.cap_source) == n_points:
            cyc_cap = [
                float(basis.cap_source[idx])
                for idx, m in enumerate(mask)
                if m and math.isfinite(float(basis.cap_source[idx]))
            ]
            if cyc_cap:
                q_disch = (max(cyc_cap) - min(cyc_cap)) if max(cyc_cap) > min(cyc_cap) else cyc_cap[0]

        q_chg = (
            _compute_polarity_capacity(
                chg_runs,
                data.capacity_charge_mah,
                t_arr,
                i_arr,
                n_points,
                basis,
                ignore_raw_capacity=ignore_raw_capacity,
            )
            if has_chg
            else 0.0
        )

        ce: Optional[float] = None
        if is_bidirectional and q_chg > 0.0 and q_disch > 0.0:
            ce = round(max(0.0, (q_disch / q_chg) * 100.0), 2)
        elif is_bidirectional and q_chg > 0.0 and has_disch and q_disch == 0.0:
            ce = 0.0
        elif data.coulombic_efficiency is not None and len(data.coulombic_efficiency) == n_points:
            raw_cyc_ces = [
                data.coulombic_efficiency[idx]
                for idx, m in enumerate(mask)
                if m
                and data.coulombic_efficiency[idx] is not None
                and math.isfinite(float(data.coulombic_efficiency[idx]))
                and float(data.coulombic_efficiency[idx]) > 0.0
            ]
            if raw_cyc_ces:
                norm_cyc_ces, _ = normalize_ce_series(
                    raw_cyc_ces,
                    fractional_median_threshold=1.05,
                )
                valid_c = [c for c in norm_cyc_ces if c is not None]
                if valid_c:
                    ce = round(float(np.mean(valid_c)), 2)

        ee_thresh = min(0.001, i_thresh)
        ee_chg_runs = [
            r for r in _split_contiguous_runs(np.where(mask & np.isfinite(i_arr) & (i_arr > ee_thresh))[0])
            if len(r) >= 2
        ]
        ee_disch_runs = [
            r for r in _split_contiguous_runs(np.where(mask & np.isfinite(i_arr) & (i_arr < -ee_thresh))[0])
            if len(r) >= 2
        ]
        ee: Optional[float] = None
        if ee_chg_runs and ee_disch_runs:
            e_chg = _integrate_energy_segments(v_arr, i_arr, t_arr, ee_chg_runs)
            e_disch = _integrate_energy_segments(v_arr, i_arr, t_arr, ee_disch_runs)
            if e_chg > 0.0:
                ee = round(max(0.0, (e_disch / e_chg) * 100.0), 2)

        disch_dur_s = float(sum(max(0.0, float(t_arr[r[-1]] - t_arr[r[0]])) for r in disch_runs))
        chg_dur_s = float(sum(max(0.0, float(t_arr[r[-1]] - t_arr[r[0]])) for r in chg_runs))
        disch_end_idx = int(disch_runs[-1][-1]) if disch_runs else -1
        chg_end_idx = int(chg_runs[-1][-1]) if chg_runs else -1

        disch_start_v: Optional[float] = None
        disch_end_v: Optional[float] = None
        disch_v_span = 0.0
        if disch_runs:
            first_v = v_arr[disch_runs[0]]
            first_fin = first_v[np.isfinite(first_v)]
            last_v = v_arr[disch_runs[-1]]
            last_fin = last_v[np.isfinite(last_v)]
            if len(first_fin) > 0:
                head_n = max(1, len(first_fin) // 10)
                disch_start_v = float(np.median(first_fin[:head_n]))
            if len(last_fin) > 0:
                tail_n = max(1, len(last_fin) // 10)
                disch_end_v = float(np.min(last_fin[-tail_n:]))
            if disch_start_v is not None and disch_end_v is not None:
                disch_v_span = max(0.0, disch_start_v - disch_end_v)

        return {
            "cyc": cyc,
            "q_disch": round(q_disch, 2),
            "q_chg": round(q_chg, 2),
            "ce": ce,
            "ee": ee,
            "has_chg": has_chg,
            "has_disch": has_disch,
            "disch_dur_s": disch_dur_s,
            "chg_dur_s": chg_dur_s,
            "disch_end_idx": disch_end_idx,
            "chg_end_idx": chg_end_idx,
            "disch_start_v": disch_start_v,
            "disch_end_v": disch_end_v,
            "disch_v_span": disch_v_span,
        }

    def _analyze_timeseries_mode(
        self,
        data: NormalizedElectrochemicalData,
        *,
        capacity_is_specific: bool,
        active_mass_mg: Optional[float],
        area_cm2: float,
    ) -> _CycleSeriesResult:
        v_arr = np.asarray(data.voltage_v, dtype=float)
        i_arr = np.asarray(data.current_ma, dtype=float)
        t_arr = np.asarray(data.time_s, dtype=float)
        i_thresh = compute_current_threshold(i_arr)
        ignore_raw_cap = str(data.metadata.get("capacity_mode") or "") == "numerical_trapezoidal"

        if data.cycle_number is not None and len(data.cycle_number) == len(v_arr):
            c_arr = np.asarray(data.cycle_number, dtype=int)
        else:
            c_arr = _infer_cycles_from_polarity(i_arr, i_thresh=i_thresh)

        basis = _resolve_capacity_basis(
            data,
            capacity_is_specific=capacity_is_specific,
            active_mass_mg=active_mass_mg,
            area_cm2=area_cm2,
        )
        cycles = sorted(int(c) for c in set(c_arr.tolist()) if int(c) >= 0)
        is_bidirectional = bool(np.any(np.isfinite(i_arr) & (i_arr < -i_thresh))) and bool(
            np.any(np.isfinite(i_arr) & (i_arr > i_thresh))
        )

        cycle_records = [
            self._evaluate_timeseries_cycle(
                cyc,
                c_arr == cyc,
                data,
                v_arr,
                i_arr,
                t_arr,
                i_thresh,
                is_bidirectional,
                basis,
                ignore_raw_capacity=ignore_raw_cap,
            )
            for cyc in cycles
        ]

        warnings: List[str] = []
        cap_sanity_warn = data.metadata.get("capacity_sanity_warning")
        if cap_sanity_warn:
            warnings.append(str(cap_sanity_warn))

        if is_bidirectional and len(cycle_records) >= 2:
            complete_prior = [
                r for r in cycle_records[:-1] if r["has_chg"] and r["has_disch"] and r["q_disch"] > 0.0
            ]
            prev_rec = cycle_records[-2]
            last_rec = cycle_records[-1]
            if complete_prior and not (last_rec["has_chg"] and last_rec["has_disch"]):
                cycle_records = cycle_records[:-1]
                warnings.append(
                    f"Excluded incomplete trailing half-cycle (Cycle {last_rec['cyc']}) "
                    f"from capacity retention and CE summaries."
                )
            elif (
                complete_prior
                and prev_rec["has_chg"]
                and prev_rec["has_disch"]
                and prev_rec["q_disch"] > 0.0
                and last_rec["has_chg"]
                and last_rec["has_disch"]
                and last_rec["q_disch"] > 0.0
                and last_rec["disch_end_idx"] > last_rec["chg_end_idx"]
            ):
                recent_prior = complete_prior[-5:]
                med_q_disch = float(np.median([r["q_disch"] for r in recent_prior]))
                med_disch_dur = float(np.median([r["disch_dur_s"] for r in recent_prior]))
                med_q_chg = float(np.median([r["q_chg"] for r in recent_prior]))
                med_v_span = float(np.median([r["disch_v_span"] for r in recent_prior]))
                prior_end_vs = [r["disch_end_v"] for r in recent_prior if r["disch_end_v"] is not None]
                med_end_v: Optional[float] = float(np.median(prior_end_vs)) if prior_end_vs else None

                chg_is_normal = med_q_chg <= 0.0 or last_rec["q_chg"] >= 0.50 * med_q_chg
                prior_has_cutoff = med_v_span >= 0.05 and med_end_v is not None
                is_partial_disch = False
                if chg_is_normal and prior_has_cutoff and med_end_v is not None and last_rec["disch_end_v"] is not None:
                    missed_cutoff = float(last_rec["disch_end_v"]) > med_end_v + max(0.08, 0.15 * med_v_span)
                    short_disch = (
                        (med_q_disch > 0.0 and last_rec["q_disch"] < 0.80 * med_q_disch)
                        or (med_disch_dur > 0.0 and last_rec["disch_dur_s"] < 0.80 * med_disch_dur)
                    )
                    is_partial_disch = missed_cutoff and short_disch
                elif chg_is_normal and not prior_has_cutoff:
                    is_partial_disch = (
                        med_q_disch > 0.0
                        and last_rec["q_disch"] < 0.50 * med_q_disch
                        and (med_disch_dur <= 0.0 or last_rec["disch_dur_s"] < 0.50 * med_disch_dur)
                        and (last_rec["q_chg"] <= 0.0 or last_rec["q_disch"] < 0.50 * last_rec["q_chg"])
                    )

                if is_partial_disch:
                    cycle_records = cycle_records[:-1]
                    warnings.append(
                        f"Excluded truncated/incomplete final discharge step (Cycle {last_rec['cyc']}) "
                        f"from capacity retention and CE summaries."
                    )

        cycle_nums = [int(r["cyc"]) for r in cycle_records]
        q_discharges = [float(r["q_disch"]) for r in cycle_records]
        ces: List[Optional[float]] = [r["ce"] for r in cycle_records]
        energy_efficiencies: List[Optional[float]] = [r["ee"] for r in cycle_records]
        anomalous_cycles = [
            int(r["cyc"]) for r in cycle_records if r["ce"] is not None and float(r["ce"]) > 100.0
        ]

        anomalous_ce_detected = bool(anomalous_cycles)
        if anomalous_ce_detected:
            max_ce = max(c for c in ces if c is not None)
            warnings.append(format_anomalous_ce_warning(anomalous_cycles, max_ce=max_ce))

        return _CycleSeriesResult(
            cycle_nums=cycle_nums,
            q_discharges=q_discharges,
            ces=ces,
            energy_efficiencies=energy_efficiencies,
            capacity_unit=basis.capacity_unit,
            anomalous_ce_detected=anomalous_ce_detected,
            warnings=warnings,
        )

    def analyze(self, data: NormalizedElectrochemicalData) -> FullCellAnalysis:
        capacity_is_specific = bool(data.metadata.get("capacity_is_specific", False))
        active_mass_mg = _resolve_active_mass_mg(data.metadata)
        area_cm2 = resolve_electrode_area(data, strict=True)

        if _is_summary_dataset(data):
            series = self._analyze_summary_mode(
                data,
                capacity_is_specific=capacity_is_specific,
                active_mass_mg=active_mass_mg,
            )
        elif len(data.voltage_v) > 0:
            series = self._analyze_timeseries_mode(
                data,
                capacity_is_specific=capacity_is_specific,
                active_mass_mg=active_mass_mg,
                area_cm2=area_cm2,
            )
        else:
            series = _CycleSeriesResult(
                cycle_nums=[],
                q_discharges=[],
                ces=[],
                energy_efficiencies=[],
                capacity_unit="mAh/g",
                anomalous_ce_detected=False,
                warnings=[],
            )

        init_idx: Optional[int] = next(
            (idx for idx, q in enumerate(series.q_discharges) if q > 0.0),
            None,
        )
        init_q = (
            series.q_discharges[init_idx]
            if init_idx is not None
            else (series.q_discharges[0] if series.q_discharges else 0.0)
        )
        # Never skip trailing dead Q=0 cycles via valid_qs[-1]
        final_q = series.q_discharges[-1] if series.q_discharges else 0.0
        retention = (final_q / init_q * 100.0) if init_q > 0.0 else 0.0

        valid_ces = [c for c in series.ces if c is not None and math.isfinite(c)]
        avg_ce: Optional[float] = round(float(np.mean(valid_ces)), 2) if valid_ces else None

        finite_ees = [
            e for e in series.energy_efficiencies if e is not None and math.isfinite(e)
        ]
        avg_ee: Optional[float] = round(float(np.mean(finite_ees)), 2) if finite_ees else None
        final_ee: Optional[float] = finite_ees[-1] if finite_ees else None

        warnings = list(series.warnings)
        anomalous_ce_detected = series.anomalous_ce_detected
        eol_80_cycle: Optional[int] = None
        sudden_death_cycle: Optional[int] = None
        overcharge_short_detected = False

        if init_idx is not None and init_q > 0.0:
            for idx in range(init_idx + 1, len(series.q_discharges)):
                if series.q_discharges[idx] < 0.80 * init_q:
                    eol_80_cycle = series.cycle_nums[idx]
                    break

            for idx in range(init_idx + 1, len(series.q_discharges)):
                prev_q = series.q_discharges[idx - 1]
                curr_q = series.q_discharges[idx]
                if prev_q >= 0.30 * init_q and curr_q <= 0.50 * prev_q:
                    # Require non-recovery so rate-capability step-downs do not false-trigger
                    if max(series.q_discharges[idx:]) < 0.70 * prev_q:
                        sudden_death_cycle = series.cycle_nums[idx]
                        warnings.append(
                            f"Sudden-death capacity collapse detected at Cycle {sudden_death_cycle} "
                            f"({prev_q:.2f} -> {curr_q:.2f} {series.capacity_unit})."
                        )
                        break

            if final_q <= 0.0 and sudden_death_cycle is None:
                warnings.append(
                    f"Dead trailing cycle detected (final discharge capacity = 0.0 {series.capacity_unit}, "
                    f"retention = 0.0%)."
                )

        low_ce_entries = [
            (cyc, float(ce))
            for cyc, ce in zip(series.cycle_nums, series.ces)
            if ce is not None and math.isfinite(float(ce)) and float(ce) < 50.0
        ]
        if low_ce_entries:
            overcharge_short_detected = True
            min_low_ce = min(ce for _, ce in low_ce_entries)
            first_low_cyc = low_ce_entries[0][0]
            warnings.append(
                f"Severe low CE (<50%) / overcharge micro-short detected on {len(low_ce_entries)} cycle(s) "
                f"(min {min_low_ce:.2f}%, first at Cycle {first_low_cyc}): check internal micro-short or "
                f"severe parasitic side reaction."
            )

        if avg_ce is not None and avg_ce > 105.0:
            anomalous_ce_detected = True
            if not any("anomalous ce" in w.lower() for w in warnings):
                warnings.append(
                    f"Sustained anomalous average CE ({avg_ce:.2f}% > 105%): check unit scaling or parasitic shuttle."
                )

        failure_mode = "none"
        if overcharge_short_detected:
            failure_mode = "overcharge_short"
        elif avg_ce is not None and avg_ce > 105.0:
            failure_mode = "anomalous_ce"
        elif (init_q > 0.0 and final_q <= 0.0) or (
            sudden_death_cycle is not None and init_q > 0.0 and final_q <= 0.10 * init_q
        ):
            failure_mode = "sudden_death"

        return FullCellAnalysis(
            initial_discharge_capacity_mah_g=init_q,
            final_discharge_capacity_mah_g=final_q,
            capacity_retention_percent=round(retention, 2),
            average_coulombic_efficiency_percent=avg_ce,
            energy_efficiency_percent=final_ee,
            average_energy_efficiency_percent=avg_ee,
            total_cycles=len(series.cycle_nums),
            capacity_unit=series.capacity_unit,
            cycle_numbers=series.cycle_nums,
            discharge_capacities_mah_g=series.q_discharges,
            coulombic_efficiencies=series.ces,
            energy_efficiencies=series.energy_efficiencies,
            anomalous_ce_detected=anomalous_ce_detected,
            failure_mode=failure_mode,
            eol_80_cycle=eol_80_cycle,
            sudden_death_cycle=sudden_death_cycle,
            overcharge_short_detected=overcharge_short_detected,
            warnings=warnings,
        )


__all__ = ["FullCellAnalyzer"]
