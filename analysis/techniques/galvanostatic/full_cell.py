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
) -> float:
    total_q = 0.0
    for run in runs:
        if len(run) < 2:
            continue
        t_seg = t_arr[run].tolist()
        i_seg = i_arr[run].tolist()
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
        if data.coulombic_efficiency:
            raw_ces = list(data.coulombic_efficiency)
        elif "summary_coulombic_efficiency" in data.metadata:
            raw_ces = list(data.metadata["summary_coulombic_efficiency"])
        elif data.capacity_charge_mah and len(data.capacity_charge_mah) == len(q_discharges):
            raw_ces = [
                ((qd / float(qc)) * 100.0) if (qc is not None and math.isfinite(float(qc)) and float(qc) > 0.0) else None
                for qd, qc in zip(q_discharges, data.capacity_charge_mah)
            ]

        warnings: List[str] = []
        anomalous_ce_detected = False
        ces: List[Optional[float]] = []
        if raw_ces is not None:
            ces, anomalous_cycles = normalize_ce_series(raw_ces, cycle_numbers=cycle_nums)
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
                disch_runs, data.capacity_discharge_mah, t_arr, i_arr, n_points, basis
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
            _compute_polarity_capacity(chg_runs, data.capacity_charge_mah, t_arr, i_arr, n_points, basis)
            if has_chg
            else 0.0
        )

        ce: Optional[float] = None
        if q_chg > 0.0 and q_disch > 0.0:
            ce = round(max(0.0, (q_disch / q_chg) * 100.0), 2)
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
                    fractional_point_threshold=1.05,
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
        ee: Optional[float] = 0.0
        if ee_chg_runs and ee_disch_runs:
            e_chg = _integrate_energy_segments(v_arr, i_arr, t_arr, ee_chg_runs)
            e_disch = _integrate_energy_segments(v_arr, i_arr, t_arr, ee_disch_runs)
            if e_chg > 0.0:
                ee = round(max(0.0, (e_disch / e_chg) * 100.0), 2)

        return {
            "cyc": cyc,
            "q_disch": round(q_disch, 2),
            "q_chg": round(q_chg, 2),
            "ce": ce,
            "ee": ee,
            "has_chg": has_chg,
            "has_disch": has_disch,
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
                cyc, c_arr == cyc, data, v_arr, i_arr, t_arr, i_thresh, is_bidirectional, basis
            )
            for cyc in cycles
        ]

        warnings: List[str] = []
        if is_bidirectional and len(cycle_records) >= 2:
            complete_prior = [r for r in cycle_records[:-1] if r["has_chg"] and r["has_disch"]]
            last_rec = cycle_records[-1]
            if complete_prior and not (last_rec["has_chg"] and last_rec["has_disch"]):
                cycle_records = cycle_records[:-1]
                warnings.append(
                    f"Excluded incomplete trailing half-cycle (Cycle {last_rec['cyc']}) "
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

        valid_qs = [q for q in series.q_discharges if q > 0.0]
        init_q = valid_qs[0] if valid_qs else (series.q_discharges[0] if series.q_discharges else 0.0)
        final_q = valid_qs[-1] if valid_qs else (series.q_discharges[-1] if series.q_discharges else 0.0)
        retention = (final_q / init_q * 100.0) if init_q > 0.0 else 0.0

        valid_ces = [c for c in series.ces if c is not None and math.isfinite(c)]
        avg_ce: Optional[float] = round(float(np.mean(valid_ces)), 2) if valid_ces else None

        valid_ees = [
            e for e in series.energy_efficiencies if e is not None and math.isfinite(e) and e > 0.0
        ]
        avg_ee = round(float(np.mean(valid_ees)), 2) if valid_ees else 0.0
        final_ee = (
            valid_ees[-1]
            if valid_ees
            else (
                series.energy_efficiencies[-1]
                if series.energy_efficiencies and series.energy_efficiencies[-1] is not None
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
            total_cycles=len(series.cycle_nums),
            capacity_unit=series.capacity_unit,
            cycle_numbers=series.cycle_nums,
            discharge_capacities_mah_g=series.q_discharges,
            coulombic_efficiencies=series.ces,
            energy_efficiencies=series.energy_efficiencies,
            anomalous_ce_detected=series.anomalous_ce_detected,
            warnings=series.warnings,
        )


__all__ = ["FullCellAnalyzer"]
