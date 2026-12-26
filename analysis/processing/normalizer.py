"""
Electrode Normalization Engine for Zinc-Ion Battery Characterization.
Normalizes raw cycler currents and capacities by geometric area (cm²) and active mass (mg).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from analysis.processing.math_engine import MathEngine
from analysis.processing.rest_detector import RestDetector
from analysis.processing.time_scaler import TimeScaler
from models import CyclerRawData, ElectrodeGeometry, NormalizedElectrochemicalData

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _NormalizedCapacityResult:
    cum_q: List[float]
    areal_cap: List[float]
    specific_cap: Optional[List[float]]
    dq_dv_values: Optional[List[float]]
    capacity_mode: str
    capacity_is_specific: bool


class ElectrochemicalNormalizer:
    """Normalizes raw cycler time series using physical electrode dimensions."""

    def __init__(self, geometry: Optional[ElectrodeGeometry] = None) -> None:
        self.geometry = geometry if geometry else ElectrodeGeometry()

    def _validate_geometry(self) -> Tuple[float, Optional[float]]:
        area_raw = self.geometry.area_cm2
        if area_raw is None or not math.isfinite(float(area_raw)) or float(area_raw) <= 0.0:
            raise ValueError(f"Electrode area_cm2 must be a positive finite number, got {area_raw!r}")
        area = float(area_raw)

        mass_raw = self.geometry.active_mass_mg
        mass_mg: Optional[float] = None
        if mass_raw is not None:
            if not math.isfinite(float(mass_raw)) or float(mass_raw) <= 0.0:
                raise ValueError(f"Electrode active_mass_mg must be positive and finite, got {mass_raw!r}")
            mass_mg = float(mass_raw)
        return area, mass_mg

    def _normalize_summary(
        self,
        trimmed_data: CyclerRawData,
        area: float,
        mass_mg: Optional[float],
        capacity_is_specific: bool,
    ) -> _NormalizedCapacityResult:
        raw_q = (
            trimmed_data.capacity_discharge_mah
            or trimmed_data.capacity_charge_mah
            or [0.0] * len(trimmed_data.time_s)
        )
        if capacity_is_specific:
            # Already in mAh/g (or numerically identical Ah/kg); never divide by active_mass_mg again
            specific_cap: Optional[List[float]] = [round(float(q), 3) for q in raw_q]
            cum_q = (
                [round(float(q) * mass_mg / 1000.0, 5) for q in raw_q]
                if mass_mg is not None
                else list(raw_q)
            )
        else:
            cum_q = list(raw_q)
            specific_cap = (
                [round(float(q) * 1000.0 / mass_mg, 3) for q in cum_q]
                if mass_mg is not None
                else None
            )

        areal_cap = [round(q / area, 5) for q in cum_q]
        return _NormalizedCapacityResult(
            cum_q=cum_q,
            areal_cap=areal_cap,
            specific_cap=specific_cap,
            dq_dv_values=None,
            capacity_mode="cycle_summary",
            capacity_is_specific=capacity_is_specific,
        )

    def _compute_unrolled_capacity(
        self,
        trimmed_data: CyclerRawData,
        capacity_is_specific: bool,
        extra_meta: Dict[str, Any],
    ) -> Tuple[List[float], str, bool]:
        n_pts = len(trimmed_data.time_s)
        chg_col = trimmed_data.capacity_charge_mah
        disch_col = trimmed_data.capacity_discharge_mah
        has_chg = chg_col is not None and len(chg_col) == n_pts and any(q > 0 for q in chg_col)
        has_disch = disch_col is not None and len(disch_col) == n_pts and any(q > 0 for q in disch_col)

        trapz_q, _, _ = MathEngine.integrate_capacity(
            time_s=trimmed_data.time_s,
            current_ma=trimmed_data.current_ma,
        )
        trapz_total = float(trapz_q[-1]) if trapz_q else 0.0

        if has_chg or has_disch:
            cum_chg = MathEngine.unroll_capacity_resets(chg_col) if (has_chg and chg_col is not None) else [0.0] * n_pts
            cum_disch = MathEngine.unroll_capacity_resets(disch_col) if (has_disch and disch_col is not None) else [0.0] * n_pts
            unrolled = [round(float(c) + float(d), 5) for c, d in zip(cum_chg, cum_disch)]

            arr_q = np.asarray(unrolled, dtype=float)
            is_structurally_valid = bool(
                len(arr_q) > 0
                and np.all(np.isfinite(arr_q))
                and np.all(arr_q >= -1e-5)
                and np.all(np.diff(arr_q) >= -1e-5)
                and arr_q[-1] > 0
            )

            sanity_ok = True
            if is_structurally_valid and not capacity_is_specific and trapz_total > 1e-4:
                ratio = float(arr_q[-1]) / trapz_total
                if ratio < 0.2 or ratio > 5.0:
                    sanity_ok = False
                    warn_msg = (
                        f"Manufacturer unrolled capacity ({arr_q[-1]:.4f} mAh) deviates from "
                        f"trapezoidal current integral ({trapz_total:.4f} mAh, ratio={ratio:.2f}x); "
                        f"falling back to numerical trapezoidal integration."
                    )
                    logger.warning(warn_msg)
                    extra_meta["capacity_sanity_warning"] = warn_msg

            if is_structurally_valid and sanity_ok:
                return unrolled, "unrolled_manufacturer", capacity_is_specific

        # Trapezoidal integral is always in absolute mAh, never specific mAh/g
        fallback_q = trapz_q if trapz_q else [0.0] * n_pts
        return fallback_q, "numerical_trapezoidal", False

    def _normalize_timeseries(
        self,
        trimmed_data: CyclerRawData,
        area: float,
        mass_mg: Optional[float],
        capacity_is_specific: bool,
        compute_dq_dv: bool,
        extra_meta: Dict[str, Any],
    ) -> _NormalizedCapacityResult:
        cum_q, capacity_mode, cap_is_spec = self._compute_unrolled_capacity(
            trimmed_data, capacity_is_specific, extra_meta
        )

        if cap_is_spec:
            specific_cap: Optional[List[float]] = [round(float(q), 3) for q in cum_q]
            if mass_mg is not None:
                cum_q = [round(float(q) * mass_mg / 1000.0, 5) for q in cum_q]
            areal_cap = [round(q / area, 5) for q in cum_q]
        else:
            areal_cap = [round(q / area, 5) for q in cum_q]
            specific_cap = (
                [round(q * 1000.0 / mass_mg, 3) for q in cum_q]
                if mass_mg is not None
                else None
            )

        dq_dv_values: Optional[List[float]] = None
        if compute_dq_dv and len(trimmed_data.voltage_v) >= 5:
            dq_dv_basis = specific_cap if specific_cap is not None else areal_cap
            dq_dv_values = MathEngine.compute_per_half_cycle_dq_dv(
                voltage_v=trimmed_data.voltage_v,
                capacity_mah=dq_dv_basis,
                current_ma=trimmed_data.current_ma,
                step_index=trimmed_data.step_index,
                cycle_number=trimmed_data.cycle_number,
            )
            extra_meta["dq_dv_unit"] = "mAh/(g·V)" if specific_cap is not None else "mAh/(cm²·V)"
            extra_meta["dq_dv_method"] = "per_half_cycle_savgol"

        return _NormalizedCapacityResult(
            cum_q=cum_q,
            areal_cap=areal_cap,
            specific_cap=specific_cap,
            dq_dv_values=dq_dv_values,
            capacity_mode=capacity_mode,
            capacity_is_specific=cap_is_spec,
        )

    @staticmethod
    def _resolve_ce_series(trimmed_data: CyclerRawData) -> Optional[List[float]]:
        if trimmed_data.coulombic_efficiency is not None:
            return trimmed_data.coulombic_efficiency
        raw_summary_ce = trimmed_data.metadata.get("summary_coulombic_efficiency")
        if raw_summary_ce:
            return [float("nan") if x is None else float(x) for x in raw_summary_ce]
        return None

    def process(
        self,
        raw_data: CyclerRawData,
        auto_trim_rest: bool = True,
        drop_rest_min: Optional[float] = None,
        compute_dq_dv: bool = True,
    ) -> NormalizedElectrochemicalData:
        """Transform raw cycler data into fully normalized, unit-scaled electrochemical dataset."""
        area, mass_mg = self._validate_geometry()

        is_summary = bool(raw_data.metadata.get("is_cycle_summary"))
        capacity_is_specific = bool(raw_data.metadata.get("capacity_is_specific", False))

        trimmed_data = raw_data
        trimmed_seconds = 0.0
        should_trim = not is_summary and (
            (drop_rest_min is not None and drop_rest_min > 0)
            or (drop_rest_min is None and auto_trim_rest)
        )
        if should_trim:
            trimmed_data, trimmed_seconds = RestDetector.trim_initial_rest(
                raw_data=raw_data,
                drop_rest_min=drop_rest_min,
            )

        display_time, time_unit = TimeScaler.scale_time_series(trimmed_data.time_s)
        current_density = [round(i / area, 5) for i in trimmed_data.current_ma]
        extra_meta: Dict[str, Any] = {}

        if is_summary:
            cap_res = self._normalize_summary(trimmed_data, area, mass_mg, capacity_is_specific)
        else:
            cap_res = self._normalize_timeseries(
                trimmed_data, area, mass_mg, capacity_is_specific, compute_dq_dv, extra_meta
            )

        merged_meta: Dict[str, Any] = {
            **trimmed_data.metadata,
            **extra_meta,
            "capacity_mode": cap_res.capacity_mode,
            "capacity_is_specific": cap_res.capacity_is_specific,
            "area_cm2": area,
            "active_mass_mg": mass_mg,
        }
        if trimmed_data.z_real_ohm is not None:
            merged_meta["z_real_ohm"] = trimmed_data.z_real_ohm
        if trimmed_data.z_imag_ohm is not None:
            merged_meta["z_imag_ohm"] = trimmed_data.z_imag_ohm
        if trimmed_data.frequency_hz is not None:
            merged_meta["frequency_hz"] = trimmed_data.frequency_hz

        keep_raw_cap = cap_res.capacity_mode != "numerical_trapezoidal"
        return NormalizedElectrochemicalData(
            time_s=trimmed_data.time_s,
            display_time=display_time,
            time_unit=time_unit,
            voltage_v=trimmed_data.voltage_v,
            current_ma=trimmed_data.current_ma,
            current_density_ma_cm2=current_density,
            capacity_mah=cap_res.cum_q,
            areal_capacity_mah_cm2=cap_res.areal_cap,
            specific_capacity_mah_g=cap_res.specific_cap,
            dq_dv=cap_res.dq_dv_values,
            step_index=trimmed_data.step_index,
            cycle_number=trimmed_data.cycle_number,
            capacity_charge_mah=trimmed_data.capacity_charge_mah if keep_raw_cap else None,
            capacity_discharge_mah=trimmed_data.capacity_discharge_mah if keep_raw_cap else None,
            coulombic_efficiency=self._resolve_ce_series(trimmed_data),
            rest_trimmed_seconds=trimmed_seconds,
            metadata=merged_meta,
        )
