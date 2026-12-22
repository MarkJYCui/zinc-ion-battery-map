"""
Electrode Normalization Engine for Zinc-Ion Battery Characterization.
Normalizes raw cycler currents and capacities by geometric area (cm²) and active mass (mg).
"""

import logging
import math
from typing import Any, Dict, List, Optional
import numpy as np

from models import CyclerRawData, ElectrodeGeometry, NormalizedElectrochemicalData
from analysis.processing.rest_detector import RestDetector
from analysis.processing.time_scaler import TimeScaler
from analysis.processing.math_engine import MathEngine

logger = logging.getLogger(__name__)


class ElectrochemicalNormalizer:
    """Normalizes raw cycler time series using physical electrode dimensions."""

    def __init__(self, geometry: Optional[ElectrodeGeometry] = None):
        self.geometry = geometry if geometry else ElectrodeGeometry()

    def process(
        self,
        raw_data: CyclerRawData,
        auto_trim_rest: bool = True,
        drop_rest_min: Optional[float] = None,
        compute_dq_dv: bool = True,
    ) -> NormalizedElectrochemicalData:
        """Transform raw cycler data into fully normalized, unit-scaled electrochemical dataset."""
        area = self.geometry.area_cm2
        if area is None or not math.isfinite(float(area)) or float(area) <= 0.0:
            raise ValueError(f"Electrode area_cm2 must be a positive finite number, got {area!r}")
        area = float(area)

        mass_mg = self.geometry.active_mass_mg
        if mass_mg is not None:
            if not math.isfinite(float(mass_mg)) or float(mass_mg) <= 0.0:
                raise ValueError(f"Electrode active_mass_mg must be positive and finite, got {mass_mg!r}")
            mass_mg = float(mass_mg)

        trimmed_data = raw_data
        trimmed_seconds = 0.0

        is_summary = bool(raw_data.metadata.get("is_cycle_summary"))
        capacity_is_specific = bool(raw_data.metadata.get("capacity_is_specific", False))

        # drop_rest_min == 0 (or negative) explicitly disables rest trimming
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
            raw_q = (
                trimmed_data.capacity_discharge_mah
                or trimmed_data.capacity_charge_mah
                or [0.0] * len(trimmed_data.time_s)
            )
            if capacity_is_specific:
                # Already in mAh/g (or numerically identical Ah/kg); never divide by active_mass_mg again
                specific_cap: Optional[List[float]] = [round(float(q), 3) for q in raw_q]
                if mass_mg is not None:
                    cum_q = [round(float(q) * mass_mg / 1000.0, 5) for q in raw_q]
                else:
                    cum_q = list(raw_q)
            else:
                cum_q = list(raw_q)
                if mass_mg is not None:
                    specific_cap = [round(float(q) * 1000.0 / mass_mg, 3) for q in cum_q]
                else:
                    specific_cap = list(cum_q)

            areal_cap = [round(q / area, 5) for q in cum_q]
            dq_dv_values = None
            capacity_mode = "cycle_summary"
        else:
            # Capacity calculation: first-principles unrolled throughput with trapezoidal fallback
            has_chg = (
                trimmed_data.capacity_charge_mah is not None
                and len(trimmed_data.capacity_charge_mah) == len(trimmed_data.time_s)
                and any(q > 0 for q in trimmed_data.capacity_charge_mah)
            )
            has_disch = (
                trimmed_data.capacity_discharge_mah is not None
                and len(trimmed_data.capacity_discharge_mah) == len(trimmed_data.time_s)
                and any(q > 0 for q in trimmed_data.capacity_discharge_mah)
            )

            cum_q = None
            capacity_mode = "numerical_trapezoidal"
            trapz_q, _, _ = MathEngine.integrate_capacity(
                time_s=trimmed_data.time_s,
                current_ma=trimmed_data.current_ma,
            )
            trapz_total = float(trapz_q[-1]) if trapz_q else 0.0

            if has_chg or has_disch:
                cum_chg = (
                    MathEngine.unroll_capacity_resets(trimmed_data.capacity_charge_mah)
                    if has_chg
                    else [0.0] * len(trimmed_data.time_s)
                )
                cum_disch = (
                    MathEngine.unroll_capacity_resets(trimmed_data.capacity_discharge_mah)
                    if has_disch
                    else [0.0] * len(trimmed_data.time_s)
                )
                unrolled = [round(float(c) + float(d), 5) for c, d in zip(cum_chg, cum_disch)]

                # Check validity: finite, non-negative, monotonic, and physically consistent with ∫|I|dt/3600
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
                    cum_q = unrolled
                    capacity_mode = "unrolled_manufacturer"

            if cum_q is None:
                cum_q = trapz_q if trapz_q else [0.0] * len(trimmed_data.time_s)
                capacity_mode = "numerical_trapezoidal"
                # Trapezoidal integral is always in absolute mAh, not specific mAh/g
                capacity_is_specific = False

            if capacity_is_specific:
                specific_cap = [round(float(q), 3) for q in cum_q]
                if mass_mg is not None:
                    cum_q = [round(float(q) * mass_mg / 1000.0, 5) for q in cum_q]
                areal_cap = [round(q / area, 5) for q in cum_q]
            else:
                areal_cap = [round(q / area, 5) for q in cum_q]
                specific_cap = None
                if mass_mg is not None:
                    specific_cap = [round(q * 1000.0 / mass_mg, 3) for q in cum_q]

            dq_dv_values = None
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

        ce_data = trimmed_data.coulombic_efficiency
        if ce_data is None and "summary_coulombic_efficiency" in trimmed_data.metadata:
            raw_summary_ce = trimmed_data.metadata["summary_coulombic_efficiency"]
            if raw_summary_ce:
                ce_data = [
                    float("nan") if x is None else float(x)
                    for x in raw_summary_ce
                ]

        return NormalizedElectrochemicalData(
            time_s=trimmed_data.time_s,
            display_time=display_time,
            time_unit=time_unit,
            voltage_v=trimmed_data.voltage_v,
            current_ma=trimmed_data.current_ma,
            current_density_ma_cm2=current_density,
            capacity_mah=cum_q,
            areal_capacity_mah_cm2=areal_cap,
            specific_capacity_mah_g=specific_cap,
            dq_dv=dq_dv_values,
            step_index=trimmed_data.step_index,
            cycle_number=trimmed_data.cycle_number,
            capacity_charge_mah=trimmed_data.capacity_charge_mah,
            capacity_discharge_mah=trimmed_data.capacity_discharge_mah,
            coulombic_efficiency=ce_data,
            rest_trimmed_seconds=trimmed_seconds,
            metadata={
                **trimmed_data.metadata,
                **extra_meta,
                'capacity_mode': capacity_mode,
                'capacity_is_specific': capacity_is_specific,
                'area_cm2': area,
                'active_mass_mg': mass_mg,
                **({'z_real_ohm': trimmed_data.z_real_ohm} if trimmed_data.z_real_ohm is not None else {}),
                **({'z_imag_ohm': trimmed_data.z_imag_ohm} if trimmed_data.z_imag_ohm is not None else {}),
                **({'frequency_hz': trimmed_data.frequency_hz} if trimmed_data.frequency_hz is not None else {}),
            },
        )
