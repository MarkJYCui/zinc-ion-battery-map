"""
Smart Rest-Period Auto-Detection and Trimming for Battery Cycler Ingestion.
Automatically detects and removes leading Open Circuit Voltage (OCV) rest steps
and re-zeros time to begin precisely at the initiation of galvanostatic cycling.
"""

import logging
from typing import Tuple, Optional

from models import CyclerRawData

logger = logging.getLogger(__name__)


class RestDetector:
    """Detects initial OCV rest period and trims leading non-cycling data."""

    @staticmethod
    def detect_rest_steps(
        current_ma: list[float],
        current_threshold_ma: float = 0.005,
    ) -> list[bool]:
        """Classify each point as rest or cycling based on current magnitude."""
        return [abs(c) <= current_threshold_ma for c in current_ma]

    @staticmethod
    def trim_initial_rest(
        raw_data: CyclerRawData,
        current_threshold_ma: float = 0.005,
        drop_rest_min: Optional[float] = None,
    ) -> Tuple[CyclerRawData, float]:
        """
        Identify initial rest period and return trimmed CyclerRawData with time zeroed.

        Semantics for `drop_rest_min`:
        - `None`: auto-detect leading rest where `|I| <= current_threshold_ma`.
        - `<= 0`: explicitly disable rest trimming and return `raw_data` unchanged.
        - `> 0`: trim points whose elapsed time `t - t0 < drop_rest_min * 60`;
          if `drop_rest_min` exceeds total duration, preserve data and attach a warning.
        """
        n_points = len(raw_data.time_s)
        if n_points == 0:
            return raw_data, 0.0

        # Explicit 0 (or negative) disables rest trimming
        if drop_rest_min is not None and drop_rest_min <= 0:
            return raw_data, 0.0

        t0 = float(raw_data.time_s[0])
        cutoff_idx: Optional[int] = None

        if drop_rest_min is not None and drop_rest_min > 0:
            cutoff_seconds = float(drop_rest_min) * 60.0
            for idx, t in enumerate(raw_data.time_s):
                if (float(t) - t0) >= cutoff_seconds:
                    cutoff_idx = idx
                    break
            if cutoff_idx is None:
                duration_s = max(0.0, float(raw_data.time_s[-1]) - t0)
                warning_msg = (
                    f"Requested drop_rest_min={drop_rest_min:g} min ({cutoff_seconds:.1f} s) "
                    f"exceeds total test duration ({duration_s:.1f} s); no points were trimmed."
                )
                logger.warning(warning_msg)
                warned_meta = dict(raw_data.metadata)
                warned_meta["rest_trim_warning"] = warning_msg
                warned_data = raw_data.model_copy(update={"metadata": warned_meta})
                return warned_data, 0.0
        else:
            for idx, curr in enumerate(raw_data.current_ma):
                if abs(curr) > current_threshold_ma:
                    cutoff_idx = idx
                    break
            if cutoff_idx is None:
                cutoff_idx = 0

        if cutoff_idx == 0:
            return raw_data, 0.0

        t_cut = float(raw_data.time_s[cutoff_idx])
        trimmed_seconds = max(0.0, t_cut - t0)
        zeroed_time = [float(t) - t_cut for t in raw_data.time_s[cutoff_idx:]]

        metadata = dict(raw_data.metadata)
        metadata["trimmed_rest_seconds"] = trimmed_seconds
        metadata["trimmed_points_count"] = cutoff_idx

        trimmed_data = CyclerRawData(
            time_s=zeroed_time,
            voltage_v=raw_data.voltage_v[cutoff_idx:],
            current_ma=raw_data.current_ma[cutoff_idx:],
            step_index=raw_data.step_index[cutoff_idx:] if raw_data.step_index is not None else None,
            cycle_number=raw_data.cycle_number[cutoff_idx:] if raw_data.cycle_number is not None else None,
            capacity_charge_mah=(
                raw_data.capacity_charge_mah[cutoff_idx:]
                if raw_data.capacity_charge_mah is not None
                else None
            ),
            capacity_discharge_mah=(
                raw_data.capacity_discharge_mah[cutoff_idx:]
                if raw_data.capacity_discharge_mah is not None
                else None
            ),
            coulombic_efficiency=(
                raw_data.coulombic_efficiency[cutoff_idx:]
                if raw_data.coulombic_efficiency is not None
                else None
            ),
            frequency_hz=raw_data.frequency_hz[cutoff_idx:] if raw_data.frequency_hz is not None else None,
            z_real_ohm=raw_data.z_real_ohm[cutoff_idx:] if raw_data.z_real_ohm is not None else None,
            z_imag_ohm=raw_data.z_imag_ohm[cutoff_idx:] if raw_data.z_imag_ohm is not None else None,
            metadata=metadata,
        )

        return trimmed_data, trimmed_seconds
