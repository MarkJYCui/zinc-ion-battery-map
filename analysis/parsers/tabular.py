"""Shared tabular ingestion pipeline for ASCII and Excel cycler parsers.

Consolidates header/unit/composite-header resolution, SI channel unit scaling,
row-by-row accumulation (cycle summaries & time-series with sparse carry-forward),
epoch timestamp re-zeroing, generic capacity polarity unrolling, and `CyclerRawData`
assembly into a single strictly-typed implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from analysis.parsers.schema_aliases import (
    is_date_time_header,
    is_unit_row,
    is_z_imag_negated_header,
    match_canonical_channel,
    resolve_best_column_mapping,
)
from analysis.parsers.units_time import (
    clean_numeric_cell,
    detect_channel_unit,
    excel_serial_to_seconds,
    infer_datetime_format,
    is_calendar_datetime_str,
    is_specific_capacity_unit,
    parse_duration_to_seconds,
    split_generic_capacity_by_polarity,
)
from models import CyclerRawData

# Declarative SI conversion table: (canonical_channel, unit_code) -> (factor, divide)
_CHANNEL_UNIT_SCALES: Dict[Tuple[str, str], Tuple[float, bool]] = {
    ("time", "h"): (3600.0, False),
    ("time", "min"): (60.0, False),
    ("time", "ms"): (1000.0, True),
    ("current", "a"): (1000.0, False),
    ("current", "ua"): (1000.0, True),
    ("capacity_charge", "ah"): (1000.0, False),
    ("capacity_charge", "ah/g"): (1000.0, False),
    ("capacity_charge", "uah"): (1000.0, True),
    ("capacity_discharge", "ah"): (1000.0, False),
    ("capacity_discharge", "ah/g"): (1000.0, False),
    ("capacity_discharge", "uah"): (1000.0, True),
    ("capacity", "ah"): (1000.0, False),
    ("capacity", "ah/g"): (1000.0, False),
    ("capacity", "uah"): (1000.0, True),
    ("voltage", "mv"): (1000.0, True),
    ("frequency", "khz"): (1000.0, False),
    ("frequency", "mhz"): (1e6, False),
    ("z_real", "kohm"): (1000.0, False),
    ("z_real", "mohm"): (1000.0, True),
    ("z_imag", "kohm"): (1000.0, False),
    ("z_imag", "mohm"): (1000.0, True),
}


def rezero_epoch_timestamps(time_s: List[float]) -> List[float]:
    """Re-zero Unix/epoch-scale timestamps (`|t0| > 1e7`) to elapsed seconds from `t0`."""
    if time_s and abs(time_s[0]) > 1e7:
        t0 = time_s[0]
        return [round(t - t0, 4) for t in time_s]
    return time_s


def scale_channel_value(canon_name: str, val: float, unit: Optional[str]) -> float:
    """Scale a numeric channel sample into canonical SI/cycler units (s, V, mA, mAh, Hz, Ohm)."""
    if unit is None:
        return val
    spec = _CHANNEL_UNIT_SCALES.get((canon_name, unit))
    if spec is None:
        return val
    factor, is_divide = spec
    return (val / factor) if is_divide else (val * factor)


@dataclass(frozen=True)
class TabularHeaderSchema:
    """Resolved column mapping, units, and structural flags for a tabular cycler export."""

    header_idx: int
    data_start_idx: int
    raw_headers: List[str]
    effective_headers: List[str]
    col_mapping: Dict[int, str]
    header_units: Dict[int, str]
    next_is_unit: bool
    is_composite_header: bool
    has_step: bool
    has_cycle: bool
    has_cap_chg: bool
    has_cap_dchg: bool
    has_generic_cap: bool
    has_ce: bool
    has_voltage: bool
    has_freq: bool
    has_zreal: bool
    has_zimag: bool
    generic_cap_header: str
    capacity_is_specific: bool
    z_imag_sign_convention: Optional[str]
    time_col_idx: Optional[int]
    time_col_is_date: bool
    time_unit: Optional[str]
    is_cycle_summary: bool


def resolve_header_schema(
    header_row: Sequence[Any],
    next_row: Optional[Sequence[Any]] = None,
    *,
    header_idx: int = 0,
    min_channels: int = 2,
) -> Optional[TabularHeaderSchema]:
    """Resolve canonical column mapping, unit metadata, and summary flags from a candidate header row."""
    next_cells: Sequence[Any] = next_row if next_row is not None else ()
    next_is_unit = is_unit_row(next_cells) if next_cells else False

    single_matches: Dict[int, str] = {}
    for c_idx, cell in enumerate(header_row):
        if cell is None:
            continue
        canonical = match_canonical_channel(str(cell).strip())
        if canonical:
            single_matches[c_idx] = canonical

    is_composite_header = (len(single_matches) < min_channels) and (not next_is_unit) and bool(next_cells)

    row_raw = [str(c).strip() if c is not None else "" for c in header_row]
    row_eff = list(row_raw)
    matches: Dict[int, str] = {}
    units: Dict[int, str] = {}

    for c_idx, c_str in enumerate(row_raw):
        canonical = single_matches.get(c_idx)
        next_cell = (
            str(next_cells[c_idx]).strip()
            if (c_idx < len(next_cells) and next_cells[c_idx] is not None)
            else None
        )

        if not canonical and is_composite_header and next_cell:
            comp_str = f"{c_str} {next_cell}".strip()
            canonical = match_canonical_channel(comp_str)
            if canonical:
                row_eff[c_idx] = comp_str

        if not canonical:
            continue

        matches[c_idx] = canonical
        unit_arg = next_cell if next_is_unit else None
        detected_u = detect_channel_unit(row_eff[c_idx], unit_arg, channel=canonical)
        if detected_u:
            units[c_idx] = detected_u

    if len(matches) < min_channels:
        return None

    col_mapping = resolve_best_column_mapping(matches, row_eff)
    header_units = {k: units[k] for k in col_mapping if k in units}
    mapped_channels = set(col_mapping.values())

    has_step = "step_index" in mapped_channels
    has_cycle = "cycle_number" in mapped_channels
    has_cap_chg = "capacity_charge" in mapped_channels
    has_cap_dchg = "capacity_discharge" in mapped_channels
    has_generic_cap = "capacity" in mapped_channels
    has_ce = "coulombic_efficiency" in mapped_channels
    has_voltage = "voltage" in mapped_channels
    has_freq = "frequency" in mapped_channels
    has_zreal = "z_real" in mapped_channels
    has_zimag = "z_imag" in mapped_channels

    generic_cap_header = ""
    capacity_is_specific = False
    z_imag_sign_convention: Optional[str] = None
    time_col_idx: Optional[int] = None
    time_col_is_date = False
    time_unit: Optional[str] = None

    for col_idx, canon_name in col_mapping.items():
        eff_h = row_eff[col_idx] if col_idx < len(row_eff) else ""
        u_cell = (
            str(next_cells[col_idx]).strip()
            if (next_is_unit and col_idx < len(next_cells) and next_cells[col_idx] is not None)
            else None
        )
        if canon_name == "capacity":
            generic_cap_header = eff_h
        if canon_name in ("capacity", "capacity_charge", "capacity_discharge"):
            if is_specific_capacity_unit(header_units.get(col_idx), eff_h, u_cell):
                capacity_is_specific = True
        elif canon_name == "z_imag":
            z_imag_sign_convention = (
                "negative_imag" if is_z_imag_negated_header(eff_h) else "positive_imag"
            )
        elif canon_name == "time":
            time_col_idx = col_idx
            time_col_is_date = is_date_time_header(eff_h)
            time_unit = header_units.get(col_idx)

    is_cycle_summary = (
        not has_voltage
        and not has_zreal
        and (has_cycle or has_ce)
        and (has_generic_cap or has_cap_dchg or has_cap_chg or has_ce)
    )
    data_start_idx = header_idx + 2 if (next_is_unit or is_composite_header) else header_idx + 1

    return TabularHeaderSchema(
        header_idx=header_idx,
        data_start_idx=data_start_idx,
        raw_headers=row_raw,
        effective_headers=row_eff,
        col_mapping=col_mapping,
        header_units=header_units,
        next_is_unit=next_is_unit,
        is_composite_header=is_composite_header,
        has_step=has_step,
        has_cycle=has_cycle,
        has_cap_chg=has_cap_chg,
        has_cap_dchg=has_cap_dchg,
        has_generic_cap=has_generic_cap,
        has_ce=has_ce,
        has_voltage=has_voltage,
        has_freq=has_freq,
        has_zreal=has_zreal,
        has_zimag=has_zimag,
        generic_cap_header=generic_cap_header,
        capacity_is_specific=capacity_is_specific,
        z_imag_sign_convention=z_imag_sign_convention,
        time_col_idx=time_col_idx,
        time_col_is_date=time_col_is_date,
        time_unit=time_unit,
        is_cycle_summary=is_cycle_summary,
    )


def find_header_schema(
    rows: Sequence[Sequence[Any]],
    max_scan_rows: int = 30,
) -> Optional[TabularHeaderSchema]:
    """Scan leading rows of a table to locate and resolve the first valid cycler header row."""
    limit = min(len(rows), max_scan_rows)
    for r_idx in range(limit):
        next_row = rows[r_idx + 1] if r_idx + 1 < len(rows) else None
        schema = resolve_header_schema(rows[r_idx], next_row, header_idx=r_idx)
        if schema is not None:
            return schema
    return None


def build_base_metadata(
    schema: TabularHeaderSchema,
    source_name: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build standard parser metadata dictionary from a resolved `TabularHeaderSchema`."""
    metadata: Dict[str, Any] = {
        "source_file": source_name,
        "header_row": schema.header_idx,
        "raw_columns": schema.raw_headers,
        "mapped_channels": {
            schema.effective_headers[k]: v
            for k, v in schema.col_mapping.items()
            if k < len(schema.effective_headers)
        },
        "detected_units": {
            schema.effective_headers[k]: schema.header_units[k]
            for k in schema.header_units
            if k < len(schema.effective_headers)
        },
        "has_unit_row": schema.next_is_unit,
        "is_cycle_summary": schema.is_cycle_summary,
        "capacity_is_specific": schema.capacity_is_specific,
    }
    if schema.z_imag_sign_convention is not None:
        metadata["z_imag_sign_convention"] = schema.z_imag_sign_convention
    if extra:
        metadata.update(extra)
    return metadata


def _normalize_single_ce(ce_raw: float) -> float:
    return ce_raw * 100.0 if 0.0 < ce_raw <= 1.05 else ce_raw


class TabularRowAccumulator:
    """Row-by-row parser & accumulator shared by Excel and ASCII tabular ingestion."""

    def __init__(
        self,
        schema: TabularHeaderSchema,
        *,
        inferred_dt_fmt: Optional[str] = None,
        epoch_1904: bool = False,
        allow_excel_serial_date: bool = False,
        defer_calendar_datetimes: bool = False,
    ) -> None:
        self.schema = schema
        self.inferred_dt_fmt = inferred_dt_fmt
        self.epoch_1904 = epoch_1904
        self.allow_excel_serial_date = allow_excel_serial_date
        self.defer_calendar_datetimes = defer_calendar_datetimes

        self.time_s: List[float] = []
        self.voltage_v: List[float] = []
        self.current_ma: List[float] = []
        self.step_index: List[int] = []
        self.cycle_number: List[int] = []
        self.cap_charge: List[float] = []
        self.cap_discharge: List[float] = []
        self.generic_cap_raw: List[Optional[float]] = []
        self.coulombic_efficiency: List[float] = []
        self.frequency_hz: List[float] = []
        self.z_real_ohm: List[float] = []
        self.z_imag_ohm: List[float] = []
        self.raw_time_calendar_entries: List[Tuple[int, str]] = []

        self._last_step_val = 0
        self._last_cycle_val = 0
        self._last_cap_chg_val = 0.0
        self._last_cap_dchg_val = 0.0

    def _parse_time_value(
        self,
        val_raw: Any,
        unit: Optional[str],
    ) -> Tuple[Optional[float], Optional[str]]:
        if (
            self.allow_excel_serial_date
            and self.schema.time_col_is_date
            and isinstance(val_raw, (int, float))
            and not isinstance(val_raw, bool)
            and math.isfinite(float(val_raw))
            and 20000.0 <= float(val_raw) <= 80000.0
        ):
            return (
                excel_serial_to_seconds(
                    float(val_raw), epoch_1904=self.epoch_1904, time_only=False
                ),
                None,
            )

        if self.defer_calendar_datetimes and is_calendar_datetime_str(val_raw):
            return 0.0, str(val_raw)

        try:
            return (
                parse_duration_to_seconds(val_raw, unit=unit, date_format=self.inferred_dt_fmt),
                None,
            )
        except ValueError:
            num = clean_numeric_cell(val_raw)
            if num is None:
                return None, None
            return scale_channel_value("time", num, unit), None

    def _parse_row_values(self, row: Sequence[Any]) -> Tuple[Dict[str, float], Optional[str]]:
        row_vals: Dict[str, float] = {}
        row_calendar_time: Optional[str] = None
        for col_idx, canon_name in self.schema.col_mapping.items():
            val_raw = row[col_idx] if col_idx < len(row) else None
            if val_raw is None or (isinstance(val_raw, str) and not val_raw.strip()):
                continue
            if canon_name == "step_time":
                continue

            unit = self.schema.header_units.get(col_idx)
            if canon_name == "time":
                val, cal_str = self._parse_time_value(val_raw, unit)
                if cal_str is not None:
                    row_calendar_time = cal_str
            else:
                num = clean_numeric_cell(val_raw)
                val = scale_channel_value(canon_name, num, unit) if num is not None else None

            if val is not None and math.isfinite(val):
                row_vals[canon_name] = val

        return row_vals, row_calendar_time

    def _append_cycle_summary_row(self, row_vals: Dict[str, float]) -> None:
        s = self.schema
        cyc = int(row_vals.get("cycle_number", len(self.cycle_number) + 1))
        cap_val = float(
            row_vals.get(
                "capacity_discharge",
                row_vals.get("capacity", row_vals.get("capacity_charge", 0.0)),
            )
        )
        self.time_s.append(float((cyc - 1) * 3600.0))
        self.voltage_v.append(1.2)  # Nominal full-cell potential for schema integrity
        self.current_ma.append(1.0)
        self.cycle_number.append(cyc)
        self.cap_discharge.append(cap_val)

        if s.has_cap_chg:
            if "capacity_charge" in row_vals:
                self._last_cap_chg_val = float(row_vals["capacity_charge"])
            self.cap_charge.append(self._last_cap_chg_val)

        if s.has_ce:
            if "coulombic_efficiency" in row_vals:
                self.coulombic_efficiency.append(
                    _normalize_single_ce(float(row_vals["coulombic_efficiency"]))
                )
            else:
                self.coulombic_efficiency.append(float("nan"))

    def _append_timeseries_row(
        self,
        row_vals: Dict[str, float],
        row_calendar_time: Optional[str],
    ) -> None:
        s = self.schema
        row_idx = len(self.time_s)
        self.time_s.append(row_vals.get("time", float(row_idx)))
        if row_calendar_time is not None:
            self.raw_time_calendar_entries.append((row_idx, row_calendar_time))
        self.voltage_v.append(row_vals.get("voltage", 0.0))
        self.current_ma.append(row_vals.get("current", 0.0))

        if s.has_step:
            if "step_index" in row_vals:
                self._last_step_val = int(row_vals["step_index"])
            self.step_index.append(self._last_step_val)
        if s.has_cycle:
            if "cycle_number" in row_vals:
                self._last_cycle_val = int(row_vals["cycle_number"])
            self.cycle_number.append(self._last_cycle_val)

        if s.has_cap_chg:
            if "capacity_charge" in row_vals:
                self._last_cap_chg_val = float(row_vals["capacity_charge"])
            self.cap_charge.append(self._last_cap_chg_val)
        if s.has_cap_dchg:
            if "capacity_discharge" in row_vals:
                self._last_cap_dchg_val = float(row_vals["capacity_discharge"])
            self.cap_discharge.append(self._last_cap_dchg_val)
        if s.has_generic_cap and not s.has_cap_chg and not s.has_cap_dchg:
            self.generic_cap_raw.append(row_vals.get("capacity", None))

        if s.has_ce:
            if "coulombic_efficiency" in row_vals:
                self.coulombic_efficiency.append(
                    _normalize_single_ce(float(row_vals["coulombic_efficiency"]))
                )
            else:
                self.coulombic_efficiency.append(float("nan"))

        if s.has_freq:
            self.frequency_hz.append(float(row_vals.get("frequency", float("nan"))))
        if s.has_zreal:
            self.z_real_ohm.append(float(row_vals.get("z_real", float("nan"))))
        if s.has_zimag:
            self.z_imag_ohm.append(float(row_vals.get("z_imag", float("nan"))))

    def add_row(self, row: Sequence[Any]) -> None:
        """Parse and accumulate a single data row, skipping non-numeric or incomplete rows."""
        try:
            row_vals, row_calendar_time = self._parse_row_values(row)
            if not row_vals:
                return
            if self.schema.is_cycle_summary:
                self._append_cycle_summary_row(row_vals)
                return
            if "voltage" not in row_vals and "z_real" not in row_vals:
                return
            self._append_timeseries_row(row_vals, row_calendar_time)
        except (ValueError, TypeError, IndexError):
            return


def finalize_raw_data(
    acc: TabularRowAccumulator,
    *,
    metadata: Dict[str, Any],
    error_label: str,
) -> CyclerRawData:
    """Resolve deferred datetimes, re-zero epochs, split generic capacity, and build `CyclerRawData`."""
    if not acc.time_s:
        raise ValueError(f"No valid numeric data points parsed from {error_label}")

    s = acc.schema
    time_s = list(acc.time_s)

    if acc.raw_time_calendar_entries:
        inferred_dt_fmt = infer_datetime_format([dt_s for _, dt_s in acc.raw_time_calendar_entries])
        if inferred_dt_fmt:
            metadata["inferred_date_format"] = inferred_dt_fmt
        for row_idx, raw_dt in acc.raw_time_calendar_entries:
            try:
                time_s[row_idx] = parse_duration_to_seconds(
                    raw_dt, unit=s.time_unit, date_format=inferred_dt_fmt
                )
            except ValueError:
                time_s[row_idx] = float(row_idx)

    time_s = rezero_epoch_timestamps(time_s)

    cap_charge = acc.cap_charge
    cap_discharge = acc.cap_discharge
    if not s.is_cycle_summary and s.has_generic_cap and not s.has_cap_chg and not s.has_cap_dchg:
        cap_charge, cap_discharge = split_generic_capacity_by_polarity(
            acc.generic_cap_raw,
            acc.current_ma,
            header_hint=s.generic_cap_header,
        )

    n = len(time_s)
    final_has_cap_chg = (
        (s.has_cap_chg and len(cap_charge) == n)
        or (not s.is_cycle_summary and s.has_generic_cap and len(cap_charge) == n)
    )
    final_has_cap_dchg = (
        (s.has_cap_dchg and len(cap_discharge) == n)
        or (s.has_generic_cap and len(cap_discharge) == n)
        or (s.is_cycle_summary and len(cap_discharge) == n)
    )
    final_has_ce = (
        s.has_ce
        and len(acc.coulombic_efficiency) == n
        and any(math.isfinite(x) for x in acc.coulombic_efficiency)
    )

    if s.is_cycle_summary:
        if final_has_ce:
            metadata["summary_coulombic_efficiency"] = [
                x if math.isfinite(x) else None for x in acc.coulombic_efficiency
            ]
        metadata["summary_cycle_number"] = acc.cycle_number
        metadata["summary_capacity"] = cap_discharge

    return CyclerRawData(
        time_s=time_s,
        voltage_v=acc.voltage_v,
        current_ma=acc.current_ma,
        step_index=acc.step_index if s.has_step else None,
        cycle_number=acc.cycle_number if (s.has_cycle or s.is_cycle_summary) else None,
        capacity_charge_mah=cap_charge if final_has_cap_chg else None,
        capacity_discharge_mah=cap_discharge if final_has_cap_dchg else None,
        coulombic_efficiency=acc.coulombic_efficiency if final_has_ce else None,
        frequency_hz=acc.frequency_hz if s.has_freq else None,
        z_real_ohm=acc.z_real_ohm if s.has_zreal else None,
        z_imag_ohm=acc.z_imag_ohm if s.has_zimag else None,
        metadata=metadata,
    )


__all__ = [
    "TabularHeaderSchema",
    "TabularRowAccumulator",
    "build_base_metadata",
    "finalize_raw_data",
    "find_header_schema",
    "resolve_header_schema",
    "rezero_epoch_timestamps",
    "scale_channel_value",
]
