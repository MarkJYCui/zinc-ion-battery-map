"""Electrochemical dataset exporters (`.csv`, `.xlsx`) and unified 6-technique diagnostic extractors.

Reuses `analysis.techniques.eis.normalize_eis_arrays` for canonical descending-frequency
EIS sign normalization and `orchestration.scoring.{resolve_active_symmetric_metric,resolve_full_cell_ee}`
across dataset exports and campaign dossiers.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import math
from typing import Any, List, Literal, Optional, Sequence, Tuple

from analysis.techniques.eis import normalize_eis_arrays
from exports.formatting import (
    fmt_num,
    format_failure_mode,
    is_finite_number,
    neutralize_csv_row,
    round_or_na,
)
from exports.openxml import make_multi_sheet_xlsx
from models import ElectrochemicalAnalysisReport, ElectrochemicalTechnique
from orchestration.scoring import (
    resolve_active_symmetric_metric,
    resolve_full_cell_ee,
)


# -----------------------------------------------------------------------------
# Unified 6-Technique Diagnostic Row Extractor
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class _DiagField:
    """Single canonical diagnostic metric row shared across Campaign XLSX/DOCX & Dataset XLSX."""

    label: str
    value: Any
    unit: str
    meaning: str
    decimals: Optional[int] = None
    docx_decimals: Optional[int] = None
    dataset_label: Optional[str] = None
    dataset_decimals: Optional[int] = None
    dataset_unit: Optional[str] = None
    in_campaign_xlsx: bool = True
    in_campaign_docx: bool = True
    in_dataset_xlsx: bool = True
    skip_none_in_docx: bool = False


def _collect_technique_diagnostic_fields(
    report: ElectrochemicalAnalysisReport,
) -> Tuple[List[_DiagField], set[str]]:
    """Extract canonical diagnostic metrics across all 6 techniques once."""
    fields: List[_DiagField] = []
    covered_keys: set[str] = set()

    if report.symmetric_cell is not None:
        symm = report.symmetric_cell
        tts = symm.total_test_summary
        act_hours = resolve_active_symmetric_metric(symm, "active_lifespan_hours", "total_lifespan_hours")
        mean_op = resolve_active_symmetric_metric(symm, "mean_overpotential_mv", "mean_overpotential_mv")
        mean_hyst = resolve_active_symmetric_metric(symm, "mean_hysteresis_mv", "mean_hysteresis_mv")
        act_cyc = resolve_active_symmetric_metric(symm, "active_cycles", "total_cycles")
        fm_raw = (
            (tts.get("failure_mode") if tts is not None and tts.get("failure_mode") else None)
            or symm.failure_mode
        )
        f_mode = format_failure_mode(fm_raw)
        f_time = (
            tts.get("failure_time_hours")
            if tts is not None and tts.get("failure_time_hours") is not None
            else symm.failure_time_hours
        )
        short_sc = (
            tts.get("short_circuit_detected")
            if tts is not None and tts.get("short_circuit_detected") is not None
            else symm.short_circuit_detected
        )

        fields.extend([
            _DiagField(
                "Total Cycles",
                symm.total_cycles,
                "cycles",
                "Total completed plating/stripping cycles",
                in_campaign_xlsx=False,
                in_campaign_docx=False,
            ),
            _DiagField(
                "Total Lifespan",
                symm.total_lifespan_hours,
                "h",
                "Total elapsed cycling duration",
                decimals=2,
                in_campaign_xlsx=False,
                in_campaign_docx=False,
            ),
            _DiagField(
                "Active Cycling Lifespan",
                act_hours,
                "h",
                "Stable plating/stripping duration before catastrophic failure",
                decimals=2,
                docx_decimals=1,
                dataset_label="Active Lifespan",
            ),
            _DiagField(
                "Active Cycles",
                act_cyc if act_cyc is not None else "N/A",
                "cycles",
                "Active cycles before failure",
                in_campaign_xlsx=False,
                in_campaign_docx=False,
            ),
            _DiagField(
                "Mean Cycling Overpotential",
                mean_op,
                "mV",
                "Average kinetic polarization during active cycling",
                decimals=2,
                docx_decimals=1,
                dataset_label="Mean Overpotential",
            ),
            _DiagField(
                "Mean Voltage Hysteresis",
                mean_hyst,
                "mV",
                "Average voltage difference between plating and stripping plateau",
                decimals=2,
                docx_decimals=1,
            ),
            _DiagField(
                "Total Cycles Evaluated",
                symm.total_cycles if symm.total_cycles is not None else (act_cyc if act_cyc is not None else 0),
                "cycles",
                "Total completed plating/stripping cycles",
                in_campaign_docx=False,
                in_dataset_xlsx=False,
            ),
            _DiagField(
                "Diagnosed Failure Mode",
                f_mode,
                "",
                "Dominant electrochemical degradation mechanism",
                dataset_label="Failure Mode",
                dataset_unit="-",
            ),
            _DiagField(
                "Failure Cycle",
                symm.failure_cycle if symm.failure_cycle is not None else "None",
                "-",
                "Cycle index at which failure occurred",
                in_campaign_xlsx=False,
                in_campaign_docx=False,
            ),
            _DiagField(
                "Hard Short-Circuit Detected",
                "Yes" if short_sc else "No",
                "",
                "Dendritic micro-short penetrating the separator",
                dataset_label="Short Circuit Detected",
                dataset_unit="-",
                in_campaign_docx=False,
            ),
            _DiagField(
                "Soft Short-Circuit Detected",
                "Yes" if symm.soft_short_detected else "No",
                "",
                "Localized transient dendritic contact or micro-shorts",
                dataset_label="Soft Short Detected",
                dataset_unit="-",
                in_campaign_docx=False,
            ),
            _DiagField(
                "Time to Failure",
                f_time,
                "h",
                "Time elapsed when cell polarization or impedance runaway occurred",
                decimals=2,
                dataset_label="Failure Time",
                in_campaign_docx=False,
                in_dataset_xlsx=symm.failure_time_hours is not None,
            ),
        ])
        covered_keys.update({
            "total_cycles", "total_lifespan_hours", "active_lifespan_hours", "active_cycles",
            "lifespan_h", "lifespan_hours", "mean_overpotential_mv", "overpotential_mv",
            "mean_hysteresis_mv", "hysteresis_mv", "failure_mode", "failure_cycle",
            "failure_time_hours", "short_circuit", "short_circuit_detected", "soft_short_detected",
        })

    if report.asymmetric_cell is not None:
        asym = report.asymmetric_cell
        fields.extend([
            _DiagField(
                "Average Coulombic Efficiency",
                asym.average_ce_percent,
                "%",
                "Average Zn plating/stripping reversibility across all cycles",
                decimals=2,
                docx_decimals=1,
            ),
            _DiagField(
                "Final Cycle Coulombic Efficiency",
                asym.final_ce_percent,
                "%",
                "End-of-test reversibility indicating interphase stability",
                decimals=2,
                docx_decimals=1,
                dataset_label="Final Coulombic Efficiency",
            ),
            _DiagField(
                "Cumulative Capacity Stripped",
                asym.cumulative_capacity_mah_cm2,
                "mAh/cm²",
                "Total charge passed before cell cutoff",
                decimals=2,
                dataset_label="Cumulative Plating Capacity",
                dataset_decimals=3,
                in_campaign_docx=False,
            ),
            _DiagField(
                "Mean Nucleation Overpotential",
                asym.mean_nucleation_overpotential_mv,
                "mV",
                "Thermodynamic energy barrier to initial Zn seed formation",
                decimals=2,
                docx_decimals=1,
            ),
            _DiagField(
                "Total Cycles Completed",
                asym.total_cycles,
                "cycles",
                "Reversibility cycling count",
                dataset_label="Total Cycles",
                in_campaign_docx=False,
            ),
        ])
        if getattr(asym, "anomalous_ce_detected", False):
            fields.append(_DiagField("Anomalous CE Detected", "Yes", "-", "", in_campaign_xlsx=False, in_campaign_docx=False))
        if getattr(asym, "warnings", None):
            fields.append(_DiagField("Diagnostic Warnings", "; ".join(asym.warnings), "-", "", in_campaign_xlsx=False, in_campaign_docx=False))
        covered_keys.update({
            "total_cycles", "average_ce_percent", "final_ce_percent", "cumulative_capacity_mah_cm2",
            "mean_nucleation_overpotential_mv", "anomalous_ce_detected",
        })

    if report.full_cell is not None:
        fc = report.full_cell
        cap_unit = getattr(fc, "capacity_unit", None) or "mAh/g"
        ee_val = resolve_full_cell_ee(fc)
        fields.extend([
            _DiagField(
                "Initial Discharge Capacity",
                fc.initial_discharge_capacity_mah_g,
                cap_unit,
                "Cathode-specific capacity in cycle 1",
                decimals=2,
                docx_decimals=1,
            ),
            _DiagField(
                "Final Discharge Capacity",
                fc.final_discharge_capacity_mah_g,
                cap_unit,
                "Cathode-specific capacity at final cycle",
                decimals=2,
                docx_decimals=1,
            ),
            _DiagField(
                "Capacity Retention",
                fc.capacity_retention_percent,
                "%",
                "Ratio of final to initial discharge capacity",
                decimals=2,
                docx_decimals=1,
            ),
            _DiagField(
                "Average Coulombic Efficiency",
                fc.average_coulombic_efficiency_percent,
                "%",
                "Mean charge-discharge coulombic reversibility",
                decimals=2,
                docx_decimals=1,
            ),
            _DiagField(
                "Average Energy Efficiency",
                ee_val,
                "%",
                "Round-trip energetic efficiency",
                decimals=2,
                docx_decimals=1,
            ),
            _DiagField(
                "Total Full Cell Cycles",
                fc.total_cycles,
                "cycles",
                "Full coin cell cycling lifespan",
                dataset_label="Total Cycles",
                in_campaign_docx=False,
            ),
        ])
        if getattr(fc, "anomalous_ce_detected", False):
            fields.append(_DiagField("Anomalous CE Detected", "Yes", "-", "", in_campaign_xlsx=False, in_campaign_docx=False))
        if getattr(fc, "warnings", None):
            fields.append(_DiagField("Diagnostic Warnings", "; ".join(fc.warnings), "-", "", in_campaign_xlsx=False, in_campaign_docx=False))
        covered_keys.update({
            "total_cycles", "initial_discharge_capacity_mah_g", "final_discharge_capacity_mah_g",
            "capacity_retention_percent", "average_coulombic_efficiency_percent",
            "average_energy_efficiency_percent", "energy_efficiency_percent", "capacity_unit",
        })

    if report.cv is not None:
        cv = report.cv
        fields.extend([
            _DiagField("Anodic Peak Potential (Epa)", cv.anodic_peak_potential_epa_v, "V", "Stripping peak potential", decimals=4, in_campaign_docx=False),
            _DiagField("Cathodic Peak Potential (Epc)", cv.cathodic_peak_potential_epc_v, "V", "Plating peak potential", decimals=4, in_campaign_docx=False),
            _DiagField(
                "Peak Potential Separation (ΔEp)",
                cv.peak_separation_delta_ep_mv,
                "mV",
                "Electrode kinetic reversibility index",
                decimals=2,
                docx_decimals=1,
                dataset_label="Peak Separation (ΔEp)",
                skip_none_in_docx=True,
            ),
            _DiagField(
                "Anodic Peak Current (Ipa)",
                cv.anodic_peak_current_ipa_ma,
                "mA",
                "Peak stripping current",
                decimals=3,
                docx_decimals=2,
                dataset_decimals=4,
                skip_none_in_docx=True,
            ),
            _DiagField("Cathodic Peak Current (Ipc)", cv.cathodic_peak_current_ipc_ma, "mA", "Peak plating current", decimals=3, dataset_decimals=4, in_campaign_docx=False),
            _DiagField("Current Ratio (Ipa/Ipc)", cv.current_ratio_ipa_ipc, "", "Stripping-to-plating current ratio", decimals=3, dataset_label="Peak Current Ratio (|Ipa/Ipc|)", dataset_unit="-", in_campaign_docx=False),
            _DiagField("Plating Onset Potential", cv.plating_onset_potential_v, "V", "Onset of cathodic Zn reduction", decimals=4, in_campaign_docx=False),
            _DiagField("Stripping Onset Potential", cv.stripping_onset_potential_v, "V", "Onset of anodic Zn stripping", decimals=4, in_campaign_xlsx=False, in_campaign_docx=False),
            _DiagField("Nucleation Overpotential", cv.nucleation_overpotential_mv, "mV", "Zn electrocrystallization nucleation barrier", decimals=2, in_campaign_docx=False),
        ])
        covered_keys.update({
            "epa_v", "epc_v", "delta_ep_mv", "ipa_ma", "ipc_ma", "current_ratio_ipa_ipc",
            "peak_separation_delta_ep_mv", "nucleation_overpotential_mv",
        })

    if report.lsv is not None:
        lsv = report.lsv
        fields.extend([
            _DiagField(
                "Corrosion Potential (Ecorr)",
                lsv.corrosion_potential_ecorr_v,
                "V",
                "Open-circuit resting thermodynamic corrosion potential",
                decimals=4,
                docx_decimals=3,
                dataset_label="Corrosion Potential (E_corr)",
                skip_none_in_docx=True,
            ),
            _DiagField(
                "Corrosion Current Density (Jcorr)",
                lsv.corrosion_current_jcorr_ma_cm2,
                "mA/cm²",
                "Tafel-extrapolated spontaneous corrosion rate",
                decimals=5,
                dataset_label="Corrosion Current Density (j_corr)",
                in_campaign_docx=False,
            ),
            _DiagField(
                "Cathodic Tafel Slope",
                lsv.tafel_slope_cathodic_mv_per_dec,
                "mV/dec",
                "Hydrogen evolution reaction kinetic barrier",
                decimals=2,
                docx_decimals=1,
                dataset_label="Cathodic Tafel Slope (βc)",
                skip_none_in_docx=True,
            ),
            _DiagField(
                "Anodic Tafel Slope",
                lsv.tafel_slope_anodic_mv_per_dec,
                "mV/dec",
                "Zinc dissolution reaction kinetic barrier",
                decimals=2,
                dataset_label="Anodic Tafel Slope (βa)",
                in_campaign_docx=False,
            ),
            _DiagField("HER Onset Potential", lsv.her_onset_potential_v, "V", "Potential at which parasitic hydrogen evolution initiates", decimals=4, in_campaign_docx=False),
            _DiagField("HER Threshold Current Density", lsv.her_current_density_threshold_ma_cm2, "mA/cm²", "Threshold current density for HER onset", decimals=3, in_campaign_xlsx=False, in_campaign_docx=False),
            _DiagField("Electrochemical Stability Window", lsv.electrochemical_stability_window_v, "V", "Operating voltage range before electrolyte breakdown", decimals=3, in_campaign_docx=False),
        ])
        covered_keys.update({
            "ecorr_v", "jcorr_ma_cm2", "her_onset_v", "her_onset_potential_v",
            "tafel_slope_cathodic_mv_per_dec", "tafel_slope_anodic_mv_per_dec",
            "electrochemical_stability_window_v", "esw_v",
        })

    if report.eis is not None:
        eis = report.eis
        fields.extend([
            _DiagField(
                "Solution Resistance (Rs)",
                eis.solution_resistance_rs_ohm,
                "Ω",
                "Ohmic electrolyte and hardware bulk resistance",
                decimals=3,
                docx_decimals=2,
                skip_none_in_docx=True,
            ),
            _DiagField(
                "Charge Transfer Resistance (Rct)",
                eis.charge_transfer_resistance_rct_ohm,
                "Ω",
                "Interfacial electrochemical charge transfer resistance",
                decimals=3,
                docx_decimals=2,
                skip_none_in_docx=True,
            ),
            _DiagField(
                "Characteristic Frequency (f0)",
                eis.characteristic_frequency_hz,
                "Hz",
                "Apex relaxation frequency of high-frequency semicircle",
                decimals=2,
                dataset_label="Characteristic Frequency (f_apex)",
                in_campaign_docx=False,
            ),
            _DiagField(
                "Equivalent Circuit Model",
                eis.equivalent_circuit or "R(RQ)",
                "",
                "Fitted Randles equivalent electrical circuit",
                dataset_unit="-",
                in_campaign_docx=False,
            ),
        ])
        covered_keys.update({
            "rs_ohm", "rct_ohm", "solution_resistance_rs_ohm", "charge_transfer_resistance_rct_ohm",
            "characteristic_frequency_hz", "equivalent_circuit",
        })

    return fields, covered_keys


def extract_technique_diagnostic_rows(
    report: ElectrochemicalAnalysisReport,
    *,
    mode: Literal["campaign_xlsx", "campaign_docx", "dataset_xlsx"],
) -> Tuple[List[List[Any]], set[str]]:
    """
    Format unified 6-technique diagnostic metric rows for Campaign XLSX/DOCX
    or Clean Dataset XLSX exports.
    """
    fields, covered_keys = _collect_technique_diagnostic_fields(report)
    rows: List[List[Any]] = []

    for f in fields:
        if mode == "campaign_xlsx":
            if not f.in_campaign_xlsx:
                continue
            val = round_or_na(f.value, f.decimals) if f.decimals is not None else f.value
            rows.append([f.label, val, f.unit, f.meaning])
        elif mode == "campaign_docx":
            if not f.in_campaign_docx:
                continue
            if f.skip_none_in_docx and f.value is None:
                continue
            dec = f.docx_decimals if f.docx_decimals is not None else f.decimals
            val_str = fmt_num(f.value, f".{dec}f") if dec is not None else str(f.value)
            rows.append([f.label, val_str, f.unit, f.meaning])
        else:
            if not f.in_dataset_xlsx:
                continue
            label = f.dataset_label or f.label
            dec = f.dataset_decimals if f.dataset_decimals is not None else f.decimals
            val = round_or_na(f.value, dec) if dec is not None else f.value
            unit = f.dataset_unit if f.dataset_unit is not None else (f.unit or "-")
            rows.append([label, val, unit])

    return rows, covered_keys


# -----------------------------------------------------------------------------
# Clean Electrochemical Dataset Builders (OriginLab / GraphPad Prism)
# -----------------------------------------------------------------------------

def build_eis_spectrum_rows(report: ElectrochemicalAnalysisReport) -> Optional[List[List[Any]]]:
    """
    Build technique-native EIS frequency-domain spectrum table sorted by descending frequency
    and normalized via `analysis.techniques.eis.normalize_eis_arrays`.
    """
    pdata = report.processed_data
    meta = pdata.metadata if (hasattr(pdata, "metadata") and isinstance(pdata.metadata, dict)) else {}
    zr_raw = meta.get("z_real_ohm") or []
    zi_raw = meta.get("z_imag_ohm") or []
    freq_raw = meta.get("frequency_hz") or []
    if not zr_raw or not zi_raw:
        return None

    n = min(len(zr_raw), len(zi_raw))
    freq_slice: Optional[Sequence[Any]] = freq_raw[:n] if len(freq_raw) >= n else None
    zr, neg_zi, freq, has_freq = normalize_eis_arrays(
        freq_slice,
        zr_raw[:n],
        zi_raw[:n],
        sign_convention=meta.get("z_imag_sign_convention"),
        min_points=1,
    )
    if len(zr) == 0:
        return None

    headers: List[Any] = ["Frequency (Hz)", "Z' (Ω)", "Z'' (Ω)", "-Z'' (Ω)", "|Z| (Ω)", "Phase (deg)"]
    rows: List[List[Any]] = [headers]
    for i in range(len(zr)):
        f_val: Any = round_or_na(float(freq[i]), 5) if (has_freq and i < len(freq)) else "N/A"
        zr_v = float(zr[i])
        neg_zi_v = float(neg_zi[i])
        pos_zi_v = -neg_zi_v if neg_zi_v != 0.0 else 0.0
        z_mag = math.hypot(zr_v, pos_zi_v)
        phase_deg = math.degrees(math.atan2(pos_zi_v, zr_v))
        rows.append([
            f_val,
            round(zr_v, 5),
            round(pos_zi_v, 5),
            round(neg_zi_v, 5),
            round(z_mag, 5),
            round(phase_deg, 3),
        ])
    return rows


def build_timeseries_rows(report: ElectrochemicalAnalysisReport) -> List[List[Any]]:
    """Build technique-adaptive primary data rows for CSV & Excel Sheet 1 (`Timeseries_Data`)."""
    tech_val = report.technique.value if hasattr(report.technique, "value") else str(report.technique)
    if tech_val == ElectrochemicalTechnique.EIS.value or (
        report.eis is not None and not report.symmetric_cell and not report.asymmetric_cell and not report.full_cell
    ):
        eis_rows = build_eis_spectrum_rows(report)
        if eis_rows is not None:
            return eis_rows

    pdata = report.processed_data
    n_pts = len(pdata.voltage_v) if pdata.voltage_v else len(pdata.time_s)
    area = (
        float(report.geometry.area_cm2)
        if (report.geometry and is_finite_number(report.geometry.area_cm2) and float(report.geometry.area_cm2) > 0)
        else 1.0
    )

    has_cycle = bool(pdata.cycle_number and len(pdata.cycle_number) >= n_pts and n_pts > 0)
    has_areal = bool(pdata.areal_capacity_mah_cm2 and len(pdata.areal_capacity_mah_cm2) >= n_pts and n_pts > 0)
    has_spec = bool(pdata.specific_capacity_mah_g and len(pdata.specific_capacity_mah_g) >= n_pts and n_pts > 0)
    has_dqdv = bool(pdata.dq_dv and len(pdata.dq_dv) >= n_pts and n_pts > 0)

    headers: List[Any] = ["Time (h)", "Potential (V)", "Current (mA)", "Current Density (mA/cm²)", "Capacity (mAh)"]
    if has_cycle:
        headers.append("Cycle Number")
    if has_areal:
        headers.append("Areal Capacity (mAh/cm²)")
    if has_spec:
        headers.append("Specific Capacity (mAh/g)")
    if has_dqdv:
        dq_unit = (pdata.metadata.get("dq_dv_unit") if isinstance(pdata.metadata, dict) else None) or "mAh/(cm²·V)"
        headers.append(f"dQ/dV ({dq_unit})")

    rows: List[List[Any]] = [headers]
    for i in range(n_pts):
        if pdata.time_s and i < len(pdata.time_s) and is_finite_number(pdata.time_s[i]):
            t_h: Any = round(float(pdata.time_s[i]) / 3600.0, 5)
        elif pdata.display_time and i < len(pdata.display_time) and is_finite_number(pdata.display_time[i]):
            dt_val = float(pdata.display_time[i])
            if pdata.time_unit == "min":
                t_h = round(dt_val / 60.0, 5)
            elif pdata.time_unit == "s":
                t_h = round(dt_val / 3600.0, 5)
            elif pdata.time_unit == "d":
                t_h = round(dt_val * 24.0, 5)
            else:
                t_h = round(dt_val, 5)
        else:
            t_h = 0.0

        v = round_or_na(pdata.voltage_v[i], 5, default=0.0) if (pdata.voltage_v and i < len(pdata.voltage_v)) else 0.0
        curr = round_or_na(pdata.current_ma[i], 5, default=0.0) if (pdata.current_ma and i < len(pdata.current_ma)) else 0.0

        if pdata.current_density_ma_cm2 and i < len(pdata.current_density_ma_cm2) and is_finite_number(pdata.current_density_ma_cm2[i]):
            j = round(float(pdata.current_density_ma_cm2[i]), 5)
        else:
            j = round(float(curr) / area, 5) if is_finite_number(curr) else 0.0

        cap = round_or_na(pdata.capacity_mah[i], 5, default=0.0) if (pdata.capacity_mah and i < len(pdata.capacity_mah)) else 0.0

        row: List[Any] = [t_h, v, curr, j, cap]
        if has_cycle and pdata.cycle_number is not None:
            row.append(pdata.cycle_number[i])
        if has_areal and pdata.areal_capacity_mah_cm2 is not None:
            row.append(round_or_na(pdata.areal_capacity_mah_cm2[i], 5))
        if has_spec and pdata.specific_capacity_mah_g is not None:
            row.append(round_or_na(pdata.specific_capacity_mah_g[i], 4))
        if has_dqdv and pdata.dq_dv is not None:
            row.append(round_or_na(pdata.dq_dv[i], 4))
        rows.append(row)

    return rows


def build_cycle_summary_rows(report: ElectrochemicalAnalysisReport) -> List[List[Any]]:
    """Build technique-adaptive Sheet 2 (`Cycle_Summary`) rows."""
    pdata = report.processed_data
    if report.symmetric_cell and report.symmetric_cell.cycle_metrics:
        rows: List[List[Any]] = [[
            "Cycle Number",
            "Plating Plateau (V)",
            "Stripping Plateau (V)",
            "Overpotential (mV)",
            "Voltage Hysteresis (mV)",
            "Areal Capacity (mAh/cm²)",
        ]]
        for m in report.symmetric_cell.cycle_metrics:
            rows.append([
                m.cycle_number,
                round_or_na(m.plating_plateau_v, 4),
                round_or_na(m.stripping_plateau_v, 4),
                round_or_na(m.overpotential_mv, 2),
                round_or_na(m.voltage_hysteresis_mv, 2),
                round_or_na(m.areal_capacity_mah_cm2, 4),
            ])
        return rows

    if report.asymmetric_cell and report.asymmetric_cell.cycle_metrics:
        rows = [[
            "Cycle Number",
            "Plating Capacity (mAh/cm²)",
            "Stripping Capacity (mAh/cm²)",
            "Plateau Overpotential (mV)",
            "Nucleation Overpotential (mV)",
            "Coulombic Efficiency (%)",
        ]]
        for am in report.asymmetric_cell.cycle_metrics:
            rows.append([
                am.cycle_number,
                round_or_na(am.plating_capacity_mah_cm2, 4),
                round_or_na(am.stripping_capacity_mah_cm2, 4),
                round_or_na(am.plateau_overpotential_mv, 2),
                round_or_na(am.nucleation_overpotential_mv, 2),
                round_or_na(am.coulombic_efficiency_percent, 2),
            ])
        return rows

    if report.full_cell and report.full_cell.cycle_numbers:
        fc = report.full_cell
        cap_unit = getattr(fc, "capacity_unit", None) or "mAh/g"
        rows = [[
            "Cycle Number",
            f"Discharge Capacity ({cap_unit})",
            "Coulombic Efficiency (%)",
            "Energy Efficiency (%)",
        ]]
        for idx, c_num in enumerate(fc.cycle_numbers):
            cap_v = round_or_na(fc.discharge_capacities_mah_g[idx], 3) if idx < len(fc.discharge_capacities_mah_g) else "N/A"
            ce_v = round_or_na(fc.coulombic_efficiencies[idx], 2) if idx < len(fc.coulombic_efficiencies) else "N/A"
            ee_v = round_or_na(fc.energy_efficiencies[idx], 2) if idx < len(fc.energy_efficiencies) else "N/A"
            rows.append([c_num, cap_v, ce_v, ee_v])
        return rows

    if report.eis is not None:
        eis_r = report.eis
        return [
            ["Equivalent Circuit", "Solution Resistance Rs (Ω)", "Charge Transfer Resistance Rct (Ω)", "Characteristic Frequency f_apex (Hz)"],
            [
                eis_r.equivalent_circuit or "R(RQ)",
                round_or_na(eis_r.solution_resistance_rs_ohm, 3),
                round_or_na(eis_r.charge_transfer_resistance_rct_ohm, 3),
                round_or_na(eis_r.characteristic_frequency_hz, 2),
            ],
        ]

    if pdata.cycle_number and pdata.coulombic_efficiency:
        rows = [["Cycle Number", "Coulombic Efficiency (%)"]]
        seen_cycles: set[int] = set()
        for c_num, ce_val in zip(pdata.cycle_number, pdata.coulombic_efficiency):
            if c_num not in seen_cycles:
                seen_cycles.add(c_num)
                rows.append([c_num, round_or_na(ce_val, 2)])
        return rows

    return [[
        "Cycle Number",
        "Plating Plateau (V)",
        "Stripping Plateau (V)",
        "Overpotential (mV)",
        "Voltage Hysteresis (mV)",
        "Coulombic Efficiency (%)",
    ]]


def generate_electrochemical_dataset_csv(report: ElectrochemicalAnalysisReport) -> str:
    """
    Generate clean, OriginLab / GraphPad Prism compatible CSV dataset.
    Exports EIS spectra for EIS reports and time-series (plus optional cycle/capacity/dQ/dV
    columns when present) for galvanostatic/CV/LSV reports, with CSV injection protection.
    """
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    rows = build_timeseries_rows(report)
    if rows:
        writer.writerow(rows[0])
        for row in rows[1:]:
            writer.writerow(neutralize_csv_row(row))
    return output.getvalue()


def generate_electrochemical_dataset_xlsx(report: ElectrochemicalAnalysisReport) -> bytes:
    """
    Generate multi-sheet Microsoft Excel workbook (.xlsx) with clean, publication-ready
    electrochemical datasets structured for OriginLab / GraphPad Prism:
    - Sheet 1 (Timeseries_Data): Technique-adaptive primary data (EIS spectra or Time-Series).
    - Sheet 2 (Cycle_Summary): Technique-adaptive cycle/summary metrics.
    - Sheet 3 (Technique_Diagnostics): Deduplicated, None-safe extracted technique metrics.
    """
    timeseries_rows = build_timeseries_rows(report)
    cycle_rows = build_cycle_summary_rows(report)

    diag_rows: List[List[Any]] = [["Diagnostic Metric", "Value", "Unit"]]
    tech_val = report.technique.value if hasattr(report.technique, "value") else str(report.technique)
    diag_rows.append(["Sample Identifier", report.sample_id, "-"])
    diag_rows.append(["File Source", report.file_source, "-"])
    diag_rows.append(["Evaluated Technique", tech_val, "-"])
    if report.geometry is not None:
        diag_rows.append(["Electrode Area", round_or_na(report.geometry.area_cm2, 4), "cm²"])
        if report.geometry.active_mass_mg is not None:
            diag_rows.append(["Active Mass", round_or_na(report.geometry.active_mass_mg, 4), "mg"])

    tech_rows, covered_summary_keys = extract_technique_diagnostic_rows(report, mode="dataset_xlsx")
    diag_rows.extend(tech_rows)

    if report.summary_metrics:
        existing_labels = {str(r[0]).lower() for r in diag_rows}
        for k, v in report.summary_metrics.items():
            k_norm = str(k).strip().lower()
            if k_norm in covered_summary_keys:
                continue
            readable_k = k.replace("_", " ").title()
            if readable_k.lower() in existing_labels or isinstance(v, (dict, list)):
                continue
            if is_finite_number(v):
                val: Any = round(float(v), 4) if isinstance(v, float) else v
            elif v is None:
                val = "N/A"
            else:
                val = v
            diag_rows.append([readable_k, val, "-"])

    return make_multi_sheet_xlsx({
        "Timeseries_Data": timeseries_rows,
        "Cycle_Summary": cycle_rows,
        "Technique_Diagnostics": diag_rows,
    })


_build_eis_spectrum_rows = build_eis_spectrum_rows
_build_timeseries_rows = build_timeseries_rows

__all__ = [
    "build_cycle_summary_rows",
    "build_eis_spectrum_rows",
    "build_timeseries_rows",
    "extract_technique_diagnostic_rows",
    "generate_electrochemical_dataset_csv",
    "generate_electrochemical_dataset_xlsx",
    "_build_eis_spectrum_rows",
    "_build_timeseries_rows",
]
