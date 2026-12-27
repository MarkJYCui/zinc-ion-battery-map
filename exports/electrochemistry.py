"""Electrochemical dataset exporters (`.csv`, `.xlsx`) and unified diagnostic extractors.

Reuses `orchestration.scoring.{resolve_active_symmetric_metric,resolve_full_cell_ee}`
across dataset exports and campaign dossiers.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
from pathlib import Path
import re
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import zipfile

from exports.formatting import (
    fmt_num,
    format_failure_mode,
    is_finite_number,
    neutralize_csv_cell,
    neutralize_csv_row,
    round_or_na,
)
from exports.openxml import make_multi_sheet_xlsx, sanitize_sheet_names, xml_clean
from models import ElectrochemicalAnalysisReport, ElectrochemicalTechnique
from orchestration.scoring import (
    resolve_active_symmetric_metric,
    resolve_full_cell_ee,
)


# -----------------------------------------------------------------------------
# Unified 5-Technique Diagnostic Row Extractor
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
    """Extract canonical diagnostic metrics across supported cycling/voltammetric techniques once."""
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

    return fields, covered_keys


def extract_technique_diagnostic_rows(
    report: ElectrochemicalAnalysisReport,
    *,
    mode: Literal["campaign_xlsx", "campaign_docx", "dataset_xlsx"],
) -> Tuple[List[List[Any]], set[str]]:
    """
    Format unified diagnostic metric rows for Campaign XLSX/DOCX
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

def build_timeseries_rows(report: ElectrochemicalAnalysisReport) -> List[List[Any]]:
    """Build primary time-series data rows for CSV & Excel Sheet 1 (`Timeseries_Data`)."""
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
    Exports time-series (plus optional cycle/capacity/dQ/dV columns when present)
    for galvanostatic/CV/LSV reports, with CSV injection protection.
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
    - Sheet 1 (Timeseries_Data): Primary time-series data.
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


# -----------------------------------------------------------------------------
# Multi-File Batch Export Builders (.xlsx multi-sheet & .zip archive)
# -----------------------------------------------------------------------------

BatchExportItem = Union[
    Tuple[str, Optional[ElectrochemicalAnalysisReport]],
    Mapping[str, Any],
    ElectrochemicalAnalysisReport,
]

_PATH_SEP_RE = re.compile(r"[/\\]+")
_ARCHIVE_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_FORMULA_PREFIX_CHARS = "=+@-\t\r"

BATCH_SUMMARY_HEADERS: List[str] = [
    "File",
    "Sample ID",
    "Technique",
    "Cycles",
    "Primary Metric",
    "Secondary Metric",
    "Failure Mode",
    "QA Flags",
    "Data Reference",
]


@dataclass(frozen=True)
class _NormalizedBatchEntry:
    label: str
    report: Optional[ElectrochemicalAnalysisReport]
    matched_sample: Optional[str] = None
    qa_flags_override: Optional[str] = None
    error: Optional[str] = None


def _normalize_batch_items(items: Sequence[BatchExportItem]) -> List[_NormalizedBatchEntry]:
    """Normalize `(label, report)` pairs, report objects, or Tab 4 batch dicts."""
    normalized: List[_NormalizedBatchEntry] = []
    for idx, item in enumerate(items, 1):
        if isinstance(item, ElectrochemicalAnalysisReport):
            lbl = item.file_source or item.sample_id or f"sample_{idx}"
            normalized.append(_NormalizedBatchEntry(label=str(lbl), report=item))
        elif isinstance(item, Mapping):
            rep = item.get("report")
            raw_lbl = (
                item.get("filename")
                or item.get("label")
                or (rep.file_source if isinstance(rep, ElectrochemicalAnalysisReport) else None)
                or (rep.sample_id if isinstance(rep, ElectrochemicalAnalysisReport) else None)
                or f"sample_{idx}"
            )
            matched = item.get("matched_sample") or item.get("sample_id")
            qa_flags = item.get("qa_flags")
            err = item.get("error")
            normalized.append(
                _NormalizedBatchEntry(
                    label=str(raw_lbl),
                    report=rep if isinstance(rep, ElectrochemicalAnalysisReport) else None,
                    matched_sample=str(matched) if matched is not None else None,
                    qa_flags_override=str(qa_flags) if qa_flags is not None else None,
                    error=str(err) if err is not None else None,
                )
            )
        else:
            raw_lbl, rep = item
            lbl_txt = str(raw_lbl).strip() if raw_lbl is not None else ""
            if not lbl_txt and isinstance(rep, ElectrochemicalAnalysisReport):
                lbl_txt = rep.file_source or rep.sample_id or f"sample_{idx}"
            normalized.append(
                _NormalizedBatchEntry(
                    label=lbl_txt or f"sample_{idx}",
                    report=rep if isinstance(rep, ElectrochemicalAnalysisReport) else None,
                )
            )
    return normalized


def _strip_basename_and_extension(raw_name: str) -> str:
    """Extract the final path component across POSIX/Windows separators and strip file extension."""
    parts = [p for p in _PATH_SEP_RE.split(xml_clean(raw_name)) if p and p not in (".", "..")]
    base = parts[-1] if parts else ""
    if not base:
        return ""
    p = Path(base)
    if p.suffix and 1 <= len(p.suffix) <= 7 and p.suffix[1:].isalnum():
        return p.stem
    return base


def _sanitize_batch_sheet_stem(raw_name: str, fallback_idx: int) -> str:
    """Produce a formula-safe raw worksheet stem before `sanitize_sheet_names` 31-char dedup."""
    stem = _strip_basename_and_extension(raw_name).strip()
    stem = stem.lstrip(_FORMULA_PREFIX_CHARS).strip()
    return stem or f"File_{fallback_idx}"


def _sanitize_archive_stem(raw_name: str, used_lower: set[str], fallback_idx: int) -> str:
    """Produce a path-traversal-safe, formula-safe, unique archive filename stem."""
    stem = _strip_basename_and_extension(raw_name)
    cleaned = _ARCHIVE_UNSAFE_RE.sub("_", stem)
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned.strip("._-").lstrip(_FORMULA_PREFIX_CHARS).strip("._-")
    if not cleaned:
        cleaned = f"sample_{fallback_idx}"
    base = cleaned[:80]
    candidate = base
    suffix_num = 2
    while candidate.lower() in used_lower:
        suffix = f"_{suffix_num}"
        candidate = f"{base[: max(1, 80 - len(suffix))]}{suffix}"
        suffix_num += 1
    used_lower.add(candidate.lower())
    return candidate


def _report_tech_value(report: ElectrochemicalAnalysisReport) -> str:
    return report.technique.value if hasattr(report.technique, "value") else str(report.technique)


def _is_exportable_report(report: Optional[ElectrochemicalAnalysisReport]) -> bool:
    if report is None:
        return False
    return _report_tech_value(report).strip().lower() != ElectrochemicalTechnique.EIS.value


def _summarize_symmetric_entry(report: ElectrochemicalAnalysisReport) -> Tuple[Any, str, str, str, str]:
    symm = report.symmetric_cell
    assert symm is not None
    tts = symm.total_test_summary
    act_h = resolve_active_symmetric_metric(symm, "active_lifespan_hours", "total_lifespan_hours")
    mean_op = resolve_active_symmetric_metric(symm, "mean_overpotential_mv", "mean_overpotential_mv")
    fm_raw = (tts.get("failure_mode") if tts is not None and tts.get("failure_mode") else None) or symm.failure_mode
    short_sc = (
        tts.get("short_circuit_detected")
        if tts is not None and tts.get("short_circuit_detected") is not None
        else symm.short_circuit_detected
    )
    flags: List[str] = []
    if short_sc:
        flags.append("Short circuit detected")
    if symm.soft_short_detected:
        flags.append("Soft short detected")
    if not symm.cycle_metrics:
        flags.append("No cycle metrics")
    return (
        symm.total_cycles,
        f"Active Lifespan: {fmt_num(act_h, '.2f', ' h')}",
        f"Mean Overpotential: {fmt_num(mean_op, '.2f', ' mV')}",
        format_failure_mode(fm_raw),
        "; ".join(flags) if flags else "OK",
    )


def _summarize_asymmetric_entry(report: ElectrochemicalAnalysisReport) -> Tuple[Any, str, str, str, str]:
    asym = report.asymmetric_cell
    assert asym is not None
    flags: List[str] = list(asym.warnings or [])
    if asym.anomalous_ce_detected and not any("anomalous" in f.lower() for f in flags):
        flags.append("Anomalous CE detected")
    if asym.short_circuit_detected and not any("short" in f.lower() for f in flags):
        flags.append("Short circuit detected")
    return (
        asym.total_cycles,
        f"Avg CE: {fmt_num(asym.average_ce_percent, '.2f', '%')}",
        f"Nucleation Overpotential: {fmt_num(asym.mean_nucleation_overpotential_mv, '.2f', ' mV')}",
        format_failure_mode(asym.failure_mode),
        "; ".join(flags) if flags else "OK",
    )


def _summarize_full_cell_entry(report: ElectrochemicalAnalysisReport) -> Tuple[Any, str, str, str, str]:
    fc = report.full_cell
    assert fc is not None
    cap_unit = getattr(fc, "capacity_unit", None) or "mAh/g"
    ee_val = resolve_full_cell_ee(fc)
    flags: List[str] = list(fc.warnings or [])
    if fc.anomalous_ce_detected and not any("anomalous" in f.lower() for f in flags):
        flags.append("Anomalous CE detected")
    if fc.overcharge_short_detected and not any("overcharge" in f.lower() or "short" in f.lower() for f in flags):
        flags.append("Overcharge short detected")
    return (
        fc.total_cycles,
        f"Retention: {fmt_num(fc.capacity_retention_percent, '.2f', '%')} ({fmt_num(fc.final_discharge_capacity_mah_g, '.1f')} {cap_unit})",
        f"Avg CE: {fmt_num(fc.average_coulombic_efficiency_percent, '.2f', '%')} | Avg EE: {fmt_num(ee_val, '.2f', '%')}",
        format_failure_mode(fc.failure_mode),
        "; ".join(flags) if flags else "OK",
    )


def _summarize_lsv_entry(report: ElectrochemicalAnalysisReport) -> Tuple[Any, str, str, str, str]:
    lsv = report.lsv
    assert lsv is not None
    primary = (
        f"E_corr: {fmt_num(lsv.corrosion_potential_ecorr_v, '.4f', ' V')} | "
        f"j_corr: {fmt_num(lsv.corrosion_current_jcorr_ma_cm2, '.4f', ' mA/cm²')}"
    )
    secondary = (
        f"HER Onset: {fmt_num(lsv.her_onset_potential_v, '.4f', ' V')} | "
        f"ESW: {fmt_num(lsv.electrochemical_stability_window_v, '.3f', ' V')}"
    )
    return 1, primary, secondary, "None", "OK"


def _summarize_cv_entry(report: ElectrochemicalAnalysisReport) -> Tuple[Any, str, str, str, str]:
    cv = report.cv
    assert cv is not None
    d = report.processed_data
    cyc_count = (
        len({int(round(float(c))) for c in d.cycle_number if is_finite_number(c)})
        if d.cycle_number
        else 1
    )
    primary = f"ΔEp: {fmt_num(cv.peak_separation_delta_ep_mv, '.2f', ' mV')}"
    secondary = (
        f"|Ipa/Ipc|: {fmt_num(cv.current_ratio_ipa_ipc, '.3f')} | "
        f"Nucleation η: {fmt_num(cv.nucleation_overpotential_mv, '.2f', ' mV')}"
    )
    return max(1, cyc_count), primary, secondary, "None", "OK"


def _summarize_batch_entry(entry: _NormalizedBatchEntry) -> Tuple[str, str, Any, str, str, str, str]:
    """Return `(sample_id, technique, cycles, primary, secondary, failure_mode, qa_flags)`."""
    report = entry.report
    if report is None:
        return (
            entry.matched_sample or "N/A",
            "parse_error",
            "N/A",
            "N/A",
            "N/A",
            "Parse Error",
            entry.qa_flags_override or entry.error or "Parse failed",
        )

    tech_val = _report_tech_value(report)
    sample_id = entry.matched_sample or report.sample_id or "N/A"
    if tech_val.strip().lower() == ElectrochemicalTechnique.EIS.value:
        return (
            sample_id,
            tech_val,
            "N/A",
            "N/A",
            "N/A",
            "Unsupported Technique",
            entry.qa_flags_override or "Unsupported raw EIS file",
        )

    if report.symmetric_cell is not None:
        cycles, primary, secondary, f_mode, flags = _summarize_symmetric_entry(report)
    elif report.asymmetric_cell is not None:
        cycles, primary, secondary, f_mode, flags = _summarize_asymmetric_entry(report)
    elif report.full_cell is not None:
        cycles, primary, secondary, f_mode, flags = _summarize_full_cell_entry(report)
    elif report.lsv is not None:
        cycles, primary, secondary, f_mode, flags = _summarize_lsv_entry(report)
    elif report.cv is not None:
        cycles, primary, secondary, f_mode, flags = _summarize_cv_entry(report)
    else:
        cycles, primary, secondary, f_mode, flags = "N/A", "N/A", "N/A", "None", "No technique metrics"

    return (
        sample_id,
        tech_val,
        cycles,
        primary,
        secondary,
        f_mode,
        entry.qa_flags_override or flags,
    )


def build_batch_summary_rows(
    items: Sequence[BatchExportItem],
    *,
    data_refs: Optional[Sequence[str]] = None,
) -> List[List[Any]]:
    """Build formula-neutralized `Batch Summary` rows across a multi-file batch."""
    entries = _normalize_batch_items(items)
    rows: List[List[Any]] = [list(BATCH_SUMMARY_HEADERS)]
    for idx, entry in enumerate(entries):
        sample_id, tech_val, cycles, primary, secondary, f_mode, qa_flags = _summarize_batch_entry(entry)
        ref_val = data_refs[idx] if (data_refs is not None and idx < len(data_refs)) else "N/A"
        raw_row: List[Any] = [
            entry.label,
            sample_id,
            tech_val,
            cycles,
            primary,
            secondary,
            f_mode,
            qa_flags,
            ref_val,
        ]
        rows.append(neutralize_csv_row(raw_row))
    return rows


def _build_batch_file_sheet_rows(
    report: ElectrochemicalAnalysisReport,
    *,
    sheet_mode: Literal["auto", "cycle_summary", "timeseries"] = "auto",
) -> List[List[Any]]:
    """Build formula-neutralized per-file worksheet rows for a batch `.xlsx` workbook."""
    if sheet_mode == "timeseries":
        raw_rows = build_timeseries_rows(report)
    elif sheet_mode == "cycle_summary":
        raw_rows = build_cycle_summary_rows(report)
    else:
        is_cycling = any(
            getattr(report, attr, None) is not None
            for attr in ("symmetric_cell", "asymmetric_cell", "full_cell")
        )
        if is_cycling:
            cyc_rows = build_cycle_summary_rows(report)
            raw_rows = cyc_rows if len(cyc_rows) > 1 else build_timeseries_rows(report)
        else:
            raw_rows = build_timeseries_rows(report)

    if not raw_rows:
        return []
    return [raw_rows[0], *(neutralize_csv_row(r) for r in raw_rows[1:])]


def _neutralize_report_metadata_for_export(
    report: ElectrochemicalAnalysisReport,
) -> ElectrochemicalAnalysisReport:
    """Return a shallow copy of `report` with formula-neutralized metadata identifiers."""
    safe_sid = str(neutralize_csv_cell(report.sample_id))
    safe_src = str(neutralize_csv_cell(report.file_source))
    if safe_sid == report.sample_id and safe_src == report.file_source:
        return report
    return report.model_copy(update={"sample_id": safe_sid, "file_source": safe_src})


def export_batch_electrochemistry_xlsx(
    items: Sequence[BatchExportItem],
    *,
    sheet_mode: Literal["auto", "cycle_summary", "timeseries"] = "auto",
) -> bytes:
    """Generate a multi-sheet `.xlsx` workbook for a batch of electrochemical files.

    Sheet 1 is always `Batch Summary` (formula-neutralized QA metrics across all items),
    followed by sanitized, unique-name per-file data worksheets (`<= 31` chars, deduplicated).
    """
    entries = _normalize_batch_items(items)
    exportable_indices: List[int] = []
    raw_sheet_stems: List[str] = []
    for idx, entry in enumerate(entries):
        if _is_exportable_report(entry.report):
            exportable_indices.append(idx)
            raw_sheet_stems.append(_sanitize_batch_sheet_stem(entry.label, idx + 1))

    sanitized_names = sanitize_sheet_names(["Batch Summary", *raw_sheet_stems])
    per_file_sheet_names = sanitized_names[1:]

    idx_to_sheet: Dict[int, str] = {
        orig_idx: sheet_name
        for orig_idx, sheet_name in zip(exportable_indices, per_file_sheet_names)
    }
    data_refs = [idx_to_sheet.get(idx, "N/A") for idx in range(len(entries))]

    sheets: Dict[str, List[List[Any]]] = {
        "Batch Summary": build_batch_summary_rows(items, data_refs=data_refs),
    }
    for orig_idx, sheet_name in zip(exportable_indices, per_file_sheet_names):
        rep = entries[orig_idx].report
        if rep is not None:
            sheets[sheet_name] = _build_batch_file_sheet_rows(rep, sheet_mode=sheet_mode)

    return make_multi_sheet_xlsx(sheets)


def export_batch_electrochemistry_zip(
    items: Sequence[BatchExportItem],
    *,
    include_csv: bool = True,
    include_xlsx: bool = True,
    include_batch_xlsx: bool = False,
) -> bytes:
    """Generate a hardened `.zip` batch archive containing `batch_summary.csv` and per-file datasets.

    All archive member paths are strictly relative with path-traversal stripping and
    case-insensitive deduplication; all CSV/summary rows are neutralized against spreadsheet
    formula injection.
    """
    entries = _normalize_batch_items(items)
    used_stems: set[str] = {"batch_summary", "batch_electrochemistry"}
    data_refs: List[str] = []
    per_file_entries: List[Tuple[str, ElectrochemicalAnalysisReport]] = []

    for idx, entry in enumerate(entries):
        if not _is_exportable_report(entry.report) or entry.report is None:
            data_refs.append("N/A")
            continue
        safe_stem = _sanitize_archive_stem(entry.label, used_stems, idx + 1)
        written_paths: List[str] = []
        if include_csv:
            written_paths.append(f"datasets/{safe_stem}.csv")
        if include_xlsx:
            written_paths.append(f"datasets/{safe_stem}.xlsx")
        data_refs.append("; ".join(written_paths) if written_paths else "N/A")
        per_file_entries.append((safe_stem, entry.report))

    summary_rows = build_batch_summary_rows(items, data_refs=data_refs)
    summary_buf = io.StringIO()
    writer = csv.writer(summary_buf, lineterminator="\n")
    for row in summary_rows:
        writer.writerow(row)

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("batch_summary.csv", summary_buf.getvalue().encode("utf-8"))
        if include_batch_xlsx:
            zf.writestr("batch_electrochemistry.xlsx", export_batch_electrochemistry_xlsx(items))
        for safe_stem, rep in per_file_entries:
            safe_rep = _neutralize_report_metadata_for_export(rep)
            if include_csv:
                csv_text = generate_electrochemical_dataset_csv(safe_rep)
                zf.writestr(f"datasets/{safe_stem}.csv", csv_text.encode("utf-8"))
            if include_xlsx:
                xlsx_bytes = generate_electrochemical_dataset_xlsx(safe_rep)
                zf.writestr(f"datasets/{safe_stem}.xlsx", xlsx_bytes)

    return zip_buf.getvalue()


_build_timeseries_rows = build_timeseries_rows

__all__ = [
    "BATCH_SUMMARY_HEADERS",
    "BatchExportItem",
    "build_batch_summary_rows",
    "build_cycle_summary_rows",
    "build_timeseries_rows",
    "export_batch_electrochemistry_xlsx",
    "export_batch_electrochemistry_zip",
    "extract_technique_diagnostic_rows",
    "generate_electrochemical_dataset_csv",
    "generate_electrochemical_dataset_xlsx",
    "_build_timeseries_rows",
]
