"""Dispensing Schedule & DoE Formulation Plan exporters (`.xlsx`, `.docx`, `.txt`).

Builds shared view-models for safety guardrails, metadata, and optional `Temperature (°C)`
columns so Excel, Word, and plain-text outputs stay 100% consistent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from exports.formatting import fmt_num, round_or_na
from exports.openxml import make_docx, make_multi_sheet_xlsx
from models import DispensingSchedule, DoEPlan


def analyze_schedule_safety(schedule: DispensingSchedule) -> Dict[str, Any]:
    """Inspect real dispensing volumes, feasibility flags, and warnings for truthful protocol notes."""
    infeasible_vials: List[str] = []
    sub5_vials: List[str] = []
    vial_warning_items: List[str] = []
    throttled_vials: List[str] = []

    for v in schedule.vials:
        if not getattr(v, "is_feasible", True):
            infeasible_vials.append(v.vial_id)
        has_sub5 = (
            (v.additive_conc_mM > 0.0 and v.additive_stock_uL < 5.0 - 1e-6)
            or (v.salt_conc_M > 0.0 and v.salt_stock_uL < 5.0 - 1e-6)
            or (1e-6 < v.water_uL < 5.0 - 1e-6)
        )
        if has_sub5:
            sub5_vials.append(v.vial_id)
        if getattr(v, "aspiration_rate_ul_s", schedule.default_aspiration_rate_ul_s) < 50.0:
            throttled_vials.append(v.vial_id)
        if v.warnings:
            vial_warning_items.append(f"{v.vial_id}: {'; '.join(v.warnings)}")

    all_warnings: List[str] = []
    if getattr(schedule, "requires_cosolvent_or_solid_dosing", False):
        all_warnings.append(
            "Additive stock exceeds aqueous ESOL solubility limit; co-solvent or solid dosing is required."
        )
    for w in getattr(schedule, "warnings", None) or []:
        if w and w not in all_warnings:
            all_warnings.append(w)
    for vw in vial_warning_items:
        all_warnings.append(vw)

    return {
        "infeasible_vials": infeasible_vials,
        "sub5_vials": sub5_vials,
        "throttled_vials": throttled_vials,
        "all_warnings": all_warnings,
        "all_above_5uL": (len(infeasible_vials) == 0 and len(sub5_vials) == 0),
        "viscosity_throttled": (
            schedule.default_aspiration_rate_ul_s < 50.0 or len(throttled_vials) > 0
        ),
    }


@dataclass(frozen=True)
class _DispensingViewModel:
    created_at: str
    total_vol_uL: float
    has_temp: bool
    safety: Dict[str, Any]
    min_transfer_note_docx: str
    min_transfer_note_txt: str
    viscosity_note_docx: str
    viscosity_note_txt: str


def _build_dispensing_view_model(schedule: DispensingSchedule) -> _DispensingViewModel:
    created = str(getattr(schedule, "created_at", None) or "N/A")
    tot_vol = float(getattr(schedule, "total_volume_per_vial_uL", 2000.0))
    has_temp = any(getattr(v, "temperature_C", None) is not None for v in schedule.vials)
    safety = analyze_schedule_safety(schedule)

    if safety["all_above_5uL"]:
        min_docx = "Minimum Liquid Transfer: All active pipetting transfers meet the >= 5.0 µL volumetric accuracy threshold."
        min_txt = "1. All active liquid transfers meet the >= 5.0 µL minimum volume threshold for volumetric accuracy."
    else:
        issues: List[str] = []
        if safety["sub5_vials"]:
            issues.append(f"sub-5.0 µL transfers on vial(s) {', '.join(safety['sub5_vials'])}")
        if safety["infeasible_vials"]:
            issues.append(f"infeasible stock balance on vial(s) {', '.join(safety['infeasible_vials'])}")
        joined_issues = "; ".join(issues)
        min_docx = (
            f"WARNING — Pipetting Threshold Alert: Detected {joined_issues}. "
            "Review stock concentrations, serial dilution, or manual micro-pipetting before execution."
        )
        min_txt = (
            f"1. WARNING: Pipetting threshold violation detected ({joined_issues}). "
            "Verify stocks/dilution before running."
        )

    asp_s = fmt_num(schedule.default_aspiration_rate_ul_s, ".1f")
    disp_s = fmt_num(schedule.default_dispense_rate_ul_s, ".1f")
    if safety["viscosity_throttled"]:
        visc_docx = (
            "Viscosity Adaptation: Aspiration rates are throttled (< 50 µL/s) "
            "for viscous high-salinity electrolytes to prevent cavitation."
        )
        visc_txt = "2. Viscous electrolyte aspiration throttling (< 50 µL/s) is active on this schedule."
    else:
        visc_docx = (
            f"Standard Flow Rate Profile: Operating at default aspiration/dispense flow rates "
            f"({asp_s} / {disp_s} µL/s)."
        )
        visc_txt = f"2. Standard aspiration/dispense flow rates ({asp_s} / {disp_s} µL/s) configured."

    return _DispensingViewModel(
        created_at=created,
        total_vol_uL=tot_vol,
        has_temp=has_temp,
        safety=safety,
        min_transfer_note_docx=min_docx,
        min_transfer_note_txt=min_txt,
        viscosity_note_docx=visc_docx,
        viscosity_note_txt=visc_txt,
    )


def generate_dispensing_schedule_xlsx(schedule: DispensingSchedule) -> bytes:
    """Generate Excel .xlsx workbook for Opentrons OT-2 dispensing schedule."""
    vm = _build_dispensing_view_model(schedule)
    headers: List[Any] = [
        "Vial ID",
        "Sample ID",
        "Row",
        "Column",
        "Well",
        "Additive Stock (µL)",
        "Salt Stock (µL)",
        "Water Diluent (µL)",
        "Target Total Vol (µL)",
        "Additive Conc (mM)",
        "Salt Conc (M)",
    ]
    if vm.has_temp:
        headers.append("Temperature (°C)")
    headers.extend([
        "Aspiration Rate (µL/s)",
        "Dispense Rate (µL/s)",
        "Feasible",
        "Warnings",
    ])
    rows: List[List[Any]] = [headers]
    for v in schedule.vials:
        row_data: List[Any] = [
            v.vial_id,
            getattr(v, "sample_id", None) or v.vial_id,
            v.row,
            v.col,
            f"{v.row}{v.col}",
            round_or_na(v.additive_stock_uL, 2),
            round_or_na(v.salt_stock_uL, 2),
            round_or_na(v.water_uL, 2),
            round_or_na(v.target_volume_uL, 2),
            round_or_na(v.additive_conc_mM, 2),
            round_or_na(v.salt_conc_M, 2),
        ]
        if vm.has_temp:
            row_data.append(round_or_na(getattr(v, "temperature_C", None), 1))
        row_data.extend([
            round_or_na(v.aspiration_rate_ul_s, 1),
            round_or_na(v.dispense_rate_ul_s, 1),
            "Yes" if getattr(v, "is_feasible", True) else "No",
            "; ".join(v.warnings) if v.warnings else "None",
        ])
        rows.append(row_data)
    return make_multi_sheet_xlsx({"Dispensing Schedule": rows})


def _build_dispensing_compact_rows(schedule: DispensingSchedule, has_temp: bool) -> List[List[str]]:
    headers = ["Vial", "Well", "Additive (µL)", "Salt (µL)", "Water (µL)", "Total (µL)", "Additive (mM)", "Salt (M)"]
    if has_temp:
        headers.append("Temperature (°C)")
    headers.append("Warnings")

    rows: List[List[str]] = [headers]
    for v in schedule.vials:
        v_warn = "; ".join(v.warnings) if v.warnings else ("None" if getattr(v, "is_feasible", True) else "Infeasible")
        row = [
            v.vial_id,
            f"{v.row}{v.col}",
            fmt_num(v.additive_stock_uL, ".1f"),
            fmt_num(v.salt_stock_uL, ".1f"),
            fmt_num(v.water_uL, ".1f"),
            fmt_num(v.target_volume_uL, ".1f"),
            fmt_num(v.additive_conc_mM, ".2f"),
            fmt_num(v.salt_conc_M, ".2f"),
        ]
        if has_temp:
            row.append(fmt_num(getattr(v, "temperature_C", None), ".1f"))
        row.append(v_warn)
        rows.append(row)
    return rows


def generate_dispensing_schedule_docx(schedule: DispensingSchedule) -> bytes:
    """Generate Word .docx protocol document for Opentrons OT-2 dispensing schedule."""
    vm = _build_dispensing_view_model(schedule)
    table_rows = _build_dispensing_compact_rows(schedule, vm.has_temp)

    qa_bullets: List[Tuple[str, Any]] = [
        ("bullet", vm.min_transfer_note_docx),
        ("bullet", vm.viscosity_note_docx),
        (
            "bullet",
            "Diluent Continuity: Water diluent is balanced against stock volumes to maintain "
            "target electrolyte volume across feasible vials.",
        ),
    ]
    for w_msg in vm.safety["all_warnings"]:
        qa_bullets.append(("bullet", f"Alert: {w_msg}"))

    sections: List[Tuple[str, Any]] = [
        ("heading", "1. Opentrons OT-2 Robot Deck Configuration"),
        ("bullet", f"Schedule Identifier: {schedule.schedule_id}"),
        ("bullet", f"Target Electrolyte Salt: {schedule.target_electrolyte_salt}"),
        ("bullet", f"Rack Format & Location: {schedule.rack_format} in Deck Slot {schedule.ot2_deck_slot}"),
        ("bullet", f"Target Dispense Volume: {fmt_num(vm.total_vol_uL, '.1f', ' µL')} per vial"),
        ("bullet", f"Additive Stock Concentration: {fmt_num(schedule.additive_stock_conc_mM, '.2f', ' mM')}"),
        ("bullet", f"Salt Stock Concentration: {fmt_num(schedule.salt_stock_conc_M, '.2f', ' M')} ({schedule.salt_stock_name})"),
        (
            "bullet",
            f"Fluid Flow Rates: Aspiration = {fmt_num(schedule.default_aspiration_rate_ul_s, '.1f', ' µL/s')}, "
            f"Dispense = {fmt_num(schedule.default_dispense_rate_ul_s, '.1f', ' µL/s')}",
        ),
        ("bullet", f"Created Timestamp: {vm.created_at}"),
        ("heading", "2. Vial-by-Vial Liquid Pipetting Schedule"),
        ("paragraph", "The following pipetting steps are calibrated for volumetric delivery with automatic diluent water adjustment:"),
        ("table", table_rows),
        ("heading", "3. Quality Assurance, Warnings & Viscosity Guardrails"),
    ]
    sections.extend(qa_bullets)
    return make_docx("Opentrons OT-2 Robotic Liquid Handling Protocol", sections)


def generate_dispensing_schedule_txt(schedule: DispensingSchedule) -> str:
    """Generate human-readable, editable text report of Opentrons OT-2 dispensing schedule."""
    vm = _build_dispensing_view_model(schedule)
    compact_rows = _build_dispensing_compact_rows(schedule, vm.has_temp)
    widths = [6, 5, 13, 10, 10, 10, 13, 8] + ([16] if vm.has_temp else [])

    def _fmt_row(cells: List[str]) -> str:
        padded = [f"{cells[i]:<{widths[i]}}" for i in range(len(widths))]
        padded.append(cells[-1])
        return " | ".join(padded)

    lines = [
        "=" * 100,
        "OPENTRONS OT-2 ROBOTIC DISPENSING SCHEDULE (FORMAL LABORATORY PROTOCOL)",
        "=" * 100,
        f"Schedule ID           : {schedule.schedule_id}",
        f"Target Salt           : {schedule.target_electrolyte_salt}",
        f"Created At            : {vm.created_at}",
        f"Labware Rack Format   : {schedule.rack_format} (Deck Slot {schedule.ot2_deck_slot})",
        f"Total Target Volume   : {fmt_num(vm.total_vol_uL, '.1f', ' µL')} per vial",
        f"Additive Stock Conc   : {fmt_num(schedule.additive_stock_conc_mM, '.2f', ' mM')}",
        f"Salt Stock Conc       : {fmt_num(schedule.salt_stock_conc_M, '.2f', ' M')} ({schedule.salt_stock_name})",
        f"Default Flow Rates    : Aspiration = {fmt_num(schedule.default_aspiration_rate_ul_s, '.1f', ' µL/s')}, "
        f"Dispense = {fmt_num(schedule.default_dispense_rate_ul_s, '.1f', ' µL/s')}",
        "-" * 100,
        "VIAL-BY-VIAL PIPETTING INSTRUCTIONS (Editable Lab Protocol):",
        "-" * 100,
        _fmt_row(compact_rows[0]),
        "-" * 100,
    ]
    for r in compact_rows[1:]:
        lines.append(_fmt_row(r))

    lines.extend([
        "-" * 100,
        "SAFETY & PROTOCOL NOTES:",
        vm.min_transfer_note_txt,
        vm.viscosity_note_txt,
        "3. Water diluent is calculated automatically to maintain total volume continuity across feasible vials.",
    ])

    if vm.safety["all_warnings"]:
        lines.append("-" * 100)
        lines.append("ACTIVE WARNINGS & ALERTS:")
        for idx_w, w_msg in enumerate(vm.safety["all_warnings"], 1):
            lines.append(f"  [{idx_w}] {w_msg}")

    lines.append("=" * 100)
    return "\n".join(lines)


@dataclass(frozen=True)
class _DoEViewModel:
    created_at: str
    has_temp: bool
    ceil_str: str
    esol_docx_note: str
    esol_txt_note: str
    unit_warning: str | None


def _build_doe_view_model(plan: DoEPlan) -> _DoEViewModel:
    anchor = plan.anchor
    ceil_str = fmt_num(anchor.solubility_ceiling_mM, ".1f", " mM")
    created = str(getattr(plan, "created_at", None) or "N/A")
    has_temp = any(getattr(f, "temperature_C", None) is not None for f in plan.formulations)

    if anchor.solubility_ceiling_mM is not None:
        esol_docx = (
            f"The table below lists all planned electrolyte test formulations respecting the "
            f"Delaney ESOL 80% saturation ceiling ({ceil_str}; active capping: {anchor.is_capped_by_solubility}):"
        )
        esol_txt = (
            f"1. Proposed formulation concentrations respect the Delaney ESOL 80% saturation cap "
            f"({ceil_str}; active capping: {anchor.is_capped_by_solubility})."
        )
    else:
        esol_docx = (
            "Delaney ESOL 80% saturation capping was not applied (additive is outside the ESOL "
            "applicability domain or SMILES is unavailable); verify solubility experimentally:"
        )
        esol_txt = (
            "1. Delaney ESOL 80% saturation cap was not applied (outside ESOL applicability domain "
            "or SMILES unavailable); verify solubility experimentally."
        )

    unit_warn_raw = getattr(anchor, "unit_conversion_warning", None)
    unit_warn = str(unit_warn_raw) if unit_warn_raw else None
    return _DoEViewModel(
        created_at=created,
        has_temp=has_temp,
        ceil_str=ceil_str,
        esol_docx_note=esol_docx,
        esol_txt_note=esol_txt,
        unit_warning=unit_warn,
    )


def _build_doe_matrix_rows(plan: DoEPlan, *, has_temp: bool, numeric: bool) -> List[List[Any]]:
    headers: List[Any] = ["Sample ID", "Additive Conc (mM)", "Salt Conc (M)"]
    if has_temp:
        headers.append("Temperature (°C)")
    headers.append("Sampling Point Type")

    rows: List[List[Any]] = [headers]
    for f in plan.formulations:
        if numeric:
            row: List[Any] = [f.sample_id, round_or_na(f.additive_conc_mM, 2), round_or_na(f.salt_conc_M, 2)]
            if has_temp:
                row.append(round_or_na(getattr(f, "temperature_C", None), 1))
        else:
            row = [f.sample_id, fmt_num(f.additive_conc_mM, ".2f"), fmt_num(f.salt_conc_M, ".2f")]
            if has_temp:
                row.append(fmt_num(getattr(f, "temperature_C", None), ".1f"))
        row.append(f.point_type)
        rows.append(row)
    return rows


def generate_doe_plan_xlsx(plan: DoEPlan) -> bytes:
    """Generate Excel .xlsx workbook for Electrolyte Formulation DoE Plan."""
    vm = _build_doe_view_model(plan)
    matrix_rows = _build_doe_matrix_rows(plan, has_temp=vm.has_temp, numeric=True)

    anchor = plan.anchor
    param_rows: List[List[Any]] = [
        ["Design Parameter", "Configured Value"],
        ["Plan Identifier", plan.plan_id],
        ["Sampling Method", plan.method.upper()],
        ["Created At", vm.created_at],
        ["Additive Name", anchor.additive_name],
        ["Target Salt System", anchor.target_electrolyte_salt],
        ["Literature Baseline", f"{fmt_num(anchor.published_concentration, '.1f')} {anchor.published_unit} in {anchor.parent_salt}"],
        ["Concentration Scaling Factor", fmt_num(anchor.scaling_factor, ".2f", "x")],
        ["Shifted Reference Center", f"{fmt_num(anchor.shifted_anchor_conc, '.2f')} {anchor.anchor_unit}"],
        ["Exploration Range [Min, Max]", f"[{fmt_num(anchor.min_conc, '.1f')}, {fmt_num(anchor.max_conc, '.1f')}] {anchor.anchor_unit}"],
        ["Delaney ESOL 80% Safety Cap", f"{vm.ceil_str} (Enforced: {anchor.is_capped_by_solubility})"],
        ["Scaling Rationale", anchor.electrolyte_adjustment_rationale],
    ]
    if vm.unit_warning:
        param_rows.append(["Unit Conversion Warning", vm.unit_warning])

    return make_multi_sheet_xlsx({
        "Formulation Matrix": matrix_rows,
        "Design Parameters": param_rows,
    })


def generate_doe_plan_docx(plan: DoEPlan) -> bytes:
    """Generate Word .docx document for Electrolyte Formulation DoE Plan."""
    vm = _build_doe_view_model(plan)
    anchor = plan.anchor
    table_rows = _build_doe_matrix_rows(plan, has_temp=vm.has_temp, numeric=False)

    sections: List[Tuple[str, Any]] = [
        ("heading", "1. Design of Experiments (DoE) Overview"),
        ("bullet", f"Plan Identifier: {plan.plan_id}"),
        ("bullet", f"Sampling Strategy: {plan.method.upper()}"),
        ("bullet", f"Additive Candidate: {anchor.additive_name}"),
        ("bullet", f"Target Salt System: {anchor.target_electrolyte_salt}"),
        ("bullet", f"Created Timestamp: {vm.created_at}"),
        ("heading", "2. Concentration Scaling & Delaney ESOL Physical Limits"),
        ("bullet", f"Literature Baseline: {fmt_num(anchor.published_concentration, '.1f')} {anchor.published_unit} in {anchor.parent_salt}"),
        ("bullet", f"Concentration Scaling Factor: {fmt_num(anchor.scaling_factor, '.2f', 'x')}"),
        ("bullet", f"Shifted Reference Concentration: {fmt_num(anchor.shifted_anchor_conc, '.2f')} {anchor.anchor_unit}"),
        ("bullet", f"Parameter Exploration Range: [{fmt_num(anchor.min_conc, '.1f')}, {fmt_num(anchor.max_conc, '.1f')}] {anchor.anchor_unit}"),
        ("bullet", f"Delaney ESOL 80% Safety Ceiling: {vm.ceil_str} (Active Capping: {anchor.is_capped_by_solubility})"),
        ("bullet", f"Mechanistic Scaling Rationale: {anchor.electrolyte_adjustment_rationale}"),
    ]
    if vm.unit_warning:
        sections.append(("bullet", f"Unit Conversion Warning: {vm.unit_warning}"))
    sections.extend([
        ("heading", "3. Planned Formulation Coordinates"),
        ("paragraph", vm.esol_docx_note),
        ("table", table_rows),
    ])
    return make_docx("Electrolyte Formulation Design of Experiments (DoE) Plan", sections)


def generate_doe_plan_txt(plan: DoEPlan) -> str:
    """Generate human-readable, editable text report of Formulation DoE Plan."""
    vm = _build_doe_view_model(plan)
    anchor = plan.anchor
    matrix_rows = _build_doe_matrix_rows(plan, has_temp=vm.has_temp, numeric=False)
    widths = [10, 18, 13] + ([16] if vm.has_temp else []) + [15]
    sep_len = 96 if vm.has_temp else 80

    def _fmt_row(cells: List[Any]) -> str:
        return " | ".join(f"{str(cells[i]):<{widths[i]}}" for i in range(len(widths)))

    lines = [
        "=" * sep_len,
        "ELECTROLYTE FORMULATION DESIGN OF EXPERIMENTS (DoE) PLAN",
        "=" * sep_len,
        f"Plan ID               : {plan.plan_id}",
        f"Sampling Method       : {plan.method.upper()}",
        f"Created At            : {vm.created_at}",
        f"Additive Name         : {anchor.additive_name}",
        f"Target Salt           : {anchor.target_electrolyte_salt}",
        "-" * sep_len,
        "CONCENTRATION SCALING & SAFETY GUARDRAILS:",
        "-" * sep_len,
        f"Reported Baseline     : {fmt_num(anchor.published_concentration, '.1f')} {anchor.published_unit} in {anchor.parent_salt}",
        f"Scaling Factor        : {fmt_num(anchor.scaling_factor, '.2f', 'x')}",
        f"Shifted Reference     : {fmt_num(anchor.shifted_anchor_conc, '.2f')} {anchor.anchor_unit}",
        f"Exploration Range     : [{fmt_num(anchor.min_conc, '.1f')}, {fmt_num(anchor.max_conc, '.1f')}] {anchor.anchor_unit}",
        f"ESOL 80% Safety Cap   : {vm.ceil_str} (Enforced: {anchor.is_capped_by_solubility})",
        f"Scaling Rationale     : {anchor.electrolyte_adjustment_rationale}",
    ]
    if vm.unit_warning:
        lines.append(f"Unit Conv Warning     : {vm.unit_warning}")

    lines.extend([
        "-" * sep_len,
        "PLANNED FORMULATION POINTS (Modify parameters below as needed):",
        "-" * sep_len,
        _fmt_row(matrix_rows[0]),
        "-" * sep_len,
    ])
    for row in matrix_rows[1:]:
        lines.append(_fmt_row(row))

    lines.extend([
        "-" * sep_len,
        "NOTES:",
        vm.esol_txt_note,
        "2. Modify concentration targets above as required for manual benchtop testing or custom robot workflows.",
        "=" * sep_len,
    ])
    return "\n".join(lines)


_analyze_schedule_safety = analyze_schedule_safety

__all__ = [
    "analyze_schedule_safety",
    "_analyze_schedule_safety",
    "generate_dispensing_schedule_docx",
    "generate_dispensing_schedule_txt",
    "generate_dispensing_schedule_xlsx",
    "generate_doe_plan_docx",
    "generate_doe_plan_txt",
    "generate_doe_plan_xlsx",
]
