"""
Command-Line Interface and JSON Orchestrator for Phase 2:
Autonomous Design of Experiments (DoE) & Electrolyte-Aware Robotic Dispensing.

Delegates formulation execution cleanly to `MAPOrchestrator.run_formulation` while
preserving standalone CLI flag parity and providing the shared ASCII schedule formatter.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from models import DispensingSchedule, DoEPlan, ExtractionResult

logger = logging.getLogger(__name__)


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous DoE Formulation & Robotic Dispensing Orchestrator for Zinc-Ion Batteries."
    )

    input_group = parser.add_argument_group("Input Options (Phase 1 Integration or Manual)")
    input_group.add_argument(
        "--from-extraction",
        type=str,
        default=None,
        help="Path to Phase 1 ExtractionResult JSON file.",
    )
    input_group.add_argument(
        "--additive",
        type=str,
        default=None,
        help="Additive common or IUPAC name (e.g. 'D-Sorbitol').",
    )
    input_group.add_argument(
        "--published-conc",
        type=float,
        default=None,
        help="Published concentration in mM (overrides value in --from-extraction when supplied).",
    )
    input_group.add_argument(
        "--parent-electrolyte",
        type=str,
        default=None,
        help="Baseline electrolyte in parent study (overrides --from-extraction; defaults to '2 M ZnSO4').",
    )
    input_group.add_argument(
        "--smiles",
        type=str,
        default=None,
        help="SMILES chemical structure string of the additive (overrides --from-extraction when supplied).",
    )
    input_group.add_argument(
        "--candidate-index",
        type=int,
        default=None,
        help="0-based index of CandidateMolecule in ExtractionResult to formulate.",
    )

    plan_group = parser.add_argument_group("DoE & Chemistry Planning Options")
    plan_group.add_argument(
        "--target-electrolyte",
        type=str,
        required=True,
        help="Target electrolyte system for screening (e.g. 'Zn(OTf)2', '1 M Zn(OTf)2', '5 M ZnCl2', 'Zn(TFSI)2').",
    )
    plan_group.add_argument(
        "--method",
        type=str,
        choices=["lhs", "ccd", "sobol"],
        default="lhs",
        help="Design of experiments sampling methodology ('lhs', 'sobol', or 'ccd'). Default: 'lhs'.",
    )
    plan_group.add_argument(
        "--samples",
        type=int,
        default=9,
        help="Number of formulation samples for LHS / Sobol sampling (default: 9).",
    )
    plan_group.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling reproducibility (default: 42).",
    )
    plan_group.add_argument(
        "--temperature",
        type=float,
        nargs=2,
        metavar=("MIN_C", "MAX_C"),
        default=None,
        help="Include temperature as Factor 3 with bounds [MIN_C, MAX_C].",
    )
    plan_group.add_argument(
        "--salt-range",
        type=float,
        nargs=2,
        metavar=("MIN_M", "MAX_M"),
        default=None,
        help="Optional custom salt concentration bounds [MIN_M, MAX_M] in M.",
    )
    plan_group.add_argument(
        "--ccd-center-points",
        type=int,
        default=3,
        help="Number of replicate center points for CCD (default: 3).",
    )
    plan_group.add_argument(
        "--alpha-mode",
        type=str,
        choices=["orthogonal", "rotatable", "face"],
        default="orthogonal",
        help="CCD star-distance mode ('orthogonal', 'rotatable', or 'face'). Default: 'orthogonal'.",
    )

    robot_group = parser.add_argument_group("Robotic Dispenser Options")
    robot_group.add_argument(
        "--rack-format",
        type=str,
        choices=["24-vial rack", "96-well plate", "vial_rack_24", "well_plate_96"],
        default="24-vial rack",
        help="Physical vessel format ('24-vial rack' or '96-well plate'). Default: '24-vial rack'.",
    )
    robot_group.add_argument(
        "--total-volume-ul",
        type=float,
        default=None,
        help="Total solution volume per vial/well in uL (default: 2000 for 24-vial rack, 200 for 96-well plate).",
    )
    robot_group.add_argument(
        "--additive-stock-conc",
        type=float,
        default=None,
        help="Concentration of additive stock solution in mM.",
    )
    robot_group.add_argument(
        "--salt-stock-conc",
        type=float,
        default=None,
        help="Concentration of zinc salt stock solution in M.",
    )
    robot_group.add_argument(
        "--deck-slot",
        type=int,
        default=1,
        help="Assigned OT-2 deck slot (default: 1).",
    )
    robot_group.add_argument(
        "--aspiration-rate",
        type=float,
        default=None,
        help="Optional custom aspiration rate in uL/s.",
    )
    robot_group.add_argument(
        "--dispense-rate",
        type=float,
        default=None,
        help="Optional custom dispense rate in uL/s.",
    )

    output_group = parser.add_argument_group("Output Formatting Options")
    output_group.add_argument(
        "--json",
        action="store_true",
        help="Output the resulting DispensingSchedule strictly as JSON to stdout.",
    )
    output_group.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional file path to write the DispensingSchedule JSON.",
    )

    return parser.parse_args(args)


def format_formulation_schedule(
    plan: DoEPlan,
    schedule: DispensingSchedule,
    *,
    header_title: str = "MATERIALS ACCELERATION PLATFORM (MAP) - AUTONOMOUS DoE FORMULATION ENGINE",
    detailed: bool = True,
) -> str:
    """Format a Phase 2 DoEPlan + DispensingSchedule into a unified human-readable ASCII table."""
    anchor = plan.anchor
    has_temp = any(v.temperature_C is not None for v in schedule.vials)

    lines: List[str] = [
        "================================================================================",
        f"  {header_title}",
        "================================================================================",
        f"  Additive:             {anchor.additive_name}",
    ]
    if anchor.smiles:
        lines.append(f"  SMILES:               {anchor.smiles}")
    lines.append(
        f"  Published Baseline:   {anchor.published_concentration:.4g} {anchor.published_unit} "
        f"in {anchor.parent_electrolyte}"
    )
    if anchor.unit_conversion_warning:
        lines.append(f"  Unit Warning:         {anchor.unit_conversion_warning}")
    lines.append(
        f"  Target Electrolyte:   {anchor.target_electrolyte_salt} ({plan.target_salt_default_molarity:.1f} M standard)"
    )

    if detailed:
        lines.append(f"  Chemistry Scaling:    {anchor.scaling_factor:.2f}x multiplier")
        lines.append(f"  Shifted Anchor:       {anchor.shifted_anchor_conc:.2f} mM")
        lines.append(f"  Exploration Bounds:   [{anchor.min_conc:.2f} mM, {anchor.max_conc:.2f} mM]")
        if anchor.solubility_ceiling_mM is not None:
            lines.append(f"  Solubility Ceiling:   {anchor.solubility_ceiling_mM:.2f} mM (80% Delaney ESOL Saturation)")
            if anchor.is_capped_by_solubility:
                lines.append("                        * Upper bound TRUNCATED to prevent precipitation *")
        lines.append(f"\n  Electrolyte Rationale:\n  {anchor.electrolyte_adjustment_rationale}")
        lines.append("\n--------------------------------------------------------------------------------")
        lines.append(f"  DoE METHOD: {plan.method.upper()} ({len(plan.formulations)} formulation points)")
        lines.append("--------------------------------------------------------------------------------")
    else:
        lines.append(
            f"  Shifted Anchor:       {anchor.shifted_anchor_conc:.2f} mM "
            f"[{anchor.min_conc:.2f}, {anchor.max_conc:.2f}] mM"
        )
        lines.append(f"  DoE Method:           {plan.method.upper()} ({len(plan.formulations)} formulations)")
        lines.append(
            f"  Rack Format:          {schedule.rack_format} ({schedule.total_volume_per_vial_uL:.0f} uL/vial)"
        )

    if has_temp:
        lines.append(
            f"  {'Sample':<8} {'Vial':<6} {'Additive (mM)':<14} {'Salt (M)':<10} {'Temp (C)':<10} "
            f"{'Add Stock (uL)':<15} {'Salt Stock (uL)':<16} {'Water (uL)':<10}"
        )
        lines.append("  ----------------------------------------------------------------------------------------")
        for vial in schedule.vials:
            temp_str = f"{vial.temperature_C:.1f}" if vial.temperature_C is not None else "N/A"
            lines.append(
                f"  {(vial.sample_id or '-'):<8} {vial.vial_id:<6} {vial.additive_conc_mM:<14.2f} "
                f"{vial.salt_conc_M:<10.2f} {temp_str:<10} "
                f"{vial.additive_stock_uL:<15.1f} {vial.salt_stock_uL:<16.1f} {vial.water_uL:<10.1f}"
            )
    else:
        lines.append(
            f"  {'Sample':<8} {'Vial':<6} {'Additive (mM)':<15} {'Salt (M)':<12} "
            f"{'Add Stock (uL)':<16} {'Salt Stock (uL)':<16} {'Water (uL)':<12}"
        )
        lines.append("  ------------------------------------------------------------------------------------")
        for vial in schedule.vials:
            lines.append(
                f"  {(vial.sample_id or '-'):<8} {vial.vial_id:<6} {vial.additive_conc_mM:<15.2f} "
                f"{vial.salt_conc_M:<12.2f} "
                f"{vial.additive_stock_uL:<16.1f} {vial.salt_stock_uL:<16.1f} {vial.water_uL:<12.1f}"
            )

    if schedule.warnings:
        lines.append("\n  [SAFETY & LIQUID HANDLING WARNINGS]")
        for w in schedule.warnings:
            lines.append(f"  ! {w}")
    lines.append("================================================================================")
    return "\n".join(lines)


def run_planner(args: Optional[List[str]] = None) -> int:
    """Execute the Phase 2 formulation planner CLI by delegating to `MAPOrchestrator.run_formulation`."""
    parsed = parse_args(args)

    from map_orchestrator import MAPOrchestrator

    orchestrator = MAPOrchestrator()
    extraction: Union[ExtractionResult, Dict[str, Any]]

    if parsed.from_extraction:
        ext_path = Path(parsed.from_extraction)
        if not ext_path.is_file():
            print(f"Error: Extraction file not found: {ext_path}", file=sys.stderr)
            return 1
        try:
            extraction = orchestrator.run_discovery(from_extraction=ext_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.error("Failed to parse ExtractionResult JSON '%s': %s", ext_path, exc)
            print(f"Error parsing ExtractionResult JSON: {exc}", file=sys.stderr)
            return 1
    elif parsed.additive and parsed.published_conc is not None:
        extraction = {
            "name": parsed.additive,
            "published_concentration": parsed.published_conc,
            "published_unit": "mM",
            "parent_electrolyte": parsed.parent_electrolyte or "2 M ZnSO4",
            "smiles": parsed.smiles,
        }
    else:
        print(
            "Error: Either provide --from-extraction OR both --additive and --published-conc.",
            file=sys.stderr,
        )
        return 1

    try:
        plan, schedule = orchestrator.run_formulation(
            extraction=extraction,
            target_salt=parsed.target_electrolyte,
            method=parsed.method,
            num_samples=parsed.samples,
            rack_format=parsed.rack_format,
            total_volume_uL=parsed.total_volume_ul,
            additive_stock_conc_mM=parsed.additive_stock_conc,
            salt_stock_conc_M=parsed.salt_stock_conc,
            published_conc_override=parsed.published_conc,
            parent_electrolyte_override=parsed.parent_electrolyte,
            additive_name_override=parsed.additive,
            smiles_override=parsed.smiles,
            candidate_index=parsed.candidate_index,
            salt_range_override=parsed.salt_range,
            temperature_range=parsed.temperature,
            ccd_center_points=parsed.ccd_center_points,
            alpha_mode=parsed.alpha_mode,
            seed=parsed.seed,
            deck_slot=parsed.deck_slot,
            aspiration_rate_ul_s=parsed.aspiration_rate,
            dispense_rate_ul_s=parsed.dispense_rate,
        )
    except (ValueError, IndexError, TypeError, RuntimeError) as exc:
        logger.error("Formulation plan/schedule generation failed: %s", exc)
        print(f"Error generating formulation plan/schedule: {exc}", file=sys.stderr)
        return 1

    schedule_json: Optional[str] = None
    if parsed.output:
        schedule_json = schedule.model_dump_json(indent=2)
        try:
            out_path = Path(parsed.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(schedule_json, encoding="utf-8")
        except OSError as exc:
            logger.error("Failed writing schedule JSON to '%s': %s", parsed.output, exc)
            print(f"Error saving output to {parsed.output}: {exc}", file=sys.stderr)
            return 1

    if parsed.json:
        print(schedule_json if schedule_json is not None else schedule.model_dump_json(indent=2))
        return 0

    print(format_formulation_schedule(plan, schedule, detailed=True))
    return 0


if __name__ == "__main__":
    sys.exit(run_planner())
