"""
Command-Line Interface and JSON Orchestrator for Phase 2:
Autonomous Design of Experiments (DoE) & Electrolyte-Aware Robotic Dispensing.

Interfaces directly with Phase 1 ExtractionResult or runs standalone with user CLI flags.
Routes all concentration inputs through MW-aware unit conversion, preserves explicit CLI
override precedence, and outputs machine-readable JSON schedules with sample_id & temperature_C.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from models import ExtractionResult
from optimization.concentration_anchor import (
    ConcentrationAnchorEngine,
    resolve_concentration_to_mM,
)
from optimization.dispenser import RoboticDispenserEngine
from optimization.doe_engine import DoEEngine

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


def run_planner(args: Optional[List[str]] = None) -> int:
    parsed = parse_args(args)

    additive_name: Optional[str] = parsed.additive
    published_conc: Optional[float] = parsed.published_conc
    parent_electrolyte: str = parsed.parent_electrolyte or "2 M ZnSO4"
    smiles: Optional[str] = parsed.smiles
    published_unit: str = "mM"
    published_conc_raw: Optional[float] = None
    unit_warning: Optional[str] = None
    esol_logs_override: Optional[float] = None

    if parsed.from_extraction:
        ext_path = Path(parsed.from_extraction)
        if not ext_path.is_file():
            print(f"Error: Extraction file not found: {ext_path}", file=sys.stderr)
            return 1
        try:
            with open(ext_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            extraction = ExtractionResult.model_validate(data)
            if not extraction.additives and not extraction.candidate_molecules:
                print("Error: ExtractionResult contains no additives or candidate molecules.", file=sys.stderr)
                return 1

            # Determine base defaults from first additive (if present) or first candidate fallback
            base_conc_mM = 10.0
            base_pub_raw: Optional[float] = None
            base_pub_unit = "mM"
            base_unit_warn: Optional[str] = None
            base_parent_elyte = "2 M ZnSO4"
            base_name: Optional[str] = None
            base_smiles: Optional[str] = None

            if extraction.additives:
                parent_add = extraction.additives[0]
                base_name = parent_add.name
                base_smiles = parent_add.smiles
                if parent_add.optimal_concentration and parent_add.optimal_concentration.value is not None:
                    base_conc_mM, base_pub_raw, base_pub_unit, _, base_unit_warn = resolve_concentration_to_mM(
                        parent_add.optimal_concentration.value,
                        parent_add.optimal_concentration.unit,
                        smiles=parent_add.smiles,
                        raw_text=parent_add.optimal_concentration.raw_text,
                        fallback_conc_mM=10.0,
                    )
                if parent_add.battery_context and parent_add.battery_context.baseline_electrolyte:
                    raw_salt = parent_add.battery_context.baseline_electrolyte
                    if "unspecified" not in raw_salt.lower() and "not reported" not in raw_salt.lower():
                        base_parent_elyte = raw_salt
            else:
                # Fallback to candidate_molecules[0] when additives is empty
                first_cand = extraction.candidate_molecules[0]
                base_name = first_cand.name
                base_smiles = first_cand.smiles
                esol_logs_override = first_cand.logs
                if first_cand.parent_baseline_electrolyte:
                    base_parent_elyte = first_cand.parent_baseline_electrolyte
                if first_cand.reported_concentration is not None:
                    base_conc_mM, base_pub_raw, base_pub_unit, _, base_unit_warn = resolve_concentration_to_mM(
                        first_cand.reported_concentration,
                        first_cand.reported_concentration_unit,
                        smiles=first_cand.smiles,
                        mw=first_cand.molecular_weight if first_cand.molecular_weight > 0.0 else None,
                        fallback_conc_mM=10.0,
                    )

            selected_conc_mM = base_conc_mM
            selected_pub_raw = base_pub_raw
            selected_pub_unit = base_pub_unit
            selected_unit_warn = base_unit_warn
            selected_parent_elyte = base_parent_elyte
            selected_name = base_name
            selected_smiles = base_smiles

            if parsed.candidate_index is not None:
                if parsed.candidate_index < 0 or parsed.candidate_index >= len(extraction.candidate_molecules):
                    print(
                        f"Error: candidate-index {parsed.candidate_index} out of range "
                        f"({len(extraction.candidate_molecules)} candidates available).",
                        file=sys.stderr,
                    )
                    return 1
                cand = extraction.candidate_molecules[parsed.candidate_index]
                selected_name = cand.name
                selected_smiles = cand.smiles
                esol_logs_override = cand.logs
                if cand.parent_baseline_electrolyte:
                    selected_parent_elyte = cand.parent_baseline_electrolyte
                if cand.reported_concentration is not None:
                    selected_conc_mM, selected_pub_raw, selected_pub_unit, _, selected_unit_warn = (
                        resolve_concentration_to_mM(
                            cand.reported_concentration,
                            cand.reported_concentration_unit,
                            smiles=cand.smiles,
                            mw=cand.molecular_weight if cand.molecular_weight > 0.0 else None,
                            fallback_conc_mM=base_conc_mM,
                        )
                    )
            elif parsed.additive:
                matched_cand = next(
                    (c for c in extraction.candidate_molecules if c.name.lower() == parsed.additive.lower()),
                    None,
                )
                matched_add = next(
                    (a for a in extraction.additives if a.name.lower() == parsed.additive.lower()),
                    None,
                )
                if matched_cand is not None:
                    selected_name = matched_cand.name
                    selected_smiles = matched_cand.smiles
                    esol_logs_override = matched_cand.logs
                    if matched_cand.parent_baseline_electrolyte:
                        selected_parent_elyte = matched_cand.parent_baseline_electrolyte
                    if matched_cand.reported_concentration is not None:
                        selected_conc_mM, selected_pub_raw, selected_pub_unit, _, selected_unit_warn = (
                            resolve_concentration_to_mM(
                                matched_cand.reported_concentration,
                                matched_cand.reported_concentration_unit,
                                smiles=matched_cand.smiles,
                                mw=matched_cand.molecular_weight if matched_cand.molecular_weight > 0.0 else None,
                                fallback_conc_mM=base_conc_mM,
                            )
                        )
                elif matched_add is not None:
                    selected_name = matched_add.name
                    selected_smiles = matched_add.smiles
                    esol_logs_override = None
                    if matched_add.optimal_concentration and matched_add.optimal_concentration.value is not None:
                        selected_conc_mM, selected_pub_raw, selected_pub_unit, _, selected_unit_warn = (
                            resolve_concentration_to_mM(
                                matched_add.optimal_concentration.value,
                                matched_add.optimal_concentration.unit,
                                smiles=matched_add.smiles,
                                raw_text=matched_add.optimal_concentration.raw_text,
                                fallback_conc_mM=base_conc_mM,
                            )
                        )
                    if matched_add.battery_context and matched_add.battery_context.baseline_electrolyte:
                        selected_parent_elyte = matched_add.battery_context.baseline_electrolyte
                else:
                    selected_name = parsed.additive
                    selected_smiles = parsed.smiles
                    esol_logs_override = None

            additive_name = selected_name
            smiles = parsed.smiles if parsed.smiles is not None else selected_smiles
            parent_electrolyte = (
                parsed.parent_electrolyte if parsed.parent_electrolyte is not None else selected_parent_elyte
            )
            # Explicit CLI --published-conc always takes precedence over JSON concentration
            if parsed.published_conc is not None:
                published_conc = float(parsed.published_conc)
                published_unit = "mM"
                published_conc_raw = published_conc
                unit_warning = None
            else:
                published_conc = selected_conc_mM
                published_unit = selected_pub_unit
                published_conc_raw = selected_pub_raw
                unit_warning = selected_unit_warn
        except Exception as e:
            print(f"Error parsing ExtractionResult JSON: {e}", file=sys.stderr)
            return 1
    elif not additive_name or published_conc is None:
        print(
            "Error: Either provide --from-extraction OR both --additive and --published-conc.",
            file=sys.stderr,
        )
        return 1

    try:
        anchor_engine = ConcentrationAnchorEngine()
        anchor = anchor_engine.calculate_anchor(
            additive_name=additive_name,
            published_conc_mM=published_conc,
            parent_electrolyte=parent_electrolyte,
            target_electrolyte=parsed.target_electrolyte,
            smiles=smiles,
            esol_logs_override=esol_logs_override,
            published_unit=published_unit,
            published_concentration_raw=published_conc_raw,
            unit_conversion_warning=unit_warning,
            is_baseline_unspecified=bool(unit_warning),
            reported_in_file=not bool(unit_warning),
        )

        doe_engine = DoEEngine()
        plan = doe_engine.create_plan(
            anchor=anchor,
            method=parsed.method,
            num_samples=parsed.samples,
            seed=parsed.seed,
            salt_range_override=parsed.salt_range,
            temperature_range=parsed.temperature,
            ccd_center_points=parsed.ccd_center_points,
            alpha_mode=parsed.alpha_mode,
        )

        dispenser = RoboticDispenserEngine()
        schedule = dispenser.generate_schedule(
            plan=plan,
            rack_format=parsed.rack_format,
            total_volume_uL=parsed.total_volume_ul,
            additive_stock_conc_mM=parsed.additive_stock_conc,
            salt_stock_conc_M=parsed.salt_stock_conc,
            deck_slot=parsed.deck_slot,
            aspiration_rate_ul_s=parsed.aspiration_rate,
            dispense_rate_ul_s=parsed.dispense_rate,
        )
    except Exception as e:
        print(f"Error generating formulation plan/schedule: {e}", file=sys.stderr)
        return 1

    schedule_json = schedule.model_dump_json(indent=2)

    if parsed.output:
        try:
            out_path = Path(parsed.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(schedule_json, encoding="utf-8")
        except Exception as e:
            print(f"Error saving output to {parsed.output}: {e}", file=sys.stderr)
            return 1

    if parsed.json:
        print(schedule_json)
        return 0

    has_temp = any(v.temperature_C is not None for v in schedule.vials)

    print("================================================================================")
    print("  MATERIALS ACCELERATION PLATFORM (MAP) - AUTONOMOUS DoE FORMULATION ENGINE")
    print("================================================================================")
    print(f"  Additive:             {anchor.additive_name}")
    if anchor.smiles:
        print(f"  SMILES:               {anchor.smiles}")
    print(
        f"  Published Baseline:   {anchor.published_concentration:.4g} {anchor.published_unit} "
        f"in {anchor.parent_electrolyte}"
    )
    if anchor.unit_conversion_warning:
        print(f"  Unit Warning:         {anchor.unit_conversion_warning}")
    print(f"  Target Electrolyte:   {anchor.target_electrolyte_salt} ({plan.target_salt_default_molarity:.1f} M standard)")
    print(f"  Chemistry Scaling:    {anchor.scaling_factor:.2f}x multiplier")
    print(f"  Shifted Anchor:       {anchor.shifted_anchor_conc:.2f} mM")
    print(f"  Exploration Bounds:   [{anchor.min_conc:.2f} mM, {anchor.max_conc:.2f} mM]")
    if anchor.solubility_ceiling_mM is not None:
        print(f"  Solubility Ceiling:   {anchor.solubility_ceiling_mM:.2f} mM (80% Delaney ESOL Saturation)")
        if anchor.is_capped_by_solubility:
            print("                        * Upper bound TRUNCATED to prevent precipitation *")
    print(f"\n  Electrolyte Rationale:\n  {anchor.electrolyte_adjustment_rationale}")

    print("\n--------------------------------------------------------------------------------")
    print(f"  DoE METHOD: {plan.method.upper()} ({len(plan.formulations)} formulation points)")
    print("--------------------------------------------------------------------------------")
    if has_temp:
        print(
            f"  {'Sample':<8} {'Vial':<6} {'Additive (mM)':<14} {'Salt (M)':<10} {'Temp (C)':<10} "
            f"{'Add Stock (uL)':<15} {'Salt Stock (uL)':<16} {'Water (uL)':<10}"
        )
        print("  ----------------------------------------------------------------------------------------")
        for vial in schedule.vials:
            temp_str = f"{vial.temperature_C:.1f}" if vial.temperature_C is not None else "N/A"
            print(
                f"  {(vial.sample_id or '-'):<8} {vial.vial_id:<6} {vial.additive_conc_mM:<14.2f} "
                f"{vial.salt_conc_M:<10.2f} {temp_str:<10} "
                f"{vial.additive_stock_uL:<15.1f} {vial.salt_stock_uL:<16.1f} {vial.water_uL:<10.1f}"
            )
    else:
        print(
            f"  {'Sample':<8} {'Vial':<6} {'Additive (mM)':<15} {'Salt (M)':<12} "
            f"{'Add Stock (uL)':<16} {'Salt Stock (uL)':<16} {'Water (uL)':<12}"
        )
        print("  ------------------------------------------------------------------------------------")
        for vial in schedule.vials:
            print(
                f"  {(vial.sample_id or '-'):<8} {vial.vial_id:<6} {vial.additive_conc_mM:<15.2f} "
                f"{vial.salt_conc_M:<12.2f} "
                f"{vial.additive_stock_uL:<16.1f} {vial.salt_stock_uL:<16.1f} {vial.water_uL:<12.1f}"
            )

    if schedule.warnings:
        print("\n  [SAFETY & LIQUID HANDLING WARNINGS]")
        for w in schedule.warnings:
            print(f"  ! {w}")
    print("================================================================================")
    return 0


if __name__ == "__main__":
    sys.exit(run_planner())
