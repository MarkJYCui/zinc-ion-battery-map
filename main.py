"""
Materials Acceleration Platform (MAP) for Aqueous Zinc-Ion Batteries (ZIB).
Top-level Command-Line Interface (CLI).

Commands:
    run-pipeline: End-to-end autonomous campaign (Discovery -> Formulation -> Analysis -> Reporting).
    run-discovery: Phase 1 literature search & extraction engine.
    run-formulation: Phase 2 salt-aware DoE formulation & robotic dispensing planner.
    run-analysis: Phase 3 electrochemical characterization, failure windowing & dashboard generator.
"""

from __future__ import annotations

import argparse
import logging
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, Union

from dotenv import load_dotenv

load_dotenv()

from analysis.analyzer_cli import _build_watch_callback, add_analysis_arguments
from analysis.ingestion.watchdog import CyclerWatchdog
from map_orchestrator import MAPOrchestrator
from models import ExtractionResult
from optimization.planner_cli import format_formulation_schedule
from orchestration.configs import AnalysisConfig, CampaignConfig, FormulationConfig
from orchestration.scoring import resolve_active_symmetric_metric

logger = logging.getLogger("MAP_CLI")

_CLI_OPERATIONAL_ERRORS: Tuple[Type[BaseException], ...] = (
    ValueError,
    TypeError,
    LookupError,
    ArithmeticError,
    OSError,
    RuntimeError,
    zipfile.BadZipFile,
    ET.ParseError,
    struct.error,
)


def _report_cli_error(context: str, exc: BaseException) -> int:
    """Log operational CLI errors with traceback and emit consistent stderr diagnostics."""
    logger.error("%s failed: %s", context, exc, exc_info=True)
    print(f"Error ({context}): {exc}", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="map",
        description="Autonomous Materials Acceleration Platform (MAP) for Aqueous Zinc-Ion Batteries.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Available subcommands")

    # --------------------------------------------------------------------------
    # Subcommand: run-pipeline (End-to-End Campaign)
    # --------------------------------------------------------------------------
    pipe_parser = subparsers.add_parser(
        "run-pipeline",
        help="Execute full end-to-end autonomous MAP campaign across all three phases.",
    )
    pipe_in = pipe_parser.add_argument_group("Phase 1 / Additive Input Options")
    pipe_in.add_argument("--query", type=str, default=None, help="Literature search query (e.g. 'sorbitol').")
    pipe_in.add_argument("--from-extraction", type=str, default=None, help="Path to Phase 1 ExtractionResult JSON.")
    pipe_in.add_argument("--additive", type=str, default=None, help="Additive chemical name.")
    pipe_in.add_argument("--published-conc", type=float, default=None, help="Published baseline concentration (mM).")
    pipe_in.add_argument("--smiles", type=str, default=None, help="Additive SMILES chemical structure.")
    pipe_in.add_argument(
        "--parent-electrolyte",
        type=str,
        default=None,
        help="Optional parent baseline electrolyte override (defaults to extracted baseline or '2 M ZnSO4').",
    )

    pipe_form = pipe_parser.add_argument_group("Phase 2 Formulation Options")
    pipe_form.add_argument(
        "--target-salt",
        "--target-electrolyte",
        dest="target_salt",
        type=str,
        default="Zn(OTf)2",
        help="Target electrolyte salt system (e.g. 'Zn(OTf)2', 'ZnSO4', '5 M ZnCl2', 'Zn(TFSI)2').",
    )
    pipe_form.add_argument(
        "--doe-method",
        type=str,
        choices=["lhs", "ccd", "sobol"],
        default="lhs",
        help="Initial Round 0 DoE method.",
    )
    pipe_form.add_argument("--samples", type=int, default=9, help="Number of formulation candidates (LHS/Sobol).")
    pipe_form.add_argument(
        "--iterations",
        type=int,
        default=1,
        help="Number of closed-loop iterations (default 1 for single pass, 2+ for adaptive Bayesian Optimization).",
    )
    pipe_form.add_argument(
        "--samples-per-iteration",
        type=int,
        default=3,
        help="Number of formulation samples per adaptive BO iteration (default 3).",
    )
    pipe_form.add_argument(
        "--al-strategy",
        type=str,
        choices=["balanced", "exploration", "fastest", "exploitation", "refine"],
        default="balanced",
        help="Active learning acquisition policy for adaptive BO rounds.",
    )
    pipe_form.add_argument(
        "--rack-format",
        type=str,
        choices=["24-vial rack", "96-well plate", "vial_rack_24", "well_plate_96"],
        default="24-vial rack",
    )
    pipe_form.add_argument("--total-volume-ul", type=float, default=None, help="Total volume per vial (uL).")
    pipe_form.add_argument("--seed", type=int, default=42, help="Random seed for DoE / BO / synthetic oracle.")

    pipe_an = pipe_parser.add_argument_group("Phase 3 Analysis & Ingestion Options")
    pipe_an.add_argument("--cycler-data", type=str, default=None, help="Path to experimental cycler file or folder.")
    pipe_an.add_argument("--use-benchmark", action="store_true", help="Simulate benchmark cycling data via stationary oracle.")
    pipe_an.add_argument("--technique", type=str, default="galvanostatic_symmetric", help="Electrochemical technique.")
    pipe_an.add_argument("--area-cm2", type=float, default=1.13097, help="Electrode geometric area in cm2.")
    pipe_an.add_argument("--no-html", action="store_true", help="Skip HTML dashboard generation.")

    pipe_out = pipe_parser.add_argument_group("Output Options")
    pipe_out.add_argument("--output-dir", type=str, default="./campaign_results", help="Directory for campaign artifacts.")
    pipe_out.add_argument("--json", action="store_true", help="Print CampaignResult JSON directly to stdout.")

    # --------------------------------------------------------------------------
    # Subcommand: run-discovery (Phase 1 Only)
    # --------------------------------------------------------------------------
    disc_parser = subparsers.add_parser("run-discovery", help="Run Phase 1 literature discovery & candidate extraction.")
    disc_parser.add_argument("--query", type=str, default=None, help="Literature search query.")
    disc_parser.add_argument("--from-extraction", type=str, default=None, help="Path to pre-existing extraction JSON.")
    disc_parser.add_argument("--output", type=str, default=None, help="Output file path for ExtractionResult JSON.")
    disc_parser.add_argument("--json", action="store_true", help="Print ExtractionResult JSON directly to stdout.")

    # --------------------------------------------------------------------------
    # Subcommand: run-formulation (Phase 2 Only — aligned with optimization/planner_cli.py)
    # --------------------------------------------------------------------------
    form_parser = subparsers.add_parser("run-formulation", help="Run Phase 2 salt-aware DoE & dispensing schedule planner.")
    form_parser.add_argument("--from-extraction", type=str, default=None, help="Phase 1 ExtractionResult JSON.")
    form_parser.add_argument("--additive", type=str, default=None, help="Additive chemical name.")
    form_parser.add_argument("--published-conc", type=float, default=None, help="Published concentration in mM.")
    form_parser.add_argument("--smiles", type=str, default=None, help="SMILES chemical structure.")
    form_parser.add_argument(
        "--parent-electrolyte",
        type=str,
        default=None,
        help="Optional parent baseline electrolyte override (defaults to extracted baseline or '2 M ZnSO4').",
    )
    form_parser.add_argument("--candidate-index", type=int, default=None, help="0-based CandidateMolecule index.")
    form_parser.add_argument(
        "--target-salt",
        "--target-electrolyte",
        dest="target_salt",
        type=str,
        required=True,
        help="Target electrolyte chemistry (alias: --target-electrolyte).",
    )
    form_parser.add_argument(
        "--method",
        type=str,
        choices=["lhs", "ccd", "sobol"],
        default="lhs",
        help="DoE method.",
    )
    form_parser.add_argument("--samples", type=int, default=9, help="Number of formulation points.")
    form_parser.add_argument(
        "--salt-range",
        type=float,
        nargs=2,
        metavar=("MIN_M", "MAX_M"),
        default=None,
        help="Optional custom salt concentration bounds [MIN_M, MAX_M] in M.",
    )
    form_parser.add_argument(
        "--ccd-center-points",
        type=int,
        default=3,
        help="Number of replicate center points for CCD (default: 3).",
    )
    form_parser.add_argument(
        "--alpha-mode",
        type=str,
        choices=["orthogonal", "rotatable", "face"],
        default="orthogonal",
        help="CCD star-distance mode ('orthogonal', 'rotatable', or 'face'). Default: 'orthogonal'.",
    )
    form_parser.add_argument(
        "--rack-format",
        type=str,
        choices=["24-vial rack", "96-well plate", "vial_rack_24", "well_plate_96"],
        default="24-vial rack",
    )
    form_parser.add_argument("--total-volume-ul", type=float, default=None, help="Volume per vial in uL.")
    form_parser.add_argument("--additive-stock-conc", type=float, default=None, help="Additive stock conc (mM).")
    form_parser.add_argument("--salt-stock-conc", type=float, default=None, help="Salt stock conc (M).")
    form_parser.add_argument("--deck-slot", type=int, default=1, help="Assigned OT-2 deck slot (default: 1).")
    form_parser.add_argument("--aspiration-rate", type=float, default=None, help="Optional aspiration rate (uL/s).")
    form_parser.add_argument("--dispense-rate", type=float, default=None, help="Optional dispense rate (uL/s).")
    form_parser.add_argument(
        "--temperature",
        type=float,
        nargs=2,
        metavar=("MIN_C", "MAX_C"),
        default=None,
        help="Optional temperature bounds [MIN_C, MAX_C] in °C.",
    )
    form_parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    form_parser.add_argument("--output", type=str, default=None, help="Path to save DispensingSchedule JSON.")
    form_parser.add_argument("--json", action="store_true", help="Print DispensingSchedule JSON to stdout.")

    # --------------------------------------------------------------------------
    # Subcommand: run-analysis (Phase 3 Only — aligned with analysis/analyzer_cli.py)
    # --------------------------------------------------------------------------
    ana_parser = subparsers.add_parser("run-analysis", help="Run Phase 3 electrochemical characterization & visualization.")
    add_analysis_arguments(ana_parser, default_output_dir="./reports", include_watch_dir=True)

    return parser


def handle_pipeline(args: argparse.Namespace) -> int:
    orchestrator = MAPOrchestrator(output_dir=args.output_dir)
    try:
        iterations = int(getattr(args, "iterations", 1))
        cfg = CampaignConfig(
            query=args.query,
            from_extraction=args.from_extraction,
            additive_name=args.additive,
            published_conc_mM=args.published_conc,
            smiles=args.smiles,
            parent_electrolyte=args.parent_electrolyte,
            target_salt=args.target_salt,
            doe_method=args.doe_method,
            num_samples=int(args.samples),
            initial_samples=int(args.samples),
            max_iterations=iterations,
            samples_per_iteration=int(args.samples_per_iteration),
            rack_format=args.rack_format,
            total_volume_uL=args.total_volume_ul,
            cycler_data=args.cycler_data,
            use_benchmark=bool(args.use_benchmark),
            output_dir=args.output_dir,
            seed=int(args.seed),
            al_strategy=str(getattr(args, "al_strategy", "balanced")),
            technique=str(getattr(args, "technique", "galvanostatic_symmetric")),
            area_cm2=float(getattr(args, "area_cm2", 1.13097)),
            no_html=bool(getattr(args, "no_html", False)),
        )
        if iterations > 1:
            campaign = orchestrator.run_closed_loop_campaign(config=cfg)
        else:
            campaign = orchestrator.run_full_campaign(config=cfg)

        if args.json:
            print(campaign.model_dump_json(indent=2))
            return 0

        print("================================================================================")
        print("  MATERIALS ACCELERATION PLATFORM (MAP) - END-TO-END CAMPAIGN RESULTS")
        print("================================================================================")
        print(f"  Campaign ID:        {campaign.campaign_id}")
        print(f"  Target Salt:        {campaign.target_salt}")
        print(f"  Output Directory:   {campaign.output_dir}")
        print(f"  Total Iterations:   {campaign.total_iterations}")
        print(
            f"  Formulations:       {len(campaign.cell_results)} cell candidates evaluated "
            f"across {campaign.total_iterations} round(s)"
        )
        if campaign.pareto_optimal_candidates:
            print(f"\n  [PARETO-OPTIMAL CANDIDATES ({len(campaign.pareto_optimal_candidates)} on Frontier)]")
            for pc in campaign.pareto_optimal_candidates:
                r_tag = f"Round {pc.iteration_round}"
                score_str = f"{pc.performance_score:.2f}" if pc.performance_score is not None else "N/A"
                print(
                    f"    - Sample {pc.sample_id} ({pc.vial_id}, {r_tag}): "
                    f"Additive {pc.additive_conc_mM:.2f} mM, Salt {pc.salt_conc_M:.2f} M | Score: {score_str}"
                )

        if campaign.best_candidate:
            bc = campaign.best_candidate
            score_str = f"{bc.performance_score:.2f}" if bc.performance_score is not None else "N/A"
            print("\n  [BEST PARETO-OPTIMAL FORMULATION CANDIDATE]")
            print(f"  Sample ID:          {bc.sample_id} (Rack Vial: {bc.vial_id}, Round {bc.iteration_round})")
            print(f"  Additive Conc:      {bc.additive_conc_mM:.2f} mM")
            print(f"  Salt Conc:          {bc.salt_conc_M:.2f} M")
            print(f"  Performance Score:  {score_str}")
            if bc.analysis_report and bc.analysis_report.symmetric_cell:
                symm = bc.analysis_report.symmetric_cell
                life_h = resolve_active_symmetric_metric(
                    symm, "active_lifespan_hours", "total_lifespan_hours"
                )
                ov_mv = resolve_active_symmetric_metric(
                    symm, "mean_overpotential_mv", "mean_overpotential_mv"
                )
                life_str = f"{life_h:.1f} h" if life_h is not None else "N/A"
                ov_str = f"{ov_mv:.2f} mV" if ov_mv is not None else "N/A"
                print(f"  Active Lifespan:    {life_str}")
                print(f"  Mean Overpotential: {ov_str}")
                print(f"  Failure Mode:       {symm.failure_mode}")
        print("================================================================================")
        return 0
    except _CLI_OPERATIONAL_ERRORS as exc:
        return _report_cli_error("Campaign execution", exc)


def handle_discovery(args: argparse.Namespace) -> int:
    orchestrator = MAPOrchestrator()
    try:
        res = orchestrator.run_discovery(query=args.query, from_extraction=args.from_extraction)
        res_json = res.model_dump_json(indent=2)
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(res_json, encoding="utf-8")
        if args.json or not args.output:
            print(res_json)
        return 0
    except _CLI_OPERATIONAL_ERRORS as exc:
        return _report_cli_error("Discovery", exc)


def handle_formulation(args: argparse.Namespace) -> int:
    """Execute Phase 2 formulation unified onto `MAPOrchestrator.run_formulation` & `FormulationConfig`."""
    orchestrator = MAPOrchestrator()
    try:
        extraction: Union[ExtractionResult, Dict[str, Any]]
        if args.from_extraction:
            extraction = orchestrator.run_discovery(from_extraction=args.from_extraction)
        elif args.additive and args.published_conc is not None:
            extraction = {
                "name": args.additive,
                "published_concentration": args.published_conc,
                "published_unit": "mM",
                "parent_electrolyte": args.parent_electrolyte or "2 M ZnSO4",
                "smiles": args.smiles,
            }
        else:
            print(
                "Error: Either provide --from-extraction OR both --additive and --published-conc.",
                file=sys.stderr,
            )
            return 1

        form_cfg = FormulationConfig(
            target_salt=args.target_salt,
            method=args.method,
            num_samples=int(args.samples),
            rack_format=args.rack_format,
            total_volume_uL=args.total_volume_ul,
            additive_stock_conc_mM=getattr(args, "additive_stock_conc", None),
            salt_stock_conc_M=getattr(args, "salt_stock_conc", None),
            published_conc_override=args.published_conc,
            parent_electrolyte_override=args.parent_electrolyte,
            additive_name_override=args.additive,
            smiles_override=args.smiles,
            candidate_index=getattr(args, "candidate_index", None),
            salt_range_override=getattr(args, "salt_range", None),
            temperature_range=getattr(args, "temperature", None),
            ccd_center_points=int(getattr(args, "ccd_center_points", 3)),
            alpha_mode=str(getattr(args, "alpha_mode", "orthogonal")),
            seed=int(args.seed),
            deck_slot=int(getattr(args, "deck_slot", 1)),
            aspiration_rate_ul_s=getattr(args, "aspiration_rate", None),
            dispense_rate_ul_s=getattr(args, "dispense_rate", None),
        )
        plan, schedule = orchestrator.run_formulation(extraction=extraction, config=form_cfg)

        schedule_json: Optional[str] = None
        if args.output:
            schedule_json = schedule.model_dump_json(indent=2)
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(schedule_json, encoding="utf-8")

        if args.json:
            print(schedule_json if schedule_json is not None else schedule.model_dump_json(indent=2))
            return 0

        print(
            format_formulation_schedule(
                plan,
                schedule,
                header_title="MATERIALS ACCELERATION PLATFORM (MAP) - PHASE 2 FORMULATION SCHEDULE",
                detailed=False,
            )
        )
        return 0
    except _CLI_OPERATIONAL_ERRORS as exc:
        return _report_cli_error("Formulation", exc)


def handle_analysis(args: argparse.Namespace) -> int:
    if getattr(args, "watch_dir", None):
        try:
            watchdog = CyclerWatchdog(
                watch_dir=args.watch_dir,
                callback=_build_watch_callback(args),
            )
            print(f"[*] Starting autonomous cycler watchdog on {args.watch_dir}...")
            watchdog.run_polling_loop()
            return 0
        except KeyboardInterrupt:
            logger.info("Watchdog stopped by user.")
            return 0
        except _CLI_OPERATIONAL_ERRORS as exc:
            return _report_cli_error("Watchdog analysis", exc)

    orchestrator = MAPOrchestrator(output_dir=args.output_dir)
    try:
        ana_cfg = AnalysisConfig(
            technique=args.technique,
            area_cm2=float(args.area_cm2),
            output_dir=args.output_dir,
            active_mass_mg=getattr(args, "active_mass_mg", None),
            drop_rest_min=getattr(args, "drop_rest_min", None),
            no_html=bool(args.no_html),
            output_json=getattr(args, "output_json", None),
            output_html=getattr(args, "output_html", None),
            max_time_hours=getattr(args, "max_time_hours", None),
            max_cycles=getattr(args, "max_cycles", None),
            time_window=getattr(args, "time_window", None),
            trim_post_failure=bool(getattr(args, "trim_post_failure", False)),
            polarization_cutoff_v=getattr(args, "polarization_cutoff_v", None),
            short_circuit_threshold_mv=getattr(args, "short_circuit_threshold_mv", None),
            plating_polarity=getattr(args, "plating_polarity", None),
        )
        report = orchestrator.run_analysis(data_source=args.file, config=ana_cfg)
        if args.json:
            print(report.model_dump_json(indent=2))
        else:
            print("================================================================================")
            print("  ELECTROCHEMICAL ANALYSIS REPORT")
            print("================================================================================")
            print(f"  Sample ID:         {report.sample_id}")
            print(f"  Technique:         {report.technique}")
            print(f"  File Source:       {report.file_source}")
            print(f"  Dashboard HTML:    {report.visualization_html_path}")
            if report.active_cycling_metrics:
                print(f"  Active Lifespan:   {report.active_cycling_metrics.get('active_lifespan_hours')} h")
                print(f"  Overpotential:     {report.active_cycling_metrics.get('mean_overpotential_mv')} mV")
            if report.total_test_summary:
                print(f"  Failure Mode:      {report.total_test_summary.get('failure_mode')}")
                print(f"  Short Circuit:     {report.total_test_summary.get('short_circuit_detected')}")
            print("================================================================================")
        return 0
    except _CLI_OPERATIONAL_ERRORS as exc:
        return _report_cli_error("Analysis", exc)


def main(args: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = build_parser()
    parsed = parser.parse_args(args)

    if not parsed.subcommand:
        parser.print_help()
        return 1

    if parsed.subcommand == "run-pipeline":
        return handle_pipeline(parsed)
    if parsed.subcommand == "run-discovery":
        return handle_discovery(parsed)
    if parsed.subcommand == "run-formulation":
        return handle_formulation(parsed)
    if parsed.subcommand == "run-analysis":
        return handle_analysis(parsed)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
