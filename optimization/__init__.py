"""
Phase 2: Autonomous Design of Experiments (DoE) & Electrolyte-Aware Robotic Formulation Engine.
Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Exports:
    - ConcentrationAnchorEngine: Dynamically shifts concentration anchors across electrolyte chemistries.
    - CANONICAL_ELECTROLYTE_PROFILES: Standard operating parameters for all 6 major aqueous ZIB salts.
    - ELECTROLYTE_SCALING_RULES: Mechanistic scaling coefficients and rationales.
    - parse_salt_string: Electrolyte salt & molarity parser.
    - resolve_concentration_to_mM: MW-aware concentration unit resolver.
    - DoEEngine: Multi-factor sampling engine supporting LHS, Sobol QMC, and inscribed CCD.
    - RoboticDispenserEngine: Generates physical pipetting schedules for robotic liquid handlers.
    - normalize_rack_format: Canonical labware format normalizer.
    - run_planner: Main orchestrator execution entry point.
"""

from .concentration_anchor import (
    CANONICAL_ELECTROLYTE_PROFILES,
    ConcentrationAnchorEngine,
    ELECTROLYTE_SCALING_RULES,
    parse_salt_string,
    resolve_concentration_to_mM,
)
from .dispenser import RoboticDispenserEngine, normalize_rack_format
from .doe_engine import DoEEngine


def __getattr__(name: str):
    if name == "run_planner":
        from .planner_cli import run_planner
        return run_planner
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = [
    "ConcentrationAnchorEngine",
    "CANONICAL_ELECTROLYTE_PROFILES",
    "ELECTROLYTE_SCALING_RULES",
    "parse_salt_string",
    "resolve_concentration_to_mM",
    "DoEEngine",
    "RoboticDispenserEngine",
    "normalize_rack_format",
    "run_planner",
]
