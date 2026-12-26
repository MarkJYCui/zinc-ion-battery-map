"""
Phase 2: Autonomous Design of Experiments (DoE), Bayesian Optimization & Electrolyte-Aware
Robotic Formulation Engine.
Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).
"""

from __future__ import annotations

from typing import Any

from .bo_engine import (
    TECHNIQUE_OBJECTIVE_PRESETS,
    BayesianOptimizationEngine,
    ObjectiveSpec,
    compute_pareto_front,
    compute_pareto_hypervolume,
    default_matern_kernel_factory,
    exact_ehvi_2d,
    get_default_objectives,
    infer_objectives_from_observations,
)
from .concentration_anchor import (
    CANONICAL_ELECTROLYTE_PROFILES,
    ELECTROLYTE_SCALING_RULES,
    ConcentrationAnchorEngine,
    parse_salt_string,
    resolve_concentration_to_mM,
    resolve_formulation_inputs,
)
from .dispenser import RoboticDispenserEngine, normalize_rack_format
from .doe_engine import DoEEngine
from .synthetic_oracle import (
    OracleEvaluation,
    SyntheticElectrolyteOracle,
    create_benchmark_cycler_file,
    write_symmetric_cycler_csv,
)


def __getattr__(name: str) -> Any:
    if name == "run_planner":
        from .planner_cli import run_planner

        return run_planner
    if name == "format_formulation_schedule":
        from .planner_cli import format_formulation_schedule

        return format_formulation_schedule
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = [
    "ConcentrationAnchorEngine",
    "CANONICAL_ELECTROLYTE_PROFILES",
    "ELECTROLYTE_SCALING_RULES",
    "parse_salt_string",
    "resolve_concentration_to_mM",
    "resolve_formulation_inputs",
    "DoEEngine",
    "BayesianOptimizationEngine",
    "ObjectiveSpec",
    "TECHNIQUE_OBJECTIVE_PRESETS",
    "get_default_objectives",
    "infer_objectives_from_observations",
    "default_matern_kernel_factory",
    "compute_pareto_front",
    "compute_pareto_hypervolume",
    "exact_ehvi_2d",
    "SyntheticElectrolyteOracle",
    "OracleEvaluation",
    "create_benchmark_cycler_file",
    "write_symmetric_cycler_csv",
    "RoboticDispenserEngine",
    "normalize_rack_format",
    "run_planner",
    "format_formulation_schedule",
]
