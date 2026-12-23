"""
Phase 2: Autonomous Design of Experiments (DoE), Bayesian Optimization & Electrolyte-Aware
Robotic Formulation Engine.
Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Exports:
    - ConcentrationAnchorEngine: Dynamically shifts concentration anchors across electrolyte chemistries.
    - CANONICAL_ELECTROLYTE_PROFILES: Standard operating parameters for all 6 major aqueous ZIB salts.
    - ELECTROLYTE_SCALING_RULES: Mechanistic scaling coefficients and rationales.
    - parse_salt_string: Electrolyte salt & molarity parser.
    - resolve_concentration_to_mM: MW-aware concentration unit resolver.
    - DoEEngine: Multi-factor sampling & BO engine supporting LHS, Sobol QMC, inscribed CCD, and Bayesian Optimization.
    - BayesianOptimizationEngine: Constrained multi-objective GP BO engine (EHVI / UCB / ParEGO + Tobit-EM + viability GP).
    - ObjectiveSpec, TECHNIQUE_OBJECTIVE_PRESETS, get_default_objectives, default_matern_kernel_factory,
      compute_pareto_front, compute_pareto_hypervolume, exact_ehvi_2d.
    - SyntheticElectrolyteOracle, OracleEvaluation: Stationary 2D physics-inspired electrochemical oracle.
    - RoboticDispenserEngine: Generates physical pipetting schedules for robotic liquid handlers.
    - normalize_rack_format: Canonical labware format normalizer.
    - run_planner: Main orchestrator execution entry point.
"""

from .bo_engine import (
    BayesianOptimizationEngine,
    ObjectiveSpec,
    TECHNIQUE_OBJECTIVE_PRESETS,
    compute_pareto_front,
    compute_pareto_hypervolume,
    default_matern_kernel_factory,
    exact_ehvi_2d,
    get_default_objectives,
    infer_objectives_from_observations,
)
from .concentration_anchor import (
    CANONICAL_ELECTROLYTE_PROFILES,
    ConcentrationAnchorEngine,
    ELECTROLYTE_SCALING_RULES,
    parse_salt_string,
    resolve_concentration_to_mM,
)
from .dispenser import RoboticDispenserEngine, normalize_rack_format
from .doe_engine import DoEEngine
from .synthetic_oracle import OracleEvaluation, SyntheticElectrolyteOracle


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
    "RoboticDispenserEngine",
    "normalize_rack_format",
    "run_planner",
]
