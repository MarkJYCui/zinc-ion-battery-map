"""Backward-compatible re-export facade for the modular `optimization.bo` package.

All Constrained Multi-Objective Bayesian Optimization logic now lives in
`optimization/bo/{objectives,math_primitives,surrogates,acquisition,engine}.py`.
This thin facade preserves 100% import parity for callers and tests.
"""

from __future__ import annotations

from optimization.bo import (
    TECHNIQUE_OBJECTIVE_PRESETS,
    BayesianOptimizationEngine,
    ObjectiveSpec,
    _extract_kernel_lengthscales,
    _extract_kernel_noise,
    _extract_matern52_params,
    _FittedObjectiveGP,
    _inverse_mills_upper_tail,
    _matern52_cross_kernel,
    _psi_tail,
    _round_point_preserving_feasibility,
    _std_normal_pdf,
    _stratified_simplex_weights,
    augmented_chebyshev,
    compute_pareto_front,
    compute_pareto_hypervolume,
    default_matern_kernel_factory,
    exact_ehvi_2d,
    expected_improvement_1d,
    get_default_objectives,
    infer_objectives_from_observations,
)

__all__ = [
    "BayesianOptimizationEngine",
    "ObjectiveSpec",
    "TECHNIQUE_OBJECTIVE_PRESETS",
    "get_default_objectives",
    "infer_objectives_from_observations",
    "default_matern_kernel_factory",
    "compute_pareto_front",
    "compute_pareto_hypervolume",
    "exact_ehvi_2d",
    "expected_improvement_1d",
    "augmented_chebyshev",
    "_FittedObjectiveGP",
    "_extract_kernel_lengthscales",
    "_extract_kernel_noise",
    "_extract_matern52_params",
    "_inverse_mills_upper_tail",
    "_matern52_cross_kernel",
    "_psi_tail",
    "_round_point_preserving_feasibility",
    "_std_normal_pdf",
    "_stratified_simplex_weights",
]
