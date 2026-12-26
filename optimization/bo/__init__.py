"""Modular Constrained Multi-Objective Bayesian Optimization package (`optimization.bo`)."""

from __future__ import annotations

from optimization.bo.acquisition import (
    build_joint_standardized_pareto,
    evaluate_acquisition_from_posterior,
    resolve_acquisition_policy,
)
from optimization.bo.engine import BayesianOptimizationEngine
from optimization.bo.math_primitives import (
    _extract_kernel_lengthscales,
    _extract_kernel_noise,
    _extract_matern52_params,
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
)
from optimization.bo.objectives import (
    TECHNIQUE_OBJECTIVE_PRESETS,
    ObjectiveSpec,
    get_default_objectives,
    infer_objectives_from_observations,
)
from optimization.bo.surrogates import (
    _FittedObjectiveGP,
    fit_single_objective_gp,
    fit_viability_classifier,
    predict_viability_from_gp_space,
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
    "build_joint_standardized_pareto",
    "evaluate_acquisition_from_posterior",
    "resolve_acquisition_policy",
    "fit_single_objective_gp",
    "fit_viability_classifier",
    "predict_viability_from_gp_space",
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
