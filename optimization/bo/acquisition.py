"""Feasibility-weighted multi-objective acquisition functions (EHVI, UCB, ParEGO) for BO."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from models import OptimizationObservation
from optimization.bo.math_primitives import (
    augmented_chebyshev,
    compute_pareto_front,
    exact_ehvi_2d,
    expected_improvement_1d,
)
from optimization.bo.objectives import ObjectiveSpec
from optimization.bo.surrogates import _FittedObjectiveGP


def resolve_acquisition_policy(strategy_mode: str, n_objectives: int) -> Tuple[str, str]:
    """Map normalized strategy mode and objective count to `(acquisition_name, point_type)`."""
    if strategy_mode == "balanced":
        acq_name = "feasible_ehvi" if n_objectives == 2 else ("feasible_ei" if n_objectives == 1 else "feasible_parego_ehvi")
        return acq_name, "bo_balanced"
    if strategy_mode == "exploration":
        return "feasible_ucb", "bo_exploration"
    acq_name = "feasible_parego_ei" if n_objectives >= 2 else "feasible_ei"
    return acq_name, "bo_exploitation"


def build_joint_standardized_pareto(
    observations: Sequence[OptimizationObservation],
    base_gps: Dict[str, _FittedObjectiveGP],
    working_gps: Dict[str, _FittedObjectiveGP],
    specs: Sequence[ObjectiveSpec],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build joint observed + fantasy points in standardized maximization space for EHVI/ParEGO.
    Returns `(pareto_front_std, ref_point_std, ideal_point_std)`.
    """
    m = len(specs)
    viable_obs = [o for o in observations if o.status != "pending_cycling" and o.is_viable]

    rows: List[List[float]] = []
    for obs in viable_obs:
        vals: List[float] = []
        complete = True
        for spec in specs:
            fgp = working_gps[spec.name]
            t_val = spec.extract_transformed(obs)
            if t_val is None:
                complete = False
                break
            vals.append(spec.sign * ((t_val - fgp.y_mean) / fgp.y_std))
        if complete:
            rows.append(vals)

    if not rows:
        n_min = min(len(working_gps[s.name].y_imputed_trans) for s in specs)
        mat = np.column_stack([
            s.sign * ((working_gps[s.name].y_imputed_trans[:n_min] - working_gps[s.name].y_mean) / working_gps[s.name].y_std)
            for s in specs
        ])
    else:
        mat = np.asarray(rows, dtype=float)

    n_orig0 = len(base_gps[specs[0].name].y_imputed_trans)
    n_curr0 = len(working_gps[specs[0].name].y_imputed_trans)
    if n_curr0 > n_orig0:
        extra_mat = np.empty((n_curr0 - n_orig0, m), dtype=float)
        for j, spec in enumerate(specs):
            fgp = working_gps[spec.name]
            n_orig = len(base_gps[spec.name].y_imputed_trans)
            extra_mat[:, j] = spec.sign * ((fgp.y_imputed_trans[n_orig:] - fgp.y_mean) / fgp.y_std)
        mat = np.vstack([mat, extra_mat])

    mins = np.min(mat, axis=0)
    maxs = np.max(mat, axis=0)
    spans = np.maximum(maxs - mins, 1.0)
    ref_point = mins - 0.1 * spans
    ideal_point = maxs + 0.1 * spans
    pareto_front = compute_pareto_front(mat)
    return pareto_front, np.asarray(ref_point, dtype=float), np.asarray(ideal_point, dtype=float)


def _positive_shifted_score(
    raw_score: np.ndarray,
    ucb_baseline: Optional[float],
) -> Tuple[np.ndarray, float]:
    used_base = (float(np.min(raw_score)) - 1e-2) if ucb_baseline is None else float(ucb_baseline)
    return np.asarray(np.maximum(raw_score - used_base, 1e-6), dtype=float), used_base


def _eval_exploration_ucb(
    mu_std: np.ndarray,
    sig_std: np.ndarray,
    ideal_std: np.ndarray,
    cheb_weight: np.ndarray,
    p_viab: np.ndarray,
    ucb_baseline: Optional[float],
) -> Tuple[np.ndarray, float]:
    ucb_vec = mu_std + 2.5 * sig_std
    raw_score = ucb_vec[:, 0] if mu_std.shape[1] == 1 else augmented_chebyshev(ucb_vec, ideal_std, cheb_weight)
    pos_score, used_base = _positive_shifted_score(raw_score, ucb_baseline)
    return np.asarray(pos_score * p_viab, dtype=float), used_base


def _eval_exploitation_acq(
    mu_std: np.ndarray,
    sig_std: np.ndarray,
    pareto_front_std: np.ndarray,
    ideal_std: np.ndarray,
    cheb_weight: np.ndarray,
    qmc_z: np.ndarray,
    p_viab: np.ndarray,
    ucb_baseline: Optional[float],
) -> Tuple[np.ndarray, float]:
    used_base = 0.0 if ucb_baseline is None else float(ucb_baseline)
    beta = 0.5
    if mu_std.shape[1] == 1:
        f_best = float(np.max(pareto_front_std[:, 0])) if len(pareto_front_std) > 0 else 0.0
        ei = expected_improvement_1d(mu_std[:, 0], sig_std[:, 0], f_best=f_best, xi=0.0)
        if float(np.max(ei)) < 1e-10:
            pos_score, used_base = _positive_shifted_score(mu_std[:, 0] + beta * sig_std[:, 0], ucb_baseline)
            return np.asarray(pos_score * p_viab, dtype=float), used_base
        return np.asarray(ei * p_viab, dtype=float), used_base

    f_best_cheb = (
        float(np.max(augmented_chebyshev(pareto_front_std, ideal_std, cheb_weight)))
        if len(pareto_front_std) > 0
        else -10.0
    )
    samples = mu_std[:, None, :] + sig_std[:, None, :] * qmc_z[None, :, :]
    s_vals = augmented_chebyshev(samples, ideal_std, cheb_weight)
    ei_parego = np.mean(np.maximum(s_vals - f_best_cheb, 0.0), axis=1)

    ucb_cheb = augmented_chebyshev(mu_std + beta * sig_std, ideal_std, cheb_weight)
    tie, used_base = _positive_shifted_score(ucb_cheb, ucb_baseline)
    acq_raw = ei_parego + (1e-4 if float(np.max(ei_parego)) > 1e-9 else 1.0) * tie
    return np.asarray(acq_raw * p_viab, dtype=float), used_base


def _eval_balanced_acq(
    mu_std: np.ndarray,
    sig_std: np.ndarray,
    pareto_front_std: np.ndarray,
    ref_std: np.ndarray,
    ideal_std: np.ndarray,
    cheb_weight: np.ndarray,
    qmc_z: np.ndarray,
    p_viab: np.ndarray,
    ucb_baseline: Optional[float],
) -> Tuple[np.ndarray, float]:
    used_base = 0.0 if ucb_baseline is None else float(ucb_baseline)
    m = mu_std.shape[1]

    if m == 1:
        f_best = float(np.max(pareto_front_std[:, 0])) if len(pareto_front_std) > 0 else 0.0
        ei = expected_improvement_1d(mu_std[:, 0], sig_std[:, 0], f_best=f_best, xi=0.01)
        if float(np.max(ei)) < 1e-12:
            pos_score, used_base = _positive_shifted_score(mu_std[:, 0] + 1.5 * sig_std[:, 0], ucb_baseline)
            return np.asarray(pos_score * p_viab, dtype=float), used_base
        return np.asarray(ei * p_viab, dtype=float), used_base

    if m == 2:
        ehvi = exact_ehvi_2d(
            mu_std[:, 0],
            sig_std[:, 0],
            mu_std[:, 1],
            sig_std[:, 1],
            pareto_front_2d=pareto_front_std,
            ref_point=ref_std,
        )
        if float(np.max(ehvi)) < 1e-12:
            raw = augmented_chebyshev(mu_std + 1.5 * sig_std, ideal_std, cheb_weight)
            pos_score, used_base = _positive_shifted_score(raw, ucb_baseline)
            return np.asarray(pos_score * p_viab, dtype=float), used_base
        return np.asarray(ehvi * p_viab, dtype=float), used_base

    f_best_cheb = (
        float(np.max(augmented_chebyshev(pareto_front_std, ideal_std, cheb_weight)))
        if len(pareto_front_std) > 0
        else -10.0
    )
    samples = mu_std[:, None, :] + sig_std[:, None, :] * qmc_z[None, :, :]
    s_vals = augmented_chebyshev(samples, ideal_std, cheb_weight)
    ei_parego = np.mean(np.maximum(s_vals - f_best_cheb, 0.0), axis=1)
    return np.asarray(np.maximum(ei_parego, 1e-12) * p_viab, dtype=float), used_base


def evaluate_acquisition_from_posterior(
    mu_std: np.ndarray,
    sig_std: np.ndarray,
    p_viab: np.ndarray,
    *,
    strategy_mode: str,
    pareto_front_std: np.ndarray,
    ref_std: np.ndarray,
    ideal_std: np.ndarray,
    cheb_weight: np.ndarray,
    qmc_z: np.ndarray,
    ucb_baseline: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Evaluate strictly non-negative feasibility-weighted acquisition from GP posteriors."""
    if strategy_mode == "exploration":
        return _eval_exploration_ucb(mu_std, sig_std, ideal_std, cheb_weight, p_viab, ucb_baseline)
    if strategy_mode == "exploitation":
        return _eval_exploitation_acq(
            mu_std, sig_std, pareto_front_std, ideal_std, cheb_weight, qmc_z, p_viab, ucb_baseline
        )
    return _eval_balanced_acq(
        mu_std, sig_std, pareto_front_std, ref_std, ideal_std, cheb_weight, qmc_z, p_viab, ucb_baseline
    )
