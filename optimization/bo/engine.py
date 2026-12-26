"""Constrained Multi-Objective Bayesian Optimization Engine (Ask/Tell + 2D surface prediction)."""

from __future__ import annotations

import logging
import math
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial.distance import cdist
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import Kernel

from core.formulation_utils import (
    build_linear_stock_constraint,
    compute_polytope_vertices,
    is_point_feasible,
    is_points_feasible_batch,
    sample_feasible_candidates,
)
from localization import get_text
from models import (
    BOCandidateSuggestion,
    BODiagnostics,
    FormulationConstraints,
    FormulationPoint,
    OptimizationObservation,
)
from optimization.bo.acquisition import (
    build_joint_standardized_pareto,
    evaluate_acquisition_from_posterior,
    resolve_acquisition_policy,
)
from optimization.bo.math_primitives import (
    _extract_kernel_lengthscales,
    _extract_kernel_noise,
    _round_point_preserving_feasibility,
    _stratified_simplex_weights,
    default_matern_kernel_factory,
)
from optimization.bo.objectives import ObjectiveSpec, get_default_objectives
from optimization.bo.surrogates import (
    _FittedObjectiveGP,
    fit_single_objective_gp,
    fit_viability_classifier,
    predict_viability_from_gp_space,
)

logger = logging.getLogger("BayesianOptimizationEngine")


class BayesianOptimizationEngine:
    """
    Constrained Multi-Objective Bayesian Optimization Engine with:
    - Independent ARD Matérn-5/2 GPs (hookable via `kernel_factory`)
    - Companion GP viability classifier P(viable | x)
    - Damped Tobit-EM right-censoring for surviving cells
    - Feasibility-Weighted Exact 2D EHVI / UCB / Stratified ParEGO + Kriging Believer
    - Hard physical feasibility polytope + multi-start SLSQP optimization
    """

    def __init__(
        self,
        constraints: FormulationConstraints,
        objectives: Optional[List[ObjectiveSpec]] = None,
        kernel_factory: Optional[Callable[[int], Kernel]] = None,
        *,
        n_restarts_optimizer: int = 1,
        log_warp_additive: Optional[bool] = None,
        tobit_max_iter: int = 6,
        tobit_damping: float = 0.5,
        grid_candidates: int = 4096,
        slsqp_restarts: int = 2,
    ) -> None:
        self.constraints = constraints
        self.objectives: List[ObjectiveSpec] = (
            [spec.model_copy(deep=True) for spec in objectives]
            if objectives is not None and len(objectives) > 0
            else get_default_objectives("Zn||Zn")
        )
        self.kernel_factory: Callable[[int], Kernel] = kernel_factory or default_matern_kernel_factory
        self.n_restarts_optimizer = max(0, int(n_restarts_optimizer))
        self.tobit_max_iter = max(1, int(tobit_max_iter))
        self.tobit_damping = float(np.clip(tobit_damping, 0.1, 1.0))
        self.grid_candidates = max(256, int(grid_candidates))
        self.slsqp_restarts = max(1, int(slsqp_restarts))

        self.dim: int = 3 if constraints.include_temperature else 2
        self._phys_lows, self._phys_highs = self._compute_box_bounds()
        self._phys_spans = np.where(
            (self._phys_highs - self._phys_lows) > 1e-12,
            self._phys_highs - self._phys_lows,
            1.0,
        )

        if log_warp_additive is not None:
            self.use_log_warp_additive = bool(log_warp_additive and self._phys_lows[0] >= 0.0)
        else:
            lo0, hi0 = float(self._phys_lows[0]), float(self._phys_highs[0])
            self.use_log_warp_additive = bool(
                lo0 > 0.0 and hi0 > lo0 and math.log10(hi0 / lo0) >= 1.5
            )

        self._log_lo0 = math.log1p(float(self._phys_lows[0]))
        self._log_hi0 = math.log1p(float(self._phys_highs[0]))
        self._log_span0 = max(self._log_hi0 - self._log_lo0, 1e-12)

        self._observations: List[OptimizationObservation] = []
        self._fitted_gps: Dict[str, _FittedObjectiveGP] = {}
        self._active_objective_specs: List[ObjectiveSpec] = []
        self._viability_clf: Optional[GaussianProcessClassifier] = None
        self._viability_fast_cache: Optional[Dict[str, Any]] = None
        self._viability_default_prob: float = 1.0
        self._total_tobit_iters: int = 0
        self._last_fit_warnings: List[str] = []
        self._is_cold_start: bool = True
        self._last_fit_time_ms: float = 0.0

    # -----------------------------------------------------------------
    # Coordinate Mapping & Strategy Helpers
    # -----------------------------------------------------------------

    def _compute_box_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        add_lo = float(self.constraints.additive_min_mM)
        add_hi = max(add_lo, float(self.constraints.effective_additive_max_mM))
        salt_lo = float(self.constraints.salt_min_M)
        salt_hi = max(salt_lo, float(self.constraints.salt_max_M))
        if (
            self.dim == 3
            and self.constraints.temperature_min_C is not None
            and self.constraints.temperature_max_C is not None
        ):
            t_lo = float(self.constraints.temperature_min_C)
            t_hi = max(t_lo, float(self.constraints.temperature_max_C))
            return np.array([add_lo, salt_lo, t_lo], dtype=float), np.array([add_hi, salt_hi, t_hi], dtype=float)
        return np.array([add_lo, salt_lo], dtype=float), np.array([add_hi, salt_hi], dtype=float)

    def _obs_to_phys_vector(self, obs: OptimizationObservation) -> np.ndarray:
        if self.dim == 3:
            t_default = 0.5 * float(self._phys_lows[2] + self._phys_highs[2])
            t_val = float(obs.temperature_C) if obs.temperature_C is not None else t_default
            return np.array([float(obs.additive_conc_mM), float(obs.salt_conc_M), t_val], dtype=float)
        return np.array([float(obs.additive_conc_mM), float(obs.salt_conc_M)], dtype=float)

    def _phys_to_linear_norm(self, x_phys: np.ndarray) -> np.ndarray:
        """Map physical coordinates -> linear [0, 1]^d (preserves LinearConstraint geometry)."""
        x = np.atleast_2d(np.asarray(x_phys, dtype=float))
        z = (x - self._phys_lows[None, :]) / self._phys_spans[None, :]
        zero_span = (self._phys_highs - self._phys_lows) <= 1e-12
        if np.any(zero_span):
            z[:, zero_span] = 0.5
        return np.asarray(z, dtype=float)

    def _linear_norm_to_phys(self, z: np.ndarray) -> np.ndarray:
        """Inverse linear map [0, 1]^d -> physical coordinates."""
        z_arr = np.atleast_2d(np.asarray(z, dtype=float))
        return np.asarray(
            self._phys_lows[None, :] + z_arr * (self._phys_highs - self._phys_lows)[None, :],
            dtype=float,
        )

    def _phys_to_gp_space(self, x_phys: np.ndarray) -> np.ndarray:
        """Map physical coordinates -> GP feature space [0, 1]^d (with optional log1p dim-0 warp)."""
        x = np.atleast_2d(np.asarray(x_phys, dtype=float))
        u = self._phys_to_linear_norm(x)
        if self.use_log_warp_additive:
            x0_safe = np.maximum(x[:, 0], 0.0)
            u[:, 0] = (np.log1p(x0_safe) - self._log_lo0) / self._log_span0
        return u

    @staticmethod
    def _normalize_strategy(strategy: str) -> str:
        s_low = (strategy or "balanced").strip().lower()
        if "fast" in s_low or "explor" in s_low or "ucb" in s_low or "thompson" in s_low:
            return "exploration"
        if "refin" in s_low or "exploit" in s_low or "greedy" in s_low:
            return "exploitation"
        return "balanced"

    # -----------------------------------------------------------------
    # Surrogate Fitting (.tell)
    # -----------------------------------------------------------------

    def _fit_single_objective_gp(
        self,
        spec: ObjectiveSpec,
        u_train: np.ndarray,
        y_trans: np.ndarray,
        censored_mask: np.ndarray,
        censor_bounds_trans: np.ndarray,
        seed: int = 42,
    ) -> _FittedObjectiveGP:
        """Fit an independent ARD Matérn-5/2 GP with optional damped Tobit-EM right-censoring."""
        return fit_single_objective_gp(
            spec,
            u_train,
            y_trans,
            censored_mask,
            censor_bounds_trans,
            kernel_factory=self.kernel_factory,
            dim=self.dim,
            n_restarts_optimizer=self.n_restarts_optimizer,
            tobit_max_iter=self.tobit_max_iter,
            tobit_damping=self.tobit_damping,
            seed=seed,
        )

    def _extract_objective_training_data(
        self,
        spec: ObjectiveSpec,
        viable_obs: Sequence[OptimizationObservation],
    ) -> Tuple[List[np.ndarray], List[float], List[bool], List[float]]:
        """Collect finite transformed targets and censoring bounds for one objective."""
        u_rows: List[np.ndarray] = []
        y_vals: List[float] = []
        c_flags: List[bool] = []
        c_bounds: List[float] = []
        for obs in viable_obs:
            t_val = spec.extract_transformed(obs)
            if t_val is None or not math.isfinite(t_val):
                continue
            u_rows.append(self._obs_to_phys_vector(obs))
            y_vals.append(t_val)
            is_c = bool(spec.right_censored_capable and obs.is_censored)
            c_flags.append(is_c)
            if is_c:
                raw_c = (
                    float(obs.censor_bound_hours)
                    if obs.censor_bound_hours is not None
                    else float(spec.extract_raw(obs) or 0.0)
                )
                c_bounds.append(spec.apply_transform(raw_c))
            else:
                c_bounds.append(t_val)
        return u_rows, y_vals, c_flags, c_bounds

    @staticmethod
    def _localized_objective_label(spec: ObjectiveSpec, lang: str) -> str:
        if (lang or "en").strip().lower() == "en" or spec.transform != "identity":
            return spec.label
        key = f"fig_bo_obj_{spec.name}"
        translated = get_text(key, lang=lang)
        return translated if translated != key else spec.label

    @classmethod
    def _format_candidate_rationale(
        cls,
        *,
        specs: Sequence[ObjectiveSpec],
        pred_means: Dict[str, float],
        pred_stds: Dict[str, float],
        acq_name: str,
        strategy_mode: str,
        p_viab_final: float,
        lang: str,
    ) -> str:
        pred_summary = ", ".join(
            f"{cls._localized_objective_label(spec, lang)}={pred_means[spec.name]:.2f}±{pred_stds[spec.name]:.2f}"
            for spec in specs
        )
        strategy_key = f"bo_strategy_mode_{strategy_mode}"
        strategy_disp = get_text(strategy_key, lang=lang)
        if strategy_disp == strategy_key:
            strategy_disp = strategy_mode
        return get_text(
            "bo_rationale_fitted",
            lang=lang,
            acq_name=acq_name,
            strategy=strategy_disp,
            pred_summary=pred_summary,
            p_viable=p_viab_final,
        )

    def tell(
        self,
        observations: Sequence[OptimizationObservation],
        *,
        seed: int = 42,
        lang: str = "en",
    ) -> BayesianOptimizationEngine:
        """
        Ingest observed evaluations and fit:
        1. Independent ARD Matérn-5/2 GPs per active objective (viable observations only,
           strictly skipping `None` masked overpotentials from Cycle-1 shorts).
        2. Companion Matérn-5/2 `GaussianProcessClassifier` viability gate P(viable | x).
        3. Damped Tobit-EM right-censoring updates for `is_censored=True` survivors.
        """
        t0 = time.perf_counter()
        self._observations = list(observations)
        self._fitted_gps = {}
        self._active_objective_specs = []
        self._viability_clf = None
        self._viability_fast_cache = None
        self._viability_default_prob = 1.0
        self._total_tobit_iters = 0
        self._last_fit_warnings = []

        evaluated = [o for o in self._observations if o.status != "pending_cycling"]
        viable_obs = [o for o in evaluated if o.is_viable]
        min_viable_needed = max(3, self.dim + 1)
        self._is_cold_start = len(viable_obs) < min_viable_needed

        if evaluated:
            y_viab = np.array([1 if o.is_viable else 0 for o in evaluated], dtype=int)
            x_all = np.vstack([self._obs_to_phys_vector(o) for o in evaluated])
            u_all = self._phys_to_gp_space(x_all)
            self._viability_clf, self._viability_fast_cache, self._viability_default_prob = (
                fit_viability_classifier(u_all, y_viab, dim=self.dim, seed=seed)
            )

        if not self._is_cold_start:
            for idx, spec in enumerate(self.objectives):
                u_rows, y_vals, c_flags, c_bounds = self._extract_objective_training_data(spec, viable_obs)
                if len(y_vals) < min_viable_needed:
                    self._last_fit_warnings.append(
                        get_text(
                            "bo_warn_objective_excluded",
                            lang=lang,
                            name=spec.name,
                            count=len(y_vals),
                            needed=min_viable_needed,
                        )
                    )
                    continue
                u_mat = self._phys_to_gp_space(np.vstack(u_rows))
                fitted = self._fit_single_objective_gp(
                    spec=spec,
                    u_train=u_mat,
                    y_trans=np.asarray(y_vals, dtype=float),
                    censored_mask=np.asarray(c_flags, dtype=bool),
                    censor_bounds_trans=np.asarray(c_bounds, dtype=float),
                    seed=seed + 17 * idx,
                )
                self._fitted_gps[spec.name] = fitted
                self._active_objective_specs.append(spec)
                self._total_tobit_iters += fitted.tobit_iters

            if not self._active_objective_specs:
                self._is_cold_start = True

        self._last_fit_time_ms = (time.perf_counter() - t0) * 1000.0
        return self

    # -----------------------------------------------------------------
    # Posterior & Acquisition Evaluation
    # -----------------------------------------------------------------

    def predict_viability(self, x_phys: np.ndarray) -> np.ndarray:
        """Predict P(viable | x) for physical coordinates `(N, d)`."""
        x = np.atleast_2d(np.asarray(x_phys, dtype=float))
        if self._viability_clf is None:
            return np.full(len(x), self._viability_default_prob, dtype=float)
        u = self._phys_to_gp_space(x)
        return predict_viability_from_gp_space(
            u,
            self._viability_clf,
            self._viability_fast_cache,
            self._viability_default_prob,
        )

    def _predict_surrogates(
        self,
        x_phys: np.ndarray,
        gps: Dict[str, _FittedObjectiveGP],
        specs: Sequence[ObjectiveSpec],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate active GPs on physical points `(N, d)`."""
        u = self._phys_to_gp_space(x_phys)
        n = len(u)
        m = len(specs)
        mu_max_std = np.empty((n, m), dtype=float)
        sig_std = np.empty((n, m), dtype=float)
        mu_trans = np.empty((n, m), dtype=float)
        sig_trans = np.empty((n, m), dtype=float)

        for j, spec in enumerate(specs):
            fgp = gps[spec.name]
            mn, sn = fgp.predict_max_standardized(u)
            mt, st = fgp.predict_transformed(u)
            mu_max_std[:, j] = mn
            sig_std[:, j] = sn
            mu_trans[:, j] = mt
            sig_trans[:, j] = st
        return mu_max_std, sig_std, mu_trans, sig_trans

    def _build_joint_standardized_pareto(
        self,
        gps: Dict[str, _FittedObjectiveGP],
        specs: Sequence[ObjectiveSpec],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return build_joint_standardized_pareto(self._observations, self._fitted_gps, gps, specs)

    def _compute_physical_pareto_hypervolume(self) -> Optional[float]:
        """Compute canonical monotonically consistent clamped Pareto hypervolume on viable observations."""
        if not self._active_objective_specs:
            return None
        from orchestration.scoring import compute_observations_hypervolume

        return compute_observations_hypervolume(
            self._observations,
            objectives=self._active_objective_specs,
            ndigits=6,
            empty_value=0.0,
        )

    def _compute_best_viable_score(self) -> Optional[float]:
        """Return best canonical scalar performance merit across viable observations."""
        viable_obs = [o for o in self._observations if o.status != "pending_cycling" and o.is_viable]
        if not viable_obs:
            return None

        from orchestration.scoring import score_observation

        scores: List[float] = []
        for o in viable_obs:
            sc = score_observation(o, specs=self._active_objective_specs)
            if sc is not None and math.isfinite(sc):
                scores.append(sc)
        return round(max(scores), 4) if scores else None

    def _evaluate_acquisition(
        self,
        x_phys: np.ndarray,
        strategy_mode: str,
        gps: Dict[str, _FittedObjectiveGP],
        specs: Sequence[ObjectiveSpec],
        pareto_front_std: np.ndarray,
        ref_std: np.ndarray,
        ideal_std: np.ndarray,
        cheb_weight: np.ndarray,
        qmc_z: np.ndarray,
        ucb_baseline: Optional[float] = None,
        p_viab_override: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """Evaluate feasibility-weighted acquisition value for physical points `(N, d)`."""
        mu_std, sig_std, _, _ = self._predict_surrogates(x_phys, gps, specs)
        p_viab = p_viab_override if p_viab_override is not None else self.predict_viability(x_phys)
        return evaluate_acquisition_from_posterior(
            mu_std,
            sig_std,
            p_viab,
            strategy_mode=strategy_mode,
            pareto_front_std=pareto_front_std,
            ref_std=ref_std,
            ideal_std=ideal_std,
            cheb_weight=cheb_weight,
            qmc_z=qmc_z,
            ucb_baseline=ucb_baseline,
        )

    # -----------------------------------------------------------------
    # Constrained SLSQP Geometry & Pool Helpers
    # -----------------------------------------------------------------

    def _build_slsqp_bounds_and_constraints(
        self,
        start_x_phys: np.ndarray,
    ) -> Tuple[List[Tuple[float, float]], List[LinearConstraint]]:
        """Delegate normalized SLSQP bounds and linear stock constraints to `core.formulation_utils`."""
        return build_linear_stock_constraint(
            self.constraints,
            self._phys_lows,
            self._phys_highs,
            start_x_phys=start_x_phys,
        )

    def _build_feasible_pool(self, seed: int) -> Tuple[np.ndarray, float]:
        """Build dense polytope-feasible Sobol grid + exact polytope vertices, and estimate feasible fraction."""
        rng = np.random.default_rng(seed)
        u_probe = rng.random((1024, self.dim))
        box_probe = self._phys_lows[None, :] + u_probe * (self._phys_highs - self._phys_lows)[None, :]
        feasible_fraction = float(np.mean(is_points_feasible_batch(box_probe, self.constraints)))

        pool = sample_feasible_candidates(
            constraints=self.constraints,
            n_samples=self.grid_candidates,
            method="sobol",
            seed=seed,
        )
        verts = compute_polytope_vertices(self.constraints)
        if len(verts) > 0:
            pool = np.vstack([pool, verts])

        feas = is_points_feasible_batch(pool, self.constraints)
        pool = pool[feas]
        if len(pool) == 0:
            raise ValueError(
                "No feasible formulation points exist under the provided FormulationConstraints."
            )
        return pool, round(feasible_fraction, 4)

    def _filter_by_distance(
        self,
        pool_z: np.ndarray,
        excluded_z: np.ndarray,
        min_dist_norm: float,
    ) -> Tuple[np.ndarray, float]:
        """Return boolean mask of pool points separated by >= effective_dist from excluded_z."""
        if len(excluded_z) == 0 or min_dist_norm <= 0.0:
            return np.ones(len(pool_z), dtype=bool), float(min_dist_norm)

        min_dists = np.min(cdist(pool_z, excluded_z, metric="euclidean"), axis=1)

        eff = float(min_dist_norm)
        for factor in (1.0, 0.5, 0.25, 0.1, 0.02, 1e-4):
            cand_dist = eff * factor
            mask = min_dists >= cand_dist
            if np.any(mask):
                return np.asarray(mask, dtype=bool), cand_dist

        best_idx = int(np.argmax(min_dists))
        mask = np.zeros(len(pool_z), dtype=bool)
        mask[best_idx] = True
        return mask, 0.0

    # -----------------------------------------------------------------
    # Candidate Proposal Helpers & .ask()
    # -----------------------------------------------------------------

    def _pack_phys_vector(self, add_r: float, salt_r: float, temp_r: Optional[float]) -> np.ndarray:
        if self.dim == 3:
            return np.array([add_r, salt_r, float(temp_r) if temp_r is not None else 25.0], dtype=float)
        return np.array([add_r, salt_r], dtype=float)

    def _ask_cold_start(
        self,
        *,
        batch_size: int,
        strategy_mode: str,
        pool_phys: np.ndarray,
        pool_z: np.ndarray,
        excluded_list: List[np.ndarray],
        min_dist_norm: float,
        start_sample_index: int,
        iteration_round: int,
        evaluated: Sequence[OptimizationObservation],
        viable_obs: Sequence[OptimizationObservation],
        failed_obs: Sequence[OptimizationObservation],
        censored_obs: Sequence[OptimizationObservation],
        feasible_fraction: float,
        t0: float,
        lang: str = "en",
    ) -> Tuple[List[FormulationPoint], BODiagnostics]:
        chosen_points: List[FormulationPoint] = []
        suggestions: List[BOCandidateSuggestion] = []
        p_viab_pool = self.predict_viability(pool_phys)

        for b in range(batch_size):
            excl_arr = np.vstack(excluded_list) if excluded_list else np.zeros((0, self.dim))
            valid_mask, _ = self._filter_by_distance(pool_z, excl_arr, min_dist_norm)
            valid_indices = np.where(valid_mask)[0]

            if len(excl_arr) > 0:
                min_d = np.min(cdist(pool_z[valid_indices], excl_arr, metric="euclidean"), axis=1)
                pick_idx = int(valid_indices[int(np.argmax(min_d * p_viab_pool[valid_indices]))])
            else:
                pick_idx = int(valid_indices[0])

            add_r, salt_r, temp_r = _round_point_preserving_feasibility(pool_phys[pick_idx], self.constraints)
            sample_id = f"S{start_sample_index + b:02d}"
            chosen_points.append(
                FormulationPoint(
                    sample_id=sample_id,
                    additive_conc_mM=add_r,
                    salt_conc_M=salt_r,
                    temperature_C=temp_r,
                    point_type="sobol_cold_start",
                )
            )
            pt_vec = self._pack_phys_vector(add_r, salt_r, temp_r)
            excluded_list.append(self._phys_to_linear_norm(pt_vec)[0])
            pv = float(self.predict_viability(pt_vec)[0])
            suggestions.append(
                BOCandidateSuggestion(
                    sample_id=sample_id,
                    additive_conc_mM=add_r,
                    salt_conc_M=salt_r,
                    temperature_C=temp_r,
                    predicted_means={},
                    predicted_stds={},
                    viability_probability=round(pv, 4),
                    acquisition_value=0.0,
                    acquisition_name="sobol_cold_start",
                    point_type="sobol_cold_start",
                    is_feasible=is_point_feasible(add_r, salt_r, self.constraints, temperature_C=temp_r),
                    rationale=get_text(
                        "bo_rationale_cold_start",
                        lang=lang,
                        viable=len(viable_obs),
                        needed=max(3, self.dim + 1),
                    ),
                )
            )

        solve_ms = round((time.perf_counter() - t0) * 1000.0 + self._last_fit_time_ms, 2)
        diag = BODiagnostics(
            iteration_round=iteration_round,
            strategy=strategy_mode,
            acquisition_function="sobol_cold_start",
            backend="sklearn_gp",
            is_cold_start=True,
            n_observations_total=len(evaluated),
            n_observations_viable=len(viable_obs),
            n_observations_failed=len(failed_obs),
            n_observations_censored=len(censored_obs),
            active_objectives=[s.name for s in self.objectives],
            objective_directions={s.name: s.direction for s in self.objectives},
            viability_classifier_active=self._viability_clf is not None,
            tobit_em_iterations=self._total_tobit_iters,
            pareto_hypervolume=None,
            best_viable_score=self._compute_best_viable_score(),
            solve_time_ms=solve_ms,
            feasible_fraction=feasible_fraction,
            candidates=suggestions,
            warnings=list(self._last_fit_warnings),
        )
        return chosen_points, diag

    def _select_slsqp_starts(
        self,
        cand_pool_phys: np.ndarray,
        order_desc: np.ndarray,
        n_slsqp: int,
    ) -> List[np.ndarray]:
        """Choose up to `n_slsqp` well-separated top-acquisition grid points as SLSQP restarts."""
        if n_slsqp <= 0:
            return []
        starts: List[np.ndarray] = []
        starts_z: List[np.ndarray] = []
        for idx_cand in order_desc[: min(64, len(order_desc))]:
            pt = cand_pool_phys[int(idx_cand)]
            z_cand = self._phys_to_linear_norm(pt)[0]
            if not starts_z or all(float(np.linalg.norm(z_cand - sz)) > 0.08 for sz in starts_z):
                starts.append(pt.copy())
                starts_z.append(z_cand)
                if len(starts) >= n_slsqp:
                    break
        return starts

    def _polish_with_slsqp(
        self,
        slsqp_starts: Sequence[np.ndarray],
        best_x: np.ndarray,
        best_acq: float,
        neg_acq_z: Callable[[np.ndarray], float],
        excl_arr: np.ndarray,
        eff_dist: float,
    ) -> Tuple[np.ndarray, float]:
        """Run multi-start constrained SLSQP polish, returning the best feasible non-duplicate point."""
        for start_x in slsqp_starts:
            z0 = np.clip(self._phys_to_linear_norm(start_x)[0], 0.0, 1.0)
            slsqp_bounds, lin_cons = self._build_slsqp_bounds_and_constraints(start_x)
            z0 = np.array(
                [min(max(float(z0[j]), slsqp_bounds[j][0]), slsqp_bounds[j][1]) for j in range(self.dim)],
                dtype=float,
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = minimize(
                        neg_acq_z,
                        z0,
                        method="SLSQP",
                        bounds=slsqp_bounds,
                        constraints=lin_cons,
                        options={"maxiter": 12, "ftol": 1e-3},
                    )
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                logger.debug("SLSQP polish skipped at start %s: %s", start_x, exc)
                continue

            if res.x is None or not np.all(np.isfinite(res.x)):
                continue
            x_opt = self._linear_norm_to_phys(res.x)[0]
            temp_opt = float(x_opt[2]) if self.dim == 3 else None
            if not is_point_feasible(float(x_opt[0]), float(x_opt[1]), self.constraints, temperature_C=temp_opt):
                continue
            z_opt = self._phys_to_linear_norm(x_opt)[0]
            far_enough = (
                len(excl_arr) == 0
                or float(np.min(cdist(excl_arr, z_opt[None, :], metric="euclidean"))) >= eff_dist
            )
            if far_enough:
                val_opt = -neg_acq_z(z_opt)
                if val_opt > best_acq:
                    best_acq = val_opt
                    best_x = x_opt.copy()
        return best_x, best_acq

    def _finalize_candidate_point(
        self,
        best_x: np.ndarray,
        fallback_x: np.ndarray,
        excl_arr: np.ndarray,
        eff_dist: float,
    ) -> Tuple[float, float, Optional[float], np.ndarray, np.ndarray]:
        """Apply boundary-preserving rounding and fall back to the top grid point if rounding collides."""
        add_r, salt_r, temp_r = _round_point_preserving_feasibility(best_x, self.constraints)
        final_vec = self._pack_phys_vector(add_r, salt_r, temp_r)
        final_z = self._phys_to_linear_norm(final_vec)[0]

        too_close = (
            len(excl_arr) > 0
            and eff_dist > 0.0
            and float(np.min(cdist(excl_arr, final_z[None, :], metric="euclidean"))) < 0.5 * eff_dist
        )
        if not is_point_feasible(add_r, salt_r, self.constraints, temperature_C=temp_r) or too_close:
            add_r, salt_r, temp_r = _round_point_preserving_feasibility(fallback_x, self.constraints)
            final_vec = self._pack_phys_vector(add_r, salt_r, temp_r)
            final_z = self._phys_to_linear_norm(final_vec)[0]
        return add_r, salt_r, temp_r, final_vec, final_z

    def _apply_kriging_believer_update(
        self,
        working_gps: Dict[str, _FittedObjectiveGP],
        specs: Sequence[ObjectiveSpec],
        final_vec: np.ndarray,
    ) -> Dict[str, _FittedObjectiveGP]:
        """Append posterior-mean fantasy observation for parallel Kriging Believer batch selection."""
        u_final = self._phys_to_gp_space(final_vec)
        next_gps: Dict[str, _FittedObjectiveGP] = {}
        for spec in specs:
            fgp = working_gps[spec.name]
            mu_n_fant, _ = fgp._predict_norm(u_final)
            next_gps[spec.name] = fgp.clone_with_fantasy(
                u_new=u_final[0],
                y_new_norm=float(mu_n_fant[0]),
            )
        return next_gps

    def _assemble_diagnostics(
        self,
        *,
        specs: Sequence[ObjectiveSpec],
        iteration_round: int,
        strategy_mode: str,
        acq_name: str,
        evaluated: Sequence[OptimizationObservation],
        viable_obs: Sequence[OptimizationObservation],
        failed_obs: Sequence[OptimizationObservation],
        censored_obs: Sequence[OptimizationObservation],
        feasible_fraction: float,
        suggestions: List[BOCandidateSuggestion],
        t0: float,
    ) -> BODiagnostics:
        gp_lengthscales: Dict[str, List[float]] = {}
        gp_noise_levels: Dict[str, float] = {}
        gp_lml: Dict[str, float] = {}
        for spec in specs:
            fgp = self._fitted_gps[spec.name]
            gp_lengthscales[spec.name] = _extract_kernel_lengthscales(fgp.gp.kernel_)
            nl = _extract_kernel_noise(fgp.gp.kernel_)
            gp_noise_levels[spec.name] = round(nl if nl is not None else float(np.mean(fgp.alpha_vec)), 6)
            lml = float(getattr(fgp.gp, "log_marginal_likelihood_value_", 0.0))
            if math.isfinite(lml):
                gp_lml[spec.name] = round(lml, 4)

        solve_ms = round((time.perf_counter() - t0) * 1000.0 + self._last_fit_time_ms, 2)
        return BODiagnostics(
            iteration_round=iteration_round,
            strategy=strategy_mode,
            acquisition_function=acq_name,
            backend="sklearn_gp",
            is_cold_start=False,
            n_observations_total=len(evaluated),
            n_observations_viable=len(viable_obs),
            n_observations_failed=len(failed_obs),
            n_observations_censored=len(censored_obs),
            active_objectives=[s.name for s in specs],
            objective_directions={s.name: s.direction for s in specs},
            gp_lengthscales=gp_lengthscales,
            gp_noise_levels=gp_noise_levels,
            gp_log_marginal_likelihood=gp_lml,
            viability_classifier_active=self._viability_clf is not None,
            tobit_em_iterations=self._total_tobit_iters,
            pareto_hypervolume=self._compute_physical_pareto_hypervolume(),
            best_viable_score=self._compute_best_viable_score(),
            solve_time_ms=solve_ms,
            feasible_fraction=feasible_fraction,
            candidates=suggestions,
            warnings=list(self._last_fit_warnings),
        )

    def ask(
        self,
        batch_size: int = 3,
        strategy: str = "balanced",
        seed: int = 42,
        min_dist_norm: float = 0.03,
        *,
        iteration_round: int = 1,
        start_sample_index: Optional[int] = None,
        lang: str = "en",
    ) -> Tuple[List[FormulationPoint], BODiagnostics]:
        """
        Propose a physically feasible, non-duplicate batch of `batch_size` formulations
        and return `(List[FormulationPoint], BODiagnostics)`.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")

        t0 = time.perf_counter()
        strategy_mode = self._normalize_strategy(strategy)
        rng = np.random.default_rng(seed)

        evaluated = [o for o in self._observations if o.status != "pending_cycling"]
        viable_obs = [o for o in evaluated if o.is_viable]
        failed_obs = [o for o in evaluated if not o.is_viable]
        censored_obs = [o for o in viable_obs if o.is_censored]

        resolved_start_idx = len(self._observations) + 1 if start_sample_index is None else start_sample_index
        pool_phys, feasible_fraction = self._build_feasible_pool(seed=seed)
        pool_z = self._phys_to_linear_norm(pool_phys)
        excluded_list: List[np.ndarray] = [
            self._phys_to_linear_norm(self._obs_to_phys_vector(o))[0]
            for o in self._observations
        ]

        if self._is_cold_start or not self._active_objective_specs:
            return self._ask_cold_start(
                batch_size=batch_size,
                strategy_mode=strategy_mode,
                pool_phys=pool_phys,
                pool_z=pool_z,
                excluded_list=excluded_list,
                min_dist_norm=min_dist_norm,
                start_sample_index=resolved_start_idx,
                iteration_round=iteration_round,
                evaluated=evaluated,
                viable_obs=viable_obs,
                failed_obs=failed_obs,
                censored_obs=censored_obs,
                feasible_fraction=feasible_fraction,
                t0=t0,
                lang=lang,
            )

        specs = self._active_objective_specs
        m = len(specs)
        working_gps: Dict[str, _FittedObjectiveGP] = dict(self._fitted_gps)
        acq_name, point_type = resolve_acquisition_policy(strategy_mode, m)

        cheb_weights = _stratified_simplex_weights(m, batch_size, seed=seed + 101)
        qmc_z = rng.standard_normal(size=(24, m))
        n_slsqp = self.slsqp_restarts if batch_size <= 6 else (1 if batch_size <= 12 else 0)
        p_viab_pool = self.predict_viability(pool_phys)

        chosen_points: List[FormulationPoint] = []
        suggestions: List[BOCandidateSuggestion] = []

        for b in range(batch_size):
            excl_arr = np.vstack(excluded_list) if excluded_list else np.zeros((0, self.dim))
            valid_mask, eff_dist = self._filter_by_distance(pool_z, excl_arr, min_dist_norm)
            valid_indices = np.where(valid_mask)[0]
            cand_pool_phys = pool_phys[valid_indices]

            pf_std, ref_std, ideal_std = self._build_joint_standardized_pareto(working_gps, specs)
            w_b = cheb_weights[b]

            acq_grid, ucb_base = self._evaluate_acquisition(
                cand_pool_phys,
                strategy_mode=strategy_mode,
                gps=working_gps,
                specs=specs,
                pareto_front_std=pf_std,
                ref_std=ref_std,
                ideal_std=ideal_std,
                cheb_weight=w_b,
                qmc_z=qmc_z,
                ucb_baseline=None,
                p_viab_override=p_viab_pool[valid_indices],
            )

            order_desc = np.argsort(-acq_grid)
            top_grid_x = cand_pool_phys[int(order_desc[0])].copy()
            best_acq = float(acq_grid[int(order_desc[0])])

            def _neg_acq_z(z_vec: np.ndarray) -> float:
                x_p = self._linear_norm_to_phys(z_vec)
                val, _ = self._evaluate_acquisition(
                    x_p,
                    strategy_mode=strategy_mode,
                    gps=working_gps,
                    specs=specs,
                    pareto_front_std=pf_std,
                    ref_std=ref_std,
                    ideal_std=ideal_std,
                    cheb_weight=w_b,
                    qmc_z=qmc_z,
                    ucb_baseline=ucb_base,
                )
                v = float(val[0])
                return -v if math.isfinite(v) else 1e9

            slsqp_starts = self._select_slsqp_starts(cand_pool_phys, order_desc, n_slsqp)
            best_x, _ = self._polish_with_slsqp(
                slsqp_starts, top_grid_x, best_acq, _neg_acq_z, excl_arr, eff_dist
            )

            add_r, salt_r, temp_r, final_vec, final_z = self._finalize_candidate_point(
                best_x, top_grid_x, excl_arr, eff_dist
            )

            _, _, orig_mu_t, orig_sig_t = self._predict_surrogates(final_vec, self._fitted_gps, specs)
            p_viab_final = float(self.predict_viability(final_vec)[0])
            acq_final, _ = self._evaluate_acquisition(
                final_vec,
                strategy_mode=strategy_mode,
                gps=working_gps,
                specs=specs,
                pareto_front_std=pf_std,
                ref_std=ref_std,
                ideal_std=ideal_std,
                cheb_weight=w_b,
                qmc_z=qmc_z,
                ucb_baseline=ucb_base,
            )

            sample_id = f"S{resolved_start_idx + b:02d}"
            chosen_points.append(
                FormulationPoint(
                    sample_id=sample_id,
                    additive_conc_mM=add_r,
                    salt_conc_M=salt_r,
                    temperature_C=temp_r,
                    point_type=point_type,
                )
            )
            pred_means = {specs[j].name: round(float(orig_mu_t[0, j]), 4) for j in range(m)}
            pred_stds = {specs[j].name: round(float(orig_sig_t[0, j]), 4) for j in range(m)}
            rationale_str = self._format_candidate_rationale(
                specs=specs,
                pred_means=pred_means,
                pred_stds=pred_stds,
                acq_name=acq_name,
                strategy_mode=strategy_mode,
                p_viab_final=p_viab_final,
                lang=lang,
            )
            suggestions.append(
                BOCandidateSuggestion(
                    sample_id=sample_id,
                    additive_conc_mM=add_r,
                    salt_conc_M=salt_r,
                    temperature_C=temp_r,
                    predicted_means=pred_means,
                    predicted_stds=pred_stds,
                    viability_probability=round(p_viab_final, 4),
                    acquisition_value=round(float(acq_final[0]), 6),
                    acquisition_name=acq_name,
                    point_type=point_type,
                    is_feasible=is_point_feasible(add_r, salt_r, self.constraints, temperature_C=temp_r),
                    rationale=rationale_str,
                )
            )
            excluded_list.append(final_z)

            if b + 1 < batch_size:
                working_gps = self._apply_kriging_believer_update(working_gps, specs, final_vec)

        diagnostics = self._assemble_diagnostics(
            specs=specs,
            iteration_round=iteration_round,
            strategy_mode=strategy_mode,
            acq_name=acq_name,
            evaluated=evaluated,
            viable_obs=viable_obs,
            failed_obs=failed_obs,
            censored_obs=censored_obs,
            feasible_fraction=feasible_fraction,
            suggestions=suggestions,
            t0=t0,
        )
        return chosen_points, diagnostics

    # -----------------------------------------------------------------
    # 2D Surface Prediction for Plotly Contour Overlays (.predict_surface)
    # -----------------------------------------------------------------

    def predict_surface(
        self,
        grid_size: int = 45,
        strategy: str = "balanced",
        temperature_C: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate GP posterior means, uncertainties, viability probability, acquisition surface,
        and physical feasibility mask on a 2D `(additive_conc_mM, salt_conc_M)` grid.
        """
        g = max(5, int(grid_size))
        strategy_mode = self._normalize_strategy(strategy)

        add_grid = np.linspace(float(self._phys_lows[0]), float(self._phys_highs[0]), g)
        salt_grid = np.linspace(float(self._phys_lows[1]), float(self._phys_highs[1]), g)
        aa, ss = np.meshgrid(add_grid, salt_grid, indexing="xy")

        slice_temp: Optional[float] = None
        if self.dim == 3:
            slice_temp = (
                float(temperature_C)
                if temperature_C is not None
                else 0.5 * float(self._phys_lows[2] + self._phys_highs[2])
            )
            pts = np.column_stack([aa.ravel(), ss.ravel(), np.full(g * g, slice_temp, dtype=float)])
        else:
            pts = np.column_stack([aa.ravel(), ss.ravel()])

        feas_flat = is_points_feasible_batch(pts, self.constraints)
        p_viab_flat = self.predict_viability(pts)

        mu_dict: Dict[str, np.ndarray] = {}
        sigma_dict: Dict[str, np.ndarray] = {}

        if not self._is_cold_start and self._active_objective_specs:
            specs = self._active_objective_specs
            _, _, mu_t, sig_t = self._predict_surrogates(pts, self._fitted_gps, specs)
            for j, spec in enumerate(specs):
                mu_dict[spec.name] = mu_t[:, j].reshape(g, g)
                sigma_dict[spec.name] = sig_t[:, j].reshape(g, g)

            pf_std, ref_std, ideal_std = self._build_joint_standardized_pareto(self._fitted_gps, specs)
            w_center = _stratified_simplex_weights(len(specs), 1, seed=0)[0]
            qmc_z = np.random.default_rng(0).standard_normal(size=(16, len(specs)))
            acq_flat, _ = self._evaluate_acquisition(
                pts,
                strategy_mode=strategy_mode,
                gps=self._fitted_gps,
                specs=specs,
                pareto_front_std=pf_std,
                ref_std=ref_std,
                ideal_std=ideal_std,
                cheb_weight=w_center,
                qmc_z=qmc_z,
                ucb_baseline=None,
            )
            acq_flat = np.where(feas_flat, acq_flat, 0.0)
        else:
            acq_flat = np.where(feas_flat, p_viab_flat, 0.0)

        return {
            "additive_grid_mM": add_grid,
            "salt_grid_M": salt_grid,
            "temperature_C": slice_temp,
            "feasible_mask": feas_flat.reshape(g, g),
            "mu": mu_dict,
            "sigma": sigma_dict,
            "p_viable": p_viab_flat.reshape(g, g),
            "acquisition": acq_flat.reshape(g, g),
            "is_fitted": bool(not self._is_cold_start and len(self._active_objective_specs) > 0),
            "active_objectives": [s.name for s in self._active_objective_specs],
            "objective_directions": {s.name: s.direction for s in self._active_objective_specs},
            "strategy": strategy_mode,
        }
