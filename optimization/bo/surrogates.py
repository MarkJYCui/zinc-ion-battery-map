"""Gaussian Process surrogates, damped Tobit-EM right-censoring, and viability GP classifier."""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Kernel, Matern

from optimization.bo.math_primitives import (
    _GH_W,
    _GH_X,
    _extract_kernel_noise,
    _extract_matern52_params,
    _inverse_mills_upper_tail,
    _matern52_cross_kernel,
)
from optimization.bo.objectives import ObjectiveSpec


class _FittedObjectiveGP:
    """Internal standardized GaussianProcessRegressor wrapper for a single objective."""

    def __init__(
        self,
        spec: ObjectiveSpec,
        gp: GaussianProcessRegressor,
        u_train: np.ndarray,
        y_raw_trans: np.ndarray,
        y_imputed_trans: np.ndarray,
        y_mean: float,
        y_std: float,
        alpha_vec: np.ndarray,
        is_censored_mask: np.ndarray,
        tobit_iters: int = 0,
    ) -> None:
        self.spec = spec
        self.gp = gp
        self.u_train = u_train
        self.y_raw_trans = y_raw_trans
        self.y_imputed_trans = y_imputed_trans
        self.y_mean = y_mean
        self.y_std = y_std
        self.alpha_vec = alpha_vec
        self.is_censored_mask = is_censored_mask
        self.tobit_iters = tobit_iters

        self._fast_params = _extract_matern52_params(gp.kernel_)
        self._L: Optional[np.ndarray] = getattr(gp, "L_", None)
        self._alpha_dual: Optional[np.ndarray] = (
            np.asarray(gp.alpha_, dtype=float).ravel() if hasattr(gp, "alpha_") else None
        )

    def _predict_norm(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict standardized latent mean and epistemic std Var(f(x) | D) (excluding WhiteKernel floor)."""
        if self._fast_params is not None and self._L is not None and self._alpha_dual is not None:
            c_val, ls, _ = self._fast_params
            k_trans = _matern52_cross_kernel(u, self.u_train, c_val, ls)
            mu_n = k_trans @ self._alpha_dual
            v = solve_triangular(self._L, k_trans.T, lower=True, check_finite=False)
            var_n = c_val - np.einsum("ij,ij->j", v, v)
            std_n = np.sqrt(np.maximum(var_n, 0.0))
            return np.asarray(mu_n, dtype=float), np.asarray(std_n, dtype=float)
        mu_n, obs_std_n = self.gp.predict(u, return_std=True)
        noise_lvl = _extract_kernel_noise(self.gp.kernel_) or 0.0
        epistemic_std = np.sqrt(np.maximum(obs_std_n ** 2 - noise_lvl, 0.0))
        return np.asarray(mu_n, dtype=float), np.asarray(epistemic_std, dtype=float)

    def predict_transformed(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict mean and std in the objective's natural transformed space."""
        mu_n, std_n = self._predict_norm(u)
        mu_t = self.y_mean + self.y_std * mu_n
        std_t = np.maximum(self.y_std * std_n, 1e-9)
        return np.asarray(mu_t, dtype=float), np.asarray(std_t, dtype=float)

    def predict_max_standardized(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict mean and std in standardized maximization orientation."""
        mu_n, std_n = self._predict_norm(u)
        return np.asarray(self.spec.sign * mu_n, dtype=float), np.asarray(np.maximum(std_n, 1e-9), dtype=float)

    def clone_with_fantasy(
        self,
        u_new: np.ndarray,
        y_new_norm: float,
        fantasy_alpha: float = 1e-4,
    ) -> _FittedObjectiveGP:
        """Fast O(n^3) Kriging Believer fantasy refit holding learned hyperparameters fixed."""
        u_aug = np.vstack([self.u_train, np.atleast_2d(u_new)])
        y_curr_norm = (self.y_imputed_trans - self.y_mean) / self.y_std
        y_aug_norm = np.concatenate([y_curr_norm, [float(y_new_norm)]])
        alpha_aug = np.concatenate([self.alpha_vec, [float(fantasy_alpha)]])
        y_new_trans = self.y_mean + self.y_std * float(y_new_norm)

        if self._fast_params is not None:
            c_val, ls, white_noise = self._fast_params
            k_aug = _matern52_cross_kernel(u_aug, u_aug, c_val, ls)
            k_aug[np.diag_indices_from(k_aug)] += white_noise + alpha_aug
            try:
                l_aug = np.linalg.cholesky(k_aug + 1e-10 * np.eye(len(u_aug)))
                tmp = solve_triangular(l_aug, y_aug_norm, lower=True, check_finite=False)
                alpha_dual_aug = solve_triangular(l_aug.T, tmp, lower=False, check_finite=False)
                clone = _FittedObjectiveGP(
                    spec=self.spec,
                    gp=self.gp,
                    u_train=u_aug,
                    y_raw_trans=np.concatenate([self.y_raw_trans, [y_new_trans]]),
                    y_imputed_trans=np.concatenate([self.y_imputed_trans, [y_new_trans]]),
                    y_mean=self.y_mean,
                    y_std=self.y_std,
                    alpha_vec=alpha_aug,
                    is_censored_mask=np.concatenate([self.is_censored_mask, [False]]),
                    tobit_iters=self.tobit_iters,
                )
                clone._fast_params = self._fast_params
                clone._L = l_aug
                clone._alpha_dual = np.asarray(alpha_dual_aug, dtype=float)
                return clone
            except np.linalg.LinAlgError:
                pass

        gp_fantasy = GaussianProcessRegressor(
            kernel=self.gp.kernel_,
            optimizer=None,
            alpha=alpha_aug,
            normalize_y=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp_fantasy.fit(u_aug, y_aug_norm)

        return _FittedObjectiveGP(
            spec=self.spec,
            gp=gp_fantasy,
            u_train=u_aug,
            y_raw_trans=np.concatenate([self.y_raw_trans, [y_new_trans]]),
            y_imputed_trans=np.concatenate([self.y_imputed_trans, [y_new_trans]]),
            y_mean=self.y_mean,
            y_std=self.y_std,
            alpha_vec=alpha_aug,
            is_censored_mask=np.concatenate([self.is_censored_mask, [False]]),
            tobit_iters=self.tobit_iters,
        )


def _compute_target_normalization(
    y_trans: np.ndarray,
    censored_mask: np.ndarray,
    censor_bounds_trans: np.ndarray,
    *,
    has_censored: bool,
    all_censored: bool,
) -> Tuple[float, float, float]:
    """Compute stable `(y_mean, y_std, scale_ref)` even when all observations are right-censored."""
    y_raw_mean = float(np.mean(y_trans))
    y_raw_std = float(np.std(y_trans))
    if all_censored:
        max_c = float(np.max(censor_bounds_trans))
        scale_ref = max(0.20 * abs(max_c), 1.0)
        return y_raw_mean, max(y_raw_std, scale_ref), scale_ref

    uncens_vals = y_trans[~censored_mask] if has_censored else y_trans
    scale_ref = max(y_raw_std, float(np.std(uncens_vals)) if len(uncens_vals) > 1 else 0.0)
    if scale_ref < 1e-6:
        scale_ref = max(0.15 * abs(y_raw_mean), 1.0)
    y_std = y_raw_std if y_raw_std > 1e-6 else scale_ref
    return y_raw_mean, y_std, scale_ref


def _compute_loo_predictions(
    k_base: np.ndarray,
    alpha_vec: np.ndarray,
    y_norm: np.ndarray,
    fixed_kernel: Kernel,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact O(n^3) leave-one-out GP mean and variance from a single Cholesky factorization."""
    n = len(y_norm)
    k_mat = k_base.copy()
    k_mat[np.diag_indices_from(k_mat)] += alpha_vec
    try:
        chol = np.linalg.cholesky(k_mat + 1e-9 * np.eye(n))
        l_inv = solve_triangular(chol, np.eye(n), lower=True, check_finite=False)
        k_inv = l_inv.T @ l_inv
        diag_kinv = np.maximum(np.diag(k_inv), 1e-9)
        alpha_dual = k_inv @ y_norm
        mu_loo_norm = y_norm - alpha_dual / diag_kinv
        var_loo_norm = np.maximum(1.0 / diag_kinv, 1e-4)
        return np.asarray(mu_loo_norm, dtype=float), np.asarray(var_loo_norm, dtype=float)
    except np.linalg.LinAlgError:
        noise_lvl = _extract_kernel_noise(fixed_kernel) or 0.05
        return np.zeros(n, dtype=float), np.full(n, max(noise_lvl, 0.1), dtype=float)


def _run_tobit_em_imputation(
    u_train: np.ndarray,
    y_trans: np.ndarray,
    censored_mask: np.ndarray,
    censor_bounds_trans: np.ndarray,
    *,
    y_mean: float,
    y_std: float,
    scale_ref: float,
    all_censored: bool,
    kernel_factory: Callable[[int], Kernel],
    dim: int,
    tobit_max_iter: int,
    tobit_damping: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Kernel, int]:
    """Run damped Generalized Tobit-EM right-censoring imputation using exact LOO moments."""
    n = len(y_trans)
    y_imputed = y_trans.copy()
    alpha_vec = np.full(n, 1e-6, dtype=float)

    max_lift = (
        min(1.5 * scale_ref, 0.50 * max(float(np.max(censor_bounds_trans)), 1.0))
        if all_censored
        else 1.5 * scale_ref
    )
    c_idx = np.where(censored_mask)[0]

    init_lift = 0.25 * scale_ref if all_censored else 0.15 * scale_ref
    y_imputed[c_idx] = np.clip(
        censor_bounds_trans[c_idx] + init_lift,
        censor_bounds_trans[c_idx],
        censor_bounds_trans[c_idx] + max_lift,
    )
    alpha_vec[c_idx] = 0.25

    gp_init = GaussianProcessRegressor(
        kernel=kernel_factory(dim),
        alpha=alpha_vec,
        n_restarts_optimizer=0,
        normalize_y=False,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp_init.fit(u_train, (y_imputed - y_mean) / y_std)
    fixed_kernel: Kernel = gp_init.kernel_
    k_base = np.asarray(fixed_kernel(u_train), dtype=float)

    tobit_iters = 0
    for em_it in range(tobit_max_iter):
        tobit_iters = em_it + 1
        y_norm = (y_imputed - y_mean) / y_std
        mu_loo_norm, var_loo_norm = _compute_loo_predictions(k_base, alpha_vec, y_norm, fixed_kernel)

        mu_c = y_mean + y_std * mu_loo_norm[c_idx]
        s_c = np.maximum(y_std * np.sqrt(var_loo_norm[c_idx]), 0.05 * scale_ref)

        a_thresh = (censor_bounds_trans[c_idx] - mu_c) / s_c
        lam, delta = _inverse_mills_upper_tail(a_thresh)
        e_star = mu_c + s_c * lam
        var_star = (s_c ** 2) * delta

        e_bounded = np.clip(
            e_star,
            censor_bounds_trans[c_idx],
            censor_bounds_trans[c_idx] + max_lift,
        )

        y_prev = y_imputed[c_idx].copy()
        y_imputed[c_idx] = (1.0 - tobit_damping) * y_prev + tobit_damping * e_bounded
        alpha_vec[c_idx] = np.clip(var_star / (y_std ** 2), 0.08, 2.0)

        max_delta = float(np.max(np.abs(y_imputed[c_idx] - y_prev)))
        if max_delta < 1e-3 * scale_ref:
            break

    return y_imputed, alpha_vec, fixed_kernel, tobit_iters


def fit_single_objective_gp(
    spec: ObjectiveSpec,
    u_train: np.ndarray,
    y_trans: np.ndarray,
    censored_mask: np.ndarray,
    censor_bounds_trans: np.ndarray,
    *,
    kernel_factory: Callable[[int], Kernel],
    dim: int,
    n_restarts_optimizer: int,
    tobit_max_iter: int,
    tobit_damping: float,
    seed: int = 42,
) -> _FittedObjectiveGP:
    """Fit an independent ARD Matérn-5/2 GP with optional damped Tobit-EM right-censoring."""
    has_censored = bool(
        spec.right_censored_capable
        and spec.direction == "maximize"
        and np.any(censored_mask)
    )
    all_censored = bool(has_censored and np.all(censored_mask))

    y_mean, y_std, scale_ref = _compute_target_normalization(
        y_trans,
        censored_mask,
        censor_bounds_trans,
        has_censored=has_censored,
        all_censored=all_censored,
    )

    if has_censored:
        y_imputed, alpha_vec, final_kernel, tobit_iters = _run_tobit_em_imputation(
            u_train,
            y_trans,
            censored_mask,
            censor_bounds_trans,
            y_mean=y_mean,
            y_std=y_std,
            scale_ref=scale_ref,
            all_censored=all_censored,
            kernel_factory=kernel_factory,
            dim=dim,
            tobit_max_iter=tobit_max_iter,
            tobit_damping=tobit_damping,
            seed=seed,
        )
    else:
        y_imputed = y_trans.copy()
        alpha_vec = np.full(len(y_trans), 1e-6, dtype=float)
        final_kernel = kernel_factory(dim)
        tobit_iters = 0

    y_final_norm = (y_imputed - y_mean) / y_std
    gp_final = GaussianProcessRegressor(
        kernel=final_kernel,
        alpha=alpha_vec,
        n_restarts_optimizer=n_restarts_optimizer,
        normalize_y=False,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp_final.fit(u_train, y_final_norm)

    return _FittedObjectiveGP(
        spec=spec,
        gp=gp_final,
        u_train=u_train,
        y_raw_trans=y_trans.copy(),
        y_imputed_trans=y_imputed,
        y_mean=y_mean,
        y_std=y_std,
        alpha_vec=alpha_vec,
        is_censored_mask=censored_mask.copy(),
        tobit_iters=tobit_iters,
    )


def fit_viability_classifier(
    u_all: np.ndarray,
    y_viab: np.ndarray,
    *,
    dim: int,
    seed: int = 42,
) -> Tuple[Optional[GaussianProcessClassifier], Optional[Dict[str, Any]], float]:
    """Fit companion Matérn-5/2 GP viability classifier and extract fast Laplace cache."""
    if len(y_viab) == 0:
        return None, None, 1.0

    has_pos = bool(np.any(y_viab == 1))
    has_neg = bool(np.any(y_viab == 0))
    if not (has_pos and has_neg):
        return None, None, 1.0 if has_pos else 0.5

    viab_kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
        length_scale=np.full(dim, 0.5, dtype=float),
        length_scale_bounds=(0.08, 10.0),
        nu=2.5,
    )
    clf = GaussianProcessClassifier(
        kernel=viab_kernel,
        n_restarts_optimizer=0,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(u_all, y_viab)

    fast_cache: Optional[Dict[str, Any]] = None
    base_est = getattr(clf, "base_estimator_", None)
    if base_est is not None:
        k_params = _extract_matern52_params(base_est.kernel_)
        if k_params is not None and all(
            hasattr(base_est, attr) for attr in ("X_train_", "y_train_", "pi_", "W_sr_", "L_")
        ):
            fast_cache = {
                "c_val": k_params[0],
                "ls": k_params[1],
                "X_train": np.asarray(base_est.X_train_, dtype=float),
                "y_minus_pi": np.asarray(base_est.y_train_, dtype=float) - np.asarray(base_est.pi_, dtype=float),
                "W_sr": np.asarray(base_est.W_sr_, dtype=float),
                "L": np.asarray(base_est.L_, dtype=float),
            }
    return clf, fast_cache, 1.0


def predict_viability_from_gp_space(
    u: np.ndarray,
    clf: Optional[GaussianProcessClassifier],
    fast_cache: Optional[Dict[str, Any]],
    default_prob: float,
) -> np.ndarray:
    """Predict P(viable | u) in GP feature space using cached Laplace Gauss-Hermite integration."""
    if clf is None:
        return np.full(len(u), default_prob, dtype=float)
    if fast_cache is not None:
        k_star = _matern52_cross_kernel(fast_cache["X_train"], u, fast_cache["c_val"], fast_cache["ls"])
        f_star = k_star.T @ fast_cache["y_minus_pi"]
        v = solve_triangular(fast_cache["L"], fast_cache["W_sr"][:, None] * k_star, lower=True, check_finite=False)
        var_f = np.maximum(fast_cache["c_val"] - np.einsum("ij,ij->j", v, v), 0.0)
        nodes = f_star[:, None] + np.sqrt(var_f)[:, None] * _GH_X[None, :]
        proba = expit(nodes) @ _GH_W
        return np.asarray(np.clip(proba, 1e-4, 1.0), dtype=float)
    proba = clf.predict_proba(u)[:, 1]
    return np.asarray(np.clip(proba, 1e-4, 1.0), dtype=float)
