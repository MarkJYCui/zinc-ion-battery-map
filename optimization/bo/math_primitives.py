"""Mathematical primitives, kernel helpers, Pareto/HV, EHVI, and Chebyshev scalarization for BO."""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import log_ndtr, ndtr
from sklearn.gaussian_process.kernels import ConstantKernel, Kernel, Matern, WhiteKernel

from core.formulation_utils import round_point_preserving_feasibility
from models import FormulationConstraints

_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_HALF_LOG_2PI: float = 0.5 * math.log(2.0 * math.pi)
_SQRT5: float = math.sqrt(5.0)
_GH_X_RAW, _GH_W_RAW = np.polynomial.hermite.hermgauss(12)
_GH_X: np.ndarray = np.asarray(_GH_X_RAW, dtype=float) * math.sqrt(2.0)
_GH_W: np.ndarray = np.asarray(_GH_W_RAW, dtype=float) / math.sqrt(math.pi)


def default_matern_kernel_factory(d: int) -> Kernel:
    """Default ARD Matérn-5/2 + WhiteKernel factory for continuous formulation GP surrogates."""
    return ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
        length_scale=np.full(d, 0.5, dtype=float),
        length_scale_bounds=(0.08, 10.0),
        nu=2.5,
    ) + WhiteKernel(
        noise_level=1e-2,
        noise_level_bounds=(1e-5, 0.5),
    )


def _extract_matern52_params(kernel: Any) -> Optional[Tuple[float, np.ndarray, float]]:
    """
    If `kernel` matches `(ConstantKernel * Matern(nu=2.5)) + WhiteKernel` or `ConstantKernel * Matern(nu=2.5)`,
    return `(constant_value, length_scale_vec, white_noise_level)` for fast vectorized NumPy evaluation.
    Returns `None` for custom/Stage-4 kernels (falling back transparently to sklearn's kernel evaluation).
    """
    white_noise = 0.0
    core = kernel
    if hasattr(kernel, "k1") and hasattr(kernel, "k2"):
        if isinstance(kernel.k2, WhiteKernel):
            white_noise = float(kernel.k2.noise_level)
            core = kernel.k1
        elif isinstance(kernel.k1, WhiteKernel):
            white_noise = float(kernel.k1.noise_level)
            core = kernel.k2

    if hasattr(core, "k1") and hasattr(core, "k2"):
        if isinstance(core.k1, ConstantKernel) and isinstance(core.k2, Matern) and abs(float(core.k2.nu) - 2.5) < 1e-9:
            c_val = float(core.k1.constant_value)
            ls = np.atleast_1d(np.asarray(core.k2.length_scale, dtype=float))
            return c_val, ls, white_noise
        if isinstance(core.k2, ConstantKernel) and isinstance(core.k1, Matern) and abs(float(core.k1.nu) - 2.5) < 1e-9:
            c_val = float(core.k2.constant_value)
            ls = np.atleast_1d(np.asarray(core.k1.length_scale, dtype=float))
            return c_val, ls, white_noise
    return None


def _matern52_cross_kernel(u_a: np.ndarray, u_b: np.ndarray, c_val: float, ls: np.ndarray) -> np.ndarray:
    """Fast vectorized ARD Matérn-5/2 covariance matrix K(u_a, u_b) of shape `(len(u_a), len(u_b))`."""
    inv_ls = 1.0 / ls[None, :]
    sa = u_a * inv_ls
    sb = u_b * inv_ls
    r2 = cdist(sa, sb, metric="sqeuclidean")
    r = np.sqrt(np.maximum(r2, 0.0))
    sr = _SQRT5 * r
    return np.asarray(c_val * (1.0 + sr + (5.0 / 3.0) * r2) * np.exp(-sr), dtype=float)


def _extract_kernel_lengthscales(kernel: Any) -> List[float]:
    """Recursively extract ARD lengthscales from an arbitrary sklearn Kernel tree."""
    if hasattr(kernel, "length_scale"):
        ls = np.atleast_1d(np.asarray(kernel.length_scale, dtype=float))
        return [round(float(v), 6) for v in ls if math.isfinite(float(v))]
    for attr in ("k1", "k2", "kernel"):
        sub = getattr(kernel, attr, None)
        if sub is not None:
            found = _extract_kernel_lengthscales(sub)
            if found:
                return found
    return []


def _extract_kernel_noise(kernel: Any) -> Optional[float]:
    """Recursively extract WhiteKernel noise_level from an sklearn Kernel tree."""
    if hasattr(kernel, "noise_level"):
        val = float(kernel.noise_level)
        if math.isfinite(val):
            return val
    for attr in ("k1", "k2", "kernel"):
        sub = getattr(kernel, attr, None)
        if sub is not None:
            found = _extract_kernel_noise(sub)
            if found is not None:
                return found
    return None


def _std_normal_pdf(z: np.ndarray) -> np.ndarray:
    """Fast vectorized standard normal PDF phi(z)."""
    return np.asarray(_INV_SQRT_2PI * np.exp(-0.5 * np.clip(z, -40.0, 40.0) ** 2), dtype=float)


def _inverse_mills_upper_tail(alpha: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Numerically stable upper-tail truncated-normal moments for Z | Z >= alpha:
      lam(alpha)   = phi(alpha) / (1 - Phi(alpha)) = phi(alpha) / Phi(-alpha)
      delta(alpha) = Var(Z | Z >= alpha) = 1 + alpha * lam(alpha) - lam(alpha)^2

    Uses `scipy.special.log_ndtr(-alpha)` across the central regime and exact asymptotic
    expansions for extreme tails so neither NaN nor overflow can occur.
    """
    a = np.asarray(alpha, dtype=float)
    lam = np.empty_like(a)
    delta = np.empty_like(a)

    neg_mask = a < -30.0
    pos_mask = a > 25.0
    mid_mask = ~(neg_mask | pos_mask)

    if np.any(neg_mask):
        lam[neg_mask] = 0.0
        delta[neg_mask] = 1.0

    if np.any(pos_mask):
        ap = a[pos_mask]
        inv_a = 1.0 / ap
        inv_a2 = inv_a * inv_a
        lam[pos_mask] = ap + inv_a - 2.0 * inv_a * inv_a2
        delta[pos_mask] = np.clip(inv_a2 - 2.0 * inv_a2 * inv_a2, 1e-6, 1.0)

    if np.any(mid_mask):
        am = a[mid_mask]
        log_phi = -0.5 * am * am - _HALF_LOG_2PI
        log_surv = log_ndtr(-am)
        lm = np.exp(np.clip(log_phi - log_surv, -700.0, 700.0))
        lam[mid_mask] = lm
        high_mid = am > 15.0
        dm = 1.0 + am * lm - lm * lm
        if np.any(high_mid):
            inv_a2 = 1.0 / (am[high_mid] ** 2)
            dm[high_mid] = inv_a2 - 2.0 * inv_a2 * inv_a2
        delta[mid_mask] = np.clip(dm, 1e-6, 1.0)

    return lam, delta


def _psi_tail(threshold: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """
    Analytic tail expectation Psi(c; mu, sigma) = E[max(Y - c, 0)] for Y ~ N(mu, sigma^2).
    Vectorized across arbitrary broadcastable shapes; strictly >= 0.
    """
    diff = mu - threshold
    safe_sig = np.where(sigma > 1e-12, sigma, 1.0)
    z = diff / safe_sig
    val = diff * ndtr(z) + safe_sig * _std_normal_pdf(z)
    det = np.maximum(diff, 0.0)
    return np.asarray(np.maximum(np.where(sigma > 1e-12, val, det), 0.0), dtype=float)


def augmented_chebyshev(
    y_mat: np.ndarray,
    ideal: np.ndarray,
    weights: np.ndarray,
    rho: float = 0.05,
) -> np.ndarray:
    """
    Canonical Augmented-Chebyshev scalarization in maximization orientation.
    Accepts any `(..., M)` objective array with `(M,)` ideal point and simplex weights.
    """
    diff = ideal - y_mat
    weighted = diff * weights
    return np.asarray(-(np.max(weighted, axis=-1) + rho * np.sum(weighted, axis=-1)), dtype=float)


def compute_pareto_front(points_max: np.ndarray) -> np.ndarray:
    """
    Extract non-dominated Pareto front from an `(N, M)` array in maximization orientation.
    For M == 2, returns points sorted strictly ascending in col 0 (and descending in col 1).
    """
    pts = np.asarray(points_max, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.zeros((0, pts.shape[1] if pts.ndim == 2 else 0), dtype=float)

    finite_mask = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite_mask]
    if len(pts) == 0:
        return pts

    pts_unique = np.unique(np.round(pts, 12), axis=0)
    n = len(pts_unique)

    if pts_unique.shape[1] == 2:
        order = np.lexsort((-pts_unique[:, 1], -pts_unique[:, 0]))
        sorted_pts = pts_unique[order]
        front: List[np.ndarray] = []
        best_y2 = -float("inf")
        for row in sorted_pts:
            if row[1] > best_y2 + 1e-12:
                front.append(row)
                best_y2 = float(row[1])
        return np.array(front[::-1], dtype=float)

    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        other = pts_unique[is_pareto]
        dominates = np.all(other >= pts_unique[i] - 1e-12, axis=1) & np.any(
            other > pts_unique[i] + 1e-12, axis=1
        )
        if np.any(dominates):
            is_pareto[i] = False
    return np.asarray(pts_unique[is_pareto], dtype=float)


def compute_pareto_hypervolume(points_max: np.ndarray, ref_point: np.ndarray) -> float:
    """
    Compute exact dominated hypervolume of `points_max` (maximization orientation)
    above `ref_point` for M = 1 or M = 2 (and clean grid/box fallback for M >= 3).
    """
    pts = np.asarray(points_max, dtype=float)
    ref = np.asarray(ref_point, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return 0.0

    valid = np.all(np.isfinite(pts), axis=1) & np.all(pts > ref, axis=1)
    pts = pts[valid]
    if len(pts) == 0:
        return 0.0

    m = pts.shape[1]
    if m == 1:
        return float(max(0.0, float(np.max(pts[:, 0])) - float(ref[0])))

    front = compute_pareto_front(pts)
    if len(front) == 0:
        return 0.0

    if m == 2:
        x_prev = np.concatenate(([ref[0]], front[:-1, 0]))
        widths = np.maximum(front[:, 0] - x_prev, 0.0)
        heights = np.maximum(front[:, 1] - ref[1], 0.0)
        return float(np.sum(widths * heights))

    upper = np.max(front, axis=0)
    box_vol = float(np.prod(np.maximum(upper - ref, 0.0)))
    if box_vol <= 0.0:
        return 0.0
    rng = np.random.default_rng(0)
    samples = ref + rng.random((4096, m)) * (upper - ref)
    dominated = np.any(np.all(front[:, None, :] >= samples[None, :, :], axis=2), axis=0)
    return float(box_vol * float(np.mean(dominated)))


def exact_ehvi_2d(
    mu1: np.ndarray,
    sig1: np.ndarray,
    mu2: np.ndarray,
    sig2: np.ndarray,
    pareto_front_2d: Optional[np.ndarray],
    ref_point: np.ndarray,
) -> np.ndarray:
    """
    Closed-form exact 2D Expected Hypervolume Improvement (EHVI) via piecewise vertical strip
    box decomposition (Emmerich, Deutz & Klinkenberg 2011; Yang et al. 2019).
    """
    m1 = np.asarray(mu1, dtype=float).ravel()
    s1 = np.maximum(np.asarray(sig1, dtype=float).ravel(), 0.0)
    m2 = np.asarray(mu2, dtype=float).ravel()
    s2 = np.maximum(np.asarray(sig2, dtype=float).ravel(), 0.0)
    r1, r2 = float(ref_point[0]), float(ref_point[1])

    if pareto_front_2d is None or len(pareto_front_2d) == 0:
        return np.asarray(_psi_tail(np.array([r1]), m1, s1) * _psi_tail(np.array([r2]), m2, s2), dtype=float)

    pf = np.asarray(pareto_front_2d, dtype=float)
    pf = pf[(pf[:, 0] > r1) & (pf[:, 1] > r2)]
    if len(pf) == 0:
        return np.asarray(_psi_tail(np.array([r1]), m1, s1) * _psi_tail(np.array([r2]), m2, s2), dtype=float)

    pf = compute_pareto_front(pf)
    p1 = pf[:, 0]
    p2 = pf[:, 1]

    a_bounds = np.concatenate(([r1], p1))
    l_floors = np.concatenate((p2, [r2]))

    psi_a = _psi_tail(a_bounds[None, :], m1[:, None], s1[:, None])
    psi_b = np.zeros_like(psi_a)
    if psi_a.shape[1] > 1:
        psi_b[:, :-1] = psi_a[:, 1:]

    int_x1 = np.maximum(psi_a - psi_b, 0.0)
    int_x2 = _psi_tail(l_floors[None, :], m2[:, None], s2[:, None])
    return np.asarray(np.maximum(np.sum(int_x1 * int_x2, axis=1), 0.0), dtype=float)


def expected_improvement_1d(
    mu: np.ndarray,
    sigma: np.ndarray,
    f_best: float,
    xi: float = 0.01,
) -> np.ndarray:
    """Closed-form 1D Expected Improvement above f_best + xi."""
    m = np.asarray(mu, dtype=float).ravel()
    s = np.maximum(np.asarray(sigma, dtype=float).ravel(), 0.0)
    return _psi_tail(np.array([float(f_best) + float(xi)]), m, s)


def _stratified_simplex_weights(n_objectives: int, n_weights: int, seed: int) -> np.ndarray:
    """Generate deterministic well-spread positive simplex weights summing to 1."""
    if n_objectives == 1:
        return np.ones((n_weights, 1), dtype=float)
    if n_objectives == 2:
        if n_weights == 1:
            return np.array([[0.5, 0.5]], dtype=float)
        w1 = np.linspace(0.15, 0.85, n_weights)
        order = np.argsort(np.abs(w1 - 0.5))
        w1 = w1[order]
        return np.column_stack([w1, 1.0 - w1])

    rng = np.random.default_rng(seed)
    raw = rng.gamma(shape=1.5, scale=1.0, size=(n_weights, n_objectives))
    raw = np.maximum(raw, 1e-3)
    weights = raw / np.sum(raw, axis=1, keepdims=True)
    weights[0] = np.full(n_objectives, 1.0 / n_objectives)
    return np.asarray(weights, dtype=float)


def _round_point_preserving_feasibility(
    coords: np.ndarray,
    constraints: FormulationConstraints,
) -> Tuple[float, float, Optional[float]]:
    """Round continuous BO coordinates cleanly via canonical `core.formulation_utils` helper."""
    temp_raw = float(coords[2]) if (constraints.include_temperature and len(coords) >= 3) else None
    return round_point_preserving_feasibility(
        float(coords[0]),
        float(coords[1]),
        constraints,
        temperature_C=temp_raw,
    )
