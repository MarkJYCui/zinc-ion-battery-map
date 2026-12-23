"""
Constrained Multi-Objective Bayesian Optimization Engine for Aqueous Zinc-Ion Batteries (ZIB).
Phase 2: Active Learning & Closed-Loop Electrolyte Formulation Optimization.

Powered by `scipy` + `scikit-learn` (CPU-friendly, Streamlit Community Cloud safe):
- Independent ARD Matérn-5/2 Gaussian Process surrogates per active objective
  (`ConstantKernel * Matern(nu=2.5, length_scale=ones(d)) + WhiteKernel`),
  with a clean `kernel_factory` hook for future Stage 4 RDKit Tanimoto chemical-space kernels.
- Companion `GaussianProcessClassifier` (`Matern(nu=2.5)`) viability gate P(viable | x),
  strictly excluding masked Cycle-1 short overpotentials (`None`) from objective GPs.
- Damped Tobit-EM right-censoring updates using numerically stable `scipy.special.log_ndtr`
  inverse Mills ratios and heteroscedastic `alpha` observation variances.
- Feasibility-Weighted Exact 2D Expected Hypervolume Improvement (EHVI, closed-form piecewise
  box decomposition), Feasibility-Weighted UCB, and Stratified Augmented-Chebyshev ParEGO
  with Kriging Believer parallel batch selection (`q = 1..24`).
- Hard enforcement of shared `FormulationConstraints` (ESOL 80% ceiling, linear stock-volume
  balance `c_add/C_add_stock + c_salt/C_salt_stock <= 1.0`, `5.0 uL` OT-2 pipetting floor,
  and prior + intra-batch distance exclusion) via dense polytope-feasible Sobol + vertex grid
  and multi-start `scipy.optimize.minimize(..., method="SLSQP", constraints=LinearConstraint(...))`.
"""

from __future__ import annotations

import logging
import math
import time
import warnings
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, Field
from scipy.linalg import solve_triangular
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial.distance import cdist
from scipy.special import expit, log_ndtr, ndtr
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Kernel, Matern, WhiteKernel

from core.formulation_utils import (
    _tight_sampling_bounds,
    compute_polytope_vertices,
    is_point_feasible,
    is_points_feasible_batch,
    sample_feasible_candidates,
)
from models import (
    BOCandidateSuggestion,
    BODiagnostics,
    FormulationConstraints,
    FormulationPoint,
    OptimizationObservation,
)

logger = logging.getLogger("BayesianOptimizationEngine")

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_SQRT5 = math.sqrt(5.0)
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(12)
_GH_X = _GH_X * math.sqrt(2.0)
_GH_W = _GH_W / math.sqrt(math.pi)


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
    return c_val * (1.0 + sr + (5.0 / 3.0) * r2) * np.exp(-sr)


# =====================================================================
# Objective Specification & Technique-Adaptive Presets
# =====================================================================

class ObjectiveSpec(BaseModel):
    """Specification for a single BO objective and its statistical transform."""

    name: str = Field(description="Canonical metric key (e.g., 'active_lifespan_hours')")
    direction: Literal["maximize", "minimize"] = "maximize"
    transform: Literal["identity", "log10", "neg_log10_inefficiency"] = "identity"
    right_censored_capable: bool = Field(
        default=False,
        description="Enable damped Tobit-EM right-censoring when observation.is_censored is True",
    )
    source_key: Optional[str] = Field(
        default=None,
        description="Optional override key in observation.objectives / extra_metrics (defaults to name)",
    )
    fallback_keys: Tuple[str, ...] = Field(
        default=(),
        description="Fallback keys checked in objectives / extra_metrics if primary key is absent",
    )
    display_name: Optional[str] = None
    unit: str = ""
    ref_value: Optional[float] = Field(
        default=None,
        description="Optional physical reference value (in transformed space) for monotonic HV reporting",
    )

    @property
    def sign(self) -> float:
        """+1.0 for maximization, -1.0 for minimization."""
        return 1.0 if self.direction == "maximize" else -1.0

    @property
    def label(self) -> str:
        return self.display_name or self.name

    def apply_transform(self, value: float) -> float:
        """Map raw physical metric to GP modeling space."""
        v = float(value)
        if self.transform == "log10":
            return math.log10(max(v, 1e-9))
        if self.transform == "neg_log10_inefficiency":
            # Models CE% in -log10(1 - CE/100) space so 99.0%->2.0, 99.9%->3.0, 99.99%->4.0
            frac = min(max(v / 100.0, 0.0), 1.0 - 1e-6)
            return -math.log10(max(1.0 - frac, 1e-6))
        return v

    def extract_raw(self, obs: OptimizationObservation) -> Optional[float]:
        """Extract raw finite physical value for this objective from an OptimizationObservation."""
        keys = [self.source_key or self.name, *self.fallback_keys]
        for k in keys:
            if k in obs.objectives and obs.objectives[k] is not None:
                val = float(obs.objectives[k])
                if math.isfinite(val):
                    return val
            if k in obs.extra_metrics and obs.extra_metrics[k] is not None:
                val = float(obs.extra_metrics[k])
                if math.isfinite(val):
                    return val
        if (self.source_key or self.name) == "performance_score" and obs.performance_score is not None:
            val = float(obs.performance_score)
            if math.isfinite(val):
                return val
        return None

    def extract_transformed(self, obs: OptimizationObservation) -> Optional[float]:
        """Extract transformed finite modeling target from an OptimizationObservation."""
        raw = self.extract_raw(obs)
        if raw is None:
            return None
        t_val = self.apply_transform(raw)
        return t_val if math.isfinite(t_val) else None


TECHNIQUE_OBJECTIVE_PRESETS: Dict[str, List[ObjectiveSpec]] = {
    "Zn||Zn": [
        ObjectiveSpec(
            name="active_lifespan_hours",
            direction="maximize",
            transform="identity",
            right_censored_capable=True,
            display_name="Active Lifespan",
            unit="h",
            ref_value=0.0,
        ),
        ObjectiveSpec(
            name="mean_overpotential_mv",
            direction="minimize",
            transform="identity",
            display_name="Mean Overpotential",
            unit="mV",
            ref_value=250.0,
        ),
    ],
    "Zn||Cu": [
        ObjectiveSpec(
            name="average_ce_percent",
            direction="maximize",
            transform="neg_log10_inefficiency",
            display_name="-log10(1 - CE/100)",
            unit="-log10(ineff)",
            ref_value=0.0,
        ),
        ObjectiveSpec(
            name="mean_nucleation_overpotential_mv",
            direction="minimize",
            transform="identity",
            display_name="Nucleation Overpotential",
            unit="mV",
            ref_value=250.0,
        ),
    ],
    "Full Cell": [
        ObjectiveSpec(
            name="capacity_retention_percent",
            direction="maximize",
            transform="identity",
            display_name="Capacity Retention",
            unit="%",
            ref_value=0.0,
        ),
        ObjectiveSpec(
            name="average_energy_efficiency_percent",
            direction="maximize",
            transform="identity",
            display_name="Average Energy Efficiency",
            unit="%",
            ref_value=0.0,
        ),
    ],
    "EIS": [
        ObjectiveSpec(
            name="asr_rct_ohm_cm2",
            direction="minimize",
            transform="log10",
            fallback_keys=("charge_transfer_resistance_rct_ohm",),
            display_name="log10(Rct·A)",
            unit="log10(Ω·cm²)",
            ref_value=5.0,
        ),
        ObjectiveSpec(
            name="asr_rs_ohm_cm2",
            direction="minimize",
            transform="log10",
            fallback_keys=("solution_resistance_rs_ohm",),
            display_name="log10(Rs·A)",
            unit="log10(Ω·cm²)",
            ref_value=4.0,
        ),
    ],
    "LSV": [
        ObjectiveSpec(
            name="electrochemical_stability_window_v",
            direction="maximize",
            transform="identity",
            display_name="ESW",
            unit="V",
            ref_value=0.0,
        ),
        ObjectiveSpec(
            name="corrosion_current_jcorr_ma_cm2",
            direction="minimize",
            transform="log10",
            display_name="log10(j_corr)",
            unit="log10(mA/cm²)",
            ref_value=3.0,
        ),
    ],
    "CV": [
        ObjectiveSpec(
            name="nucleation_overpotential_mv",
            direction="minimize",
            transform="identity",
            display_name="Nucleation Overpotential",
            unit="mV",
            ref_value=250.0,
        ),
        ObjectiveSpec(
            name="peak_separation_delta_ep_mv",
            direction="minimize",
            transform="identity",
            display_name="Peak Separation ΔEp",
            unit="mV",
            ref_value=500.0,
        ),
    ],
}

_TECHNIQUE_ALIASES: Dict[str, str] = {
    "zn||zn": "Zn||Zn",
    "zn-zn": "Zn||Zn",
    "symmetric": "Zn||Zn",
    "galvanostatic_symmetric": "Zn||Zn",
    "zn||cu": "Zn||Cu",
    "zn-cu": "Zn||Cu",
    "zn||ti": "Zn||Cu",
    "asymmetric": "Zn||Cu",
    "galvanostatic_asymmetric": "Zn||Cu",
    "full cell": "Full Cell",
    "full_cell": "Full Cell",
    "full-cell": "Full Cell",
    "galvanostatic_full_cell": "Full Cell",
    "eis": "EIS",
    "lsv": "LSV",
    "cv": "CV",
}


def get_default_objectives(technique: str = "Zn||Zn") -> List[ObjectiveSpec]:
    """Return fresh ObjectiveSpec copies for a named electrochemical technique."""
    key = _TECHNIQUE_ALIASES.get((technique or "Zn||Zn").strip().lower())
    if key is None:
        raise ValueError(
            f"Unsupported technique preset '{technique}'. Expected one of: "
            f"{list(TECHNIQUE_OBJECTIVE_PRESETS.keys())}"
        )
    return [spec.model_copy(deep=True) for spec in TECHNIQUE_OBJECTIVE_PRESETS[key]]


def infer_objectives_from_observations(
    observations: Sequence[OptimizationObservation],
    default_technique: str = "Zn||Zn",
) -> List[ObjectiveSpec]:
    """Infer matching ObjectiveSpec list from populated keys on OptimizationObservations."""
    if not observations:
        return get_default_objectives(default_technique)

    for tech_name in ("Zn||Zn", "Zn||Cu", "Full Cell", "EIS", "LSV", "CV"):
        specs = TECHNIQUE_OBJECTIVE_PRESETS[tech_name]
        if any(
            any(spec.extract_raw(obs) is not None for spec in specs)
            for obs in observations
        ):
            # Keep only objectives that have at least one finite observation, or all preset specs if primary present
            present = [
                spec.model_copy(deep=True)
                for spec in specs
                if any(spec.extract_raw(obs) is not None for obs in observations)
            ]
            return present if present else get_default_objectives(tech_name)

    if any(obs.performance_score is not None for obs in observations):
        return [
            ObjectiveSpec(
                name="performance_score",
                direction="maximize",
                transform="identity",
                display_name="Performance Score",
                unit="score",
                ref_value=0.0,
            )
        ]

    return get_default_objectives(default_technique)


# =====================================================================
# Kernel Factory Hook & Mathematical Primitives
# =====================================================================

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
    return _INV_SQRT_2PI * np.exp(-0.5 * np.clip(z, -40.0, 40.0) ** 2)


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
        # Avoid minor cancellation near a ~ 15..25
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
    return np.maximum(np.where(sigma > 1e-12, val, det), 0.0)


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

    # Deduplicate identical points first so exact duplicates don't dominate each other
    pts_unique = np.unique(np.round(pts, 12), axis=0)
    n = len(pts_unique)

    if pts_unique.shape[1] == 2:
        # O(n log n) exact 2D Pareto sweep: sort descending by col 0, tie-break descending by col 1
        order = np.lexsort((-pts_unique[:, 1], -pts_unique[:, 0]))
        sorted_pts = pts_unique[order]
        front: List[np.ndarray] = []
        best_y2 = -float("inf")
        for row in sorted_pts:
            if row[1] > best_y2 + 1e-12:
                front.append(row)
                best_y2 = float(row[1])
        # Return strictly ascending in col 0 (descending in col 1) for 2D EHVI box decomposition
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
    return pts_unique[is_pareto]


def compute_pareto_hypervolume(points_max: np.ndarray, ref_point: np.ndarray) -> float:
    """
    Compute exact dominated hypervolume of `points_max` (maximization orientation)
    above `ref_point` for M = 1 or M = 2 (and clean grid/box fallback for M >= 3).
    """
    pts = np.asarray(points_max, dtype=float)
    ref = np.asarray(ref_point, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return 0.0

    # Keep only points strictly dominating ref_point in all dimensions
    valid = np.all(np.isfinite(pts), axis=1) & np.all(pts > ref, axis=1)
    pts = pts[valid]
    if len(pts) == 0:
        return 0.0

    m = pts.shape[1]
    if m == 1:
        return float(max(0.0, np.max(pts[:, 0]) - ref[0]))

    front = compute_pareto_front(pts)
    if len(front) == 0:
        return 0.0

    if m == 2:
        # front is sorted strictly ascending in col 0 and strictly descending in col 1
        # HV = sum_{k=0}^{p-1} (front[k, 0] - prev_x) * (front[k, 1] - ref[1])
        x_prev = np.concatenate(([ref[0]], front[:-1, 0]))
        widths = np.maximum(front[:, 0] - x_prev, 0.0)
        heights = np.maximum(front[:, 1] - ref[1], 0.0)
        return float(np.sum(widths * heights))

    # M >= 3: deterministic quasi-Monte Carlo hypervolume estimate inside [ref, max(front)]
    upper = np.max(front, axis=0)
    box_vol = float(np.prod(np.maximum(upper - ref, 0.0)))
    if box_vol <= 0.0:
        return 0.0
    rng = np.random.default_rng(0)
    samples = ref + rng.random((4096, m)) * (upper - ref)
    dominated = np.any(np.all(front[:, None, :] >= samples[None, :, :], axis=2), axis=0)
    return float(box_vol * np.mean(dominated))


def exact_ehvi_2d(
    mu1: np.ndarray,
    sig1: np.ndarray,
    mu2: np.ndarray,
    sig2: np.ndarray,
    pareto_front_2d: np.ndarray,
    ref_point: np.ndarray,
) -> np.ndarray:
    """
    Closed-form exact 2D Expected Hypervolume Improvement (EHVI) via piecewise vertical strip
    box decomposition (Emmerich, Deutz & Klinkenberg 2011; Yang et al. 2019).

    Given independent Gaussian objectives Y1 ~ N(mu1, sig1^2), Y2 ~ N(mu2, sig2^2) in
    maximization orientation and Pareto front sorted ascending in obj 1 (descending in obj 2):
      EHVI = sum_{k=0}^{m} [Psi(a_k; mu1, sig1) - Psi(b_k; mu1, sig1)] * Psi(l_k; mu2, sig2)
    where boxes are [a_k, b_k] x [l_k, +inf) with a_0 = r_1, b_m = +inf, l_m = r_2.
    """
    m1 = np.asarray(mu1, dtype=float).ravel()
    s1 = np.maximum(np.asarray(sig1, dtype=float).ravel(), 0.0)
    m2 = np.asarray(mu2, dtype=float).ravel()
    s2 = np.maximum(np.asarray(sig2, dtype=float).ravel(), 0.0)
    r1, r2 = float(ref_point[0]), float(ref_point[1])

    if pareto_front_2d is None or len(pareto_front_2d) == 0:
        return _psi_tail(np.array([r1]), m1, s1) * _psi_tail(np.array([r2]), m2, s2)

    # Filter front to points strictly dominating ref_point and sort ascending by obj 1
    pf = np.asarray(pareto_front_2d, dtype=float)
    pf = pf[(pf[:, 0] > r1) & (pf[:, 1] > r2)]
    if len(pf) == 0:
        return _psi_tail(np.array([r1]), m1, s1) * _psi_tail(np.array([r2]), m2, s2)

    pf = compute_pareto_front(pf)
    p1 = pf[:, 0]  # strictly ascending
    p2 = pf[:, 1]  # strictly descending

    # Strip boundaries along obj 1: [r1, p1[0]], [p1[0], p1[1]], ..., [p1[-1], +inf)
    # Floors along obj 2:            p2[0],       p2[1],          ..., r2
    a_bounds = np.concatenate(([r1], p1))       # shape (m + 1,)
    l_floors = np.concatenate((p2, [r2]))       # shape (m + 1,)

    # Evaluate Psi(a_bounds; mu1, sig1) -> shape (N, m + 1)
    psi_a = _psi_tail(a_bounds[None, :], m1[:, None], s1[:, None])
    # Psi(b_k) = Psi(a_{k+1}) for k < m, and 0 for b_m = +inf
    psi_b = np.zeros_like(psi_a)
    if psi_a.shape[1] > 1:
        psi_b[:, :-1] = psi_a[:, 1:]

    int_x1 = np.maximum(psi_a - psi_b, 0.0)
    int_x2 = _psi_tail(l_floors[None, :], m2[:, None], s2[:, None])
    return np.maximum(np.sum(int_x1 * int_x2, axis=1), 0.0)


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
        # Keep weights away from degenerate 0/1 extremes while spanning full trade-off
        w1 = np.linspace(0.15, 0.85, n_weights)
        # Reorder to visit balanced center first, then alternate wings
        order = np.argsort(np.abs(w1 - 0.5))
        w1 = w1[order]
        return np.column_stack([w1, 1.0 - w1])

    rng = np.random.default_rng(seed)
    raw = rng.gamma(shape=1.5, scale=1.0, size=(n_weights, n_objectives))
    raw = np.maximum(raw, 1e-3)
    weights = raw / np.sum(raw, axis=1, keepdims=True)
    weights[0] = np.full(n_objectives, 1.0 / n_objectives)
    return weights


def _round_point_preserving_feasibility(
    coords: np.ndarray,
    constraints: FormulationConstraints,
) -> Tuple[float, float, Optional[float]]:
    """Round continuous BO coordinates cleanly without stepping across a tight polytope boundary."""
    add_raw = float(coords[0])
    salt_raw = float(coords[1])
    temp_raw = float(coords[2]) if (constraints.include_temperature and len(coords) >= 3) else None

    add_r = round(max(0.0, add_raw), 4)
    salt_r = round(max(0.0, salt_raw), 4)
    temp_r = round(temp_raw, 2) if temp_raw is not None else None

    if is_point_feasible(add_r, salt_r, constraints, temperature_C=temp_r):
        return add_r, salt_r, temp_r

    add_cands = sorted({
        round(max(0.0, math.floor(add_raw * 1e4) / 1e4), 4),
        add_r,
        round(max(0.0, math.ceil(add_raw * 1e4) / 1e4), 4),
    })
    salt_cands = sorted({
        round(max(0.0, math.floor(salt_raw * 1e4) / 1e4), 4),
        salt_r,
        round(max(0.0, math.ceil(salt_raw * 1e4) / 1e4), 4),
    })
    best_pair: Optional[Tuple[float, float]] = None
    best_dist = float("inf")
    for ac in add_cands:
        for sc in salt_cands:
            if is_point_feasible(ac, sc, constraints, temperature_C=temp_r):
                d2 = (ac - add_raw) ** 2 + (sc - salt_raw) ** 2
                if d2 < best_dist:
                    best_dist = d2
                    best_pair = (ac, sc)
    if best_pair is not None:
        return best_pair[0], best_pair[1], temp_r

    # If the point sat on the exact water == 0 uL hyperplane where 4-decimal rounding pushes water
    # into the forbidden (0, min_pipette_uL) dead band, nudge cleanly onto the water >= min_pipette_uL line.
    if (
        constraints.enforce_min_pipette
        and constraints.min_pipette_uL > 0.0
        and constraints.additive_stock_conc_mM is not None
        and constraints.salt_stock_conc_M is not None
        and constraints.min_pipette_uL < constraints.total_volume_uL
    ):
        ca = float(constraints.additive_stock_conc_mM)
        cs = float(constraints.salt_stock_conc_M)
        rhs_pip = 1.0 - (float(constraints.min_pipette_uL) / float(constraints.total_volume_uL))
        pip_candidates: List[Tuple[float, float]] = []
        for sc in salt_cands:
            a_pip = math.floor(max(0.0, (rhs_pip - sc / cs) * ca) * 1e4) / 1e4
            a_pip = min(a_pip, float(constraints.effective_additive_max_mM))
            if is_point_feasible(a_pip, sc, constraints, temperature_C=temp_r):
                pip_candidates.append((round(a_pip, 4), sc))
        for ac in add_cands:
            s_pip = math.floor(max(0.0, (rhs_pip - ac / ca) * cs) * 1e4) / 1e4
            s_pip = min(s_pip, float(constraints.salt_max_M))
            if is_point_feasible(ac, s_pip, constraints, temperature_C=temp_r):
                pip_candidates.append((ac, round(s_pip, 4)))
        if pip_candidates:
            best_pip = min(
                pip_candidates,
                key=lambda p: (p[0] - add_raw) ** 2 + (p[1] - salt_raw) ** 2,
            )
            return best_pip[0], best_pip[1], temp_r

    # Final fallback: keep unrounded feasible coords (rounded only to 6 decimals)
    add_6 = round(max(0.0, add_raw), 6)
    salt_6 = round(max(0.0, salt_raw), 6)
    if is_point_feasible(add_6, salt_6, constraints, temperature_C=temp_r):
        return add_6, salt_6, temp_r
    return add_r, salt_r, temp_r


# =====================================================================
# Fitted Per-Objective Surrogate Container
# =====================================================================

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
    ):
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

        # Cache fast Matérn-5/2 linear-algebra state (bypasses per-call sklearn validation overhead in SLSQP)
        self._fast_params = _extract_matern52_params(gp.kernel_)
        self._L: Optional[np.ndarray] = getattr(gp, "L_", None)
        self._alpha_dual: Optional[np.ndarray] = (
            np.asarray(gp.alpha_, dtype=float).ravel() if hasattr(gp, "alpha_") else None
        )

    def _predict_norm(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict standardized latent mean and epistemic std Var(f(x) | D) (excluding WhiteKernel aleatoric floor)."""
        if self._fast_params is not None and self._L is not None and self._alpha_dual is not None:
            c_val, ls, _ = self._fast_params
            k_trans = _matern52_cross_kernel(u, self.u_train, c_val, ls)
            mu_n = k_trans @ self._alpha_dual
            v = solve_triangular(self._L, k_trans.T, lower=True, check_finite=False)
            var_n = c_val - np.einsum("ij,ij->j", v, v)
            std_n = np.sqrt(np.maximum(var_n, 0.0))
            return mu_n, std_n
        mu_n, obs_std_n = self.gp.predict(u, return_std=True)
        noise_lvl = _extract_kernel_noise(self.gp.kernel_) or 0.0
        epistemic_std = np.sqrt(np.maximum(obs_std_n ** 2 - noise_lvl, 0.0))
        return mu_n, epistemic_std

    def predict_transformed(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict mean and std in the objective's natural transformed space."""
        mu_n, std_n = self._predict_norm(u)
        mu_t = self.y_mean + self.y_std * mu_n
        std_t = np.maximum(self.y_std * std_n, 1e-9)
        return mu_t, std_t

    def predict_max_standardized(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict mean and std in standardized maximization orientation."""
        mu_n, std_n = self._predict_norm(u)
        return self.spec.sign * mu_n, np.maximum(std_n, 1e-9)

    def clone_with_fantasy(
        self,
        u_new: np.ndarray,
        y_new_norm: float,
        fantasy_alpha: float = 1e-4,
    ) -> "_FittedObjectiveGP":
        """Fast O(n^3) Kriging Believer fantasy refit holding learned hyperparameters fixed."""
        u_aug = np.vstack([self.u_train, np.atleast_2d(u_new)])
        y_curr_norm = (self.y_imputed_trans - self.y_mean) / self.y_std
        y_aug_norm = np.concatenate([y_curr_norm, [float(y_new_norm)]])
        alpha_aug = np.concatenate([self.alpha_vec, [float(fantasy_alpha)]])

        y_new_trans = self.y_mean + self.y_std * float(y_new_norm)

        # Ultra-fast direct Cholesky refit for standard Matérn-5/2 kernels (< 0.1 ms)
        if self._fast_params is not None:
            c_val, ls, white_noise = self._fast_params
            K_aug = _matern52_cross_kernel(u_aug, u_aug, c_val, ls)
            K_aug[np.diag_indices_from(K_aug)] += white_noise + alpha_aug
            try:
                L_aug = np.linalg.cholesky(K_aug + 1e-10 * np.eye(len(u_aug)))
                tmp = solve_triangular(L_aug, y_aug_norm, lower=True, check_finite=False)
                alpha_dual_aug = solve_triangular(L_aug.T, tmp, lower=False, check_finite=False)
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
                clone._L = L_aug
                clone._alpha_dual = alpha_dual_aug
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


# =====================================================================
# Main Constrained Multi-Objective Bayesian Optimization Engine
# =====================================================================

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
    ):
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

        # Optional log1p warping when additive concentration spans >= 1.5 decades with min_conc > 0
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

        # Fitted surrogate state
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

    def _compute_box_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        add_lo = float(self.constraints.additive_min_mM)
        add_hi = max(add_lo, float(self.constraints.effective_additive_max_mM))
        salt_lo = float(self.constraints.salt_min_M)
        salt_hi = max(salt_lo, float(self.constraints.salt_max_M))
        if self.dim == 3:
            t_lo = float(self.constraints.temperature_min_C)
            t_hi = max(t_lo, float(self.constraints.temperature_max_C))
            return np.array([add_lo, salt_lo, t_lo], dtype=float), np.array([add_hi, salt_hi, t_hi], dtype=float)
        return np.array([add_lo, salt_lo], dtype=float), np.array([add_hi, salt_hi], dtype=float)

    def _obs_to_phys_vector(self, obs: OptimizationObservation) -> np.ndarray:
        if self.dim == 3:
            t_default = 0.5 * (self._phys_lows[2] + self._phys_highs[2])
            t_val = float(obs.temperature_C) if obs.temperature_C is not None else t_default
            return np.array([float(obs.additive_conc_mM), float(obs.salt_conc_M), t_val], dtype=float)
        return np.array([float(obs.additive_conc_mM), float(obs.salt_conc_M)], dtype=float)

    def _phys_to_linear_norm(self, x_phys: np.ndarray) -> np.ndarray:
        """Map physical coordinates -> linear [0, 1]^d (preserves LinearConstraint geometry)."""
        x = np.atleast_2d(np.asarray(x_phys, dtype=float))
        z = (x - self._phys_lows[None, :]) / self._phys_spans[None, :]
        # Zero-width dimensions map cleanly to 0.5
        zero_span = (self._phys_highs - self._phys_lows) <= 1e-12
        if np.any(zero_span):
            z[:, zero_span] = 0.5
        return z

    def _linear_norm_to_phys(self, z: np.ndarray) -> np.ndarray:
        """Inverse linear map [0, 1]^d -> physical coordinates."""
        z_arr = np.atleast_2d(np.asarray(z, dtype=float))
        x = self._phys_lows[None, :] + z_arr * (self._phys_highs - self._phys_lows)[None, :]
        return x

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
        n = len(y_trans)
        has_censored = bool(
            spec.right_censored_capable
            and spec.direction == "maximize"
            and np.any(censored_mask)
        )
        all_censored = bool(has_censored and np.all(censored_mask))

        # Anchor normalization scale stably even when all observations are right-censored at T_max
        y_raw_mean = float(np.mean(y_trans))
        y_raw_std = float(np.std(y_trans))
        if all_censored:
            max_c = float(np.max(censor_bounds_trans))
            scale_ref = max(0.20 * abs(max_c), 1.0)
            y_mean = y_raw_mean
            y_std = max(y_raw_std, scale_ref)
        else:
            uncens_vals = y_trans[~censored_mask] if has_censored else y_trans
            scale_ref = max(y_raw_std, float(np.std(uncens_vals)) if len(uncens_vals) > 1 else 0.0)
            if scale_ref < 1e-6:
                scale_ref = max(0.15 * abs(y_raw_mean), 1.0)
            y_mean = y_raw_mean
            y_std = y_raw_std if y_raw_std > 1e-6 else scale_ref

        y_imputed = y_trans.copy()
        alpha_vec = np.full(n, 1e-6, dtype=float)
        tobit_iters = 0

        if has_censored:
            # Cap upward imputed lift strictly to prevent runaway when all/most points are censored
            max_lift = (
                min(1.5 * scale_ref, 0.50 * max(float(np.max(censor_bounds_trans)), 1.0))
                if all_censored
                else 1.5 * scale_ref
            )
            c_idx = np.where(censored_mask)[0]

            # Initial warm lift & heteroscedastic variance for censored points
            init_lift = 0.25 * scale_ref if all_censored else 0.15 * scale_ref
            y_imputed[c_idx] = np.clip(censor_bounds_trans[c_idx] + init_lift, censor_bounds_trans[c_idx], censor_bounds_trans[c_idx] + max_lift)
            alpha_vec[c_idx] = 0.25

            # Warm-fit kernel once at start of Tobit-EM, then run fast Cholesky E-steps (Generalized EM)
            gp_init = GaussianProcessRegressor(
                kernel=self.kernel_factory(self.dim),
                alpha=alpha_vec,
                n_restarts_optimizer=0,
                normalize_y=False,
                random_state=seed,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp_init.fit(u_train, (y_imputed - y_mean) / y_std)
            fixed_kernel = gp_init.kernel_
            k_base = fixed_kernel(u_train)

            for em_it in range(self.tobit_max_iter):
                tobit_iters = em_it + 1
                y_norm = (y_imputed - y_mean) / y_std

                # Exact LOO predictive mean and variance in O(n^3) from single Cholesky factorization
                # so censored points cannot collapse their own predictive variance by memorizing y_imputed!
                K_mat = k_base.copy()
                K_mat[np.diag_indices_from(K_mat)] += alpha_vec
                try:
                    L = np.linalg.cholesky(K_mat + 1e-9 * np.eye(n))
                    L_inv = solve_triangular(L, np.eye(n), lower=True, check_finite=False)
                    K_inv = L_inv.T @ L_inv
                    diag_kinv = np.maximum(np.diag(K_inv), 1e-9)
                    alpha_dual = K_inv @ y_norm
                    mu_loo_norm = y_norm - alpha_dual / diag_kinv
                    var_loo_norm = np.maximum(1.0 / diag_kinv, 1e-4)
                except np.linalg.LinAlgError:
                    noise_lvl = _extract_kernel_noise(fixed_kernel) or 0.05
                    mu_loo_norm = np.zeros(n, dtype=float)
                    var_loo_norm = np.full(n, max(noise_lvl, 0.1), dtype=float)

                mu_c = y_mean + y_std * mu_loo_norm[c_idx]
                s_c = y_std * np.sqrt(var_loo_norm[c_idx])
                s_c = np.maximum(s_c, 0.05 * scale_ref)

                # Truncated normal E-step for Y* | Y* >= c_i
                a_thresh = (censor_bounds_trans[c_idx] - mu_c) / s_c
                lam, delta = _inverse_mills_upper_tail(a_thresh)
                e_star = mu_c + s_c * lam
                var_star = (s_c ** 2) * delta

                # Enforce hard lower bound c_i and safe upper cap c_i + max_lift
                e_bounded = np.clip(
                    e_star,
                    censor_bounds_trans[c_idx],
                    censor_bounds_trans[c_idx] + max_lift,
                )

                y_prev = y_imputed[c_idx].copy()
                y_imputed[c_idx] = (
                    (1.0 - self.tobit_damping) * y_prev
                    + self.tobit_damping * e_bounded
                )
                # Heteroscedastic censored observation variance in standardized space
                alpha_vec[c_idx] = np.clip(var_star / (y_std ** 2), 0.08, 2.0)

                max_delta = float(np.max(np.abs(y_imputed[c_idx] - y_prev)))
                if max_delta < 1e-3 * scale_ref:
                    break

        # Final high-quality multi-restart GP fit
        y_final_norm = (y_imputed - y_mean) / y_std
        final_kernel = fixed_kernel if has_censored else self.kernel_factory(self.dim)
        gp_final = GaussianProcessRegressor(
            kernel=final_kernel,
            alpha=alpha_vec,
            n_restarts_optimizer=self.n_restarts_optimizer,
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

    def tell(
        self,
        observations: Sequence[OptimizationObservation],
        *,
        seed: int = 42,
    ) -> "BayesianOptimizationEngine":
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

        # Ignore pending_cycling observations (not yet tested)
        evaluated = [o for o in self._observations if o.status != "pending_cycling"]
        viable_obs = [o for o in evaluated if o.is_viable]

        min_viable_needed = max(3, self.dim + 1)
        self._is_cold_start = len(viable_obs) < min_viable_needed

        # 1. Fit companion GaussianProcessClassifier viability model whenever both classes exist
        if evaluated:
            y_viab = np.array([1 if o.is_viable else 0 for o in evaluated], dtype=int)
            has_pos = bool(np.any(y_viab == 1))
            has_neg = bool(np.any(y_viab == 0))
            if has_pos and has_neg:
                x_all = np.vstack([self._obs_to_phys_vector(o) for o in evaluated])
                u_all = self._phys_to_gp_space(x_all)
                viab_kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
                    length_scale=np.full(self.dim, 0.5, dtype=float),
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
                self._viability_clf = clf
                # Cache Laplace GPC internals for fast BLAS prediction during SLSQP polish
                base_est = getattr(clf, "base_estimator_", None)
                if base_est is not None:
                    k_params = _extract_matern52_params(base_est.kernel_)
                    if k_params is not None and all(
                        hasattr(base_est, a) for a in ("X_train_", "y_train_", "pi_", "W_sr_", "L_")
                    ):
                        self._viability_fast_cache = {
                            "c_val": k_params[0],
                            "ls": k_params[1],
                            "X_train": np.asarray(base_est.X_train_, dtype=float),
                            "y_minus_pi": np.asarray(base_est.y_train_, dtype=float) - np.asarray(base_est.pi_, dtype=float),
                            "W_sr": np.asarray(base_est.W_sr_, dtype=float),
                            "L": np.asarray(base_est.L_, dtype=float),
                        }
            elif has_pos:
                self._viability_default_prob = 1.0
            else:
                self._viability_default_prob = 0.5

        # 2. Fit independent objective GPs on viable observations (strictly skipping None values)
        if not self._is_cold_start:
            for idx, spec in enumerate(self.objectives):
                u_rows: List[np.ndarray] = []
                y_vals: List[float] = []
                c_flags: List[bool] = []
                c_bounds: List[float] = []

                for obs in viable_obs:
                    t_val = spec.extract_transformed(obs)
                    if t_val is None or not math.isfinite(t_val):
                        # Strictly skip None masked metrics (e.g. Cycle-1 dead-short overpotential)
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

                if len(y_vals) < min_viable_needed:
                    self._last_fit_warnings.append(
                        f"Objective '{spec.name}' has only {len(y_vals)} viable finite observation(s) "
                        f"(< {min_viable_needed}); excluded from GP surrogate this round."
                    )
                    continue

                x_mat = np.vstack(u_rows)
                u_mat = self._phys_to_gp_space(x_mat)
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
        if self._viability_fast_cache is not None:
            vc = self._viability_fast_cache
            k_star = _matern52_cross_kernel(vc["X_train"], u, vc["c_val"], vc["ls"])
            f_star = k_star.T @ vc["y_minus_pi"]
            v = solve_triangular(vc["L"], vc["W_sr"][:, None] * k_star, lower=True, check_finite=False)
            var_f = np.maximum(vc["c_val"] - np.einsum("ij,ij->j", v, v), 0.0)
            # Exact 12-point Gauss-Hermite integration of logistic(f) under N(f_star, var_f)
            nodes = f_star[:, None] + np.sqrt(var_f)[:, None] * _GH_X[None, :]
            proba = expit(nodes) @ _GH_W
            return np.clip(proba, 1e-4, 1.0)
        proba = self._viability_clf.predict_proba(u)[:, 1]
        return np.clip(proba, 1e-4, 1.0)

    def _predict_surrogates(
        self,
        x_phys: np.ndarray,
        gps: Dict[str, _FittedObjectiveGP],
        specs: Sequence[ObjectiveSpec],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluate active GPs on physical points `(N, d)`.
        Returns `(mu_max_std, sig_std, mu_trans, sig_trans)` each of shape `(N, M)`.
        """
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
        """
        Build joint observed points in standardized maximization space for EHVI/ParEGO.
        Returns `(pareto_front_std, ref_point_std, ideal_point_std)`.
        """
        m = len(specs)
        viable_obs = [o for o in self._observations if o.status != "pending_cycling" and o.is_viable]

        rows: List[List[float]] = []
        for obs in viable_obs:
            vals = []
            complete = True
            for spec in specs:
                fgp = gps[spec.name]
                t_val = spec.extract_transformed(obs)
                if t_val is None:
                    complete = False
                    break
                # For censored points, use the Tobit-EM posterior-consistent floor (at least raw bound)
                vals.append(spec.sign * ((t_val - fgp.y_mean) / fgp.y_std))
            if complete:
                rows.append(vals)

        if not rows:
            # Fallback to training targets of individual GPs if no single obs has all M metrics
            n_min = min(len(gps[s.name].y_imputed_trans) for s in specs)
            mat = np.column_stack([
                s.sign * ((gps[s.name].y_imputed_trans[:n_min] - gps[s.name].y_mean) / gps[s.name].y_std)
                for s in specs
            ])
        else:
            mat = np.asarray(rows, dtype=float)

        # Also incorporate any fantasy points appended beyond original observations
        for j, spec in enumerate(specs):
            fgp = gps[spec.name]
            n_orig = len(self._fitted_gps[spec.name].y_imputed_trans)
            if len(fgp.y_imputed_trans) > n_orig:
                n_extra = len(fgp.y_imputed_trans) - n_orig
                if j == 0:
                    extra_mat = np.empty((n_extra, m), dtype=float)
                extra_mat[:, j] = spec.sign * (
                    (fgp.y_imputed_trans[n_orig:] - fgp.y_mean) / fgp.y_std
                )
        if len(gps[specs[0].name].y_imputed_trans) > len(self._fitted_gps[specs[0].name].y_imputed_trans):
            mat = np.vstack([mat, extra_mat])

        mins = np.min(mat, axis=0)
        maxs = np.max(mat, axis=0)
        spans = np.maximum(maxs - mins, 1.0)
        ref_point = mins - 0.1 * spans
        ideal_point = maxs + 0.1 * spans
        pareto_front = compute_pareto_front(mat)
        return pareto_front, ref_point, ideal_point

    def _compute_physical_pareto_hypervolume(self) -> Optional[float]:
        """Compute monotonically consistent Pareto hypervolume on viable observations."""
        if not self._active_objective_specs:
            return None
        specs = self._active_objective_specs
        viable_obs = [o for o in self._observations if o.status != "pending_cycling" and o.is_viable]

        rows: List[List[float]] = []
        for obs in viable_obs:
            vals = []
            ok = True
            for spec in specs:
                tv = spec.extract_transformed(obs)
                if tv is None:
                    ok = False
                    break
                vals.append(spec.sign * tv)
            if ok:
                rows.append(vals)

        if not rows:
            return 0.0

        mat = np.asarray(rows, dtype=float)
        ref = np.empty(len(specs), dtype=float)
        for j, spec in enumerate(specs):
            col_min = float(np.min(mat[:, j]))
            col_span = max(float(np.max(mat[:, j]) - col_min), 1.0)
            if spec.ref_value is not None:
                fixed_ref = spec.sign * float(spec.ref_value)
                # Ensure reference point is always strictly below all observed points
                ref[j] = min(fixed_ref, col_min - 0.05 * col_span)
            else:
                ref[j] = col_min - 0.1 * col_span

        return round(compute_pareto_hypervolume(mat, ref), 6)

    def _compute_best_viable_score(self) -> Optional[float]:
        """Return best scalar performance merit across viable observations."""
        viable_obs = [o for o in self._observations if o.status != "pending_cycling" and o.is_viable]
        if not viable_obs:
            return None

        scores: List[float] = []
        for o in viable_obs:
            if o.performance_score is not None and math.isfinite(o.performance_score):
                scores.append(float(o.performance_score))
            elif (
                o.objectives.get("active_lifespan_hours") is not None
                and o.objectives.get("mean_overpotential_mv") is not None
            ):
                act_h = max(0.0, float(o.objectives["active_lifespan_hours"]))
                ov_mv = max(0.0, float(o.objectives["mean_overpotential_mv"]))
                scores.append(round(act_h / (1.0 + ov_mv / 50.0), 4))
            elif self._active_objective_specs:
                spec0 = self._active_objective_specs[0]
                tv = spec0.extract_transformed(o)
                if tv is not None:
                    scores.append(spec0.sign * tv)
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
        """
        Evaluate feasibility-weighted acquisition value for physical points `(N, d)`.
        Returns `(acq_values, used_ucb_baseline)` where `acq_values` is strictly non-negative
        before viability weighting so P(viable | x) ALWAYS penalizes failure zones.
        """
        mu_std, sig_std, _, _ = self._predict_surrogates(x_phys, gps, specs)
        p_viab = p_viab_override if p_viab_override is not None else self.predict_viability(x_phys)
        m = len(specs)
        used_base = 0.0 if ucb_baseline is None else float(ucb_baseline)

        if strategy_mode == "exploration":
            # Feasibility-Weighted UCB (beta = 2.5) scalarized with stratified Chebyshev weights
            beta = 2.5
            ucb_vec = mu_std + beta * sig_std
            if m == 1:
                raw_score = ucb_vec[:, 0]
            else:
                diff = ideal_std[None, :] - ucb_vec
                w_diff = diff * cheb_weight[None, :]
                raw_score = -(np.max(w_diff, axis=1) + 0.05 * np.sum(w_diff, axis=1))
            if ucb_baseline is None:
                used_base = float(np.min(raw_score)) - 1e-2
            pos_score = np.maximum(raw_score - used_base, 1e-6)
            return pos_score * p_viab, used_base

        if strategy_mode == "exploitation":
            # Feasibility-Weighted greedy EI / low-beta ParEGO (beta = 0.5)
            beta = 0.5
            if m == 1:
                f_best = float(np.max(pareto_front_std[:, 0])) if len(pareto_front_std) > 0 else 0.0
                ei = expected_improvement_1d(mu_std[:, 0], sig_std[:, 0], f_best=f_best, xi=0.0)
                if float(np.max(ei)) < 1e-10:
                    ucb_low = mu_std[:, 0] + beta * sig_std[:, 0]
                    if ucb_baseline is None:
                        used_base = float(np.min(ucb_low)) - 1e-2
                    return np.maximum(ucb_low - used_base, 1e-6) * p_viab, used_base
                return ei * p_viab, used_base

            # Multi-objective low-beta Augmented-Chebyshev ParEGO (QMC-EI + tiny low-beta tiebreak)
            def _cheb(y_mat: np.ndarray) -> np.ndarray:
                d_mat = ideal_std - y_mat
                wd = d_mat * cheb_weight
                return -(np.max(wd, axis=-1) + 0.05 * np.sum(wd, axis=-1))

            f_best_cheb = float(np.max(_cheb(pareto_front_std))) if len(pareto_front_std) > 0 else -10.0
            # qmc_z shape (S, M); samples shape (N, S, M)
            samples = mu_std[:, None, :] + sig_std[:, None, :] * qmc_z[None, :, :]
            s_vals = _cheb(samples)
            ei_parego = np.mean(np.maximum(s_vals - f_best_cheb, 0.0), axis=1)

            # Low-beta ParEGO UCB floor keeps SLSQP gradient informative even when EI saturates
            ucb_low_vec = mu_std + beta * sig_std
            ucb_cheb = _cheb(ucb_low_vec)
            if ucb_baseline is None:
                used_base = float(np.min(ucb_cheb)) - 1e-2
            tie = np.maximum(ucb_cheb - used_base, 1e-6)
            acq_raw = ei_parego + (1e-4 if float(np.max(ei_parego)) > 1e-9 else 1.0) * tie
            return acq_raw * p_viab, used_base

        # strategy_mode == "balanced":
        if m == 1:
            f_best = float(np.max(pareto_front_std[:, 0])) if len(pareto_front_std) > 0 else 0.0
            ei = expected_improvement_1d(mu_std[:, 0], sig_std[:, 0], f_best=f_best, xi=0.01)
            if float(np.max(ei)) < 1e-12:
                ucb = mu_std[:, 0] + 1.5 * sig_std[:, 0]
                if ucb_baseline is None:
                    used_base = float(np.min(ucb)) - 1e-2
                return np.maximum(ucb - used_base, 1e-6) * p_viab, used_base
            return ei * p_viab, used_base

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
                # Smooth ParEGO fallback if EHVI underflows
                d_mat = ideal_std[None, :] - (mu_std + 1.5 * sig_std)
                wd = d_mat * cheb_weight[None, :]
                raw = -(np.max(wd, axis=1) + 0.05 * np.sum(wd, axis=1))
                if ucb_baseline is None:
                    used_base = float(np.min(raw)) - 1e-2
                return np.maximum(raw - used_base, 1e-6) * p_viab, used_base
            return ehvi * p_viab, used_base

        # M >= 3 balanced: Stratified-weight Augmented-Chebyshev ParEGO QMC-EI
        d_pf = ideal_std - pareto_front_std
        wd_pf = d_pf * cheb_weight
        f_best_cheb = float(np.max(-(np.max(wd_pf, axis=-1) + 0.05 * np.sum(wd_pf, axis=-1)))) if len(pareto_front_std) > 0 else -10.0
        samples = mu_std[:, None, :] + sig_std[:, None, :] * qmc_z[None, :, :]
        d_s = ideal_std - samples
        wd_s = d_s * cheb_weight
        s_vals = -(np.max(wd_s, axis=-1) + 0.05 * np.sum(wd_s, axis=-1))
        ei_parego = np.mean(np.maximum(s_vals - f_best_cheb, 0.0), axis=1)
        return np.maximum(ei_parego, 1e-12) * p_viab, used_base

    # -----------------------------------------------------------------
    # Constrained SLSQP Geometry Helpers
    # -----------------------------------------------------------------

    def _build_slsqp_bounds_and_constraints(
        self,
        start_x_phys: np.ndarray,
    ) -> Tuple[List[Tuple[float, float]], List[LinearConstraint]]:
        """
        Build box bounds and exact `scipy.optimize.LinearConstraint`s in linear-normalized
        coordinates z in [0, 1]^d representing:
          - ESOL ceiling & box bounds
          - Linear stock-volume balance: c_add / C_add_stock + c_salt / C_salt_stock <= rhs
          - OT-2 `min_pipette_uL` floor on additive, salt, and diluent water
        """
        c = self.constraints
        lo_phys = self._phys_lows.copy()
        hi_phys = self._phys_highs.copy()
        v_tot = float(c.total_volume_uL)
        min_pip = float(c.min_pipette_uL)

        if c.enforce_min_pipette and min_pip > 0.0:
            if c.salt_stock_conc_M is not None:
                lo_phys[1] = max(lo_phys[1], (min_pip / v_tot) * float(c.salt_stock_conc_M))
            if c.additive_stock_conc_mM is not None:
                a_pip = (min_pip / v_tot) * float(c.additive_stock_conc_mM)
                # If starting on the positive branch (or lo > 0), enforce >= a_pip continuously
                if lo_phys[0] > 0.0 or float(start_x_phys[0]) > 1e-9:
                    if a_pip <= hi_phys[0]:
                        lo_phys[0] = max(lo_phys[0], a_pip)

        z_lo = np.clip(self._phys_to_linear_norm(lo_phys)[0], 0.0, 1.0)
        z_hi = np.clip(self._phys_to_linear_norm(hi_phys)[0], 0.0, 1.0)
        z_hi = np.maximum(z_lo, z_hi)
        bounds = [(float(z_lo[j]), float(z_hi[j])) for j in range(self.dim)]

        lin_constraints: List[LinearConstraint] = []
        if c.enforce_stock_balance and (
            c.additive_stock_conc_mM is not None or c.salt_stock_conc_M is not None
        ):
            span_0 = float(self._phys_highs[0] - self._phys_lows[0])
            span_1 = float(self._phys_highs[1] - self._phys_lows[1])
            a_row = np.zeros((1, self.dim), dtype=float)
            offset = 0.0
            if c.additive_stock_conc_mM is not None:
                ca = float(c.additive_stock_conc_mM)
                a_row[0, 0] = span_0 / ca
                offset += float(self._phys_lows[0]) / ca
            if c.salt_stock_conc_M is not None:
                cs = float(c.salt_stock_conc_M)
                a_row[0, 1] = span_1 / cs
                offset += float(self._phys_lows[1]) / cs

            rhs = 1.0
            if (
                c.enforce_min_pipette
                and min_pip > 0.0
                and c.additive_stock_conc_mM is not None
                and c.salt_stock_conc_M is not None
                and min_pip < v_tot
            ):
                # Enforce water >= min_pip continuously in interior (water == 0 vertices are in grid)
                rhs_pip = 1.0 - (min_pip / v_tot)
                # Only apply tightened water floor if start point satisfies it or has feasible interior
                if float(start_x_phys[0]) / float(c.additive_stock_conc_mM) + float(start_x_phys[1]) / float(c.salt_stock_conc_M) <= rhs_pip + 1e-6:
                    rhs = rhs_pip

            ub = rhs - offset
            if np.any(a_row > 0.0):
                lin_constraints.append(LinearConstraint(a_row, -np.inf, ub))

        return bounds, lin_constraints

    def _build_feasible_pool(self, seed: int) -> Tuple[np.ndarray, float]:
        """Build dense polytope-feasible Sobol grid + exact polytope vertices, and estimate feasible fraction."""
        rng = np.random.default_rng(seed)
        lows, highs = _tight_sampling_bounds(self.constraints)

        # Estimate feasible fraction over the full box [phys_lows, phys_highs]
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

        # Filter once more defensively and deduplicate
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

        # Compute min Euclidean distance from each pool point to excluded_z
        diff = pool_z[:, None, :] - excluded_z[None, :, :]
        min_dists = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))

        eff = float(min_dist_norm)
        for factor in (1.0, 0.5, 0.25, 0.1, 0.02, 1e-4):
            cand_dist = eff * factor
            mask = min_dists >= cand_dist
            if np.any(mask):
                return mask, cand_dist

        # Degenerate single-point feasible space: pick point farthest from excluded set
        best_idx = int(np.argmax(min_dists))
        mask = np.zeros(len(pool_z), dtype=bool)
        mask[best_idx] = True
        return mask, 0.0

    # -----------------------------------------------------------------
    # Candidate Proposal (.ask)
    # -----------------------------------------------------------------

    def ask(
        self,
        batch_size: int = 3,
        strategy: str = "balanced",
        seed: int = 42,
        min_dist_norm: float = 0.03,
        *,
        iteration_round: int = 1,
        start_sample_index: Optional[int] = None,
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

        if start_sample_index is None:
            start_sample_index = len(self._observations) + 1

        # Build dense feasible candidate pool + exact polytope vertices
        pool_phys, feasible_fraction = self._build_feasible_pool(seed=seed)
        pool_z = self._phys_to_linear_norm(pool_phys)

        # Prior coordinates to exclude (including pending_cycling so wet-lab Ask doesn't repeat in-flight vials!)
        excluded_list: List[np.ndarray] = [
            self._phys_to_linear_norm(self._obs_to_phys_vector(o))[0]
            for o in self._observations
        ]

        # Cold-start fallback when viable observations < max(3, d + 1)
        if self._is_cold_start or not self._active_objective_specs:
            chosen_points: List[FormulationPoint] = []
            suggestions: List[BOCandidateSuggestion] = []
            p_viab_pool = self.predict_viability(pool_phys)

            for b in range(batch_size):
                excl_arr = np.vstack(excluded_list) if excluded_list else np.zeros((0, self.dim))
                valid_mask, eff_dist = self._filter_by_distance(pool_z, excl_arr, min_dist_norm)
                valid_indices = np.where(valid_mask)[0]

                if len(excl_arr) > 0:
                    # Space-filling maximin weighted by viability probability so cold-start avoids known failure cliffs
                    diff = pool_z[valid_indices, None, :] - excl_arr[None, :, :]
                    min_d = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
                    score = min_d * p_viab_pool[valid_indices]
                    pick_local = int(np.argmax(score))
                    pick_idx = int(valid_indices[pick_local])
                else:
                    # Pure Sobol order across polytope-feasible pool
                    pick_idx = int(valid_indices[0])

                cand_phys = pool_phys[pick_idx]
                add_r, salt_r, temp_r = _round_point_preserving_feasibility(cand_phys, self.constraints)
                sample_id = f"S{start_sample_index + b:02d}"
                pt = FormulationPoint(
                    sample_id=sample_id,
                    additive_conc_mM=add_r,
                    salt_conc_M=salt_r,
                    temperature_C=temp_r,
                    point_type="sobol_cold_start",
                )
                chosen_points.append(pt)
                pt_vec = np.array([add_r, salt_r, temp_r], dtype=float) if self.dim == 3 else np.array([add_r, salt_r], dtype=float)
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
                        rationale=(
                            f"Cold-start space-filling Sobol candidate "
                            f"({len(viable_obs)}/{max(3, self.dim + 1)} viable obs)."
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

        # Active BO path
        specs = self._active_objective_specs
        m = len(specs)
        working_gps: Dict[str, _FittedObjectiveGP] = dict(self._fitted_gps)

        if strategy_mode == "balanced":
            acq_name = "feasible_ehvi" if m == 2 else ("feasible_ei" if m == 1 else "feasible_parego_ehvi")
            point_type = "bo_balanced"
        elif strategy_mode == "exploration":
            acq_name = "feasible_ucb"
            point_type = "bo_exploration"
        else:
            acq_name = "feasible_parego_ei" if m >= 2 else "feasible_ei"
            point_type = "bo_exploitation"

        cheb_weights = _stratified_simplex_weights(m, batch_size, seed=seed + 101)
        # Fixed deterministic QMC normal draws for multi-objective ParEGO EI (smooth for SLSQP)
        qmc_z = rng.standard_normal(size=(24, m))

        # Scale SLSQP restarts gracefully for large batches (q = 1..24) to guarantee < 200 ms latency
        n_slsqp = self.slsqp_restarts if batch_size <= 6 else (1 if batch_size <= 12 else 0)

        # Precompute viability probability across the entire feasible pool ONCE per batch
        p_viab_pool = self.predict_viability(pool_phys)

        chosen_points = []
        suggestions = []

        for b in range(batch_size):
            excl_arr = np.vstack(excluded_list) if excluded_list else np.zeros((0, self.dim))
            valid_mask, eff_dist = self._filter_by_distance(pool_z, excl_arr, min_dist_norm)
            valid_indices = np.where(valid_mask)[0]
            cand_pool_phys = pool_phys[valid_indices]

            pf_std, ref_std, ideal_std = self._build_joint_standardized_pareto(working_gps, specs)
            w_b = cheb_weights[b]

            # 1. Evaluate acquisition across entire feasible unmasked Sobol + vertex pool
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

            # Pick best feasible grid point and well-separated multi-start SLSQP seeds
            order_desc = np.argsort(-acq_grid)
            best_x = cand_pool_phys[int(order_desc[0])].copy()
            best_acq = float(acq_grid[int(order_desc[0])])

            slsqp_starts: List[np.ndarray] = []
            for idx_cand in order_desc[: min(64, len(order_desc))]:
                z_cand = self._phys_to_linear_norm(cand_pool_phys[int(idx_cand)])[0]
                if not slsqp_starts or all(
                    float(np.linalg.norm(z_cand - self._phys_to_linear_norm(s)[0])) > 0.08
                    for s in slsqp_starts
                ):
                    slsqp_starts.append(cand_pool_phys[int(idx_cand)].copy())
                    if len(slsqp_starts) >= n_slsqp:
                        break

            # 2. Local continuous constrained polish with SLSQP + LinearConstraint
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

            for start_x in slsqp_starts:
                z0 = np.clip(self._phys_to_linear_norm(start_x)[0], 0.0, 1.0)
                slsqp_bounds, lin_cons = self._build_slsqp_bounds_and_constraints(start_x)
                # Ensure z0 lies within tightened SLSQP bounds
                z0 = np.array(
                    [min(max(float(z0[j]), slsqp_bounds[j][0]), slsqp_bounds[j][1]) for j in range(self.dim)],
                    dtype=float,
                )
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        res = minimize(
                            _neg_acq_z,
                            z0,
                            method="SLSQP",
                            bounds=slsqp_bounds,
                            constraints=lin_cons,
                            options={"maxiter": 12, "ftol": 1e-3},
                        )
                    if res.x is not None and np.all(np.isfinite(res.x)):
                        x_opt = self._linear_norm_to_phys(res.x)[0]
                        temp_opt = float(x_opt[2]) if self.dim == 3 else None
                        if is_point_feasible(float(x_opt[0]), float(x_opt[1]), self.constraints, temperature_C=temp_opt):
                            z_opt = self._phys_to_linear_norm(x_opt)[0]
                            far_enough = (
                                len(excl_arr) == 0
                                or float(np.min(np.linalg.norm(excl_arr - z_opt[None, :], axis=1))) >= eff_dist
                            )
                            if far_enough:
                                val_opt = -_neg_acq_z(z_opt)
                                if val_opt > best_acq:
                                    best_acq = val_opt
                                    best_x = x_opt.copy()
                except Exception:
                    continue

            # 3. Boundary-preserving rounding + strict final feasibility check
            add_r, salt_r, temp_r = _round_point_preserving_feasibility(best_x, self.constraints)
            final_vec = (
                np.array([add_r, salt_r, temp_r], dtype=float)
                if self.dim == 3
                else np.array([add_r, salt_r], dtype=float)
            )
            # Re-verify distance after rounding (fall back to unrounded best_x or grid point if rounding collided)
            final_z = self._phys_to_linear_norm(final_vec)[0]
            if (
                not is_point_feasible(add_r, salt_r, self.constraints, temperature_C=temp_r)
                or (
                    len(excl_arr) > 0
                    and eff_dist > 0.0
                    and float(np.min(np.linalg.norm(excl_arr - final_z[None, :], axis=1))) < 0.5 * eff_dist
                )
            ):
                add_r, salt_r, temp_r = _round_point_preserving_feasibility(
                    cand_pool_phys[int(order_desc[0])], self.constraints
                )
                final_vec = (
                    np.array([add_r, salt_r, temp_r], dtype=float)
                    if self.dim == 3
                    else np.array([add_r, salt_r], dtype=float)
                )
                final_z = self._phys_to_linear_norm(final_vec)[0]

            # Evaluate ORIGINAL (non-fantasy) surrogate posterior for clean interpretable diagnostics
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

            sample_id = f"S{start_sample_index + b:02d}"
            chosen_points.append(
                FormulationPoint(
                    sample_id=sample_id,
                    additive_conc_mM=add_r,
                    salt_conc_M=salt_r,
                    temperature_C=temp_r,
                    point_type=point_type,
                )
            )

            pred_means = {
                specs[j].name: round(float(orig_mu_t[0, j]), 4) for j in range(m)
            }
            pred_stds = {
                specs[j].name: round(float(orig_sig_t[0, j]), 4) for j in range(m)
            }
            pred_summary = ", ".join(
                f"{specs[j].label}={pred_means[specs[j].name]:.2f}±{pred_stds[specs[j].name]:.2f}"
                for j in range(m)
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
                    rationale=f"{acq_name} ({strategy_mode}): {pred_summary}; P(viable)={p_viab_final:.2f}.",
                )
            )

            excluded_list.append(final_z)

            # 4. Kriging Believer fantasy update for remaining batch members
            if b + 1 < batch_size:
                u_final = self._phys_to_gp_space(final_vec)
                next_gps: Dict[str, _FittedObjectiveGP] = {}
                for spec in specs:
                    fgp = working_gps[spec.name]
                    mu_n_fant, _ = fgp._predict_norm(u_final)
                    next_gps[spec.name] = fgp.clone_with_fantasy(
                        u_new=u_final[0],
                        y_new_norm=float(mu_n_fant[0]),
                    )
                working_gps = next_gps

        # Assemble rich round-level BODiagnostics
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
        diagnostics = BODiagnostics(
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

        Array shape convention for 2D grids: `(grid_size, grid_size)` indexed as `[salt_idx, add_idx]`
        matching Plotly `Heatmap(x=additive_grid_mM, y=salt_grid_M, z=...)`.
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
