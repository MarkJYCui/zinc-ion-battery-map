"""Formulation utility functions for liquid handling, volumetric balance, and physical feasibility polytopes.

Single source of truth for formulation constraints shared across:
- Phase 2 DoE sampling (LHS, Sobol, CCD)
- Phase 2 Constrained Bayesian Optimization (`optimization/bo_engine.py`)
- Phase 2 Robotic Liquid Handling (`optimization/dispenser.py`)
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import qmc

from core.exceptions import OversaturatedFormulationWarning
from models import FormulationConstraints


def _validate_finite_float(val: Any, name: str, *, allow_zero: bool = True) -> float:
    """Validate that a numeric input is a finite, non-boolean float meeting positivity rules."""
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if allow_zero:
        if f < 0.0:
            raise ValueError(f"{name} must be >= 0, got {f}")
    else:
        if f <= 0.0:
            raise ValueError(f"{name} must be > 0, got {f}")
    return f


class Component:
    """Representation of a liquid stock component."""

    def __init__(self, volume: float, name: str = ""):
        self.volume = _validate_finite_float(volume, "Component.volume", allow_zero=True)
        self.name = name


def calculate_diluent_volume(
    stock_components: Sequence[Any],
    target_vol: float,
    *,
    strict: bool = False,
) -> float:
    """
    Calculate required diluent volume given stock component volumes and target total volume.

    Args:
        stock_components: Sequence of components with a `.volume` attribute (or numeric volumes).
        target_vol: Target total volume (e.g., in uL). Must be finite and strictly > 0.
        strict: If True, raise ValueError instead of clamping when stock components exceed target_vol.

    Returns:
        Required diluent volume in uL (rounded to 3 decimal places). When `strict=False`, clamps
        oversaturated formulations to 0.0 and emits OversaturatedFormulationWarning.
    """
    target = _validate_finite_float(target_vol, "target_vol", allow_zero=False)

    total_stock_vol = 0.0
    for idx, component in enumerate(stock_components):
        raw_vol = getattr(component, "volume", component)
        vol = _validate_finite_float(raw_vol, f"stock_components[{idx}]", allow_zero=True)
        total_stock_vol += vol

    diluent_required = target - total_stock_vol

    # Absorb negligible floating-point rounding epsilon around exact balance
    if -1e-9 <= diluent_required < 0.0:
        diluent_required = 0.0
    elif diluent_required < -1e-9:
        msg = (
            f"Target volume ({target} uL) exceeded by stock components ({round(total_stock_vol, 4)} uL). "
            f"Clamping diluent volume to 0.0."
        )
        if strict:
            raise ValueError(
                f"Target volume ({target} uL) exceeded by stock components ({round(total_stock_vol, 4)} uL); "
                f"negative diluent ({round(diluent_required, 4)} uL) is physically infeasible."
            )
        warnings.warn(msg, OversaturatedFormulationWarning, stacklevel=2)
        diluent_required = 0.0

    return round(diluent_required, 3)


def compute_dispense_volumes(
    c_add_mM: float,
    c_salt_M: float,
    constraints: FormulationConstraints,
) -> Dict[str, Optional[float]]:
    """
    Compute exact unrounded robotic dispensing volumes (uL) and stock volume fraction for a point.

    Returns dict with keys:
        - `additive_stock_uL` (None if `additive_stock_conc_mM` is unset)
        - `salt_stock_uL` (None if `salt_stock_conc_M` is unset)
        - `water_uL` (None unless both stocks are set)
        - `stock_fraction` (sum of known `c_i / C_stock_i` fractions, or None if neither stock is set)
    """
    c_add = _validate_finite_float(c_add_mM, "c_add_mM", allow_zero=True)
    c_salt = _validate_finite_float(c_salt_M, "c_salt_M", allow_zero=True)
    v_tot = float(constraints.total_volume_uL)

    f_add: Optional[float] = None
    v_add: Optional[float] = None
    if constraints.additive_stock_conc_mM is not None:
        f_add = c_add / float(constraints.additive_stock_conc_mM)
        v_add = f_add * v_tot

    f_salt: Optional[float] = None
    v_salt: Optional[float] = None
    if constraints.salt_stock_conc_M is not None:
        f_salt = c_salt / float(constraints.salt_stock_conc_M)
        v_salt = f_salt * v_tot

    stock_fraction: Optional[float] = None
    if f_add is not None or f_salt is not None:
        stock_fraction = (f_add or 0.0) + (f_salt or 0.0)

    v_water: Optional[float] = None
    if v_add is not None and v_salt is not None:
        v_water = v_tot - v_add - v_salt

    return {
        "additive_stock_uL": v_add,
        "salt_stock_uL": v_salt,
        "water_uL": v_water,
        "stock_fraction": stock_fraction,
    }


def max_feasible_additive_mM(
    c_salt_M: float,
    constraints: FormulationConstraints,
) -> float:
    """Return the maximum physically feasible additive concentration (mM) at a given salt molarity."""
    c_salt = _validate_finite_float(c_salt_M, "c_salt_M", allow_zero=True)
    hi = float(constraints.effective_additive_max_mM)

    if constraints.enforce_stock_balance and constraints.additive_stock_conc_mM is not None:
        c_add_stock = float(constraints.additive_stock_conc_mM)
        if constraints.salt_stock_conc_M is not None:
            rem_frac = max(0.0, 1.0 - (c_salt / float(constraints.salt_stock_conc_M)))
            hi = min(hi, rem_frac * c_add_stock)
        else:
            hi = min(hi, c_add_stock)

    return max(0.0, hi)


def check_point_feasibility(
    c_add: float,
    c_salt: float,
    constraints: FormulationConstraints,
    temperature_C: Optional[float] = None,
    *,
    tol: float = 1e-9,
) -> Tuple[bool, List[str]]:
    """
    Evaluate physical feasibility of a candidate formulation against `FormulationConstraints`.

    Checks:
      (a) Box bounds & gated Delaney ESOL 80% solubility ceiling (plus optional temperature bounds).
      (b) Linear stock-volume balance: `c_add / C_add_stock + c_salt / C_salt_stock <= 1.0`
          (when `constraints.enforce_stock_balance` is True and stock(s) are set).
      (c) OT-2 minimum pipetting floor (`min_pipette_uL`, default 5.0 uL):
          - `c_add == 0` or `v_add >= min_pipette_uL`
          - `v_salt >= min_pipette_uL`
          - `v_water == 0` or `v_water >= min_pipette_uL`
          (when `constraints.enforce_min_pipette` is True and stock(s) are set).

    Returns:
        `(is_feasible, list_of_violation_messages)`
    """
    reasons: List[str] = []

    if isinstance(c_add, bool) or not isinstance(c_add, (int, float, np.number)) or not math.isfinite(float(c_add)):
        return False, [f"Non-finite additive concentration: {c_add!r}"]
    if isinstance(c_salt, bool) or not isinstance(c_salt, (int, float, np.number)) or not math.isfinite(float(c_salt)):
        return False, [f"Non-finite salt concentration: {c_salt!r}"]

    x_add = float(c_add)
    x_salt = float(c_salt)

    # (a) Box bounds + gated ESOL 80% solubility ceiling
    if x_add < constraints.additive_min_mM - tol:
        reasons.append(
            f"additive_conc_mM ({x_add:.4g}) < additive_min_mM ({constraints.additive_min_mM:.4g})"
        )
    if x_add > constraints.additive_max_mM + tol:
        reasons.append(
            f"additive_conc_mM ({x_add:.4g}) > additive_max_mM ({constraints.additive_max_mM:.4g})"
        )
    if (
        constraints.solubility_applicable
        and constraints.solubility_ceiling_mM is not None
        and x_add > constraints.solubility_ceiling_mM + tol
    ):
        reasons.append(
            f"additive_conc_mM ({x_add:.4g}) exceeds ESOL 80% ceiling ({constraints.solubility_ceiling_mM:.4g})"
        )

    if x_salt < constraints.salt_min_M - tol:
        reasons.append(f"salt_conc_M ({x_salt:.4g}) < salt_min_M ({constraints.salt_min_M:.4g})")
    if x_salt > constraints.salt_max_M + tol:
        reasons.append(f"salt_conc_M ({x_salt:.4g}) > salt_max_M ({constraints.salt_max_M:.4g})")

    if temperature_C is not None:
        if isinstance(temperature_C, bool) or not math.isfinite(float(temperature_C)):
            reasons.append(f"Non-finite temperature_C: {temperature_C!r}")
        elif constraints.temperature_min_C is not None and constraints.temperature_max_C is not None:
            t_val = float(temperature_C)
            if t_val < constraints.temperature_min_C - tol or t_val > constraints.temperature_max_C + tol:
                reasons.append(
                    f"temperature_C ({t_val:.4g}) outside [{constraints.temperature_min_C:.4g}, {constraints.temperature_max_C:.4g}]"
                )

    v_tot = float(constraints.total_volume_uL)
    min_pip = float(constraints.min_pipette_uL)
    c_add_stock = constraints.additive_stock_conc_mM
    c_salt_stock = constraints.salt_stock_conc_M

    f_add = (x_add / float(c_add_stock)) if c_add_stock is not None else None
    f_salt = (x_salt / float(c_salt_stock)) if c_salt_stock is not None else None

    # (b) Coupled linear stock-volume balance
    if constraints.enforce_stock_balance and (f_add is not None or f_salt is not None):
        stock_sum = (f_add or 0.0) + (f_salt or 0.0)
        if stock_sum > 1.0 + tol:
            reasons.append(
                f"Stock volume fraction ({stock_sum:.4f}) exceeds 1.0 (negative diluent balance)"
            )

    # (c) OT-2 minimum pipetting volume floor
    if constraints.enforce_min_pipette and min_pip > 0.0:
        if f_add is not None:
            v_add = f_add * v_tot
            if x_add > tol and v_add < min_pip - tol:
                reasons.append(
                    f"Additive stock dispense volume ({v_add:.3f} uL) < min_pipette_uL ({min_pip:.3g} uL)"
                )
        if f_salt is not None:
            v_salt = f_salt * v_tot
            if v_salt < min_pip - tol:
                reasons.append(
                    f"Salt stock dispense volume ({v_salt:.3f} uL) < min_pipette_uL ({min_pip:.3g} uL)"
                )
        if f_add is not None and f_salt is not None:
            v_water = v_tot * (1.0 - f_add - f_salt)
            # Treat near-zero (<= 1e-6 uL) as exact 0 uL water (permitted)
            if 1e-6 < v_water < min_pip - tol:
                reasons.append(
                    f"Diluent water dispense volume ({v_water:.3f} uL) < min_pipette_uL ({min_pip:.3g} uL)"
                )

    return len(reasons) == 0, reasons


def is_point_feasible(
    c_add: float,
    c_salt: float,
    constraints: FormulationConstraints,
    temperature_C: Optional[float] = None,
    *,
    tol: float = 1e-9,
) -> bool:
    """Return True iff `(c_add, c_salt[, temperature_C])` satisfies all active FormulationConstraints."""
    ok, _ = check_point_feasibility(c_add, c_salt, constraints, temperature_C=temperature_C, tol=tol)
    return ok


def is_points_feasible_batch(
    points: np.ndarray,
    constraints: FormulationConstraints,
    *,
    tol: float = 1e-9,
) -> np.ndarray:
    """
    Vectorized feasibility predicate over an `(N, d)` array (`d=2` or `d=3`).

    Columns:
      - col 0: `additive_conc_mM`
      - col 1: `salt_conc_M`
      - col 2 (optional): `temperature_C`
    """
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D array with >= 2 columns, got shape {arr.shape}")

    n = arr.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)

    x_add = arr[:, 0]
    x_salt = arr[:, 1]

    mask = np.all(np.isfinite(arr), axis=1)

    # (a) Box + gated ESOL ceiling
    eff_add_max = float(constraints.effective_additive_max_mM)
    mask &= (x_add >= float(constraints.additive_min_mM) - tol) & (x_add <= eff_add_max + tol)
    mask &= (x_salt >= float(constraints.salt_min_M) - tol) & (x_salt <= float(constraints.salt_max_M) + tol)

    if arr.shape[1] >= 3 and constraints.temperature_min_C is not None and constraints.temperature_max_C is not None:
        x_temp = arr[:, 2]
        mask &= (x_temp >= float(constraints.temperature_min_C) - tol) & (
            x_temp <= float(constraints.temperature_max_C) + tol
        )

    v_tot = float(constraints.total_volume_uL)
    min_pip = float(constraints.min_pipette_uL)
    c_add_stock = constraints.additive_stock_conc_mM
    c_salt_stock = constraints.salt_stock_conc_M

    f_add = (x_add / float(c_add_stock)) if c_add_stock is not None else None
    f_salt = (x_salt / float(c_salt_stock)) if c_salt_stock is not None else None

    # (b) Linear stock-volume balance
    if constraints.enforce_stock_balance and (f_add is not None or f_salt is not None):
        stock_sum = (f_add if f_add is not None else 0.0) + (f_salt if f_salt is not None else 0.0)
        mask &= stock_sum <= 1.0 + tol

    # (c) Minimum pipetting floor
    if constraints.enforce_min_pipette and min_pip > 0.0:
        if f_add is not None:
            v_add = f_add * v_tot
            mask &= (x_add <= tol) | (v_add >= min_pip - tol)
        if f_salt is not None:
            v_salt = f_salt * v_tot
            mask &= v_salt >= min_pip - tol
        if f_add is not None and f_salt is not None:
            v_water = v_tot * (1.0 - f_add - f_salt)
            mask &= (v_water <= 1e-6) | (v_water >= min_pip - tol)

    return mask


def compute_polytope_vertices(constraints: FormulationConstraints) -> np.ndarray:
    """
    Compute exact feasible corner/intersection vertices of the 2D `(c_add, c_salt)` polytope
    (and replicate at temperature min/mid/max when temperature is active).
    """
    add_lo = float(constraints.additive_min_mM)
    add_hi = float(constraints.effective_additive_max_mM)
    salt_lo = float(constraints.salt_min_M)
    salt_hi = float(constraints.salt_max_M)

    c_add_stock = constraints.additive_stock_conc_mM
    c_salt_stock = constraints.salt_stock_conc_M
    v_tot = float(constraints.total_volume_uL)
    min_pip = float(constraints.min_pipette_uL)

    add_vals = {add_lo, add_hi}
    salt_vals = {salt_lo, salt_hi}

    if constraints.enforce_min_pipette and min_pip > 0.0:
        if c_add_stock is not None:
            a_pip = (min_pip / v_tot) * float(c_add_stock)
            if add_lo <= a_pip <= add_hi:
                add_vals.add(a_pip)
        if c_salt_stock is not None:
            s_pip = (min_pip / v_tot) * float(c_salt_stock)
            if salt_lo <= s_pip <= salt_hi:
                salt_vals.add(s_pip)

    candidates_2d: List[Tuple[float, float]] = []
    for a in add_vals:
        for s in salt_vals:
            candidates_2d.append((a, s))

    # Intersections with linear stock-balance line(s):
    # (1) f_add + f_salt = 1.0  (water = 0 uL)
    # (2) f_add + f_salt = 1.0 - min_pip / v_tot (water = min_pip uL)
    if c_add_stock is not None and c_salt_stock is not None:
        ca = float(c_add_stock)
        cs = float(c_salt_stock)
        rhs_levels = [1.0]
        if constraints.enforce_min_pipette and 0.0 < min_pip < v_tot:
            rhs_levels.append(1.0 - (min_pip / v_tot))
        for rhs in rhs_levels:
            for s in salt_vals:
                a_int = (rhs - s / cs) * ca
                if add_lo - 1e-9 <= a_int <= add_hi + 1e-9:
                    candidates_2d.append((min(max(a_int, add_lo), add_hi), s))
            for a in add_vals:
                s_int = (rhs - a / ca) * cs
                if salt_lo - 1e-9 <= s_int <= salt_hi + 1e-9:
                    candidates_2d.append((a, min(max(s_int, salt_lo), salt_hi)))

    # Deduplicate 2D candidates
    unique_2d: List[Tuple[float, float]] = []
    for pt in candidates_2d:
        if not any(abs(pt[0] - u[0]) < 1e-9 and abs(pt[1] - u[1]) < 1e-9 for u in unique_2d):
            unique_2d.append(pt)

    if constraints.include_temperature:
        t_lo = float(constraints.temperature_min_C)
        t_hi = float(constraints.temperature_max_C)
        arr = np.array([(a, s, t) for (a, s) in unique_2d for t in (t_lo, t_hi)], dtype=float)
    else:
        arr = np.array(unique_2d, dtype=float) if unique_2d else np.zeros((0, 2), dtype=float)

    if len(arr) == 0:
        return arr

    feas_mask = is_points_feasible_batch(arr, constraints)
    return arr[feas_mask]


def _tight_sampling_bounds(constraints: FormulationConstraints) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a tight bounding box containing the continuous feasible polytope."""
    add_lo = float(constraints.additive_min_mM)
    add_hi = float(constraints.effective_additive_max_mM)
    salt_lo = float(constraints.salt_min_M)
    salt_hi = float(constraints.salt_max_M)

    v_tot = float(constraints.total_volume_uL)
    min_pip = float(constraints.min_pipette_uL)
    c_add_stock = constraints.additive_stock_conc_mM
    c_salt_stock = constraints.salt_stock_conc_M

    if constraints.enforce_min_pipette and min_pip > 0.0:
        if c_salt_stock is not None:
            salt_lo = max(salt_lo, (min_pip / v_tot) * float(c_salt_stock))
        if c_add_stock is not None and add_lo > 0.0:
            add_lo = max(add_lo, (min_pip / v_tot) * float(c_add_stock))

    if constraints.enforce_stock_balance:
        if c_add_stock is not None:
            ca = float(c_add_stock)
            if c_salt_stock is not None:
                rem = max(0.0, 1.0 - (salt_lo / float(c_salt_stock)))
                add_hi = min(add_hi, rem * ca)
            else:
                add_hi = min(add_hi, ca)
        if c_salt_stock is not None:
            cs = float(c_salt_stock)
            if c_add_stock is not None:
                rem = max(0.0, 1.0 - (add_lo / float(c_add_stock)))
                salt_hi = min(salt_hi, rem * cs)
            else:
                salt_hi = min(salt_hi, cs)

    if constraints.include_temperature:
        lows = np.array([add_lo, salt_lo, float(constraints.temperature_min_C)], dtype=float)
        highs = np.array([add_hi, salt_hi, float(constraints.temperature_max_C)], dtype=float)
    else:
        lows = np.array([add_lo, salt_lo], dtype=float)
        highs = np.array([add_hi, salt_hi], dtype=float)

    return lows, highs


def _select_maximin_subset(pool: np.ndarray, n_select: int, lows: np.ndarray, highs: np.ndarray) -> np.ndarray:
    """Greedily pick `n_select` well-spread points from `pool` in normalized coordinates."""
    if len(pool) <= n_select:
        return pool.copy()

    spans = np.where((highs - lows) > 1e-12, highs - lows, 1.0)
    norm_pool = (pool - lows) / spans

    # Start with the point closest to the centroid of the feasible pool
    centroid = np.mean(norm_pool, axis=0)
    first_idx = int(np.argmin(np.sum((norm_pool - centroid) ** 2, axis=1)))
    chosen = [first_idx]

    min_sq_dists = np.sum((norm_pool - norm_pool[first_idx]) ** 2, axis=1)
    min_sq_dists[first_idx] = -1.0

    for _ in range(1, n_select):
        next_idx = int(np.argmax(min_sq_dists))
        if min_sq_dists[next_idx] <= 0.0:
            # Remaining points are duplicates; fill sequentially from unselected indices
            remaining = [idx for idx in range(len(pool)) if idx not in set(chosen)]
            chosen.extend(remaining[: n_select - len(chosen)])
            break
        chosen.append(next_idx)
        new_sq_dists = np.sum((norm_pool - norm_pool[next_idx]) ** 2, axis=1)
        min_sq_dists = np.minimum(min_sq_dists, new_sq_dists)
        min_sq_dists[next_idx] = -1.0

    return pool[chosen]


def sample_feasible_candidates(
    constraints: FormulationConstraints,
    n_samples: int,
    method: str = "sobol",
    seed: int = 42,
    *,
    max_oversample_rounds: int = 10,
) -> np.ndarray:
    """
    Generate `n_samples` space-filling Sobol or Latin Hypercube candidates strictly inside the
    physical feasibility polytope defined by `FormulationConstraints`.

    - Preserves exact 1-sample-per-stratum marginal stratification for `method='lhs'` whenever the
      bounding box is unconstrained (all stratified draws are feasible).
    - Uses power-of-2 scrambled Sobol draws (`scipy.stats.qmc.Sobol.random_base2`) for `method='sobol'`
      (and constrained oversampling), avoiding non-power-of-2 balance warnings.
    - Raises `ValueError` if `n_samples <= 0`, `method` is unsupported, or no feasible region exists.
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples <= 0:
        raise ValueError(f"n_samples must be a positive integer, got {n_samples!r}")

    m_low = (method or "sobol").strip().lower()
    if m_low in ("latin_hypercube", "latin hypercube"):
        m_low = "lhs"
    if m_low not in ("sobol", "lhs"):
        raise ValueError(f"Unsupported sampling method '{method}'. Expected 'sobol' or 'lhs'.")

    d = 3 if constraints.include_temperature else 2
    lows, highs = _tight_sampling_bounds(constraints)
    rng = np.random.default_rng(seed)

    # Check whether the continuous bounding box is valid
    if np.any(lows > highs + 1e-9):
        verts = compute_polytope_vertices(constraints)
        if len(verts) == 0:
            raise ValueError(
                "No feasible formulation exists under the given FormulationConstraints "
                "(check solubility ceiling, stock concentrations, and min_pipette_uL)."
            )
        if len(verts) >= n_samples:
            return _select_maximin_subset(verts, n_samples, np.min(verts, axis=0), np.max(verts, axis=0))
        # Repeat vertices if fewer distinct corners than requested
        idx = np.arange(n_samples) % len(verts)
        return verts[idx]

    highs = np.maximum(lows, highs)

    # Fast path for LHS: try exact stratified LHS first so marginal stratification is strictly preserved
    if m_low == "lhs":
        strata = np.linspace(0.0, 1.0, n_samples + 1)
        offsets = rng.uniform(0.0, 1.0, size=(n_samples, d))
        u_lhs = np.zeros((n_samples, d), dtype=float)
        for col in range(d):
            bins = strata[:-1] + offsets[:, col] * (strata[1:] - strata[:-1])
            rng.shuffle(bins)
            u_lhs[:, col] = bins
        pts_lhs = lows + u_lhs * (highs - lows)
        if np.all(is_points_feasible_batch(pts_lhs, constraints)):
            return pts_lhs

    # Scrambled Sobol sampling with power-of-2 cumulative doubling (so num_generated is ALWAYS 2^k)
    sobol = qmc.Sobol(d=d, scramble=True, seed=int(rng.integers(0, 2**31 - 1)))
    feasible_chunks: List[np.ndarray] = []
    total_feasible = 0
    target_pool = n_samples if m_low == "sobol" else max(n_samples * 8, 64)

    base_pow = max(4, math.ceil(math.log2(max(n_samples * 2, 16))))
    for round_idx in range(max_oversample_rounds):
        # Round 0 draws 2^base_pow (total 2^base_pow);
        # Round r>=1 draws 2^(base_pow + r - 1) so cumulative total is always 2^(base_pow + r).
        m_pow = base_pow if round_idx == 0 else base_pow + (round_idx - 1)
        if m_pow > 14:
            # Start a fresh scrambled Sobol stream capped at 16,384 points per batch
            sobol = qmc.Sobol(d=d, scramble=True, seed=int(rng.integers(0, 2**31 - 1)))
            m_pow = 14
        u = sobol.random_base2(m=m_pow)
        pts = lows + u * (highs - lows)
        mask = is_points_feasible_batch(pts, constraints)
        if np.any(mask):
            chunk = pts[mask]
            feasible_chunks.append(chunk)
            total_feasible += len(chunk)
            if total_feasible >= target_pool:
                break

    if total_feasible == 0:
        verts = compute_polytope_vertices(constraints)
        if len(verts) == 0:
            raise ValueError(
                "No feasible formulation exists under the given FormulationConstraints "
                "(check solubility ceiling, stock concentrations, and min_pipette_uL)."
            )
        feasible_pool = verts
    else:
        feasible_pool = np.vstack(feasible_chunks)

    if len(feasible_pool) >= n_samples:
        if m_low == "sobol":
            # First n_samples points of a scrambled Sobol sequence restricted to the feasible polytope
            return feasible_pool[:n_samples]
        return _select_maximin_subset(feasible_pool, n_samples, lows, highs)

    # Fewer feasible points than n_samples (e.g., degenerate single-point feasible set)
    verts = compute_polytope_vertices(constraints)
    if len(verts) > 0:
        feasible_pool = np.vstack([feasible_pool, verts])
    if len(feasible_pool) >= n_samples:
        return _select_maximin_subset(feasible_pool, n_samples, lows, highs)
    idx = np.arange(n_samples) % len(feasible_pool)
    return feasible_pool[idx]
