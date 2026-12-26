"""Formulation utility functions for liquid handling, volumetric balance, and physical feasibility polytopes.

Single source of truth for formulation constraints shared across:
- Phase 2 DoE sampling (LHS, Sobol, CCD)
- Phase 2 Constrained Bayesian Optimization (`optimization/bo_engine.py`)
- Phase 2 Robotic Liquid Handling (`optimization/dispenser.py`)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import LinearConstraint
from scipy.stats import qmc

from core.exceptions import OversaturatedFormulationWarning
from models import FormulatedCellResult, FormulationConstraints, OptimizationObservation

DEFAULT_FEASIBILITY_TOL: float = 1e-9
WATER_ZERO_EPS_UL: float = 1e-6


def validate_finite_float(val: Any, name: str, *, allow_zero: bool = True) -> float:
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


_validate_finite_float = validate_finite_float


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


@dataclass(frozen=True)
class _FeasibilityThresholds:
    """Canonical extracted thresholds shared by scalar and vectorized feasibility predicates."""

    add_min: float
    add_box_max: float
    solubility_ceiling: Optional[float]
    eff_add_max: float
    salt_min: float
    salt_max: float
    temp_bounds: Optional[Tuple[float, float]]
    total_volume_uL: float
    min_pipette_uL: float
    add_stock_mM: Optional[float]
    salt_stock_M: Optional[float]
    enforce_stock_balance: bool
    enforce_min_pipette: bool


@dataclass(frozen=True)
class _FeasibilityEval:
    """Per-rule boolean violation masks and intermediate dispense volumes for an `(N, d)` batch."""

    finite_ok: np.ndarray
    add_below_min: np.ndarray
    add_above_box_max: np.ndarray
    add_above_esol: np.ndarray
    salt_below_min: np.ndarray
    salt_above_max: np.ndarray
    temp_out_of_bounds: np.ndarray
    stock_exceeded: np.ndarray
    add_below_pipette: np.ndarray
    salt_below_pipette: np.ndarray
    water_in_dead_band: np.ndarray
    stock_sum: Optional[np.ndarray]
    v_add: Optional[np.ndarray]
    v_salt: Optional[np.ndarray]
    v_water: Optional[np.ndarray]

    @property
    def is_feasible(self) -> np.ndarray:
        return np.asarray(
            self.finite_ok
            & ~self.add_below_min
            & ~self.add_above_box_max
            & ~self.add_above_esol
            & ~self.salt_below_min
            & ~self.salt_above_max
            & ~self.temp_out_of_bounds
            & ~self.stock_exceeded
            & ~self.add_below_pipette
            & ~self.salt_below_pipette
            & ~self.water_in_dead_band,
            dtype=bool,
        )


def _extract_feasibility_thresholds(constraints: FormulationConstraints) -> _FeasibilityThresholds:
    sol_ceiling = (
        float(constraints.solubility_ceiling_mM)
        if (constraints.solubility_applicable and constraints.solubility_ceiling_mM is not None)
        else None
    )
    temp_bounds = (
        (float(constraints.temperature_min_C), float(constraints.temperature_max_C))
        if (constraints.temperature_min_C is not None and constraints.temperature_max_C is not None)
        else None
    )
    return _FeasibilityThresholds(
        add_min=float(constraints.additive_min_mM),
        add_box_max=float(constraints.additive_max_mM),
        solubility_ceiling=sol_ceiling,
        eff_add_max=float(constraints.effective_additive_max_mM),
        salt_min=float(constraints.salt_min_M),
        salt_max=float(constraints.salt_max_M),
        temp_bounds=temp_bounds,
        total_volume_uL=float(constraints.total_volume_uL),
        min_pipette_uL=float(constraints.min_pipette_uL),
        add_stock_mM=(
            float(constraints.additive_stock_conc_mM)
            if constraints.additive_stock_conc_mM is not None
            else None
        ),
        salt_stock_M=(
            float(constraints.salt_stock_conc_M)
            if constraints.salt_stock_conc_M is not None
            else None
        ),
        enforce_stock_balance=bool(constraints.enforce_stock_balance),
        enforce_min_pipette=bool(constraints.enforce_min_pipette),
    )


def _evaluate_feasibility_flags(
    arr: np.ndarray,
    thresholds: _FeasibilityThresholds,
    tol: float,
) -> _FeasibilityEval:
    """Single source of truth evaluating all physical feasibility rules on `(N, d)` coordinates."""
    n = arr.shape[0]
    zeros_bool = np.zeros(n, dtype=bool)
    x_add = arr[:, 0]
    x_salt = arr[:, 1]

    finite_ok = np.all(np.isfinite(arr), axis=1)
    add_below_min = x_add < thresholds.add_min - tol
    add_above_box_max = x_add > thresholds.add_box_max + tol
    add_above_esol = (
        x_add > thresholds.solubility_ceiling + tol
        if thresholds.solubility_ceiling is not None
        else zeros_bool
    )
    salt_below_min = x_salt < thresholds.salt_min - tol
    salt_above_max = x_salt > thresholds.salt_max + tol

    if arr.shape[1] >= 3 and thresholds.temp_bounds is not None:
        t_lo, t_hi = thresholds.temp_bounds
        x_temp = arr[:, 2]
        temp_out_of_bounds = (x_temp < t_lo - tol) | (x_temp > t_hi + tol)
    else:
        temp_out_of_bounds = zeros_bool

    f_add = (x_add / thresholds.add_stock_mM) if thresholds.add_stock_mM is not None else None
    f_salt = (x_salt / thresholds.salt_stock_M) if thresholds.salt_stock_M is not None else None

    stock_sum: Optional[np.ndarray] = None
    stock_exceeded = zeros_bool
    if thresholds.enforce_stock_balance and (f_add is not None or f_salt is not None):
        stock_sum = (f_add if f_add is not None else np.zeros(n, dtype=float)) + (
            f_salt if f_salt is not None else np.zeros(n, dtype=float)
        )
        stock_exceeded = stock_sum > 1.0 + tol

    v_add: Optional[np.ndarray] = None
    v_salt: Optional[np.ndarray] = None
    v_water: Optional[np.ndarray] = None
    add_below_pipette = zeros_bool
    salt_below_pipette = zeros_bool
    water_in_dead_band = zeros_bool

    if thresholds.enforce_min_pipette and thresholds.min_pipette_uL > 0.0:
        min_pip = thresholds.min_pipette_uL
        v_tot = thresholds.total_volume_uL
        if f_add is not None:
            v_add = f_add * v_tot
            add_below_pipette = (x_add > tol) & (v_add < min_pip - tol)
        if f_salt is not None:
            v_salt = f_salt * v_tot
            salt_below_pipette = v_salt < min_pip - tol
        if f_add is not None and f_salt is not None:
            v_water = v_tot * (1.0 - f_add - f_salt)
            # Treat near-zero (<= WATER_ZERO_EPS_UL) as exact 0 uL water (permitted)
            water_in_dead_band = (v_water > WATER_ZERO_EPS_UL) & (v_water < min_pip - tol)

    return _FeasibilityEval(
        finite_ok=finite_ok,
        add_below_min=add_below_min,
        add_above_box_max=add_above_box_max,
        add_above_esol=add_above_esol,
        salt_below_min=salt_below_min,
        salt_above_max=salt_above_max,
        temp_out_of_bounds=temp_out_of_bounds,
        stock_exceeded=stock_exceeded,
        add_below_pipette=add_below_pipette,
        salt_below_pipette=salt_below_pipette,
        water_in_dead_band=water_in_dead_band,
        stock_sum=stock_sum,
        v_add=v_add,
        v_salt=v_salt,
        v_water=v_water,
    )


def check_point_feasibility(
    c_add: float,
    c_salt: float,
    constraints: FormulationConstraints,
    temperature_C: Optional[float] = None,
    *,
    tol: float = DEFAULT_FEASIBILITY_TOL,
) -> Tuple[bool, List[str]]:
    """
    Evaluate physical feasibility of a candidate formulation against `FormulationConstraints`.

    Checks (via shared `_evaluate_feasibility_flags` rules):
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
    temp_valid: Optional[float] = None
    if temperature_C is not None:
        if (
            isinstance(temperature_C, bool)
            or not isinstance(temperature_C, (int, float, np.number))
            or not math.isfinite(float(temperature_C))
        ):
            reasons.append(f"Non-finite temperature_C: {temperature_C!r}")
        else:
            temp_valid = float(temperature_C)

    arr = (
        np.array([[x_add, x_salt, temp_valid]], dtype=float)
        if temp_valid is not None
        else np.array([[x_add, x_salt]], dtype=float)
    )
    thresholds = _extract_feasibility_thresholds(constraints)
    ev = _evaluate_feasibility_flags(arr, thresholds, tol)

    if ev.add_below_min[0]:
        reasons.append(
            f"additive_conc_mM ({x_add:.4g}) < additive_min_mM ({thresholds.add_min:.4g})"
        )
    if ev.add_above_box_max[0]:
        reasons.append(
            f"additive_conc_mM ({x_add:.4g}) > additive_max_mM ({thresholds.add_box_max:.4g})"
        )
    if ev.add_above_esol[0] and thresholds.solubility_ceiling is not None:
        reasons.append(
            f"additive_conc_mM ({x_add:.4g}) exceeds ESOL 80% ceiling ({thresholds.solubility_ceiling:.4g})"
        )
    if ev.salt_below_min[0]:
        reasons.append(f"salt_conc_M ({x_salt:.4g}) < salt_min_M ({thresholds.salt_min:.4g})")
    if ev.salt_above_max[0]:
        reasons.append(f"salt_conc_M ({x_salt:.4g}) > salt_max_M ({thresholds.salt_max:.4g})")
    if ev.temp_out_of_bounds[0] and temp_valid is not None and thresholds.temp_bounds is not None:
        t_lo, t_hi = thresholds.temp_bounds
        reasons.append(f"temperature_C ({temp_valid:.4g}) outside [{t_lo:.4g}, {t_hi:.4g}]")
    if ev.stock_exceeded[0] and ev.stock_sum is not None:
        reasons.append(
            f"Stock volume fraction ({float(ev.stock_sum[0]):.4f}) exceeds 1.0 (negative diluent balance)"
        )
    if ev.add_below_pipette[0] and ev.v_add is not None:
        reasons.append(
            f"Additive stock dispense volume ({float(ev.v_add[0]):.3f} uL) < min_pipette_uL ({thresholds.min_pipette_uL:.3g} uL)"
        )
    if ev.salt_below_pipette[0] and ev.v_salt is not None:
        reasons.append(
            f"Salt stock dispense volume ({float(ev.v_salt[0]):.3f} uL) < min_pipette_uL ({thresholds.min_pipette_uL:.3g} uL)"
        )
    if ev.water_in_dead_band[0] and ev.v_water is not None:
        reasons.append(
            f"Diluent water dispense volume ({float(ev.v_water[0]):.3f} uL) < min_pipette_uL ({thresholds.min_pipette_uL:.3g} uL)"
        )

    return len(reasons) == 0, reasons


def is_point_feasible(
    c_add: float,
    c_salt: float,
    constraints: FormulationConstraints,
    temperature_C: Optional[float] = None,
    *,
    tol: float = DEFAULT_FEASIBILITY_TOL,
) -> bool:
    """Return True iff `(c_add, c_salt[, temperature_C])` satisfies all active FormulationConstraints."""
    ok, _ = check_point_feasibility(c_add, c_salt, constraints, temperature_C=temperature_C, tol=tol)
    return ok


def is_points_feasible_batch(
    points: np.ndarray,
    constraints: FormulationConstraints,
    *,
    tol: float = DEFAULT_FEASIBILITY_TOL,
) -> np.ndarray:
    """
    Vectorized feasibility predicate over an `(N, d)` array (`d=2` or `d=3`),
    backed by the exact same `_evaluate_feasibility_flags` rules as `check_point_feasibility`.

    Columns:
      - col 0: `additive_conc_mM`
      - col 1: `salt_conc_M`
      - col 2 (optional): `temperature_C`
    """
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D array with >= 2 columns, got shape {arr.shape}")

    if arr.shape[0] == 0:
        return np.zeros(0, dtype=bool)

    thresholds = _extract_feasibility_thresholds(constraints)
    return _evaluate_feasibility_flags(arr, thresholds, tol).is_feasible


def round_point_preserving_feasibility(
    add_raw: float,
    salt_raw: float,
    constraints: Optional[FormulationConstraints],
    temperature_C: Optional[float] = None,
) -> Tuple[float, float, Optional[float]]:
    """
    Round continuous coordinates cleanly to 4 decimals (2 for temperature) without crossing
    a tight physical polytope boundary.

    Includes:
      1. Fast-path standard 4-decimal rounding when already feasible.
      2. 3x3 directional floor/round/ceil search picking the closest strictly feasible pair.
      3. Water dead-band nudge onto the `v_water >= min_pipette_uL` hyperplane when a point
         on `v_water == 0` rounds into the forbidden `(0, min_pipette_uL)` dead band.
      4. 6-decimal fallback preserving feasibility on ultra-tight boundaries.
    """
    add_f = float(add_raw)
    salt_f = float(salt_raw)
    temp_r = round(float(temperature_C), 2) if temperature_C is not None else None

    add_r = round(max(0.0, add_f), 4)
    salt_r = round(max(0.0, salt_f), 4)

    if constraints is None or is_point_feasible(add_r, salt_r, constraints, temperature_C=temp_r):
        return add_r, salt_r, temp_r

    add_cands = sorted({
        round(max(0.0, math.floor(add_f * 1e4) / 1e4), 4),
        add_r,
        round(max(0.0, math.ceil(add_f * 1e4) / 1e4), 4),
    })
    salt_cands = sorted({
        round(max(0.0, math.floor(salt_f * 1e4) / 1e4), 4),
        salt_r,
        round(max(0.0, math.ceil(salt_f * 1e4) / 1e4), 4),
    })
    best_pair: Optional[Tuple[float, float]] = None
    best_dist = float("inf")
    for ac in add_cands:
        for sc in salt_cands:
            if is_point_feasible(ac, sc, constraints, temperature_C=temp_r):
                d2 = (ac - add_f) ** 2 + (sc - salt_f) ** 2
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
                key=lambda p: (p[0] - add_f) ** 2 + (p[1] - salt_f) ** 2,
            )
            return best_pip[0], best_pip[1], temp_r

    # Final fallback: keep feasible coords rounded only to 6 decimals
    add_6 = round(max(0.0, add_f), 6)
    salt_6 = round(max(0.0, salt_f), 6)
    if is_point_feasible(add_6, salt_6, constraints, temperature_C=temp_r):
        return add_6, salt_6, temp_r
    return add_r, salt_r, temp_r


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

    if (
        constraints.include_temperature
        and constraints.temperature_min_C is not None
        and constraints.temperature_max_C is not None
    ):
        t_lo = float(constraints.temperature_min_C)
        t_hi = float(constraints.temperature_max_C)
        arr = np.array([(a, s, t) for (a, s) in unique_2d for t in (t_lo, t_hi)], dtype=float)
    else:
        arr = np.array(unique_2d, dtype=float) if unique_2d else np.zeros((0, 2), dtype=float)

    if len(arr) == 0:
        return arr

    feas_mask = is_points_feasible_batch(arr, constraints)
    return np.asarray(arr[feas_mask], dtype=float)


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

    if (
        constraints.include_temperature
        and constraints.temperature_min_C is not None
        and constraints.temperature_max_C is not None
    ):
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
        pts_lhs = np.asarray(lows + u_lhs * (highs - lows), dtype=float)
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


def build_linear_stock_constraint(
    constraints: FormulationConstraints,
    phys_lows: np.ndarray,
    phys_highs: np.ndarray,
    start_x_phys: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[float, float]], List[LinearConstraint]]:
    """
    Build normalized `[0, 1]^d` box bounds and exact `scipy.optimize.LinearConstraint`s for
    constrained continuous optimization (e.g. BO SLSQP polish), reusing canonical feasibility thresholds:
      - Box bounds & gated ESOL ceiling
      - Linear stock-volume balance: `c_add / C_add_stock + c_salt / C_salt_stock <= rhs`
      - OT-2 `min_pipette_uL` floor on additive, salt, and diluent water
    """
    lows = np.asarray(phys_lows, dtype=float)
    highs = np.asarray(phys_highs, dtype=float)
    dim = int(len(lows))
    spans = np.where((highs - lows) > 1e-12, highs - lows, 1.0)
    zero_span = (highs - lows) <= 1e-12

    t = _extract_feasibility_thresholds(constraints)
    lo_phys = lows.copy()
    hi_phys = highs.copy()

    if t.enforce_min_pipette and t.min_pipette_uL > 0.0:
        if t.salt_stock_M is not None:
            lo_phys[1] = max(lo_phys[1], (t.min_pipette_uL / t.total_volume_uL) * t.salt_stock_M)
        if t.add_stock_mM is not None:
            a_pip = (t.min_pipette_uL / t.total_volume_uL) * t.add_stock_mM
            start_pos = start_x_phys is not None and float(start_x_phys[0]) > 1e-9
            if (lo_phys[0] > 0.0 or start_pos) and a_pip <= hi_phys[0]:
                lo_phys[0] = max(lo_phys[0], a_pip)

    z_lo = (lo_phys - lows) / spans
    z_hi = (hi_phys - lows) / spans
    if np.any(zero_span):
        z_lo[zero_span] = 0.5
        z_hi[zero_span] = 0.5
    z_lo = np.clip(z_lo, 0.0, 1.0)
    z_hi = np.maximum(z_lo, np.clip(z_hi, 0.0, 1.0))
    bounds = [(float(z_lo[j]), float(z_hi[j])) for j in range(dim)]

    lin_constraints: List[LinearConstraint] = []
    if t.enforce_stock_balance and (t.add_stock_mM is not None or t.salt_stock_M is not None):
        span_0 = float(highs[0] - lows[0])
        span_1 = float(highs[1] - lows[1])
        a_row = np.zeros((1, dim), dtype=float)
        offset = 0.0
        if t.add_stock_mM is not None:
            a_row[0, 0] = span_0 / t.add_stock_mM
            offset += float(lows[0]) / t.add_stock_mM
        if t.salt_stock_M is not None:
            a_row[0, 1] = span_1 / t.salt_stock_M
            offset += float(lows[1]) / t.salt_stock_M

        rhs = 1.0
        if (
            t.enforce_min_pipette
            and t.min_pipette_uL > 0.0
            and t.add_stock_mM is not None
            and t.salt_stock_M is not None
            and t.min_pipette_uL < t.total_volume_uL
        ):
            rhs_pip = 1.0 - (t.min_pipette_uL / t.total_volume_uL)
            if start_x_phys is None:
                rhs = rhs_pip
            else:
                start_vols = compute_dispense_volumes(
                    float(start_x_phys[0]),
                    float(start_x_phys[1]),
                    constraints,
                )
                sf = start_vols["stock_fraction"]
                if sf is not None and sf <= rhs_pip + 1e-6:
                    rhs = rhs_pip

        ub = rhs - offset
        if np.any(a_row > 0.0):
            lin_constraints.append(LinearConstraint(a_row, -np.inf, ub))

    return bounds, lin_constraints


def _coerce_cell_result_to_observation(cell: FormulatedCellResult) -> OptimizationObservation:
    """Convert a FormulatedCellResult to a slim OptimizationObservation, upgrading scalar-only fixtures."""
    obs = OptimizationObservation.from_cell_result(cell)
    raw_score = cell.performance_score
    if (
        cell.analysis_report is None
        and obs.status == "pending_cycling"
        and raw_score is not None
        and not isinstance(raw_score, bool)
        and math.isfinite(float(raw_score))
    ):
        obs = obs.model_copy(
            update={
                "status": "viable",
                "is_viable": True,
                "performance_score": float(raw_score),
            }
        )
    return obs


def coerce_observations(
    prior_results: Optional[Sequence[Any]],
) -> List[OptimizationObservation]:
    """
    Convert heterogeneous prior records (`OptimizationObservation`, `FormulatedCellResult`,
    dicts, or lightweight duck-typed test fixtures) into canonical slim `OptimizationObservation`s.
    """
    if not prior_results:
        return []
    observations: List[OptimizationObservation] = []
    for item in prior_results:
        if isinstance(item, OptimizationObservation):
            observations.append(item.model_copy(deep=True))
        elif isinstance(item, FormulatedCellResult):
            observations.append(_coerce_cell_result_to_observation(item))
        elif isinstance(item, dict):
            if "objectives" in item or "is_viable" in item:
                observations.append(OptimizationObservation.model_validate(item))
            else:
                cell = FormulatedCellResult.model_validate(item)
                observations.append(_coerce_cell_result_to_observation(cell))
        else:
            conc = float(getattr(item, "additive_conc_mM", 0.0))
            salt = float(getattr(item, "salt_conc_M", 2.0))
            temp = getattr(item, "temperature_C", None)
            raw_score = getattr(item, "performance_score", None)
            score = (
                float(raw_score)
                if (raw_score is not None and math.isfinite(float(raw_score)))
                else None
            )
            observations.append(
                OptimizationObservation(
                    sample_id=str(getattr(item, "sample_id", f"S{len(observations) + 1:02d}")),
                    vial_id=getattr(item, "vial_id", None),
                    iteration_round=int(getattr(item, "iteration_round", 0)),
                    additive_conc_mM=conc,
                    salt_conc_M=salt,
                    temperature_C=float(temp) if temp is not None else None,
                    performance_score=score,
                    status="viable" if score is not None else "pending_cycling",
                    is_viable=score is not None,
                )
            )
    return observations
