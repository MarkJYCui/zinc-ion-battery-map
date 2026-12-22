"""
Multi-Factor Design of Experiments (DoE) Sampling Engine for Zinc-Ion Batteries (ZIB).
Module 2: Autonomous Design of Experiments (DoE) & Robotic Dispensing.

Supports Latin Hypercube Sampling (LHS), Sobol quasi-random sequences (QMC),
and inscribed Central Composite Design (CCD: face-centered, rotatable, orthogonal).
Enforces shared physical feasibility constraints (`FormulationConstraints`) across all methods.
"""

import math
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.formulation_utils import (
    compute_polytope_vertices,
    is_point_feasible,
    max_feasible_additive_mM,
    sample_feasible_candidates,
)
from models import (
    ConcentrationAnchor,
    DoEParameter,
    DoEPlan,
    FormulationConstraints,
    FormulationPoint,
)
from optimization.concentration_anchor import CANONICAL_ELECTROLYTE_PROFILES


def _validate_range(rng: List[float], name: str, *, allow_negative: bool = False) -> Tuple[float, float]:
    """Validate a 2-element [min, max] numeric range."""
    if not isinstance(rng, (list, tuple)) or len(rng) != 2:
        raise ValueError(f"{name} must be a 2-element [min, max] sequence, got {rng!r}")
    lo, hi = rng[0], rng[1]
    if isinstance(lo, bool) or isinstance(hi, bool):
        raise ValueError(f"{name} bounds must be numeric, got {rng!r}")
    lo_f, hi_f = float(lo), float(hi)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
        raise ValueError(f"{name} bounds must be finite, got {rng!r}")
    if not allow_negative and lo_f < 0.0:
        raise ValueError(f"{name} lower bound must be >= 0, got {lo_f}")
    if lo_f > hi_f:
        raise ValueError(f"{name} lower bound ({lo_f}) cannot exceed upper bound ({hi_f})")
    return lo_f, hi_f


def _round_point_preserving_feasibility(
    add_raw: float,
    salt_raw: float,
    temp_raw: Optional[float],
    constraints: Optional[FormulationConstraints],
) -> Tuple[float, float, Optional[float]]:
    """Round coordinates to 4 decimals (2 for temperature) without crossing a tight polytope boundary."""
    add_r = round(max(0.0, float(add_raw)), 4)
    salt_r = round(max(0.0, float(salt_raw)), 4)
    temp_r = round(float(temp_raw), 2) if temp_raw is not None else None

    if constraints is None or is_point_feasible(add_r, salt_r, constraints, temperature_C=temp_r):
        return add_r, salt_r, temp_r

    # Try directional 4-decimal roundings (floor/ceil) and pick the closest strictly feasible one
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
                d = (ac - add_raw) ** 2 + (sc - salt_raw) ** 2
                if d < best_dist:
                    best_dist = d
                    best_pair = (ac, sc)
    if best_pair is not None:
        return best_pair[0], best_pair[1], temp_r
    return add_r, salt_r, temp_r


def _project_point_to_feasible(
    point: np.ndarray,
    feasible_center: np.ndarray,
    constraints: FormulationConstraints,
) -> np.ndarray:
    """Project an infeasible CCD point along the segment toward a feasible interior anchor."""
    temp_val = float(point[2]) if len(point) >= 3 else None
    if is_point_feasible(float(point[0]), float(point[1]), constraints, temperature_C=temp_val):
        return point

    # Binary search t in [0, 1] for largest feasible step along center -> point
    lo, hi = 0.0, 1.0
    best = feasible_center.copy()
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        cand = feasible_center + mid * (point - feasible_center)
        cand_temp = float(cand[2]) if len(cand) >= 3 else None
        if is_point_feasible(float(cand[0]), float(cand[1]), constraints, temperature_C=cand_temp):
            best = cand
            lo = mid
        else:
            hi = mid
    return best


class DoEEngine:
    """Multi-factor Design of Experiments generator for autonomous electrolyte optimization."""

    def __init__(self):
        self.profiles = CANONICAL_ELECTROLYTE_PROFILES

    def create_plan(
        self,
        anchor: ConcentrationAnchor,
        method: str = "lhs",
        num_samples: int = 10,
        seed: int = 42,
        salt_range_override: Optional[List[float]] = None,
        temperature_range: Optional[List[float]] = None,
        ccd_center_points: int = 3,
        alpha_mode: str = "orthogonal",
        constraints: Optional[FormulationConstraints] = None,
        additive_stock_conc_mM: Optional[float] = None,
        salt_stock_conc_M: Optional[float] = None,
        total_volume_uL: float = 2000.0,
        min_pipette_uL: float = 5.0,
    ) -> DoEPlan:
        """
        Generate a complete DoEPlan for autonomous battery formulation.

        Args:
            anchor: The ConcentrationAnchor instance for the additive.
            method: 'lhs' (Latin Hypercube), 'sobol' (Sobol QMC), or 'ccd' (inscribed Central Composite Design).
            num_samples: Number of samples for LHS / Sobol (ignored for CCD; must be > 0).
            seed: Random seed for reproducible sampling.
            salt_range_override: Optional custom salt concentration bounds [min, max] in M.
            temperature_range: Optional temperature bounds [min, max] in °C (adds Factor 3).
            ccd_center_points: Number of replicate center points for CCD (default 3, must be >= 0).
            alpha_mode: 'face' (alpha=1.0), 'rotatable' (alpha=2^(k/4)), or 'orthogonal' (Box-Wilson orthogonal).
            constraints: Optional shared FormulationConstraints enforcing ESOL, stock-balance, and OT-2 pipette floor.
            additive_stock_conc_mM: Optional locked additive stock (mM) when `constraints` is not supplied.
            salt_stock_conc_M: Optional locked salt stock (M) when `constraints` is not supplied.
            total_volume_uL: Vial total volume (uL) used when building constraints from stock arguments.
            min_pipette_uL: Minimum OT-2 pipette volume (uL) used when building constraints from stock arguments.

        Returns:
            DoEPlan instance.
        """
        if anchor.min_conc > anchor.max_conc:
            raise ValueError(
                f"Anchor min_conc ({anchor.min_conc}) cannot exceed max_conc ({anchor.max_conc})"
            )

        target_salt = anchor.target_electrolyte_salt
        profile = self.profiles.get(target_salt, self.profiles['ZnSO4'])

        if salt_range_override is not None:
            salt_min, salt_max = _validate_range(salt_range_override, "salt_range_override", allow_negative=False)
        elif constraints is not None:
            salt_min, salt_max = float(constraints.salt_min_M), float(constraints.salt_max_M)
        else:
            salt_min = float(profile['molarity_range'][0])
            salt_max = float(profile['molarity_range'][1])

        temp_bounds: Optional[Tuple[float, float]] = None
        if temperature_range is not None:
            temp_bounds = _validate_range(temperature_range, "temperature_range", allow_negative=True)
        elif constraints is not None and constraints.include_temperature:
            temp_bounds = (float(constraints.temperature_min_C), float(constraints.temperature_max_C))

        if constraints is not None:
            active_constraints = constraints
        else:
            has_stocks = additive_stock_conc_mM is not None or salt_stock_conc_M is not None
            active_constraints = FormulationConstraints.from_anchor(
                anchor=anchor,
                salt_range=(salt_min, salt_max),
                temperature_range=temp_bounds,
                additive_stock_conc_mM=additive_stock_conc_mM,
                salt_stock_conc_M=salt_stock_conc_M,
                total_volume_uL=total_volume_uL,
                min_pipette_uL=min_pipette_uL,
                enforce_stock_balance=has_stocks,
                enforce_min_pipette=has_stocks,
            )

        eff_add_min = float(active_constraints.additive_min_mM)
        eff_add_max = float(active_constraints.effective_additive_max_mM)
        if eff_add_min > eff_add_max:
            raise ValueError(
                f"Effective additive lower bound ({eff_add_min}) exceeds upper bound ({eff_add_max})."
            )

        param_additive = DoEParameter(
            name='additive_conc_mM',
            display_name=f"{anchor.additive_name} Concentration",
            unit='mM',
            min_val=round(eff_add_min, 4),
            max_val=round(eff_add_max, 4),
            baseline_val=round(min(max(anchor.shifted_anchor_conc, eff_add_min), eff_add_max), 4),
        )

        param_salt = DoEParameter(
            name='salt_conc_M',
            display_name=f"{target_salt} Salt Concentration",
            unit='M',
            min_val=float(active_constraints.salt_min_M),
            max_val=float(active_constraints.salt_max_M),
            baseline_val=float(profile['default_molarity']),
        )

        parameters = [param_additive, param_salt]

        if temp_bounds is not None:
            t_mid = 25.0 if temp_bounds[0] <= 25.0 <= temp_bounds[1] else round(0.5 * (temp_bounds[0] + temp_bounds[1]), 2)
            param_temp = DoEParameter(
                name='temperature_C',
                display_name='Operating / Formulation Temperature',
                unit='°C',
                min_val=float(temp_bounds[0]),
                max_val=float(temp_bounds[1]),
                baseline_val=float(t_mid),
            )
            parameters.append(param_temp)

        method_raw = (method or "lhs").strip().lower()
        plan_warnings: List[str] = []
        extra_meta: Dict[str, Any] = {}

        if method_raw in ('lhs', 'latin_hypercube', 'latin hypercube'):
            method_canonical = 'lhs'
            if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
                raise ValueError(f"num_samples must be a positive integer, got {num_samples!r}")
            formulations = self._generate_lhs(
                parameters=parameters,
                num_samples=num_samples,
                seed=seed,
                constraints=active_constraints,
            )
        elif method_raw in ('sobol', 'qmc', 'quasi_random'):
            method_canonical = 'sobol'
            if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
                raise ValueError(f"num_samples must be a positive integer, got {num_samples!r}")
            formulations = self._generate_sobol(
                parameters=parameters,
                num_samples=num_samples,
                seed=seed,
                constraints=active_constraints,
            )
        elif method_raw in ('ccd', 'central_composite', 'central composite'):
            method_canonical = 'ccd'
            if isinstance(ccd_center_points, bool) or not isinstance(ccd_center_points, int) or ccd_center_points < 0:
                raise ValueError(f"ccd_center_points must be a non-negative integer, got {ccd_center_points!r}")
            formulations, ccd_meta, ccd_warns = self._generate_ccd(
                parameters=parameters,
                center_points=ccd_center_points,
                alpha_mode=alpha_mode,
                constraints=active_constraints,
            )
            extra_meta.update(ccd_meta)
            plan_warnings.extend(ccd_warns)
        else:
            raise ValueError(f"Unsupported DoE method '{method}'. Must be 'lhs', 'sobol', or 'ccd'.")

        plan_id = f"DOE_{target_salt}_{anchor.additive_name.replace(' ', '_')}_{method_canonical.upper()}_{uuid.uuid4().hex[:6]}"

        meta: Dict[str, Any] = {
            'seed': seed,
            'num_formulations': len(formulations),
            'num_factors': len(parameters),
            'target_profile': profile['display_name'],
            'constraints': active_constraints.model_dump(),
        }
        meta.update(extra_meta)
        if plan_warnings:
            meta['warnings'] = plan_warnings

        return DoEPlan(
            plan_id=plan_id,
            additive_name=anchor.additive_name,
            target_electrolyte_salt=target_salt,
            target_salt_default_molarity=profile['default_molarity'],
            target_salt_molarity_range=[float(active_constraints.salt_min_M), float(active_constraints.salt_max_M)],
            method=method_canonical,
            anchor=anchor,
            parameters=parameters,
            formulations=formulations,
            electrolyte_adjustment_rationale=anchor.electrolyte_adjustment_rationale,
            metadata=meta,
        )

    def _points_to_formulations(
        self,
        coords: np.ndarray,
        point_type: str,
        has_temp: bool,
        start_idx: int = 1,
        constraints: Optional[FormulationConstraints] = None,
    ) -> List[FormulationPoint]:
        """Convert an `(N, d)` NumPy array of physical formulation coordinates into FormulationPoints."""
        formulations: List[FormulationPoint] = []
        for i, row in enumerate(coords):
            sample_id = f"S{start_idx + i:02d}"
            temp_raw = float(row[2]) if (has_temp and len(row) >= 3) else None
            add_val, salt_val, temp_val = _round_point_preserving_feasibility(
                float(row[0]), float(row[1]), temp_raw, constraints
            )
            formulations.append(
                FormulationPoint(
                    sample_id=sample_id,
                    additive_conc_mM=add_val,
                    salt_conc_M=salt_val,
                    temperature_C=temp_val,
                    point_type=point_type,
                )
            )
        return formulations

    def _generate_lhs(
        self,
        parameters: List[DoEParameter],
        num_samples: int,
        seed: int,
        constraints: Optional[FormulationConstraints] = None,
    ) -> List[FormulationPoint]:
        """
        Generate Latin Hypercube Sampling (LHS) matrix strictly respecting FormulationConstraints.
        Preserves exact 1-sample-per-stratum marginal stratification whenever unconstrained.
        """
        has_temp = len(parameters) >= 3
        if constraints is None:
            constraints = FormulationConstraints(
                additive_min_mM=parameters[0].min_val,
                additive_max_mM=parameters[0].max_val,
                salt_min_M=parameters[1].min_val,
                salt_max_M=parameters[1].max_val,
                temperature_min_C=parameters[2].min_val if has_temp else None,
                temperature_max_C=parameters[2].max_val if has_temp else None,
                enforce_stock_balance=False,
                enforce_min_pipette=False,
            )

        scaled_samples = sample_feasible_candidates(
            constraints=constraints,
            n_samples=num_samples,
            method="lhs",
            seed=seed,
        )
        return self._points_to_formulations(
            scaled_samples, point_type="lhs", has_temp=has_temp, constraints=constraints
        )

    def _generate_sobol(
        self,
        parameters: List[DoEParameter],
        num_samples: int,
        seed: int,
        constraints: FormulationConstraints,
    ) -> List[FormulationPoint]:
        """Generate scrambled Sobol quasi-random sequence strictly inside FormulationConstraints."""
        has_temp = len(parameters) >= 3
        scaled_samples = sample_feasible_candidates(
            constraints=constraints,
            n_samples=num_samples,
            method="sobol",
            seed=seed,
        )
        return self._points_to_formulations(
            scaled_samples, point_type="sobol", has_temp=has_temp, constraints=constraints
        )

    @staticmethod
    def _compute_ccd_alpha(k: int, center_points: int, alpha_mode: str) -> Tuple[float, str]:
        """Compute exact CCD star distance alpha for 'face', 'rotatable', or 'orthogonal' designs."""
        mode = (alpha_mode or "orthogonal").strip().lower()
        n_f = 2 ** k
        n_a = 2 * k
        if mode == 'face':
            return 1.0, 'face'
        if mode == 'rotatable':
            # Exact rotatable CCD: alpha = (2^k)^(1/4) = 2^(k/4)
            return float(2.0 ** (k / 4.0)), 'rotatable'
        if mode == 'orthogonal':
            # Exact single-block Box-Wilson orthogonal quadratic CCD:
            # alpha = sqrt((sqrt(N * n_f) - n_f) / 2), where N = n_f + n_a + n_c
            n_total = n_f + n_a + center_points
            radicand = (math.sqrt(float(n_total * n_f)) - float(n_f)) / 2.0
            return float(math.sqrt(max(radicand, 0.0))), 'orthogonal'
        raise ValueError(
            f"Unsupported CCD alpha_mode '{alpha_mode}'. Must be 'face', 'rotatable', or 'orthogonal'."
        )

    def _generate_ccd(
        self,
        parameters: List[DoEParameter],
        center_points: int,
        alpha_mode: str,
        constraints: Optional[FormulationConstraints] = None,
    ) -> Tuple[List[FormulationPoint], Dict[str, Any], List[str]]:
        """
        Generate an inscribed Central Composite Design (CCI / CCF) matrix strictly within factor bounds.

        For `alpha > 1` (rotatable and orthogonal modes), coded coordinates are divided by `alpha` so
        axial/star points lie on `[min_val, max_val]` and factorial points lie strictly inside at
        `mid ± half / alpha`. This keeps `face`, `orthogonal`, and `rotatable` designs mathematically
        distinct while guaranteeing every point respects physical parameter bounds.
        """
        k = len(parameters)
        alpha, canonical_mode = self._compute_ccd_alpha(k, center_points, alpha_mode)

        # Factorial block (2^k points at ±1)
        bounds_arrays = [np.array([-1.0, 1.0]) for _ in range(k)]
        grid = np.meshgrid(*bounds_arrays, indexing='xy')
        factorial_points = np.vstack([g.ravel() for g in grid]).T

        # Axial / star points (2k points at ±alpha)
        axial_points = np.empty((2 * k, k), dtype=float)
        axial_points[0::2] = -alpha * np.eye(k)
        axial_points[1::2] = alpha * np.eye(k)

        # Center points (replicated for pure error estimation)
        if center_points > 0:
            center_points_matrix = np.zeros((center_points, k), dtype=float)
            all_coded = np.vstack([factorial_points, axial_points, center_points_matrix])
        else:
            all_coded = np.vstack([factorial_points, axial_points])

        point_types = (
            ['factorial'] * len(factorial_points)
            + ['axial'] * len(axial_points)
            + ['center'] * center_points
        )

        min_vals = np.array([p.min_val for p in parameters], dtype=float)
        max_vals = np.array([p.max_val for p in parameters], dtype=float)
        mids = 0.5 * (min_vals + max_vals)
        halfs = 0.5 * (max_vals - min_vals)

        # Inscribed scaling: scale coded matrix by max(1.0, alpha) so all points fit strictly in [min, max]
        scale_denom = max(1.0, alpha)
        physical_points = np.clip(mids + (all_coded / scale_denom) * halfs, min_vals, max_vals)

        ccd_warnings: List[str] = []
        n_projected = 0

        # Project any CCD points violating stock-balance / pipette constraints into the feasible polytope
        if constraints is not None and (
            (constraints.enforce_stock_balance or constraints.enforce_min_pipette)
            and (constraints.additive_stock_conc_mM is not None or constraints.salt_stock_conc_M is not None)
        ):
            center_temp = float(mids[2]) if k >= 3 else None
            if is_point_feasible(float(mids[0]), float(mids[1]), constraints, temperature_C=center_temp):
                feas_anchor = mids.copy()
            else:
                verts = compute_polytope_vertices(constraints)
                if len(verts) == 0:
                    raise ValueError(
                        "No feasible CCD formulation exists under the given FormulationConstraints."
                    )
                feas_anchor = np.mean(verts, axis=0)
                if not is_point_feasible(
                    float(feas_anchor[0]),
                    float(feas_anchor[1]),
                    constraints,
                    temperature_C=float(feas_anchor[2]) if k >= 3 else None,
                ):
                    feas_anchor = verts[0].copy()

            for idx in range(len(physical_points)):
                pt = physical_points[idx]
                pt_temp = float(pt[2]) if k >= 3 else None
                if not is_point_feasible(float(pt[0]), float(pt[1]), constraints, temperature_C=pt_temp):
                    physical_points[idx] = _project_point_to_feasible(pt, feas_anchor, constraints)
                    n_projected += 1

            if n_projected > 0:
                ccd_warnings.append(
                    f"CCD feasibility projection: {n_projected} design point(s) exceeded stock-volume or "
                    f"pipette-floor constraints and were projected onto the feasible polytope boundary."
                )

        formulations: List[FormulationPoint] = []
        for i, (coords, p_type) in enumerate(zip(physical_points, point_types)):
            sample_id = f"S{i+1:02d}"
            temp_raw = float(coords[2]) if k >= 3 else None
            add_val, salt_val, temp_val = _round_point_preserving_feasibility(
                float(coords[0]), float(coords[1]), temp_raw, constraints
            )

            formulations.append(
                FormulationPoint(
                    sample_id=sample_id,
                    additive_conc_mM=add_val,
                    salt_conc_M=salt_val,
                    temperature_C=temp_val,
                    point_type=p_type,
                )
            )

        ccd_meta = {
            'ccd_alpha_mode': canonical_mode,
            'ccd_alpha': round(alpha, 6),
            'ccd_inscribed_scale': round(1.0 / scale_denom, 6),
            'ccd_center_points': center_points,
            'ccd_projected_points': n_projected,
        }
        return formulations, ccd_meta, ccd_warnings

    def generate_adaptive_plan(
        self,
        anchor: ConcentrationAnchor,
        prior_results: List[Any],
        num_samples: int = 3,
        iteration_round: int = 1,
        seed: int = 42,
        salt_range_override: Optional[List[float]] = None,
        temperature_range: Optional[List[float]] = None,
        start_sample_index: Optional[int] = None,
        al_strategy: str = "balanced",
        constraints: Optional[FormulationConstraints] = None,
    ) -> DoEPlan:
        """
        Generate an adaptive sequential DoE plan based on prior experimental observations.

        Enforces strict physical bounds `[min_conc, min(max_conc, solubility_ceiling_mM, stock_feasible_max)]`
        and eliminates algebraic duplicates in exploration mode. (Full multi-dimensional constrained BO
        replacement is wired in Stage 3 T8.)
        """
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
            raise ValueError(f"num_samples must be a positive integer, got {num_samples!r}")

        s_low = (al_strategy or "balanced").lower()
        if "fast" in s_low or "explor" in s_low:
            strategy_mode = "exploration"
        elif "refin" in s_low or "exploit" in s_low:
            strategy_mode = "exploitation"
        else:
            strategy_mode = "balanced"

        target_salt = anchor.target_electrolyte_salt
        profile = self.profiles.get(target_salt, self.profiles['ZnSO4'])

        if salt_range_override is not None:
            salt_min, salt_max = _validate_range(salt_range_override, "salt_range_override", allow_negative=False)
        elif constraints is not None:
            salt_min, salt_max = float(constraints.salt_min_M), float(constraints.salt_max_M)
        else:
            salt_min = float(profile['molarity_range'][0])
            salt_max = float(profile['molarity_range'][1])

        temp_bounds: Optional[Tuple[float, float]] = None
        if temperature_range is not None:
            temp_bounds = _validate_range(temperature_range, "temperature_range", allow_negative=True)
        elif constraints is not None and constraints.include_temperature:
            temp_bounds = (float(constraints.temperature_min_C), float(constraints.temperature_max_C))

        if not prior_results:
            return self.create_plan(
                anchor=anchor,
                method="lhs",
                num_samples=num_samples,
                seed=seed,
                salt_range_override=[salt_min, salt_max],
                temperature_range=list(temp_bounds) if temp_bounds is not None else None,
                constraints=constraints,
            )

        # Extract prior cell scores cleanly without ZeroDivisionError or None TypeError
        evaluated_cells = []
        for cell in prior_results:
            conc = float(cell.additive_conc_mM)
            raw_score = getattr(cell, 'performance_score', None)
            score = float(raw_score) if (raw_score is not None and math.isfinite(float(raw_score))) else 0.0
            if (
                score == 0.0
                and getattr(cell, 'analysis_report', None) is not None
                and getattr(cell.analysis_report, 'symmetric_cell', None) is not None
            ):
                symm = cell.analysis_report.symmetric_cell
                act_metrics = symm.active_cycling_metrics
                act_h = (
                    act_metrics.get("active_lifespan_hours", symm.total_lifespan_hours)
                    if act_metrics is not None
                    else symm.total_lifespan_hours
                )
                overpot_mv = (
                    act_metrics.get("mean_overpotential_mv", symm.mean_overpotential_mv)
                    if act_metrics is not None
                    else symm.mean_overpotential_mv
                )
                if act_h is not None and overpot_mv is not None and math.isfinite(float(act_h)) and math.isfinite(float(overpot_mv)):
                    score = round(max(0.0, float(act_h)) / (1.0 + max(0.0, float(overpot_mv)) / 50.0), 3)
            evaluated_cells.append((conc, score, cell))

        best_conc, best_score, best_cell = max(evaluated_cells, key=lambda item: item[1])
        best_salt = float(getattr(best_cell, 'salt_conc_M', profile['default_molarity']))
        best_salt = min(max(best_salt, salt_min), salt_max)

        tested_concs = sorted(list(set(round(item[0], 4) for item in evaluated_cells)))

        # Compute strict feasible concentration window [lower_bound, upper_bound]
        ceiling = anchor.solubility_ceiling_mM
        lower_bound = max(0.0, float(anchor.min_conc))
        upper_bound = float(anchor.max_conc)

        if ceiling is not None:
            upper_bound = min(upper_bound, float(ceiling))

        stock_feasible_max: Optional[float] = None
        if constraints is not None:
            lower_bound = max(lower_bound, float(constraints.additive_min_mM))
            upper_bound = min(upper_bound, float(constraints.effective_additive_max_mM))
            if constraints.enforce_stock_balance and constraints.additive_stock_conc_mM is not None:
                stock_feasible_max = max_feasible_additive_mM(best_salt, constraints)
                upper_bound = min(upper_bound, stock_feasible_max)

        if lower_bound > upper_bound:
            lower_bound = upper_bound

        raw_proposals: List[Tuple[float, str]] = []

        # Analyze performance gradient (with algebraically distinct exploration proposals)
        if best_conc >= tested_concs[-1]:
            lower_neighbors = [c for c in tested_concs if c < best_conc]
            nearest_lower = max(lower_neighbors) if lower_neighbors else lower_bound
            gap = best_conc - nearest_lower
            if gap <= 0:
                gap = max(1.0, best_conc * 0.25)

            if strategy_mode == "exploration":
                delta = round(gap / 2.0, 4)
                raw_proposals.append((round(best_conc + delta, 4), "adaptive_exploration"))
                raw_proposals.append((round(best_conc + 2.0 * delta, 4), "adaptive_exploration"))
                raw_proposals.append((round((best_conc + nearest_lower) / 2.0, 4), "adaptive_interpolation"))
                raw_proposals.append((round(best_conc + 3.0 * delta, 4), "adaptive_exploration"))
                raw_proposals.append((round(nearest_lower + 0.25 * gap, 4), "adaptive_interpolation"))
                raw_proposals.append((round(nearest_lower + 0.75 * gap, 4), "adaptive_interpolation"))
            elif strategy_mode == "exploitation":
                delta = round(gap / 5.0, 4)
                raw_proposals.append((round(best_conc + delta, 4), "adaptive_exploitation"))
                raw_proposals.append((round(best_conc - delta, 4), "adaptive_interpolation"))
                raw_proposals.append((round(best_conc + 0.5 * delta, 4), "adaptive_exploitation"))
                raw_proposals.append((round(best_conc - 0.5 * delta, 4), "adaptive_interpolation"))
                raw_proposals.append((round(best_conc + 2.0 * delta, 4), "adaptive_exploitation"))
            else:
                delta = round(gap / 3.0, 4)
                raw_proposals.append((round(best_conc - delta, 4), "adaptive_interpolation"))
                raw_proposals.append((round(best_conc + delta, 4), "adaptive_exploitation"))
                raw_proposals.append((round(best_conc - 2.0 * delta, 4), "adaptive_interpolation"))
                raw_proposals.append((round(best_conc + 2.0 * delta, 4), "adaptive_exploitation"))
                raw_proposals.append((round((best_conc + nearest_lower) / 2.0, 4), "adaptive_interpolation"))
                raw_proposals.append((round(best_conc + 3.0 * delta, 4), "adaptive_exploitation"))

        elif best_conc <= tested_concs[0]:
            higher_neighbors = [c for c in tested_concs if c > best_conc]
            nearest_higher = min(higher_neighbors) if higher_neighbors else min(upper_bound, best_conc + 5.0)
            gap = nearest_higher - best_conc
            if gap <= 0:
                gap = max(1.0, best_conc * 0.25)

            if strategy_mode == "exploration":
                delta = round(gap / 2.0, 4)
                raw_proposals.append((round(best_conc - delta, 4), "adaptive_exploration"))
                raw_proposals.append((round((best_conc + nearest_higher) / 2.0, 4), "adaptive_interpolation"))
                raw_proposals.append((round(best_conc - 2.0 * delta, 4), "adaptive_exploration"))
                raw_proposals.append((round(best_conc + 0.25 * gap, 4), "adaptive_interpolation"))
                raw_proposals.append((round(best_conc + 0.75 * gap, 4), "adaptive_interpolation"))
            elif strategy_mode == "exploitation":
                delta = round(gap / 5.0, 4)
                raw_proposals.append((round(best_conc - delta, 4), "adaptive_exploitation"))
                raw_proposals.append((round(best_conc + delta, 4), "adaptive_interpolation"))
                raw_proposals.append((round(best_conc - 0.5 * delta, 4), "adaptive_exploitation"))
                raw_proposals.append((round(best_conc + 0.5 * delta, 4), "adaptive_interpolation"))
            else:
                delta = round(gap / 3.0, 4)
                raw_proposals.append((round(best_conc - delta, 4), "adaptive_exploitation"))
                raw_proposals.append((round(best_conc + delta, 4), "adaptive_interpolation"))
                raw_proposals.append((round(best_conc + 2.0 * delta, 4), "adaptive_interpolation"))
                raw_proposals.append((round((best_conc + nearest_higher) / 2.0, 4), "adaptive_interpolation"))

        else:
            lower_neighbors = [c for c in tested_concs if c < best_conc]
            higher_neighbors = [c for c in tested_concs if c > best_conc]
            nearest_lower = max(lower_neighbors)
            nearest_higher = min(higher_neighbors)

            if strategy_mode == "exploration":
                raw_proposals.append((round((best_conc + nearest_lower) / 2.0, 4), "adaptive_exploration"))
                raw_proposals.append((round((best_conc + nearest_higher) / 2.0, 4), "adaptive_exploration"))
                raw_proposals.append((round(nearest_lower + (best_conc - nearest_lower) / 4.0, 4), "adaptive_interpolation"))
                raw_proposals.append((round(nearest_higher - (nearest_higher - best_conc) / 4.0, 4), "adaptive_interpolation"))
            elif strategy_mode == "exploitation":
                raw_proposals.append((round(best_conc - (best_conc - nearest_lower) / 5.0, 4), "adaptive_exploitation"))
                raw_proposals.append((round(best_conc + (nearest_higher - best_conc) / 5.0, 4), "adaptive_exploitation"))
                raw_proposals.append((round(best_conc - (best_conc - nearest_lower) / 10.0, 4), "adaptive_exploitation"))
                raw_proposals.append((round(best_conc + (nearest_higher - best_conc) / 10.0, 4), "adaptive_exploitation"))
            else:
                raw_proposals.append((round((best_conc + nearest_lower) / 2.0, 4), "adaptive_interpolation"))
                raw_proposals.append((round((best_conc + nearest_higher) / 2.0, 4), "adaptive_interpolation"))
                raw_proposals.append((round(best_conc - (best_conc - nearest_lower) / 4.0, 4), "adaptive_interpolation"))
                raw_proposals.append((round(best_conc + (nearest_higher - best_conc) / 4.0, 4), "adaptive_interpolation"))

        # Physical Guardrail: Enforce [lower_bound, upper_bound] (ESOL ceiling + box max + stock limit)
        warnings_list: List[str] = []
        is_capped_by_solubility = False
        selected_candidates: List[Tuple[float, str]] = []

        for c_raw, p_type in raw_proposals:
            if len(selected_candidates) >= num_samples:
                break
            c_val = float(c_raw)
            if ceiling is not None and c_val > ceiling:
                is_capped_by_solubility = True
                warn_msg = (
                    f"Physical guardrail alert: Proposed concentration ({c_val:.2f} mM) "
                    f"exceeds Delaney ESOL 80% saturation ceiling ({ceiling:.2f} mM); "
                    f"capped at ceiling."
                )
                if warn_msg not in warnings_list:
                    warnings_list.append(warn_msg)
            if stock_feasible_max is not None and c_val > stock_feasible_max + 1e-9:
                warn_stock = (
                    f"Stock feasibility guardrail: Proposed concentration ({c_val:.2f} mM) "
                    f"exceeds stock-feasible maximum ({stock_feasible_max:.2f} mM) at {best_salt:.2f} M salt; "
                    f"clamped to feasible bound."
                )
                if warn_stock not in warnings_list:
                    warnings_list.append(warn_stock)

            c_val = min(max(c_val, lower_bound), upper_bound)
            c_rounded = round(c_val, 4)

            if any(abs(c_rounded - s[0]) < 1e-3 for s in selected_candidates):
                continue
            selected_candidates.append((c_rounded, p_type))

        # Bounded gap-bisection backfill strictly inside [lower_bound, upper_bound]
        while len(selected_candidates) < num_samples:
            in_bounds_tested = [c for c in tested_concs if lower_bound <= c <= upper_bound]
            current_pts = sorted(set([lower_bound, upper_bound] + in_bounds_tested + [s[0] for s in selected_candidates]))

            if len(current_pts) < 2:
                break

            gaps = [
                (current_pts[j + 1] - current_pts[j], current_pts[j], current_pts[j + 1])
                for j in range(len(current_pts) - 1)
            ]
            gaps.sort(reverse=True, key=lambda x: x[0])

            added = False
            for gap_width, lo_g, hi_g in gaps:
                if gap_width < 2e-3:
                    continue
                mid_pt = round(0.5 * (lo_g + hi_g), 4)
                if (
                    lower_bound - 1e-9 <= mid_pt <= upper_bound + 1e-9
                    and not any(abs(mid_pt - s[0]) < 1e-3 for s in selected_candidates)
                ):
                    selected_candidates.append((min(max(mid_pt, lower_bound), upper_bound), "adaptive_interpolation"))
                    added = True
                    break
            if not added:
                break

        if not selected_candidates:
            selected_candidates.append((round(0.5 * (lower_bound + upper_bound), 4), "adaptive_interpolation"))

        cand_concs = [s[0] for s in selected_candidates]
        p_add_min = round(min(cand_concs), 4)
        p_add_max = round(max(cand_concs), 4)
        param_additive = DoEParameter(
            name='additive_conc_mM',
            display_name=f"{anchor.additive_name} Concentration (Adaptive)",
            unit='mM',
            min_val=p_add_min,
            max_val=p_add_max,
            baseline_val=round(min(max(best_conc, p_add_min), p_add_max), 4),
        )

        param_salt = DoEParameter(
            name='salt_conc_M',
            display_name=f"{target_salt} Salt Concentration",
            unit='M',
            min_val=round(float(salt_min), 4),
            max_val=round(float(salt_max), 4),
            baseline_val=round(float(best_salt), 4),
        )

        parameters = [param_additive, param_salt]

        temp_val = None
        if temp_bounds is not None:
            param_temp = DoEParameter(
                name='temperature_C',
                display_name='Operating / Formulation Temperature',
                unit='°C',
                min_val=float(temp_bounds[0]),
                max_val=float(temp_bounds[1]),
                baseline_val=round(0.5 * (temp_bounds[0] + temp_bounds[1]), 2),
            )
            parameters.append(param_temp)
            temp_val = round(0.5 * (temp_bounds[0] + temp_bounds[1]), 2)

        if start_sample_index is None:
            start_sample_index = len(prior_results) + 1

        formulations = []
        for i, (add_val, p_type) in enumerate(selected_candidates):
            sample_id = f"S{start_sample_index + i:02d}"
            formulations.append(
                FormulationPoint(
                    sample_id=sample_id,
                    additive_conc_mM=add_val,
                    salt_conc_M=round(float(best_salt), 4),
                    temperature_C=temp_val,
                    point_type=p_type,
                )
            )

        plan_id = f"DOE_{target_salt}_{anchor.additive_name.replace(' ', '_')}_ADAPTIVE_R{iteration_round}_{uuid.uuid4().hex[:6]}"
        rationale = anchor.electrolyte_adjustment_rationale
        if is_capped_by_solubility and ceiling is not None:
            rationale += f" [Adaptive round {iteration_round}: Capped at Delaney ESOL ceiling {ceiling:.2f} mM]"

        # Copy anchor rather than mutating caller's ConcentrationAnchor in place
        plan_anchor = anchor.model_copy(deep=True)
        if is_capped_by_solubility:
            plan_anchor.is_capped_by_solubility = True

        return DoEPlan(
            plan_id=plan_id,
            additive_name=plan_anchor.additive_name,
            target_electrolyte_salt=target_salt,
            target_salt_default_molarity=profile['default_molarity'],
            target_salt_molarity_range=[float(salt_min), float(salt_max)],
            method="adaptive",
            anchor=plan_anchor,
            parameters=parameters,
            formulations=formulations,
            electrolyte_adjustment_rationale=rationale,
            iteration_round=iteration_round,
            prior_observations=prior_results,
            metadata={
                'seed': seed,
                'num_formulations': len(formulations),
                'num_factors': len(parameters),
                'target_profile': profile['display_name'],
                'iteration_round': iteration_round,
                'best_prior_conc_mM': best_conc,
                'best_prior_score': best_score,
                'al_strategy': strategy_mode,
                'warnings': warnings_list,
                'is_capped_by_solubility': is_capped_by_solubility,
                'bounded_range_mM': [round(lower_bound, 4), round(upper_bound, 4)],
            },
        )
