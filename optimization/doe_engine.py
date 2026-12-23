"""
Multi-Factor Design of Experiments (DoE) & Constrained Bayesian Optimization Engine
for Zinc-Ion Batteries (ZIB).
Module 2: Autonomous Design of Experiments (DoE), Bayesian Optimization & Robotic Dispensing.

Supports Latin Hypercube Sampling (LHS), Sobol quasi-random sequences (QMC),
inscribed Central Composite Design (CCD: face-centered, rotatable, orthogonal), and
constrained multi-objective Bayesian Optimization (`BayesianOptimizationEngine`).
Enforces shared physical feasibility constraints (`FormulationConstraints`) across all methods.
"""

import math
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.formulation_utils import (
    compute_polytope_vertices,
    is_point_feasible,
    sample_feasible_candidates,
)
from models import (
    ConcentrationAnchor,
    DoEParameter,
    DoEPlan,
    FormulatedCellResult,
    FormulationConstraints,
    FormulationPoint,
    OptimizationObservation,
)
from optimization.bo_engine import (
    BayesianOptimizationEngine,
    ObjectiveSpec,
    infer_objectives_from_observations,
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


def _coerce_prior_observations(prior_results: Optional[Sequence[Any]]) -> List[OptimizationObservation]:
    """Convert heterogeneous prior records (OptimizationObservation / FormulatedCellResult / dict) to slim observations."""
    if not prior_results:
        return []
    observations: List[OptimizationObservation] = []
    for item in prior_results:
        if isinstance(item, OptimizationObservation):
            observations.append(item.model_copy(deep=True))
        elif isinstance(item, FormulatedCellResult):
            obs = OptimizationObservation.from_cell_result(item)
            # Lightweight scalar-score test fixtures leave status="pending_cycling" without a report
            if (
                item.analysis_report is None
                and obs.status == "pending_cycling"
                and obs.performance_score is not None
                and math.isfinite(obs.performance_score)
            ):
                obs = obs.model_copy(update={"status": "viable", "is_viable": True})
            observations.append(obs)
        elif isinstance(item, dict):
            if "objectives" in item or "is_viable" in item:
                observations.append(OptimizationObservation.model_validate(item))
            else:
                cell = FormulatedCellResult.model_validate(item)
                obs = OptimizationObservation.from_cell_result(cell)
                if (
                    cell.analysis_report is None
                    and obs.status == "pending_cycling"
                    and obs.performance_score is not None
                    and math.isfinite(obs.performance_score)
                ):
                    obs = obs.model_copy(update={"status": "viable", "is_viable": True})
                observations.append(obs)
        else:
            # Duck-typed fallback for lightweight mock objects in tests
            conc = float(getattr(item, "additive_conc_mM", 0.0))
            salt = float(getattr(item, "salt_conc_M", 2.0))
            temp = getattr(item, "temperature_C", None)
            raw_score = getattr(item, "performance_score", None)
            score = float(raw_score) if (raw_score is not None and math.isfinite(float(raw_score))) else None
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


class DoEEngine:
    """Multi-factor Design of Experiments & Bayesian Optimization generator for autonomous electrolyte optimization."""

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
        prior_observations: Optional[Sequence[Any]] = None,
        al_strategy: str = "balanced",
        objectives: Optional[List[ObjectiveSpec]] = None,
        iteration_round: int = 0,
        start_sample_index: Optional[int] = None,
        min_dist_norm: float = 0.03,
        kernel_factory: Optional[Any] = None,
    ) -> DoEPlan:
        """
        Generate a complete DoEPlan for autonomous battery formulation.

        Args:
            anchor: The ConcentrationAnchor instance for the additive.
            method: 'lhs' (Latin Hypercube), 'sobol' (Sobol QMC), 'ccd' (inscribed Central Composite Design),
                or 'bayesian' (constrained multi-objective Bayesian Optimization).
            num_samples: Number of samples for LHS / Sobol / Bayesian (ignored for CCD; must be > 0).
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
            prior_observations: Optional prior OptimizationObservation / FormulatedCellResult records for method='bayesian'.
            al_strategy: Acquisition policy for method='bayesian' ('balanced', 'exploration'/'fastest', 'exploitation'/'refine').
            objectives: Optional ObjectiveSpec list for method='bayesian' (inferred automatically if omitted).
            iteration_round: Active-learning round index for method='bayesian'.
            start_sample_index: Optional 1-based starting sample ID index for method='bayesian'.
            min_dist_norm: Minimum normalized Euclidean separation from prior and intra-batch points for method='bayesian'.
            kernel_factory: Optional custom GP kernel factory hook (e.g., Stage 4 RDKit Tanimoto kernels).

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
        slim_prior_obs: List[OptimizationObservation] = []
        plan_anchor = anchor.model_copy(deep=True)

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
        elif method_raw in ('bayesian', 'bo', 'bayesian_optimization', 'bayes'):
            method_canonical = 'bayesian'
            if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
                raise ValueError(f"num_samples must be a positive integer, got {num_samples!r}")
            slim_prior_obs = _coerce_prior_observations(prior_observations)
            resolved_objectives = (
                objectives
                if objectives is not None and len(objectives) > 0
                else infer_objectives_from_observations(slim_prior_obs)
            )
            bo_engine = BayesianOptimizationEngine(
                constraints=active_constraints,
                objectives=resolved_objectives,
                kernel_factory=kernel_factory,
            )
            bo_engine.tell(slim_prior_obs, seed=seed)
            formulations, bo_diag = bo_engine.ask(
                batch_size=num_samples,
                strategy=al_strategy,
                seed=seed,
                min_dist_norm=min_dist_norm,
                iteration_round=iteration_round,
                start_sample_index=start_sample_index,
            )
            extra_meta['bo_diagnostics'] = bo_diag.model_dump()
            extra_meta['al_strategy'] = bo_diag.strategy
            plan_warnings.extend(bo_diag.warnings)
        else:
            raise ValueError(
                f"Unsupported DoE method '{method}'. Must be 'lhs', 'sobol', 'ccd', or 'bayesian'."
            )

        plan_id = f"DOE_{target_salt}_{plan_anchor.additive_name.replace(' ', '_')}_{method_canonical.upper()}_{uuid.uuid4().hex[:6]}"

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
            additive_name=plan_anchor.additive_name,
            target_electrolyte_salt=target_salt,
            target_salt_default_molarity=profile['default_molarity'],
            target_salt_molarity_range=[float(active_constraints.salt_min_M), float(active_constraints.salt_max_M)],
            method=method_canonical,
            anchor=plan_anchor,
            parameters=parameters,
            formulations=formulations,
            electrolyte_adjustment_rationale=plan_anchor.electrolyte_adjustment_rationale,
            iteration_round=iteration_round,
            prior_observations=slim_prior_obs,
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
        objectives: Optional[List[ObjectiveSpec]] = None,
        additive_stock_conc_mM: Optional[float] = None,
        salt_stock_conc_M: Optional[float] = None,
        total_volume_uL: float = 2000.0,
        min_pipette_uL: float = 5.0,
        min_dist_norm: float = 0.03,
        kernel_factory: Optional[Any] = None,
    ) -> DoEPlan:
        """
        Generate an adaptive multi-dimensional constrained Bayesian Optimization plan
        from prior experimental observations (replaces legacy 1D heuristic, fixing A2-01 & A2-02).

        Preserves backward-compatible signature while:
        - Optimizing jointly over `(additive_conc_mM, salt_conc_M[, temperature_C])`.
        - Enforcing ESOL 80% ceiling, linear stock-volume balance, `5.0 uL` pipetting floor,
          and prior + intra-batch distance exclusion.
        - Copying `anchor` instead of mutating caller's `ConcentrationAnchor` in place.
        - Persisting slim `OptimizationObservation`s in `prior_observations` and full
          `BODiagnostics` in `metadata['bo_diagnostics']`.
        """
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
            raise ValueError(f"num_samples must be a positive integer, got {num_samples!r}")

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

        slim_obs = _coerce_prior_observations(prior_results)
        if not slim_obs:
            return self.create_plan(
                anchor=anchor,
                method="bayesian",
                num_samples=num_samples,
                seed=seed,
                salt_range_override=[salt_min, salt_max],
                temperature_range=list(temp_bounds) if temp_bounds is not None else None,
                constraints=active_constraints,
                prior_observations=[],
                al_strategy=al_strategy,
                objectives=objectives,
                iteration_round=iteration_round,
                start_sample_index=start_sample_index or 1,
                min_dist_norm=min_dist_norm,
                kernel_factory=kernel_factory,
            )

        resolved_objectives = (
            objectives
            if objectives is not None and len(objectives) > 0
            else infer_objectives_from_observations(slim_obs)
        )

        if start_sample_index is None:
            start_sample_index = len(slim_obs) + 1

        bo_engine = BayesianOptimizationEngine(
            constraints=active_constraints,
            objectives=resolved_objectives,
            kernel_factory=kernel_factory,
        )
        bo_engine.tell(slim_obs, seed=seed)
        formulations, bo_diag = bo_engine.ask(
            batch_size=num_samples,
            strategy=al_strategy,
            seed=seed,
            min_dist_norm=min_dist_norm,
            iteration_round=iteration_round,
            start_sample_index=start_sample_index,
        )

        # Compute summary metadata from viable priors cleanly without None/NaN issues
        viable_priors = [o for o in slim_obs if o.status != "pending_cycling" and o.is_viable]
        best_conc: Optional[float] = None
        best_score: Optional[float] = bo_diag.best_viable_score
        if viable_priors:
            def _obs_merit(o: OptimizationObservation) -> float:
                if o.performance_score is not None and math.isfinite(o.performance_score):
                    return float(o.performance_score)
                act_h = o.objectives.get("active_lifespan_hours")
                ov_mv = o.objectives.get("mean_overpotential_mv")
                if act_h is not None and ov_mv is not None:
                    return float(act_h) / (1.0 + max(0.0, float(ov_mv)) / 50.0)
                return -float("inf")

            best_obs = max(viable_priors, key=_obs_merit)
            best_conc = float(best_obs.additive_conc_mM)
            if best_score is None:
                m_val = _obs_merit(best_obs)
                best_score = round(m_val, 4) if math.isfinite(m_val) else None

        lower_bound = float(active_constraints.additive_min_mM)
        upper_bound = float(active_constraints.effective_additive_max_mM)
        ceiling = active_constraints.solubility_ceiling_mM if active_constraints.solubility_applicable else None

        warnings_list: List[str] = list(bo_diag.warnings)
        is_capped_by_solubility = bool(
            anchor.is_capped_by_solubility
            or (ceiling is not None and float(anchor.max_conc) > float(ceiling) + 1e-9)
        )
        if is_capped_by_solubility and ceiling is not None:
            warn_msg = (
                f"Physical guardrail active: Delaney ESOL 80% saturation ceiling ({ceiling:.2f} mM) "
                f"hard-enforced across Bayesian Optimization search domain."
            )
            if warn_msg not in warnings_list:
                warnings_list.append(warn_msg)

        param_additive = DoEParameter(
            name='additive_conc_mM',
            display_name=f"{anchor.additive_name} Concentration (BO)",
            unit='mM',
            min_val=round(lower_bound, 4),
            max_val=round(upper_bound, 4),
            baseline_val=round(
                min(max(best_conc if best_conc is not None else anchor.shifted_anchor_conc, lower_bound), upper_bound),
                4,
            ),
        )
        param_salt = DoEParameter(
            name='salt_conc_M',
            display_name=f"{target_salt} Salt Concentration (BO)",
            unit='M',
            min_val=round(float(active_constraints.salt_min_M), 4),
            max_val=round(float(active_constraints.salt_max_M), 4),
            baseline_val=round(
                min(
                    max(float(profile['default_molarity']), float(active_constraints.salt_min_M)),
                    float(active_constraints.salt_max_M),
                ),
                4,
            ),
        )
        parameters = [param_additive, param_salt]

        if active_constraints.include_temperature:
            t_lo = float(active_constraints.temperature_min_C)
            t_hi = float(active_constraints.temperature_max_C)
            parameters.append(
                DoEParameter(
                    name='temperature_C',
                    display_name='Operating / Formulation Temperature (BO)',
                    unit='°C',
                    min_val=t_lo,
                    max_val=t_hi,
                    baseline_val=round(0.5 * (t_lo + t_hi), 2),
                )
            )

        plan_id = f"DOE_{target_salt}_{anchor.additive_name.replace(' ', '_')}_BO_R{iteration_round}_{uuid.uuid4().hex[:6]}"
        rationale = anchor.electrolyte_adjustment_rationale
        if is_capped_by_solubility and ceiling is not None:
            rationale += f" [BO round {iteration_round}: Delaney ESOL ceiling {ceiling:.2f} mM enforced]"

        # Copy anchor rather than mutating caller's ConcentrationAnchor in place (A2-02)
        plan_anchor = anchor.model_copy(deep=True)
        if is_capped_by_solubility:
            plan_anchor.is_capped_by_solubility = True

        return DoEPlan(
            plan_id=plan_id,
            additive_name=plan_anchor.additive_name,
            target_electrolyte_salt=target_salt,
            target_salt_default_molarity=profile['default_molarity'],
            target_salt_molarity_range=[float(active_constraints.salt_min_M), float(active_constraints.salt_max_M)],
            method="bayesian",
            anchor=plan_anchor,
            parameters=parameters,
            formulations=formulations,
            electrolyte_adjustment_rationale=rationale,
            iteration_round=iteration_round,
            prior_observations=slim_obs,
            metadata={
                'seed': seed,
                'num_formulations': len(formulations),
                'num_factors': len(parameters),
                'target_profile': profile['display_name'],
                'iteration_round': iteration_round,
                'best_prior_conc_mM': best_conc,
                'best_prior_score': best_score,
                'al_strategy': bo_diag.strategy,
                'warnings': warnings_list,
                'is_capped_by_solubility': is_capped_by_solubility,
                'bounded_range_mM': [round(lower_bound, 4), round(upper_bound, 4)],
                'constraints': active_constraints.model_dump(),
                'bo_diagnostics': bo_diag.model_dump(),
            },
        )
