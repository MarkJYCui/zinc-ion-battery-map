"""
Multi-Factor Design of Experiments (DoE) & Constrained Bayesian Optimization Engine
for Zinc-Ion Batteries (ZIB).
Module 2: Autonomous Design of Experiments (DoE), Bayesian Optimization & Robotic Dispensing.

Supports Latin Hypercube Sampling (LHS), Sobol quasi-random sequences (QMC),
inscribed Central Composite Design (CCD: face-centered, rotatable, orthogonal), and
constrained multi-objective Bayesian Optimization (`BayesianOptimizationEngine`).
Enforces shared physical feasibility constraints (`FormulationConstraints`) across all methods.
"""

from __future__ import annotations

import math
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.gaussian_process.kernels import Kernel

from core.formulation_utils import (
    coerce_observations,
    compute_polytope_vertices,
    is_point_feasible,
    round_point_preserving_feasibility,
    sample_feasible_candidates,
    validate_finite_float,
)
from localization import get_text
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

# Backward-compatible private alias (use `core.formulation_utils.coerce_observations` directly)
_coerce_prior_observations = coerce_observations


def _validate_range(
    rng: Sequence[float],
    name: str,
    *,
    allow_negative: bool = False,
) -> Tuple[float, float]:
    """Validate a 2-element [min, max] numeric range."""
    if not isinstance(rng, (list, tuple)) or len(rng) != 2:
        raise ValueError(f"{name} must be a 2-element [min, max] sequence, got {rng!r}")
    lo, hi = rng[0], rng[1]
    if allow_negative:
        if isinstance(lo, bool) or isinstance(hi, bool):
            raise ValueError(f"{name} bounds must be numeric, got {rng!r}")
        lo_f, hi_f = float(lo), float(hi)
        if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
            raise ValueError(f"{name} bounds must be finite, got {rng!r}")
    else:
        lo_f = validate_finite_float(lo, f"{name} lower bound", allow_zero=True)
        hi_f = validate_finite_float(hi, f"{name} upper bound", allow_zero=True)
    if lo_f > hi_f:
        raise ValueError(f"{name} lower bound ({lo_f}) cannot exceed upper bound ({hi_f})")
    return lo_f, hi_f


def _round_point_preserving_feasibility(
    add_raw: float,
    salt_raw: float,
    temp_raw: Optional[float],
    constraints: Optional[FormulationConstraints],
) -> Tuple[float, float, Optional[float]]:
    """Round coordinates cleanly via canonical `core.formulation_utils.round_point_preserving_feasibility`."""
    return round_point_preserving_feasibility(
        add_raw,
        salt_raw,
        constraints,
        temperature_C=temp_raw,
    )


def _project_point_to_feasible(
    point: np.ndarray,
    feasible_center: np.ndarray,
    constraints: FormulationConstraints,
) -> np.ndarray:
    """Project an infeasible CCD point along the segment toward a feasible interior anchor."""
    temp_val = float(point[2]) if len(point) >= 3 else None
    if is_point_feasible(float(point[0]), float(point[1]), constraints, temperature_C=temp_val):
        return point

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
    """Multi-factor Design of Experiments & Bayesian Optimization generator for autonomous electrolyte optimization."""

    def __init__(self) -> None:
        self.profiles = CANONICAL_ELECTROLYTE_PROFILES

    def _resolve_domain(
        self,
        anchor: ConcentrationAnchor,
        *,
        salt_range_override: Optional[Sequence[float]] = None,
        temperature_range: Optional[Sequence[float]] = None,
        constraints: Optional[FormulationConstraints] = None,
        additive_stock_conc_mM: Optional[float] = None,
        salt_stock_conc_M: Optional[float] = None,
        total_volume_uL: float = 2000.0,
        min_pipette_uL: float = 5.0,
        enforce_stock_balance: Optional[bool] = None,
        enforce_min_pipette: Optional[bool] = None,
    ) -> Tuple[Dict[str, Any], FormulationConstraints, Optional[Tuple[float, float]]]:
        """Resolve salt/temperature bounds and canonical `FormulationConstraints` for any DoE/BO method."""
        if anchor.min_conc > anchor.max_conc:
            raise ValueError(
                f"Anchor min_conc ({anchor.min_conc}) cannot exceed max_conc ({anchor.max_conc})"
            )

        target_salt = anchor.target_electrolyte_salt
        profile = self.profiles.get(target_salt, self.profiles["ZnSO4"])

        if salt_range_override is not None:
            salt_min, salt_max = _validate_range(salt_range_override, "salt_range_override", allow_negative=False)
        elif constraints is not None:
            salt_min, salt_max = float(constraints.salt_min_M), float(constraints.salt_max_M)
        else:
            salt_min = float(profile["molarity_range"][0])
            salt_max = float(profile["molarity_range"][1])

        temp_bounds: Optional[Tuple[float, float]] = None
        if temperature_range is not None:
            temp_bounds = _validate_range(temperature_range, "temperature_range", allow_negative=True)
        elif (
            constraints is not None
            and constraints.include_temperature
            and constraints.temperature_min_C is not None
            and constraints.temperature_max_C is not None
        ):
            temp_bounds = (float(constraints.temperature_min_C), float(constraints.temperature_max_C))

        if constraints is not None:
            active_constraints = constraints
        else:
            has_stocks = additive_stock_conc_mM is not None or salt_stock_conc_M is not None
            eff_enforce_stock = has_stocks if enforce_stock_balance is None else bool(enforce_stock_balance)
            eff_enforce_pip = has_stocks if enforce_min_pipette is None else bool(enforce_min_pipette)
            active_constraints = FormulationConstraints.from_anchor(
                anchor=anchor,
                salt_range=(salt_min, salt_max),
                temperature_range=temp_bounds,
                additive_stock_conc_mM=additive_stock_conc_mM,
                salt_stock_conc_M=salt_stock_conc_M,
                total_volume_uL=total_volume_uL,
                min_pipette_uL=min_pipette_uL,
                enforce_stock_balance=eff_enforce_stock,
                enforce_min_pipette=eff_enforce_pip,
            )

        eff_add_min = float(active_constraints.additive_min_mM)
        eff_add_max = float(active_constraints.effective_additive_max_mM)
        if eff_add_min > eff_add_max:
            raise ValueError(
                f"Effective additive lower bound ({eff_add_min}) exceeds upper bound ({eff_add_max})."
            )
        return profile, active_constraints, temp_bounds

    @staticmethod
    def _build_parameters(
        anchor: ConcentrationAnchor,
        profile: Dict[str, Any],
        active_constraints: FormulationConstraints,
        temp_bounds: Optional[Tuple[float, float]],
        *,
        best_conc: Optional[float] = None,
        is_bo: bool = False,
    ) -> List[DoEParameter]:
        """Construct canonical 2- or 3-factor DoEParameter descriptors from active constraints."""
        eff_add_min = float(active_constraints.additive_min_mM)
        eff_add_max = float(active_constraints.effective_additive_max_mM)
        salt_min = float(active_constraints.salt_min_M)
        salt_max = float(active_constraints.salt_max_M)
        target_salt = anchor.target_electrolyte_salt
        suffix = " (BO)" if is_bo else ""

        add_base = best_conc if best_conc is not None else anchor.shifted_anchor_conc
        salt_base = float(profile["default_molarity"])
        if is_bo:
            salt_base = min(max(salt_base, salt_min), salt_max)

        parameters = [
            DoEParameter(
                name="additive_conc_mM",
                display_name=f"{anchor.additive_name} Concentration{suffix}",
                unit="mM",
                min_val=round(eff_add_min, 4),
                max_val=round(eff_add_max, 4),
                baseline_val=round(min(max(add_base, eff_add_min), eff_add_max), 4),
            ),
            DoEParameter(
                name="salt_conc_M",
                display_name=f"{target_salt} Salt Concentration{suffix}",
                unit="M",
                min_val=round(salt_min, 4) if is_bo else salt_min,
                max_val=round(salt_max, 4) if is_bo else salt_max,
                baseline_val=round(salt_base, 4) if is_bo else salt_base,
            ),
        ]

        if temp_bounds is not None:
            t_lo, t_hi = float(temp_bounds[0]), float(temp_bounds[1])
            t_mid = (
                round(0.5 * (t_lo + t_hi), 2)
                if is_bo
                else (25.0 if t_lo <= 25.0 <= t_hi else round(0.5 * (t_lo + t_hi), 2))
            )
            parameters.append(
                DoEParameter(
                    name="temperature_C",
                    display_name=f"Operating / Formulation Temperature{suffix}",
                    unit="°C",
                    min_val=t_lo,
                    max_val=t_hi,
                    baseline_val=float(t_mid),
                )
            )
        return parameters

    def _run_bayesian_plan(
        self,
        *,
        anchor: ConcentrationAnchor,
        plan_anchor: ConcentrationAnchor,
        active_constraints: FormulationConstraints,
        num_samples: int,
        seed: int,
        prior_observations: Optional[Sequence[Any]],
        al_strategy: str,
        objectives: Optional[List[ObjectiveSpec]],
        iteration_round: int,
        start_sample_index: Optional[int],
        min_dist_norm: float,
        kernel_factory: Optional[Callable[[int], Kernel]],
        lang: str = "en",
    ) -> Tuple[
        List[FormulationPoint],
        List[OptimizationObservation],
        Dict[str, Any],
        List[str],
        str,
        Optional[float],
    ]:
        """Shared constrained BO execution path backing both `create_plan('bayesian')` and `generate_adaptive_plan`."""
        slim_obs = coerce_observations(prior_observations)
        resolved_objectives = (
            objectives
            if objectives is not None and len(objectives) > 0
            else infer_objectives_from_observations(slim_obs)
        )
        eff_start_idx = (
            start_sample_index
            if start_sample_index is not None
            else (len(slim_obs) + 1 if slim_obs else 1)
        )

        bo_engine = BayesianOptimizationEngine(
            constraints=active_constraints,
            objectives=resolved_objectives,
            kernel_factory=kernel_factory,
        )
        bo_engine.tell(slim_obs, seed=seed, lang=lang)
        formulations, bo_diag = bo_engine.ask(
            batch_size=num_samples,
            strategy=al_strategy,
            seed=seed,
            min_dist_norm=min_dist_norm,
            iteration_round=iteration_round,
            start_sample_index=eff_start_idx,
            lang=lang,
        )

        viable_priors = [o for o in slim_obs if o.status != "pending_cycling" and o.is_viable]
        best_conc: Optional[float] = None
        best_score: Optional[float] = bo_diag.best_viable_score
        if viable_priors:
            from orchestration.scoring import score_observation

            def _obs_merit(obs: OptimizationObservation) -> float:
                sc = score_observation(obs, specs=resolved_objectives)
                return float(sc) if (sc is not None and math.isfinite(sc)) else -float("inf")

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
            warn_msg = get_text("doe_warn_esol_guardrail", lang=lang, ceiling=ceiling)
            if warn_msg not in warnings_list:
                warnings_list.append(warn_msg)

        rationale = plan_anchor.electrolyte_adjustment_rationale
        if is_capped_by_solubility and ceiling is not None:
            rationale += get_text(
                "doe_rationale_bo_esol_tag",
                lang=lang,
                round_num=iteration_round,
                ceiling=ceiling,
            )
        if is_capped_by_solubility:
            plan_anchor.is_capped_by_solubility = True

        extra_meta: Dict[str, Any] = {
            "iteration_round": iteration_round,
            "best_prior_conc_mM": best_conc,
            "best_prior_score": best_score,
            "al_strategy": bo_diag.strategy,
            "warnings": warnings_list,
            "is_capped_by_solubility": is_capped_by_solubility,
            "bounded_range_mM": [round(lower_bound, 4), round(upper_bound, 4)],
            "bo_diagnostics": bo_diag.model_dump(),
        }
        return formulations, slim_obs, extra_meta, warnings_list, rationale, best_conc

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
        enforce_stock_balance: Optional[bool] = None,
        enforce_min_pipette: Optional[bool] = None,
        prior_observations: Optional[Sequence[Any]] = None,
        al_strategy: str = "balanced",
        objectives: Optional[List[ObjectiveSpec]] = None,
        iteration_round: int = 0,
        start_sample_index: Optional[int] = None,
        min_dist_norm: float = 0.03,
        kernel_factory: Optional[Callable[[int], Kernel]] = None,
        lang: str = "en",
    ) -> DoEPlan:
        """
        Generate a complete DoEPlan for autonomous battery formulation (`lhs`, `sobol`, `ccd`, or `bayesian`).
        """
        profile, active_constraints, temp_bounds = self._resolve_domain(
            anchor,
            salt_range_override=salt_range_override,
            temperature_range=temperature_range,
            constraints=constraints,
            additive_stock_conc_mM=additive_stock_conc_mM,
            salt_stock_conc_M=salt_stock_conc_M,
            total_volume_uL=total_volume_uL,
            min_pipette_uL=min_pipette_uL,
            enforce_stock_balance=enforce_stock_balance,
            enforce_min_pipette=enforce_min_pipette,
        )

        target_salt = anchor.target_electrolyte_salt
        method_raw = (method or "lhs").strip().lower()
        plan_warnings: List[str] = []
        extra_meta: Dict[str, Any] = {}
        slim_prior_obs: List[OptimizationObservation] = []
        plan_anchor = anchor.model_copy(deep=True)
        rationale = plan_anchor.electrolyte_adjustment_rationale
        best_conc: Optional[float] = None
        is_bo = False

        if method_raw in ("lhs", "latin_hypercube", "latin hypercube"):
            method_canonical = "lhs"
            if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
                raise ValueError(f"num_samples must be a positive integer, got {num_samples!r}")
            parameters = self._build_parameters(plan_anchor, profile, active_constraints, temp_bounds)
            formulations = self._generate_lhs(
                parameters=parameters,
                num_samples=num_samples,
                seed=seed,
                constraints=active_constraints,
            )
        elif method_raw in ("sobol", "qmc", "quasi_random"):
            method_canonical = "sobol"
            if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
                raise ValueError(f"num_samples must be a positive integer, got {num_samples!r}")
            parameters = self._build_parameters(plan_anchor, profile, active_constraints, temp_bounds)
            formulations = self._generate_sobol(
                parameters=parameters,
                num_samples=num_samples,
                seed=seed,
                constraints=active_constraints,
            )
        elif method_raw in ("ccd", "central_composite", "central composite"):
            method_canonical = "ccd"
            if isinstance(ccd_center_points, bool) or not isinstance(ccd_center_points, int) or ccd_center_points < 0:
                raise ValueError(f"ccd_center_points must be a non-negative integer, got {ccd_center_points!r}")
            parameters = self._build_parameters(plan_anchor, profile, active_constraints, temp_bounds)
            formulations, ccd_meta, ccd_warns = self._generate_ccd(
                parameters=parameters,
                center_points=ccd_center_points,
                alpha_mode=alpha_mode,
                constraints=active_constraints,
                lang=lang,
            )
            extra_meta.update(ccd_meta)
            plan_warnings.extend(ccd_warns)
        elif method_raw in ("bayesian", "bo", "bayesian_optimization", "bayes"):
            method_canonical = "bayesian"
            is_bo = True
            if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
                raise ValueError(f"num_samples must be a positive integer, got {num_samples!r}")
            formulations, slim_prior_obs, bo_meta, bo_warns, rationale, best_conc = self._run_bayesian_plan(
                anchor=anchor,
                plan_anchor=plan_anchor,
                active_constraints=active_constraints,
                num_samples=num_samples,
                seed=seed,
                prior_observations=prior_observations,
                al_strategy=al_strategy,
                objectives=objectives,
                iteration_round=iteration_round,
                start_sample_index=start_sample_index,
                min_dist_norm=min_dist_norm,
                kernel_factory=kernel_factory,
                lang=lang,
            )
            extra_meta.update(bo_meta)
            plan_warnings.extend(bo_warns)
            parameters = self._build_parameters(
                plan_anchor, profile, active_constraints, temp_bounds, best_conc=best_conc, is_bo=True
            )
        else:
            raise ValueError(
                f"Unsupported DoE method '{method}'. Must be 'lhs', 'sobol', 'ccd', or 'bayesian'."
            )

        method_tag = f"BO_R{iteration_round}" if (is_bo and iteration_round > 0) else method_canonical.upper()
        plan_id = f"DOE_{target_salt}_{plan_anchor.additive_name.replace(' ', '_')}_{method_tag}_{uuid.uuid4().hex[:6]}"

        meta: Dict[str, Any] = {
            "seed": seed,
            "num_formulations": len(formulations),
            "num_factors": len(parameters),
            "target_profile": profile["display_name"],
            "constraints": active_constraints.model_dump(),
        }
        meta.update(extra_meta)
        if plan_warnings:
            meta["warnings"] = plan_warnings

        prior_obs_field: List[Union[OptimizationObservation, FormulatedCellResult]] = list(slim_prior_obs)

        return DoEPlan(
            plan_id=plan_id,
            additive_name=plan_anchor.additive_name,
            target_electrolyte_salt=target_salt,
            target_salt_default_molarity=float(profile["default_molarity"]),
            target_salt_molarity_range=[float(active_constraints.salt_min_M), float(active_constraints.salt_max_M)],
            method=method_canonical,
            anchor=plan_anchor,
            parameters=parameters,
            formulations=formulations,
            electrolyte_adjustment_rationale=rationale,
            iteration_round=iteration_round,
            prior_observations=prior_obs_field,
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
        """Generate Latin Hypercube Sampling (LHS) matrix strictly respecting FormulationConstraints."""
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
        if mode == "face":
            return 1.0, "face"
        if mode == "rotatable":
            return float(2.0 ** (k / 4.0)), "rotatable"
        if mode == "orthogonal":
            n_total = n_f + n_a + center_points
            radicand = (math.sqrt(float(n_total * n_f)) - float(n_f)) / 2.0
            return float(math.sqrt(max(radicand, 0.0))), "orthogonal"
        raise ValueError(
            f"Unsupported CCD alpha_mode '{alpha_mode}'. Must be 'face', 'rotatable', or 'orthogonal'."
        )

    def _generate_ccd(
        self,
        parameters: List[DoEParameter],
        center_points: int,
        alpha_mode: str,
        constraints: Optional[FormulationConstraints] = None,
        *,
        lang: str = "en",
    ) -> Tuple[List[FormulationPoint], Dict[str, Any], List[str]]:
        """Generate an inscribed Central Composite Design (CCI / CCF) matrix strictly within factor bounds."""
        k = len(parameters)
        alpha, canonical_mode = self._compute_ccd_alpha(k, center_points, alpha_mode)

        bounds_arrays = [np.array([-1.0, 1.0]) for _ in range(k)]
        grid = np.meshgrid(*bounds_arrays, indexing="xy")
        factorial_points = np.vstack([g.ravel() for g in grid]).T

        axial_points = np.empty((2 * k, k), dtype=float)
        axial_points[0::2] = -alpha * np.eye(k)
        axial_points[1::2] = alpha * np.eye(k)

        if center_points > 0:
            all_coded = np.vstack([factorial_points, axial_points, np.zeros((center_points, k), dtype=float)])
        else:
            all_coded = np.vstack([factorial_points, axial_points])

        point_types = (
            ["factorial"] * len(factorial_points)
            + ["axial"] * len(axial_points)
            + ["center"] * center_points
        )

        min_vals = np.array([p.min_val for p in parameters], dtype=float)
        max_vals = np.array([p.max_val for p in parameters], dtype=float)
        mids = 0.5 * (min_vals + max_vals)
        halfs = 0.5 * (max_vals - min_vals)

        scale_denom = max(1.0, alpha)
        physical_points = np.clip(mids + (all_coded / scale_denom) * halfs, min_vals, max_vals)

        ccd_warnings: List[str] = []
        n_projected = 0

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
                ccd_warnings.append(get_text("doe_warn_ccd_projection", lang=lang, count=n_projected))

        formulations: List[FormulationPoint] = []
        for i, (coords, p_type) in enumerate(zip(physical_points, point_types)):
            sample_id = f"S{i + 1:02d}"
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

        ccd_meta: Dict[str, Any] = {
            "ccd_alpha_mode": canonical_mode,
            "ccd_alpha": round(alpha, 6),
            "ccd_inscribed_scale": round(1.0 / scale_denom, 6),
            "ccd_center_points": center_points,
            "ccd_projected_points": n_projected,
        }
        return formulations, ccd_meta, ccd_warnings

    def generate_adaptive_plan(
        self,
        anchor: ConcentrationAnchor,
        prior_results: Sequence[Any],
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
        enforce_stock_balance: Optional[bool] = None,
        enforce_min_pipette: Optional[bool] = None,
        min_dist_norm: float = 0.03,
        kernel_factory: Optional[Callable[[int], Kernel]] = None,
        lang: str = "en",
    ) -> DoEPlan:
        """
        Generate an adaptive multi-dimensional constrained Bayesian Optimization plan
        from prior experimental observations by delegating directly to `create_plan(method='bayesian')`.
        """
        return self.create_plan(
            anchor=anchor,
            method="bayesian",
            num_samples=num_samples,
            seed=seed,
            salt_range_override=salt_range_override,
            temperature_range=temperature_range,
            constraints=constraints,
            additive_stock_conc_mM=additive_stock_conc_mM,
            salt_stock_conc_M=salt_stock_conc_M,
            total_volume_uL=total_volume_uL,
            min_pipette_uL=min_pipette_uL,
            enforce_stock_balance=enforce_stock_balance,
            enforce_min_pipette=enforce_min_pipette,
            prior_observations=prior_results,
            al_strategy=al_strategy,
            objectives=objectives,
            iteration_round=iteration_round,
            start_sample_index=start_sample_index,
            min_dist_norm=min_dist_norm,
            kernel_factory=kernel_factory,
            lang=lang,
        )
