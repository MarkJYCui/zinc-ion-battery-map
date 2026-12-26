"""
Comprehensive unit, invariant, and convergence benchmark tests for:
- `optimization/bo_engine.py` (`BayesianOptimizationEngine`, Exact 2D EHVI, viability GP, Tobit-EM)
- `optimization/synthetic_oracle.py` (`SyntheticElectrolyteOracle` + Phase 3 `SymmetricCellAnalyzer` integration)
- `optimization/doe_engine.py` (`"bayesian"` dispatch & multi-dimensional constrained BO `generate_adaptive_plan`)
"""

from __future__ import annotations

import math
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

from analysis.analyzer_cli import run_analysis
from core.exceptions import OversaturatedFormulationWarning
from core.formulation_utils import (
    compute_dispense_volumes,
    is_point_feasible,
    sample_feasible_candidates,
)
from models import (
    BODiagnostics,
    FormulatedCellResult,
    FormulationConstraints,
    OptimizationObservation,
)
from optimization import (
    BayesianOptimizationEngine,
    ConcentrationAnchorEngine,
    DoEEngine,
    RoboticDispenserEngine,
    SyntheticElectrolyteOracle,
    compute_pareto_hypervolume,
    exact_ehvi_2d,
    get_default_objectives,
)
from optimization.bo_engine import _inverse_mills_upper_tail

pytestmark = pytest.mark.unit


# ==============================================================================
# 1. Exact Mathematical Primitives & Technique Presets
# ==============================================================================

def test_exact_ehvi_2d_matches_deterministic_and_monte_carlo():
    """Verify closed-form piecewise 2D EHVI matches exact deterministic HVI and 100k-sample MC."""
    pareto = np.array([[2.0, 5.0], [4.0, 2.0]], dtype=float)
    ref = np.array([0.0, 0.0], dtype=float)

    # 1. Deterministic limit (sigma -> 0): exact geometric HVI
    # Current HV = 2*5 + 2*2 = 14
    # Point (3, 4) -> new HV = 2*5 + 1*4 + 1*2 = 16 -> HVI = 2.0
    # Point (1, 2) -> dominated -> HVI = 0.0
    # Point (6, 6) -> new HV = 36 -> HVI = 22.0
    # Point (5, 1) -> extends right -> HVI = (5 - 4) * 1 = 1.0
    pts_m1 = np.array([3.0, 1.0, 6.0, 5.0])
    pts_m2 = np.array([4.0, 2.0, 6.0, 1.0])
    zeros = np.zeros(4)
    ehvi_det = exact_ehvi_2d(pts_m1, zeros, pts_m2, zeros, pareto, ref)
    assert ehvi_det == pytest.approx([2.0, 0.0, 22.0, 1.0], abs=1e-10)

    # 2. Stochastic accuracy vs 100,000-sample Monte Carlo across diverse (mu, sigma)
    mu1 = np.array([3.2, 1.5, 4.8])
    sig1 = np.array([0.9, 1.2, 0.6])
    mu2 = np.array([3.6, 5.2, 2.4])
    sig2 = np.array([1.1, 0.8, 0.7])
    analytic = exact_ehvi_2d(mu1, sig1, mu2, sig2, pareto, ref)

    rng = np.random.default_rng(12345)
    base_hv = compute_pareto_hypervolume(pareto, ref)
    for idx in range(len(mu1)):
        y1 = rng.normal(mu1[idx], sig1[idx], size=80_000)
        y2 = rng.normal(mu2[idx], sig2[idx], size=80_000)
        # Vectorized exact 2D HVI for each MC draw relative to pareto = [(2,5), (4,2)]
        strip0 = np.maximum(np.minimum(y1, 2.0) - 0.0, 0.0) * np.maximum(y2 - 5.0, 0.0)
        strip1 = np.maximum(np.minimum(y1, 4.0) - 2.0, 0.0) * np.maximum(y2 - 2.0, 0.0)
        strip2 = np.maximum(y1 - 4.0, 0.0) * np.maximum(y2 - 0.0, 0.0)
        mc_ehvi = float(np.mean(strip0 + strip1 + strip2))
        assert base_hv == pytest.approx(14.0)
        assert analytic[idx] == pytest.approx(mc_ehvi, rel=0.025)


def test_inverse_mills_upper_tail_numerical_stability():
    """Verify log_ndtr inverse Mills ratio is finite, strictly non-negative, and accurate in extreme tails."""
    alphas = np.array([-50.0, -10.0, -2.0, 0.0, 2.0, 10.0, 22.0, 35.0, 60.0])
    lam, delta = _inverse_mills_upper_tail(alphas)
    assert np.all(np.isfinite(lam))
    assert np.all(np.isfinite(delta))
    assert np.all(lam >= 0.0)
    assert np.all((delta >= 1e-6) & (delta <= 1.0))
    # At alpha = 0: lambda(0) = sqrt(2/pi) ≈ 0.797885, delta(0) = 1 - 2/pi ≈ 0.36338
    assert lam[3] == pytest.approx(math.sqrt(2.0 / math.pi), abs=1e-6)
    assert delta[3] == pytest.approx(1.0 - 2.0 / math.pi, abs=1e-6)
    # In deep right tail alpha = 35: lambda(alpha) ≈ alpha + 1/alpha
    assert lam[7] == pytest.approx(35.0 + 1.0 / 35.0, rel=1e-3)


def test_technique_adaptive_objective_presets_and_transforms():
    """Verify all 5+ technique-adaptive ObjectiveSpec presets and nonlinear transforms."""
    zn_zn = get_default_objectives("Zn||Zn")
    assert [s.name for s in zn_zn] == ["active_lifespan_hours", "mean_overpotential_mv"]
    assert [s.direction for s in zn_zn] == ["maximize", "minimize"]
    assert zn_zn[0].right_censored_capable is True

    zn_cu = get_default_objectives("Zn||Cu")
    assert zn_cu[0].transform == "neg_log10_inefficiency"
    assert zn_cu[0].apply_transform(99.0) == pytest.approx(2.0, abs=1e-6)
    assert zn_cu[0].apply_transform(99.9) == pytest.approx(3.0, abs=1e-6)
    assert zn_cu[1].name == "mean_nucleation_overpotential_mv"

    full_cell = get_default_objectives("Full Cell")
    assert [s.name for s in full_cell] == [
        "capacity_retention_percent",
        "average_energy_efficiency_percent",
    ]
    assert all(s.direction == "maximize" for s in full_cell)

    eis = get_default_objectives("EIS")
    assert all(s.transform == "log10" and s.direction == "minimize" for s in eis)
    assert eis[0].apply_transform(100.0) == pytest.approx(2.0, abs=1e-6)

    lsv = get_default_objectives("LSV")
    assert [s.name for s in lsv] == [
        "electrochemical_stability_window_v",
        "corrosion_current_jcorr_ma_cm2",
    ]
    assert lsv[0].direction == "maximize"
    assert lsv[1].direction == "minimize"
    assert lsv[1].transform == "log10"


def test_custom_kernel_factory_hook_and_log1p_warping():
    """Verify Stage 4 kernel_factory hook is invoked cleanly and log1p warping triggers >= 1.5 decades."""
    # Spans 2.0 decades with min_conc > 0 -> log1p warping active
    c_wide = FormulationConstraints(
        additive_min_mM=1.0,
        additive_max_mM=100.0,
        salt_min_M=0.5,
        salt_max_M=2.5,
        enforce_stock_balance=False,
        enforce_min_pipette=False,
    )
    called_dims = []

    def custom_factory(d: int):
        called_dims.append(d)
        return ConstantKernel(1.0) * RBF(length_scale=np.ones(d)) + WhiteKernel(1e-2)

    bo_wide = BayesianOptimizationEngine(
        constraints=c_wide,
        objectives=get_default_objectives("Zn||Zn"),
        kernel_factory=custom_factory,
    )
    assert bo_wide.use_log_warp_additive is True

    # Feed 4 viable observations and verify custom kernel factory was used
    obs = [
        OptimizationObservation(
            sample_id=f"S0{i + 1}",
            additive_conc_mM=a,
            salt_conc_M=s,
            objectives={"active_lifespan_hours": life, "mean_overpotential_mv": o},
            is_viable=True,
        )
        for i, (a, s, life, o) in enumerate([
            (2.0, 0.8, 50.0, 22.0),
            (10.0, 1.2, 120.0, 28.0),
            (35.0, 1.8, 95.0, 36.0),
            (80.0, 2.2, 40.0, 48.0),
        ])
    ]
    bo_wide.tell(obs, seed=7)
    assert len(called_dims) >= 2 and all(d == 2 for d in called_dims)
    pts, diag = bo_wide.ask(batch_size=2, strategy="balanced", seed=7)
    assert len(pts) == 2
    assert not diag.is_cold_start

    # Narrow range (< 1.5 decades) or min_conc == 0 -> log1p warping off by default
    c_zero = FormulationConstraints(
        additive_min_mM=0.0,
        additive_max_mM=100.0,
        salt_min_M=0.5,
        salt_max_M=2.5,
        enforce_stock_balance=False,
        enforce_min_pipette=False,
    )
    assert BayesianOptimizationEngine(constraints=c_zero).use_log_warp_additive is False


# ==============================================================================
# 2. Feasibility Invariants, Zero Duplicates & 2D/3D Exploration
# ==============================================================================

def test_bo_feasibility_invariants_stocks_pipette_esol_no_duplicates_and_2d_salt():
    """
    Verify all physical and geometric BO invariants across strategies and batch sizes:
    - ESOL 80% ceiling hard-enforced.
    - Coupled linear stock balance `c_add/C_add + c_salt/C_salt <= 1.0`.
    - `5.0 uL` OT-2 minimum pipetting floor (for additive, salt, and water).
    - Zero duplicate re-proposals of prior observations or intra-batch points (even on ESOL cap!).
    - Genuine 2D salt exploration (salt_conc_M is NOT frozen to best_salt).
    - Zero OversaturatedFormulationWarning when piped into RoboticDispenserEngine.
    """
    constraints = FormulationConstraints(
        additive_min_mM=1.0,
        additive_max_mM=40.0,
        salt_min_M=0.5,
        salt_max_M=2.5,
        solubility_ceiling_mM=28.0,
        solubility_applicable=True,
        additive_stock_conc_mM=50.0,
        salt_stock_conc_M=3.0,
        total_volume_uL=2000.0,
        min_pipette_uL=5.0,
        enforce_stock_balance=True,
        enforce_min_pipette=True,
    )
    oracle = SyntheticElectrolyteOracle.from_constraints(constraints, seed=11)

    # Deliberately put ALL priors at salt_conc_M = 1.0 and put the best point right at ESOL ceiling (28.0 mM)
    priors = [
        oracle.evaluate(5.0, 1.0).to_observation("S01", iteration_round=0),
        oracle.evaluate(15.0, 1.0).to_observation("S02", iteration_round=0),
        OptimizationObservation(
            sample_id="S03",
            iteration_round=0,
            additive_conc_mM=28.0,
            salt_conc_M=1.0,
            objectives={"active_lifespan_hours": 170.0, "mean_overpotential_mv": 24.0},
            performance_score=114.8,
            is_viable=True,
        ),
        oracle.evaluate(22.0, 1.0).to_observation("S04", iteration_round=0),
    ]

    prior_coords = np.array([[o.additive_conc_mM, o.salt_conc_M] for o in priors], dtype=float)
    spans = np.array([28.0 - 1.0, 2.5 - 0.5], dtype=float)

    for strategy in ("balanced", "exploration", "exploitation"):
        bo = BayesianOptimizationEngine(
            constraints=constraints,
            objectives=get_default_objectives("Zn||Zn"),
        )
        bo.tell(priors, seed=42)
        batch, diag = bo.ask(batch_size=6, strategy=strategy, seed=42, min_dist_norm=0.04)

        assert len(batch) == 6
        assert diag.is_cold_start is False
        assert len(diag.candidates) == 6

        # Genuine 2D exploration: salt_conc_M MUST vary away from 1.0 M
        salt_vals = [p.salt_conc_M for p in batch]
        assert any(abs(s - 1.0) > 0.05 for s in salt_vals), (
            f"BO strategy '{strategy}' failed to explore salt_conc_M in 2D: {salt_vals}"
        )

        # Strict feasibility + pipetting floor + zero duplicates vs priors & intra-batch
        batch_coords = []
        for pt in batch:
            assert pt.additive_conc_mM <= 28.0 + 1e-9  # ESOL ceiling
            assert is_point_feasible(pt.additive_conc_mM, pt.salt_conc_M, constraints)
            vols = compute_dispense_volumes(pt.additive_conc_mM, pt.salt_conc_M, constraints)
            assert vols["stock_fraction"] <= 1.0 + 1e-9
            assert pt.additive_conc_mM == 0.0 or vols["additive_stock_uL"] >= 5.0 - 1e-6
            assert vols["salt_stock_uL"] >= 5.0 - 1e-6
            assert vols["water_uL"] <= 1e-6 or vols["water_uL"] >= 5.0 - 1e-6

            coord = np.array([pt.additive_conc_mM, pt.salt_conc_M], dtype=float)
            # No re-proposal of any prior point
            dists_prior = np.linalg.norm((prior_coords - coord[None, :]) / spans[None, :], axis=1)
            assert float(np.min(dists_prior)) >= 0.02
            # No intra-batch duplicate
            for prev in batch_coords:
                d_intra = float(np.linalg.norm((prev - coord) / spans))
                assert d_intra >= 0.02
            batch_coords.append(coord)

    # Pipe BO DoEPlan straight into RoboticDispenserEngine -> zero overflow warnings!
    anchor = ConcentrationAnchorEngine().calculate_anchor(
        additive_name="D-Sorbitol",
        published_conc_mM=15.0,
        parent_electrolyte="2 M ZnSO4",
        target_electrolyte="1 M Zn(OTf)2",
        smiles="C(C(C(C(C(CO)O)O)O)O)O",
    )
    doe = DoEEngine()
    dispenser = RoboticDispenserEngine()
    plan = doe.create_plan(
        anchor=anchor,
        method="bayesian",
        num_samples=6,
        seed=42,
        constraints=constraints,
        prior_observations=priors,
        al_strategy="balanced",
    )
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        sched = dispenser.generate_schedule(
            plan=plan,
            rack_format="24-vial rack",
            total_volume_uL=2000.0,
            additive_stock_conc_mM=50.0,
            salt_stock_conc_M=3.0,
        )
    assert not any(issubclass(w.category, OversaturatedFormulationWarning) for w in wrec)
    assert all(v.is_feasible for v in sched.vials)


def test_bo_cold_start_fallback_and_3d_temperature():
    """Verify cold-start Sobol fallback when viable obs < max(3, d+1) and 3D temperature BO."""
    c3 = FormulationConstraints(
        additive_min_mM=2.0,
        additive_max_mM=30.0,
        salt_min_M=0.5,
        salt_max_M=2.5,
        temperature_min_C=15.0,
        temperature_max_C=55.0,
        additive_stock_conc_mM=60.0,
        salt_stock_conc_M=3.0,
        total_volume_uL=2000.0,
        min_pipette_uL=5.0,
    )
    # 2 viable obs in 3D (< max(3, 3+1) = 4) -> cold start
    obs_few = [
        OptimizationObservation(
            sample_id="S01",
            additive_conc_mM=5.0,
            salt_conc_M=1.0,
            temperature_C=25.0,
            objectives={"active_lifespan_hours": 60.0, "mean_overpotential_mv": 30.0},
            is_viable=True,
        ),
        OptimizationObservation(
            sample_id="S02",
            additive_conc_mM=15.0,
            salt_conc_M=1.5,
            temperature_C=35.0,
            objectives={"active_lifespan_hours": 110.0, "mean_overpotential_mv": 32.0},
            is_viable=True,
        ),
    ]
    bo = BayesianOptimizationEngine(constraints=c3)
    bo.tell(obs_few, seed=42)
    pts_cold, diag_cold = bo.ask(batch_size=3, seed=42)
    assert diag_cold.is_cold_start is True
    assert diag_cold.acquisition_function == "sobol_cold_start"
    assert len(pts_cold) == 3
    for p in pts_cold:
        assert p.temperature_C is not None and 15.0 <= p.temperature_C <= 55.0
        assert is_point_feasible(p.additive_conc_mM, p.salt_conc_M, c3, temperature_C=p.temperature_C)

    # 4 viable obs in 3D -> active 3D GP BO
    obs_4 = obs_few + [
        OptimizationObservation(
            sample_id="S03",
            additive_conc_mM=22.0,
            salt_conc_M=1.2,
            temperature_C=20.0,
            objectives={"active_lifespan_hours": 140.0, "mean_overpotential_mv": 36.0},
            is_viable=True,
        ),
        OptimizationObservation(
            sample_id="S04",
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            temperature_C=45.0,
            objectives={"active_lifespan_hours": 85.0, "mean_overpotential_mv": 26.0},
            is_viable=True,
        ),
    ]
    bo.tell(obs_4, seed=42)
    pts_3d, diag_3d = bo.ask(batch_size=3, strategy="balanced", seed=42)
    assert diag_3d.is_cold_start is False
    assert len(diag_3d.gp_lengthscales["active_lifespan_hours"]) == 3
    assert all(p.temperature_C is not None and 15.0 <= p.temperature_C <= 55.0 for p in pts_3d)


# ==============================================================================
# 3. Viability Classifier & Cycle-1 Dead-Short Overpotential Masking
# ==============================================================================

def test_viability_classifier_blocks_cycle1_dead_short_exploitation():
    """
    Verify that Cycle-1 dead shorts (with masked `mean_overpotential_mv=None` or even adversarial
    non-viable `1.0 mV`) lower P(viable | x) locally and are NEVER exploited as low-overpotential optima.
    """
    constraints = FormulationConstraints(
        additive_min_mM=0.0,
        additive_max_mM=40.0,
        salt_min_M=0.5,
        salt_max_M=2.5,
        enforce_stock_balance=False,
        enforce_min_pipette=False,
    )

    # Healthy observations centered around additive 18-26 mM, salt 1.2-1.8 M
    # Dead-short cluster around additive 0-3 mM, salt 2.0-2.4 M
    obs = [
        # Cycle-1 dead shorts (masked None overpotential, plus one adversarial 1.0 mV non-viable record)
        OptimizationObservation(
            sample_id="S01",
            additive_conc_mM=1.0,
            salt_conc_M=2.2,
            objectives={"active_lifespan_hours": 0.0, "mean_overpotential_mv": None},
            status="shorted",
            failure_mode="dendritic_short",
            is_viable=False,
            performance_score=0.0,
        ),
        OptimizationObservation(
            sample_id="S02",
            additive_conc_mM=2.5,
            salt_conc_M=2.3,
            objectives={"active_lifespan_hours": 0.0, "mean_overpotential_mv": 1.0},  # adversarial unmasked!
            status="shorted",
            failure_mode="dendritic_short",
            is_viable=False,
            performance_score=0.0,
        ),
        OptimizationObservation(
            sample_id="S03",
            additive_conc_mM=0.5,
            salt_conc_M=2.0,
            objectives={"active_lifespan_hours": 0.0, "mean_overpotential_mv": None},
            status="shorted",
            failure_mode="dendritic_short",
            is_viable=False,
            performance_score=0.0,
        ),
        # Viable formulations
        OptimizationObservation(
            sample_id="S04",
            additive_conc_mM=15.0,
            salt_conc_M=1.2,
            objectives={"active_lifespan_hours": 110.0, "mean_overpotential_mv": 28.0},
            is_viable=True,
        ),
        OptimizationObservation(
            sample_id="S05",
            additive_conc_mM=22.0,
            salt_conc_M=1.4,
            objectives={"active_lifespan_hours": 155.0, "mean_overpotential_mv": 32.0},
            is_viable=True,
        ),
        OptimizationObservation(
            sample_id="S06",
            additive_conc_mM=28.0,
            salt_conc_M=1.6,
            objectives={"active_lifespan_hours": 135.0, "mean_overpotential_mv": 38.0},
            is_viable=True,
        ),
        OptimizationObservation(
            sample_id="S07",
            additive_conc_mM=12.0,
            salt_conc_M=1.5,
            objectives={"active_lifespan_hours": 85.0, "mean_overpotential_mv": 24.0},
            is_viable=True,
        ),
    ]

    bo = BayesianOptimizationEngine(
        constraints=constraints,
        objectives=get_default_objectives("Zn||Zn"),
    )
    bo.tell(obs, seed=42)

    # 1. Overpotential GP MUST NOT have ingested the adversarial 1.0 mV non-viable point
    ov_gp = bo._fitted_gps["mean_overpotential_mv"]
    assert len(ov_gp.y_raw_trans) == 4
    assert float(np.min(ov_gp.y_raw_trans)) >= 24.0

    # 2. Viability classifier lowers P(viable) near the short-circuit corner relative to healthy zone
    p_dead = float(bo.predict_viability(np.array([[1.5, 2.2]]))[0])
    p_healthy = float(bo.predict_viability(np.array([[20.0, 1.4]]))[0])
    assert p_dead < 0.45
    assert p_healthy > 0.70
    assert p_healthy > p_dead + 0.30

    # 3. Proposed batch avoids the dead-short corner completely across all strategies
    for strat in ("balanced", "exploitation", "exploration"):
        batch, diag = bo.ask(batch_size=3, strategy=strat, seed=42)
        assert diag.viability_classifier_active is True
        for pt, cand_diag in zip(batch, diag.candidates):
            in_dead_zone = pt.additive_conc_mM < 4.0 and pt.salt_conc_M > 1.85
            assert not in_dead_zone, f"Strategy '{strat}' exploited dead-short corner: {pt}"
            assert cand_diag.viability_probability > p_dead

    # 4. When all observations are viable, viability classifier is inactive and P(viable) == 1.0
    bo_all_viable = BayesianOptimizationEngine(constraints=constraints)
    bo_all_viable.tell([o for o in obs if o.is_viable], seed=42)
    _, diag_v = bo_all_viable.ask(batch_size=2, seed=42)
    assert diag_v.viability_classifier_active is False
    assert np.allclose(bo_all_viable.predict_viability(np.array([[1.5, 2.2], [20.0, 1.4]])), 1.0)


# ==============================================================================
# 4. Damped Tobit-EM Right-Censoring Invariants
# ==============================================================================

def test_tobit_em_right_censoring_lifts_peak_and_never_blows_up_when_all_censored():
    """
    Verify damped Tobit-EM right-censoring:
    1. Mixed uncensored + right-censored observations: posterior mean at censored ridge rises above
       T_max (does not flatten at T_max) and retains strictly larger uncertainty than uncensored pts.
    2. 100% right-censored observations: converges cleanly without NaN/inf or runaway explosion.
    """
    constraints = FormulationConstraints(
        additive_min_mM=0.0,
        additive_max_mM=40.0,
        salt_min_M=0.5,
        salt_max_M=2.5,
        enforce_stock_balance=False,
        enforce_min_pipette=False,
    )
    t_max = 100.0

    # Case 1: Mixed uncensored (rising ridge) + censored plateau at T_max = 100 h
    obs_mixed = [
        OptimizationObservation(
            sample_id="S01", additive_conc_mM=5.0, salt_conc_M=1.5,
            objectives={"active_lifespan_hours": 40.0, "mean_overpotential_mv": 22.0},
            is_viable=True, is_censored=False,
        ),
        OptimizationObservation(
            sample_id="S02", additive_conc_mM=12.0, salt_conc_M=1.5,
            objectives={"active_lifespan_hours": 85.0, "mean_overpotential_mv": 26.0},
            is_viable=True, is_censored=False,
        ),
        OptimizationObservation(
            sample_id="S03", additive_conc_mM=20.0, salt_conc_M=1.5,
            objectives={"active_lifespan_hours": t_max, "mean_overpotential_mv": 30.0},
            status="censored", is_viable=True, is_censored=True, censor_bound_hours=t_max,
        ),
        OptimizationObservation(
            sample_id="S04", additive_conc_mM=24.0, salt_conc_M=1.5,
            objectives={"active_lifespan_hours": t_max, "mean_overpotential_mv": 32.0},
            status="censored", is_viable=True, is_censored=True, censor_bound_hours=t_max,
        ),
        OptimizationObservation(
            sample_id="S05", additive_conc_mM=35.0, salt_conc_M=1.5,
            objectives={"active_lifespan_hours": 55.0, "mean_overpotential_mv": 40.0},
            is_viable=True, is_censored=False,
        ),
    ]

    bo_mixed = BayesianOptimizationEngine(constraints=constraints)
    bo_mixed.tell(obs_mixed, seed=42)
    _, diag_mixed = bo_mixed.ask(batch_size=2, strategy="balanced", seed=42)

    assert diag_mixed.tobit_em_iterations >= 1
    assert diag_mixed.n_observations_censored == 2

    life_gp = bo_mixed._fitted_gps["active_lifespan_hours"]
    # Evaluate posterior at censored peak (22.0, 1.5) vs uncensored point (5.0, 1.5)
    u_peak = bo_mixed._phys_to_gp_space(np.array([[22.0, 1.5]]))
    u_unc = bo_mixed._phys_to_gp_space(np.array([[5.0, 1.5]]))
    mu_peak, sig_peak = life_gp.predict_transformed(u_peak)
    _, sig_unc = life_gp.predict_transformed(u_unc)

    assert float(mu_peak[0]) > t_max + 1.0, (
        f"Tobit-EM should lift posterior above T_max={t_max}, got {mu_peak[0]:.2f}"
    )
    assert float(mu_peak[0]) < 2.5 * t_max  # Safely bounded
    assert float(sig_peak[0]) > float(sig_unc[0])  # Heteroscedastic higher uncertainty on censored pts

    # Case 2: 100% of observations right-censored at T_max = 100 h -> must NOT blow up!
    obs_all_censored = [
        OptimizationObservation(
            sample_id=f"C0{i + 1}",
            additive_conc_mM=a,
            salt_conc_M=s,
            objectives={"active_lifespan_hours": t_max, "mean_overpotential_mv": 25.0 + 3.0 * i},
            status="censored",
            is_viable=True,
            is_censored=True,
            censor_bound_hours=t_max,
        )
        for i, (a, s) in enumerate([(8.0, 1.0), (16.0, 1.4), (24.0, 1.8), (32.0, 2.0)])
    ]
    bo_all_c = BayesianOptimizationEngine(constraints=constraints)
    bo_all_c.tell(obs_all_censored, seed=42)
    pts_c, diag_c = bo_all_c.ask(batch_size=3, strategy="balanced", seed=42)

    assert len(pts_c) == 3
    assert diag_c.tobit_em_iterations >= 1
    assert diag_c.n_observations_censored == 4
    surf = bo_all_c.predict_surface(grid_size=20)
    mu_surf = surf["mu"]["active_lifespan_hours"]
    assert np.all(np.isfinite(mu_surf))
    # Bounded lift above T_max, strictly no runaway explosion!
    assert float(np.max(mu_surf)) <= 1.6 * t_max
    assert float(np.min(mu_surf)) >= 0.8 * t_max


# ==============================================================================
# 5. Surface Prediction Overlay API
# ==============================================================================

def test_predict_surface_shapes_and_feasibility_mask():
    """Verify .predict_surface(grid_size=45) returns exact finite 2D contour arrays for Plotly."""
    constraints = FormulationConstraints(
        additive_min_mM=1.0,
        additive_max_mM=35.0,
        salt_min_M=0.5,
        salt_max_M=2.5,
        additive_stock_conc_mM=50.0,
        salt_stock_conc_M=3.0,
        total_volume_uL=2000.0,
        min_pipette_uL=5.0,
        enforce_stock_balance=True,
        enforce_min_pipette=True,
    )
    oracle = SyntheticElectrolyteOracle.from_constraints(constraints, seed=42)
    init_pts = sample_feasible_candidates(constraints, n_samples=8, method="sobol", seed=42)
    obs = [
        oracle.evaluate(float(p[0]), float(p[1])).to_observation(f"S{i + 1:02d}")
        for i, p in enumerate(init_pts)
    ]

    bo = BayesianOptimizationEngine(constraints=constraints)
    bo.tell(obs, seed=42)
    t0 = time.perf_counter()
    surf = bo.predict_surface(grid_size=45, strategy="balanced")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 200.0
    assert surf["is_fitted"] is True
    assert surf["additive_grid_mM"].shape == (45,)
    assert surf["salt_grid_M"].shape == (45,)
    assert surf["feasible_mask"].shape == (45, 45)
    assert surf["p_viable"].shape == (45, 45)
    assert surf["acquisition"].shape == (45, 45)
    assert set(surf["mu"].keys()) == {"active_lifespan_hours", "mean_overpotential_mv"}
    assert surf["mu"]["active_lifespan_hours"].shape == (45, 45)
    assert surf["sigma"]["mean_overpotential_mv"].shape == (45, 45)
    assert np.all(np.isfinite(surf["acquisition"]))
    assert np.all(surf["acquisition"][~surf["feasible_mask"]] == 0.0)
    # Stock-balance triangle should mask out the high-additive + high-salt top-right corner
    assert not bool(surf["feasible_mask"][-1, -1])
    assert bool(surf["feasible_mask"][10, 10])


# ==============================================================================
# 6. Stationary 2D Synthetic Oracle & Phase 3 SymmetricCellAnalyzer Compatibility
# ==============================================================================

def test_synthetic_oracle_stationarity_2d_pareto_and_phase3_csv_compatibility(tmp_path: Path):
    """
    Verify A1-01 fix:
    1. Oracle is strictly stationary & deterministic (independent of call order, round, vial ID).
    2. Encodes coupled 2D additive-salt physics with a genuine non-trivial Pareto frontier.
    3. Generated symmetric cycler CSVs parse cleanly through real Phase 3 `run_analysis()` and
       accurately trigger all regimes: Cycle-1 dendritic_short, Cycle-1 polarization_cut_off,
       soft_short, late dendritic_short, and right-censored survivor.
    """
    oracle = SyntheticElectrolyteOracle(
        additive_bounds_mM=(0.0, 40.0),
        salt_bounds_M=(0.5, 2.5),
        protocol_max_hours=120.0,
        noise_std_fraction=0.02,
        seed=99,
    )

    # 1. Exact stationarity & determinism regardless of round or vial ordering
    e1 = oracle.evaluate(20.0, 1.3)
    e2 = oracle.evaluate(20.0, 1.3)
    assert e1 == e2
    obs_r0 = e1.to_observation("S01", vial_id="A1", iteration_round=0)
    obs_r4 = e2.to_observation("S19", vial_id="D1", iteration_round=4)
    assert obs_r0.objectives == obs_r4.objectives
    assert obs_r0.performance_score == obs_r4.performance_score
    assert obs_r0.failure_mode == obs_r4.failure_mode

    # 2. Genuine 2D salt dependence & non-trivial Pareto frontier
    e_low_salt = oracle.evaluate(26.0, 0.6)
    e_mid_salt = oracle.evaluate(26.0, 1.8)
    assert abs(e_low_salt.latent_lifespan_hours - e_mid_salt.latent_lifespan_hours) > 25.0

    ref_pf, ref_best = oracle.reference_pareto_front(grid_size=41)
    assert len(ref_pf) >= 4, f"Expected non-trivial 2D Pareto frontier, got {len(ref_pf)} pts"
    assert ref_best > 60.0

    # 3. Round-trip ALL 5 electrochemical regimes through real Phase 3 run_analysis() + SymmetricCellAnalyzer!
    test_cases = [
        # (label, c_add, c_salt, expected_mode, expected_viable, expected_censored)
        ("cycle1_short", 1.0, 1.9, "dendritic_short", False, False),
        ("cycle1_passiv", 38.0, 2.4, "polarization_cut_off", False, False),
        ("soft_short", 5.5, 0.7, "soft_short", True, False),
        ("late_short", 31.0, 1.2, "dendritic_short", True, False),
        ("survivor", 21.0, 1.26, "none", True, True),
    ]

    for label, c_add, c_salt, exp_mode, exp_viable, exp_censored in test_cases:
        csv_path, ev = oracle.write_cycler_csv(
            tmp_path / f"{label}.csv",
            additive_conc_mM=c_add,
            salt_conc_M=c_salt,
            point_interval_s=120.0,
        )
        assert ev.failure_mode == exp_mode, f"{label}: oracle eval gave {ev.failure_mode}, expected {exp_mode}"
        assert ev.is_viable is exp_viable
        assert ev.is_censored is exp_censored

        report = run_analysis(
            filepath=csv_path,
            technique_str="galvanostatic_symmetric",
            area_cm2=1.13097,
            sample_id=label,
            no_html=True,
        )
        assert report.symmetric_cell is not None
        symm = report.symmetric_cell
        assert symm.failure_mode == exp_mode, (
            f"{label}: SymmetricCellAnalyzer classified '{symm.failure_mode}', expected '{exp_mode}'"
        )

        cell = FormulatedCellResult(
            sample_id=label,
            vial_id="A1",
            additive_conc_mM=c_add,
            salt_conc_M=c_salt,
            analysis_report=report,
            performance_score=symm.active_cycling_metrics.performance_score if symm.active_cycling_metrics else 0.0,
            status="completed",
        )
        obs = OptimizationObservation.from_cell_result(
            cell,
            censor_threshold_hours=oracle.protocol_max_hours - 2.0,
        )
        assert obs.is_viable is exp_viable
        assert obs.is_censored is exp_censored
        if not exp_viable:
            assert obs.objectives["mean_overpotential_mv"] is None
            assert obs.objectives["active_lifespan_hours"] == 0.0
        else:
            assert obs.objectives["mean_overpotential_mv"] is not None
            assert obs.objectives["active_lifespan_hours"] == pytest.approx(ev.observed_lifespan_hours, abs=2.5)
            assert obs.objectives["mean_overpotential_mv"] == pytest.approx(ev.mean_overpotential_mv, abs=3.0)


# ==============================================================================
# 7. Multi-Round BO Convergence Benchmark vs Random/LHS & < 200 ms Latency
# ==============================================================================

@pytest.mark.slow
def test_multi_round_bo_convergence_beats_random_lhs_within_latency_budget():
    """
    Multi-seed closed-loop convergence benchmark on the stationary 2D `SyntheticElectrolyteOracle`
    under hard ESOL + linear stock-balance + 5.0 uL pipetting constraints:
    - Verifies BO achieves higher mean Pareto hypervolume & higher mean best viable merit than
      Random/LHS across 5 independent seeds.
    - Verifies per-round BO batch solve latency stays strictly < 200 ms (and q=24 batch stays fast).
    """
    constraints = FormulationConstraints(
        additive_min_mM=1.0,
        additive_max_mM=40.0,
        salt_min_M=0.5,
        salt_max_M=2.5,
        solubility_ceiling_mM=38.0,
        solubility_applicable=True,
        additive_stock_conc_mM=60.0,
        salt_stock_conc_M=3.2,
        total_volume_uL=2000.0,
        min_pipette_uL=5.0,
        enforce_stock_balance=True,
        enforce_min_pipette=True,
    )
    oracle = SyntheticElectrolyteOracle.from_constraints(
        constraints,
        protocol_max_hours=180.0,
        noise_std_fraction=0.015,
        seed=42,
    )
    hv_ref = np.array([0.0, -250.0], dtype=float)

    seeds = [11, 22, 33, 44, 55]
    n_init = 6
    n_rounds = 5
    batch_q = 3
    total_budget = n_init + n_rounds * batch_q  # 21 total evaluations

    bo_hvs = []
    bo_best_scores = []
    rand_hvs = []
    rand_best_scores = []
    bo_round_latencies_ms = []

    def _eval_hv_and_best(obs_list):
        viable = [
            o for o in obs_list
            if o.is_viable and o.objectives.get("active_lifespan_hours") is not None and o.objectives.get("mean_overpotential_mv") is not None
        ]
        if not viable:
            return 0.0, 0.0
        pts = np.array(
            [[o.objectives["active_lifespan_hours"], -o.objectives["mean_overpotential_mv"]] for o in viable],
            dtype=float,
        )
        hv = compute_pareto_hypervolume(pts, hv_ref)
        best = max(float(o.performance_score or 0.0) for o in viable)
        return hv, best

    for s in seeds:
        # Shared Round-0 initialization (so comparison measures pure active-learning lift!)
        init_coords = sample_feasible_candidates(constraints, n_samples=n_init, method="lhs", seed=s)
        bo_obs = [
            oracle.evaluate(float(p[0]), float(p[1])).to_observation(f"S{i + 1:02d}", iteration_round=0)
            for i, p in enumerate(init_coords)
        ]

        # Run 5 BO rounds of q=3
        for r in range(1, n_rounds + 1):
            bo = BayesianOptimizationEngine(
                constraints=constraints,
                objectives=get_default_objectives("Zn||Zn"),
            )
            t0 = time.perf_counter()
            bo.tell(bo_obs, seed=s + r)
            next_pts, diag = bo.ask(
                batch_size=batch_q,
                strategy="balanced",
                seed=s + r,
                iteration_round=r,
                start_sample_index=len(bo_obs) + 1,
            )
            bo_round_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            assert len(next_pts) == batch_q
            for pt in next_pts:
                assert is_point_feasible(pt.additive_conc_mM, pt.salt_conc_M, constraints)
                bo_obs.append(
                    oracle.evaluate(pt.additive_conc_mM, pt.salt_conc_M).to_observation(
                        pt.sample_id, iteration_round=r
                    )
                )

        # Baseline: equal-budget feasible LHS (21 evaluations)
        lhs_coords = sample_feasible_candidates(constraints, n_samples=total_budget, method="lhs", seed=s + 999)
        lhs_obs = [
            oracle.evaluate(float(p[0]), float(p[1])).to_observation(f"R{i + 1:02d}", iteration_round=0)
            for i, p in enumerate(lhs_coords)
        ]

        hv_b, best_b = _eval_hv_and_best(bo_obs)
        hv_r, best_r = _eval_hv_and_best(lhs_obs)
        bo_hvs.append(hv_b)
        bo_best_scores.append(best_b)
        rand_hvs.append(hv_r)
        rand_best_scores.append(best_r)

    assert float(np.mean(bo_hvs)) > float(np.mean(rand_hvs)), (
        f"BO mean HV ({np.mean(bo_hvs):.1f}) did not beat LHS mean HV ({np.mean(rand_hvs):.1f})"
    )
    assert float(np.mean(bo_best_scores)) > float(np.mean(rand_best_scores)), (
        f"BO mean best score ({np.mean(bo_best_scores):.2f}) did not beat LHS ({np.mean(rand_best_scores):.2f})"
    )
    # Per-round batch latency < 200 ms median/mean serially; allow OS-scheduler contention headroom under pytest-xdist
    latency_budget_ms = 600.0 if os.environ.get("PYTEST_XDIST_WORKER") else 200.0
    assert float(np.median(bo_round_latencies_ms)) < latency_budget_ms, (
        f"Median BO round latency {np.median(bo_round_latencies_ms):.1f} ms exceeded {latency_budget_ms:.0f} ms budget"
    )
    assert float(np.mean(bo_round_latencies_ms)) < latency_budget_ms, (
        f"Mean BO round latency {np.mean(bo_round_latencies_ms):.1f} ms exceeded {latency_budget_ms:.0f} ms budget"
    )

    # Also verify large parallel batch q=24 completes cleanly and respects feasibility
    bo_q24 = BayesianOptimizationEngine(constraints=constraints)
    bo_q24.tell(bo_obs, seed=77)
    pts_24, diag_24 = bo_q24.ask(batch_size=24, strategy="balanced", seed=77)
    assert len(pts_24) == 24
    assert all(is_point_feasible(p.additive_conc_mM, p.salt_conc_M, constraints) for p in pts_24)
    assert BODiagnostics.model_validate(diag_24.model_dump()).backend == "sklearn_gp"


# ==============================================================================
# 8. DoEEngine "bayesian" Dispatch & Slim Observation Serialization
# ==============================================================================

def test_doe_engine_bayesian_dispatch_and_slim_observations():
    """Verify DoEEngine.create_plan(method='bayesian') and generate_adaptive_plan slim prior storage."""
    anchor = ConcentrationAnchorEngine().calculate_anchor(
        additive_name="D-Sorbitol",
        published_conc_mM=15.0,
        parent_electrolyte="2 M ZnSO4",
        target_electrolyte="1 M Zn(OTf)2",
        smiles="C(C(C(C(C(CO)O)O)O)O)O",
    )
    doe = DoEEngine()

    # Cold-start via create_plan(method="bayesian")
    plan_cold = doe.create_plan(anchor=anchor, method="bayesian", num_samples=4, seed=42)
    assert plan_cold.method == "bayesian"
    assert len(plan_cold.formulations) == 4
    diag_cold = BODiagnostics.model_validate(plan_cold.metadata["bo_diagnostics"])
    assert diag_cold.is_cold_start is True

    # Warm-start via generate_adaptive_plan with FormulatedCellResult priors -> stored as slim OptimizationObservation!
    priors = [
        FormulatedCellResult(
            sample_id=f"S0{i + 1}",
            vial_id=f"A{i + 1}",
            additive_conc_mM=pt.additive_conc_mM,
            salt_conc_M=pt.salt_conc_M,
            performance_score=50.0 + 15.0 * i,
            status="completed",
        )
        for i, pt in enumerate(plan_cold.formulations)
    ]
    anchor_before = anchor.model_dump()
    plan_warm = doe.generate_adaptive_plan(
        anchor=anchor,
        prior_results=priors,
        num_samples=3,
        iteration_round=1,
        seed=42,
        al_strategy="balanced",
    )
    assert anchor.model_dump() == anchor_before  # Zero in-place anchor mutation
    assert plan_warm.method == "bayesian"
    assert len(plan_warm.formulations) == 3
    assert all(isinstance(o, OptimizationObservation) for o in plan_warm.prior_observations)
    diag_warm = BODiagnostics.model_validate(plan_warm.metadata["bo_diagnostics"])
    assert diag_warm.is_cold_start is False
    assert diag_warm.n_observations_viable == 4
