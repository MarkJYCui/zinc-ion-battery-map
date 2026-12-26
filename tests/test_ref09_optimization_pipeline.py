"""Focused regression tests for REF-09 (Wave 4 optimization refactor):
- `optimization/bo/*` split + thin `optimization/bo_engine.py` facade parity
- `augmented_chebyshev`, `cdist` filtering, `build_linear_stock_constraint`, narrowed SLSQP logging
- `optimization/doe_engine.py` unified `create_plan('bayesian')` / `generate_adaptive_plan` + `coerce_observations`
- `optimization/dispenser.py` decomposed `generate_schedule` helpers
- `optimization/planner_cli.py`, `optimization/concentration_anchor.py`, `optimization/synthetic_oracle.py`, & `main.py`
"""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from core.formulation_utils import (
    build_linear_stock_constraint,
    coerce_observations,
)
import map_orchestrator
from models import (
    CandidateMolecule,
    Concentration,
    ExtractedAdditive,
    ExtractionResult,
    FormulatedCellResult,
    FormulationConstraints,
    OptimizationObservation,
    PaperMetadata,
    ZincIonBatteryContext,
)
import optimization.bo as bo_pkg
import optimization.bo.acquisition as bo_acq
import optimization.bo.engine as bo_eng_mod
import optimization.bo.math_primitives as bo_math
import optimization.bo.objectives as bo_obj
import optimization.bo.surrogates as bo_surr
import optimization.bo_engine as bo_facade
import optimization.concentration_anchor as anchor_mod
from optimization.concentration_anchor import (
    DEMAND_RATIOS,
    ConcentrationAnchorEngine,
    resolve_concentration_to_mM,
    resolve_formulation_inputs,
)
from optimization.dispenser import RoboticDispenserEngine
from optimization.doe_engine import DoEEngine, _coerce_prior_observations
from optimization.planner_cli import format_formulation_schedule, parse_args, run_planner
from optimization.synthetic_oracle import (
    SyntheticElectrolyteOracle,
    create_benchmark_cycler_file,
    write_symmetric_cycler_csv,
)

pytestmark = pytest.mark.unit

ROOT_DIR = Path(__file__).resolve().parent.parent


def _cyclomatic_complexity(node: ast.AST) -> int:
    """Simple McCabe cyclomatic complexity estimator matching audit metrics."""
    cc = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp),
        ):
            cc += 1
        elif isinstance(child, ast.BoolOp):
            cc += len(child.values) - 1
        elif isinstance(child, ast.comprehension):
            cc += 1 + len(child.ifs)
    return cc


def _get_func_cc(rel_path: str, func_name: str, class_name: str | None = None) -> int:
    tree = ast.parse((ROOT_DIR / rel_path).read_text(encoding="utf-8"))
    if class_name is not None:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == func_name:
                        return _cyclomatic_complexity(item)
    else:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                return _cyclomatic_complexity(node)
    raise AssertionError(f"Could not locate {class_name}.{func_name} in {rel_path}")


# =====================================================================
# 1. optimization/bo/* Split, Facade Parity & Math / SLSQP Primitives
# =====================================================================

def test_bo_engine_facade_parity_and_thin_footprint():
    """Verify thin bo_engine.py facade preserves 100% identity with modular optimization.bo submodules."""
    facade_lines = (ROOT_DIR / "optimization" / "bo_engine.py").read_text(encoding="utf-8").splitlines()
    assert len(facade_lines) <= 75

    assert bo_facade.BayesianOptimizationEngine is bo_eng_mod.BayesianOptimizationEngine
    assert bo_facade.ObjectiveSpec is bo_obj.ObjectiveSpec
    assert bo_facade.TECHNIQUE_OBJECTIVE_PRESETS is bo_obj.TECHNIQUE_OBJECTIVE_PRESETS
    assert bo_facade.get_default_objectives is bo_obj.get_default_objectives
    assert bo_facade.infer_objectives_from_observations is bo_obj.infer_objectives_from_observations
    assert bo_facade.default_matern_kernel_factory is bo_math.default_matern_kernel_factory
    assert bo_facade.compute_pareto_front is bo_math.compute_pareto_front
    assert bo_facade.compute_pareto_hypervolume is bo_math.compute_pareto_hypervolume
    assert bo_facade.exact_ehvi_2d is bo_math.exact_ehvi_2d
    assert bo_facade.expected_improvement_1d is bo_math.expected_improvement_1d
    assert bo_facade.augmented_chebyshev is bo_math.augmented_chebyshev
    assert bo_facade._inverse_mills_upper_tail is bo_math._inverse_mills_upper_tail
    assert bo_facade._extract_kernel_lengthscales is bo_math._extract_kernel_lengthscales
    assert bo_facade._round_point_preserving_feasibility is bo_math._round_point_preserving_feasibility
    assert bo_facade._FittedObjectiveGP is bo_surr._FittedObjectiveGP
    assert bo_pkg.evaluate_acquisition_from_posterior is bo_acq.evaluate_acquisition_from_posterior


def test_augmented_chebyshev_supports_2d_and_3d_qmc_batches():
    """Verify canonical augmented_chebyshev deduplicates 2D and 3D scalarization identically."""
    ideal = np.array([2.0, 3.0], dtype=float)
    weights = np.array([0.6, 0.4], dtype=float)
    y_2d = np.array([[1.0, 1.5], [2.0, 3.0], [0.5, 2.5]], dtype=float)

    vals_2d = bo_math.augmented_chebyshev(y_2d, ideal, weights, rho=0.05)
    expected = -(
        np.max((ideal - y_2d) * weights, axis=1)
        + 0.05 * np.sum((ideal - y_2d) * weights, axis=1)
    )
    assert np.allclose(vals_2d, expected, atol=1e-12)
    assert vals_2d[1] == pytest.approx(0.0, abs=1e-12)

    y_3d = np.stack([y_2d, y_2d - 0.25], axis=1)
    vals_3d = bo_math.augmented_chebyshev(y_3d, ideal, weights, rho=0.05)
    assert vals_3d.shape == (3, 2)
    assert np.allclose(vals_3d[:, 0], vals_2d, atol=1e-12)


def test_build_linear_stock_constraint_shared_with_bo_engine():
    """Verify BO SLSQP linear constraints delegate cleanly to core.formulation_utils."""
    constraints = FormulationConstraints(
        additive_min_mM=0.0,
        additive_max_mM=40.0,
        salt_min_M=0.5,
        salt_max_M=2.5,
        additive_stock_conc_mM=50.0,
        salt_stock_conc_M=3.0,
        total_volume_uL=2000.0,
        min_pipette_uL=5.0,
        enforce_stock_balance=True,
        enforce_min_pipette=True,
    )
    bo = bo_facade.BayesianOptimizationEngine(constraints=constraints)
    start_interior = np.array([10.0, 1.0], dtype=float)

    b_core, c_core = build_linear_stock_constraint(
        constraints, bo._phys_lows, bo._phys_highs, start_x_phys=start_interior
    )
    b_bo, c_bo = bo._build_slsqp_bounds_and_constraints(start_interior)

    assert b_bo == b_core
    assert len(c_bo) == len(c_core) == 1
    assert np.allclose(c_bo[0].A, c_core[0].A)
    assert np.allclose(c_bo[0].ub, c_core[0].ub)
    # Interior start applies tightened water >= min_pipette_uL hyperplane
    expected_rhs = 1.0 - (5.0 / 2000.0)
    expected_ub = expected_rhs - (0.0 / 50.0 + 0.5 / 3.0)
    assert float(np.asarray(c_bo[0].ub).item()) == pytest.approx(expected_ub, abs=1e-12)
    # Additive lower bound raised to a_pip = (5/2000)*50 = 0.125 mM -> z_lo = 0.125 / 40
    assert b_bo[0][0] == pytest.approx(0.125 / 40.0, abs=1e-12)


def test_bo_slsqp_error_is_narrowed_and_logged(caplog):
    """CQ2-08: SLSQP numerical errors log at DEBUG and fall back cleanly; unexpected errors propagate."""
    constraints = FormulationConstraints(
        additive_min_mM=1.0,
        additive_max_mM=35.0,
        salt_min_M=0.5,
        salt_max_M=2.5,
        enforce_stock_balance=False,
        enforce_min_pipette=False,
    )
    obs = [
        OptimizationObservation(
            sample_id=f"S0{i + 1}",
            additive_conc_mM=a,
            salt_conc_M=s,
            objectives={"active_lifespan_hours": life, "mean_overpotential_mv": eta},
            is_viable=True,
        )
        for i, (a, s, life, eta) in enumerate([
            (4.0, 0.8, 55.0, 22.0),
            (12.0, 1.2, 130.0, 27.0),
            (20.0, 1.6, 150.0, 32.0),
            (30.0, 2.2, 70.0, 44.0),
        ])
    ]
    bo = bo_facade.BayesianOptimizationEngine(constraints=constraints)
    bo.tell(obs, seed=42)

    with caplog.at_level(logging.DEBUG, logger="BayesianOptimizationEngine"):
        with patch.object(bo_eng_mod, "minimize", side_effect=ValueError("slsqp failed")):
            pts, diag = bo.ask(batch_size=2, strategy="balanced", seed=42)
    assert len(pts) == 2
    assert not diag.is_cold_start
    assert any("SLSQP polish skipped" in rec.message for rec in caplog.records)

    with patch.object(bo_eng_mod, "minimize", side_effect=KeyError("unexpected bug")):
        with pytest.raises(KeyError, match="unexpected bug"):
            bo.ask(batch_size=1, strategy="balanced", seed=42)


# =====================================================================
# 2. DoEEngine Unification & Shared coerce_observations
# =====================================================================

def test_doe_create_plan_bayesian_and_generate_adaptive_plan_are_unified():
    """CQ2-05: create_plan(method='bayesian') and generate_adaptive_plan produce identical metadata & caps."""
    anchor = ConcentrationAnchorEngine().calculate_anchor(
        additive_name="Test-Additive",
        published_conc_mM=15.0,
        parent_electrolyte="2 M ZnSO4",
        target_electrolyte="1 M Zn(OTf)2",
    )
    anchor.solubility_limit_mM = 27.5
    anchor.solubility_ceiling_mM = 22.0
    anchor.is_capped_by_solubility = False

    priors = [
        FormulatedCellResult(sample_id="S01", vial_id="A1", additive_conc_mM=2.5, salt_conc_M=1.0, performance_score=40.0),
        FormulatedCellResult(sample_id="S02", vial_id="A2", additive_conc_mM=8.0, salt_conc_M=1.2, performance_score=72.0),
        FormulatedCellResult(sample_id="S03", vial_id="A3", additive_conc_mM=18.0, salt_conc_M=1.5, performance_score=108.0),
    ]

    doe = DoEEngine()
    plan_create = doe.create_plan(
        anchor=anchor,
        method="bayesian",
        num_samples=2,
        seed=42,
        prior_observations=priors,
        iteration_round=1,
    )
    plan_adaptive = doe.generate_adaptive_plan(
        anchor=anchor,
        prior_results=priors,
        num_samples=2,
        iteration_round=1,
        seed=42,
    )

    # Caller's anchor is never mutated in place
    assert anchor.is_capped_by_solubility is False
    for plan in (plan_create, plan_adaptive):
        assert plan.method == "bayesian"
        assert plan.anchor.is_capped_by_solubility is True
        assert plan.metadata["is_capped_by_solubility"] is True
        assert plan.metadata["best_prior_conc_mM"] == pytest.approx(18.0)
        assert plan.metadata["best_prior_score"] == pytest.approx(108.0)
        assert plan.metadata["bounded_range_mM"][1] == pytest.approx(22.0)
        assert any("Delaney ESOL" in w for w in plan.metadata["warnings"])

    assert [(p.sample_id, p.additive_conc_mM, p.salt_conc_M) for p in plan_create.formulations] == [
        (p.sample_id, p.additive_conc_mM, p.salt_conc_M) for p in plan_adaptive.formulations
    ]


def test_coerce_observations_shared_and_handles_heterogeneous_inputs():
    """Verify promoted core.formulation_utils.coerce_observations covers all record shapes."""
    assert _coerce_prior_observations is coerce_observations

    obs_in = OptimizationObservation(sample_id="S01", additive_conc_mM=5.0, salt_conc_M=1.0, performance_score=50.0, is_viable=True)
    cell_in = FormulatedCellResult(sample_id="S02", vial_id="A2", additive_conc_mM=10.0, salt_conc_M=1.5, performance_score=80.0)
    dict_obs = {"sample_id": "S03", "additive_conc_mM": 15.0, "salt_conc_M": 2.0, "is_viable": True, "objectives": {"active_lifespan_hours": 110.0}}
    dict_cell = {"sample_id": "S04", "vial_id": "A4", "additive_conc_mM": 20.0, "salt_conc_M": 2.0, "performance_score": 90.0}
    duck = SimpleNamespace(sample_id="S05", additive_conc_mM=12.0, salt_conc_M=1.2, temperature_C=30.0, performance_score=65.0)

    coerced = coerce_observations([obs_in, cell_in, dict_obs, dict_cell, duck])
    assert [o.sample_id for o in coerced] == ["S01", "S02", "S03", "S04", "S05"]
    assert all(isinstance(o, OptimizationObservation) for o in coerced)
    assert all(o.is_viable is True for o in coerced)
    assert coerced[4].temperature_C == pytest.approx(30.0)


# =====================================================================
# 3. Dispenser Decomposition, Anchor Resolver, Planner CLI & Oracle
# =====================================================================

def test_dispenser_decomposed_helpers_and_volumetric_conservation():
    """CQ2-07: Verify RoboticDispenserEngine helper decomposition and exact volumetric parity."""
    dispenser = RoboticDispenserEngine()
    for helper in (
        "_resolve_vial_coords",
        "_size_stock_concentrations",
        "_evaluate_viscosity_and_rates",
        "_compute_vial_dispense",
    ):
        assert hasattr(dispenser, helper)

    anchor = ConcentrationAnchorEngine().calculate_anchor(
        additive_name="D-Sorbitol",
        published_conc_mM=15.0,
        parent_electrolyte="2 M ZnSO4",
        target_electrolyte="1 M Zn(OTf)2",
        smiles="C(C(C(C(C(CO)O)O)O)O)O",
    )
    plan = DoEEngine().create_plan(anchor=anchor, method="lhs", num_samples=5, seed=7)
    schedule = dispenser.generate_schedule(plan=plan, rack_format="24-vial rack", total_volume_uL=2000.0)
    assert len(schedule.vials) == 5
    for v in schedule.vials:
        assert v.is_feasible is True
        assert (v.additive_stock_uL + v.salt_stock_uL + v.water_uL) == pytest.approx(2000.0, abs=0.01)


def test_concentration_anchor_shared_resolver_and_hygiene(caplog):
    """CQ2-06/CQ2-08: Verify DEMAND_RATIOS, removed alias, shared resolver, and debug logging on RDKit failure."""
    assert DEMAND_RATIOS["ZnSO4"] == 1.0
    assert not hasattr(anchor_mod, "identify_functional_groups")

    extraction = ExtractionResult(
        paper_metadata=PaperMetadata(paper_id="p_res", title="Resolver test"),
        additives=[
            ExtractedAdditive(
                name="D-Sorbitol",
                smiles="C(C(C(C(C(CO)O)O)O)O)O",
                optimal_concentration=Concentration(value=0.02, unit="M", raw_text="0.02 M"),
                battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
            )
        ],
        candidate_molecules=[
            CandidateMolecule(
                name="Xylitol",
                smiles="C(C(C(CO)O)O)O",
                similarity_score=0.92,
                molecular_weight=152.15,
                logp=-1.4,
                logs=0.4,
                tpsa=91.15,
                hbd=5,
                hba=5,
                rotatable_bonds=4,
                rationale="C5 analog",
                parent_baseline_electrolyte="Unspecified / Not reported",
            )
        ],
        extraction_summary="Test",
        source_type="pdf",
    )

    res_parent = resolve_formulation_inputs(extraction)
    assert res_parent["additive_name"] == "D-Sorbitol"
    assert res_parent["published_conc_mM"] == pytest.approx(20.0)
    assert res_parent["parent_electrolyte"] == "2 M ZnSO4"
    assert res_parent["is_baseline_unspecified"] is False

    # Candidate inherits parent baseline electrolyte & concentration when unspecified on candidate
    res_cand = resolve_formulation_inputs(extraction, candidate_index=0)
    assert res_cand["additive_name"] == "Xylitol"
    assert res_cand["published_conc_mM"] == pytest.approx(20.0)
    assert res_cand["parent_electrolyte"] == "2 M ZnSO4"
    assert res_cand["esol_logs_override"] == pytest.approx(0.4)

    # Orchestrator helper delegates identically
    res_orch = map_orchestrator._resolve_formulation_inputs(extraction, candidate_index=0)
    assert res_orch == res_cand

    # RDKit MW exception is narrowed & logged at DEBUG
    with caplog.at_level(logging.DEBUG, logger="optimization.concentration_anchor"):
        with patch.object(anchor_mod.Chem, "MolFromSmiles", side_effect=RuntimeError("rdkit fail")):
            conc, pub, unit, is_molar, warn = resolve_concentration_to_mM(10.0, "mg/mL", smiles="CCO", fallback_conc_mM=12.0)
    assert conc == pytest.approx(12.0)
    assert pub == pytest.approx(10.0)
    assert unit == "mg/mL"
    assert is_molar is False
    assert warn is not None
    assert any("RDKit MW calculation failed" in rec.message for rec in caplog.records)


def test_planner_cli_delegates_to_orchestrator_and_formats_schedule(capsys):
    """CQ2-06/CQ2-08: Verify planner_cli removes sys.path hack, preserves parse_args, and delegates cleanly."""
    cli_src = (ROOT_DIR / "optimization" / "planner_cli.py").read_text(encoding="utf-8")
    assert "sys.path.insert" not in cli_src

    ns = parse_args([
        "--additive", "D-Sorbitol",
        "--published-conc", "20",
        "--target-electrolyte", "Zn(OTf)2",
        "--salt-range", "0.8", "2.0",
        "--deck-slot", "3",
        "--aspiration-rate", "30",
        "--dispense-rate", "35",
    ])
    assert ns.salt_range == [0.8, 2.0]
    assert ns.deck_slot == 3

    code = run_planner([
        "--additive", "D-Sorbitol",
        "--published-conc", "20",
        "--parent-electrolyte", "2 M ZnSO4",
        "--target-electrolyte", "Zn(OTf)2",
        "--method", "lhs",
        "--samples", "4",
        "--salt-range", "0.8", "2.0",
        "--deck-slot", "3",
        "--aspiration-rate", "30",
        "--dispense-rate", "35",
        "--json",
    ])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ot2_deck_slot"] == 3
    assert data["default_aspiration_rate_ul_s"] == pytest.approx(30.0)
    assert data["default_dispense_rate_ul_s"] == pytest.approx(35.0)
    assert all(0.8 <= v["salt_conc_M"] <= 2.0 for v in data["vials"])

    # Shared formatter covers both detailed and compact headers
    plan, schedule = map_orchestrator.MAPOrchestrator().run_formulation(
        extraction={"name": "D-Sorbitol", "published_concentration": 15.0, "parent_electrolyte": "2 M ZnSO4"},
        target_salt="Zn(OTf)2",
        num_samples=3,
        temperature_range=[20.0, 50.0],
    )
    txt_detailed = format_formulation_schedule(plan, schedule, detailed=True)
    txt_compact = format_formulation_schedule(plan, schedule, header_title="COMPACT SCHEDULE", detailed=False)
    assert "Electrolyte Rationale:" in txt_detailed
    assert "Temp (C)" in txt_detailed
    assert "COMPACT SCHEDULE" in txt_compact
    assert "Rack Format:" in txt_compact


def test_synthetic_oracle_shared_csv_writer_and_benchmark_reexport(tmp_path):
    """CQ2-08: Verify create_benchmark_cycler_file lives in synthetic_oracle & is re-exported by map_orchestrator."""
    assert map_orchestrator.create_benchmark_cycler_file is create_benchmark_cycler_file

    bench_path = create_benchmark_cycler_file(tmp_path / "bench.csv", duration_hours=6.0, short_at_hour=4.0)
    assert bench_path.is_file()
    header = bench_path.read_text(encoding="utf-8").splitlines()[0]
    assert header == "Time(s),Voltage(V),Current(mA),Capacity(mAh)"

    direct_path = write_symmetric_cycler_csv(
        tmp_path / "direct.csv",
        times=np.array([0.0, 60.0, 120.0]),
        voltage=np.array([0.03, 0.03, -0.03]),
        current=np.array([1.0, 1.0, -1.0]),
        point_interval_s=60.0,
    )
    assert direct_path.read_text(encoding="utf-8").splitlines()[0] == header

    oracle = SyntheticElectrolyteOracle(additive_bounds_mM=(0.0, 40.0), salt_bounds_M=(0.5, 2.5))
    orc_path, _ = oracle.write_cycler_csv(tmp_path / "oracle.csv", 15.0, 1.2)
    assert orc_path.read_text(encoding="utf-8").splitlines()[0] == header


def test_ref09_cyclomatic_complexity_reduction_guardrails():
    """Verify major REF-09 complexity hotspots stayed decomposed below strict thresholds."""
    assert _get_func_cc("optimization/bo/engine.py", "ask", "BayesianOptimizationEngine") <= 25
    assert _get_func_cc("optimization/dispenser.py", "generate_schedule", "RoboticDispenserEngine") <= 22
    assert _get_func_cc("optimization/planner_cli.py", "run_planner") <= 18
    assert _get_func_cc("optimization/concentration_anchor.py", "calculate_anchor", "ConcentrationAnchorEngine") <= 20
    assert _get_func_cc("optimization/doe_engine.py", "generate_adaptive_plan", "DoEEngine") <= 5
