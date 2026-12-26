"""Focused regression tests for REF-03 canonical modules:
- `orchestration/scoring.py` (6-technique merit parity, failure-state extraction, Pareto, clamped HV)
- `core/formulation_utils.py` (scalar vs batch feasibility parity & boundary-preserving rounding)
- `exports/openxml.py` & `core/xlsx_reader.py` (OpenXML round-trip, XXE/zip-bomb & decoupling guards)
"""

from __future__ import annotations

import ast
import io
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest

from analysis.visualization.plot_engine import create_bo_convergence_figure
from core.formulation_utils import (
    check_point_feasibility,
    is_point_feasible,
    is_points_feasible_batch,
    round_point_preserving_feasibility,
)
from core.xlsx_reader import (
    BoundedZipXMLReader,
    XlsxSecurityError,
    col_ref_to_index,
    read_xlsx_first_sheet_strings,
    resolve_workbook_sheets,
    stream_shared_strings,
    stream_worksheet_rows,
)
import export_engine
from exports.openxml import make_docx, make_multi_sheet_xlsx, sanitize_sheet_names
import map_orchestrator
from models import (
    ActiveCyclingMetrics,
    AsymmetricHalfCellAnalysis,
    CVAnalysis,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    FormulatedCellResult,
    FormulationConstraints,
    FullCellAnalysis,
    LSVAnalysis,
    NormalizedElectrochemicalData,
    OptimizationObservation,
    SymmetricCellAnalysis,
    TotalTestSummary,
)
from optimization.bo_engine import (
    BayesianOptimizationEngine,
    _round_point_preserving_feasibility as bo_round_point,
    get_default_objectives,
)
from optimization.doe_engine import (
    _round_point_preserving_feasibility as doe_round_point,
)
from orchestration.scoring import (
    compute_cell_performance_score,
    compute_observation_score,
    compute_observations_hypervolume,
    compute_pareto_frontier_cells,
    compute_pareto_indices,
    compute_pareto_observation_ids,
    extract_symmetric_failure_state,
    resolve_active_symmetric_metric,
    resolve_full_cell_ee,
    score_observation,
)

pytestmark = pytest.mark.unit

ROOT_DIR = Path(__file__).resolve().parent.parent


def _blank_norm() -> NormalizedElectrochemicalData:
    return NormalizedElectrochemicalData()


# =====================================================================
# 1. Canonical 6-Technique Merit Scoring, Symmetric State & Full-Cell EE
# =====================================================================

def test_scoring_parity_across_all_six_techniques_and_facades():
    """Verify report-level and observation-level scoring match identically across all 6 techniques."""
    # Facade identity preserved
    assert map_orchestrator.compute_cell_performance_score is compute_cell_performance_score

    # 1. Zn||Zn Symmetric (healthy + Cycle-1 instant short)
    rep_symm = ElectrochemicalAnalysisReport(
        sample_id="S_SYMM",
        file_source="symm.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13097),
        processed_data=_blank_norm(),
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=60,
            total_lifespan_hours=120.0,
            mean_overpotential_mv=30.0,
            mean_hysteresis_mv=60.0,
            active_cycling_metrics=ActiveCyclingMetrics(
                active_lifespan_hours=120.0,
                mean_overpotential_mv=30.0,
                mean_hysteresis_mv=60.0,
                active_cycles=60,
                data_points=600,
            ),
            total_test_summary=TotalTestSummary(
                nominal_duration_hours=120.0,
                total_data_points=600,
                failure_mode="none",
            ),
        ),
    )
    obs_symm = OptimizationObservation.from_cell_result(
        FormulatedCellResult(
            sample_id="S_SYMM",
            vial_id="A1",
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            analysis_report=rep_symm,
            status="completed",
        )
    )
    sc_symm_rep = compute_cell_performance_score(rep_symm)
    sc_symm_obs = compute_observation_score("Zn||Zn", obs_symm.objectives, obs_symm.is_viable, obs_symm.status)
    assert sc_symm_rep == pytest.approx(round(120.0 / (1.0 + 30.0 / 50.0), 3))
    assert sc_symm_obs == sc_symm_rep
    assert score_observation(obs_symm) == sc_symm_rep

    # Cycle-1 short must mask overpotential to None and score 0.0 everywhere
    rep_c1 = ElectrochemicalAnalysisReport(
        sample_id="S_C1",
        file_source="c1.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13097),
        processed_data=_blank_norm(),
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=5,
            total_lifespan_hours=10.0,
            mean_overpotential_mv=1.5,
            mean_hysteresis_mv=3.0,
            short_circuit_detected=True,
            failure_cycle=1,
            failure_mode="dendritic_short",
            active_cycling_metrics=ActiveCyclingMetrics(
                active_lifespan_hours=0.0,
                mean_overpotential_mv=1.5,
                mean_hysteresis_mv=3.0,
                active_cycles=0,
                data_points=0,
            ),
        ),
    )
    st_c1 = extract_symmetric_failure_state(rep_c1.symmetric_cell, report=rep_c1)
    assert st_c1.is_cycle1_failure is True
    assert st_c1.is_viable is False
    assert st_c1.overpotential_masked is True
    assert st_c1.mean_overpotential_mv is None
    assert compute_cell_performance_score(rep_c1) == 0.0
    obs_c1 = OptimizationObservation.from_cell_result(
        FormulatedCellResult(
            sample_id="S_C1",
            vial_id="A2",
            additive_conc_mM=50.0,
            salt_conc_M=2.0,
            analysis_report=rep_c1,
            status="completed",
        )
    )
    assert obs_c1.is_viable is False
    assert obs_c1.objectives["mean_overpotential_mv"] is None
    assert score_observation(obs_c1) == 0.0

    # 2. Zn||Cu Asymmetric
    rep_asym = ElectrochemicalAnalysisReport(
        sample_id="S_ASYM",
        file_source="asym.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13097),
        processed_data=_blank_norm(),
        asymmetric_cell=AsymmetricHalfCellAnalysis(
            total_cycles=40,
            average_ce_percent=99.2,
            final_ce_percent=99.5,
            cumulative_capacity_mah_cm2=40.0,
            mean_nucleation_overpotential_mv=25.0,
        ),
    )
    obs_asym = OptimizationObservation.from_cell_result(
        FormulatedCellResult(
            sample_id="S_ASYM",
            vial_id="A3",
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            analysis_report=rep_asym,
            status="completed",
        )
    )
    sc_asym = compute_cell_performance_score(rep_asym)
    assert sc_asym == pytest.approx(round(99.2 / 1.25, 3))
    assert compute_observation_score("Zn||Cu", obs_asym.objectives, obs_asym.is_viable, obs_asym.status) == sc_asym
    assert score_observation(obs_asym) == sc_asym

    # 3. Full Cell with energy_efficiency_percent fallback (average_energy_efficiency_percent=None)
    rep_fc = ElectrochemicalAnalysisReport(
        sample_id="S_FC",
        file_source="fc.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=ElectrodeGeometry(area_cm2=1.13097),
        processed_data=_blank_norm(),
        full_cell=FullCellAnalysis(
            initial_discharge_capacity_mah_g=240.0,
            final_discharge_capacity_mah_g=216.0,
            capacity_retention_percent=90.0,
            average_coulombic_efficiency_percent=99.5,
            average_energy_efficiency_percent=None,
            energy_efficiency_percent=80.0,
            total_cycles=100,
        ),
    )
    assert resolve_full_cell_ee(rep_fc.full_cell) == pytest.approx(80.0)
    obs_fc = OptimizationObservation.from_cell_result(
        FormulatedCellResult(
            sample_id="S_FC",
            vial_id="A4",
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            analysis_report=rep_fc,
            status="completed",
        )
    )
    assert obs_fc.objectives["average_energy_efficiency_percent"] == pytest.approx(80.0)
    sc_fc = compute_cell_performance_score(rep_fc)
    assert sc_fc == pytest.approx(round(90.0 * (0.5 + 0.5 * 80.0 / 100.0), 3))
    assert compute_observation_score("Full Cell", obs_fc.objectives, obs_fc.is_viable, obs_fc.status) == sc_fc
    assert score_observation(obs_fc) == sc_fc

    # 4. EIS BO profile (externally fitted ZView/RelaxIS ASR observations; raw report scoring removed)
    rep_eis_marker = ElectrochemicalAnalysisReport(
        sample_id="S_EIS_MARKER",
        file_source="eis.csv",
        technique=ElectrochemicalTechnique.EIS,
        geometry=ElectrodeGeometry(area_cm2=2.0),
        processed_data=_blank_norm(),
    )
    assert compute_cell_performance_score(rep_eis_marker) is None

    obs_eis = OptimizationObservation(
        sample_id="S_EIS",
        vial_id="A5",
        additive_conc_mM=10.0,
        salt_conc_M=2.0,
        objectives={
            "asr_rct_ohm_cm2": 40.0,
            "asr_rs_ohm_cm2": 10.0,
            "charge_transfer_resistance_rct_ohm": 20.0,
            "solution_resistance_rs_ohm": 5.0,
        },
        status="viable",
        is_viable=True,
    )
    # asr_rct = 40, asr_rs = 10 -> 1000 / (1 + 40 + 10) = 19.608
    expected_eis_score = round(1000.0 / 51.0, 3)
    assert (
        compute_observation_score(
            "EIS",
            obs_eis.objectives,
            obs_eis.is_viable,
            obs_eis.status,
            extra_metrics=obs_eis.extra_metrics,
        )
        == pytest.approx(expected_eis_score)
    )
    assert score_observation(obs_eis) == pytest.approx(expected_eis_score)

    # 5. LSV
    rep_lsv = ElectrochemicalAnalysisReport(
        sample_id="S_LSV",
        file_source="lsv.csv",
        technique=ElectrochemicalTechnique.LSV,
        geometry=ElectrodeGeometry(area_cm2=1.13097),
        processed_data=_blank_norm(),
        lsv=LSVAnalysis(
            electrochemical_stability_window_v=2.4,
            corrosion_current_jcorr_ma_cm2=0.2,
            her_onset_potential_v=-0.22,
        ),
    )
    obs_lsv = OptimizationObservation.from_cell_result(
        FormulatedCellResult(
            sample_id="S_LSV",
            vial_id="A6",
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            analysis_report=rep_lsv,
            status="completed",
        )
    )
    sc_lsv = compute_cell_performance_score(rep_lsv)
    assert sc_lsv == pytest.approx(round((2.4 * 50.0) / 1.2, 3))
    assert compute_observation_score("LSV", obs_lsv.objectives, obs_lsv.is_viable, obs_lsv.status) == sc_lsv
    assert score_observation(obs_lsv) == sc_lsv

    # 6. CV (previously omitted in app.py; now canonical across report & observation)
    rep_cv = ElectrochemicalAnalysisReport(
        sample_id="S_CV",
        file_source="cv.csv",
        technique=ElectrochemicalTechnique.CV,
        geometry=ElectrodeGeometry(area_cm2=1.13097),
        processed_data=_blank_norm(),
        cv=CVAnalysis(
            nucleation_overpotential_mv=None,
            peak_separation_delta_ep_mv=75.0,
            current_ratio_ipa_ipc=0.95,
        ),
    )
    obs_cv = OptimizationObservation.from_cell_result(
        FormulatedCellResult(
            sample_id="S_CV",
            vial_id="A7",
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            analysis_report=rep_cv,
            status="completed",
        )
    )
    sc_cv = compute_cell_performance_score(rep_cv)
    assert sc_cv == pytest.approx(round(100.0 / (1.0 + 75.0 / 50.0), 3))
    assert compute_observation_score("CV", obs_cv.objectives, obs_cv.is_viable, obs_cv.status) == sc_cv
    assert score_observation(obs_cv) == sc_cv

    # Explicit None preservation in resolve_active_symmetric_metric
    symm_masked = SymmetricCellAnalysis(
        total_cycles=10,
        total_lifespan_hours=20.0,
        mean_overpotential_mv=2.0,
        mean_hysteresis_mv=4.0,
        short_circuit_detected=True,
        failure_mode="dendritic_short",
        active_cycling_metrics=ActiveCyclingMetrics(
            active_lifespan_hours=0.0,
            mean_overpotential_mv=None,
            mean_hysteresis_mv=None,
            active_cycles=0,
        ),
    )
    assert resolve_active_symmetric_metric(symm_masked, "mean_overpotential_mv", "mean_overpotential_mv") is None


# =====================================================================
# 2. Canonical Pareto Frontier & Clamped Hypervolume Parity
# =====================================================================

def test_pareto_and_clamped_hypervolume_parity_across_orchestrator_bo_and_plot():
    """Verify 250 mV ref + min(fixed_ref, col_min - 0.05*span) clamp parity across all 3 engines."""
    # Exact tie preservation in compute_pareto_indices
    assert compute_pareto_indices([(100.0, -30.0), (100.0, -30.0), (80.0, -20.0), (70.0, -35.0)]) == {0, 1, 2}

    # Case A: Normal viable symmetric cells (< 250 mV overpotential -> exact 250 mV ref, NOT 500 mV)
    obs_normal = [
        OptimizationObservation(
            sample_id="S1",
            iteration_round=0,
            additive_conc_mM=5.0,
            salt_conc_M=1.5,
            objectives={"active_lifespan_hours": 100.0, "mean_overpotential_mv": 50.0},
            status="viable",
            is_viable=True,
        ),
        OptimizationObservation(
            sample_id="S2",
            iteration_round=0,
            additive_conc_mM=15.0,
            salt_conc_M=2.0,
            objectives={"active_lifespan_hours": 60.0, "mean_overpotential_mv": 20.0},
            status="viable",
            is_viable=True,
        ),
        OptimizationObservation(
            sample_id="S3",
            iteration_round=0,
            additive_conc_mM=25.0,
            salt_conc_M=2.5,
            objectives={"active_lifespan_hours": 50.0, "mean_overpotential_mv": 60.0},
            status="viable",
            is_viable=True,
        ),
    ]
    # Exact 2D HV wrt (0.0, -250.0):
    # S2=(60, -20), S1=(100, -50) -> 60*(250-20) + (100-60)*(250-50) = 60*230 + 40*200 = 13800 + 8000 = 21800.0
    expected_hv = 21800.0
    assert compute_observations_hypervolume(obs_normal, ndigits=4) == pytest.approx(expected_hv)
    assert map_orchestrator._compute_campaign_pareto_hypervolume(obs_normal) == pytest.approx(expected_hv)

    constraints = FormulationConstraints(
        additive_min_mM=1.0,
        additive_max_mM=40.0,
        salt_min_M=1.0,
        salt_max_M=3.0,
        enforce_stock_balance=False,
        enforce_min_pipette=False,
    )
    bo = BayesianOptimizationEngine(constraints=constraints, objectives=get_default_objectives("Zn||Zn"))
    bo.tell(obs_normal, seed=42)
    assert bo._compute_physical_pareto_hypervolume() == pytest.approx(expected_hv)

    fig_conv = create_bo_convergence_figure(observations=obs_normal)
    hv_trace = next(t for t in fig_conv.data if "Hypervolume" in (t.name or ""))
    assert hv_trace.y[0] == pytest.approx(expected_hv)

    assert compute_pareto_observation_ids(obs_normal, profile="Zn||Zn") == {"S1", "S2"}

    # Case B: Viable cell with overpotential > 250 mV (e.g. 320 mV) MUST clamp ref below -320 mV,
    # keeping positive HV identical across map_orchestrator, bo_engine, and plot_engine!
    obs_high_op = [
        OptimizationObservation(
            sample_id="S1",
            iteration_round=0,
            additive_conc_mM=5.0,
            salt_conc_M=1.5,
            objectives={"active_lifespan_hours": 100.0, "mean_overpotential_mv": 320.0},
            status="viable",
            is_viable=True,
        ),
        OptimizationObservation(
            sample_id="S2",
            iteration_round=0,
            additive_conc_mM=15.0,
            salt_conc_M=2.0,
            objectives={"active_lifespan_hours": 80.0, "mean_overpotential_mv": 280.0},
            status="viable",
            is_viable=True,
        ),
        OptimizationObservation(
            sample_id="S3",
            iteration_round=0,
            additive_conc_mM=25.0,
            salt_conc_M=2.5,
            objectives={"active_lifespan_hours": 90.0, "mean_overpotential_mv": 300.0},
            status="viable",
            is_viable=True,
        ),
    ]
    hv_canon = compute_observations_hypervolume(obs_high_op, ndigits=4)
    assert hv_canon is not None and hv_canon > 0.0
    assert map_orchestrator._compute_campaign_pareto_hypervolume(obs_high_op) == pytest.approx(hv_canon)

    bo_hi = BayesianOptimizationEngine(constraints=constraints, objectives=get_default_objectives("Zn||Zn"))
    bo_hi.tell(obs_high_op, seed=42)
    assert bo_hi._compute_physical_pareto_hypervolume() == pytest.approx(hv_canon, abs=1e-4)

    fig_hi = create_bo_convergence_figure(observations=obs_high_op)
    hv_trace_hi = next(t for t in fig_hi.data if "Hypervolume" in (t.name or ""))
    assert hv_trace_hi.y[0] == pytest.approx(hv_canon)

    # Case C: Observation-level Pareto handles externally fitted EIS ASR properly & excludes non-viable rows
    def _eis_obs(sid: str, asr_rct: float, asr_rs: float, viable: bool = True) -> OptimizationObservation:
        return OptimizationObservation(
            sample_id=sid,
            vial_id=sid,
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            objectives={"asr_rct_ohm_cm2": asr_rct, "asr_rs_ohm_cm2": asr_rs},
            status="viable" if viable else "failed",
            is_viable=viable,
        )

    o_best = _eis_obs("E1", asr_rct=10.0, asr_rs=2.0)
    o_trade = _eis_obs("E2", asr_rct=15.0, asr_rs=1.0)
    o_dom = _eis_obs("E3", asr_rct=24.0, asr_rs=4.0)
    o_fail = _eis_obs("E4", asr_rct=1.0, asr_rs=0.5, viable=False)
    pareto_ids = compute_pareto_observation_ids([o_best, o_trade, o_dom, o_fail], profile="EIS")
    assert pareto_ids == {"E1", "E2"}


# =====================================================================
# 3. Scalar-vs-Batch Feasibility Parity & Boundary-Preserving Rounding
# =====================================================================

def test_scalar_vs_batch_feasibility_parity_and_deadband_rounding():
    """Verify zero drift between check_point_feasibility and is_points_feasible_batch + rounding safeguards."""
    fc = FormulationConstraints(
        additive_min_mM=0.0,
        additive_max_mM=80.0,
        salt_min_M=0.0,
        salt_max_M=3.0,
        temperature_min_C=15.0,
        temperature_max_C=55.0,
        solubility_ceiling_mM=40.0,
        solubility_applicable=True,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=3.0,
        total_volume_uL=2000.0,
        min_pipette_uL=5.0,
        enforce_stock_balance=True,
        enforce_min_pipette=True,
    )

    rng = np.random.default_rng(123)
    random_pts = np.column_stack([
        rng.uniform(-5.0, 90.0, size=120),
        rng.uniform(-0.2, 3.3, size=120),
        rng.uniform(10.0, 60.0, size=120),
    ])
    edge_pts = np.array([
        [0.0, 1.5, 25.0],       # c_add == 0 allowed
        [0.24, 1.5, 25.0],      # v_add = 4.8 uL < 5 uL
        [0.25, 1.5, 25.0],      # v_add = 5.0 uL exact
        [20.0, 2.4, 25.0],      # v_water == 0.0 uL exact allowed
        [19.95, 2.4, 25.0],     # v_water = 1.0 uL dead band
        [19.75, 2.4, 25.0],     # v_water = 5.0 uL exact allowed
        [40.0, 1.5, 25.0],      # ESOL exact boundary
        [40.01, 1.5, 25.0],     # ESOL exceeded
        [10.0, 0.0, 25.0],      # v_salt = 0 < 5 uL
        [float("nan"), 1.5, 25.0],
        [10.0, float("inf"), 25.0],
        [10.0, 1.5, float("nan")],
    ])
    all_pts = np.vstack([edge_pts, random_pts])

    batch_mask = is_points_feasible_batch(all_pts, fc)
    scalar_mask = np.array([
        is_point_feasible(float(p[0]), float(p[1]), fc, temperature_C=float(p[2]))
        for p in all_pts
    ])
    assert np.array_equal(batch_mask, scalar_mask)

    # Verify check_point_feasibility also returns explicit reasons for each edge failure
    ok_wb, reasons_wb = check_point_feasibility(19.95, 2.4, fc, temperature_C=25.0)
    assert ok_wb is False and any("Diluent water" in r for r in reasons_wb)

    # Water dead-band rounding safeguard: point on exact v_water == 0 hyperplane with repeating decimal
    # C_add_stock = 30 mM, C_salt_stock = 3 M, V_tot = 2000 uL, min_pip = 5 uL
    # c_salt = 1.0 M -> f_salt = 1/3; exact v_water=0 needs f_add = 2/3 -> c_add = 20.0 mM;
    # at c_salt = 2.0/3.0 (~0.6666667), rounding c_salt down to 0.6666 pushes v_water into (0, 5) uL!
    fc_deadband = FormulationConstraints(
        additive_min_mM=0.0,
        additive_max_mM=30.0,
        salt_min_M=0.5,
        salt_max_M=3.0,
        additive_stock_conc_mM=30.0,
        salt_stock_conc_M=3.0,
        total_volume_uL=2000.0,
        min_pipette_uL=5.0,
        enforce_stock_balance=True,
        enforce_min_pipette=True,
    )
    # Exact v_water == 0 point: c_salt = 1.00003 -> f_salt = 0.33334333..., f_add = 0.66665666... -> c_add = 19.9997
    c_salt_raw = 1.00004
    c_add_raw = (1.0 - c_salt_raw / 3.0) * 30.0
    a_r, s_r, t_r = round_point_preserving_feasibility(c_add_raw, c_salt_raw, fc_deadband)
    assert t_r is None
    assert is_point_feasible(a_r, s_r, fc_deadband) is True
    # BO and DoE delegators must return identical feasible rounded coordinates!
    assert bo_round_point(np.array([c_add_raw, c_salt_raw]), fc_deadband) == (a_r, s_r, t_r)
    assert doe_round_point(c_add_raw, c_salt_raw, None, fc_deadband) == (a_r, s_r, t_r)


# =====================================================================
# 4. OpenXML Writer & Bounded XLSX Reader Security + Round-Trip Guards
# =====================================================================

def test_openxml_writer_and_xlsx_reader_roundtrip_and_security():
    """Verify exports/openxml.py + core/xlsx_reader.py round-trip, XXE, zip-bomb & decoupling guards."""
    # Facade identity preserved
    assert export_engine.make_multi_sheet_xlsx is make_multi_sheet_xlsx
    assert export_engine.make_docx is make_docx

    # Sheet-name sanitization (forbidden chars, >31 chars, case-insensitive collisions)
    sanitized = sanitize_sheet_names([
        "A" * 35,
        "a" * 35,
        "Bad:Name/With*Chars?[1]",
        "   ",
    ])
    assert all(len(s) <= 31 for s in sanitized)
    assert len({s.lower() for s in sanitized}) == 4
    assert sanitized[2] == "Bad_Name_With_Chars_1_"
    assert sanitized[3] == "Sheet4"

    # XLSX round-trip with illegal XML 1.0 control chars & NaN/Inf
    xlsx_bytes = make_multi_sheet_xlsx({
        "Primary": [
            ["Name", "Value", "Note"],
            ["Urea\x00\x0b", 15.5, "ok & <safe>"],
            ["BadFloat", float("nan"), float("inf")],
        ],
    })
    rows_str = read_xlsx_first_sheet_strings(xlsx_bytes, raise_on_error=True)
    assert rows_str[0] == ["Name", "Value", "Note"]
    assert rows_str[1] == ["Urea", "15.5", "ok & <safe>"]
    assert rows_str[2] == ["BadFloat", "N/A", "N/A"]

    # Stream typed rows via core.xlsx_reader
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
        wb_info = resolve_workbook_sheets(zf)
        assert wb_info.sheets == [("Primary", "xl/worksheets/sheet1.xml")]
        ss = stream_shared_strings(zf)
        typed_rows, truncated = stream_worksheet_rows(
            zf,
            wb_info.sheets[0][1],
            shared_strings=ss,
            max_rows=2,
        )
        assert truncated is True
        assert len(typed_rows) == 2
        assert typed_rows[1][1] == pytest.approx(15.5)

    # DOCX round-trip with illegal control chars & empty table guard
    docx_bytes = make_docx(
        "Title\x00Clean",
        [("heading", "Sec 1"), ("table", []), ("table", [["H1", "H2"], ["v1"]])],
    )
    with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
        full_txt = "".join(root.itertext())
        assert "TitleClean" in full_txt
        assert "No tabular records available." in full_txt

    # Column coordinate parser
    assert col_ref_to_index("A1") == 0
    assert col_ref_to_index("Z99") == 25
    assert col_ref_to_index("AA10") == 26
    assert col_ref_to_index("") is None
    assert col_ref_to_index("123") is None

    # Security 1: XXE split across tiny 4-byte reads in BoundedZipXMLReader
    payload = b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "bad">]><worksheet/>'
    reader = BoundedZipXMLReader(io.BytesIO(payload), max_entry_bytes=4096, member_name="test.xml")
    with pytest.raises(XlsxSecurityError, match="Unsafe XML declaration"):
        while reader.read(4):
            pass

    # Security 2: Cumulative workbook byte cap across multiple small entries
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{ns}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets><sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet xmlns="{ns}"><sheetData><row r="1">'
            f'<c r="A1" t="inlineStr"><is><t>{"X" * 300}</t></is></c>'
            f'</row></sheetData></worksheet>',
        )
    with pytest.raises(XlsxSecurityError, match="exceeds safety limit"):
        read_xlsx_first_sheet_strings(
            buf.getvalue(),
            max_entry_bytes=2048,
            max_total_bytes=400,
            raise_on_error=True,
        )

    # Security 3: Reverse coupling to export_engine broken in additive_importer & template_generators
    for rel_path in ("discovery/additive_importer.py", "analysis/parsers/template_generators.py"):
        tree = ast.parse((ROOT_DIR / rel_path).read_text(encoding="utf-8"))
        imported_modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.add(node.module)
        assert "export_engine" not in imported_modules, f"{rel_path} still imports export_engine!"
        assert "exports.openxml" in imported_modules


# =====================================================================
# 5. FIX-06 (D3-07, D3-08): Downstream Failure-State/Score Propagation
#    & >= 24 h Wet-Lab Symmetric Right-Censoring Floor
# =====================================================================


def test_fix06_d3_07_passivation_priority_custom_failure_and_score_zeroing():
    """D3-07: Passivation never flips to shorted, C1 passivation emits passivation warning, custom failure scores 0.0."""
    from orchestration.observation_builder import (
        build_observation_from_cell_result,
        extract_report_observation_fields,
    )

    # 1. Mid-test passivated cell with residual soft_short_detected=True stays status="passivated"
    symm_pass_noise = SymmetricCellAnalysis(
        total_cycles=20,
        total_lifespan_hours=40.0,
        mean_overpotential_mv=65.0,
        mean_hysteresis_mv=130.0,
        short_circuit_detected=False,
        soft_short_detected=True,
        failure_cycle=12,
        failure_time_hours=24.0,
        failure_mode="polarization_cut_off",
        active_cycling_metrics=ActiveCyclingMetrics(
            active_lifespan_hours=24.0,
            mean_overpotential_mv=45.0,
            mean_hysteresis_mv=90.0,
            active_cycles=11,
            data_points=240,
        ),
        total_test_summary=TotalTestSummary(
            nominal_duration_hours=40.0,
            total_data_points=400,
            failure_mode="polarization_cut_off",
            failure_cycle=12,
            failure_time_hours=24.0,
            short_circuit_detected=False,
        ),
    )
    st_pass = extract_symmetric_failure_state(symm_pass_noise)
    assert st_pass.is_passivated is True
    assert st_pass.status == "passivated"
    assert st_pass.is_viable is True

    # 2. Cycle-1 instant passivation -> status="passivated", masked overpotential, passivation QA warning (never "instant short")
    symm_c1_pass = SymmetricCellAnalysis(
        total_cycles=2,
        total_lifespan_hours=4.0,
        mean_overpotential_mv=550.0,
        mean_hysteresis_mv=1100.0,
        short_circuit_detected=False,
        soft_short_detected=True,
        failure_cycle=1,
        failure_time_hours=0.2,
        failure_mode="polarization_cut_off",
        active_cycling_metrics=ActiveCyclingMetrics(
            active_lifespan_hours=0.0,
            mean_overpotential_mv=None,
            mean_hysteresis_mv=None,
            active_cycles=0,
            data_points=0,
        ),
    )
    rep_c1_pass = ElectrochemicalAnalysisReport(
        sample_id="S_C1_PASS",
        file_source="c1_pass.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13097),
        processed_data=_blank_norm(),
        symmetric_cell=symm_c1_pass,
    )
    fields_c1_pass = extract_report_observation_fields(rep_c1_pass)
    assert fields_c1_pass.status == "passivated"
    assert fields_c1_pass.is_viable is False
    assert fields_c1_pass.overpotential_masked is True
    assert fields_c1_pass.objectives["mean_overpotential_mv"] is None
    assert any("Cycle-1 instant passivation" in w for w in fields_c1_pass.qa_warnings)
    assert all("instant short" not in w.lower() for w in fields_c1_pass.qa_warnings)
    assert compute_cell_performance_score(rep_c1_pass) == 0.0

    # Stale positive cell.performance_score MUST be forced to 0.0 on non-viable observation
    obs_c1_pass = build_observation_from_cell_result(
        FormulatedCellResult(
            sample_id="S_C1_PASS",
            vial_id="A1",
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            analysis_report=rep_c1_pass,
            performance_score=71.179,
            status="completed",
        )
    )
    assert obs_c1_pass.is_viable is False
    assert obs_c1_pass.status == "passivated"
    assert obs_c1_pass.performance_score == 0.0

    # pending_cycling MUST keep performance_score=None even if cell carried a stale value
    obs_pend = build_observation_from_cell_result(
        FormulatedCellResult(
            sample_id="S_PEND",
            vial_id="A2",
            additive_conc_mM=5.0,
            salt_conc_M=2.0,
            performance_score=50.0,
            status="pending_cycling",
        )
    )
    assert obs_pend.status == "pending_cycling"
    assert obs_pend.performance_score is None

    # 3. Custom non-short/non-passivation symmetric failure_mode scores 0.0 in BOTH scorers
    rep_custom_fail = ElectrochemicalAnalysisReport(
        sample_id="S_CUSTOM_FAIL",
        file_source="custom_fail.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13097),
        processed_data=_blank_norm(),
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=15,
            total_lifespan_hours=30.0,
            mean_overpotential_mv=35.0,
            mean_hysteresis_mv=70.0,
            failure_mode="electrolyte_dryout",
            active_cycling_metrics=ActiveCyclingMetrics(
                active_lifespan_hours=30.0,
                mean_overpotential_mv=35.0,
                mean_hysteresis_mv=70.0,
                active_cycles=15,
                data_points=300,
            ),
        ),
    )
    st_custom = extract_symmetric_failure_state(rep_custom_fail.symmetric_cell, report=rep_custom_fail)
    assert st_custom.is_viable is False
    assert st_custom.status == "failed"
    assert compute_cell_performance_score(rep_custom_fail) == 0.0
    fields_custom = extract_report_observation_fields(rep_custom_fail)
    assert compute_observation_score(
        "Zn||Zn", fields_custom.objectives, fields_custom.is_viable, fields_custom.status
    ) == 0.0


def test_fix06_d3_07_asymmetric_ce_thresholds_unified_across_analyzer_builder_and_scorer():
    """D3-07: Unified Zn||Cu CE thresholds (100.05% benign, 100.5-105% soft warn, >105% or avg>102% hard fail)."""
    from analysis.processing.normalizer import ElectrochemicalNormalizer
    from analysis.techniques.galvanostatic import AsymmetricCellAnalyzer
    from models import CyclerRawData
    from orchestration.observation_builder import (
        build_observation_from_cell_result,
        extract_report_observation_fields,
    )

    def _run_asym_ces(cycle_ces: list[float]) -> ElectrochemicalAnalysisReport:
        t_list: list[float] = []
        v_list: list[float] = []
        i_list: list[float] = []
        t_cur = 0.0
        for ce_pct in cycle_ces:
            # 1.0 h cathodic plating (-1 mA, nucleation dip -0.075 V -> plateau -0.040 V)
            n_p = 20
            tp = np.linspace(t_cur, t_cur + 3600.0, n_p, endpoint=False)
            vp = np.array([-0.075] * 4 + [-0.040] * (n_p - 4))
            t_list.extend(tp.tolist())
            v_list.extend(vp.tolist())
            i_list.extend([-1.0] * n_p)
            t_cur += 3600.0

            # Stripping duration proportional to target CE% (+1 mA, hits +0.50 V cutoff)
            strip_dur_s = 3600.0 * (ce_pct / 100.0)
            n_s = 20
            ts = np.linspace(t_cur, t_cur + strip_dur_s, n_s, endpoint=False)
            vs = np.concatenate([np.full(n_s - 4, 0.040), np.linspace(0.08, 0.50, 4)])
            t_list.extend(ts.tolist())
            v_list.extend(vs.tolist())
            i_list.extend([1.0] * n_s)
            t_cur += strip_dur_s

        raw = CyclerRawData(time_s=t_list, voltage_v=v_list, current_ma=i_list)
        norm = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0)).process(
            raw, auto_trim_rest=False
        )
        asym = AsymmetricCellAnalyzer().analyze(norm)
        return ElectrochemicalAnalysisReport(
            sample_id="ASYM_CE_TEST",
            file_source="asym_ce.csv",
            technique=ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC,
            geometry=ElectrodeGeometry(area_cm2=1.0),
            processed_data=norm,
            asymmetric_cell=asym,
        )

    # 1. Probe 9b: single-cycle 100.05% jitter stays viable with positive matching score
    rep_jitter_tiny = _run_asym_ces([99.0, 100.05, 99.1, 99.2, 99.0])
    assert rep_jitter_tiny.asymmetric_cell is not None
    assert rep_jitter_tiny.asymmetric_cell.anomalous_ce_detected is False
    assert rep_jitter_tiny.asymmetric_cell.failure_mode == "none"
    f_tiny = extract_report_observation_fields(rep_jitter_tiny)
    assert f_tiny.is_viable is True
    assert f_tiny.status == "viable"
    sc_tiny_rep = compute_cell_performance_score(rep_jitter_tiny)
    sc_tiny_obs = compute_observation_score("Zn||Cu", f_tiny.objectives, f_tiny.is_viable, f_tiny.status)
    assert sc_tiny_rep is not None and sc_tiny_rep > 50.0
    assert sc_tiny_obs == sc_tiny_rep

    # 2. Soft single-cycle jitter (102.0% inside (100.5%, 105%], avg=99.6% <= 102%): viable + soft warning
    rep_soft = _run_asym_ces([99.0, 102.0, 99.0, 99.0, 99.0])
    assert rep_soft.asymmetric_cell is not None
    assert rep_soft.asymmetric_cell.anomalous_ce_detected is False
    assert rep_soft.asymmetric_cell.failure_mode == "none"
    assert any("mild ce jitter" in w.lower() for w in rep_soft.asymmetric_cell.warnings)
    f_soft = extract_report_observation_fields(rep_soft)
    assert f_soft.is_viable is True
    assert f_soft.status == "viable"
    assert any("mild ce jitter" in w.lower() for w in f_soft.qa_warnings)
    sc_soft_rep = compute_cell_performance_score(rep_soft)
    sc_soft_obs = compute_observation_score("Zn||Cu", f_soft.objectives, f_soft.is_viable, f_soft.status)
    assert sc_soft_rep is not None and sc_soft_rep > 50.0
    assert sc_soft_obs == sc_soft_rep

    # 3. Single cycle > 105% (avg=100.0% <= 102% but max=108.0% > 105%): hard fail, score=0.0 everywhere
    rep_spike = _run_asym_ces([98.0, 108.0, 98.0, 98.0, 98.0])
    assert rep_spike.asymmetric_cell is not None
    assert rep_spike.asymmetric_cell.anomalous_ce_detected is True
    assert rep_spike.asymmetric_cell.failure_mode == "anomalous_ce"
    f_spike = extract_report_observation_fields(rep_spike)
    assert f_spike.is_viable is False
    assert f_spike.status == "failed"
    assert f_spike.failure_mode == "anomalous_ce"
    assert compute_cell_performance_score(rep_spike) == 0.0
    assert compute_observation_score("Zn||Cu", f_spike.objectives, f_spike.is_viable, f_spike.status) == 0.0
    obs_spike = build_observation_from_cell_result(
        FormulatedCellResult(
            sample_id="S_SPIKE",
            vial_id="A3",
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            analysis_report=rep_spike,
            performance_score=71.179,  # stale positive score must be zeroed!
            status="completed",
        )
    )
    assert obs_spike.is_viable is False
    assert obs_spike.performance_score == 0.0

    # 4. Sustained average CE > 102% (all cycles 103.0% <= 105%): hard fail, score=0.0 everywhere
    rep_avg = _run_asym_ces([103.0, 103.0, 103.0, 103.0])
    assert rep_avg.asymmetric_cell is not None
    assert rep_avg.asymmetric_cell.anomalous_ce_detected is True
    assert rep_avg.asymmetric_cell.failure_mode == "anomalous_ce"
    f_avg = extract_report_observation_fields(rep_avg)
    assert f_avg.is_viable is False
    assert f_avg.status == "failed"
    assert compute_cell_performance_score(rep_avg) == 0.0
    assert compute_observation_score("Zn||Cu", f_avg.objectives, True, "viable") == 0.0
    obs_avg = build_observation_from_cell_result(
        FormulatedCellResult(
            sample_id="S_AVG_HI",
            vial_id="A4",
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            analysis_report=rep_avg,
            performance_score=80.0,
            status="completed",
        )
    )
    assert obs_avg.performance_score == 0.0


def test_fix06_d3_08_symmetric_24h_censor_floor_and_explicit_overrides(tmp_path):
    """D3-08: Default wet-lab right-censoring requires >= 24 h active lifespan while honoring explicit overrides."""
    from analysis.analyzer_cli import run_analysis
    from models import ConcentrationAnchor, DispensingSchedule, DoEPlan, FormulationPoint, RoboticVial
    from orchestration.batch_evaluator import evaluate_batch
    from orchestration.scoring import DEFAULT_SYMMETRIC_CENSOR_FLOOR_HOURS
    from ui.services.bo_ledger import _extract_tell_preview_from_report

    assert DEFAULT_SYMMETRIC_CENSOR_FLOOR_HOURS == 24.0

    # 1. Bundled 3-cycle 5.98 h benchmark defaults to viable (uncensored), NOT right-censored
    bench_csv = ROOT_DIR / "samples" / "benchmark_zn_symmetric_cell.csv"
    rep_bench = run_analysis(bench_csv, technique_str="galvanostatic_symmetric", no_html=True)
    assert rep_bench.symmetric_cell is not None
    st_default = extract_symmetric_failure_state(rep_bench.symmetric_cell, report=rep_bench)
    assert st_default.active_lifespan_hours is not None and st_default.active_lifespan_hours < 24.0
    assert st_default.is_viable is True
    assert st_default.status == "viable"
    assert st_default.is_censored is False
    assert st_default.censor_bound_hours is None

    prev_bench = _extract_tell_preview_from_report(rep_bench)
    assert prev_bench["status"] == "viable"
    assert prev_bench["default_right_censored"] is False

    # Explicit override censor_threshold_hours=5.0 still censors the 5.98 h trace
    st_override = extract_symmetric_failure_state(
        rep_bench.symmetric_cell, report=rep_bench, censor_threshold_hours=5.0
    )
    assert st_override.status == "censored"
    assert st_override.is_censored is True
    assert st_override.censor_bound_hours == pytest.approx(st_default.active_lifespan_hours)

    # 2. Boundary checks: 23.9 h -> viable; 24.0 h -> censored; explicit 60.0 h override on 48.0 h -> viable
    def _make_healthy_symm(hours: float) -> SymmetricCellAnalysis:
        return SymmetricCellAnalysis(
            total_cycles=max(1, int(hours // 2)),
            total_lifespan_hours=hours,
            mean_overpotential_mv=30.0,
            mean_hysteresis_mv=60.0,
            failure_mode="none",
            active_cycling_metrics=ActiveCyclingMetrics(
                active_lifespan_hours=hours,
                mean_overpotential_mv=30.0,
                mean_hysteresis_mv=60.0,
                active_cycles=max(1, int(hours // 2)),
                data_points=200,
            ),
        )

    st_23_9 = extract_symmetric_failure_state(_make_healthy_symm(23.9))
    assert st_23_9.status == "viable" and st_23_9.is_censored is False

    st_24_0 = extract_symmetric_failure_state(_make_healthy_symm(24.0))
    assert st_24_0.status == "censored" and st_24_0.is_censored is True and st_24_0.censor_bound_hours == 24.0

    st_48_hi_thresh = extract_symmetric_failure_state(_make_healthy_symm(48.0), censor_threshold_hours=60.0)
    assert st_48_hi_thresh.status == "viable" and st_48_hi_thresh.is_censored is False

    # 3. batch_evaluator respects 24 h wet-lab floor by default, honors override, & records observation_status
    anchor = ConcentrationAnchor(
        additive_name="Sorbitol",
        published_concentration=10.0,
        parent_electrolyte="2 M ZnSO4",
        parent_salt="ZnSO4",
        parent_molarity=2.0,
        target_electrolyte="2 M ZnSO4",
        target_electrolyte_salt="ZnSO4",
        target_salt_molarity=2.0,
        scaling_factor=1.0,
        shifted_anchor_conc=10.0,
        min_conc=5.0,
        max_conc=20.0,
        electrolyte_adjustment_rationale="Test.",
    )
    plan = DoEPlan(
        plan_id="P1",
        additive_name="Sorbitol",
        target_electrolyte_salt="ZnSO4",
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=[1.0, 3.0],
        method="lhs",
        anchor=anchor,
        parameters=[],
        formulations=[FormulationPoint(sample_id="S01", additive_conc_mM=10.0, salt_conc_M=2.0)],
        electrolyte_adjustment_rationale="Test.",
    )
    sched = DispensingSchedule(
        schedule_id="SCH1",
        target_electrolyte_salt="ZnSO4",
        electrolyte_adjustment_rationale="Test.",
        rack_format="24-vial rack",
        total_vials=1,
        total_volume_per_vial_uL=2000.0,
        additive_stock_conc_mM=100.0,
        salt_stock_name="3 M ZnSO4",
        salt_stock_conc_M=3.0,
        vials=[
            RoboticVial(
                vial_id="A1",
                sample_id="S01",
                rack_format="24-vial rack",
                row="A",
                col=1,
                additive_conc_mM=10.0,
                salt_conc_M=2.0,
                additive_stock_uL=200.0,
                salt_stock_uL=1333.3,
                water_uL=466.7,
                target_volume_uL=2000.0,
            )
        ],
    )

    def _analyze_adapter(data_source, **kw):
        return run_analysis(
            filepath=data_source,
            technique_str=kw.get("technique", "galvanostatic_symmetric"),
            area_cm2=kw.get("area_cm2", 1.13097),
            no_html=True,
            sample_id=kw.get("sample_id"),
            file_source=kw.get("file_source"),
        )

    cells_def, obs_def = evaluate_batch(
        plan, sched, analyze_fn=_analyze_adapter, iteration_round=0, target_dir=tmp_path, cycler_data=bench_csv, no_html=True
    )
    assert obs_def[0].status == "viable"
    assert obs_def[0].is_censored is False
    assert cells_def[0].metadata["observation_status"] == "viable"

    cells_ovr, obs_ovr = evaluate_batch(
        plan,
        sched,
        analyze_fn=_analyze_adapter,
        iteration_round=0,
        target_dir=tmp_path,
        cycler_data=bench_csv,
        no_html=True,
        censor_threshold_hours=5.0,
    )
    assert obs_ovr[0].status == "censored"
    assert obs_ovr[0].is_censored is True
    assert cells_ovr[0].metadata["observation_status"] == "censored"
