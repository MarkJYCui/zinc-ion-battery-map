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
    EISAnalysis,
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

    # 4. EIS (canonical ASR = R * area_cm2 eliminates raw-ohm vs ASR drift)
    rep_eis = ElectrochemicalAnalysisReport(
        sample_id="S_EIS",
        file_source="eis.csv",
        technique=ElectrochemicalTechnique.EIS,
        geometry=ElectrodeGeometry(area_cm2=2.0),
        processed_data=_blank_norm(),
        eis=EISAnalysis(
            solution_resistance_rs_ohm=5.0,
            charge_transfer_resistance_rct_ohm=20.0,
            characteristic_frequency_hz=150.0,
        ),
    )
    obs_eis = OptimizationObservation.from_cell_result(
        FormulatedCellResult(
            sample_id="S_EIS",
            vial_id="A5",
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            analysis_report=rep_eis,
            status="completed",
        )
    )
    # asr_rct = 20 * 2 = 40, asr_rs = 5 * 2 = 10 -> 1000 / (1 + 40 + 10) = 19.608
    sc_eis = compute_cell_performance_score(rep_eis)
    assert sc_eis == pytest.approx(round(1000.0 / 51.0, 3))
    assert (
        compute_observation_score(
            "EIS",
            obs_eis.objectives,
            obs_eis.is_viable,
            obs_eis.status,
            extra_metrics=obs_eis.extra_metrics,
        )
        == sc_eis
    )
    assert score_observation(obs_eis) == sc_eis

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

    # Case C: Cell-level Pareto handles EIS ASR properly & excludes non-viable cells
    def _eis_cell(sid: str, rct: float, rs: float, area: float = 2.0) -> FormulatedCellResult:
        rep = ElectrochemicalAnalysisReport(
            sample_id=sid,
            file_source=f"{sid}.csv",
            technique=ElectrochemicalTechnique.EIS,
            geometry=ElectrodeGeometry(area_cm2=area),
            processed_data=_blank_norm(),
            eis=EISAnalysis(solution_resistance_rs_ohm=rs, charge_transfer_resistance_rct_ohm=rct),
        )
        return FormulatedCellResult(
            sample_id=sid,
            vial_id=sid,
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            analysis_report=rep,
            performance_score=compute_cell_performance_score(rep),
            status="completed",
        )

    c_best = _eis_cell("E1", rct=10.0, rs=2.0, area=1.0)     # ASR = (10, 2)
    c_trade = _eis_cell("E2", rct=15.0, rs=1.0, area=1.0)    # ASR = (15, 1)
    c_dom = _eis_cell("E3", rct=12.0, rs=2.0, area=2.0)      # ASR = (24, 4) -> dominated!
    front_cells, champ = compute_pareto_frontier_cells([c_best, c_trade, c_dom])
    assert {c.sample_id for c in front_cells} == {"E1", "E2"}
    assert champ is not None and champ.sample_id == "E1"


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
