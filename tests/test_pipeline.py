"""
Integration and End-to-End Pipeline Tests for the Autonomous Materials Acceleration Platform (MAP).
Tests sequential workflow across:
Phase 1 (Discovery) ➔ Phase 2 (Formulation & Robotic Dispensing) ➔ Phase 3 (Electrochemical Analysis & Reporting)

Verifies:
1. Complete Phase 1 -> Phase 2 -> Phase 3 sequential data flow with zero data loss across model transitions.
2. Phase 2 correctly scales anchor concentrations based on Phase 1 candidate properties.
3. Enforces Delaney ESOL solubility ceilings (80% saturation cap).
4. DoE sampling (LHS / CCD) and Robotic liquid handling schedules (OT-2 coordinates, aspiration/dispense rates).
5. Phase 3 correctly ingests and analyzes formulated cell runs (Approach C failure-aware dual-tier metrics).
6. Full campaign orchestrator (MAPOrchestrator) and top-level CLI (main.py).
7. Error handling and validation across all boundaries.
"""

import json
import subprocess
import sys
from pathlib import Path
import pytest
import numpy as np


from models import (
    ExtractionResult,
    CandidateMolecule,
    ExtractedAdditive,
    Concentration,
    ZincIonBatteryContext,
    DoEPlan,
    DispensingSchedule,
    ElectrochemicalAnalysisReport,
    CampaignResult,
    FormulatedCellResult,
    PaperMetadata,
)
from optimization.concentration_anchor import ConcentrationAnchorEngine
from optimization.doe_engine import DoEEngine
from optimization.dispenser import RoboticDispenserEngine
from map_orchestrator import MAPOrchestrator, create_benchmark_cycler_file

pytestmark = pytest.mark.unit


# ==============================================================================
# 1. Phase 1 -> Phase 2 Hand-off Tests
# ==============================================================================

def test_phase1_to_phase2_handoff_with_extraction_result(tmp_path):
    """
    Verify hand-off from Phase 1 ExtractionResult JSON to Phase 2 formulation:
    - Loads verified CC-BY 4.0 Sodium citrate extraction (1.0 mM in 2 M ZnSO4).
    - Shifts to 1 M Zn(OTf)2 (0.7x scaling factor -> 0.7 mM anchor).
    - Exploration bounds [0.14 mM, 2.1 mM].
    - Honest ESOL domain gating for ionic organic salt (solubility_ceiling_mM is None).
    - Generates 9-sample LHS DoE plan.
    - Generates 24-vial dispensing schedule with OT-2 coordinates and flow rates.
    - Asserts zero data loss in model transitions.
    """
    extraction_file = Path("samples/test_extraction.json")
    assert extraction_file.exists(), "samples/test_extraction.json must exist"

    with open(extraction_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    extraction = ExtractionResult.model_validate(data)
    assert len(extraction.additives) > 0

    orchestrator = MAPOrchestrator(output_dir=tmp_path)
    plan, schedule = orchestrator.run_formulation(
        extraction=extraction,
        target_salt="Zn(OTf)2",
        method="lhs",
        num_samples=9,
        rack_format="24-vial rack",
        total_volume_uL=2000.0,
        seed=42,
    )

    # Verify ConcentrationAnchor calculations
    anchor = plan.anchor
    assert anchor.additive_name == "Sodium citrate"
    assert anchor.published_concentration == pytest.approx(1.0, abs=0.01)
    assert anchor.parent_salt == "ZnSO4"
    assert anchor.target_electrolyte_salt == "Zn(OTf)2"
    assert anchor.scaling_factor == 0.7
    assert anchor.shifted_anchor_conc == pytest.approx(0.7, abs=0.01)
    assert anchor.min_conc == pytest.approx(0.14, abs=0.01)
    assert anchor.max_conc == pytest.approx(2.1, abs=0.01)
    assert "carboxylate" in anchor.functional_groups or "hydroxyl" in anchor.functional_groups
    assert anchor.electrolyte_adjustment_rationale

    # Ionic organic salt is outside Delaney ESOL domain (not capped)
    assert anchor.solubility_ceiling_mM is None
    assert not anchor.is_capped_by_solubility

    # Verify DoE Plan
    assert plan.method == "lhs"
    assert len(plan.formulations) == 9
    for pt in plan.formulations:
        assert 0.14 <= pt.additive_conc_mM <= 2.1
        assert 0.5 <= pt.salt_conc_M <= 2.5

    # Verify Robotic Dispensing Schedule & OT-2 details
    assert schedule.target_electrolyte_salt == "Zn(OTf)2"
    assert schedule.total_vials == 9
    assert schedule.total_volume_per_vial_uL == 2000.0
    assert schedule.ot2_deck_slot == 1
    assert schedule.default_aspiration_rate_ul_s == 50.0
    assert schedule.default_dispense_rate_ul_s == 50.0

    vial_ids = [v.vial_id for v in schedule.vials]
    assert vial_ids[:6] == ["A1", "A2", "A3", "A4", "A5", "A6"]
    assert vial_ids[6:9] == ["B1", "B2", "B3"]

    for vial in schedule.vials:
        total_vol = vial.additive_stock_uL + vial.salt_stock_uL + vial.water_uL
        assert total_vol == pytest.approx(2000.0, abs=0.01)
        assert vial.slot == 1
        assert vial.aspiration_rate_ul_s == 50.0
        assert vial.dispense_rate_ul_s == 50.0


def test_phase1_to_phase2_candidate_molecule_solubility_ceiling_cap(tmp_path):
    """
    Verify Delaney ESOL 80% saturation solubility ceiling enforcement for a candidate:
    - When unconstrained upper exploration bound exceeds Delaney ESOL 80% ceiling,
      is_capped_by_solubility must be True, and max_conc must be truncated to ceiling.
    """
    # Sparingly soluble aromatic candidate: 4-phenylphenol (MW ~170, high logP ~3.2, low logS)
    candidate = CandidateMolecule(
        name="4-Phenylphenol",
        smiles="Oc1ccc(-c2ccccc2)cc1",
        similarity_score=0.45,
        molecular_weight=170.21,
        logp=3.20,
        logs=-3.1,
        tpsa=20.23,
        hbd=1,
        hba=1,
        rotatable_bonds=1,
        rationale="Hydrophobic interphase candidate",
        sdl_formulation_notes="Check solubility limits",
        parent_baseline_electrolyte="2 M ZnSO4",
    )

    orchestrator = MAPOrchestrator(output_dir=tmp_path)
    # High baseline conc (e.g. 10.0 mM) whose 3.0x upper bound (30 mM) exceeds solubility ceiling
    plan, schedule = orchestrator.run_formulation(
        extraction=candidate,
        target_salt="ZnSO4",
        method="lhs",
        num_samples=6,
        published_conc_override=10.0,
    )

    anchor = plan.anchor
    assert anchor.solubility_ceiling_mM is not None
    # For 4-phenylphenol, Delaney ESOL ceiling is typically ~1-3 mM
    assert anchor.is_capped_by_solubility is True
    assert anchor.max_conc == pytest.approx(anchor.solubility_ceiling_mM, abs=0.01)
    assert anchor.shifted_anchor_conc <= anchor.solubility_ceiling_mM
    assert "capped at Delaney ESOL 80% saturation" in anchor.electrolyte_adjustment_rationale

    # All DoE formulations must respect the solubility ceiling
    for pt in plan.formulations:
        assert pt.additive_conc_mM <= anchor.solubility_ceiling_mM + 1e-4


def test_phase2_viscosity_rate_reduction():
    """
    Verify that high-viscosity salts (e.g. 5 M ZnCl2 or 4 M Zn(TFSI)2)
    trigger 50% slow aspiration/dispense rates (25 uL/s) on OT-2 liquid handler.
    """
    anchor_engine = ConcentrationAnchorEngine()
    anchor = anchor_engine.calculate_anchor(
        additive_name="Thiourea",
        published_conc_mM=10.0,
        parent_electrolyte="2 M ZnSO4",
        target_electrolyte="5 M ZnCl2",
        smiles="NC(=S)N",
    )

    doe = DoEEngine()
    plan = doe.create_plan(anchor=anchor, method="lhs", num_samples=6)

    dispenser = RoboticDispenserEngine()
    schedule = dispenser.generate_schedule(plan=plan, rack_format="24-vial rack")

    assert schedule.target_electrolyte_salt == "ZnCl2"
    assert schedule.default_aspiration_rate_ul_s == 25.0
    assert schedule.default_dispense_rate_ul_s == 25.0
    for vial in schedule.vials:
        assert vial.aspiration_rate_ul_s == 25.0
        assert vial.dispense_rate_ul_s == 25.0

    # High viscosity warning must be present
    assert any("High viscosity alert" in w for w in schedule.warnings)


# ==============================================================================
# 2. Phase 2 -> Phase 3 Hand-off & Failure-Aware Cycling Tests
# ==============================================================================

def test_phase2_to_phase3_handoff_with_active_cycling_windowing(tmp_path):
    """
    Verify Phase 2 -> Phase 3 handoff with simulated cycling data:
    - Formulated cell run with 100 hours of cycling and short-circuit failure at 60 h.
    - Rest-period stripping & normalization.
    - Approach C dual-tier metrics:
      * active_cycling_metrics: reflects healthy cycling (< 60 h, ~35 mV overpotential)
      * total_test_summary: nominal duration 100 h, short-circuit detected, failure time 60 h.
    - Output of both JSON report and interactive Plotly HTML dashboard.
    """
    csv_path = tmp_path / "cell_A1_cycling.csv"
    create_benchmark_cycler_file(
        filepath=csv_path,
        duration_hours=100.0,
        short_at_hour=60.0,
        plateau_voltage_v=0.035,
        current_ma=1.131,
    )
    assert csv_path.exists()

    orchestrator = MAPOrchestrator(output_dir=tmp_path)
    report = orchestrator.run_analysis(
        data_source=csv_path,
        technique="galvanostatic_symmetric",
        area_cm2=1.13097,
        sample_id="A1",
    )

    assert report.sample_id == "A1"
    assert report.technique == "galvanostatic_symmetric"
    assert report.symmetric_cell is not None
    symm = report.symmetric_cell

    # Verify Approach C failure-aware dual-tier metrics
    assert symm.short_circuit_detected is True
    assert symm.failure_time_hours == pytest.approx(60.0, abs=2.5)

    assert symm.active_cycling_metrics is not None
    active = symm.active_cycling_metrics
    assert active["active_lifespan_hours"] == pytest.approx(60.0, abs=2.5)
    assert active["mean_overpotential_mv"] == pytest.approx(35.0, abs=3.0)
    assert active["mean_hysteresis_mv"] == pytest.approx(70.0, abs=6.0)

    assert symm.total_test_summary is not None
    total = symm.total_test_summary
    assert total["nominal_duration_hours"] == pytest.approx(100.0, abs=1.0)
    assert total["short_circuit_detected"] is True
    assert total["failure_time_hours"] == pytest.approx(60.0, abs=2.5)

    # HTML visualization dashboard must exist
    assert report.visualization_html_path is not None
    html_file = Path(report.visualization_html_path)
    assert html_file.exists()
    html_content = html_file.read_text(encoding="utf-8")
    assert "ZIB Characterization Report" in html_content
    assert "Failure" in html_content or "Short Circuit" in html_content


# ==============================================================================
# 3. Full End-to-End Campaign Orchestration Tests
# ==============================================================================

def test_full_campaign_end_to_end_orchestration(tmp_path):
    """
    Verify complete MAPOrchestrator.run_full_campaign():
    - Loads extraction from samples/test_extraction.json.
    - Shifts to 1 M Zn(OTf)2.
    - Runs 5-sample LHS DoE.
    - Generates dispensing schedule.
    - Runs benchmark cycler simulations across formulation points.
    - Generates unified CampaignResult, DoE plan JSON, Dispensing JSON, and HTML reports.
    - Evaluates and identifies best candidate.
    """
    output_dir = tmp_path / "campaign_001"
    orchestrator = MAPOrchestrator(output_dir=output_dir)

    result = orchestrator.run_full_campaign(
        from_extraction="samples/test_extraction.json",
        target_salt="Zn(OTf)2",
        doe_method="lhs",
        num_samples=5,
        use_benchmark=True,
        seed=42,
    )

    assert isinstance(result, CampaignResult)
    assert result.target_salt == "Zn(OTf)2"
    assert result.formulation_plan is not None
    assert len(result.formulation_plan.formulations) == 5
    assert result.dispensing_schedule is not None
    assert len(result.dispensing_schedule.vials) == 5
    assert len(result.cell_results) == 5

    # Check disk artifacts
    assert (output_dir / "campaign_summary.json").exists()
    assert (output_dir / "doe_plan.json").exists()
    assert (output_dir / "dispensing_schedule.json").exists()

    # Phase 2 -> Phase 3 sample tracking & data integrity assertion
    for i, cell in enumerate(result.cell_results):
        form_pt = result.formulation_plan.formulations[i]
        vial = result.dispensing_schedule.vials[i]
        assert cell.sample_id == form_pt.sample_id
        assert cell.vial_id == vial.vial_id
        assert cell.point_type == form_pt.point_type
        assert cell.rack_format == vial.rack_format
        assert cell.row == vial.row
        assert cell.col == vial.col
        assert cell.slot == vial.slot
        assert cell.aspiration_rate_ul_s == vial.aspiration_rate_ul_s
        assert cell.dispense_rate_ul_s == vial.dispense_rate_ul_s
        assert cell.additive_conc_mM == pytest.approx(vial.additive_conc_mM)
        assert cell.salt_conc_M == pytest.approx(vial.salt_conc_M)
        assert cell.target_volume_uL == vial.target_volume_uL
        assert cell.status == "completed"
        assert cell.analysis_report is not None

        # Verify summary_metrics and processed_data metadata tracking
        rep = cell.analysis_report
        assert rep.summary_metrics["sample_id"] == cell.sample_id
        assert rep.summary_metrics["vial_id"] == cell.vial_id
        assert rep.summary_metrics["point_type"] == cell.point_type
        assert rep.summary_metrics["slot"] == vial.slot
        assert rep.processed_data.metadata["sample_id"] == cell.sample_id

    # Pareto-optimal candidate identification
    assert len(result.pareto_optimal_candidates) > 0
    for p_cand in result.pareto_optimal_candidates:
        assert p_cand.is_pareto_optimal is True

    # Best candidate selection from Pareto frontier
    assert result.best_candidate is not None
    assert result.best_candidate in result.pareto_optimal_candidates
    assert result.best_candidate.sample_id in [f.sample_id for f in result.formulation_plan.formulations]
    assert result.best_candidate.analysis_report is not None
    assert result.best_candidate.performance_score >= max(c.performance_score for c in result.cell_results)


def test_full_campaign_with_live_query_discovery(tmp_path, monkeypatch):
    """
    Verify complete offline closed-loop Phase 1 -> Phase 2 -> Phase 3 starting from a query:
    - Mocks LiteratureDiscoveryEngine with isolated synthetic fixtures (zero live network egress).
    - Flows directly into Phase 2 formulation and robotic dispensing.
    - Flows directly into Phase 3 characterization, failure-aware windowing, and Pareto selection.
    - Asserts full campaign completion with Pareto frontier candidate identified.
    """
    from discovery.literature_engine import LiteratureDiscoveryEngine
    from tests.fixtures.synthetic_literature import (
        make_synthetic_extraction,
        query_synthetic_test_papers,
    )

    syn_ext = make_synthetic_extraction(
        additive_name="D-Sorbitol",
        smiles="O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO",
        conc_value=15.0,
        conc_unit="mM",
        baseline_electrolyte="2 M ZnSO4",
    )
    monkeypatch.setattr(
        LiteratureDiscoveryEngine,
        "search_literature",
        lambda self, query, limit=5: query_synthetic_test_papers(query=query, limit=limit),
    )
    monkeypatch.setattr(
        LiteratureDiscoveryEngine,
        "process_paper_text",
        lambda self, paper_metadata, text: syn_ext,
    )

    output_dir = tmp_path / "campaign_query_offline"
    orchestrator = MAPOrchestrator(output_dir=output_dir)

    result = orchestrator.run_full_campaign(
        query="sorbitol",
        target_salt="Zn(OTf)2",
        doe_method="lhs",
        num_samples=5,
        use_benchmark=True,
        no_html=True,
        seed=42,
    )

    assert isinstance(result, CampaignResult)
    assert result.target_salt == "Zn(OTf)2"
    assert len(result.cell_results) == 5
    assert result.best_candidate is not None
    assert result.best_candidate.is_pareto_optimal is True
    assert (output_dir / "campaign_summary.json").exists()


@pytest.mark.slow
def test_main_cli_run_pipeline_execution(tmp_path):
    """
    Verify top-level CLI main.py run-pipeline execution via subprocess:
    python main.py run-pipeline --from-extraction samples/test_extraction.json
                                --target-salt "Zn(OTf)2"
                                --samples 4
                                --use-benchmark
                                --output-dir <tmp_path>
    """
    cmd = [
        sys.executable,
        "main.py",
        "run-pipeline",
        "--from-extraction",
        "samples/test_extraction.json",
        "--target-salt",
        "Zn(OTf)2",
        "--samples",
        "4",
        "--use-benchmark",
        "--output-dir",
        str(tmp_path / "cli_run"),
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"CLI failed with error:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    summary_file = tmp_path / "cli_run" / "campaign_summary.json"
    assert summary_file.exists()
    with open(summary_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["target_salt"] == "Zn(OTf)2"
    assert len(data["cell_results"]) == 4


# ==============================================================================
# 4. Error Handling and Edge Case Tests
# ==============================================================================

def test_pipeline_error_handling_invalid_inputs(tmp_path):
    """
    Verify proper exception raising for missing or invalid inputs:
    - Non-existent extraction file
    - Missing additive and published conc
    - Invalid DoE method
    """
    orchestrator = MAPOrchestrator(output_dir=tmp_path)

    # Missing extraction file
    with pytest.raises(FileNotFoundError):
        orchestrator.run_discovery(from_extraction="non_existent_file.json")

    # Missing required inputs
    with pytest.raises(ValueError, match="Either provide extraction data"):
        orchestrator.run_full_campaign()

    # Invalid DoE method
    with pytest.raises(ValueError, match="Unsupported DoE method"):
        orchestrator.run_formulation(
            extraction={"name": "Sorbitol", "optimal_concentration": {"value": 15.0}},
            target_salt="ZnSO4",
            method="invalid_method",
        )


# ==============================================================================
# 5. Closed-Loop Adaptive Iteration Integration Tests
# ==============================================================================

def test_closed_loop_two_iteration_campaign(tmp_path):
    """
    Verify complete autonomous closed-loop campaign:
    Round 0 (Initial 3 DoE formulations A1-A3) ➔ Phase 3 Evaluation
    ➔ Feedback into Phase 2 Adaptive Sequential DoE (proposing 2 new formulations A4-A5)
    ➔ Phase 3 Evaluation ➔ Global Pareto Frontier selection across all 5 evaluated cells.
    """
    output_dir = tmp_path / "closed_loop_two_iter"
    orchestrator = MAPOrchestrator(output_dir=output_dir)

    campaign = orchestrator.run_closed_loop_campaign(
        from_extraction="samples/test_extraction.json",
        target_salt="Zn(OTf)2",
        initial_samples=3,
        max_iterations=2,
        samples_per_iteration=2,
        use_benchmark=True,
        seed=42,
    )

    # 1. Verification of iterative rounds
    assert campaign.total_iterations == 2
    assert campaign.iteration_round == 1

    # 2. Total aggregated formulations & vials (3 from R0 + 2 from R1 = 5)
    assert len(campaign.cell_results) == 5
    assert len(campaign.dispensing_schedule.vials) == 5
    assert campaign.dispensing_schedule.total_vials == 5

    # 3. Robotic Dispensing continuity without coordinate collision
    expected_vials = ["A1", "A2", "A3", "A4", "A5"]
    assert [v.vial_id for v in campaign.dispensing_schedule.vials] == expected_vials
    assert [c.vial_id for c in campaign.cell_results] == expected_vials

    # 4. Sample IDs sequence across iterations
    expected_sample_ids = ["S01", "S02", "S03", "S04", "S05"]
    assert [c.sample_id for c in campaign.cell_results] == expected_sample_ids

    # 5. Iteration round tagging on cell results
    for c in campaign.cell_results[:3]:
        assert c.iteration_round == 0
    for c in campaign.cell_results[3:]:
        assert c.iteration_round == 1

    # 6. Global Pareto frontier evaluation
    assert len(campaign.pareto_optimal_candidates) > 0
    for cand in campaign.pareto_optimal_candidates:
        assert cand.is_pareto_optimal is True

    # Best candidate chosen from global Pareto frontier
    assert campaign.best_candidate is not None
    assert campaign.best_candidate in campaign.pareto_optimal_candidates
    max_score = max(c.performance_score for c in campaign.cell_results)
    assert campaign.best_candidate.performance_score == max_score

    # 7. Campaign history tracking
    assert len(campaign.history) == 2
    assert campaign.history[0]["iteration_round"] == 0
    assert campaign.history[0]["new_samples"] == 3
    assert campaign.history[1]["iteration_round"] == 1
    assert campaign.history[1]["new_samples"] == 2

    # 8. Disk artifacts for both rounds
    assert (output_dir / "campaign_summary.json").exists()
    assert (output_dir / "doe_plan.json").exists()
    assert (output_dir / "dispensing_schedule.json").exists()
    assert (output_dir / "doe_plan_round_1.json").exists()
    assert (output_dir / "dispensing_schedule_round_1.json").exists()



@pytest.mark.slow
def test_main_cli_closed_loop_campaign_execution(tmp_path):
    """
    Verify top-level CLI execution for closed-loop active learning with --iterations 2:
    python main.py run-pipeline --from-extraction samples/test_extraction.json
                                --target-salt "Zn(OTf)2"
                                --samples 3
                                --iterations 2
                                --samples-per-iteration 2
                                --use-benchmark
                                --output-dir <tmp_path>
    """
    output_dir = tmp_path / "cli_closed_loop"
    cmd = [
        sys.executable,
        "main.py",
        "run-pipeline",
        "--from-extraction",
        "samples/test_extraction.json",
        "--target-salt",
        "Zn(OTf)2",
        "--samples",
        "3",
        "--iterations",
        "2",
        "--samples-per-iteration",
        "2",
        "--use-benchmark",
        "--output-dir",
        str(output_dir),
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"CLI closed-loop failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    summary_file = output_dir / "campaign_summary.json"
    assert summary_file.exists()
    with open(summary_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["target_salt"] == "Zn(OTf)2"
    assert data["total_iterations"] == 2
    assert len(data["cell_results"]) == 5
    assert len(data["history"]) == 2
    assert data["best_candidate"] is not None
    assert (output_dir / "doe_plan_round_1.json").exists()
    assert (output_dir / "dispensing_schedule_round_1.json").exists()


# ==============================================================================
# 6. Stage 3 Micro-Task T9 Regression Tests (A1-01, A1-03, A1-04..A1-07, A1-10, A1-13, A2-07, Wet-Lab Ask/Tell)
# ==============================================================================

def test_t9_a1_01_stationary_oracle_and_progress_callback(tmp_path):
    """Verify stationary SyntheticElectrolyteOracle wiring and real progress_callback streaming (A1-01)."""
    from optimization.synthetic_oracle import SyntheticElectrolyteOracle

    events = []

    def _on_progress(round_idx, total_rounds, event_dict):
        events.append((round_idx, total_rounds, event_dict))

    orchestrator = MAPOrchestrator(output_dir=tmp_path / "oracle_prog")
    campaign = orchestrator.run_closed_loop_campaign(
        from_extraction="samples/test_extraction.json",
        target_salt="Zn(OTf)2",
        initial_samples=3,
        max_iterations=2,
        samples_per_iteration=2,
        use_benchmark=True,
        no_html=True,
        seed=42,
        progress_callback=_on_progress,
    )

    # All benchmark cells must be explicitly tagged synthetic_oracle
    assert all(c.data_origin == "synthetic_oracle" for c in campaign.cell_results)
    assert all(o.data_origin == "synthetic_oracle" for o in campaign.observations)

    # Verify stationarity: independent oracle with same Round 0 constraints & seed evaluates
    # Round 1 coordinates identically to Round 0 (zero batch-max leakage or round drift)
    oracle = SyntheticElectrolyteOracle.from_constraints(
        constraints=campaign.constraints,
        solubility_limit_mM=campaign.formulation_plans[0].anchor.solubility_limit_mM,
        protocol_max_hours=campaign.metadata["oracle_protocol_max_hours"],
        seed=campaign.metadata["oracle_seed"],
    )
    r1_cell = campaign.cell_results[-1]
    ev_a = oracle.evaluate(r1_cell.additive_conc_mM, r1_cell.salt_conc_M, r1_cell.temperature_C)
    ev_b = oracle.evaluate(r1_cell.additive_conc_mM, r1_cell.salt_conc_M, r1_cell.temperature_C)
    assert ev_a == ev_b
    # Oracle evaluation agrees with Phase 3 analyzed cell status & viability
    r1_obs = campaign.observations[-1]
    assert r1_obs.is_viable == ev_a.is_viable

    # Verify real streaming progress events across both rounds
    phases = [ev["phase"] for _, _, ev in events]
    assert "discovery" in phases
    assert "formulation" in phases
    assert "bo_propose" in phases
    assert "evaluation" in phases
    assert "round_complete" in phases
    assert phases[-1] == "campaign_complete"
    assert all(tot == 2 and 0 <= r < tot for r, tot, _ in events)
    assert any(r == 0 for r, _, _ in events)
    assert any(r == 1 for r, _, _ in events)


def test_t9_a1_04_adaptive_locked_stocks_zero_oversaturated_warnings(tmp_path):
    """Verify locked Round 0 stocks in FormulationConstraints eliminate OversaturatedFormulationWarning."""
    import warnings
    from core.exceptions import OversaturatedFormulationWarning
    from core.formulation_utils import is_point_feasible

    orchestrator = MAPOrchestrator(output_dir=tmp_path / "locked_stocks")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        campaign = orchestrator.run_closed_loop_campaign(
            additive_name="D-Sorbitol",
            published_conc_mM=15.0,
            smiles="O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO",
            parent_electrolyte="2 M ZnSO4",
            target_salt="Zn(OTf)2",
            initial_samples=4,
            max_iterations=3,
            samples_per_iteration=3,
            additive_stock_conc_mM=100.0,
            salt_stock_conc_M=3.0,
            total_volume_uL=2000.0,
            use_benchmark=True,
            no_html=True,
            seed=42,
        )

    oversat = [w for w in caught if issubclass(w.category, OversaturatedFormulationWarning)]
    assert len(oversat) == 0, f"Unexpected OversaturatedFormulationWarning: {[str(w.message) for w in oversat]}"

    assert campaign.constraints is not None
    assert campaign.constraints.additive_stock_conc_mM == pytest.approx(100.0)
    assert campaign.constraints.salt_stock_conc_M == pytest.approx(3.0)

    # Every Round 1+ vial must be physically feasible with conserved volume and >= 5 uL pipette floor
    r1_plus_vials = campaign.dispensing_schedule.vials[4:]
    assert len(r1_plus_vials) == 6
    for v in r1_plus_vials:
        assert v.is_feasible is True
        assert is_point_feasible(v.additive_conc_mM, v.salt_conc_M, campaign.constraints)
        assert v.additive_stock_uL + v.salt_stock_uL + v.water_uL == pytest.approx(2000.0, abs=0.5)
        assert v.water_uL == 0.0 or v.water_uL >= 5.0 - 1e-6


def test_t9_wetlab_ask_tell_and_campaign_snapshot_roundtrip(tmp_path):
    """Verify decoupled suggest_next_batch (Ask) & slim snapshot export/import for multi-week wet-lab sessions."""
    from models import BODiagnostics, FormulationConstraints, OptimizationObservation, WetLabCampaignSnapshot

    orchestrator = MAPOrchestrator(output_dir=tmp_path / "wetlab_ask_tell")
    plan0, sched0 = orchestrator.run_formulation(
        extraction={
            "name": "D-Sorbitol",
            "smiles": "O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO",
            "published_concentration": 15.0,
            "published_unit": "mM",
            "parent_electrolyte": "2 M ZnSO4",
        },
        target_salt="Zn(OTf)2",
        method="lhs",
        num_samples=4,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=3.0,
        seed=42,
    )

    constraints = FormulationConstraints.from_anchor(
        anchor=plan0.anchor,
        salt_range=tuple(plan0.target_salt_molarity_range),
        additive_stock_conc_mM=sched0.additive_stock_conc_mM,
        salt_stock_conc_M=sched0.salt_stock_conc_M,
        total_volume_uL=sched0.total_volume_per_vial_uL,
    )

    # Simulate wet-lab observations returned days later (including Cycle-1 short + censored survivor)
    obs_list = [
        OptimizationObservation(
            sample_id=pt.sample_id,
            vial_id=sched0.vials[i].vial_id,
            iteration_round=0,
            additive_conc_mM=pt.additive_conc_mM,
            salt_conc_M=pt.salt_conc_M,
            objectives={
                "active_lifespan_hours": [0.0, 95.0, 140.0, 180.0][i],
                "mean_overpotential_mv": [None, 32.0, 26.0, 29.0][i],
            },
            performance_score=[0.0, 57.9, 92.1, 113.9][i],
            status=["shorted", "viable", "viable", "censored"][i],
            failure_mode=["dendritic_short", "dendritic_short", "dendritic_short", "none"][i],
            is_viable=[False, True, True, True][i],
            is_censored=[False, False, False, True][i],
            censor_bound_hours=[None, None, None, 180.0][i],
            data_origin="wet_lab",
        )
        for i, pt in enumerate(plan0.formulations)
    ]

    # Ask step: propose Round 1 without forcing Phase 3 cycling
    plan1, sched1, diag1 = orchestrator.suggest_next_batch(
        anchor=plan0.anchor,
        observations=obs_list,
        constraints=constraints,
        batch_size=3,
        al_strategy="balanced",
        existing_vials=sched0.vials,
        seed=99,
    )

    assert isinstance(plan1, DoEPlan)
    assert isinstance(sched1, DispensingSchedule)
    assert isinstance(diag1, BODiagnostics)
    assert plan1.iteration_round == 1
    assert len(plan1.formulations) == 3
    assert [pt.sample_id for pt in plan1.formulations] == ["S05", "S06", "S07"]
    # No coordinate collisions with Round 0 vials (A1..A4 -> A5, A6, B1)
    assert set(v.vial_id for v in sched0.vials).isdisjoint(v.vial_id for v in sched1.vials)
    assert not (tmp_path / "wetlab_ask_tell" / "cycler_data").exists()

    # Export portable slim JSON snapshot and verify zero raw time-series keys
    snap_path = tmp_path / "wetlab_ask_tell" / "session_week1.json"
    snap_dict = orchestrator.export_campaign_snapshot(
        filepath=snap_path,
        anchor=plan0.anchor,
        observations=obs_list,
        constraints=constraints,
        round_plans=[plan0, plan1],
        round_schedules=[sched0, sched1],
        al_strategy="balanced",
    )
    assert snap_path.exists()
    raw_text = snap_path.read_text(encoding="utf-8")
    assert "processed_data" not in raw_text
    assert "voltage_v" not in raw_text
    assert len(raw_text) < 50_000
    assert snap_dict["snapshot_type"] == "map_wetlab_campaign_snapshot"

    # Import snapshot from file AND raw JSON string, then immediately ask for Round 2
    snap_loaded = orchestrator.import_campaign_snapshot(snap_path)
    snap_from_str = orchestrator.import_campaign_snapshot(raw_text)
    assert isinstance(snap_loaded, WetLabCampaignSnapshot)
    assert snap_loaded.campaign_id == snap_from_str.campaign_id
    assert len(snap_loaded.observations) == 4
    assert len(snap_loaded.round_plans) == 2
    assert len(snap_loaded.existing_vials) == 7

    plan2, sched2, diag2 = orchestrator.suggest_next_batch(
        anchor=snap_loaded.anchor,
        observations=snap_loaded.observations,
        constraints=snap_loaded.constraints,
        batch_size=2,
        al_strategy=snap_loaded.al_strategy,
        existing_vials=snap_loaded.existing_vials,
        iteration_round=2,
        seed=123,
    )
    assert [pt.sample_id for pt in plan2.formulations] == ["S08", "S09"]
    assert set(v.vial_id for v in snap_loaded.existing_vials).isdisjoint(v.vial_id for v in sched2.vials)
    assert len(diag2.candidates) == 2


def test_t9_a1_03_mw_aware_unit_conversion_and_a2_07_cli_unification(tmp_path, capsys):
    """Verify MW-aware conversion across all 4 input types (A1-03) and unified main.py handle_formulation (A2-07)."""
    import main as main_cli

    orchestrator = MAPOrchestrator(output_dir=tmp_path)
    sorbitol_smi = "O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO"  # MW = 182.17 g/mol

    # 1. dict input with 0.05 M -> 50.0 mM (fixes 1,000x corruption)
    plan_m, _ = orchestrator.run_formulation(
        extraction={
            "name": "D-Sorbitol",
            "smiles": sorbitol_smi,
            "optimal_concentration": {"value": 0.05, "unit": "M"},
            "battery_context": {"baseline_electrolyte": "2 M ZnSO4"},
        },
        target_salt="ZnSO4",
        num_samples=3,
    )
    assert plan_m.anchor.published_concentration == pytest.approx(50.0, abs=0.05)
    assert plan_m.anchor.published_unit == "mM"
    assert plan_m.anchor.unit_conversion_warning is None

    # 2. ExtractedAdditive with g/L & SMILES (no MW field) -> computes MW from SMILES -> ~10.0 mM
    ext_add = ExtractedAdditive(
        name="D-Sorbitol",
        smiles=sorbitol_smi,
        optimal_concentration=Concentration(value=1.8217, unit="g/L", raw_text="1.8217 g/L"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )
    plan_gl, _ = orchestrator.run_formulation(extraction=ext_add, target_salt="ZnSO4", num_samples=3)
    assert plan_gl.anchor.published_concentration == pytest.approx(10.0, abs=0.05)
    assert plan_gl.anchor.unit_conversion_warning is None

    # 3. Unconvertible wt% / vol% flagged instead of silently coerced to mM
    ext_wt = ExtractedAdditive(
        name="D-Sorbitol",
        smiles=sorbitol_smi,
        optimal_concentration=Concentration(value=1.0, unit="wt%", raw_text="1.0 wt%"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )
    plan_wt, _ = orchestrator.run_formulation(extraction=ext_wt, target_salt="ZnSO4", num_samples=3)
    assert plan_wt.anchor.unit_conversion_warning is not None
    assert plan_wt.anchor.published_unit == "wt%"
    assert plan_wt.anchor.published_concentration == pytest.approx(1.0)
    assert plan_wt.anchor.shifted_anchor_conc == pytest.approx(15.0)
    assert "[UNIT WARNING:" in plan_wt.anchor.electrolyte_adjustment_rationale

    # 4. ExtractionResult with empty additives falls back to candidate_molecules and honors reported_concentration
    cand_only = CandidateMolecule(
        name="D-Sorbitol",
        smiles=sorbitol_smi,
        similarity_score=1.0,
        molecular_weight=182.17,
        logp=-3.59,
        tpsa=121.38,
        hbd=6,
        hba=6,
        rotatable_bonds=5,
        rationale="Candidate fallback test",
        parent_baseline_electrolyte="1 M Zn(ClO4)2",
        reported_concentration=500.0,
        reported_concentration_unit="uM",
    )
    ext_cand_only = ExtractionResult(
        paper_metadata=PaperMetadata(paper_id="p_cand", title="Candidate-Only Test"),
        additives=[],
        candidate_molecules=[cand_only],
        extraction_summary="Candidate only",
        source_type="text",
    )
    plan_cand, _ = orchestrator.run_formulation(extraction=ext_cand_only, target_salt="Zn(ClO4)2", num_samples=3)
    assert plan_cand.anchor.published_concentration == pytest.approx(0.5, abs=0.01)
    assert plan_cand.anchor.parent_salt == "Zn(ClO4)2"

    # 5. Unified main.py handle_formulation converts 0.05 M JSON cleanly & respects override precedence
    ext_json = tmp_path / "molar_extraction.json"
    ext_molar = ExtractionResult(
        paper_metadata=PaperMetadata(paper_id="p_molar", title="Molar Unit Test"),
        additives=[
            ExtractedAdditive(
                name="D-Sorbitol",
                smiles=sorbitol_smi,
                optimal_concentration=Concentration(value=0.05, unit="M", raw_text="0.05 M"),
                battery_context=ZincIonBatteryContext(baseline_electrolyte="1 M Zn(ClO4)2"),
            )
        ],
        candidate_molecules=[],
        extraction_summary="Molar test",
        source_type="text",
    )
    ext_json.write_text(ext_molar.model_dump_json(indent=2), encoding="utf-8")

    out_sched = tmp_path / "cli_form_sched.json"
    rc = main_cli.main([
        "run-formulation",
        "--from-extraction", str(ext_json),
        "--target-salt", "ZnSO4",
        "--samples", "4",
        "--output", str(out_sched),
        "--json",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    sched_data = json.loads(captured.out)
    assert out_sched.exists()
    assert len(sched_data["vials"]) == 4
    # 50 mM shifted from Zn(ClO4)2 (0.9) to ZnSO4 (1.0) -> ~55.56 mM anchor, so formulations are well above 0.05 mM
    assert max(v["additive_conc_mM"] for v in sched_data["vials"]) > 10.0


def test_t9_a1_05_pareto_gate_identity_sanitization_and_parameterized_analysis(tmp_path):
    """Verify Pareto viability gate, c1 is c2 identity, NaN/None/negative sanitization, and technique/area params."""
    from map_orchestrator import compute_cell_performance_score
    from models import (
        ActiveCyclingMetrics,
        ElectrochemicalTechnique,
        ElectrodeGeometry,
        NormalizedElectrochemicalData,
        SymmetricCellAnalysis,
        TotalTestSummary,
    )

    def _make_symm_report(sample_id, active_h, overpot_mv, *, active_cycles=50, failure_mode="none", failure_cycle=None, short=False):
        act = ActiveCyclingMetrics.model_construct(
            active_lifespan_hours=active_h,
            mean_overpotential_mv=overpot_mv,
            mean_hysteresis_mv=overpot_mv * 2.0 if isinstance(overpot_mv, (int, float)) and np.isfinite(overpot_mv) and overpot_mv >= 0 else None,
            active_cycles=active_cycles,
            data_points=100,
        )
        tot = TotalTestSummary(
            nominal_duration_hours=max(active_h or 0.0, 10.0) if (active_h is not None and np.isfinite(active_h)) else 10.0,
            total_data_points=100,
            failure_mode=failure_mode,
            failure_cycle=failure_cycle,
            short_circuit_detected=short,
        )
        symm = SymmetricCellAnalysis.model_construct(
            technique="galvanostatic_symmetric",
            total_cycles=max(active_cycles, 1),
            total_lifespan_hours=10.0 if (active_h is None or not np.isfinite(active_h)) else max(active_h, 0.0),
            mean_overpotential_mv=30.0 if (overpot_mv is None or not np.isfinite(overpot_mv) or overpot_mv < 0) else overpot_mv,
            mean_hysteresis_mv=60.0,
            short_circuit_detected=short,
            soft_short_detected=False,
            failure_cycle=failure_cycle,
            failure_time_hours=active_h if (short and active_h is not None and np.isfinite(active_h)) else None,
            failure_mode=failure_mode,
            cycle_metrics=[],
            active_cycling_metrics=act,
            total_test_summary=tot,
        )
        return ElectrochemicalAnalysisReport(
            sample_id=sample_id,
            file_source=f"{sample_id}.csv",
            technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
            geometry=ElectrodeGeometry(area_cm2=1.13097),
            processed_data=NormalizedElectrochemicalData(),
            symmetric_cell=symm,
            active_cycling_metrics=act,
            total_test_summary=tot,
        )

    class _NoEqCell(FormulatedCellResult):
        def __eq__(self, other):  # pragma: no cover - must never be invoked by compute_pareto_frontier
            raise AssertionError("compute_pareto_frontier must use identity 'c1 is c2', never deep '=='!")

    # Cycle-1 dead short with ultra-low 1.5 mV ohmic flatline must NEVER enter Pareto frontier
    rep_dead = _make_symm_report("S_DEAD", 0.5, 1.5, active_cycles=0, failure_mode="dendritic_short", failure_cycle=1, short=True)
    rep_none = _make_symm_report("S_NONE", 80.0, None, active_cycles=40)
    rep_nan = _make_symm_report("S_NAN", float("nan"), 20.0, active_cycles=40)
    rep_neg = _make_symm_report("S_NEG", 80.0, -50.0, active_cycles=40)
    rep_good_a = _make_symm_report("S_A", 120.0, 35.0, active_cycles=60)
    rep_good_b = _make_symm_report("S_B", 90.0, 20.0, active_cycles=45)
    rep_dom = _make_symm_report("S_DOM", 80.0, 40.0, active_cycles=40)

    # Centralized scoring handles negative overpotential (-50 mV -> no ZeroDivisionError) & dead shorts (=0.0)
    assert compute_cell_performance_score(rep_dead) == 0.0
    assert compute_cell_performance_score(rep_none) == 0.0
    assert compute_cell_performance_score(rep_nan) == 0.0
    assert compute_cell_performance_score(rep_neg) == pytest.approx(80.0)

    cells = [
        _NoEqCell(sample_id="S_DEAD", vial_id="A1", additive_conc_mM=1.0, salt_conc_M=1.0, analysis_report=rep_dead, performance_score=0.0, status="completed"),
        _NoEqCell(sample_id="S_NONE", vial_id="A2", additive_conc_mM=2.0, salt_conc_M=1.0, analysis_report=rep_none, performance_score=0.0, status="completed"),
        _NoEqCell(sample_id="S_NAN", vial_id="A3", additive_conc_mM=3.0, salt_conc_M=1.0, analysis_report=rep_nan, performance_score=0.0, status="completed"),
        _NoEqCell(sample_id="S_NEG", vial_id="A4", additive_conc_mM=4.0, salt_conc_M=1.0, analysis_report=rep_neg, performance_score=80.0, status="completed"),
        _NoEqCell(sample_id="S_A", vial_id="A5", additive_conc_mM=5.0, salt_conc_M=1.0, analysis_report=rep_good_a, performance_score=compute_cell_performance_score(rep_good_a), status="completed"),
        _NoEqCell(sample_id="S_B", vial_id="A6", additive_conc_mM=6.0, salt_conc_M=1.0, analysis_report=rep_good_b, performance_score=compute_cell_performance_score(rep_good_b), status="completed"),
        _NoEqCell(sample_id="S_DOM", vial_id="B1", additive_conc_mM=7.0, salt_conc_M=1.0, analysis_report=rep_dom, performance_score=compute_cell_performance_score(rep_dom), status="completed"),
    ]

    orchestrator = MAPOrchestrator(output_dir=tmp_path)
    pareto, best = orchestrator.compute_pareto_frontier(cells)

    pareto_ids = {c.sample_id for c in pareto}
    assert pareto_ids == {"S_A", "S_B"}
    assert best is not None and best.sample_id == "S_A"
    assert cells[0].is_pareto_optimal is False

    # All-dead campaign returns ([], None) rather than crowning a dead short
    dead_pareto, dead_best = orchestrator.compute_pareto_frontier([cells[0], cells[1]])
    assert dead_pareto == []
    assert dead_best is None

    # Parameterized technique & area_cm2 propagate cleanly through run_full_campaign
    camp_param = orchestrator.run_full_campaign(
        from_extraction="samples/test_extraction.json",
        target_salt="Zn(OTf)2",
        num_samples=2,
        use_benchmark=True,
        technique="auto",
        area_cm2=2.25,
        no_html=True,
        output_dir=tmp_path / "param_camp",
        seed=42,
    )
    for cell in camp_param.cell_results:
        assert cell.analysis_report is not None
        assert cell.analysis_report.geometry.area_cm2 == pytest.approx(2.25)


def test_t9_a1_06_round_history_merged_warnings_and_slim_json_deduplication(tmp_path):
    """Verify per-round history preservation, merged warnings, and 1x time-series JSON serialization (A1-06)."""
    orchestrator = MAPOrchestrator(output_dir=tmp_path / "slim_json")
    campaign = orchestrator.run_closed_loop_campaign(
        additive_name="Thiourea",
        published_conc_mM=10.0,
        smiles="NC(=S)N",
        parent_electrolyte="2 M ZnSO4",
        target_salt="5 M ZnCl2",  # triggers high-viscosity warning across rounds
        initial_samples=3,
        max_iterations=2,
        samples_per_iteration=2,
        use_benchmark=True,
        no_html=True,
        seed=42,
    )

    # Round 0 + Round 1 plans & schedules are both preserved independently
    assert len(campaign.formulation_plans) == 2
    assert campaign.formulation_plans[0].method == "lhs"
    assert campaign.formulation_plans[1].method == "bayesian"
    assert len(campaign.dispensing_schedules) == 2
    assert len(campaign.dispensing_schedules[0].vials) == 3
    assert len(campaign.dispensing_schedules[1].vials) == 2
    assert len(campaign.dispensing_schedule.vials) == 5
    assert campaign.dispensing_schedule.iteration_round == 1
    assert len(campaign.dispensing_schedule.warnings) >= 1

    # Verify 1x time-series JSON serialization (no 3-4x duplication in pareto/best/prior_observations)
    summary_text = (tmp_path / "slim_json" / "campaign_summary.json").read_text(encoding="utf-8")
    summary_data = json.loads(summary_text)
    assert summary_text.count('"processed_data"') == len(campaign.cell_results)
    assert "analysis_report" not in (summary_data["best_candidate"] or {})
    assert all("analysis_report" not in pc for pc in summary_data["pareto_optimal_candidates"])
    assert all("analysis_report" not in po for po in summary_data["formulation_plan"]["prior_observations"])
    assert summary_data["best_sample_id"] == campaign.best_candidate.sample_id
    assert summary_data["pareto_sample_ids"] == [c.sample_id for c in campaign.pareto_optimal_candidates]

    # Reload from JSON and verify canonical object relinking (zero disconnected copies)
    reloaded = CampaignResult.model_validate_json(summary_text)
    assert reloaded.best_candidate is not None
    assert reloaded.best_candidate.analysis_report is not None
    assert any(reloaded.best_candidate is c for c in reloaded.cell_results)
    assert all(any(pc is c for c in reloaded.cell_results) for pc in reloaded.pareto_optimal_candidates)
    assert len(reloaded.formulation_plans) == 2
    assert len(reloaded.dispensing_schedules) == 2


def test_t9_a1_07_cycler_file_matching_boundaries_and_data_origin(tmp_path):
    """Verify boundary-delimited deterministic matching, no file duplication, and no silent synthetic mixing (A1-07)."""
    from map_orchestrator import _resolve_cycler_file_for_vial, _token_matches_stem

    # Boundary-delimited token matching: S1 never matches S10, A1 never matches A10
    assert _token_matches_stem("S1", "S1_cycling") is True
    assert _token_matches_stem("S1", "S10_cycling") is False
    assert _token_matches_stem("A1", "cell_A1_test") is True
    assert _token_matches_stem("A1", "cell_A10_test") is False

    # Prepare directory mixing real CSVs with non-cycler artifacts & potential prefix traps
    data_dir = tmp_path / "exp_dir"
    data_dir.mkdir()
    (data_dir / "S01_A1.json").write_text("{}", encoding="utf-8")
    (data_dir / "S01_A1.html").write_text("<html></html>", encoding="utf-8")
    csv_s10 = create_benchmark_cycler_file(data_dir / "S10_A10_data.csv", duration_hours=20.0, short_at_hour=12.0)
    csv_s01 = create_benchmark_cycler_file(data_dir / "S01_real.csv", duration_hours=30.0, short_at_hour=20.0)
    csv_a2 = create_benchmark_cycler_file(data_dir / "cell_A2_real.csv", duration_hours=24.0, short_at_hour=16.0)

    orchestrator = MAPOrchestrator(output_dir=tmp_path / "exp_out")

    # Combining cycler_data with use_benchmark=True must raise ValueError (never silently mix)
    with pytest.raises(ValueError, match="Cannot combine real experimental"):
        orchestrator.run_full_campaign(
            from_extraction="samples/test_extraction.json",
            target_salt="Zn(OTf)2",
            num_samples=3,
            cycler_data=data_dir,
            use_benchmark=True,
            no_html=True,
        )

    # Passing a generic single file across a 3-vial batch must raise ValueError instead of duplicating
    generic_csv = create_benchmark_cycler_file(tmp_path / "generic_run.csv", duration_hours=20.0, short_at_hour=10.0)
    with pytest.raises(ValueError, match="Cannot assign single cycler file"):
        orchestrator.run_full_campaign(
            from_extraction="samples/test_extraction.json",
            target_salt="Zn(OTf)2",
            num_samples=3,
            cycler_data=generic_csv,
            use_benchmark=False,
            no_html=True,
        )

    # Directory run: S01 matches S01_real.csv, S02 (vial A2) matches cell_A2_real.csv, S03 remains pending
    campaign = orchestrator.run_full_campaign(
        from_extraction="samples/test_extraction.json",
        target_salt="Zn(OTf)2",
        num_samples=3,
        cycler_data=data_dir,
        use_benchmark=False,
        no_html=True,
    )
    by_sid = {c.sample_id: c for c in campaign.cell_results}
    assert by_sid["S01"].status == "completed"
    assert by_sid["S01"].data_origin == "experimental_file"
    assert by_sid["S01"].metadata["source_filename"] == csv_s01.name
    assert by_sid["S01"].metadata.get("source_sha256")
    assert by_sid["S02"].status == "completed"
    assert by_sid["S02"].data_origin == "experimental_file"
    assert by_sid["S02"].metadata["source_filename"] == csv_a2.name
    assert by_sid["S03"].status == "pending_cycling"
    assert by_sid["S03"].data_origin == "pending"

    # One file is never assigned twice even if another vial shares an overlapping token
    claimed = set()
    m1 = _resolve_cycler_file_for_vial(data_dir, "S10", "A10", claimed, batch_size=2)
    m2 = _resolve_cycler_file_for_vial(data_dir, "S10", "A10", claimed, batch_size=2)
    assert m1 == csv_s10
    assert m2 is None


def test_t9_a1_10_run_discovery_iterates_all_papers_and_computes_real_rdkit_descriptors(tmp_path, monkeypatch):
    """Verify run_discovery iterates through papers[:limit] and computes real RDKit descriptors on fallback (A1-10)."""
    from discovery.literature_engine import LiteratureDiscoveryEngine

    orchestrator = MAPOrchestrator(output_dir=tmp_path)

    # 1. Iterates past empty papers[0] and failing papers[1] to extract from papers[2]
    fake_papers = [
        PaperMetadata(paper_id="p0", title="Empty paper", abstract="No additive info"),
        PaperMetadata(paper_id="p1", title="Broken paper", abstract="Triggers error"),
        PaperMetadata(paper_id="p2", title="Good paper", abstract="20 mM Urea in 2 M ZnSO4"),
    ]
    seen_ids = []

    def _fake_search(self, query, limit=5):
        return fake_papers[:limit]

    def _fake_process(self, paper_metadata, text):
        seen_ids.append(paper_metadata.paper_id)
        if paper_metadata.paper_id == "p0":
            return ExtractionResult(
                paper_metadata=paper_metadata,
                additives=[],
                candidate_molecules=[],
                extraction_summary="Empty",
                source_type="text",
            )
        if paper_metadata.paper_id == "p1":
            raise RuntimeError("Transient extraction error")
        return ExtractionResult(
            paper_metadata=paper_metadata,
            additives=[
                ExtractedAdditive(
                    name="Urea",
                    smiles="C(=O)(N)N",
                    optimal_concentration=Concentration(value=20.0, unit="mM"),
                )
            ],
            candidate_molecules=[],
            extraction_summary="Extracted Urea",
            source_type="text",
        )

    monkeypatch.setattr(LiteratureDiscoveryEngine, "search_literature", _fake_search)
    monkeypatch.setattr(LiteratureDiscoveryEngine, "process_paper_text", _fake_process)

    res_iter = orchestrator.run_discovery(query="urea", limit=5)
    assert seen_ids == ["p0", "p1", "p2"]
    assert res_iter.paper_metadata.paper_id == "p2"
    assert res_iter.additives[0].name == "Urea"

    # 2. Curated fallback computes real RDKit descriptors + gated ESOL (never fake MW=180.0 / LogP=-1.5)
    monkeypatch.setattr(LiteratureDiscoveryEngine, "search_literature", lambda self, query, limit=5: [])

    res_urea = orchestrator.run_discovery(query="urea")
    assert res_urea.data_origin == "curated_fallback"
    assert res_urea.additives[0].confidence_score == pytest.approx(0.35)
    assert res_urea.additives[0].extraction_method == "curated_fallback"
    assert res_urea.additives[0].evidence_verified is False
    urea_cand = next(c for c in res_urea.candidate_molecules if c.name == "Urea")
    assert urea_cand.molecular_weight == pytest.approx(60.06, abs=0.2)
    assert urea_cand.molecular_weight != 180.0
    assert urea_cand.rotatable_bonds == 0

    res_treh = orchestrator.run_discovery(query="trehalose")
    treh_cand = next(c for c in res_treh.candidate_molecules if c.name == "Trehalose")
    assert treh_cand.molecular_weight == pytest.approx(342.30, abs=0.5)
    assert treh_cand.hbd == 8

    # Ionic salt Sodium citrate must have gated logs=None (outside Delaney ESOL domain)
    res_cit = orchestrator.run_discovery(query="sodium citrate")
    cit_cand = next(c for c in res_cit.candidate_molecules if c.name == "Sodium citrate")
    assert cit_cand.molecular_weight == pytest.approx(258.07, abs=0.5)
    assert cit_cand.logs is None


def test_t9_a1_13_parent_electrolyte_override_and_slugified_campaign_id(tmp_path):
    """Verify parent_electrolyte Optional[str]=None override semantics and slugified campaign_id (A1-13)."""
    import re

    ext_path = tmp_path / "clo4_extraction.json"
    ext = ExtractionResult(
        paper_metadata=PaperMetadata(paper_id="p_clo4", title="Perchlorate Baseline Study"),
        additives=[
            ExtractedAdditive(
                name="D-Sorbitol",
                smiles="O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO",
                optimal_concentration=Concentration(value=10.0, unit="mM"),
                battery_context=ZincIonBatteryContext(baseline_electrolyte="1 M Zn(ClO4)2"),
            )
        ],
        candidate_molecules=[],
        extraction_summary="Perchlorate study",
        source_type="text",
    )
    ext_path.write_text(ext.model_dump_json(indent=2), encoding="utf-8")

    orchestrator = MAPOrchestrator(output_dir=tmp_path)

    # Passing published_conc_mM without parent_electrolyte must NOT clobber extracted 1 M Zn(ClO4)2
    camp_preserve = orchestrator.run_full_campaign(
        from_extraction=ext_path,
        published_conc_mM=25.0,
        target_salt="Zn(OTf)2",
        num_samples=2,
        use_benchmark=False,
        output_dir=tmp_path / "camp_preserve",
    )
    assert camp_preserve.formulation_plan.anchor.parent_electrolyte == "1 M Zn(ClO4)2"
    assert camp_preserve.formulation_plan.anchor.parent_salt == "Zn(ClO4)2"
    assert camp_preserve.formulation_plan.anchor.published_concentration == pytest.approx(25.0)

    # Passing ONLY parent_electrolyte without additive_name/published_conc_mM must NOT be ignored
    camp_override = orchestrator.run_full_campaign(
        from_extraction=ext_path,
        parent_electrolyte="5 M ZnCl2",
        target_salt="5 M Zn(OTf)2 / H2O",
        num_samples=2,
        use_benchmark=False,
        output_dir=tmp_path / "camp_override",
    )
    assert camp_override.formulation_plan.anchor.parent_electrolyte == "5 M ZnCl2"
    assert camp_override.formulation_plan.anchor.parent_salt == "ZnCl2"

    # campaign_id must be cleanly slugified (no spaces, parentheses, or slashes)
    assert re.match(r"^CAMP_[A-Za-z0-9_-]+_[0-9a-f]{6}$", camp_override.campaign_id), camp_override.campaign_id
    assert "(" not in camp_override.campaign_id
    assert "/" not in camp_override.campaign_id
    assert " " not in camp_override.campaign_id


# ==============================================================================
# 7. Stage 3 Micro-Task T14 Comprehensive End-to-End Coverage
#    (CCD + Sobol + 3-Round Constrained BO, All 6 Techniques, Cycle-1 None Shorts,
#     Right-Censored Survivors, Multi-Round Wet-Lab Ask/Tell Snapshot Round-Trips)
# ==============================================================================

@pytest.mark.slow
@pytest.mark.parametrize(
    "doe_method,al_strategy",
    [
        ("ccd", "exploration"),
        ("sobol", "balanced"),
        ("sobol", "refine"),
    ],
)
def test_t14_ccd_and_sobol_3round_constrained_bo_zero_oversaturated_warnings(
    tmp_path, doe_method, al_strategy
):
    """
    Verify CCD + Sobol initial designs feeding into a 3-round constrained BO closed loop
    across exploration/balanced/refine strategies with locked stocks & 5.0 uL floor:
    - Zero OversaturatedFormulationWarning warnings.
    - All Round 0/1/2 vials physically feasible with conserved volume & >= 5.0 uL floor.
    - Non-colliding OT-2 coordinates across all 3 rounds and BO diagnostics recorded on R1 & R2.
    """
    import warnings
    from core.exceptions import OversaturatedFormulationWarning
    from core.formulation_utils import is_point_feasible
    from tests.fixtures.synthetic_literature import make_synthetic_extraction

    ext_file = tmp_path / f"syn_{doe_method}_{al_strategy}.json"
    ext_file.write_text(make_synthetic_extraction().model_dump_json(indent=2), encoding="utf-8")

    orchestrator = MAPOrchestrator(output_dir=tmp_path / f"bo3_{doe_method}_{al_strategy}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        campaign = orchestrator.run_closed_loop_campaign(
            from_extraction=ext_file,
            target_salt="Zn(OTf)2",
            doe_method=doe_method,
            initial_samples=4,
            max_iterations=3,
            samples_per_iteration=3,
            al_strategy=al_strategy,
            additive_stock_conc_mM=100.0,
            salt_stock_conc_M=3.0,
            total_volume_uL=2000.0,
            enforce_stock_balance=True,
            enforce_min_pipette=True,
            use_benchmark=True,
            no_html=True,
            seed=42,
        )

    oversat = [w for w in caught if issubclass(w.category, OversaturatedFormulationWarning)]
    assert len(oversat) == 0, f"Unexpected OversaturatedFormulationWarning: {[str(w.message) for w in oversat]}"

    assert campaign.total_iterations == 3
    assert len(campaign.formulation_plans) == 3
    assert len(campaign.dispensing_schedules) == 3
    assert campaign.formulation_plans[0].method == doe_method
    assert campaign.formulation_plans[1].method == "bayesian"
    assert campaign.formulation_plans[2].method == "bayesian"
    assert "bo_diagnostics" in (campaign.formulation_plans[1].metadata or {})
    assert "bo_diagnostics" in (campaign.formulation_plans[2].metadata or {})

    # Zero coordinate collisions across all 3 rounds
    all_vials = campaign.dispensing_schedule.vials
    vial_ids = [v.vial_id for v in all_vials]
    assert len(vial_ids) == len(set(vial_ids))
    assert len(all_vials) == len(campaign.cell_results)

    # Every BO-proposed vial (Rounds 1 & 2) obeys locked-stock & 5.0 uL feasibility
    r0_count = len(campaign.formulation_plans[0].formulations)
    for v in all_vials[r0_count:]:
        assert v.is_feasible is True
        assert is_point_feasible(v.additive_conc_mM, v.salt_conc_M, campaign.constraints)
        assert v.additive_stock_uL + v.salt_stock_uL + v.water_uL == pytest.approx(2000.0, abs=0.5)
        for vol in (v.additive_stock_uL, v.salt_stock_uL, v.water_uL):
            assert vol == 0.0 or vol >= 5.0 - 1e-6

    assert campaign.best_candidate is not None
    assert len(campaign.pareto_optimal_candidates) >= 1


def test_t14_solubility_capping_enforced_inside_3round_adaptive_bo_loop(tmp_path):
    """Verify sparingly soluble additive (4-Phenylphenol) stays strictly below Delaney ESOL 80% cap across all 3 BO rounds."""
    import warnings
    from core.exceptions import OversaturatedFormulationWarning

    orchestrator = MAPOrchestrator(output_dir=tmp_path / "esol_capped_bo3")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        campaign = orchestrator.run_closed_loop_campaign(
            additive_name="4-Phenylphenol",
            published_conc_mM=10.0,
            smiles="Oc1ccc(-c2ccccc2)cc1",
            parent_electrolyte="2 M ZnSO4",
            target_salt="ZnSO4",
            doe_method="sobol",
            initial_samples=4,
            max_iterations=3,
            samples_per_iteration=2,
            use_benchmark=True,
            no_html=True,
            seed=7,
        )

    oversat = [w for w in caught if issubclass(w.category, OversaturatedFormulationWarning)]
    assert len(oversat) == 0

    anchor = campaign.formulation_plans[0].anchor
    assert anchor.is_capped_by_solubility is True
    assert anchor.solubility_ceiling_mM is not None
    for cell in campaign.cell_results:
        assert cell.additive_conc_mM <= anchor.solubility_ceiling_mM + 1e-4


def test_t14_all_six_electrochemical_techniques_end_to_end(tmp_path):
    """
    Verify MAPOrchestrator.run_analysis end-to-end across all 5 automated analysis techniques
    (Symmetric, Asymmetric Zn||Cu, Full Cell, LSV, CV) plus the Choice E1 EIS guard (explicit
    technique="eis" rejected with ZView/RelaxIS error; auto-detected EIS returns lightweight marker).
    """
    orchestrator = MAPOrchestrator(output_dir=tmp_path / "all_6_techs")

    # 1. Galvanostatic Symmetric (Zn||Zn)
    symm_csv = tmp_path / "symm_cell.csv"
    create_benchmark_cycler_file(
        symm_csv, duration_hours=60.0, short_at_hour=40.0, plateau_voltage_v=0.032, current_ma=1.131
    )
    rep_symm = orchestrator.run_analysis(symm_csv, technique="galvanostatic_symmetric", sample_id="T_SYMM", no_html=True)
    assert rep_symm.symmetric_cell is not None
    assert rep_symm.symmetric_cell.short_circuit_detected is True
    assert rep_symm.visualization_html_path is None

    # 2. Galvanostatic Asymmetric (Zn||Cu)
    asymm_rows = ["Time(s),Voltage(V),Current(mA),Cycle_Index"]
    t_cur = 0.0
    for cyc in range(1, 4):
        # Plating half-cycle (negative current, 600 s, nucleation dip then plateau)
        for step in range(10):
            v = -0.085 if step == 0 else -0.038
            asymm_rows.append(f"{t_cur:.1f},{v:.4f},-1.0000,{cyc}")
            t_cur += 60.0
        # Stripping half-cycle (positive current, ~588 s -> ~98% CE, climbs to 0.5 V cutoff)
        for step in range(10):
            v = 0.035 if step < 8 else (0.20 if step == 8 else 0.50)
            asymm_rows.append(f"{t_cur:.1f},{v:.4f},0.9800,{cyc}")
            t_cur += 60.0
    asymm_csv = tmp_path / "asymm_zncu.csv"
    asymm_csv.write_text("\n".join(asymm_rows) + "\n", encoding="utf-8")
    rep_asymm = orchestrator.run_analysis(asymm_csv, technique="galvanostatic_asymmetric", sample_id="T_ASYMM", no_html=True)
    assert rep_asymm.asymmetric_cell is not None
    assert rep_asymm.asymmetric_cell.total_cycles >= 2
    assert rep_asymm.asymmetric_cell.average_ce_percent is not None
    assert 90.0 <= rep_asymm.asymmetric_cell.average_ce_percent <= 101.0

    # 3. Galvanostatic Full Cell (Zn||Cathode)
    fc_rows = ["Time(s),Voltage(V),Current(mA),Capacity(mAh),Cycle_Index"]
    t_fc = 0.0
    for cyc in range(1, 4):
        for step, v in enumerate(np.linspace(1.10, 1.80, 12)):
            fc_rows.append(f"{t_fc:.1f},{v:.4f},1.0000,{step * 0.02:.4f},{cyc}")
            t_fc += 60.0
        for step, v in enumerate(np.linspace(1.80, 0.85, 12)):
            fc_rows.append(f"{t_fc:.1f},{v:.4f},-0.9800,{step * 0.0195:.4f},{cyc}")
            t_fc += 60.0
    fc_csv = tmp_path / "full_cell.csv"
    fc_csv.write_text("\n".join(fc_rows) + "\n", encoding="utf-8")
    rep_fc = orchestrator.run_analysis(fc_csv, technique="galvanostatic_full_cell", sample_id="T_FC", no_html=True)
    assert rep_fc.full_cell is not None
    assert rep_fc.full_cell.total_cycles >= 2
    assert rep_fc.full_cell.capacity_retention_percent is not None

    # 4. Linear Sweep Voltammetry (LSV)
    v_lsv = np.linspace(-0.40, 0.25, 80)
    i_lsv = 0.02 * (np.exp((v_lsv + 0.08) * 14.0) - np.exp(-(v_lsv + 0.08) * 14.0))
    lsv_csv = tmp_path / "lsv_scan.csv"
    lsv_csv.write_text(
        "Time(s),Voltage(V),Current(mA)\n"
        + "\n".join(f"{k:.1f},{v:.5f},{c:.6f}" for k, (v, c) in enumerate(zip(v_lsv, i_lsv)))
        + "\n",
        encoding="utf-8",
    )
    rep_lsv = orchestrator.run_analysis(lsv_csv, technique="lsv", sample_id="T_LSV", no_html=True)
    assert rep_lsv.lsv is not None
    assert rep_lsv.lsv.corrosion_potential_ecorr_v is not None

    # 5. Electrochemical Impedance Spectroscopy (EIS — Gamry .DTA semicircle)
    freqs = np.logspace(5, 0, 25)
    rs, rct, c_dl = 3.0, 25.0, 1e-5
    omega = 2.0 * np.pi * freqs
    z_complex = rs + rct / (1.0 + 1j * omega * rct * c_dl)
    eis_lines = [
        "EXPLAIN",
        "TAG\tEISPOT",
        "ZCURVE\tTABLE",
        "Pt\tTime\tFreq\tZreal\tZimag\tZsig\tZmod\tZphz",
        "#\ts\tHz\tohm\tohm\tV\tohm\tdeg",
    ]
    for idx, (f_hz, zc) in enumerate(zip(freqs, z_complex)):
        eis_lines.append(
            f"{idx}\t{idx * 0.5:.1f}\t{f_hz:.4f}\t{zc.real:.4f}\t{zc.imag:.4f}\t0.01\t{abs(zc):.4f}\t{np.angle(zc, deg=True):.2f}"
        )
    eis_dta = tmp_path / "eis_randles.dta"
    eis_dta.write_text("\n".join(eis_lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"ZView.*RelaxIS"):
        orchestrator.run_analysis(eis_dta, technique="eis", sample_id="T_EIS", no_html=True)
    rep_eis = orchestrator.run_analysis(eis_dta, technique="auto", sample_id="T_EIS", no_html=False)
    assert rep_eis.technique.value == "eis"
    assert rep_eis.summary_metrics == {}
    assert rep_eis.visualization_html_path is None

    # 6. Cyclic Voltammetry (CV)
    v_fwd = np.linspace(0.45, -0.25, 60)
    v_rev = np.linspace(-0.25, 0.45, 60)
    v_cv = np.concatenate([v_fwd, v_rev])
    i_fwd = -4.5 * np.exp(-((v_fwd + 0.14) / 0.05) ** 2)
    i_rev = 4.2 * np.exp(-((v_rev - 0.12) / 0.05) ** 2)
    i_cv = np.concatenate([i_fwd, i_rev])
    cv_csv = tmp_path / "cv_zncu.csv"
    cv_csv.write_text(
        "Time(s),Voltage(V),Current(mA)\n"
        + "\n".join(f"{k:.1f},{v:.5f},{c:.5f}" for k, (v, c) in enumerate(zip(v_cv, i_cv)))
        + "\n",
        encoding="utf-8",
    )
    rep_cv = orchestrator.run_analysis(cv_csv, technique="cv", sample_id="T_CV", no_html=True)
    assert rep_cv.cv is not None
    assert rep_cv.cv.anodic_peak_potential_epa_v is not None
    assert rep_cv.cv.cathodic_peak_potential_epc_v is not None


def test_t14_cycle1_none_metric_short_and_right_censored_survivor_through_bo(tmp_path):
    """
    End-to-end verification of Cycle-1 immediate shorts (`mean_overpotential_mv=None`) and
    right-censored survivors (`short_circuit_detected=False`) parsed from real cycler CSVs
    and fed into constrained BO (`suggest_next_batch`) & `compute_pareto_frontier`.
    """
    from map_orchestrator import compute_cell_performance_score
    from models import FormulationConstraints, OptimizationObservation
    from tests.fixtures.synthetic_literature import make_synthetic_extraction

    orchestrator = MAPOrchestrator(output_dir=tmp_path / "short_and_censored")

    # 1. Real CSV with Cycle-1 immediate ohmic short (< 1 mV flatline from t=0)
    short_csv = tmp_path / "S01_cycle1_short.csv"
    short_rows = ["Time(s),Voltage(V),Current(mA),Cycle_Index"]
    for step in range(120):
        t_s = float(step * 60)
        cyc = 1 if step < 60 else 2
        curr = 1.131 if (step % 60) < 30 else -1.131
        volt = 0.0005 if curr > 0 else -0.0005
        short_rows.append(f"{t_s:.1f},{volt:.5f},{curr:.4f},{cyc}")
    short_csv.write_text("\n".join(short_rows) + "\n", encoding="utf-8")

    rep_short = orchestrator.run_analysis(
        short_csv, technique="galvanostatic_symmetric", sample_id="S01", no_html=True
    )
    assert rep_short.symmetric_cell is not None
    assert rep_short.symmetric_cell.short_circuit_detected is True
    assert rep_short.symmetric_cell.active_cycling_metrics["active_cycles"] == 0
    assert rep_short.symmetric_cell.active_cycling_metrics["active_lifespan_hours"] == 0.0
    assert rep_short.symmetric_cell.active_cycling_metrics["mean_overpotential_mv"] is None
    assert compute_cell_performance_score(rep_short) == 0.0

    # 2. Real CSV with healthy right-censored survivor (100 h stable cycling, no short)
    surv_csv = tmp_path / "S02_survivor.csv"
    create_benchmark_cycler_file(
        surv_csv, duration_hours=100.0, short_at_hour=None, plateau_voltage_v=0.028, current_ma=1.131
    )
    rep_surv = orchestrator.run_analysis(
        surv_csv, technique="galvanostatic_symmetric", sample_id="S02", no_html=True
    )
    assert rep_surv.symmetric_cell is not None
    assert rep_surv.symmetric_cell.short_circuit_detected is False
    assert rep_surv.symmetric_cell.active_cycling_metrics["active_lifespan_hours"] >= 95.0
    assert rep_surv.symmetric_cell.active_cycling_metrics["mean_overpotential_mv"] == pytest.approx(28.0, abs=3.0)
    assert compute_cell_performance_score(rep_surv) > 50.0

    # 3. Real CSV with mid-run viable failure (65 h) + second viable cell (45 h)
    mid_csv = tmp_path / "S03_mid.csv"
    create_benchmark_cycler_file(
        mid_csv, duration_hours=100.0, short_at_hour=65.0, plateau_voltage_v=0.036, current_ma=1.131
    )
    rep_mid = orchestrator.run_analysis(
        mid_csv, technique="galvanostatic_symmetric", sample_id="S03", no_html=True
    )

    plan0, sched0 = orchestrator.run_formulation(
        extraction=make_synthetic_extraction(),
        target_salt="Zn(OTf)2",
        method="sobol",
        num_samples=4,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=3.0,
        seed=42,
    )
    constraints = FormulationConstraints.from_anchor(
        anchor=plan0.anchor,
        salt_range=tuple(plan0.target_salt_molarity_range),
        additive_stock_conc_mM=sched0.additive_stock_conc_mM,
        salt_stock_conc_M=sched0.salt_stock_conc_M,
        total_volume_uL=sched0.total_volume_per_vial_uL,
    )

    # Verify Cycle-1 None-metric short is excluded from Pareto frontier
    cells = [
        FormulatedCellResult(
            sample_id="S01", vial_id="A1", additive_conc_mM=plan0.formulations[0].additive_conc_mM,
            salt_conc_M=plan0.formulations[0].salt_conc_M, analysis_report=rep_short,
            performance_score=compute_cell_performance_score(rep_short), status="completed",
        ),
        FormulatedCellResult(
            sample_id="S02", vial_id="A2", additive_conc_mM=plan0.formulations[1].additive_conc_mM,
            salt_conc_M=plan0.formulations[1].salt_conc_M, analysis_report=rep_surv,
            performance_score=compute_cell_performance_score(rep_surv), status="completed",
        ),
        FormulatedCellResult(
            sample_id="S03", vial_id="A3", additive_conc_mM=plan0.formulations[2].additive_conc_mM,
            salt_conc_M=plan0.formulations[2].salt_conc_M, analysis_report=rep_mid,
            performance_score=compute_cell_performance_score(rep_mid), status="completed",
        ),
    ]
    pareto, best = orchestrator.compute_pareto_frontier(cells)
    assert all(c.sample_id != "S01" for c in pareto)
    assert best is not None and best.sample_id == "S02"

    # Build Observations directly from reports (Cycle-1 short None-metric + right-censored survivor)
    obs = [
        OptimizationObservation.from_cell_result(cells[0]),
        OptimizationObservation.from_cell_result(cells[1]).model_copy(
            update={"is_censored": True, "censor_bound_hours": 100.0, "status": "censored"}
        ),
        OptimizationObservation.from_cell_result(cells[2]),
        OptimizationObservation(
            sample_id="S04", vial_id="A4", iteration_round=0,
            additive_conc_mM=plan0.formulations[3].additive_conc_mM,
            salt_conc_M=plan0.formulations[3].salt_conc_M,
            objectives={"active_lifespan_hours": 80.0, "mean_overpotential_mv": 31.0},
            performance_score=49.38, status="viable", is_viable=True, data_origin="wet_lab",
        ),
    ]
    assert obs[0].is_viable is False and obs[0].objectives["mean_overpotential_mv"] is None
    assert obs[1].is_censored is True

    # Ask next batch through constrained BO with Tobit-EM censoring + GP viability gate
    plan1, sched1, diag1 = orchestrator.suggest_next_batch(
        anchor=plan0.anchor,
        observations=obs,
        constraints=constraints,
        batch_size=3,
        al_strategy="balanced",
        existing_vials=sched0.vials,
        seed=42,
    )
    assert len(plan1.formulations) == 3
    assert all(v.is_feasible for v in sched1.vials)
    assert len(diag1.candidates) == 3


def test_t14_multiround_wetlab_ask_tell_snapshot_roundtrip_sobol_to_bo(tmp_path):
    """
    Verify 3-round multi-session wet-lab Ask/Tell workflow with portable JSON snapshots:
    Round 0 (Sobol) -> Tell mixed viable/short/censored -> export/import snapshot ->
    Round 1 Ask (exploration) -> Tell -> export/import snapshot -> Round 2 Ask (refine).
    """
    import warnings
    from core.exceptions import OversaturatedFormulationWarning
    from models import FormulationConstraints, OptimizationObservation, WetLabCampaignSnapshot
    from tests.fixtures.synthetic_literature import make_synthetic_extraction

    orchestrator = MAPOrchestrator(output_dir=tmp_path / "wetlab_3round")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plan0, sched0 = orchestrator.run_formulation(
            extraction=make_synthetic_extraction(),
            target_salt="Zn(OTf)2",
            method="sobol",
            num_samples=4,
            additive_stock_conc_mM=100.0,
            salt_stock_conc_M=3.0,
            total_volume_uL=2000.0,
            seed=42,
        )
        constraints = FormulationConstraints.from_anchor(
            anchor=plan0.anchor,
            salt_range=tuple(plan0.target_salt_molarity_range),
            additive_stock_conc_mM=sched0.additive_stock_conc_mM,
            salt_stock_conc_M=sched0.salt_stock_conc_M,
            total_volume_uL=sched0.total_volume_per_vial_uL,
        )
        obs_r0 = [
            OptimizationObservation(
                sample_id=pt.sample_id,
                vial_id=sched0.vials[i].vial_id,
                iteration_round=0,
                additive_conc_mM=pt.additive_conc_mM,
                salt_conc_M=pt.salt_conc_M,
                objectives={
                    "active_lifespan_hours": [0.0, 85.0, 120.0, 150.0][i],
                    "mean_overpotential_mv": [None, 34.0, 28.0, 25.0][i],
                },
                performance_score=[0.0, 50.6, 76.9, 100.0][i],
                status=["shorted", "viable", "viable", "censored"][i],
                is_viable=[False, True, True, True][i],
                is_censored=[False, False, False, True][i],
                censor_bound_hours=[None, None, None, 150.0][i],
                data_origin="wet_lab",
            )
            for i, pt in enumerate(plan0.formulations)
        ]

        # Round 1 Ask (exploration) + snapshot export/import
        plan1, sched1, _ = orchestrator.suggest_next_batch(
            anchor=plan0.anchor,
            observations=obs_r0,
            constraints=constraints,
            batch_size=2,
            al_strategy="exploration",
            existing_vials=sched0.vials,
            iteration_round=1,
            seed=101,
        )
        snap1_path = tmp_path / "wetlab_3round" / "week1_snapshot.json"
        orchestrator.export_campaign_snapshot(
            filepath=snap1_path,
            anchor=plan0.anchor,
            observations=obs_r0,
            constraints=constraints,
            round_plans=[plan0, plan1],
            round_schedules=[sched0, sched1],
            al_strategy="exploration",
        )
        snap1 = orchestrator.import_campaign_snapshot(snap1_path)
        assert isinstance(snap1, WetLabCampaignSnapshot)
        assert len(snap1.existing_vials) == 6

        # Tell Round 1 results -> Round 2 Ask (refine) + snapshot export/import from string
        obs_r1 = [
            OptimizationObservation(
                sample_id=pt.sample_id,
                vial_id=sched1.vials[i].vial_id,
                iteration_round=1,
                additive_conc_mM=pt.additive_conc_mM,
                salt_conc_M=pt.salt_conc_M,
                objectives={"active_lifespan_hours": [135.0, 160.0][i], "mean_overpotential_mv": [27.0, 24.0][i]},
                performance_score=[87.7, 108.1][i],
                status="viable",
                is_viable=True,
                data_origin="wet_lab",
            )
            for i, pt in enumerate(plan1.formulations)
        ]
        all_obs = list(snap1.observations) + obs_r1
        plan2, sched2, diag2 = orchestrator.suggest_next_batch(
            anchor=snap1.anchor,
            observations=all_obs,
            constraints=snap1.constraints,
            batch_size=2,
            al_strategy="refine",
            existing_vials=snap1.existing_vials,
            iteration_round=2,
            seed=202,
        )
        snap2_path = tmp_path / "wetlab_3round" / "week2_snapshot.json"
        orchestrator.export_campaign_snapshot(
            filepath=snap2_path,
            anchor=snap1.anchor,
            observations=all_obs,
            constraints=snap1.constraints,
            round_plans=[*snap1.round_plans, plan2],
            round_schedules=[*snap1.round_schedules, sched2],
            al_strategy="refine",
        )
        raw_snap2 = snap2_path.read_text(encoding="utf-8")
        assert "processed_data" not in raw_snap2 and "voltage_v" not in raw_snap2
        snap2 = orchestrator.import_campaign_snapshot(raw_snap2)

    oversat = [w for w in caught if issubclass(w.category, OversaturatedFormulationWarning)]
    assert len(oversat) == 0
    assert len(snap2.round_plans) == 3
    assert len(snap2.round_schedules) == 3
    assert len(snap2.existing_vials) == 8
    all_vial_ids = [v.vial_id for v in snap2.existing_vials]
    assert len(all_vial_ids) == len(set(all_vial_ids))
    assert [pt.sample_id for pt in plan2.formulations] == ["S07", "S08"]
    assert all(v.is_feasible for v in sched2.vials)
    assert len(diag2.candidates) == 2


def test_cq2_01_evaluate_batch_marks_analysis_crash_as_failed_not_pending(tmp_path):
    """CQ2-01: analysis exception on an existing cycler file -> status='failed' (not 'pending_cycling')."""
    orchestrator = MAPOrchestrator(output_dir=tmp_path)
    anchor = orchestrator.anchor_engine.calculate_anchor(
        additive_name="D-Sorbitol",
        published_conc_mM=15.0,
        parent_electrolyte="2 M ZnSO4",
        target_electrolyte="2 M ZnSO4",
        smiles="O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO",
    )
    plan = orchestrator.doe_engine.create_plan(anchor=anchor, method="lhs", num_samples=2, seed=42)
    schedule = orchestrator.dispenser_engine.generate_schedule(plan=plan, rack_format="24-vial rack")

    # Provide a corrupt cycler file matching ONLY S01; leave S02 without a cycler file (genuinely pending)
    cycler_dir = tmp_path / "incoming_cycler"
    cycler_dir.mkdir()
    corrupt_csv = cycler_dir / "S01_corrupt.csv"
    corrupt_csv.write_text("not_a_valid_header_only_garbage\n###,@@@\n", encoding="utf-8")

    cells, obs = orchestrator._evaluate_batch(
        plan=plan,
        schedule=schedule,
        iteration_round=0,
        target_dir=tmp_path,
        cycler_data=cycler_dir,
        use_benchmark=False,
        technique="galvanostatic_symmetric",
        no_html=True,
    )
    assert len(cells) == 2 and len(obs) == 2
    by_cell = {c.sample_id: c for c in cells}
    by_obs = {o.sample_id: o for o in obs}

    # S01 had an experimental file that crashed analysis -> explicit failure status + error metadata
    assert by_cell["S01"].status == "failed"
    assert by_cell["S01"].analysis_report is None
    assert "analysis_error" in by_cell["S01"].metadata
    assert by_cell["S01"].metadata["failure_mode"] == "analysis_error"
    assert by_obs["S01"].status == "failed"
    assert by_obs["S01"].is_viable is False
    assert by_obs["S01"].failure_mode == "analysis_error"

    # S02 had NO cycler file -> valid pending_cycling status preserved
    assert by_cell["S02"].status == "pending_cycling"
    assert "analysis_error" not in by_cell["S02"].metadata
    assert by_obs["S02"].status == "pending_cycling"
    assert by_obs["S02"].is_viable is False



