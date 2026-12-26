"""
Regression tests for REF-10 (Wave 4):
- `map_orchestrator.py` thin facade & `orchestration/*` modular split (`CQ2-01`)
- Typed configs (`FormulationConfig`, `AnalysisConfig`, `BOConfig`, `CampaignConfig`)
- Headless `sync_custom_formulation_pipeline` with `num_samples=3`, rack normalization,
  full constraint & metadata kwargs, and zero Streamlit coupling (`CQ2-03`)
- `main.py` `run-formulation` CLI flag parity with `optimization/planner_cli.py` (`CQ2-06`)
- Narrowed & consistently logged error handlers in `orchestration/*` and `main.py` (`CQ2-08`)
"""

from __future__ import annotations

import ast
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

import main as main_cli
import map_orchestrator
from models import (
    Concentration,
    ExtractedAdditive,
    ExtractionResult,
    PaperMetadata,
    ZincIonBatteryContext,
)
from optimization.concentration_anchor import resolve_formulation_inputs
from optimization.synthetic_oracle import create_benchmark_cycler_file
from orchestration import (
    DEFAULT_DOE_SAMPLES,
    AnalysisConfig,
    BOConfig,
    CampaignConfig,
    FormulationConfig,
    MAPOrchestrator,
    evaluate_batch,
    export_campaign_snapshot,
    import_campaign_snapshot,
    run_discovery_phase,
    sync_custom_formulation_pipeline,
)
from orchestration.batch_evaluator import (
    _list_supported_cycler_files,
    _resolve_cycler_file_for_vial,
    _sha256_file,
    _token_matches_stem,
)
from orchestration.scoring import compute_cell_performance_score
from orchestration.snapshots import _build_locked_constraints, _next_sample_index

ROOT_DIR = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Facade Contracts, Module Size, Zero Streamlit & Zero Bare `except Exception`
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_map_orchestrator_thin_facade_and_hygiene_invariants():
    """CQ2-01 / CQ2-03 / CQ2-08: Verify thin facade, re-export identities, no streamlit, & no broad catches."""
    facade_path = ROOT_DIR / "map_orchestrator.py"
    facade_lines = facade_path.read_text(encoding="utf-8").splitlines()
    assert len(facade_lines) <= 220

    # Exact identity re-export contracts
    assert map_orchestrator.MAPOrchestrator is MAPOrchestrator
    assert map_orchestrator.compute_cell_performance_score is compute_cell_performance_score
    assert map_orchestrator.create_benchmark_cycler_file is create_benchmark_cycler_file
    assert map_orchestrator.resolve_formulation_inputs is resolve_formulation_inputs
    assert map_orchestrator.sync_custom_formulation_pipeline is sync_custom_formulation_pipeline
    assert map_orchestrator._build_locked_constraints is _build_locked_constraints
    assert map_orchestrator._resolve_cycler_file_for_vial is _resolve_cycler_file_for_vial
    assert map_orchestrator._token_matches_stem is _token_matches_stem
    assert map_orchestrator._list_supported_cycler_files is _list_supported_cycler_files
    assert map_orchestrator._sha256_file is _sha256_file
    assert map_orchestrator._next_sample_index is _next_sample_index
    assert map_orchestrator.FormulationConfig is FormulationConfig
    assert map_orchestrator.AnalysisConfig is AnalysisConfig
    assert map_orchestrator.BOConfig is BOConfig
    assert map_orchestrator.CampaignConfig is CampaignConfig

    # Static AST audit: zero `streamlit` imports and zero broad `except Exception` in new/cleaned Wave 4 files
    checked_files = sorted((ROOT_DIR / "orchestration").glob("*.py")) + [
        facade_path,
        ROOT_DIR / "main.py",
    ]
    for py_file in checked_files:
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "streamlit", f"Streamlit import found in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "streamlit", f"Streamlit import found in {py_file}"
            elif isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except found in {py_file}:{node.lineno}"
                if isinstance(node.type, ast.Name):
                    assert node.type.id != "Exception", (
                        f"Broad `except Exception` found in {py_file}:{node.lineno}"
                    )


# ---------------------------------------------------------------------------
# 2. Typed Configs (`FormulationConfig`, `AnalysisConfig`, `BOConfig`, `CampaignConfig`)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_typed_configs_parity_across_orchestrator_methods(tmp_path: Path):
    """CQ2-01: Typed config objects produce identical results to legacy keyword calls."""
    orch = MAPOrchestrator(output_dir=tmp_path)
    extraction = {
        "name": "D-Sorbitol",
        "published_concentration": 15.0,
        "published_unit": "mM",
        "parent_electrolyte": "2 M ZnSO4",
        "smiles": "O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO",
    }

    # 1. FormulationConfig parity
    form_cfg = FormulationConfig(
        target_salt="Zn(OTf)2",
        method="ccd",
        num_samples=5,
        rack_format="well_plate_96",
        salt_range_override=[1.0, 2.5],
        ccd_center_points=2,
        alpha_mode="face",
        deck_slot=3,
        aspiration_rate_ul_s=30.0,
        dispense_rate_ul_s=35.0,
        seed=7,
    )
    plan_cfg, sched_cfg = orch.run_formulation(extraction=extraction, config=form_cfg)
    plan_kw, sched_kw = orch.run_formulation(
        extraction=extraction,
        target_salt="Zn(OTf)2",
        method="ccd",
        num_samples=5,
        rack_format="well_plate_96",
        salt_range_override=[1.0, 2.5],
        ccd_center_points=2,
        alpha_mode="face",
        deck_slot=3,
        aspiration_rate_ul_s=30.0,
        dispense_rate_ul_s=35.0,
        seed=7,
    )
    assert [p.model_dump() for p in plan_cfg.formulations] == [p.model_dump() for p in plan_kw.formulations]
    assert sched_cfg.rack_format == "96-well plate"
    assert sched_cfg.total_volume_per_vial_uL == pytest.approx(200.0)
    assert sched_cfg.ot2_deck_slot == 3
    assert sched_cfg.vials[0].aspiration_rate_ul_s == pytest.approx(30.0)
    assert sched_cfg.vials[0].dispense_rate_ul_s == pytest.approx(35.0)
    assert len(sched_cfg.vials) == len(sched_kw.vials) == 10  # 4 corner + 4 axial + 2 center

    # 2. AnalysisConfig parity
    csv_path = create_benchmark_cycler_file(
        tmp_path / "bench_s01.csv",
        duration_hours=24.0,
        short_at_hour=16.0,
    )
    ana_cfg = AnalysisConfig(
        technique="galvanostatic_symmetric",
        area_cm2=1.5,
        sample_id="S01_CFG",
        output_dir=tmp_path / "ana_cfg",
        no_html=True,
    )
    rep_cfg = orch.run_analysis(csv_path, config=ana_cfg)
    rep_kw = orch.run_analysis(
        csv_path,
        technique="galvanostatic_symmetric",
        area_cm2=1.5,
        sample_id="S01_CFG",
        output_dir=tmp_path / "ana_kw",
        no_html=True,
    )
    assert rep_cfg.sample_id == "S01_CFG"
    assert rep_cfg.active_cycling_metrics == rep_kw.active_cycling_metrics

    # 3. CampaignConfig (Round 0 + adaptive BO + closed-loop) & BOConfig parity
    camp_cfg = CampaignConfig(
        additive_name="D-Sorbitol",
        published_conc_mM=15.0,
        smiles="O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO",
        parent_electrolyte="2 M ZnSO4",
        target_salt="Zn(OTf)2",
        doe_method="lhs",
        num_samples=3,
        initial_samples=3,
        max_iterations=2,
        samples_per_iteration=2,
        use_benchmark=True,
        no_html=True,
        output_dir=tmp_path / "camp_cfg",
        seed=11,
    )
    camp = orch.run_full_campaign(config=camp_cfg)
    assert len(camp.cell_results) == 3
    assert camp.total_iterations == 1

    # BOConfig on suggest_next_batch
    bo_cfg = BOConfig(
        batch_size=2,
        al_strategy="exploration",
        seed=19,
        rack_format="24-vial rack",
        deck_slot=2,
        initial_vial_offset=len(camp.dispensing_schedule.vials),
    )
    p_bo_cfg, s_bo_cfg, d_bo_cfg = orch.suggest_next_batch(
        anchor=camp.formulation_plan.anchor,
        observations=camp.observations,
        constraints=camp.constraints,
        existing_vials=list(camp.dispensing_schedule.vials),
        config=bo_cfg,
    )
    p_bo_kw, s_bo_kw, d_bo_kw = orch.suggest_next_batch(
        anchor=camp.formulation_plan.anchor,
        observations=camp.observations,
        constraints=camp.constraints,
        batch_size=2,
        al_strategy="exploration",
        existing_vials=list(camp.dispensing_schedule.vials),
        seed=19,
        rack_format="24-vial rack",
        deck_slot=2,
        initial_vial_offset=len(camp.dispensing_schedule.vials),
    )
    assert [p.model_dump() for p in p_bo_cfg.formulations] == [p.model_dump() for p in p_bo_kw.formulations]
    assert s_bo_cfg.ot2_deck_slot == 2
    assert d_bo_cfg.strategy == d_bo_kw.strategy == "exploration"

    # BOConfig + AnalysisConfig on run_adaptive_iteration
    camp = orch.run_adaptive_iteration(
        campaign=camp,
        use_benchmark=True,
        config=BOConfig(batch_size=2, al_strategy="refine", seed=23),
        analysis_config=AnalysisConfig(technique="galvanostatic_symmetric", area_cm2=1.2, no_html=True),
    )
    assert len(camp.cell_results) == 5
    assert camp.iteration_round == 1

    # Closed-loop via CampaignConfig
    cl_camp = orch.run_closed_loop_campaign(
        config=CampaignConfig(
            additive_name="Urea",
            published_conc_mM=20.0,
            smiles="C(=O)(N)N",
            target_salt="ZnSO4",
            initial_samples=3,
            max_iterations=2,
            samples_per_iteration=2,
            use_benchmark=True,
            no_html=True,
            output_dir=tmp_path / "cl_cfg",
            seed=5,
        )
    )
    assert cl_camp.total_iterations == 2
    assert len(cl_camp.cell_results) == 5

    # Standalone snapshot export/import roundtrip
    snap_path = tmp_path / "snap.json"
    payload = export_campaign_snapshot(cl_camp, filepath=snap_path)
    restored = import_campaign_snapshot(snap_path)
    assert restored.campaign_id == payload["campaign_id"]
    assert len(restored.observations) == 5


# ---------------------------------------------------------------------------
# 3. Headless `sync_custom_formulation_pipeline` (`CQ2-03`)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_sync_custom_formulation_pipeline_defaults_headless_and_full_kwargs(monkeypatch: pytest.MonkeyPatch):
    """CQ2-03: num_samples=3 default, headless (no streamlit import), early rack norm, & constraint/metadata kwargs."""
    sig = inspect.signature(sync_custom_formulation_pipeline)
    assert sig.parameters["num_samples"].default == 3
    assert DEFAULT_DOE_SAMPLES == 3
    helpers_src = (ROOT_DIR / "ui" / "helpers.py").read_text(encoding="utf-8")
    assert "DEFAULT_DOE_SAMPLES: int = 3" in helpers_src

    # Block streamlit import completely to prove pure headless execution
    monkeypatch.setitem(sys.modules, "streamlit", None)

    # 1. Headless call with rack alias -> normalizes rack_format & picks 200 uL default volume
    anchor, plan, schedule = sync_custom_formulation_pipeline(
        additive_name="D-Sorbitol",
        published_conc_mM=15.0,
        parent_electrolyte="2 M ZnSO4",
        target_electrolyte="Zn(OTf)2",
        smiles="O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO",
        rack_format="well_plate_96",
        enforce_stock_balance=True,
        enforce_min_pipette=False,
        min_pipette_uL=2.5,
        esol_logs_override=-2.0,
        is_baseline_unspecified=True,
        reported_in_file=False,
        published_unit="wt%",
        published_concentration_raw=0.5,
        unit_conversion_warning="Assumed density 1.0 g/mL for wt% estimate.",
    )
    assert len(plan.formulations) == 3
    assert len(schedule.vials) == 3
    assert schedule.rack_format == "96-well plate"
    assert schedule.total_volume_per_vial_uL == pytest.approx(200.0)
    assert anchor.is_baseline_unspecified is True
    assert anchor.reported_in_file is False
    assert anchor.published_unit == "wt%"
    assert anchor.published_concentration == pytest.approx(0.5)
    assert anchor.unit_conversion_warning == "Assumed density 1.0 g/mL for wt% estimate."
    assert anchor.solubility_ceiling_mM == pytest.approx(8.0, rel=1e-2)  # 10^-2 M * 1000 * 0.8 = 8 mM
    plan_cons = plan.metadata.get("constraints")
    assert isinstance(plan_cons, dict)
    assert plan_cons["enforce_stock_balance"] is True
    assert plan_cons["enforce_min_pipette"] is False
    assert plan_cons["min_pipette_uL"] == pytest.approx(2.5)
    # enforce_min_pipette=False disables low-pipette warnings in schedule
    assert not any("robotic accuracy threshold" in w for w in schedule.warnings)

    # 2. Explicit MutableMapping session_state shim (update_custom=True vs False)
    ss_full: Dict[str, Any] = {}
    _, plan_ss, sched_ss = sync_custom_formulation_pipeline(
        additive_name="Urea",
        published_conc_mM=20.0,
        parent_electrolyte="2 M ZnSO4",
        target_electrolyte="ZnSO4",
        smiles="C(=O)(N)N",
        session_state=ss_full,
        update_custom=True,
    )
    assert ss_full["extracted_formulation_plan"] is plan_ss
    assert ss_full["extracted_dispensing_schedule"] is sched_ss
    assert ss_full["custom_formulation_plan"] is plan_ss
    assert ss_full["custom_dispensing_schedule"] is sched_ss

    ss_ext_only: Dict[str, Any] = {}
    _, plan_ext, sched_ext = sync_custom_formulation_pipeline(
        additive_name="Urea",
        published_conc_mM=20.0,
        parent_electrolyte="2 M ZnSO4",
        target_electrolyte="ZnSO4",
        smiles="C(=O)(N)N",
        session_state=ss_ext_only,
        update_custom=False,
    )
    assert ss_ext_only["extracted_formulation_plan"] is plan_ext
    assert ss_ext_only["extracted_dispensing_schedule"] is sched_ext
    assert "custom_formulation_plan" not in ss_ext_only
    assert "custom_dispensing_schedule" not in ss_ext_only


# ---------------------------------------------------------------------------
# 4. Discovery Fallback & Batch Evaluator Fault Isolation (`CQ2-01` / `CQ2-08`)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_discovery_phase_and_batch_evaluator_fault_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify narrowed error handling in `run_discovery_phase` and `evaluate_batch`."""
    from discovery.literature_engine import LiteratureDiscoveryEngine

    papers = [
        PaperMetadata(paper_id="p_err", title="Broken", abstract="Triggers ValueError"),
        PaperMetadata(paper_id="p_ok", title="Good", abstract="10 mM Urea in 2 M ZnSO4"),
    ]
    monkeypatch.setattr(LiteratureDiscoveryEngine, "search_literature", lambda self, query, limit=5: papers[:limit])

    def _fake_process(self: Any, paper_metadata: PaperMetadata, text: str) -> ExtractionResult:
        if paper_metadata.paper_id == "p_err":
            raise ValueError("Malformed extraction payload")
        return ExtractionResult(
            paper_metadata=paper_metadata,
            additives=[
                ExtractedAdditive(
                    name="Urea",
                    smiles="C(=O)(N)N",
                    optimal_concentration=Concentration(value=10.0, unit="mM"),
                    battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
                )
            ],
            candidate_molecules=[],
            extraction_summary="OK",
            source_type="text",
        )

    monkeypatch.setattr(LiteratureDiscoveryEngine, "process_paper_text", _fake_process)
    res = run_discovery_phase(query="urea", limit=5)
    assert res.paper_metadata.paper_id == "p_ok"

    # evaluate_batch isolates faulty progress_callback AND marks crashing cycler file as failed
    orch = MAPOrchestrator(output_dir=tmp_path)
    plan, schedule = orch.run_formulation(
        extraction={"name": "Urea", "published_concentration": 20.0, "smiles": "C(=O)(N)N"},
        target_salt="ZnSO4",
        num_samples=2,
    )
    cycler_dir = tmp_path / "cycler_in"
    cycler_dir.mkdir()
    (cycler_dir / "S01_bad.csv").write_text("bad_col\n###\n", encoding="utf-8")

    cb_calls: List[int] = []

    def _flaky_callback(r: int, tot: int, ev: Dict[str, Any]) -> None:
        cb_calls.append(r)
        raise RuntimeError("UI callback disconnected")

    cells, obs = evaluate_batch(
        plan=plan,
        schedule=schedule,
        analyze_fn=orch.run_analysis,
        iteration_round=0,
        target_dir=tmp_path,
        cycler_data=cycler_dir,
        no_html=True,
        progress_callback=_flaky_callback,
    )
    assert len(cb_calls) == 2
    by_id = {c.sample_id: c for c in cells}
    assert by_id["S01"].status == "failed"
    assert "analysis_error" in by_id["S01"].metadata
    assert by_id["S02"].status == "pending_cycling"
    assert obs[0].status == "failed"


# ---------------------------------------------------------------------------
# 5. `main.py` CLI Flag Alignment & Consistent Error Reporting (`CQ2-06` / `CQ2-08`)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_main_cli_run_formulation_aligned_flags_and_error_reporting(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    """CQ2-06 / CQ2-08: Verify aligned `run-formulation` flags, `--target-electrolyte` alias, and stderr errors."""
    out_json = tmp_path / "aligned_schedule.json"
    rc = main_cli.main([
        "run-formulation",
        "--additive", "Urea",
        "--published-conc", "20",
        "--smiles", "C(=O)(N)N",
        "--target-electrolyte", "ZnSO4",
        "--method", "ccd",
        "--salt-range", "1.0", "2.5",
        "--ccd-center-points", "2",
        "--alpha-mode", "face",
        "--deck-slot", "4",
        "--aspiration-rate", "30.0",
        "--dispense-rate", "35.0",
        "--output", str(out_json),
        "--json",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    sched = json.loads(captured.out)
    assert out_json.exists()
    assert sched["ot2_deck_slot"] == 4
    assert len(sched["vials"]) == 10  # 2-factor CCD with 2 center points
    assert all(1.0 <= v["salt_conc_M"] <= 2.5 for v in sched["vials"])
    assert all(v["aspiration_rate_ul_s"] == pytest.approx(30.0) for v in sched["vials"])
    assert all(v["dispense_rate_ul_s"] == pytest.approx(35.0) for v in sched["vials"])

    # Preserved `--target-salt` flag continues to work identically
    rc_salt = main_cli.main([
        "run-formulation",
        "--additive", "Urea",
        "--published-conc", "20",
        "--target-salt", "ZnSO4",
        "--samples", "3",
        "--json",
    ])
    assert rc_salt == 0
    sched_salt = json.loads(capsys.readouterr().out)
    assert len(sched_salt["vials"]) == 3

    # Consistent stderr + nonzero exit code on operational CLI failures across subcommands
    for argv in (
        ["run-discovery", "--from-extraction", str(tmp_path / "missing.json")],
        ["run-formulation", "--from-extraction", str(tmp_path / "missing.json"), "--target-salt", "ZnSO4"],
        ["run-analysis", "--file", str(tmp_path / "missing.csv"), "--no-html"],
        ["run-pipeline", "--from-extraction", str(tmp_path / "missing.json"), "--target-salt", "ZnSO4", "--no-html"],
    ):
        err_rc = main_cli.main(argv)
        err_out = capsys.readouterr()
        assert err_rc == 1
        assert "Error (" in err_out.err
