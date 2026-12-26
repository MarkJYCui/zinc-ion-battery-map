"""
REF-13 Regression Suite:
Verifies Wave 5 extracted `ui/state/{session,caches}.py` and `ui/services/bo_ledger.py`,
`CQ1a-03` helper complexity limits (`CC <= 25`), `CQ1a-04` Plotly & formulation pipeline
delegation in `app.py`, `CQ1a-05` unified Batch PDF Apply commit path, and `CQ1a-07`
dead session-state key removal.
"""

from __future__ import annotations

import ast
import io
import json
import logging
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from models import (
    BOCandidateSuggestion,
    BODiagnostics,
    CampaignResult,
    ConcentrationAnchor,
    DispensingSchedule,
    DoEPlan,
    EISAnalysis,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    FormulatedCellResult,
    FormulationPoint,
    NormalizedElectrochemicalData,
    RoboticVial,
    SymmetricCellAnalysis,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = ROOT_DIR / "app.py"
UI_DIR = ROOT_DIR / "ui"


def _mccabe_cc(node: ast.AST) -> int:
    cc = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (ast.If, ast.While, ast.For, ast.AsyncFor, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp, ast.comprehension),
        ):
            cc += 1
        elif isinstance(child, ast.BoolOp):
            cc += len(child.values) - 1
    return cc


def _make_sample_anchor(name: str = "Sorbitol", salt: str = "Zn(OTf)2") -> ConcentrationAnchor:
    return ConcentrationAnchor(
        additive_name=name,
        smiles="OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO",
        published_concentration=15.0,
        published_unit="mM",
        parent_electrolyte="2 M ZnSO4",
        parent_salt="ZnSO4",
        parent_molarity=2.0,
        target_electrolyte=f"2 M {salt}",
        target_electrolyte_salt=salt,
        target_salt_molarity=2.0,
        scaling_factor=1.0,
        shifted_anchor_conc=15.0,
        min_conc=5.0,
        max_conc=30.0,
        solubility_limit_mM=500.0,
        solubility_ceiling_mM=400.0,
        is_capped_by_solubility=False,
        electrolyte_adjustment_rationale="Unit test anchor.",
    )


def _make_sample_plan_and_schedule(
    round_num: int = 0,
    prefix: str = "S",
    vial_prefix: str = "A",
    count: int = 3,
    name: str = "Sorbitol",
    salt: str = "Zn(OTf)2",
) -> tuple[DoEPlan, DispensingSchedule]:
    anchor = _make_sample_anchor(name=name, salt=salt)
    forms: List[FormulationPoint] = []
    vials: List[RoboticVial] = []
    for idx in range(count):
        sid = f"{prefix}{idx + 1:02d}"
        vid = f"{vial_prefix}{idx + 1}"
        add_c = 5.0 * (idx + 1)
        salt_c = 1.5 + 0.5 * idx
        forms.append(
            FormulationPoint(
                sample_id=sid,
                additive_conc_mM=add_c,
                salt_conc_M=salt_c,
                point_type="lhs" if round_num == 0 else "bo_candidate",
                coordinate=vid,
            )
        )
        vials.append(
            RoboticVial(
                vial_id=vid,
                sample_id=sid,
                rack_format="24-vial rack",
                row=vial_prefix,
                col=idx + 1,
                additive_conc_mM=add_c,
                salt_conc_M=salt_c,
                additive_stock_uL=100.0 * (idx + 1),
                salt_stock_uL=800.0,
                water_uL=1100.0 - 100.0 * (idx + 1),
                target_volume_uL=2000.0,
            )
        )
    plan = DoEPlan(
        plan_id=f"plan_r{round_num}",
        additive_name=name,
        target_electrolyte_salt=salt,
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=[1.0, 3.0],
        method="lhs" if round_num == 0 else "bayesian",
        anchor=anchor,
        parameters=[],
        formulations=forms,
        electrolyte_adjustment_rationale="Unit test plan.",
        iteration_round=round_num,
    )
    sched = DispensingSchedule(
        schedule_id=f"sched_r{round_num}",
        target_electrolyte_salt=salt,
        electrolyte_adjustment_rationale="Unit test schedule.",
        rack_format="24-vial rack",
        total_vials=len(vials),
        total_volume_per_vial_uL=2000.0,
        additive_stock_conc_mM=150.0,
        salt_stock_name=f"3.0 M {salt} Stock",
        salt_stock_conc_M=3.0,
        vials=vials,
        iteration_round=round_num,
    )
    return plan, sched


def _make_symmetric_report(
    sample_id: str = "S01",
    *,
    lifespan_h: float = 120.0,
    overpot_mv: float = 28.0,
    shorted: bool = False,
    failure_cycle: int | None = None,
) -> ElectrochemicalAnalysisReport:
    symm = SymmetricCellAnalysis(
        total_cycles=1 if failure_cycle == 1 else 60,
        total_lifespan_hours=lifespan_h,
        mean_overpotential_mv=0.0 if failure_cycle == 1 else overpot_mv,
        mean_hysteresis_mv=0.0 if failure_cycle == 1 else overpot_mv * 1.1,
        short_circuit_detected=shorted,
        failure_mode="dendritic_short" if shorted else "none",
        failure_cycle=failure_cycle,
        active_cycling_metrics={
            "active_cycles": 0 if failure_cycle == 1 else 60,
            "active_lifespan_hours": 0.0 if failure_cycle == 1 else lifespan_h,
            "mean_overpotential_mv": None if failure_cycle == 1 else overpot_mv,
            "mean_hysteresis_mv": None if failure_cycle == 1 else overpot_mv * 1.1,
        },
        total_test_summary={
            "nominal_duration_hours": lifespan_h,
            "total_data_points": 4,
            "failure_mode": "dendritic_short" if shorted else "none",
            "failure_cycle": failure_cycle,
            "short_circuit_detected": shorted,
        },
    )
    return ElectrochemicalAnalysisReport(
        sample_id=sample_id,
        file_source=f"{sample_id}.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=NormalizedElectrochemicalData(
            time_s=[0.0, 3600.0, 7200.0, lifespan_h * 3600.0],
            display_time=[0.0, 1.0, 2.0, lifespan_h],
            voltage_v=[0.03, -0.03, 0.028, -0.028],
            current_ma=[1.13, -1.13, 1.13, -1.13],
            current_density_ma_cm2=[1.0, -1.0, 1.0, -1.0],
            time_unit="h",
        ),
        symmetric_cell=symm,
    )


# ---------------------------------------------------------------------------
# 1. Architectural Guardrails: CC <= 25, CQ1a-04 Delegation, CQ1a-05 & CQ1a-07
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_ref13_complexity_mypy_streamlit_free_and_cq1a04_cq1a05_guards():
    # Every top-level helper in app.py and every function in ui/state/* & ui/services/* has CC <= 25
    app_src = APP_PATH.read_text(encoding="utf-8")
    app_tree = ast.parse(app_src)
    for node in app_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cc = _mccabe_cc(node)
            assert cc <= 25, f"app.py::{node.name} has CC={cc} (> 25)"

    for mod_path in (
        *sorted((UI_DIR / "state").glob("*.py")),
        *sorted((UI_DIR / "services").glob("*.py")),
        *sorted((UI_DIR / "tabs").glob("*.py")),
    ):
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cc = _mccabe_cc(node)
                assert cc <= 25, f"{mod_path.relative_to(ROOT_DIR)}::{node.name} has CC={cc} (> 25)"

    # ui/services/bo_ledger.py must remain strictly Streamlit-free
    bo_ledger_src = (UI_DIR / "services" / "bo_ledger.py").read_text(encoding="utf-8")
    bo_ledger_tree = ast.parse(bo_ledger_src)
    for node in ast.walk(bo_ledger_tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "streamlit" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "streamlit"

    # app.py, ui/state/*, ui/services/*, and ui/tabs/* must NOT be in mypy ignore_errors
    pyproject = tomllib.loads((ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    ignored_modules: List[str] = []
    for ov in pyproject.get("tool", {}).get("mypy", {}).get("overrides", []):
        if ov.get("ignore_errors") is True:
            mod = ov.get("module", [])
            ignored_modules.extend([mod] if isinstance(mod, str) else list(mod))
    assert "app" not in ignored_modules
    assert not any(m.startswith(("ui.state", "ui.services", "ui.tabs")) for m in ignored_modules)

    # CQ1a-04: Tab 3 formulation pipeline + all 7 Tab 3/4/1 Plotly builders wired with zero inline bypasses
    tab_sources = [p.read_text(encoding="utf-8") for p in sorted((UI_DIR / "tabs").glob("*.py"))]
    ui_render_src = "\n".join([app_src, *tab_sources])
    for symbol in (
        "sync_custom_formulation_pipeline(",
        "create_doe_design_figure(",
        "create_ot2_heatmap_figure(",
        "create_symmetric_figures(",
        "create_asymmetric_figures(",
        "create_full_cell_figures(",
        "create_generic_figures(",
        "create_pareto_figure(",
    ):
        assert symbol in ui_render_src, f"Expected {symbol} delegation in app.py / ui/tabs/*"

    for forbidden in (
        "ConcentrationAnchorEngine",
        "DoEEngine",
        "RoboticDispenserEngine",
        "go.Figure",
        "go.Scatter",
        "go.Heatmap",
        "active_cycling_metrics",
    ):
        assert forbidden not in ui_render_src, f"Forbidden inline bypass/duplication '{forbidden}' found in app.py / ui/tabs/*"

    # CQ1a-05: Both Batch PDF Apply helpers delegate through shared _commit_batch_pdf_candidate -> apply_candidate_to_session
    tab2_src = (UI_DIR / "tabs" / "tab2_discovery.py").read_text(encoding="utf-8")
    tab2_tree = ast.parse(tab2_src)
    func_map = {
        node.name: ast.get_source_segment(tab2_src, node) or ""
        for node in tab2_tree.body
        if isinstance(node, ast.FunctionDef)
    }
    assert "_commit_batch_pdf_candidate(" in func_map["_apply_batch_pdf_additive"]
    assert "_commit_batch_pdf_candidate(" in func_map["_apply_batch_pdf_suggested"]
    assert "apply_candidate_to_session(" in func_map["_commit_batch_pdf_candidate"]
    assert "sync_custom_formulation_pipeline(" not in func_map["_apply_batch_pdf_additive"]
    assert "sync_custom_formulation_pipeline(" not in func_map["_apply_batch_pdf_suggested"]


@pytest.mark.unit
def test_ref13_cq1a07_dead_session_keys_removed_and_live_keys_intact():
    dead_keys = (
        "adaptive_samples_per_round",
        "batch_extracted_additives",
        "sync_hide_formulation_reminder_storage",
        "last_selected_technique",
        "literature_last_search_status",
        "uploaded_cycler_name",
    )
    all_ui_files = [APP_PATH, *sorted(UI_DIR.rglob("*.py"))]
    combined = ""
    for path in all_ui_files:
        src = path.read_text(encoding="utf-8")
        combined += "\n" + src
        rel = path.relative_to(ROOT_DIR)
        for key in dead_keys:
            assert key not in src, f"Dead CQ1a-07 session key '{key}' still present in {rel}"

    # Live tested keys remain intact
    assert "paper_search_offset" in combined
    assert "suggested_candidates" in combined


# ---------------------------------------------------------------------------
# 2. `ui.state.session` Unit Contracts
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_ref13_session_init_normalization_mode_sync_and_language_retention():
    from ui.state.session import (
        LANGUAGE_RETENTION_WIDGET_KEYS,
        init_session_state,
        retain_localized_widget_keys,
        sync_mode_namespaces,
    )

    # Defaults, clamping, and legacy strategy migration
    ss: Dict[str, Any] = {
        "app_language": "es",
        "app_operating_mode": "invalid",
        "selected_target_salt": "UnknownSalt",
        "doe_method": "grid_invalid",
        "num_doe_samples": 99,
        "al_strategy_code": "fastest",
        "rack_format": "384-well",
        "total_vol_ul": 99999.0,
        "bo_batch_size": 0,
        "bo_objective_profile": "UnknownProfile",
        "closed_loop_iterations": 10,
    }
    init_session_state(ss)
    assert ss["app_language"] == "en"
    assert ss["app_operating_mode"] == "custom"
    assert ss["_active_tab_id"] == "discovery"
    assert ss["selected_target_salt"] == "Zn(OTf)2"
    assert ss["doe_method"] == "lhs"
    assert ss["num_doe_samples"] == 12
    assert ss["al_strategy_code"] == "exploration"
    assert ss["rack_format"] == "24-vial rack"
    assert ss["total_vol_ul"] == pytest.approx(10000.0)
    assert ss["bo_batch_size"] == 1
    assert ss["bo_objective_profile"] == "Zn||Zn"
    assert ss["closed_loop_iterations"] == 4

    ss_ref: Dict[str, Any] = {"al_strategy_code": "exploitation", "app_operating_mode": "demo"}
    init_session_state(ss_ref)
    assert ss_ref["al_strategy_code"] == "refine"
    assert ss_ref["_active_tab_id"] == "run"

    # Mode namespace isolation: demo <-> custom never leaks plans or schedules
    demo_plan, demo_sched = _make_sample_plan_and_schedule(name="DemoAdd")
    custom_plan, custom_sched = _make_sample_plan_and_schedule(name="CustomAdd")
    ns: Dict[str, Any] = {
        "app_operating_mode": "custom",
        "_last_operating_mode": "demo",
        "extracted_formulation_plan": demo_plan,
        "extracted_dispensing_schedule": demo_sched,
        "custom_formulation_plan": custom_plan,
        "custom_dispensing_schedule": custom_sched,
    }
    sync_mode_namespaces(ns)
    assert ns["demo_formulation_plan"] is demo_plan
    assert ns["extracted_formulation_plan"] is custom_plan
    assert ns["_last_operating_mode"] == "custom"

    # Switching back to demo restores demo namespace cleanly
    ns["app_operating_mode"] = "demo"
    sync_mode_namespaces(ns)
    assert ns["extracted_formulation_plan"] is demo_plan
    assert ns["extracted_dispensing_schedule"] is demo_sched
    assert ns["_last_operating_mode"] == "demo"

    # Language switch retention tracks transitions and preserves mounted/unmounted widget keys
    class _TrackDict(dict):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.writes: List[str] = []

        def __setitem__(self, k: str, v: Any) -> None:
            self.writes.append(k)
            super().__setitem__(k, v)

    tracked = _TrackDict({LANGUAGE_RETENTION_WIDGET_KEYS[0]: "custom", LANGUAGE_RETENTION_WIDGET_KEYS[3]: "ZnSO4"})
    assert retain_localized_widget_keys("en", tracked) is False
    assert retain_localized_widget_keys("en", tracked) is False
    tracked.writes.clear()
    assert retain_localized_widget_keys("fr", tracked) is True
    assert tracked["_lang_changed_this_run"] is True
    assert LANGUAGE_RETENTION_WIDGET_KEYS[0] in tracked.writes
    assert LANGUAGE_RETENTION_WIDGET_KEYS[3] in tracked.writes


# ---------------------------------------------------------------------------
# 3. `ui.state.caches` Bounded Caches & Deterministic Hashers
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_ref13_cache_hashers_and_bounded_cache_decorators():
    from ui.state.caches import (
        EXPORT_HASH_FUNCS,
        _hash_analysis_report,
        _hash_campaign_result,
        _hash_dispensing_schedule,
        _hash_doe_plan,
        _hash_mined_records,
    )

    plan, sched = _make_sample_plan_and_schedule()
    assert set(EXPORT_HASH_FUNCS.keys()) == {
        DoEPlan,
        DispensingSchedule,
        ElectrochemicalAnalysisReport,
        CampaignResult,
    }
    assert _hash_doe_plan(plan) == plan.model_dump_json()
    assert _hash_dispensing_schedule(sched) == sched.model_dump_json()

    # Analysis report hash detects voltage, current density, and geometry changes
    rep_a = _make_symmetric_report("S01", lifespan_h=100.0, overpot_mv=25.0)
    rep_b = rep_a.model_copy(deep=True)
    assert _hash_analysis_report(rep_a) == _hash_analysis_report(rep_b)

    rep_b.geometry = ElectrodeGeometry(area_cm2=2.0)
    assert _hash_analysis_report(rep_a) != _hash_analysis_report(rep_b)

    rep_c = rep_a.model_copy(deep=True)
    assert rep_c.processed_data is not None
    rep_c.processed_data.current_density_ma_cm2 = [2.0, -2.0, 2.0, -2.0]
    assert _hash_analysis_report(rep_a) != _hash_analysis_report(rep_c)

    # Campaign hash detects cell score changes
    cell_a = FormulatedCellResult(
        sample_id="S01",
        vial_id="A1",
        additive_conc_mM=5.0,
        salt_conc_M=1.5,
        target_volume_uL=2000.0,
        analysis_report=rep_a,
        performance_score=50.0,
    )
    camp_a = CampaignResult(
        campaign_id="c1",
        target_salt="Zn(OTf)2",
        formulation_plan=plan,
        formulation_plans=[plan],
        dispensing_schedule=sched,
        dispensing_schedules=[sched],
        cell_results=[cell_a],
        output_dir="in-memory (session)",
    )
    camp_b = camp_a.model_copy(deep=True)
    camp_b.cell_results[0].performance_score = 75.0
    assert _hash_campaign_result(camp_a) != _hash_campaign_result(camp_b)

    # Mined records hash handles both Mapping and attribute objects deterministically
    obj_paper = SimpleNamespace(paper_id="W10", doi="10.1000/x", title="Study X")
    obj_add = SimpleNamespace(
        name="Glycine",
        smiles="NCC(=O)O",
        optimal_concentration=SimpleNamespace(value=10.0, unit="mM"),
        battery_context=SimpleNamespace(baseline_electrolyte="2 M ZnSO4"),
        extraction_method="gemini",
    )
    h1 = _hash_mined_records([{"paper": obj_paper, "additives": [obj_add], "suggested_analogue": SimpleNamespace(name="Alanine")}])
    h2 = _hash_mined_records([{"paper": {"paper_id": "W10", "doi": "10.1000/x", "title": "Study X"}, "additives": [obj_add], "suggested_analogue": SimpleNamespace(name="Alanine")}])
    assert len(h1) == 64 and h1 == h2

    # Every @st.cache_data decorator in ui/state/caches.py must define both max_entries and ttl
    caches_tree = ast.parse((UI_DIR / "state" / "caches.py").read_text(encoding="utf-8"))
    cache_decs = 0
    for node in caches_tree.body:
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "cache_data":
                    cache_decs += 1
                    kw_names = {kw.arg for kw in dec.keywords if kw.arg}
                    assert {"max_entries", "ttl"}.issubset(kw_names), (
                        f"Unbounded @st.cache_data on {node.name}: {kw_names}"
                    )
    assert cache_decs >= 16


# ---------------------------------------------------------------------------
# 4. `ui.services.bo_ledger` Pure Domain & BO Service Contracts
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_ref13_demo_campaign_run_config_and_tempdir_dispatch():
    from ui.services.bo_ledger import (
        DemoCampaignRunConfig,
        _run_demo_campaign_in_tempdir,
        run_demo_campaign_in_tempdir,
    )

    plan, sched = _make_sample_plan_and_schedule()
    fake_result = CampaignResult(
        campaign_id="demo_unit",
        target_salt="Zn(OTf)2",
        formulation_plan=plan,
        formulation_plans=[plan],
        dispensing_schedule=sched,
        dispensing_schedules=[sched],
        cell_results=[],
        output_dir="tmp_path",
    )

    cfg_closed = DemoCampaignRunConfig(
        is_demo=True,
        additive_name="Sorbitol",
        published_conc_mM=15.0,
        smiles="OCC(O)CO",
        parent_electrolyte="2 M ZnSO4",
        target_salt="Zn(OTf)2",
        doe_method="lhs",
        num_doe_samples=3,
        closed_loop_iterations=2,
        bo_batch_size=2,
        rack_format="24-vial rack",
        total_volume_uL=2000.0,
        seed=42,
        al_strategy="balanced",
        enforce_stock_balance=True,
        enforce_min_pipette=True,
    )
    with patch("ui.services.bo_ledger.MAPOrchestrator") as mock_orch_cls:
        mock_orch = MagicMock()
        mock_orch.run_closed_loop_campaign.return_value = fake_result.model_copy(deep=True)
        mock_orch.run_full_campaign.return_value = fake_result.model_copy(deep=True)
        mock_orch_cls.return_value = mock_orch

        res_cl = run_demo_campaign_in_tempdir(cfg_closed)
        assert res_cl.output_dir == "in-memory (session)"
        assert mock_orch.run_closed_loop_campaign.call_count == 1
        assert mock_orch.run_full_campaign.call_count == 0

        # Single-iteration config dispatches to run_full_campaign; legacy kwargs wrapper works identically
        res_single = _run_demo_campaign_in_tempdir(
            **{**cfg_closed.__dict__, "closed_loop_iterations": 1}
        )
        assert res_single.output_dir == "in-memory (session)"
        assert mock_orch.run_full_campaign.call_count == 1


@pytest.mark.unit
def test_ref13_ledger_coercion_masking_import_matching_and_ot2_builders(caplog):
    from ui.services.bo_ledger import (
        _build_observation_from_row_fields,
        _coerce_ledger_observations,
        _editor_dataframe_to_ledger,
        _import_lab_results_to_ledger,
        _ledger_digest,
        _ledger_to_editor_dataframe,
        _match_filename_to_vial,
        _seed_pending_observations_from_schedule,
        build_bo_candidates_table_rows,
        build_ot2_dispensing_rows,
        build_ot2_vial_meta,
    )

    plan, sched = _make_sample_plan_and_schedule(round_num=0, count=3)
    pending = _seed_pending_observations_from_schedule(plan, sched)
    assert len(pending) == 3 and all(o.status == "pending_cycling" for o in pending)

    # Malformed dict entry logs a warning and is skipped cleanly (CQ1a-01)
    with caplog.at_level(logging.WARNING, logger="ui.services.bo_ledger"):
        coerced = _coerce_ledger_observations([pending[0], {"sample_id": None, "additive_conc_mM": "bad"}])
    assert len(coerced) == 1
    assert any("malformed ledger observation" in rec.message.lower() for rec in caplog.records)

    # Cycle-1 short overpotential masking on Zn||Zn and Zn||Cu
    obs_zn_c1, masked_zn = _build_observation_from_row_fields(
        sample_id="S01",
        vial_id="A1",
        iteration_round=0,
        additive_conc_mM=5.0,
        salt_conc_M=1.5,
        obj1_val=1.0,
        obj2_val=3.2,
        ui_status="shorted",
        profile="Zn||Zn",
    )
    assert masked_zn is True and obs_zn_c1.is_viable is False and obs_zn_c1.objectives["mean_overpotential_mv"] is None

    obs_cu_c1, masked_cu = _build_observation_from_row_fields(
        sample_id="S02",
        vial_id="A2",
        iteration_round=0,
        additive_conc_mM=10.0,
        salt_conc_M=2.0,
        obj1_val=0.0,
        obj2_val=18.5,
        ui_status="shorted",
        profile="Zn||Cu",
    )
    assert masked_cu is True and obs_cu_c1.objectives["mean_nucleation_overpotential_mv"] is None

    # Editor round-trip preserves digest stability
    df_edit = _ledger_to_editor_dataframe(pending, "Zn||Zn")
    df_edit.loc[1, "Active Lifespan (h)"] = 145.0
    df_edit.loc[1, "Mean Overpotential (mV)"] = 26.5
    df_edit.loc[1, "status"] = "viable"
    parsed_obs, masked_n = _editor_dataframe_to_ledger(df_edit, pending, "Zn||Zn")
    assert masked_n == 0 and parsed_obs[1].is_viable is True
    assert len(_ledger_digest(parsed_obs)) == 64 and _ledger_digest(parsed_obs) != _ledger_digest(pending)

    # CSV & XLSX import + unsupported extension guard
    csv_raw = b"sample_id,vial_id,lifespan,overpotential,status\nS01,A1,0.5,2.0,shorted\nS03,A3,180,24.0,right_censored\n"
    merged_csv, n_imp, n_mask = _import_lab_results_to_ledger(csv_raw, "r0.csv", parsed_obs, "Zn||Zn")
    assert (n_imp, n_mask) == (2, 1) and merged_csv[2].is_censored is True

    xlsx_buf = io.BytesIO()
    pd.DataFrame([{"sample_id": "S02", "Active Lifespan (h)": 160.0, "Mean Overpotential (mV)": 25.0, "status": "viable"}]).to_excel(xlsx_buf, index=False)
    merged_xlsx, n_imp_x, _ = _import_lab_results_to_ledger(xlsx_buf.getvalue(), "r0.xlsx", merged_csv, "Zn||Zn")
    assert n_imp_x == 1 and merged_xlsx[1].objectives["active_lifespan_hours"] == pytest.approx(160.0)

    with pytest.raises(ValueError, match="Unsupported"):
        _import_lab_results_to_ledger(b"data", "bad.txt", merged_csv, "Zn||Zn")

    # Filename-to-vial matching prioritizes pending vials and normalizes S1 -> S01
    m_sid = _match_filename_to_vial("ZnZn_S1_2mA.csv", pending, plan, sched)
    assert m_sid is not None and m_sid["sample_id"] == "S01" and m_sid["matched_by"] == "sample_id"
    m_vid = _match_filename_to_vial("plate_A2_run.mpt", pending, plan, sched)
    assert m_vid is not None and m_vid["vial_id"] == "A2" and m_vid["matched_by"] == "vial_id"
    assert _match_filename_to_vial("random_control.csv", pending, plan, sched) is None

    # OT-2 vial metadata, dispensing table rows, and BO candidate table rows
    vial_meta = build_ot2_vial_meta([sched], merged_xlsx, None, False)
    assert vial_meta["A1"] == ("S01", 0)
    ot2_rows = build_ot2_dispensing_rows(plan, sched, vial_meta)
    assert len(ot2_rows) == 3 and ot2_rows[0]["Vial"] == "A1" and ot2_rows[0]["Feasible"] == "✅ Yes"

    diag = BODiagnostics(
        iteration_round=1,
        strategy="balanced",
        acquisition_function="qNEHVI",
        candidates=[
            BOCandidateSuggestion(
                sample_id="R1_S01",
                additive_conc_mM=12.5,
                salt_conc_M=2.2,
                predicted_means={"active_lifespan_hours": 170.0},
                predicted_stds={"active_lifespan_hours": 15.0},
                viability_probability=0.92,
                acquisition_value=0.4512,
                acquisition_name="qNEHVI",
                rationale="High expected lifespan.",
            )
        ],
    )
    cand_rows = build_bo_candidates_table_rows(
        diag,
        sched,
        [("active_lifespan_hours", "Active Lifespan (h)", "%.1f", ())],
    )
    assert len(cand_rows) == 1 and "170.00 ± 15.00" in cand_rows[0]["Pred Active Lifespan (h)"]


@pytest.mark.unit
def test_ref13_tell_preview_snapshot_restore_and_custom_dossier_builder():
    from map_orchestrator import MAPOrchestrator
    from ui.services.bo_ledger import (
        _build_custom_bo_campaign_result,
        _build_slim_observation_from_report,
        _campaign_matches_active_plan,
        _extract_tell_preview_from_report,
        _merge_round_plans,
        _merge_round_schedules,
        _restore_wetlab_snapshot_to_session,
        _upsert_observations_into_ledger,
        build_batch_tell_rows,
        build_tab3_plan_signature,
        build_tell_vial_choices,
    )

    plan_r0, sched_r0 = _make_sample_plan_and_schedule(round_num=0, prefix="S", vial_prefix="A", count=3)
    plan_r1, sched_r1 = _make_sample_plan_and_schedule(round_num=1, prefix="R1_S", vial_prefix="B", count=1)

    merged_plan = _merge_round_plans([plan_r0, plan_r1])
    merged_sched = _merge_round_schedules([sched_r0, sched_r1])
    assert merged_plan is not None and len(merged_plan.formulations) == 4
    assert merged_sched is not None and merged_sched.total_vials == 4

    # Tell preview + slim observation (symmetric survivor + auxiliary EIS merge into extra_metrics)
    rep_surv = _make_symmetric_report("S01", lifespan_h=150.0, overpot_mv=24.0, shorted=False)
    prev_surv = _extract_tell_preview_from_report(rep_surv)
    assert prev_surv["suggested_profile"] == "Zn||Zn" and prev_surv["is_viable"] is True

    obs_surv = _build_slim_observation_from_report(
        report=rep_surv,
        sample_id="S01",
        vial_id="A1",
        iteration_round=0,
        additive_conc_mM=5.0,
        salt_conc_M=1.5,
        right_censored=True,
        source_filename="S01.csv",
        source_sha256="a" * 64,
        active_bo_profile="Zn||Zn",
    )
    assert obs_surv.status == "censored" and obs_surv.is_censored is True and obs_surv.censor_bound_hours == pytest.approx(150.0)

    # Auxiliary EIS measurement on the same cell merges into extra_metrics without clobbering Zn||Zn objectives
    rep_eis = ElectrochemicalAnalysisReport(
        sample_id="S01",
        file_source="S01_eis.csv",
        technique=ElectrochemicalTechnique.EIS,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=NormalizedElectrochemicalData(
            time_s=[],
            display_time=[],
            voltage_v=[],
            current_ma=[],
            metadata={"z_real_ohm": [5.0, 25.0], "z_imag_ohm": [-1.0, -12.0], "frequency_hz": [1e4, 1.0]},
        ),
        eis=EISAnalysis(
            solution_resistance_rs_ohm=5.0,
            charge_transfer_resistance_rct_ohm=20.0,
            asr_rs_ohm_cm2=5.65,
            asr_rct_ohm_cm2=22.6,
            characteristic_frequency_hz=120.0,
        ),
    )
    obs_merged_eis = _build_slim_observation_from_report(
        report=rep_eis,
        sample_id="S01",
        vial_id="A1",
        iteration_round=0,
        additive_conc_mM=5.0,
        salt_conc_M=1.5,
        right_censored=False,
        source_filename="S01_eis.csv",
        source_sha256="b" * 64,
        active_bo_profile="Zn||Zn",
        existing_obs=obs_surv,
    )
    assert obs_merged_eis.objectives["active_lifespan_hours"] == pytest.approx(150.0)
    assert obs_merged_eis.extra_metrics["asr_rct_ohm_cm2"] == pytest.approx(22.6)

    rep_c1 = _make_symmetric_report("S02", lifespan_h=0.5, overpot_mv=2.0, shorted=True, failure_cycle=1)
    obs_c1 = _build_slim_observation_from_report(
        report=rep_c1,
        sample_id="S02",
        vial_id="A2",
        iteration_round=0,
        additive_conc_mM=10.0,
        salt_conc_M=2.0,
        right_censored=False,
        source_filename="S02.csv",
        source_sha256="c" * 64,
        active_bo_profile="Zn||Zn",
    )
    assert obs_c1.is_viable is False and obs_c1.objectives["mean_overpotential_mv"] is None

    ledger = _upsert_observations_into_ledger([], [obs_surv, obs_c1])
    choices, def_lbl = build_tell_vial_choices(ledger, merged_plan, merged_sched, {"sample_id": "S01", "vial_id": "A1"})
    assert def_lbl.startswith("S01 (A1") and choices[-1][1] is None
    batch_rows = build_batch_tell_rows(
        [{"filename": "Cell_S01.csv", "report": rep_surv, "sha256": "a" * 64}],
        ledger,
        merged_plan,
        merged_sched,
    )
    assert len(batch_rows) == 1 and batch_rows[0]["Sample ID"] == "S01"

    # Snapshot export -> _restore_wetlab_snapshot_to_session round-trip
    snap_dict = MAPOrchestrator().export_campaign_snapshot(
        anchor=plan_r0.anchor,
        observations=ledger,
        constraints=None,
        round_plans=[plan_r0, plan_r1],
        round_schedules=[sched_r0, sched_r1],
        target_salt="Zn(OTf)2",
        al_strategy="exploration",
        metadata={"bo_objective_profile": "Zn||Zn"},
    )
    restored_ss: Dict[str, Any] = {}
    restored_snap = _restore_wetlab_snapshot_to_session(json.dumps(snap_dict), restored_ss)
    assert restored_snap.target_salt == "Zn(OTf)2"
    assert restored_ss["custom_additive_name"] == "Sorbitol"
    assert restored_ss["al_strategy_code"] == "exploration"
    assert len(restored_ss["bo_campaign_ledger"]) == 2
    assert restored_ss["_custom_tab3_plan_sig"] == build_tab3_plan_signature(
        additive_name="Sorbitol",
        smiles=plan_r0.anchor.smiles or "",
        published_conc_mM=15.0,
        parent_electrolyte="2 M ZnSO4",
        target_salt="Zn(OTf)2",
        doe_method="lhs",
        num_doe_samples=3,
        rack_format="24-vial rack",
        total_vol_ul=2000.0,
        enforce_stock_balance=True,
        enforce_min_pipette=True,
    )

    # Custom BO dossier builder (both with round plans and ad-hoc without round plans)
    dossier = _build_custom_bo_campaign_result(restored_ss)
    assert dossier is not None
    assert dossier.best_sample_id == "S01"
    assert "S01" in dossier.pareto_sample_ids
    assert _campaign_matches_active_plan(dossier, plan_r0.anchor, plan_r0, "lhs", 3) is True
    assert _campaign_matches_active_plan(dossier, plan_r0.anchor, plan_r0, "sobol", 3) is False

    adhoc_ss: Dict[str, Any] = {
        "bo_campaign_ledger": ledger,
        "selected_target_salt": "Zn(OTf)2",
        "custom_additive_name": "AdHocAdd",
        "bo_objective_profile": "Zn||Zn",
    }
    adhoc_dossier = _build_custom_bo_campaign_result(adhoc_ss)
    assert adhoc_dossier is not None
    assert adhoc_dossier.dispensing_schedule.total_vials == 2
    assert all(v.is_feasible for v in adhoc_dossier.dispensing_schedule.vials)
