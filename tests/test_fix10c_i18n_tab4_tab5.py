"""FIX-10c Regression Suite: Tab 4 & Tab 5 i18n, Remaining alt= Strings, & Full Wave C 3-Locale Parity."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import string
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import pytest

from localization import get_text
from models import (
    ActiveCyclingMetrics,
    CampaignResult,
    ConcentrationAnchor,
    CVAnalysis,
    DispensingSchedule,
    DoEPlan,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    FormulatedCellResult,
    FullCellAnalysis,
    LSVAnalysis,
    NormalizedElectrochemicalData,
    OptimizationObservation,
    SymmetricCellAnalysis,
    TotalTestSummary,
)
from ui.tabs import tab4_analysis, tab5_summary

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT_DIR / "app.py")
LOCALES_DIR = ROOT_DIR / "locales"
HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^>]*)?>")


def _extract_placeholders(text: str) -> set[str]:
    return {field for _, field, _, _ in string.Formatter().parse(text) if field is not None}


def _extract_html_tags(text: str) -> list[str]:
    return sorted(tag.lower().split()[0].rstrip(">") for tag in HTML_TAG_RE.findall(text))


def _cyclomatic_complexity(node: ast.AST) -> int:
    c = 1
    for n in ast.walk(node):
        if isinstance(
            n,
            (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp, ast.comprehension),
        ):
            c += 1
        elif isinstance(n, ast.BoolOp):
            c += len(n.values) - 1
    return c


def _make_symmetric_report(
    *,
    sample_id: str = "S_SYMM",
    short_detected: bool = True,
    failure_time: float | None = 60.0,
    failure_cycle: int | None = 30,
    failure_mode: str = "dendritic_short",
) -> ElectrochemicalAnalysisReport:
    return ElectrochemicalAnalysisReport(
        sample_id=sample_id,
        file_source=f"{sample_id}.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=NormalizedElectrochemicalData(
            time_s=[0.0, 3600.0, 7200.0, 10800.0],
            display_time=[0.0, 1.0, 2.0, 3.0],
            time_unit="h",
            voltage_v=[0.03, -0.03, 0.03, -0.03],
            current_ma=[1.0, -1.0, 1.0, -1.0],
        ),
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=40,
            total_lifespan_hours=80.0,
            mean_overpotential_mv=31.2,
            mean_hysteresis_mv=62.4,
            short_circuit_detected=short_detected,
            failure_cycle=failure_cycle,
            failure_time_hours=failure_time,
            failure_mode=failure_mode,
            active_cycling_metrics=ActiveCyclingMetrics(
                active_lifespan_hours=60.0 if failure_time is not None else 80.0,
                active_cycles=30 if failure_cycle is not None else 40,
                mean_overpotential_mv=31.2,
                mean_hysteresis_mv=62.4,
            ),
            total_test_summary=TotalTestSummary(
                nominal_duration_hours=80.0,
                failure_mode=failure_mode,
                failure_time_hours=failure_time,
                failure_cycle=failure_cycle,
                short_circuit_detected=short_detected,
            ),
        ),
    )


def _make_demo_campaign(
    *,
    solubility_ceiling_mM: float | None = 25.0,
    is_capped: bool = True,
    rack_format: str = "24-vial rack",
    with_best_report: bool = True,
) -> CampaignResult:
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
        min_conc=2.0,
        max_conc=25.0,
        electrolyte_adjustment_rationale="Baseline anchor.",
        solubility_ceiling_mM=solubility_ceiling_mM,
        is_capped_by_solubility=is_capped,
    )
    plan0 = DoEPlan(
        plan_id="PLAN_R0",
        additive_name="Sorbitol",
        target_electrolyte_salt="ZnSO4",
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=(1.0, 3.0),
        method="lhs",
        iteration_round=0,
        anchor=anchor,
        parameters=[],
        formulations=[],
        electrolyte_adjustment_rationale="Baseline anchor.",
    )
    plan1 = plan0.model_copy(update={"plan_id": "PLAN_R1", "method": "bayesian_optimization", "iteration_round": 1})
    sched0 = DispensingSchedule(
        schedule_id="SCHED_R0",
        target_electrolyte_salt="ZnSO4",
        electrolyte_adjustment_rationale="Baseline anchor.",
        rack_format=rack_format,
        total_vials=2,
        total_volume_per_vial_uL=1000.0,
        additive_stock_conc_mM=200.0,
        salt_stock_conc_M=3.0,
        salt_stock_name="ZnSO4 Stock",
        iteration_round=0,
        default_aspiration_rate_ul_s=50.0,
        default_dispense_rate_ul_s=50.0,
        vials=[],
    )
    sched1 = sched0.model_copy(update={"schedule_id": "SCHED_R1", "iteration_round": 1})
    rep = _make_symmetric_report(sample_id="S02", short_detected=False, failure_time=None, failure_cycle=None, failure_mode="none")
    best_cell = FormulatedCellResult(
        sample_id="S02",
        vial_id="A2",
        iteration_round=1,
        additive_conc_mM=12.5,
        salt_conc_M=2.0,
        performance_score=88.5,
        status="viable",
        analysis_report=rep if with_best_report else None,
        metadata={"is_viable": True},
    )
    return CampaignResult(
        campaign_id="CMP_FIX10C",
        target_salt="ZnSO4",
        output_dir="",
        total_iterations=2,
        formulation_plan=plan1,
        formulation_plans=[plan0, plan1],
        dispensing_schedule=sched1,
        dispensing_schedules=[sched0, sched1],
        cell_results=[best_cell],
        pareto_optimal_candidates=[best_cell],
        best_candidate=best_cell,
        best_sample_id="S02",
        history=[
            {
                "iteration_round": 0,
                "method": "lhs",
                "al_strategy": "balanced",
                "acquisition_function": "sobol_cold_start",
                "bo_solve_time_ms": 12.4,
                "new_samples": 4,
                "total_cells": 4,
                "n_viable": 3,
                "n_pareto": 2,
                "pareto_hypervolume": 0.4125,
                "best_sample_id": "S01",
                "best_score": 72.1,
            },
            {
                "iteration_round": 1,
                "method": "bayesian_optimization",
                "al_strategy": "exploration",
                "acquisition_function": "Exact 2D EHVI",
                "bo_solve_time_ms": 48.2,
                "new_samples": 2,
                "total_cells": 6,
                "n_viable": 5,
                "n_pareto": 3,
                "pareto_hypervolume": 0.6842,
                "best_sample_id": "S02",
                "best_score": 88.5,
            },
        ],
        observations=[
            OptimizationObservation(
                sample_id="S01",
                vial_id="A1",
                iteration_round=0,
                additive_conc_mM=5.0,
                salt_conc_M=2.0,
                status="viable",
                is_viable=True,
                is_censored=False,
                performance_score=72.1,
                source_filename=None,
            ),
            OptimizationObservation(
                sample_id="S02",
                vial_id="A2",
                iteration_round=1,
                additive_conc_mM=12.5,
                salt_conc_M=2.0,
                status="censored",
                is_viable=True,
                is_censored=True,
                performance_score=88.5,
                source_filename="S02_cycle.csv",
            ),
        ],
    )


# ---------------------------------------------------------------------------
# 1. Full Wave C 3-Locale Parity & Static Hygiene Across Codebase
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_wave_c_full_3_locale_parity_and_static_callsites():
    catalogs = {
        lang: json.loads((LOCALES_DIR / f"{lang}.json").read_text(encoding="utf-8"))
        for lang in ("en", "fr", "zh")
    }
    en, fr, zh = catalogs["en"], catalogs["fr"], catalogs["zh"]

    assert set(en) == set(fr) == set(zh), "Locale key sets diverged across EN/FR/ZH"
    assert len(en) >= 1260

    for k in sorted(en):
        for lang_code, cat in catalogs.items():
            assert isinstance(cat[k], str) and cat[k].strip() != "", f"Empty value for {k} in {lang_code}"
        assert _extract_placeholders(en[k]) == _extract_placeholders(fr[k]) == _extract_placeholders(zh[k]), (
            f"Placeholder mismatch for key {k}"
        )
        assert _extract_html_tags(en[k]) == _extract_html_tags(fr[k]) == _extract_html_tags(zh[k]), (
            f"HTML tag mismatch for key {k}"
        )

    # Every static tr(...) / get_text(...) call in app.py + ui/ + analysis/ + discovery/ + optimization/ + orchestration/
    py_roots = [
        ROOT_DIR / "app.py",
        *sorted((ROOT_DIR / "ui").rglob("*.py")),
        *sorted((ROOT_DIR / "analysis").rglob("*.py")),
        *sorted((ROOT_DIR / "discovery").rglob("*.py")),
        *sorted((ROOT_DIR / "optimization").rglob("*.py")),
        *sorted((ROOT_DIR / "orchestration").rglob("*.py")),
    ]
    checked_calls = 0
    for fp in py_roots:
        tree = ast.parse(fp.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            if fn not in ("tr", "get_text") or not node.args:
                continue
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                key = first.value
                assert key in en, f"Missing locale key {key!r} at {fp.relative_to(ROOT_DIR)}:{node.lineno}"
                ph = _extract_placeholders(en[key])
                kw = {kw_node.arg for kw_node in node.keywords if kw_node.arg and kw_node.arg != "lang"}
                if not any(kw_node.arg is None for kw_node in node.keywords):
                    assert ph == kw, f"Placeholder/kwarg mismatch for {key!r} at {fp.name}:{node.lineno}: {ph} vs {kw}"
                checked_calls += 1
    assert checked_calls >= 500


@pytest.mark.unit
def test_tab4_tab5_hygiene_cc_and_zero_hardcoded_alt_across_ui():
    for fp in (ROOT_DIR / "ui" / "tabs" / "tab4_analysis.py", ROOT_DIR / "ui" / "tabs" / "tab5_summary.py"):
        src = fp.read_text(encoding="utf-8")
        assert "use_container_width" not in src
        assert "st.components.v1" not in src
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                assert _cyclomatic_complexity(node) <= 25, f"{fp.name}:{node.name} CC > 25"

    # Zero hardcoded literal alt= strings anywhere across app.py + ui/ (D2b-07 complete closure)
    for fp in [ROOT_DIR / "app.py", *sorted((ROOT_DIR / "ui").rglob("*.py"))]:
        tree = ast.parse(fp.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "alt":
                        assert not isinstance(kw.value, (ast.Constant, ast.JoinedStr)), (
                            f"Hardcoded alt= literal at {fp.relative_to(ROOT_DIR)}:{node.lineno}"
                        )


# ---------------------------------------------------------------------------
# 2. Pure Unit Helpers: Batch QA Rows, History Rows, Rack Labels (EN/FR/ZH)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("lang", ["en", "fr", "zh"])
def test_tab4_batch_qa_rows_and_option_formatter_localized(lang: str):
    rep_ok = _make_symmetric_report(sample_id="S01", short_detected=False, failure_time=None, failure_cycle=None, failure_mode="none")
    rep_eis = ElectrochemicalAnalysisReport(
        sample_id="EIS_01",
        file_source="EIS_01.mpt",
        technique=ElectrochemicalTechnique.EIS,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=NormalizedElectrochemicalData(),
    )
    batch = [
        {"filename": "bad_file.csv", "sha256": "0" * 64, "report": None, "error": None, "preview": None},
        {"filename": "S01_ok.csv", "sha256": "1" * 64, "report": rep_ok, "error": None, "preview": None},
        {"filename": "EIS_01.mpt", "sha256": "2" * 64, "report": rep_eis, "error": None, "preview": None},
    ]
    rows = tab4_analysis._build_batch_qa_rows(batch, [], None, None, lang=lang)
    assert len(rows) == 3

    # Parse error row localized
    assert rows[0]["Technique"] == get_text("tab4_qa_parse_error", lang=lang)
    assert get_text("tab4_qa_unknown_parse_error", lang=lang) in rows[0]["QA Flags"]

    # Healthy row uses localized OK
    assert rows[1]["QA Flags"] == get_text("bo_qa_ok", lang=lang)

    # EIS row uses localized unsupported flag
    assert rows[2]["QA Flags"] == get_text("tab4_eis_unsupported_qa_flag", lang=lang)

    # Batch option formatter localizes fallback "Parsed" & EIS title
    opt_parsed = tab4_analysis._format_batch_file_option(batch[1], lang=lang)
    assert get_text("tab4_batch_option_parsed", lang=lang) in opt_parsed
    opt_eis = tab4_analysis._format_batch_file_option(batch[2], lang=lang)
    assert get_text("tab4_eis_unsupported_title", lang=lang) in opt_eis


@pytest.mark.unit
@pytest.mark.parametrize("lang", ["en", "fr", "zh"])
def test_tab5_history_and_rack_format_helpers_localized(lang: str):
    assert tab5_summary._format_rack_format_label("24-vial rack", lang=lang) == get_text("rack_24", lang=lang)
    assert tab5_summary._format_rack_format_label("96-well plate", lang=lang) == get_text("rack_96", lang=lang)

    raw_hist = [
        {"iteration_round": 0, "method": "lhs", "al_strategy": "balanced", "acquisition_function": "sobol_cold_start"},
        {"iteration_round": 1, "method": "bayesian_optimization", "al_strategy": "exploration", "acquisition_function": "Exact 2D EHVI"},
        {"iteration_round": 2, "method": "wetlab_bo_ledger", "al_strategy": "exploitation", "acquisition_function": "ParEGO"},
    ]
    formatted = tab5_summary._format_history_rows(raw_hist, lang=lang)
    # Input list must not be mutated
    assert raw_hist[0]["al_strategy"] == "balanced"
    assert formatted[0]["method"] == "LHS"
    assert formatted[0]["al_strategy"] == get_text("bo_strategy_mode_balanced", lang=lang)
    assert formatted[0]["acquisition_function"] == get_text("bo_cold_start_sobol_short", lang=lang)
    assert formatted[1]["method"] == get_text("tab5_hist_method_bo", lang=lang)
    assert formatted[1]["al_strategy"] == get_text("bo_strategy_mode_exploration", lang=lang)
    assert formatted[2]["method"] == get_text("tab5_hist_method_wetlab", lang=lang)
    assert formatted[2]["al_strategy"] == get_text("bo_strategy_mode_exploitation", lang=lang)


# ---------------------------------------------------------------------------
# 3. Tab 4 AppTest EN/FR/ZH: Benchmark Decoupling, Stage Metrics, Panels, Tell & alt=
# ---------------------------------------------------------------------------


@pytest.mark.ui
@pytest.mark.parametrize("lang", ["en", "fr", "zh"])
def test_tab4_demo_benchmark_decoupling_and_stage_metrics_trilingual(lang: str):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=45.0)
    at.session_state["app_language"] = lang
    at.session_state["app_operating_mode"] = "demo"
    at.session_state["_last_operating_mode"] = "demo"
    at.session_state["_active_tab_id"] = "analysis"
    # Seed legacy English display string to prove smooth migration to canonical key
    at.session_state["benchmark_scenario_step3"] = "Dendrite Short-Circuit Failure at 60 h"
    at.run()
    assert not at.exception, f"Tab 4 Demo ({lang}) crashed: {at.exception}"

    # Benchmark radio displays localized options via format_func while keeping canonical values ("stable", "short_60h")!
    bench_radio = next(r for r in at.radio if r.key == "benchmark_scenario_step3")
    assert list(bench_radio.options) == [
        get_text("tab4_benchmark_stable", lang=lang),
        get_text("tab4_benchmark_short_60h", lang=lang),
    ]
    assert bench_radio.value == "short_60h"
    assert bench_radio.label == get_text("tab4_benchmark_scenario_label", lang=lang)

    # All 8 Stage 1/2 metric labels & localized Yes/No/failure banner
    metrics_map = {m.label: m.value for m in at.metric}
    for key in (
        "tab4_metric_stable_lifespan",
        "tab4_metric_active_cycles",
        "tab4_metric_mean_overpotential",
        "tab4_metric_mean_hysteresis",
        "tab4_metric_total_duration",
        "tab4_metric_failure_mode",
        "tab4_metric_time_of_failure",
        "tab4_metric_short_detected",
    ):
        assert get_text(key, lang=lang) in metrics_map, f"Missing localized metric {key} in {lang}"
    assert metrics_map[get_text("tab4_metric_short_detected", lang=lang)] == get_text("common_yes", lang=lang)
    assert any(get_text("failure_dendritic_short", lang=lang) in str(e.value) for e in at.error)

    # Switch to canonical "stable" scenario and reload benchmark -> works identically in EN, FR, AND ZH!
    bench_radio.set_value("stable").run()
    at.button(key="btn_load_benchmark_step3").click().run()
    assert not at.exception, f"Tab 4 stable benchmark switch ({lang}) crashed: {at.exception}"
    bench_rep = at.session_state["benchmark_analysis_report"]
    assert bench_rep is not None and bench_rep.sample_id == "benchmark_zn_symmetric_cell"

    metrics_stable = {m.label: m.value for m in at.metric}
    assert metrics_stable[get_text("tab4_metric_time_of_failure", lang=lang)] == get_text("tab4_value_none", lang=lang)
    assert metrics_stable[get_text("tab4_metric_short_detected", lang=lang)] == get_text("common_no", lang=lang)

    # Tell inputs & provenance caption localized
    text_labels = {ti.label for ti in at.text_input}
    assert get_text("bo_col_sample_id", lang=lang) in text_labels
    assert get_text("bo_col_vial_id", lang=lang) in text_labels
    vial_ti = next(ti for ti in at.text_input if ti.key == "tab4_tell_vial_id")
    assert vial_ti.placeholder == get_text("tab4_tell_vial_placeholder", lang=lang)
    num_labels = {ni.label for ni in at.number_input}
    assert get_text("bo_col_additive_mm", lang=lang) in num_labels
    assert get_text("bo_col_salt_m", lang=lang) in num_labels
    assert get_text("bo_col_round", lang=lang) in num_labels

    # Uploader & technique selector help tooltips localized
    tech_sb = next(sb for sb in at.selectbox if sb.key == "step3_technique_selector")
    assert tech_sb.help == get_text("tab4_technique_selector_help", lang=lang)


@pytest.mark.ui
@pytest.mark.parametrize("lang", ["fr", "zh"])
def test_tab4_batch_qa_tell_and_other_technique_panels_localized(lang: str):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    rep1 = _make_symmetric_report(sample_id="S01", short_detected=True, failure_time=50.0, failure_cycle=25)
    rep2 = _make_symmetric_report(sample_id="S02", short_detected=False, failure_time=None, failure_cycle=None, failure_mode="none")

    captured_df_alts: List[str] = []
    captured_ed_alts: List[str] = []
    orig_df = st.dataframe
    orig_ed = st.data_editor

    def _spy_df(*args, **kwargs):
        if "alt" in kwargs:
            captured_df_alts.append(str(kwargs["alt"]))
        return orig_df(*args, **kwargs)

    def _spy_ed(*args, **kwargs):
        if "alt" in kwargs:
            captured_ed_alts.append(str(kwargs["alt"]))
        return orig_ed(*args, **kwargs)

    with patch.object(st, "dataframe", side_effect=_spy_df), patch.object(st, "data_editor", side_effect=_spy_ed):
        at = AppTest.from_file(APP_PATH, default_timeout=45.0)
        at.session_state["app_language"] = lang
        at.session_state["app_operating_mode"] = "custom"
        at.session_state["_last_operating_mode"] = "custom"
        at.session_state["_active_tab_id"] = "analysis"
        at.session_state["custom_analysis_batch"] = [
            {"filename": "S01.csv", "sha256": "a" * 64, "report": rep1, "error": None, "preview": None},
            {"filename": "S02.csv", "sha256": "b" * 64, "report": rep2, "error": None, "preview": None},
        ]
        at.session_state["custom_analysis_report"] = rep1
        at.session_state["tab4_active_batch_idx"] = 0
        at.run()
        assert not at.exception, f"Tab 4 Batch QA ({lang}) crashed: {at.exception}"

        # Both Tab 4 dataframe/data_editor alt= strings localized
        assert get_text("alt_tab4_batch_qa_table", lang=lang) in captured_df_alts
        assert get_text("alt_tab4_batch_tell_editor", lang=lang) in captured_ed_alts

        # Batch file inspection 1-click pills & file count header localized
        inspect_pills = next(p for p in at.pills if p.key == "tab4_active_batch_file_select")
        assert inspect_pills.label == get_text("tab4_inspect_analyzed_file_label", lang=lang)
        md_all = "\n".join(str(m.value) for m in at.markdown)
        assert get_text("tab4_batch_files_count", lang=lang, count=2) in md_all

        # Provenance caption localized
        cap_all = "\n".join(str(c.value) for c in at.caption)
        assert "viable /" not in cap_all or lang == "en"
        assert "Provenance SHA-256" not in cap_all or lang == "fr"

        # CV cycle filter + unavailable trace warnings across CV / LSV / Generic
        at.session_state["custom_analysis_batch"] = []
        rep_cv_multi = ElectrochemicalAnalysisReport(
            sample_id="CV_MULTI",
            file_source="cv_multi.mpt",
            technique=ElectrochemicalTechnique.CV,
            geometry=ElectrodeGeometry(area_cm2=1.0),
            processed_data=NormalizedElectrochemicalData(
                time_s=[float(i) for i in range(20)],
                display_time=[float(i) / 3600.0 for i in range(20)],
                voltage_v=np.concatenate([np.linspace(-0.2, 0.4, 10), np.linspace(-0.2, 0.4, 10)]).tolist(),
                current_ma=np.linspace(-2.0, 2.0, 20).tolist(),
                cycle_number=[1] * 10 + [2] * 10,
            ),
            cv=CVAnalysis(
                anodic_peak_potential_epa_v=0.15,
                anodic_peak_current_ipa_ma=2.0,
                cathodic_peak_potential_epc_v=-0.10,
                cathodic_peak_current_ipc_ma=-1.8,
                peak_separation_delta_ep_mv=250.0,
                current_ratio_ipa_ipc=1.11,
            ),
        )
        at.session_state["custom_analysis_report"] = rep_cv_multi
        at.run()
        assert not at.exception
        cyc_sb = next(sb for sb in at.selectbox if sb.key == "cv_cyc_filter")
        assert cyc_sb.label == get_text("tab4_cv_cycle_filter_label", lang=lang)
        assert get_text("tab4_cv_cycle_option", lang=lang, cycle=1) in list(cyc_sb.options)

        rep_cv_no_trace = ElectrochemicalAnalysisReport.model_construct(
            sample_id="CV_NA",
            file_source="cv_na.mpt",
            technique=ElectrochemicalTechnique.CV,
            geometry=ElectrodeGeometry(area_cm2=1.0),
            processed_data=None,
            symmetric_cell=None,
            asymmetric_cell=None,
            full_cell=None,
            lsv=None,
            cv=CVAnalysis(
                anodic_peak_potential_epa_v=0.15,
                anodic_peak_current_ipa_ma=2.0,
                cathodic_peak_potential_epc_v=-0.10,
                cathodic_peak_current_ipc_ma=-1.8,
                peak_separation_delta_ep_mv=250.0,
                current_ratio_ipa_ipc=1.11,
            ),
            created_at="",
        )
        at.session_state["custom_analysis_report"] = rep_cv_no_trace
        at.run()
        assert not at.exception
        assert any(get_text("tab4_cv_trace_unavailable", lang=lang) in str(w.value) for w in at.warning)

        rep_lsv_no_trace = ElectrochemicalAnalysisReport.model_construct(
            sample_id="LSV_NA",
            file_source="lsv_na.mpt",
            technique=ElectrochemicalTechnique.LSV,
            geometry=ElectrodeGeometry(area_cm2=1.0),
            processed_data=None,
            symmetric_cell=None,
            asymmetric_cell=None,
            full_cell=None,
            cv=None,
            lsv=LSVAnalysis(
                her_onset_potential_v=-0.18,
                corrosion_potential_ecorr_v=-0.02,
                corrosion_current_jcorr_ma_cm2=0.12,
                electrochemical_stability_window_v=2.1,
            ),
            created_at="",
        )
        at.session_state["custom_analysis_report"] = rep_lsv_no_trace
        at.run()
        assert not at.exception
        assert any(get_text("tab4_lsv_trace_unavailable", lang=lang) in str(w.value) for w in at.warning)

        rep_gen_no_trace = ElectrochemicalAnalysisReport.model_construct(
            sample_id="GEN_NA",
            file_source="gen_na.csv",
            technique=ElectrochemicalTechnique.UNKNOWN,
            geometry=ElectrodeGeometry(area_cm2=1.0),
            processed_data=None,
            symmetric_cell=None,
            asymmetric_cell=None,
            full_cell=None,
            cv=None,
            lsv=None,
            created_at="",
        )
        at.session_state["custom_analysis_report"] = rep_gen_no_trace
        at.run()
        assert not at.exception
        assert any(get_text("tab4_generic_trace_unavailable", lang=lang) in str(w.value) for w in at.warning)

        # Full Cell dQ/dV expander title localized
        n_fc = 20
        rep_fc = ElectrochemicalAnalysisReport(
            sample_id="FC_DQDV",
            file_source="fc.csv",
            technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
            geometry=ElectrodeGeometry(area_cm2=1.0, active_mass_mg=2.0),
            processed_data=NormalizedElectrochemicalData(
                time_s=[float(i * 60) for i in range(n_fc)],
                display_time=[float(i) / 60.0 for i in range(n_fc)],
                time_unit="h",
                voltage_v=np.linspace(0.8, 1.8, n_fc).tolist(),
                current_ma=[1.0] * 10 + [-1.0] * 10,
                capacity_mah=np.linspace(0.0, 0.5, n_fc).tolist(),
                cycle_number=[1] * n_fc,
                metadata={"is_cycle_summary": False},
            ),
            full_cell=FullCellAnalysis(
                initial_discharge_capacity_mah_g=200.0,
                final_discharge_capacity_mah_g=190.0,
                capacity_retention_percent=95.0,
                average_coulombic_efficiency_percent=99.1,
                total_cycles=2,
                cycle_numbers=[1, 2],
                discharge_capacities_mah_g=[200.0, 190.0],
                coulombic_efficiencies=[99.0, 99.2],
            ),
        )
        at.session_state["custom_analysis_report"] = rep_fc
        at.run()
        assert not at.exception
        assert any(get_text("tab4_dqdv_expander_title", lang=lang) in str(e.label) for e in at.expander)


# ---------------------------------------------------------------------------
# 4. Tab 5 AppTest EN/FR/ZH: Audit Trail, Tables, Downloads, Empty States & alt=
# ---------------------------------------------------------------------------


@pytest.mark.ui
@pytest.mark.parametrize("lang", ["en", "fr", "zh"])
def test_tab5_audit_history_downloads_empty_and_alts_trilingual(lang: str):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    # 4a. Demo empty-state notice localized
    at_empty = AppTest.from_file(APP_PATH, default_timeout=40.0)
    at_empty.session_state["app_language"] = lang
    at_empty.session_state["app_operating_mode"] = "demo"
    at_empty.session_state["_last_operating_mode"] = "demo"
    at_empty.session_state["_active_tab_id"] = "summary"
    at_empty.session_state["campaign_result"] = None
    at_empty.run()
    assert not at_empty.exception
    assert any(get_text("tab5_demo_empty_notice", lang=lang) in str(i.value) for i in at_empty.info)

    # 4b. Demo populated campaign (with best report + multi-round schedules/plans + history + iframe)
    camp = _make_demo_campaign(solubility_ceiling_mM=25.0, is_capped=True, rack_format="96-well plate", with_best_report=True)
    df_calls: List[Dict[str, Any]] = []
    iframe_alts: List[str] = []
    dl_calls: List[Dict[str, Any]] = []
    orig_df = st.dataframe
    orig_iframe = st.iframe
    orig_dl = st.download_button

    def _spy_df(*args, **kwargs):
        df_calls.append({"alt": kwargs.get("alt"), "column_config": kwargs.get("column_config")})
        return orig_df(*args, **kwargs)

    def _spy_iframe(*args, **kwargs):
        if "alt" in kwargs:
            iframe_alts.append(str(kwargs["alt"]))
        return orig_iframe(*args, **kwargs)

    def _spy_dl(label, *args, **kwargs):
        dl_calls.append({"label": str(label), "key": kwargs.get("key"), "help": kwargs.get("help")})
        return orig_dl(label, *args, **kwargs)

    with (
        patch.object(st, "dataframe", side_effect=_spy_df),
        patch.object(st, "iframe", side_effect=_spy_iframe),
        patch.object(st, "download_button", side_effect=_spy_dl),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=45.0)
        at.session_state["app_language"] = lang
        at.session_state["app_operating_mode"] = "demo"
        at.session_state["_last_operating_mode"] = "demo"
        at.session_state["_active_tab_id"] = "summary"
        at.session_state["campaign_result"] = camp
        at.session_state["tab5_download_center"] = True
        at.session_state["_expander_open_states"] = {"tab5_download_center": True}
        at.run()
        assert not at.exception, f"Tab 5 Demo ({lang}) crashed: {at.exception}"

        # Audit Trail 8 bullets + ESOL active + localized 96-well rack
        md_all = "\n".join(str(m.value) for m in at.markdown)
        for key in (
            "tab5_audit_baseline_label",
            "tab5_audit_target_salt_label",
            "tab5_audit_scaling_factor_label",
            "tab5_audit_rounds_label",
            "tab5_audit_total_formulations_label",
            "tab5_audit_rack_format_label",
            "tab5_audit_flow_rates_label",
            "tab5_audit_esol_capping_label",
            "rack_96",
        ):
            assert get_text(key, lang=lang) in md_all, f"Missing Tab 5 audit text {key} in {lang}"
        if lang != "en":
            assert "Reported Literature Baseline" not in md_all
            assert "Delaney ESOL Capping" not in md_all

        # History table alt= & localized column_config + formatted strategy/acquisition
        assert any(c["alt"] == get_text("alt_tab5_history_table", lang=lang) for c in df_calls)
        hist_df = at.dataframe[0].value
        assert hist_df.loc[0, "al_strategy"] == get_text("bo_strategy_mode_balanced", lang=lang)
        assert hist_df.loc[0, "acquisition_function"] == get_text("bo_cold_start_sobol_short", lang=lang)
        assert hist_df.loc[1, "method"] == get_text("tab5_hist_method_bo", lang=lang)

        # Per-round schedule/plan labels & HTML dashboard tooltip localized
        dl_by_key = {c["key"]: c for c in dl_calls}
        assert get_text("tab5_btn_dl_round_schedule", lang=lang, round_num=0) in dl_by_key["tab5_btn_dl_dispensing_r0_0_json"]["label"]
        assert get_text("tab5_btn_dl_round_plan", lang=lang, round_num=1) in dl_by_key["tab5_btn_dl_doe_r1_1_json"]["label"]
        assert dl_by_key["tab5_btn_dl_html_dashboard"]["help"] == get_text("help_dl_html_dashboard", lang=lang)

        # Champion iframe alt= localized & preserves sample_id
        assert get_text("alt_tab5_html_preview", lang=lang, sample_id="S02") in iframe_alts

    # 4c. Custom Mode observations table + no-champion caption + uncapped/not-applied ESOL
    camp_custom = _make_demo_campaign(solubility_ceiling_mM=None, is_capped=False, rack_format="24-vial rack", with_best_report=False)
    df_calls.clear()
    with (
        patch.object(st, "dataframe", side_effect=_spy_df),
        patch.object(tab5_summary, "_build_custom_bo_campaign_result", return_value=camp_custom),
    ):
        at_c = AppTest.from_file(APP_PATH, default_timeout=45.0)
        at_c.session_state["app_language"] = lang
        at_c.session_state["app_operating_mode"] = "custom"
        at_c.session_state["_last_operating_mode"] = "custom"
        at_c.session_state["_active_tab_id"] = "summary"
        at_c.session_state["bo_campaign_ledger"] = camp_custom.observations
        at_c.session_state["tab5_download_center"] = True
        at_c.session_state["_expander_open_states"] = {"tab5_download_center": True}
        at_c.run()
        assert not at_c.exception, f"Tab 5 Custom ({lang}) crashed: {at_c.exception}"

        md_c = "\n".join(str(m.value) for m in at_c.markdown)
        assert get_text("tab5_esol_not_applied", lang=lang) in md_c
        assert get_text("rack_24", lang=lang) in md_c

        # Custom observations table alt= & localized cell values
        assert any(c["alt"] == get_text("alt_tab5_custom_observations_table", lang=lang) for c in df_calls)
        obs_df = at_c.dataframe[1].value
        assert obs_df.loc[0, "round"] == get_text("tab5_obs_round_short", lang=lang, round_num=0)
        assert obs_df.loc[0, "status"] == get_text("bo_status_viable", lang=lang)
        assert obs_df.loc[0, "viable"] == get_text("common_yes", lang=lang)
        assert obs_df.loc[0, "right_censored"] == get_text("common_no", lang=lang)
        assert obs_df.loc[0, "source_file"] == get_text("tab5_obs_source_manual", lang=lang)
        assert obs_df.loc[1, "status"] == get_text("bo_status_right_censored", lang=lang)
        assert obs_df.loc[1, "right_censored"] == get_text("common_yes", lang=lang)

        # Empty champion report caption localized
        cap_c = "\n".join(str(c.value) for c in at_c.caption)
        assert get_text("tab5_no_champion_report_caption", lang=lang) in cap_c
