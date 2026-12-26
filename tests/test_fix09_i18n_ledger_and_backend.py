"""
FIX-09 Regression Suite (Wave C i18n Part 3):
- D2b-06: 5 missing `failure_*` keys (`anomalous_ce`, `insufficient_cycles`,
  `missing_metrics`, `unrecognized_technique`, `failed`) + FIX-05/06 codes
  (`overcharge_short`, `sudden_death`, `analysis_error`) across EN/FR/ZH
- D2b-05: Canonical `BO_PROFILE_COLUMN_SPECS` keys in `_ledger_to_editor_dataframe` /
  `_editor_dataframe_to_ledger` + localized `st.column_config` & `SelectboxColumn(format_func=...)`
  in Tab 3 without corrupting canonical status codes; `lang="en"` across `bo_ledger.py` builders
- Backend prose emitters (`D2b-05`, backend `D2b-01`/`D2b-02`):
  `orchestration/observation_builder.py`, `optimization/bo/engine.py`,
  `optimization/concentration_anchor.py`, `optimization/dispenser.py`,
  `orchestration/orchestrator.py`, & `orchestration/batch_evaluator.py` across EN/FR/ZH
- Strict 3-locale key, `{placeholder}`, and HTML-tag parity + UI McCabe CC <= 25 & hygiene.
"""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import re
from typing import Any, Dict, List
from unittest.mock import patch

import pandas as pd
import pytest

from analysis.visualization.common import format_failure_mode_label
from core.exceptions import OversaturatedFormulationWarning
from localization import TRANSLATIONS, get_text
from map_orchestrator import MAPOrchestrator
from models import (
    ActiveCyclingMetrics,
    AsymmetricHalfCellAnalysis,
    BOCandidateSuggestion,
    BODiagnostics,
    ConcentrationAnchor,
    CVAnalysis,
    DispensingSchedule,
    DoEPlan,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    FormulationConstraints,
    FormulationPoint,
    FullCellAnalysis,
    LSVAnalysis,
    NormalizedElectrochemicalData,
    OptimizationObservation,
    RoboticVial,
    SymmetricCellAnalysis,
)
from optimization.bo.engine import BayesianOptimizationEngine
from optimization.bo.objectives import get_default_objectives
from optimization.concentration_anchor import ConcentrationAnchorEngine
from optimization.dispenser import RoboticDispenserEngine
from orchestration.observation_builder import extract_report_observation_fields
from ui.services.bo_ledger import (
    BO_LEDGER_STATUS_CHOICES,
    BO_PROFILE_COLUMN_LOCALE_KEYS,
    BO_PROFILE_COLUMN_SPECS,
    _build_custom_bo_campaign_result,
    _count_report_data_points,
    _editor_dataframe_to_ledger,
    _extract_tell_preview_from_report,
    _format_failure_mode_localized,
    _format_lengthscales,
    _import_lab_results_to_ledger,
    _ledger_to_editor_dataframe,
    build_batch_tell_rows,
    build_bo_candidates_table_rows,
    build_ot2_dispensing_rows,
    build_tell_vial_choices,
    format_bo_status_label,
    get_bo_profile_column_label,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT_DIR / "app.py")
LOCALES_DIR = ROOT_DIR / "locales"
PLACEHOLDER_RE = re.compile(r"\{[A-Za-z0-9_]+(?::[^}]+)?\}")
HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")


def _mccabe_cc(node: ast.AST) -> int:
    cc = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (ast.If, ast.For, ast.While, ast.With, ast.ExceptHandler, ast.IfExp, ast.comprehension),
        ):
            cc += 1
        elif isinstance(child, ast.BoolOp):
            cc += len(child.values) - 1
    return cc


def _make_norm(n: int = 8) -> NormalizedElectrochemicalData:
    return NormalizedElectrochemicalData(
        time_s=[float(i * 3600) for i in range(n)],
        display_time=[float(i) for i in range(n)],
        time_unit="h",
        voltage_v=[0.025 * (1 if i % 2 == 0 else -1) for i in range(n)],
        current_ma=[1.0] * n,
    )


def _make_sample_plan_and_schedule(
    *,
    additive_name: str = "D-Sorbitol",
    target_salt: str = "Zn(OTf)2",
    solubility_limit_mM: float | None = 500.0,
    conc_mM: float = 15.0,
    salt_M: float = 1.5,
) -> tuple[DoEPlan, DispensingSchedule]:
    anchor = ConcentrationAnchor(
        additive_name=additive_name,
        smiles="OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO",
        published_concentration=conc_mM,
        parent_electrolyte="2 M ZnSO4",
        parent_salt="ZnSO4",
        parent_molarity=2.0,
        target_electrolyte=f"{salt_M:g} M {target_salt}",
        target_electrolyte_salt=target_salt,
        target_salt_molarity=salt_M,
        scaling_factor=1.0,
        shifted_anchor_conc=conc_mM,
        min_conc=max(1.0, conc_mM * 0.2),
        max_conc=conc_mM * 2.0,
        solubility_limit_mM=solubility_limit_mM,
        solubility_ceiling_mM=(0.8 * solubility_limit_mM) if solubility_limit_mM else None,
        is_capped_by_solubility=False,
        electrolyte_adjustment_rationale="Baseline",
        functional_groups=["polyol"],
    )
    plan = DoEPlan(
        plan_id="PLAN_TEST",
        additive_name=additive_name,
        target_electrolyte_salt=target_salt,
        target_salt_default_molarity=salt_M,
        target_salt_molarity_range=[max(0.5, salt_M - 0.5), salt_M + 0.5],
        method="lhs",
        anchor=anchor,
        parameters=[],
        formulations=[
            FormulationPoint(sample_id="S01", additive_conc_mM=conc_mM, salt_conc_M=salt_M, point_type="lhs"),
            FormulationPoint(sample_id="S02", additive_conc_mM=conc_mM * 1.5, salt_conc_M=salt_M, point_type="lhs"),
        ],
        electrolyte_adjustment_rationale="Baseline",
        iteration_round=0,
    )
    schedule = DispensingSchedule(
        schedule_id="SCHED_TEST",
        target_electrolyte_salt=target_salt,
        electrolyte_adjustment_rationale="Baseline",
        rack_format="24-vial rack",
        total_vials=2,
        total_volume_per_vial_uL=2000.0,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=3.5,
        salt_stock_name=f"{target_salt} stock",
        vials=[
            RoboticVial(
                vial_id="A1",
                sample_id="S01",
                rack_format="24-vial rack",
                row="A",
                col=1,
                additive_conc_mM=conc_mM,
                salt_conc_M=salt_M,
                target_volume_uL=2000.0,
                additive_stock_uL=300.0,
                salt_stock_uL=857.14,
                water_uL=842.86,
                is_feasible=True,
                warnings=[],
            ),
            RoboticVial(
                vial_id="A2",
                sample_id="S02",
                rack_format="24-vial rack",
                row="A",
                col=2,
                additive_conc_mM=conc_mM * 1.5,
                salt_conc_M=salt_M,
                target_volume_uL=2000.0,
                additive_stock_uL=0.0,
                salt_stock_uL=0.0,
                water_uL=0.0,
                is_feasible=False,
                warnings=["infeasible"],
            ),
        ],
        iteration_round=0,
    )
    return plan, schedule


# ---------------------------------------------------------------------------
# 1. Strict 3-Locale Parity & UI Complexity / Hygiene Gate
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_fix09_strict_three_locale_parity_and_ui_complexity():
    catalogs = {
        lang: json.loads((LOCALES_DIR / f"{lang}.json").read_text(encoding="utf-8"))
        for lang in ("en", "fr", "zh")
    }
    assert set(catalogs["en"]) == set(catalogs["fr"]) == set(catalogs["zh"])
    for lang in ("en", "fr", "zh"):
        assert TRANSLATIONS[lang] == catalogs[lang]

    for key in catalogs["en"]:
        phs = [set(PLACEHOLDER_RE.findall(catalogs[lg][key])) for lg in ("en", "fr", "zh")]
        assert phs[0] == phs[1] == phs[2], f"Placeholder mismatch on '{key}': {phs}"
        tags = [sorted(HTML_TAG_RE.findall(catalogs[lg][key])) for lg in ("en", "fr", "zh")]
        assert tags[0] == tags[1] == tags[2], f"HTML tag mismatch on '{key}': {tags}"

    ui_targets = [
        ROOT_DIR / "ui" / "services" / "bo_ledger.py",
        ROOT_DIR / "ui" / "tabs" / "tab1_run.py",
        ROOT_DIR / "ui" / "tabs" / "tab3_formulation.py",
        ROOT_DIR / "ui" / "tabs" / "tab4_analysis.py",
        ROOT_DIR / "ui" / "tabs" / "tab5_summary.py",
        ROOT_DIR / "ui" / "deck" / "candidate_state.py",
    ]
    for path in ui_targets:
        src = path.read_text(encoding="utf-8")
        assert "use_container_width" not in src
        assert "st.components.v1" not in src
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                cc = _mccabe_cc(node)
                assert cc <= 25, f"{path.name}::{node.name} has CC={cc} (> 25)"


# ---------------------------------------------------------------------------
# 2. All 5 Missing `failure_*` Keys (+ FIX-05/06 Codes) Across EN/FR/ZH
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_fix09_all_failure_keys_localized_en_fr_zh():
    required_codes = (
        "anomalous_ce",
        "insufficient_cycles",
        "missing_metrics",
        "unrecognized_technique",
        "failed",
        "overcharge_short",
        "sudden_death",
        "analysis_error",
    )
    for code in required_codes:
        key = f"failure_{code}"
        en_lbl = get_text(key, lang="en")
        fr_lbl = get_text(key, lang="fr")
        zh_lbl = get_text(key, lang="zh")

        assert en_lbl != key and fr_lbl != key and zh_lbl != key
        assert fr_lbl != en_lbl, f"French label for {key} should differ from English"
        assert zh_lbl != en_lbl, f"Chinese label for {key} should differ from English"

        assert _format_failure_mode_localized(code, lang="en") == en_lbl
        assert _format_failure_mode_localized(code, lang="fr") == fr_lbl
        assert _format_failure_mode_localized(code, lang="zh") == zh_lbl

        assert format_failure_mode_label(code, lang="en") == en_lbl
        assert format_failure_mode_label(code, lang="fr") == fr_lbl
        assert format_failure_mode_label(code, lang="zh") == zh_lbl


# ---------------------------------------------------------------------------
# 3. Canonical BO_PROFILE_COLUMN_SPECS Round-Trip & SelectboxColumn Labels
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_fix09_canonical_bo_profile_columns_and_multilingual_imports():
    base_obs = [
        OptimizationObservation(
            sample_id="S01",
            vial_id="A1",
            iteration_round=0,
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            status="pending_cycling",
            is_viable=False,
        ),
        OptimizationObservation(
            sample_id="S02",
            vial_id="A2",
            iteration_round=0,
            additive_conc_mM=20.0,
            salt_conc_M=2.0,
            objectives={"active_lifespan_hours": 150.0, "mean_overpotential_mv": 25.0},
            status="viable",
            is_viable=True,
        ),
    ]

    # Every profile produces strictly canonical DataFrame column keys (never display labels)
    for prof, specs in BO_PROFILE_COLUMN_SPECS.items():
        df = _ledger_to_editor_dataframe(base_obs, prof)
        col1_key, col1_en_lbl, _, _ = specs[0]
        col2_key, col2_en_lbl, _, _ = specs[1]
        assert col1_key in df.columns and col2_key in df.columns
        assert col1_en_lbl not in df.columns and col2_en_lbl not in df.columns
        assert col1_key in BO_PROFILE_COLUMN_LOCALE_KEYS and col2_key in BO_PROFILE_COLUMN_LOCALE_KEYS

        # Localized column labels differ in ZH (and FR where not symbol-identical)
        assert get_bo_profile_column_label(col1_key, lang="en") == col1_en_lbl
        assert get_bo_profile_column_label(col1_key, lang="zh") != col1_en_lbl

    # Canonical round-trip preserves values & canonical status codes
    df_zn = _ledger_to_editor_dataframe(base_obs, "Zn||Zn")
    df_zn.loc[0, "active_lifespan_hours"] = 180.0
    df_zn.loc[0, "mean_overpotential_mv"] = 22.5
    df_zn.loc[0, "status"] = "right_censored"
    parsed, masked_n = _editor_dataframe_to_ledger(df_zn, base_obs, "Zn||Zn")
    assert masked_n == 0
    assert parsed[0].status == "censored" and parsed[0].is_censored is True
    assert parsed[0].objectives["active_lifespan_hours"] == pytest.approx(180.0)

    # Backward-compatible legacy English / localized FR / ZH DataFrame column aliases also parse
    df_fr = pd.DataFrame(
        [
            {
                "sample_id": "S01",
                "vial_id": "A1",
                "iteration_round": 0,
                "additive_conc_mM": 10.0,
                "salt_conc_M": 2.0,
                "Durée de vie active (h)": 132.5,
                "Surtension moyenne (mV)": 27.0,
                "status": "viable",
            }
        ]
    )
    parsed_fr, _ = _editor_dataframe_to_ledger(df_fr, base_obs, "Zn||Zn")
    assert parsed_fr[0].objectives["active_lifespan_hours"] == pytest.approx(132.5)
    assert parsed_fr[0].objectives["mean_overpotential_mv"] == pytest.approx(27.0)

    # CSV import supports FR/ZH column headers and localized status labels
    zh_csv = (
        "样品编号,瓶位,有效循环寿命 (h),平均过电位 (mV),状态\n"
        "S01,A1,165.0,24.5,可行\n"
    ).encode("utf-8")
    merged_zh, n_imp_zh, _ = _import_lab_results_to_ledger(zh_csv, "zh_results.csv", base_obs, "Zn||Zn", lang="zh")
    assert n_imp_zh == 1
    assert merged_zh[0].status == "viable" and merged_zh[0].is_viable is True
    assert merged_zh[0].objectives["active_lifespan_hours"] == pytest.approx(165.0)

    # CSV/XLSX validation errors localize cleanly in EN/FR/ZH
    for lang, expected_sub in (("en", "Unsupported"), ("fr", "non pris en charge"), ("zh", "不支持")):
        with pytest.raises(ValueError, match=expected_sub):
            _import_lab_results_to_ledger(b"x", "bad.txt", base_obs, "Zn||Zn", lang=lang)
    empty_buf = io.BytesIO()
    pd.DataFrame(columns=["sample_id", "status"]).to_csv(empty_buf, index=False)
    for lang, expected_sub in (("en", "zero rows"), ("fr", "aucune ligne"), ("zh", "零行")):
        with pytest.raises(ValueError, match=expected_sub):
            _import_lab_results_to_ledger(empty_buf.getvalue(), "empty.csv", base_obs, "Zn||Zn", lang=lang)

    # Canonical status choices localize cleanly without altering canonical option codes
    assert BO_LEDGER_STATUS_CHOICES == [
        "pending_cycling",
        "viable",
        "shorted",
        "soft_short",
        "passivated",
        "right_censored",
    ]
    assert format_bo_status_label("shorted", lang="en") == "Shorted"
    assert format_bo_status_label("shorted", lang="fr") == "Court-circuitée"
    assert format_bo_status_label("shorted", lang="zh") == "短路"
    assert format_bo_status_label("right_censored", lang="fr") == "Censurée à droite"
    assert format_bo_status_label("right_censored", lang="zh") == "右删失"


# ---------------------------------------------------------------------------
# 4. bo_ledger.py Display / Table / Choice / Preview Builders Across EN/FR/ZH
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_fix09_bo_ledger_builders_trilingual():
    # _format_lengthscales
    assert _format_lengthscales(None, lang="en") == "Cold-start (Sobol)"
    assert _format_lengthscales(None, lang="fr") == "Démarrage à froid (Sobol)"
    assert _format_lengthscales(None, lang="zh") == "冷启动 (Sobol)"
    ls = {"active_lifespan_hours": [1.25, 0.5], "mean_overpotential_mv": [0.8, 1.1]}
    assert "Lifespan [1.25, 0.50]" in _format_lengthscales(ls, lang="en")
    assert "Durée de vie [1.25, 0.50]" in _format_lengthscales(ls, lang="fr")
    assert "寿命 [1.25, 0.50]" in _format_lengthscales(ls, lang="zh")

    # _count_report_data_points
    rep_symm = ElectrochemicalAnalysisReport(
        sample_id="S01",
        file_source="S01.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=_make_norm(6),
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=25,
            total_lifespan_hours=120.0,
            mean_overpotential_mv=26.0,
            mean_hysteresis_mv=52.0,
            short_circuit_detected=False,
            failure_mode="none",
            active_cycling_metrics=ActiveCyclingMetrics(
                active_cycles=25,
                active_lifespan_hours=120.0,
                mean_overpotential_mv=26.0,
                mean_hysteresis_mv=52.0,
            ),
        ),
    )
    assert _count_report_data_points(rep_symm, lang="en")[1] == "Duration"
    assert _count_report_data_points(rep_symm, lang="fr")[1] == "Durée"
    assert _count_report_data_points(rep_symm, lang="zh")[1] == "测试时长"

    # build_ot2_dispensing_rows
    plan, sched = _make_sample_plan_and_schedule()
    vmeta = {"A1": ("S01", 0), "A2": ("S02", 0)}
    rows_en = build_ot2_dispensing_rows(plan, sched, vmeta, lang="en")
    rows_fr = build_ot2_dispensing_rows(plan, sched, vmeta, lang="fr")
    rows_zh = build_ot2_dispensing_rows(plan, sched, vmeta, lang="zh")
    assert rows_en[0]["Feasible"] == "✅ Yes" and rows_en[1]["Feasible"] == "❌ Infeasible"
    assert rows_fr[0]["Faisable"] == "✅ Oui" and rows_fr[1]["Faisable"] == "❌ Infaisable"
    assert rows_zh[0]["可行性"] == "✅ 可行" and rows_zh[1]["可行性"] == "❌ 不可行"

    # build_bo_candidates_table_rows
    diag = BODiagnostics(
        iteration_round=1,
        strategy="balanced",
        acquisition_function="qNEHVI",
        candidates=[
            BOCandidateSuggestion(
                sample_id="S01",
                additive_conc_mM=15.0,
                salt_conc_M=1.5,
                predicted_means={},
                predicted_stds={},
                viability_probability=0.95,
                acquisition_value=0.42,
                acquisition_name="sobol_cold_start",
                rationale="Test rationale",
            )
        ],
    )
    specs = BO_PROFILE_COLUMN_SPECS["Zn||Zn"]
    cand_en = build_bo_candidates_table_rows(diag, sched, specs, lang="en")
    cand_fr = build_bo_candidates_table_rows(diag, sched, specs, lang="fr")
    cand_zh = build_bo_candidates_table_rows(diag, sched, specs, lang="zh")
    assert cand_en[0]["Pred Active Lifespan (h)"] == "Cold-start (Sobol)"
    assert cand_fr[0]["Préd. Durée de vie active (h)"] == "Démarrage à froid (Sobol)"
    assert cand_zh[0]["预测 有效循环寿命 (h)"] == "冷启动 (Sobol)"

    # build_tell_vial_choices
    ledger = [
        OptimizationObservation(
            sample_id="S01",
            vial_id=None,
            iteration_round=0,
            additive_conc_mM=10.0,
            salt_conc_M=1.5,
            status="pending_cycling",
            is_viable=False,
        )
    ]
    ch_en, _ = build_tell_vial_choices(ledger, plan, sched, None, lang="en")
    ch_fr, _ = build_tell_vial_choices(ledger, plan, sched, None, lang="fr")
    ch_zh, _ = build_tell_vial_choices(ledger, plan, sched, None, lang="zh")
    assert "No Vial" in ch_en[0][0] and "Pending" in ch_en[0][0] and ch_en[-1][0].startswith("➕ Ad-hoc")
    assert "Sans flacon" in ch_fr[0][0] and "En attente" in ch_fr[0][0] and "Planifié" in ch_fr[1][0]
    assert "无瓶位" in ch_zh[0][0] and "待测" in ch_zh[0][0] and "已规划" in ch_zh[1][0] and "手动" in ch_zh[-1][0]

    # _extract_tell_preview_from_report + build_batch_tell_rows cache refresh across languages
    prev_en = _extract_tell_preview_from_report(rep_symm, lang="en")
    prev_fr = _extract_tell_preview_from_report(rep_symm, lang="fr")
    prev_zh = _extract_tell_preview_from_report(rep_symm, lang="zh")
    assert dict(prev_en["preview_items"])["Active Lifespan"] == "120.0 h"
    assert dict(prev_fr["preview_items"])["Durée de vie active"] == "120.0 h"
    assert dict(prev_zh["preview_items"])["有效循环寿命"] == "120.0 h"
    assert dict(prev_zh["preview_items"])["可行性"] == "可行"

    # Passing an EN-cached preview into build_batch_tell_rows(lang="zh") auto-refreshes to ZH
    batch_zh = build_batch_tell_rows(
        [{"filename": "Cell_S01.csv", "report": rep_symm, "preview": prev_en}],
        ledger,
        plan,
        sched,
        lang="zh",
    )
    assert batch_zh[0]["QA Flags"] == "正常"

    # Ad-hoc plan + placeholder schedule failure strings localize cleanly
    obs_rec = OptimizationObservation(
        sample_id="S01",
        vial_id="A1",
        iteration_round=0,
        additive_conc_mM=12.0,
        salt_conc_M=2.0,
        objectives={"active_lifespan_hours": 100.0, "mean_overpotential_mv": 30.0},
        status="viable",
        is_viable=True,
    )
    ss_zh = {
        "app_language": "zh",
        "bo_campaign_ledger": [obs_rec],
        "selected_target_salt": "ZnSO4",
        "rack_format": "invalid_rack_forces_placeholder",
    }
    camp_zh = _build_custom_bo_campaign_result(ss_zh)
    assert camp_zh is not None
    assert camp_zh.formulation_plan.additive_name == "自定义添加剂"
    assert "贝叶斯优化" in camp_zh.formulation_plan.electrolyte_adjustment_rationale
    assert any("自动分液计划生成失败" in w for w in camp_zh.dispensing_schedule.warnings)


# ---------------------------------------------------------------------------
# 5. Upstream Backend Prose Emitters Across EN/FR/ZH
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_fix09_observation_builder_qa_warnings_trilingual():
    # Cycle-1 passivation symmetric cell
    rep_pass = ElectrochemicalAnalysisReport(
        sample_id="P1",
        file_source="P1.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=_make_norm(4),
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=1,
            total_lifespan_hours=0.2,
            mean_overpotential_mv=0.0,
            mean_hysteresis_mv=0.0,
            short_circuit_detected=False,
            failure_mode="polarization_cut_off",
            failure_cycle=1,
            active_cycling_metrics=ActiveCyclingMetrics(
                active_cycles=0,
                active_lifespan_hours=0.0,
                mean_overpotential_mv=None,
                mean_hysteresis_mv=None,
            ),
        ),
    )
    f_en = extract_report_observation_fields(rep_pass, lang="en")
    f_fr = extract_report_observation_fields(rep_pass, lang="fr")
    f_zh = extract_report_observation_fields(rep_pass, lang="zh")
    assert any("Cycle-1 instant passivation" in w for w in f_en.qa_warnings)
    assert any("Passivation instantanée au cycle 1" in w for w in f_fr.qa_warnings)
    assert any("首圈即时钝化" in w for w in f_zh.qa_warnings)

    # Asymmetric anomalous CE & Full-Cell sudden death / missing EE & LSV / CV / unrecognized
    rep_asym = ElectrochemicalAnalysisReport(
        sample_id="A1",
        file_source="A1.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=_make_norm(4),
        asymmetric_cell=AsymmetricHalfCellAnalysis(
            total_cycles=5,
            average_ce_percent=115.0,
            final_ce_percent=115.0,
            cumulative_capacity_mah_cm2=2.0,
            mean_nucleation_overpotential_mv=None,
        ),
    )
    assert any("Rendement coulombien anormal" in w for w in extract_report_observation_fields(rep_asym, lang="fr").qa_warnings)
    assert any("库仑效率异常" in w for w in extract_report_observation_fields(rep_asym, lang="zh").qa_warnings)

    rep_fc = ElectrochemicalAnalysisReport(
        sample_id="FC1",
        file_source="FC1.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=_make_norm(4),
        full_cell=FullCellAnalysis(
            total_cycles=10,
            initial_discharge_capacity_mah_g=150.0,
            final_discharge_capacity_mah_g=0.0,
            capacity_retention_percent=0.0,
            average_coulombic_efficiency_percent=99.0,
            average_energy_efficiency_percent=None,
        ),
    )
    fc_fr = extract_report_observation_fields(rep_fc, lang="fr")
    fc_zh = extract_report_observation_fields(rep_fc, lang="zh")
    assert any("effondrement soudain" in w.lower() for w in fc_fr.qa_warnings)
    assert any("容量骤降崩溃" in w for w in fc_zh.qa_warnings)
    assert any("缺少能量效率" in w for w in fc_zh.qa_warnings)

    rep_lsv = ElectrochemicalAnalysisReport(
        sample_id="L1",
        file_source="L1.csv",
        technique=ElectrochemicalTechnique.LSV,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=_make_norm(4),
        lsv=LSVAnalysis(electrochemical_stability_window_v=None, corrosion_current_jcorr_ma_cm2=None),
    )
    assert any("缺少电化学稳定窗口" in w for w in extract_report_observation_fields(rep_lsv, lang="zh").qa_warnings)

    rep_cv = ElectrochemicalAnalysisReport(
        sample_id="CV1",
        file_source="CV1.csv",
        technique=ElectrochemicalTechnique.CV,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=_make_norm(4),
        cv=CVAnalysis(peak_separation_delta_ep_mv=None, nucleation_overpotential_mv=None),
    )
    assert any("Métriques de pics CV manquantes" in w for w in extract_report_observation_fields(rep_cv, lang="fr").qa_warnings)

    rep_unk = ElectrochemicalAnalysisReport(
        sample_id="U1",
        file_source="U1.csv",
        technique=ElectrochemicalTechnique.UNKNOWN,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=_make_norm(4),
    )
    assert any("未识别的电化学技术" in w for w in extract_report_observation_fields(rep_unk, lang="zh").qa_warnings)


@pytest.mark.unit
def test_fix09_bo_engine_rationale_trilingual():
    constraints = FormulationConstraints(
        additive_min_mM=2.0,
        additive_max_mM=50.0,
        salt_min_M=1.0,
        salt_max_M=3.0,
        enforce_stock_balance=False,
        enforce_min_pipette=False,
    )
    specs = get_default_objectives("Zn||Zn")

    # Cold-start Sobol rationale
    eng_cold = BayesianOptimizationEngine(constraints=constraints, objectives=specs, n_restarts_optimizer=0)
    eng_cold.tell([], seed=42, lang="fr")
    _, diag_cold_fr = eng_cold.ask(batch_size=1, strategy="balanced", seed=42, lang="fr")
    _, diag_cold_zh = eng_cold.ask(batch_size=1, strategy="balanced", seed=42, lang="zh")
    assert "démarrage à froid" in diag_cold_fr.candidates[0].rationale.lower()
    assert "冷启动空间填充 Sobol" in diag_cold_zh.candidates[0].rationale

    # Fitted GP rationale
    obs_fitted = [
        OptimizationObservation(
            sample_id=f"S0{i+1}",
            additive_conc_mM=5.0 + 10.0 * i,
            salt_conc_M=1.2 + 0.4 * i,
            objectives={"active_lifespan_hours": 80.0 + 25.0 * i, "mean_overpotential_mv": 35.0 - 2.0 * i},
            status="viable",
            is_viable=True,
        )
        for i in range(4)
    ]
    eng_fit = BayesianOptimizationEngine(constraints=constraints, objectives=specs, n_restarts_optimizer=0)
    eng_fit.tell(obs_fitted, seed=42, lang="en")
    _, diag_en = eng_fit.ask(batch_size=1, strategy="balanced", seed=42, lang="en")
    _, diag_fr = eng_fit.ask(batch_size=1, strategy="balanced", seed=42, lang="fr")
    _, diag_zh = eng_fit.ask(batch_size=1, strategy="balanced", seed=42, lang="zh")
    assert "(balanced):" in diag_en.candidates[0].rationale
    assert "(équilibré)" in diag_fr.candidates[0].rationale
    assert "Durée de vie active (h)" in diag_fr.candidates[0].rationale
    assert "（平衡模式）" in diag_zh.candidates[0].rationale
    assert "有效循环寿命 (h)" in diag_zh.candidates[0].rationale


@pytest.mark.unit
def test_fix09_concentration_anchor_rationale_trilingual():
    engine = ConcentrationAnchorEngine()
    # Polyol ZnSO4 -> Zn(OTf)2
    a_en = engine.calculate_anchor(
        "D-Sorbitol", 15.0, "2 M ZnSO4", "1 M Zn(OTf)2", smiles="OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO", lang="en"
    )
    a_fr = engine.calculate_anchor(
        "D-Sorbitol", 15.0, "2 M ZnSO4", "1 M Zn(OTf)2", smiles="OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO", lang="fr"
    )
    a_zh = engine.calculate_anchor(
        "D-Sorbitol", 15.0, "2 M ZnSO4", "1 M Zn(OTf)2", smiles="OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO", lang="zh"
    )
    assert "Synergistic OTf" in a_en.electrolyte_adjustment_rationale
    assert "Participation synergique" in a_fr.electrolyte_adjustment_rationale
    assert "协同参与溶剂化" in a_zh.electrolyte_adjustment_rationale

    # Quaternary ammonium + Zn(TFSI)2 critical alert + ESOL non-applicable note
    q_fr = engine.calculate_anchor(
        "TEABr", 10.0, "2 M ZnSO4", "4 M Zn(TFSI)2", smiles="CC[N+](CC)(CC)CC.[Br-]", lang="fr"
    )
    q_zh = engine.calculate_anchor(
        "TEABr", 10.0, "2 M ZnSO4", "4 M Zn(TFSI)2", smiles="CC[N+](CC)(CC)CC.[Br-]", lang="zh"
    )
    assert "ALERTE CRITIQUE" in q_fr.electrolyte_adjustment_rationale
    assert "n'est pas applicable" in q_fr.electrolyte_adjustment_rationale
    assert "严重预警" in q_zh.electrolyte_adjustment_rationale
    assert "水溶性上限不适用" in q_zh.electrolyte_adjustment_rationale

    # Reverse transition Zn(OTf)2 -> ZnSO4 + ESOL cap (1-Octanol low aqueous solubility)
    c_fr = engine.calculate_anchor(
        "1-Octanol", 20.0, "1 M Zn(OTf)2", "2 M ZnSO4", smiles="CCCCCCCCO", lang="fr"
    )
    c_zh = engine.calculate_anchor(
        "1-Octanol", 20.0, "1 M Zn(OTf)2", "2 M ZnSO4", smiles="CCCCCCCCO", lang="zh"
    )
    assert "Transition inter-sels de Zn(OTf)2" in c_fr.electrolyte_adjustment_rationale
    assert "plafonnée au seuil de saturation" in c_fr.electrolyte_adjustment_rationale
    assert "跨盐迁移（Zn(OTf)2 -> 基准 ZnSO4）" in c_zh.electrolyte_adjustment_rationale
    assert "80% 饱和溶解度安全上限" in c_zh.electrolyte_adjustment_rationale


@pytest.mark.unit
def test_fix09_dispenser_warnings_trilingual():
    disp = RoboticDispenserEngine()
    # Viscous ZnCl2 + low-solubility stock + infeasible negative water balance
    plan_visc, _ = _make_sample_plan_and_schedule(
        additive_name="1-Octanol",
        target_salt="ZnCl2",
        solubility_limit_mM=5.0,
        conc_mM=4.5,
        salt_M=5.0,
    )
    with pytest.warns(OversaturatedFormulationWarning):
        s_en = disp.generate_schedule(plan_visc, additive_stock_conc_mM=8.0, salt_stock_conc_M=6.0, lang="en")
    with pytest.warns(OversaturatedFormulationWarning):
        s_fr = disp.generate_schedule(plan_visc, additive_stock_conc_mM=8.0, salt_stock_conc_M=6.0, lang="fr")
    with pytest.warns(OversaturatedFormulationWarning):
        s_zh = disp.generate_schedule(plan_visc, additive_stock_conc_mM=8.0, salt_stock_conc_M=6.0, lang="zh")

    assert any("High viscosity alert" in w for w in s_en.warnings)
    assert any("Aqueous stock solubility alert" in w for w in s_en.warnings)
    assert any("Negative water balance alert" in w for w in s_en.warnings)

    assert any("Alerte haute viscosité" in w for w in s_fr.warnings)
    assert any("Alerte de solubilité du stock aqueux" in w for w in s_fr.warnings)
    assert any("Alerte de bilan hydrique négatif" in w for w in s_fr.warnings)
    assert "Solution mère ZnCl2" in s_fr.salt_stock_name

    assert any("高黏度预警" in w for w in s_zh.warnings)
    assert any("水系母液溶解度预警" in w for w in s_zh.warnings)
    assert any("水量负平衡预警" in w for w in s_zh.warnings)
    assert "ZnCl2 母液" in s_zh.salt_stock_name


@pytest.mark.unit
def test_fix09_orchestrator_and_batch_evaluator_progress_messages_trilingual(tmp_path: Path):
    for lang, expected_phrases in (
        ("en", ("Phase 1:", "Round 0:", "evaluated", "Round 1:", "finished")),
        ("fr", ("Phase 1 :", "Tour 0 :", "évalué", "Tour 1 :", "terminée")),
        ("zh", ("阶段 1：", "第 0 轮：", "已评估", "第 1 轮：", "已完成")),
    ):
        events: List[Dict[str, Any]] = []

        def _cb(r_idx: int, tot: int, ev: Dict[str, Any], _buf: List[Dict[str, Any]] = events) -> None:
            _buf.append(dict(ev))

        orch = MAPOrchestrator(output_dir=tmp_path / f"run_{lang}")
        orch.run_closed_loop_campaign(
            additive_name="D-Sorbitol",
            published_conc_mM=15.0,
            smiles="OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO",
            parent_electrolyte="2 M ZnSO4",
            target_salt="Zn(OTf)2",
            doe_method="lhs",
            initial_samples=3,
            max_iterations=2,
            samples_per_iteration=1,
            use_benchmark=True,
            no_html=True,
            seed=42,
            progress_callback=_cb,
            lang=lang,
        )
        all_msgs = "\n".join(str(e.get("message") or "") for e in events)
        for phrase in expected_phrases:
            assert phrase in all_msgs, f"Missing '{phrase}' in lang='{lang}' progress messages:\n{all_msgs}"

        # Canonical event["status"] remains machine-canonical regardless of lang
        eval_events = [e for e in events if e.get("phase") == "evaluation"]
        assert eval_events
        for ev in eval_events:
            assert ev["status"] in {"viable", "censored", "shorted", "passivated", "failed", "pending_cycling"}


# ---------------------------------------------------------------------------
# 6. Streamlit AppTest: Tab 3 Canonical Ledger Editor + SelectboxColumn in EN/FR/ZH
# ---------------------------------------------------------------------------


@pytest.mark.ui
def test_fix09_tab3_apptest_canonical_ledger_and_localized_selectbox_en_fr_zh():
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    captured_editors: List[Dict[str, Any]] = []
    orig_data_editor = st.data_editor

    def _spy_data_editor(data: Any, *args: Any, **kwargs: Any) -> Any:
        captured_editors.append({"data": data, "kwargs": dict(kwargs)})
        return orig_data_editor(data, *args, **kwargs)

    seed_obs = [
        OptimizationObservation(
            sample_id="S01",
            vial_id="A1",
            iteration_round=0,
            additive_conc_mM=10.0,
            salt_conc_M=1.5,
            objectives={"active_lifespan_hours": 150.0, "mean_overpotential_mv": 25.0},
            status="viable",
            is_viable=True,
        ),
        OptimizationObservation(
            sample_id="S02",
            vial_id="A2",
            iteration_round=0,
            additive_conc_mM=20.0,
            salt_conc_M=1.5,
            objectives={"active_lifespan_hours": 0.0, "mean_overpotential_mv": None},
            status="shorted",
            failure_mode="dendritic_short",
            is_viable=False,
        ),
        OptimizationObservation(
            sample_id="S03",
            vial_id="A3",
            iteration_round=0,
            additive_conc_mM=30.0,
            salt_conc_M=1.5,
            objectives={"active_lifespan_hours": 180.0, "mean_overpotential_mv": 22.0},
            status="censored",
            is_viable=True,
            is_censored=True,
            censor_bound_hours=180.0,
        ),
    ]

    with patch.object(st, "data_editor", side_effect=_spy_data_editor):
        at = AppTest.from_file(APP_PATH, default_timeout=45.0)
        at.session_state["app_operating_mode"] = "custom"
        at.session_state["_last_operating_mode"] = "custom"
        at.session_state["_active_tab_id"] = "formulation"
        at.session_state["custom_additive_name"] = "D-Sorbitol"
        at.session_state["custom_smiles"] = "OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO"
        at.session_state["tab2_custom_additive_name_input"] = "D-Sorbitol"
        at.session_state["tab2_custom_smiles_input"] = "OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO"
        at.session_state["selected_target_salt"] = "Zn(OTf)2"
        at.session_state["bo_campaign_ledger"] = list(seed_obs)
        at.session_state["_bo_ledger_context"] = ("d-sorbitol", "Zn(OTf)2")

        for lang, expected_col1, expected_short_lbl, expected_rat_sub in (
            ("en", "Active Lifespan (h)", "Shorted", "Synergistic OTf"),
            ("fr", "Durée de vie active (h)", "Court-circuitée", "Participation synergique"),
            ("zh", "有效循环寿命 (h)", "短路", "协同参与溶剂化"),
        ):
            captured_editors.clear()
            at.session_state["app_language"] = lang
            at.run()
            assert not at.exception, f"Tab 3 raised under lang='{lang}': {at.exception}"

            ledger_calls = [
                c
                for c in captured_editors
                if str(c["kwargs"].get("key", "")).startswith("bo_ledger_editor_")
            ]
            assert ledger_calls, f"Expected bo_ledger_editor st.data_editor call in lang='{lang}'"
            call = ledger_calls[-1]
            df_in = call["data"]
            col_cfg = call["kwargs"]["column_config"]

            # Canonical DataFrame keys & canonical status values across all 3 languages
            assert "active_lifespan_hours" in df_in.columns
            assert "mean_overpotential_mv" in df_in.columns
            assert list(df_in["status"])[:3] == ["viable", "shorted", "right_censored"]

            # Localized UI header label and SelectboxColumn option display
            assert col_cfg["active_lifespan_hours"]["label"] == expected_col1
            st_cfg = col_cfg["status"]
            st_opts = list(st_cfg["type_config"]["options"])
            assert any(
                (opt.get("value") == "shorted" and opt.get("label") == expected_short_lbl)
                if isinstance(opt, dict)
                else False
                for opt in st_opts
            ), f"Expected SelectboxColumn localized label '{expected_short_lbl}' for 'shorted', got: {st_opts}"

            # Underlying session ledger statuses remain canonical (never corrupted by display labels)
            post_ledger = at.session_state["bo_campaign_ledger"]
            assert [o.status for o in post_ledger[:3]] == ["viable", "shorted", "censored"]

            # Anchor rationale refreshed to active language in markdown
            md_all = "\n".join(str(m.value) for m in at.markdown)
            assert expected_rat_sub in md_all, f"Expected localized rationale '{expected_rat_sub}' in lang='{lang}'"
