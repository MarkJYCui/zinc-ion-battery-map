"""
FIX-10a Regression Suite (Wave C i18n Part 4a):
- D2b-01 UI: Tab 1 (`ui/tabs/tab1_run.py`) & `ui/tabs/shared.py` Experiment Setup &
  Hero Winner banners, 11-column Evaluated Formulations table (canonical keys +
  localized `column_config`, `Round {n}`, `Status` via `format_bo_status_label`,
  `help=`, `alt=`), right-censored delta, live BO progress log lines, preload
  spinner, & fallback/error banners across EN/FR/ZH.
- D2b-07 (`shared.py`, `sidebar.py`, `app.py`, Tab 1): Paper & Batch-PDF card
  badges/fallbacks, transfer `(Factor: ...x)`, `{METHOD} Design`, `File:` /
  `Data Points:`, all 15 OT-2/DoE download `help=` tooltips, sidebar language
  `help=` & logo `alt=`, and dynamic localized `app.py` `page_title`.
- Strict 3-locale key, `{placeholder}`, HTML-tag parity, McCabe CC <= 25, and
  zero deprecated Streamlit API hygiene checks.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Dict, List
from unittest.mock import patch

import pytest

from localization import get_text
from models import (
    ActiveCyclingMetrics,
    CampaignResult,
    CandidateMolecule,
    Concentration,
    ConcentrationAnchor,
    DispensingSchedule,
    DoEPlan,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    ExtractedAdditive,
    FormulatedCellResult,
    FormulationPoint,
    NormalizedElectrochemicalData,
    OptimizationObservation,
    PaperMetadata,
    RoboticVial,
    SymmetricCellAnalysis,
    ZincIonBatteryContext,
)
from ui.tabs.shared import (
    build_active_formulation_transfer_html,
    build_batch_pdf_card_html,
    build_doe_rationale_card_html,
    build_hero_winner_card_html,
    build_literature_paper_card_view,
    build_tech_file_banner_html,
    format_extraction_method_badge,
    render_doe_download_buttons,
    render_experiment_setup_banner,
    render_ot2_download_buttons,
)
from ui.tabs.sidebar import _render_sidebar_logo
from ui.tabs.tab1_run import (
    _build_evaluated_cells_df,
    _make_bo_progress_callback,
    _render_top_formulation_section,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT_DIR / "app.py")
LOCALES_DIR = ROOT_DIR / "locales"
PLACEHOLDER_RE = re.compile(r"\{[A-Za-z0-9_]+(?::[^}]+)?\}")
HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")

FIX10A_TARGET_FILES = [
    ROOT_DIR / "app.py",
    ROOT_DIR / "ui" / "tabs" / "sidebar.py",
    ROOT_DIR / "ui" / "tabs" / "shared.py",
    ROOT_DIR / "ui" / "tabs" / "tab1_run.py",
]

FIX10A_NEW_KEYS = [
    "app_page_title",
    "alt_sidebar_logo",
    "sidebar_language_help",
    "badge_heuristic_fallback",
    "badge_cited_by",
    "card_co_additives_label",
    "paper_unknown_authors",
    "paper_default_venue",
    "paper_year_recent",
    "paper_untitled",
    "badge_source_pubchem_live",
    "badge_source_curated_db",
    "transfer_factor_badge",
    "doe_design_badge",
    "banner_file_label",
    "banner_data_points_label",
    "help_dl_dispensing_xlsx_compact",
    "help_dl_dispensing_xlsx",
    "help_dl_dispensing_docx_compact",
    "help_dl_dispensing_docx",
    "help_dl_dispensing_txt_compact",
    "help_dl_dispensing_txt",
    "help_dl_dispensing_json",
    "help_dl_doe_xlsx_compact",
    "help_dl_doe_xlsx",
    "help_dl_doe_docx_compact",
    "help_dl_doe_docx",
    "help_dl_doe_txt_compact",
    "help_dl_doe_txt",
    "help_dl_doe_json_compact",
    "help_dl_doe_json",
    "tab1_experiment_setup_banner_html",
    "hero_sample_title",
    "hero_discovered_in_round",
    "hero_evaluated_stable_note",
    "hero_cycles_failure_sub",
    "tab1_round_info_closed_loop",
    "tab1_round_info_single_pass",
    "tab1_bo_surface_error",
    "bo_right_censored_delta",
    "tab1_bo_progress_fallback",
    "tab1_bo_surrogate_log",
    "tab1_bo_round_complete_log",
    "tab1_modal_no_viable_warning",
    "bo_status_failed_banner",
    "tab1_bo_campaign_failed_error",
    "tab1_preload_spinner",
    "tab1_preload_error",
    "tab1_top_candidate_fallback_info",
    "tab1_no_winning_candidate_warning",
    "tab1_col_opt_round",
    "tab1_round_label",
    "tab1_col_frontier_status",
    "tab1_col_frontier_status_help",
    "tab1_col_additive_conc",
    "tab1_col_salt_conc",
    "tab1_col_stable_lifespan",
    "tab1_col_mean_overpot",
    "tab1_col_failure_mode",
    "tab1_col_perf_score",
    "tab1_col_perf_score_help",
    "alt_evaluated_formulations_tab1",
]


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


def _make_sample_plan_schedule_and_campaign() -> tuple[DoEPlan, DispensingSchedule, CampaignResult]:
    anchor = ConcentrationAnchor(
        additive_name="D-Sorbitol",
        smiles="OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO",
        published_concentration=15.0,
        parent_electrolyte="2 M ZnSO4",
        parent_salt="ZnSO4",
        parent_molarity=2.0,
        target_electrolyte="2 M Zn(OTf)2",
        target_electrolyte_salt="Zn(OTf)2",
        target_salt_molarity=2.0,
        scaling_factor=1.2,
        shifted_anchor_conc=18.0,
        min_conc=5.0,
        max_conc=50.0,
        electrolyte_adjustment_rationale="Cross-salt scaling test fixture.",
    )
    pts = [
        FormulationPoint(
            sample_id="S01",
            additive_conc_mM=15.0,
            salt_conc_M=2.0,
            point_type="lhs",
        ),
        FormulationPoint(
            sample_id="S02",
            additive_conc_mM=35.0,
            salt_conc_M=2.5,
            point_type="lhs",
        ),
        FormulationPoint(
            sample_id="S03",
            additive_conc_mM=25.0,
            salt_conc_M=1.8,
            point_type="bo_candidate",
        ),
    ]
    plan = DoEPlan(
        plan_id="PLAN_FIX10A",
        additive_name="D-Sorbitol",
        target_electrolyte_salt="Zn(OTf)2",
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=(1.0, 3.0),
        method="lhs",
        anchor=anchor,
        parameters=[],
        formulations=pts,
        electrolyte_adjustment_rationale="Cross-salt scaling test fixture.",
    )
    sched = DispensingSchedule(
        schedule_id="SCHED_FIX10A",
        target_electrolyte_salt="Zn(OTf)2",
        electrolyte_adjustment_rationale="Cross-salt scaling test fixture.",
        rack_format="24-vial rack",
        total_vials=3,
        total_volume_per_vial_uL=2000.0,
        additive_stock_conc_mM=500.0,
        salt_stock_conc_M=4.0,
        salt_stock_name="Zn(OTf)2",
        vials=[
            RoboticVial(
                vial_id=vid,
                sample_id=p.sample_id,
                rack_format="24-vial rack",
                row="A",
                col=idx + 1,
                additive_conc_mM=p.additive_conc_mM,
                salt_conc_M=p.salt_conc_M,
                target_volume_uL=2000.0,
                additive_stock_uL=200.0,
                salt_stock_uL=1000.0,
                water_uL=800.0,
            )
            for idx, (vid, p) in enumerate(zip(("A1", "A2", "A3"), pts))
        ],
    )

    norm_data = NormalizedElectrochemicalData(
        time_s=[0.0, 3600.0, 7200.0, 10800.0],
        display_time=[0.0, 1.0, 2.0, 3.0],
        time_unit="h",
        voltage_v=[0.022, -0.022, 0.023, -0.023],
        current_ma=[1.0, -1.0, 1.0, -1.0],
    )
    geom = ElectrodeGeometry(area_cm2=1.13)
    rep_viable = ElectrochemicalAnalysisReport(
        sample_id="S01",
        file_source="S01.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=geom,
        processed_data=norm_data,
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=80,
            total_lifespan_hours=160.0,
            mean_overpotential_mv=22.5,
            mean_hysteresis_mv=45.0,
            short_circuit_detected=False,
            failure_mode="none",
            active_cycling_metrics=ActiveCyclingMetrics(
                active_cycles=80,
                active_lifespan_hours=160.0,
                mean_overpotential_mv=22.5,
                mean_hysteresis_mv=45.0,
            ),
            total_test_summary={"failure_mode": "none", "short_circuit_detected": False},
        ),
    )
    rep_short = ElectrochemicalAnalysisReport(
        sample_id="S02",
        file_source="S02.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=geom,
        processed_data=norm_data,
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=12,
            total_lifespan_hours=24.0,
            mean_overpotential_mv=31.0,
            mean_hysteresis_mv=62.0,
            short_circuit_detected=True,
            failure_mode="dendritic_short",
            active_cycling_metrics=ActiveCyclingMetrics(
                active_cycles=10,
                active_lifespan_hours=20.0,
                mean_overpotential_mv=31.0,
                mean_hysteresis_mv=62.0,
            ),
            total_test_summary={"failure_mode": "dendritic_short", "short_circuit_detected": True},
        ),
    )
    cells = [
        FormulatedCellResult(
            sample_id="S01",
            vial_id="A1",
            additive_conc_mM=15.0,
            salt_conc_M=2.0,
            iteration_round=0,
            is_pareto_optimal=True,
            performance_score=110.34,
            status="completed",
            analysis_report=rep_viable,
        ),
        FormulatedCellResult(
            sample_id="S02",
            vial_id="A2",
            additive_conc_mM=35.0,
            salt_conc_M=2.5,
            iteration_round=0,
            is_pareto_optimal=False,
            performance_score=12.35,
            status="shorted",
            analysis_report=rep_short,
        ),
        FormulatedCellResult(
            sample_id="S03",
            vial_id="A3",
            additive_conc_mM=25.0,
            salt_conc_M=1.8,
            iteration_round=1,
            is_pareto_optimal=True,
            performance_score=140.0,
            status="right_censored",
            analysis_report=rep_viable,
        ),
    ]
    observations = [
        OptimizationObservation(
            sample_id="S01",
            vial_id="A1",
            iteration_round=0,
            additive_conc_mM=15.0,
            salt_conc_M=2.0,
            status="viable",
            failure_mode="none",
            objectives={"active_lifespan_hours": 160.0, "mean_overpotential_mv": 22.5},
            performance_score=110.34,
            is_viable=True,
        ),
        OptimizationObservation(
            sample_id="S02",
            vial_id="A2",
            iteration_round=0,
            additive_conc_mM=35.0,
            salt_conc_M=2.5,
            status="shorted",
            failure_mode="dendritic_short",
            objectives={"active_lifespan_hours": 20.0, "mean_overpotential_mv": 31.0},
            performance_score=0.0,
            is_viable=False,
        ),
        OptimizationObservation(
            sample_id="S03",
            vial_id="A3",
            iteration_round=1,
            additive_conc_mM=25.0,
            salt_conc_M=1.8,
            status="censored",
            is_censored=True,
            censor_bound_hours=160.0,
            failure_mode="none",
            objectives={"active_lifespan_hours": 160.0, "mean_overpotential_mv": 22.5},
            performance_score=140.0,
            is_viable=True,
        ),
    ]
    campaign = CampaignResult(
        campaign_id="CAMP_FIX10A",
        target_salt="Zn(OTf)2",
        formulation_plan=plan,
        formulation_plans=[plan],
        dispensing_schedule=sched,
        dispensing_schedules=[sched],
        cell_results=cells,
        observations=observations,
        best_candidate=cells[0],
        output_dir="in-memory",
    )
    return plan, sched, campaign


# ---------------------------------------------------------------------------
# 1. Locale Parity, Key Resolution, Complexity & Streamlit API Hygiene
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_fix10a_locale_parity_and_ui_hygiene():
    catalogs = {
        lang: json.loads((LOCALES_DIR / f"{lang}.json").read_text(encoding="utf-8"))
        for lang in ("en", "fr", "zh")
    }
    en_keys = set(catalogs["en"])
    assert set(catalogs["fr"]) == en_keys
    assert set(catalogs["zh"]) == en_keys
    assert len(en_keys) >= 1130

    for key in sorted(en_keys):
        en_ph = sorted(PLACEHOLDER_RE.findall(catalogs["en"][key]))
        en_tags = sorted(HTML_TAG_RE.findall(catalogs["en"][key]))
        for lang in ("fr", "zh"):
            assert sorted(PLACEHOLDER_RE.findall(catalogs[lang][key])) == en_ph, (
                f"Placeholder mismatch for {key} in {lang}"
            )
            assert sorted(HTML_TAG_RE.findall(catalogs[lang][key])) == en_tags, (
                f"HTML tag mismatch for {key} in {lang}"
            )

    for key in FIX10A_NEW_KEYS:
        assert key in en_keys, f"Missing FIX-10a key {key}"
        for lang in ("en", "fr", "zh"):
            assert catalogs[lang][key].strip(), f"Empty value for {key} in {lang}"
        assert catalogs["fr"][key] != catalogs["en"][key], f"FR copy-paste for {key}"
        assert catalogs["zh"][key] != catalogs["en"][key], f"ZH copy-paste for {key}"

    # Verify McCabe CC <= 25, zero use_container_width / st.components.v1, and valid tr(...) keys
    for path in FIX10A_TARGET_FILES:
        src = path.read_text(encoding="utf-8")
        assert "use_container_width" not in src, f"Forbidden use_container_width in {path.name}"
        assert "st.components.v1" not in src, f"Forbidden st.components.v1 in {path.name}"
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cc = _mccabe_cc(node)
                assert cc <= 25, f"{path.name}:{node.name} has McCabe CC={cc} > 25"
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "tr"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                tr_key = node.args[0].value
                assert tr_key in en_keys, f"Missing locale key {tr_key!r} referenced in {path.name}"


# ---------------------------------------------------------------------------
# 2. Tab 1 Hero Card, Setup Banner, Evaluated Table & Progress Callback (D2b-01)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("lang", "expected_substrings", "forbidden_substrings"),
    [
        (
            "en",
            [
                "Sample S01 (A1)",
                "Discovered in <strong>Round 2</strong>",
                "Evaluated during stable cycling (before failure)",
                "75 cycles (Failure: No Failure)",
            ],
            [],
        ),
        (
            "fr",
            [
                "Échantillon S01 (A1)",
                "Découvert au <strong>Tour 2</strong>",
                "Évalué pendant le cyclage stable (avant défaillance)",
                "75 cycles (Défaillance : Aucune)",
            ],
            ["Sample S01", "Discovered in", "Evaluated during stable cycling", "Failure:"],
        ),
        (
            "zh",
            [
                "样品 S01（A1）",
                "发现于 <strong>第 2 轮</strong>",
                "基于稳定循环阶段（失效前）评估",
                "75 圈（失效模式：无失效）",
            ],
            ["Sample S01", "Discovered in", "Evaluated during stable cycling", "Failure:"],
        ),
    ],
)
def test_fix10a_hero_winner_card_trilingual(
    lang: str,
    expected_substrings: List[str],
    forbidden_substrings: List[str],
):
    fail_lbl = {"en": "No Failure", "fr": "Aucune", "zh": "无失效"}[lang]
    with patch("ui.i18n.get_current_lang", return_value=lang):
        html = build_hero_winner_card_html(
            sample_id="S01",
            vial_id="A1",
            round_num=2,
            is_pareto=True,
            score_disp="95.00",
            add_conc_disp="15.0 mM",
            additive_name="D-Sorbitol",
            salt_conc_disp="2.00 M",
            target_salt="Zn(OTf)2",
            life_disp="150.0 h",
            cyc_disp="75",
            fail_mode=fail_lbl,
            overpot_disp="22.0 mV",
        )
    for token in expected_substrings:
        assert token in html
    for bad in forbidden_substrings:
        assert bad not in html


@pytest.mark.unit
@pytest.mark.parametrize(
    ("lang", "expected_tokens", "forbidden_tokens"),
    [
        ("en", ["Experiment Setup:", "in 2 M ZnSO₄", "Transferred to", "using LHS"], []),
        ("fr", ["Configuration de l'expérience :", "dans 2 M ZnSO₄", "Transféré vers", "via LHS"], ["Experiment Setup:", "Transferred to"]),
        ("zh", ["实验配置：", "于 2 M ZnSO₄ 中", "使用 LHS 迁移至"], ["Experiment Setup:", "Transferred to"]),
    ],
)
def test_fix10a_experiment_setup_banner_trilingual(
    lang: str,
    expected_tokens: List[str],
    forbidden_tokens: List[str],
):
    captured: List[str] = []
    with (
        patch("ui.i18n.get_current_lang", return_value=lang),
        patch("ui.tabs.shared.st.markdown", side_effect=lambda s, **kw: captured.append(str(s))),
    ):
        render_experiment_setup_banner(
            additive_name="D-Sorbitol",
            published_conc_mM=15.0,
            parent_electrolyte="2 M ZnSO4",
            target_salt="Zn(OTf)2",
            doe_method="lhs",
            round_info=get_text("tab1_round_info_closed_loop", lang=lang, rounds=2, batch1=4, followup=2),
        )
    assert len(captured) == 1
    for tok in expected_tokens:
        assert tok in captured[0]
    for bad in forbidden_tokens:
        assert bad not in captured[0]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("lang", "round0_lbl", "round1_lbl", "s01_status", "s02_status", "s03_status"),
    [
        ("en", "Round 0", "Round 1", "Viable", "Shorted", "Right-Censored"),
        ("fr", "Tour 0", "Tour 1", "Viable", "Court-circuitée", "Censurée à droite"),
        ("zh", "第 0 轮", "第 1 轮", "可行", "短路", "右删失"),
    ],
)
def test_fix10a_evaluated_cells_df_trilingual(
    lang: str,
    round0_lbl: str,
    round1_lbl: str,
    s01_status: str,
    s02_status: str,
    s03_status: str,
):
    _, _, campaign = _make_sample_plan_schedule_and_campaign()
    with (
        patch("ui.i18n.get_current_lang", return_value=lang),
        patch("ui.tabs.tab1_run.get_current_lang", return_value=lang),
    ):
        df = _build_evaluated_cells_df(campaign).set_index("Sample ID")

    # Canonical column keys remain intact across all languages
    assert list(df.columns) == [
        "Vial",
        "Optimization Round",
        "Frontier Status",
        "Additive Conc (mM)",
        "Salt Conc (M)",
        "Stable Lifespan (h)",
        "Mean Overpot (mV)",
        "Failure Mode",
        "Performance Score",
        "Status",
    ]
    assert df.loc["S01", "Optimization Round"] == round0_lbl
    assert df.loc["S03", "Optimization Round"] == round1_lbl
    assert df.loc["S01", "Status"] == s01_status
    assert df.loc["S02", "Status"] == s02_status
    assert df.loc["S03", "Status"] == s03_status


@pytest.mark.unit
@pytest.mark.parametrize(
    ("lang", "expected_surrogate", "expected_complete", "expected_fallback"),
    [
        ("en", "Round 1 BO Surrogate", "Round 1 Complete:", "Round 1/2..."),
        ("fr", "Modèle de substitution BO — Tour 1", "Tour 1 terminé :", "Tour 1/2..."),
        ("zh", "第 1 轮贝叶斯代理模型", "第 1 轮完成：", "第 1/2 轮..."),
    ],
)
def test_fix10a_bo_progress_callback_and_top_formulation_fallbacks_trilingual(
    lang: str,
    expected_surrogate: str,
    expected_complete: str,
    expected_fallback: str,
):
    writes: List[str] = []
    progress_texts: List[str] = []
    status_box = SimpleNamespace(write=lambda msg: writes.append(str(msg)))
    progress_bar = SimpleNamespace(progress=lambda _f, text="": progress_texts.append(str(text)))

    with (
        patch("ui.i18n.get_current_lang", return_value=lang),
        patch("ui.tabs.tab1_run.get_current_lang", return_value=lang),
    ):
        cb = _make_bo_progress_callback(status_box, progress_bar)
        cb(1, 2, {"phase": "bo_propose", "stage": "complete", "best_viable_score": 88.5, "pareto_hypervolume": 42.1})
        cb(1, 2, {"phase": "round_complete", "n_viable": 3, "n_total": 4, "n_pareto": 2, "best_score": 91.2, "pareto_hypervolume": 45.0})

    assert expected_fallback in progress_texts[0]
    assert expected_surrogate in writes[0]
    assert expected_complete in writes[1]
    if lang != "en":
        assert "Best Viable Score" not in writes[0]
        assert "Pareto-optimal)" not in writes[1]

    # Top formulation fallback candidate (no symmetric_cell report) & empty winner
    _, _, campaign = _make_sample_plan_schedule_and_campaign()
    cell_no_rep = campaign.cell_results[0].model_copy(update={"analysis_report": None})
    camp_fallback = campaign.model_copy(update={"best_candidate": cell_no_rep})
    camp_empty = campaign.model_copy(update={"best_candidate": None})

    infos: List[str] = []
    warnings: List[str] = []
    with (
        patch("ui.i18n.get_current_lang", return_value=lang),
        patch("ui.tabs.tab1_run.render_section_title"),
        patch("ui.tabs.tab1_run.st.info", side_effect=lambda msg: infos.append(str(msg))),
        patch("ui.tabs.tab1_run.st.warning", side_effect=lambda msg: warnings.append(str(msg))),
    ):
        _render_top_formulation_section(camp_fallback)
        _render_top_formulation_section(camp_empty)

    assert len(infos) == 1 and "S01" in infos[0]
    assert len(warnings) == 1 and warnings[0] == get_text("tab1_no_winning_candidate_warning", lang=lang)
    if lang != "en":
        assert "Top Candidate:" not in infos[0]
        assert "No viable winning candidate" not in warnings[0]


# ---------------------------------------------------------------------------
# 3. Shared Paper/PDF Cards, Transfer/DoE/Tech Banners & 15 Download Tooltips (D2b-07)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("lang", ["en", "fr", "zh"])
def test_fix10a_shared_cards_banners_and_15_download_tooltips(lang: str):
    plan, sched, _ = _make_sample_plan_schedule_and_campaign()

    paper_full = PaperMetadata(
        paper_id="W1",
        title="ZnSO4 Additive Study",
        authors=["A. Researcher"],
        year=2025,
        venue="Energy Storage Materials",
        doi="10.1016/j.ensm.2025.00001",
        abstract="2 M ZnSO4 with D-Sorbitol.",
        citation_count=19,
    )
    paper_empty = PaperMetadata(
        paper_id="W2",
        title="",
        authors=[],
        year=None,
        venue="",
        doi="",
        abstract="",
        citation_count=None,
    )
    add1 = ExtractedAdditive(
        name="D-Sorbitol",
        smiles="OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO",
        optimal_concentration=Concentration(value=15.0, unit="mM", raw_text="15 mM"),
        primary_mechanisms=["HER suppression"],
        mechanism_summary="Stabilizes Zn.",
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
        extraction_method="heuristic",
    )
    add2 = ExtractedAdditive(
        name="Urea",
        smiles="NC(=O)N",
        optimal_concentration=Concentration(value=10.0, unit="mM", raw_text="10 mM"),
        primary_mechanisms=["Solvation"],
        mechanism_summary="Co-additive.",
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )
    sugg_pubchem = CandidateMolecule(
        name="Xylitol",
        smiles="OCC(O)C(O)C(O)CO",
        similarity_score=0.82,
        similarity_metric="Tanimoto (PubChem Live)",
        molecular_weight=152.15,
        logp=-2.5,
        logs=0.8,
        tpsa=101.15,
        hbd=5,
        hba=5,
        rotatable_bonds=4,
        rationale="Polyol analogue.",
    )
    sugg_curated = sugg_pubchem.model_copy(update={"similarity_metric": "Tanimoto (Curated DB)"})

    with patch("ui.i18n.get_current_lang", return_value=lang):
        badge_h = format_extraction_method_badge("heuristic")
        assert get_text("badge_heuristic_fallback", lang=lang) in badge_h

        view_full = build_literature_paper_card_view(paper=paper_full, paper_additives=[add1, add2])
        assert get_text("badge_cited_by", lang=lang, count=19) in view_full.card_html
        assert get_text("card_co_additives_label", lang=lang, count=1) in view_full.card_html
        assert get_text("badge_heuristic_fallback", lang=lang) in view_full.card_html

        view_empty = build_literature_paper_card_view(paper=paper_empty, paper_additives=[])
        assert get_text("paper_unknown_authors", lang=lang) in view_empty.card_html
        assert get_text("paper_default_venue", lang=lang) in view_empty.card_html
        assert get_text("paper_year_recent", lang=lang) in view_empty.card_html
        assert get_text("paper_untitled", lang=lang) in view_empty.card_html

        pdf_pc = build_batch_pdf_card_html(
            filename="a.pdf", additive=add1, suggested_analogue=sugg_pubchem, summary="ok"
        )
        pdf_db = build_batch_pdf_card_html(
            filename="b.pdf", additive=add1, suggested_analogue=sugg_curated, summary="ok"
        )
        assert get_text("badge_source_pubchem_live", lang=lang) in pdf_pc
        assert get_text("badge_source_curated_db", lang=lang) in pdf_db

        transfer_html = build_active_formulation_transfer_html(
            parent_electrolyte="2 M ZnSO₄",
            parent_conc_label="15 mM",
            target_electrolyte="2 M Zn(OTf)₂",
            scaling_factor=1.25,
        )
        assert get_text("transfer_factor_badge", lang=lang, factor=1.25) in transfer_html

        rationale_html = build_doe_rationale_card_html(
            method="lhs",
            anchor_desc_html="A",
            solubility_desc_html="S",
            sampling_desc_html="M",
            salt_desc_html="E",
        )
        assert get_text("doe_design_badge", lang=lang, method="LHS") in rationale_html

        tech_html = build_tech_file_banner_html(
            tech_display_name="Symmetric",
            file_source="run.csv",
            points_count=400,
            dur_label="Duration",
            dur_display="120 h",
        )
        assert f'{get_text("banner_file_label", lang=lang)}:' in tech_html
        assert f'{get_text("banner_data_points_label", lang=lang)}:' in tech_html

        # Capture all 15 OT-2 & DoE download tooltips (full + compact)
        tooltips: Dict[str, str] = {}
        with patch(
            "ui.tabs.shared.st.download_button",
            side_effect=lambda *_a, **kw: tooltips.__setitem__(kw["key"], kw["help"]),
        ):
            render_ot2_download_buttons(sched, key_prefix="full", compact_help=False)
            render_ot2_download_buttons(sched, key_prefix="compact", compact_help=True)
            render_doe_download_buttons(plan, key_prefix="full", compact_help=False)
            render_doe_download_buttons(plan, key_prefix="compact", compact_help=True)

        assert len(tooltips) == 16
        assert len(set(tooltips.values())) == 15
        expected_map = {
            "full_btn_dl_dispensing_xlsx": "help_dl_dispensing_xlsx",
            "compact_btn_dl_dispensing_xlsx": "help_dl_dispensing_xlsx_compact",
            "full_btn_dl_dispensing_docx": "help_dl_dispensing_docx",
            "compact_btn_dl_dispensing_docx": "help_dl_dispensing_docx_compact",
            "full_btn_dl_dispensing_txt": "help_dl_dispensing_txt",
            "compact_btn_dl_dispensing_txt": "help_dl_dispensing_txt_compact",
            "full_btn_dl_dispensing_json": "help_dl_dispensing_json",
            "compact_btn_dl_dispensing_json": "help_dl_dispensing_json",
            "full_btn_dl_doe_xlsx": "help_dl_doe_xlsx",
            "compact_btn_dl_doe_xlsx": "help_dl_doe_xlsx_compact",
            "full_btn_dl_doe_docx": "help_dl_doe_docx",
            "compact_btn_dl_doe_docx": "help_dl_doe_docx_compact",
            "full_btn_dl_doe_txt": "help_dl_doe_txt",
            "compact_btn_dl_doe_txt": "help_dl_doe_txt_compact",
            "full_btn_dl_doe_json": "help_dl_doe_json",
            "compact_btn_dl_doe_json": "help_dl_doe_json_compact",
        }
        for widget_key, loc_key in expected_map.items():
            assert tooltips[widget_key] == get_text(loc_key, lang=lang)

        if lang != "en":
            assert "Heuristic Fallback" not in badge_h
            assert "Cited by 19" not in view_full.card_html
            assert "Co-Additives (1)" not in view_full.card_html
            assert "Unknown Authors" not in view_empty.card_html
            assert "Peer-Reviewed Academic Publication" not in view_empty.card_html
            assert "Untitled Paper" not in view_empty.card_html
            assert "Curated Database" not in pdf_db
            assert "Factor: 1.25x" not in transfer_html
            assert "LHS Design" not in rationale_html
            assert "Data Points:" not in tech_html


@pytest.mark.unit
@pytest.mark.parametrize("lang", ["en", "fr", "zh"])
def test_fix10a_sidebar_logo_png_fallback_alt_localized(tmp_path: Path, lang: str):
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    captured_alt: List[str] = []
    with (
        patch("ui.i18n.get_current_lang", return_value=lang),
        patch("ui.tabs.sidebar._load_sidebar_logo_svg", return_value=None),
        patch("ui.tabs.sidebar.st.image", side_effect=lambda *_a, **kw: captured_alt.append(str(kw.get("alt")))),
    ):
        _render_sidebar_logo(tmp_path)
    assert captured_alt == [get_text("alt_sidebar_logo", lang=lang)]


# ---------------------------------------------------------------------------
# 4. End-to-End Streamlit AppTest: Tab 1 + Sidebar + app.py Across EN / FR / ZH
# ---------------------------------------------------------------------------


@pytest.mark.ui
def test_fix10a_apptest_tab1_sidebar_and_page_title_en_fr_zh():
    from streamlit.testing.v1 import AppTest

    _, _, campaign = _make_sample_plan_schedule_and_campaign()
    at = AppTest.from_file(APP_PATH, default_timeout=40.0)
    at.session_state["app_operating_mode"] = "demo"
    at.session_state["campaign_result"] = campaign
    at.session_state["demo_formulation_plan"] = campaign.formulation_plan
    at.session_state["demo_dispensing_schedule"] = campaign.dispensing_schedule
    at.run()
    assert not at.exception, f"Initial Demo Tab 1 run failed: {at.exception}"

    for lang in ("en", "fr", "zh"):
        at.sidebar.selectbox(key="app_language").set_value(lang).run()
        assert not at.exception, f"Tab 1 run in {lang!r} failed: {at.exception}"

        # Sidebar language selector help
        lang_sb = at.sidebar.selectbox(key="app_language")
        assert lang_sb.help == get_text("sidebar_language_help", lang=lang)

        # Tab 1 Experiment Setup & Hero Winner HTML
        md_all = "\n".join(str(m.value) for m in at.markdown)
        assert get_text("hero_evaluated_stable_note", lang=lang) in md_all
        assert get_text("hero_discovered_in_round", lang=lang, round_num=0) in md_all
        if lang != "en":
            assert "Experiment Setup:" not in md_all
            assert "Evaluated during stable cycling (before failure)" not in md_all

        # Tab 1 Evaluated Formulations DataFrame: localized column_config, help, alt, and cell values
        assert len(at.dataframe) >= 1
        df_elem = at.dataframe[0]
        df_val = df_elem.value
        assert df_val.loc[0, "Optimization Round"] == get_text("tab1_round_label", lang=lang, round_num=0)
        assert df_val.loc[0, "Status"] == get_text("bo_status_viable", lang=lang)
        assert df_val.loc[1, "Status"] == get_text("bo_status_shorted", lang=lang)
        assert df_val.loc[2, "Status"] == get_text("bo_status_right_censored", lang=lang)

        col_cfg = json.loads(df_elem.proto.columns)
        assert col_cfg["Sample ID"]["label"] == get_text("bo_col_sample_id", lang=lang)
        assert col_cfg["Vial"]["label"] == get_text("bo_col_vial", lang=lang)
        assert col_cfg["Optimization Round"]["label"] == get_text("tab1_col_opt_round", lang=lang)
        assert col_cfg["Frontier Status"]["label"] == get_text("tab1_col_frontier_status", lang=lang)
        assert col_cfg["Frontier Status"]["help"] == get_text("tab1_col_frontier_status_help", lang=lang)
        assert col_cfg["Additive Conc (mM)"]["label"] == get_text("tab1_col_additive_conc", lang=lang)
        assert col_cfg["Salt Conc (M)"]["label"] == get_text("tab1_col_salt_conc", lang=lang)
        assert col_cfg["Stable Lifespan (h)"]["label"] == get_text("tab1_col_stable_lifespan", lang=lang)
        assert col_cfg["Mean Overpot (mV)"]["label"] == get_text("tab1_col_mean_overpot", lang=lang)
        assert col_cfg["Failure Mode"]["label"] == get_text("tab1_col_failure_mode", lang=lang)
        assert col_cfg["Performance Score"]["label"] == get_text("tab1_col_perf_score", lang=lang)
        assert col_cfg["Performance Score"]["help"] == get_text("tab1_col_perf_score_help", lang=lang)
        assert col_cfg["Status"]["label"] == get_text("bo_col_status", lang=lang)
        assert df_elem.proto.alt == get_text("alt_evaluated_formulations_tab1", lang=lang)

        # BO diagnostics right-censored delta localized (campaign has 1 right-censored observation)
        metric_deltas = [str(m.delta) for m in at.metric if m.delta]
        assert get_text("bo_right_censored_delta", lang=lang, count=1) in metric_deltas
        if lang != "en":
            assert "1 right-censored" not in metric_deltas
            assert "Evaluated electrolyte formulations" not in df_elem.proto.alt
