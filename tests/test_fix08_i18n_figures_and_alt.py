"""
FIX-08 Regression Suite (Wave C i18n Part 2):
- D2a-02: BO Surface & Convergence Plotly figure builders (`bo_figures.py`) trilingual
  EN/FR/ZH localization (axes, colorbars, `_OBS_STATUS_STYLES`, polytope, next-batch,
  ESOL cap vline/headroom badge, hovertemplates, empty states, convergence annotations)
- D2a-03: `common.format_failure_mode_label(..., lang=...)` + all 10 live Plotly builders in
  `technique_figures.py` (`CV`, `LSV`, `dQ/dV`, `Symmetric`, `Asymmetric`, `Full Cell`,
  `Generic`, `DoE`, `OT-2`, `Pareto`), integer-keyed Pareto `_PARETO_ROUND_COLORS` preservation
  across EN/FR/ZH, and removal of hardcoded English Tab 4 overrides
- D2a-07: Localized `st.plotly_chart(..., alt=...)` accessibility strings across Tabs 1, 3, 4, 5
  and dynamic `fc.capacity_unit` (`mAh/g`, `mAh/cm²`, `mAh`) preservation on `fig_fc` y-axis & trace
- Strict 3-locale key, `{placeholder}`, and HTML-tag parity + UI McCabe CC <= 25 & hygiene check.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import pytest

from analysis.visualization.bo_figures import (
    create_bo_convergence_figure,
    create_bo_surface_figure,
)
from analysis.visualization.common import format_failure_mode_label
from analysis.visualization.technique_figures import (
    _PARETO_ROUND_COLORS,
    create_asymmetric_figures,
    create_cv_figure,
    create_doe_design_figure,
    create_dqdv_figure,
    create_full_cell_figures,
    create_generic_figures,
    create_lsv_figures,
    create_ot2_heatmap_figure,
    create_pareto_figure,
    create_symmetric_figures,
)
from localization import TRANSLATIONS
from models import (
    AsymmetricHalfCellAnalysis,
    AsymmetricHalfCellCycleMetric,
    BOCandidateSuggestion,
    ConcentrationAnchor,
    CVAnalysis,
    DispensingSchedule,
    DoEPlan,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    FormulatedCellResult,
    FormulationConstraints,
    FormulationPoint,
    FullCellAnalysis,
    LSVAnalysis,
    NormalizedElectrochemicalData,
    OptimizationObservation,
    RoboticVial,
    SymmetricCellAnalysis,
    SymmetricCellCycleMetric,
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


def _make_norm(n: int = 40, time_unit: str = "h") -> NormalizedElectrochemicalData:
    t_s = np.linspace(0.0, 7200.0, n).tolist()
    scale = {"s": 1.0, "min": 1.0 / 60.0, "h": 1.0 / 3600.0}[time_unit]
    v_half = np.linspace(0.8, 1.8, n // 2)
    v = np.concatenate([v_half, v_half[::-1]]).tolist()
    i_ma = [1.2] * (n // 2) + [-1.2] * (n - n // 2)
    return NormalizedElectrochemicalData(
        time_s=t_s,
        display_time=[t * scale for t in t_s],
        time_unit=time_unit,
        voltage_v=v,
        current_ma=i_ma,
        current_density_ma_cm2=i_ma,
        capacity_mah=np.linspace(0.0, 1.2, n).tolist(),
        areal_capacity_mah_cm2=np.linspace(0.0, 1.2, n).tolist(),
        specific_capacity_mah_g=np.linspace(0.0, 180.0, n).tolist(),
        cycle_number=[1] * n,
    )


def _make_anchor(ceiling_mM: float | None = 45.0) -> ConcentrationAnchor:
    return ConcentrationAnchor(
        additive_name="Thiourea",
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
        max_conc=40.0,
        solubility_ceiling_mM=ceiling_mM,
        is_capped_by_solubility=ceiling_mM is not None,
        electrolyte_adjustment_rationale="Baseline",
    )


# ---------------------------------------------------------------------------
# 1. Strict 3-Locale Parity & UI Complexity / Hygiene Gate
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_fix08_strict_three_locale_parity_and_ui_complexity():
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
        ROOT_DIR / "ui" / "i18n.py",
        ROOT_DIR / "ui" / "tabs" / "tab1_run.py",
        ROOT_DIR / "ui" / "tabs" / "tab3_formulation.py",
        ROOT_DIR / "ui" / "tabs" / "tab4_analysis.py",
        ROOT_DIR / "ui" / "tabs" / "tab5_summary.py",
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
# 2. common.format_failure_mode_label Trilingual & Fallback Contract
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_fix08_common_format_failure_mode_label_trilingual():
    assert format_failure_mode_label("dendritic_short", lang="en") == "Dendritic Short Circuit"
    assert format_failure_mode_label("dendritic_short", lang="fr") == "Court-Circuit Dendritique"
    assert format_failure_mode_label("dendritic_short", lang="zh") == "枝晶短路穿透"

    assert format_failure_mode_label("soft_short", lang="fr") == "Micro-Court-Circuit"
    assert format_failure_mode_label("soft_short", lang="zh") == "微短路/软短路"

    assert format_failure_mode_label("polarization_cut_off", lang="fr") == "Coupure par Forte Polarisation"
    assert format_failure_mode_label("polarization_cut_off", lang="zh") == "高极化电压截止"

    assert format_failure_mode_label(None, lang="fr") == "Aucune Défaillance (Cyclage Stable)"
    assert format_failure_mode_label("none", lang="zh") == "无 (稳定循环)"

    # Unknown custom token falls back cleanly to exports.formatting.format_failure_mode
    assert format_failure_mode_label("custom_thermal_event", lang="fr") == "Custom Thermal Event"


# ---------------------------------------------------------------------------
# 3. D2a-02: BO Surface & Convergence Figures (EN / FR / ZH)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_fix08_bo_surface_and_convergence_trilingual():
    grid_x = [5.0, 20.0, 40.0]
    grid_y = [1.0, 2.0, 3.0]
    z_mat = [[0.2, 0.5, 0.7], [0.4, 0.8, 0.6], [0.3, 0.6, 0.9]]
    surface_data = {
        "additive_grid_mM": grid_x,
        "salt_grid_M": grid_y,
        "acquisition": z_mat,
        "p_viable": z_mat,
        "mu": {"active_lifespan_hours": z_mat, "mean_overpotential_mv": z_mat},
        "sigma": {"active_lifespan_hours": z_mat, "mean_overpotential_mv": z_mat},
        "objective_directions": {
            "active_lifespan_hours": "maximize",
            "mean_overpotential_mv": "minimize",
        },
    }
    constraints_high = FormulationConstraints(
        additive_min_mM=1.0,
        additive_max_mM=50.0,
        salt_min_M=1.0,
        salt_max_M=3.0,
        solubility_ceiling_mM=500.0,
        solubility_applicable=True,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=3.5,
        total_volume_uL=2000.0,
        min_pipette_uL=5.0,
    )
    constraints_tight = constraints_high.model_copy(update={"solubility_ceiling_mM": 42.0})
    obs = [
        OptimizationObservation(
            sample_id="S1", iteration_round=0, additive_conc_mM=10.0, salt_conc_M=2.0,
            objectives={"active_lifespan_hours": 120.0, "mean_overpotential_mv": 30.0},
            performance_score=0.75, status="viable", is_viable=True,
        ),
        OptimizationObservation(
            sample_id="S2", iteration_round=0, additive_conc_mM=20.0, salt_conc_M=2.2,
            objectives={"active_lifespan_hours": 240.0, "mean_overpotential_mv": 28.0},
            performance_score=0.90, status="censored", is_viable=True, is_censored=True,
        ),
        OptimizationObservation(
            sample_id="S3", iteration_round=1, additive_conc_mM=35.0, salt_conc_M=2.5,
            objectives={"active_lifespan_hours": 0.0, "mean_overpotential_mv": None},
            performance_score=0.0, status="shorted", failure_mode="dendritic_short", is_viable=False,
        ),
        OptimizationObservation(
            sample_id="S4", iteration_round=1, additive_conc_mM=45.0, salt_conc_M=1.5,
            objectives={"active_lifespan_hours": 5.0, "mean_overpotential_mv": 280.0},
            performance_score=0.0, status="passivated", failure_mode="polarization_cut_off", is_viable=False,
        ),
    ]
    next_batch = [
        BOCandidateSuggestion(
            sample_id="S5",
            additive_conc_mM=15.0,
            salt_conc_M=1.8,
            predicted_means={"active_lifespan_hours": 260.0},
            predicted_stds={"active_lifespan_hours": 25.0},
            viability_probability=0.94,
            acquisition_value=0.412,
        )
    ]

    # French surface check
    fig_fr = create_bo_surface_figure(
        surface_data, observations=obs, next_batch=next_batch, constraints=constraints_high,
        layer="lifespan_mu", lang="fr",
    )
    fr_names = [t.name for t in fig_fr.data]
    assert "Polytope faisable (Stock + Pipette)" in fr_names
    assert "Lot suivant proposé (BO)" in fr_names
    assert "Censurée à droite (Survivante)" in fr_names
    assert "Court-circuitée" in fr_names
    assert "Passivée" in fr_names
    assert "Concentration en additif (mM)" in fig_fr.layout.xaxis.title.text
    assert "Concentration en sel" in fig_fr.layout.yaxis.title.text
    assert "Moyenne a posteriori GP" in fig_fr.layout.title.text
    assert any("marge élevée" in (a.text or "") for a in fig_fr.layout.annotations)
    # Check hover localization on contour, observation, and next-batch traces
    assert "Additif:" in (fig_fr.data[0].hovertemplate or "")
    shorted_tr = next(t for t in fig_fr.data if t.name == "Court-circuitée")
    assert "Tour 1" in shorted_tr.text[0] and "masquée" in shorted_tr.text[0]
    next_tr = next(t for t in fig_fr.data if t.name == "Lot suivant proposé (BO)")
    assert "Proposé : S5" in next_tr.text[0] and "Durée de vie active (h)" in next_tr.text[0]

    # Chinese surface check + tight ESOL vline + explicit caller title override
    fig_zh = create_bo_surface_figure(
        surface_data, observations=obs, next_batch=next_batch, constraints=constraints_tight,
        layer="overpotential_mu", title="自定义标题", lang="zh",
    )
    zh_names = [t.name for t in fig_zh.data]
    assert fig_zh.layout.title.text == "自定义标题"
    assert "可行多胞体（母液 + 移液约束）" in zh_names
    assert "推荐下一批配方 (BO)" in zh_names
    assert "右删失（存活）" in zh_names
    assert "短路" in zh_names
    assert "钝化" in zh_names
    assert "添加剂浓度 (mM)" in fig_zh.layout.xaxis.title.text
    assert "电解液主盐浓度 (M)" in fig_zh.layout.yaxis.title.text
    assert any("ESOL 80% 上限 (42.0 mM)" in (a.text or "") for a in fig_zh.layout.annotations)

    # Empty state & surrogate-pending fallback in FR & ZH
    fig_empty_zh = create_bo_surface_figure({}, layer="lifespan_sigma", lang="zh")
    assert "代理模型待拟合" in fig_empty_zh.layout.title.text
    assert any("暂无贝叶斯优化代理模型曲面" in (a.text or "") for a in fig_empty_zh.layout.annotations)

    # Convergence chart populated & empty in FR and ZH
    hv_hist = [
        {"iteration_round": 0, "pareto_hypervolume": 100.0, "best_score": 0.90},
        {"iteration_round": 1, "pareto_hypervolume": 120.0, "best_score": 0.90},
    ]
    conv_fr = create_bo_convergence_figure(obs, hypervolume_history=hv_hist, lang="fr")
    assert "Tour d'optimisation" in conv_fr.layout.xaxis.title.text
    assert "Hypervolume de Pareto cumulatif" in [t.name for t in conv_fr.data]
    assert "Meilleur score de mérite viable" in [t.name for t in conv_fr.data]
    ann_fr = " ".join(a.text or "" for a in conv_fr.layout.annotations)
    assert "censurée(s)" in ann_fr and "échouée(s)" in ann_fr

    conv_zh = create_bo_convergence_figure(obs, hypervolume_history=hv_hist, lang="zh")
    assert "优化轮次" in conv_zh.layout.xaxis.title.text
    assert "累计帕累托超体积" in [t.name for t in conv_zh.data]
    assert "最优可行综合评分" in [t.name for t in conv_zh.data]
    ann_zh = " ".join(a.text or "" for a in conv_zh.layout.annotations)
    assert "右删失" in ann_zh and "失效" in ann_zh

    conv_empty_fr = create_bo_convergence_figure([], lang="fr")
    assert any("Aucun tour d'optimisation BO" in (a.text or "") for a in conv_empty_fr.layout.annotations)


# ---------------------------------------------------------------------------
# 4. D2a-03: All 10 Technique/DoE/OT-2/Pareto Builders + Pareto Integer Colors
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_fix08_pareto_integer_round_colors_and_trilingual_localization():
    cells = [
        FormulatedCellResult(
            sample_id=f"S{r + 1}",
            vial_id=f"A{r + 1}",
            iteration_round=r,
            additive_conc_mM=5.0 + r * 5.0,
            salt_conc_M=2.0,
            performance_score=50.0 + r * 15.0,
            is_pareto_optimal=(r == 3),
            metadata={
                "objectives": {
                    "active_lifespan_hours": 100.0 + r * 40.0,
                    "mean_overpotential_mv": 40.0 - r * 3.0,
                },
                "failure_mode": "dendritic_short" if r == 0 else "none",
            },
        )
        for r in range(4)
    ]

    for lang, expected_prefix, expected_fail, expected_eval in (
        ("en", "Round ", "Dendritic Short Circuit", "Evaluated"),
        ("fr", "Tour ", "Court-Circuit Dendritique", "Évalué"),
        ("zh", "第 ", "枝晶短路穿透", "已评估"),
    ):
        fig = create_pareto_figure(cells, lang=lang)
        # First 4 traces correspond to Rounds 0..3; colors must match canonical _PARETO_ROUND_COLORS
        for r in range(4):
            tr_r = fig.data[r]
            assert tr_r.name.startswith(expected_prefix)
            assert tr_r.marker.color == _PARETO_ROUND_COLORS[r], (
                f"Round {r} color drifted in lang={lang}: {tr_r.marker.color}"
            )
        assert fig.data[0].customdata[0][6] == expected_fail
        assert fig.data[0].customdata[0][5] == expected_eval
        assert "Sample " not in (fig.data[0].hovertemplate or "") or lang == "en"

    # Empty Pareto localized in FR & ZH
    assert any("Aucune cellule viable" in (a.text or "") for a in create_pareto_figure([], lang="fr").layout.annotations)
    assert any("暂无具有有限有效过电位" in (a.text or "") for a in create_pareto_figure([], lang="zh").layout.annotations)


@pytest.mark.unit
def test_fix08_doe_ot2_and_electrochemical_technique_builders_trilingual():
    norm = _make_norm(40, time_unit="h")
    anchor = _make_anchor(ceiling_mM=500.0)
    plan = DoEPlan(
        plan_id="DOE_I18N",
        additive_name="Thiourea",
        target_electrolyte_salt="ZnSO4",
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=[1.0, 3.0],
        method="lhs",
        anchor=anchor,
        parameters=[],
        formulations=[FormulationPoint(sample_id="S01", additive_conc_mM=10.0, salt_conc_M=2.0)],
        electrolyte_adjustment_rationale="Test",
    )
    sched = DispensingSchedule(
        schedule_id="SCHED_I18N",
        target_electrolyte_salt="ZnSO4",
        electrolyte_adjustment_rationale="Test",
        rack_format="24-vial rack",
        total_vials=1,
        total_volume_per_vial_uL=2000.0,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=3.5,
        salt_stock_name="3.5 M ZnSO4",
        vials=[
            RoboticVial(
                vial_id="A1", sample_id="S01", rack_format="24-vial rack", row="A", col=1,
                additive_conc_mM=10.0, salt_conc_M=2.0, target_volume_uL=2000.0,
                additive_stock_uL=200.0, salt_stock_uL=1142.9, water_uL=657.1, is_feasible=False,
            )
        ],
    )

    # 1. DoE design figure in FR & ZH
    doe_fr = create_doe_design_figure(plan, lang="fr")
    assert "Matrice de formulation LHS" in doe_fr.layout.title.text
    assert any(t.name == "Tour 0 (DoE de référence)" for t in doe_fr.data)
    assert any(t.name == "Centre de référence" for t in doe_fr.data)
    assert "Flacon:" in (doe_fr.data[0].hovertemplate or "")

    doe_zh = create_doe_design_figure(plan, lang="zh")
    assert "配方设计矩阵" in doe_zh.layout.title.text
    assert any(t.name == "第 0 轮（基准 DoE）" for t in doe_zh.data)
    assert any(t.name == "基准参考中心" for t in doe_zh.data)
    assert any("高溶解度裕度" in (a.text or "") for a in doe_zh.layout.annotations)

    # 2. OT-2 heatmap in FR & ZH
    ot2_fr = create_ot2_heatmap_figure(sched, lang="fr")
    assert "Plan du plateau OT-2" in ot2_fr.layout.title.text
    assert ot2_fr.layout.xaxis.title.text == "Colonne"
    assert ot2_fr.layout.yaxis.title.text == "Ligne"
    assert "⚠ INFAIS." in ot2_fr.data[0].text[0][0]
    assert "Col. 1" in list(ot2_fr.data[0].x)
    assert "Flacon" in (ot2_fr.data[0].hovertemplate or "")

    ot2_zh = create_ot2_heatmap_figure(sched, lang="zh")
    assert "OT-2 台面孔位布局" in ot2_zh.layout.title.text
    assert ot2_zh.layout.xaxis.title.text == "列"
    assert ot2_zh.layout.yaxis.title.text == "行"
    assert "⚠ 不可行" in ot2_zh.data[0].text[0][0]
    assert "第 1 列" in list(ot2_zh.data[0].x)
    assert "添加剂母液" in (ot2_zh.data[0].hovertemplate or "")

    # 3. CV, LSV, dQ/dV, Symmetric, Asymmetric, Full-Cell (with mAh/cm² & mAh!), Generic
    base_rep = ElectrochemicalAnalysisReport(
        sample_id="TEST_I18N",
        file_source="cell_i18n.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=norm,
    )

    # CV
    cv_rep = base_rep.model_copy(update={
        "technique": ElectrochemicalTechnique.CV,
        "cv": CVAnalysis(
            anodic_peak_potential_epa_v=0.3, anodic_peak_current_ipa_ma=3.0,
            cathodic_peak_potential_epc_v=-0.1, cathodic_peak_current_ipc_ma=-3.0,
            plating_onset_potential_v=-0.05, stripping_onset_potential_v=0.06,
        ),
    })
    cv_fr = create_cv_figure(cv_rep, lang="fr")
    cv_zh = create_cv_figure(cv_rep, lang="zh")
    assert cv_fr.data[0].name == "Voltampérogramme cyclique"
    assert any("Amorçage dépôt" in (a.text or "") for a in cv_fr.layout.annotations)
    assert cv_zh.data[0].name == "循环伏安曲线"
    assert any("沉积起始电位" in (a.text or "") for a in cv_zh.layout.annotations)

    # LSV
    lsv_rep = base_rep.model_copy(update={
        "technique": ElectrochemicalTechnique.LSV,
        "lsv": LSVAnalysis(corrosion_potential_ecorr_v=-0.1, her_onset_potential_v=-0.25),
    })
    lsv_fr, tafel_fr = create_lsv_figures(lsv_rep, lang="fr")
    lsv_zh, tafel_zh = create_lsv_figures(lsv_rep, lang="zh")
    assert "Courbe de Polarisation LSV" in lsv_fr.layout.title.text
    assert "Pente de Tafel" in tafel_fr.layout.title.text
    assert "LSV 线性极化扫描曲线" in lsv_zh.layout.title.text
    assert "Tafel 动力学极化曲线" in tafel_zh.layout.title.text

    # dQ/dV
    dq_fr = create_dqdv_figure(base_rep, lang="fr")
    dq_zh = create_dqdv_figure(base_rep, lang="zh")
    assert "Analyse de capacité différentielle dQ/dV" in dq_fr.layout.title.text
    assert any("Décharge" in (t.name or "") for t in dq_fr.data)
    assert "微分容量分析 dQ/dV" in dq_zh.layout.title.text
    assert any("充电" in (t.name or "") for t in dq_zh.data)
    assert any("放电" in (t.name or "") for t in dq_zh.data)

    # Symmetric
    symm_rep = base_rep.model_copy(update={
        "symmetric_cell": SymmetricCellAnalysis(
            total_cycles=2, total_lifespan_hours=2.0, mean_overpotential_mv=35.0, mean_hysteresis_mv=70.0,
            cycle_metrics=[
                SymmetricCellCycleMetric(
                    cycle_number=1, plating_plateau_v=-0.035, stripping_plateau_v=0.035,
                    overpotential_mv=35.0, voltage_hysteresis_mv=70.0, areal_capacity_mah_cm2=1.0,
                )
            ],
        )
    })
    sv_fr, sc_fr = create_symmetric_figures(symm_rep, lang="fr")
    sv_zh, sc_zh = create_symmetric_figures(symm_rep, lang="zh")
    assert sv_fr.layout.xaxis.title.text == "Temps (h)"
    assert sc_fr is not None and sc_fr.data[0].name == "Surtension η (mV)"
    assert sv_zh.layout.xaxis.title.text == "时间 (h)"
    assert sc_zh is not None and sc_zh.data[1].name == "电压滞后 ΔV (mV)"

    # Asymmetric
    asym_rep = base_rep.model_copy(update={
        "technique": ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC,
        "asymmetric_cell": AsymmetricHalfCellAnalysis(
            total_cycles=1, average_ce_percent=99.1, final_ce_percent=99.1,
            cumulative_capacity_mah_cm2=1.0, mean_nucleation_overpotential_mv=25.0,
            cycle_metrics=[
                AsymmetricHalfCellCycleMetric(
                    cycle_number=1, plating_capacity_mah_cm2=1.0, stripping_capacity_mah_cm2=0.991,
                    coulombic_efficiency_percent=99.1, nucleation_overpotential_mv=25.0, plateau_overpotential_mv=18.0,
                )
            ],
        ),
    })
    av_fr, ace_fr, anuc_fr = create_asymmetric_figures(asym_rep, lang="fr")
    av_zh, ace_zh, anuc_zh = create_asymmetric_figures(asym_rep, lang="zh")
    assert av_fr.layout.xaxis.title.text == "Temps (h)"
    assert ace_fr is not None and ace_fr.layout.xaxis.title.text == "Numéro de Cycle"
    assert anuc_fr is not None and "nucléation" in anuc_fr.layout.yaxis.title.text
    assert av_zh.layout.xaxis.title.text == "时间 (h)"
    assert ace_zh is not None and ace_zh.layout.yaxis.title.text == "库仑效率 (%)"
    assert anuc_zh is not None and "成核过电位" in anuc_zh.layout.yaxis.title.text

    # Full Cell with dynamic capacity_unit ("mAh/cm²" and "mAh")
    for cap_unit in ("mAh/g", "mAh/cm²", "mAh"):
        fc_rep = base_rep.model_copy(update={
            "technique": ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
            "full_cell": FullCellAnalysis(
                initial_discharge_capacity_mah_g=2.5,
                final_discharge_capacity_mah_g=2.3,
                capacity_retention_percent=92.0,
                average_coulombic_efficiency_percent=99.2,
                total_cycles=2,
                cycle_numbers=[1, 2],
                discharge_capacities_mah_g=[2.5, 2.3],
                coulombic_efficiencies=[99.1, 99.3],
                capacity_unit=cap_unit,
            ),
        })
        for lang, expected_prefix in (("en", "Discharge Capacity"), ("fr", "Capacité de décharge"), ("zh", "放电容量")):
            fig_cap, fig_v = create_full_cell_figures(fc_rep, lang=lang)
            assert f"({cap_unit})" in fig_cap.layout.yaxis.title.text
            assert expected_prefix in fig_cap.layout.yaxis.title.text
            assert f"({cap_unit})" in fig_cap.data[0].name
            assert fig_v is not None

    # Generic
    gv_fr, gi_fr = create_generic_figures(base_rep, lang="fr")
    gv_zh, gi_zh = create_generic_figures(base_rep, lang="zh")
    assert gv_fr.layout.yaxis.title.text == "Tension (V)"
    assert gi_fr is not None and gi_fr.layout.yaxis.title.text == "Courant (mA)"
    assert gv_zh.layout.yaxis.title.text == "电压 (V)"
    assert gi_zh is not None and gi_zh.layout.yaxis.title.text == "电流 (mA)"


# ---------------------------------------------------------------------------
# 5. D2a-07 & UI Regression: Localized Chart alt= & Dynamic fc.capacity_unit
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_fix08_tab4_preserves_dynamic_capacity_unit_and_localizes_chart_alt():
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    captured: List[Dict[str, Any]] = []
    orig_plotly = st.plotly_chart

    def _spy(fig, *args, **kwargs):
        captured.append({"fig": fig, "alt": kwargs.get("alt")})
        return orig_plotly(fig, *args, **kwargs)

    rep_fc_areal = ElectrochemicalAnalysisReport(
        sample_id="FC_AREAL",
        file_source="FC_areal.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=_make_norm(30, time_unit="h"),
        full_cell=FullCellAnalysis(
            initial_discharge_capacity_mah_g=3.2,
            final_discharge_capacity_mah_g=3.0,
            capacity_retention_percent=93.8,
            average_coulombic_efficiency_percent=99.4,
            total_cycles=2,
            cycle_numbers=[1, 2],
            discharge_capacities_mah_g=[3.2, 3.0],
            coulombic_efficiencies=[99.3, 99.5],
            capacity_unit="mAh/cm²",
        ),
    )

    with patch.object(st, "plotly_chart", side_effect=_spy):
        at = AppTest.from_file(APP_PATH, default_timeout=40.0)
        at.session_state["app_operating_mode"] = "custom"
        at.session_state["_last_operating_mode"] = "custom"
        at.session_state["_active_tab_id"] = "analysis"
        at.session_state["custom_analysis_report"] = rep_fc_areal
        at.session_state["tab4_dqdv_exp"] = True
        at.session_state["_expander_open_states"] = {"tab4_dqdv_exp": True}

        for lang, expected_cap_y, expected_alt_sub, expected_dqdv_sub in (
            ("en", "Discharge Capacity (mAh/cm²)", "Full cell discharge capacity (mAh/cm²)", "Differential capacity"),
            ("fr", "Capacité de décharge (mAh/cm²)", "Capacité de décharge (mAh/cm²)", "capacité différentielle"),
            ("zh", "放电容量 (mAh/cm²)", "全电池放电容量（mAh/cm²）", "微分容量"),
        ):
            captured.clear()
            at.session_state["app_language"] = lang
            at.run()
            assert not at.exception, f"Tab 4 full-cell render failed in lang={lang}: {at.exception}"
            assert len(captured) == 3  # voltage, capacity/CE, dQ/dV
            fig_cap = captured[1]["fig"]
            assert fig_cap.layout.yaxis.title.text == expected_cap_y
            assert "(mAh/g)" not in fig_cap.layout.yaxis.title.text
            assert fig_cap.data[0].name == expected_cap_y
            assert expected_alt_sub in str(captured[1]["alt"])
            assert expected_dqdv_sub in str(captured[2]["alt"])


@pytest.mark.ui
def test_fix08_tabs1_3_5_localize_charts_and_alt_in_french_and_chinese():
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    captured: List[Dict[str, Any]] = []
    orig_plotly = st.plotly_chart

    def _spy(fig, *args, **kwargs):
        captured.append({"fig": fig, "alt": kwargs.get("alt")})
        return orig_plotly(fig, *args, **kwargs)

    with patch.object(st, "plotly_chart", side_effect=_spy):
        # Tab 1 (Demo Mode): Pareto + BO Surface + BO Convergence in FR & ZH
        at = AppTest.from_file(APP_PATH, default_timeout=45.0)
        at.session_state["app_operating_mode"] = "demo"
        at.session_state["_last_operating_mode"] = "demo"
        at.session_state["_active_tab_id"] = "run"
        at.session_state["app_language"] = "fr"
        at.run()
        assert not at.exception
        assert len(captured) >= 3
        alts_t1_fr = [str(c["alt"]) for c in captured]
        assert any("front de Pareto" in a for a in alts_t1_fr)
        assert any("Contour 2D de processus gaussien" in a for a in alts_t1_fr)
        assert any("Hypervolume de Pareto cumulatif" in a for a in alts_t1_fr)
        # Verify BO surface axes & convergence axes localized in FR
        bo_surf_fr = next(c["fig"] for c in captured if "Concentration en additif" in str(c["fig"].layout.xaxis.title.text))
        assert "Concentration en sel" in str(bo_surf_fr.layout.yaxis.title.text)

        # Tab 3 (Demo Mode): DoE design + OT-2 heatmap in ZH
        captured.clear()
        at.session_state["app_language"] = "zh"
        at.session_state["_pending_active_tab_id"] = "formulation"
        at.run()
        assert not at.exception
        assert len(captured) >= 2
        alts_t3_zh = [str(c["alt"]) for c in captured]
        assert any("二维电解液配方空间图" in a for a in alts_t3_zh)
        assert any("台面孔位热图" in a for a in alts_t3_zh)
        assert any("OT-2 台面孔位布局" in str(c["fig"].layout.title.text) for c in captured)

        # Tab 5 (Demo Mode): BO convergence in ZH
        captured.clear()
        at.session_state["_pending_active_tab_id"] = "summary"
        at.run()
        assert not at.exception
        assert len(captured) >= 1
        assert "贝叶斯优化收敛曲线" in str(captured[0]["alt"])
        assert "优化轮次" in str(captured[0]["fig"].layout.xaxis.title.text)
