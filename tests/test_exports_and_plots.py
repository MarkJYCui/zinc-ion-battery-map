"""
Unit and regression tests for Phase 3B Plotting (`analysis/visualization/plot_engine.py`)
and Export Engine (`export_engine.py`), covering Stage 3 T10 findings A6-02 through A6-08,
BO figure factories, and BO_Trace dossier reporting.
"""

from __future__ import annotations

import csv
import io
import math
import warnings
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import openpyxl
import plotly.io as pio
import pytest

from analysis.visualization.plot_engine import (
    ElectrochemicalPlotEngine,
    _decimate_xy_minmax,
    create_bo_convergence_figure,
    create_bo_surface_figure,
    create_dqdv_figure,
    create_eis_figure,
    create_lsv_figures,
)
from export_engine import (
    generate_campaign_summary_docx,
    generate_campaign_summary_txt,
    generate_campaign_summary_xlsx,
    generate_dispensing_schedule_docx,
    generate_dispensing_schedule_txt,
    generate_dispensing_schedule_xlsx,
    generate_doe_plan_docx,
    generate_doe_plan_txt,
    generate_doe_plan_xlsx,
    generate_electrochemical_dataset_csv,
    generate_electrochemical_dataset_xlsx,
    generate_mined_literature_csv,
    generate_mined_literature_xlsx,
    make_docx,
    make_multi_sheet_xlsx,
)
from models import (
    ActiveCyclingMetrics,
    AsymmetricHalfCellAnalysis,
    AsymmetricHalfCellCycleMetric,
    BOCandidateSuggestion,
    BODiagnostics,
    CampaignResult,
    Concentration,
    ConcentrationAnchor,
    CVAnalysis,
    DispensingSchedule,
    DoEPlan,
    EISAnalysis,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    ExtractedAdditive,
    FormulatedCellResult,
    FormulationConstraints,
    FormulationPoint,
    FullCellAnalysis,
    LSVAnalysis,
    NormalizedElectrochemicalData,
    OptimizationObservation,
    RoboticVial,
    SymmetricCellAnalysis,
    TotalTestSummary,
    ZincIonBatteryContext,
)
from optimization.bo_engine import BayesianOptimizationEngine, get_default_objectives

pytestmark = pytest.mark.unit


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _make_minimal_norm_data(n: int = 20, time_unit: str = "h") -> NormalizedElectrochemicalData:
    t_s = np.linspace(0.0, 3600.0, n).tolist()
    scale = {"s": 1.0, "min": 1.0 / 60.0, "h": 1.0 / 3600.0, "d": 1.0 / 86400.0}[time_unit]
    disp_t = [t * scale for t in t_s]
    v = [0.035 if i % 2 == 0 else -0.035 for i in range(n)]
    i_ma = [1.0 if i % 2 == 0 else -1.0 for i in range(n)]
    return NormalizedElectrochemicalData(
        time_s=t_s,
        display_time=disp_t,
        time_unit=time_unit,
        voltage_v=v,
        current_ma=i_ma,
        current_density_ma_cm2=i_ma,
        capacity_mah=np.linspace(0.0, 1.0, n).tolist(),
        areal_capacity_mah_cm2=np.linspace(0.0, 1.0, n).tolist(),
    )


def _assert_valid_xlsx_zero_warnings(xlsx_bytes: bytes) -> openpyxl.Workbook:
    """Validate XML well-formedness and openpyxl loading with ZERO UserWarnings."""
    assert isinstance(xlsx_bytes, bytes) and len(xlsx_bytes) > 0
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as z:
        for name in z.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):
                ET.fromstring(z.read(name))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), read_only=False)
    assert len(caught) == 0, f"Unexpected openpyxl warnings: {[str(w.message) for w in caught]}"
    return wb


def _assert_valid_docx(docx_bytes: bytes) -> ET.Element:
    assert isinstance(docx_bytes, bytes) and len(docx_bytes) > 0
    with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as z:
        for name in z.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):
                ET.fromstring(z.read(name))
        return ET.fromstring(z.read("word/document.xml"))


# -----------------------------------------------------------------------------
# 1. A6-02: XSS, </script> JSON breakout & Windows path traversal
# -----------------------------------------------------------------------------

def test_plot_engine_xss_escaping_and_script_json_sanitization():
    symm = SymmetricCellAnalysis(
        total_cycles=5,
        total_lifespan_hours=10.0,
        mean_overpotential_mv=35.0,
        mean_hysteresis_mv=70.0,
        short_circuit_detected=True,
        failure_cycle=2,
        failure_time_hours=4.0,
        failure_mode="dendritic_short",
        total_test_summary=TotalTestSummary(
            nominal_duration_hours=10.0,
            total_data_points=20,
            failure_mode="dendritic_short",
            failure_time_hours=4.0,
            failure_cycle=2,
            short_circuit_detected=True,
            diagnostic_message='<img src=x onerror=alert(3)></script><script>alert(9)</script>',
        ),
    )
    report = ElectrochemicalAnalysisReport(
        sample_id='test"><script>alert(1)</script>',
        file_source='<img src=x onerror=alert(2)>',
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=_make_minimal_norm_data(),
        symmetric_cell=symm,
        created_at='2026-12-22</script><script>alert(5)</script>',
    )

    engine = ElectrochemicalPlotEngine(output_dir="reports_should_not_be_created")
    html_out = engine.render_html(report)

    assert "<script>alert(1)</script>" not in html_out
    assert "<img src=x onerror=alert(2)>" not in html_out
    assert "<img src=x onerror=alert(3)>" not in html_out
    assert "<script>alert(5)</script>" not in html_out
    assert "<script>alert(9)</script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert "&lt;img src=x onerror=alert(2)&gt;" in html_out
    assert "&lt;img src=x onerror=alert(3)&gt;" in html_out

    # EIS equivalent_circuit XSS + </script> inside JSON spec
    eis_report = ElectrochemicalAnalysisReport(
        sample_id="EIS_XSS",
        file_source="</script><script>alert(6)</script>.mpr",
        technique=ElectrochemicalTechnique.EIS,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=[0.0, 1.0],
            display_time=[0.0, 1.0],
            voltage_v=[0.0, 0.0],
            current_ma=[0.0, 0.0],
            current_density_ma_cm2=[0.0, 0.0],
            capacity_mah=[0.0, 0.0],
            areal_capacity_mah_cm2=[0.0, 0.0],
            metadata={"z_real_ohm": [5.0, 10.0], "z_imag_ohm": [-1.0, -5.0]},
        ),
        eis=EISAnalysis(
            solution_resistance_rs_ohm=5.0,
            charge_transfer_resistance_rct_ohm=10.0,
            equivalent_circuit='</b><script>alert(4)</script>',
        ),
    )
    eis_html = engine.render_html(eis_report)
    assert "<script>alert(4)</script>" not in eis_html
    assert "<script>alert(6)</script>" not in eis_html
    assert "&lt;/b&gt;&lt;script&gt;alert(4)&lt;/script&gt;" in eis_html


def test_plot_engine_path_traversal_blocked_and_lazy_mkdir(tmp_path):
    target_dir = tmp_path / "isolated_reports"
    engine = ElectrochemicalPlotEngine(output_dir=target_dir)
    # A6-07: __init__ must NOT eagerly create output_dir
    assert not target_dir.exists()

    report = ElectrochemicalAnalysisReport(
        sample_id=r"..\..\escaped_evil:foo*?<>|",
        file_source="sample.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=_make_minimal_norm_data(),
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=2,
            total_lifespan_hours=1.0,
            mean_overpotential_mv=35.0,
            mean_hysteresis_mv=70.0,
        ),
    )

    # A6-07: render_html() performs zero disk writes
    html_str = engine.render_html(report)
    assert len(html_str) > 500
    assert not target_dir.exists()

    # A6-02: render_report() creates output_dir lazily and enforces directory boundary
    out_path = engine.render_report(report)
    assert target_dir.exists()
    assert out_path.exists()
    assert out_path.resolve().is_relative_to(target_dir.resolve())
    assert ".." not in out_path.name
    for bad_ch in r'\/:*?"<>|':
        assert bad_ch not in out_path.name


# -----------------------------------------------------------------------------
# 2. A6-03: None-metric safety across plot_engine and export_engine
# -----------------------------------------------------------------------------

def test_plot_engine_none_metrics_all_techniques_no_literal_none():
    engine = ElectrochemicalPlotEngine(output_dir="unused_dir")

    # 1. Cycle-1 instant short with masked None overpotential
    symm_c1 = ElectrochemicalAnalysisReport(
        sample_id="C1_SHORT",
        file_source="c1.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=_make_minimal_norm_data(),
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=1,
            total_lifespan_hours=0.0,
            mean_overpotential_mv=1.2,
            mean_hysteresis_mv=2.4,
            short_circuit_detected=True,
            failure_cycle=1,
            failure_time_hours=0.0,
            failure_mode="dendritic_short",
            active_cycling_metrics=ActiveCyclingMetrics(
                active_cycles=0,
                active_lifespan_hours=0.0,
                mean_overpotential_mv=None,
                mean_hysteresis_mv=None,
                performance_score=0.0,
            ),
        ),
    )
    html_symm = engine.render_html(symm_c1)
    assert "None mV" not in html_symm
    assert "None h" not in html_symm
    assert "N/A" in html_symm
    assert "0.00 h" in html_symm

    # 2. Full cell with sparse None / NaN CE and None EE
    fc_rep = ElectrochemicalAnalysisReport(
        sample_id="FC_NONE",
        file_source="fc.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=_make_minimal_norm_data(4),
        full_cell=FullCellAnalysis(
            initial_discharge_capacity_mah_g=160.0,
            final_discharge_capacity_mah_g=145.0,
            capacity_retention_percent=90.6,
            average_coulombic_efficiency_percent=None,
            average_energy_efficiency_percent=None,
            total_cycles=4,
            cycle_numbers=[1, 2, 3, 4],
            discharge_capacities_mah_g=[160.0, 155.0, 150.0, 145.0],
            coulombic_efficiencies=[None, 98.5, None, 99.1],
            energy_efficiencies=[None, None, None, None],
        ),
    )
    html_fc = engine.render_html(fc_rep)
    assert "None%" not in html_fc
    assert "N/A" in html_fc

    # 3. LSV / EIS / CV with all Optional fields None
    for tech, kwargs in [
        (ElectrochemicalTechnique.LSV, {"lsv": LSVAnalysis()}),
        (ElectrochemicalTechnique.EIS, {"eis": EISAnalysis()}),
        (ElectrochemicalTechnique.CV, {"cv": CVAnalysis()}),
    ]:
        rep = ElectrochemicalAnalysisReport(
            sample_id=f"{tech.value}_NONE",
            file_source="f.csv",
            technique=tech,
            geometry=ElectrodeGeometry(area_cm2=1.0),
            processed_data=_make_minimal_norm_data(6),
            **kwargs,
        )
        out = engine.render_html(rep)
        for forbidden in ("None%", "None V", "None mV", "None Ω", "None Hz", "None mA"):
            assert forbidden not in out, f"Found {forbidden} in {tech.value} dashboard"


def test_export_engine_none_metrics_and_cycle1_short_safety():
    symm_c1 = ElectrochemicalAnalysisReport(
        sample_id="SMP_C1",
        file_source="c1.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=_make_minimal_norm_data(10),
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=1,
            total_lifespan_hours=0.0,
            mean_overpotential_mv=1.5,
            mean_hysteresis_mv=3.0,
            short_circuit_detected=True,
            failure_cycle=1,
            failure_time_hours=0.0,
            failure_mode="dendritic_short",
            active_cycling_metrics=ActiveCyclingMetrics(
                active_cycles=0,
                active_lifespan_hours=0.0,
                mean_overpotential_mv=None,
                mean_hysteresis_mv=None,
                performance_score=0.0,
            ),
        ),
    )

    # Electrochemical dataset XLSX with Cycle-1 None overpotential
    wb_ds = _assert_valid_xlsx_zero_warnings(generate_electrochemical_dataset_xlsx(symm_c1))
    diag_ws = wb_ds["Technique_Diagnostics"]
    diag_map = {row[0]: row[1] for row in diag_ws.iter_rows(min_row=2, values_only=True)}
    assert diag_map["Mean Overpotential"] == "N/A"
    assert diag_map["Active Lifespan"] == 0.0
    assert diag_map["Failure Mode"] == "Dendritic Short Circuit"

    # Full cell dataset XLSX with None CE and None EE (must NOT coerce missing EE to 0.0!)
    fc_rep = ElectrochemicalAnalysisReport(
        sample_id="FC_SPARSE",
        file_source="fc.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=_make_minimal_norm_data(4),
        full_cell=FullCellAnalysis(
            initial_discharge_capacity_mah_g=160.0,
            final_discharge_capacity_mah_g=145.0,
            capacity_retention_percent=90.6,
            average_coulombic_efficiency_percent=None,
            average_energy_efficiency_percent=None,
            total_cycles=3,
            cycle_numbers=[1, 2, 3],
            discharge_capacities_mah_g=[160.0, 152.0, 145.0],
            coulombic_efficiencies=[99.2, None, 98.8],
            energy_efficiencies=[82.5, None, 80.1],
        ),
    )
    wb_fc = _assert_valid_xlsx_zero_warnings(generate_electrochemical_dataset_xlsx(fc_rep))
    fc_diag = {row[0]: row[1] for row in wb_fc["Technique_Diagnostics"].iter_rows(min_row=2, values_only=True)}
    assert fc_diag["Average Coulombic Efficiency"] == "N/A"
    assert fc_diag["Average Energy Efficiency"] == "N/A"

    # Full campaign dossier with Cycle-1 None overpotential and None best_score in history
    anchor = ConcentrationAnchor(
        additive_name="Sodium citrate",
        published_concentration=1.0,
        parent_electrolyte="2 M ZnSO4",
        parent_salt="ZnSO4",
        parent_molarity=2.0,
        target_electrolyte="2 M ZnSO4",
        target_electrolyte_salt="ZnSO4",
        target_salt_molarity=2.0,
        scaling_factor=1.0,
        shifted_anchor_conc=1.0,
        min_conc=0.5,
        max_conc=5.0,
        solubility_ceiling_mM=None,
        is_capped_by_solubility=False,
        electrolyte_adjustment_rationale="Direct baseline",
    )
    plan = DoEPlan(
        plan_id="P_NONE",
        additive_name="Sodium citrate",
        target_electrolyte_salt="ZnSO4",
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=[1.0, 3.0],
        method="lhs",
        anchor=anchor,
        parameters=[],
        formulations=[FormulationPoint(sample_id="SMP_C1", additive_conc_mM=1.0, salt_conc_M=2.0)],
        electrolyte_adjustment_rationale="Direct",
    )
    sched = DispensingSchedule(
        schedule_id="S_NONE",
        target_electrolyte_salt="ZnSO4",
        electrolyte_adjustment_rationale="Direct",
        rack_format="24-vial rack",
        total_vials=1,
        total_volume_per_vial_uL=2000.0,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=3.0,
        salt_stock_name="3.00 M ZnSO4",
        vials=[
            RoboticVial(
                vial_id="A1",
                sample_id="SMP_C1",
                rack_format="24-vial rack",
                row="A",
                col=1,
                additive_conc_mM=1.0,
                salt_conc_M=2.0,
                target_volume_uL=2000.0,
                additive_stock_uL=20.0,
                salt_stock_uL=1333.3,
                water_uL=646.7,
            )
        ],
    )
    cell = FormulatedCellResult(
        sample_id="SMP_C1",
        vial_id="A1",
        additive_conc_mM=1.0,
        salt_conc_M=2.0,
        performance_score=None,
        is_pareto_optimal=False,
        analysis_report=symm_c1,
    )
    campaign = CampaignResult(
        campaign_id="CAMP_NONE",
        target_salt="ZnSO4",
        formulation_plan=plan,
        dispensing_schedule=sched,
        cell_results=[cell],
        pareto_optimal_candidates=[],
        best_candidate=cell,
        output_dir="./unused",
        history=[{"iteration_round": 0, "new_samples": 1, "total_cells": 1, "best_sample_id": None, "best_score": None}],
    )

    wb_camp = _assert_valid_xlsx_zero_warnings(generate_campaign_summary_xlsx(campaign))
    eval_rows = list(wb_camp["4_Evaluated_Cells"].iter_rows(min_row=2, values_only=True))
    assert eval_rows[0][5] == 0.0  # Active Lifespan 0.0 h preserved
    assert eval_rows[0][6] == "N/A"  # Masked Cycle-1 overpotential

    docx_root = _assert_valid_docx(generate_campaign_summary_docx(campaign))
    docx_txt = "".join(docx_root.itertext())
    assert "Optimal Pareto non-dominated candidate" not in docx_txt  # A6-06 gated on is_pareto_optimal
    assert "not marked Pareto non-dominated" in docx_txt

    txt_out = generate_campaign_summary_txt(campaign)
    assert "not marked Pareto non-dominated" in txt_out
    assert "N/A" in txt_out


# -----------------------------------------------------------------------------
# 3. A6-04: OpenXML corruption guards (NaN/Inf, \x0c/\x00, sheet quotes/collisions, 0 warnings)
# -----------------------------------------------------------------------------

def test_openxml_nan_inf_control_chars_sheet_quotes_and_empty_word_table():
    long_prefix = "VeryLongWorksheetNamePrefix1234567890"
    xlsx_bytes = make_multi_sheet_xlsx({
        'Bad"Sheet:Name/1?*[]': [
            ["Metric", "Value", "Notes"],
            ["NaN_Cell", float("nan"), "PDF\x0cFormFeed\x00Null\x0bVT"],
            ["PosInf", float("inf"), "  leading and trailing spaces  "],
            ["NegInf", float("-inf"), "Normal\tTab\nNewline"],
            ["Finite", 12.345, None],
        ],
        f"{long_prefix}_A": [["Col"], ["A"]],
        f"{long_prefix}_B": [["Col"], ["B"]],
        "'QuotedSheet'": [["Col"], ["Q"]],
    })

    wb = _assert_valid_xlsx_zero_warnings(xlsx_bytes)
    assert len(wb.sheetnames) == 4
    assert len({s.lower() for s in wb.sheetnames}) == 4
    for sname in wb.sheetnames:
        assert len(sname) <= 31
        for bad in r'\/*?:[]':
            assert bad not in sname

    ws0 = wb[wb.sheetnames[0]]
    rows = list(ws0.iter_rows(values_only=True))
    assert rows[1][1] == "N/A"
    assert rows[1][2] == "PDFFormFeedNullVT"
    assert rows[2][1] == "N/A"
    assert rows[2][2] == "  leading and trailing spaces  "
    assert rows[3][1] == "N/A"
    assert rows[4][1] == pytest.approx(12.345)

    # DOCX with XML control characters, bullet spacing, and empty table
    docx_bytes = make_docx(
        "Title\x0cWith\x00Controls",
        [
            ("heading", "Section\x0bOne"),
            ("bullet", "Item with preserved space"),
            ("table", []),  # Must not emit invalid empty <w:tbl>
            ("table", [["H1", "H2"], ["A\x0cB"]]),  # Ragged row padded safely
        ],
    )
    root = _assert_valid_docx(docx_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    tables = root.findall(".//w:tbl", ns)
    assert len(tables) == 1  # Empty table guarded
    for tbl in tables:
        assert len(tbl.findall(".//w:tr", ns)) >= 1
    wt_nodes = root.findall(".//w:t", ns)
    assert len(wt_nodes) > 0
    for wt in wt_nodes:
        assert wt.attrib.get("{http://www.w3.org/XML/1998/namespace}space") == "preserve"


# -----------------------------------------------------------------------------
# 4. A6-05: Scientific plotting fixes (symmetric time unit/status/metrics/title,
#    EIS sign & Warburg f_apex, LSV unit & no 50-pt slice, multi-cycle dQ/dV)
# -----------------------------------------------------------------------------

def test_symmetric_dashboard_time_unit_status_active_metrics_and_healthy_toolbar():
    engine = ElectrochemicalPlotEngine(output_dir="unused")

    # 1-hour test displayed in minutes (0..60 min), failure at 0.5 h = 30.0 min
    # First point is untrimmed rest (0.0 mA/cm2), active current is -1.5 / +1.5 mA/cm2
    t_s = np.linspace(0.0, 3600.0, 61).tolist()
    disp_t = (np.linspace(0.0, 60.0, 61)).tolist()
    j_vals = [0.0] + [-1.5 if i % 2 == 1 else 1.5 for i in range(1, 61)]
    norm = NormalizedElectrochemicalData(
        time_s=t_s,
        display_time=disp_t,
        time_unit="min",
        voltage_v=[0.0] + [-0.035 if i % 2 == 1 else 0.035 for i in range(1, 61)],
        current_ma=j_vals,
        current_density_ma_cm2=j_vals,
        capacity_mah=np.linspace(0.0, 1.5, 61).tolist(),
        areal_capacity_mah_cm2=np.linspace(0.0, 1.5, 61).tolist(),
    )
    symm_soft = SymmetricCellAnalysis(
        total_cycles=20,
        total_lifespan_hours=1.0,
        mean_overpotential_mv=18.0,  # Diluted post-failure mean
        mean_hysteresis_mv=36.0,
        short_circuit_detected=False,
        soft_short_detected=True,
        failure_cycle=10,
        failure_time_hours=0.5,  # 30.0 min!
        failure_mode="soft_short",
        active_cycling_metrics=ActiveCyclingMetrics(
            active_cycles=10,
            active_lifespan_hours=0.5,
            mean_overpotential_mv=35.0,
            mean_hysteresis_mv=70.0,
        ),
    )
    rep_soft = ElectrochemicalAnalysisReport(
        sample_id="SOFT_MIN",
        file_source="soft.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=norm,
        symmetric_cell=symm_soft,
    )
    html_soft = engine.render_html(rep_soft)
    # 1. Status badge must NEVER show green STABLE on soft_short
    assert "STABLE REVERSIBLE CYCLING" not in html_soft
    assert "SOFT SHORT-CIRCUIT DETECTED" in html_soft
    # 2. Failure line converted to minutes: 0.5 h == 30.0 min (NOT 0.5!)
    assert '"x0": 30.0' in html_soft and '"x1": 30.0' in html_soft
    # 3. 24 h zoom converted to minutes (min(1440, 60) == 60.0, NOT 24.0!)
    assert "[0, 60.0], false)\">Initial 24h" in html_soft
    # 4. Active cycling overpotential (35.00 mV) shown alongside total test duration (1.00 h)
    assert "35.00 mV" in html_soft
    assert "1.00 h" in html_soft
    # 5. Title uses positive median active |j| (1.50 mA/cm2), not 0.00 or -1.50
    assert "(1.50 mA/cm²)" in html_soft

    # Polarization cut-off status must also NOT show STABLE
    symm_pass = symm_soft.model_copy(update={
        "soft_short_detected": False,
        "failure_mode": "polarization_cut_off",
    })
    html_pass = engine.render_html(rep_soft.model_copy(update={"symmetric_cell": symm_pass}))
    assert "STABLE REVERSIBLE CYCLING" not in html_pass
    assert "POLARIZATION CUT-OFF / PASSIVATION DETECTED" in html_pass

    # Healthy cell toolbar button adapts away from "0 to Failure (Auto)"
    symm_ok = SymmetricCellAnalysis(
        total_cycles=20,
        total_lifespan_hours=1.0,
        mean_overpotential_mv=35.0,
        mean_hysteresis_mv=70.0,
        short_circuit_detected=False,
        soft_short_detected=False,
        failure_mode="none",
        failure_time_hours=None,
    )
    html_ok = engine.render_html(rep_soft.model_copy(update={"symmetric_cell": symm_ok}))
    assert "STABLE REVERSIBLE CYCLING" in html_ok
    assert "0 to Failure (Auto)" not in html_ok
    assert "Full Test (Auto)" in html_ok


def test_eis_nyquist_positive_neg_zi_and_semicircle_apex_not_warburg():
    # Raw EIS with negative capacitive Z'' AND a tall low-frequency Warburg tail (120, -70)
    zr = [5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 55.0, 75.0, 95.0, 120.0]
    zi_raw = [0.0, -10.0, -21.0, -25.0, -21.0, -10.0, -5.0, -22.0, -45.0, -70.0]
    freq = [100000.0, 30000.0, 5000.0, 1000.0, 300.0, 80.0, 20.0, 5.0, 1.0, 0.1]

    rep = ElectrochemicalAnalysisReport(
        sample_id="EIS_WARBURG",
        file_source="eis_warburg.mpr",
        technique=ElectrochemicalTechnique.EIS,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=[0.0] * len(zr),
            display_time=[0.0] * len(zr),
            voltage_v=[0.0] * len(zr),
            current_ma=[0.0] * len(zr),
            current_density_ma_cm2=[0.0] * len(zr),
            capacity_mah=[0.0] * len(zr),
            areal_capacity_mah_cm2=[0.0] * len(zr),
            metadata={
                "z_real_ohm": zr,
                "z_imag_ohm": zi_raw,
                "frequency_hz": freq,
                "z_imag_sign_convention": "positive_imag",
            },
        ),
        eis=EISAnalysis(
            solution_resistance_rs_ohm=5.0,
            charge_transfer_resistance_rct_ohm=50.0,
            characteristic_frequency_hz=1000.0,
        ),
    )

    # 1. Plotly Figure factory
    fig = create_eis_figure(rep)
    y_vals = list(fig.data[0].y)
    assert max(y_vals) == pytest.approx(70.0)
    assert min(y_vals) >= 0.0  # Positive -Z'' (not upside-down!)
    apex_ann = [a for a in fig.layout.annotations if "f_apex" in (a.text or "")][0]
    assert apex_ann.x == pytest.approx(30.0)
    assert apex_ann.y == pytest.approx(25.0)  # Semicircle apex, NOT Warburg (120, 70)!

    # 2. HTML dashboard also normalizes -Z'' upward and anchors apex to (30, 25)
    engine = ElectrochemicalPlotEngine(output_dir="unused")
    html_eis = engine.render_html(rep)
    assert "-70.0" not in html_eis
    assert '"y": [0.0, 10.0, 21.0, 25.0' in html_eis
    assert '"x": 30.0, "y": 25.0' in html_eis


def test_lsv_legend_unit_and_no_50pt_slice_truncation():
    # Start with slight noise at index 10 so naive argmin[:50] would drop 10 valid points
    v = np.linspace(-0.4, 0.2, 100)
    v[10] = -0.42
    j = np.exp((v + 0.1) * 10.0) - np.exp(-(v + 0.1) * 10.0)

    rep = ElectrochemicalAnalysisReport(
        sample_id="LSV_NOISY",
        file_source="lsv.csv",
        technique=ElectrochemicalTechnique.LSV,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=list(range(100)),
            display_time=[t / 3600.0 for t in range(100)],
            voltage_v=v.tolist(),
            current_ma=j.tolist(),
            current_density_ma_cm2=j.tolist(),
            capacity_mah=[0.0] * 100,
            areal_capacity_mah_cm2=[0.0] * 100,
        ),
        lsv=LSVAnalysis(corrosion_potential_ecorr_v=-0.1),
    )

    engine = ElectrochemicalPlotEngine(output_dir="unused")
    html_lsv = engine.render_html(rep)
    assert "(A/cm²)" not in html_lsv
    assert "log₁₀ |j| (mA/cm²)" in html_lsv

    fig_lsv, fig_tafel = create_lsv_figures(rep)
    assert len(fig_lsv.data[0].x) == 100
    assert len(fig_tafel.data[0].x) == 100
    assert "mA/cm²" in fig_tafel.data[0].name


def test_dqdv_figure_splits_multicycle_and_prefers_specific_capacity():
    # 2 full cycles (charge + discharge each) with specific_capacity_mah_g populated
    n_half = 40
    v_chg = np.linspace(0.8, 1.8, n_half)
    v_dis = np.linspace(1.8, 0.8, n_half)
    v = np.concatenate([v_chg, v_dis, v_chg, v_dis]).tolist()
    i_ma = ([1.0] * n_half + [-1.0] * n_half) * 2
    cyc = [1] * (2 * n_half) + [2] * (2 * n_half)
    q_spec = np.cumsum(np.full(len(v), 4.0)).tolist()

    rep = ElectrochemicalAnalysisReport(
        sample_id="FC_DQDV_MULTI",
        file_source="fc_multi.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=ElectrodeGeometry(area_cm2=1.0, active_mass_mg=2.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=list(range(len(v))),
            display_time=[t / 3600.0 for t in range(len(v))],
            voltage_v=v,
            current_ma=i_ma,
            current_density_ma_cm2=i_ma,
            capacity_mah=[q * 0.002 for q in q_spec],
            areal_capacity_mah_cm2=[q * 0.002 for q in q_spec],
            specific_capacity_mah_g=q_spec,
            cycle_number=cyc,
        ),
    )

    fig = create_dqdv_figure(rep)
    # Must split into separate per-cycle charge/discharge traces (4 traces for 2 cycles x 2 branches)
    assert len(fig.data) == 4
    names = [t.name for t in fig.data]
    assert "Cycle 1 (Charge)" in names
    assert "Cycle 1 (Discharge)" in names
    assert "Cycle 2 (Charge)" in names
    assert "Cycle 2 (Discharge)" in names
    assert "mAh/(g·V)" in fig.layout.yaxis.title.text


# -----------------------------------------------------------------------------
# 5. A6-08: 60k-pt vectorized decimation, NaN spike preservation, WebGL & single spec
# -----------------------------------------------------------------------------

def test_decimation_60k_preserves_spikes_with_nan_and_switches_to_webgl():
    n = 60000
    x = np.linspace(0.0, 200.0, n)
    y = np.full(n, 0.035, dtype=float)
    # Inject NaNs immediately next to a passivation spike (+1.5 V) and short drop (+0.001 V)
    y[12344] = float("nan")
    y[12345] = 1.500
    y[12346] = float("nan")
    y[45677] = float("nan")
    y[45678] = 0.001
    y[45679] = float("nan")

    px, py, use_gl = _decimate_xy_minmax(x, y, max_pts=10000)
    assert use_gl is True
    assert len(px) <= 10002
    assert all(math.isfinite(v) for v in px)
    assert all(math.isfinite(v) for v in py)
    assert max(py) == pytest.approx(1.500)
    assert min(py) == pytest.approx(0.001)
    # Monotonic x ordering preserved
    assert all(px[i] <= px[i + 1] for i in range(len(px) - 1))

    # End-to-end 60k-pt asymmetric dashboard: decimated, WebGL, single JSON embedding, clearInterval
    rep = ElectrochemicalAnalysisReport(
        sample_id="ASYM_60K",
        file_source="asym60k.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=(x * 3600.0).tolist(),
            display_time=x.tolist(),
            time_unit="h",
            voltage_v=y.tolist(),
            current_ma=np.ones(n).tolist(),
            current_density_ma_cm2=np.ones(n).tolist(),
            capacity_mah=np.linspace(0.0, 10.0, n).tolist(),
            areal_capacity_mah_cm2=np.linspace(0.0, 10.0, n).tolist(),
        ),
        asymmetric_cell=AsymmetricHalfCellAnalysis(
            total_cycles=2,
            average_ce_percent=99.0,
            final_ce_percent=99.1,
            cumulative_capacity_mah_cm2=2.0,
            mean_nucleation_overpotential_mv=25.0,
        ),
    )
    engine = ElectrochemicalPlotEngine(output_dir="unused")
    html_out = engine.render_html(rep)
    assert '"type": "scattergl"' in html_out
    assert html_out.count('"name": "Voltage (V)"') == 1  # Embedded ONCE in __MAP_PLOT_SPECS__!
    assert "clearInterval" in html_out
    assert "NaN" not in html_out
    assert len(html_out) < 1_000_000  # Compact (< 1 MB instead of 4.86 MB)


# -----------------------------------------------------------------------------
# 6. A6-06: Export engine data/reporting fixes (EIS spectra, asymmetric headers,
#    full-cell capacities/EE, dispensing warnings, DOI, numeric 0, CSV injection)
# -----------------------------------------------------------------------------

def test_export_engine_eis_asymmetric_full_cell_and_dispensing_warnings():
    # 1. EIS exports real spectrum rows (never empty header-only CSV/XLSX!)
    eis_rep = ElectrochemicalAnalysisReport(
        sample_id="EIS_EXP",
        file_source="eis.mpr",
        technique=ElectrochemicalTechnique.EIS,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=[],
            display_time=[],
            voltage_v=[],
            current_ma=[],
            current_density_ma_cm2=[],
            capacity_mah=[],
            areal_capacity_mah_cm2=[],
            metadata={
                "frequency_hz": [10000.0, 1000.0, 100.0],
                "z_real_ohm": [5.0, 20.0, 45.0],
                "z_imag_ohm": [-1.0, -15.0, -3.0],
                "z_imag_sign_convention": "positive_imag",
            },
        ),
        eis=EISAnalysis(
            solution_resistance_rs_ohm=5.0,
            charge_transfer_resistance_rct_ohm=40.0,
            characteristic_frequency_hz=1000.0,
        ),
    )
    eis_csv = list(csv.reader(io.StringIO(generate_electrochemical_dataset_csv(eis_rep))))
    assert len(eis_csv) == 4  # header + 3 frequency points
    assert eis_csv[0] == ["Frequency (Hz)", "Z' (Ω)", "Z'' (Ω)", "-Z'' (Ω)", "|Z| (Ω)", "Phase (deg)"]
    assert float(eis_csv[2][3]) == pytest.approx(15.0)  # -Z'' positive

    wb_eis = _assert_valid_xlsx_zero_warnings(generate_electrochemical_dataset_xlsx(eis_rep))
    ts_rows = list(wb_eis["Timeseries_Data"].iter_rows(values_only=True))
    assert len(ts_rows) == 4
    assert ts_rows[0][0] == "Frequency (Hz)"

    # 2. Asymmetric Cycle_Summary labels Nucleation Overpotential correctly (NOT Voltage Hysteresis!)
    asym_rep = ElectrochemicalAnalysisReport(
        sample_id="ASYM_EXP",
        file_source="asym.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=_make_minimal_norm_data(10),
        asymmetric_cell=AsymmetricHalfCellAnalysis(
            total_cycles=1,
            average_ce_percent=99.1,
            final_ce_percent=99.1,
            cumulative_capacity_mah_cm2=1.0,
            mean_nucleation_overpotential_mv=32.5,
            cycle_metrics=[
                AsymmetricHalfCellCycleMetric(
                    cycle_number=1,
                    plating_capacity_mah_cm2=1.0,
                    stripping_capacity_mah_cm2=0.991,
                    coulombic_efficiency_percent=99.1,
                    nucleation_overpotential_mv=32.5,
                    plateau_overpotential_mv=18.2,
                )
            ],
        ),
    )
    wb_asym = _assert_valid_xlsx_zero_warnings(generate_electrochemical_dataset_xlsx(asym_rep))
    asym_cyc = list(wb_asym["Cycle_Summary"].iter_rows(values_only=True))
    assert "Voltage Hysteresis (mV)" not in asym_cyc[0]
    assert "Nucleation Overpotential (mV)" in asym_cyc[0]
    nuc_idx = asym_cyc[0].index("Nucleation Overpotential (mV)")
    assert asym_cyc[1][nuc_idx] == pytest.approx(32.5)

    # 3. Full Cell Cycle_Summary includes Discharge Capacity & Energy Efficiency
    fc_rep = ElectrochemicalAnalysisReport(
        sample_id="FC_EXP",
        file_source="fc.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=_make_minimal_norm_data(6),
        full_cell=FullCellAnalysis(
            initial_discharge_capacity_mah_g=170.0,
            final_discharge_capacity_mah_g=162.0,
            capacity_retention_percent=95.3,
            average_coulombic_efficiency_percent=99.4,
            average_energy_efficiency_percent=84.2,
            total_cycles=2,
            cycle_numbers=[1, 2],
            discharge_capacities_mah_g=[170.0, 162.0],
            coulombic_efficiencies=[99.2, 99.6],
            energy_efficiencies=[84.0, 84.4],
        ),
    )
    wb_fc = _assert_valid_xlsx_zero_warnings(generate_electrochemical_dataset_xlsx(fc_rep))
    fc_cyc = list(wb_fc["Cycle_Summary"].iter_rows(values_only=True))
    assert list(fc_cyc[0]) == ["Cycle Number", "Discharge Capacity (mAh/g)", "Coulombic Efficiency (%)", "Energy Efficiency (%)"]
    assert fc_cyc[1] == (1, 170.0, 99.2, 84.0)

    # 4. Dispensing schedule DOCX/TXT surfaces vial warnings and gates >= 5.0 uL claim
    sched = DispensingSchedule(
        schedule_id="SCHED_WARN",
        target_electrolyte_salt="ZnSO4",
        electrolyte_adjustment_rationale="Test",
        rack_format="24-vial rack",
        total_vials=1,
        total_volume_per_vial_uL=2000.0,
        additive_stock_conc_mM=500.0,
        salt_stock_conc_M=3.0,
        salt_stock_name="3.00 M ZnSO4",
        requires_cosolvent_or_solid_dosing=True,
        warnings=["Stock exceeds aqueous solubility"],
        vials=[
            RoboticVial(
                vial_id="A1",
                sample_id="S1",
                rack_format="24-vial rack",
                row="A",
                col=1,
                additive_conc_mM=0.5,
                salt_conc_M=2.0,
                target_volume_uL=2000.0,
                additive_stock_uL=2.0,  # < 5.0 uL!
                salt_stock_uL=1333.3,
                water_uL=664.7,
                is_feasible=True,
                warnings=["Additive dispense (2.0 uL) is below 5.0 uL OT-2 floor"],
            )
        ],
    )
    _assert_valid_xlsx_zero_warnings(generate_dispensing_schedule_xlsx(sched))
    docx_txt = "".join(_assert_valid_docx(generate_dispensing_schedule_docx(sched)).itertext())
    txt_out = generate_dispensing_schedule_txt(sched)
    for rendered in (docx_txt, txt_out):
        assert "All active pipetting transfers meet the >= 5.0" not in rendered
        assert "All active liquid transfers meet the >= 5.0" not in rendered
        assert "Additive dispense (2.0 uL) is below 5.0 uL OT-2 floor" in rendered
        assert "co-solvent or solid dosing" in rendered

    # 5. DoE plan TXT/DOCX gates ESOL claim when solubility_ceiling_mM is None
    anchor_no_esol = ConcentrationAnchor(
        additive_name="ZnCl2",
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
        solubility_ceiling_mM=None,
        is_capped_by_solubility=False,
        electrolyte_adjustment_rationale="Inorganic salt outside ESOL domain",
    )
    plan_no_esol = DoEPlan(
        plan_id="DOE_NO_ESOL",
        additive_name="ZnCl2",
        target_electrolyte_salt="ZnSO4",
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=[1.0, 3.0],
        method="sobol",
        anchor=anchor_no_esol,
        parameters=[],
        formulations=[FormulationPoint(sample_id="S1", additive_conc_mM=10.0, salt_conc_M=2.0)],
        electrolyte_adjustment_rationale="Inorganic salt",
    )
    _assert_valid_xlsx_zero_warnings(generate_doe_plan_xlsx(plan_no_esol))
    doe_txt = generate_doe_plan_txt(plan_no_esol)
    doe_docx = "".join(_assert_valid_docx(generate_doe_plan_docx(plan_no_esol)).itertext())
    assert "was not applied" in doe_txt
    assert "was not applied" in doe_docx


def test_mined_literature_exports_doi_zero_preservation_aggregation_and_csv_injection():
    records = [
        {
            "paper": {
                "title": "=CMD|' /C calc'!A0",
                "authors": ["+Evil Author"],
                "year": 2024,
                "venue": "@Journal",
                "doi": "https://doi.org/10.3390/batteries10030097",
                "citation_count": 0,
                "abstract": "-SUM(1,2) abstract text",
            },
            "additive": {
                "name": "Sodium citrate",
                "smiles": "O=C([O-])CC(O)(CC(=O)[O-])C(=O)[O-].[Na+].[Na+].[Na+]",
                "reported_concentration": 1.0,
                "reported_concentration_unit": "mM",
                "parent_baseline_electrolyte": "2 M ZnSO4",
                "reported_mechanisms": ["Solvation modulation"],
                "confidence_score": 0.0,
            },
        },
        {
            "paper": {
                "title": "Second Sodium Citrate Paper",
                "authors": ["Jane Doe"],
                "year": 2025,
                "venue": "Molecules",
                "doi": "doi:10.3390/molecules29040874",
                "citation_count": 12,
                "abstract": "Secondary concentration study",
            },
            "additive": ExtractedAdditive(
                name="Sodium citrate",
                smiles="O=C([O-])CC(O)(CC(=O)[O-])C(=O)[O-].[Na+].[Na+].[Na+]",
                optimal_concentration=Concentration(value=5.0, unit="mM", raw_text="5 mM"),
                battery_context=ZincIonBatteryContext(baseline_electrolyte="1 M Zn(OTf)2"),
                primary_mechanisms=["HER suppression"],
                confidence_score=0.95,
            ),
        },
    ]

    csv_str = generate_mined_literature_csv(records)
    rows = list(csv.reader(io.StringIO(csv_str)))
    assert len(rows) == 3

    # DOI normalized (no double https://doi.org/https://doi.org/...)
    assert rows[1][5] == "10.3390/batteries10030097"
    assert rows[1][6] == "https://doi.org/10.3390/batteries10030097"
    assert rows[2][5] == "10.3390/molecules29040874"
    assert rows[2][6] == "https://doi.org/10.3390/molecules29040874"

    # Numeric 0 and 0.0 preserved (not erased to "")
    assert rows[1][8] == "0"
    assert rows[1][18] == "0.0"

    # Dict-record fallbacks populated
    assert rows[1][12] == "1.0"
    assert rows[1][13] == "mM"
    assert rows[1][15] == "2 M ZnSO4"

    # CSV formula injection neutralized
    assert rows[1][1].startswith("'")
    assert rows[1][2].startswith("'")
    assert rows[1][4].startswith("'")
    assert rows[1][20].startswith("'")

    # XLSX Unique_Additives aggregates both papers' concentrations & salts cleanly with 0 warnings
    wb = _assert_valid_xlsx_zero_warnings(generate_mined_literature_xlsx(records))
    u_rows = list(wb["Unique_Additives"].iter_rows(min_row=2, values_only=True))
    assert len(u_rows) == 1
    assert "1.0 mM" in u_rows[0][3] and "5 mM" in u_rows[0][3]
    assert "2 M ZnSO4" in u_rows[0][4] and "1 M Zn(OTf)2" in u_rows[0][4]


# -----------------------------------------------------------------------------
# 7. BO Figure Factories & BO_Trace Dossier Reporting
# -----------------------------------------------------------------------------

def test_bo_surface_and_convergence_figures_theme_agnostic_and_non_squashing():
    constraints = FormulationConstraints(
        additive_min_mM=1.0,
        additive_max_mM=50.0,
        salt_min_M=1.0,
        salt_max_M=3.0,
        solubility_ceiling_mM=500.0,  # > 2.5x max_mM -> must render as non-squashing badge!
        solubility_applicable=True,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=3.5,
        total_volume_uL=2000.0,
        min_pipette_uL=5.0,
        enforce_stock_balance=True,
        enforce_min_pipette=True,
    )

    obs = [
        OptimizationObservation(
            sample_id="S1",
            iteration_round=0,
            additive_conc_mM=5.0,
            salt_conc_M=1.5,
            objectives={"active_lifespan_hours": 120.0, "mean_overpotential_mv": 38.0},
            performance_score=0.62,
            status="viable",
            is_viable=True,
            is_censored=False,
        ),
        OptimizationObservation(
            sample_id="S2",
            iteration_round=0,
            additive_conc_mM=20.0,
            salt_conc_M=2.0,
            objectives={"active_lifespan_hours": 300.0, "mean_overpotential_mv": 30.0},
            performance_score=0.88,
            status="censored",
            is_viable=True,
            is_censored=True,
            censor_bound_hours=300.0,
        ),
        OptimizationObservation(
            sample_id="S3",
            iteration_round=0,
            additive_conc_mM=40.0,
            salt_conc_M=2.5,
            objectives={"active_lifespan_hours": 0.0, "mean_overpotential_mv": None},
            performance_score=0.0,
            status="shorted",
            failure_mode="dendritic_short",
            is_viable=False,
            is_censored=False,
        ),
        OptimizationObservation(
            sample_id="S4",
            iteration_round=1,
            additive_conc_mM=15.0,
            salt_conc_M=1.8,
            objectives={"active_lifespan_hours": 240.0, "mean_overpotential_mv": 32.0},
            performance_score=0.81,
            status="viable",
            is_viable=True,
            is_censored=False,
        ),
        OptimizationObservation(
            sample_id="S5",
            iteration_round=1,
            additive_conc_mM=45.0,
            salt_conc_M=1.2,
            objectives={"active_lifespan_hours": 10.0, "mean_overpotential_mv": 280.0},
            performance_score=0.05,
            status="passivated",
            failure_mode="polarization_cut_off",
            is_viable=False,
            is_censored=False,
        ),
    ]

    engine = BayesianOptimizationEngine(
        constraints=constraints,
        objectives=get_default_objectives("galvanostatic_symmetric"),
    )
    engine.tell(obs, seed=42)
    next_pts, diag = engine.ask(batch_size=2, strategy="balanced", seed=42, iteration_round=2)
    surface = engine.predict_surface(grid_size=21, strategy="balanced")

    # Test all 5 required layers
    for layer in ("lifespan_mu", "lifespan_sigma", "overpotential_mu", "p_viable", "acquisition"):
        fig = create_bo_surface_figure(
            surface_data=surface,
            observations=obs,
            next_batch=diag.candidates,
            constraints=constraints,
            layer=layer,
        )
        # Theme-agnostic: no hardcoded plotly_white template & transparent backgrounds
        assert fig.layout.template != pio.templates["plotly_white"]
        assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
        assert fig.layout.plot_bgcolor == "rgba(0,0,0,0)"
        trace_names = [t.name for t in fig.data]
        assert "Feasible Polytope (Stock + Pipette)" in trace_names
        assert "Proposed Next Batch (BO)" in trace_names
        assert "Viable" in trace_names
        assert "Right-Censored (Survivor)" in trace_names
        assert "Shorted" in trace_names
        assert "Passivated" in trace_names
        # High ESOL headroom (500 mM > 2.5 * 50 mM) -> corner annotation, NOT vline shape
        assert len(fig.layout.shapes) == 0
        assert any("ESOL 80% Cap: 500 mM" in (a.text or "") for a in fig.layout.annotations)

    # Low ESOL ceiling (<= 2.5x x-range) -> draws vline shape cleanly
    tight_constraints = constraints.model_copy(update={"solubility_ceiling_mM": 42.0})
    fig_tight = create_bo_surface_figure(
        surface_data=surface,
        observations=obs,
        next_batch=next_pts,
        constraints=tight_constraints,
        layer="acquisition",
    )
    assert len(fig_tight.layout.shapes) >= 1

    # Convergence figure with censored & failed annotations, theme-agnostic
    fig_conv = create_bo_convergence_figure(
        observations=obs,
        hypervolume_history=[
            {"iteration_round": 0, "pareto_hypervolume": 120000.0, "best_score": 0.88},
            {"iteration_round": 1, "pareto_hypervolume": 145000.0, "best_score": 0.91},
        ],
    )
    assert fig_conv.layout.template != pio.templates["plotly_white"]
    assert fig_conv.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert fig_conv.layout.plot_bgcolor == "rgba(0,0,0,0)"
    assert any("Hypervolume" in (t.name or "") for t in fig_conv.data)
    assert any("Best Viable Merit" in (t.name or "") for t in fig_conv.data)
    ann_texts = " ".join(a.text or "" for a in fig_conv.layout.annotations)
    assert "censored" in ann_texts
    assert "failed" in ann_texts


def test_campaign_dossier_bo_trace_sheet_and_calibration_audit():
    anchor = ConcentrationAnchor(
        additive_name="Sodium citrate",
        published_concentration=1.0,
        parent_electrolyte="2 M ZnSO4",
        parent_salt="ZnSO4",
        parent_molarity=2.0,
        target_electrolyte="2 M ZnSO4",
        target_electrolyte_salt="ZnSO4",
        target_salt_molarity=2.0,
        scaling_factor=1.0,
        shifted_anchor_conc=1.0,
        min_conc=0.5,
        max_conc=20.0,
        solubility_ceiling_mM=150.0,
        is_capped_by_solubility=False,
        electrolyte_adjustment_rationale="Baseline",
    )
    plan_r0 = DoEPlan(
        plan_id="PLAN_R0",
        additive_name="Sodium citrate",
        target_electrolyte_salt="ZnSO4",
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=[1.0, 3.0],
        method="sobol",
        anchor=anchor,
        parameters=[],
        formulations=[FormulationPoint(sample_id="S1", additive_conc_mM=2.0, salt_conc_M=2.0)],
        electrolyte_adjustment_rationale="Baseline",
        iteration_round=0,
        metadata={"seed": 42},
    )
    bo_diag_r1 = BODiagnostics(
        iteration_round=1,
        strategy="balanced",
        acquisition_function="feasible_ehvi",
        backend="sklearn_gp",
        is_cold_start=False,
        n_observations_total=3,
        n_observations_viable=2,
        n_observations_failed=1,
        n_observations_censored=1,
        active_objectives=["active_lifespan_hours", "mean_overpotential_mv"],
        objective_directions={"active_lifespan_hours": "maximize", "mean_overpotential_mv": "minimize"},
        gp_lengthscales={"active_lifespan_hours": [0.85, 1.20], "mean_overpotential_mv": [0.95, 1.10]},
        viability_classifier_active=True,
        tobit_em_iterations=3,
        pareto_hypervolume=152000.0,
        best_viable_score=0.92,
        solve_time_ms=112.4,
        candidates=[
            BOCandidateSuggestion(
                sample_id="S2",
                additive_conc_mM=6.5,
                salt_conc_M=2.2,
                predicted_means={"active_lifespan_hours": 285.0, "mean_overpotential_mv": 31.5},
                predicted_stds={"active_lifespan_hours": 42.0, "mean_overpotential_mv": 4.2},
                viability_probability=0.91,
                acquisition_value=0.4421,
                acquisition_name="feasible_ehvi",
            )
        ],
    )
    plan_r1 = DoEPlan(
        plan_id="PLAN_R1",
        additive_name="Sodium citrate",
        target_electrolyte_salt="ZnSO4",
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=[1.0, 3.0],
        method="bayesian",
        anchor=anchor,
        parameters=[],
        formulations=[FormulationPoint(sample_id="S2", additive_conc_mM=6.5, salt_conc_M=2.2, point_type="bo_candidate")],
        electrolyte_adjustment_rationale="BO Round 1",
        iteration_round=1,
        metadata={"seed": 59, "bo_diagnostics": bo_diag_r1.model_dump()},
    )
    sched = DispensingSchedule(
        schedule_id="SCHED_BO",
        target_electrolyte_salt="ZnSO4",
        electrolyte_adjustment_rationale="BO",
        rack_format="24-vial rack",
        total_vials=2,
        total_volume_per_vial_uL=2000.0,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=3.5,
        salt_stock_name="3.50 M ZnSO4",
        vials=[
            RoboticVial(
                vial_id="A1", sample_id="S1", rack_format="24-vial rack", row="A", col=1,
                additive_conc_mM=2.0, salt_conc_M=2.0, target_volume_uL=2000.0,
                additive_stock_uL=40.0, salt_stock_uL=1142.9, water_uL=817.1,
            ),
            RoboticVial(
                vial_id="A2", sample_id="S2", rack_format="24-vial rack", row="A", col=2,
                additive_conc_mM=6.5, salt_conc_M=2.2, target_volume_uL=2000.0,
                additive_stock_uL=130.0, salt_stock_uL=1257.1, water_uL=612.9,
            ),
        ],
    )
    obs = [
        OptimizationObservation(
            sample_id="S1", vial_id="A1", iteration_round=0,
            additive_conc_mM=2.0, salt_conc_M=2.0,
            objectives={"active_lifespan_hours": 140.0, "mean_overpotential_mv": 39.0},
            performance_score=0.71, status="viable", is_viable=True, is_censored=False, data_origin="wet_lab",
        ),
        OptimizationObservation(
            sample_id="S2", vial_id="A2", iteration_round=1,
            additive_conc_mM=6.5, salt_conc_M=2.2,
            objectives={"active_lifespan_hours": 300.0, "mean_overpotential_mv": 29.8},
            performance_score=0.92, status="censored", is_viable=True, is_censored=True,
            censor_bound_hours=300.0, data_origin="wet_lab",
        ),
    ]
    c1 = FormulatedCellResult(
        sample_id="S1", vial_id="A1", iteration_round=0,
        additive_conc_mM=2.0, salt_conc_M=2.0, performance_score=0.71, is_pareto_optimal=False,
    )
    c2 = FormulatedCellResult(
        sample_id="S2", vial_id="A2", iteration_round=1,
        additive_conc_mM=6.5, salt_conc_M=2.2, performance_score=0.92, is_pareto_optimal=True,
    )
    campaign = CampaignResult(
        campaign_id="CAMP_BO_TRACE",
        target_salt="ZnSO4",
        formulation_plan=plan_r1,
        formulation_plans=[plan_r0, plan_r1],
        dispensing_schedule=sched,
        cell_results=[c1, c2],
        observations=obs,
        pareto_optimal_candidates=[c2],
        best_candidate=c2,
        output_dir="./unused",
        iteration_round=1,
        total_iterations=2,
        history=[
            {"iteration_round": 0, "new_samples": 1, "total_cells": 1, "pareto_hypervolume": 90000.0, "best_sample_id": "S1", "best_score": 0.71},
            {"iteration_round": 1, "new_samples": 1, "total_cells": 2, "acquisition_function": "feasible_ehvi", "al_strategy": "balanced", "pareto_hypervolume": 152000.0, "best_sample_id": "S2", "best_score": 0.92},
        ],
        metadata={"oracle_seed": 42, "al_strategy": "balanced"},
    )

    wb = _assert_valid_xlsx_zero_warnings(generate_campaign_summary_xlsx(campaign))
    assert "BO_Trace" in wb.sheetnames
    bo_ws = wb["BO_Trace"]
    bo_text = "\n".join(
        " | ".join("" if v is None else str(v) for v in row)
        for row in bo_ws.iter_rows(values_only=True)
    )
    assert "Matern(nu=2.5, ARD)" in bo_text
    assert "feasible_ehvi" in bo_text
    assert "balanced" in bo_text
    assert "59" in bo_text
    assert "285.00 ± 42.00" in bo_text
    assert "31.50 ± 4.20" in bo_text
    assert "0.91" in bo_text
    assert "300" in bo_text
    assert "Yes" in bo_text  # is_censored / is_viable

    docx_txt = "".join(_assert_valid_docx(generate_campaign_summary_docx(campaign)).itertext())
    assert "BO_Trace" in docx_txt
    assert "feasible_ehvi" in docx_txt
    assert "285.00 ± 42.00" in docx_txt

    txt_out = generate_campaign_summary_txt(campaign)
    assert "BO_TRACE" in txt_out
    assert "285.00 ± 42.00" in txt_out
    assert "feasible_ehvi" in txt_out


def test_cq3_01_bo_trace_non_symmetric_techniques_observed_and_predicted():
    """CQ3-01: BO_Trace must resolve technique-adaptive observed/predicted metrics (no bogus N/A)."""
    from export_engine import _extract_bo_trace_data

    anchor = ConcentrationAnchor(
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
        max_conc=30.0,
        solubility_ceiling_mM=150.0,
        is_capped_by_solubility=False,
        electrolyte_adjustment_rationale="Baseline",
    )

    def _build_non_symm_campaign(
        *,
        campaign_id: str,
        profile: str,
        active_objectives: list[str],
        pred_means: dict[str, float],
        pred_stds: dict[str, float],
        r0_objs: dict[str, float],
        r1_objs: dict[str, float],
        r0_extra: dict[str, float] | None = None,
        r1_extra: dict[str, float] | None = None,
    ) -> CampaignResult:
        plan_r0 = DoEPlan(
            plan_id=f"{campaign_id}_R0",
            additive_name="Thiourea",
            target_electrolyte_salt="ZnSO4",
            target_salt_default_molarity=2.0,
            target_salt_molarity_range=[1.0, 3.0],
            method="sobol",
            anchor=anchor,
            parameters=[],
            formulations=[FormulationPoint(sample_id="S1", additive_conc_mM=5.0, salt_conc_M=2.0)],
            electrolyte_adjustment_rationale="R0",
            iteration_round=0,
        )
        diag_r1 = BODiagnostics(
            iteration_round=1,
            strategy="balanced",
            acquisition_function="feasible_ehvi",
            active_objectives=active_objectives,
            candidates=[
                BOCandidateSuggestion(
                    sample_id="S2",
                    additive_conc_mM=12.0,
                    salt_conc_M=2.2,
                    predicted_means=pred_means,
                    predicted_stds=pred_stds,
                    viability_probability=0.95,
                    acquisition_value=0.31,
                )
            ],
        )
        plan_r1 = DoEPlan(
            plan_id=f"{campaign_id}_R1",
            additive_name="Thiourea",
            target_electrolyte_salt="ZnSO4",
            target_salt_default_molarity=2.0,
            target_salt_molarity_range=[1.0, 3.0],
            method="bayesian",
            anchor=anchor,
            parameters=[],
            formulations=[FormulationPoint(sample_id="S2", additive_conc_mM=12.0, salt_conc_M=2.2, point_type="bo_candidate")],
            electrolyte_adjustment_rationale="R1",
            iteration_round=1,
            metadata={"bo_diagnostics": diag_r1.model_dump()},
        )
        sched = DispensingSchedule(
            schedule_id=f"SCHED_{campaign_id}",
            target_electrolyte_salt="ZnSO4",
            electrolyte_adjustment_rationale="BO",
            rack_format="24-vial rack",
            total_vials=2,
            total_volume_per_vial_uL=2000.0,
            additive_stock_conc_mM=100.0,
            salt_stock_conc_M=3.5,
            salt_stock_name="3.5 M ZnSO4",
            vials=[
                RoboticVial(
                    vial_id="A1", sample_id="S1", rack_format="24-vial rack", row="A", col=1,
                    additive_conc_mM=5.0, salt_conc_M=2.0, target_volume_uL=2000.0,
                    additive_stock_uL=100.0, salt_stock_uL=1142.9, water_uL=757.1,
                ),
                RoboticVial(
                    vial_id="A2", sample_id="S2", rack_format="24-vial rack", row="A", col=2,
                    additive_conc_mM=12.0, salt_conc_M=2.2, target_volume_uL=2000.0,
                    additive_stock_uL=240.0, salt_stock_uL=1257.1, water_uL=502.9,
                ),
            ],
        )
        obs = [
            OptimizationObservation(
                sample_id="S1", vial_id="A1", iteration_round=0,
                additive_conc_mM=5.0, salt_conc_M=2.0,
                objectives=r0_objs, extra_metrics=r0_extra or {},
                performance_score=0.72, status="viable", is_viable=True,
            ),
            OptimizationObservation(
                sample_id="S2", vial_id="A2", iteration_round=1,
                additive_conc_mM=12.0, salt_conc_M=2.2,
                objectives=r1_objs, extra_metrics=r1_extra or {},
                performance_score=0.89, status="viable", is_viable=True,
            ),
        ]
        cells = [
            FormulatedCellResult(sample_id="S1", vial_id="A1", iteration_round=0, additive_conc_mM=5.0, salt_conc_M=2.0, performance_score=0.72),
            FormulatedCellResult(sample_id="S2", vial_id="A2", iteration_round=1, additive_conc_mM=12.0, salt_conc_M=2.2, performance_score=0.89, is_pareto_optimal=True),
        ]
        return CampaignResult(
            campaign_id=campaign_id,
            target_salt="ZnSO4",
            formulation_plan=plan_r1,
            formulation_plans=[plan_r0, plan_r1],
            dispensing_schedule=sched,
            cell_results=cells,
            observations=obs,
            pareto_optimal_candidates=[cells[1]],
            best_candidate=cells[1],
            output_dir="",
            iteration_round=1,
            total_iterations=2,
            metadata={"bo_objective_profile": profile},
        )

    # 1. Zn||Cu Asymmetric half-cell campaign
    camp_asym = _build_non_symm_campaign(
        campaign_id="BO_ASYM",
        profile="Zn||Cu",
        active_objectives=["average_ce_percent", "mean_nucleation_overpotential_mv"],
        pred_means={"average_ce_percent": 2.35, "mean_nucleation_overpotential_mv": 26.4},
        pred_stds={"average_ce_percent": 0.12, "mean_nucleation_overpotential_mv": 3.1},
        r0_objs={"average_ce_percent": 98.4, "mean_nucleation_overpotential_mv": 35.2},
        r1_objs={"average_ce_percent": 99.5, "mean_nucleation_overpotential_mv": 24.8},
    )
    _, calib_asym, _ = _extract_bo_trace_data(camp_asym)
    assert "Observed Average CE (%)" in calib_asym[0]
    assert "Observed Nucleation Overpotential (mV)" in calib_asym[0]
    by_sid_asym = {row[1]: row for row in calib_asym[1:]}
    assert by_sid_asym["S2"][6] == "2.35 ± 0.12"
    assert by_sid_asym["S2"][7] == 99.5
    assert by_sid_asym["S2"][8] == "26.40 ± 3.10"
    assert by_sid_asym["S2"][9] == 24.8
    assert by_sid_asym["S1"][7] == 98.4
    assert by_sid_asym["S1"][9] == 35.2

    # 2. EIS campaign (ASR stored in extra_metrics, raw ohms in objectives)
    camp_eis = _build_non_symm_campaign(
        campaign_id="BO_EIS",
        profile="EIS",
        active_objectives=["asr_rct_ohm_cm2", "asr_rs_ohm_cm2"],
        pred_means={"asr_rct_ohm_cm2": 1.15, "asr_rs_ohm_cm2": 0.45},
        pred_stds={"asr_rct_ohm_cm2": 0.08, "asr_rs_ohm_cm2": 0.05},
        r0_objs={"charge_transfer_resistance_rct_ohm": 20.0, "solution_resistance_rs_ohm": 4.0},
        r1_objs={"charge_transfer_resistance_rct_ohm": 12.5, "solution_resistance_rs_ohm": 2.8},
        r0_extra={"asr_rct_ohm_cm2": 22.62, "asr_rs_ohm_cm2": 4.52},
        r1_extra={"asr_rct_ohm_cm2": 14.14, "asr_rs_ohm_cm2": 3.17},
    )
    _, calib_eis, _ = _extract_bo_trace_data(camp_eis)
    assert "Observed Rct·A (Ω·cm²)" in calib_eis[0]
    assert "Observed Rs·A (Ω·cm²)" in calib_eis[0]
    by_sid_eis = {row[1]: row for row in calib_eis[1:]}
    assert by_sid_eis["S2"][7] == 14.14
    assert by_sid_eis["S2"][9] == 3.17
    assert by_sid_eis["S1"][7] == 22.62
    assert by_sid_eis["S1"][9] == 4.52

    # Verify XLSX & TXT export carry the non-symmetric observed values cleanly
    wb_eis = _assert_valid_xlsx_zero_warnings(generate_campaign_summary_xlsx(camp_eis))
    bo_text_eis = "\n".join(
        " | ".join("" if v is None else str(v) for v in row)
        for row in wb_eis["BO_Trace"].iter_rows(values_only=True)
    )
    assert "14.14" in bo_text_eis and "22.62" in bo_text_eis and "3.17" in bo_text_eis

    # 3. Full Cell campaign (including energy_efficiency_percent fallback)
    camp_fc = _build_non_symm_campaign(
        campaign_id="BO_FC",
        profile="Full Cell",
        active_objectives=["capacity_retention_percent", "average_energy_efficiency_percent"],
        pred_means={"capacity_retention_percent": 92.0, "average_energy_efficiency_percent": 79.5},
        pred_stds={"capacity_retention_percent": 2.5, "average_energy_efficiency_percent": 1.8},
        r0_objs={"capacity_retention_percent": 84.5, "energy_efficiency_percent": 74.2},
        r1_objs={"capacity_retention_percent": 93.1, "average_energy_efficiency_percent": 80.4},
    )
    _, calib_fc, _ = _extract_bo_trace_data(camp_fc)
    by_sid_fc = {row[1]: row for row in calib_fc[1:]}
    assert by_sid_fc["S2"][7] == 93.1 and by_sid_fc["S2"][9] == 80.4
    assert by_sid_fc["S1"][7] == 84.5 and by_sid_fc["S1"][9] == 74.2
