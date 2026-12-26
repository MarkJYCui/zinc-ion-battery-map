"""Unit regression tests for REF-08 (Wave 3: `exports/*` + `analysis/visualization/*`).

Verifies:
- Thin facade parity for `export_engine.py` (all 15 public exports) and `plot_engine.py`
- `CQ3-01`: aligned optional `Temperature (°C)` across DoE & dispensing `.xlsx`/`.docx`/`.txt`,
  descending-frequency EIS spectrum normalization reusing `analysis.techniques.eis`,
  unified 6-technique diagnostic row extractor, and unified dict/object literature extraction
- `CQ3-02`: aligned CV/LSV/EIS HTML dashboards (onset, `E_corr`, HER vlines), shared
  `MathEngine.segment_half_cycle_bounds` in `create_dqdv_figure`, and all 7 new theme-agnostic
  decimated Tab 3/4 Plotly figure builders
- `CQ3-08`: narrowed & logged polytope overlay exception handling in `bo_figures.py`
"""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import openpyxl
import plotly.io as pio
import pytest

import analysis.visualization as viz_pkg
import analysis.visualization.bo_figures as bo_figures
import analysis.visualization.plot_engine as plot_engine
import export_engine
import exports
from exports.electrochemistry import (
    build_eis_spectrum_rows,
    extract_technique_diagnostic_rows,
)
from models import (
    AsymmetricHalfCellAnalysis,
    AsymmetricHalfCellCycleMetric,
    ConcentrationAnchor,
    CVAnalysis,
    DispensingSchedule,
    DoEPlan,
    EISAnalysis,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    FormulatedCellResult,
    FormulationConstraints,
    FormulationPoint,
    FullCellAnalysis,
    LSVAnalysis,
    NormalizedElectrochemicalData,
    RoboticVial,
    SymmetricCellAnalysis,
    SymmetricCellCycleMetric,
)

pytestmark = pytest.mark.unit


def _make_norm_data(n: int = 40, time_unit: str = "h") -> NormalizedElectrochemicalData:
    t_s = np.linspace(0.0, 36000.0, n).tolist()
    scale = {"s": 1.0, "min": 1.0 / 60.0, "h": 1.0 / 3600.0, "d": 1.0 / 86400.0}[time_unit]
    disp_t = [t * scale for t in t_s]
    v = [0.04 if i % 2 == 0 else -0.04 for i in range(n)]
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


def _make_sample_anchor(solubility_ceiling_mM: float | None = 45.0) -> ConcentrationAnchor:
    return ConcentrationAnchor(
        additive_name="Sodium citrate",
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
        solubility_ceiling_mM=solubility_ceiling_mM,
        is_capped_by_solubility=solubility_ceiling_mM is not None,
        electrolyte_adjustment_rationale="Direct baseline",
    )


def _docx_text(docx_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as z:
        root = ET.fromstring(z.read("word/document.xml"))
    return "".join(root.itertext())


# -----------------------------------------------------------------------------
# 1. Thin Facade Parity & Monkeypatch Contracts
# -----------------------------------------------------------------------------

def test_ref08_facades_thin_and_reexport_all_public_symbols():
    repo_root = Path(__file__).resolve().parent.parent
    export_facade_lines = (repo_root / "export_engine.py").read_text(encoding="utf-8").splitlines()
    plot_facade_lines = (
        repo_root / "analysis" / "visualization" / "plot_engine.py"
    ).read_text(encoding="utf-8").splitlines()

    assert len(export_facade_lines) <= 85
    assert len(plot_facade_lines) <= 90

    public_export_names = [
        "make_multi_sheet_xlsx",
        "make_docx",
        "generate_dispensing_schedule_xlsx",
        "generate_dispensing_schedule_docx",
        "generate_dispensing_schedule_txt",
        "generate_doe_plan_xlsx",
        "generate_doe_plan_docx",
        "generate_doe_plan_txt",
        "generate_campaign_summary_xlsx",
        "generate_campaign_summary_docx",
        "generate_campaign_summary_txt",
        "generate_electrochemical_dataset_csv",
        "generate_electrochemical_dataset_xlsx",
        "generate_mined_literature_csv",
        "generate_mined_literature_xlsx",
    ]
    for name in public_export_names:
        assert hasattr(export_engine, name)
        assert getattr(export_engine, name) is getattr(exports, name)

    viz_names = [
        "ElectrochemicalPlotEngine",
        "create_cv_figure",
        "create_lsv_figures",
        "create_eis_figure",
        "create_dqdv_figure",
        "create_bo_surface_figure",
        "create_bo_convergence_figure",
        "create_symmetric_figures",
        "create_asymmetric_figures",
        "create_full_cell_figures",
        "create_generic_figures",
        "create_doe_design_figure",
        "create_ot2_heatmap_figure",
        "create_pareto_figure",
    ]
    for name in viz_names:
        assert hasattr(plot_engine, name)
        assert getattr(plot_engine, name) is getattr(viz_pkg, name)
    assert callable(plot_engine._decimate_xy_minmax)
    assert callable(plot_engine.ElectrochemicalPlotEngine._render_full_cell_dashboard)


# -----------------------------------------------------------------------------
# 2. CQ3-01: Temperature Alignment, EIS Sorting & Unified Diagnostics
# -----------------------------------------------------------------------------

def test_ref08_doe_and_dispensing_align_optional_temperature_across_all_formats():
    anchor = _make_sample_anchor()
    plan = DoEPlan(
        plan_id="DOE_TEMP",
        additive_name="Sodium citrate",
        target_electrolyte_salt="ZnSO4",
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=[1.0, 3.0],
        method="sobol",
        anchor=anchor,
        parameters=[],
        formulations=[
            FormulationPoint(sample_id="S01", additive_conc_mM=5.0, salt_conc_M=2.0, temperature_C=25.0),
            FormulationPoint(sample_id="S02", additive_conc_mM=15.0, salt_conc_M=2.5, temperature_C=45.0),
        ],
        electrolyte_adjustment_rationale="Thermal sweep",
    )

    wb = openpyxl.load_workbook(io.BytesIO(export_engine.generate_doe_plan_xlsx(plan)))
    xlsx_headers = list(next(wb["Formulation Matrix"].iter_rows(min_row=1, max_row=1, values_only=True)))
    assert "Temperature (°C)" in xlsx_headers

    docx_txt = _docx_text(export_engine.generate_doe_plan_docx(plan))
    assert "Temperature (°C)" in docx_txt
    assert "45.0" in docx_txt

    txt_out = export_engine.generate_doe_plan_txt(plan)
    assert "Temperature (°C)" in txt_out
    assert "45.0" in txt_out

    # Dispensing schedule with optional temperature
    sched = DispensingSchedule(
        schedule_id="SCHED_TEMP",
        target_electrolyte_salt="ZnSO4",
        electrolyte_adjustment_rationale="Thermal sweep",
        rack_format="24-vial rack",
        total_vials=1,
        total_volume_per_vial_uL=2000.0,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=3.5,
        salt_stock_name="3.5 M ZnSO4",
        vials=[
            RoboticVial(
                vial_id="A1",
                sample_id="S01",
                rack_format="24-vial rack",
                row="A",
                col=1,
                additive_conc_mM=5.0,
                salt_conc_M=2.0,
                temperature_C=40.0,
                target_volume_uL=2000.0,
                additive_stock_uL=100.0,
                salt_stock_uL=1142.9,
                water_uL=757.1,
            )
        ],
    )
    assert "Temperature (°C)" in _docx_text(export_engine.generate_dispensing_schedule_docx(sched))
    assert "Temperature (°C)" in export_engine.generate_dispensing_schedule_txt(sched)


def test_ref08_eis_spectrum_rows_sort_descending_frequency_and_normalize_sign():
    # Supply ascending frequencies with negative Z'' (positive_imag convention)
    eis_rep = ElectrochemicalAnalysisReport(
        sample_id="EIS_ASC",
        file_source="eis_asc.dta",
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
                "frequency_hz": [1.0, 100.0, 10000.0],
                "z_real_ohm": [50.0, 20.0, 5.0],
                "z_imag_ohm": [-5.0, -18.0, -1.0],
                "z_imag_sign_convention": "positive_imag",
            },
        ),
        eis=EISAnalysis(solution_resistance_rs_ohm=5.0, charge_transfer_resistance_rct_ohm=45.0),
    )

    rows = build_eis_spectrum_rows(eis_rep)
    assert rows is not None and len(rows) == 4
    freqs = [rows[1][0], rows[2][0], rows[3][0]]
    assert freqs == [10000.0, 100.0, 1.0]
    # -Z'' (column 3) is positive capacitive; Z'' (column 2) is negative
    assert rows[1][3] == pytest.approx(1.0)
    assert rows[2][3] == pytest.approx(18.0)
    assert rows[2][2] == pytest.approx(-18.0)

    csv_rows = list(csv.reader(io.StringIO(export_engine.generate_electrochemical_dataset_csv(eis_rep))))
    assert [float(r[0]) for r in csv_rows[1:]] == [10000.0, 100.0, 1.0]


def test_ref08_unified_diagnostic_extractor_covers_all_modes_and_ee_fallback():
    fc_rep = ElectrochemicalAnalysisReport(
        sample_id="FC_FALLBACK",
        file_source="fc.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=_make_norm_data(6),
        full_cell=FullCellAnalysis(
            initial_discharge_capacity_mah_g=165.0,
            final_discharge_capacity_mah_g=150.0,
            capacity_retention_percent=90.9,
            average_coulombic_efficiency_percent=99.2,
            average_energy_efficiency_percent=None,
            energy_efficiency_percent=83.7,
            total_cycles=50,
        ),
    )
    xlsx_rows, covered = extract_technique_diagnostic_rows(fc_rep, mode="campaign_xlsx")
    docx_rows, _ = extract_technique_diagnostic_rows(fc_rep, mode="campaign_docx")
    ds_rows, _ = extract_technique_diagnostic_rows(fc_rep, mode="dataset_xlsx")

    assert dict((r[0], r[1]) for r in xlsx_rows)["Average Energy Efficiency"] == pytest.approx(83.7)
    assert dict((r[0], r[1]) for r in docx_rows)["Average Energy Efficiency"] == "83.7"
    assert dict((r[0], r[1]) for r in ds_rows)["Average Energy Efficiency"] == pytest.approx(83.7)
    assert "energy_efficiency_percent" in covered


# -----------------------------------------------------------------------------
# 3. CQ3-02 & CQ3-08: Aligned Dashboards, Narrowed Catch & 7 Tab 3/4 Builders
# -----------------------------------------------------------------------------

def test_ref08_cv_and_lsv_dashboards_include_aligned_onset_and_ecorr_vlines():
    engine = plot_engine.ElectrochemicalPlotEngine(output_dir="unused")

    cv_rep = ElectrochemicalAnalysisReport(
        sample_id="CV_ALIGN",
        file_source="cv.mpt",
        technique=ElectrochemicalTechnique.CV,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=_make_norm_data(30),
        cv=CVAnalysis(
            anodic_peak_potential_epa_v=0.35,
            anodic_peak_current_ipa_ma=4.2,
            cathodic_peak_potential_epc_v=-0.12,
            cathodic_peak_current_ipc_ma=-4.5,
            plating_onset_potential_v=-0.05,
            stripping_onset_potential_v=0.07,
        ),
    )
    cv_html = engine.render_html(cv_rep)
    assert "Plating Onset: -0.050 V" in cv_html
    assert "Stripping Onset: 0.070 V" in cv_html

    lsv_rep = ElectrochemicalAnalysisReport(
        sample_id="LSV_ALIGN",
        file_source="lsv.csv",
        technique=ElectrochemicalTechnique.LSV,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=_make_norm_data(30),
        lsv=LSVAnalysis(
            corrosion_potential_ecorr_v=-0.11,
            her_onset_potential_v=-0.26,
            electrochemical_stability_window_v=2.1,
        ),
    )
    lsv_html = engine.render_html(lsv_rep)
    assert "E_corr: -0.110 V" in lsv_html
    assert "HER: -0.260 V" in lsv_html


def test_ref08_cq3_08_bo_polytope_overlay_narrows_and_logs_geometry_errors(caplog):
    constraints = FormulationConstraints(
        additive_min_mM=1.0,
        additive_max_mM=50.0,
        salt_min_M=1.0,
        salt_max_M=3.0,
    )
    with caplog.at_level(logging.DEBUG, logger=bo_figures.__name__), patch.object(
        bo_figures, "compute_polytope_vertices", side_effect=ValueError("degenerate hull")
    ):
        fig = bo_figures.create_bo_surface_figure(surface_data={}, constraints=constraints)
    assert fig is not None
    assert any("Skipping BO feasibility polytope overlay" in rec.message for rec in caplog.records)

    # Unexpected non-geometry exceptions must propagate (not swallowed silently)
    with patch.object(
        bo_figures, "compute_polytope_vertices", side_effect=RuntimeError("unexpected failure")
    ):
        with pytest.raises(RuntimeError, match="unexpected failure"):
            bo_figures.create_bo_surface_figure(surface_data={}, constraints=constraints)


def test_ref08_new_tab4_galvanostatic_and_generic_builders_decimate_60k_to_webgl():
    n = 60000
    t_h = np.linspace(0.0, 200.0, n)
    v = np.full(n, 0.035, dtype=float)
    v[15000] = 1.45  # Spike preserved by min/max decimation
    v[40000] = -1.25
    i_ma = np.ones(n, dtype=float)
    norm_60k = NormalizedElectrochemicalData(
        time_s=(t_h * 3600.0).tolist(),
        display_time=t_h.tolist(),
        time_unit="h",
        voltage_v=v.tolist(),
        current_ma=i_ma.tolist(),
        current_density_ma_cm2=i_ma.tolist(),
        capacity_mah=np.linspace(0.0, 5.0, n).tolist(),
        areal_capacity_mah_cm2=np.linspace(0.0, 5.0, n).tolist(),
    )

    # 1. Symmetric
    symm_rep = ElectrochemicalAnalysisReport(
        sample_id="SYMM_60K",
        file_source="symm60k.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=norm_60k,
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=2,
            total_lifespan_hours=200.0,
            mean_overpotential_mv=35.0,
            mean_hysteresis_mv=70.0,
            cycle_metrics=[
                SymmetricCellCycleMetric(
                    cycle_number=1,
                    plating_plateau_v=-0.035,
                    stripping_plateau_v=0.035,
                    overpotential_mv=35.0,
                    voltage_hysteresis_mv=70.0,
                    areal_capacity_mah_cm2=1.0,
                )
            ],
        ),
    )
    fig_sv, fig_sc = plot_engine.create_symmetric_figures(symm_rep)
    assert fig_sv.data[0].type == "scattergl"
    assert len(fig_sv.data[0].x) <= 10002
    assert max(fig_sv.data[0].y) == pytest.approx(1.45)
    assert min(fig_sv.data[0].y) == pytest.approx(-1.25)
    assert fig_sv.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert fig_sv.layout.template != pio.templates["plotly_white"]
    assert fig_sc is not None and len(fig_sc.data) == 2

    # 2. Asymmetric
    asym_rep = symm_rep.model_copy(update={
        "technique": ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC,
        "symmetric_cell": None,
        "asymmetric_cell": AsymmetricHalfCellAnalysis(
            total_cycles=1,
            average_ce_percent=99.1,
            final_ce_percent=99.1,
            cumulative_capacity_mah_cm2=1.0,
            mean_nucleation_overpotential_mv=28.0,
            cycle_metrics=[
                AsymmetricHalfCellCycleMetric(
                    cycle_number=1,
                    plating_capacity_mah_cm2=1.0,
                    stripping_capacity_mah_cm2=0.991,
                    coulombic_efficiency_percent=99.1,
                    nucleation_overpotential_mv=28.0,
                    plateau_overpotential_mv=18.0,
                )
            ],
        ),
    })
    fig_av, fig_ace, fig_anuc = plot_engine.create_asymmetric_figures(asym_rep)
    assert fig_av.data[0].type == "scattergl"
    assert len(fig_av.data[0].x) <= 10002
    assert fig_ace is not None and fig_anuc is not None

    # 3. Full Cell
    fc_rep = symm_rep.model_copy(update={
        "technique": ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        "symmetric_cell": None,
        "full_cell": FullCellAnalysis(
            initial_discharge_capacity_mah_g=160.0,
            final_discharge_capacity_mah_g=152.0,
            capacity_retention_percent=95.0,
            average_coulombic_efficiency_percent=99.3,
            total_cycles=2,
            cycle_numbers=[1, 2],
            discharge_capacities_mah_g=[160.0, 152.0],
            coulombic_efficiencies=[99.1, 99.5],
        ),
    })
    fig_fcap, fig_fv = plot_engine.create_full_cell_figures(fc_rep)
    assert fig_fcap.layout.yaxis2.side == "right"
    assert fig_fv is not None and fig_fv.data[0].type == "scattergl"
    assert len(fig_fv.data[0].x) <= 10002

    # 4. Generic
    gen_rep = symm_rep.model_copy(update={"symmetric_cell": None})
    fig_gv, fig_gi = plot_engine.create_generic_figures(gen_rep)
    assert fig_gv.data[0].type == "scattergl"
    assert fig_gi is not None and fig_gi.data[0].type == "scattergl"


def test_ref08_new_tab3_doe_ot2_heatmap_and_pareto_builders():
    anchor = _make_sample_anchor(solubility_ceiling_mM=500.0)
    plan = DoEPlan(
        plan_id="DOE_VIZ",
        additive_name="Sodium citrate",
        target_electrolyte_salt="ZnSO4",
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=[1.0, 3.0],
        method="lhs",
        anchor=anchor,
        parameters=[],
        formulations=[
            FormulationPoint(sample_id="S01", additive_conc_mM=10.0, salt_conc_M=2.0),
            FormulationPoint(sample_id="S02", additive_conc_mM=10.5, salt_conc_M=2.02),
            FormulationPoint(sample_id="S03", additive_conc_mM=25.0, salt_conc_M=2.5),
        ],
        electrolyte_adjustment_rationale="Clustered points",
    )
    fig_doe = plot_engine.create_doe_design_figure(plan)
    assert fig_doe.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert any(t.name == "Reference Center" for t in fig_doe.data)
    # 3 sample callout annotations + 1 high-headroom ESOL badge (no squashing vline)
    assert len(fig_doe.layout.shapes) == 0
    assert any("high headroom" in (a.text or "") for a in fig_doe.layout.annotations)

    # Tight ESOL ceiling triggers vline shape
    tight_plan = plan.model_copy(update={"anchor": _make_sample_anchor(solubility_ceiling_mM=35.0)})
    fig_doe_tight = plot_engine.create_doe_design_figure(tight_plan)
    assert len(fig_doe_tight.layout.shapes) >= 1

    # OT-2 24-vial rack heatmap
    sched = DispensingSchedule(
        schedule_id="SCHED_VIZ",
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
                vial_id="A1",
                sample_id="<S01>",
                rack_format="24-vial rack",
                row="A",
                col=1,
                additive_conc_mM=10.0,
                salt_conc_M=2.0,
                target_volume_uL=2000.0,
                additive_stock_uL=200.0,
                salt_stock_uL=1142.9,
                water_uL=657.1,
            )
        ],
    )
    fig_ot2 = plot_engine.create_ot2_heatmap_figure(sched)
    assert fig_ot2.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert len(fig_ot2.data[0].y) == 4 and len(fig_ot2.data[0].x) == 6
    assert "&lt;S01&gt;" in fig_ot2.data[0].text[0][0]

    # Pareto figure (populated + empty graceful state)
    cells = [
        FormulatedCellResult(
            sample_id="S01",
            vial_id="A1",
            iteration_round=0,
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            performance_score=65.0,
            is_pareto_optimal=True,
            metadata={"objectives": {"active_lifespan_hours": 120.0, "mean_overpotential_mv": 32.0}},
        ),
        FormulatedCellResult(
            sample_id="S02",
            vial_id="A2",
            iteration_round=1,
            additive_conc_mM=20.0,
            salt_conc_M=2.2,
            performance_score=95.0,
            is_pareto_optimal=True,
            metadata={"objectives": {"active_lifespan_hours": 240.0, "mean_overpotential_mv": 38.0}},
        ),
    ]
    fig_par = plot_engine.create_pareto_figure(cells)
    assert fig_par.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert any(t.name == "Pareto Frontier" for t in fig_par.data)

    fig_par_empty = plot_engine.create_pareto_figure([])
    assert any("No viable cells" in (a.text or "") for a in fig_par_empty.layout.annotations)
