"""Unit tests for UPG-03a: multi-file overlay comparison figures & 1-click batch exports.

Covers:
- All 5 supported techniques in `analysis/visualization/comparison_figures.py`
  (`galvanostatic_symmetric`, `galvanostatic_asymmetric`, `galvanostatic_full_cell`, `lsv`, `cv`)
- Dispatcher, `ElectrochemicalPlotEngine` re-export, colorblind-safe palette assignment,
  trilingual localization + `labels` overrides, WebGL decimation, empty/single/missing-cycle
  graceful handling, and strict JSON / HTML-escape safety
- Multi-sheet `.xlsx` batch export (`export_batch_electrochemistry_xlsx`) with `Batch Summary`,
  <=31-char deduplicated per-file sheets, mixed techniques, and formula-injection neutralization
- Hardened `.zip` batch export (`export_batch_electrochemistry_zip`) with `batch_summary.csv`,
  per-file `.csv`/`.xlsx`, path-traversal safety, and formula-injection neutralization
"""

from __future__ import annotations

import csv
import io
import json
import warnings
import zipfile
from typing import List

import numpy as np
import openpyxl
import pytest

import analysis.visualization as viz_pkg
import analysis.visualization.plot_engine as plot_engine
import export_engine
import exports
from analysis.visualization.comparison_figures import (
    COMPARISON_PALETTE,
    SUPPORTED_COMPARISON_TECHNIQUES,
    build_technique_comparison_figure,
    create_asymmetric_comparison_figure,
    create_cv_comparison_figure,
    create_full_cell_comparison_figure,
    create_lsv_comparison_figure,
    create_symmetric_comparison_figure,
)
from exports.electrochemistry import (
    BATCH_SUMMARY_HEADERS,
    build_batch_summary_rows,
    export_batch_electrochemistry_xlsx,
    export_batch_electrochemistry_zip,
)
from models import (
    AsymmetricHalfCellAnalysis,
    AsymmetricHalfCellCycleMetric,
    CVAnalysis,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    FullCellAnalysis,
    LSVAnalysis,
    NormalizedElectrochemicalData,
    SymmetricCellAnalysis,
    SymmetricCellCycleMetric,
)

pytestmark = pytest.mark.unit


# -----------------------------------------------------------------------------
# Synthetic Report Fixtures (zero real/private lab data)
# -----------------------------------------------------------------------------

def _make_norm_data(
    n: int = 40,
    *,
    time_unit: str = "h",
    voltage_scale: float = 0.04,
    current_ma: float = 1.0,
    include_j: bool = True,
    cycles: List[int] | None = None,
    ce_series: List[float] | None = None,
) -> NormalizedElectrochemicalData:
    t_s = np.linspace(0.0, 36000.0, n).tolist()
    scale = {"s": 1.0, "min": 1.0 / 60.0, "h": 1.0 / 3600.0, "d": 1.0 / 86400.0}[time_unit]
    disp_t = [t * scale for t in t_s]
    v = [voltage_scale if i % 2 == 0 else -voltage_scale for i in range(n)]
    i_vals = [current_ma if i % 2 == 0 else -current_ma for i in range(n)]
    return NormalizedElectrochemicalData(
        time_s=t_s,
        display_time=disp_t,
        time_unit=time_unit,
        voltage_v=v,
        current_ma=i_vals,
        current_density_ma_cm2=list(i_vals) if include_j else [],
        capacity_mah=np.linspace(0.0, 1.0, n).tolist(),
        areal_capacity_mah_cm2=np.linspace(0.0, 1.0, n).tolist(),
        cycle_number=cycles,
        coulombic_efficiency=ce_series,
    )


def _make_symmetric_report(
    sample_id: str,
    file_source: str,
    *,
    n_cycles: int = 10,
    base_op: float = 32.0,
    failure_cycle: int | None = None,
    failure_time_hours: float | None = None,
    failure_mode: str = "none",
    short_circuit: bool = False,
    soft_short: bool = False,
) -> ElectrochemicalAnalysisReport:
    metrics = [
        SymmetricCellCycleMetric(
            cycle_number=c,
            plating_plateau_v=-(base_op + 0.5 * c) / 1000.0,
            stripping_plateau_v=(base_op + 0.5 * c) / 1000.0,
            overpotential_mv=base_op + 0.5 * c,
            voltage_hysteresis_mv=2.0 * (base_op + 0.5 * c),
            areal_capacity_mah_cm2=1.0,
        )
        for c in range(1, n_cycles + 1)
    ]
    return ElectrochemicalAnalysisReport(
        sample_id=sample_id,
        file_source=file_source,
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=_make_norm_data(40, voltage_scale=base_op / 1000.0),
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=n_cycles,
            total_lifespan_hours=float(n_cycles * 2.0),
            mean_overpotential_mv=base_op,
            mean_hysteresis_mv=base_op * 2.0,
            short_circuit_detected=short_circuit,
            soft_short_detected=soft_short,
            failure_cycle=failure_cycle,
            failure_time_hours=failure_time_hours,
            failure_mode=failure_mode,
            cycle_metrics=metrics,
        ),
    )


def _make_asymmetric_report(
    sample_id: str,
    file_source: str,
    *,
    ces: List[float] | None = None,
    failure_cycle: int | None = None,
    warnings_list: List[str] | None = None,
    use_processed_fallback: bool = False,
) -> ElectrochemicalAnalysisReport:
    ce_vals = ces if ces is not None else [94.5, 97.2, 98.6, 99.1, 99.3]
    cyc_metrics = (
        []
        if use_processed_fallback
        else [
            AsymmetricHalfCellCycleMetric(
                cycle_number=i + 1,
                plating_capacity_mah_cm2=1.0,
                stripping_capacity_mah_cm2=ce / 100.0,
                coulombic_efficiency_percent=ce,
                nucleation_overpotential_mv=28.0 - 0.5 * i,
                plateau_overpotential_mv=18.0,
            )
            for i, ce in enumerate(ce_vals)
        ]
    )
    proc_cycles = [i + 1 for i in range(len(ce_vals))] if use_processed_fallback else None
    proc_ce = list(ce_vals) if use_processed_fallback else None
    return ElectrochemicalAnalysisReport(
        sample_id=sample_id,
        file_source=file_source,
        technique=ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=_make_norm_data(
            len(ce_vals) if use_processed_fallback else 20,
            cycles=proc_cycles,
            ce_series=proc_ce,
        ),
        asymmetric_cell=AsymmetricHalfCellAnalysis(
            total_cycles=len(ce_vals),
            average_ce_percent=float(np.mean(ce_vals)) if ce_vals else 0.0,
            final_ce_percent=ce_vals[-1] if ce_vals else 0.0,
            cumulative_capacity_mah_cm2=float(len(ce_vals)),
            mean_nucleation_overpotential_mv=26.5,
            cycle_metrics=cyc_metrics,
            failure_cycle=failure_cycle,
            failure_mode="dendritic_short" if failure_cycle is not None else "none",
            warnings=warnings_list or [],
        ),
    )


def _make_full_cell_report(
    sample_id: str,
    file_source: str,
    *,
    caps: List[float] | None = None,
    cap_unit: str = "mAh/g",
    eol_80_cycle: int | None = None,
) -> ElectrochemicalAnalysisReport:
    cap_vals = caps if caps is not None else [180.0, 174.0, 166.0, 152.0, 140.0]
    cycles = list(range(1, len(cap_vals) + 1))
    ret = (100.0 * cap_vals[-1] / cap_vals[0]) if (cap_vals and cap_vals[0] > 0) else 0.0
    return ElectrochemicalAnalysisReport(
        sample_id=sample_id,
        file_source=file_source,
        technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=ElectrodeGeometry(area_cm2=1.0, active_mass_mg=2.5),
        processed_data=_make_norm_data(20),
        full_cell=FullCellAnalysis(
            initial_discharge_capacity_mah_g=cap_vals[0] if cap_vals else 0.0,
            final_discharge_capacity_mah_g=cap_vals[-1] if cap_vals else 0.0,
            capacity_retention_percent=ret,
            average_coulombic_efficiency_percent=99.2,
            average_energy_efficiency_percent=84.5,
            total_cycles=len(cycles),
            capacity_unit=cap_unit,
            cycle_numbers=cycles,
            discharge_capacities_mah_g=cap_vals,
            coulombic_efficiencies=[99.0 + 0.1 * i for i in range(len(cycles))],
            energy_efficiencies=[84.0 + 0.1 * i for i in range(len(cycles))],
            eol_80_cycle=eol_80_cycle,
        ),
    )


def _make_lsv_report(
    sample_id: str,
    file_source: str,
    *,
    n_pts: int = 80,
    v_shift: float = 0.0,
    ecorr: float | None = -0.10,
    her_onset: float | None = -0.25,
    area_cm2: float = 1.0,
    include_j: bool = True,
) -> ElectrochemicalAnalysisReport:
    v = np.linspace(-0.4 + v_shift, 0.4 + v_shift, n_pts)
    j = np.sinh((v - (ecorr or 0.0)) * 5.0)
    i_ma = j * area_cm2
    t_s = np.linspace(0.0, 100.0, n_pts).tolist()
    return ElectrochemicalAnalysisReport(
        sample_id=sample_id,
        file_source=file_source,
        technique=ElectrochemicalTechnique.LSV,
        geometry=ElectrodeGeometry(area_cm2=area_cm2),
        processed_data=NormalizedElectrochemicalData(
            time_s=t_s,
            display_time=[t / 3600.0 for t in t_s],
            time_unit="h",
            voltage_v=v.tolist(),
            current_ma=i_ma.tolist(),
            current_density_ma_cm2=j.tolist() if include_j else [],
            capacity_mah=[0.0] * n_pts,
            areal_capacity_mah_cm2=[0.0] * n_pts,
        ),
        lsv=LSVAnalysis(
            corrosion_potential_ecorr_v=ecorr,
            corrosion_current_jcorr_ma_cm2=0.12,
            her_onset_potential_v=her_onset,
            tafel_slope_cathodic_mv_per_dec=118.0,
            tafel_slope_anodic_mv_per_dec=62.0,
            electrochemical_stability_window_v=2.25,
        ),
    )


def _make_cv_report(
    sample_id: str,
    file_source: str,
    *,
    cycles_config: List[tuple[int, int]] | None = None,
    area_cm2: float = 2.0,
    include_j: bool = True,
) -> ElectrochemicalAnalysisReport:
    """Create a multi-cycle CV report where `cycles_config` is `[(cycle_num, n_pts), ...]`."""
    cfg = cycles_config if cycles_config is not None else [(1, 30), (2, 30), (3, 30)]
    vs: List[float] = []
    js: List[float] = []
    cycs: List[int] = []
    for c_num, n_pts in cfg:
        theta = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
        vs.extend((0.35 * np.cos(theta)).tolist())
        js.extend((float(c_num) * 1.5 * np.sin(theta)).tolist())
        cycs.extend([c_num] * n_pts)
    n_tot = len(vs)
    t_s = np.linspace(0.0, float(n_tot), n_tot).tolist()
    i_ma = [val * area_cm2 for val in js]
    return ElectrochemicalAnalysisReport(
        sample_id=sample_id,
        file_source=file_source,
        technique=ElectrochemicalTechnique.CV,
        geometry=ElectrodeGeometry(area_cm2=area_cm2),
        processed_data=NormalizedElectrochemicalData(
            time_s=t_s,
            display_time=[t / 3600.0 for t in t_s],
            time_unit="h",
            voltage_v=vs,
            current_ma=i_ma,
            current_density_ma_cm2=js if include_j else [],
            capacity_mah=[0.0] * n_tot,
            areal_capacity_mah_cm2=[0.0] * n_tot,
            cycle_number=cycs if cycles_config != [] else None,
        ),
        cv=CVAnalysis(
            anodic_peak_potential_epa_v=0.25,
            cathodic_peak_potential_epc_v=-0.12,
            anodic_peak_current_ipa_ma=4.2,
            cathodic_peak_current_ipc_ma=-4.4,
            peak_separation_delta_ep_mv=370.0,
            current_ratio_ipa_ipc=0.955,
            nucleation_overpotential_mv=31.0,
        ),
    )


def _load_xlsx_zero_warnings(xlsx_bytes: bytes) -> openpyxl.Workbook:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    openpyxl_warns = [w for w in caught if "openpyxl" in str(w.filename).lower()]
    assert not openpyxl_warns, f"Unexpected openpyxl warnings: {[str(w.message) for w in openpyxl_warns]}"
    return wb


# -----------------------------------------------------------------------------
# 1. Multi-File Overlay Comparison Figures (All 5 Techniques)
# -----------------------------------------------------------------------------

def test_comparison_reexports_across_visualization_facades():
    for name in (
        "COMPARISON_PALETTE",
        "SUPPORTED_COMPARISON_TECHNIQUES",
        "build_technique_comparison_figure",
        "create_symmetric_comparison_figure",
        "create_asymmetric_comparison_figure",
        "create_full_cell_comparison_figure",
        "create_lsv_comparison_figure",
        "create_cv_comparison_figure",
    ):
        assert hasattr(viz_pkg, name)
        assert hasattr(plot_engine, name)
        assert getattr(viz_pkg, name) is getattr(plot_engine, name)
    assert callable(viz_pkg.ElectrochemicalPlotEngine.build_technique_comparison_figure)


def test_symmetric_comparison_overpotential_and_voltage_envelope_with_failure_markers():
    r1 = _make_symmetric_report("S1", "ctrl.csv", n_cycles=12, base_op=38.0, failure_cycle=9, failure_time_hours=18.0, failure_mode="dendritic_short", short_circuit=True)
    r2 = _make_symmetric_report("S2", "add_5mM.csv", n_cycles=20, base_op=24.0)
    r3 = _make_symmetric_report("S3", "add_10mM.csv", n_cycles=15, base_op=28.0, failure_cycle=14, failure_time_hours=28.0, failure_mode="soft_short", soft_short=True)

    items = [("Control", r1), ("5 mM Additive", r2), ("10 mM Additive", r3)]
    fig = build_technique_comparison_figure(ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC, items)

    series_traces = [t for t in fig.data if (t.meta or {}).get("kind") == "series"]
    marker_traces = [t for t in fig.data if (t.meta or {}).get("kind") == "failure_marker"]
    assert len(series_traces) == 3
    assert len(marker_traces) == 2
    assert [t.name for t in series_traces] == ["Control", "5 mM Additive", "10 mM Additive"]
    assert [t.line.color for t in series_traces] == list(COMPARISON_PALETTE[:3])
    assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert fig.layout.plot_bgcolor == "rgba(0,0,0,0)"
    assert "Cycle" in (fig.layout.xaxis.title.text or "")
    assert "Overpotential" in (fig.layout.yaxis.title.text or "")

    # Voltage-envelope mode via ElectrochemicalPlotEngine staticmethod
    fig_v = viz_pkg.ElectrochemicalPlotEngine.build_technique_comparison_figure(
        "galvanostatic_symmetric",
        items,
        mode="voltage_envelope",
    )
    v_series = [t for t in fig_v.data if (t.meta or {}).get("kind") == "series"]
    v_markers = [t for t in fig_v.data if (t.meta or {}).get("kind") == "failure_marker"]
    assert len(v_series) == 3
    assert len(v_markers) == 2
    assert "Time" in (fig_v.layout.xaxis.title.text or "")


def test_asymmetric_comparison_ce_overlay_with_fallback_and_failure_marker():
    r1 = _make_asymmetric_report("A1", "zn_cu_1.csv", ces=[95.0, 98.1, 99.0, 99.2], failure_cycle=4)
    r2 = _make_asymmetric_report("A2", "zn_cu_2.csv", ces=[96.5, 98.8, 99.4, 99.6], use_processed_fallback=True)

    fig = build_technique_comparison_figure("galvanostatic_asymmetric", [("Base", r1), ("Additive", r2)])
    series_traces = [t for t in fig.data if (t.meta or {}).get("kind") == "series"]
    marker_traces = [t for t in fig.data if (t.meta or {}).get("kind") == "failure_marker"]
    assert len(series_traces) == 2
    assert len(marker_traces) == 1
    assert [t.line.color for t in series_traces] == list(COMPARISON_PALETTE[:2])
    assert "Coulombic Efficiency" in (fig.layout.yaxis.title.text or "")
    # 100% reference line shape present
    assert len(fig.layout.shapes) >= 1

    # Direct helper call with failure markers suppressed
    fig_nomark = create_asymmetric_comparison_figure([("Base", r1)], show_failure_markers=False)
    assert len(fig_nomark.data) == 1
    assert fig_nomark.data[0].name == "Base"


def test_full_cell_comparison_dual_capacity_and_retention_modes():
    r1 = _make_full_cell_report("FC1", "fc_ctrl.csv", caps=[180.0, 165.0, 150.0, 140.0, 130.0], eol_80_cycle=4)
    r2 = _make_full_cell_report("FC2", "fc_opt.csv", caps=[175.0, 173.0, 171.0, 169.0, 168.0])

    fig_both = build_technique_comparison_figure(
        "galvanostatic_full_cell",
        [("Control", r1), ("Optimized", r2)],
    )
    cap_traces = [t for t in fig_both.data if (t.meta or {}).get("kind") == "capacity"]
    ret_traces = [t for t in fig_both.data if (t.meta or {}).get("kind") == "retention"]
    eol_traces = [t for t in fig_both.data if (t.meta or {}).get("kind") == "eol_marker"]
    assert len(cap_traces) == 2
    assert len(ret_traces) == 2
    assert len(eol_traces) == 1
    assert [t.line.color for t in cap_traces] == list(COMPARISON_PALETTE[:2])
    assert [t.line.color for t in ret_traces] == list(COMPARISON_PALETTE[:2])
    assert "mAh/g" in (fig_both.layout.yaxis.title.text or "")
    assert "Retention" in (fig_both.layout.yaxis2.title.text or "")
    # Retention starts at 100% for both cells
    assert ret_traces[0].y[0] == pytest.approx(100.0)
    assert ret_traces[1].y[0] == pytest.approx(100.0)

    # Single-panel retention-only and capacity-only modes
    fig_cap = create_full_cell_comparison_figure([("Control", r1), ("Optimized", r2)], mode="capacity")
    assert len(fig_cap.data) == 2
    fig_ret = create_full_cell_comparison_figure([("Control", r1), ("Optimized", r2)], mode="retention")
    assert len([t for t in fig_ret.data if (t.meta or {}).get("kind") == "retention"]) == 2
    assert len(fig_ret.layout.shapes) >= 1  # 80% EoL reference line


def test_lsv_comparison_polarization_markers_fallback_and_webgl_decimation():
    r1 = _make_lsv_report("L1", "lsv_a.csv", n_pts=100, ecorr=-0.11, her_onset=-0.27, include_j=True)
    # Second file omits current_density_ma_cm2 (computes from current_ma / area_cm2) and exceeds MAX_PLOT_POINTS
    r2 = _make_lsv_report("L2", "lsv_b.csv", n_pts=15000, v_shift=0.03, ecorr=-0.08, her_onset=None, area_cm2=2.0, include_j=False)

    fig = build_technique_comparison_figure("lsv", [("Blank", r1), ("Inhibitor", r2)])
    series_traces = [t for t in fig.data if (t.meta or {}).get("kind") == "series"]
    ecorr_traces = [t for t in fig.data if (t.meta or {}).get("kind") == "ecorr_marker"]
    her_traces = [t for t in fig.data if (t.meta or {}).get("kind") == "her_marker"]
    assert len(series_traces) == 2
    assert len(ecorr_traces) == 2
    assert len(her_traces) == 1
    assert series_traces[0].type == "scatter"
    assert series_traces[1].type == "scattergl"
    assert len(series_traces[1].x) <= 10002
    assert [t.line.color for t in series_traces] == list(COMPARISON_PALETTE[:2])

    # Direct helper call with onset/corrosion markers disabled
    fig_nomark = create_lsv_comparison_figure([("Blank", r1)], show_markers=False)
    assert len(fig_nomark.data) == 1
    assert fig_nomark.data[0].name == "Blank"


def test_cv_comparison_selects_representative_final_cycle_and_supports_overrides():
    # File 1: 3 full cycles -> should select cycle 3
    r1 = _make_cv_report("CV1", "cv_1.mpt", cycles_config=[(1, 40), (2, 40), (3, 40)], include_j=True)
    # File 2: Cycle 3 is truncated (only 2 points vs 40) -> should automatically pick last complete cycle (2)!
    r2 = _make_cv_report("CV2", "cv_2.mpt", cycles_config=[(1, 40), (2, 40), (3, 2)], area_cm2=2.0, include_j=False)

    fig = build_technique_comparison_figure("cv", [("Electrolyte A", r1), ("Electrolyte B", r2)])
    assert len(fig.data) == 2
    assert fig.data[0].meta["selected_cycle"] == 3
    assert fig.data[1].meta["selected_cycle"] == 2
    assert len(fig.data[0].x) == 40
    assert len(fig.data[1].x) == 40
    assert [t.line.color for t in fig.data] == list(COMPARISON_PALETTE[:2])
    assert "Current Density" in (fig.layout.yaxis.title.text or "")

    # Explicit cycle selection ("first" and integer cycle 1)
    fig_c1 = create_cv_comparison_figure([("Electrolyte A", r1)], cycle_selection=1)
    assert fig_c1.data[0].meta["selected_cycle"] == 1
    assert max(fig_c1.data[0].y) == pytest.approx(1.5, rel=0.05)


@pytest.mark.parametrize("tech", SUPPORTED_COMPARISON_TECHNIQUES)
def test_comparison_empty_single_missing_cycle_and_localization_handling(tech: str):
    # 1. Empty items -> clean empty-state figure in EN, FR, ZH
    fig_en = build_technique_comparison_figure(tech, [], lang="en")
    fig_fr = build_technique_comparison_figure(tech, [], lang="fr")
    fig_zh = build_technique_comparison_figure(tech, [], lang="zh")
    assert len(fig_en.data) == 0
    assert len(fig_en.layout.annotations) == 1
    assert fig_en.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert fig_en.layout.title.text != fig_fr.layout.title.text
    assert fig_en.layout.title.text != fig_zh.layout.title.text

    # 2. Custom `labels` override
    custom_labels = {"fig_cmp_empty": "Custom Empty Notice"}
    fig_custom = build_technique_comparison_figure(tech, [], labels=custom_labels, title="Custom Overlay")
    assert fig_custom.layout.title.text == "Custom Overlay"
    assert fig_custom.layout.annotations[0].text == "Custom Empty Notice"

    # 3. Missing-cycle / empty-data report handled gracefully (no exception)
    empty_rep = ElectrochemicalAnalysisReport(
        sample_id="EMPTY",
        file_source="empty.csv",
        technique=ElectrochemicalTechnique(tech),
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=[],
            display_time=[],
            time_unit="h",
            voltage_v=[],
            current_ma=[],
            current_density_ma_cm2=[],
            capacity_mah=[],
            areal_capacity_mah_cm2=[],
        ),
    )
    fig_missing = build_technique_comparison_figure(tech, [("Missing Data", empty_rep)])
    assert len(fig_missing.data) == 0
    assert len(fig_missing.layout.annotations) == 1

    # 4. Single valid item per technique produces >= 1 visible legend series
    single_factories = {
        "galvanostatic_symmetric": lambda: _make_symmetric_report("S0", "s0.csv", n_cycles=4),
        "galvanostatic_asymmetric": lambda: _make_asymmetric_report("A0", "a0.csv"),
        "galvanostatic_full_cell": lambda: _make_full_cell_report("F0", "f0.csv"),
        "lsv": lambda: _make_lsv_report("L0", "l0.csv"),
        "cv": lambda: _make_cv_report("C0", "c0.csv"),
    }
    fig_single = build_technique_comparison_figure(tech, [("Single Cell", single_factories[tech]())])
    legend_traces = [t for t in fig_single.data if t.showlegend is not False]
    assert len(legend_traces) == 1
    assert legend_traces[0].name == "Single Cell"


def test_comparison_palette_cycling_duplicate_labels_xss_nan_and_unsupported_tech():
    # Unsupported techniques raise ValueError
    with pytest.raises(ValueError, match="Unsupported technique"):
        build_technique_comparison_figure("eis", [])
    with pytest.raises(ValueError, match="Unsupported technique"):
        build_technique_comparison_figure(ElectrochemicalTechnique.UNKNOWN, [])

    # 12 symmetric files -> > palette length cycles dash styles; duplicate labels disambiguated; XSS escaped
    many_items = [
        ("Dup <script>x</script>" if i < 2 else f"Cell_{i}", _make_symmetric_report(f"S{i}", f"f{i}.csv", n_cycles=4, base_op=20.0 + i))
        for i in range(12)
    ]
    # Inject a NaN overpotential into item 0 to ensure strict RFC-8259 JSON serialization
    many_items[0][1].symmetric_cell.cycle_metrics[1].overpotential_mv = float("nan")  # type: ignore[union-attr]

    fig = create_symmetric_comparison_figure(many_items)
    series_traces = [t for t in fig.data if (t.meta or {}).get("kind") == "series"]
    assert len(series_traces) == 12
    assert series_traces[0].name == "Dup <script>x</script>"
    assert series_traces[1].name == "Dup <script>x</script> (#2)"
    assert "&lt;script&gt;x&lt;/script&gt;" in (series_traces[0].hovertemplate or "")
    # First 10 colors all unique, 11th uses dashed style
    assert len({t.line.color for t in series_traces[:10]}) == 10
    assert series_traces[0].line.dash == "solid"
    assert series_traces[10].line.dash == "dash"
    # Strict JSON check (allow_nan=False)
    parsed = json.loads(fig.to_json())
    json.dumps(parsed, allow_nan=False)


# -----------------------------------------------------------------------------
# 2. Multi-Sheet Batch XLSX Export (`export_batch_electrochemistry_xlsx`)
# -----------------------------------------------------------------------------

def test_batch_export_reexports():
    for name in ("export_batch_electrochemistry_xlsx", "export_batch_electrochemistry_zip"):
        assert hasattr(exports, name)
        assert hasattr(export_engine, name)
        assert getattr(exports, name) is getattr(export_engine, name)
    assert hasattr(exports, "build_batch_summary_rows")


def test_batch_xlsx_mixed_five_techniques_sheet_dedup_31char_and_formula_neutralization():
    symm = _make_symmetric_report("=CMD|' /C calc'!A0", "VeryLongSymmetricFilename_Control_BatchRun_Channel_01.csv", failure_cycle=8, failure_mode="dendritic_short", short_circuit=True)
    asym = _make_asymmetric_report("+SUM(A1:A5)", "VeryLongSymmetricFilename_Control_BatchRun_Channel_02.csv", warnings_list=["=HYPERLINK(\"http://evil\")"])
    fc = _make_full_cell_report("FC_01", "Batch Summary.csv", eol_80_cycle=4)
    lsv = _make_lsv_report("LSV_01", "cell[1]/bad*chars?:name.mpt")
    cv = _make_cv_report("CV_01", "cv_dup.csv")
    cv_dup = _make_cv_report("CV_02", "CV_DUP.csv")  # case-insensitive duplicate filename
    eis_rep = ElectrochemicalAnalysisReport(
        sample_id="EIS_01",
        file_source="nyquist.mpt",
        technique=ElectrochemicalTechnique.EIS,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=_make_norm_data(6),
    )

    items = [
        ("=VeryLongSymmetricFilename_Control_BatchRun_Channel_01.csv", symm),
        ("VeryLongSymmetricFilename_Control_BatchRun_Channel_02.csv", asym),
        ("Batch Summary.csv", fc),
        ("cell[1]/bad*chars?:name.mpt", lsv),
        ("cv_dup.csv", cv),
        ("CV_DUP.csv", cv_dup),
        {"filename": "nyquist.mpt", "report": eis_rep},
        {"filename": "-broken_file.csv", "report": None, "error": "@EXEC('bad')"},
    ]

    xlsx_bytes = export_batch_electrochemistry_xlsx(items)
    wb = _load_xlsx_zero_warnings(xlsx_bytes)

    # Sheet 1 is always Batch Summary + 6 exportable non-EIS files (EIS & parse_error skipped from data sheets)
    assert wb.sheetnames[0] == "Batch Summary"
    assert len(wb.sheetnames) == 7
    assert all(len(s) <= 31 for s in wb.sheetnames)
    assert len({s.lower() for s in wb.sheetnames}) == len(wb.sheetnames)
    # "Batch Summary.csv" must not collide with Sheet 1
    assert any(s.startswith("Batch Summary_") for s in wb.sheetnames[1:])

    ws_sum = wb["Batch Summary"]
    summary_rows = list(ws_sum.iter_rows(values_only=True))
    assert list(summary_rows[0]) == BATCH_SUMMARY_HEADERS
    assert len(summary_rows) == 1 + len(items)

    # Formula injection neutralized on File, Sample ID, and QA Flags
    assert str(summary_rows[1][0]).startswith("'=")
    assert str(summary_rows[1][1]).startswith("'=")
    assert str(summary_rows[2][1]).startswith("'+")
    assert str(summary_rows[2][7]).startswith("'=")
    assert str(summary_rows[8][0]).startswith("'-")
    assert str(summary_rows[8][7]).startswith("'@")

    # Data Reference column maps every exportable row to an actual worksheet in wb.sheetnames
    for row in summary_rows[1:7]:
        sheet_ref = row[8]
        assert sheet_ref in wb.sheetnames[1:]
        ws_data = wb[str(sheet_ref)]
        data_rows = list(ws_data.iter_rows(values_only=True))
        assert len(data_rows) >= 2
    # EIS and parse_error rows have N/A Data Reference
    assert summary_rows[7][8] == "N/A"
    assert summary_rows[8][8] == "N/A"

    # Negative numeric potentials in LSV sheet remain numeric (not neutralized to string!)
    lsv_sheet_name = str(summary_rows[4][8])
    lsv_rows = list(wb[lsv_sheet_name].iter_rows(min_row=2, values_only=True))
    assert any(isinstance(r[1], (int, float)) and r[1] < 0 for r in lsv_rows)


def test_batch_xlsx_empty_and_sheet_modes():
    wb_empty = _load_xlsx_zero_warnings(export_batch_electrochemistry_xlsx([]))
    assert wb_empty.sheetnames == ["Batch Summary"]
    rows = list(wb_empty["Batch Summary"].iter_rows(values_only=True))
    assert len(rows) == 1
    assert list(rows[0]) == BATCH_SUMMARY_HEADERS

    symm = _make_symmetric_report("S_TS", "symm_ts.csv", n_cycles=3)
    wb_ts = _load_xlsx_zero_warnings(export_batch_electrochemistry_xlsx([("symm_ts.csv", symm)], sheet_mode="timeseries"))
    ts_headers = list(next(wb_ts["symm_ts"].iter_rows(min_row=1, max_row=1, values_only=True)))
    assert "Time (h)" in ts_headers and "Potential (V)" in ts_headers


# -----------------------------------------------------------------------------
# 3. Hardened Batch ZIP Export (`export_batch_electrochemistry_zip`)
# -----------------------------------------------------------------------------

def test_batch_zip_structure_path_traversal_dedup_and_formula_neutralization():
    symm = _make_symmetric_report("=EVIL_ID", "../../etc/passwd.csv", n_cycles=4)
    lsv = _make_lsv_report("LSV_2", "..\\..\\Windows\\System32\\passwd.csv")
    cv = _make_cv_report("CV_3", "batch_summary.csv")
    fc = _make_full_cell_report("FC_4", "special:*?<>|name.xlsx")

    items = [
        ("../../etc/passwd.csv", symm),
        ("..\\..\\Windows\\System32\\passwd.csv", lsv),
        ("batch_summary.csv", cv),
        ("special:*?<>|name.xlsx", fc),
        {"filename": "=bad_upload.csv", "report": None, "error": "+calc"},
    ]

    zip_bytes = export_batch_electrochemistry_zip(items, include_csv=True, include_xlsx=True, include_batch_xlsx=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        assert zf.testzip() is None
        names = zf.namelist()
        assert "batch_summary.csv" in names
        assert "batch_electrochemistry.xlsx" in names
        assert len(names) == len(set(names))

        # Strict path-traversal & archive hygiene invariants
        for member in names:
            assert not member.startswith("/")
            assert "\\" not in member
            assert ".." not in member
            assert ":" not in member

        # 4 valid files -> 4 CSV + 4 XLSX under datasets/
        csv_members = [n for n in names if n.startswith("datasets/") and n.endswith(".csv")]
        xlsx_members = [n for n in names if n.startswith("datasets/") and n.endswith(".xlsx")]
        assert len(csv_members) == 4
        assert len(xlsx_members) == 4
        # batch_summary.csv input was renamed cleanly and did not clobber root summary
        assert "datasets/batch_summary_2.csv" in csv_members
        # Duplicate passwd.csv deduplicated cleanly
        assert "datasets/passwd.csv" in csv_members
        assert "datasets/passwd_2.csv" in csv_members

        # Verify batch_summary.csv contents and formula neutralization
        summary_text = zf.read("batch_summary.csv").decode("utf-8")
        parsed_rows = list(csv.reader(io.StringIO(summary_text)))
        assert parsed_rows[0] == BATCH_SUMMARY_HEADERS
        assert len(parsed_rows) == 1 + len(items)
        assert parsed_rows[1][1].startswith("'=")
        assert parsed_rows[5][0].startswith("'=")
        assert parsed_rows[5][7].startswith("'+")
        assert parsed_rows[5][8] == "N/A"
        assert "datasets/passwd.csv" in parsed_rows[1][8]

        # Verify every embedded per-file .xlsx opens cleanly with 0 openpyxl warnings and neutralized metadata
        for xm in xlsx_members:
            wb_item = _load_xlsx_zero_warnings(zf.read(xm))
            assert "Timeseries_Data" in wb_item.sheetnames
            assert "Technique_Diagnostics" in wb_item.sheetnames

        wb_symm_item = _load_xlsx_zero_warnings(zf.read("datasets/passwd.xlsx"))
        diag_map = {r[0]: r[1] for r in wb_symm_item["Technique_Diagnostics"].iter_rows(min_row=2, values_only=True)}
        assert str(diag_map["Sample Identifier"]).startswith("'=")

        # Verify combined batch_electrochemistry.xlsx inside zip
        wb_combined = _load_xlsx_zero_warnings(zf.read("batch_electrochemistry.xlsx"))
        assert wb_combined.sheetnames[0] == "Batch Summary"


def test_batch_zip_empty_and_csv_only_option():
    # Empty zip still contains header-only batch_summary.csv
    z_empty = export_batch_electrochemistry_zip([])
    with zipfile.ZipFile(io.BytesIO(z_empty), "r") as zf:
        assert zf.namelist() == ["batch_summary.csv"]
        rows = list(csv.reader(io.StringIO(zf.read("batch_summary.csv").decode("utf-8"))))
        assert rows == [BATCH_SUMMARY_HEADERS]

    # CSV-only option
    r1 = _make_lsv_report("L1", "lsv_only.csv")
    z_csv = export_batch_electrochemistry_zip([("lsv_only.csv", r1)], include_csv=True, include_xlsx=False)
    with zipfile.ZipFile(io.BytesIO(z_csv), "r") as zf:
        assert sorted(zf.namelist()) == ["batch_summary.csv", "datasets/lsv_only.csv"]

    # Direct build_batch_summary_rows accepts bare ElectrochemicalAnalysisReport objects
    direct_rows = build_batch_summary_rows([r1])
    assert len(direct_rows) == 2
    assert direct_rows[1][1] == "L1"
    assert direct_rows[1][2] == "lsv"
