"""
Stage 3 Micro-Task T13b Verification Suite:
Tab 4 Hardening + "Feed Result into BO Campaign Ledger (Tell)" & Tab 5 Unified BO Dossier:
- Zero `reports/tmp*_dashboard.html` leaks and zero `tmp*.csv` labels (`A8-03`)
- SHA-256 + technique upload reparse key (`A8-03`)
- Strictly `None`-safe & `is not None` (`0.0 h`) Tab 4 metrics, `min`-unit axis
  conversion, theme-agnostic factory delegation (`create_cv_figure`, `create_lsv_figures`,
  `create_dqdv_figure`), Tab 4 EIS removal + Auto-Detect EIS guard (`D1-05`, `D1-06`),
  XSS escaping, and removal of Tab 4's unscoped 42 px uploader `<style>` clamp (`A8-01`, `A8-02`, `A8-05`)
- Multi-file batch QA ingestion -> filename-to-vial auto-matching -> BO Tell commit
  (with Cycle-1 short overpotential masking, right-censored toggle, SHA-256 provenance,
  and slim `OptimizationObservation`) -> native 1-click return to Tab 3
- Tab 5 Custom Mode BO Campaign Dossier from in-memory session state (zero stale
  `round_1.json` disk reads), `persistent_expander(..., state_key="tab5_download_center")`
  lazy downloads, and `st.iframe(..., alt=...)` HTML preview (`A8-03`, `A8-06`).
"""

from __future__ import annotations

import ast
import io
import logging
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT_DIR / "app.py")


def _snapshot_output_dirs():
    reports_dir = ROOT_DIR / "reports"
    campaign_dir = ROOT_DIR / "campaign_results"
    rep = set(reports_dir.rglob("*")) if reports_dir.exists() else set()
    camp = set(campaign_dir.rglob("*")) if campaign_dir.exists() else set()
    return rep, camp


def _all_markdown_text(at) -> str:
    return "\n".join(str(m.value) for m in at.markdown)


def _make_benchmark_csv_bytes(duration_hours: float = 80.0, short_at_hour: Optional[float] = 60.0) -> bytes:
    """Create deterministic synthetic symmetric cycler CSV bytes via create_benchmark_cycler_file."""
    from map_orchestrator import create_benchmark_cycler_file

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        create_benchmark_cycler_file(
            str(tmp_path),
            duration_hours=duration_hours,
            short_at_hour=short_at_hour,
            plateau_voltage_v=0.035,
        )
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 1. Static Hygiene & Pure Tab 4–5 Helper Contracts
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_tabs45_static_hygiene_and_helper_contracts():
    from ui.services.bo_ledger import (
        _build_slim_observation_from_report,
        _count_report_data_points,
        _extract_tell_preview_from_report,
        _match_filename_to_vial,
        _parse_cycler_bytes_in_temp,
    )

    ui_paths = [
        ROOT_DIR / "app.py",
        ROOT_DIR / "ui" / "state" / "session.py",
        ROOT_DIR / "ui" / "state" / "caches.py",
        ROOT_DIR / "ui" / "services" / "bo_ledger.py",
        *sorted((ROOT_DIR / "ui" / "tabs").glob("*.py")),
    ]
    ui_sources = {p.name: p.read_text(encoding="utf-8") for p in ui_paths}
    combined_src = "\n".join(ui_sources.values())

    # Zero deprecated APIs, hardcoded white themes, unscoped 42px uploader CSS, or stale round_1.json reads
    for fname, src in ui_sources.items():
        assert "use_container_width" not in src, f"Deprecated use_container_width in {fname}"
        assert "st.components.v1.html(" not in src, f"Deprecated components.v1.html in {fname}"
        assert 'template="plotly_white"' not in src, f"Hardcoded plotly_white in {fname}"
        assert "max-height: 42px" not in src, f"Unscoped 42px uploader clamp in {fname}"
        assert 'div[data-testid="stFileUploader"]' not in src, f"Unscoped stFileUploader CSS in {fname}"
        assert "rgba(255, 235, 235, 0.96)" not in src, f"Hardcoded light red banner in {fname}"
        assert "dispensing_schedule_round_1.json" not in src, f"Stale round_1 schedule read in {fname}"
        assert "doe_plan_round_1.json" not in src, f"Stale round_1 plan read in {fname}"

    # Key T13b architectural contracts present across app & extracted modules (EIS UI removed in FIX-01)
    import ui.tabs.tab4_analysis as tab4_mod

    assert "accept_multiple_files=True" in combined_src
    assert "create_cv_figure(" in combined_src
    assert "create_lsv_figures(" in combined_src
    assert "create_eis_figure(" not in combined_src
    assert "def _render_eis_panel" not in combined_src
    assert not hasattr(tab4_mod, "_render_eis_panel")
    assert "eis" not in tab4_mod._TECHNIQUE_KEYS
    assert "create_dqdv_figure(" in combined_src
    assert 'state_key="tab5_download_center"' in combined_src
    assert "st.iframe(" in combined_src
    assert "_build_custom_bo_campaign_result(" in combined_src
    assert "no_html=True" in combined_src

    # Every run_analysis(...) call across app.py, ui/services/bo_ledger.py, & ui/tabs/*.py
    # must pass no_html=True, sample_id=, and file_source=
    run_analysis_calls: List[tuple[str, ast.Call]] = []
    for fname, src in ui_sources.items():
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "run_analysis"
            ):
                run_analysis_calls.append((fname, node))
    assert len(run_analysis_calls) >= 3
    for fname, call_node in run_analysis_calls:
        kw_names = {kw.arg for kw in call_node.keywords if kw.arg}
        assert {"no_html", "sample_id", "file_source"}.issubset(kw_names), (
            f"run_analysis() call in {fname}:{call_node.lineno} missing required kwargs: {kw_names}"
        )

    # 1a. Temp-file parsing preserves uploaded filename/stem & writes ZERO reports/tmp*.html
    pre_rep, pre_camp = _snapshot_output_dirs()
    csv_short = _make_benchmark_csv_bytes(duration_hours=80.0, short_at_hour=50.0)
    csv_surv = _make_benchmark_csv_bytes(duration_hours=80.0, short_at_hour=None)

    rep_short, err_s, sha_s = _parse_cycler_bytes_in_temp(
        csv_short, "Cell_S01_ZnZn_1mA.csv", "galvanostatic_symmetric"
    )
    assert err_s is None and rep_short is not None
    assert rep_short.sample_id == "Cell_S01_ZnZn_1mA"
    assert rep_short.file_source == "Cell_S01_ZnZn_1mA.csv"
    assert "tmp" not in rep_short.file_source.lower()
    assert rep_short.visualization_html_path is None
    assert len(sha_s) == 64

    # Same filename with updated bytes MUST produce a different SHA-256 fingerprint (A8-03)
    rep_same_name, err_u, sha_u = _parse_cycler_bytes_in_temp(
        csv_surv, "Cell_S01_ZnZn_1mA.csv", "galvanostatic_symmetric"
    )
    assert err_u is None and rep_same_name is not None
    assert sha_u != sha_s

    post_rep, post_camp = _snapshot_output_dirs()
    assert post_rep == pre_rep and post_camp == pre_camp

    # 1b. Filename-to-vial auto-matching (sample_id & vial_id priority, pending first, no salt false positives)
    from models import OptimizationObservation

    pending_ledger = [
        OptimizationObservation(
            sample_id="S01", vial_id="A1", iteration_round=0, additive_conc_mM=5.0, salt_conc_M=2.0,
            status="pending_cycling", is_viable=False,
        ),
        OptimizationObservation(
            sample_id="S02", vial_id="A2", iteration_round=0, additive_conc_mM=15.0, salt_conc_M=2.0,
            status="pending_cycling", is_viable=False,
        ),
        OptimizationObservation(
            sample_id="R1_S04", vial_id="A4", iteration_round=1, additive_conc_mM=12.5, salt_conc_M=2.2,
            status="pending_cycling", is_viable=False,
        ),
    ]
    m1 = _match_filename_to_vial("2026_Cell_S01_ZnSO4.csv", pending_ledger, None, None)
    assert m1 is not None and m1["sample_id"] == "S01" and m1["vial_id"] == "A1"

    m2 = _match_filename_to_vial("BioLogic_A2_symm.mpt", pending_ledger, None, None)
    assert m2 is not None and m2["sample_id"] == "S02" and m2["vial_id"] == "A2"

    m3 = _match_filename_to_vial("R1_S04_channel3.csv", pending_ledger, None, None)
    assert m3 is not None and m3["sample_id"] == "R1_S04" and m3["vial_id"] == "A4"

    # Should NOT falsely match a random salt filename
    m_none = _match_filename_to_vial("ZnSO4_2M_control_blank.csv", pending_ledger, None, None)
    assert m_none is None

    # 1c. Survivor right-censoring toggle & slim OptimizationObservation (zero raw arrays)
    prev_surv = _extract_tell_preview_from_report(rep_same_name)
    assert prev_surv["default_right_censored"] is True
    assert prev_surv["is_viable"] is True

    obs_cens = _build_slim_observation_from_report(
        report=rep_same_name,
        sample_id="S01",
        vial_id="A1",
        iteration_round=0,
        additive_conc_mM=5.0,
        salt_conc_M=2.0,
        right_censored=True,
        source_filename="Cell_S01_ZnZn_1mA.csv",
        source_sha256=sha_u,
    )
    assert obs_cens.status == "censored"
    assert obs_cens.is_censored is True
    assert obs_cens.censor_bound_hours is not None and obs_cens.censor_bound_hours > 0.0
    assert obs_cens.source_sha256 == sha_u
    obs_json = obs_cens.model_dump_json()
    assert "voltage_v" not in obs_json and "time_s" not in obs_json

    obs_uncens = _build_slim_observation_from_report(
        report=rep_same_name,
        sample_id="S01",
        vial_id="A1",
        iteration_round=0,
        additive_conc_mM=5.0,
        salt_conc_M=2.0,
        right_censored=False,
        source_filename="Cell_S01_ZnZn_1mA.csv",
        source_sha256=sha_u,
    )
    assert obs_uncens.status == "viable"
    assert obs_uncens.is_censored is False

    # 1d. Asymmetric -log10(1 - CE/100) preview & EIS data-point counting
    from models import (
        AsymmetricHalfCellAnalysis,
        EISAnalysis,
        ElectrochemicalAnalysisReport,
        ElectrochemicalTechnique,
        ElectrodeGeometry,
        NormalizedElectrochemicalData,
    )

    rep_asym = ElectrochemicalAnalysisReport(
        sample_id="ZnCu_01",
        file_source="ZnCu_01.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=NormalizedElectrochemicalData(
            time_s=[0.0, 3600.0], display_time=[0.0, 1.0], voltage_v=[-0.04, 0.5], current_ma=[-1.0, 1.0]
        ),
        asymmetric_cell=AsymmetricHalfCellAnalysis(
            total_cycles=20,
            average_ce_percent=99.0,
            final_ce_percent=99.2,
            cumulative_capacity_mah_cm2=10.0,
            mean_nucleation_overpotential_mv=35.0,
        ),
    )
    prev_asym = _extract_tell_preview_from_report(rep_asym)
    assert prev_asym["extra_metrics"]["neg_log10_ce_loss"] == pytest.approx(2.0, abs=1e-3)

    rep_eis = ElectrochemicalAnalysisReport(
        sample_id="EIS_01",
        file_source="EIS_01.mpt",
        technique=ElectrochemicalTechnique.EIS,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=NormalizedElectrochemicalData(
            metadata={
                "z_real_ohm": [5.0, 10.0, 20.0, 30.0],
                "z_imag_ohm": [0.0, -7.0, -3.0, -15.0],
                "frequency_hz": [10000.0, 1000.0, 100.0, 1.0],
            }
        ),
        eis=EISAnalysis(
            solution_resistance_rs_ohm=5.0,
            charge_transfer_resistance_rct_ohm=15.0,
            characteristic_frequency_hz=0.0,
        ),
    )
    pts_eis, dur_lbl_eis, dur_val_eis = _count_report_data_points(rep_eis)
    assert pts_eis == 4
    assert dur_lbl_eis == "Freq Span"
    assert "Hz" in dur_val_eis


# ---------------------------------------------------------------------------
# 2. Tab 4 None-Metric Safety, 0.0 h Failure, min-Axis, XSS & Factory Delegation
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_tab4_none_metric_safety_zero_failure_xss_and_factory_delegation():
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from models import (
        ActiveCyclingMetrics,
        CVAnalysis,
        EISAnalysis,
        ElectrochemicalAnalysisReport,
        ElectrochemicalTechnique,
        ElectrodeGeometry,
        FullCellAnalysis,
        LSVAnalysis,
        NormalizedElectrochemicalData,
        SymmetricCellAnalysis,
        TotalTestSummary,
    )

    pre_rep, pre_camp = _snapshot_output_dirs()
    captured_figs: List[Any] = []
    orig_plotly_chart = st.plotly_chart

    def _spy_plotly(fig, *args, **kwargs):
        captured_figs.append(fig)
        return orig_plotly_chart(fig, *args, **kwargs)

    # 2a. Symmetric Cycle-1 instant short (None overpotential/hysteresis, 0.0 h failure, min time unit, XSS filename)
    rep_c1_short = ElectrochemicalAnalysisReport(
        sample_id="S01_c1_short",
        file_source='S01_<img src=x onerror="alert(1)">.csv',
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=NormalizedElectrochemicalData(
            time_s=[0.0, 60.0, 120.0, 180.0],
            display_time=[0.0, 1.0, 2.0, 3.0],
            time_unit="min",
            voltage_v=[0.001, -0.002, 0.001, -0.001],
            current_ma=[1.0, -1.0, 1.0, -1.0],
        ),
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=1,
            total_lifespan_hours=0.05,
            mean_overpotential_mv=0.0,
            mean_hysteresis_mv=0.0,
            short_circuit_detected=True,
            failure_cycle=1,
            failure_time_hours=0.0,
            failure_mode="dendritic_short<script>bad()</script>",
            active_cycling_metrics=ActiveCyclingMetrics(
                active_lifespan_hours=0.0,
                active_cycles=0,
                mean_overpotential_mv=None,
                mean_hysteresis_mv=None,
            ),
            total_test_summary=TotalTestSummary(
                nominal_duration_hours=0.05,
                failure_mode="dendritic_short<script>bad()</script>",
                failure_time_hours=0.0,
                failure_cycle=1,
                short_circuit_detected=True,
            ),
        ),
    )

    with patch.object(st, "plotly_chart", side_effect=_spy_plotly):
        at = AppTest.from_file(APP_PATH, default_timeout=40.0)
        at.session_state["app_operating_mode"] = "custom"
        at.session_state["_last_operating_mode"] = "custom"
        at.session_state["_active_tab_id"] = "analysis"
        at.session_state["custom_analysis_report"] = rep_c1_short
        at.run()

        assert not at.exception, f"Tab 4 crashed on Cycle-1 short None metrics: {at.exception}"
        overpot_vals = [m.value for m in at.metric if m.label == "Mean Overpotential (η)"]
        assert "N/A" in overpot_vals and "N/A (masked)" in overpot_vals
        metrics_map = {m.label: m.value for m in at.metric}
        assert metrics_map["Mean Hysteresis (ΔV)"] == "N/A"
        assert metrics_map["Time of Failure"] == "0.0 h"  # Strictly is not None (never "None"!)

        # XSS payload must be escaped in HTML banner; native st.error renders failure notice
        md_all = _all_markdown_text(at)
        assert '<img src=x onerror="alert(1)">' not in md_all
        assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in md_all
        assert "rgba(255, 235, 235, 0.96)" not in md_all
        assert any("Failure Detected at 0.0 h" in str(e.value) for e in at.error)

        # Verify voltage chart uses dynamic Time (min) axis & has zero hardcoded plotly_white
        assert len(captured_figs) >= 1
        fig_v = captured_figs[0]
        assert "Time (min)" in str(fig_v.layout.xaxis.title.text)
        assert fig_v.layout.template != "plotly_white"

        # 2b. Full Cell with None CE values & lazy dQ/dV delegation to create_dqdv_figure
        n_fc = 30
        rep_fc = ElectrochemicalAnalysisReport(
            sample_id="FC_none_ce",
            file_source="FC_none_ce.csv",
            technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
            geometry=ElectrodeGeometry(area_cm2=1.13, active_mass_mg=2.0),
            processed_data=NormalizedElectrochemicalData(
                time_s=[float(i * 60) for i in range(n_fc)],
                display_time=[float(i) / 60.0 for i in range(n_fc)],
                time_unit="h",
                voltage_v=np.linspace(0.8, 1.8, n_fc).tolist(),
                current_ma=[1.0] * (n_fc // 2) + [-1.0] * (n_fc - n_fc // 2),
                capacity_mah=np.linspace(0.0, 0.5, n_fc).tolist(),
                cycle_number=[1] * n_fc,
                metadata={"is_cycle_summary": False},
            ),
            full_cell=FullCellAnalysis(
                initial_discharge_capacity_mah_g=210.0,
                final_discharge_capacity_mah_g=195.0,
                capacity_retention_percent=92.9,
                average_coulombic_efficiency_percent=None,
                average_energy_efficiency_percent=None,
                total_cycles=3,
                cycle_numbers=[1, 2, 3],
                discharge_capacities_mah_g=[210.0, 202.0, 195.0],
                coulombic_efficiencies=[99.2, None, 98.4],
            ),
        )
        captured_figs.clear()
        at.session_state["custom_analysis_report"] = rep_fc
        at.session_state["tab4_dqdv_exp"] = True
        at.session_state["_expander_open_states"]["tab4_dqdv_exp"] = True
        at.run()
        assert not at.exception, f"Tab 4 Full Cell None CE crashed: {at.exception}"
        assert any("dQ/dV" in str(getattr(f.layout.title, "text", "")) for f in captured_figs)

        # 2c. Auto-Detected EIS report is intercepted by unsupported-EIS guard (no blank plot / no BO Tell)
        tech_sb = next(sb for sb in at.selectbox if sb.key == "step3_technique_selector")
        assert "eis" not in tech_sb.options
        assert not any("Impedance" in str(o) or "(EIS)" in str(o) for o in tech_sb.options)

        rep_eis = ElectrochemicalAnalysisReport(
            sample_id="EIS_zero_hz",
            file_source="EIS_zero_hz.mpt",
            technique=ElectrochemicalTechnique.EIS,
            geometry=ElectrodeGeometry(area_cm2=1.13),
            processed_data=NormalizedElectrochemicalData(
                metadata={
                    "z_real_ohm": [4.5, 9.2, 16.0, 22.5, 34.0],
                    "z_imag_ohm": [0.0, -6.5, -9.2, -5.0, -25.0],
                    "frequency_hz": [10000.0, 1200.0, 150.0, 20.0, 0.5],
                }
            ),
            eis=EISAnalysis(
                solution_resistance_rs_ohm=4.5,
                charge_transfer_resistance_rct_ohm=18.0,
                characteristic_frequency_hz=0.0,
            ),
        )
        captured_figs.clear()
        at.session_state["custom_analysis_report"] = rep_eis
        at.run()
        assert not at.exception, f"Tab 4 EIS guard crashed: {at.exception}"
        assert len(captured_figs) == 0, "Unsupported EIS report must not render a blank generic or Nyquist plot"
        assert any("ZView" in str(w.value) and "RelaxIS" in str(w.value) for w in at.warning)
        assert any("BO Studio" in str(i.value) and "R_ct" in str(i.value) for i in at.info)
        assert not any(b.key == "btn_tab4_tell_commit_single" for b in at.button)

        # Also guard reports with technique == "eis" even when report.eis is None
        rep_eis_marker_only = ElectrochemicalAnalysisReport(
            sample_id="EIS_marker_only",
            file_source="EIS_marker_only.dta",
            technique=ElectrochemicalTechnique.EIS,
            geometry=ElectrodeGeometry(area_cm2=1.13),
            processed_data=NormalizedElectrochemicalData(),
            eis=None,
        )
        captured_figs.clear()
        at.session_state["custom_analysis_report"] = rep_eis_marker_only
        at.run()
        assert not at.exception
        assert len(captured_figs) == 0
        assert any("ZView" in str(w.value) and "EIS_marker_only.dta" in str(w.value) for w in at.warning)
        assert not any(b.key == "btn_tab4_tell_commit_single" for b in at.button)

        # Batch QA flags EIS file as unsupported and excludes it from Batch Tell commit
        at.session_state["custom_analysis_batch"] = [
            {
                "filename": "S01_c1_short.csv",
                "sha256": "a" * 64,
                "report": rep_c1_short,
                "error": None,
                "preview": None,
            },
            {
                "filename": "EIS_zero_hz.mpt",
                "sha256": "b" * 64,
                "report": rep_eis,
                "error": None,
                "preview": None,
            },
        ]
        at.session_state["tab4_active_batch_idx"] = 0
        at.session_state["custom_analysis_report"] = rep_c1_short
        at.run()
        assert not at.exception
        qa_df = at.dataframe[0].value
        eis_qa_row = qa_df[qa_df["File"] == "EIS_zero_hz.mpt"].iloc[0]
        assert eis_qa_row["Technique"] == "EIS"
        assert eis_qa_row["Primary Metric"] == "N/A"
        assert "ZView" in str(eis_qa_row["QA Flags"])
        # Batch Tell button must NOT appear since only 1 supported (non-EIS) file exists in batch
        assert not any(b.key == "btn_tab4_tell_commit_batch" for b in at.button)
        at.session_state["custom_analysis_batch"] = []

        # 2d. LSV & CV factory delegation
        rep_lsv = ElectrochemicalAnalysisReport(
            sample_id="LSV_test",
            file_source="LSV_test.mpt",
            technique=ElectrochemicalTechnique.LSV,
            geometry=ElectrodeGeometry(area_cm2=1.13),
            processed_data=NormalizedElectrochemicalData(
                time_s=[float(i) for i in range(25)],
                display_time=[float(i) / 3600.0 for i in range(25)],
                voltage_v=np.linspace(-0.3, 0.5, 25).tolist(),
                current_ma=np.linspace(-5.0, 5.0, 25).tolist(),
                current_density_ma_cm2=np.linspace(-4.4, 4.4, 25).tolist(),
            ),
            lsv=LSVAnalysis(
                her_onset_potential_v=-0.18,
                corrosion_potential_ecorr_v=-0.02,
                corrosion_current_jcorr_ma_cm2=0.125,
                electrochemical_stability_window_v=2.15,
            ),
        )
        captured_figs.clear()
        at.session_state["custom_analysis_report"] = rep_lsv
        at.run()
        assert not at.exception, f"Tab 4 LSV crashed: {at.exception}"
        assert len(captured_figs) == 2

        rep_cv = ElectrochemicalAnalysisReport(
            sample_id="CV_test",
            file_source="CV_test.mpt",
            technique=ElectrochemicalTechnique.CV,
            geometry=ElectrodeGeometry(area_cm2=1.13),
            processed_data=NormalizedElectrochemicalData(
                time_s=[float(i) for i in range(20)],
                display_time=[float(i) / 3600.0 for i in range(20)],
                voltage_v=np.concatenate([np.linspace(-0.2, 0.4, 10), np.linspace(0.4, -0.2, 10)]).tolist(),
                current_ma=np.concatenate([np.linspace(-2.0, 3.0, 10), np.linspace(2.5, -2.2, 10)]).tolist(),
                cycle_number=[1] * 20,
            ),
            cv=CVAnalysis(
                anodic_peak_potential_epa_v=0.18,
                anodic_peak_current_ipa_ma=3.0,
                cathodic_peak_potential_epc_v=-0.08,
                cathodic_peak_current_ipc_ma=-2.2,
                peak_separation_delta_ep_mv=260.0,
                current_ratio_ipa_ipc=1.36,
            ),
        )
        captured_figs.clear()
        at.session_state["custom_analysis_report"] = rep_cv
        at.run()
        assert not at.exception, f"Tab 4 CV crashed: {at.exception}"
        assert len(captured_figs) == 1

    post_rep, post_camp = _snapshot_output_dirs()
    assert post_rep == pre_rep and post_camp == pre_camp


# ---------------------------------------------------------------------------
# 3. Tab 4 Multi-File Batch Ingestion -> BO Tell Commit -> Native Tab 3 Return
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_tab4_multifile_tell_commit_and_native_tab3_return():
    from streamlit.testing.v1 import AppTest
    from ui.services.bo_ledger import (
        _extract_tell_preview_from_report,
        _parse_cycler_bytes_in_temp,
    )

    pre_rep, pre_camp = _snapshot_output_dirs()

    csv_s01 = _make_benchmark_csv_bytes(duration_hours=80.0, short_at_hour=55.0)
    csv_a2 = _make_benchmark_csv_bytes(duration_hours=90.0, short_at_hour=None)
    rep_s01, err1, sha1 = _parse_cycler_bytes_in_temp(csv_s01, "Cell_S01_60h_short.csv", "galvanostatic_symmetric")
    rep_a2, err2, sha2 = _parse_cycler_bytes_in_temp(csv_a2, "Channel_A2_survivor.csv", "galvanostatic_symmetric")
    assert err1 is None and err2 is None and rep_s01 is not None and rep_a2 is not None

    # Step 1: Initialize Custom Mode Tab 3 with Succinic acid (3 pending vials S01/A1, S02/A2, S03/A3)
    at = AppTest.from_file(APP_PATH, default_timeout=45.0)
    at.session_state["app_operating_mode"] = "custom"
    at.session_state["_last_operating_mode"] = "custom"
    at.session_state["_active_tab_id"] = "formulation"
    at.session_state["custom_additive_name"] = "Succinic acid"
    at.session_state["custom_smiles"] = "O=C(O)CCC(=O)O"
    at.session_state["tab2_custom_additive_name_input"] = "Succinic acid"
    at.session_state["tab2_custom_smiles_input"] = "O=C(O)CCC(=O)O"
    at.session_state["num_doe_samples"] = 3
    at.run()
    assert not at.exception
    assert len(at.session_state["bo_campaign_ledger"]) == 3
    assert all(o.status == "pending_cycling" for o in at.session_state["bo_campaign_ledger"])

    # Step 2: Move to Tab 4 with 2-file parsed batch (S01 short + A2 survivor)
    at.session_state["_pending_active_tab_id"] = "analysis"
    at.session_state["custom_analysis_batch"] = [
        {
            "filename": "Cell_S01_60h_short.csv",
            "sha256": sha1,
            "report": rep_s01,
            "error": None,
            "preview": _extract_tell_preview_from_report(rep_s01),
        },
        {
            "filename": "Channel_A2_survivor.csv",
            "sha256": sha2,
            "report": rep_a2,
            "error": None,
            "preview": _extract_tell_preview_from_report(rep_a2),
        },
    ]
    at.session_state["custom_analysis_report"] = rep_s01
    at.session_state["tab4_active_batch_idx"] = 0
    at.run()
    assert not at.exception, f"Tab 4 multi-file batch render raised: {at.exception}"

    # Verify auto-matched S01 -> A1 pre-filled in single-file Tell controls
    assert at.session_state["tab4_tell_sample_id"] == "S01"
    assert at.session_state["tab4_tell_vial_id"] == "A1"
    assert "tmp" not in _all_markdown_text(at).lower() or "tmp" not in rep_s01.file_source.lower()

    # Step 3: Commit BOTH files via 1-click Batch Tell button
    at.button(key="btn_tab4_tell_commit_batch").click().run()
    assert not at.exception, f"Tab 4 batch Tell commit raised: {at.exception}"

    ledger_after = at.session_state["bo_campaign_ledger"]
    assert len(ledger_after) == 3
    by_sid = {o.sample_id: o for o in ledger_after}
    assert by_sid["S01"].status == "shorted"
    assert by_sid["S01"].source_filename == "Cell_S01_60h_short.csv"
    assert by_sid["S01"].source_sha256 == sha1
    assert by_sid["S02"].status == "censored"
    assert by_sid["S02"].is_censored is True
    assert by_sid["S02"].source_filename == "Channel_A2_survivor.csv"
    assert by_sid["S02"].source_sha256 == sha2
    assert by_sid["S03"].status == "pending_cycling"
    # Slim check: no raw time-series arrays inside bo_campaign_ledger!
    for o in ledger_after:
        dumped = o.model_dump_json()
        assert "voltage_v" not in dumped and "time_s" not in dumped

    # Step 4: Native 1-click return to Tab 3 (zero JS!) -> Tab 3 reflects 2/3 observed cells
    at.button(key="btn_tab4_return_tab3").click().run()
    assert not at.exception, f"Return to Tab 3 raised: {at.exception}"
    assert at.session_state["_active_tab_id"] == "formulation"
    tab3_metrics = {m.label: m.value for m in at.metric}
    assert tab3_metrics.get("Observed / Total") == "2 / 3"

    # Also verify Tab 5 dynamically revealed in Custom Mode once >= 1 recorded observation exists!
    assert len(at.session_state["_last_rendered_tab_labels"]) == 4
    assert any("BO Campaign Dossier" in t.label for t in at.tabs)

    # Step 5: Verify single-file Tell commit with right-censored toggle turned OFF -> viable (uncensored)
    at.session_state["_pending_active_tab_id"] = "analysis"
    at.session_state["custom_analysis_batch"] = [
        {
            "filename": "Channel_A2_survivor.csv",
            "sha256": sha2,
            "report": rep_a2,
            "error": None,
            "preview": _extract_tell_preview_from_report(rep_a2),
        }
    ]
    at.session_state["custom_analysis_report"] = rep_a2
    at.session_state["tab4_active_batch_idx"] = 0
    at.run()
    assert not at.exception
    at.toggle(key="tab4_tell_censor_toggle").set_value(False).run()
    assert not at.exception
    at.button(key="btn_tab4_tell_commit_single").click().run()
    assert not at.exception
    by_sid_after_single = {o.sample_id: o for o in at.session_state["bo_campaign_ledger"]}
    assert by_sid_after_single["S02"].status == "viable"
    assert by_sid_after_single["S02"].is_censored is False

    # Step 6: Demo Mode Tab 4 startup benchmark has ZERO tmp*.csv names and ZERO ./reports/ leaks
    at_demo = AppTest.from_file(APP_PATH, default_timeout=40.0)
    at_demo.session_state["app_operating_mode"] = "demo"
    at_demo.session_state["_last_operating_mode"] = "demo"
    at_demo.session_state["_active_tab_id"] = "analysis"
    at_demo.run()
    assert not at_demo.exception
    bench_rep = at_demo.session_state["benchmark_analysis_report"]
    assert bench_rep is not None
    assert bench_rep.file_source == "benchmark_zn_symmetric_60h_short.csv"
    assert bench_rep.sample_id == "benchmark_zn_symmetric_60h_short"
    assert bench_rep.visualization_html_path is None

    post_rep, post_camp = _snapshot_output_dirs()
    assert post_rep == pre_rep and post_camp == pre_camp


# ---------------------------------------------------------------------------
# 4. Tab 5 Custom BO Dossier, Lazy persistent_expander Downloads & st.iframe
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_tab5_custom_bo_dossier_lazy_downloads_and_st_iframe():
    import export_engine
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from ui.services.bo_ledger import (
        _build_custom_bo_campaign_result,
        _parse_cycler_bytes_in_temp,
    )

    pre_rep, pre_camp = _snapshot_output_dirs()

    csv_champ = _make_benchmark_csv_bytes(duration_hours=95.0, short_at_hour=None)
    rep_champ, err_c, sha_c = _parse_cycler_bytes_in_temp(
        csv_champ, "S02_champion_95h.csv", "galvanostatic_symmetric"
    )
    assert err_c is None and rep_champ is not None

    # Step 1: Boot Custom Mode Tab 3, record 3 cells + propose Round 1 BO so we have 2 in-memory rounds
    at = AppTest.from_file(APP_PATH, default_timeout=45.0)
    at.session_state["app_operating_mode"] = "custom"
    at.session_state["_last_operating_mode"] = "custom"
    at.session_state["_active_tab_id"] = "formulation"
    at.session_state["custom_additive_name"] = "Succinic acid"
    at.session_state["custom_smiles"] = "O=C(O)CCC(=O)O"
    at.session_state["tab2_custom_additive_name_input"] = "Succinic acid"
    at.session_state["tab2_custom_smiles_input"] = "O=C(O)CCC(=O)O"
    at.session_state["num_doe_samples"] = 3
    at.session_state["bo_batch_size"] = 2
    at.run()
    assert not at.exception

    r0_ledger = list(at.session_state["bo_campaign_ledger"])
    r0_ledger[0] = r0_ledger[0].model_copy(
        update={
            "objectives": {"active_lifespan_hours": 85.0, "mean_overpotential_mv": 36.0},
            "performance_score": 49.42,
            "status": "viable",
            "is_viable": True,
            "source_filename": "S01_r0.csv",
        }
    )
    r0_ledger[1] = r0_ledger[1].model_copy(
        update={
            "objectives": {"active_lifespan_hours": 140.0, "mean_overpotential_mv": 27.0},
            "performance_score": 90.91,
            "status": "censored",
            "is_viable": True,
            "is_censored": True,
            "censor_bound_hours": 140.0,
            "source_filename": "S02_champion_95h.csv",
            "source_sha256": sha_c,
        }
    )
    r0_ledger[2] = r0_ledger[2].model_copy(
        update={
            "objectives": {"active_lifespan_hours": 0.0, "mean_overpotential_mv": None},
            "performance_score": 0.0,
            "status": "shorted",
            "failure_mode": "dendritic_short",
            "is_viable": False,
            "source_filename": "S03_short.csv",
        }
    )
    at.session_state["bo_campaign_ledger"] = r0_ledger
    at.session_state["tab4_committed_reports"] = {"S02": rep_champ}
    at.run()
    assert not at.exception

    # Propose Round 1 BO so bo_round_plans & bo_round_schedules contain 2 in-memory rounds
    at.button(key="tab3_btn_suggest_next_batch").click().run()
    assert not at.exception
    assert len(at.session_state["bo_round_plans"]) == 2
    assert len(at.session_state["bo_round_schedules"]) == 2

    # Step 2: Navigate to Tab 5 with Download Center COLLAPSED -> assert ZERO export builders run!
    iframe_calls: List[Dict[str, Any]] = []
    orig_iframe = st.iframe

    def _spy_iframe(src, *args, **kwargs):
        iframe_calls.append({"src_len": len(str(src)), "kwargs": kwargs})
        return orig_iframe(src, *args, **kwargs)

    xlsx_calls: List[str] = []
    orig_camp_xlsx = export_engine.generate_campaign_summary_xlsx

    def _spy_camp_xlsx(camp, *args, **kwargs):
        out = orig_camp_xlsx(camp, *args, **kwargs)
        xlsx_calls.append(camp.campaign_id)
        return out

    with patch.object(st, "iframe", side_effect=_spy_iframe), \
         patch.object(export_engine, "generate_campaign_summary_xlsx", side_effect=_spy_camp_xlsx):
        at.session_state["_pending_active_tab_id"] = "summary"
        at.run()
        assert not at.exception, f"Tab 5 Custom BO Dossier (collapsed downloads) raised: {at.exception}"
        assert at.session_state["_active_tab_id"] == "summary"

        # Lazy gate verified: Download Center is collapsed so ZERO campaign XLSX builders ran!
        assert len(xlsx_calls) == 0, f"Download Center eagerly built exports while collapsed: {xlsx_calls}"

        # Modern st.iframe rendered champion report preview with non-empty alt= description
        assert len(iframe_calls) == 1
        assert iframe_calls[0]["src_len"] > 200
        assert iframe_calls[0]["kwargs"].get("alt") and "S02" in iframe_calls[0]["kwargs"]["alt"]

        # Step 3: Open persistent_expander("tab5_download_center") -> export builders run on demand!
        at.session_state["tab5_download_center"] = True
        at.session_state["_expander_open_states"]["tab5_download_center"] = True
        at.run()
        assert not at.exception, f"Tab 5 Custom BO Dossier (expanded downloads) raised: {at.exception}"

        # Verify in-memory Round 0 & Round 1 download buttons exist AND BO_Trace sheet is generated
        built_camp = _build_custom_bo_campaign_result(at.session_state)
        assert built_camp is not None
        assert built_camp.output_dir == ""
        assert len(built_camp.formulation_plans) == 2
        assert len(built_camp.dispensing_schedules) == 2
        assert built_camp.best_candidate is not None and built_camp.best_candidate.sample_id == "S02"

        xlsx_bytes = orig_camp_xlsx(built_camp)
        with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
            wb_xml = zf.read("xl/workbook.xml").decode("utf-8")
            assert "BO_Trace" in wb_xml

        # Step 4: Verify persistent_expander survives language toggle (en -> fr -> en)
        at.sidebar.selectbox(key="app_language").set_value("fr").run()
        assert not at.exception
        assert at.session_state["_expander_open_states"]["tab5_download_center"] is True
        at.sidebar.selectbox(key="app_language").set_value("en").run()
        assert not at.exception
        assert at.session_state["_expander_open_states"]["tab5_download_center"] is True

    post_rep, post_camp = _snapshot_output_dirs()
    assert post_rep == pre_rep and post_camp == pre_camp


@pytest.mark.unit
def test_cq1a_01_build_custom_bo_campaign_result_uses_generate_schedule_and_surfaces_errors(caplog):
    """CQ1a-01: ad-hoc BO dossier must call RoboticDispenserEngine.generate_schedule and surface errors."""
    from models import OptimizationObservation
    from optimization.dispenser import RoboticDispenserEngine
    from ui.services.bo_ledger import _build_custom_bo_campaign_result

    build_fn = _build_custom_bo_campaign_result

    # 1. Valid ad-hoc ledger with NO round_schedules -> real calculated stock volumes (not water-only)
    ss_valid = {
        "selected_target_salt": "ZnSO4",
        "bo_objective_profile": "Zn||Zn",
        "al_strategy_code": "balanced",
        "rack_format": "24-vial rack",
        "total_vol_ul": 2000.0,
        "custom_additive_name": "D-Sorbitol",
        "custom_smiles": "O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO",
        "bo_campaign_ledger": [
            OptimizationObservation(
                sample_id="S01",
                vial_id="A1",
                iteration_round=0,
                additive_conc_mM=15.0,
                salt_conc_M=2.0,
                objectives={"active_lifespan_hours": 120.0, "mean_overpotential_mv": 32.0},
                performance_score=74.1,
                status="viable",
                is_viable=True,
                data_origin="wet_lab",
            ),
            OptimizationObservation(
                sample_id="S02",
                vial_id="A2",
                iteration_round=0,
                additive_conc_mM=30.0,
                salt_conc_M=1.5,
                objectives={"active_lifespan_hours": 180.0, "mean_overpotential_mv": 28.0},
                performance_score=115.4,
                status="viable",
                is_viable=True,
                data_origin="wet_lab",
            ),
        ],
    }
    camp = build_fn(ss_valid)
    assert camp is not None
    sched = camp.dispensing_schedule
    assert len(sched.vials) == 2
    for vial in sched.vials:
        assert vial.is_feasible is True
        assert vial.additive_stock_uL > 0.0
        assert vial.salt_stock_uL > 0.0
        assert vial.additive_stock_uL + vial.salt_stock_uL + vial.water_uL == pytest.approx(2000.0, abs=0.1)

    # 2. Capacity-overflow ValueError (25 vials on 24-vial rack) -> logs warning, surfaces warning, infeasible vials
    ss_overflow = dict(ss_valid)
    ss_overflow["bo_campaign_ledger"] = [
        OptimizationObservation(
            sample_id=f"S{idx + 1:02d}",
            vial_id=f"V{idx + 1}",
            iteration_round=0,
            additive_conc_mM=10.0 + idx,
            salt_conc_M=2.0,
            objectives={"active_lifespan_hours": 80.0, "mean_overpotential_mv": 35.0},
            performance_score=48.0,
            status="viable",
            is_viable=True,
            data_origin="wet_lab",
        )
        for idx in range(25)
    ]
    with caplog.at_level(logging.WARNING, logger="ui.services.bo_ledger"):
        camp_ov = build_fn(ss_overflow)
    assert camp_ov is not None
    assert any("Failed to generate ad-hoc dispensing schedule" in rec.message for rec in caplog.records)
    assert any("automatic dispensing schedule generation failed" in w.lower() for w in camp_ov.dispensing_schedule.warnings)
    assert all(v.is_feasible is False for v in camp_ov.dispensing_schedule.vials)

    # 3. Unexpected programming errors must NOT be silently swallowed
    with patch.object(RoboticDispenserEngine, "generate_schedule", side_effect=RuntimeError("unexpected boom")):
        with pytest.raises(RuntimeError, match="unexpected boom"):
            build_fn(ss_valid)
