"""Focused UI & unit tests for Tab 4 multi-file comparison, batch export, & per-file pills (UPG-03b)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch
import zipfile

import numpy as np
import openpyxl
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from models import (
    CVAnalysis,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    FullCellAnalysis,
    NormalizedElectrochemicalData,
    SymmetricCellAnalysis,
    SymmetricCellCycleMetric,
)
from ui.i18n import get_text
from ui.services.bo_ledger import _extract_tell_preview_from_report
from ui.state import (
    cached_export_batch_electrochemistry_xlsx,
    cached_export_batch_electrochemistry_zip,
)
from ui.tabs import tab4_analysis

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT_DIR / "app.py")


# -----------------------------------------------------------------------------
# Synthetic Report Fixtures (Strictly Isolated Synthetic Test Data)
# -----------------------------------------------------------------------------


def _make_symmetric_report(
    *,
    sample_id: str,
    file_source: str,
    overpotential_mv: float = 38.0,
    short_detected: bool = False,
    failure_time: Optional[float] = None,
    failure_cycle: Optional[int] = None,
    failure_mode: str = "none",
    n_cycles: int = 12,
) -> ElectrochemicalAnalysisReport:
    n_pts = max(n_cycles * 4, 24)
    t_h = np.linspace(0.0, float(n_cycles * 2), n_pts)
    v_amp = overpotential_mv / 1000.0
    volt = (v_amp * np.sin(np.linspace(0.0, n_cycles * 2 * np.pi, n_pts))).tolist()
    curr = [1.0 if v >= 0 else -1.0 for v in volt]
    cyc_metrics = [
        SymmetricCellCycleMetric(
            cycle_number=c,
            stripping_plateau_v=(overpotential_mv + 0.4 * c) / 1000.0,
            plating_plateau_v=-(overpotential_mv + 0.4 * c) / 1000.0,
            overpotential_mv=overpotential_mv + 0.4 * c,
            voltage_hysteresis_mv=(overpotential_mv + 0.4 * c) * 2.0,
            areal_capacity_mah_cm2=1.0,
        )
        for c in range(1, n_cycles + 1)
    ]
    act_life = float(failure_time) if failure_time is not None else float(n_cycles * 2)
    act_cycles = int(failure_cycle - 1) if (failure_cycle is not None and failure_cycle > 1) else n_cycles
    return ElectrochemicalAnalysisReport(
        sample_id=sample_id,
        file_source=file_source,
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=NormalizedElectrochemicalData(
            time_s=(t_h * 3600.0).tolist(),
            display_time=t_h.tolist(),
            time_unit="h",
            voltage_v=volt,
            current_ma=curr,
            current_density_ma_cm2=[c / 1.13 for c in curr],
            cycle_number=[min(n_cycles, (i // 4) + 1) for i in range(n_pts)],
        ),
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=n_cycles,
            total_lifespan_hours=float(n_cycles * 2),
            mean_overpotential_mv=overpotential_mv,
            mean_hysteresis_mv=overpotential_mv * 2.0,
            soft_short_detected=short_detected,
            failure_time_hours=failure_time,
            failure_cycle=failure_cycle,
            failure_mode=failure_mode,
            cycle_metrics=cyc_metrics,
            active_cell_summary={
                "active_lifespan_hours": act_life,
                "active_cycles": act_cycles,
                "mean_overpotential_mv": overpotential_mv,
                "mean_hysteresis_mv": overpotential_mv * 2.0,
            },
            total_test_summary={
                "total_duration_hours": float(n_cycles * 2),
                "failure_mode": failure_mode,
                "failure_time_hours": failure_time,
                "short_detected": short_detected,
            },
        ),
    )


def _make_full_cell_report(
    *,
    sample_id: str,
    file_source: str,
    init_cap: float = 210.0,
    fade_per_cycle: float = 4.0,
    n_cycles: int = 12,
) -> ElectrochemicalAnalysisReport:
    cycles = list(range(1, n_cycles + 1))
    caps = [max(50.0, init_cap - fade_per_cycle * i) for i in range(n_cycles)]
    ces = [99.2 - 0.05 * (i % 3) for i in range(n_cycles)]
    retention = (caps[-1] / caps[0]) * 100.0
    return ElectrochemicalAnalysisReport(
        sample_id=sample_id,
        file_source=file_source,
        technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=ElectrodeGeometry(area_cm2=1.13, active_mass_mg=2.5),
        processed_data=NormalizedElectrochemicalData(
            time_s=[float(c * 3600) for c in cycles],
            display_time=[float(c) for c in cycles],
            time_unit="h",
            voltage_v=[1.35] * n_cycles,
            current_ma=[1.0] * n_cycles,
            specific_capacity_mah_g=caps,
            coulombic_efficiency=ces,
            cycle_number=cycles,
            metadata={"is_cycle_summary": True},
        ),
        full_cell=FullCellAnalysis(
            initial_discharge_capacity_mah_g=caps[0],
            final_discharge_capacity_mah_g=caps[-1],
            capacity_retention_percent=retention,
            average_coulombic_efficiency_percent=float(np.mean(ces)),
            total_cycles=n_cycles,
            cycle_numbers=cycles,
            discharge_capacities_mah_g=caps,
            coulombic_efficiencies=ces,
        ),
    )


def _make_cv_report(*, sample_id: str, file_source: str) -> ElectrochemicalAnalysisReport:
    v_fwd = np.linspace(-0.25, 0.45, 20)
    v_rev = np.linspace(0.45, -0.25, 20)
    volt = np.concatenate([v_fwd, v_rev]).tolist()
    curr = np.concatenate([np.sin(np.linspace(0, np.pi, 20)), -np.sin(np.linspace(0, np.pi, 20))]).tolist()
    return ElectrochemicalAnalysisReport(
        sample_id=sample_id,
        file_source=file_source,
        technique=ElectrochemicalTechnique.CV,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=[float(i) for i in range(len(volt))],
            display_time=[float(i) / 3600.0 for i in range(len(volt))],
            time_unit="h",
            voltage_v=volt,
            current_ma=curr,
            current_density_ma_cm2=curr,
            cycle_number=[1] * len(volt),
        ),
        cv=CVAnalysis(
            anodic_peak_potential_epa_v=0.14,
            anodic_peak_current_ipa_ma=1.0,
            cathodic_peak_potential_epc_v=-0.11,
            cathodic_peak_current_ipc_ma=-1.0,
            peak_separation_delta_ep_mv=250.0,
            current_ratio_ipa_ipc=1.0,
        ),
    )


def _make_eis_report(*, sample_id: str = "EIS_01", file_source: str = "EIS_01.mpt") -> ElectrochemicalAnalysisReport:
    return ElectrochemicalAnalysisReport(
        sample_id=sample_id,
        file_source=file_source,
        technique=ElectrochemicalTechnique.EIS,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=NormalizedElectrochemicalData(),
    )


def _batch_item(filename: str, report: Optional[ElectrochemicalAnalysisReport], sha_char: str, error: Optional[str] = None) -> Dict[str, Any]:
    return {
        "filename": filename,
        "sha256": sha_char * 64,
        "report": report,
        "error": error,
        "preview": _extract_tell_preview_from_report(report) if (report is not None and report.technique != ElectrochemicalTechnique.EIS) else None,
    }


# -----------------------------------------------------------------------------
# 1. Cached Batch Export Wrappers & Pure Helper Unit Tests
# -----------------------------------------------------------------------------


@pytest.mark.unit
def test_cached_batch_export_wrappers_produce_valid_xlsx_and_zip():
    rep_symm = _make_symmetric_report(sample_id="S01", file_source="S01_symm.csv", overpotential_mv=35.0)
    rep_fc = _make_full_cell_report(sample_id="FC01", file_source="FC01_full.csv", init_cap=220.0)
    items = (
        {"filename": "S01_symm.csv", "report": rep_symm, "matched_sample": "S01", "qa_flags": "OK", "error": None},
        {"filename": "FC01_full.csv", "report": rep_fc, "matched_sample": "FC01", "qa_flags": "OK", "error": None},
        {"filename": "corrupt.csv", "report": None, "matched_sample": None, "qa_flags": "Error: bad header", "error": "bad header"},
    )

    xlsx_bytes_1 = cached_export_batch_electrochemistry_xlsx(items)
    xlsx_bytes_2 = cached_export_batch_electrochemistry_xlsx(items)
    assert xlsx_bytes_1 == xlsx_bytes_2
    assert len(xlsx_bytes_1) > 500

    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes_1))
    assert wb.sheetnames[0] == "Batch Summary"
    assert len(wb.sheetnames) == 3  # Batch Summary + 2 valid files
    summary_ws = wb["Batch Summary"]
    summary_rows = list(summary_ws.iter_rows(values_only=True))
    assert len(summary_rows) == 4  # header + 3 items
    assert any("S01_symm.csv" in str(r) for r in summary_rows[1:])
    assert any("corrupt.csv" in str(r) for r in summary_rows[1:])

    zip_bytes_1 = cached_export_batch_electrochemistry_zip(items)
    zip_bytes_2 = cached_export_batch_electrochemistry_zip(items)
    assert zip_bytes_1 == zip_bytes_2
    with zipfile.ZipFile(io.BytesIO(zip_bytes_1), "r") as zf:
        names = set(zf.namelist())
        assert "batch_summary.csv" in names
        assert any(n.startswith("datasets/") and n.endswith(".csv") for n in names)
        assert any(n.startswith("datasets/") and n.endswith(".xlsx") for n in names)

    # Mutating QA metadata changes the cache key and produces updated output
    items_updated = (
        {**items[0], "qa_flags": "Review Overpotential"},
        items[1],
        items[2],
    )
    zip_bytes_updated = cached_export_batch_electrochemistry_zip(items_updated)
    with zipfile.ZipFile(io.BytesIO(zip_bytes_updated), "r") as zf:
        summary_csv = zf.read("batch_summary.csv").decode("utf-8")
        assert "Review Overpotential" in summary_csv


@pytest.mark.unit
def test_tab4_comparison_grouping_and_unique_label_helpers():
    rep_s1 = _make_symmetric_report(sample_id="S01", file_source="dup.csv")
    rep_s2 = _make_symmetric_report(sample_id="S02", file_source="dup.csv")
    rep_cv = _make_cv_report(sample_id="CV1", file_source="cv1.mpt")
    rep_eis = _make_eis_report()

    batch = [
        _batch_item("dup.csv", rep_s1, "1"),
        _batch_item("dup.csv", rep_s2, "2"),
        _batch_item("cv1.mpt", rep_cv, "3"),
        _batch_item("EIS_01.mpt", rep_eis, "4"),
        _batch_item("broken.csv", None, "5", error="parse error"),
    ]

    groups, valid_supported = tab4_analysis._group_comparable_batch_files(batch)
    assert valid_supported == 3  # 2 symm + 1 CV; EIS & broken excluded
    assert list(groups.keys()) == ["galvanostatic_symmetric"]
    assert [idx for idx, _ in groups["galvanostatic_symmetric"]] == [0, 1]

    labels = tab4_analysis._build_unique_file_labels(groups["galvanostatic_symmetric"])
    assert labels == {0: "dup.csv (1)", 1: "dup.csv (2)"}

    qa_rows = [
        {"Matched Sample": "S01", "QA Flags": "OK"},
        {"Matched Sample": "—", "QA Flags": "Flag A"},
    ]
    exp_items = tab4_analysis._build_batch_export_items(batch[:2], qa_rows)
    assert exp_items[0]["matched_sample"] == "S01"
    assert exp_items[1]["matched_sample"] is None
    assert exp_items[1]["qa_flags"] == "Flag A"


# -----------------------------------------------------------------------------
# 2. End-to-End Streamlit AppTest Multi-File UI Tests (EN / FR / ZH)
# -----------------------------------------------------------------------------


@pytest.mark.ui
@pytest.mark.parametrize("lang", ["en", "fr", "zh"])
def test_tab4_multifile_batch_exports_compare_overlay_and_pills_trilingual(lang: str):
    rep1 = _make_symmetric_report(
        sample_id="S01",
        file_source="Cell_S01_short.csv",
        overpotential_mv=36.0,
        short_detected=True,
        failure_time=14.0,
        failure_cycle=8,
        failure_mode="soft_short",
    )
    rep2 = _make_symmetric_report(
        sample_id="S02",
        file_source="Cell_S02_stable.csv",
        overpotential_mv=42.0,
        short_detected=False,
        failure_time=None,
        failure_cycle=None,
        failure_mode="none",
    )

    captured_charts: List[Tuple[Any, Optional[str]]] = []
    orig_plotly = st.plotly_chart

    def _spy_plotly(fig: Any, *args: Any, **kwargs: Any) -> Any:
        captured_charts.append((fig, kwargs.get("alt")))
        return orig_plotly(fig, *args, **kwargs)

    with patch.object(st, "plotly_chart", side_effect=_spy_plotly):
        at = AppTest.from_file(APP_PATH, default_timeout=45.0)
        at.session_state["app_language"] = lang
        at.session_state["app_operating_mode"] = "custom"
        at.session_state["_last_operating_mode"] = "custom"
        at.session_state["_active_tab_id"] = "analysis"
        at.session_state["custom_analysis_batch"] = [
            _batch_item("Cell_S01_short.csv", rep1, "a"),
            _batch_item("Cell_S02_stable.csv", rep2, "b"),
        ]
        at.session_state["custom_analysis_report"] = rep1
        at.session_state["tab4_active_batch_idx"] = 0
        at.run()
        assert not at.exception, f"Tab 4 multi-file render ({lang}) crashed: {at.exception}"

        # 1. Batch QA Summary + 1-click Batch Export buttons (.xlsx and .zip)
        assert len(at.dataframe) >= 1
        assert len(at.dataframe[0].value) == 2
        dl_buttons = {d.key: d for d in at.get("download_button") if d.key}
        assert "tab4_btn_batch_export_xlsx" in dl_buttons
        assert "tab4_btn_batch_export_zip" in dl_buttons
        assert dl_buttons["tab4_btn_batch_export_xlsx"].label == get_text("tab4_btn_batch_export_xlsx", lang=lang)
        assert dl_buttons["tab4_btn_batch_export_zip"].label == get_text("tab4_btn_batch_export_zip", lang=lang)

        # 2. Compare All Files panel renders with multiselect defaulting to all 2 files & localized overlay
        md_all = "\n".join(str(m.value) for m in at.markdown)
        assert get_text("tab4_compare_title", lang=lang) in md_all
        cmp_ms = at.multiselect(key="tab4_compare_files_multiselect")
        assert cmp_ms.label == get_text("tab4_compare_files_label", lang=lang)
        assert list(cmp_ms.value) == [0, 1]

        symm_mode_sc = at.segmented_control(key="tab4_compare_symm_mode")
        assert symm_mode_sc.label == get_text("tab4_compare_symm_mode_label", lang=lang)
        assert symm_mode_sc.value == "overpotential"

        expected_cmp_alt = get_text(
            "alt_tab4_compare_chart",
            lang=lang,
            technique=get_text("technique_symmetric", lang=lang),
            count=2,
        )
        assert any(alt == expected_cmp_alt for _, alt in captured_charts)
        assert any(
            get_text("fig_cmp_symm_title", lang=lang) in str(getattr(fig.layout.title, "text", ""))
            for fig, _ in captured_charts
        )

        # Switch symmetric comparison view to voltage profile vs time
        captured_charts.clear()
        at.segmented_control(key="tab4_compare_symm_mode").set_value("voltage_envelope").run()
        assert not at.exception
        assert any(
            get_text("fig_cmp_symm_voltage_title", lang=lang) in str(getattr(fig.layout.title, "text", ""))
            for fig, _ in captured_charts
        )

        # Narrow multiselect to 1 file -> renders hint; clear to 0 -> renders info prompt
        at.multiselect(key="tab4_compare_files_multiselect").set_value([0]).run()
        assert not at.exception
        assert any(get_text("tab4_compare_min_two_hint", lang=lang) in str(c.value) for c in at.caption)

        at.multiselect(key="tab4_compare_files_multiselect").set_value([]).run()
        assert not at.exception
        assert any(get_text("tab4_compare_select_files_prompt", lang=lang) in str(i.value) for i in at.info)

        # 3. 1-click per-file pills replace old dropdown and switch single-file inspection + BO Tell
        assert all(sb.key != "tab4_active_batch_file_select" for sb in at.selectbox)
        file_pills = at.pills(key="tab4_active_batch_file_select")
        assert file_pills.label == get_text("tab4_inspect_analyzed_file_label", lang=lang)
        assert file_pills.value == 0
        assert at.session_state["tab4_tell_sample_id"] == "S01"

        file_pills.set_value(1).run()
        assert not at.exception
        assert at.session_state["tab4_active_batch_idx"] == 1
        assert at.pills(key="tab4_active_batch_file_select").value == 1
        assert at.session_state["tab4_tell_sample_id"] == "S02"
        md_after_switch = "\n".join(str(m.value) for m in at.markdown)
        assert "Cell_S02_stable.csv" in md_after_switch


@pytest.mark.ui
def test_tab4_multifile_mixed_techniques_selector_full_cell_modes_and_eis_pill():
    rep_s1 = _make_symmetric_report(sample_id="S01", file_source="S01.csv", overpotential_mv=32.0)
    rep_s2 = _make_symmetric_report(sample_id="S02", file_source="S02.csv", overpotential_mv=45.0)
    rep_fc1 = _make_full_cell_report(sample_id="FC01", file_source="FC01.csv", init_cap=210.0, fade_per_cycle=2.0)
    rep_fc2 = _make_full_cell_report(sample_id="FC02", file_source="FC02.csv", init_cap=195.0, fade_per_cycle=6.0)
    rep_eis = _make_eis_report(sample_id="EIS01", file_source="EIS01.mpt")

    captured_charts: List[Any] = []
    orig_plotly = st.plotly_chart

    def _spy_plotly(fig: Any, *args: Any, **kwargs: Any) -> Any:
        captured_charts.append(fig)
        return orig_plotly(fig, *args, **kwargs)

    with patch.object(st, "plotly_chart", side_effect=_spy_plotly):
        at = AppTest.from_file(APP_PATH, default_timeout=45.0)
        at.session_state["app_language"] = "en"
        at.session_state["app_operating_mode"] = "custom"
        at.session_state["_last_operating_mode"] = "custom"
        at.session_state["_active_tab_id"] = "analysis"
        at.session_state["custom_analysis_batch"] = [
            _batch_item("S01.csv", rep_s1, "1"),
            _batch_item("S02.csv", rep_s2, "2"),
            _batch_item("FC01.csv", rep_fc1, "3"),
            _batch_item("FC02.csv", rep_fc2, "4"),
            _batch_item("EIS01.mpt", rep_eis, "5"),
            _batch_item("bad.csv", None, "6", error="unreadable"),
        ]
        at.session_state["custom_analysis_report"] = rep_s1
        at.session_state["tab4_active_batch_idx"] = 0
        at.run()
        assert not at.exception

        # Batch QA table lists all 6 files (including EIS & parse error)
        assert len(at.dataframe[0].value) == 6

        # Technique selector appears with the 2 comparable non-EIS groups
        tech_sc = at.segmented_control(key="tab4_compare_technique_select")
        assert tech_sc.value == "galvanostatic_symmetric"
        assert len(tech_sc.options) == 2

        # Switch comparison to full-cell -> multiselect auto-switches to [2, 3] & shows full-cell mode toggle
        captured_charts.clear()
        tech_sc.set_value("galvanostatic_full_cell").run()
        assert not at.exception
        assert list(at.multiselect(key="tab4_compare_files_multiselect").value) == [2, 3]
        fc_mode_sc = at.segmented_control(key="tab4_compare_fc_mode")
        assert fc_mode_sc.value == "both"

        # Switch full-cell comparison mode to retention -> renders retention overlay with 80% EoL reference line
        captured_charts.clear()
        fc_mode_sc.set_value("retention").run()
        assert not at.exception
        ret_figs = [
            f for f in captured_charts
            if get_text("fig_cmp_fc_ret_title", lang="en") in str(getattr(f.layout.title, "text", ""))
        ]
        assert len(ret_figs) == 1
        assert len(ret_figs[0].layout.shapes) >= 1

        # Clicking the unsupported EIS pill shows EIS warning while keeping pills accessible for 1-click return
        at.pills(key="tab4_active_batch_file_select").set_value(4).run()
        assert not at.exception
        assert any(get_text("tab4_eis_unsupported_title", lang="en") in str(w.title or "") for w in at.warning)
        assert at.pills(key="tab4_active_batch_file_select").value == 4

        at.pills(key="tab4_active_batch_file_select").set_value(2).run()
        assert not at.exception
        assert at.session_state["tab4_active_batch_idx"] == 2
        assert at.session_state["tab4_tell_sample_id"] == "FC01"


@pytest.mark.ui
def test_tab4_no_shared_technique_hint_and_sticky_pill_across_language_and_none():
    rep_s1 = _make_symmetric_report(sample_id="S01", file_source="S01.csv")
    rep_cv = _make_cv_report(sample_id="CV01", file_source="CV01.mpt")

    at = AppTest.from_file(APP_PATH, default_timeout=45.0)
    at.session_state["app_language"] = "en"
    at.session_state["app_operating_mode"] = "custom"
    at.session_state["_last_operating_mode"] = "custom"
    at.session_state["_active_tab_id"] = "analysis"
    at.session_state["custom_analysis_batch"] = [
        _batch_item("S01.csv", rep_s1, "1"),
        _batch_item("CV01.mpt", rep_cv, "2"),
    ]
    at.session_state["custom_analysis_report"] = rep_s1
    at.session_state["tab4_active_batch_idx"] = 0
    at.run()
    assert not at.exception

    # No >=2 files share a technique -> hint shown, comparison multiselect not rendered
    assert any(get_text("tab4_compare_no_shared_technique_hint", lang="en") in str(c.value) for c in at.caption)
    assert all(ms.key != "tab4_compare_files_multiselect" for ms in at.multiselect)

    # Switch to CV pill (index 1), then toggle language EN -> FR -> ZH: active pill stays sticky on 1
    at.pills(key="tab4_active_batch_file_select").set_value(1).run()
    assert not at.exception
    assert at.session_state["tab4_active_batch_idx"] == 1
    assert at.session_state["tab4_tell_sample_id"] == "CV01"

    for next_lang in ("fr", "zh"):
        at.session_state["app_language"] = next_lang
        at.run()
        assert not at.exception
        assert at.session_state["tab4_active_batch_idx"] == 1
        assert at.pills(key="tab4_active_batch_file_select").value == 1
        assert any(
            get_text("tab4_compare_no_shared_technique_hint", lang=next_lang) in str(c.value)
            for c in at.caption
        )

    # Forced None on pill widget key cleanly falls back to sticky tab4_active_batch_idx (1)
    at.session_state["tab4_active_batch_file_select"] = None
    at.run()
    assert not at.exception
    assert at.session_state["tab4_active_batch_idx"] == 1
    assert at.pills(key="tab4_active_batch_file_select").value == 1
