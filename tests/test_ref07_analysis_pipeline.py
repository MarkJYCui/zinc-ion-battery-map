"""Unit regression tests for REF-07 (Wave 3 non-plot analysis pipeline refactoring).

Covers:
- CQ3-03: Shared `analysis/parsers/tabular.py`, `base.py` facade over `schema_aliases`/`units_time`,
  single-pass `AsciiCyclerParser._probe_file()` caching, narrowed `ExcelCyclerParser.parse` fallback
  (no redundant zip re-parse on schema ValueError), dead `_select_best_sheet` removal, and epoch re-zeroing.
- CQ3-04: `analysis/techniques/galvanostatic/` package split, shared `compute_current_threshold`,
  `segment_polarity_half_cycles`, aligned `resolve_electrode_area`, `normalize_ce_series`, and
  `FullCellAnalyzer` summary/timeseries split.
- CQ3-05: CV/LSV decomposition, `ElectrochemicalNormalizer` summary
  unit hygiene (`specific_capacity_mah_g is None` when unnormalized without mass), and `MathEngine`
  unified `dQ/dV` + `segment_half_cycle_bounds`.
- CQ3-06: `AnalysisOptions` parity, Choice E1 EIS rejection/auto-detect guard in `analyzer_cli`, and full CLI
  flag alignment between `analysis/analyzer_cli.py` and `main.py run-analysis`.
- CQ3-07/CQ3-08: Shared waveform generator in `template_generators.py` (using `exports.openxml`) and
  collision-safe archiving in `CyclerWatchdog`.
"""

from __future__ import annotations

import builtins
import inspect
from pathlib import Path

import numpy as np
import openpyxl
import pytest

from analysis.analyzer_cli import (
    AnalysisOptions,
    parse_args as parse_analyzer_args,
    run_analysis,
)
from analysis.ingestion.watchdog import CyclerWatchdog
from analysis.parsers import (
    AsciiCyclerParser,
    ExcelCyclerParser,
    MprCyclerParser,
    parse_cycler_file,
)
from analysis.parsers import base as parser_base
from analysis.parsers.tabular import (
    TabularRowAccumulator,
    build_base_metadata,
    finalize_raw_data,
    resolve_header_schema,
    rezero_epoch_timestamps,
    scale_channel_value,
)
from analysis.parsers import template_generators
from analysis.processing.math_engine import MathEngine
from analysis.processing.normalizer import ElectrochemicalNormalizer
from analysis.techniques.galvanostatic import (
    AsymmetricCellAnalyzer,
    FullCellAnalyzer,
    SymmetricCellAnalyzer,
    compute_current_threshold,
    normalize_ce_series,
    resolve_electrode_area,
    segment_polarity_half_cycles,
)
import main as top_cli
from models import CyclerRawData, ElectrodeGeometry, NormalizedElectrochemicalData

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# CQ3-03: Shared tabular ingestion, base facade, single-pass ASCII probe & Excel fallback
# ---------------------------------------------------------------------------

def test_ref07_tabular_scaling_schema_and_epoch_rezero():
    assert scale_channel_value("current", 0.5, "a") == pytest.approx(500.0)
    assert scale_channel_value("current", 500.0, "ua") == pytest.approx(0.5)
    assert scale_channel_value("capacity", 0.002, "ah") == pytest.approx(2.0)
    assert scale_channel_value("capacity", 2000.0, "uah") == pytest.approx(2.0)
    assert scale_channel_value("voltage", 1250.0, "mv") == pytest.approx(1.25)
    assert scale_channel_value("frequency", 1.5, "khz") == pytest.approx(1500.0)
    assert scale_channel_value("frequency", 1.0, "mhz") == pytest.approx(1e6)
    assert scale_channel_value("z_real", 2.0, "kohm") == pytest.approx(2000.0)
    assert scale_channel_value("z_imag", 500.0, "mohm") == pytest.approx(0.5)
    assert scale_channel_value("time", 2.0, "min") == pytest.approx(120.0)

    rezeroed = rezero_epoch_timestamps([1_700_000_000.0, 1_700_000_060.0, 1_700_000_120.0])
    assert rezeroed == pytest.approx([0.0, 60.0, 120.0])
    assert rezero_epoch_timestamps([0.0, 10.0, 20.0]) == [0.0, 10.0, 20.0]

    schema = resolve_header_schema(["Time", "Voltage", "Current"], ["min", "mV", "A"], header_idx=0)
    assert schema is not None
    assert schema.next_is_unit is True
    assert schema.data_start_idx == 2
    acc = TabularRowAccumulator(schema)
    acc.add_row(["0", "1200", "0.002"])
    acc.add_row(["1", "1250", "-0.002"])
    raw = finalize_raw_data(acc, metadata=build_base_metadata(schema, "unit_test.csv"), error_label="unit_test.csv")
    assert raw.time_s == pytest.approx([0.0, 60.0])
    assert raw.voltage_v == pytest.approx([1.2, 1.25])
    assert raw.current_ma == pytest.approx([2.0, -2.0])


def test_ref07_base_facade_preserves_exports():
    for name in (
        "BaseCyclerParser",
        "CHANNEL_ALIASES",
        "COMMON_DATETIME_FORMATS",
        "clean_header_str",
        "clean_numeric_cell",
        "detect_channel_unit",
        "detect_delimiter",
        "excel_serial_to_seconds",
        "infer_datetime_format",
        "is_calendar_datetime_str",
        "is_date_time_header",
        "is_specific_capacity_unit",
        "is_unit_row",
        "is_z_imag_negated_header",
        "match_canonical_channel",
        "parse_duration_to_seconds",
        "resolve_best_column_mapping",
        "split_generic_capacity_by_polarity",
        "strip_channel_prefix",
    ):
        assert hasattr(parser_base, name), f"Missing parser_base export: {name}"


def test_ref07_ascii_single_pass_probe_caches_across_can_parse_and_parse(tmp_path, monkeypatch):
    csv_file = tmp_path / "small_cycler.csv"
    csv_file.write_text(
        "Time(s),Voltage(V),Current(mA)\n"
        "0,0.035,1.0\n"
        "60,-0.035,-1.0\n"
        "120,0.035,1.0\n",
        encoding="utf-8",
    )

    parser = AsciiCyclerParser()
    open_calls = 0
    real_open = builtins.open

    def _counting_open(file, *args, **kwargs):
        nonlocal open_calls
        if Path(file).resolve() == csv_file.resolve():
            open_calls += 1
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _counting_open)
    assert parser.can_parse(csv_file) is True
    raw = parser.parse(csv_file)
    assert len(raw.time_s) == 3
    # Entire small file fits in the single preamble probe -> 1 file open across can_parse + parse!
    assert open_calls == 1


def test_ref07_excel_schema_error_does_not_reparse_with_builtin_zip(tmp_path, monkeypatch):
    bad_xlsx = tmp_path / "metadata_only.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Operator", "Notes"])
    ws.append(["Alice", "No electrochemical columns here"])
    wb.save(bad_xlsx)
    wb.close()

    parser = ExcelCyclerParser()
    assert not hasattr(parser, "_select_best_sheet")
    assert hasattr(parser, "_parse_with_builtin_zip")

    zip_calls = 0
    orig_zip = parser._parse_with_builtin_zip

    def _spy_zip(path: Path):
        nonlocal zip_calls
        zip_calls += 1
        return orig_zip(path)

    monkeypatch.setattr(parser, "_parse_with_builtin_zip", _spy_zip)
    with pytest.raises(ValueError, match="tabular cycler columns"):
        parser.parse(bad_xlsx)
    assert zip_calls == 0


def test_ref07_mpr_private_build_contract_and_epoch_rezero():
    decoded = {
        "time/s": np.array([1_700_000_000.0, 1_700_000_030.0, 1_700_000_060.0]),
        "Ewe/V": np.array([0.03, -0.03, 0.03]),
        "I/mA": np.array([1.0, -1.0, 1.0]),
    }
    raw = MprCyclerParser()._build_from_decoded_dict(decoded, "epoch.mpr", ["VMP data"])
    assert raw.time_s == pytest.approx([0.0, 30.0, 60.0])


# ---------------------------------------------------------------------------
# CQ3-07 / CQ3-08: Template generators & collision-safe Watchdog archiving
# ---------------------------------------------------------------------------

def test_ref07_template_generators_shared_waveform_and_no_export_engine_coupling(tmp_path):
    src = inspect.getsource(template_generators)
    assert "from exports.openxml import make_multi_sheet_xlsx" in src
    assert "export_engine" not in src

    mpt = tmp_path / "ref.mpt"
    csv = tmp_path / "ref.csv"
    xlsx = tmp_path / "ref.xlsx"
    mpt.write_bytes(template_generators.generate_template_biologic_mpt(duration_hours=4.0))
    csv.write_bytes(template_generators.generate_template_landt_csv(duration_hours=4.0))
    xlsx.write_bytes(template_generators.generate_template_arbin_xlsx(duration_hours=4.0))

    raw_mpt = parse_cycler_file(mpt)
    raw_csv = parse_cycler_file(csv)
    raw_xlsx = parse_cycler_file(xlsx)
    assert len(raw_mpt.time_s) == len(raw_csv.time_s) == len(raw_xlsx.time_s) == 240
    assert raw_mpt.voltage_v[:10] == pytest.approx(raw_csv.voltage_v[:10], abs=1e-5)
    assert raw_csv.voltage_v[:10] == pytest.approx(raw_xlsx.voltage_v[:10], abs=1e-5)


def test_ref07_watchdog_prevents_archive_overwrite_on_colliding_filenames(tmp_path):
    inbox = tmp_path / "inbox"
    archive = tmp_path / "archived"
    wd = CyclerWatchdog(watch_dir=inbox, processed_dir=archive, stabilization_wait_s=0.0)

    first = inbox / "cell_01.csv"
    first.write_text("Time(s),Voltage(V),Current(mA)\n0,0.03,1.0\n", encoding="utf-8")
    wd.process_file(first)

    # Simulate a second run delivering a new file with the exact same name
    second = inbox / "cell_01.csv"
    second.write_text("Time(s),Voltage(V),Current(mA)\n0,0.05,2.0\n", encoding="utf-8")
    wd.process_file(second)

    archived_first = archive / "cell_01.csv"
    archived_second = archive / "cell_01_1.csv"
    assert archived_first.is_file()
    assert archived_second.is_file()
    assert "0.03,1.0" in archived_first.read_text(encoding="utf-8")
    assert "0.05,2.0" in archived_second.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# CQ3-04: Galvanostatic package split & shared helpers
# ---------------------------------------------------------------------------

def test_ref07_galvanostatic_shared_helpers_and_aligned_area_validation():
    i_arr = np.array([0.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 0.0])
    thresh = compute_current_threshold(i_arr)
    assert thresh == pytest.approx(0.005)
    assert compute_current_threshold(np.array([0.02, -0.02])) == pytest.approx(0.001)

    hcs = segment_polarity_half_cycles(i_arr, thresh)
    assert hcs == [(1, 1, 4), (-1, 4, 7)]

    ces, anom = normalize_ce_series([0.985, 1.02, None, float("nan")], cycle_numbers=[1, 2, 3, 4])
    assert ces == [98.5, 102.0, None, None]
    assert anom == [2]

    # Both AsymmetricCellAnalyzer and FullCellAnalyzer share strict area_cm2 validation
    bad_area_data = NormalizedElectrochemicalData(
        time_s=[0.0, 60.0],
        display_time=[0.0, 1.0],
        time_unit="min",
        voltage_v=[0.5, 1.0],
        current_ma=[1.0, -1.0],
        current_density_ma_cm2=[1.0, -1.0],
        capacity_mah=[0.0, 0.1],
        areal_capacity_mah_cm2=[0.0, 0.1],
        metadata={"area_cm2": -2.0},
    )
    with pytest.raises(ValueError, match="area_cm2 must be positive"):
        resolve_electrode_area(bad_area_data)
    with pytest.raises(ValueError, match="area_cm2 must be positive"):
        AsymmetricCellAnalyzer().analyze(bad_area_data)
    with pytest.raises(ValueError, match="area_cm2 must be positive"):
        FullCellAnalyzer().analyze(bad_area_data)

    # Package exports all three analyzer classes cleanly
    assert SymmetricCellAnalyzer is not None
    assert AsymmetricCellAnalyzer is not None
    assert FullCellAnalyzer is not None


# ---------------------------------------------------------------------------
# CQ3-05: Normalizer summary hygiene, MathEngine dQ/dV
# ---------------------------------------------------------------------------


def test_ref07_normalizer_summary_without_mass_does_not_mislabel_specific_capacity():
    raw_summary = CyclerRawData(
        time_s=[0.0, 3600.0, 7200.0],
        voltage_v=[1.2, 1.2, 1.2],
        current_ma=[1.0, 1.0, 1.0],
        cycle_number=[1, 2, 3],
        capacity_discharge_mah=[0.50, 0.48, 0.46],
        metadata={"is_cycle_summary": True, "capacity_is_specific": False},
    )
    norm = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0, active_mass_mg=None)).process(
        raw_summary, auto_trim_rest=False
    )
    assert norm.specific_capacity_mah_g is None
    assert norm.capacity_mah == pytest.approx([0.50, 0.48, 0.46])

    fc = FullCellAnalyzer().analyze(norm)
    assert fc.capacity_unit == "mAh"
    assert fc.initial_discharge_capacity_mah_g == pytest.approx(0.50)
    assert fc.final_discharge_capacity_mah_g == pytest.approx(0.46)


def test_ref07_math_engine_half_cycle_bounds_and_unified_dq_dv():
    pol, bounds = MathEngine.segment_half_cycle_bounds(
        current_ma=[1.0, 1.0, 1.0, -1.0, -1.0, -1.0],
        cycle_number=[1, 1, 1, 1, 1, 1],
    )
    assert pol.tolist() == [1, 1, 1, -1, -1, -1]
    assert bounds == [0, 3, 6]

    v = np.linspace(0.8, 1.6, 25).tolist()
    q = np.linspace(0.0, 100.0, 25).tolist()
    dq_ma = MathEngine.compute_dq_dv(v, q, window_size=5, filter_type="moving_average")
    dq_sg = MathEngine.compute_dq_dv(v, q, window_length=7, filter_type="savgol")
    assert len(dq_ma) == len(v)
    assert len(dq_sg) == len(v)
    assert np.median(dq_ma[5:-5]) == pytest.approx(125.0, rel=0.05)
    assert np.median(dq_sg[5:-5]) == pytest.approx(125.0, rel=0.05)


# ---------------------------------------------------------------------------
# CQ3-06: AnalysisOptions parity, Choice E1 EIS guard, & CLI flag alignment
# ---------------------------------------------------------------------------

def test_ref07_analysis_options_parity_and_cli_flag_alignment(tmp_path):
    csv_file = tmp_path / "symm_opts.csv"
    csv_file.write_bytes(template_generators.generate_template_landt_csv(duration_hours=6.0))

    rep_kwargs = run_analysis(
        csv_file,
        technique_str="galvanostatic_symmetric",
        area_cm2=1.5,
        max_time_hours=4.0,
        no_html=True,
        sample_id="OPT-CELL",
    )
    rep_opts = run_analysis(
        csv_file,
        options=AnalysisOptions(
            technique_str="galvanostatic_symmetric",
            area_cm2=1.5,
            max_time_hours=4.0,
            no_html=True,
            sample_id="OPT-CELL",
        ),
    )
    assert rep_opts.sample_id == rep_kwargs.sample_id == "OPT-CELL"
    assert rep_opts.geometry.area_cm2 == pytest.approx(1.5)
    assert rep_opts.summary_metrics == rep_kwargs.summary_metrics

    # Verify CLI flag alignment between `analysis/analyzer_cli.py` and `main.py run-analysis`
    shared_flags = [
        "--file", str(csv_file),
        "--technique", "galvanostatic_full_cell",
        "--area-cm2", "2.0",
        "--active-mass-mg", "3.5",
        "--drop-rest-min", "5.0",
        "--max-time-hours", "40.0",
        "--max-cycles", "15",
        "--time-window", "1.0", "20.0",
        "--trim-post-failure",
        "--polarization-cutoff-v", "0.5",
        "--short-circuit-threshold-mv", "10.0",
        "--plating-polarity", "1",
        "--output-dir", str(tmp_path / "out"),
        "--output-json", str(tmp_path / "out" / "rep.json"),
        "--output-html", str(tmp_path / "out" / "rep.html"),
        "--no-html",
        "--json",
    ]
    parsed_sub = parse_analyzer_args(shared_flags)
    parsed_top = top_cli.build_parser().parse_args(["run-analysis", *shared_flags])

    for attr in (
        "file",
        "technique",
        "area_cm2",
        "active_mass_mg",
        "drop_rest_min",
        "max_time_hours",
        "max_cycles",
        "time_window",
        "trim_post_failure",
        "polarization_cutoff_v",
        "short_circuit_threshold_mv",
        "plating_polarity",
        "output_dir",
        "output_json",
        "output_html",
        "no_html",
        "json",
    ):
        assert getattr(parsed_sub, attr) == getattr(parsed_top, attr), f"CLI drift on flag '{attr}'"

    # Both CLIs accept --watch-dir as mutually exclusive alternative to --file
    watch_sub = parse_analyzer_args(["--watch-dir", str(tmp_path)])
    watch_top = top_cli.build_parser().parse_args(["run-analysis", "--watch-dir", str(tmp_path)])
    assert watch_sub.watch_dir == watch_top.watch_dir == str(tmp_path)


def test_ref07_analyzer_cli_rejects_explicit_eis_and_keeps_auto_detect_guard(tmp_path):
    import importlib
    from models import ElectrochemicalTechnique

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("analysis.techniques.eis")

    eis_csv = tmp_path / "sample_eis.csv"
    freqs = np.logspace(5, 0, 20)
    omega = 2.0 * np.pi * freqs
    z = 4.0 + 18.0 / (1.0 + 1.0j * omega * 1e-5 * 18.0)
    lines = ["freq/Hz,Re(Z)/Ohm,-Im(Z)/Ohm\n"] + [
        f"{f:.4f},{np.real(zv):.4f},{-np.imag(zv):.4f}\n" for f, zv in zip(freqs, z)
    ]
    eis_csv.write_text("".join(lines), encoding="utf-8")

    with pytest.raises(ValueError, match=r"ZView.*RelaxIS"):
        run_analysis(eis_csv, technique_str="eis", no_html=True)

    with pytest.raises(SystemExit):
        parse_analyzer_args(["--file", str(eis_csv), "--technique", "eis"])
    with pytest.raises(SystemExit):
        top_cli.build_parser().parse_args(["run-analysis", "--file", str(eis_csv), "--technique", "eis"])

    report = run_analysis(eis_csv, technique_str="auto", no_html=False)
    assert report.technique == ElectrochemicalTechnique.EIS
    assert report.summary_metrics == {}
    assert report.visualization_html_path is None


def test_fix06_d3_08_run_analysis_configurable_thresholds_and_plating_polarity(tmp_path, capsys):
    """D3-08: run_analysis(), AnalysisOptions, MAPOrchestrator, and main.py honor threshold & polarity kwargs."""
    import json
    from map_orchestrator import MAPOrchestrator

    # 1. Symmetric trace rising from 0.15 V to 0.60 V (4x growth -> below 5x runaway & 1.0 V default cutoff)
    lines_pass = ["time/s,Ewe/V,I/mA\n"]
    t_s = 0.0
    for cyc, amp_v in enumerate((0.15, 0.16, 0.60, 0.62)):
        for pol in (1.0, -1.0):
            for _ in range(15):
                lines_pass.append(f"{t_s:.1f},{pol * amp_v:.4f},{pol * 2.0:.3f}\n")
                t_s += 120.0
    pass_csv = tmp_path / "symm_06v_passivation.csv"
    pass_csv.write_text("".join(lines_pass), encoding="utf-8")

    rep_default_cut = run_analysis(pass_csv, technique_str="galvanostatic_symmetric", no_html=True)
    assert rep_default_cut.symmetric_cell is not None
    assert rep_default_cut.symmetric_cell.failure_mode == "none"

    rep_05v_cut = run_analysis(
        pass_csv,
        technique_str="galvanostatic_symmetric",
        no_html=True,
        polarization_cutoff_v=0.5,
    )
    assert rep_05v_cut.symmetric_cell is not None
    assert rep_05v_cut.symmetric_cell.failure_mode == "polarization_cut_off"

    # 2. Symmetric trace with 8 mV plateau: healthy at default 5 mV, dendritic_short at 10 mV override
    lines_lowv = ["time/s,Ewe/V,I/mA\n"]
    t_s = 0.0
    for _ in range(4):
        for pol in (1.0, -1.0):
            for _ in range(15):
                lines_lowv.append(f"{t_s:.1f},{pol * 0.008:.5f},{pol * 2.0:.3f}\n")
                t_s += 120.0
    lowv_csv = tmp_path / "symm_8mv.csv"
    lowv_csv.write_text("".join(lines_lowv), encoding="utf-8")

    rep_5mv = run_analysis(lowv_csv, technique_str="galvanostatic_symmetric", no_html=True)
    assert rep_5mv.symmetric_cell is not None
    assert rep_5mv.symmetric_cell.short_circuit_detected is False
    assert rep_5mv.symmetric_cell.failure_mode == "none"

    rep_10mv = run_analysis(
        lowv_csv,
        technique_str="galvanostatic_symmetric",
        no_html=True,
        short_circuit_threshold_mv=10.0,
    )
    assert rep_10mv.symmetric_cell is not None
    assert rep_10mv.symmetric_cell.short_circuit_detected is True
    assert rep_10mv.symmetric_cell.failure_mode == "dendritic_short"

    # 3. Asymmetric inverted-lead trace (plating_polarity=+1, NOP=40 mV, CE=95%)
    lines_asym = ["time/s,Ewe/V,I/mA\n"]
    t_s = 0.0
    for _ in range(3):
        # Positive-current plating: +0.080 V dip -> +0.040 V growth plateau (1.0 h)
        for k in range(20):
            v = 0.080 if k < 4 else 0.040
            lines_asym.append(f"{t_s:.1f},{v:.4f},1.000\n")
            t_s += 180.0
        # Negative-current stripping: -0.040 V -> -0.500 V cutoff (0.95 h)
        dt_strip = (0.95 * 3600.0) / 20.0
        for k in range(20):
            v = -0.040 if k < 16 else (-0.080 - 0.14 * (k - 16))
            lines_asym.append(f"{t_s:.1f},{v:.4f},-1.000\n")
            t_s += dt_strip
    asym_csv = tmp_path / "asym_inverted.csv"
    asym_csv.write_text("".join(lines_asym), encoding="utf-8")

    rep_inv_kw = run_analysis(
        asym_csv,
        technique_str="galvanostatic_asymmetric",
        area_cm2=1.0,
        no_html=True,
        plating_polarity=1,
    )
    assert rep_inv_kw.asymmetric_cell is not None
    assert rep_inv_kw.asymmetric_cell.mean_nucleation_overpotential_mv == pytest.approx(40.0, abs=1.5)
    assert rep_inv_kw.asymmetric_cell.average_ce_percent == pytest.approx(95.0, abs=2.5)

    rep_inv_opts = run_analysis(
        asym_csv,
        options=AnalysisOptions(
            technique_str="galvanostatic_asymmetric",
            area_cm2=1.0,
            no_html=True,
            plating_polarity=1,
        ),
    )
    assert rep_inv_opts.asymmetric_cell is not None
    assert rep_inv_opts.asymmetric_cell.mean_nucleation_overpotential_mv == pytest.approx(40.0, abs=1.5)

    rep_orch = MAPOrchestrator(output_dir=tmp_path).run_analysis(
        asym_csv,
        technique="galvanostatic_asymmetric",
        area_cm2=1.0,
        no_html=True,
        plating_polarity=1,
    )
    assert rep_orch.asymmetric_cell is not None
    assert rep_orch.asymmetric_cell.mean_nucleation_overpotential_mv == pytest.approx(40.0, abs=1.5)

    rc = top_cli.main([
        "run-analysis",
        "--file", str(asym_csv),
        "--technique", "galvanostatic_asymmetric",
        "--area-cm2", "1.0",
        "--plating-polarity", "1",
        "--no-html",
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["asymmetric_cell"]["mean_nucleation_overpotential_mv"] == pytest.approx(40.0, abs=1.5)

    # 4. Invalid kwargs rejected cleanly
    with pytest.raises(ValueError, match="polarization_cutoff_v"):
        run_analysis(pass_csv, no_html=True, polarization_cutoff_v=0.0)
    with pytest.raises(ValueError, match="short_circuit_threshold_mv"):
        run_analysis(pass_csv, no_html=True, short_circuit_threshold_mv=-1.0)
    with pytest.raises(ValueError, match="plating_polarity"):
        run_analysis(asym_csv, no_html=True, plating_polarity=0)
    with pytest.raises(ValueError, match="plating_polarity"):
        run_analysis(asym_csv, no_html=True, plating_polarity=True)
