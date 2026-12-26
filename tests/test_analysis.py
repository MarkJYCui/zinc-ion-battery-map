"""
Unit and Integration Tests for Phase 3: Electrochemical Analysis & Ingestion Engine.
Covers:
1. Parsers (ASCII BioLogic/Landt/Arbin, Excel, MPR binary, format detection).
2. Processing (TimeScaler, RestDetector, MathEngine, ElectrochemicalNormalizer).
3. Electrochemical Techniques (CV, LSV, Asymmetric Half-Cell, Full Cell; plus Auto-Detect EIS guard).
4. Adaptive Failure-Aware Cycling Windowing & Dual-Tier Metric Aggregation (Symmetric Cells).
5. Interactive Dual-Range Visualization (Approach C in Plotly Dashboard: range slider, buttons, failure line).
6. Manual Windowing & CLI Overrides (--max-time-hours, --max-cycles, --time-window, --trim-post-failure).
7. Automated Watchdog Ingestion Pipeline.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from models import (
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    CyclerRawData,
    NormalizedElectrochemicalData,
    SymmetricCellAnalysis,
    AsymmetricHalfCellAnalysis,
    FullCellAnalysis,
    LSVAnalysis,
    CVAnalysis,
    ElectrochemicalAnalysisReport,
    SymmetricCellCycleMetric,
)
from analysis.parsers import (
    AsciiCyclerParser,
    ExcelCyclerParser,
    MprCyclerParser,
    parse_cycler_file,
)
from analysis.processing.time_scaler import TimeScaler
from analysis.processing.rest_detector import RestDetector
from analysis.processing.math_engine import MathEngine
from analysis.processing.normalizer import ElectrochemicalNormalizer
from analysis.techniques.galvanostatic import (
    SymmetricCellAnalyzer,
    AsymmetricCellAnalyzer,
    FullCellAnalyzer,
)
from analysis.techniques.lsv import LSVAnalyzer
from analysis.techniques.cv import CVAnalyzer
from analysis.visualization.plot_engine import ElectrochemicalPlotEngine
from analysis.analyzer_cli import (
    detect_technique,
    truncate_normalized_data,
    run_analysis,
    parse_args,
)
from analysis.ingestion.watchdog import CyclerWatchdog
from export_engine import (
    generate_electrochemical_dataset_csv,
    generate_electrochemical_dataset_xlsx,
)

pytestmark = pytest.mark.unit


# ==============================================================================
# Fixtures & Synthetic Data Generators
# ==============================================================================

@pytest.fixture
def disc_geometry():
    """Standard 12 mm diameter electrode disc (area ~ 1.131 cm²)."""
    return ElectrodeGeometry(area_cm2=1.13097, active_mass_mg=2.5)


def create_synthetic_symmetric_cell_data(
    duration_hours: float = 100.0,
    short_at_hour: float | None = 60.0,
    point_interval_s: float = 60.0,
) -> NormalizedElectrochemicalData:
    """
    Generates synthetic Zn||Zn symmetric cell data.
    If short_at_hour is provided, healthy +/-35 mV plateaus transition to near 0 mV short-circuit flatline.
    """
    total_seconds = int(duration_hours * 3600)
    times = np.arange(0, total_seconds, point_interval_s, dtype=float)

    # 1 hour strip (+1 mA), 1 hour plate (-1 mA)
    half_period_s = 3600.0
    period_s = 7200.0
    phase = (times % period_s) < half_period_s

    current = np.where(phase, 1.0, -1.0)
    voltage = np.where(phase, 0.035, -0.035)

    if short_at_hour is not None:
        short_s = short_at_hour * 3600.0
        short_mask = times >= short_s
        voltage[short_mask] = 0.001 * np.where(phase[short_mask], 1.0, -1.0)

    areal_cap = (np.abs(current) * times / 3600.0) / 1.13097
    cycle_num = (times // period_s).astype(int) + 1

    return NormalizedElectrochemicalData(
        time_s=times.tolist(),
        voltage_v=voltage.tolist(),
        current_ma=current.tolist(),
        current_density_ma_cm2=(current / 1.13097).tolist(),
        capacity_mah=(areal_cap * 1.13097).tolist(),
        areal_capacity_mah_cm2=areal_cap.tolist(),
        cycle_number=cycle_num.tolist(),
        display_time=(times / 3600.0).tolist(),
        time_unit="h",
    )


# ==============================================================================
# 1. Parsers Tests
# ==============================================================================

def test_ascii_parser_biologic_mpt(tmp_path):
    mpt_content = """BT-Lab ASCII FILE
Device : VMP3
Nb header lines : 4
time/s\tEcell/V\t<I>/mA\tcycle number
0.0\t-0.035\t-1.0\t1
60.0\t-0.035\t-1.0\t1
120.0\t0.035\t1.0\t1
180.0\t0.035\t1.0\t1
"""
    mpt_file = tmp_path / "test_symmetric.mpt"
    mpt_file.write_text(mpt_content)

    parser = AsciiCyclerParser()
    assert parser.can_parse(mpt_file) is True
    data = parser.parse(mpt_file)

    assert len(data.time_s) == 4
    assert data.time_s[1] == 60.0
    assert data.voltage_v[0] == -0.035
    assert data.current_ma[2] == 1.0
    assert data.cycle_number == [1, 1, 1, 1]


def test_ascii_parser_csv_landt(tmp_path):
    csv_content = """Time(s),Voltage(V),Current(mA),Capacity(mAh)
0.0,1.2,10.0,0.0
10.0,1.25,10.0,0.027
20.0,1.3,10.0,0.055
"""
    csv_file = tmp_path / "landt_export.csv"
    csv_file.write_text(csv_content)

    data = parse_cycler_file(csv_file)
    assert len(data.voltage_v) == 3
    assert data.current_ma[0] == 10.0


def test_ascii_parser_arbin_unit_scaling(tmp_path):
    """Verifies that Arbin files with Current in Amperes and Capacity in Ah scale to mA and mAh."""
    arbin_csv = """Test_Time(s),Voltage(V),Current(A),Charge_Capacity(Ah),Discharge_Capacity(Ah)
0.0,1.20,0.005,0.0,0.0
60.0,1.25,0.005,0.0000833,0.0
120.0,1.30,-0.005,0.0000833,0.0000833
"""
    file_path = tmp_path / "arbin_export.csv"
    file_path.write_text(arbin_csv)

    data = parse_cycler_file(file_path)
    assert len(data.time_s) == 3
    # 0.005 A -> 5.0 mA
    assert data.current_ma[0] == pytest.approx(5.0, abs=0.01)
    assert data.current_ma[2] == pytest.approx(-5.0, abs=0.01)
    # 0.0000833 Ah -> 0.0833 mAh
    assert data.capacity_charge_mah is not None
    assert data.capacity_charge_mah[1] == pytest.approx(0.0833, abs=0.01)


def test_ascii_parser_neware_format(tmp_path):
    """Verifies that Neware cycler files with Step_Index and Cycle_Index parse cleanly."""
    neware_csv = """Time(s),Step_Index,Cycle_Index,Current(mA),Voltage(V),Capacity(mAh)
0.0,1,1,1.13,1.35,0.0
60.0,1,1,1.13,1.36,0.0188
120.0,2,1,-1.13,1.25,0.0376
180.0,3,2,1.13,1.37,0.0564
"""
    file_path = tmp_path / "neware_export.csv"
    file_path.write_text(neware_csv)

    data = parse_cycler_file(file_path)
    assert len(data.time_s) == 4
    assert data.step_index == [1, 1, 2, 3]
    assert data.cycle_number == [1, 1, 1, 2]
    assert data.current_ma[0] == pytest.approx(1.13)


def test_mpr_parser_biologic_binary(tmp_path):
    """Verifies that BioLogic binary .mpr files decode accurately with channel mappings."""
    import struct
    header = b'BIO-LOGIC FILE VMP3\x00\x00\x00'
    vmp_tag = b'VMP data\x00\x00'
    num_rows = 3
    num_cols = 4
    col_ids = bytes([4, 6, 7, 8])  # 4: time/s, 6: Ewe/V, 7: I/mA, 8: cycle
    row_data = (
        struct.pack('<ffff', 0.0, 1.20, 10.0, 1.0)
        + struct.pack('<ffff', 60.0, 1.25, 10.0, 1.0)
        + struct.pack('<ffff', 120.0, 1.30, 10.0, 1.0)
    )
    content = header + vmp_tag + struct.pack('<IB', num_rows, num_cols) + col_ids + row_data

    mpr_file = tmp_path / "biologic_test.mpr"
    mpr_file.write_bytes(content)

    parser = MprCyclerParser()
    assert parser.can_parse(mpr_file) is True
    data = parser.parse(mpr_file)

    assert len(data.time_s) == 3
    assert data.time_s == [0.0, 60.0, 120.0]
    assert data.voltage_v[0] == pytest.approx(1.20, rel=1e-3)
    assert data.current_ma[0] == pytest.approx(10.0, rel=1e-3)
    assert data.cycle_number == [1, 1, 1]


def test_excel_parser_builtin_zip(tmp_path):
    """Verifies zero-dependency .xlsx workbook parsing via built-in zipfile and XML."""
    import zipfile

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Channel_1" sheetId="1" r:id="rId1"/></sheets>'
        '</workbook>'
    )
    sheet1 = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData>'
        '<row r="1">'
        '<c r="A1"><v>Time(s)</v></c>'
        '<c r="B1"><v>Voltage(V)</v></c>'
        '<c r="C1"><v>Current(mA)</v></c>'
        '</row>'
        '<row r="2">'
        '<c r="A2"><v>0.0</v></c>'
        '<c r="B2"><v>1.25</v></c>'
        '<c r="C2"><v>10.0</v></c>'
        '</row>'
        '<row r="3">'
        '<c r="A3"><v>60.0</v></c>'
        '<c r="B3"><v>1.30</v></c>'
        '<c r="C3"><v>10.0</v></c>'
        '</row>'
        '</sheetData>'
        '</worksheet>'
    )

    xlsx_file = tmp_path / "cycler_data.xlsx"
    with zipfile.ZipFile(xlsx_file, "w") as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1)

    parser = ExcelCyclerParser()
    assert parser.can_parse(xlsx_file) is True
    data = parser.parse(xlsx_file)

    assert len(data.time_s) == 2
    assert data.time_s == [0.0, 60.0]
    assert data.voltage_v == [1.25, 1.30]
    assert data.current_ma == [10.0, 10.0]


def test_parser_unsupported_extension(tmp_path):
    bad_file = tmp_path / "unsupported.xyz"
    bad_file.write_text("dummy")

    with pytest.raises(ValueError, match="Unsupported cycler file format"):
        parse_cycler_file(bad_file)


# ==============================================================================
# 2. Processing Pipeline Tests
# ==============================================================================

def test_time_scaler_conversions():
    scaler = TimeScaler()
    assert scaler.auto_scale(30.0)[1] == "s"
    assert scaler.auto_scale(120.0)[1] == "min"
    assert scaler.auto_scale(7200.0)[1] == "h"

    converted = scaler.scale_series([0, 3600, 7200], target_unit="h")
    assert converted == [0.0, 1.0, 2.0]


def test_rest_detector():
    detector = RestDetector()
    currents = [0.001, 0.002, 1.0, 1.0, 0.001]
    is_rest = detector.detect_rest_steps(currents, current_threshold_ma=0.01)
    assert is_rest == [True, True, False, False, True]


def test_rest_detector_trimming_and_zeroing():
    """
    Verifies that RestDetector accurately strips leading OCV rest steps,
    re-zeros time to t=0 at the first cycling step, and records trimmed duration.
    """
    times = [0.0, 600.0, 1200.0, 1800.0, 2400.0, 3000.0]
    volts = [1.4, 1.41, 1.41, 1.35, 1.34, 1.33]
    currs = [0.0, 0.001, 0.001, -1.13, -1.13, -1.13]
    raw = CyclerRawData(
        time_s=times,
        voltage_v=volts,
        current_ma=currs,
    )

    trimmed, trimmed_s = RestDetector.trim_initial_rest(raw, current_threshold_ma=0.005)
    assert trimmed_s == 1800.0
    assert len(trimmed.time_s) == 3
    assert trimmed.time_s[0] == 0.0
    assert trimmed.time_s[1] == 600.0
    assert trimmed.time_s[2] == 1200.0
    assert trimmed.current_ma[0] == -1.13
    assert trimmed.metadata["trimmed_rest_seconds"] == 1800.0
    assert trimmed.metadata["trimmed_points_count"] == 3


def test_rest_detector_no_rest_case():
    """Verifies that RestDetector leaves data unmodified when cell starts cycling immediately."""
    raw = CyclerRawData(
        time_s=[0.0, 60.0, 120.0],
        voltage_v=[0.035, 0.035, 0.035],
        current_ma=[1.13, 1.13, 1.13],
    )
    trimmed, trimmed_s = RestDetector.trim_initial_rest(raw, current_threshold_ma=0.005)
    assert trimmed_s == 0.0
    assert len(trimmed.time_s) == 3
    assert trimmed.time_s[0] == 0.0


def test_math_engine_plateau_and_derivatives():
    engine = MathEngine()
    vals = [1.0, 1.05, 1.0, 0.99, 1.02]
    med, std = engine.calculate_plateau_median_std(vals)
    assert round(med, 2) == 1.0
    assert std < 0.05

    v = [1.0, 1.1, 1.2, 1.3]
    q = [0.0, 0.1, 0.25, 0.3]
    dq_dv = engine.compute_dq_dv(v, q)
    assert len(dq_dv) == 4


def test_electrochemical_normalizer(disc_geometry):
    normalizer = ElectrochemicalNormalizer(geometry=disc_geometry)
    raw = CyclerRawData(
        time_s=[0.0, 3600.0],
        voltage_v=[1.0, 1.1],
        current_ma=[1.13097, 1.13097],
        capacity_charge_mah=[0.0, 1.13097],
        capacity_discharge_mah=[0.0, 0.0],
    )
    norm = normalizer.process(raw, auto_trim_rest=False)
    assert pytest.approx(norm.current_density_ma_cm2[0], rel=1e-3) == 1.0
    assert pytest.approx(norm.areal_capacity_mah_cm2[1], rel=1e-3) == 1.0
    assert norm.time_unit == "h"


# ==============================================================================
# 3. Techniques Analysis Tests (CV, LSV, EIS, Asymmetric, Full Cell)
# ==============================================================================

def test_cv_analyzer():
    # Duck-shaped cyclic voltammogram
    v = [-0.2, 0.0, 0.15, 0.3, 0.15, 0.0, -0.08, -0.2]
    i = [0.0, 1.0, 5.0, 0.0, -1.0, -3.0, -4.0, 0.0]
    data = NormalizedElectrochemicalData(
        time_s=list(range(len(v))),
        voltage_v=v,
        current_ma=i,
        current_density_ma_cm2=i,
        capacity_mah=[0.0] * len(v),
        areal_capacity_mah_cm2=[0.0] * len(v),
        display_time=list(range(len(v))),
        time_unit="h",
    )
    cv_res = CVAnalyzer().analyze(data)
    assert cv_res.anodic_peak_potential_epa_v == 0.15
    assert cv_res.cathodic_peak_potential_epc_v == -0.08
    assert cv_res.anodic_peak_current_ipa_ma == 5.0
    assert cv_res.cathodic_peak_current_ipc_ma == -4.0
    assert cv_res.peak_separation_delta_ep_mv == 230.0
    assert cv_res.nucleation_overpotential_mv is not None
    assert cv_res.nucleation_overpotential_mv > 0.0


def test_lsv_analyzer():
    v = np.linspace(-0.2, -1.4, 50).tolist()
    # Exponential cathodic current for HER
    j = (-0.01 * np.exp(np.linspace(0, 7, 50))).tolist()
    data = NormalizedElectrochemicalData(
        time_s=list(range(50)),
        voltage_v=v,
        current_ma=j,
        current_density_ma_cm2=j,
        capacity_mah=[0.0] * 50,
        areal_capacity_mah_cm2=[0.0] * 50,
        display_time=list(range(50)),
        time_unit="h",
    )
    lsv_res = LSVAnalyzer().analyze(data)
    assert lsv_res.her_onset_potential_v is not None
    assert lsv_res.corrosion_potential_ecorr_v is not None
    assert lsv_res.tafel_slope_cathodic_mv_per_dec is not None
    assert lsv_res.electrochemical_stability_window_v is None


def test_lsv_electrochemical_stability_window():
    """Verifies ESW extraction when LSV spans cathodic HER onset to anodic decomposition limit."""
    v = np.linspace(-1.0, 2.5, 70).tolist()
    j = []
    for pot in v:
        if pot < -0.4:
            j.append(float(-1.0 * np.exp(-3.0 * (pot + 0.4))))
        elif pot > 1.8:
            j.append(float(1.0 * np.exp(3.0 * (pot - 1.8))))
        else:
            j.append(float(0.001 * pot))
    data = NormalizedElectrochemicalData(
        time_s=list(range(70)),
        voltage_v=v,
        current_ma=j,
        current_density_ma_cm2=j,
        capacity_mah=[0.0] * 70,
        areal_capacity_mah_cm2=[0.0] * 70,
        display_time=list(range(70)),
        time_unit="h",
    )
    lsv_res = LSVAnalyzer(her_threshold_ma_cm2=-1.0).analyze(data)
    assert lsv_res.her_onset_potential_v is not None
    assert lsv_res.electrochemical_stability_window_v is not None
    assert lsv_res.electrochemical_stability_window_v >= 2.0


def test_automated_eis_backend_removed_and_auto_detect_guard_preserved(tmp_path):
    """FIX-02 (Choice E1): Automated EIS analyzer/Nyquist backend removed; Auto-Detect guard & CLI rejection verified."""
    import analysis
    import analysis.techniques as techniques_pkg
    import analysis.visualization as viz_pkg
    import analysis.visualization.plot_engine as plot_engine_mod

    repo_root = Path(__file__).resolve().parent.parent
    assert not (repo_root / "analysis" / "techniques" / "eis.py").exists()
    assert not hasattr(analysis, "EISAnalyzer")
    assert not hasattr(techniques_pkg, "EISAnalyzer")
    assert not hasattr(viz_pkg, "create_eis_figure")
    assert not hasattr(plot_engine_mod, "create_eis_figure")
    assert not hasattr(ElectrochemicalPlotEngine, "create_eis_figure")

    eis_csv = tmp_path / "sample_eis.csv"
    eis_csv.write_text(
        "freq/Hz,Re(Z)/Ohm,-Im(Z)/Ohm\n"
        "100000,2.5,0.1\n"
        "1000,12.0,9.5\n"
        "1,28.0,0.4\n",
        encoding="utf-8",
    )

    # Explicit technique_str="eis" raises clear ValueError directing users to ZView/RelaxIS
    with pytest.raises(ValueError, match=r"ZView.*RelaxIS"):
        run_analysis(eis_csv, technique_str="eis", no_html=True)

    # CLI --technique eis is rejected by parser
    with pytest.raises(SystemExit):
        parse_args(["--file", str(eis_csv), "--technique", "eis"])

    # Auto-Detect still recognizes EIS files as lightweight guard marker (no HTML dashboard, no misclassification)
    rep = run_analysis(eis_csv, technique_str="auto", no_html=False)
    assert rep.technique == ElectrochemicalTechnique.EIS
    assert rep.symmetric_cell is None
    assert rep.asymmetric_cell is None
    assert rep.full_cell is None
    assert rep.lsv is None
    assert rep.cv is None
    assert rep.summary_metrics == {}
    assert rep.visualization_html_path is None


def test_asymmetric_cell_analyzer():
    # Plating (negative current) followed by stripping (positive current)
    # 2 cycles (20 points per cycle -> 40 points total)
    n_cycle = 20
    times = list(range(n_cycle * 2))
    # Cycle 1: plate then strip
    pol1 = [-1.0] * 10 + [1.0] * 10
    v1 = [-0.08] * 3 + [-0.04] * 7 + [0.2] * 10
    q1 = [0.05 * i for i in range(10)] + [0.045 * i for i in range(10)]
    # Cycle 2: plate then strip
    pol2 = [-1.0] * 10 + [1.0] * 10
    v2 = [-0.07] * 3 + [-0.038] * 7 + [0.2] * 10
    q2 = [0.05 * i for i in range(10)] + [0.046 * i for i in range(10)]

    data = NormalizedElectrochemicalData(
        time_s=times,
        voltage_v=v1 + v2,
        current_ma=pol1 + pol2,
        current_density_ma_cm2=pol1 + pol2,
        capacity_mah=q1 + q2,
        areal_capacity_mah_cm2=q1 + q2,
        display_time=times,
        time_unit="h",
    )
    asymm_res = AsymmetricCellAnalyzer().analyze(data)
    assert asymm_res.total_cycles >= 1
    assert asymm_res.average_ce_percent > 70.0
    assert asymm_res.mean_nucleation_overpotential_mv > 0


def test_full_cell_analyzer():
    cyc_nums = [1] * 20 + [2] * 20 + [3] * 20
    v = [1.2] * 60
    i = [1.0] * 60
    q = [100.0] * 20 + [95.0] * 20 + [90.0] * 20
    data = NormalizedElectrochemicalData(
        time_s=list(range(60)),
        voltage_v=v,
        current_ma=i,
        current_density_ma_cm2=i,
        capacity_mah=[1.0] * 60,
        areal_capacity_mah_cm2=[1.0] * 60,
        specific_capacity_mah_g=q,
        cycle_number=cyc_nums,
        display_time=list(range(60)),
        time_unit="h",
    )
    fc_res = FullCellAnalyzer().analyze(data)
    assert fc_res.total_cycles == 3
    assert fc_res.capacity_retention_percent <= 100.0
    # Unidirectional dataset (no discharge current) -> EE and CE are uncomputable (None, not fake 0.0)
    assert fc_res.energy_efficiency_percent is None
    assert fc_res.average_energy_efficiency_percent is None
    assert fc_res.average_coulombic_efficiency_percent is None


def test_full_cell_energy_efficiency_trapezoidal_integration():
    """
    Verifies that FullCellAnalyzer accurately calculates round-trip Energy Efficiency (EE%)
    using numerical trapezoidal integration of E = integral(V * I dt).
    """
    t_chg = np.linspace(0, 3600, 20)
    v_chg = np.linspace(1.4, 1.7, 20)
    i_chg = np.ones(20) * 1.13097

    t_disch = np.linspace(3600, 7200, 20)
    v_disch = np.linspace(1.5, 1.2, 20)
    i_disch = -np.ones(20) * 1.13097

    t_all = np.concatenate([t_chg, t_disch])
    v_all = np.concatenate([v_chg, v_disch])
    i_all = np.concatenate([i_chg, i_disch])
    cyc_all = np.ones(40, dtype=int)
    cap_all = np.cumsum(np.abs(i_all) * (7200 / 40) / 3600.0)

    data = NormalizedElectrochemicalData(
        time_s=t_all.tolist(),
        voltage_v=v_all.tolist(),
        current_ma=i_all.tolist(),
        current_density_ma_cm2=(i_all / 1.13097).tolist(),
        capacity_mah=cap_all.tolist(),
        areal_capacity_mah_cm2=(cap_all / 1.13097).tolist(),
        cycle_number=cyc_all.tolist(),
        display_time=(t_all / 3600.0).tolist(),
        time_unit="h",
    )

    fc_res = FullCellAnalyzer().analyze(data)
    assert fc_res.total_cycles == 1
    assert fc_res.energy_efficiency_percent is not None
    assert 75.0 <= fc_res.energy_efficiency_percent <= 95.0
    assert len(fc_res.energy_efficiencies) == 1


# ==============================================================================
# 4. Adaptive Failure-Aware Cycling Windowing & Dual-Tier Metric Aggregation
# ==============================================================================

def test_symmetric_cell_healthy_cycling_metrics():
    """Verifies that a healthy 100h cell has identical full and active cycling metrics."""
    data = create_synthetic_symmetric_cell_data(duration_hours=100.0, short_at_hour=None)
    analyzer = SymmetricCellAnalyzer()
    res = analyzer.analyze(data)

    assert res.short_circuit_detected is False
    assert res.failure_mode == "none"
    assert res.failure_cycle is None
    assert res.failure_time_hours is None
    assert res.total_lifespan_hours >= 99.0
    assert pytest.approx(res.mean_overpotential_mv, abs=2.0) == 35.0

    # Dual-tier metrics validation
    assert res.active_cycling_metrics is not None
    assert res.total_test_summary is not None

    active = res.active_cycling_metrics
    assert pytest.approx(active["mean_overpotential_mv"], abs=2.0) == 35.0
    assert pytest.approx(active["mean_hysteresis_mv"], abs=4.0) == 70.0
    assert active["active_lifespan_hours"] == res.total_lifespan_hours
    assert active["active_cycles"] == res.total_cycles

    summary = res.total_test_summary
    assert summary["nominal_duration_hours"] == res.total_lifespan_hours
    assert summary["failure_mode"] == "none"
    assert summary["short_circuit_detected"] is False
    assert "without failure" in summary["diagnostic_message"]


def test_symmetric_cell_dendrite_short_isolation_vs_full_metrics():
    """
    CRITICAL TDD: A 100h test failing at 60h with 0V post-failure flatline
    must isolate active metrics strictly to pre-failure window (eta ~ 35 mV)
    while full-test metrics reflect flatline dilution (eta < 25 mV).
    """
    data = create_synthetic_symmetric_cell_data(duration_hours=100.0, short_at_hour=60.0)
    analyzer = SymmetricCellAnalyzer(short_circuit_threshold_mv=5.0)
    res = analyzer.analyze(data)

    assert res.short_circuit_detected is True
    assert res.failure_mode == "dendritic_short"
    assert res.failure_time_hours is not None
    assert 59.0 <= res.failure_time_hours <= 62.0

    # Full-test metrics are corrupted by post-failure flatlines (~1 mV)
    assert res.mean_overpotential_mv < 30.0

    # Pre-failure active cycling metrics strictly isolate healthy cycling (~35 mV)
    assert res.active_cycling_metrics is not None
    active = res.active_cycling_metrics
    assert pytest.approx(active["mean_overpotential_mv"], abs=2.0) == 35.0
    assert pytest.approx(active["mean_hysteresis_mv"], abs=4.0) == 70.0
    assert active["active_lifespan_hours"] <= 62.0
    assert active["active_cycles"] < res.total_cycles

    # Total test summary records full test metadata
    summary = res.total_test_summary
    assert summary["nominal_duration_hours"] >= 99.0
    assert summary["short_circuit_detected"] is True
    assert summary["failure_time_hours"] == res.failure_time_hours
    assert "Dendrite Short-Circuit Detected" in summary["diagnostic_message"]


# ==============================================================================
# 5. Interactive Dual-Range Visualization (Approach C in Plotly Dashboard)
# ==============================================================================

def test_plotly_dashboard_approach_c_viewport_and_controls(tmp_path):
    """
    Verifies that the HTML dashboard implements Approach C:
    - Default visible x-axis window is [0, t_fail + buffer].
    - Full 100h dataset is retained in the browser trace.
    - Plotly Range Selector buttons: [0 to Failure (Auto)], [Full Test], [Initial 24h].
    - Range slider is visible below the chart.
    - Vertical dashed failure line and diagnostic annotation tag are present.
    """
    data = create_synthetic_symmetric_cell_data(duration_hours=100.0, short_at_hour=60.0)
    analyzer = SymmetricCellAnalyzer()
    symm_res = analyzer.analyze(data)

    report = ElectrochemicalAnalysisReport(
        sample_id="Zn_Zn_Failure_Test",
        file_source="synthetic_100h.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13097),
        processed_data=data,
        symmetric_cell=symm_res,
        active_cycling_metrics=symm_res.active_cycling_metrics,
        total_test_summary=symm_res.total_test_summary,
    )

    plot_engine = ElectrochemicalPlotEngine(output_dir=tmp_path)
    out_html = plot_engine.render_report(report)
    assert out_html.exists()

    html_content = out_html.read_text(encoding="utf-8")

    # 1. Full data retained (all 100 hours of points in the HTML JSON)
    assert "plot_vt" in html_content
    assert "Plotly.newPlot" in html_content

    # Extract plot_vt layout from HTML
    # Check Approach C viewport default range [0, ~65.0]
    assert '"range": [0,' in html_content

    # Check Range Selector Buttons
    assert "0 to Failure (Auto)" in html_content
    assert "Full Test" in html_content
    assert "Initial 24h" in html_content

    # Check Range Slider
    assert '"rangeslider": {"visible": true}' in html_content.lower()

    # Check Failure Line Shape
    assert '"dash": "dash"' in html_content
    assert "#d62728" in html_content

    # Check Diagnostic Annotation Tag
    assert "Dendrite Short-Circuit Detected at" in html_content
    assert "DENDRITIC SHORT-CIRCUIT DETECTED" in html_content


def test_plotly_dashboard_healthy_test_defaults(tmp_path):
    """Verifies that healthy test dashboard does not set failure line and shows full duration."""
    data = create_synthetic_symmetric_cell_data(duration_hours=50.0, short_at_hour=None)
    symm_res = SymmetricCellAnalyzer().analyze(data)

    report = ElectrochemicalAnalysisReport(
        sample_id="Zn_Zn_Healthy_Test",
        file_source="synthetic_healthy.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13097),
        processed_data=data,
        symmetric_cell=symm_res,
        active_cycling_metrics=symm_res.active_cycling_metrics,
        total_test_summary=symm_res.total_test_summary,
    )

    plot_engine = ElectrochemicalPlotEngine(output_dir=tmp_path)
    out_html = plot_engine.render_report(report)
    html_content = out_html.read_text(encoding="utf-8")

    assert "STABLE REVERSIBLE CYCLING" in html_content
    assert "DENDRITIC SHORT-CIRCUIT DETECTED" not in html_content


# ==============================================================================
# 6. Manual Windowing & CLI Overrides
# ==============================================================================

def test_truncate_normalized_data_max_time():
    data = create_synthetic_symmetric_cell_data(duration_hours=100.0)
    truncated = truncate_normalized_data(data, max_time_hours=40.0)
    assert max(truncated.time_s) <= 40.0 * 3600.0
    assert max(truncated.display_time) <= 40.0


def test_truncate_normalized_data_time_window():
    data = create_synthetic_symmetric_cell_data(duration_hours=100.0)
    truncated = truncate_normalized_data(data, time_window=[10.0, 30.0])
    assert min(truncated.time_s) >= 10.0 * 3600.0
    assert max(truncated.time_s) <= 30.0 * 3600.0


def test_truncate_normalized_data_max_cycles():
    data = create_synthetic_symmetric_cell_data(duration_hours=100.0)
    truncated = truncate_normalized_data(data, max_cycles=5)
    assert max(truncated.cycle_number) <= 5


def test_cli_parse_args_windowing_flags():
    args = parse_args([
        "--file", "dummy.csv",
        "--max-time-hours", "50.5",
        "--max-cycles", "25",
        "--time-window", "5.0", "45.0",
        "--trim-post-failure",
    ])
    assert args.max_time_hours == 50.5
    assert args.max_cycles == 25
    assert args.time_window == [5.0, 45.0]
    assert args.trim_post_failure is True


def test_run_analysis_with_manual_windowing(tmp_path):
    csv_file = tmp_path / "test_100h_symm.csv"
    data = create_synthetic_symmetric_cell_data(duration_hours=100.0, short_at_hour=60.0)

    # Write CSV
    header = "Time(s),Voltage(V),Current(mA)\n"
    rows = "\n".join(f"{t},{v},{i}" for t, v, i in zip(data.time_s[:200], data.voltage_v[:200], data.current_ma[:200]))
    csv_file.write_text(header + rows)

    out_json = tmp_path / "report.json"
    report = run_analysis(
        filepath=csv_file,
        technique_str="galvanostatic_symmetric",
        output_json=str(out_json),
        max_time_hours=1.5,
        no_html=True,
    )

    assert out_json.exists()
    assert max(report.processed_data.time_s) <= 1.5 * 3600.0


def test_run_analysis_trim_post_failure(tmp_path):
    csv_file = tmp_path / "shorting_cell.csv"
    data = create_synthetic_symmetric_cell_data(duration_hours=10.0, short_at_hour=4.0, point_interval_s=120.0)

    header = "Time(s),Voltage(V),Current(mA)\n"
    rows = "\n".join(f"{t},{v},{i}" for t, v, i in zip(data.time_s, data.voltage_v, data.current_ma))
    csv_file.write_text(header + rows)

    report = run_analysis(
        filepath=csv_file,
        technique_str="galvanostatic_symmetric",
        trim_post_failure=True,
        no_html=True,
    )

    assert report.symmetric_cell.short_circuit_detected is True
    # The processed data was cropped strictly to pre-failure window
    assert max(report.processed_data.display_time) <= report.symmetric_cell.failure_time_hours + 0.1


# ==============================================================================
# 7. Automated Watchdog Ingestion Pipeline
# ==============================================================================

def test_watchdog_workflow(tmp_path):
    watch_dir = tmp_path / "inbox"
    processed_dir = tmp_path / "archived"
    watch_dir.mkdir()

    processed_reports = []

    def callback(file_path):
        processed_reports.append(file_path.name)
        return None

    watchdog = CyclerWatchdog(
        watch_dir=watch_dir,
        processed_dir=processed_dir,
        callback=callback,
        stabilization_wait_s=0.01,
    )

    # Place an export file in inbox
    test_file = watch_dir / "sample_cycler_01.csv"
    test_file.write_text("Time(s),Voltage(V),Current(mA)\n0,1,0\n")

    watchdog.poll_once()

    assert "sample_cycler_01.csv" in processed_reports
    # File was archived to processed_dir
    assert (processed_dir / "sample_cycler_01.csv").exists()
    assert not test_file.exists()


def test_technique_auto_detection():
    # Symmetric
    symm = CyclerRawData(voltage_v=[-0.035, 0.035], current_ma=[-1.0, 1.0])
    assert detect_technique(symm) == ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC

    # Full cell
    fc = CyclerRawData(voltage_v=[0.8, 1.6], current_ma=[1.0, -1.0])
    assert detect_technique(fc) == ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL

    # EIS
    eis = CyclerRawData(frequency_hz=[1000.0], z_real_ohm=[5.0], z_imag_ohm=[1.0])
    assert detect_technique(eis) == ElectrochemicalTechnique.EIS

    # LSV
    lsv = CyclerRawData(voltage_v=list(np.linspace(0.0, -1.0, 20)), current_ma=list(range(20)))
    assert detect_technique(lsv) == ElectrochemicalTechnique.LSV


def test_symmetric_cell_polarization_cutoff_failure():
    """Verifies polarization cutoff failure detection when potential exceeds 1.0V."""
    data = create_synthetic_symmetric_cell_data(duration_hours=50.0, short_at_hour=None)
    # Inject large voltage spike after hour 30 (+1.25V on strip, -1.25V on plate)
    t_arr = np.array(data.time_s)
    v_arr = np.array(data.voltage_v)
    period_s = 7200.0
    phase = (t_arr % period_s) < 3600.0
    spike_mask = t_arr >= 30.0 * 3600.0
    v_arr[spike_mask] = np.where(phase[spike_mask], 1.25, -1.25)

    passivated_data = NormalizedElectrochemicalData(
        time_s=data.time_s,
        voltage_v=v_arr.tolist(),
        current_ma=data.current_ma,
        current_density_ma_cm2=data.current_density_ma_cm2,
        capacity_mah=data.capacity_mah,
        areal_capacity_mah_cm2=data.areal_capacity_mah_cm2,
        cycle_number=data.cycle_number,
        display_time=data.display_time,
        time_unit="h",
    )

    analyzer = SymmetricCellAnalyzer(polarization_cutoff_v=1.0)
    res = analyzer.analyze(passivated_data)

    assert res.failure_mode == "polarization_cut_off"
    assert res.failure_time_hours is not None
    assert 29.0 <= res.failure_time_hours <= 33.0
    assert "Polarization Cutoff Exceeded" in res.total_test_summary["diagnostic_message"]
    assert res.active_cycling_metrics["active_lifespan_hours"] <= 33.0


def test_symmetric_cell_soft_short_failure():
    """Verifies soft-short failure detection when plateau micro-oscillations exceed 15 mV std."""
    data = create_synthetic_symmetric_cell_data(duration_hours=50.0, short_at_hour=None)
    t_arr = np.array(data.time_s)
    v_arr = np.array(data.voltage_v)

    # Add high-frequency noise of 40 mV amplitude after hour 20 (cycle ~10)
    rng = np.random.default_rng(42)
    noise_mask = t_arr >= 20.0 * 3600.0
    v_arr[noise_mask] += rng.normal(0, 0.04, size=int(np.sum(noise_mask)))

    noisy_data = NormalizedElectrochemicalData(
        time_s=data.time_s,
        voltage_v=v_arr.tolist(),
        current_ma=data.current_ma,
        current_density_ma_cm2=data.current_density_ma_cm2,
        capacity_mah=data.capacity_mah,
        areal_capacity_mah_cm2=data.areal_capacity_mah_cm2,
        cycle_number=data.cycle_number,
        display_time=data.display_time,
        time_unit="h",
    )

    analyzer = SymmetricCellAnalyzer()
    res = analyzer.analyze(noisy_data)

    assert res.soft_short_detected is True
    assert res.failure_mode == "soft_short"
    assert res.failure_time_hours is not None
    assert 19.0 <= res.failure_time_hours <= 25.0
    assert "Soft-Short" in res.total_test_summary["diagnostic_message"]


def test_dual_tier_metric_report_json_serialization(tmp_path):
    """Verifies that JSON analysis reports faithfully preserve both active_cycling_metrics and total_test_summary."""
    data = create_synthetic_symmetric_cell_data(duration_hours=100.0, short_at_hour=60.0)
    analyzer = SymmetricCellAnalyzer()
    symm_res = analyzer.analyze(data)

    report = ElectrochemicalAnalysisReport(
        sample_id="Zn_Zn_DualTier_Test",
        file_source="test_raw.mpt",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13097),
        processed_data=data,
        symmetric_cell=symm_res,
        active_cycling_metrics=symm_res.active_cycling_metrics,
        total_test_summary=symm_res.total_test_summary,
    )

    json_str = report.model_dump_json(indent=2)
    parsed = json.loads(json_str)

    # Top-level dual-tier metrics
    assert "active_cycling_metrics" in parsed
    assert "total_test_summary" in parsed
    assert parsed["active_cycling_metrics"]["active_lifespan_hours"] <= 62.0
    assert pytest.approx(parsed["active_cycling_metrics"]["mean_overpotential_mv"], abs=2.0) == 35.0
    assert parsed["total_test_summary"]["nominal_duration_hours"] >= 99.0
    assert parsed["total_test_summary"]["short_circuit_detected"] is True

    # Nested symmetric_cell metrics
    assert "active_cycling_metrics" in parsed["symmetric_cell"]
    assert "total_test_summary" in parsed["symmetric_cell"]


def test_plotly_dashboard_100h_full_trace_retention_in_html(tmp_path):
    """
    Verifies that the generated HTML preserves all 100 hours of raw trace data
    while restricting the viewport range to [0, t_fail + buffer] (Approach C).
    """
    data = create_synthetic_symmetric_cell_data(duration_hours=100.0, short_at_hour=60.0)
    symm_res = SymmetricCellAnalyzer().analyze(data)

    report = ElectrochemicalAnalysisReport(
        sample_id="Zn_Zn_Viewport_Test",
        file_source="test_100h.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13097),
        processed_data=data,
        symmetric_cell=symm_res,
        active_cycling_metrics=symm_res.active_cycling_metrics,
        total_test_summary=symm_res.total_test_summary,
    )

    engine = ElectrochemicalPlotEngine(output_dir=tmp_path)
    html_file = engine.render_report(report)
    content = html_file.read_text(encoding="utf-8")

    # Full data check: 100.0 hours points exist in the trace
    assert "99.9" in content or "100.0" in content or "99.8" in content

    # Viewport default check: range upper bound is failure_time + buffer (~65 h)
    t_fail = symm_res.failure_time_hours
    expected_max = round(t_fail + max(5.0, 0.05 * t_fail), 2)
    assert f'"range": [0, {expected_max}]' in content


def test_cycler_template_generators_and_roundtrip(tmp_path):
    """
    Verifies that the reference template generators (BioLogic .mpt, Landt .csv, Arbin .xlsx)
    produce valid, parseable files that pass end-to-end through run_analysis().
    """
    from analysis.parsers.template_generators import (
        generate_template_biologic_mpt,
        generate_template_landt_csv,
        generate_template_arbin_xlsx,
    )

    # 1. BioLogic .mpt
    mpt_bytes = generate_template_biologic_mpt(duration_hours=20.0)
    assert b"BT-Lab ASCII FILE" in mpt_bytes
    assert b"Nb header lines : 4" in mpt_bytes
    mpt_path = tmp_path / "sample_biologic.mpt"
    mpt_path.write_bytes(mpt_bytes)

    mpt_report = run_analysis(mpt_path, technique_str="auto", no_html=True)
    assert mpt_report.technique == ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC
    assert mpt_report.symmetric_cell is not None
    assert mpt_report.symmetric_cell.total_cycles == 10
    assert pytest.approx(mpt_report.symmetric_cell.mean_overpotential_mv, abs=2.0) == 35.0

    # 2. Landt .csv
    csv_bytes = generate_template_landt_csv(duration_hours=20.0)
    assert b"Time(s),Voltage(V),Current(mA),Capacity(mAh)" in csv_bytes
    csv_path = tmp_path / "sample_landt.csv"
    csv_path.write_bytes(csv_bytes)

    csv_report = run_analysis(csv_path, technique_str="auto", no_html=True)
    assert csv_report.technique == ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC
    assert csv_report.symmetric_cell is not None
    assert csv_report.symmetric_cell.total_cycles == 10
    assert pytest.approx(csv_report.symmetric_cell.mean_overpotential_mv, abs=2.0) == 35.0

    # 3. Arbin .xlsx
    xlsx_bytes = generate_template_arbin_xlsx(duration_hours=20.0)
    assert len(xlsx_bytes) > 500
    xlsx_path = tmp_path / "sample_arbin.xlsx"
    xlsx_path.write_bytes(xlsx_bytes)

    xlsx_report = run_analysis(xlsx_path, technique_str="auto", no_html=True)
    assert xlsx_report.technique == ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC
    assert xlsx_report.symmetric_cell is not None
    assert xlsx_report.symmetric_cell.total_cycles == 10
    assert pytest.approx(xlsx_report.symmetric_cell.mean_overpotential_mv, abs=2.0) == 35.0


# ==============================================================================
# 8. Arbin Capacity Auto-Healer & Multi-Row Header Ingestion Tests (Chat 1)
# ==============================================================================

def test_arbin_accumulated_capacity_half_cell(tmp_path):
    """
    Verifies that Arbin half-cell files where Discharge_Capacity(Ah) and Charge_Capacity(Ah)
    accumulate monotonically across cycles without resetting to zero per cycle are correctly
    healed using step- and polarity-aware capacity deltas (ΔQ = Q_end - Q_start).
    """
    # Zn||Cu half-cell cycling: 3 cycles of plating (1.0 mAh/cm²) and stripping
    # Geometry: 1.0 cm²
    rows = [
        "Data_Point,Test_Time(s),Step_Index,Cycle_Index,Current(A),Voltage(V),Charge_Capacity(Ah),Discharge_Capacity(Ah)"
    ]

    t = 0.0
    step = 1
    cum_chg_ah = 0.0
    cum_disch_ah = 0.0

    # 3 cycles: Cycle 1 CE ~98%, Cycle 2 CE ~97%, Cycle 3 CE ~96%
    ce_targets = [0.98, 0.97, 0.96]
    for cyc_idx, target_ce in enumerate(ce_targets, start=1):
        # 1. Plating step: negative current -0.001 A (-1.0 mA) for 3600 s -> 0.001 Ah (1.0 mAh)
        step = (cyc_idx - 1) * 2 + 1
        plate_dt = 3600.0 / 30.0
        for _ in range(31):
            rows.append(f"{len(rows)},{t:.1f},{step},{cyc_idx},-0.001,-0.040,{cum_chg_ah:.7f},{cum_disch_ah:.7f}")
            t += plate_dt
            cum_disch_ah += 0.001 * (plate_dt / 3600.0)

        # 2. Stripping step: positive current +0.001 A (+1.0 mA) for target_ce * 3600 s
        step = (cyc_idx - 1) * 2 + 2
        strip_dt = (target_ce * 3600.0) / 30.0
        for _ in range(31):
            rows.append(f"{len(rows)},{t:.1f},{step},{cyc_idx},0.001,0.200,{cum_chg_ah:.7f},{cum_disch_ah:.7f}")
            t += strip_dt
            cum_chg_ah += 0.001 * (strip_dt / 3600.0)

    csv_content = "\n".join(rows) + "\n"
    csv_file = tmp_path / "arbin_accumulated_half_cell.csv"
    csv_file.write_text(csv_content, encoding="utf-8")

    # Ingestion & normalization
    raw_data = parse_cycler_file(csv_file)
    normalizer = ElectrochemicalNormalizer(geometry=ElectrodeGeometry(area_cm2=1.0))
    norm_data = normalizer.process(raw_data, auto_trim_rest=False)

    # Technique evaluation
    analyzer = AsymmetricCellAnalyzer()
    res = analyzer.analyze(norm_data)

    assert res.total_cycles == 3
    assert len(res.cycle_metrics) == 3

    # Check cycle 1
    m1 = res.cycle_metrics[0]
    assert m1.cycle_number == 1
    assert pytest.approx(m1.plating_capacity_mah_cm2, rel=0.03) == 1.0
    assert m1.coulombic_efficiency_percent == pytest.approx(98.0, abs=1.5)

    # Check cycle 2 (accumulated Ah did not corrupt the delta)
    m2 = res.cycle_metrics[1]
    assert m2.cycle_number == 2
    assert pytest.approx(m2.plating_capacity_mah_cm2, rel=0.03) == 1.0
    assert m2.coulombic_efficiency_percent == pytest.approx(97.0, abs=1.5)

    # Check cycle 3
    m3 = res.cycle_metrics[2]
    assert m3.cycle_number == 3
    assert pytest.approx(m3.plating_capacity_mah_cm2, rel=0.03) == 1.0
    assert m3.coulombic_efficiency_percent == pytest.approx(96.0, abs=1.5)

    # Average CE
    assert 96.0 <= res.average_ce_percent <= 98.0


def test_capacity_corrupt_nonmonotonic_fallback_to_trapezoidal_integration():
    """
    Verifies that MathEngine and AsymmetricCellAnalyzer fall back cleanly to numerical
    trapezoidal integration (∫ |I| dt / 3600) when capacity columns are corrupt,
    non-monotonic, or missing.
    """
    times = [0.0, 1800.0, 3600.0]
    current = [-1.0, -1.0, -1.0]

    # 1. Missing capacity column (None)
    q_val, method = MathEngine.compute_step_capacity_delta(times, current, raw_capacity=None, expected_polarity=-1)
    assert method == "trapezoidal_integral"
    assert q_val == pytest.approx(1.0, abs=1e-3)

    # 2. Corrupt non-monotonic capacity with sudden drop (e.g. 0.8 -> 0.2 while current flows)
    corrupt_q = [0.0, 0.8, 0.2]
    q_val_c, method_c = MathEngine.compute_step_capacity_delta(times, current, raw_capacity=corrupt_q, expected_polarity=-1)
    assert method_c == "trapezoidal_integral"
    assert q_val_c == pytest.approx(1.0, abs=1e-3)

    # 3. All zeros while current is actively flowing
    zeros_q = [0.0, 0.0, 0.0]
    q_val_z, method_z = MathEngine.compute_step_capacity_delta(times, current, raw_capacity=zeros_q, expected_polarity=-1)
    assert method_z == "trapezoidal_integral"
    assert q_val_z == pytest.approx(1.0, abs=1e-3)

    # 4. Valid monotonic delta: 5.0 -> 6.0
    valid_q = [5.0, 5.5, 6.0]
    q_val_v, method_v = MathEngine.compute_step_capacity_delta(times, current, raw_capacity=valid_q, expected_polarity=-1)
    assert method_v == "delta"
    assert q_val_v == pytest.approx(1.0, abs=1e-5)


def test_full_cell_automated_cycle_coulombic_efficiency():
    """
    Verifies that FullCellAnalyzer automatically computes true cycle-by-cycle Coulombic
    Efficiency (CE = Q_discharge / Q_charge * 100%) rather than a static default.
    """
    # 2 cycles:
    # Cycle 1: Charge 1.0 mAh (I = +1 mA, 1h), Discharge 0.95 mAh (I = -1 mA, 0.95h) -> CE = 95.0%
    # Cycle 2: Charge 1.0 mAh (I = +1 mA, 1h), Discharge 0.92 mAh (I = -1 mA, 0.92h) -> CE = 92.0%
    t_list = []
    v_list = []
    i_list = []
    c_list = []
    chg_q_list = []
    disch_q_list = []

    t_now = 0.0
    cum_chg = 0.0
    cum_disch = 0.0

    for cyc in [1, 2]:
        # Charge: 1h at +1 mA (10 points)
        for _ in range(10):
            t_list.append(t_now)
            v_list.append(1.55)
            i_list.append(1.0)
            c_list.append(cyc)
            chg_q_list.append(cum_chg)
            disch_q_list.append(cum_disch)
            dt = 360.0
            t_now += dt
            cum_chg += 1.0 * (dt / 3600.0)

        # Discharge: 0.95h (cyc 1) or 0.92h (cyc 2) at -1 mA
        disch_target = 0.95 if cyc == 1 else 0.92
        for _ in range(10):
            t_list.append(t_now)
            v_list.append(1.25)
            i_list.append(-1.0)
            c_list.append(cyc)
            chg_q_list.append(cum_chg)
            disch_q_list.append(cum_disch)
            dt = (disch_target * 3600.0) / 10.0
            t_now += dt
            cum_disch += 1.0 * (dt / 3600.0)

    data = NormalizedElectrochemicalData(
        time_s=t_list,
        voltage_v=v_list,
        current_ma=i_list,
        current_density_ma_cm2=i_list,
        capacity_mah=(np.array(chg_q_list) + np.array(disch_q_list)).tolist(),
        areal_capacity_mah_cm2=(np.array(chg_q_list) + np.array(disch_q_list)).tolist(),
        specific_capacity_mah_g=(np.array(chg_q_list) + np.array(disch_q_list)).tolist(),
        capacity_charge_mah=chg_q_list,
        capacity_discharge_mah=disch_q_list,
        cycle_number=c_list,
        display_time=(np.array(t_list) / 3600.0).tolist(),
        time_unit="h",
    )

    fc_res = FullCellAnalyzer().analyze(data)
    assert fc_res.total_cycles == 2
    assert fc_res.coulombic_efficiencies[0] == pytest.approx(95.0, abs=1.5)
    assert fc_res.coulombic_efficiencies[1] == pytest.approx(92.0, abs=1.5)
    assert fc_res.average_coulombic_efficiency_percent == pytest.approx(93.5, abs=1.5)


def test_multi_row_header_auto_healing_ascii(tmp_path):
    """
    Verifies that multi-row headers in ASCII files (Row 1 names, Row 2 units)
    are cleanly healed, units are extracted (A -> mA, Ah -> mAh), and data is read from Row 3.
    """
    content = """Record,Test_Time,Voltage,Current,Charge_Capacity,Discharge_Capacity
,s,V,A,Ah,Ah
1,0.0,1.20,0.005,0.0,0.0
2,60.0,1.25,0.005,0.0000833,0.0
3,120.0,1.30,-0.005,0.0000833,0.0000833
"""
    file_path = tmp_path / "multi_row_cycler.csv"
    file_path.write_text(content, encoding="utf-8")

    data = parse_cycler_file(file_path)
    assert len(data.time_s) == 3
    # 0.005 A -> 5.0 mA
    assert data.current_ma[0] == pytest.approx(5.0, abs=0.01)
    assert data.current_ma[2] == pytest.approx(-5.0, abs=0.01)
    # 0.0000833 Ah -> 0.0833 mAh
    assert data.capacity_charge_mah is not None
    assert data.capacity_charge_mah[1] == pytest.approx(0.0833, abs=0.01)


def test_multi_row_header_auto_healing_excel(tmp_path):
    """
    Verifies that Excel workbooks (.xlsx) with Row 1 names and Row 2 units
    cleanly detect unit rows and scale SI units appropriately.
    """
    import zipfile

    types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '</Types>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Channel_1" sheetId="1" r:id="rId1"/></sheets>'
        '</workbook>'
    )
    # Row 1: Header names
    # Row 2: Units (s, V, A, Ah)
    # Row 3: Numeric data
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData>'
        '<row r="1">'
        '<c r="A1" t="inlineStr"><is><t>Test_Time</t></is></c>'
        '<c r="B1" t="inlineStr"><is><t>Voltage</t></is></c>'
        '<c r="C1" t="inlineStr"><is><t>Current</t></is></c>'
        '<c r="D1" t="inlineStr"><is><t>Charge_Capacity</t></is></c>'
        '</row>'
        '<row r="2">'
        '<c r="A2" t="inlineStr"><is><t>s</t></is></c>'
        '<c r="B2" t="inlineStr"><is><t>V</t></is></c>'
        '<c r="C2" t="inlineStr"><is><t>A</t></is></c>'
        '<c r="D2" t="inlineStr"><is><t>Ah</t></is></c>'
        '</row>'
        '<row r="3">'
        '<c r="A3"><v>0.0</v></c>'
        '<c r="B3"><v>1.25</v></c>'
        '<c r="C3"><v>0.010</v></c>'
        '<c r="D3"><v>0.0001</v></c>'
        '</row>'
        '<row r="4">'
        '<c r="A4"><v>60.0</v></c>'
        '<c r="B4"><v>1.28</v></c>'
        '<c r="C4"><v>0.010</v></c>'
        '<c r="D4"><v>0.0002</v></c>'
        '</row>'
        '</sheetData>'
        '</worksheet>'
    )

    xlsx_path = tmp_path / "multi_row_test.xlsx"
    with zipfile.ZipFile(xlsx_path, "w") as zf:
        zf.writestr("[Content_Types].xml", types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)

    parser = ExcelCyclerParser()
    assert parser.can_parse(xlsx_path) is True
    data = parser.parse(xlsx_path)

    assert len(data.time_s) == 2
    # 0.010 A -> 10.0 mA
    assert data.current_ma[0] == pytest.approx(10.0, rel=1e-3)
    # 0.0001 Ah -> 0.1 mAh
    assert data.capacity_charge_mah is not None
    assert data.capacity_charge_mah[0] == pytest.approx(0.1, rel=1e-3)


def test_fuzzy_header_aliases_and_durations(tmp_path):
    """
    Verifies that BioLogic (<I>/mA), Neware (Chg-Cap, Cur(mA)), Chinese column names,
    square brackets, and hh:mm:ss duration timestamps are all correctly parsed.
    """
    # 1. Chinese headers with square brackets
    cn_csv = """时间/s,电压/V,电流/mA,充电容量/mAh,放电容量/mAh
0.0,1.20,10.0,0.0,0.0
60.0,1.25,10.0,0.166,0.0
120.0,1.15,-10.0,0.166,0.166
"""
    f_cn = tmp_path / "cn_cycler.csv"
    f_cn.write_text(cn_csv, encoding="utf-8")
    d_cn = parse_cycler_file(f_cn)
    assert len(d_cn.time_s) == 3
    assert d_cn.current_ma[0] == 10.0
    assert d_cn.capacity_charge_mah[1] == pytest.approx(0.166, abs=1e-3)

    # 2. Square brackets: Current [A], Voltage [V], Time [min]
    bracket_csv = """Time [min],Voltage [V],Current [A],Capacity [Ah]
0.0,1.20,0.005,0.0
1.0,1.25,0.005,0.0000833
"""
    f_br = tmp_path / "bracket_cycler.csv"
    f_br.write_text(bracket_csv, encoding="utf-8")
    d_br = parse_cycler_file(f_br)
    assert d_br.time_s[1] == pytest.approx(60.0, rel=1e-3)  # 1 min -> 60 s
    assert d_br.current_ma[0] == pytest.approx(5.0, rel=1e-3)  # 0.005 A -> 5 mA

    # 3. Neware duration string: hh:mm:ss
    duration_csv = """Time,Voltage(V),Current(mA),Capacity(mAh)
00:00:00,1.20,10.0,0.0
00:01:30,1.25,10.0,0.25
01:00:00,1.30,10.0,10.0
"""
    f_dur = tmp_path / "duration_cycler.csv"
    f_dur.write_text(duration_csv, encoding="utf-8")
    d_dur = parse_cycler_file(f_dur)
    assert d_dur.time_s == [0.0, 90.0, 3600.0]


def test_biologic_mpt_long_header_and_calendar_datetime(tmp_path):
    """
    Verifies that BioLogic EC-Lab ASCII (.mpt) files with long metadata preambles
    (>50 lines, e.g. 'Nb header lines : 55') and calendar datetime timestamps in 'time/s'
    are correctly auto-detected, parsed, and normalized to elapsed seconds.
    """
    mpt_lines = [
        "EC-Lab ASCII FILE\n",
        "Nb header lines : 55\n",
    ]
    # Add filler metadata lines up to line 54
    for i in range(3, 55):
        mpt_lines.append(f"Param_{i} : Some metadata value {i}\n")

    # Line 55 is the actual column header row
    mpt_lines.append(
        "mode\tox/red\terror\tNs\ttime/s\tcontrol/mA\tEwe/V\tI/mA\tQ discharge/mA.h\tQ charge/mA.h\tcycle number\n"
    )
    # Add data rows with calendar datetimes
    mpt_lines.append("1\t1\t0\t0\t02/09/2026 21:54:04.000\t0.3\t0.035\t0.3\t0.0\t0.0\t1\n")
    mpt_lines.append("1\t1\t0\t0\t02/09/2026 21:54:34.000\t0.3\t0.036\t0.3\t0.0\t0.0025\t1\n")
    mpt_lines.append("1\t1\t0\t0\t02/09/2026 21:55:04.000\t0.3\t0.037\t0.3\t0.0\t0.0050\t1\n")

    f_mpt = tmp_path / "test_biologic.mpt"
    f_mpt.write_text("".join(mpt_lines), encoding="utf-8")

    parsed = parse_cycler_file(f_mpt)
    assert len(parsed.time_s) == 3
    assert parsed.time_s == [0.0, 30.0, 60.0]  # normalized to elapsed seconds
    assert pytest.approx(parsed.voltage_v[0], abs=1e-4) == 0.035
    assert pytest.approx(parsed.current_ma[0], abs=1e-4) == 0.3
    assert parsed.capacity_charge_mah is not None
    assert pytest.approx(parsed.capacity_charge_mah[1], abs=1e-4) == 0.0025


def test_gamry_dta_potentiostat_curve(tmp_path):
    """
    Verifies that Gamry Framework .DTA text files with CURVE TABLE markers
    and Vf / Im columns are correctly ingested and unit-scaled into CyclerRawData.
    """
    gamry_lines = [
        "EXPLAIN\n",
        "TAG\tCHRONOP\n",
        "TITLE\tZinc Plating Experiment\n",
        "DATE\t10/13/2026\n",
        "TIME\t21:30:00\n",
        "CURVE\tTABLE\n",
        "Pt\tTime\tVf\tIm\tVu\tSig\tAch\n",
        "#\ts\tV\tA\tV\tV\tV\n",
        "0\t0.000\t0.0350\t0.0010\t0.0350\t0.000\t0.000\n",
        "1\t10.000\t0.0360\t0.0010\t0.0360\t0.000\t0.000\n",
        "2\t20.000\t0.0370\t0.0010\t0.0370\t0.000\t0.000\n",
    ]
    f_dta = tmp_path / "experiment.dta"
    f_dta.write_text("".join(gamry_lines), encoding="utf-8")

    parsed = parse_cycler_file(f_dta)
    assert len(parsed.time_s) == 3
    assert parsed.time_s == [0.0, 10.0, 20.0]
    assert pytest.approx(parsed.voltage_v[0], abs=1e-4) == 0.0350
    # Im in A should scale to mA (0.001 A -> 1.0 mA)
    assert pytest.approx(parsed.current_ma[0], abs=1e-3) == 1.0


def test_gamry_dta_eis_zcurve(tmp_path):
    """
    Verifies that Gamry Framework .DTA EIS files with ZCURVE TABLE markers,
    Freq, Zreal, and Zimag columns are correctly recognized and ingested.
    """
    gamry_eis_lines = [
        "EXPLAIN\n",
        "TAG\tEISPOT\n",
        "ZCURVE\tTABLE\n",
        "Pt\tTime\tFreq\tZreal\tZimag\tZsig\tZmod\tZphz\n",
        "#\ts\tHz\tohm\tohm\tV\tohm\t°\n",
        "0\t0.0\t100000.0\t15.20\t-0.50\t0.01\t15.21\t-1.88\n",
        "1\t0.5\t10000.0\t16.80\t-2.10\t0.01\t16.93\t-7.12\n",
        "2\t1.0\t1000.0\t19.50\t-5.30\t0.01\t20.21\t-15.20\n",
    ]
    f_eis = tmp_path / "impedance.dta"
    f_eis.write_text("".join(gamry_eis_lines), encoding="utf-8")

    parsed = parse_cycler_file(f_eis)
    assert parsed.frequency_hz is not None
    assert len(parsed.frequency_hz) == 3
    assert parsed.frequency_hz[0] == 100000.0
    assert pytest.approx(parsed.z_real_ohm[0], abs=1e-2) == 15.20
    assert pytest.approx(parsed.z_imag_ohm[0], abs=1e-2) == -0.50


def test_metrohm_autolab_exported_csv(tmp_path):
    """
    Verifies that Metrohm Autolab NOVA exported CSV files with WE(1).Potential (V)
    and WE(1).Current (A) columns are cleanly ingested and normalized.
    """
    autolab_csv = """Time (s),WE(1).Potential (V),WE(1).Current (A)
0.0,0.035,0.001
30.0,0.036,0.001
60.0,0.037,0.001
"""
    f_autolab = tmp_path / "autolab_export.csv"
    f_autolab.write_text(autolab_csv, encoding="utf-8")

    parsed = parse_cycler_file(f_autolab)
    assert len(parsed.time_s) == 3
    assert pytest.approx(parsed.voltage_v[0], abs=1e-4) == 0.035
    assert pytest.approx(parsed.current_ma[0], abs=1e-3) == 1.0  # 0.001 A -> 1.0 mA


def test_biologic_mpr_binary_file():
    """
    A5-12: Verifies that an authentic multi-module BioLogic .mpr binary fixture
    (VMP Set + VMP data + VMP LOG) is decoded via the primary galvani/cellpy backend
    into standardized CyclerRawData without skipping.
    """
    fixture_mpr = Path(__file__).parent / "fixtures" / "synthetic_biologic_gcpl.mpr"
    assert fixture_mpr.is_file(), f"Missing synthetic multi-module .mpr fixture: {fixture_mpr}"

    parsed = parse_cycler_file(fixture_mpr)
    assert "galvani/cellpy" in parsed.metadata["parser"]
    assert parsed.metadata["modules"] == ["VMP Set", "VMP data", "VMP LOG"]
    assert len(parsed.time_s) > 1000
    assert len(parsed.voltage_v) == len(parsed.time_s)
    assert len(parsed.current_ma) == len(parsed.time_s)
    assert min(parsed.voltage_v) > 0.0
    assert parsed.step_index is not None
    assert sorted(set(parsed.cycle_number)) == [1, 2, 3]


def test_column_mapping_prefers_test_time_over_step_time_and_date():
    """
    Verifies that resolve_best_column_mapping picks Test_Time(s) as the primary 'time' channel
    when competing with Step_Time(s) and Date_Time, preventing cycle profile scrambling.
    """
    from analysis.parsers.base import match_canonical_channel, resolve_best_column_mapping

    raw_headers = [
        "Data_Point",
        "Date_Time",
        "Test_Time(s)",
        "Step_Time(s)",
        "Cycle_Index",
        "Step_Index",
        "Current(A)",
        "Voltage(V)",
    ]
    candidate_matches = {}
    for i, h in enumerate(raw_headers):
        m = match_canonical_channel(h)
        if m:
            candidate_matches[i] = m

    assert candidate_matches[1] == "time"        # Date_Time
    assert candidate_matches[2] == "time"        # Test_Time(s)
    assert candidate_matches[3] == "step_time"   # Step_Time(s)

    col_map = resolve_best_column_mapping(candidate_matches, raw_headers)

    # Test_Time(s) (col 2) must win the 'time' channel, NOT Date_Time (col 1) or Step_Time (col 3)
    assert col_map.get(2) == "time"
    assert 1 not in col_map  # Date_Time eliminated in favor of Test_Time(s)
    assert col_map.get(3) == "step_time"
    assert col_map.get(4) == "cycle_number"
    assert col_map.get(5) == "step_index"
    assert col_map.get(6) == "current"
    assert col_map.get(7) == "voltage"


def test_mpr_dynamic_offset_calculation():
    """
    Verifies that decode_mpr_data_module correctly calculates the data_offset
    dynamically for v2/v3 BioLogic MPR files using len(raw_bytes) - (n_points * row_size).
    """
    from analysis.parsers.third_party.biologic_mpr import decode_mpr_data_module
    import numpy as np

    n_points = 2
    n_cols = 2
    col_ids = np.array([4, 6], dtype="<u2")
    header_prefix = np.array([n_points], dtype="<u4").tobytes() + np.array([n_cols], dtype="u1").tobytes() + col_ids.tobytes()
    pad_len = 406 - len(header_prefix)
    padding = b"\x00" * pad_len
    assert len(header_prefix + padding) == 406

    data_dtype = np.dtype([("time/s", "<f8"), ("Ewe/V", "<f4")])
    data_records = np.array([(0.0, 0.035), (30.0, 0.040)], dtype=data_dtype).tobytes()

    module_bytes = header_prefix + padding + data_records
    data_mod = {"data": module_bytes, "version": 3}

    decoded = decode_mpr_data_module(data_mod)
    assert "time/s" in decoded
    assert "Ewe/V" in decoded
    assert len(decoded["time/s"]) == 2
    assert pytest.approx(decoded["time/s"][1]) == 30.0
    assert pytest.approx(decoded["Ewe/V"][0]) == 0.035
    assert pytest.approx(decoded["Ewe/V"][1]) == 0.040


# ==============================================================================
# 9. Savitzky-Golay Signal Processing, dQ/dV Differential Capacity & First-Class Figures
# ==============================================================================

def test_savitzky_golay_filter_degree_preservation():
    """
    Verifies that the pure NumPy Savitzky-Golay filter preserves polynomials
    of degree <= polyorder (fundamental mathematical theorem of Savitzky-Golay convolution).
    """
    x = np.linspace(-2.0, 2.0, 101)
    # Quadratic: y = 3x^2 - 2x + 5
    y_quad = 3.0 * (x ** 2) - 2.0 * x + 5.0

    y_filtered = MathEngine.savitzky_golay_filter(y_quad, window_length=15, polyorder=2)

    # Interior points (beyond half-window of 7 points) match exactly within floating point precision
    np.testing.assert_allclose(y_filtered[7:-7], y_quad[7:-7], rtol=1e-10, atol=1e-10)
    # Boundary points with reflection padding stay close (< 4% relative difference)
    np.testing.assert_allclose(y_filtered, y_quad, rtol=0.05, atol=1.0)


def test_savitzky_golay_filter_input_validation_and_coercion():
    """
    Verifies that savitzky_golay_filter handles edge cases gracefully:
    - Coerces even window_length to odd (window_length + 1)
    - Coerces window_length < 3 to 3
    - Clamps window_length exceeding data length
    - Clamps polyorder >= window_length
    - Returns input copy for short arrays (< 3 elements)
    """
    # Short array
    short = np.array([1.0, 2.0])
    res_short = MathEngine.savitzky_golay_filter(short, window_length=5, polyorder=2)
    np.testing.assert_array_equal(res_short, short)

    x = np.linspace(0, 10, 50)
    y = np.sin(x)

    # Even window length coerced to odd
    res_even = MathEngine.savitzky_golay_filter(y, window_length=10, polyorder=2)
    assert len(res_even) == len(y)
    assert not np.any(np.isnan(res_even))

    # Window length larger than len(y)
    res_huge = MathEngine.savitzky_golay_filter(y, window_length=100, polyorder=2)
    assert len(res_huge) == len(y)
    assert not np.any(np.isnan(res_huge))

    # Polyorder >= window_length
    res_order = MathEngine.savitzky_golay_filter(y, window_length=5, polyorder=5)
    assert len(res_order) == len(y)
    assert not np.any(np.isnan(res_order))


def test_savitzky_golay_filter_derivative():
    """
    Verifies that savitzky_golay_filter with deriv=1 correctly evaluates numerical derivatives:
    For y = 2x^2 + 3x + 1, dy/dx = 4x + 3.
    """
    dx = 0.05
    x = np.arange(0, 5, dx)
    y = 2.0 * (x ** 2) + 3.0 * x + 1.0
    expected_dy = 4.0 * x + 3.0

    dy_filtered = MathEngine.savitzky_golay_filter(y, window_length=11, polyorder=2, deriv=1, delta=dx)

    # Interior points match dy/dx
    np.testing.assert_allclose(dy_filtered[10:-10], expected_dy[10:-10], rtol=1e-5, atol=1e-5)


def test_compute_dq_dv_savgol():
    """
    Verifies compute_dq_dv_savgol calculates smoothed differential capacity (dQ/dV vs V)
    and successfully recovers peak position despite high-frequency noise.
    """
    v = np.linspace(1.0, 1.8, 100)
    # Synthetic capacity with a sigmoid step (e.g. phase transition at V = 1.45 V)
    q_ideal = 10.0 / (1.0 + np.exp(-(v - 1.45) / 0.03))

    rng = np.random.default_rng(42)
    q_noisy = q_ideal + rng.normal(0, 0.05, size=len(v))

    dq_dv = MathEngine.compute_dq_dv_savgol(v, q_noisy, window_length=15, polyorder=3)

    assert len(dq_dv) == len(v)
    assert not np.any(np.isnan(dq_dv))
    assert not np.any(np.isinf(dq_dv))

    # Peak must be centered near 1.45 V
    peak_idx = int(np.argmax(dq_dv))
    peak_v = v[peak_idx]
    assert 1.40 <= peak_v <= 1.50


def test_compute_dq_dv_dispatch_savgol():
    """
    Verifies MathEngine.compute_dq_dv dispatches filter_type='savgol'
    and matches direct compute_dq_dv_savgol output.
    """
    v = np.linspace(1.2, 1.6, 50).tolist()
    q = np.linspace(0.0, 50.0, 50).tolist()

    res_dispatch = MathEngine.compute_dq_dv(v, q, filter_type="savgol", window_length=11, polyorder=2)
    res_direct = MathEngine.compute_dq_dv_savgol(v, q, window_length=11, polyorder=2)

    assert len(res_dispatch) == len(v)
    np.testing.assert_allclose(res_dispatch, res_direct, rtol=1e-10)


def test_plot_engine_create_cv_figure():
    """
    Verifies ElectrochemicalPlotEngine.create_cv_figure renders cyclic voltammogram
    with anodic/cathodic peak markers and onset annotations.
    """
    from analysis.visualization.plot_engine import create_cv_figure

    v = np.concatenate([np.linspace(-0.2, 0.6, 50), np.linspace(0.6, -0.2, 50)])
    i = np.sin(np.linspace(0, 2 * np.pi, 100)) * 5.0
    norm_data = NormalizedElectrochemicalData(
        time_s=list(range(100)),
        display_time=[t / 3600.0 for t in range(100)],
        voltage_v=v.tolist(),
        current_ma=i.tolist(),
        current_density_ma_cm2=i.tolist(),
        capacity_mah=[0.0] * 100,
        areal_capacity_mah_cm2=[0.0] * 100,
    )
    cv_res = CVAnalysis(
        technique="cv",
        anodic_peak_potential_epa_v=0.45,
        cathodic_peak_potential_epc_v=-0.12,
        anodic_peak_current_ipa_ma=4.8,
        cathodic_peak_current_ipc_ma=-4.9,
        peak_separation_delta_ep_mv=570.0,
        current_ratio_ipa_ipc=0.98,
        plating_onset_potential_v=-0.05,
        stripping_onset_potential_v=0.08,
    )
    report = ElectrochemicalAnalysisReport(
        sample_id="CV_Test_Sample",
        file_source="cv_cycle.mpt",
        technique="cv",
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=norm_data,
        cv=cv_res,
    )

    fig = create_cv_figure(report)
    assert fig is not None
    assert "Cyclic Voltammogram" in fig.layout.title.text

    trace_names = [t.name for t in fig.data]
    assert any("E_pa" in n for n in trace_names)
    assert any("E_pc" in n for n in trace_names)


def test_plot_engine_create_lsv_figures():
    """
    Verifies ElectrochemicalPlotEngine.create_lsv_figures creates dual polarization
    and Tafel slope kinetics figures with E_corr and HER annotations.
    """
    from analysis.visualization.plot_engine import create_lsv_figures

    v = np.linspace(-0.4, 0.2, 100)
    j = np.exp((v + 0.1) * 15.0) - np.exp(-(v + 0.1) * 15.0)

    norm_data = NormalizedElectrochemicalData(
        time_s=list(range(100)),
        display_time=[t / 3600.0 for t in range(100)],
        voltage_v=v.tolist(),
        current_ma=j.tolist(),
        current_density_ma_cm2=j.tolist(),
        capacity_mah=[0.0] * 100,
        areal_capacity_mah_cm2=[0.0] * 100,
    )
    lsv_res = LSVAnalysis(
        technique="lsv",
        corrosion_potential_ecorr_v=-0.10,
        corrosion_current_jcorr_ma_cm2=0.015,
        tafel_slope_cathodic_mv_per_dec=115.0,
        tafel_slope_anodic_mv_per_dec=88.0,
        her_onset_potential_v=-0.25,
    )
    report = ElectrochemicalAnalysisReport(
        sample_id="LSV_Test_Sample",
        file_source="lsv_scan.csv",
        technique="lsv",
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=norm_data,
        lsv=lsv_res,
    )

    fig_lsv, fig_tafel = create_lsv_figures(report)
    assert fig_lsv is not None
    assert fig_tafel is not None
    assert "LSV Polarization Curve" in fig_lsv.layout.title.text
    assert "Tafel Slope Kinetics" in fig_tafel.layout.title.text


def test_plot_engine_create_dqdv_figure():
    """
    Verifies ElectrochemicalPlotEngine.create_dqdv_figure creates differential
    capacity plot with Savitzky-Golay smoothed curve.
    """
    from analysis.visualization.plot_engine import create_dqdv_figure

    v = np.linspace(1.0, 1.8, 50).tolist()
    q = np.linspace(0.0, 100.0, 50).tolist()
    norm_data = NormalizedElectrochemicalData(
        time_s=list(range(50)),
        display_time=[t / 3600.0 for t in range(50)],
        voltage_v=v,
        current_ma=[1.0] * 50,
        current_density_ma_cm2=[1.0] * 50,
        capacity_mah=q,
        areal_capacity_mah_cm2=q,
    )
    report = ElectrochemicalAnalysisReport(
        sample_id="FullCell_DQDV_Test",
        file_source="full_cell.csv",
        technique="galvanostatic_full_cell",
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=norm_data,
    )

    fig = create_dqdv_figure(report, window_length=9, polyorder=2)
    assert fig is not None
    assert "Differential Capacity Analysis dQ/dV" in fig.layout.title.text
    assert len(fig.data) == 1
    assert fig.data[0].name == "dQ/dV (Savitzky-Golay)"


def test_lsv_pre_sweep_settling_trimming():
    """
    Verifies that initial pre-sweep settling/OCP points do not distort
    corrosion potential (E_corr) or Tafel slopes in LSVAnalyzer.
    """
    # 2 pre-sweep points followed by monotonic sweep from -3.0 V to +1.0 V
    v_presweep = [0.05, -2.80]
    v_sweep = np.linspace(-3.0, 1.0, 100).tolist()
    v_total = v_presweep + v_sweep

    # Current has zero-crossing during active sweep near -0.1 V
    j_presweep = [0.0, -0.7]
    j_sweep = (np.array(v_sweep) - (-0.1)) * 2.0  # zero crossing at -0.1 V
    j_total = j_presweep + j_sweep.tolist()

    norm_data = NormalizedElectrochemicalData(
        time_s=list(range(len(v_total))),
        display_time=[t / 3600.0 for t in range(len(v_total))],
        voltage_v=v_total,
        current_ma=j_total,
        current_density_ma_cm2=j_total,
        capacity_mah=[0.0] * len(v_total),
    )

    analyzer = LSVAnalyzer()
    res = analyzer.analyze(norm_data)

    # E_corr should be near -0.1 V, NOT the pre-sweep OCP point (0.05 V)
    assert res.corrosion_potential_ecorr_v is not None
    assert abs(res.corrosion_potential_ecorr_v - (-0.1)) < 0.05
    assert res.her_onset_potential_v is not None


def test_detect_technique_improved():
    """
    Verifies that detect_technique accurately identifies LSV, EIS, CV, and
    Galvanostatic symmetric cell cycling.
    """
    # 1. EIS
    raw_eis = CyclerRawData(
        time_s=[1, 2, 3],
        voltage_v=[0.0, 0.0, 0.0],
        current_ma=[0.0, 0.0, 0.0],
        frequency_hz=[1000.0, 100.0, 10.0],
        z_real_ohm=[5.0, 25.0, 50.0],
        z_imag_ohm=[1.0, 20.0, 2.0],
    )
    assert detect_technique(raw_eis) == ElectrochemicalTechnique.EIS

    # 2. LSV (monotonic sweep with 1 pre-sweep point, range -3V to +3V)
    v_lsv = [0.05] + np.linspace(-3.0, 3.0, 50).tolist()
    raw_lsv = CyclerRawData(
        time_s=list(range(len(v_lsv))),
        voltage_v=v_lsv,
        current_ma=v_lsv,
    )
    assert detect_technique(raw_lsv) == ElectrochemicalTechnique.LSV

    # 3. Symmetric cell (alternating low voltage between -0.05 V and +0.05 V)
    v_symm = [0.05, -0.05] * 20
    raw_symm = CyclerRawData(
        time_s=list(range(len(v_symm))),
        voltage_v=v_symm,
        current_ma=[1.0, -1.0] * 20,
    )
    assert detect_technique(raw_symm) == ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC


def test_cycle_summary_excel_and_csv_ingestion(tmp_path):
    """
    Verifies that Excel and CSV files containing 3-column cycle summary tables
    (Cycle number, Capacity, Coulombic Efficiency) are properly ingested and
    analyzed as Full Cell tests with dual-axis capacity and CE profiles.
    """
    import openpyxl

    # 1. Create a 3-column summary CSV file with 'Columbic Efficiency' spelling variant
    csv_file = tmp_path / "full_cell_summary.csv"
    with open(csv_file, "w", encoding="utf-8") as f:
        f.write("Cycle number,Capacity,Columbic Efficiency\n")
        f.write(",mAh g-1,%\n")
        f.write("1,170.0,100.0\n")
        f.write("2,165.0,95.5\n")
        f.write("3,160.0,98.2\n")
        f.write("4,155.0,99.1\n")
        f.write("5,150.0,99.5\n")

    report_csv = run_analysis(csv_file, technique_str="auto", output_dir=tmp_path)
    assert report_csv.technique == ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL
    assert report_csv.full_cell is not None
    fc_csv = report_csv.full_cell
    assert fc_csv.total_cycles == 5
    assert fc_csv.initial_discharge_capacity_mah_g == 170.0
    assert fc_csv.final_discharge_capacity_mah_g == 150.0
    assert pytest.approx(fc_csv.capacity_retention_percent, abs=0.1) == 88.24
    assert len(fc_csv.coulombic_efficiencies) == 5
    assert fc_csv.coulombic_efficiencies[0] == 100.0
    assert fc_csv.coulombic_efficiencies[1] == 95.5

    # 2. Verify dual-axis HTML dashboard generation
    plot_engine = ElectrochemicalPlotEngine(output_dir=tmp_path)
    html = plot_engine._render_full_cell_dashboard(report_csv)
    assert "yaxis2" in html
    assert "Coulombic Efficiency" in html
    assert "Discharge Capacity" in html
    assert "plot_cap" in html

    # 3. Create a self-contained 36-cycle 3-column summary XLSX workbook in tmp_path
    xlsx_file = tmp_path / "full_cell_summary_36cycles.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Cycle number", "Capacity", "Columbic Efficiency"])
    ws.append([None, "mAh g-1", "%"])
    for cyc in range(1, 37):
        cap = round(170.0 - 0.5 * (cyc - 1), 2)
        ce = 100.0 if cyc == 1 else round(98.0 + 0.04 * cyc, 2)
        ws.append([cyc, cap, ce])
    wb.save(xlsx_file)
    wb.close()

    report_xlsx = run_analysis(xlsx_file, technique_str="auto", output_dir=tmp_path)
    assert report_xlsx.technique == ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL
    assert report_xlsx.full_cell is not None
    assert report_xlsx.full_cell.total_cycles == 36
    assert len(report_xlsx.full_cell.coulombic_efficiencies) == 36
    assert len(report_xlsx.full_cell.discharge_capacities_mah_g) == 36
    assert report_xlsx.full_cell.initial_discharge_capacity_mah_g == pytest.approx(170.0, abs=0.01)
    assert report_xlsx.full_cell.final_discharge_capacity_mah_g == pytest.approx(152.5, abs=0.01)
    html_xlsx = plot_engine._render_full_cell_dashboard(report_xlsx)
    assert "yaxis2" in html_xlsx
    assert "plot_cap" in html_xlsx


def test_generate_electrochemical_dataset_csv():
    """
    Verifies that generate_electrochemical_dataset_csv creates clean, Origin/Prism compatible
    timeseries CSV with proper headers and numerical values.
    """
    import csv
    import io

    norm_data = NormalizedElectrochemicalData(
        time_s=[0.0, 1800.0, 3600.0, 7200.0],
        voltage_v=[0.035, 0.035, -0.035, 0.035],
        current_ma=[1.0, 1.0, -1.0, 1.0],
        current_density_ma_cm2=[0.884, 0.884, -0.884, 0.884],
        capacity_mah=[0.0, 0.5, 1.0, 2.0],
    )
    report = ElectrochemicalAnalysisReport(
        sample_id="SAMPLE_TEST_CSV",
        file_source="test_cycling.mpt",
        technique="galvanostatic_symmetric",
        geometry=ElectrodeGeometry(area_cm2=1.13097),
        processed_data=norm_data,
    )

    csv_output = generate_electrochemical_dataset_csv(report)
    reader = list(csv.reader(io.StringIO(csv_output)))
    assert len(reader) == 5  # 1 header row + 4 data rows
    assert reader[0] == ["Time (h)", "Potential (V)", "Current (mA)", "Current Density (mA/cm²)", "Capacity (mAh)"]
    assert reader[1] == ["0.0", "0.035", "1.0", "0.884", "0.0"]
    assert reader[2] == ["0.5", "0.035", "1.0", "0.884", "0.5"]
    assert reader[3] == ["1.0", "-0.035", "-1.0", "-0.884", "1.0"]
    assert reader[4] == ["2.0", "0.035", "1.0", "0.884", "2.0"]


def test_generate_electrochemical_dataset_xlsx_structure():
    """
    Verifies that generate_electrochemical_dataset_xlsx creates a valid multi-sheet
    Excel workbook containing Timeseries_Data, Cycle_Summary, and Technique_Diagnostics.
    """
    import zipfile
    import io

    norm_data = NormalizedElectrochemicalData(
        time_s=[0.0, 3600.0, 7200.0],
        voltage_v=[0.035, -0.035, 0.035],
        current_ma=[1.0, -1.0, 1.0],
        current_density_ma_cm2=[0.884, -0.884, 0.884],
        capacity_mah=[0.0, 1.0, 2.0],
    )
    symm = SymmetricCellAnalysis(
        total_cycles=2,
        total_lifespan_hours=2.0,
        mean_overpotential_mv=35.0,
        mean_hysteresis_mv=70.0,
        cycle_metrics=[
            SymmetricCellCycleMetric(
                cycle_number=1,
                stripping_plateau_v=0.035,
                plating_plateau_v=-0.035,
                overpotential_mv=35.0,
                voltage_hysteresis_mv=70.0,
                areal_capacity_mah_cm2=0.884,
            ),
            SymmetricCellCycleMetric(
                cycle_number=2,
                stripping_plateau_v=0.036,
                plating_plateau_v=-0.036,
                overpotential_mv=36.0,
                voltage_hysteresis_mv=72.0,
                areal_capacity_mah_cm2=0.884,
            ),
        ],
        active_cycling_metrics={"active_lifespan_hours": 2.0, "active_cycles": 2},
    )
    report = ElectrochemicalAnalysisReport(
        sample_id="SAMPLE_SYMM_XLSX",
        file_source="symm.mpr",
        technique="galvanostatic_symmetric",
        geometry=ElectrodeGeometry(area_cm2=1.13097),
        processed_data=norm_data,
        symmetric_cell=symm,
    )

    xlsx_bytes = generate_electrochemical_dataset_xlsx(report)
    assert isinstance(xlsx_bytes, bytes)
    assert len(xlsx_bytes) > 0

    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as z:
        # Check OpenXML workbook files
        assert "xl/workbook.xml" in z.namelist()
        wb_xml = z.read("xl/workbook.xml").decode("utf-8")
        assert 'name="Timeseries_Data"' in wb_xml
        assert 'name="Cycle_Summary"' in wb_xml
        assert 'name="Technique_Diagnostics"' in wb_xml

        # Sheet 1: Timeseries
        sheet1_xml = z.read("xl/worksheets/sheet1.xml").decode("utf-8")
        assert "Time (h)" in sheet1_xml
        assert "Potential (V)" in sheet1_xml

        # Sheet 2: Cycle Summary
        sheet2_xml = z.read("xl/worksheets/sheet2.xml").decode("utf-8")
        assert "Cycle Number" in sheet2_xml
        assert "Plating Plateau (V)" in sheet2_xml
        assert "Overpotential (mV)" in sheet2_xml

        # Sheet 3: Diagnostics
        sheet3_xml = z.read("xl/worksheets/sheet3.xml").decode("utf-8")
        assert "SAMPLE_SYMM_XLSX" in sheet3_xml
        assert "Total Lifespan" in sheet3_xml
        assert "Mean Overpotential" in sheet3_xml


def test_generate_electrochemical_dataset_xlsx_all_techniques():
    """
    Verifies technique-adaptive diagnostics sheet generation for Full Cell, CV, LSV, and EIS.
    """
    import zipfile
    import io

    # 1. Full Cell
    fc_report = ElectrochemicalAnalysisReport(
        sample_id="FC_01",
        file_source="fc.csv",
        technique="galvanostatic_full_cell",
        geometry=ElectrodeGeometry(area_cm2=1.0, active_mass_mg=2.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=[0.0, 3600.0],
            voltage_v=[1.6, 1.0],
            current_ma=[-1.0, -1.0],
            current_density_ma_cm2=[-1.0, -1.0],
            capacity_mah=[0.0, 1.0],
        ),
        full_cell=FullCellAnalysis(
            total_cycles=5,
            initial_discharge_capacity_mah_g=150.0,
            final_discharge_capacity_mah_g=140.0,
            capacity_retention_percent=93.3,
            average_coulombic_efficiency_percent=99.2,
            cycle_numbers=[1, 2, 3, 4, 5],
            discharge_capacities_mah_g=[150.0, 148.0, 145.0, 142.0, 140.0],
            coulombic_efficiencies=[98.5, 99.0, 99.2, 99.5, 99.6],
        ),
    )
    fc_xlsx = generate_electrochemical_dataset_xlsx(fc_report)
    with zipfile.ZipFile(io.BytesIO(fc_xlsx)) as z:
        s3 = z.read("xl/worksheets/sheet3.xml").decode("utf-8")
        assert "Initial Discharge Capacity" in s3
        assert "Capacity Retention" in s3
        assert "Average Coulombic Efficiency" in s3

    # 2. CV
    cv_report = ElectrochemicalAnalysisReport(
        sample_id="CV_01",
        file_source="cv.mpt",
        technique="cv",
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=[0.0, 10.0],
            voltage_v=[-0.2, 0.4],
            current_ma=[-5.0, 8.0],
            current_density_ma_cm2=[-5.0, 8.0],
            capacity_mah=[0.0, 0.0],
        ),
        cv=CVAnalysis(
            anodic_peak_potential_epa_v=0.12,
            cathodic_peak_potential_epc_v=-0.08,
            peak_separation_delta_ep_mv=200.0,
            anodic_peak_current_ipa_ma=8.0,
            cathodic_peak_current_ipc_ma=-5.0,
            current_ratio_ipa_ipc=1.6,
        ),
    )
    cv_xlsx = generate_electrochemical_dataset_xlsx(cv_report)
    with zipfile.ZipFile(io.BytesIO(cv_xlsx)) as z:
        s3 = z.read("xl/worksheets/sheet3.xml").decode("utf-8")
        assert "Peak Separation" in s3
        assert "Anodic Peak Potential" in s3

    # 3. LSV
    lsv_report = ElectrochemicalAnalysisReport(
        sample_id="LSV_01",
        file_source="lsv.dta",
        technique="lsv",
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=[0.0, 60.0],
            voltage_v=[-1.2, 0.2],
            current_ma=[0.1, 10.0],
            current_density_ma_cm2=[0.1, 10.0],
            capacity_mah=[0.0, 0.0],
        ),
        lsv=LSVAnalysis(
            corrosion_potential_ecorr_v=-0.98,
            corrosion_current_jcorr_ma_cm2=0.012,
            tafel_slope_cathodic_mv_per_dec=120.0,
            tafel_slope_anodic_mv_per_dec=85.0,
            her_onset_potential_v=-1.15,
        ),
    )
    lsv_xlsx = generate_electrochemical_dataset_xlsx(lsv_report)
    with zipfile.ZipFile(io.BytesIO(lsv_xlsx)) as z:
        s3 = z.read("xl/worksheets/sheet3.xml").decode("utf-8")
        assert "Corrosion Potential" in s3
        assert "Cathodic Tafel Slope" in s3


# ==============================================================================
# 11. Integrated Full-Story Laboratory Experiment Dossier (Multi-Sheet XLSX & Executive DOCX)
# ==============================================================================

import io
import zipfile
import xml.etree.ElementTree as ET
from models import (
    CampaignResult,
    DispensingSchedule,
    RoboticVial,
    DoEPlan,
    ConcentrationAnchor,
    FormulationPoint,
    FormulatedCellResult,
)
from export_engine import (
    generate_campaign_summary_xlsx,
    generate_campaign_summary_docx,
    generate_campaign_summary_txt,
)


@pytest.fixture
def sample_campaign():
    """Create a fully-populated mock CampaignResult bridging Modules 1, 2, and 3."""
    anchor = ConcentrationAnchor(
        additive_name="Triethyl Phosphate",
        published_concentration=25.0,
        published_unit="mM",
        parent_electrolyte="2M ZnSO4",
        parent_salt="ZnSO4",
        parent_molarity=2.0,
        target_electrolyte="3M Zn(OTf)2",
        target_electrolyte_salt="Zn(OTf)2",
        target_salt_molarity=3.0,
        scaling_factor=1.25,
        shifted_anchor_conc=31.25,
        anchor_unit="mM",
        min_conc=10.0,
        max_conc=50.0,
        solubility_limit_mM=60.0,
        solubility_ceiling_mM=48.0,
        is_capped_by_solubility=True,
        electrolyte_adjustment_rationale="Zn2+ desolvation sheath restructuring and dipole coordination",
        functional_groups=["hydroxyl", "ether"],
    )

    doe_plan = DoEPlan(
        plan_id="DOE_PLAN_001",
        additive_name="Triethyl Phosphate",
        target_electrolyte_salt="Zn(OTf)2",
        target_salt_default_molarity=3.0,
        target_salt_molarity_range=[1.0, 4.0],
        method="sobol",
        anchor=anchor,
        parameters=[],
        formulations=[
            FormulationPoint(sample_id="SMP_01", additive_conc_mM=20.0, salt_conc_M=2.5, point_type="corner"),
            FormulationPoint(sample_id="SMP_02", additive_conc_mM=31.25, salt_conc_M=3.0, point_type="center"),
            FormulationPoint(sample_id="SMP_03", additive_conc_mM=45.0, salt_conc_M=3.5, point_type="corner"),
        ],
        electrolyte_adjustment_rationale="Solvation coordination tuning",
    )

    vials = [
        RoboticVial(
            vial_id=f"A{i}",
            rack_format="24-vial rack",
            row="A",
            col=i,
            additive_conc_mM=float(15 * i),
            salt_conc_M=2.0 + 0.3 * i,
            target_volume_uL=1000.0,
            additive_stock_uL=float(100 * i),
            salt_stock_uL=500.0,
            water_uL=1000.0 - float(100 * i) - 500.0,
            slot=2,
            aspiration_rate_ul_s=40.0,
            dispense_rate_ul_s=45.0,
        )
        for i in range(1, 6)
    ]

    sched = DispensingSchedule(
        schedule_id="SCHED_001",
        target_electrolyte_salt="Zn(OTf)2",
        electrolyte_adjustment_rationale="Solvation coordination tuning",
        rack_format="24-vial rack",
        total_vials=5,
        total_volume_per_vial_uL=1000.0,
        additive_stock_conc_mM=200.0,
        salt_stock_conc_M=5.0,
        salt_stock_name="Zn(OTf)2 5M Stock",
        vials=vials,
        ot2_deck_slot=2,
        default_aspiration_rate_ul_s=40.0,
        default_dispense_rate_ul_s=45.0,
    )

    # Symmetric cell analysis report for champion
    champion_report = ElectrochemicalAnalysisReport(
        sample_id="SMP_02",
        file_source="smp_02_cycling.mpr",
        technique="galvanostatic_symmetric",
        geometry=ElectrodeGeometry(area_cm2=1.13, anode_material="Zn foil"),
        processed_data=NormalizedElectrochemicalData(
            time_s=[0.0, 3600.0, 7200.0],
            voltage_v=[0.02, -0.02, 0.02],
            current_ma=[1.13, -1.13, 1.13],
            current_density_ma_cm2=[1.0, -1.0, 1.0],
            capacity_mah=[0.5, 0.5, 0.5],
        ),
        symmetric_cell=SymmetricCellAnalysis(
            total_cycles=92,
            total_lifespan_hours=185.5,
            mean_overpotential_mv=42.1,
            mean_hysteresis_mv=45.0,
            failure_mode="dendritic_short",
            short_circuit_detected=True,
            soft_short_detected=False,
            failure_cycle=92,
            failure_time_hours=185.5,
            active_cycling_metrics={
                "active_lifespan_hours": 185.5,
                "mean_overpotential_mv": 42.1,
                "mean_hysteresis_mv": 45.0,
                "active_cycles": 92,
            },
            total_test_summary={
                "failure_mode": "dendritic_short",
                "short_circuit_detected": True,
                "failure_time_hours": 185.5,
            },
        ),
    )

    cell_1 = FormulatedCellResult(
        sample_id="SMP_01",
        vial_id="A1",
        additive_conc_mM=20.0,
        salt_conc_M=2.5,
        performance_score=0.742,
        is_pareto_optimal=False,
        iteration_round=1,
    )
    cell_2 = FormulatedCellResult(
        sample_id="SMP_02",
        vial_id="A2",
        additive_conc_mM=31.25,
        salt_conc_M=3.0,
        performance_score=0.915,
        is_pareto_optimal=True,
        iteration_round=1,
        analysis_report=champion_report,
    )
    cell_3 = FormulatedCellResult(
        sample_id="SMP_03",
        vial_id="A3",
        additive_conc_mM=45.0,
        salt_conc_M=3.5,
        performance_score=0.860,
        is_pareto_optimal=True,
        iteration_round=2,
    )

    campaign = CampaignResult(
        campaign_id="CAMP_EXP_001",
        target_salt="Zn(OTf)2",
        formulation_plan=doe_plan,
        dispensing_schedule=sched,
        cell_results=[cell_1, cell_2, cell_3],
        pareto_optimal_candidates=[cell_2, cell_3],
        best_candidate=cell_2,
        output_dir="./test_output",
        created_at="2026-10-15T18:00:00Z",
        iteration_round=2,
        total_iterations=2,
        history=[
            {"iteration_round": 1, "new_samples": 2, "total_cells": 2, "best_sample_id": "SMP_02", "best_score": 0.915},
            {"iteration_round": 2, "new_samples": 1, "total_cells": 3, "best_sample_id": "SMP_02", "best_score": 0.915},
        ],
    )
    return campaign


def test_generate_campaign_summary_xlsx_five_sheets(sample_campaign):
    """
    Verify generate_campaign_summary_xlsx produces a valid OpenXML .xlsx archive
    containing exactly the 5 cohesive, publication-structured worksheets:
      1_Executive_Overview, 2_Literature_Baseline, 3_Robotic_Dispensing,
      4_Evaluated_Cells, 5_Diagnostic_Summary.
    """
    xlsx_bytes = generate_campaign_summary_xlsx(sample_campaign)
    assert len(xlsx_bytes) > 0

    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as z:
        # Check OpenXML core package structure
        assert "[Content_Types].xml" in z.namelist()
        assert "_rels/.rels" in z.namelist()
        assert "xl/workbook.xml" in z.namelist()
        assert "xl/styles.xml" in z.namelist()

        # Parse workbook.xml to inspect sheet definitions
        wb_xml = z.read("xl/workbook.xml")
        root = ET.fromstring(wb_xml)
        ns = {"ns": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        sheets = root.findall(".//ns:sheet", ns)
        sheet_names = [s.attrib["name"] for s in sheets]

        expected_sheets = [
            "1_Executive_Overview",
            "2_Literature_Baseline",
            "3_Robotic_Dispensing",
            "4_Evaluated_Cells",
            "5_Diagnostic_Summary",
        ]
        assert sheet_names == expected_sheets

        # Sheet 1: Executive Overview
        s1 = z.read("xl/worksheets/sheet1.xml").decode("utf-8")
        assert "CAMP_EXP_001" in s1
        assert "Zn(OTf)2" in s1
        assert "SMP_02" in s1
        assert "0.915" in s1

        # Sheet 2: Literature Baseline
        s2 = z.read("xl/worksheets/sheet2.xml").decode("utf-8")
        assert "Triethyl Phosphate" in s2
        assert "ZnSO4" in s2
        assert "25" in s2
        assert "1.25" in s2
        assert "48" in s2  # Delaney ESOL ceiling
        assert "desolvation sheath" in s2

        # Sheet 3: Robotic Dispensing
        s3 = z.read("xl/worksheets/sheet3.xml").decode("utf-8")
        assert "A1" in s3
        assert "A5" in s3
        assert "24-vial rack" in s3

        # Sheet 4: Evaluated Cells
        s4 = z.read("xl/worksheets/sheet4.xml").decode("utf-8")
        assert "SMP_01" in s4
        assert "SMP_02" in s4
        assert "SMP_03" in s4
        assert "Dendritic Short Circuit" in s4
        assert "dendritic_short" not in s4

        # Sheet 5: Diagnostic Summary
        s5 = z.read("xl/worksheets/sheet5.xml").decode("utf-8")
        assert "SMP_02" in s5
        assert "galvanostatic_symmetric" in s5
        assert "185.5" in s5
        assert "42.1" in s5


def test_generate_campaign_summary_docx_five_sections_and_tables(sample_campaign):
    """
    Verify generate_campaign_summary_docx produces a valid OpenXML .docx document
    containing all 5 formal numbered sections and structured report tables.
    """
    docx_bytes = generate_campaign_summary_docx(sample_campaign)
    assert len(docx_bytes) > 0

    with zipfile.ZipFile(io.BytesIO(docx_bytes)) as z:
        assert "[Content_Types].xml" in z.namelist()
        assert "_rels/.rels" in z.namelist()
        assert "word/document.xml" in z.namelist()

        doc_xml = z.read("word/document.xml")
        root = ET.fromstring(doc_xml)  # Validates XML syntax
        xml_text = doc_xml.decode("utf-8")

        # Verify all 5 formal numbered headings
        assert "1. Executive Summary &amp; Autonomous MAP Campaign Overview" in xml_text or "1. Executive Summary" in xml_text
        assert "2. Module 1 Literature Mining, Delaney ESOL Solubility Capping &amp; Scaling" in xml_text or "2. Module 1" in xml_text
        assert "3. Module 2 DoE Formulation Matrix &amp; Opentrons OT-2 Pipetting Protocol" in xml_text or "3. Module 2" in xml_text
        assert "4. Module 3 Battery Cycling Evaluation, Polarization &amp; Failure Diagnostics" in xml_text or "4. Module 3" in xml_text
        assert "5. Top Recommended Formulation &amp; Future Screening Recommendations" in xml_text or "5. Top Recommended" in xml_text

        # Verify structured OpenXML tables exist (<w:tbl>)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        tables = root.findall(".//w:tbl", ns)
        assert len(tables) >= 5, f"Expected at least 5 structured tables in DOCX, found {len(tables)}"

        # Verify key narrative contents
        assert "CAMP_EXP_001" in xml_text
        assert "Zn(OTf)2" in xml_text
        assert "SMP_02" in xml_text
        assert "Triethyl Phosphate" in xml_text
        assert "Dendritic Short Circuit" in xml_text
        assert "dendritic_short" not in xml_text


def test_generate_campaign_summary_txt_structure(sample_campaign):
    """
    Verify generate_campaign_summary_txt generates the cohesive narrative
    across all 5 sections in clean text format.
    """
    txt_str = generate_campaign_summary_txt(sample_campaign)
    assert "SECTION 1: EXECUTIVE SUMMARY & AUTONOMOUS MAP CAMPAIGN OVERVIEW" in txt_str
    assert "SECTION 2: MODULE 1 LITERATURE MINING, DELANEY ESOL SOLUBILITY CAPPING & SCALING" in txt_str
    assert "SECTION 3: MODULE 2 DoE FORMULATION MATRIX & OPENTRONS OT-2 PIPETTING PROTOCOL" in txt_str
    assert "SECTION 4: MODULE 3 BATTERY CYCLING EVALUATION, POLARIZATION & FAILURE DIAGNOSTICS" in txt_str
    assert "SECTION 5: TOP RECOMMENDED FORMULATION & FUTURE SCREENING RECOMMENDATIONS" in txt_str
    assert "CAMP_EXP_001" in txt_str
    assert "SMP_02" in txt_str
    assert "Dendritic Short Circuit" in txt_str
    assert "dendritic_short" not in txt_str


def test_generate_campaign_summary_xlsx_adaptive_techniques():
    """
    Verify Sheet 5 (5_Diagnostic_Summary) adapts dynamically across different
    electrochemical techniques (asymmetric, full-cell, CV, LSV, EIS).
    """
    # 1. Asymmetric Half Cell
    asym_report = ElectrochemicalAnalysisReport(
        sample_id="ASYM_01",
        file_source="asym.mpr",
        technique="galvanostatic_asymmetric",
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=[0.0, 100.0],
            voltage_v=[0.0, 0.5],
            current_ma=[1.0, 1.0],
            current_density_ma_cm2=[1.0, 1.0],
            capacity_mah=[0.1, 0.1],
        ),
        asymmetric_cell=AsymmetricHalfCellAnalysis(
            total_cycles=50,
            average_ce_percent=99.2,
            final_ce_percent=99.5,
            cumulative_capacity_mah_cm2=50.0,
            mean_nucleation_overpotential_mv=18.5,
        ),
    )
    anchor = ConcentrationAnchor(
        additive_name="Glucose",
        published_concentration=10.0,
        parent_electrolyte="2M ZnSO4",
        parent_salt="ZnSO4",
        parent_molarity=2.0,
        target_electrolyte="2M ZnSO4",
        target_electrolyte_salt="ZnSO4",
        target_salt_molarity=2.0,
        scaling_factor=1.0,
        shifted_anchor_conc=10.0,
        min_conc=5.0,
        max_conc=20.0,
        electrolyte_adjustment_rationale="Baseline",
    )
    doe_plan = DoEPlan(
        plan_id="DOE_002",
        additive_name="Glucose",
        target_electrolyte_salt="ZnSO4",
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=[1.0, 3.0],
        method="lhs",
        anchor=anchor,
        parameters=[],
        formulations=[],
        electrolyte_adjustment_rationale="Baseline",
    )
    sched = DispensingSchedule(
        schedule_id="SCHED_002",
        target_electrolyte_salt="ZnSO4",
        electrolyte_adjustment_rationale="Baseline",
        rack_format="24-vial rack",
        total_vials=0,
        total_volume_per_vial_uL=1000.0,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=2.0,
        salt_stock_name="ZnSO4 Stock",
        vials=[],
    )
    cand = FormulatedCellResult(
        sample_id="ASYM_01",
        vial_id="A1",
        additive_conc_mM=10.0,
        salt_conc_M=2.0,
        performance_score=0.99,
        analysis_report=asym_report,
    )
    campaign = CampaignResult(
        campaign_id="CAMP_ASYM",
        target_salt="ZnSO4",
        formulation_plan=doe_plan,
        dispensing_schedule=sched,
        cell_results=[cand],
        best_candidate=cand,
        output_dir="./test_output",
    )

    xlsx_bytes = generate_campaign_summary_xlsx(campaign)
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as z:
        s5 = z.read("xl/worksheets/sheet5.xml").decode("utf-8")
        assert "Coulombic Efficiency" in s5
        assert "Nucleation Overpotential" in s5

    # 2. CV
    cv_report = ElectrochemicalAnalysisReport(
        sample_id="CV_01",
        file_source="cv.mpr",
        technique="cv",
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=[0.0, 10.0],
            voltage_v=[-0.2, 0.2],
            current_ma=[-1.0, 1.0],
            current_density_ma_cm2=[-1.0, 1.0],
            capacity_mah=[0.0, 0.0],
        ),
        cv=CVAnalysis(
            anodic_peak_potential_epa_v=0.15,
            cathodic_peak_potential_epc_v=-0.12,
            peak_separation_delta_ep_mv=270.0,
            anodic_peak_current_ipa_ma=5.2,
            cathodic_peak_current_ipc_ma=-4.8,
        ),
    )
    cand.sample_id = "CV_01"
    cand.analysis_report = cv_report
    xlsx_bytes_cv = generate_campaign_summary_xlsx(campaign)
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes_cv)) as z:
        s5 = z.read("xl/worksheets/sheet5.xml").decode("utf-8")
        assert "Peak Potential Separation" in s5
        assert "270" in s5


def test_generate_campaign_summary_empty_and_none_safe():
    """
    Verify report generators handle empty campaigns or None attributes gracefully
    without raising unhandled exceptions or generating corrupted XML.
    """
    anchor = ConcentrationAnchor(
        additive_name="None",
        published_concentration=0.0,
        parent_electrolyte="2M ZnSO4",
        parent_salt="ZnSO4",
        parent_molarity=2.0,
        target_electrolyte="2M ZnSO4",
        target_electrolyte_salt="ZnSO4",
        target_salt_molarity=2.0,
        scaling_factor=1.0,
        shifted_anchor_conc=0.0,
        min_conc=0.0,
        max_conc=0.0,
        electrolyte_adjustment_rationale="None",
    )
    doe_plan = DoEPlan(
        plan_id="DOE_EMPTY",
        additive_name="None",
        target_electrolyte_salt="ZnSO4",
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=[1.0, 3.0],
        method="lhs",
        anchor=anchor,
        parameters=[],
        formulations=[],
        electrolyte_adjustment_rationale="None",
    )
    sched = DispensingSchedule(
        schedule_id="SCHED_EMPTY",
        target_electrolyte_salt="ZnSO4",
        electrolyte_adjustment_rationale="None",
        rack_format="24-vial rack",
        total_vials=0,
        total_volume_per_vial_uL=1000.0,
        additive_stock_conc_mM=0.0,
        salt_stock_conc_M=0.0,
        salt_stock_name="Stock",
        vials=[],
    )
    campaign = CampaignResult(
        campaign_id="CAMP_EMPTY",
        target_salt="ZnSO4",
        formulation_plan=doe_plan,
        dispensing_schedule=sched,
        cell_results=[],
        best_candidate=None,
        output_dir="./test_output",
        history=[],
    )

    xlsx = generate_campaign_summary_xlsx(campaign)
    assert len(xlsx) > 0
    with zipfile.ZipFile(io.BytesIO(xlsx)) as z:
        wb_xml = z.read("xl/workbook.xml")
        ET.fromstring(wb_xml)
        for i in range(1, 6):
            s_xml = z.read(f"xl/worksheets/sheet{i}.xml")
            ET.fromstring(s_xml)

    docx = generate_campaign_summary_docx(campaign)
    assert len(docx) > 0
    with zipfile.ZipFile(io.BytesIO(docx)) as z:
        doc_xml = z.read("word/document.xml")
        ET.fromstring(doc_xml)

    txt = generate_campaign_summary_txt(campaign)
    assert "SECTION 1" in txt
    assert "END OF LABORATORY EXPERIMENT DOSSIER" in txt


# ==============================================================================
# 10. Stage 3 T5 Regression Tests (A5-01, A5-02, A5-06, A5-07, A5-08, A5-10, A5-11 RNG)
# ==============================================================================


def test_a5_01_landt_single_capacity_no_quadratic_explosion(tmp_path):
    """
    A5-01: Single generic Capacity column must be unrolled/differenced BEFORE polarity
    splitting so Landt 20 h template yields ~22.6 mAh total throughput (not 237.5 mAh)
    and ~1.0 mAh/cm^2 per cycle across all 10 cycles.
    """
    import openpyxl
    from analysis.parsers.template_generators import generate_template_landt_csv

    # 1. Landt 20 h CSV template roundtrip
    csv_path = tmp_path / "landt_20h.csv"
    csv_path.write_bytes(generate_template_landt_csv(duration_hours=20.0))

    raw = parse_cycler_file(csv_path)
    norm = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.13097)).process(
        raw, auto_trim_rest=False
    )
    assert norm.metadata["capacity_mode"] == "unrolled_manufacturer"
    assert norm.capacity_mah[-1] == pytest.approx(22.601, abs=0.15)
    assert norm.capacity_mah[-1] < 30.0  # Regression guard against 237.5 mAh explosion

    symm = SymmetricCellAnalyzer().analyze(norm)
    assert symm.total_cycles == 10
    for m in symm.cycle_metrics:
        assert m.areal_capacity_mah_cm2 == pytest.approx(1.0, abs=0.05)

    # 2. Excel single-column resetting Capacity(mAh)
    xlsx_path = tmp_path / "resetting_single_cap.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Record"
    ws.append(["Time(s)", "Voltage(V)", "Current(mA)", "Capacity(mAh)"])
    # Cycle 1 charge (0 -> 1.0 mAh) + discharge (resets 0 -> 1.0 mAh)
    for k in range(11):
        ws.append([k * 360.0, 0.035, 1.0, k * 0.1])
    for k in range(11):
        ws.append([3600.0 + (k + 1) * 360.0, -0.035, -1.0, k * 0.1])
    # Cycle 2 charge (resets 0 -> 1.0 mAh)
    for k in range(11):
        ws.append([7560.0 + (k + 1) * 360.0, 0.035, 1.0, k * 0.1])
    wb.save(xlsx_path)
    wb.close()

    raw_xl = parse_cycler_file(xlsx_path)
    norm_xl = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0)).process(
        raw_xl, auto_trim_rest=False
    )
    assert norm_xl.capacity_mah[-1] == pytest.approx(3.0, abs=0.05)

    # 3. Signed BioLogic (Q-Qo)/mA.h single column
    mpt_path = tmp_path / "signed_q_qo.csv"
    mpt_path.write_text(
        "time/s,Ewe/V,I/mA,(Q-Qo)/mA.h\n"
        "0,1.2,1.0,0.0\n"
        "1800,1.4,1.0,0.5\n"
        "3600,1.6,1.0,1.0\n"
        "5400,1.4,-1.0,0.5\n"
        "7200,1.2,-1.0,0.0\n"
        "9000,1.1,-1.0,-0.5\n",
        encoding="utf-8",
    )
    raw_signed = parse_cycler_file(mpt_path)
    assert raw_signed.capacity_charge_mah[-1] == pytest.approx(1.0, abs=1e-4)
    assert raw_signed.capacity_discharge_mah[-1] == pytest.approx(1.5, abs=1e-4)

    # 4. Normalizer sanity cross-check falls back to trapezoidal on 20x corrupt manufacturer capacity
    corrupt_raw = CyclerRawData(
        time_s=[0.0, 1800.0, 3600.0],
        voltage_v=[1.2, 1.3, 1.4],
        current_ma=[1.0, 1.0, 1.0],
        capacity_charge_mah=[0.0, 10.0, 20.0],  # 20x true 1.0 mAh
        capacity_discharge_mah=[0.0, 0.0, 0.0],
    )
    norm_corrupt = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0)).process(
        corrupt_raw, auto_trim_rest=False
    )
    assert norm_corrupt.metadata["capacity_mode"] == "numerical_trapezoidal"
    assert "capacity_sanity_warning" in norm_corrupt.metadata
    assert norm_corrupt.capacity_mah[-1] == pytest.approx(1.0, abs=1e-4)


def test_a5_02_channel_aware_unit_detection_and_unit_row_guard(tmp_path):
    """
    A5-02: Channel-aware detect_channel_unit handles compound units before bare units,
    Greek mu (U+03BC), 'Max Current (A)', 'Capacity (Ah/kg)', 'Sample A Voltage (mV)',
    and parsers never pass Row 1 data ('Step A') into detect_channel_unit when next_is_unit is False.
    """
    from analysis.parsers.base import detect_channel_unit

    assert detect_channel_unit("Q charge/A.h") == "ah"
    assert detect_channel_unit("Q charge/A.h", channel="capacity_charge") == "ah"
    assert detect_channel_unit("Q charge/mA.h") == "mah"
    assert detect_channel_unit("Max Current (A)") == "a"
    assert detect_channel_unit("Max Current (A)", channel="current") == "a"
    assert detect_channel_unit("Current (\u03bcA)") == "ua"  # Greek small mu U+03BC
    assert detect_channel_unit("Current (\u03bcA)", channel="current") == "ua"
    assert detect_channel_unit("Capacity (Ah/kg)") == "ah/kg"
    assert detect_channel_unit("Capacity (Ah/kg)", channel="capacity") == "ah/kg"
    assert detect_channel_unit("Sample A Voltage (mV)") == "mv"
    assert detect_channel_unit("Sample A Voltage (mV)", channel="voltage") == "mv"

    # End-to-end CSV with BioLogic Q charge/A.h, Greek μA, Max Current (A), and Row 1 "Step A"
    csv_path = tmp_path / "tricky_units.csv"
    csv_path.write_text(
        "Time(s),Sample A Voltage (mV),Current (\u03bcA),Q charge/A.h,Step\n"
        "0,1200,5000,0.000,Step A\n"
        "60,1250,5000,0.010,Step A\n",
        encoding="utf-8",
    )
    raw = parse_cycler_file(csv_path)
    assert raw.metadata["has_unit_row"] is False
    assert raw.voltage_v == pytest.approx([1.2, 1.25], abs=1e-4)
    assert raw.current_ma == pytest.approx([5.0, 5.0], abs=1e-4)
    assert raw.capacity_charge_mah == pytest.approx([0.0, 10.0], abs=1e-4)

    # Ah/kg equals mAh/g (must NOT be multiplied by 1000) and marks capacity_is_specific
    ah_kg_csv = tmp_path / "ah_kg_summary.csv"
    ah_kg_csv.write_text(
        "Cycle,Capacity (Ah/kg)\n"
        "1,170.0\n"
        "2,165.0\n",
        encoding="utf-8",
    )
    raw_ah_kg = parse_cycler_file(ah_kg_csv)
    assert raw_ah_kg.metadata["capacity_is_specific"] is True
    assert raw_ah_kg.capacity_discharge_mah == pytest.approx([170.0, 165.0], abs=1e-4)


def test_a5_02_quoted_csv_dates_durations_numeric_cleaning(tmp_path):
    """
    A5-02: RFC-4180 quoted CSVs parse cleanly, EU calendar dates crossing day 12->13
    do not jump backwards, Neware multi-day 'd hh:mm:ss' durations parse accurately,
    and clean_numeric_cell handles thousands commas & rejects non-finite floats.
    """
    from analysis.parsers.base import clean_numeric_cell, parse_duration_to_seconds

    # 1. clean_numeric_cell edge cases
    assert clean_numeric_cell("1,200") == 1200.0
    assert clean_numeric_cell("1,200,500") == 1200500.0
    assert clean_numeric_cell("1 200,5") == 1200.5
    assert clean_numeric_cell("1,200.5") == 1200.5
    assert clean_numeric_cell("1.200,5") == 1200.5
    assert clean_numeric_cell("120,5") == 120.5
    assert clean_numeric_cell("0,005") == 0.005
    assert clean_numeric_cell(float("inf")) is None
    assert clean_numeric_cell(float("-inf")) is None
    assert clean_numeric_cell(float("nan")) is None
    assert clean_numeric_cell("inf") is None
    assert clean_numeric_cell("-Infinity") is None
    assert clean_numeric_cell(True) == 1.0
    assert clean_numeric_cell(False) == 0.0

    # 2. Neware multi-day duration strings
    assert parse_duration_to_seconds("1 02:30:00") == pytest.approx(95400.0)
    assert parse_duration_to_seconds("2d 01:00:00.5") == pytest.approx(176400.5)

    # 3. Quoted RFC-4180 CSV with quoted thousands-comma cell
    quoted_csv = tmp_path / "quoted_rfc4180.csv"
    quoted_csv.write_text(
        '"Time(s)","Voltage(V)","Current(mA)"\n'
        '"0.0","1.20","10.0"\n'
        '"1,200.5","1.25","10.0"\n',
        encoding="utf-8",
    )
    parser = AsciiCyclerParser()
    assert parser.can_parse(quoted_csv) is True
    raw_q = parser.parse(quoted_csv)
    assert raw_q.time_s == pytest.approx([0.0, 1200.5])
    assert raw_q.voltage_v == pytest.approx([1.20, 1.25])

    # 4. European calendar dates crossing day 12 -> 13 (+1 day, not -87 days)
    eu_csv = tmp_path / "eu_dates.csv"
    eu_csv.write_text(
        "Date_Time,Voltage(V),Current(mA)\n"
        "12/09/2026 00:00:00,1.20,1.0\n"
        "13/09/2026 00:00:00,1.25,1.0\n"
        "14/09/2026 00:00:00,1.30,1.0\n",
        encoding="utf-8",
    )
    raw_eu = parse_cycler_file(eu_csv)
    assert raw_eu.metadata["inferred_date_format"] == "%d/%m/%Y"
    assert raw_eu.time_s == pytest.approx([0.0, 86400.0, 172800.0])

    # 5. Neware multi-day durations inside CSV
    neware_dur_csv = tmp_path / "neware_multiday.csv"
    neware_dur_csv.write_text(
        "Time,Voltage(V),Current(mA)\n"
        "0 00:00:00,1.20,1.0\n"
        "1 02:30:00,1.25,1.0\n",
        encoding="utf-8",
    )
    raw_nd = parse_cycler_file(neware_dur_csv)
    assert raw_nd.time_s == pytest.approx([0.0, 95400.0])


def test_a5_02_cycle_summary_no_fabricated_ce_and_no_double_mass_division(tmp_path):
    """
    A5-02: Capacity-only cycle summaries must NEVER fabricate 99.5% CE or synthetic
    charge capacity, and already-specific mAh/g summaries must NOT be divided by active_mass_mg again.
    """
    import openpyxl

    # ASCII 2-column summary
    csv_path = tmp_path / "summary_no_ce.csv"
    csv_path.write_text(
        "Cycle,Capacity(mAh/g)\n"
        "1,170.0\n"
        "2,165.0\n"
        "3,160.0\n",
        encoding="utf-8",
    )
    raw_csv = parse_cycler_file(csv_path)
    assert raw_csv.metadata["is_cycle_summary"] is True
    assert raw_csv.metadata["capacity_is_specific"] is True
    assert raw_csv.coulombic_efficiency is None
    assert "summary_coulombic_efficiency" not in raw_csv.metadata
    assert raw_csv.capacity_charge_mah is None

    norm_csv = ElectrochemicalNormalizer(
        ElectrodeGeometry(area_cm2=1.0, active_mass_mg=2.0)
    ).process(raw_csv, auto_trim_rest=False)
    assert norm_csv.coulombic_efficiency is None
    assert norm_csv.specific_capacity_mah_g == pytest.approx([170.0, 165.0, 160.0])
    assert norm_csv.capacity_mah == pytest.approx([0.34, 0.33, 0.32], abs=1e-4)

    # Excel 2-column summary
    xlsx_path = tmp_path / "summary_no_ce.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Cycle", "Capacity(mAh/g)"])
    ws.append([1, 170.0])
    ws.append([2, 165.0])
    wb.save(xlsx_path)
    wb.close()

    raw_xl = parse_cycler_file(xlsx_path)
    assert raw_xl.metadata["capacity_is_specific"] is True
    assert raw_xl.coulombic_efficiency is None
    assert raw_xl.capacity_charge_mah is None
    norm_xl = ElectrochemicalNormalizer(
        ElectrodeGeometry(area_cm2=1.0, active_mass_mg=2.0)
    ).process(raw_xl, auto_trim_rest=False)
    assert norm_xl.specific_capacity_mah_g == pytest.approx([170.0, 165.0])


def test_a5_07_excel_hardening_handle_close_multisheet_truncation_and_xml_streaming(tmp_path):
    """
    A5-07: Verifies openpyxl handle closure in finally:, multi-sheet fallback past metadata sheet,
    explicit truncation metadata instead of silent 50k cap, streaming XML rich-text <is>//t,
    missing cell 'r' attributes, Excel serial dates, and XML size/XXE guards.
    """
    import openpyxl
    import zipfile

    # 1. Default max_rows exceeds 50,000 (no silent 50k chop)
    assert ExcelCyclerParser.DEFAULT_MAX_ROWS > 50_000

    # 2. openpyxl closes handle in finally: on failed parse (Windows unlink succeeds)
    bad_xlsx = tmp_path / "invalid_no_headers.xlsx"
    wb_bad = openpyxl.Workbook()
    ws_bad = wb_bad.active
    ws_bad.append(["MetadataKey", "MetadataValue"])
    ws_bad.append(["Operator", "Alice"])
    wb_bad.save(bad_xlsx)
    wb_bad.close()

    parser = ExcelCyclerParser()
    with pytest.raises(ValueError):
        parser.parse(bad_xlsx)
    bad_xlsx.unlink()  # Would fail with PermissionError on Windows if wb handle leaked
    assert not bad_xlsx.exists()

    # 3. Multi-sheet workbook: skips "Data_Info" metadata sheet and parses "Test_Log"
    multi_xlsx = tmp_path / "multisheet_info_first.xlsx"
    wb_m = openpyxl.Workbook()
    ws_info = wb_m.active
    ws_info.title = "Data_Info"
    ws_info.append(["Device", "Arbin BT-2000"])
    ws_info.append(["Cell", "Zn-Zn-01"])
    ws_data = wb_m.create_sheet("Test_Log")
    ws_data.append(["Time(s)", "Voltage(V)", "Current(mA)"])
    for k in range(25):
        ws_data.append([float(k * 60), 0.035, 1.0])
    wb_m.save(multi_xlsx)
    wb_m.close()

    raw_multi = ExcelCyclerParser().parse(multi_xlsx)
    assert raw_multi.metadata["sheet_name"] == "Test_Log"
    assert raw_multi.metadata["truncated"] is False
    assert len(raw_multi.time_s) == 25

    # Explicit truncation flag & warning when max_rows exceeded
    raw_trunc = ExcelCyclerParser(max_rows=10).parse(multi_xlsx)
    assert raw_trunc.metadata["truncated"] is True
    assert "truncation_warning" in raw_trunc.metadata
    assert len(raw_trunc.time_s) == 9  # 1 header row + 9 data rows = 10 rows read

    # 4. Streaming XML fallback: rich-text <is><r><t>, missing 'r' attrs, and Excel serial dates
    types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '</Types>'
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Record" sheetId="1" r:id="rId1"/></sheets>'
        '</workbook>'
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="22"/></cellXfs>'
        '</styleSheet>'
    )
    # Note: rich-text inlineStr header, missing r= on data cells, and Excel serial dates
    # 46061.5 and 46061.5 + 60/86400 (exactly 60 seconds apart)
    t1_serial = 46061.5
    t2_serial = 46061.5 + (60.0 / 86400.0)
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData>'
        '<row r="1">'
        '<c r="A1" t="inlineStr"><is><r><t>Date</t></r><r><t>_Time</t></r></is></c>'
        '<c r="B1" t="inlineStr"><is><r><t>Voltage</t></r><r><t>(V)</t></r></is></c>'
        '<c r="C1" t="inlineStr"><is><r><t>Current</t></r><r><t>(mA)</t></r></is></c>'
        '</row>'
        f'<row r="2"><c s="1"><v>{t1_serial:.12f}</v></c><c><v>1.25</v></c><c><v>2.5</v></c></row>'
        f'<row r="3"><c s="1"><v>{t2_serial:.12f}</v></c><c><v>1.30</v></c><c><v>2.5</v></c></row>'
        '</sheetData>'
        '</worksheet>'
    )
    xml_xlsx = tmp_path / "richtext_serial.xlsx"
    with zipfile.ZipFile(xml_xlsx, "w") as zf:
        zf.writestr("[Content_Types].xml", types_xml)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/styles.xml", styles_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)

    raw_xml = ExcelCyclerParser()._parse_with_builtin_zip(xml_xlsx)
    assert raw_xml.time_s == pytest.approx([0.0, 60.0], abs=0.01)
    assert raw_xml.voltage_v == pytest.approx([1.25, 1.30])
    assert raw_xml.current_ma == pytest.approx([2.5, 2.5])

    # Decompressed XML size cap rejection
    with pytest.raises(ValueError, match="exceeds safety limit"):
        ExcelCyclerParser(max_xml_bytes=128)._parse_with_builtin_zip(xml_xlsx)

    # XXE DOCTYPE rejection
    xxe_xlsx = tmp_path / "xxe_test.xlsx"
    with zipfile.ZipFile(xxe_xlsx, "w") as zf:
        zf.writestr("[Content_Types].xml", types_xml)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "bad">]><worksheet/>',
        )
    with pytest.raises(ValueError, match="Unsafe XML declaration"):
        ExcelCyclerParser()._parse_with_builtin_zip(xxe_xlsx)


def _build_mpr_file(
    col_ids: list[int],
    dtype_spec: list[tuple[str, str]],
    rows: list[tuple],
    leading_pad: bytes = b"",
    version: int = 3,
) -> bytes:
    """Helper to construct an authentic modular BioLogic EC-Lab .mpr binary file."""
    import struct
    from analysis.parsers.third_party.biologic_mpr import mpr_label

    n_pts = len(rows)
    n_cols = len(col_ids)
    col_bytes = np.array(col_ids, dtype="<u2").tobytes()
    header_prefix = struct.pack("<IB", n_pts, n_cols) + col_bytes
    pad_len = max(0, 405 - len(header_prefix))
    rec_bytes = np.array(rows, dtype=np.dtype(dtype_spec)).tobytes()
    mod_data = header_prefix + (b"\x00" * pad_len) + rec_bytes

    shortname = b"VMP data  "
    longname = b"VMP data                 "
    mod_hdr = b"MODULE" + shortname + longname + struct.pack("<II", len(mod_data), version) + b"01/01/26"
    return mpr_label + leading_pad + mod_hdr + mod_data


def test_a5_08_mpr_eis_half_cycle_sign_resync_mode_and_bounds(tmp_path):
    """
    A5-08: Verifies EIS-only .mpr primary decoding, half cycle -> (hc // 2 + 1),
    Im(Z) sign convention metadata, resync off-by-6 fix, 2-bit mode flag preservation,
    and strict binary bounds checks in biologic_mpr & legacy VMP fallback.
    """
    import struct
    from analysis.parsers.third_party.biologic_mpr import (
        mpr_label,
        read_mpr_modules,
        decode_mpr_data_module,
    )

    # 1. EIS-only authentic .mpr (freq/Hz=32, Re(Z)/Ohm=37, -Im(Z)/Ohm=38) — no Ewe/time!
    eis_bytes = _build_mpr_file(
        col_ids=[32, 37, 38],
        dtype_spec=[("freq", "<f4"), ("re", "<f4"), ("neg_im", "<f4")],
        rows=[(100000.0, 5.2, 0.4), (1000.0, 12.5, 6.8), (1.0, 28.0, 15.0)],
    )
    eis_path = tmp_path / "peis_only.mpr"
    eis_path.write_bytes(eis_bytes)

    raw_eis = MprCyclerParser().parse(eis_path)
    assert "galvani/cellpy" in raw_eis.metadata["parser"]
    assert len(raw_eis.z_real_ohm) == 3
    assert raw_eis.frequency_hz == pytest.approx([100000.0, 1000.0, 1.0], rel=1e-4)
    assert raw_eis.z_real_ohm == pytest.approx([5.2, 12.5, 28.0], rel=1e-4)
    assert raw_eis.z_imag_ohm == pytest.approx([0.4, 6.8, 15.0], rel=1e-4)
    assert raw_eis.metadata["z_imag_sign_convention"] == "negative_imag"

    # Also verify positive_imag recording when source key is Im(Z)/Ohm
    pos_im_raw = MprCyclerParser()._build_from_decoded_dict(
        {
            "freq/Hz": np.array([1000.0, 10.0]),
            "Re(Z)/Ohm": np.array([10.0, 20.0]),
            "Im(Z)/Ohm": np.array([-3.0, -8.0]),
        },
        filename="pos_im.mpr",
        module_names=["VMP data"],
    )
    assert pos_im_raw.metadata["z_imag_sign_convention"] == "positive_imag"

    # 2. half cycle -> hc // 2 + 1 AND 2-bit mode flag [0, 1, 2, 3] AND resync after alignment shift
    gcpl_bytes = _build_mpr_file(
        col_ids=[1, 4, 6, 8, 212],  # mode(1), time/s(4), Ewe/V(6), I/mA(8), half cycle(212)
        dtype_spec=[("flags", "u1"), ("t", "<f8"), ("v", "<f4"), ("i", "<f4"), ("hc", "<u4")],
        rows=[
            (0x00, 0.0, 1.20, 1.0, 0),
            (0x01, 60.0, 1.30, 1.0, 1),
            (0x02, 120.0, 1.25, -1.0, 2),
            (0x03, 180.0, 1.15, -1.0, 3),
        ],
        leading_pad=b"\x00\x00\x00\x00\x00\x00\x00\x00\x00",  # 9-byte alignment shift
    )
    gcpl_path = tmp_path / "gcpl_resync_mode.mpr"
    gcpl_path.write_bytes(gcpl_bytes)

    mods = read_mpr_modules(gcpl_path)
    assert "VMP data" in mods
    decoded = decode_mpr_data_module(mods["VMP data"])
    assert decoded["mode"].tolist() == [0, 1, 2, 3]  # 2-bit enum NOT collapsed to [0, 1, 1, 1]

    raw_gcpl = MprCyclerParser().parse(gcpl_path)
    assert raw_gcpl.cycle_number == [1, 1, 2, 2]  # hc // 2 + 1
    assert raw_gcpl.step_index == [0, 1, 2, 3]

    # Resync when b"MODULE" straddles the 6-byte read boundary (3-byte shift)
    straddle_path = tmp_path / "gcpl_straddle.mpr"
    straddle_path.write_bytes(
        _build_mpr_file(
            col_ids=[4, 6],
            dtype_spec=[("t", "<f8"), ("v", "<f4")],
            rows=[(0.0, 1.2), (10.0, 1.3)],
            leading_pad=b"\x00\x00\x00",
        )
    )
    assert "VMP data" in read_mpr_modules(straddle_path)

    # 3. biologic_mpr bounds checks: oversized module length & truncated column header
    oversized_path = tmp_path / "oversized_len.mpr"
    oversized_path.write_bytes(
        mpr_label
        + b"MODULE"
        + b"VMP data  "
        + b"VMP data                 "
        + struct.pack("<II", 50_000_000, 3)
        + b"01/01/26"
        + b"\x00\x00"
    )
    with pytest.raises(ValueError, match="exceeds remaining file size"):
        read_mpr_modules(oversized_path)

    with pytest.raises(ValueError, match="exceeds buffer size"):
        decode_mpr_data_module({"data": struct.pack("<IB", 10, 50) + b"\x00\x00", "version": 3})

    # 4. Hardened legacy VMP fallback: rejects truncated file, num_cols=0, and non-finite NaN rows
    trunc_mpr = tmp_path / "truncated.mpr"
    trunc_mpr.write_bytes(b"BIO-LOGIC FILE VMP3\x00VMP data\x00\x00\x01")
    with pytest.raises(ValueError):
        MprCyclerParser().parse(trunc_mpr)

    zero_cols_mpr = tmp_path / "zero_cols.mpr"
    zero_cols_mpr.write_bytes(
        b"BIO-LOGIC FILE VMP3\x00\x00\x00" + b"VMP data\x00\x00" + struct.pack("<IB", 5, 0) + b"\x00" * 32
    )
    with pytest.raises(ValueError):
        MprCyclerParser().parse(zero_cols_mpr)

    nan_mpr = tmp_path / "nan_rows.mpr"
    nan_mpr.write_bytes(
        b"BIO-LOGIC FILE VMP3\x00\x00\x00"
        + b"VMP data\x00\x00"
        + struct.pack("<IB", 2, 3)
        + bytes([4, 6, 7])
        + struct.pack("<fff", float("nan"), 1.2, 1.0)
        + struct.pack("<fff", 10.0, float("inf"), 1.0)
    )
    with pytest.raises(ValueError):
        MprCyclerParser().parse(nan_mpr)


def test_a5_10_sparse_optional_columns_preserved_in_ascii_and_excel(tmp_path):
    """
    A5-10: A single blank cell in coulombic_efficiency must preserve the column with NaN
    instead of wiping the entire CE column to None; blank capacity/cycle cells carry forward.
    """
    import math
    import openpyxl

    csv_path = tmp_path / "sparse_ce.csv"
    csv_path.write_text(
        "Time(s),Voltage(V),Current(mA),Cycle_Index,Charge_Capacity(mAh),Coulombic_Efficiency(%)\n"
        "0,1.20,1.0,1,0.0,99.1\n"
        "60,1.25,1.0,,0.1,\n"
        "120,1.30,1.0,1,,98.7\n",
        encoding="utf-8",
    )
    raw_csv = parse_cycler_file(csv_path)
    assert raw_csv.coulombic_efficiency is not None
    assert len(raw_csv.coulombic_efficiency) == 3
    assert raw_csv.coulombic_efficiency[0] == pytest.approx(99.1)
    assert math.isnan(raw_csv.coulombic_efficiency[1])
    assert raw_csv.coulombic_efficiency[2] == pytest.approx(98.7)
    # Sparse cycle/capacity cells carried forward (no 0/0.0 drop)
    assert raw_csv.cycle_number == [1, 1, 1]
    assert raw_csv.capacity_charge_mah == pytest.approx([0.0, 0.1, 0.1])

    xlsx_path = tmp_path / "sparse_ce.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Time(s)", "Voltage(V)", "Current(mA)", "Cycle_Index", "Coulombic_Efficiency(%)"])
    ws.append([0, 1.20, 1.0, 1, 99.1])
    ws.append([60, 1.25, 1.0, None, None])
    ws.append([120, 1.30, 1.0, 1, 98.7])
    wb.save(xlsx_path)
    wb.close()

    raw_xl = parse_cycler_file(xlsx_path)
    assert raw_xl.coulombic_efficiency is not None
    assert raw_xl.coulombic_efficiency[0] == pytest.approx(99.1)
    assert math.isnan(raw_xl.coulombic_efficiency[1])
    assert raw_xl.coulombic_efficiency[2] == pytest.approx(98.7)
    assert raw_xl.cycle_number == [1, 1, 1]


def test_a5_06_rest_detector_and_normalizer_guards():
    """
    A5-06: RestDetector preserves coulombic_efficiency[cutoff_idx:], treats drop_rest_min=0
    as disabling trimming, warns when drop_rest_min > duration, and normalizer guards area_cm2 > 0.
    """
    raw = CyclerRawData(
        time_s=[100.0, 160.0, 220.0, 280.0, 340.0],
        voltage_v=[1.40, 1.40, 1.35, 1.34, 1.33],
        current_ma=[0.0, 0.0, -1.0, -1.0, -1.0],
        coulombic_efficiency=[99.0, 99.1, 99.2, 99.3, 99.4],
    )

    # 1. Auto-trim preserves coulombic_efficiency[cutoff_idx:] and zeroes time relative to t_cut
    trimmed, trimmed_s = RestDetector.trim_initial_rest(raw)
    assert trimmed_s == pytest.approx(120.0)
    assert trimmed.time_s == pytest.approx([0.0, 60.0, 120.0])
    assert trimmed.coulombic_efficiency == pytest.approx([99.2, 99.3, 99.4])

    # 2. drop_rest_min == 0 disables trimming in both RestDetector and ElectrochemicalNormalizer
    untrimmed, trimmed_s0 = RestDetector.trim_initial_rest(raw, drop_rest_min=0.0)
    assert trimmed_s0 == 0.0
    assert len(untrimmed.time_s) == 5

    norm_no_trim = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0)).process(
        raw, auto_trim_rest=True, drop_rest_min=0.0
    )
    assert norm_no_trim.rest_trimmed_seconds == 0.0
    assert len(norm_no_trim.time_s) == 5
    assert norm_no_trim.coulombic_efficiency == pytest.approx([99.0, 99.1, 99.2, 99.3, 99.4])

    # 3. drop_rest_min > duration warns and keeps points intact
    warned, trimmed_over = RestDetector.trim_initial_rest(raw, drop_rest_min=60.0)
    assert trimmed_over == 0.0
    assert len(warned.time_s) == 5
    assert "rest_trim_warning" in warned.metadata

    # 4. area_cm2 <= 0 rejected cleanly with ValueError (not ZeroDivisionError)
    bad_geom = ElectrodeGeometry.model_construct(area_cm2=0.0, active_mass_mg=None)
    with pytest.raises(ValueError, match="area_cm2"):
        ElectrochemicalNormalizer(geometry=bad_geom).process(raw, auto_trim_rest=False)


def test_a5_10_math_engine_savgol_smooth_plateau_hf_dt_and_per_half_cycle_dq_dv():
    """
    A5-10: Verifies odd-reflection SavGol boundary accuracy on decreasing curves,
    deriv <= polyorder validation, zero-phase even smooth_signal, empty plateau handling,
    high-frequency dt preservation, and clean per-half-cycle dQ/dV without turnaround spikes.
    """
    # 1. SavGol odd reflection on decreasing linear curve y = -2x + 20
    x = np.arange(30, dtype=float)
    y_dec = -2.0 * x + 20.0
    y_sg = MathEngine.savitzky_golay_filter(y_dec, window_length=11, polyorder=3)
    np.testing.assert_allclose(y_sg, y_dec, rtol=1e-10, atol=1e-10)

    # 2. deriv > polyorder raises ValueError (not IndexError)
    with pytest.raises(ValueError, match="deriv"):
        MathEngine.savitzky_golay_filter(y_dec, window_length=11, polyorder=2, deriv=3)

    # 3. Even window_size smooth_signal has zero phase shift and handles empty arrays
    assert len(MathEngine.smooth_signal(np.array([]), window_size=4)) == 0
    ramp = np.arange(20, dtype=float)
    smooth_ramp = MathEngine.smooth_signal(ramp, window_size=4)
    np.testing.assert_allclose(smooth_ramp[2:-2], ramp[2:-2], atol=1e-12)
    # Symmetric Gaussian peak stays centered at index 25
    gx = np.arange(51, dtype=float)
    peak = np.exp(-0.5 * ((gx - 25.0) / 3.0) ** 2)
    assert int(np.argmax(MathEngine.smooth_signal(peak, window_size=4))) == 25

    # 4. Empty plateau array returns (0.0, 0.0) without NaN
    assert MathEngine.calculate_plateau_median_std([]) == (0.0, 0.0)

    # 5. High-frequency dt (<1e-5 s) and micro-capacity totals preserved
    hf_t = [k * 1e-6 for k in range(1001)]  # 1 ms total at 1 MHz
    hf_i = [100.0] * len(hf_t)  # 100 mA * 1e-3 s / 3600 = 2.7778e-5 mAh
    cum_q, tot_chg, tot_dchg = MathEngine.integrate_capacity(hf_t, hf_i)
    expected_q = 100.0 * 1e-3 / 3600.0
    assert tot_chg == pytest.approx(expected_q, rel=1e-6)
    assert tot_chg > 0.0
    assert cum_q[-1] == pytest.approx(expected_q, rel=1e-6)
    assert tot_dchg == 0.0

    # 6. Per-half-cycle dQ/dV across charge + rest + discharge has positive charge peak,
    #    negative discharge peak, and zero dQ/dV during rest (no turnaround spikes)
    v_chg = np.linspace(1.0, 1.8, 60)
    q_chg = 10.0 / (1.0 + np.exp(-(v_chg - 1.45) / 0.04))
    q_chg -= q_chg[0]

    v_rest = np.full(10, 1.75)
    q_rest = np.full(10, q_chg[-1])

    v_dchg = np.linspace(1.8, 1.0, 60)
    q_dchg_branch = 10.0 / (1.0 + np.exp((v_dchg - 1.35) / 0.04))
    q_dchg_branch -= q_dchg_branch[0]
    q_dchg = q_chg[-1] + q_dchg_branch

    v_all = np.concatenate([v_chg, v_rest, v_dchg]).tolist()
    q_all = np.concatenate([q_chg, q_rest, q_dchg]).tolist()
    i_all = ([1.0] * 60) + ([0.0] * 10) + ([-1.0] * 60)

    dq_dv = MathEngine.compute_per_half_cycle_dq_dv(v_all, q_all, i_all, window_length=11, polyorder=3)
    assert len(dq_dv) == len(v_all)
    # Rest segment is identically zero
    assert all(val == 0.0 for val in dq_dv[60:70])
    # Charge peak is positive and centered near 1.45 V
    chg_slice = np.array(dq_dv[:60])
    assert float(np.max(chg_slice)) > 40.0
    assert 1.40 <= v_chg[int(np.argmax(chg_slice))] <= 1.50
    # Discharge peak is negative and centered near 1.35 V
    dchg_slice = np.array(dq_dv[70:])
    assert float(np.min(dchg_slice)) < -40.0
    assert 1.30 <= v_dchg[int(np.argmin(dchg_slice))] <= 1.40


def test_a5_11_template_generators_do_not_mutate_global_numpy_rng():
    """
    A5-11 (RNG): Template generators must use local np.random.default_rng(42)
    and never mutate process-wide np.random state.
    """
    from analysis.parsers.template_generators import (
        generate_template_biologic_mpt,
        generate_template_landt_csv,
        generate_template_arbin_xlsx,
    )

    np.random.seed(98765)
    expected_draws = np.random.random(5)

    np.random.seed(98765)
    mpt_a = generate_template_biologic_mpt(duration_hours=2.0)
    csv_a = generate_template_landt_csv(duration_hours=2.0)
    xlsx_a = generate_template_arbin_xlsx(duration_hours=2.0)
    actual_draws = np.random.random(5)

    np.testing.assert_array_equal(actual_draws, expected_draws)

    # Generators remain deterministic across calls
    assert generate_template_biologic_mpt(duration_hours=2.0) == mpt_a
    assert generate_template_landt_csv(duration_hours=2.0) == csv_a
    assert len(generate_template_arbin_xlsx(duration_hours=2.0)) == len(xlsx_a)


# ==============================================================================
# 12. Stage 3 T6 Regression Tests (A5-03, A5-04, A5-05, A5-06 CLI, A5-09, A5-12)
# ==============================================================================


def test_a5_03_symmetric_failure_locking_cycle1_midplateau_passivation_and_cli_metrics(tmp_path):
    """
    A5-03: Verifies first-failure locking (soft->hard short never overwrites earlier failure),
    Cycle-1 instant short masking (active_cycles=0, lifespan=0.0, overpotential=None),
    mid-plateau sustained hard short decoupling from soft_short, peak passivation cutoff,
    NaN voltage guards, relative total_lifespan_hours, noise_threshold_factor wiring,
    and clean active CLI summary_metrics + explicit sample_id/file_source overrides.
    """
    # 1. Soft-short at Cycle 5 (~8-10 h) followed by hard dendrite short at Cycle 10 (~18-20 h)
    #    Failure MUST lock at Cycle 5 (~8.0 h), never overwritten to Cycle 10 (~18.0 h)
    base = create_synthetic_symmetric_cell_data(duration_hours=30.0, short_at_hour=None)
    t_arr = np.array(base.time_s, dtype=float)
    v_arr = np.array(base.voltage_v, dtype=float)
    phase = (t_arr % 7200.0) < 3600.0
    rng = np.random.default_rng(123)
    # Cycle 5 starts at t = 8.0 h (cycles are 2 h each: C1=0-2, C2=2-4, C3=4-6, C4=6-8, C5=8-10)
    soft_mask = (t_arr >= 8.0 * 3600.0) & (t_arr < 18.0 * 3600.0)
    v_arr[soft_mask] += rng.normal(0.0, 0.035, size=int(np.sum(soft_mask)))
    hard_mask = t_arr >= 18.0 * 3600.0
    v_arr[hard_mask] = 0.001 * np.where(phase[hard_mask], 1.0, -1.0)

    soft_then_hard = base.model_copy(update={"voltage_v": v_arr.tolist()})
    res_sth = SymmetricCellAnalyzer().analyze(soft_then_hard)
    assert res_sth.soft_short_detected is True
    assert res_sth.short_circuit_detected is True
    assert res_sth.failure_mode == "soft_short"
    assert res_sth.failure_cycle == 5
    assert res_sth.failure_time_hours == pytest.approx(8.0, abs=0.2)
    assert res_sth.active_cycling_metrics.active_cycles == 4
    assert res_sth.active_cycling_metrics.active_lifespan_hours == pytest.approx(8.0, abs=0.2)
    assert res_sth.active_cycling_metrics.mean_overpotential_mv == pytest.approx(35.0, abs=2.0)

    # 2. Cycle-1 instant short -> active_cycles=0, active_lifespan=0.0, mean_overpotential_mv=None
    dead_c1 = create_synthetic_symmetric_cell_data(duration_hours=20.0, short_at_hour=0.0)
    res_c1 = SymmetricCellAnalyzer().analyze(dead_c1)
    assert res_c1.short_circuit_detected is True
    assert res_c1.failure_mode == "dendritic_short"
    assert res_c1.failure_cycle == 1
    assert res_c1.failure_time_hours == 0.0
    assert res_c1.active_cycling_metrics.active_cycles == 0
    assert res_c1.active_cycling_metrics.active_lifespan_hours == 0.0
    assert res_c1.active_cycling_metrics.mean_overpotential_mv is None
    assert res_c1.active_cycling_metrics.mean_hysteresis_mv is None
    assert res_c1.active_cycling_metrics.performance_score == 0.0

    # 3. Mid-plateau hard dendrite short (drops at 55% of Cycle 6 stripping half-cycle = 10.55 h)
    #    Must NOT be misclassified as soft_short even though v_strip_std > 15 mV!
    mid_base = create_synthetic_symmetric_cell_data(duration_hours=20.0, short_at_hour=None)
    t_mid = np.array(mid_base.time_s, dtype=float)
    v_mid = np.array(mid_base.voltage_v, dtype=float)
    # Cycle 6 stripping is [10.0 h, 11.0 h); drop from +35 mV to +0.5 mV at 10.55 h onward
    drop_s = 10.55 * 3600.0
    v_mid[t_mid >= drop_s] = 0.0005 * np.where(((t_mid[t_mid >= drop_s] % 7200.0) < 3600.0), 1.0, -1.0)
    res_mid = SymmetricCellAnalyzer().analyze(mid_base.model_copy(update={"voltage_v": v_mid.tolist()}))
    assert res_mid.short_circuit_detected is True
    assert res_mid.soft_short_detected is False
    assert res_mid.failure_mode == "dendritic_short"
    assert res_mid.failure_cycle == 6
    assert res_mid.failure_time_hours == pytest.approx(10.55, abs=0.05)

    # 4. Peak passivation cutoff (final 2 points of Cycle 5 hit 1.05 V while plateau median stays 0.035 V)
    pass_base = create_synthetic_symmetric_cell_data(duration_hours=20.0, short_at_hour=None)
    t_pass = np.array(pass_base.time_s, dtype=float)
    v_pass = np.array(pass_base.voltage_v, dtype=float)
    # Cycle 5 stripping ends at 9.0 h (indices around 538..539)
    v_pass[(t_pass >= 8.95 * 3600.0) & (t_pass < 9.0 * 3600.0)] = 1.05
    res_pass = SymmetricCellAnalyzer(polarization_cutoff_v=1.0).analyze(
        pass_base.model_copy(update={"voltage_v": v_pass.tolist()})
    )
    assert res_pass.failure_mode == "polarization_cut_off"
    assert res_pass.failure_cycle == 5
    assert res_pass.failure_time_hours == pytest.approx(8.95, abs=0.05)

    # 5. NaN voltages do not poison plateaus or evade short detection
    nan_base = create_synthetic_symmetric_cell_data(duration_hours=20.0, short_at_hour=10.0)
    v_nan = list(nan_base.voltage_v)
    v_nan[25] = float("nan")
    v_nan[620] = float("nan")
    res_nan = SymmetricCellAnalyzer().analyze(nan_base.model_copy(update={"voltage_v": v_nan}))
    assert res_nan.short_circuit_detected is True
    assert res_nan.failure_time_hours == pytest.approx(10.0, abs=0.1)
    assert np.isfinite(res_nan.mean_overpotential_mv)

    # 6. total_lifespan_hours uses t_arr[-1] - t_arr[0] after time_window truncation
    win_data = truncate_normalized_data(
        create_synthetic_symmetric_cell_data(duration_hours=50.0, short_at_hour=None),
        time_window=[10.0, 30.0],
    )
    res_win = SymmetricCellAnalyzer().analyze(win_data)
    assert res_win.total_lifespan_hours == pytest.approx(20.0, abs=0.05)

    # 7. noise_threshold_factor is wired (3.5 mV noise caught at factor=1.5 [2.1 mV], ignored at factor=4.0 [5.6 mV];
    #    whereas 11 mV noise on a 35 mV cell is caught even at default factor=3.0 after FIX-04 D3-01)
    noise_base = create_synthetic_symmetric_cell_data(duration_hours=20.0, short_at_hour=None)
    t_n = np.array(noise_base.time_s, dtype=float)
    v_n = np.array(noise_base.voltage_v, dtype=float)
    rng_n = np.random.default_rng(7)
    v_n[t_n >= 10.0 * 3600.0] += rng_n.normal(0.0, 0.0035, size=int(np.sum(t_n >= 10.0 * 3600.0)))
    noise_data = noise_base.model_copy(update={"voltage_v": v_n.tolist()})
    assert SymmetricCellAnalyzer(noise_threshold_factor=1.5).analyze(noise_data).soft_short_detected is True
    assert SymmetricCellAnalyzer(noise_threshold_factor=4.0).analyze(noise_data).soft_short_detected is False

    # 8. CLI run_analysis populates clean active summary_metrics & honors sample_id/file_source overrides
    csv_path = tmp_path / "tmp_random_upload_abc.csv"
    d100 = create_synthetic_symmetric_cell_data(duration_hours=20.0, short_at_hour=10.0, point_interval_s=120.0)
    rows = ["Time(s),Voltage(V),Current(mA)"] + [
        f"{t},{v},{i}" for t, v, i in zip(d100.time_s, d100.voltage_v, d100.current_ma)
    ]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    rep = run_analysis(
        csv_path,
        technique_str="galvanostatic_symmetric",
        no_html=True,
        sample_id="Zn_Additive_S01",
        file_source="Zn_Additive_S01_cycling.csv",
    )
    assert rep.sample_id == "Zn_Additive_S01"
    assert rep.file_source == "Zn_Additive_S01_cycling.csv"
    assert rep.summary_metrics["active_lifespan_hours"] == pytest.approx(10.0, abs=0.2)
    assert rep.summary_metrics["lifespan_h"] == pytest.approx(10.0, abs=0.2)
    assert rep.summary_metrics["total_lifespan_hours"] == pytest.approx(19.97, abs=0.1)
    assert rep.summary_metrics["mean_overpotential_mv"] == pytest.approx(35.0, abs=2.0)


def test_a5_06_cli_disables_rest_trim_for_lsv_cv_and_drop_rest_zero(tmp_path):
    """
    A5-06 (CLI wiring): run_analysis must disable auto_trim_rest for LSV/CV/EIS so points near
    E_corr (|I| <= 0.005 mA) are never chopped off, and drop_rest_min=0 disables trimming.
    """
    # 1. LSV scan starting near OCP where |I| < 0.005 mA for the first 18 points
    v_lsv = np.linspace(-0.10, 0.50, 61)
    i_lsv = np.where(v_lsv < 0.08, 0.001 * (v_lsv - 0.0), 0.5 * (v_lsv - 0.08) ** 2 + 0.02)
    lsv_csv = tmp_path / "ocp_start_lsv.csv"
    lsv_csv.write_text(
        "Time(s),Voltage(V),Current(mA)\n"
        + "\n".join(f"{k},{v:.4f},{c:.6f}" for k, (v, c) in enumerate(zip(v_lsv, i_lsv)))
        + "\n",
        encoding="utf-8",
    )
    rep_lsv = run_analysis(lsv_csv, technique_str="lsv", no_html=True)
    assert rep_lsv.processed_data.rest_trimmed_seconds == 0.0
    assert len(rep_lsv.processed_data.voltage_v) == 61
    assert rep_lsv.processed_data.voltage_v[0] == pytest.approx(-0.10, abs=1e-4)

    # 2. CV scan starting at I = 0 near +0.5 V
    v_cv = np.concatenate([np.linspace(0.5, -0.2, 50), np.linspace(-0.2, 0.5, 50)])
    i_cv = np.where(v_cv < -0.05, -2.0 * (np.abs(v_cv + 0.05)), 0.0005)
    cv_csv = tmp_path / "zn_cu_cv.csv"
    cv_csv.write_text(
        "Time(s),Voltage(V),Current(mA)\n"
        + "\n".join(f"{k},{v:.4f},{c:.6f}" for k, (v, c) in enumerate(zip(v_cv, i_cv)))
        + "\n",
        encoding="utf-8",
    )
    rep_cv = run_analysis(cv_csv, technique_str="cv", no_html=True)
    assert rep_cv.processed_data.rest_trimmed_seconds == 0.0
    assert len(rep_cv.processed_data.voltage_v) == 100

    # 3. Galvanostatic with initial rest + drop_rest_min=0.0 disables trimming
    galv_csv = tmp_path / "rest_then_cycle.csv"
    galv_csv.write_text(
        "Time(s),Voltage(V),Current(mA)\n"
        "0,0.0,0.0\n"
        "60,0.0,0.0\n"
        "120,0.035,1.0\n"
        "180,0.035,1.0\n"
        "240,-0.035,-1.0\n"
        "300,-0.035,-1.0\n",
        encoding="utf-8",
    )
    rep_zero = run_analysis(galv_csv, technique_str="galvanostatic_symmetric", drop_rest_min=0.0, no_html=True)
    assert rep_zero.processed_data.rest_trimmed_seconds == 0.0
    assert len(rep_zero.processed_data.time_s) == 6


def test_a5_04_lsv_outward_esw_and_no_fabricated_tafel_or_her():
    """
    A5-04 (LSV): Walks outward from E_corr for interpolated HER/OER crossings (fixing scan-vertex
    ESW inflation in both sweep directions) and returns None for missing branches or invalid Tafel fits.
    """
    # 1. Anodic ESW sweep (-1.0 -> +2.5 V), true HER=-0.4 V, OER=+1.8 V, true ESW=2.2 V
    v = np.linspace(-1.0, 2.5, 351)
    j = np.where(
        v < -0.4,
        -1.0 * np.exp(-5.0 * (v + 0.4)),
        np.where(v > 1.8, 1.0 * np.exp(5.0 * (v - 1.8)), 0.001 * v),
    )
    data_anod = NormalizedElectrochemicalData(
        time_s=list(range(len(v))),
        display_time=list(range(len(v))),
        voltage_v=v.tolist(),
        current_ma=j.tolist(),
        current_density_ma_cm2=j.tolist(),
        capacity_mah=[0.0] * len(v),
        areal_capacity_mah_cm2=[0.0] * len(v),
    )
    res_anod = LSVAnalyzer(her_threshold_ma_cm2=-1.0).analyze(data_anod)
    assert res_anod.her_onset_potential_v == pytest.approx(-0.40, abs=0.02)
    assert res_anod.electrochemical_stability_window_v == pytest.approx(2.20, abs=0.03)

    # 2. Reversed cathodic ESW sweep (+2.5 -> -1.0 V) yields identical ESW & HER onset
    data_cath = data_anod.model_copy(
        update={
            "voltage_v": v[::-1].tolist(),
            "current_ma": j[::-1].tolist(),
            "current_density_ma_cm2": j[::-1].tolist(),
        }
    )
    res_cath = LSVAnalyzer(her_threshold_ma_cm2=-1.0).analyze(data_cath)
    assert res_cath.her_onset_potential_v == pytest.approx(-0.40, abs=0.02)
    assert res_cath.electrochemical_stability_window_v == pytest.approx(2.20, abs=0.03)

    # 3. Anodic-only OER scan (0.0 -> +2.5 V, j > 0 everywhere) -> her_onset=None, ESW=None, beta_c=None
    v_oer = np.linspace(0.0, 2.5, 100)
    j_oer = 0.01 + np.where(v_oer > 1.8, 2.0 * (v_oer - 1.8) ** 2, 0.0)
    data_oer = NormalizedElectrochemicalData(
        time_s=list(range(len(v_oer))),
        display_time=list(range(len(v_oer))),
        voltage_v=v_oer.tolist(),
        current_ma=j_oer.tolist(),
        current_density_ma_cm2=j_oer.tolist(),
        capacity_mah=[0.0] * len(v_oer),
        areal_capacity_mah_cm2=[0.0] * len(v_oer),
    )
    res_oer = LSVAnalyzer(her_threshold_ma_cm2=-1.0).analyze(data_oer)
    assert res_oer.her_onset_potential_v is None
    assert res_oer.electrochemical_stability_window_v is None
    assert res_oer.tafel_slope_cathodic_mv_per_dec is None
    assert res_oer.tafel_slope_anodic_mv_per_dec is None  # flat near E_corr, never fabricated 60.0


def test_a5_04_cv_reverse_crossover_nop_multicycle_and_zero_ipc():
    """
    A5-04 (CV): Splits forward/reverse sweeps per cycle, computes Zn nucleation overpotential
    from the reverse-scan crossover loop E_co, and returns None for I_pa/|I_pc| when I_pc == 0.
    """
    # 1. Realistic Zn||Cu CV (+0.5 -> -0.2 -> +0.5 V):
    #    Forward cathodic plating onset at -0.08 V; reverse-scan crossover E_co at -0.01 V -> NOP ~70-80 mV
    v_fwd = np.linspace(0.5, -0.2, 141)  # 5 mV step
    i_fwd = np.where(v_fwd < -0.08, -5.0 * (np.maximum(0.0, -0.08 - v_fwd) / 0.12) ** 1.2, 0.001)

    v_rev = np.linspace(-0.2, 0.5, 141)
    i_rev = np.where(
        v_rev < -0.01,
        -5.0 * ((-0.01 - v_rev) / 0.19),
        6.0 * np.exp(-((v_rev - 0.12) / 0.07) ** 2) * (1.0 - np.exp(-20.0 * np.maximum(0.0, v_rev + 0.01))),
    )
    v_cv = np.concatenate([v_fwd, v_rev[1:]])
    i_cv = np.concatenate([i_fwd, i_rev[1:]])

    cv_data = NormalizedElectrochemicalData(
        time_s=list(range(len(v_cv))),
        display_time=list(range(len(v_cv))),
        voltage_v=v_cv.tolist(),
        current_ma=i_cv.tolist(),
        current_density_ma_cm2=i_cv.tolist(),
        capacity_mah=[0.0] * len(v_cv),
        areal_capacity_mah_cm2=[0.0] * len(v_cv),
    )
    res_cv = CVAnalyzer().analyze(cv_data)
    assert res_cv.plating_onset_potential_v == pytest.approx(-0.08, abs=0.015)
    assert res_cv.nucleation_overpotential_mv == pytest.approx(75.0, abs=10.0)
    assert res_cv.current_ratio_ipa_ipc == pytest.approx(1.11, abs=0.1)

    # Multi-cycle CV (2 full cycles): separates cycles cleanly without distorting NOP
    v_2cyc = np.concatenate([v_cv, v_cv[1:]])
    i_2cyc = np.concatenate([i_cv, i_cv[1:]])
    cyc_2 = ([1] * len(v_cv)) + ([2] * (len(v_cv) - 1))
    res_cv_2 = CVAnalyzer().analyze(
        NormalizedElectrochemicalData(
            time_s=list(range(len(v_2cyc))),
            display_time=list(range(len(v_2cyc))),
            voltage_v=v_2cyc.tolist(),
            current_ma=i_2cyc.tolist(),
            current_density_ma_cm2=i_2cyc.tolist(),
            capacity_mah=[0.0] * len(v_2cyc),
            areal_capacity_mah_cm2=[0.0] * len(v_2cyc),
            cycle_number=cyc_2,
        )
    )
    assert res_cv_2.nucleation_overpotential_mv == pytest.approx(75.0, abs=10.0)

    # 2. Anodic-only CV with ipc == 0 -> current_ratio_ipa_ipc MUST be None (not 1.0)
    v_pos = np.concatenate([np.linspace(0.0, 0.5, 25), np.linspace(0.5, 0.0, 25)])
    i_pos = np.concatenate([np.linspace(0.0, 3.0, 25), np.linspace(3.0, 0.0, 25)])
    pos_data = NormalizedElectrochemicalData(
        time_s=list(range(len(v_pos))),
        display_time=list(range(len(v_pos))),
        voltage_v=v_pos.tolist(),
        current_ma=i_pos.tolist(),
        current_density_ma_cm2=i_pos.tolist(),
        capacity_mah=[0.0] * len(v_pos),
        areal_capacity_mah_cm2=[0.0] * len(v_pos),
    )
    res_pos = CVAnalyzer().analyze(pos_data)
    assert res_pos.current_ratio_ipa_ipc is None


def test_a5_05_full_cell_rest_gap_ee_cycle0_incomplete_trailing_ce_units_and_inference(tmp_path):
    """
    A5-05 (FullCellAnalyzer): Contiguous-segment EE/dQ integration (no rest-gap bridging),
    BioLogic Cycle 0 acceptance, exclusion of incomplete trailing half-cycle, no 99.5% CE fallback,
    NaN-safe sparse CE, unclamped CE > 100% with warning, capacity_unit tagging, and cycle inference.
    """
    # 1. Charge (1000s, +1mA, 1.5V) -> Rest (3600s, 0mA) -> Charge (1000s, +1mA, 1.5V) -> Discharge (2000s, -1mA, 1.3V)
    #    True E_chg = 1.5*1*2000 = 3000; True E_disch = 1.3*1*2000 = 2600 -> True EE = 86.67%
    t1 = np.linspace(0.0, 1000.0, 11)
    t_rest = np.linspace(1100.0, 4500.0, 10)
    t2 = np.linspace(4600.0, 5600.0, 11)
    t3 = np.linspace(5700.0, 7700.0, 21)

    t_all = np.concatenate([t1, t_rest, t2, t3])
    v_all = np.concatenate([np.full(11, 1.5), np.full(10, 1.45), np.full(11, 1.5), np.full(21, 1.3)])
    i_all = np.concatenate([np.full(11, 1.0), np.zeros(10), np.full(11, 1.0), np.full(21, -1.0)])
    c_all = np.zeros(len(t_all), dtype=int)  # BioLogic Cycle 0!

    raw_gap = CyclerRawData(
        time_s=t_all.tolist(),
        voltage_v=v_all.tolist(),
        current_ma=i_all.tolist(),
        cycle_number=c_all.tolist(),
    )
    norm_gap = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0, active_mass_mg=5.0)).process(
        raw_gap, auto_trim_rest=False
    )
    fc_gap = FullCellAnalyzer().analyze(norm_gap)
    assert fc_gap.cycle_numbers == [0]  # Cycle 0 accepted!
    assert fc_gap.capacity_unit == "mAh/g"
    assert fc_gap.energy_efficiency_percent == pytest.approx(86.67, abs=0.5)
    assert fc_gap.coulombic_efficiencies[0] == pytest.approx(100.0, abs=0.5)

    # 2. Incomplete trailing half-cycle (Cycles 1-2 complete, Cycle 3 stopped mid-charge) + CE > 100% + no cycle_number
    t_mc = []
    v_mc = []
    i_mc = []
    t_cur = 0.0
    # Cycle 1: Charge 1.0h (+1 mA), Discharge 1.15h (-1 mA) -> anomalous CE = 115%
    for dur_h, curr, volt in [
        (1.0, 1.0, 1.5), (1.15, -1.0, 1.3),
        (1.0, 1.0, 1.5), (0.98, -1.0, 1.3),
        (0.5, 1.0, 1.5),  # incomplete trailing half-cycle (no discharge!)
    ]:
        ts = np.linspace(t_cur, t_cur + dur_h * 3600.0, 12, endpoint=False)
        t_mc.extend(ts.tolist())
        v_mc.extend([volt] * 12)
        i_mc.extend([curr] * 12)
        t_cur += dur_h * 3600.0

    # Omit cycle_number to also verify polarity-transition cycle inference AND mAh/cm² tagging (no active_mass_mg)
    raw_mc = CyclerRawData(time_s=t_mc, voltage_v=v_mc, current_ma=i_mc)
    norm_mc = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0)).process(
        raw_mc, auto_trim_rest=False
    )
    fc_mc = FullCellAnalyzer().analyze(norm_mc)
    assert fc_mc.capacity_unit == "mAh/cm²"
    assert fc_mc.total_cycles == 2  # Incomplete Cycle 3 excluded!
    assert fc_mc.capacity_retention_percent > 80.0  # NOT 0.0%!
    assert fc_mc.coulombic_efficiencies[0] > 110.0  # NOT silently clamped to 100.0%!
    assert fc_mc.anomalous_ce_detected is True
    assert any("incomplete trailing" in w.lower() for w in fc_mc.warnings)
    assert any("anomalous ce" in w.lower() for w in fc_mc.warnings)

    # 3. Capacity-only summary CSV has NO fabricated 99.5% CE, and sparse NaN CE averages cleanly
    no_ce_csv = tmp_path / "summary_no_ce_fc.csv"
    no_ce_csv.write_text("Cycle,Capacity(mAh/g)\n1,180.0\n2,175.0\n3,171.0\n", encoding="utf-8")
    rep_no_ce = run_analysis(no_ce_csv, technique_str="auto", active_mass_mg=2.0, no_html=True)
    assert rep_no_ce.full_cell.capacity_unit == "mAh/g"
    assert rep_no_ce.full_cell.initial_discharge_capacity_mah_g == pytest.approx(180.0)
    assert rep_no_ce.full_cell.coulombic_efficiencies == []
    assert rep_no_ce.full_cell.average_coulombic_efficiency_percent is None

    sparse_norm = NormalizedElectrochemicalData(
        time_s=[0.0, 1.0, 2.0],
        display_time=[0.0, 1.0, 2.0],
        voltage_v=[0.0, 0.0, 0.0],
        current_ma=[0.0, 0.0, 0.0],
        current_density_ma_cm2=[0.0, 0.0, 0.0],
        capacity_mah=[180.0, 175.0, 170.0],
        areal_capacity_mah_cm2=[180.0, 175.0, 170.0],
        specific_capacity_mah_g=[180.0, 175.0, 170.0],
        cycle_number=[1, 2, 3],
        coulombic_efficiency=[98.0, float("nan"), 99.0],
        metadata={"is_cycle_summary": True, "capacity_is_specific": True},
    )
    fc_sparse = FullCellAnalyzer().analyze(sparse_norm)
    assert fc_sparse.coulombic_efficiencies == [98.0, None, 99.0]
    assert fc_sparse.average_coulombic_efficiency_percent == pytest.approx(98.5)


def test_a5_05_asymmetric_signed_nop_unclamped_ce_and_configurable_polarity():
    """
    A5-05 (AsymmetricCellAnalyzer): Signed max(0, v_plateau - v_dip) gives 0 mV on monotonic
    plating (no dip), stops clamping CE > 100% with warning flag, and supports plating_polarity=+1.
    """
    # 1. Monotonic plating curve (v drifts -0.01 -> -0.04 V, zero dip) + CE = 120% (unclamped!)
    t_plate = np.linspace(0.0, 3600.0, 20)
    v_plate = np.linspace(-0.010, -0.040, 20)
    i_plate = np.full(20, -1.0)

    t_strip = np.linspace(3600.0, 3600.0 + 1.2 * 3600.0, 20)
    v_strip = np.concatenate([np.full(16, 0.040), np.linspace(0.05, 0.50, 4)])
    i_strip = np.full(20, 1.0)

    raw_mono = CyclerRawData(
        time_s=np.concatenate([t_plate, t_strip]).tolist(),
        voltage_v=np.concatenate([v_plate, v_strip]).tolist(),
        current_ma=np.concatenate([i_plate, i_strip]).tolist(),
    )
    norm_mono = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0)).process(
        raw_mono, auto_trim_rest=False
    )
    res_mono = AsymmetricCellAnalyzer().analyze(norm_mono)
    assert res_mono.total_cycles == 1
    assert res_mono.mean_nucleation_overpotential_mv == 0.0
    assert res_mono.average_ce_percent == pytest.approx(120.0, abs=1.5)
    assert res_mono.anomalous_ce_detected is True
    assert len(res_mono.warnings) >= 1

    # 2. Inverted-lead cycler (plating_polarity=+1, nucleation peak +0.08 V -> plateau +0.04 V -> NOP=40 mV)
    v_inv_plate = np.array([0.08] * 4 + [0.04] * 16)
    i_inv_plate = np.full(20, 1.0)
    v_inv_strip = np.array([-0.04] * 16 + [-0.50] * 4)
    i_inv_strip = np.full(20, -1.0)
    t_inv_strip = np.linspace(3600.0, 3600.0 + 0.95 * 3600.0, 20)

    raw_inv = CyclerRawData(
        time_s=np.concatenate([t_plate, t_inv_strip]).tolist(),
        voltage_v=np.concatenate([v_inv_plate, v_inv_strip]).tolist(),
        current_ma=np.concatenate([i_inv_plate, i_inv_strip]).tolist(),
    )
    norm_inv = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0)).process(
        raw_inv, auto_trim_rest=False
    )
    res_inv = AsymmetricCellAnalyzer(plating_polarity=1).analyze(norm_inv)
    assert res_inv.total_cycles == 1
    assert res_inv.average_ce_percent == pytest.approx(95.0, abs=1.5)
    assert res_inv.mean_nucleation_overpotential_mv == pytest.approx(40.0, abs=1.0)
    assert res_inv.anomalous_ce_detected is False


def test_a5_09_detect_technique_signal_dynamics_and_edge_cases():
    """
    A5-09: Verifies signal-dynamics & quantile-symmetry detect_technique on passivated symmetric
    cells (+/-1.25 V), low-overpotential symmetric cells (+/-8 mV), Zn||V2O5 full cells (0.2-1.6 V),
    Zn||Cu CVs (-0.2..+0.5 V), and non-negative CVs carrying cycle/capacity columns.
    """
    # 1. Passivated Zn||Zn symmetric cell (+/-1.25 V) -> GALVANOSTATIC_SYMMETRIC
    v_pass = ([0.035] * 20 + [-0.035] * 20) * 2 + [1.25] * 20 + [-1.25] * 20
    i_pass = ([1.0] * 20 + [-1.0] * 20) * 3
    raw_pass = CyclerRawData(
        time_s=list(range(len(v_pass))),
        voltage_v=v_pass,
        current_ma=i_pass,
        metadata={"source_file": "cell_01.csv"},
    )
    assert detect_technique(raw_pass) == ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC

    # 2. Low-overpotential Zn||Zn symmetric cell (+/-8 mV) -> GALVANOSTATIC_SYMMETRIC (not UNKNOWN)
    v_low = ([0.008] * 15 + [-0.008] * 15) * 4
    i_low = ([1.0] * 15 + [-1.0] * 15) * 4
    raw_low = CyclerRawData(
        time_s=list(range(len(v_low))),
        voltage_v=v_low,
        current_ma=i_low,
        metadata={"source_file": "low_eta.csv"},
    )
    assert detect_technique(raw_low) == ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC

    # 3. Zn||V2O5 full cell (0.2 - 1.6 V, piecewise-constant current) -> GALVANOSTATIC_FULL_CELL
    v_v2o5 = np.concatenate([np.linspace(0.2, 1.6, 30), np.linspace(1.6, 0.2, 30)] * 2).tolist()
    i_v2o5 = ([1.0] * 30 + [-1.0] * 30) * 2
    raw_v2o5 = CyclerRawData(
        time_s=list(range(len(v_v2o5))),
        voltage_v=v_v2o5,
        current_ma=i_v2o5,
        metadata={"source_file": "v2o5_cycling.csv"},
    )
    assert detect_technique(raw_v2o5) == ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL

    # 4. Zn||Cu CV (-0.2 to +0.5 V, generic filename, triangular dV/dt + continuous current) -> CV
    v_fwd = np.linspace(0.5, -0.2, 71)
    i_fwd = np.where(v_fwd < -0.08, -5.0 * ((-0.08 - v_fwd) / 0.12), 0.002)
    v_rev = np.linspace(-0.2, 0.5, 71)
    i_rev = np.where(v_rev < -0.01, -5.0 * ((-0.01 - v_rev) / 0.19), 6.0 * np.exp(-((v_rev - 0.12) / 0.08) ** 2))
    v_cv = np.concatenate([v_fwd, v_rev[1:]]).tolist()
    i_cv = np.concatenate([i_fwd, i_rev[1:]]).tolist()
    raw_cv = CyclerRawData(
        time_s=list(range(len(v_cv))),
        voltage_v=v_cv,
        current_ma=i_cv,
        metadata={"source_file": "sample_01.csv"},
    )
    assert detect_technique(raw_cv) == ElectrochemicalTechnique.CV

    # 5. Non-negative CV with cycle_number + capacity_discharge_mah -> CV (not cycle-summary FULL_CELL)
    v_pos_cv = np.concatenate([np.linspace(0.2, 1.6, 40), np.linspace(1.6, 0.2, 40)]).tolist()
    i_pos_cv = (np.sin(np.linspace(0, 2 * np.pi, 80)) * 4.0).tolist()
    raw_pos_cv = CyclerRawData(
        time_s=list(range(80)),
        voltage_v=v_pos_cv,
        current_ma=i_pos_cv,
        cycle_number=[1] * 80,
        capacity_discharge_mah=[0.0] * 80,
        metadata={"source_file": "scan_pos.csv"},
    )
    assert detect_technique(raw_pos_cv) == ElectrochemicalTechnique.CV

    # 6. Galvanostatic Zn||Cu asymmetric (-0.08..-0.04 V plate, +0.04..+0.5 V strip, constant I) -> ASYMMETRIC
    v_asym = ([-0.08] * 4 + [-0.04] * 16 + [0.04] * 15 + [0.20, 0.30, 0.40, 0.48, 0.50]) * 3
    i_asym = ([-1.0] * 20 + [1.0] * 20) * 3
    raw_asym = CyclerRawData(
        time_s=list(range(len(v_asym))),
        voltage_v=v_asym,
        current_ma=i_asym,
        metadata={"source_file": "half_cell.csv"},
    )
    assert detect_technique(raw_asym) == ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC

    # 7. Flat unipolar chronopotentiometry -> UNKNOWN
    raw_flat = CyclerRawData(
        time_s=list(range(20)),
        voltage_v=[1.001 + 0.0001 * k for k in range(20)],
        current_ma=[1.0] * 20,
    )
    assert detect_technique(raw_flat) == ElectrochemicalTechnique.UNKNOWN


def test_cq3_06_watch_dir_derives_per_file_output_paths_without_overwrite(tmp_path):
    """CQ3-06: --watch-dir must derive per-file JSON/HTML paths instead of overwriting static paths."""
    from analysis.analyzer_cli import (
        _build_watch_callback,
        _derive_watch_output_path,
        parse_args,
    )
    from map_orchestrator import create_benchmark_cycler_file

    # 1. Unit checks for path derivation (file template, directory path, and None)
    assert _derive_watch_output_path(None, tmp_path / "cell_a.csv", ".json") is None
    assert Path(_derive_watch_output_path(str(tmp_path / "summary.json"), tmp_path / "cell_a.csv", ".json")) == (
        tmp_path / "summary_cell_a.json"
    )
    dir_target = tmp_path / "json_reports"
    dir_target.mkdir()
    assert Path(_derive_watch_output_path(str(dir_target), tmp_path / "cell_b.csv", ".json")) == (
        dir_target / "cell_b.json"
    )

    # 2. End-to-end watch callback across two files using static --output-json & --output-html
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    f_a = inbox / "cell_a.csv"
    f_b = inbox / "cell_b.csv"
    create_benchmark_cycler_file(str(f_a), duration_hours=10.0, short_at_hour=None)
    create_benchmark_cycler_file(str(f_b), duration_hours=12.0, short_at_hour=8.0)

    out_dir = tmp_path / "watch_out"
    parsed = parse_args([
        "--watch-dir", str(inbox),
        "--technique", "galvanostatic_symmetric",
        "--output-json", str(out_dir / "summary.json"),
        "--output-html", str(out_dir / "dashboard.html"),
    ])
    cb = _build_watch_callback(parsed)
    rep_a = cb(f_a)
    rep_b = cb(f_b)

    json_a = out_dir / "summary_cell_a.json"
    json_b = out_dir / "summary_cell_b.json"
    html_a = out_dir / "dashboard_cell_a.html"
    html_b = out_dir / "dashboard_cell_b.html"
    assert json_a.is_file() and json_b.is_file()
    assert html_a.is_file() and html_b.is_file()
    assert not (out_dir / "summary.json").exists()
    assert not (out_dir / "dashboard.html").exists()

    payload_a = json.loads(json_a.read_text(encoding="utf-8"))
    payload_b = json.loads(json_b.read_text(encoding="utf-8"))
    assert payload_a["sample_id"] == "cell_a" and rep_a.sample_id == "cell_a"
    assert payload_b["sample_id"] == "cell_b" and rep_b.sample_id == "cell_b"


# ==============================================================================
# 13. FIX-04 Regression Tests (D3-01, D3-02, D3-03: Symmetric Physics & Rest Isolation)
# ==============================================================================


def _make_symm_trace(
    duration_hours: float = 30.0,
    *,
    point_interval_s: float = 60.0,
    current_ma: float = 1.13097,
    area_cm2: float = 1.13097,
    plateau_v: float = 0.035,
) -> NormalizedElectrochemicalData:
    """Helper for FIX-04 symmetric waveform probes with configurable current density and plateau voltage."""
    total_s = int(round(duration_hours * 3600.0))
    times = np.arange(0.0, total_s, point_interval_s, dtype=float)
    phase = (times % 7200.0) < 3600.0
    sign = np.where(phase, 1.0, -1.0)
    current = sign * float(current_ma)
    voltage = sign * float(plateau_v)
    cap_mah = np.cumsum(np.abs(current) * point_interval_s / 3600.0)
    return NormalizedElectrochemicalData(
        time_s=times.tolist(),
        display_time=(times / 3600.0).tolist(),
        time_unit="h",
        voltage_v=voltage.tolist(),
        current_ma=current.tolist(),
        current_density_ma_cm2=(current / area_cm2).tolist(),
        capacity_mah=cap_mah.tolist(),
        areal_capacity_mah_cm2=(cap_mah / area_cm2).tolist(),
        metadata={"area_cm2": area_cm2},
    )


def test_fix04_d3_01_low_eta_soft_short_popoviciu_fix():
    """D3-01: Low-overpotential cells (eta <= 35 mV) must catch bounded soft-short oscillations."""
    # 1. Alternating 6 mV / 35 mV soft short (raw std = 14.5 mV <= old 15.0 mV Popoviciu blind spot)
    base = _make_symm_trace(duration_hours=20.0, plateau_v=0.035)
    t_arr = np.asarray(base.time_s, dtype=float)
    v_arr = np.asarray(base.voltage_v, dtype=float)
    sign = np.where((t_arr % 7200.0) < 3600.0, 1.0, -1.0)
    soft_mask = t_arr >= 8.0 * 3600.0
    idx_post = np.arange(int(np.sum(soft_mask)))
    osc_mag = np.where((idx_post % 2) == 0, 0.006, 0.035)
    v_arr[soft_mask] = sign[soft_mask] * osc_mag

    res = SymmetricCellAnalyzer().analyze(base.model_copy(update={"voltage_v": v_arr.tolist()}))
    assert res.failure_mode == "soft_short"
    assert res.soft_short_detected is True
    assert res.short_circuit_detected is False
    assert res.failure_cycle == 5
    assert res.failure_time_hours == pytest.approx(8.0, abs=0.2)
    assert res.active_cycling_metrics is not None
    assert res.active_cycling_metrics.mean_overpotential_mv == pytest.approx(35.0, abs=1.0)

    # 2. Slower 4-sample bursty oscillation on a 20 mV cell (6 / 20 mV bursts)
    low_base = _make_symm_trace(duration_hours=20.0, plateau_v=0.020)
    t_l = np.asarray(low_base.time_s, dtype=float)
    v_l = np.asarray(low_base.voltage_v, dtype=float)
    sign_l = np.where((t_l % 7200.0) < 3600.0, 1.0, -1.0)
    mask_l = t_l >= 10.0 * 3600.0
    idx_l = np.arange(int(np.sum(mask_l)))
    burst_mag = np.where(((idx_l // 4) % 2) == 0, 0.006, 0.020)
    v_l[mask_l] = sign_l[mask_l] * burst_mag

    res_low = SymmetricCellAnalyzer().analyze(low_base.model_copy(update={"voltage_v": v_l.tolist()}))
    assert res_low.failure_mode == "soft_short"
    assert res_low.soft_short_detected is True
    assert res_low.failure_cycle == 6


def test_fix04_d3_01_resistive_partial_short_constant_j_and_rate_step_guard():
    """D3-01: Detect sustained >= 60% constant-|j| overpotential collapse (100 -> 12 mV), not rate steps."""
    # 1. Probe 1: 100 mV -> 12 mV (-88% resistive/partial ohmic short) at constant 5 mA
    base = _make_symm_trace(duration_hours=60.0, current_ma=5.0, plateau_v=0.100)
    t_arr = np.asarray(base.time_s, dtype=float)
    v_arr = np.asarray(base.voltage_v, dtype=float)
    sign = np.where((t_arr % 7200.0) < 3600.0, 1.0, -1.0)
    collapse_mask = t_arr >= 30.0 * 3600.0
    v_arr[collapse_mask] = sign[collapse_mask] * 0.012

    res = SymmetricCellAnalyzer().analyze(base.model_copy(update={"voltage_v": v_arr.tolist()}))
    assert res.failure_mode == "dendritic_short"
    assert res.short_circuit_detected is True
    assert res.soft_short_detected is False
    assert res.failure_cycle == 16
    assert res.failure_time_hours == pytest.approx(30.0, abs=0.2)
    assert res.active_cycling_metrics is not None
    assert res.active_cycling_metrics.active_cycles == 15
    assert res.active_cycling_metrics.active_lifespan_hours == pytest.approx(30.0, abs=0.2)
    assert res.active_cycling_metrics.mean_overpotential_mv == pytest.approx(100.0, abs=1.0)
    assert res.total_test_summary is not None
    assert "Resistive/Partial Short" in (res.total_test_summary.diagnostic_message or "")

    # 2. Cross-cycle boundary collapse (Cycle 10 plating + Cycle 11 stripping) locks at Cycle 10
    v_cross = np.asarray(base.voltage_v, dtype=float)
    v_cross[t_arr >= 19.0 * 3600.0] = sign[t_arr >= 19.0 * 3600.0] * 0.012
    res_cross = SymmetricCellAnalyzer().analyze(base.model_copy(update={"voltage_v": v_cross.tolist()}))
    assert res_cross.failure_mode == "dendritic_short"
    assert res_cross.failure_cycle == 10
    assert res_cross.failure_time_hours == pytest.approx(19.0, abs=0.2)

    # 3. Rate-capability step down (5 mA @ 100 mV -> 0.5 mA @ 12 mV) must NOT trigger resistive short
    i_rate = np.asarray(base.current_ma, dtype=float)
    v_rate = np.asarray(base.voltage_v, dtype=float)
    step_mask = t_arr >= 30.0 * 3600.0
    i_rate[step_mask] = sign[step_mask] * 0.5
    v_rate[step_mask] = sign[step_mask] * 0.012
    rate_data = base.model_copy(
        update={
            "current_ma": i_rate.tolist(),
            "current_density_ma_cm2": (i_rate / 1.13097).tolist(),
            "voltage_v": v_rate.tolist(),
        }
    )
    res_rate = SymmetricCellAnalyzer().analyze(rate_data)
    assert res_rate.failure_mode == "none"
    assert res_rate.short_circuit_detected is False


def test_fix04_d3_01_passivation_ramp_and_post_passivation_noise_isolation():
    """D3-01: Monotonic passivation ramps (0.04 -> 0.48 V) classify as polarization_cut_off, never soft_short."""
    # 1. Probe 3: Linear monotonic ramp 0.04 V -> 0.48 V over 40 h (20 cycles) at constant |j|
    base = _make_symm_trace(duration_hours=40.0, plateau_v=0.040)
    t_arr = np.asarray(base.time_s, dtype=float)
    sign = np.where((t_arr % 7200.0) < 3600.0, 1.0, -1.0)
    ramp_v = sign * (0.040 + 0.440 * (t_arr / max(float(t_arr[-1]), 1.0)))

    res = SymmetricCellAnalyzer().analyze(base.model_copy(update={"voltage_v": ramp_v.tolist()}))
    assert res.failure_mode == "polarization_cut_off"
    assert res.soft_short_detected is False
    assert res.short_circuit_detected is False
    assert res.failure_cycle is not None and res.failure_cycle > 1
    assert res.total_test_summary is not None
    assert "Polarization Cutoff Exceeded" in (res.total_test_summary.diagnostic_message or "")

    # 2. Fast 5-cycle exponential ramp 0.04 V -> 0.48 V also classifies as polarization_cut_off
    fast_base = _make_symm_trace(duration_hours=10.0, plateau_v=0.040)
    t_f = np.asarray(fast_base.time_s, dtype=float)
    sign_f = np.where((t_f % 7200.0) < 3600.0, 1.0, -1.0)
    exp_v = sign_f * (0.040 * (12.0 ** (t_f / max(float(t_f[-1]), 1.0))))
    res_exp = SymmetricCellAnalyzer().analyze(fast_base.model_copy(update={"voltage_v": exp_v.tolist()}))
    assert res_exp.failure_mode == "polarization_cut_off"
    assert res_exp.soft_short_detected is False

    # 3. Stable high-overpotential cell (400 mV constant from Cycle 1) must remain healthy
    stable_hi = _make_symm_trace(duration_hours=20.0, plateau_v=0.400)
    res_hi = SymmetricCellAnalyzer().analyze(stable_hi)
    assert res_hi.failure_mode == "none"

    # 4. Severe voltage noise AFTER passivation locks must NOT mutate soft_short_detected=True
    pass_noise = _make_symm_trace(duration_hours=24.0, plateau_v=0.035)
    t_pn = np.asarray(pass_noise.time_s, dtype=float)
    v_pn = np.asarray(pass_noise.voltage_v, dtype=float)
    sign_pn = np.where((t_pn % 7200.0) < 3600.0, 1.0, -1.0)
    rng = np.random.default_rng(101)
    v_pn[t_pn >= 10.0 * 3600.0] = sign_pn[t_pn >= 10.0 * 3600.0] * 1.25
    late_noise_mask = t_pn >= 14.0 * 3600.0
    v_pn[late_noise_mask] += rng.normal(0.0, 0.12, size=int(np.sum(late_noise_mask)))

    res_pn = SymmetricCellAnalyzer().analyze(pass_noise.model_copy(update={"voltage_v": v_pn.tolist()}))
    assert res_pn.failure_mode == "polarization_cut_off"
    assert res_pn.soft_short_detected is False
    assert res_pn.short_circuit_detected is False


def test_fix04_d3_01_early_cycle_soft_short_does_not_poison_baseline():
    """D3-01: Cycle 1-3 violent soft shorts (10-100 mV) trigger immediately instead of poisoning baseline."""
    # 1. Probe 4a: Alternating 10 / 100 mV from Cycle 1 through Cycle 15
    base = _make_symm_trace(duration_hours=30.0, plateau_v=0.035)
    t_arr = np.asarray(base.time_s, dtype=float)
    sign = np.where((t_arr % 7200.0) < 3600.0, 1.0, -1.0)
    idx = np.arange(len(t_arr))
    v_alt = sign * np.where((idx % 2) == 0, 0.010, 0.100)

    res_alt = SymmetricCellAnalyzer().analyze(base.model_copy(update={"voltage_v": v_alt.tolist()}))
    assert res_alt.failure_mode == "soft_short"
    assert res_alt.soft_short_detected is True
    assert res_alt.failure_cycle == 1
    assert res_alt.active_cycling_metrics is not None
    assert res_alt.active_cycling_metrics.active_cycles == 0
    assert res_alt.active_cycling_metrics.mean_overpotential_mv is None

    # 2. Probe 4b: Continuous random U(10, 100 mV) noise from Cycle 1 through Cycle 15
    rng = np.random.default_rng(77)
    v_rand = sign * rng.uniform(0.010, 0.100, size=len(t_arr))
    res_rand = SymmetricCellAnalyzer().analyze(base.model_copy(update={"voltage_v": v_rand.tolist()}))
    assert res_rand.failure_mode == "soft_short"
    assert res_rand.soft_short_detected is True
    assert res_rand.failure_cycle == 1


def test_fix04_d3_02_switching_spike_dc_offset_low_rate_and_dropout_audit():
    """D3-02: Guard against 1-pt spikes, DC offset, ultra-low |j|, I=0 dropouts, and NaN cycle drift."""
    # 1. Probe 6: Single-sample 1.05 V switching spike on Cycle 1 sample 0 must NOT kill healthy cell
    base = _make_symm_trace(duration_hours=30.0, plateau_v=0.035)
    v_spike = list(base.voltage_v)
    v_spike[0] = 1.05
    v_spike[320] = -1.10
    res_spike = SymmetricCellAnalyzer().analyze(base.model_copy(update={"voltage_v": v_spike}))
    assert res_spike.failure_mode == "none"
    assert res_spike.total_cycles == 15
    assert res_spike.active_cycling_metrics is not None
    assert res_spike.active_cycling_metrics.active_lifespan_hours == pytest.approx(29.98, abs=0.1)

    # Genuine final-sample cycler abort on last sample of test IS still detected
    v_abort = list(base.voltage_v)
    v_abort[-1] = -1.05
    res_abort = SymmetricCellAnalyzer().analyze(base.model_copy(update={"voltage_v": v_abort}))
    assert res_abort.failure_mode == "polarization_cut_off"

    # 2. Probe 7: Healthy cell with +35 mV DC bias (+70 mV / +2 mV, true eta = 34 mV)
    dc_base = _make_symm_trace(duration_hours=20.0, plateau_v=0.034)
    v_dc = (np.asarray(dc_base.voltage_v, dtype=float) + 0.036).tolist()  # +70 mV / +2 mV
    res_dc = SymmetricCellAnalyzer().analyze(dc_base.model_copy(update={"voltage_v": v_dc}))
    assert res_dc.failure_mode == "none"
    assert res_dc.short_circuit_detected is False
    assert res_dc.mean_overpotential_mv == pytest.approx(34.0, abs=0.5)

    # Same DC-offset cell genuinely shorting to 0 mV at hour 12 IS caught at Cycle 7
    t_dc = np.asarray(dc_base.time_s, dtype=float)
    v_dc_short = np.asarray(v_dc, dtype=float)
    v_dc_short[t_dc >= 12.0 * 3600.0] = 0.0
    res_dc_short = SymmetricCellAnalyzer().analyze(
        dc_base.model_copy(update={"voltage_v": v_dc_short.tolist()})
    )
    assert res_dc_short.failure_mode == "dendritic_short"
    assert res_dc_short.failure_cycle == 7

    # 3. Probe 12: Ultra-low current density (0.1 mA/cm², natural eta = 4 mV) must NOT false-short
    low_j = _make_symm_trace(duration_hours=20.0, current_ma=0.113097, area_cm2=1.13097, plateau_v=0.004)
    res_low_j = SymmetricCellAnalyzer().analyze(low_j)
    assert res_low_j.failure_mode == "none"
    assert res_low_j.short_circuit_detected is False
    assert res_low_j.mean_overpotential_mv == pytest.approx(4.0, abs=0.2)

    # Real dead short (0.4 mV) at 0.1 mA/cm² IS still caught
    t_lj = np.asarray(low_j.time_s, dtype=float)
    v_lj_short = np.asarray(low_j.voltage_v, dtype=float)
    v_lj_short[t_lj >= 10.0 * 3600.0] = 0.0004
    res_lj_short = SymmetricCellAnalyzer().analyze(
        low_j.model_copy(update={"voltage_v": v_lj_short.tolist()})
    )
    assert res_lj_short.failure_mode == "dendritic_short"
    assert res_lj_short.failure_cycle == 6

    # 4. Probe 8c: 1-pt I=0 dropout (and 2-pt pause) inside a +1 segment with a hard short in first sub-segment
    drop_base = _make_symm_trace(duration_hours=20.0, plateau_v=0.035)
    # Cycle 4 stripping is indices 360..420 (6.0..7.0 h); inject hard short in 365..385 and I=0 at 390
    i_1pt = list(drop_base.current_ma)
    v_1pt = list(drop_base.voltage_v)
    for k in range(365, 388):
        v_1pt[k] = 0.0005
    i_1pt[390] = 0.0
    res_1pt = SymmetricCellAnalyzer().analyze(
        drop_base.model_copy(update={"current_ma": i_1pt, "voltage_v": v_1pt})
    )
    assert res_1pt.failure_mode == "dendritic_short"
    assert res_1pt.short_circuit_detected is True
    assert res_1pt.failure_cycle == 4

    # 2-pt I=0 pause splits +1 into two consecutive +1 segments; skipped sub-segment still audited
    i_2pt = list(i_1pt)
    i_2pt[391] = 0.0
    res_2pt = SymmetricCellAnalyzer().analyze(
        drop_base.model_copy(update={"current_ma": i_2pt, "voltage_v": v_1pt})
    )
    assert res_2pt.failure_mode == "dendritic_short"
    assert res_2pt.short_circuit_detected is True
    assert res_2pt.failure_cycle == 4

    # 5. All-NaN cycle keeps cycle_idx synchronized (Cycle 3 NaN -> Cycle 4 stays #4, Cycle 5 short stays #5)
    nan_cyc = _make_symm_trace(duration_hours=12.0, plateau_v=0.035)
    v_nc = list(nan_cyc.voltage_v)
    # Cycle 3 is indices 240..360; Cycle 5 is indices 480..600
    for k in range(240, 360):
        v_nc[k] = float("nan")
    for k in range(480, 720):
        v_nc[k] = 0.0005
    res_nc = SymmetricCellAnalyzer().analyze(nan_cyc.model_copy(update={"voltage_v": v_nc}))
    assert [m.cycle_number for m in res_nc.cycle_metrics] == [1, 2, 4, 5, 6]
    assert res_nc.failure_mode == "dendritic_short"
    assert res_nc.failure_cycle == 5


def test_fix04_d3_03_adaptive_rest_leakage_relay_spike_and_trailing_rest_bounds():
    """D3-03: Adaptive rest threshold trims 10 uA OCV leakage, ignores 1-pt relay spike, excludes trailing rest."""
    dt = 60.0

    # 1. Probe 8a: 10 h OCV rest with 10 uA (0.01 mA) ADC leakage on a 5.0 mA test + 10 h cycling
    n_rest = 600
    n_cyc = 600
    t_8a = np.arange(n_rest + n_cyc, dtype=float) * dt
    t_cyc = np.arange(n_cyc, dtype=float) * dt
    phase_c = (t_cyc % 7200.0) < 3600.0
    sign_c = np.where(phase_c, 1.0, -1.0)
    i_8a = np.concatenate([np.full(n_rest, 0.01), sign_c * 5.0])
    v_8a = np.concatenate([np.full(n_rest, 0.001), sign_c * 0.035])
    raw_8a = CyclerRawData(time_s=t_8a.tolist(), voltage_v=v_8a.tolist(), current_ma=i_8a.tolist())

    trimmed_8a, trimmed_s_8a = RestDetector.trim_initial_rest(raw_8a)
    assert trimmed_s_8a == pytest.approx(36000.0, abs=1.0)
    assert len(trimmed_8a.time_s) == n_cyc

    norm_8a = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.13097)).process(raw_8a, auto_trim_rest=True)
    res_8a = SymmetricCellAnalyzer().analyze(norm_8a)
    assert res_8a.failure_mode == "none"
    assert res_8a.short_circuit_detected is False
    assert res_8a.active_cycling_metrics is not None
    assert res_8a.active_cycling_metrics.active_lifespan_hours == pytest.approx(9.98, abs=0.1)
    assert res_8a.active_cycling_metrics.mean_overpotential_mv == pytest.approx(35.0, abs=0.5)

    # Even without trimming (auto_trim_rest=False), adaptive threshold isolates active cycling bounds
    norm_8a_raw = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.13097)).process(raw_8a, auto_trim_rest=False)
    res_8a_raw = SymmetricCellAnalyzer().analyze(norm_8a_raw)
    assert res_8a_raw.failure_mode == "none"
    assert res_8a_raw.active_cycling_metrics is not None
    assert res_8a_raw.active_cycling_metrics.active_lifespan_hours == pytest.approx(9.98, abs=0.1)
    assert res_8a_raw.total_test_summary is not None
    assert res_8a_raw.total_test_summary.nominal_duration_hours == pytest.approx(19.98, abs=0.1)

    # 2. Probe 8b: 10 h leading OCV rest with 1-pt 0.02 mA relay spike at k=1 + 10 h cycling + 20 h trailing OCV rest
    n_trail = 1200
    t_8b = np.arange(n_rest + n_cyc + n_trail, dtype=float) * dt
    i_lead = np.zeros(n_rest, dtype=float)
    i_lead[1] = 0.02  # 1-sample relay spike
    i_8b = np.concatenate([i_lead, sign_c * 1.0, np.zeros(n_trail, dtype=float)])
    v_8b = np.concatenate([np.zeros(n_rest, dtype=float), sign_c * 0.035, np.zeros(n_trail, dtype=float)])
    raw_8b = CyclerRawData(time_s=t_8b.tolist(), voltage_v=v_8b.tolist(), current_ma=i_8b.tolist())

    trimmed_8b, trimmed_s_8b = RestDetector.trim_initial_rest(raw_8b)
    assert trimmed_s_8b == pytest.approx(36000.0, abs=1.0)
    assert len(trimmed_8b.time_s) == n_cyc + n_trail

    norm_8b = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.13097)).process(raw_8b, auto_trim_rest=True)
    res_8b = SymmetricCellAnalyzer().analyze(norm_8b)
    assert res_8b.failure_mode == "none"
    assert res_8b.active_cycling_metrics is not None
    assert res_8b.active_cycling_metrics.active_lifespan_hours == pytest.approx(9.98, abs=0.1)
    assert res_8b.active_cycling_metrics.data_points == n_cyc
    assert res_8b.total_test_summary is not None
    assert res_8b.total_test_summary.nominal_duration_hours == pytest.approx(29.98, abs=0.1)

    # 3. Micro-cell scaling & non-finite current safety in RestDetector
    assert RestDetector.detect_rest_steps([0.0, float("nan"), 0.02, -0.02]) == [True, True, False, False]


def test_fix04_bundled_samples_regression_preserved():
    """FIX-04 preserves real-world diagnostics on bundled benchmark_zn_symmetric_cell and test_fail_cycler CSVs."""
    repo_root = Path(__file__).resolve().parent.parent

    rep_bench = run_analysis(
        repo_root / "samples" / "benchmark_zn_symmetric_cell.csv",
        technique_str="galvanostatic_symmetric",
        no_html=True,
    )
    assert rep_bench.symmetric_cell is not None
    assert rep_bench.symmetric_cell.failure_mode == "none"
    assert rep_bench.symmetric_cell.short_circuit_detected is False
    assert rep_bench.symmetric_cell.soft_short_detected is False
    assert rep_bench.symmetric_cell.active_cycling_metrics is not None
    assert rep_bench.symmetric_cell.active_cycling_metrics.active_lifespan_hours == pytest.approx(5.98, abs=0.05)
    assert rep_bench.symmetric_cell.active_cycling_metrics.mean_overpotential_mv == pytest.approx(35.0, abs=1.0)

    rep_fail = run_analysis(
        repo_root / "samples" / "test_fail_cycler.csv",
        technique_str="galvanostatic_symmetric",
        no_html=True,
    )
    assert rep_fail.symmetric_cell is not None
    assert rep_fail.symmetric_cell.failure_mode == "dendritic_short"
    assert rep_fail.symmetric_cell.short_circuit_detected is True
    assert rep_fail.symmetric_cell.soft_short_detected is False
    assert rep_fail.symmetric_cell.failure_cycle == 31
    assert rep_fail.symmetric_cell.failure_time_hours == pytest.approx(60.0, abs=0.2)
    assert rep_fail.symmetric_cell.active_cycling_metrics is not None
    assert rep_fail.symmetric_cell.active_cycling_metrics.active_lifespan_hours == pytest.approx(60.0, abs=0.2)
    assert rep_fail.symmetric_cell.active_cycling_metrics.mean_overpotential_mv == pytest.approx(35.0, abs=1.0)


# ==============================================================================
# 14. FIX-05 Regression Tests (D3-04, D3-05, D3-06: Asymmetric & Full-Cell Physics)
# ==============================================================================


def _build_asymmetric_trace(
    cycles_spec: list[tuple[float, float, float, float, float, bool]],
    *,
    area_cm2: float = 1.0,
    current_ma: float = 1.0,
    n_pts_plate: int = 20,
) -> CyclerRawData:
    """
    Build synthetic Zn||Cu CyclerRawData from per-cycle tuples:
    `(plate_h, strip_h, plate_dip_v, plate_v, strip_v, ramp_to_cutoff)`.
    """
    t_list: list[float] = []
    v_list: list[float] = []
    i_list: list[float] = []
    t_cur = 0.0
    for plate_h, strip_h, dip_v, plate_v, strip_v, ramp_cutoff in cycles_spec:
        tp = np.linspace(t_cur, t_cur + plate_h * 3600.0, n_pts_plate, endpoint=False)
        vp = np.full(n_pts_plate, plate_v, dtype=float)
        vp[:3] = dip_v
        t_list.extend(tp.tolist())
        v_list.extend(vp.tolist())
        i_list.extend([-current_ma] * n_pts_plate)
        t_cur += plate_h * 3600.0

        n_pts_strip = max(4, int(round(n_pts_plate * (strip_h / max(plate_h, 1e-6)))))
        ts = np.linspace(t_cur, t_cur + strip_h * 3600.0, n_pts_strip, endpoint=False)
        vs = np.full(n_pts_strip, strip_v, dtype=float)
        if ramp_cutoff and n_pts_strip >= 4:
            ramp_n = max(2, n_pts_strip // 5)
            vs[-ramp_n:] = np.linspace(strip_v, 0.50, ramp_n)
        t_list.extend(ts.tolist())
        v_list.extend(vs.tolist())
        i_list.extend([current_ma] * n_pts_strip)
        t_cur += strip_h * 3600.0

    return CyclerRawData(
        time_s=t_list,
        voltage_v=v_list,
        current_ma=i_list,
        metadata={"area_cm2": area_cm2},
    )


def test_fix05_d3_04_asymmetric_dead_short_and_mid_short_bo_closure():
    """D3-04: 2 mV dead-shorted Zn||Cu cell & mid-test polarization collapse score 0.0 and are non-viable."""
    from models import FormulatedCellResult
    from orchestration.observation_builder import extract_report_observation_fields
    from orchestration.scoring import (
        compute_cell_performance_score,
        compute_observation_score,
        extract_pareto_vector,
    )

    # 1. Probe 9a: 2 mV dead-shorted Zn||Cu cell (equal time-limited 1h plate / 1h strip -> fake 100% CE)
    raw_short = _build_asymmetric_trace([(1.0, 1.0, -0.002, -0.002, 0.002, False)] * 5)
    norm_short = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0)).process(
        raw_short, auto_trim_rest=False
    )
    asym_short = AsymmetricCellAnalyzer().analyze(norm_short)
    assert asym_short.short_circuit_detected is True
    assert asym_short.failure_mode == "dendritic_short"
    assert asym_short.failure_cycle == 1
    assert asym_short.mean_nucleation_overpotential_mv is None
    assert asym_short.average_ce_percent == 0.0
    assert asym_short.final_ce_percent == 0.0
    assert any("short-circuit" in w.lower() for w in asym_short.warnings)

    rep_short = ElectrochemicalAnalysisReport(
        sample_id="ZN_CU_DEAD_SHORT",
        file_source="dead_short.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=norm_short,
        asymmetric_cell=asym_short,
    )
    fields_short = extract_report_observation_fields(rep_short)
    assert fields_short.is_viable is False
    assert fields_short.status == "shorted"
    assert fields_short.failure_mode == "dendritic_short"
    assert fields_short.overpotential_masked is True
    assert fields_short.objectives["mean_nucleation_overpotential_mv"] is None
    assert compute_cell_performance_score(rep_short) == 0.0
    assert compute_observation_score(
        "Zn||Cu", fields_short.objectives, fields_short.is_viable, fields_short.status
    ) == 0.0

    cell_short = FormulatedCellResult(
        sample_id="ZN_CU_DEAD_SHORT",
        vial_id="V1",
        iteration_round=1,
        additive_conc_mM=10.0,
        salt_conc_M=2.0,
        analysis_report=rep_short,
        performance_score=0.0,
    )
    assert extract_pareto_vector(cell_short) == (False, None)

    # 2. Mid-cycling resistive polarization collapse (Cycles 1-3 healthy -60 mV/+500 mV, Cycle 4 collapses to 8 mV flat)
    raw_mid = _build_asymmetric_trace([
        (1.0, 0.98, -0.090, -0.060, 0.045, True),
        (1.0, 0.98, -0.085, -0.060, 0.045, True),
        (1.0, 0.98, -0.085, -0.060, 0.045, True),
        (1.0, 1.00, -0.008, -0.008, 0.008, False),
    ])
    norm_mid = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0)).process(
        raw_mid, auto_trim_rest=False
    )
    asym_mid = AsymmetricCellAnalyzer().analyze(norm_mid)
    assert asym_mid.short_circuit_detected is True
    assert asym_mid.failure_mode == "dendritic_short"
    assert asym_mid.failure_cycle == 4
    assert asym_mid.average_ce_percent == pytest.approx(98.0, abs=1.5)
    assert asym_mid.mean_nucleation_overpotential_mv == pytest.approx(26.7, abs=2.0)

    rep_mid = ElectrochemicalAnalysisReport(
        sample_id="ZN_CU_MID_SHORT",
        file_source="mid_short.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=norm_mid,
        asymmetric_cell=asym_mid,
    )
    assert compute_cell_performance_score(rep_mid) == 0.0
    assert extract_report_observation_fields(rep_mid).is_viable is False


def test_fix05_d3_04_corrupt_capacity_fallback_honored_asymmetric_and_full_cell():
    """D3-04: Normalizer numerical_trapezoidal fallback is honored by both Asymmetric and Full-Cell analyzers."""
    # 1. Probe 9d: 547x corrupt manufacturer capacity on a 3-cycle Zn||Cu dataset (true cum_cap ~ 3.0 mAh/cm²)
    raw_asym = _build_asymmetric_trace([
        (1.0, 0.98, -0.080, -0.040, 0.040, True),
        (1.0, 0.98, -0.080, -0.040, 0.040, True),
        (1.0, 0.98, -0.080, -0.040, 0.040, True),
    ])
    n_pts = len(raw_asym.time_s)
    corrupt_q = np.linspace(0.0, 3200.0, n_pts).tolist()  # ~547x true ~5.9 mAh total throughput
    raw_corrupt = raw_asym.model_copy(
        update={
            "capacity_charge_mah": corrupt_q,
            "capacity_discharge_mah": corrupt_q,
        }
    )
    norm_corrupt = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0)).process(
        raw_corrupt, auto_trim_rest=False
    )
    assert norm_corrupt.metadata["capacity_mode"] == "numerical_trapezoidal"
    assert norm_corrupt.capacity_charge_mah is None
    assert norm_corrupt.capacity_discharge_mah is None

    res_asym = AsymmetricCellAnalyzer().analyze(norm_corrupt)
    assert res_asym.total_cycles == 3
    assert res_asym.cumulative_capacity_mah_cm2 == pytest.approx(2.85, abs=0.25)
    assert res_asym.cumulative_capacity_mah_cm2 < 10.0
    assert any("trapezoidal" in w.lower() for w in res_asym.warnings)

    # 2. Defense-in-depth: even if corrupt raw columns remain attached with capacity_mode="numerical_trapezoidal",
    #    both AsymmetricCellAnalyzer and FullCellAnalyzer ignore them.
    attached_corrupt = norm_corrupt.model_copy(
        update={
            "capacity_charge_mah": corrupt_q,
            "capacity_discharge_mah": corrupt_q,
        }
    )
    res_asym_direct = AsymmetricCellAnalyzer().analyze(attached_corrupt)
    assert res_asym_direct.cumulative_capacity_mah_cm2 == pytest.approx(2.85, abs=0.25)

    # Full-cell with 500x corrupt raw capacity (2 cycles: 1.0 mAh chg, 0.98 mAh disch @ active_mass=5 mg -> 196 mAh/g)
    t_fc: list[float] = []
    v_fc: list[float] = []
    i_fc: list[float] = []
    c_fc: list[int] = []
    t_cur = 0.0
    for cyc in (1, 2):
        tc = np.linspace(t_cur, t_cur + 3600.0, 20, endpoint=False)
        t_fc.extend(tc.tolist())
        v_fc.extend(np.linspace(1.0, 1.8, 20).tolist())
        i_fc.extend([1.0] * 20)
        c_fc.extend([cyc] * 20)
        t_cur += 3600.0

        td = np.linspace(t_cur, t_cur + 0.98 * 3600.0, 20, endpoint=False)
        t_fc.extend(td.tolist())
        v_fc.extend(np.linspace(1.8, 0.8, 20).tolist())
        i_fc.extend([-1.0] * 20)
        c_fc.extend([cyc] * 20)
        t_cur += 0.98 * 3600.0

    corrupt_fc_q = np.linspace(0.0, 2000.0, len(t_fc)).tolist()
    raw_fc_corrupt = CyclerRawData(
        time_s=t_fc,
        voltage_v=v_fc,
        current_ma=i_fc,
        cycle_number=c_fc,
        capacity_charge_mah=corrupt_fc_q,
        capacity_discharge_mah=corrupt_fc_q,
    )
    norm_fc = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0, active_mass_mg=5.0)).process(
        raw_fc_corrupt, auto_trim_rest=False
    )
    assert norm_fc.metadata["capacity_mode"] == "numerical_trapezoidal"
    fc_direct = FullCellAnalyzer().analyze(
        norm_fc.model_copy(
            update={
                "capacity_charge_mah": corrupt_fc_q,
                "capacity_discharge_mah": corrupt_fc_q,
            }
        )
    )
    assert fc_direct.initial_discharge_capacity_mah_g == pytest.approx(186.2, abs=15.0)
    assert fc_direct.initial_discharge_capacity_mah_g < 250.0
    assert any("trapezoidal" in w.lower() for w in fc_direct.warnings)


def test_fix05_d3_04_asymmetric_truncated_final_strip_vs_genuine_low_ce():
    """D3-04: Truncated 15% final strip is excluded with warning; genuine 15% cutoff failure is preserved."""
    # 1. Probe 9c: 4 complete cycles (~98% CE hitting 0.5 V cutoff), Cycle 5 stops at 15% on +0.04 V plateau
    raw_trunc = _build_asymmetric_trace([
        (1.0, 0.98, -0.080, -0.040, 0.040, True),
        (1.0, 0.98, -0.080, -0.040, 0.040, True),
        (1.0, 0.98, -0.080, -0.040, 0.040, True),
        (1.0, 0.98, -0.080, -0.040, 0.040, True),
        (1.0, 0.15, -0.080, -0.040, 0.040, False),  # stopped mid-strip before cutoff!
    ])
    norm_trunc = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0)).process(
        raw_trunc, auto_trim_rest=False
    )
    res_trunc = AsymmetricCellAnalyzer().analyze(norm_trunc)
    assert res_trunc.total_cycles == 4
    assert res_trunc.final_ce_percent == pytest.approx(98.0, abs=1.5)
    assert res_trunc.average_ce_percent == pytest.approx(98.0, abs=1.5)
    assert any("truncated" in w.lower() for w in res_trunc.warnings)

    # 2. Genuine Cycle-5 low-CE failure that DOES reach the +0.50 V stripping cutoff is NOT excluded
    raw_low_ce = _build_asymmetric_trace([
        (1.0, 0.98, -0.080, -0.040, 0.040, True),
        (1.0, 0.98, -0.080, -0.040, 0.040, True),
        (1.0, 0.98, -0.080, -0.040, 0.040, True),
        (1.0, 0.98, -0.080, -0.040, 0.040, True),
        (1.0, 0.15, -0.080, -0.040, 0.040, True),  # reached +0.50 V cutoff at 15%!
    ])
    norm_low = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0)).process(
        raw_low_ce, auto_trim_rest=False
    )
    res_low = AsymmetricCellAnalyzer().analyze(norm_low)
    assert res_low.total_cycles == 5
    assert res_low.final_ce_percent < 25.0


def test_fix05_d3_04_compute_step_capacity_delta_step_reset_and_micro_current():
    """D3-04: compute_step_capacity_delta preserves step-reset Q[0]=I*dt and micro-cell currents (<5 uA)."""
    # 1. Probe 11: 10-point step-reset column (Q[0] = I*dt = 0.1 mAh -> Q[-1] = 1.0 mAh)
    times = [360.0 * k for k in range(10)]
    current = [-1.0] * 10
    step_reset_q = [0.1 * (k + 1) for k in range(10)]
    q_val, method = MathEngine.compute_step_capacity_delta(times, current, raw_capacity=step_reset_q)
    assert method == "delta"
    assert q_val == pytest.approx(1.0, abs=1e-5)

    # Cumulative column (starting at 5.0 mAh) still subtracts Q[0]
    cum_q = [5.0 + 0.1 * k for k in range(10)]
    q_cum, method_cum = MathEngine.compute_step_capacity_delta(times, current, raw_capacity=cum_q)
    assert method_cum == "delta"
    assert q_cum == pytest.approx(0.9, abs=1e-5)

    # 2. Micro-cell current < 5 uA (2 uA = 0.002 mA) must NOT be zeroed out
    t_micro = [0.0, 1800.0, 3600.0]
    i_micro = [-0.002, -0.002, -0.002]
    q_micro_z, meth_micro_z = MathEngine.compute_step_capacity_delta(
        t_micro, i_micro, raw_capacity=[0.0, 0.0, 0.0]
    )
    assert meth_micro_z == "trapezoidal_integral"
    assert q_micro_z == pytest.approx(0.002, abs=1e-6)

    q_micro_d, meth_micro_d = MathEngine.compute_step_capacity_delta(
        t_micro, i_micro, raw_capacity=[0.0, 0.001, 0.002]
    )
    assert meth_micro_d == "delta"
    assert q_micro_d == pytest.approx(0.002, abs=1e-6)

    # True zero-current rest still returns zero_current
    q_rest, meth_rest = MathEngine.compute_step_capacity_delta(
        t_micro, [0.0, 0.0, 0.0], raw_capacity=[0.0, 0.0, 0.0]
    )
    assert meth_rest == "zero_current"
    assert q_rest == 0.0


def test_fix05_d3_05_full_cell_dead_cycles_none_ee_summary_ce_and_normalize_ce():
    """D3-05: Dead trailing Q=0 cycles, None missing EE (no 50% penalty), unit-matched summary CE, normalize_ce_series."""
    from analysis.techniques.galvanostatic.common import normalize_ce_series
    from orchestration.observation_builder import extract_report_observation_fields
    from orchestration.scoring import compute_cell_performance_score, compute_observation_score

    # 1. Probe 10a: Trailing dead Q=0 cycles (Cycles 6-10 dead) -> final_q=0.0, retention=0.0%, non-viable
    raw_dead = CyclerRawData(
        time_s=[float(k * 3600) for k in range(10)],
        voltage_v=[1.2] * 10,
        current_ma=[0.0] * 10,
        cycle_number=list(range(1, 11)),
        capacity_discharge_mah=[0.40, 0.392, 0.380, 0.368, 0.360, 0.0, 0.0, 0.0, 0.0, 0.0],
        capacity_charge_mah=[0.404, 0.396, 0.384, 0.372, 0.364, 0.0, 0.0, 0.0, 0.0, 0.0],
        metadata={"is_cycle_summary": True, "capacity_is_specific": False},
    )
    norm_dead = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0, active_mass_mg=4.0)).process(
        raw_dead, auto_trim_rest=False
    )
    fc_dead = FullCellAnalyzer().analyze(norm_dead)
    assert fc_dead.capacity_unit == "mAh/g"
    assert fc_dead.initial_discharge_capacity_mah_g == pytest.approx(100.0, abs=0.1)
    assert fc_dead.final_discharge_capacity_mah_g == 0.0
    assert fc_dead.capacity_retention_percent == 0.0
    assert fc_dead.eol_80_cycle == 6
    assert fc_dead.sudden_death_cycle == 6
    assert fc_dead.failure_mode == "sudden_death"
    # Summary CE with active_mass_mg=4.0 MUST stay unit-matched (~99%, NOT 24,844%)!
    assert fc_dead.average_coulombic_efficiency_percent == pytest.approx(99.0, abs=0.2)
    assert fc_dead.anomalous_ce_detected is False
    # Missing EE in summary mode returns None (not 0.0)
    assert fc_dead.energy_efficiency_percent is None
    assert fc_dead.average_energy_efficiency_percent is None

    rep_dead = ElectrochemicalAnalysisReport(
        sample_id="FC_DEAD_TRAILING",
        file_source="dead_fc.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=ElectrodeGeometry(area_cm2=1.0, active_mass_mg=4.0),
        processed_data=norm_dead,
        full_cell=fc_dead,
    )
    fields_dead = extract_report_observation_fields(rep_dead)
    assert fields_dead.is_viable is False
    assert fields_dead.status == "failed"
    assert fields_dead.failure_mode == "sudden_death"
    assert compute_cell_performance_score(rep_dead) == 0.0

    # 2. Probe 10b: Healthy summary-mode full cell with retention=96.0% & no EE -> score=96.0 (NO 50% penalty!)
    raw_sum = CyclerRawData(
        time_s=[0.0, 3600.0, 7200.0],
        voltage_v=[1.3, 1.3, 1.3],
        current_ma=[0.0, 0.0, 0.0],
        cycle_number=[1, 2, 3],
        capacity_discharge_mah=[0.500, 0.490, 0.480],
        capacity_charge_mah=[0.505, 0.495, 0.485],
        metadata={"is_cycle_summary": True, "capacity_is_specific": False},
    )
    norm_sum = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0, active_mass_mg=4.0)).process(
        raw_sum, auto_trim_rest=False
    )
    fc_sum = FullCellAnalyzer().analyze(norm_sum)
    assert fc_sum.capacity_retention_percent == pytest.approx(96.0, abs=0.1)
    assert fc_sum.average_coulombic_efficiency_percent == pytest.approx(99.0, abs=0.2)
    assert fc_sum.energy_efficiency_percent is None
    assert fc_sum.average_energy_efficiency_percent is None

    rep_sum = ElectrochemicalAnalysisReport(
        sample_id="FC_SUMMARY_NO_EE",
        file_source="sum_fc.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=ElectrodeGeometry(area_cm2=1.0, active_mass_mg=4.0),
        processed_data=norm_sum,
        full_cell=fc_sum,
    )
    fields_sum = extract_report_observation_fields(rep_sum)
    assert fields_sum.is_viable is True
    assert fields_sum.objectives["average_energy_efficiency_percent"] is None
    assert any("missing energy efficiency" in w.lower() for w in fields_sum.qa_warnings)
    assert compute_cell_performance_score(rep_sum) == pytest.approx(96.0, abs=0.1)
    assert compute_observation_score(
        "Full Cell", fields_sum.objectives, fields_sum.is_viable, fields_sum.status
    ) == pytest.approx(96.0, abs=0.1)

    # 3. Probe 10c: normalize_ce_series preserves failed percentage cycles <= 1.05% without 100x inflation
    ces_pct, anom_pct = normalize_ce_series([99.5, 99.2, 50.0, 0.8, 1.02])
    assert ces_pct == [99.5, 99.2, 50.0, 0.8, 1.02]
    assert anom_pct == []

    # Fractional series still scales cleanly
    ces_frac, anom_frac = normalize_ce_series([0.995, 0.992, 0.008])
    assert ces_frac == [99.5, 99.2, 0.8]
    assert anom_frac == []


def test_fix05_d3_06_full_cell_retention_clamp_partial_discharge_eol_and_overcharge_short():
    """D3-06: Retention clamped <=100% in scorer, partial trailing discharge excluded, overcharge micro-short caught."""
    from orchestration.observation_builder import extract_report_observation_fields
    from orchestration.scoring import (
        _score_full_cell,
        compute_cell_performance_score,
        compute_observation_score,
    )

    # 1. Probe 10d: Cycle-1 activation artifact (10 -> 200 mAh/g = 2000% retention) clamped <= 100% in score
    assert _score_full_cell(2000.0, None) == 100.0
    assert _score_full_cell(2000.0, 80.0) == 90.0

    raw_act = CyclerRawData(
        time_s=[0.0, 3600.0, 7200.0],
        voltage_v=[1.3, 1.3, 1.3],
        current_ma=[0.0, 0.0, 0.0],
        cycle_number=[1, 2, 3],
        capacity_discharge_mah=[10.0, 195.0, 200.0],
        metadata={"is_cycle_summary": True, "capacity_is_specific": True},
    )
    norm_act = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0, active_mass_mg=2.0)).process(
        raw_act, auto_trim_rest=False
    )
    fc_act = FullCellAnalyzer().analyze(norm_act)
    assert fc_act.capacity_retention_percent == pytest.approx(2000.0, abs=0.1)  # Raw display preserved
    rep_act = ElectrochemicalAnalysisReport(
        sample_id="FC_ACT_2000",
        file_source="act_fc.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=ElectrodeGeometry(area_cm2=1.0, active_mass_mg=2.0),
        processed_data=norm_act,
        full_cell=fc_act,
    )
    assert compute_cell_performance_score(rep_act) == 100.0
    assert compute_observation_score("Full Cell", {"capacity_retention_percent": 2000.0}, True, "viable") == 100.0

    # 2. Probe 13a: Truncated 15% final discharge step (Cycle 6 stops at 1.65 V instead of 0.80 V cutoff)
    def _make_fc_cycles(specs: list[tuple[float, float, float, float]]) -> NormalizedElectrochemicalData:
        # Each spec: (chg_h, disch_h, chg_v_end, disch_v_end)
        t_l: list[float] = []
        v_l: list[float] = []
        i_l: list[float] = []
        c_l: list[int] = []
        t_cur = 0.0
        for cyc, (chg_h, disch_h, chg_v_end, disch_v_end) in enumerate(specs, start=1):
            n_c = max(6, int(round(20 * chg_h)))
            tc = np.linspace(t_cur, t_cur + chg_h * 3600.0, n_c, endpoint=False)
            t_l.extend(tc.tolist())
            v_l.extend(np.linspace(1.0, chg_v_end, n_c).tolist())
            i_l.extend([1.0] * n_c)
            c_l.extend([cyc] * n_c)
            t_cur += chg_h * 3600.0

            n_d = max(4, int(round(20 * disch_h)))
            td = np.linspace(t_cur, t_cur + disch_h * 3600.0, n_d, endpoint=False)
            t_l.extend(td.tolist())
            v_l.extend(np.linspace(chg_v_end, disch_v_end, n_d).tolist())
            i_l.extend([-1.0] * n_d)
            c_l.extend([cyc] * n_d)
            t_cur += disch_h * 3600.0

        raw = CyclerRawData(time_s=t_l, voltage_v=v_l, current_ma=i_l, cycle_number=c_l)
        return ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0, active_mass_mg=5.0)).process(
            raw, auto_trim_rest=False
        )

    norm_trunc_fc = _make_fc_cycles([
        (1.0, 0.98, 1.8, 0.8),
        (1.0, 0.98, 1.8, 0.8),
        (1.0, 0.97, 1.8, 0.8),
        (1.0, 0.97, 1.8, 0.8),
        (1.0, 0.96, 1.8, 0.8),
        (1.0, 0.15, 1.8, 1.65),  # stopped 15% into Cycle 6 discharge (never hit 0.8 V cutoff)
    ])
    fc_trunc = FullCellAnalyzer().analyze(norm_trunc_fc)
    assert fc_trunc.total_cycles == 5
    assert fc_trunc.capacity_retention_percent > 95.0
    assert any("truncated" in w.lower() for w in fc_trunc.warnings)

    # 3. Probe 13b: 5x infinite-charge micro-short on Cycle 5 (CE ~ 20%, voltage stuck at 1.30 V, retention = 100%)
    norm_micro_short = _make_fc_cycles([
        (1.0, 0.99, 1.8, 0.8),
        (1.0, 0.99, 1.8, 0.8),
        (1.0, 0.99, 1.8, 0.8),
        (1.0, 0.99, 1.8, 0.8),
        (5.0, 0.99, 1.3, 0.8),  # 5x charge duration -> CE ~ 19.8% micro-short!
    ])
    fc_ms = FullCellAnalyzer().analyze(norm_micro_short)
    assert fc_ms.total_cycles == 5
    assert fc_ms.overcharge_short_detected is True
    assert fc_ms.failure_mode == "overcharge_short"
    assert fc_ms.coulombic_efficiencies[-1] is not None and fc_ms.coulombic_efficiencies[-1] < 25.0
    assert any("micro-short" in w.lower() or "low ce" in w.lower() for w in fc_ms.warnings)

    rep_ms = ElectrochemicalAnalysisReport(
        sample_id="FC_MICRO_SHORT",
        file_source="micro_short_fc.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=ElectrodeGeometry(area_cm2=1.0, active_mass_mg=5.0),
        processed_data=norm_micro_short,
        full_cell=fc_ms,
    )
    fields_ms = extract_report_observation_fields(rep_ms)
    assert fields_ms.is_viable is False
    assert fields_ms.status == "shorted"
    assert fields_ms.failure_mode == "overcharge_short"
    assert compute_cell_performance_score(rep_ms) == 0.0
    assert compute_observation_score(
        "Full Cell", fields_ms.objectives, fields_ms.is_viable, fields_ms.status
    ) == 0.0

    # 4. Rate-capability step-down + recovery does NOT false-trigger sudden_death_cycle, while EoL-80% tracks fade
    raw_rate = CyclerRawData(
        time_s=[float(k * 3600) for k in range(5)],
        voltage_v=[1.3] * 5,
        current_ma=[0.0] * 5,
        cycle_number=[1, 2, 3, 4, 5],
        capacity_discharge_mah=[200.0, 195.0, 90.0, 88.0, 192.0],
        metadata={"is_cycle_summary": True, "capacity_is_specific": True},
    )
    norm_rate = ElectrochemicalNormalizer(ElectrodeGeometry(area_cm2=1.0, active_mass_mg=2.0)).process(
        raw_rate, auto_trim_rest=False
    )
    fc_rate = FullCellAnalyzer().analyze(norm_rate)
    assert fc_rate.sudden_death_cycle is None
    assert fc_rate.failure_mode == "none"
    assert fc_rate.eol_80_cycle == 3






