"""
Unit tests for hardened Pydantic schemas, numeric coercion (A1-02),
physical domain bounds & typed Phase 3 metrics (A1-08), slim BO/wet-lab
schemas, and authentic CC-BY 4.0 samples/ integrity (A6-01).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError
from pypdf import PdfReader

from models import (
    ActiveCyclingMetrics,
    AsymmetricHalfCellAnalysis,
    BOCandidateSuggestion,
    BODiagnostics,
    CVAnalysis,
    Concentration,
    ConcentrationAnchor,
    CyclerRawData,
    DoEParameter,
    DoEPlan,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    ElectrodeGeometry,
    ExtractedAdditive,
    ExtractionResult,
    FormulatedCellResult,
    FormulationConstraints,
    FormulationPoint,
    FullCellAnalysis,
    LSVAnalysis,
    NormalizedElectrochemicalData,
    OptimizationObservation,
    PaperMetadata,
    PerformanceMetrics,
    RoboticVial,
    SymmetricCellAnalysis,
    TotalTestSummary,
    _coerce_optional_float,
)

pytestmark = pytest.mark.unit


# =====================================================================
# 1. A1-02: _coerce_optional_float & _validate_cycle_int hardening
# =====================================================================

class TestCoerceOptionalFloat:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            (15, 15.0),
            (0.0, 0.0),
            (-3.5, -3.5),
            ("15.0", 15.0),
            ("1e-3 M", 0.001),
            ("2.5e-2 mM", 0.025),
            ("2.5E+03 h", 2500.0),
            (".5 mM", 0.5),
            ("1,200 h", 1200.0),
            ("1,234,567.5 cycles", 1234567.5),
            ("10 mM quinone", 10.0),
            ("25 mM benzoquinone", 25.0),
            ("15 mM (pH unknown)", 15.0),
            ("10 mM acetone", 10.0),
            ("~37.5 mV", 37.5),
            ("> 2,500 h", 2500.0),
            ("-0.05 V", -0.05),
        ],
    )
    def test_valid_coercions(self, raw, expected):
        assert _coerce_optional_float(raw) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "raw",
        [
            None,
            True,
            False,
            "",
            "   ",
            float("nan"),
            float("inf"),
            float("-inf"),
            "NaN",
            "nan",
            "inf",
            "-inf",
            "+inf",
            "Infinity",
            "-Infinity",
            "1e500",
            "Unspecified / Not reported",
            "Unspecified",
            "Not reported",
            "Not reported (see Fig. 2)",
            "Not applicable",
            "N/A",
            "n/a",
            "none",
            "None",
            "null",
            "unknown",
            "Unknown (Table 1)",
        ],
    )
    def test_rejects_sentinels_and_non_finite(self, raw):
        assert _coerce_optional_float(raw) is None

    def test_performance_metrics_cycle_int_guards_non_finite(self):
        pm_nan = PerformanceMetrics(full_cell_cycle_count=float("nan"))
        assert pm_nan.full_cell_cycle_count is None

        pm_inf = PerformanceMetrics(full_cell_cycle_count=float("inf"))
        assert pm_inf.full_cell_cycle_count is None

        pm_str = PerformanceMetrics(full_cell_cycle_count="1,200 cycles")
        assert pm_str.full_cell_cycle_count == 1200

        pm_sent = PerformanceMetrics(full_cell_cycle_count="Unspecified / Not reported")
        assert pm_sent.full_cell_cycle_count is None

        with pytest.raises(ValidationError):
            PerformanceMetrics(full_cell_cycle_count=-10)

    def test_concentration_model_scientific_and_quinone(self):
        c1 = Concentration(value="1e-3 M", unit="M")
        assert c1.value == pytest.approx(0.001)

        c2 = Concentration(value="10 mM quinone", unit="mM")
        assert c2.value == pytest.approx(10.0)

        c3 = Concentration(value="1,200 mM", unit="mM")
        assert c3.value == pytest.approx(1200.0)

        c4 = Concentration(value=float("nan"), unit="mM")
        assert c4.value is None

        with pytest.raises(ValidationError):
            Concentration(value=-5.0, unit="mM")


# =====================================================================
# 2. A1-08: Provenance, physical bounds & typed Phase 3 metrics
# =====================================================================

class TestSchemaBoundsAndTyping:
    def test_paper_metadata_retains_citation_count_and_provenance(self):
        meta = PaperMetadata(
            paper_id="W4392662794",
            title="Test",
            citation_count=48,
            license="CC-BY-4.0",
            data_origin="openalex",
        )
        assert meta.citation_count == 48
        assert meta.license == "CC-BY-4.0"
        assert meta.data_origin == "openalex"

        with pytest.raises(ValidationError):
            PaperMetadata(paper_id="W1", title="Test", citation_count=-1)

    def test_extracted_additive_confidence_and_provenance(self):
        add = ExtractedAdditive(
            name="Sodium citrate",
            confidence_score=0.85,
            extraction_method="gemini",
            evidence_verified=True,
            data_origin="pdf_upload",
        )
        assert add.confidence_score == 0.85
        assert add.extraction_method == "gemini"
        assert add.evidence_verified is True

        for bad in (-0.01, 1.01, float("nan"), float("inf")):
            with pytest.raises(ValidationError):
                ExtractedAdditive(name="Bad", confidence_score=bad)

    def test_electrode_geometry_positive_bounds(self):
        geom = ElectrodeGeometry(area_cm2=1.13097, diameter_mm=12.0, active_mass_mg=2.5)
        assert geom.area_cm2 > 0

        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValidationError):
                ElectrodeGeometry(area_cm2=bad)
        with pytest.raises(ValidationError):
            ElectrodeGeometry(area_cm2=1.0, active_mass_mg=0.0)

    def test_doe_parameter_min_le_max(self):
        p = DoEParameter(
            name="additive",
            display_name="Additive",
            unit="mM",
            min_val=1.0,
            max_val=10.0,
            baseline_val=5.0,
        )
        assert p.min_val <= p.max_val

        with pytest.raises(ValidationError):
            DoEParameter(
                name="additive",
                display_name="Additive",
                unit="mM",
                min_val=15.0,
                max_val=10.0,
                baseline_val=12.0,
            )

    def test_robotic_vial_bounds_and_new_fields(self):
        v = RoboticVial(
            vial_id="A1",
            sample_id="S01",
            rack_format="24-vial rack",
            row="A",
            col=1,
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            temperature_C=25.0,
            target_volume_uL=2000.0,
            additive_stock_uL=200.0,
            salt_stock_uL=1000.0,
            water_uL=800.0,
        )
        assert v.sample_id == "S01"
        assert v.temperature_C == 25.0

        with pytest.raises(ValidationError):
            RoboticVial(
                vial_id="A1",
                rack_format="24-vial rack",
                row="A",
                col=1,
                additive_conc_mM=10.0,
                salt_conc_M=2.0,
                target_volume_uL=0.0,
                additive_stock_uL=0.0,
                salt_stock_uL=0.0,
                water_uL=0.0,
            )
        with pytest.raises(ValidationError):
            RoboticVial(
                vial_id="A1",
                rack_format="24-vial rack",
                row="A",
                col=1,
                additive_conc_mM=-1.0,
                salt_conc_M=2.0,
                target_volume_uL=1000.0,
                additive_stock_uL=0.0,
                salt_stock_uL=500.0,
                water_uL=500.0,
            )

    def test_cycler_and_normalized_array_length_consistency(self):
        # EIS-only CyclerRawData (empty time_s/voltage_v) is allowed
        eis_raw = CyclerRawData(
            frequency_hz=[1e5, 1e3, 10.0],
            z_real_ohm=[2.0, 10.0, 25.0],
            z_imag_ohm=[-0.5, -8.0, -3.0],
        )
        assert len(eis_raw.frequency_hz) == 3

        with pytest.raises(ValidationError, match="mismatched lengths"):
            CyclerRawData(time_s=[0.0, 1.0, 2.0], voltage_v=[0.1, 0.2], current_ma=[1.0, 1.0, 1.0])

        with pytest.raises(ValidationError, match="mismatched lengths"):
            CyclerRawData(frequency_hz=[100.0, 10.0], z_real_ohm=[5.0], z_imag_ohm=[-1.0, -2.0])

        with pytest.raises(ValidationError, match="mismatched lengths"):
            NormalizedElectrochemicalData(
                time_s=[0.0, 1.0, 2.0],
                display_time=[0.0, 1.0],
                voltage_v=[0.03, 0.03, 0.03],
                current_ma=[1.0, 1.0, 1.0],
            )

    def test_typed_dual_tier_metrics_dict_compat_and_report_sync(self):
        symm = SymmetricCellAnalysis(
            total_cycles=20,
            total_lifespan_hours=100.0,
            mean_overpotential_mv=25.0,
            mean_hysteresis_mv=50.0,
            short_circuit_detected=True,
            failure_cycle=12,
            failure_time_hours=60.0,
            failure_mode="dendritic_short",
            active_cycling_metrics={
                "mean_overpotential_mv": 35.0,
                "mean_hysteresis_mv": 70.0,
                "active_lifespan_hours": 60.0,
                "active_cycles": 11,
                "data_points": 3600,
            },
            total_test_summary={
                "nominal_duration_hours": 100.0,
                "total_data_points": 6000,
                "failure_mode": "dendritic_short",
                "failure_time_hours": 60.0,
                "failure_cycle": 12,
                "short_circuit_detected": True,
                "diagnostic_message": "Dendrite Short-Circuit Detected at 60.0 h",
            },
        )
        assert isinstance(symm.active_cycling_metrics, ActiveCyclingMetrics)
        assert isinstance(symm.total_test_summary, TotalTestSummary)
        # Attribute + dict-compat access both work seamlessly
        assert symm.active_cycling_metrics.active_lifespan_hours == 60.0
        assert symm.active_cycling_metrics["active_lifespan_hours"] == 60.0
        assert symm.active_cycling_metrics.get("mean_overpotential_mv") == 35.0
        assert "active_lifespan_hours" in symm.active_cycling_metrics
        assert symm.total_test_summary["failure_mode"] == "dendritic_short"

        # Partial dict compatibility (unset optional field returns caller default via .get)
        partial = ActiveCyclingMetrics.model_validate({"active_lifespan_hours": 5.0, "active_cycles": 2})
        assert partial.mean_overpotential_mv is None
        assert partial.get("mean_overpotential_mv", 40.0) == 40.0
        explicit_none = ActiveCyclingMetrics(mean_overpotential_mv=None, active_lifespan_hours=0.0, active_cycles=0)
        assert explicit_none.get("mean_overpotential_mv", 40.0) is None

        # Report auto-syncs top-level dual-tier metrics and formats technique cleanly
        report = ElectrochemicalAnalysisReport(
            sample_id="S01",
            file_source="cell.csv",
            technique="galvanostatic_symmetric",
            geometry=ElectrodeGeometry(),
            processed_data=NormalizedElectrochemicalData(),
            symmetric_cell=symm,
        )
        assert report.technique is ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC
        assert str(report.technique) == "galvanostatic_symmetric"
        assert report.active_cycling_metrics == symm.active_cycling_metrics
        assert report.total_test_summary == symm.total_test_summary
        dumped = json.loads(report.model_dump_json())
        assert dumped["technique"] == "galvanostatic_symmetric"
        assert dumped["active_cycling_metrics"]["active_lifespan_hours"] == 60.0


# =====================================================================
# 3. Slim BO & Wet-Lab Schemas
# =====================================================================

class TestBOSchemas:
    def test_formulation_constraints_validation_and_from_anchor(self):
        anchor = ConcentrationAnchor(
            additive_name="Tartaric acid",
            smiles="O=C(O)C(O)C(O)C(=O)O",
            published_concentration=20.0,
            published_unit="mM",
            parent_electrolyte="2 M ZnSO4",
            parent_salt="ZnSO4",
            parent_molarity=2.0,
            target_electrolyte="1 M Zn(OTf)2",
            target_electrolyte_salt="Zn(OTf)2",
            target_salt_molarity=1.0,
            scaling_factor=0.7,
            shifted_anchor_conc=14.0,
            min_conc=2.8,
            max_conc=42.0,
            solubility_limit_mM=50.0,
            solubility_ceiling_mM=40.0,
            is_capped_by_solubility=True,
            electrolyte_adjustment_rationale="Test",
        )
        fc = FormulationConstraints.from_anchor(
            anchor,
            salt_range=(0.5, 2.5),
            temperature_range=(20.0, 45.0),
            additive_stock_conc_mM=100.0,
            salt_stock_conc_M=4.0,
        )
        assert fc.effective_additive_max_mM == pytest.approx(40.0)
        assert fc.include_temperature is True
        assert fc.enforce_stock_balance is True
        assert fc.enforce_min_pipette is True
        assert fc.min_pipette_uL == 5.0

        # When ESOL is inapplicable, effective max is box max_mM
        fc_ungated = FormulationConstraints(
            additive_min_mM=1.0,
            additive_max_mM=50.0,
            salt_min_M=0.5,
            salt_max_M=2.5,
            solubility_ceiling_mM=20.0,
            solubility_applicable=False,
        )
        assert fc_ungated.effective_additive_max_mM == 50.0
        assert fc_ungated.include_temperature is False

        with pytest.raises(ValidationError):
            FormulationConstraints(
                additive_min_mM=10.0,
                additive_max_mM=5.0,
                salt_min_M=1.0,
                salt_max_M=2.0,
            )
        with pytest.raises(ValidationError):
            FormulationConstraints(
                additive_min_mM=1.0,
                additive_max_mM=10.0,
                salt_min_M=1.0,
                salt_max_M=2.0,
                temperature_min_C=25.0,  # missing temperature_max_C
            )

    def test_optimization_observation_from_cell_result_modes(self):
        # 1. Healthy right-censored survivor
        healthy_symm = SymmetricCellAnalysis(
            total_cycles=50,
            total_lifespan_hours=100.0,
            mean_overpotential_mv=32.5,
            mean_hysteresis_mv=65.0,
            failure_mode="none",
            active_cycling_metrics=ActiveCyclingMetrics(
                mean_overpotential_mv=32.5,
                mean_hysteresis_mv=65.0,
                active_lifespan_hours=100.0,
                active_cycles=50,
                data_points=6000,
            ),
            total_test_summary=TotalTestSummary(
                nominal_duration_hours=100.0,
                total_data_points=6000,
                failure_mode="none",
            ),
        )
        healthy_report = ElectrochemicalAnalysisReport(
            sample_id="S01",
            file_source="S01_healthy.csv",
            technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
            geometry=ElectrodeGeometry(),
            processed_data=NormalizedElectrochemicalData(
                time_s=[0.0, 3600.0],
                display_time=[0.0, 1.0],
                voltage_v=[0.032, -0.032],
                current_ma=[1.13, -1.13],
            ),
            symmetric_cell=healthy_symm,
            created_at="2026-12-22T00:00:00Z",
        )
        cell_ok = FormulatedCellResult(
            sample_id="S01",
            vial_id="A1",
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            temperature_C=25.0,
            analysis_report=healthy_report,
            performance_score=60.6,
            status="completed",
            iteration_round=0,
        )
        obs_ok = OptimizationObservation.from_cell_result(
            cell_ok, data_origin="wet_lab", source_sha256="abc123"
        )
        assert obs_ok.is_viable is True
        assert obs_ok.is_censored is True
        assert obs_ok.censor_bound_hours == 100.0
        assert obs_ok.status == "censored"
        assert obs_ok.objectives["active_lifespan_hours"] == 100.0
        assert obs_ok.objectives["mean_overpotential_mv"] == 32.5
        assert obs_ok.source_filename == "S01_healthy.csv"
        assert obs_ok.source_sha256 == "abc123"
        assert "time_s" not in obs_ok.model_dump_json()

        # 2. Mid-test dendritic short (cycled cleanly before shorting at 60 h)
        mid_short_symm = SymmetricCellAnalysis(
            total_cycles=50,
            total_lifespan_hours=100.0,
            mean_overpotential_mv=20.0,
            mean_hysteresis_mv=40.0,
            short_circuit_detected=True,
            failure_cycle=30,
            failure_time_hours=60.0,
            failure_mode="dendritic_short",
            active_cycling_metrics=ActiveCyclingMetrics(
                mean_overpotential_mv=35.0,
                mean_hysteresis_mv=70.0,
                active_lifespan_hours=60.0,
                active_cycles=29,
                data_points=3600,
            ),
        )
        cell_mid = FormulatedCellResult(
            sample_id="S02",
            vial_id="A2",
            additive_conc_mM=20.0,
            salt_conc_M=2.0,
            analysis_report=ElectrochemicalAnalysisReport(
                sample_id="S02",
                file_source="S02_short.csv",
                technique="galvanostatic_symmetric",
                geometry=ElectrodeGeometry(),
                processed_data=NormalizedElectrochemicalData(),
                symmetric_cell=mid_short_symm,
            ),
            status="completed",
        )
        obs_mid = OptimizationObservation.from_cell_result(cell_mid)
        assert obs_mid.is_viable is True
        assert obs_mid.is_censored is False
        assert obs_mid.status == "shorted"
        assert obs_mid.objectives["active_lifespan_hours"] == 60.0
        assert obs_mid.objectives["mean_overpotential_mv"] == 35.0

        # 3. Cycle-1 instant short -> non-viable AND overpotential masked to None!
        c1_short_symm = SymmetricCellAnalysis(
            total_cycles=10,
            total_lifespan_hours=20.0,
            mean_overpotential_mv=1.2,
            mean_hysteresis_mv=2.4,
            short_circuit_detected=True,
            failure_cycle=1,
            failure_time_hours=0.1,
            failure_mode="dendritic_short",
            active_cycling_metrics=ActiveCyclingMetrics(
                mean_overpotential_mv=1.2,
                mean_hysteresis_mv=2.4,
                active_lifespan_hours=0.0,
                active_cycles=0,
                data_points=0,
            ),
        )
        cell_c1 = FormulatedCellResult(
            sample_id="S03",
            vial_id="A3",
            additive_conc_mM=50.0,
            salt_conc_M=2.5,
            analysis_report=ElectrochemicalAnalysisReport(
                sample_id="S03",
                file_source="S03_dead.csv",
                technique="galvanostatic_symmetric",
                geometry=ElectrodeGeometry(),
                processed_data=NormalizedElectrochemicalData(),
                symmetric_cell=c1_short_symm,
            ),
            status="completed",
        )
        obs_c1 = OptimizationObservation.from_cell_result(cell_c1)
        assert obs_c1.is_viable is False
        assert obs_c1.is_censored is False
        assert obs_c1.status == "shorted"
        assert obs_c1.objectives["mean_overpotential_mv"] is None

        # 4. Pending cycling cell
        cell_pending = FormulatedCellResult(
            sample_id="S04",
            vial_id="A4",
            additive_conc_mM=5.0,
            salt_conc_M=1.5,
            status="pending_cycling",
        )
        obs_pending = OptimizationObservation.from_cell_result(cell_pending)
        assert obs_pending.status == "pending_cycling"
        assert obs_pending.is_viable is False

        # 5. Non-symmetric techniques (Asymmetric anomalous CE, Full Cell, EIS, LSV, CV)
        obs_asym_bad = OptimizationObservation.from_cell_result(
            FormulatedCellResult(
                sample_id="S05",
                vial_id="A5",
                additive_conc_mM=5.0,
                salt_conc_M=2.0,
                analysis_report=ElectrochemicalAnalysisReport(
                    sample_id="S05",
                    file_source="asym.csv",
                    technique="galvanostatic_asymmetric",
                    geometry=ElectrodeGeometry(),
                    processed_data=NormalizedElectrochemicalData(),
                    asymmetric_cell=AsymmetricHalfCellAnalysis(
                        total_cycles=20,
                        average_ce_percent=112.0,
                        final_ce_percent=110.0,
                        cumulative_capacity_mah_cm2=20.0,
                        mean_nucleation_overpotential_mv=45.0,
                    ),
                ),
            )
        )
        assert obs_asym_bad.is_viable is False
        assert obs_asym_bad.failure_mode == "anomalous_ce"

        # Legacy serialized EIS report deserializes safely via extra='ignore' and is treated as unsupported
        legacy_eis_report = ElectrochemicalAnalysisReport.model_validate_json(
            '{"sample_id": "S06", "file_source": "eis.csv", "technique": "eis", '
            '"geometry": {"area_cm2": 1.0}, "processed_data": {}, '
            '"eis": {"technique": "eis", "solution_resistance_rs_ohm": 2.5, '
            '"charge_transfer_resistance_rct_ohm": 38.0, "characteristic_frequency_hz": 120.0}}'
        )
        assert legacy_eis_report.technique == ElectrochemicalTechnique.EIS
        obs_eis = OptimizationObservation.from_cell_result(
            FormulatedCellResult(
                sample_id="S06",
                vial_id="A6",
                additive_conc_mM=5.0,
                salt_conc_M=2.0,
                analysis_report=legacy_eis_report,
            )
        )
        assert obs_eis.is_viable is False
        assert obs_eis.failure_mode == "unrecognized_technique"
        assert obs_eis.objectives == {}

        obs_fc = OptimizationObservation.from_cell_result(
            FormulatedCellResult(
                sample_id="S07",
                vial_id="A7",
                additive_conc_mM=5.0,
                salt_conc_M=2.0,
                analysis_report=ElectrochemicalAnalysisReport(
                    sample_id="S07",
                    file_source="fc.csv",
                    technique="galvanostatic_full_cell",
                    geometry=ElectrodeGeometry(),
                    processed_data=NormalizedElectrochemicalData(),
                    full_cell=FullCellAnalysis(
                        initial_discharge_capacity_mah_g=250.0,
                        final_discharge_capacity_mah_g=225.0,
                        capacity_retention_percent=90.0,
                        average_coulombic_efficiency_percent=99.4,
                        average_energy_efficiency_percent=84.5,
                        total_cycles=200,
                    ),
                ),
            )
        )
        assert obs_fc.objectives["capacity_retention_percent"] == 90.0
        assert obs_fc.objectives["average_energy_efficiency_percent"] == 84.5

        obs_lsv = OptimizationObservation.from_cell_result(
            FormulatedCellResult(
                sample_id="S08",
                vial_id="A8",
                additive_conc_mM=5.0,
                salt_conc_M=2.0,
                analysis_report=ElectrochemicalAnalysisReport(
                    sample_id="S08",
                    file_source="lsv.csv",
                    technique="lsv",
                    geometry=ElectrodeGeometry(),
                    processed_data=NormalizedElectrochemicalData(),
                    lsv=LSVAnalysis(
                        electrochemical_stability_window_v=2.35,
                        corrosion_current_jcorr_ma_cm2=0.05,
                        her_onset_potential_v=-0.18,
                    ),
                ),
            )
        )
        assert obs_lsv.objectives["electrochemical_stability_window_v"] == 2.35

        obs_cv = OptimizationObservation.from_cell_result(
            FormulatedCellResult(
                sample_id="S09",
                vial_id="A9",
                additive_conc_mM=5.0,
                salt_conc_M=2.0,
                analysis_report=ElectrochemicalAnalysisReport(
                    sample_id="S09",
                    file_source="cv.csv",
                    technique="cv",
                    geometry=ElectrodeGeometry(),
                    processed_data=NormalizedElectrochemicalData(),
                    cv=CVAnalysis(
                        nucleation_overpotential_mv=31.0,
                        peak_separation_delta_ep_mv=180.0,
                        current_ratio_ipa_ipc=0.96,
                    ),
                ),
            )
        )
        assert obs_cv.objectives["nucleation_overpotential_mv"] == 31.0

    def test_optimization_observation_rejects_nan_metrics(self):
        with pytest.raises(ValidationError):
            OptimizationObservation(
                sample_id="S_BAD",
                additive_conc_mM=10.0,
                salt_conc_M=2.0,
                objectives={"active_lifespan_hours": float("nan")},
            )

    def test_bo_diagnostics_roundtrip_in_doe_plan_metadata(self):
        cand = BOCandidateSuggestion(
            sample_id="S04",
            additive_conc_mM=12.5,
            salt_conc_M=1.8,
            predicted_means={"active_lifespan_hours": 145.0, "mean_overpotential_mv": 28.0},
            predicted_stds={"active_lifespan_hours": 14.2, "mean_overpotential_mv": 3.5},
            viability_probability=0.93,
            acquisition_value=0.412,
            acquisition_name="feasible_ehvi",
            rationale="High EHVI along low-overpotential ridge",
        )
        diag = BODiagnostics(
            iteration_round=1,
            strategy="balanced",
            acquisition_function="feasible_ehvi",
            n_observations_total=6,
            n_observations_viable=5,
            n_observations_failed=1,
            n_observations_censored=2,
            active_objectives=["active_lifespan_hours", "mean_overpotential_mv"],
            objective_directions={
                "active_lifespan_hours": "maximize",
                "mean_overpotential_mv": "minimize",
            },
            gp_lengthscales={"active_lifespan_hours": [0.45, 0.82]},
            gp_noise_levels={"active_lifespan_hours": 0.05},
            viability_classifier_active=True,
            tobit_em_iterations=3,
            pareto_hypervolume=1240.5,
            best_viable_score=88.2,
            solve_time_ms=18.4,
            feasible_fraction=0.78,
            candidates=[cand],
        )
        anchor = ConcentrationAnchor(
            additive_name="Sodium citrate",
            published_concentration=1.0,
            published_unit="mM",
            parent_electrolyte="2 M ZnSO4",
            parent_salt="ZnSO4",
            parent_molarity=2.0,
            target_electrolyte="1 M Zn(OTf)2",
            target_electrolyte_salt="Zn(OTf)2",
            target_salt_molarity=1.0,
            scaling_factor=0.7,
            shifted_anchor_conc=0.7,
            min_conc=0.14,
            max_conc=2.1,
            electrolyte_adjustment_rationale="Test",
        )
        obs = OptimizationObservation(
            sample_id="S01",
            vial_id="A1",
            additive_conc_mM=0.7,
            salt_conc_M=1.0,
            objectives={"active_lifespan_hours": 100.0, "mean_overpotential_mv": 30.0},
            is_viable=True,
        )
        plan = DoEPlan(
            plan_id="DOE_BO_R1",
            additive_name="Sodium citrate",
            target_electrolyte_salt="Zn(OTf)2",
            target_salt_default_molarity=1.0,
            target_salt_molarity_range=[0.5, 2.5],
            method="bayesian",
            anchor=anchor,
            parameters=[],
            formulations=[
                FormulationPoint(
                    sample_id="S04",
                    additive_conc_mM=12.5,
                    salt_conc_M=1.8,
                    point_type="bo_candidate",
                )
            ],
            electrolyte_adjustment_rationale="Test",
            metadata={"bo_diagnostics": diag.model_dump()},
            iteration_round=1,
            prior_observations=[obs],
        )
        reloaded = DoEPlan.model_validate_json(plan.model_dump_json())
        restored_diag = BODiagnostics.model_validate(reloaded.metadata["bo_diagnostics"])
        assert restored_diag.pareto_hypervolume == pytest.approx(1240.5)
        assert restored_diag.candidates[0].viability_probability == pytest.approx(0.93)
        assert isinstance(reloaded.prior_observations[0], OptimizationObservation)

        with pytest.raises(ValidationError):
            BOCandidateSuggestion(
                sample_id="S_BAD",
                additive_conc_mM=5.0,
                salt_conc_M=1.0,
                predicted_stds={"active_lifespan_hours": -1.0},
            )


# =====================================================================
# 4. A6-01: Authentic CC-BY 4.0 samples/ Data Integrity Verification
# =====================================================================

class TestAuthenticSamplesIntegrity:
    def test_sample_pdf_is_verified_cc_by_paper(self):
        pdf_path = Path("samples/sample_zib_paper.pdf")
        assert pdf_path.exists()
        raw = pdf_path.read_bytes()
        assert raw.startswith(b"%PDF-")
        reader = PdfReader(str(pdf_path))
        assert len(reader.pages) >= 5
        text = re.sub(r"\s+", " ", "\n".join((p.extract_text() or "") for p in reader.pages))
        assert "10.3390/batteries10030097" in text
        assert "Creative Commons Attribution (CC BY)" in text
        assert "Sodium Citrate" in text

    def test_sample_extraction_json_grounded_in_verified_pdf(self):
        ext_path = Path("samples/test_extraction.json")
        assert ext_path.exists()
        data = json.loads(ext_path.read_text(encoding="utf-8"))
        res = ExtractionResult.model_validate(data)

        assert res.paper_metadata.doi == "10.3390/batteries10030097"
        assert res.paper_metadata.license == "CC-BY-4.0"
        assert res.paper_metadata.citation_count is not None and res.paper_metadata.citation_count > 0
        assert res.paper_metadata.data_origin == "verified_oa_sample"
        assert len(res.additives) == 1
        add = res.additives[0]
        assert add.name == "Sodium citrate"
        assert add.optimal_concentration.value == pytest.approx(1.0)
        assert add.optimal_concentration.unit == "mM"
        assert add.evidence_verified is True

        # Verbatim evidence quote must exist in samples/sample_zib_paper.pdf
        reader = PdfReader("samples/sample_zib_paper.pdf")
        pdf_norm = re.sub(r"\s+", " ", "\n".join((p.extract_text() or "") for p in reader.pages))
        assert add.extraction_evidence in pdf_norm

    def test_sample_abstracts_json_authentic_and_stale_artifacts_removed(self):
        abs_path = Path("samples/test_abstracts.json")
        assert abs_path.exists()
        entries = json.loads(abs_path.read_text(encoding="utf-8"))
        assert len(entries) == 2
        dois = {e["doi"] for e in entries}
        assert "10.3390/batteries10030097" in dois
        assert "10.3390/molecules29040874" in dois
        for e in entries:
            assert e["license"] == "CC-BY-4.0"
            assert "10.1038/s41560-024-00000-0" not in json.dumps(e)

        assert not Path("samples/benchmark_symmetric_report.json").exists()
        assert not Path("samples/benchmark_symmetric_dashboard.html").exists()
        assert Path("samples/README.md").exists()
