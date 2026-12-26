"""Focused unit regression tests for REF-04:
- 100% `models` facade re-export parity with `schemas/*` & unused-symbol cleanup
- `_DictCompatModel.keys()/values()/items()` optimization (zero `model_dump()` calls)
- `WetLabCampaignSnapshot` & `CampaignResult` JSON/relink round-trips
- `orchestration/observation_builder.py` finite-value sanitization & all-None non-viability
  across all 6 techniques + exact parity with `ui.services.bo_ledger._extract_tell_preview_from_report`
"""

from __future__ import annotations

from collections.abc import ItemsView, KeysView, ValuesView
from typing import Any, Dict, List, Optional
from unittest.mock import patch

from pydantic import ConfigDict
import pytest

import models
from orchestration.observation_builder import (
    build_observation_from_cell_result,
    extract_report_observation_fields,
)
import schemas
from schemas import (
    campaign as schemas_campaign,
    common as schemas_common,
    discovery as schemas_discovery,
    electrochemistry as schemas_electrochemistry,
    formulation as schemas_formulation,
)
from ui.services.bo_ledger import _extract_tell_preview_from_report

pytestmark = pytest.mark.unit


def _blank_norm() -> models.NormalizedElectrochemicalData:
    return models.NormalizedElectrochemicalData(
        time_s=[0.0, 60.0],
        display_time=[0.0, 1.0 / 60.0],
        voltage_v=[0.03, -0.03],
        current_ma=[1.0, -1.0],
    )


def _sample_anchor() -> models.ConcentrationAnchor:
    return models.ConcentrationAnchor(
        additive_name="Sodium citrate",
        smiles="O=C([O-])CC(O)(CC(=O)[O-])C(=O)[O-]",
        published_concentration=10.0,
        published_unit="mM",
        parent_electrolyte="2 M ZnSO4",
        parent_salt="ZnSO4",
        parent_molarity=2.0,
        target_electrolyte="1 M Zn(OTf)2",
        target_electrolyte_salt="Zn(OTf)2",
        target_salt_molarity=1.0,
        scaling_factor=0.7,
        shifted_anchor_conc=7.0,
        min_conc=1.0,
        max_conc=25.0,
        solubility_limit_mM=100.0,
        solubility_ceiling_mM=80.0,
        electrolyte_adjustment_rationale="Test rationale",
    )


# =====================================================================
# 1. Facade Re-Export Parity & Unused-Symbol Cleanup
# =====================================================================


def test_models_facade_reexport_parity_and_submodule_identities():
    """Every public & compat symbol in `schemas` is re-exported identically from `models`."""
    assert set(models.__all__) == set(schemas.__all__)
    assert len(models.__all__) == 40

    for name in schemas.__all__:
        assert hasattr(models, name), f"models missing re-export '{name}'"
        assert getattr(models, name) is getattr(schemas, name), f"Identity mismatch for '{name}'"

    # Submodule ownership spot-checks
    assert models._coerce_optional_float is schemas_common._coerce_optional_float
    assert models._DictCompatModel is schemas_common._DictCompatModel
    assert models.ExtractedAdditive is schemas_discovery.ExtractedAdditive
    assert models.CandidateMolecule is schemas_discovery.CandidateMolecule
    assert models.ElectrochemicalAnalysisReport is schemas_electrochemistry.ElectrochemicalAnalysisReport
    assert models.ActiveCyclingMetrics is schemas_electrochemistry.ActiveCyclingMetrics
    assert models.OptimizationObservation is schemas_formulation.OptimizationObservation
    assert models.DoEPlan is schemas_formulation.DoEPlan
    assert models.CampaignResult is schemas_campaign.CampaignResult
    assert models.WetLabCampaignSnapshot is schemas_campaign.WetLabCampaignSnapshot


def test_unused_schema_symbols_cleaned_and_referenced_fields_preserved():
    """Zero-ref symbols removed while test/LLM-referenced fields stay intact."""
    assert not hasattr(models, "ElectrolyteCompatibility")
    assert not hasattr(schemas, "ElectrolyteCompatibility")
    assert "allow_stock_resize" not in models.FormulationConstraints.model_fields

    # Legacy serialized JSON containing removed field still deserializes cleanly (extra='ignore')
    fc_legacy = models.FormulationConstraints.model_validate(
        {
            "additive_min_mM": 1.0,
            "additive_max_mM": 20.0,
            "salt_min_M": 0.5,
            "salt_max_M": 2.5,
            "allow_stock_resize": False,
        }
    )
    assert fc_legacy.additive_max_mM == 20.0

    # Referenced fields must remain intact
    assert "coordinate" in models.FormulationPoint.model_fields
    assert "temperature_celsius" in models.ZincIonBatteryContext.model_fields


# =====================================================================
# 2. _DictCompatModel Optimization (No model_dump() on Hot Paths)
# =====================================================================


def test_dict_compat_model_keys_values_items_skip_model_dump():
    """`keys()`, `values()`, `items()`, `[]`, `.get()`, `in` never call `model_dump()`."""

    class _ExtraAllowedCompat(models._DictCompatModel):
        model_config = ConfigDict(extra="allow")
        alpha: int = 1
        beta: Optional[str] = None

    active = models.ActiveCyclingMetrics(
        mean_overpotential_mv=28.5,
        mean_hysteresis_mv=57.0,
        active_lifespan_hours=120.0,
        active_cycles=60,
        data_points=3600,
    )
    snap = models.WetLabCampaignSnapshot(
        campaign_id="CAMP_OPT",
        target_salt="Zn(OTf)2",
        anchor=_sample_anchor(),
    )
    extra_obj = _ExtraAllowedCompat.model_validate({"alpha": 7, "custom_tag": "extra_val"})

    with patch.object(
        models._DictCompatModel,
        "model_dump",
        side_effect=AssertionError("model_dump() must not be invoked by dict-compat accessors"),
    ):
        # ActiveCyclingMetrics (no model_extra)
        keys_view = active.keys()
        vals_view = active.values()
        items_view = active.items()
        assert isinstance(keys_view, KeysView)
        assert isinstance(vals_view, ValuesView)
        assert isinstance(items_view, ItemsView)
        assert list(keys_view) == list(models.ActiveCyclingMetrics.model_fields)
        assert dict(items_view)["active_lifespan_hours"] == 120.0
        assert dict(active)["mean_overpotential_mv"] == 28.5
        assert {**active}["active_cycles"] == 60
        assert "active_cycles" in active
        assert 123 not in active

        # WetLabCampaignSnapshot returns live objects rather than deep-dumped dicts
        snap_items = dict(snap.items())
        assert snap_items["anchor"] is snap.anchor
        assert snap["anchor"] is snap.anchor
        assert list(snap.keys()) == list(models.WetLabCampaignSnapshot.model_fields)
        assert len(list(snap.values())) == len(models.WetLabCampaignSnapshot.model_fields)

        # Subclass with model_extra includes extra keys seamlessly
        assert list(extra_obj.keys()) == ["alpha", "beta", "custom_tag"]
        assert list(extra_obj.values()) == [7, None, "extra_val"]
        assert dict(extra_obj.items()) == {"alpha": 7, "beta": None, "custom_tag": "extra_val"}
        assert extra_obj["custom_tag"] == "extra_val"
        assert extra_obj.get("custom_tag") == "extra_val"
        assert extra_obj.get("beta", "fallback") == "fallback"
        assert "custom_tag" in extra_obj


# =====================================================================
# 3. WetLabCampaignSnapshot & CampaignResult Round-Trips
# =====================================================================


def test_wetlab_snapshot_and_campaign_result_roundtrips():
    """Verify DoEPlan/CampaignResult/WetLabCampaignSnapshot slim serialization & relinking."""
    anchor = _sample_anchor()
    constraints = models.FormulationConstraints.from_anchor(anchor, salt_range=(0.5, 2.5))
    symm_rep = models.ElectrochemicalAnalysisReport(
        sample_id="S01",
        file_source="S01.csv",
        technique=models.ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=models.ElectrodeGeometry(area_cm2=1.13097),
        processed_data=_blank_norm(),
        symmetric_cell=models.SymmetricCellAnalysis(
            total_cycles=50,
            total_lifespan_hours=100.0,
            mean_overpotential_mv=30.0,
            mean_hysteresis_mv=60.0,
            active_cycling_metrics=models.ActiveCyclingMetrics(
                active_lifespan_hours=100.0,
                mean_overpotential_mv=30.0,
                mean_hysteresis_mv=60.0,
                active_cycles=50,
                data_points=200,
            ),
        ),
    )
    cell = models.FormulatedCellResult(
        sample_id="S01",
        vial_id="A1",
        additive_conc_mM=7.0,
        salt_conc_M=1.0,
        analysis_report=symm_rep,
        performance_score=62.5,
        is_pareto_optimal=True,
        status="completed",
        data_origin="wet_lab",
    )
    obs = models.OptimizationObservation.from_cell_result(cell)
    plan = models.DoEPlan(
        plan_id="PLAN_R0",
        additive_name=anchor.additive_name,
        target_electrolyte_salt="Zn(OTf)2",
        target_salt_default_molarity=1.0,
        target_salt_molarity_range=[0.5, 2.5],
        method="bayesian",
        anchor=anchor,
        parameters=[],
        formulations=[
            models.FormulationPoint(
                sample_id="S01",
                additive_conc_mM=7.0,
                salt_conc_M=1.0,
                coordinate="A1",
            )
        ],
        electrolyte_adjustment_rationale="Test",
        prior_observations=[obs, cell],
    )
    sched = models.DispensingSchedule(
        schedule_id="SCHED_R0",
        target_electrolyte_salt="Zn(OTf)2",
        electrolyte_adjustment_rationale="Test",
        rack_format="24-vial rack",
        total_vials=1,
        total_volume_per_vial_uL=2000.0,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=4.0,
        salt_stock_name="Zn(OTf)2 Stock",
        vials=[
            models.RoboticVial(
                vial_id="A1",
                sample_id="S01",
                rack_format="24-vial rack",
                row="A",
                col=1,
                additive_conc_mM=7.0,
                salt_conc_M=1.0,
                target_volume_uL=2000.0,
                additive_stock_uL=140.0,
                salt_stock_uL=500.0,
                water_uL=1360.0,
            )
        ],
    )

    # WetLabCampaignSnapshot round-trip (zero raw time-series arrays serialized)
    snap = models.WetLabCampaignSnapshot(
        campaign_id="CAMP_RT",
        target_salt="Zn(OTf)2",
        anchor=anchor,
        constraints=constraints,
        observations=[obs],
        round_plans=[plan],
        round_schedules=[sched],
    )
    snap_json = snap.model_dump_json()
    assert "voltage_v" not in snap_json and "time_s" not in snap_json
    snap_reloaded = models.WetLabCampaignSnapshot.model_validate_json(snap_json)
    assert snap_reloaded.campaign_id == "CAMP_RT"
    assert len(snap_reloaded.existing_vials) == 1
    assert snap_reloaded.existing_vials[0].vial_id == "A1"
    assert len(snap_reloaded.round_plans[0].prior_observations) == 2
    assert all(
        isinstance(item, models.OptimizationObservation)
        for item in snap_reloaded.round_plans[0].prior_observations
    )

    # CampaignResult round-trip: auto-backfills observations & relinks Pareto/best back to cell_results
    camp = models.CampaignResult(
        campaign_id="CAMP_RT",
        target_salt="Zn(OTf)2",
        formulation_plan=plan,
        dispensing_schedule=sched,
        cell_results=[cell],
        pareto_optimal_candidates=[cell],
        best_candidate=cell,
        output_dir="tmp_out",
    )
    assert len(camp.observations) == 1
    assert camp.observations[0].objectives["active_lifespan_hours"] == 100.0
    dumped_camp = camp.model_dump(mode="json")
    assert "analysis_report" not in dumped_camp["best_candidate"]
    assert "analysis_report" not in dumped_camp["pareto_optimal_candidates"][0]

    camp_reloaded = models.CampaignResult.model_validate_json(camp.model_dump_json())
    assert camp_reloaded.best_candidate is camp_reloaded.cell_results[0]
    assert camp_reloaded.pareto_optimal_candidates[0] is camp_reloaded.cell_results[0]
    assert camp_reloaded.best_candidate.analysis_report is not None


# =====================================================================
# 4. Observation Builder: Non-Finite Sanitization & All-None Viability
# =====================================================================


def _wrap_cell(
    sample_id: str,
    report: Optional[models.ElectrochemicalAnalysisReport],
    *,
    status: str = "completed",
    metadata: Optional[Dict[str, Any]] = None,
) -> models.FormulatedCellResult:
    return models.FormulatedCellResult(
        sample_id=sample_id,
        vial_id="A1",
        additive_conc_mM=10.0,
        salt_conc_M=2.0,
        analysis_report=report,
        status=status,
        metadata=metadata or {},
    )


def test_observation_builder_nonfinite_and_all_none_across_all_six_techniques():
    """NaN/Inf inputs sanitize cleanly to None without ValidationError; empty primary metrics mark non-viable."""
    nan = float("nan")
    inf = float("inf")

    # 1. Symmetric: non-finite active metrics constructed bypassing pydantic validation
    symm_bad = models.SymmetricCellAnalysis.model_construct(
        technique="galvanostatic_symmetric",
        total_cycles=5,
        total_lifespan_hours=nan,
        mean_overpotential_mv=inf,
        mean_hysteresis_mv=nan,
        short_circuit_detected=False,
        soft_short_detected=False,
        failure_cycle=None,
        failure_time_hours=nan,
        failure_mode="none",
        cycle_metrics=[],
        active_cycling_metrics=models.ActiveCyclingMetrics.model_construct(
            mean_overpotential_mv=nan,
            mean_hysteresis_mv=inf,
            active_lifespan_hours=nan,
            active_cycles=5,
            data_points=10,
            performance_score=None,
            _fields_set={"mean_overpotential_mv", "mean_hysteresis_mv", "active_lifespan_hours", "active_cycles"},
        ),
        total_test_summary=None,
    )
    rep_symm_nan = models.ElectrochemicalAnalysisReport.model_construct(
        sample_id="S_SYMM_NAN",
        file_source="symm_nan.csv",
        technique=models.ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=models.ElectrodeGeometry(),
        processed_data=_blank_norm(),
        symmetric_cell=symm_bad,
        asymmetric_cell=None,
        full_cell=None,
        lsv=None,
        eis=None,
        cv=None,
        summary_metrics={},
        active_cycling_metrics=None,
        total_test_summary=None,
        visualization_html_path=None,
        created_at=None,
    )
    obs_symm = build_observation_from_cell_result(_wrap_cell("S_SYMM_NAN", rep_symm_nan))
    assert obs_symm.is_viable is False
    assert obs_symm.status == "failed"
    assert obs_symm.objectives["active_lifespan_hours"] is None
    assert obs_symm.objectives["mean_overpotential_mv"] is None
    assert obs_symm.extra_metrics["total_lifespan_hours"] is None

    # 2. Asymmetric: all non-finite -> sanitized None & non-viable; partial NaN -> viable with None nuc
    rep_asym_nan = models.ElectrochemicalAnalysisReport(
        sample_id="S_ASYM_NAN",
        file_source="asym_nan.csv",
        technique=models.ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC,
        geometry=models.ElectrodeGeometry(),
        processed_data=_blank_norm(),
        asymmetric_cell=models.AsymmetricHalfCellAnalysis(
            total_cycles=10,
            average_ce_percent=nan,
            final_ce_percent=inf,
            cumulative_capacity_mah_cm2=-inf,
            mean_nucleation_overpotential_mv=nan,
        ),
    )
    obs_asym_nan = models.OptimizationObservation.from_cell_result(_wrap_cell("S_ASYM_NAN", rep_asym_nan))
    assert obs_asym_nan.is_viable is False
    assert obs_asym_nan.status == "failed"
    assert obs_asym_nan.failure_mode == "missing_metrics"
    assert obs_asym_nan.objectives["average_ce_percent"] is None
    assert obs_asym_nan.objectives["mean_nucleation_overpotential_mv"] is None
    assert obs_asym_nan.extra_metrics["final_ce_percent"] is None

    rep_asym_partial = models.ElectrochemicalAnalysisReport(
        sample_id="S_ASYM_PART",
        file_source="asym_part.csv",
        technique=models.ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC,
        geometry=models.ElectrodeGeometry(),
        processed_data=_blank_norm(),
        asymmetric_cell=models.AsymmetricHalfCellAnalysis(
            total_cycles=10,
            average_ce_percent=99.0,
            final_ce_percent=99.1,
            cumulative_capacity_mah_cm2=5.0,
            mean_nucleation_overpotential_mv=nan,
        ),
    )
    obs_asym_part = models.OptimizationObservation.from_cell_result(_wrap_cell("S_ASYM_PART", rep_asym_partial))
    assert obs_asym_part.is_viable is True
    assert obs_asym_part.objectives["average_ce_percent"] == pytest.approx(99.0)
    assert obs_asym_part.objectives["mean_nucleation_overpotential_mv"] is None
    assert obs_asym_part.extra_metrics["neg_log10_ce_loss"] == pytest.approx(2.0, abs=1e-3)

    # 3. Full Cell: all non-finite -> sanitized None & non-viable; NaN avg_ee falls back to energy_efficiency_percent
    rep_fc_nan = models.ElectrochemicalAnalysisReport(
        sample_id="S_FC_NAN",
        file_source="fc_nan.csv",
        technique=models.ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=models.ElectrodeGeometry(),
        processed_data=_blank_norm(),
        full_cell=models.FullCellAnalysis(
            initial_discharge_capacity_mah_g=nan,
            final_discharge_capacity_mah_g=inf,
            capacity_retention_percent=nan,
            average_coulombic_efficiency_percent=nan,
            average_energy_efficiency_percent=inf,
            energy_efficiency_percent=nan,
            total_cycles=20,
        ),
    )
    obs_fc_nan = models.OptimizationObservation.from_cell_result(_wrap_cell("S_FC_NAN", rep_fc_nan))
    assert obs_fc_nan.is_viable is False
    assert obs_fc_nan.status == "failed"
    assert obs_fc_nan.failure_mode == "missing_metrics"
    assert obs_fc_nan.objectives["capacity_retention_percent"] is None
    assert obs_fc_nan.objectives["average_energy_efficiency_percent"] is None

    rep_fc_fb = models.ElectrochemicalAnalysisReport(
        sample_id="S_FC_FB",
        file_source="fc_fb.csv",
        technique=models.ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
        geometry=models.ElectrodeGeometry(),
        processed_data=_blank_norm(),
        full_cell=models.FullCellAnalysis(
            initial_discharge_capacity_mah_g=200.0,
            final_discharge_capacity_mah_g=180.0,
            capacity_retention_percent=90.0,
            average_energy_efficiency_percent=nan,
            energy_efficiency_percent=82.5,
            total_cycles=50,
        ),
    )
    obs_fc_fb = models.OptimizationObservation.from_cell_result(_wrap_cell("S_FC_FB", rep_fc_fb))
    assert obs_fc_fb.is_viable is True
    assert obs_fc_fb.objectives["average_energy_efficiency_percent"] == pytest.approx(82.5)

    # 4. EIS: NaN/Inf & all-None -> non-viable; overflow ASR product guarded
    rep_eis_nan = models.ElectrochemicalAnalysisReport(
        sample_id="S_EIS_NAN",
        file_source="eis_nan.mpt",
        technique=models.ElectrochemicalTechnique.EIS,
        geometry=models.ElectrodeGeometry(area_cm2=2.0),
        processed_data=_blank_norm(),
        eis=models.EISAnalysis(
            solution_resistance_rs_ohm=nan,
            charge_transfer_resistance_rct_ohm=inf,
            characteristic_frequency_hz=nan,
        ),
    )
    obs_eis_nan = models.OptimizationObservation.from_cell_result(_wrap_cell("S_EIS_NAN", rep_eis_nan))
    assert obs_eis_nan.is_viable is False
    assert obs_eis_nan.status == "failed"
    assert obs_eis_nan.failure_mode == "missing_metrics"
    assert obs_eis_nan.objectives["charge_transfer_resistance_rct_ohm"] is None
    assert obs_eis_nan.objectives["asr_rct_ohm_cm2"] is None

    rep_eis_none = models.ElectrochemicalAnalysisReport(
        sample_id="S_EIS_NONE",
        file_source="eis_none.mpt",
        technique=models.ElectrochemicalTechnique.EIS,
        geometry=models.ElectrodeGeometry(area_cm2=2.0),
        processed_data=_blank_norm(),
        eis=models.EISAnalysis(),
    )
    obs_eis_none = models.OptimizationObservation.from_cell_result(_wrap_cell("S_EIS_NONE", rep_eis_none))
    assert obs_eis_none.is_viable is False
    assert obs_eis_none.status == "failed"

    rep_eis_overflow = models.ElectrochemicalAnalysisReport(
        sample_id="S_EIS_OVF",
        file_source="eis_ovf.mpt",
        technique=models.ElectrochemicalTechnique.EIS,
        geometry=models.ElectrodeGeometry(area_cm2=10.0),
        processed_data=_blank_norm(),
        eis=models.EISAnalysis(charge_transfer_resistance_rct_ohm=1e308, solution_resistance_rs_ohm=5.0),
    )
    obs_eis_ovf = models.OptimizationObservation.from_cell_result(_wrap_cell("S_EIS_OVF", rep_eis_overflow))
    assert obs_eis_ovf.is_viable is True
    assert obs_eis_ovf.objectives["asr_rct_ohm_cm2"] is None
    assert obs_eis_ovf.objectives["asr_rs_ohm_cm2"] == pytest.approx(50.0)

    # 5. LSV: NaN/Inf & all-None -> non-viable; cathodic-only HER onset remains viable
    rep_lsv_nan = models.ElectrochemicalAnalysisReport(
        sample_id="S_LSV_NAN",
        file_source="lsv_nan.mpt",
        technique=models.ElectrochemicalTechnique.LSV,
        geometry=models.ElectrodeGeometry(),
        processed_data=_blank_norm(),
        lsv=models.LSVAnalysis(
            electrochemical_stability_window_v=nan,
            corrosion_current_jcorr_ma_cm2=inf,
            her_onset_potential_v=-inf,
            corrosion_potential_ecorr_v=nan,
            tafel_slope_cathodic_mv_per_dec=nan,
            tafel_slope_anodic_mv_per_dec=inf,
        ),
    )
    obs_lsv_nan = models.OptimizationObservation.from_cell_result(_wrap_cell("S_LSV_NAN", rep_lsv_nan))
    assert obs_lsv_nan.is_viable is False
    assert obs_lsv_nan.status == "failed"
    assert obs_lsv_nan.objectives["electrochemical_stability_window_v"] is None
    assert obs_lsv_nan.objectives["corrosion_current_jcorr_ma_cm2"] is None

    rep_lsv_her_only = models.ElectrochemicalAnalysisReport(
        sample_id="S_LSV_HER",
        file_source="lsv_her.mpt",
        technique=models.ElectrochemicalTechnique.LSV,
        geometry=models.ElectrodeGeometry(),
        processed_data=_blank_norm(),
        lsv=models.LSVAnalysis(her_onset_potential_v=-0.19),
    )
    obs_lsv_her = models.OptimizationObservation.from_cell_result(_wrap_cell("S_LSV_HER", rep_lsv_her_only))
    assert obs_lsv_her.is_viable is True
    assert obs_lsv_her.extra_metrics["her_onset_potential_v"] == pytest.approx(-0.19)

    # 6. CV: NaN/Inf & all-None -> non-viable; single valid metric -> viable
    rep_cv_nan = models.ElectrochemicalAnalysisReport(
        sample_id="S_CV_NAN",
        file_source="cv_nan.mpt",
        technique=models.ElectrochemicalTechnique.CV,
        geometry=models.ElectrodeGeometry(),
        processed_data=_blank_norm(),
        cv=models.CVAnalysis(
            nucleation_overpotential_mv=nan,
            peak_separation_delta_ep_mv=inf,
            current_ratio_ipa_ipc=nan,
            plating_onset_potential_v=-inf,
        ),
    )
    obs_cv_nan = models.OptimizationObservation.from_cell_result(_wrap_cell("S_CV_NAN", rep_cv_nan))
    assert obs_cv_nan.is_viable is False
    assert obs_cv_nan.status == "failed"
    assert obs_cv_nan.failure_mode == "missing_metrics"
    assert obs_cv_nan.objectives["nucleation_overpotential_mv"] is None
    assert obs_cv_nan.objectives["peak_separation_delta_ep_mv"] is None

    rep_cv_none = models.ElectrochemicalAnalysisReport(
        sample_id="S_CV_NONE",
        file_source="cv_none.mpt",
        technique=models.ElectrochemicalTechnique.CV,
        geometry=models.ElectrodeGeometry(),
        processed_data=_blank_norm(),
        cv=models.CVAnalysis(),
    )
    obs_cv_none = models.OptimizationObservation.from_cell_result(_wrap_cell("S_CV_NONE", rep_cv_none))
    assert obs_cv_none.is_viable is False
    assert obs_cv_none.status == "failed"

    # 7. Unknown technique report (all 6 sub-reports None) & metadata failure_mode preservation
    rep_unknown = models.ElectrochemicalAnalysisReport(
        sample_id="S_UNK",
        file_source="unk.csv",
        technique=models.ElectrochemicalTechnique.UNKNOWN,
        geometry=models.ElectrodeGeometry(),
        processed_data=_blank_norm(),
    )
    obs_unk = models.OptimizationObservation.from_cell_result(_wrap_cell("S_UNK", rep_unknown))
    assert obs_unk.is_viable is False
    assert obs_unk.status == "failed"
    assert obs_unk.failure_mode == "unrecognized_technique"

    obs_err = models.OptimizationObservation.from_cell_result(
        _wrap_cell("S_ERR", None, status="failed", metadata={"failure_mode": "analysis_error"})
    )
    assert obs_err.is_viable is False
    assert obs_err.status == "failed"
    assert obs_err.failure_mode == "analysis_error"


# =====================================================================
# 5. Parity Between Observation Builder & ui.services.bo_ledger Tell Preview
# =====================================================================


def test_observation_builder_parity_with_app_tell_preview_across_all_techniques():
    """`OptimizationObservation.from_cell_result` and `_extract_tell_preview_from_report` stay 100% in sync."""
    extract_tell_preview = _extract_tell_preview_from_report

    reports: List[models.ElectrochemicalAnalysisReport] = [
        # Symmetric healthy
        models.ElectrochemicalAnalysisReport(
            sample_id="P_SYMM_OK",
            file_source="symm_ok.csv",
            technique=models.ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
            geometry=models.ElectrodeGeometry(),
            processed_data=_blank_norm(),
            symmetric_cell=models.SymmetricCellAnalysis(
                total_cycles=40,
                total_lifespan_hours=80.0,
                mean_overpotential_mv=26.0,
                mean_hysteresis_mv=52.0,
                active_cycling_metrics=models.ActiveCyclingMetrics(
                    active_lifespan_hours=80.0,
                    mean_overpotential_mv=26.0,
                    mean_hysteresis_mv=52.0,
                    active_cycles=40,
                    data_points=400,
                ),
            ),
        ),
        # Symmetric Cycle-1 instant short
        models.ElectrochemicalAnalysisReport(
            sample_id="P_SYMM_C1",
            file_source="symm_c1.csv",
            technique=models.ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
            geometry=models.ElectrodeGeometry(),
            processed_data=_blank_norm(),
            symmetric_cell=models.SymmetricCellAnalysis(
                total_cycles=2,
                total_lifespan_hours=4.0,
                mean_overpotential_mv=1.0,
                mean_hysteresis_mv=2.0,
                short_circuit_detected=True,
                failure_cycle=1,
                failure_time_hours=0.2,
                failure_mode="dendritic_short",
                active_cycling_metrics=models.ActiveCyclingMetrics(
                    active_lifespan_hours=0.0,
                    mean_overpotential_mv=1.0,
                    mean_hysteresis_mv=2.0,
                    active_cycles=0,
                    data_points=0,
                ),
            ),
        ),
        # Asymmetric
        models.ElectrochemicalAnalysisReport(
            sample_id="P_ASYM",
            file_source="asym.csv",
            technique=models.ElectrochemicalTechnique.GALVANOSTATIC_ASYMMETRIC,
            geometry=models.ElectrodeGeometry(),
            processed_data=_blank_norm(),
            asymmetric_cell=models.AsymmetricHalfCellAnalysis(
                total_cycles=25,
                average_ce_percent=99.4,
                final_ce_percent=99.5,
                cumulative_capacity_mah_cm2=25.0,
                mean_nucleation_overpotential_mv=28.0,
            ),
        ),
        # Full Cell with EE fallback
        models.ElectrochemicalAnalysisReport(
            sample_id="P_FC",
            file_source="fc.csv",
            technique=models.ElectrochemicalTechnique.GALVANOSTATIC_FULL_CELL,
            geometry=models.ElectrodeGeometry(),
            processed_data=_blank_norm(),
            full_cell=models.FullCellAnalysis(
                initial_discharge_capacity_mah_g=240.0,
                final_discharge_capacity_mah_g=216.0,
                capacity_retention_percent=90.0,
                average_coulombic_efficiency_percent=99.6,
                average_energy_efficiency_percent=None,
                energy_efficiency_percent=83.0,
                total_cycles=100,
            ),
        ),
        # EIS viable + all-None failed
        models.ElectrochemicalAnalysisReport(
            sample_id="P_EIS_OK",
            file_source="eis_ok.mpt",
            technique=models.ElectrochemicalTechnique.EIS,
            geometry=models.ElectrodeGeometry(area_cm2=2.0),
            processed_data=_blank_norm(),
            eis=models.EISAnalysis(
                solution_resistance_rs_ohm=4.0,
                charge_transfer_resistance_rct_ohm=18.5,
                characteristic_frequency_hz=125.0,
            ),
        ),
        models.ElectrochemicalAnalysisReport(
            sample_id="P_EIS_NONE",
            file_source="eis_none.mpt",
            technique=models.ElectrochemicalTechnique.EIS,
            geometry=models.ElectrodeGeometry(area_cm2=2.0),
            processed_data=_blank_norm(),
            eis=models.EISAnalysis(),
        ),
        # LSV viable + NaN failed
        models.ElectrochemicalAnalysisReport(
            sample_id="P_LSV_OK",
            file_source="lsv_ok.mpt",
            technique=models.ElectrochemicalTechnique.LSV,
            geometry=models.ElectrodeGeometry(),
            processed_data=_blank_norm(),
            lsv=models.LSVAnalysis(
                electrochemical_stability_window_v=2.45,
                corrosion_current_jcorr_ma_cm2=0.08,
                her_onset_potential_v=-0.21,
                corrosion_potential_ecorr_v=-0.03,
            ),
        ),
        models.ElectrochemicalAnalysisReport(
            sample_id="P_LSV_NAN",
            file_source="lsv_nan.mpt",
            technique=models.ElectrochemicalTechnique.LSV,
            geometry=models.ElectrodeGeometry(),
            processed_data=_blank_norm(),
            lsv=models.LSVAnalysis(
                electrochemical_stability_window_v=float("nan"),
                corrosion_current_jcorr_ma_cm2=float("inf"),
            ),
        ),
        # CV viable + all-None failed
        models.ElectrochemicalAnalysisReport(
            sample_id="P_CV_OK",
            file_source="cv_ok.mpt",
            technique=models.ElectrochemicalTechnique.CV,
            geometry=models.ElectrodeGeometry(),
            processed_data=_blank_norm(),
            cv=models.CVAnalysis(
                nucleation_overpotential_mv=24.0,
                peak_separation_delta_ep_mv=145.0,
                current_ratio_ipa_ipc=0.97,
                plating_onset_potential_v=-0.04,
            ),
        ),
        models.ElectrochemicalAnalysisReport(
            sample_id="P_CV_NONE",
            file_source="cv_none.mpt",
            technique=models.ElectrochemicalTechnique.CV,
            geometry=models.ElectrodeGeometry(),
            processed_data=_blank_norm(),
            cv=models.CVAnalysis(),
        ),
        # Unknown
        models.ElectrochemicalAnalysisReport(
            sample_id="P_UNK",
            file_source="unk.csv",
            technique=models.ElectrochemicalTechnique.UNKNOWN,
            geometry=models.ElectrodeGeometry(),
            processed_data=_blank_norm(),
        ),
    ]

    for rep in reports:
        fields = extract_report_observation_fields(rep, min_viable_cycles=1)
        obs = models.OptimizationObservation.from_cell_result(_wrap_cell(rep.sample_id, rep))
        prev = extract_tell_preview(rep)

        assert prev["objectives"] == obs.objectives == fields.objectives, rep.sample_id
        assert prev["extra_metrics"] == obs.extra_metrics == fields.extra_metrics, rep.sample_id
        assert prev["is_viable"] is obs.is_viable is fields.is_viable, rep.sample_id
        assert prev["status"] == obs.status == fields.status, rep.sample_id
        assert prev["failure_mode"] == obs.failure_mode == fields.failure_mode, rep.sample_id
        assert prev["default_right_censored"] is obs.is_censored is fields.is_censored, rep.sample_id
        assert prev["censor_bound_hours"] == obs.censor_bound_hours == fields.censor_bound_hours, rep.sample_id
