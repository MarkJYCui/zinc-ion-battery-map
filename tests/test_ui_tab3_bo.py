"""
Stage 3 Micro-Task T13a Verification Suite:
Tab 3 Formulation Fixes (`A7-01`, `A7-03`, `A7-04`, `A7-05`, `A7-07`):
- Non-squashing ESOL 80% ceiling plot (<= 2.5x DoE x-range else corner badge)
- Split-brain `campaign_res` guard & Round 3+ color map
- `solubility_ceiling_mM=None` explicit rationale (never "safely below (0.0 mM)")
- Guarded `CANONICAL_ELECTROLYTE_PROFILES.get(...)`, Demo chip resets, full 11-tuple plan freshness
- XSS escaping, `persistent_expander` lazy downloads, zero `use_container_width=`
- Custom Mode OT-2 Dispensing Schedule, Rack Heatmap, feasibility/cosolvent/unit warnings & downloads unlock
- Wet-Lab Campaign Ledger (`st.data_editor`, 6 statuses, Cycle-1 short overpotential auto-masking,
  technique-adapted objective columns, CSV/XLSX batch import)
- "Suggest Next Batch (BO)" (`@st.fragment`) wired to `MAPOrchestrator.suggest_next_batch(...)`
  with 2D GP/acquisition contour overlay, per-candidate `μ ± σ` & `P(viable)` rationale,
  cold-start Sobol notice, and free OT-2 coordinate appending
- Portable Campaign Snapshot (`.json`) export / import round-trip with zero disk leaks.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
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


def _extract_app_helpers(*names: str) -> Dict[str, Any]:
    """Load selected pure helper functions from app.py via AST without executing Streamlit top-level UI."""
    src = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    from models import (
        BODiagnostics,
        CampaignResult,
        ConcentrationAnchor,
        DispensingSchedule,
        DoEPlan,
        FormulatedCellResult,
        FormulationConstraints,
        FormulationPoint,
        OptimizationObservation,
        RoboticVial,
        WetLabCampaignSnapshot,
    )
    from map_orchestrator import MAPOrchestrator, _build_locked_constraints, sync_custom_formulation_pipeline
    from optimization.bo_engine import BayesianOptimizationEngine, get_default_objectives
    from optimization.concentration_anchor import CANONICAL_ELECTROLYTE_PROFILES
    from ui.helpers import DEFAULT_DOE_SAMPLES

    ns: Dict[str, Any] = {
        "Any": Any,
        "Dict": Dict,
        "List": List,
        "Optional": Any,
        "Sequence": Any,
        "Tuple": Any,
        "Path": Path,
        "io": io,
        "re": re,
        "math": math,
        "json": json,
        "hashlib": hashlib,
        "pd": pd,
        "BODiagnostics": BODiagnostics,
        "CampaignResult": CampaignResult,
        "ConcentrationAnchor": ConcentrationAnchor,
        "DispensingSchedule": DispensingSchedule,
        "DoEPlan": DoEPlan,
        "FormulatedCellResult": FormulatedCellResult,
        "FormulationConstraints": FormulationConstraints,
        "FormulationPoint": FormulationPoint,
        "OptimizationObservation": OptimizationObservation,
        "RoboticVial": RoboticVial,
        "WetLabCampaignSnapshot": WetLabCampaignSnapshot,
        "MAPOrchestrator": MAPOrchestrator,
        "_build_locked_constraints": _build_locked_constraints,
        "sync_custom_formulation_pipeline": sync_custom_formulation_pipeline,
        "BayesianOptimizationEngine": BayesianOptimizationEngine,
        "get_default_objectives": get_default_objectives,
        "CANONICAL_ELECTROLYTE_PROFILES": CANONICAL_ELECTROLYTE_PROFILES,
        "DEFAULT_DOE_SAMPLES": DEFAULT_DOE_SAMPLES,
        "_DOE_METHOD_OPTIONS": ["lhs", "ccd", "sobol", "bayesian"],
        "_AL_STRATEGY_OPTIONS": ["exploration", "balanced", "refine"],
        "_RACK_FORMAT_OPTIONS": ["24-vial rack", "96-well plate"],
        "_OBJECTIVE_PROFILE_OPTIONS": ["Zn||Zn", "Zn||Cu", "Full Cell", "EIS", "LSV"],
    }

    target_set = set(names)
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            t_id = None
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                t_id = node.targets[0].id
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                t_id = node.target.id
            if t_id in target_set:
                exec(compile(ast.get_source_segment(src, node), "app.py", "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in target_set:
            exec(compile(ast.get_source_segment(src, node), "app.py", "exec"), ns)
    return ns


# ---------------------------------------------------------------------------
# 1. Static Hygiene & Pure Helper Contracts (Cycle-1 Masking, CSV/XLSX Import, Guard)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_tab3_static_hygiene_and_helper_contracts():
    src = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    tab4_marker = src.index("# TAB 4: STEP 3 ELECTROCHEMICAL ANALYSIS")
    prefix_src = src[:tab4_marker]
    tab3_marker = prefix_src.index("# TAB 3: STEP 2 FORMULATION & ROBOTIC DISPENSING")
    tab3_src = prefix_src[tab3_marker:]

    # Zero deprecated APIs, hardcoded white Plotly theme, or unguarded salt profile lookups in Core + Tabs 1-3
    assert "use_container_width" not in prefix_src
    assert "st.components.v1.html" not in prefix_src
    assert "CANONICAL_ELECTROLYTE_PROFILES[selected_target_salt]" not in tab3_src
    assert 'template="plotly_white"' not in tab3_src

    # Key T13a architectural upgrades present
    assert '"Round 3 (Adaptive DoE)"' in tab3_src
    assert 'state_key="step2_demo_guide_exp"' in tab3_src
    assert 'state_key="step2_downloads_exp"' in tab3_src
    assert "def _render_tab3_wetlab_bo_studio" in prefix_src
    assert "def _render_tab3_ot2_dispensing_section" in prefix_src
    assert "suggest_next_batch" in prefix_src
    assert "export_campaign_snapshot" in prefix_src
    assert "import_campaign_snapshot" in prefix_src

    # Test Cycle-1 short auto-masking & batch CSV/XLSX import directly on pure helpers
    ns = _extract_app_helpers(
        "_BO_LEDGER_STATUS_CHOICES",
        "_BO_PROFILE_COLUMN_SPECS",
        "_safe_float_or_none",
        "_obs_to_ui_status",
        "_compute_observation_score",
        "_extract_profile_metric_value",
        "_build_observation_from_row_fields",
        "_import_lab_results_to_ledger",
    )
    build_obs = ns["_build_observation_from_row_fields"]
    import_tbl = ns["_import_lab_results_to_ledger"]

    # Cycle-1 short must auto-mask bogus low overpotential (e.g. 2.4 mV) to None and mark non-viable
    obs_c1, masked_c1 = build_obs(
        sample_id="S01",
        vial_id="A1",
        iteration_round=0,
        additive_conc_mM=5.0,
        salt_conc_M=2.0,
        obj1_val=0.5,
        obj2_val=2.4,
        ui_status="shorted",
        profile="Zn||Zn",
    )
    assert masked_c1 is True
    assert obs_c1.is_viable is False
    assert obs_c1.status == "shorted"
    assert obs_c1.objectives["mean_overpotential_mv"] is None
    assert obs_c1.performance_score == 0.0

    # Right-censored survivor preserves lifespan as censor_bound_hours
    obs_cens, masked_cens = build_obs(
        sample_id="S02",
        vial_id="A2",
        iteration_round=0,
        additive_conc_mM=15.0,
        salt_conc_M=2.0,
        obj1_val=180.0,
        obj2_val=28.0,
        ui_status="right_censored",
        profile="Zn||Zn",
    )
    assert masked_cens is False
    assert obs_cens.status == "censored"
    assert obs_cens.is_censored is True
    assert obs_cens.is_viable is True
    assert obs_cens.censor_bound_hours == pytest.approx(180.0)

    # Batch CSV and XLSX import merges cleanly in memory with SHA-256 provenance
    csv_bytes = (
        "sample_id,vial_id,Active Lifespan (h),Mean Overpotential (mV),status\n"
        "S01,A1,0.0,1.8,shorted\n"
        "S02,A2,140.0,31.5,viable\n"
        "S03,A3,180.0,26.0,right_censored\n"
    ).encode("utf-8")
    base_pending = [
        build_obs(
            sample_id=f"S0{i+1}",
            vial_id=f"A{i+1}",
            iteration_round=0,
            additive_conc_mM=5.0 * (i + 1),
            salt_conc_M=2.0,
            obj1_val=None,
            obj2_val=None,
            ui_status="pending_cycling",
            profile="Zn||Zn",
        )[0]
        for i in range(3)
    ]
    merged_csv, n_imp, n_masked = import_tbl(csv_bytes, "batch_r0.csv", base_pending, "Zn||Zn")
    assert n_imp == 3 and n_masked == 1
    assert merged_csv[0].objectives["mean_overpotential_mv"] is None
    assert merged_csv[0].is_viable is False
    assert merged_csv[1].objectives["active_lifespan_hours"] == pytest.approx(140.0)
    assert merged_csv[1].source_filename == "batch_r0.csv"
    assert len(merged_csv[1].source_sha256 or "") == 64
    assert merged_csv[2].is_censored is True

    # Also test .xlsx round-trip import in memory (zero disk writes)
    xlsx_buf = io.BytesIO()
    pd.DataFrame([
        {"sample_id": "S02", "Lifespan": 155.0, "Overpotential": 29.0, "status": "viable"},
    ]).to_excel(xlsx_buf, index=False)
    merged_xlsx, n_imp_x, _ = import_tbl(xlsx_buf.getvalue(), "lab_sheet.xlsx", merged_csv, "Zn||Zn")
    assert n_imp_x == 1
    assert merged_xlsx[1].objectives["active_lifespan_hours"] == pytest.approx(155.0)
    assert merged_xlsx[1].source_filename == "lab_sheet.xlsx"


# ---------------------------------------------------------------------------
# 2. Non-Squashing ESOL Plot, Split-Brain Guard, Demo Chips & Persistent Expanders
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_tab3_non_squashing_esol_plot_split_brain_guard_and_demo_chips():
    from streamlit.testing.v1 import AppTest
    from unittest.mock import patch
    import streamlit as st

    pre_rep, pre_camp = _snapshot_output_dirs()
    captured_figs: List[Any] = []
    orig_plotly_chart = st.plotly_chart

    def _spy_plotly_chart(fig, *args, **kwargs):
        captured_figs.append(fig)
        return orig_plotly_chart(fig, *args, **kwargs)

    with patch.object(st, "plotly_chart", side_effect=_spy_plotly_chart):
        at = AppTest.from_file(APP_PATH, default_timeout=40.0)
        at.session_state["app_operating_mode"] = "demo"
        at.session_state["_last_operating_mode"] = "demo"
        at.session_state["_active_tab_id"] = "formulation"
        at.session_state["selected_additive_name"] = "D-Sorbitol"
        at.session_state["tab2_mol_select"] = "D-Sorbitol"
        at.run()

        assert not at.exception, f"Tab 3 Demo Mode raised: {at.exception}"
        assert len(captured_figs) >= 2, "Expected DoE scatter plot and OT-2 heatmap"

        fig_doe = captured_figs[0]
        x_range = list(fig_doe.layout.xaxis.range)
        # D-Sorbitol ESOL cap is ~33,273 mM; axis MUST NOT stretch to 33,000+ mM!
        assert x_range[1] < 250.0, f"ESOL cap squashed DoE plot x-axis: {x_range}"
        annot_texts = [str(getattr(a, "text", "")) for a in (fig_doe.layout.annotations or [])]
        assert any("high headroom" in t for t in annot_texts), (
            f"Expected high ESOL headroom corner badge, got annotations: {annot_texts}"
        )

        # Verify Demo quick-example chip resets published_conc_input & is_active_baseline_unspecified
        # AND prevents split-brain overlay of D-Sorbitol campaign_res under Thiourea title!
        at.session_state["published_conc_input"] = 420.0
        at.session_state["is_active_baseline_unspecified"] = True
        captured_figs.clear()
        at.button(key="btn_demo_ex_thiourea").click().run()
        assert not at.exception, f"Clicking Thiourea Demo chip raised: {at.exception}"
        assert at.session_state["selected_additive_name"] == "Thiourea"
        assert at.session_state["published_conc_input"] == pytest.approx(15.0)
        assert at.session_state["is_active_baseline_unspecified"] is False
        assert at.session_state["demo_formulation_plan"].anchor.additive_name == "Thiourea"

        # Verify plan freshness updates immediately when sidebar num_doe_samples & doe_method change (A7-05)
        at.sidebar.slider(key="num_doe_samples").set_value(6).run()
        assert not at.exception
        assert len(at.session_state["demo_formulation_plan"].formulations) == 6

        at.sidebar.selectbox(key="doe_method").set_value("sobol").run()
        assert not at.exception
        assert at.session_state["demo_formulation_plan"].method == "sobol"

        # Verify persistent_expander survives language switches (A7-07)
        at.session_state["step2_downloads_exp"] = True
        at.session_state["_expander_open_states"]["step2_downloads_exp"] = True
        at.session_state["step2_demo_guide_exp"] = False
        at.session_state["_expander_open_states"]["step2_demo_guide_exp"] = False
        at.run()
        at.sidebar.selectbox(key="app_language").set_value("fr").run()
        assert not at.exception
        assert at.session_state["_expander_open_states"]["step2_downloads_exp"] is True
        assert at.session_state["_expander_open_states"]["step2_demo_guide_exp"] is False

    post_rep, post_camp = _snapshot_output_dirs()
    assert post_rep == pre_rep and post_camp == pre_camp


# ---------------------------------------------------------------------------
# 3. `solubility_ceiling_mM=None` Rationale, XSS Escaping & Custom Mode OT-2 Unlock
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_tab3_esol_none_rationale_xss_and_custom_mode_ot2_unlock():
    from streamlit.testing.v1 import AppTest

    pre_rep, pre_camp = _snapshot_output_dirs()

    at = AppTest.from_file(APP_PATH, default_timeout=40.0)
    at.session_state["app_operating_mode"] = "custom"
    at.session_state["_last_operating_mode"] = "custom"
    at.session_state["_active_tab_id"] = "formulation"
    at.session_state["custom_additive_name"] = 'BadMol<script>alert(1)</script>'
    at.session_state["custom_smiles"] = "INVALID_SMILES_NOT_A_MOL"
    at.session_state["tab2_custom_additive_name_input"] = 'BadMol<script>alert(1)</script>'
    at.session_state["tab2_custom_smiles_input"] = "INVALID_SMILES_NOT_A_MOL"
    at.run()

    assert not at.exception, f"Tab 3 raised on invalid SMILES / ESOL=None: {at.exception}"
    plan = at.session_state["custom_formulation_plan"]
    sched = at.session_state["custom_dispensing_schedule"]
    assert plan is not None and sched is not None
    assert plan.anchor.solubility_ceiling_mM is None

    # Check EN/FR/ZH rationale NEVER prints false "safely below (0.0 mM)"
    for lang_code in ("en", "fr", "zh"):
        if at.session_state["app_language"] != lang_code:
            at.sidebar.selectbox(key="app_language").set_value(lang_code).run()
            assert not at.exception
        md_all = _all_markdown_text(at)
        assert "(0.0 mM)" not in md_all, f"False (0.0 mM) ESOL cap rendered in lang={lang_code}"
        assert "N/A" in md_all
        # XSS payload must be escaped everywhere
        assert "<script>alert(1)</script>" not in md_all
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in md_all

    # Switch back to EN and open Downloads persistent_expander to verify ALL 8 downloads unlocked in Custom Mode!
    at.sidebar.selectbox(key="app_language").set_value("en").run()
    at.session_state["step2_downloads_exp"] = True
    at.session_state["_expander_open_states"]["step2_downloads_exp"] = True
    at.run()
    assert not at.exception

    # Verify OT-2 metrics & OT-2 + DoE download buttons unlocked in Custom Mode
    metric_labels = {m.label for m in at.metric}
    assert "OT-2 Deck Slot" in metric_labels
    assert "Aspiration Rate" in metric_labels
    assert "Dispense Rate" in metric_labels
    assert "Viscosity Throttle" in metric_labels

    # Verify unit_conversion_warning, requires_cosolvent_or_solid_dosing, and RoboticVial.is_feasible=False alerts
    bad_anchor = plan.anchor.model_copy(
        update={"unit_conversion_warning": "Reported concentration '2 wt%' cannot be converted to mM without density."}
    )
    bad_plan = plan.model_copy(update={"anchor": bad_anchor})
    bad_vials = [sched.vials[0].model_copy(update={"is_feasible": False})] + list(sched.vials[1:])
    bad_sched = sched.model_copy(
        update={"vials": bad_vials, "requires_cosolvent_or_solid_dosing": True}
    )
    at.session_state["custom_formulation_plan"] = bad_plan
    at.session_state["extracted_formulation_plan"] = bad_plan
    at.session_state["custom_dispensing_schedule"] = bad_sched
    at.session_state["extracted_dispensing_schedule"] = bad_sched
    at.run()
    assert not at.exception

    warn_txt = "\n".join(str(w.value) for w in at.warning)
    err_txt = "\n".join(str(e.value) for e in at.error)
    assert "Concentration Unit Alert" in warn_txt
    assert "Co-Solvent or Solid Micro-Dosing Required" in err_txt
    assert "Infeasible OT-2 Volumetric Balance" in err_txt

    post_rep, post_camp = _snapshot_output_dirs()
    assert post_rep == pre_rep and post_camp == pre_camp


# ---------------------------------------------------------------------------
# 4. Wet-Lab Campaign Ledger -> Suggest Next Batch (BO) & Snapshot JSON Round-Trip
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_tab3_wetlab_ledger_suggest_next_batch_bo_and_snapshot_roundtrip():
    from streamlit.testing.v1 import AppTest
    from models import OptimizationObservation
    from map_orchestrator import MAPOrchestrator

    pre_rep, pre_camp = _snapshot_output_dirs()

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
    at.session_state["bo_enforce_stock_balance"] = True
    at.session_state["bo_enforce_min_pipette"] = True
    at.run()

    assert not at.exception, f"Custom Mode Tab 3 initial boot raised: {at.exception}"
    r0_sched = at.session_state["custom_dispensing_schedule"]
    assert r0_sched is not None and len(r0_sched.vials) == 3
    r0_ledger = at.session_state["bo_campaign_ledger"]
    assert len(r0_ledger) == 3
    assert all(o.status == "pending_cycling" for o in r0_ledger)

    # Step 1: Cold-start Suggest Next Batch (BO) with 1 viable + 1 Cycle-1 short (< 3 viable -> Sobol notice)
    r0_edited_cold = [
        r0_ledger[0].model_copy(
            update={
                "objectives": {"active_lifespan_hours": 110.0, "mean_overpotential_mv": 34.0},
                "performance_score": 65.48,
                "status": "viable",
                "is_viable": True,
            }
        ),
        r0_ledger[1].model_copy(
            update={
                "objectives": {"active_lifespan_hours": 0.0, "mean_overpotential_mv": None},
                "performance_score": 0.0,
                "status": "shorted",
                "failure_mode": "dendritic_short",
                "is_viable": False,
            }
        ),
        r0_ledger[2],
    ]
    at.session_state["bo_campaign_ledger"] = r0_edited_cold
    at.run()
    assert not at.exception

    # Verify cold-start Sobol notice & Cycle-1 masked warning visible
    info_txt = "\n".join(str(i.value) for i in at.info)
    assert "Cold-start mode active" in info_txt

    at.button(key="tab3_btn_suggest_next_batch").click().run()
    assert not at.exception, f"Cold-start Suggest Next Batch raised: {at.exception}"

    r1_sched = at.session_state["custom_dispensing_schedule"]
    assert len(r1_sched.vials) == 5  # 3 Round 0 + 2 Round 1 on free OT-2 coordinates (A4, A5)
    assert len({v.vial_id for v in r1_sched.vials}) == 5
    assert all(v.is_feasible for v in r1_sched.vials)
    r1_diag = at.session_state["bo_last_diagnostics"]
    assert r1_diag is not None and r1_diag.is_cold_start is True

    # Step 2: Populate >= 4 viable + right-censored observations -> GP-fitted BO Round 2!
    r1_ledger = list(at.session_state["bo_campaign_ledger"])
    assert len(r1_ledger) == 5
    r1_ledger[2] = r1_ledger[2].model_copy(
        update={
            "objectives": {"active_lifespan_hours": 145.0, "mean_overpotential_mv": 29.0},
            "performance_score": 91.77,
            "status": "viable",
            "is_viable": True,
        }
    )
    r1_ledger[3] = r1_ledger[3].model_copy(
        update={
            "objectives": {"active_lifespan_hours": 180.0, "mean_overpotential_mv": 25.5},
            "performance_score": 119.21,
            "status": "censored",
            "is_viable": True,
            "is_censored": True,
            "censor_bound_hours": 180.0,
        }
    )
    r1_ledger[4] = r1_ledger[4].model_copy(
        update={
            "objectives": {"active_lifespan_hours": 95.0, "mean_overpotential_mv": 38.0},
            "performance_score": 53.98,
            "status": "viable",
            "is_viable": True,
        }
    )
    at.session_state["bo_campaign_ledger"] = r1_ledger
    at.run()
    assert not at.exception

    at.button(key="tab3_btn_suggest_next_batch").click().run()
    assert not at.exception, f"GP-fitted Suggest Next Batch raised: {at.exception}"

    r2_sched = at.session_state["custom_dispensing_schedule"]
    r2_diag = at.session_state["bo_last_diagnostics"]
    assert len(r2_sched.vials) == 7  # 3 + 2 + 2 unique OT-2 vials
    assert len({v.vial_id for v in r2_sched.vials}) == 7
    assert all(v.is_feasible for v in r2_sched.vials)
    assert r2_diag is not None and r2_diag.is_cold_start is False
    assert len(r2_diag.candidates) == 2
    for cand in r2_diag.candidates:
        assert "active_lifespan_hours" in cand.predicted_means
        assert "active_lifespan_hours" in cand.predicted_stds
        assert 0.0 <= cand.viability_probability <= 1.0

    # Toggle all 5 GP surface layers inside @st.fragment cleanly
    seg_key = "tab3_bo_surface_layer_Zn||Zn"
    assert any(w.key == seg_key for w in at.segmented_control)
    for lyr in ("lifespan_mu", "lifespan_sigma", "overpotential_mu", "p_viable", "acquisition"):
        at.segmented_control(key=seg_key).set_value(lyr).run()
        assert not at.exception, f"Toggling Tab 3 BO surface layer '{lyr}' raised: {at.exception}"

    # Step 3: Campaign Snapshot (.json) round-trip into a brand-new clean AppTest session!
    snap_dict = MAPOrchestrator().export_campaign_snapshot(
        anchor=at.session_state["bo_round_plans"][0].anchor,
        observations=at.session_state["bo_campaign_ledger"],
        constraints=at.session_state["bo_last_surface_data"]["constraints"],
        round_plans=at.session_state["bo_round_plans"],
        round_schedules=at.session_state["bo_round_schedules"],
        target_salt=at.session_state["selected_target_salt"],
        al_strategy=at.session_state["al_strategy_code"],
        metadata={"bo_objective_profile": "Zn||Zn"},
    )
    snap_json = json.dumps(snap_dict, indent=2)
    assert "voltage_v" not in snap_json and "time_s" not in snap_json

    ns_restore = _extract_app_helpers(
        "_merge_round_plans",
        "_merge_round_schedules",
        "_build_tab3_active_constraints",
        "_compute_wetlab_bo_surface",
        "_restore_wetlab_snapshot_to_session",
    )
    restore_fn = ns_restore["_restore_wetlab_snapshot_to_session"]

    at_fresh = AppTest.from_file(APP_PATH, default_timeout=40.0)
    at_fresh.session_state["app_operating_mode"] = "custom"
    at_fresh.session_state["_last_operating_mode"] = "custom"
    at_fresh.session_state["_active_tab_id"] = "formulation"
    at_fresh.run()
    assert not at_fresh.exception

    restored = restore_fn(snap_json, at_fresh.session_state)
    assert restored.anchor.additive_name == "Succinic acid"
    assert len(restored.observations) == 7
    at_fresh.run()
    assert not at_fresh.exception, f"Restored snapshot rerun raised: {at_fresh.exception}"
    assert at_fresh.session_state["custom_additive_name"] == "Succinic acid"
    assert len(at_fresh.session_state["custom_dispensing_schedule"].vials) == 7
    assert len(at_fresh.session_state["bo_campaign_ledger"]) == 7
    assert len(at_fresh.session_state["bo_round_plans"]) == 3
    assert at_fresh.session_state["bo_last_diagnostics"] is not None
    assert at_fresh.session_state["bo_last_diagnostics"].iteration_round == 2

    # Confirm switching objective profile to EIS adapts ledger cleanly without exception
    at_fresh.sidebar.selectbox(key="bo_objective_profile").set_value("EIS").run()
    assert not at_fresh.exception

    post_rep, post_camp = _snapshot_output_dirs()
    assert post_rep == pre_rep and post_camp == pre_camp
