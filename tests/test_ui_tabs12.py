"""
Stage 3 Micro-Task T12b Verification Suite:
Tab 1 Closed-Loop BO Showcase, real `st.status` streaming callback, isolated `@st.fragment`
BO Diagnostics Studio (5 surrogate layers + convergence/hypervolume), strict `None`-safety,
non-Pareto gating, zero disk writes (`./campaign_results/` & `./reports/`);
Tab 2 native `st.form("lit_search_form")`, shared `_render_gemini_settings_popover`,
Save/Clear Key vs env fallback, XSS & DOI validation, multi-additive `rec.get("additives")`,
deduplicated Batch PDF PubChem lookups, `wt%` non-coercion, ESOL-gated `logs`,
`btn_apply_sugg` & empty custom-input clearing, and `persistent_expander` state retention.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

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


# ---------------------------------------------------------------------------
# 1. Static Hygiene & Helper Unit Contracts
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_tabs12_static_hygiene_and_helper_contracts():
    from ui.services.bo_ledger import _fmt_metric, _format_lengthscales
    from ui.state.caches import _hash_mined_records

    ui_paths = [
        ROOT_DIR / "app.py",
        ROOT_DIR / "ui" / "state" / "session.py",
        ROOT_DIR / "ui" / "state" / "caches.py",
        ROOT_DIR / "ui" / "services" / "bo_ledger.py",
        *sorted((ROOT_DIR / "ui" / "tabs").glob("*.py")),
    ]
    ui_sources = {p.name: p.read_text(encoding="utf-8") for p in ui_paths}
    combined_src = "\n".join(ui_sources.values())

    # Zero deprecated APIs, JS DOM hacks, dead buttons, fabricated CE, or shared disk dirs
    for fname, src in ui_sources.items():
        assert "st.components.v1.html" not in src, f"Deprecated components.v1.html in {fname}"
        assert "use_container_width" not in src, f"Deprecated use_container_width in {fname}"
        assert 'output_dir="./campaign_results/demo_campaign"' not in src, f"Shared disk dir in {fname}"
        assert "_trigger_lit_search" not in src, f"Legacy _trigger_lit_search in {fname}"
        assert "btn_stop_literature_mining" not in src, f"Dead stop button in {fname}"
        assert "OFFLINE_SAMPLE_PAPERS" not in src, f"Legacy OFFLINE_SAMPLE_PAPERS in {fname}"
        assert "cached_mined_lit_len" not in src, f"Legacy cached_mined_lit_len in {fname}"
        assert "98.5 + (life_h / 120.0)" not in src, f"Fabricated CE formula in {fname}"
        assert "new MutationObserver" not in src, f"JS MutationObserver hack in {fname}"

    # Key architectural upgrades present across app + extracted modules
    assert 'st.form("lit_search_form", border=False)' in combined_src
    assert '_render_gemini_settings_popover("online_search")' in combined_src
    assert '_render_gemini_settings_popover("batch_pdf")' in combined_src
    assert "@st.fragment" in combined_src
    assert "def _render_tab1_bo_diagnostics_studio" in combined_src
    assert "create_bo_surface_figure" in combined_src
    assert "create_bo_convergence_figure" in combined_src
    assert "demo_campaign_modal_winner_summary_bo" in combined_src
    for preset_id in (
        '"gemini-3.5-flash-lite"',
        '"gemini-3.1-flash-lite"',
        '"gemini-helium"',
        '"gemini-4-neon"',
        '"gemini-4-carbon"',
    ):
        assert preset_id in combined_src

    # Verify _fmt_metric, _format_lengthscales, & _hash_mined_records directly
    assert _fmt_metric(None) == "N/A"
    assert _fmt_metric(float("nan")) == "N/A"
    assert _fmt_metric(float("inf")) == "N/A"
    assert _fmt_metric(True) == "N/A"
    assert _fmt_metric(42.345, ".1f", " mV") == "42.3 mV"

    assert _format_lengthscales(None) == "Cold-start (Sobol)"
    assert "Lifespan [1.25, 0.50]" in _format_lengthscales({"active_lifespan_hours": [1.25, 0.5]})

    h_a = _hash_mined_records([{"paper": {"paper_id": "W1", "doi": "10.3390/a", "title": "Paper A"}, "additive": None}])
    h_b = _hash_mined_records([{"paper": {"paper_id": "W2", "doi": "10.3390/b", "title": "Paper B"}, "additive": None}])
    assert len(h_a) == 64 and h_a != h_b


# ---------------------------------------------------------------------------
# 2. Tab 1 Closed-Loop BO Showcase, Streaming st.status & @st.fragment Studio
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_tab1_bo_showcase_fragment_diagnostics_and_zero_disk_leaks():
    from streamlit.testing.v1 import AppTest

    pre_rep, pre_camp = _snapshot_output_dirs()

    at = AppTest.from_file(APP_PATH, default_timeout=45.0)
    at.session_state["app_operating_mode"] = "demo"
    at.session_state["_last_operating_mode"] = "demo"
    at.session_state["_active_tab_id"] = "run"
    at.session_state["num_doe_samples"] = 3
    at.session_state["closed_loop_iterations"] = 2
    at.session_state["bo_batch_size"] = 2
    at.session_state["bo_oracle_seed"] = 77
    at.session_state["bo_enforce_stock_balance"] = True
    at.session_state["bo_enforce_min_pipette"] = True
    at.run()

    assert not at.exception, f"Tab 1 Demo preload raised: {at.exception}"
    campaign = at.session_state["campaign_result"]
    assert campaign is not None
    assert campaign.output_dir == "in-memory (session)"
    assert campaign.metadata.get("oracle_seed") == 77
    assert campaign.constraints is not None
    assert campaign.constraints.enforce_stock_balance is True
    assert len(campaign.cell_results) == 5  # 3 Round 0 + 2 Round 1

    # Verify BO Diagnostics Studio fragment rendered and supports toggling all 5 layers cleanly
    seg_widgets = [w for w in at.segmented_control if w.key == "tab1_bo_surface_layer"]
    assert len(seg_widgets) == 1, "BO Diagnostics Studio segmented_control not rendered"
    for layer_key in ("lifespan_mu", "lifespan_sigma", "overpotential_mu", "p_viable", "acquisition"):
        at.segmented_control(key="tab1_bo_surface_layer").set_value(layer_key).run()
        assert not at.exception, f"Switching BO surface layer to '{layer_key}' raised: {at.exception}"
        assert at.session_state["tab1_bo_surface_layer"] == layer_key

    # Trigger explicit Run Autonomous Optimization Experiment button -> real st.status + BO modal
    at.button(key="btn_tab1_run_campaign").click().run()
    assert not at.exception, f"Clicking Run Campaign raised: {at.exception}"
    assert at.session_state["last_demo_campaign_modal_shown"] is True

    # Verify modal uses authentic symmetric BO summary (ZERO fabricated Coulombic Efficiency on Zn||Zn)
    success_texts = "\n".join(str(s.value) for s in at.success)
    assert "Measured Symmetric Metrics" in success_texts
    assert "Coulombic Efficiency" not in success_texts

    # Verify extracted_formulation_plan synced with new campaign (A7-05 #3)
    new_camp = at.session_state["campaign_result"]
    assert at.session_state["extracted_formulation_plan"].plan_id == new_camp.formulation_plan.plan_id

    # Verify ZERO files leaked to workspace ./reports/ or ./campaign_results/
    post_rep, post_camp = _snapshot_output_dirs()
    assert post_rep == pre_rep, f"Leaked files in ./reports/: {post_rep - pre_rep}"
    assert post_camp == pre_camp, f"Leaked files in ./campaign_results/: {post_camp - pre_camp}"


# ---------------------------------------------------------------------------
# 3. Tab 1 Strict None-Safety, Non-Pareto Gating & XSS Escaping (A7-01/03)
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_tab1_none_metrics_cycle1_short_non_pareto_and_xss_escaping():
    from streamlit.testing.v1 import AppTest
    from models import (
        CampaignResult,
        ConcentrationAnchor,
        DispensingSchedule,
        DoEPlan,
        ElectrochemicalAnalysisReport,
        ElectrochemicalTechnique,
        ElectrodeGeometry,
        FormulatedCellResult,
        FormulationPoint,
        NormalizedElectrochemicalData,
        RoboticVial,
        SymmetricCellAnalysis,
    )

    pre_rep, pre_camp = _snapshot_output_dirs()

    xss_add = 'Citrate<img src=x onerror="alert(1)">'
    xss_sid = 'S01<script>alert(1)</script>'

    anchor = ConcentrationAnchor(
        additive_name=xss_add,
        smiles="[Na+].[Na+].[Na+].O=C([O-])CC(O)(C(=O)[O-])CC(=O)[O-]",
        published_concentration=1.0,
        parent_electrolyte="2 M ZnSO4",
        parent_salt="ZnSO4",
        parent_molarity=2.0,
        target_electrolyte="2 M Zn(OTf)2",
        target_electrolyte_salt="Zn(OTf)2",
        target_salt_molarity=2.0,
        scaling_factor=1.0,
        shifted_anchor_conc=1.0,
        min_conc=0.5,
        max_conc=5.0,
        solubility_limit_mM=None,
        solubility_ceiling_mM=None,
        is_capped_by_solubility=False,
        electrolyte_adjustment_rationale="Test anchor.",
    )
    plan = DoEPlan(
        plan_id="PLAN_NONE_TEST",
        additive_name=xss_add,
        target_electrolyte_salt="Zn(OTf)2",
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=[1.0, 3.0],
        method="lhs",
        anchor=anchor,
        parameters=[],
        formulations=[
            FormulationPoint(sample_id=xss_sid, additive_conc_mM=1.0, salt_conc_M=2.0, point_type="lhs")
        ],
        electrolyte_adjustment_rationale="Test.",
    )
    sched = DispensingSchedule(
        schedule_id="SCHED_NONE_TEST",
        target_electrolyte_salt="Zn(OTf)2",
        electrolyte_adjustment_rationale="Test.",
        rack_format="24-vial rack",
        total_vials=1,
        total_volume_per_vial_uL=2000.0,
        additive_stock_conc_mM=20.0,
        salt_stock_name="3.00 M Zn(OTf)2 Stock",
        salt_stock_conc_M=3.0,
        vials=[
            RoboticVial(
                vial_id="A1",
                sample_id=xss_sid,
                rack_format="24-vial rack",
                row="A",
                col=1,
                additive_conc_mM=1.0,
                salt_conc_M=2.0,
                additive_stock_uL=100.0,
                salt_stock_uL=1333.3,
                water_uL=566.7,
                target_volume_uL=2000.0,
            )
        ],
    )
    # Cycle-1 short report: active_cycling_metrics.mean_overpotential_mv=None, active_lifespan_hours=0.0, performance_score=None
    symm_rep = SymmetricCellAnalysis(
        total_cycles=1,
        total_lifespan_hours=0.5,
        mean_overpotential_mv=0.0,
        mean_hysteresis_mv=0.0,
        short_circuit_detected=True,
        failure_mode="dendritic_short",
        failure_cycle=1,
        active_cycling_metrics={
            "active_cycles": 0,
            "active_lifespan_hours": 0.0,
            "mean_overpotential_mv": None,
            "mean_hysteresis_mv": None,
        },
        total_test_summary={
            "nominal_duration_hours": 0.5,
            "total_data_points": 2,
            "failure_mode": "dendritic_short",
            "failure_cycle": 1,
            "short_circuit_detected": True,
        },
    )
    report = ElectrochemicalAnalysisReport(
        sample_id=xss_sid,
        file_source="short_c1.csv",
        technique=ElectrochemicalTechnique.GALVANOSTATIC_SYMMETRIC,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=NormalizedElectrochemicalData(
            time_s=[0.0, 1800.0],
            display_time=[0.0, 0.5],
            voltage_v=[0.05, 0.001],
            current_ma=[1.0, 1.0],
        ),
        symmetric_cell=symm_rep,
    )
    short_cell = FormulatedCellResult(
        sample_id=xss_sid,
        vial_id="A1",
        additive_conc_mM=1.0,
        salt_conc_M=2.0,
        target_volume_uL=2000.0,
        analysis_report=report,
        performance_score=None,
        is_pareto_optimal=False,
        status="completed",
        iteration_round=0,
    )

    camp_with_non_pareto_best = CampaignResult(
        campaign_id="CAMP_NONE_1",
        target_salt="Zn(OTf)2",
        formulation_plan=plan,
        formulation_plans=[plan],
        dispensing_schedule=sched,
        dispensing_schedules=[sched],
        cell_results=[short_cell],
        best_candidate=short_cell,
        best_sample_id=xss_sid,
        output_dir="in-memory (session)",
    )

    at = AppTest.from_file(APP_PATH, default_timeout=35.0)
    at.session_state["app_operating_mode"] = "demo"
    at.session_state["_last_operating_mode"] = "demo"
    at.session_state["_active_tab_id"] = "run"
    at.session_state["campaign_result"] = camp_with_non_pareto_best
    at.run()

    assert not at.exception, f"Tab 1 raised on None metrics: {at.exception}"
    md_all = _all_markdown_text(at)
    # Must show N/A rather than crashing with TypeError
    assert "N/A" in md_all
    # Must NOT claim Pareto-optimal when is_pareto_optimal is False
    assert "Best Balanced Formulation (Optimal Lifespan & Efficiency)" not in md_all
    assert "Top Candidate (Pareto Frontier)" not in md_all
    # Raw XSS tags must NEVER appear unescaped
    assert '<img src=x onerror="alert(1)">' not in md_all
    assert "<script>alert(1)</script>" not in md_all
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in md_all
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in md_all

    # Also test best_candidate=None (all cells failed) -> renders clean warning, zero crash
    camp_no_best = camp_with_non_pareto_best.model_copy(
        update={"best_candidate": None, "best_sample_id": None}
    )
    at.session_state["campaign_result"] = camp_no_best
    at.run()
    assert not at.exception, f"Tab 1 raised when best_candidate=None: {at.exception}"
    assert any("No viable winning candidate" in str(w.value) for w in at.warning)

    post_rep, post_camp = _snapshot_output_dirs()
    assert post_rep == pre_rep and post_camp == pre_camp


# ---------------------------------------------------------------------------
# 4. Tab 2 Native st.form Search, Multi-Additive, XSS/DOI & persistent_expander
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_tab2_lit_search_form_xss_doi_multi_additive_and_persistent_expander():
    from streamlit.testing.v1 import AppTest
    from models import (
        CandidateMolecule,
        Concentration,
        ExtractedAdditive,
        PaperMetadata,
        ZincIonBatteryContext,
    )

    p_xss = PaperMetadata(
        paper_id="W_XSS_1",
        title='Zinc Additive <script>alert("t")</script>',
        authors=['Dr. <img src=x onerror="alert(1)">'],
        year=2024,
        venue='Journal <b onmouseover="x">Bad</b>',
        doi='10.3390/bad" onmouseover="alert(1)',
        abstract='Abstract with <script>evil()</script> payload.',
        citation_count=12,
    )
    p_valid = PaperMetadata(
        paper_id="W4392662794",
        title="Sodium Citrate Electrolyte Additive in Aqueous ZIBs",
        authors=["Xin Liu", "Lifeng Chen"],
        year=2024,
        venue="Batteries",
        doi="10.3390/batteries10030097",
        abstract="Sodium citrate and urea co-additives in 2 M ZnSO4.",
        open_access_pdf_url="https://www.mdpi.com/2313-0105/10/3/97/pdf",
        citation_count=48,
    )
    add1 = ExtractedAdditive(
        name='Sodium citrate<img src=x onerror=1>',
        smiles="[Na+].[Na+].[Na+].O=C([O-])CC(O)(C(=O)[O-])CC(=O)[O-]",
        optimal_concentration=Concentration(value=2.0, unit="wt%", raw_text="2.0 wt%"),
        primary_mechanisms=["HER suppression"],
        mechanism_summary="Dual shield.",
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
        extraction_method="heuristic",
    )
    add2 = ExtractedAdditive(
        name="Urea",
        smiles="C(=O)(N)N",
        optimal_concentration=Concentration(value=5.0, unit="mM", raw_text="5.0 mM"),
        primary_mechanisms=["Solvation modulation"],
        mechanism_summary="Co-additive.",
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
        extraction_method="heuristic",
    )

    def _fake_search(self, query, **kwargs):
        self.last_search_warning = "Semantic Scholar HTTP 429; fell back to OpenAlex."
        self.last_search_status = {"status": "fallback_openalex"}
        return [p_xss, p_valid]

    def _fake_extract_batch(self, papers, **kwargs):
        return [
            {"paper": papers[0], "additive": add1, "additives": [add1, add2]},
            {"paper": papers[1], "additive": add2, "additives": [add2]},
        ]

    def _fake_two_tier(self, additives, **kwargs):
        names = [a.name for a in additives]
        assert any("Sodium citrate" in n for n in names) and "Urea" in names, (
            f"Multi-additive paper must pass ALL co-additives to generate_two_tier_candidates, got {names}"
        )
        t1 = [
            CandidateMolecule(
                name=a.name,
                smiles=a.smiles or "",
                similarity_score=1.0,
                molecular_weight=60.06,
                logp=-1.0,
                logs=None,
                tpsa=40.0,
                hbd=2,
                hba=2,
                rotatable_bonds=0,
                rationale="Direct literature extraction.",
                is_literature_additive=True,
            )
            for a in additives
        ]
        return t1, []

    with (
        patch("discovery.search.SemanticScholarClient.search_papers", _fake_search),
        patch("discovery.extractor.PaperExtractor.extract_batch_from_papers", _fake_extract_batch),
        patch("discovery.literature_engine.LiteratureDiscoveryEngine.generate_two_tier_candidates", _fake_two_tier),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=35.0)
        at.run()
        assert not at.exception

        # Submit search cleanly via native st.form("lit_search_form")
        at.text_input(key="lit_search_query_input").set_value("sodium citrate urea zinc")
        at.button(key="lit_search_submit_btn").click().run()
        assert not at.exception, f"Tab 2 st.form search raised: {at.exception}"

        # 1. last_search_warning surfaced visibly on page
        assert any("OpenAlex" in str(w.value) for w in at.warning)

        # 2. Multi-additive extraction consumed & provenance tagged explicitly
        t1_stored = at.session_state["mined_literature_additives"]
        assert len(t1_stored) >= 2
        assert all(c.provenance == "online_mined" for c in t1_stored)

        # 3. Export cache uses SHA-256 content hash (64 hex chars)
        assert len(at.session_state.get("cached_mined_lit_hash", "")) == 64

        # 4. XSS escaping, strict DOI validation, heuristic badge, & co-additive display
        md_all = _all_markdown_text(at)
        assert '<script>alert("t")</script>' not in md_all
        assert '<img src=x onerror="alert(1)">' not in md_all
        assert '10.3390/bad" onmouseover="alert(1)' not in md_all
        assert "https://doi.org/10.3390/batteries10030097" in md_all
        assert 'rel="noopener noreferrer"' in md_all
        assert "Heuristic Fallback" in md_all
        assert "Co-Additives (1):" in md_all

        # 5. Abstract persistent_expander keyed on stable paper ID survives EN -> FR language switch
        exp_key = "lit_abs_exp_W4392662794"
        assert exp_key in at.session_state["_expander_open_states"]
        at.session_state[exp_key] = True
        at.session_state["_expander_open_states"][exp_key] = True
        at.run()
        assert not at.exception
        assert at.session_state["_expander_open_states"][exp_key] is True

        at.sidebar.selectbox(key="app_language").set_value("fr").run()
        assert not at.exception
        assert at.session_state["_expander_open_states"][exp_key] is True
        assert at.session_state[exp_key] is True


# ---------------------------------------------------------------------------
# 5. Tab 2 Shared Gemini Popover: Validation, Clear vs Env Fallback & Model Sync
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_tab2_gemini_popover_validation_clear_vs_env_and_model_sync(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyEnvFallbackKeyForTesting1234567890")

    at = AppTest.from_file(APP_PATH, default_timeout=35.0)
    at.run()
    assert not at.exception

    # Initially active via env fallback
    assert "Online Mode Active" in _all_markdown_text(at)

    # Clear Key must suppress GEMINI_API_KEY env fallback (A7-05)
    at.button(key="btn_clear_online_gemini_key").click().run()
    assert not at.exception
    assert at.session_state.get("gemini_key_cleared") is True
    assert "Offline Mode" in _all_markdown_text(at)

    # Save Key with invalid format must show warning WITHOUT saving invalid key (A7-05)
    k_ver = at.session_state.get("gemini_key_version", 0)
    k_key = f"online_search_gemini_api_key_input_{k_ver}" if k_ver > 0 else "online_search_gemini_api_key_input"
    at.text_input(key=k_key).set_value("bad-key-123")
    at.button(key="btn_save_online_gemini_key").click().run()
    assert not at.exception
    assert at.session_state.get("gemini_api_key", "") == ""
    assert any("AIzaSy" in str(w.value) for w in at.warning)

    # Save Key with valid format saves key and re-activates Gemini
    valid_key = "AIzaSyValidSessionKeyForTesting1234567890"
    at.text_input(key=k_key).set_value(valid_key)
    at.button(key="btn_save_online_gemini_key").click().run()
    assert not at.exception
    assert at.session_state.get("gemini_api_key") == valid_key
    assert at.session_state.get("gemini_key_cleared") is False
    assert "Online Mode Active" in _all_markdown_text(at)

    # Custom model ID with XSS payload must be HTML-escaped in active status banners (A7-01)
    at.session_state["gemini_selected_model"] = 'gemini-custom<script>alert(9)</script>'
    at.run()
    assert not at.exception
    md_all = _all_markdown_text(at)
    assert "<script>alert(9)</script>" not in md_all
    assert "&lt;script&gt;alert(9)&lt;/script&gt;" in md_all

    # Legacy/deprecated session model IDs auto-migrate cleanly (FIX-03 / D1-04)
    for legacy_id, expected_id in (
        ("gemini-4-argon", "gemini-4-carbon"),
        ("gemini-3.1-pro", "gemini-4-neon"),
        ("gemini-3.1-pro-preview", "gemini-4-neon"),
        ("gemini-3.8-flash", "gemini-helium"),
        ("gemini-2.5-flash", "gemini-3.5-flash-lite"),
        ("gemini-2.5-pro", "gemini-4-neon"),
    ):
        at.session_state["_gemini_custom_mode_active"] = False
        at.session_state["gemini_selected_model"] = legacy_id
        at.run()
        assert not at.exception
        assert at.session_state["gemini_selected_model"] == expected_id
        assert expected_id in _all_markdown_text(at)


# ---------------------------------------------------------------------------
# 6. Tab 2 Batch PDF Deduplicated PubChem, wt% Non-Coercion, ESOL Gate,
#    btn_apply_sugg Sync, Corrupt PDF Handling & Empty Custom-Input Clearing
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_tab2_batch_pdf_dedup_units_esol_apply_sugg_and_empty_clear():
    from streamlit.testing.v1 import AppTest
    from models import (
        CandidateMolecule,
        Concentration,
        ExtractedAdditive,
        ZincIonBatteryContext,
    )

    pre_rep, pre_camp = _snapshot_output_dirs()

    ionic_add = ExtractedAdditive(
        name="Sodium citrate",
        smiles="[Na+].[Na+].[Na+].O=C([O-])CC(O)(C(=O)[O-])CC(=O)[O-]",
        optimal_concentration=Concentration(value=2.0, unit="wt%", raw_text="2.0 wt%"),
        primary_mechanisms=["HER suppression", "Zn²⁺ solvation sheath modulation"],
        mechanism_summary="Ionic citrate salt.",
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
        extraction_method="heuristic",
    )
    sugg_cand = CandidateMolecule(
        name="Citric Acid",
        smiles="C(C(=O)O)C(CC(=O)O)(C(=O)O)O",
        similarity_score=0.52,
        similarity_metric="Tanimoto (Morgan R=2, Curated DB)",
        molecular_weight=192.12,
        logp=-1.25,
        logs=0.085,
        tpsa=132.13,
        hbd=4,
        hba=7,
        rotatable_bonds=5,
        rationale="Similar carboxylate analogue.",
        parent_scaffold_name="Sodium citrate",
        parent_baseline_electrolyte="2 M ZnSO4",
        is_literature_additive=False,
        provenance="curated",
    )
    t1_cand = CandidateMolecule(
        name="Sodium citrate",
        smiles="[Na+].[Na+].[Na+].O=C([O-])CC(O)(C(=O)[O-])CC(=O)[O-]",
        similarity_score=1.0,
        similarity_metric="Batch PDF Ingestion",
        molecular_weight=258.07,
        logp=-14.24,
        logs=None,
        tpsa=140.62,
        hbd=1,
        hba=7,
        rotatable_bonds=5,
        rationale="Batch PDF extracted sodium citrate.",
        reported_concentration=2.0,
        reported_concentration_unit="wt%",
        parent_baseline_electrolyte="2 M ZnSO4",
        is_literature_additive=True,
        provenance="batch_pdf",
    )

    rec_spy = MagicMock(side_effect=AssertionError("recommend_candidates_for_additive must NOT be called inside PDF loop"))

    with (
        patch("discovery.extractor.PaperExtractor.extract_text_from_pdf", return_value="Sodium citrate 2.0 wt% in 2 M ZnSO4"),
        patch("discovery.extractor.PaperExtractor.extract_from_text", return_value=([ionic_add], "Extracted.")),
        patch("discovery.literature_engine.LiteratureDiscoveryEngine.recommend_candidates_for_additive", rec_spy),
        patch(
            "discovery.literature_engine.LiteratureDiscoveryEngine.generate_two_tier_candidates",
            return_value=([t1_cand], [sugg_cand]),
        ) as gen_mock,
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=35.0)
        at.session_state["app_operating_mode"] = "demo"
        at.session_state["_last_operating_mode"] = "demo"
        at.session_state["_active_tab_id"] = "discovery"
        at.run()
        assert not at.exception

        # Load benchmark sample PDF via Demo button -> verifies deduplicated PubChem call
        at.button(key="btn_load_sample_pdf").click().run()
        assert not at.exception, f"Batch PDF load raised: {at.exception}"
        assert rec_spy.call_count == 0
        assert gen_mock.call_count == 1

        # Inject a malicious PDF filename into saved batch_pdf_extractions to verify HTML escaping
        at.session_state["batch_pdf_extractions"][0]["filename"] = 'paper<img src=x onerror="alert(1)">.pdf'
        at.run()
        assert not at.exception
        md_all = _all_markdown_text(at)
        assert '<img src=x onerror="alert(1)">' not in md_all
        assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in md_all

        # Click Apply PDF Additive -> verifies wt% non-coercion, gated ESOL logs=None, explicit provenance
        at.button(key="btn_apply_pdf_0").click().run()
        assert not at.exception, f"btn_apply_pdf_0 raised: {at.exception}"
        sc_t1 = next(c for c in at.session_state["mined_literature_additives"] if c.name == "Sodium citrate")
        assert sc_t1.reported_concentration == pytest.approx(2.0)
        assert sc_t1.reported_concentration_unit == "wt%"
        assert sc_t1.logs is None, "Ionic salt Sodium citrate must keep logs=None via is_esol_applicable"
        assert sc_t1.provenance == "batch_pdf"
        assert at.session_state.get("unit_conversion_warning"), "wt% unit conversion warning must be surfaced"
        assert at.session_state["published_conc_input"] == pytest.approx(10.0)

        # Click Apply Suggested Analogue -> verifies tab2_custom_additive_name_input & smiles synced (A7-05)
        at.button(key="btn_apply_sugg_0").click().run()
        assert not at.exception, f"btn_apply_sugg_0 raised: {at.exception}"
        assert at.session_state["custom_additive_name"] == "Citric Acid"
        assert at.session_state["tab2_custom_additive_name_input"] == "Citric Acid"
        assert at.session_state["tab2_custom_smiles_input"] == sugg_cand.smiles

    # Corrupt PDF exception is caught cleanly in st.error (A7-08)
    with patch(
        "discovery.extractor.PaperExtractor.extract_text_from_pdf",
        side_effect=ValueError("PDF is encrypted / password-protected"),
    ):
        at.button(key="btn_load_sample_pdf").click().run()
        assert not at.exception, f"Corrupt PDF should be caught cleanly, got: {at.exception}"
        assert any("encrypted" in str(e.value).lower() for e in at.error)

    # Empty custom-input clearing in Custom Mode Tab 3 must clear custom_additive_name (A7-05)
    at2 = AppTest.from_file(APP_PATH, default_timeout=35.0)
    at2.session_state["app_operating_mode"] = "custom"
    at2.session_state["_last_operating_mode"] = "custom"
    at2.session_state["_active_tab_id"] = "formulation"
    at2.run()
    assert not at2.exception
    at2.text_input(key="tab2_custom_additive_name_input").set_value("Glycine").run()
    assert not at2.exception
    assert at2.session_state["custom_additive_name"] == "Glycine"
    at2.text_input(key="tab2_custom_additive_name_input").set_value("").run()
    assert not at2.exception
    assert at2.session_state["custom_additive_name"] == ""

    post_rep, post_camp = _snapshot_output_dirs()
    assert post_rep == pre_rep and post_camp == pre_camp
