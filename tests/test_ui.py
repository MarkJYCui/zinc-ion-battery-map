"""
Modernized Headless Streamlit 1.68 UI Integration Tests for the Autonomous MAP Dashboard (`app.py`).

Design Principles (`A8-07`, `A7-09`, `A8-08`):
- Marked with `pytestmark = pytest.mark.ui` so `pytest -q -m "not ui"` runs fast offline
  backend & unit suites in seconds.
- Zero invasive global monkey-patching of Streamlit internals, zero `os._exit()` kill switch,
  and zero bare `import app` calls.
- All offline literature search mocks pull from isolated synthetic test fixtures in
  `tests/fixtures/synthetic_literature.py` (never `OFFLINE_SAMPLE_PAPERS` or live APIs).
- Workspace `./reports/` and `./campaign_results/` isolation is enforced by `tests/conftest.py`.
- Navigates Streamlit 1.68 native lazy `st.tabs(..., key="main_active_tab", on_change="rerun")`
  via `_pending_active_tab_id` and opens lazy `persistent_expander` sections on demand.
"""

from __future__ import annotations

import html as _html
import struct
import warnings
from pathlib import Path
from typing import List

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from models import (
    CVAnalysis,
    CampaignResult,
    Concentration,
    DispensingSchedule,
    ElectrochemicalAnalysisReport,
    ElectrodeGeometry,
    ExtractedAdditive,
    FullCellAnalysis,
    LSVAnalysis,
    NormalizedElectrochemicalData,
    PaperMetadata,
    ZincIonBatteryContext,
)
from tests.fixtures.synthetic_literature import (
    make_synthetic_candidate,
    query_synthetic_test_papers,
)

pytestmark = pytest.mark.ui

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


# ---------------------------------------------------------------------------
# Offline Network Isolation Fixture (Synthetic Fixtures Only)
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def mock_all_external_network_and_search(monkeypatch: pytest.MonkeyPatch):
    """
    Guarantee 100% offline UI test execution with zero network egress:
    - Uses isolated synthetic corpus `query_synthetic_test_papers` (never `OFFLINE_SAMPLE_PAPERS`).
    - Disables live Gemini calls unless a test explicitly tests API key UI state.
    - Blocks all unmocked HTTP requests via `requests`.
    """
    import requests
    from discovery.extractor import PaperExtractor
    from discovery.pubchem_client import PubChemClient
    from discovery.search import SemanticScholarClient

    orig_extractor_init = PaperExtractor.__init__

    def _mock_extractor_init(self, *args, **kwargs):
        kwargs["api_key"] = None
        orig_extractor_init(self, *args, **kwargs)
        self._genai_client = None

    monkeypatch.setattr(PaperExtractor, "__init__", _mock_extractor_init)

    def _mock_search_papers(self, query="", limit=25, offset=0, sort="relevance", **kwargs):
        papers = query_synthetic_test_papers(
            query=query or "", limit=limit, sort=sort, offset=offset
        )
        cb = kwargs.get("batch_callback")
        if cb is not None:
            try:
                cb(1, 1, papers, papers)
            except Exception:
                pass
        return papers

    monkeypatch.setattr(SemanticScholarClient, "search_papers", _mock_search_papers)
    monkeypatch.setattr(SemanticScholarClient, "_search_semantic_scholar", lambda *a, **kw: [])
    monkeypatch.setattr(SemanticScholarClient, "_search_openalex", lambda *a, **kw: [])
    monkeypatch.setattr(SemanticScholarClient, "download_open_access_pdf", lambda *a, **kw: False)

    monkeypatch.setattr(PubChemClient, "search_similar_compounds", lambda *a, **kw: [])
    monkeypatch.setattr(PubChemClient, "name_to_smiles", lambda *a, **kw: None)
    monkeypatch.setattr(PubChemClient, "smiles_to_name", lambda *a, **kw: None)

    def _mock_network_block(*args, **kwargs):
        raise requests.exceptions.ConnectionError(
            "Offline UI testing: external network requests are disabled."
        )

    monkeypatch.setattr("requests.get", _mock_network_block)
    monkeypatch.setattr("requests.post", _mock_network_block)
    monkeypatch.setattr("requests.request", _mock_network_block)
    monkeypatch.setattr(requests.Session, "get", _mock_network_block)
    monkeypatch.setattr(requests.Session, "post", _mock_network_block)
    monkeypatch.setattr(requests.Session, "request", _mock_network_block)


# ---------------------------------------------------------------------------
# Navigation & Inspection Helpers (Streamlit 1.68 Native APIs)
# ---------------------------------------------------------------------------

def _new_app(timeout: float = 35.0) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=timeout)
    at.run()
    assert len(at.exception) == 0, f"Initial AppTest run raised: {at.exception}"
    return at


def _goto_tab(at: AppTest, tab_id: str) -> None:
    """Switch active lazy `st.tabs` container natively via `_pending_active_tab_id`."""
    at.session_state["_pending_active_tab_id"] = tab_id
    at.run()
    assert len(at.exception) == 0, f"Switching to tab '{tab_id}' raised: {at.exception}"


def _enter_demo_tab(at: AppTest, tab_id: str = "run") -> None:
    """Switch to Demo Mode and open the requested lazy tab (default: Tab 1 'run')."""
    at.sidebar.radio[0].set_value("demo").run()
    assert len(at.exception) == 0, f"Switching to Demo Mode raised: {at.exception}"
    _goto_tab(at, tab_id)


def _open_persistent_expander(at: AppTest, state_key: str) -> None:
    """Open a lazy `persistent_expander` panel so its `.open`-guarded body renders."""
    exp_map = dict(at.session_state.get("_expander_open_states") or {})
    exp_map[state_key] = True
    at.session_state["_expander_open_states"] = exp_map
    at.session_state[state_key] = True
    at.run()
    assert len(at.exception) == 0, f"Opening expander '{state_key}' raised: {at.exception}"


def _submit_lit_search(at: AppTest, query: str, timeout: float = 45.0) -> None:
    """Submit Tab 2's native `st.form('lit_search_form')` cleanly."""
    search_input = next(ti for ti in at.text_input if ti.key == "lit_search_query_input")
    search_input.set_value(query)
    submit_btn = next(b for b in at.form_submit_button if b.key == "lit_search_submit_btn")
    submit_btn.click().run(timeout=timeout)
    assert len(at.exception) == 0, f"Literature search submit raised: {at.exception}"


def _all_md(at: AppTest) -> str:
    return "\n".join(str(m.value) for m in at.markdown if hasattr(m, "value"))


def _all_captions(at: AppTest) -> str:
    return "\n".join(str(c.value) for c in at.caption if hasattr(c, "value"))


def _all_image_captions(at: AppTest) -> str:
    caps: List[str] = []
    for img in at.image:
        if hasattr(img, "captions") and img.captions:
            caps.extend(str(c) for c in img.captions)
        elif hasattr(img, "caption") and img.caption:
            caps.append(str(img.caption))
    return " ".join(caps)


def _assert_all_dataframes_hide_index(at: AppTest) -> None:
    for i, df_elem in enumerate(at.dataframe):
        col_proto = df_elem.proto.columns
        assert '"hidden": true' in col_proto or '"hidden":true' in col_proto, (
            f"DataFrame #{i} must have hide_index=True (columns proto: {col_proto})"
        )


# ===========================================================================
# 1. Tab 1 & Demo Mode Closed-Loop BO Showcase
# ===========================================================================

def test_ui_demo_initialization_esol_approach_c_and_zero_deprecations():
    """
    Verify headless initialization, Demo Mode closed-loop BO campaign, Delaney ESOL ceiling,
    Approach C dual-tier metrics, header badge removal, failure-mode formatting, and zero
    Streamlit deprecation warnings.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        at = _new_app()

        # Header badges requested for removal must remain absent
        init_md = _all_md(at)
        assert "Pytest Suite: 120/120 Passing Tests" not in init_md
        assert "Hardware: Opentrons OT-2 Liquid Handler" not in init_md

        # Switch to Demo Mode and open Tab 1: Automated Experiment Run
        _enter_demo_tab(at, "run")

    st_deprecations = [
        str(w.message)
        for w in caught
        if "use_container_width" in str(w.message)
        or "components.v1" in str(w.message)
        or "use_column_width" in str(w.message)
    ]
    assert not st_deprecations, f"Unexpected Streamlit deprecation warnings: {st_deprecations}"

    campaign = at.session_state.get("campaign_result")
    assert isinstance(campaign, CampaignResult)
    assert campaign.total_iterations == 2
    assert len(campaign.cell_results) == 5
    assert [c.vial_id for c in campaign.cell_results] == ["A1", "A2", "A3", "A4", "A5"]
    assert len(campaign.pareto_optimal_candidates) > 0
    assert campaign.best_candidate is not None
    assert campaign.best_candidate.is_pareto_optimal is True

    # Delaney ESOL physical ceiling on Demo default additive (D-Sorbitol)
    anchor = campaign.formulation_plan.anchor
    assert anchor.solubility_ceiling_mM is not None and anchor.solubility_ceiling_mM > 0.0
    assert anchor.solubility_limit_mM == pytest.approx(anchor.solubility_ceiling_mM / 0.80, rel=1e-2)
    for cell in campaign.cell_results:
        assert cell.additive_conc_mM <= anchor.solubility_ceiling_mM + 1e-3

    # Approach C dual-tier metrics match centralized performance score
    best = campaign.best_candidate
    symm = best.analysis_report.symmetric_cell
    assert symm is not None
    assert symm.active_cycling_metrics is not None
    assert symm.total_test_summary is not None
    act_h = symm.active_cycling_metrics["active_lifespan_hours"]
    overpot = symm.active_cycling_metrics["mean_overpotential_mv"]
    if overpot is not None:
        expected_score = round(act_h / (1.0 + overpot / 50.0), 3)
        assert best.performance_score == pytest.approx(expected_score, abs=0.01)

    # Proper failure phrasing (no raw snake_case 'dendritic_short' in visible UI)
    visible_text = _all_md(at) + " " + " ".join(str(m.value) for m in at.metric)
    assert "dendritic_short" not in visible_text
    _assert_all_dataframes_hide_index(at)


def test_ui_campaign_button_trigger_closed_loop_and_bo_modal():
    """
    Clicking 'Run Autonomous Optimization Experiment' runs closed-loop BO and displays
    authentic BO winner metrics (active lifespan / overpotential / score — zero fabricated CE).
    """
    at = _new_app()
    _enter_demo_tab(at, "run")

    run_btns = [b for b in at.button if "Run Autonomous" in getattr(b, "label", "")]
    assert len(run_btns) == 1
    run_btns[0].click().run()
    assert len(at.exception) == 0

    campaign = at.session_state.get("campaign_result")
    assert campaign is not None and len(campaign.cell_results) >= 5 and len(campaign.history) >= 2
    assert campaign.best_candidate is not None
    assert at.session_state.get("last_demo_campaign_modal_shown") is True

    modal_md = _all_md(at)
    assert "Literature Prior Transfer" in modal_md
    assert "10.3390/batteries10030097" in modal_md
    assert "ESOL Guardrail" in modal_md
    assert "Bayesian Optimization" in modal_md

    # Fabricated symmetric Coulombic Efficiency must NEVER appear in the Demo winner banner
    success_text = " ".join(str(s.value) for s in at.success)
    assert "Coulombic Efficiency" not in success_text


def test_ui_opentrons_multiround_rack_and_tab3_lazy_downloads():
    """
    Verify multi-round OT-2 rack continuity (A1..A5), Tab 3 OT-2 deck layout,
    DoE method selector (`lhs`/`ccd`/`sobol`/`bayesian`), and lazy formal downloads.
    """
    at = _new_app()
    _enter_demo_tab(at, "run")

    campaign = at.session_state.get("campaign_result")
    schedule = campaign.dispensing_schedule
    assert isinstance(schedule, DispensingSchedule)
    assert schedule.rack_format == "24-vial rack"
    assert schedule.ot2_deck_slot == 1
    assert [(v.row, v.col) for v in schedule.vials] == [
        ("A", 1), ("A", 2), ("A", 3), ("A", 4), ("A", 5),
    ]
    for v in schedule.vials:
        assert v.target_volume_uL == pytest.approx(2000.0)
        assert v.additive_stock_uL > 0.0 and v.salt_stock_uL > 0.0 and v.water_uL >= 0.0

    # Unified sidebar exposes full DoE method suite
    doe_sb = next(sb for sb in at.sidebar.selectbox if sb.key == "doe_method")
    for token in ("LHS", "CCD", "Sobol", "Bayesian"):
        assert any(token in str(opt) for opt in doe_sb.options), f"Missing DoE option '{token}' in {doe_sb.options}"

    # Navigate to Tab 3 (Formulation & Dispensing)
    _goto_tab(at, "formulation")
    assert "Opentrons OT-2 Labware Deck Layout" in _all_md(at)
    _assert_all_dataframes_hide_index(at)

    # Open lazy downloads persistent_expander and verify all 8 formal download buttons
    _open_persistent_expander(at, "step2_downloads_exp")
    dl_keys = {b.key for b in at.download_button}
    for key in (
        "step2_btn_dl_dispensing_xlsx",
        "step2_btn_dl_dispensing_docx",
        "step2_btn_dl_dispensing_txt",
        "step2_btn_dl_dispensing_json",
        "step2_btn_dl_doe_xlsx",
        "step2_btn_dl_doe_docx",
        "step2_btn_dl_doe_txt",
        "step2_btn_dl_doe_json",
    ):
        assert key in dl_keys, f"Missing Tab 3 download button '{key}'"


# ===========================================================================
# 2. Sidebar, Unified Controls, Mode Isolation & Multilingual Switching
# ===========================================================================

def test_ui_sidebar_unified_controls_credits_and_demo_tab_visibility():
    """
    Verify:
    1. Custom Mode is the default startup mode.
    2. Unified Sidebar unlocks Target Electrolyte, Objective Profile, DoE/BO, and OT-2 rack controls
       in Custom Mode while keeping Demo-only simulation knobs (`closed_loop_iterations`, `bo_oracle_seed`)
       strictly scoped to Demo Mode and keeping Gemini API key out of the sidebar in both modes.
    3. Sidebar logo renders cleanly with no Credits/Tech Stack card, raw CSS leakage, or dead link cards.
    4. 'Automated Experiment Run' tab (`tab_run`) is visible ONLY in Demo Mode.
    """
    from localization import get_text

    at = _new_app()
    assert at.sidebar.radio[0].value == "custom"

    # Unified Sidebar controls present in Custom Mode
    sb_keys = {sb.key for sb in at.sidebar.selectbox}
    assert {"app_language", "sidebar_target_salt_select", "bo_objective_profile", "doe_method", "al_strategy_code", "rack_format"}.issubset(sb_keys)
    # Demo-only controls hidden in Custom Mode
    slider_keys_custom = {sl.key for sl in at.sidebar.slider}
    assert "closed_loop_iterations" not in slider_keys_custom
    assert not any("gemini" in (ti.key or "").lower() for ti in at.sidebar.text_input)

    # Sidebar logo hygiene & Credits/Tech Stack removal (D1-01)
    sidebar_md = "\n".join(str(m.value) for m in at.sidebar.markdown)
    assert "https://github.com" not in sidebar_md
    assert "https://share.streamlit.io" not in sidebar_md
    assert "sidebar-link-card" not in sidebar_md
    assert "@media (prefers-color-scheme: dark)" not in sidebar_md
    for removed_token in (
        "sidebar-credits-box",
        "tech-icon-grid",
        "tech-pill",
        "Project Credits",
        "Core Technologies",
        "Mark Cui",
    ):
        assert removed_token not in sidebar_md

    # Automated Experiment Run tab hidden in Custom Mode; top-level tabs have no 'Step '
    tab_run_en = get_text("tab_run", lang="en")
    tab_step1_custom_en = get_text("tab_step1_custom", lang="en")
    custom_tabs = [t.label for t in at.tabs]
    assert not any(tab_run_en in lbl for lbl in custom_tabs)
    assert any(tab_step1_custom_en in lbl for lbl in custom_tabs)
    assert not any("Run Autonomous" in getattr(b, "label", "") for b in at.button)

    # Switch to Demo Mode -> Demo controls & Tab 1 appear
    _enter_demo_tab(at, "run")
    assert "closed_loop_iterations" in {sl.key for sl in at.sidebar.slider}
    assert not any("gemini" in (ti.key or "").lower() for ti in at.sidebar.text_input)
    demo_tabs = [t.label for t in at.tabs]
    assert tab_run_en in demo_tabs[0]
    assert any("Run Autonomous" in getattr(b, "label", "") for b in at.button)

    # Switch back to Custom Mode -> Tab 1 hides cleanly
    at.sidebar.radio[0].set_value("custom").run()
    assert len(at.exception) == 0
    assert not any(tab_run_en in lbl for lbl in [t.label for t in at.tabs])


def test_ui_localization_multilingual_switching():
    """Verify EN -> FR -> ZH switching preserves operating mode and retains Unicode chemical formulas."""
    at = _new_app()

    # Custom Mode -> Chinese
    lang_sb = next(sb for sb in at.sidebar.selectbox if sb.key == "app_language")
    lang_sb.select_index(2).run()
    assert len(at.exception) == 0
    assert at.sidebar.radio[0].value == "custom"
    assert "自定义实验模式" in at.sidebar.radio[0].proto.raw_value

    # Switch to Demo Mode (open Tab 1) -> French
    _enter_demo_tab(at, "run")
    lang_sb = next(sb for sb in at.sidebar.selectbox if sb.key == "app_language")
    lang_sb.select_index(1).run()
    assert len(at.exception) == 0
    assert at.sidebar.radio[0].value == "demo"
    assert "Mode Démo" in at.sidebar.radio[0].proto.raw_value
    assert any(
        "lancer" in lbl.lower() and ("expérience" in lbl.lower() or "campagne" in lbl.lower())
        for lbl in [getattr(b, "label", "") for b in at.button]
    )
    md_fr = _all_md(at)
    assert "ZnSO₄" in md_fr and "Zn(OTf)₂" in md_fr

    # Navigate to Tab 3 in French -> switch to Chinese -> target electrolyte translates cleanly
    _goto_tab(at, "formulation")
    lang_sb = next(sb for sb in at.sidebar.selectbox if sb.key == "app_language")
    lang_sb.select_index(2).run()
    assert len(at.exception) == 0
    assert at.sidebar.radio[0].value == "demo"
    assert "演示模式" in at.sidebar.radio[0].proto.raw_value
    salt_sb_zh = next(sb for sb in at.selectbox if sb.key == "step2_target_electrolyte_select")
    assert "三氟甲磺酸锌" in salt_sb_zh.proto.raw_value
    md_zh = _all_md(at)
    assert "ZnSO₄" in md_zh and "Zn(OTf)₂" in md_zh


def test_ui_custom_mode_empty_states_across_lazy_tabs():
    """Verify clean empty states across Custom Mode's lazy tabs and populated Demo tables."""
    from localization import get_text

    at = _new_app()
    # Tab 2 (Discovery) is open by default in Custom Mode
    assert next(ti for ti in at.text_input if ti.key == "lit_search_query_input").value == ""
    assert not any(get_text("tab_summary", lang="en") in t.label for t in at.tabs)

    # Tab 3 (Formulation) empty state
    _goto_tab(at, "formulation")
    assert next(ti for ti in at.text_input if ti.key == "tab2_custom_additive_name_input").value == ""
    assert next(ti for ti in at.text_input if ti.key == "tab2_custom_smiles_input").value == ""
    assert len(at.image) == 0
    info_tab3 = " ".join(str(i.value) for i in at.info)
    assert "No custom additive entered yet." in info_tab3
    assert "No custom formulation plan available yet." in info_tab3

    # Tab 4 (Analysis) empty state
    _goto_tab(at, "analysis")
    info_tab4 = " ".join(str(i.value) for i in at.info)
    assert "No custom electrochemical cycling data uploaded yet." in info_tab4
    # Reference cycler template downloads remain retired (app auto-heals uploaded formats)
    dl_keys = {b.key for b in at.download_button}
    assert "step3_btn_dl_mpt_template" not in dl_keys
    assert "step3_btn_dl_arbin_xlsx_template" not in dl_keys


# ===========================================================================
# 3. Tab 2: Online Literature Search, Gemini Popover & Verified Sample PDF
# ===========================================================================

def test_ui_tab2_online_search_form_pagination_append_rsc_and_merge():
    """
    Verify Tab 2 Online Academic Search end-to-end using isolated synthetic test corpus:
    - Dropdown browsing does not trigger search; depth tiers 25/50/100/150 show consensus notice.
    - Submitting native `st.form('lit_search_form')` populates paper cards with Unicode formulas,
      auto-loads Tier 1 & Tier 2 consensus candidates, and keeps per-card clutter buttons removed.
    - Pagination advances Pages 1 -> 2 -> 3; Append mode same-keyword search appends 25 -> 50 papers.
    - 'Fetch Next 25 Papers' appends without re-triggering the reminder modal.
    - RSC partial-abstract badge appears ONLY when len(abstract) < 300; no-additive & unspecified-salt
      cards render cleanly; uploaded candidates survive online search merge; bridging notice dismisses.
    """
    from localization import get_text

    at = _new_app()

    # Seed an existing uploaded candidate to verify non-destructive merge on search
    uploaded_prior = make_synthetic_candidate(
        name="Custom Glycerol Upload",
        smiles="OCC(O)CO",
        conc=25.0,
        provenance="uploaded",
    )
    at.session_state["mined_literature_additives"] = [uploaded_prior]
    at.run()

    # Changing limit dropdown must NOT trigger search
    limit_sb = next(sb for sb in at.selectbox if sb.key == "lit_search_limit_select")
    assert limit_sb.value == 25
    for tier_str in ("25", "50", "100", "150"):
        assert any(tier_str in str(opt) for opt in limit_sb.options)
    limit_sb.set_value(100).run()
    assert at.session_state.get("literature_search_results") is None
    assert any("Deep Literature Search Activated" in i.value or "150 papers" in i.value for i in at.info)

    limit_sb = next(sb for sb in at.selectbox if sb.key == "lit_search_limit_select")
    limit_sb.set_value(25).run()
    assert not any("Deep Literature Search Activated" in i.value for i in at.info)

    # Sort dropdown exposes Relevance, Date, Citations
    sort_sb = next(sb for sb in at.selectbox if sb.key == "lit_search_sort_select")
    assert any("Relevance" in opt for opt in sort_sb.options)
    assert any("Date" in opt for opt in sort_sb.options)
    assert any("Citations" in opt for opt in sort_sb.options)

    # Submit search via native st.form("lit_search_form")
    _submit_lit_search(at, "trehalose")

    assert len(at.session_state["literature_search_results"]) == 25
    assert at.session_state["paper_search_offset"] == 25
    assert at.session_state.get("show_formulation_reminder_modal") is True

    # Dismiss reminder modal cleanly
    next(b for b in at.button if b.key == "btn_reminder_modal_got_it").click().run()
    assert at.session_state.get("show_formulation_reminder_modal") is False

    # Non-destructive merge kept prior uploaded additive AND added Trehalose
    t1_names = [c.name.lower() for c in at.session_state.get("mined_literature_additives", [])]
    assert "custom glycerol upload" in t1_names
    assert any("trehalose" in n for n in t1_names)
    assert len(at.session_state.get("suggested_candidates", [])) > 0

    md_p1 = _all_md(at)
    assert "literature-paper-card" in md_p1
    assert "Trehalose" in md_p1 and "C₁₂H₂₂O₁₁" in md_p1
    assert "ZnSO₄" in md_p1
    assert "Page 1 of 3" in md_p1 and "Items 1–10" in md_p1
    assert not any(b.key and "btn_use_paper_" in b.key for b in at.button)

    # Open the first paper's lazy persistent_expander abstract -> verify clean Unicode formatting
    first_pid = at.session_state["literature_search_results"][0].paper_id
    _open_persistent_expander(at, f"lit_abs_exp_{first_pid}")
    md_abs = _all_md(at)
    assert "ZnSO₄" in md_abs and "Zn²⁺" in md_abs and "mA/cm²" in md_abs

    # Pagination Pages 1 -> 2 -> 3
    prev_p1 = next(b for b in at.button if b.key == "lit_prev_page_top")
    next_p1 = next(b for b in at.button if b.key == "lit_next_page_top")
    assert prev_p1.disabled is True and next_p1.disabled is False
    next_p1.click().run()
    assert at.session_state.get("lit_search_current_page") == 2
    assert "Items 11–20" in _all_md(at)

    next(b for b in at.button if b.key == "lit_next_page_top").click().run()
    assert at.session_state.get("lit_search_current_page") == 3
    assert next(b for b in at.button if b.key == "lit_next_page_top").disabled is True

    # Fetch Next 25 Papers appends without triggering reminder modal
    next(b for b in at.button if b.key == "btn_fetch_next_papers_top").click().run(timeout=45.0)
    assert len(at.exception) == 0
    assert len(at.session_state["literature_search_results"]) == 50
    assert at.session_state.get("show_formulation_reminder_modal") is False

    # RSC partial abstract badge (< 300 chars only) + no-additive + unspecified baseline salt cards
    full_rsc = PaperMetadata(
        paper_id="syn_rsc_full",
        title="Synthetic Full Abstract RSC Study",
        doi="10.5555/test-rsc-full",
        venue="Royal Society of Chemistry — Synthetic Test",
        abstract=(
            "Aqueous zinc-ion batteries require interfacial control to suppress dendrites and HER. "
            "In this synthetic test record, 10 mM trehalose in 2 M ZnSO4 modulates primary Zn2+ "
            "solvation and supports long-life symmetric plating and stripping across extended cycles "
            "with stable voltage profiles and low polarization overpotential."
        ),
    )
    short_rsc = PaperMetadata(
        paper_id="syn_rsc_short",
        title="Synthetic Short Abstract RSC Study",
        doi="10.5555/test-rsc-short",
        venue="Royal Society of Chemistry — Synthetic Test",
        abstract="Truncated RSC snippet.",
    )
    unspec_paper = PaperMetadata(
        paper_id="syn_unspec",
        title="Synthetic Unspecified Baseline Salt Study",
        abstract="Novel biopolymer additive at 10 mM stabilizes zinc anodes.",
        authors=["Test Researcher A"],
        year=2025,
    )
    unspec_add = ExtractedAdditive(
        name="Biopolymer Additive",
        optimal_concentration=Concentration(value=10.0, unit="mM", raw_text="10 mM"),
        primary_mechanisms=["Zn²⁺ solvation sheath modulation"],
        battery_context=ZincIonBatteryContext(baseline_electrolyte="Unspecified / Not reported"),
    )
    at.session_state["literature_search_results"] = [full_rsc, short_rsc, unspec_paper]
    at.session_state["literature_mined_records"] = [
        {"paper": full_rsc, "additive": None},
        {"paper": short_rsc, "additive": None},
        {"paper": unspec_paper, "additive": unspec_add},
    ]
    at.session_state["lit_search_current_page"] = 1
    at.session_state["bridged_additive_name"] = "Trehalose"
    at.run()
    assert len(at.exception) == 0

    card_mds = [m.value for m in at.markdown if hasattr(m, "value") and "literature-paper-card" in m.value]
    full_card = next(m for m in card_mds if "Synthetic Full Abstract RSC Study" in m)
    short_card = next(m for m in card_mds if "Synthetic Short Abstract RSC Study" in m)
    rsc_badge = get_text("badge_rsc_partial_abstract", lang="en")
    assert rsc_badge not in full_card
    assert rsc_badge in short_card
    assert "⚠️ ⚠️" not in short_card
    assert "**Royal Society of Chemistry" not in short_card
    assert "No liquid additive tested" in full_card or "Unspecified in Abstract" in full_card
    assert "Unspecified in Abstract" in _all_md(at)

    # Dismiss bridging notice banner
    next(b for b in at.button if b.key == "btn_dismiss_bridged_notice").click().run()
    assert "bridged_additive_name" not in at.session_state


def test_ui_tab2_gemini_popover_models_help_and_clear_key():
    """
    Verify shared Gemini settings popover across Online Search & Batch PDF subtabs:
    - Password masking, Streamlit 1.68 native `pop.proto.popover.help`, active badge.
    - Verified official 5-preset + Custom lineup (`gemini-3.5-flash-lite`,
      `gemini-3.1-flash-lite`, `gemini-helium`, `gemini-4-neon`, `gemini-4-carbon`, `custom`)
      without retired `gemini-2.5-flash` placeholder.
    - Save Key increments `gemini_popover_version`; Clear Key resets `gemini_api_key`.
    """
    at = _new_app()

    # Check native Streamlit 1.68 popover help proto (without Block.help monkey-patch!)
    gemini_pops = [p for p in at.get("popover") if p.key and "gemini" in p.key]
    assert len(gemini_pops) >= 2
    for pop in gemini_pops:
        help_txt = getattr(pop.proto.popover, "help", "")
        assert "5" in help_txt and "AI Studio" in help_txt

    # Password masking & Save Key flow
    key_input = next(ti for ti in at.text_input if (ti.key or "").startswith("online_search_gemini_api_key_input"))
    assert key_input.proto.Type.Name(key_input.proto.type) == "PASSWORD"
    prev_ver = at.session_state.get("gemini_popover_version", 0)

    test_key = "AIzaSyD-ValidTestKey12345678901234567890"
    key_input.set_value(test_key).run()
    next(b for b in at.button if b.key == "btn_save_online_gemini_key").click().run()
    assert len(at.exception) == 0
    assert at.session_state.get("gemini_api_key") == test_key
    assert at.session_state.get("gemini_popover_version", 0) == prev_ver + 1
    assert "gemini-3.5-flash-lite" in _all_md(at)

    # Model presets include all 5 approved current IDs + Custom (6 total options)
    model_sbs = [sb for sb in at.selectbox if "gemini_model_select" in str(sb.key)]
    assert len(model_sbs) >= 2
    online_sb = model_sbs[0]
    assert len(online_sb.options) == 6
    assert any("3.5 Flash-Lite" in o for o in online_sb.options)
    assert any("3.1 Flash-Lite" in o for o in online_sb.options)
    assert any("Helium" in o for o in online_sb.options)
    assert any("4 Neon" in o for o in online_sb.options)
    assert any("4 Carbon" in o for o in online_sb.options)
    assert not any("4 Argon" in o or "3.8 Flash" in o or "3.1 Pro" in o for o in online_sb.options)

    # Selecting index 2 -> gemini-helium, index 3 -> gemini-4-neon, index 4 -> gemini-4-carbon
    online_sb.select_index(2).run()
    assert len(at.exception) == 0
    assert at.session_state.get("gemini_selected_model") == "gemini-helium"
    assert "gemini-helium" in _all_md(at)

    model_sbs = [sb for sb in at.selectbox if "gemini_model_select" in str(sb.key)]
    model_sbs[0].select_index(3).run()
    assert len(at.exception) == 0
    assert at.session_state.get("gemini_selected_model") == "gemini-4-neon"
    assert "gemini-4-neon" in _all_md(at)

    model_sbs = [sb for sb in at.selectbox if "gemini_model_select" in str(sb.key)]
    model_sbs[0].select_index(4).run()
    assert len(at.exception) == 0
    assert at.session_state.get("gemini_selected_model") == "gemini-4-carbon"
    assert "gemini-4-carbon" in _all_md(at)

    # Custom model option syncs cleanly and never suggests retired gemini-2.5-flash
    model_sbs = [sb for sb in at.selectbox if "gemini_model_select" in str(sb.key)]
    model_sbs[0].select_index(len(model_sbs[0].options) - 1).run()
    custom_in = next(ti for ti in at.text_input if "gemini_custom_model_input" in str(ti.key))
    assert "gemini-2.5-flash" not in str(getattr(custom_in.proto, "placeholder", ""))
    custom_in.input("gemini-custom-preview-id").run()
    assert at.session_state.get("gemini_selected_model") == "gemini-custom-preview-id"

    # Clear Key resets session key cleanly
    next(b for b in at.button if b.key == "btn_clear_online_gemini_key").click().run()
    assert len(at.exception) == 0
    assert at.session_state.get("gemini_api_key") == ""
    assert at.session_state.get("gemini_key_cleared") is True


def test_ui_tab2_batch_pdf_verified_sample_sodium_citrate_and_clear():
    """
    Verify Tab 2 Batch PDF ingestion with the verified CC BY 4.0 sample PDF
    (`samples/sample_zib_paper.pdf` — Liu et al., Batteries 2024, DOI 10.3390/batteries10030097):
    - Custom Mode hides `btn_load_sample_pdf` and shows custom-mode empty tip.
    - Demo Mode exposes `btn_load_sample_pdf`, extracts `Sodium citrate` (`1.0 mM`),
      triggers reminder modal, supports Apply Active & Apply Suggested Analogue syncing Tab 3,
      and clears cleanly via `btn_clear_uploaded_pdfs`.
    """
    from localization import get_text

    at = _new_app()
    assert not any(b.key == "btn_load_sample_pdf" for b in at.button)
    assert any(b.key == "btn_clear_uploaded_pdfs" for b in at.button)
    assert "25" in _all_captions(at)
    assert get_text("no_pdf_uploaded_tip_custom", lang="en") in " ".join(str(i.value) for i in at.info)

    # Switch to Demo Mode and open Tab 2 (Discovery)
    at.sidebar.radio[0].set_value("demo").run()
    _goto_tab(at, "discovery")

    sample_btn = next(b for b in at.button if b.key == "btn_load_sample_pdf")
    sample_btn.click().run(timeout=45.0)
    assert len(at.exception) == 0

    batch_ext = at.session_state.get("batch_pdf_extractions")
    assert batch_ext and len(batch_ext) >= 1
    first_item = batch_ext[0]
    assert first_item["additive"].name == "Sodium citrate"
    assert first_item["additive"].optimal_concentration.value == pytest.approx(1.0)
    assert first_item.get("suggested_analogue") is not None
    assert at.session_state.get("suggested_source") == "pdf_database"
    assert at.session_state.get("show_formulation_reminder_modal") is True

    # Dismiss reminder modal
    next(b for b in at.button if b.key == "btn_reminder_modal_got_it").click().run()
    assert at.session_state.get("show_formulation_reminder_modal") is False

    # Apply extracted Sodium citrate as active additive
    next(b for b in at.button if b.key == "btn_apply_pdf_0").click().run()
    assert len(at.exception) == 0
    assert at.session_state.get("selected_additive_name") == "Sodium citrate"
    plan = at.session_state.get("extracted_formulation_plan")
    assert plan is not None
    assert plan.anchor.additive_name == "Sodium citrate"
    assert plan.anchor.published_concentration == pytest.approx(1.0)
    assert plan.anchor.solubility_ceiling_mM is None  # ionic salt outside Delaney ESOL domain

    # Apply suggested analogue
    top_analogue = batch_ext[0]["suggested_analogue"]
    next(b for b in at.button if b.key == "btn_apply_sugg_0").click().run()
    assert len(at.exception) == 0
    assert at.session_state.get("selected_additive_name") == top_analogue.name

    # Clear uploaded PDFs resets state cleanly
    next(b for b in at.button if b.key == "btn_clear_uploaded_pdfs").click().run()
    assert len(at.exception) == 0
    assert len(at.session_state.get("batch_pdf_extractions", [])) == 0
    assert at.session_state.get("batch_pdf_uploader_version", 0) > 0


def test_ui_tab2_demo_chips_and_native_reminder_modal_and_append_replace():
    """
    Verify:
    - Quick-search chips are hidden in Custom Mode and active in Demo Mode.
    - 'Go to Formulation ➔' switches natively via `_active_tab_id == 'formulation'` (zero components.v1.html).
    - 'Do not show again' persists in session state (`hide_formulation_reminder=True`) and suppresses
      normal reminders while still opening Append-vs-Replace conflict prompts without @st.dialog KeyError.
    """
    at = _new_app()
    assert not any(b.key == "btn_chip_trehalose" for b in at.button)

    # 1. Native 'Go to Formulation ➔' switches active tab cleanly
    at.session_state["show_formulation_reminder_modal"] = True
    at.run()
    next(b for b in at.button if b.key == "btn_reminder_modal_go_formulation").click().run()
    assert len(at.exception) == 0
    assert at.session_state.get("show_formulation_reminder_modal") is False
    assert at.session_state.get("_active_tab_id") == "formulation"

    # 2. 'Do not show again' persists in session state and suppresses future normal modals
    _goto_tab(at, "discovery")
    at.session_state["show_formulation_reminder_modal"] = True
    at.run()
    next(cb for cb in at.checkbox if cb.key == "chk_dont_show_formulation_reminder").check().run()
    next(b for b in at.button if b.key == "btn_reminder_modal_got_it").click().run()
    assert len(at.exception) == 0
    assert at.session_state.get("hide_formulation_reminder") is True

    _submit_lit_search(at, "thiourea")
    assert at.session_state.get("show_formulation_reminder_modal") is not True

    # 3. Append vs Replace conflict modal still prompts when prior additives exist, and applies cleanly on Confirm
    prior_cand = make_synthetic_candidate(name="PriorUploadedMol", smiles="CCO", conc=25.0, provenance="uploaded")
    at.session_state["mined_literature_additives"] = [prior_cand]
    at.run()

    _submit_lit_search(at, "trehalose")
    assert at.session_state.get("show_formulation_reminder_modal") is True
    assert at.session_state.get("has_merge_conflict_prompt") is True
    merge_radio = next(r for r in at.radio if r.key == "modal_extraction_merge_mode_radio")
    assert not any(cb.key == "chk_dont_show_formulation_reminder" for cb in at.checkbox)

    # Toggle to Replace & confirm -> PriorUploadedMol removed, Trehalose retained, zero KeyError
    merge_radio.set_value(merge_radio.options[1]).run()
    assert len(at.exception) == 0
    next(b for b in at.button if b.key == "btn_reminder_modal_got_it").click().run()
    assert len(at.exception) == 0
    names_after = [c.name.lower() for c in at.session_state["mined_literature_additives"]]
    assert "prioruploadedmol" not in names_after
    assert any("trehalose" in n for n in names_after)
    assert at.session_state.get("has_merge_conflict_prompt") is False

    # 4. Demo Mode quick search chips populate query without widget error
    at.sidebar.radio[0].set_value("demo").run()
    _goto_tab(at, "discovery")
    for chip_key in ("btn_chip_trehalose", "btn_chip_teabr", "btn_chip_sorbitol", "btn_chip_thiourea", "btn_chip_glucose"):
        assert any(b.key == chip_key for b in at.button)
    next(b for b in at.button if b.key == "btn_chip_trehalose").click().run()
    assert len(at.exception) == 0
    assert "trehalose" in str(at.session_state.get("lit_search_query_input", "")).lower()


# ===========================================================================
# 4. Tab 3: Formulation, ESOL, Two-Tier Cards, OT-2 Unlock & Sync
# ===========================================================================

def test_ui_tab3_demo_examples_esol_formatting_and_target_salt_sync():
    """
    Verify Tab 3 in Demo Mode:
    - Switching from Custom with low conc (0.1 mM) into Demo never triggers StreamlitValueBelowMinError.
    - High solubility (>= 100 mM) formats in M; ionic Sodium citrate & invalid SMILES display 'N/A'.
    - Preloaded example buttons (`Glucose` -> `C₆H₁₂O₆`), zero `(SMILES: ...)` in captions,
      proper Unicode salts (`Zn(CH₃COO)₂`, `Zn(ClO₄)₂`), condensed ESOL `(?)` tooltip,
      Reported Baseline metric label, Demo guide expander, and instant `step2_target_electrolyte_select` sync.
    """
    from localization import get_text

    at = _new_app()
    at.session_state["published_conc_input"] = 0.1
    at.sidebar.radio[0].set_value("demo").run()
    _goto_tab(at, "formulation")

    # High solubility D-Sorbitol displays in M; Reported Baseline metric present
    metric_vals = [str(m.value) for m in at.metric if hasattr(m, "value")]
    metric_lbls = [str(m.label) for m in at.metric if hasattr(m, "label")]
    assert any(v.endswith(" M") for v in metric_vals)
    assert any("Reported Literature Baseline" in lbl for lbl in metric_lbls)
    assert get_text("unspecified_in_upload_tag", lang="en") not in _all_md(at)

    # Demo educational guide expander & condensed ESOL tooltip (?)
    guide_title = get_text("step2_demo_guide_title", lang="en")
    assert any(guide_title in e.label for e in at.expander)
    md_demo = _all_md(at)
    assert 'aria-label="Delaney ESOL explanation"' in md_demo
    assert "border-left-color: #00a896" not in md_demo
    assert not any(b.key == "btn_apply_custom_additive_tab2" for b in at.button)

    # Click Demo example button (Glucose) -> updates 2D caption without '(SMILES:'
    next(b for b in at.button if b.key == "btn_demo_ex_glucose").click().run()
    assert len(at.exception) == 0
    img_caps = _all_image_captions(at)
    assert "(SMILES:" not in img_caps
    assert "Glucose" in img_caps and "C₆H₁₂O₆" in img_caps

    # Compatibility dataframe displays subscripted salts
    df_corpus = " ".join(str(df.value.to_dict()) for df in at.dataframe if df.value is not None and not df.value.empty)
    assert "Zn(CH₃COO)₂" in df_corpus and "Zn(ClO₄)₂" in df_corpus
    assert "Zn(CH3COO)" not in df_corpus and "Zn(ClO4)" not in df_corpus

    # Target electrolyte selector syncs ZnCl2 & Zn(TFSI)2 immediately
    salt_sb = next(sb for sb in at.selectbox if sb.key == "step2_target_electrolyte_select")
    salt_sb.set_value("ZnCl2").run()
    assert at.session_state["extracted_formulation_plan"].anchor.target_electrolyte_salt == "ZnCl2"
    assert "ZnCl₂" in _all_md(at)

    salt_sb = next(sb for sb in at.selectbox if sb.key == "step2_target_electrolyte_select")
    salt_sb.set_value("Zn(TFSI)2").run()
    assert at.session_state["extracted_formulation_plan"].anchor.target_electrolyte_salt == "Zn(TFSI)2"
    assert "Zn(TFSI)₂" in _all_md(at)

    # Switch to Custom Mode -> verify ionic Sodium citrate and invalid SMILES show N/A for ESOL
    at.sidebar.radio[0].set_value("custom").run()
    _goto_tab(at, "formulation")
    at.text_input(key="tab2_custom_additive_name_input").set_value("Sodium citrate")
    at.text_input(key="tab2_custom_smiles_input").set_value(
        "C(C(=O)[O-])C(CC(=O)[O-])(C(=O)[O-])O.[Na+].[Na+].[Na+]"
    ).run()
    assert len(at.exception) == 0
    m_map = {m.label: m.value for m in at.metric}
    assert m_map.get("Theoretical Saturation") == "N/A"
    assert m_map.get("80% Safety Limit (Max Allowed)") == "N/A"
    assert m_map.get("Estimated Solubility (LogS)") == "N/A"

    at.text_input(key="tab2_custom_smiles_input").set_value("INVALID_SMILES_XYZ").run()
    assert len(at.exception) == 0
    m_inv = {m.label: m.value for m in at.metric}
    assert m_inv.get("Theoretical Saturation") == "N/A"
    assert m_inv.get("80% Safety Limit (Max Allowed)") == "N/A"


def test_ui_tab3_custom_mode_additive_ot2_unlock_and_upload_scope():
    """
    Verify Tab 3 in Custom Mode:
    - Hides Demo quick-example / sample-candidate buttons & educational guide.
    - Upload popover lives strictly in Tier 1 (never Tier 2).
    - Entering a custom additive (Succinic Acid) reactively computes ESOL, DoE Rationale card
      (all 4 mechanistic pillars), AND unlocks the OT-2 Dispensing Protocol + Planned DoE Matrix.
    """
    from localization import get_text

    at = _new_app()
    _goto_tab(at, "formulation")

    btn_keys = {b.key for b in at.button}
    assert "btn_load_sample_candidates_t1" not in btn_keys
    assert "btn_preview_sample_suggestions_t1" not in btn_keys
    assert "btn_demo_ex_sorbitol" not in btn_keys
    assert not any(get_text("step2_demo_guide_title", lang="en") in e.label for e in at.expander)

    fu_keys = {u.key for u in at.file_uploader}
    assert "uploader_step2_additives_t1_empty" in fu_keys
    assert "uploader_step2_additives_t2_empty" not in fu_keys

    # Enter custom candidate Succinic Acid -> reactive sync unlocks OT-2 & DoE Rationale
    at.text_input(key="tab2_custom_additive_name_input").set_value("Succinic Acid")
    at.text_input(key="tab2_custom_smiles_input").set_value("C(CC(=O)O)C(=O)O").run()
    assert len(at.exception) == 0
    assert "C₄H₆O₄" in _all_image_captions(at)

    plan = at.session_state.get("extracted_formulation_plan")
    sched = at.session_state.get("extracted_dispensing_schedule")
    assert plan is not None and plan.anchor.additive_name == "Succinic Acid"
    assert plan.anchor.solubility_ceiling_mM is not None and plan.anchor.solubility_ceiling_mM > 0.0
    assert sched is not None and len(sched.vials) > 0

    md_custom = _html.unescape(_all_md(at))
    assert "Succinic Acid" in md_custom
    assert get_text("sec_ot2_protocol", lang="en") in md_custom
    assert get_text("sec_doe_formulation_table", lang="en") in md_custom
    assert "How Test Concentrations Were Chosen (DoE Rationale)" in md_custom
    assert "Thermodynamic Anchor & Scaling" in md_custom
    assert "Solubility Protection & Anti-Precipitation" in md_custom
    assert "Space-Filling Exploration Strategy" in md_custom
    assert "Electrolyte Salt Molarity Window" in md_custom


def test_ui_tab3_two_tier_pagination_dropdown_sync_and_ai_rationale():
    """
    Verify Tab 3 two-tier candidate management:
    - Retains 14 candidates without an 8-molecule cap; no empty '()' when formula is empty.
    - Clearing Tier 1 dropdown removes active candidate cleanly.
    - Opening lazy `step2_tier1_card_deck_expander` paginates 6/page (Pages 1 -> 2 -> 3 -> 2).
    - Top and bottom Tier 1/Tier 2 dropdowns sync bidirectionally and turn card deck pages.
    - Native `step2_tier_tabs` switching syncs active additive & formulation plan.
    - One-click `btn_formulate_t1_0` bridges data; AI Suggestion Rationale auto-loads for Tier 2.
    - Unspecified baseline candidates show 'Assumed Exploratory Baseline' and 'Unspecified in file upload'.
    """
    from localization import get_text

    mock_t1 = [
        make_synthetic_candidate(
            name=f"Tier1 Mol {i + 1}",
            smiles="C(C(CO)O)O",
            conc=15.0 + i,
            is_literature_additive=True,
            formula="" if i == 0 else "C3H8O3",
        )
        for i in range(14)
    ]
    mock_t2 = [
        make_synthetic_candidate(
            name=f"Tier2 Analogue {i + 1}",
            smiles="OCC(O)C(O)C(O)CO",
            conc=20.0,
            is_literature_additive=False,
            similarity_score=0.88,
            formula="C5H12O5",
        ).model_copy(update={"parent_scaffold_name": "Tier1 Mol 1", "parent_scaffold_similarity": 0.88})
        for i in range(14)
    ]

    at = _new_app()
    at.session_state["mined_literature_additives"] = mock_t1
    at.session_state["ai_suggested_additives"] = mock_t2
    at.session_state["suggested_candidates"] = mock_t2
    _goto_tab(at, "formulation")

    assert len(at.session_state["mined_literature_additives"]) == 14
    assert "Tier1 Mol 1 ()" not in _all_md(at)
    # AI Suggestion Rationale auto-loads when Tier 2 candidates exist
    assert get_text("ai_suggestion_rationale_title", lang="en") in _all_md(at)

    # Open lazy Tier 1 card deck expander -> verify 6-per-page pagination
    _open_persistent_expander(at, "step2_tier1_card_deck_expander")
    assert "Page 1 of 3" in _all_md(at) or "1–6 / 14" in _all_md(at)
    assert any(b.key == "btn_formulate_t1_0" for b in at.button)

    next(b for b in at.button if b.key == "tier1_next_page").click().run()
    assert at.session_state.get("step2_tier1_current_page") == 2
    next(b for b in at.button if b.key == "tier1_next_page").click().run()
    assert at.session_state.get("step2_tier1_current_page") == 3
    next(b for b in at.button if b.key == "tier1_prev_page").click().run()
    assert at.session_state.get("step2_tier1_current_page") == 2

    # Top dropdown selects index 8 (Page 2) and bottom dropdown selects index 13 (Page 3)
    next(sb for sb in at.selectbox if sb.key == "step2_tier1_additive_dropdown").set_value(8).run()
    assert at.session_state.get("step2_tier1_current_page") == 2
    assert at.session_state.get("selected_additive_name") == "Tier1 Mol 9"
    assert any(b.key == "btn_formulate_t1_8" for b in at.button)

    next(sb for sb in at.selectbox if sb.key == "step2_tier1_bottom_dropdown").set_value(13).run()
    assert at.session_state.get("step2_tier1_current_page") == 3
    assert at.session_state.get("selected_additive_name") == "Tier1 Mol 14"

    # Switch to Tier 2 tab natively via `step2_tier_tabs` -> syncs active additive & plan
    t1_lbl = f"📚 {get_text('tier1_title', lang='en')} (14)"
    t2_lbl = f"✨ {get_text('tier2_title', lang='en')} (14)"
    at.session_state["step2_tier_tabs"] = t2_lbl
    at.run()
    assert len(at.exception) == 0
    assert at.session_state.get("active_step2_tier_tab") == "tier2"
    assert "Tier2 Analogue" in str(at.session_state.get("selected_additive_name"))

    # Select index 7 on Tier 2 top dropdown -> turns Tier 2 card deck to Page 2
    _open_persistent_expander(at, "step2_tier2_card_deck_expander")
    next(sb for sb in at.selectbox if sb.key == "tab2_suggested_additives_dropdown").set_value(7).run()
    assert at.session_state.get("step2_tier2_current_page") == 2
    assert at.session_state.get("selected_additive_name") == "Tier2 Analogue 8"

    # Switch back to Tier 1 tab and verify clear (set_value(None)) removes active item without TypeError
    at.session_state["step2_tier_tabs"] = t1_lbl
    at.run()
    prev_len = len(at.session_state["mined_literature_additives"])
    next(sb for sb in at.selectbox if sb.key == "step2_tier1_additive_dropdown").set_value(None).run()
    assert len(at.exception) == 0
    assert len(at.session_state["mined_literature_additives"]) == prev_len - 1

    # Unspecified baseline candidate renders Assumed Exploratory Baseline honestly
    unspec = make_synthetic_candidate(
        name="Exploratory X1",
        smiles="OCC(O)CO",
        conc=None,
        unit=None,
        salt="Unspecified / Not reported",
        is_literature_additive=True,
    )
    at2 = _new_app()
    at2.session_state["mined_literature_additives"] = [unspec]
    at2.session_state["is_active_baseline_unspecified"] = True
    _goto_tab(at2, "formulation")
    assert any("Assumed Exploratory Baseline" in m.label for m in at2.metric)
    assert get_text("unspecified_in_upload_tag", lang="en") in _all_md(at2)


# ===========================================================================
# 5. Tab 4: Multi-Format Cycler Uploads & First-Class Technique Views
# ===========================================================================

def test_ui_tab4_cycler_uploads_xlsx_mpr_mpt_and_demo_benchmark():
    """
    Verify Tab 4 cycler ingestion across multi-sheet Arbin `.xlsx`, BioLogic `.mpr`,
    BioLogic `.mpt`, 3-column cycle-summary `.xlsx` (Full Cell dual-axis plot),
    and Demo Mode benchmark scenario switching.
    """
    from analysis.parsers.template_generators import (
        generate_template_arbin_xlsx,
        generate_template_biologic_mpt,
    )
    from export_engine import make_multi_sheet_xlsx

    at = _new_app()
    _goto_tab(at, "analysis")

    uploader = next(u for u in at.file_uploader if u.key == "uploader_step3_cycler_file")
    assert ".mpr" in uploader.allowed_type and ".dta" in uploader.allowed_type

    # 1. Multi-sheet Arbin deposition workbook
    global_info = [["Test Name", "ZC-2-2-1-depo"], ["Channel Number", 7]]
    channel_data = [["Test_Time(s)", "Voltage(V)", "Current(A)", "Capacity(Ah)", "Cycle_Index"]]
    for t in range(0, 600, 10):
        channel_data.append([float(t), -0.045, -0.001, 0.001 * t / 3600.0, 1])
    arbin_depo_bytes = make_multi_sheet_xlsx({"Global_Info": global_info, "Channel_7_1": channel_data})

    uploader.upload("ZC-2-2-1-depo_Channel_7_Wb_1.xlsx", arbin_depo_bytes).run()
    assert len(at.exception) == 0
    assert at.session_state.get("custom_analysis_report") is not None
    assert "tmp" not in str(at.session_state["custom_analysis_report"].file_source).lower()

    # 2. BioLogic binary .mpr upload
    mpr_bytes = (
        b"BIO-LOGIC FILE VMP3\x00\x00\x00VMP data\x00\x00"
        + struct.pack("<IB", 3, 4)
        + bytes([4, 6, 7, 8])
        + struct.pack("<ffff", 0.0, 1.20, 10.0, 1.0)
        + struct.pack("<ffff", 60.0, 1.25, 10.0, 1.0)
        + struct.pack("<ffff", 120.0, 1.30, 10.0, 1.0)
    )
    at_mpr = _new_app()
    _goto_tab(at_mpr, "analysis")
    next(u for u in at_mpr.file_uploader if u.key == "uploader_step3_cycler_file").upload(
        "cell_cycling.mpr", mpr_bytes
    ).run()
    assert len(at_mpr.exception) == 0
    assert at_mpr.session_state.get("custom_analysis_report") is not None

    # 3. BioLogic .mpt and Arbin .xlsx template uploads (no NameError)
    at_mpt = _new_app()
    _goto_tab(at_mpt, "analysis")
    next(u for u in at_mpt.file_uploader if u.key == "uploader_step3_cycler_file").upload(
        "test_biologic.mpt", generate_template_biologic_mpt(duration_hours=10.0)
    ).run()
    assert len(at_mpt.exception) == 0

    at_arbin = _new_app()
    _goto_tab(at_arbin, "analysis")
    next(u for u in at_arbin.file_uploader if u.key == "uploader_step3_cycler_file").upload(
        "test_arbin.xlsx", generate_template_arbin_xlsx(duration_hours=10.0)
    ).run()
    assert len(at_arbin.exception) == 0

    # 4. 3-column cycle-summary Excel -> Full Cell dual-axis plot
    cycle_sheet = [
        ["Cycle number", "Capacity", "Columbic Efficiency"],
        ["", "mAh g-1", "%"],
        [1, "175.2 mAh/g", "100.0%"],
        [2, "171.8 mAh/g", "96.4%"],
        [3, "168.5 mAh/g", "98.1%"],
        [4, "165.0 mAh/g", "99.0%"],
        [5, "162.3 mAh/g", "99.5%"],
    ]
    at_fc = _new_app()
    _goto_tab(at_fc, "analysis")
    next(u for u in at_fc.file_uploader if u.key == "uploader_step3_cycler_file").upload(
        "full_cell_cycling.xlsx", make_multi_sheet_xlsx({"Sheet1": cycle_sheet})
    ).run()
    assert len(at_fc.exception) == 0
    rep_fc = at_fc.session_state.get("custom_analysis_report")
    assert rep_fc is not None and rep_fc.full_cell is not None and rep_fc.full_cell.total_cycles == 5
    fc_labels = [m.label for m in at_fc.metric]
    assert any("Retention" in lbl for lbl in fc_labels)
    assert any("Coulombic Efficiency" in lbl or "CE" in lbl for lbl in fc_labels)

    # 5. Demo Mode benchmark dataset loader & scenario switching
    at_demo = _new_app()
    at_demo.sidebar.radio[0].set_value("demo").run()
    _goto_tab(at_demo, "analysis")
    next(b for b in at_demo.button if b.key == "btn_load_benchmark_step3").click().run()
    assert len(at_demo.exception) == 0
    bench_radio = next(r for r in at_demo.radio if r.key == "benchmark_scenario_step3")
    bench_radio.set_value("stable").run()
    next(b for b in at_demo.button if b.key == "btn_load_benchmark_step3").click().run()
    assert len(at_demo.exception) == 0


def test_ui_tab4_first_class_cv_lsv_eis_guard_fullcell_dqdv_and_trilingual():
    """
    Verify dedicated first-class Tab 4 views for CV, LSV, and Full Cell (including lazy
    `tab4_dqdv_exp` dQ/dV differential capacity expander), EIS removal from the selector
    plus Auto-Detect EIS guard (no blank generic plot or BO Tell panel), and EN/FR/ZH rendering.
    """
    from localization import get_text

    # 1. CV report + EN/FR/ZH parity
    v_cv = np.concatenate([np.linspace(-0.2, 0.6, 50), np.linspace(0.6, -0.2, 50)])
    i_cv = np.sin(np.linspace(0, 2 * np.pi, 100)) * 5.0
    cv_report = ElectrochemicalAnalysisReport(
        sample_id="CV_Sample",
        file_source="cv_cycle.mpt",
        technique="cv",
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=list(range(100)),
            display_time=[t / 3600.0 for t in range(100)],
            voltage_v=v_cv.tolist(),
            current_ma=i_cv.tolist(),
            current_density_ma_cm2=i_cv.tolist(),
            capacity_mah=[0.0] * 100,
            areal_capacity_mah_cm2=[0.0] * 100,
        ),
        cv=CVAnalysis(
            technique="cv",
            anodic_peak_potential_epa_v=0.452,
            cathodic_peak_potential_epc_v=-0.125,
            anodic_peak_current_ipa_ma=4.82,
            cathodic_peak_current_ipc_ma=-4.91,
            peak_separation_delta_ep_mv=577.0,
            current_ratio_ipa_ipc=0.98,
            plating_onset_potential_v=-0.045,
            stripping_onset_potential_v=0.075,
        ),
    )

    at = _new_app()
    at.session_state["custom_analysis_report"] = cv_report
    _goto_tab(at, "analysis")
    labels = [m.label for m in at.metric]
    values = [m.value for m in at.metric]
    assert any("E_pa" in lbl for lbl in labels) and any("0.452 V" in val for val in values)
    assert any("E_pc" in lbl for lbl in labels) and any("-0.125 V" in val for val in values)
    assert any("ΔE_p" in lbl for lbl in labels) and any("577.0 mV" in val for val in values)

    for lang in ("fr", "zh"):
        next(sb for sb in at.sidebar.selectbox if sb.key == "app_language").set_value(lang).run()
        assert len(at.exception) == 0
        expected_epa = get_text("cv_epa", lang=lang)
        assert any(expected_epa in m.label for m in at.metric)
    next(sb for sb in at.sidebar.selectbox if sb.key == "app_language").set_value("en").run()

    # 2. LSV report
    v_lsv = np.linspace(-0.4, 0.2, 80)
    j_lsv = np.exp((v_lsv + 0.1) * 12.0) - np.exp(-(v_lsv + 0.1) * 12.0)
    lsv_report = ElectrochemicalAnalysisReport(
        sample_id="LSV_Sample",
        file_source="lsv_scan.csv",
        technique="lsv",
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=list(range(80)),
            display_time=[t / 3600.0 for t in range(80)],
            voltage_v=v_lsv.tolist(),
            current_ma=j_lsv.tolist(),
            current_density_ma_cm2=j_lsv.tolist(),
            capacity_mah=[0.0] * 80,
            areal_capacity_mah_cm2=[0.0] * 80,
        ),
        lsv=LSVAnalysis(
            technique="lsv",
            corrosion_potential_ecorr_v=-0.095,
            corrosion_current_jcorr_ma_cm2=0.0142,
            tafel_slope_cathodic_mv_per_dec=118.5,
            tafel_slope_anodic_mv_per_dec=86.3,
            her_onset_potential_v=-0.235,
        ),
    )
    at.session_state["custom_analysis_report"] = lsv_report
    at.run()
    assert len(at.exception) == 0
    lsv_vals = [m.value for m in at.metric]
    assert any("-0.095 V" in v for v in lsv_vals) and any("118.5 mV/dec" in v for v in lsv_vals)

    # 3. EIS removed from Tab 4 selector & auto-detected EIS report shows localized unsupported notice
    tech_sb = next(sb for sb in at.selectbox if sb.key == "step3_technique_selector")
    assert "eis" not in tech_sb.options
    assert not any("Impedance" in str(o) or "(EIS)" in str(o) for o in tech_sb.options)

    eis_report = ElectrochemicalAnalysisReport(
        sample_id="EIS_Sample",
        file_source="eis_spec.dta",
        technique="eis",
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=list(range(6)),
            display_time=[0.0] * 6,
            voltage_v=[0.0] * 6,
            current_ma=[0.0] * 6,
            current_density_ma_cm2=[0.0] * 6,
            capacity_mah=[0.0] * 6,
            areal_capacity_mah_cm2=[0.0] * 6,
            metadata={
                "z_real_ohm": [2.25, 4.5, 8.0, 14.0, 22.0, 28.5],
                "z_imag_ohm": [0.0, -2.5, -6.5, -9.0, -5.2, 0.0],
                "frequency_hz": [100000, 10000, 1000, 100, 10, 1],
            },
        ),
    )
    at.session_state["custom_analysis_report"] = eis_report
    at.run()
    assert len(at.exception) == 0
    assert len(at.get("plotly_chart")) == 0
    assert not any("2.25 Ω" in m.value for m in at.metric)
    assert not any(b.key == "btn_tab4_tell_commit_single" for b in at.button)
    assert any("ZView" in str(w.value) and "RelaxIS" in str(w.value) for w in at.warning)
    assert any("BO Studio" in str(i.value) for i in at.info)

    # Verify localized unsupported-EIS notice across FR and ZH
    for lang in ("fr", "zh"):
        next(sb for sb in at.sidebar.selectbox if sb.key == "app_language").set_value(lang).run()
        assert len(at.exception) == 0
        assert len(at.get("plotly_chart")) == 0
        assert any("ZView" in str(w.value) and "RelaxIS" in str(w.value) for w in at.warning)
        assert any("R_ct" in str(i.value) for i in at.info)
    next(sb for sb in at.sidebar.selectbox if sb.key == "app_language").set_value("en").run()

    # Auto-Detect upload of an EIS CSV triggers the same unsupported-EIS guard end-to-end
    eis_csv = (
        "freq/Hz,Re(Z)/Ohm,-Im(Z)/Ohm\n"
        "100000,2.25,0.10\n"
        "10000,4.50,2.50\n"
        "1000,8.00,6.50\n"
        "100,14.00,9.00\n"
        "10,22.00,5.20\n"
        "1,28.50,0.40\n"
    ).encode("utf-8")
    at_eis_up = _new_app()
    _goto_tab(at_eis_up, "analysis")
    next(u for u in at_eis_up.file_uploader if u.key == "uploader_step3_cycler_file").upload(
        "auto_detected_eis.csv", eis_csv
    ).run()
    assert len(at_eis_up.exception) == 0
    assert len(at_eis_up.get("plotly_chart")) == 0
    assert not any(b.key == "btn_tab4_tell_commit_single" for b in at_eis_up.button)
    assert any("ZView" in str(w.value) and "auto_detected_eis.csv" in str(w.value) for w in at_eis_up.warning)
    assert any("BO Studio" in str(i.value) for i in at_eis_up.info)

    # 4. Full Cell report + lazy dQ/dV differential capacity expander
    fc_report = ElectrochemicalAnalysisReport(
        sample_id="FC_DQDV_Sample",
        file_source="fc_cycle.csv",
        technique="galvanostatic_full_cell",
        geometry=ElectrodeGeometry(area_cm2=1.0),
        processed_data=NormalizedElectrochemicalData(
            time_s=list(range(60)),
            display_time=[t / 3600.0 for t in range(60)],
            voltage_v=[1.0 + 0.01 * i for i in range(60)],
            current_ma=[1.0] * 60,
            current_density_ma_cm2=[1.0] * 60,
            capacity_mah=[2.0 * i for i in range(60)],
            areal_capacity_mah_cm2=[2.0 * i for i in range(60)],
            cycle_number=[1] * 30 + [2] * 30,
        ),
        full_cell=FullCellAnalysis(
            technique="galvanostatic_full_cell",
            initial_discharge_capacity_mah_g=120.0,
            final_discharge_capacity_mah_g=115.0,
            capacity_retention_percent=95.8,
            average_coulombic_efficiency_percent=99.2,
            total_cycles=2,
            cycle_numbers=[1, 2],
            discharge_capacities_mah_g=[120.0, 115.0],
            coulombic_efficiencies=[99.1, 99.3],
        ),
    )
    at.session_state["custom_analysis_report"] = fc_report
    at.run()
    assert len(at.exception) == 0
    assert any("Retention" in m.label for m in at.metric)
    assert any("dQ/dV" in e.label or "Differential Capacity" in e.label for e in at.expander)
    _open_persistent_expander(at, "tab4_dqdv_exp")
    assert len(at.get("plotly_chart")) >= 2


# ===========================================================================
# 6. Tab 5: Experiment Summary, Lazy Download Center & HTML Dashboard Toolbar
# ===========================================================================

def test_ui_tab5_summary_lazy_downloads_and_adaptive_html_toolbar(tmp_path: Path):
    """
    Verify:
    1. Tab 5 ('Experiment Summary & Export') is hidden in Custom Mode initially and present in Demo Mode.
    2. Tab 5's lazy `tab5_download_center` renders all 13 formal downloads (`.xlsx`, `.docx`, `.txt`,
       `.json`, `.html`) on open, and renders the live preview via modern `st.iframe`.
    3. `ElectrochemicalPlotEngine` renders a non-overlapping HTML flex toolbar (`.plot-toolbar`,
       `.plot-range-btn active`, zero SVG `updatemenus`, adaptive `'0 to Failure (Auto)'` OR
       `'Full Test (Auto)'`, `'Initial 24h'`, and diagnostic banner) strictly inside `tmp_path`.
    """
    from analysis.visualization.plot_engine import ElectrochemicalPlotEngine
    from localization import get_text

    tab_summary_en = get_text("tab_summary", lang="en")
    at = _new_app()
    assert not any(tab_summary_en in t.label for t in at.tabs)

    _enter_demo_tab(at, "run")
    assert any(tab_summary_en in t.label for t in at.tabs)

    _goto_tab(at, "summary")
    assert any("Download Center" in e.label for e in at.expander)
    assert len(at.get("iframe")) >= 1
    _assert_all_dataframes_hide_index(at)

    # Open lazy Tab 5 Download Center and verify all 13 formal download buttons
    _open_persistent_expander(at, "tab5_download_center")
    dl_keys = {b.key for b in at.download_button}
    for key in (
        "tab5_btn_dl_campaign_xlsx",
        "tab5_btn_dl_campaign_docx",
        "tab5_btn_dl_campaign_txt",
        "tab5_btn_dl_campaign_json",
        "tab5_btn_dl_dispensing_xlsx",
        "tab5_btn_dl_dispensing_docx",
        "tab5_btn_dl_dispensing_txt",
        "tab5_btn_dl_dispensing_json",
        "tab5_btn_dl_doe_xlsx",
        "tab5_btn_dl_doe_docx",
        "tab5_btn_dl_doe_txt",
        "tab5_btn_dl_doe_json",
        "tab5_btn_dl_html_dashboard",
    ):
        assert key in dl_keys, f"Missing Tab 5 download button '{key}'"

    # Verify HTML dashboard toolbar in isolated tmp_path (supports adaptive '0 to Failure (Auto)' or 'Full Test (Auto)')
    campaign = at.session_state["campaign_result"]
    assert campaign is not None and campaign.best_candidate is not None
    engine = ElectrochemicalPlotEngine(output_dir=tmp_path / "reports")
    html_content = engine.render_html(campaign.best_candidate.analysis_report)
    assert 'class="plot-toolbar"' in html_content
    assert 'class="plot-range-btn active"' in html_content
    assert '"updatemenus"' not in html_content
    assert ("0 to Failure (Auto)" in html_content) or ("Full Test (Auto)" in html_content)
    assert "Full Test" in html_content
    assert "Initial 24h" in html_content
    assert 'class="plot-diag-banner"' in html_content
    assert "rebuildAllPlotsClean" in html_content
    assert "repairSvgLegendsInDom" in html_content
