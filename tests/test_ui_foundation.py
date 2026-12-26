"""
Stage 3 Micro-Task T11 Verification Suite:
Streamlit Foundation, Dual Theme Config, Critical CSS Fixes, Localization Parity,
Provenance Detection, Security Helpers, Persistent Expanders, Caching/Hashers,
Native Lazy Tabs, and Unified Demo/Custom Sidebar.
"""

from __future__ import annotations

import logging
import string
import tomllib
import warnings
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT_DIR / "app.py")


# ---------------------------------------------------------------------------
# 1. Theme Configuration & Critical CSS Fixes (A8-05)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_streamlit_dual_theme_config_and_contrast():
    cfg_path = ROOT_DIR / ".streamlit" / "config.toml"
    assert cfg_path.exists(), ".streamlit/config.toml must exist"

    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    theme = cfg["theme"]
    assert theme.get("base") == "light"
    assert "font" in theme and "baseRadius" in theme
    assert "light" in theme and "dark" in theme
    assert "sidebar" in theme["light"] and "sidebar" in theme["dark"]
    # Streamlit 1.68 forbids `base` inside nested [theme.light] / [theme.dark]
    assert "base" not in theme["light"]
    assert "base" not in theme["dark"]

    def _lum(hex_c: str) -> float:
        r, g, b = [int(hex_c[i : i + 2], 16) / 255.0 for i in (1, 3, 5)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    def _contrast(c1: str, c2: str) -> float:
        l1, l2 = sorted([_lum(c1), _lum(c2)], reverse=True)
        return (l1 + 0.05) / (l2 + 0.05)

    for mode in ("light", "dark"):
        sec = theme[mode]
        for key in ("primaryColor", "backgroundColor", "secondaryBackgroundColor", "textColor"):
            assert key in sec, f"Missing {key} in [theme.{mode}]"
        # White button labels on primaryColor must meet WCAG AA (>= 4.5:1)
        assert _contrast("#FFFFFF", sec["primaryColor"]) >= 4.5
        # Body text on primary & secondary surfaces must meet WCAG AA (>= 4.5:1)
        assert _contrast(sec["textColor"], sec["backgroundColor"]) >= 4.5
        assert _contrast(sec["textColor"], sec["secondaryBackgroundColor"]) >= 4.5


@pytest.mark.unit
def test_styles_pruned_and_primary_button_protected():
    styles_src = (ROOT_DIR / "ui" / "styles.py").read_text(encoding="utf-8")
    from ui.styles import CUSTOM_CSS

    # Permanent 400 ms polling probe and components.v1.html must be removed
    assert "setInterval(syncThemeAttribute" not in styles_src
    assert "st.components.v1.html" not in styles_src

    # Dead st-key-* rules must be pruned
    for dead_key in (
        "btn_load_sample_step3_demo",
        "step3_btn_dl_mpt_template",
        "step3_btn_dl_landt_csv_template",
        "step3_btn_dl_arbin_xlsx_template",
        "btn_sync_tier1_active_tab",
        "btn_sync_tier2_active_tab",
    ):
        assert dead_key not in CUSTOM_CSS, f"Dead CSS selector '{dead_key}' still in CUSTOM_CSS"

    # Inject CSS via st.html() rather than legacy st.markdown(..., unsafe_allow_html=True)
    assert "st.html(CUSTOM_CSS)" in styles_src
    assert "unsafe_allow_html" not in styles_src

    # Dead [data-theme] overrides, unused classes, and zero-height iframe rule must be pruned
    assert "[data-theme=" not in CUSTOM_CSS
    for dead_rule in (".badge-red", ".github-icon-svg", ".sidebar-link-card", 'iframe[height="0"]'):
        assert dead_rule not in CUSTOM_CSS, f"Dead CSS rule '{dead_rule}' still in CUSTOM_CSS"

    # Primary buttons must preserve crisp white label text across Light & Dark themes
    assert 'button[kind="primary"]' in CUSTOM_CSS
    assert "stBaseButton-primary" in CUSTOM_CSS
    assert "color: #ffffff !important" in CUSTOM_CSS


# ---------------------------------------------------------------------------
# 2. Localization Parity, Copy Fixes & Provenance (A6-09, A8-04)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_localization_100_percent_trilingual_parity_and_copy_fixes(caplog):
    import json
    import localization

    locales_dir = ROOT_DIR / "locales"
    for lang in ("en", "fr", "zh"):
        locale_file = locales_dir / f"{lang}.json"
        assert locale_file.exists(), f"Missing locale catalog: {locale_file}"

        def _reject_duplicate_keys(pairs, _lang=lang):
            seen: dict[str, str] = {}
            for k, v in pairs:
                assert k not in seen, f"Duplicate key '{k}' in locales/{_lang}.json"
                seen[k] = v
            return seen

        json.loads(locale_file.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)

    T = localization.TRANSLATIONS
    assert set(T.keys()) == {"en", "fr", "zh"}
    assert set(T["en"]) == set(T["fr"]) == set(T["zh"])

    formatter = string.Formatter()

    def _placeholders(text: str):
        return sorted({fname for _, fname, _, _ in formatter.parse(text) if fname is not None})

    for key in T["en"]:
        p_en = _placeholders(T["en"][key])
        p_fr = _placeholders(T["fr"][key])
        p_zh = _placeholders(T["zh"][key])
        assert p_en == p_fr == p_zh, f"Placeholder mismatch on '{key}': {p_en} vs {p_fr} vs {p_zh}"

    # Verify A6-09 copy fixes across all 3 languages
    for lang in ("en", "fr", "zh"):
        assert "10.3390/batteries10030097" in T[lang]["btn_load_sample_pdf_help"]
        assert "TEABr" not in T[lang]["btn_load_sample_pdf"]
        assert "gemini-3.5-flash-lite" not in T[lang]["gemini_model_custom_placeholder"]
        assert "gemini-2.5-flash" not in T[lang]["gemini_model_custom_placeholder"]
        for preset_key in (
            "gemini_model_35_flash_lite",
            "gemini_model_31_flash_lite",
            "gemini_model_helium",
            "gemini_model_4_neon",
            "gemini_model_4_carbon",
            "gemini_model_custom_option",
        ):
            assert T[lang][preset_key].strip()
        for removed_key in ("gemini_model_38_flash", "gemini_model_31_pro", "gemini_model_4_argon"):
            assert removed_key not in T[lang]
        assert "10.3390/batteries10030097" in T[lang]["demo_campaign_modal_steps"]
        # Key new BO UX keys must exist and be non-empty
        for bo_key in (
            "doe_sobol",
            "doe_bayesian",
            "al_opt_exploration",
            "bo_batch_size",
            "bo_enforce_stock_balance",
            "bo_enforce_min_pipette",
            "bo_objective_profile",
            "tab1_bo_diagnostics_title",
            "tab3_ledger_title",
            "tab3_btn_suggest_next_batch",
            "tab4_tell_panel_title",
            "tab4_tell_censor_toggle",
            "tab_summary_custom",
        ):
            assert T[lang][bo_key].strip()

    # Verify get_text() logs format errors instead of silently swallowing them
    with caplog.at_level(logging.WARNING, logger="localization"):
        res = localization.get_text("results_count_found", lang="en", wrong_kwarg=5)
    assert "{count}" in res
    assert any("Localization formatting failed" in rec.message for rec in caplog.records)


@pytest.mark.unit
def test_candidate_provenance_prefers_explicit_field_and_avoids_substring_misclassification():
    from models import CandidateMolecule
    from ui.i18n import get_candidate_provenance

    base = dict(
        name="Sodium citrate",
        smiles="O=C(O)CC(O)(CC(=O)O)C(=O)O",
        similarity_score=1.0,
        molecular_weight=192.12,
        logp=-1.7,
        logs=0.5,
        tpsa=132.13,
        hbd=4,
        hba=7,
        rotatable_bonds=5,
    )

    # 1. Explicit `provenance` field overrides misleading metric/rationale text
    cand_explicit = CandidateMolecule(
        **base,
        similarity_metric="User Uploaded Additive",
        rationale="Mentioned upload and online search.",
        provenance="batch_pdf",
    )
    assert get_candidate_provenance(cand_explicit, lang="en")[0] == "batch_pdf"

    # 2. A8-04 regression: Batch PDF candidate whose rationale mentions "user uploaded PDF"
    # must NOT be misclassified as "uploaded"
    cand_pdf_tricky = CandidateMolecule(
        **base,
        similarity_metric="Batch PDF Ingestion",
        rationale="Extracted from user uploaded PDF paper: batteries.pdf",
    )
    assert get_candidate_provenance(cand_pdf_tricky, lang="en")[0] == "batch_pdf"

    # 3. Standard fallback cases still work cleanly
    cand_up = CandidateMolecule(
        **base,
        similarity_metric="User Uploaded Additive",
        rationale="User uploaded additive.",
    )
    assert get_candidate_provenance(cand_up, lang="en")[0] == "uploaded"

    cand_online = CandidateMolecule(
        **base,
        similarity_metric="Direct Literature Extraction",
        rationale="Extracted from literature paper: Batteries 2024",
    )
    assert get_candidate_provenance(cand_online, lang="en")[0] == "online_mined"

    cand_curated = CandidateMolecule(
        **base,
        similarity_metric="Tanimoto (Morgan)",
        rationale="Curated ZIB scaffold.",
    )
    assert get_candidate_provenance(cand_curated, lang="en")[0] == "curated"


# ---------------------------------------------------------------------------
# 3. Security Helpers, Persistent Expander & Caching/Hashers (A7-01, A7-06, A7-07)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_escape_html_and_strict_doi_validator():
    from ui.helpers import escape_html, validate_doi, build_safe_doi_url

    assert escape_html(None) == ""
    assert escape_html('<img src=x onerror="alert(1)">') == "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;"
    assert escape_html("A & B 'test'") == "A &amp; B &#x27;test&#x27;"

    assert validate_doi("10.3390/batteries10030097") == "10.3390/batteries10030097"
    assert validate_doi("https://doi.org/10.3390/batteries10030097") == "10.3390/batteries10030097"
    assert validate_doi("doi: 10.1038/s41560-024-01234-5") == "10.1038/s41560-024-01234-5"
    assert build_safe_doi_url("10.3390/batteries10030097") == "https://doi.org/10.3390/batteries10030097"

    for malicious in (
        "",
        None,
        "javascript:alert(1)",
        '10.3390/foo" onmouseover="alert(1)',
        "10.3390/foo<script>alert(1)</script>",
        "10.3390/foo bar",
        "10.3390/foo\nbar",
        "not-a-doi",
    ):
        assert validate_doi(malicious) is None
        assert build_safe_doi_url(malicious) is None


@pytest.mark.ui
def test_persistent_expander_survives_language_change_and_tab_remount():
    from streamlit.testing.v1 import AppTest

    snippet = """
import streamlit as st
from ui.helpers import persistent_expander

lang = st.session_state.get("lang", "en")
labels = ["Tab A" if lang == "en" else "Onglet A", "Tab B" if lang == "en" else "Onglet B"]
if st.session_state.get("active_tab") not in labels:
    cur = st.session_state.get("_tid", "a")
    st.session_state["active_tab"] = labels[0] if cur == "a" else labels[1]
t_a, t_b = st.tabs(labels, key="active_tab", on_change="rerun")
st.session_state["_tid"] = "a" if t_a.open else "b"

if t_a.open:
    with t_a:
        exp = persistent_expander("Details EN" if lang == "en" else "Détails FR", "exp_a", default_expanded=False)
        exp_open_def = persistent_expander("Guide EN" if lang == "en" else "Guide FR", "exp_g", default_expanded=True)
        st.write(f"a={exp.open}|g={exp_open_def.open}")
if t_b.open:
    with t_b:
        st.write("ON_B")
"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        at = AppTest.from_string(snippet).run()
        assert not at.exception
        assert any("a=False|g=True" in m.value for m in at.markdown)

        # Open exp_a and close exp_g
        at.session_state["exp_a"] = True
        at.session_state["_expander_open_states"]["exp_a"] = True
        at.session_state["exp_g"] = False
        at.session_state["_expander_open_states"]["exp_g"] = False
        at.run()
        assert any("a=True|g=False" in m.value for m in at.markdown)

        # Language change mutates labels -> state must survive!
        at.session_state["lang"] = "fr"
        at.run()
        assert any("a=True|g=False" in m.value for m in at.markdown)

        # Switch to Tab B (unmounts both expanders) then back to Tab A -> state must survive!
        at.session_state["active_tab"] = "Onglet B"
        at.run()
        assert any("ON_B" in m.value for m in at.markdown)

        at.session_state["active_tab"] = "Onglet A"
        at.run()
        assert any("a=True|g=False" in m.value for m in at.markdown)

        st_warns = [str(w.message) for w in caught if "default value" in str(w.message).lower()]
        assert not st_warns, f"Unexpected Streamlit warnings: {st_warns}"


@pytest.mark.unit
def test_app_core_no_importlib_reload_and_inmemory_html_cache():
    from ui.state.caches import _hash_analysis_report

    app_src = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    caches_src = (ROOT_DIR / "ui" / "state" / "caches.py").read_text(encoding="utf-8")
    for src in (app_src, caches_src):
        assert "importlib.reload" not in src
        assert 'plot_engine = ElectrochemicalPlotEngine(output_dir="./reports")' not in src
    assert "plot_engine.render_html(report)" in caches_src

    # Verify render_html writes ZERO files to ./reports/
    reports_dir = ROOT_DIR / "reports"
    pre_existing = set(reports_dir.glob("*")) if reports_dir.exists() else set()

    from analysis.visualization.plot_engine import ElectrochemicalPlotEngine
    from models import (
        ElectrochemicalAnalysisReport,
        ElectrochemicalTechnique,
        ElectrodeGeometry,
        LSVAnalysis,
        NormalizedElectrochemicalData,
    )

    rep1 = ElectrochemicalAnalysisReport(
        sample_id="LSV_A",
        file_source="lsv_a.mpt",
        technique=ElectrochemicalTechnique.LSV,
        geometry=ElectrodeGeometry(area_cm2=1.13),
        processed_data=NormalizedElectrochemicalData(
            time_s=[0.0, 10.0],
            display_time=[0.0, 10.0],
            voltage_v=[-0.3, 0.2],
            current_ma=[-1.5, 0.5],
            current_density_ma_cm2=[-1.33, 0.44],
            metadata={"scan_rate_mv_s": 1.0},
        ),
        lsv=LSVAnalysis(electrochemical_stability_window_v=2.2, corrosion_current_jcorr_ma_cm2=0.08),
    )
    rep2 = rep1.model_copy(
        update={
            "processed_data": rep1.processed_data.model_copy(
                update={"metadata": {"scan_rate_mv_s": 5.0}}
            ),
            "lsv": LSVAnalysis(electrochemical_stability_window_v=2.6, corrosion_current_jcorr_ma_cm2=0.03),
        }
    )
    html_out = ElectrochemicalPlotEngine().render_html(rep1)
    assert "<html" in html_out.lower()
    post_existing = set(reports_dir.glob("*")) if reports_dir.exists() else set()
    assert post_existing == pre_existing, "In-memory render_html must not leak files to ./reports/"

    # Verify _hash_analysis_report distinguishes technique metadata & sub-model differences
    h1 = _hash_analysis_report(rep1)
    h2 = _hash_analysis_report(rep2)
    assert isinstance(hash(h1), int) and isinstance(hash(h2), int)
    assert h1 != h2, "_hash_analysis_report must distinguish technique metadata/model changes"


# ---------------------------------------------------------------------------
# 4. Unified Sidebar, Native Tabs & Zero-Leak AppTest Smoke Check (A7-05, A7-06)
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_unified_sidebar_native_tabs_and_zero_disk_leaks():
    from streamlit.testing.v1 import AppTest

    reports_dir = ROOT_DIR / "reports"
    campaign_dir = ROOT_DIR / "campaign_results"
    pre_reports = set(reports_dir.rglob("*")) if reports_dir.exists() else set()
    pre_campaigns = set(campaign_dir.rglob("*")) if campaign_dir.exists() else set()

    at = AppTest.from_file(APP_PATH, default_timeout=35.0)
    at.run()
    assert not at.exception, f"Initial Custom Mode boot raised: {at.exception}"

    # 1. Verify Custom Mode exposes unified BO & hardware controls (and hides Demo-only controls)
    assert at.session_state["app_operating_mode"] == "custom"
    assert at.session_state["num_doe_samples"] == 3
    assert at.session_state["doe_method"] == "lhs"
    assert at.session_state["al_strategy_code"] == "balanced"
    assert at.session_state["bo_enforce_stock_balance"] is True
    assert at.session_state["bo_enforce_min_pipette"] is True
    assert at.session_state["bo_objective_profile"] == "Zn||Zn"
    assert at.session_state["rack_format"] == "24-vial rack"
    assert at.session_state["total_vol_ul"] == pytest.approx(2000.0)

    sb_keys = {w.key for w in at.sidebar.selectbox} | {w.key for w in at.sidebar.slider} | {w.key for w in at.sidebar.toggle} | {w.key for w in at.sidebar.number_input}
    for expected_key in (
        "sidebar_target_salt_select",
        "bo_objective_profile",
        "doe_method",
        "num_doe_samples",
        "bo_batch_size",
        "al_strategy_code",
        "rack_format",
        "total_vol_ul",
        "bo_enforce_stock_balance",
        "bo_enforce_min_pipette",
    ):
        assert expected_key in sb_keys, f"Missing unified sidebar widget key: {expected_key}"
    # Demo-only controls must stay scoped to Demo Mode
    assert "closed_loop_iterations" not in sb_keys
    assert "bo_oracle_seed" not in sb_keys

    # Verify doe_method options include all 4 samplers, al_strategy all 3 BO policies, and all 5 objective profiles
    doe_sb = next(w for w in at.sidebar.selectbox if w.key == "doe_method")
    assert len(doe_sb.options) == 4
    assert any("Sobol" in opt for opt in doe_sb.options)
    assert any("Bayesian" in opt for opt in doe_sb.options)
    at.sidebar.selectbox(key="doe_method").set_value("bayesian").run()
    assert not at.exception and at.session_state["doe_method"] == "bayesian"
    at.sidebar.selectbox(key="doe_method").set_value("sobol").run()
    assert not at.exception and at.session_state["doe_method"] == "sobol"

    al_sb = next(w for w in at.sidebar.selectbox if w.key == "al_strategy_code")
    assert len(al_sb.options) == 3
    at.sidebar.selectbox(key="al_strategy_code").set_value("exploration").run()
    assert not at.exception and at.session_state["al_strategy_code"] == "exploration"
    at.sidebar.selectbox(key="al_strategy_code").set_value("refine").run()
    assert not at.exception and at.session_state["al_strategy_code"] == "refine"

    obj_sb = next(w for w in at.sidebar.selectbox if w.key == "bo_objective_profile")
    assert len(obj_sb.options) == 5
    at.sidebar.selectbox(key="bo_objective_profile").set_value("EIS").run()
    assert not at.exception and at.session_state["bo_objective_profile"] == "EIS"

    # 2. Verify rack_format -> total_vol_ul auto-sync callback (A7-05 #2)
    at.sidebar.selectbox(key="rack_format").set_value("96-well plate").run()
    assert not at.exception
    assert at.session_state["total_vol_ul"] == pytest.approx(200.0)

    at.sidebar.selectbox(key="rack_format").set_value("24-vial rack").run()
    assert not at.exception
    assert at.session_state["total_vol_ul"] == pytest.approx(2000.0)

    # 3. Verify native programmatic tab switch to Tab 3 Formulation (zero JS!)
    at.session_state["trigger_switch_to_formulation_tab"] = True
    at.run()
    assert not at.exception
    assert at.session_state["_active_tab_id"] == "formulation"

    # 4. Verify language switch preserves logical active tab ('formulation')
    at.sidebar.selectbox(key="app_language").set_value("fr").run()
    assert not at.exception
    assert at.session_state["_active_tab_id"] == "formulation"
    at.sidebar.selectbox(key="app_language").set_value("en").run()
    assert not at.exception
    assert at.session_state["_active_tab_id"] == "formulation"

    # 5. Verify Sidebar target salt <-> Tab 3 target salt bidirectional sync (A7-05 #1)
    at.sidebar.selectbox(key="sidebar_target_salt_select").set_value("ZnCl2").run()
    assert not at.exception
    assert at.session_state["selected_target_salt"] == "ZnCl2"
    assert at.session_state["step2_target_electrolyte_select"] == "ZnCl2"

    at.sidebar.selectbox(key="sidebar_target_salt_select").set_value("ZnSO4").run()
    assert not at.exception
    assert at.session_state["selected_target_salt"] == "ZnSO4"
    assert at.session_state["step2_target_electrolyte_select"] == "ZnSO4"

    # 6. Verify Demo Mode sidebar exposes Demo-only controls & Demo->Custom does not leak plans
    # Keep active tab on 'discovery' so Tab 1's T12 demo-preload isn't triggered during this smoke check
    at.session_state["_pending_active_tab_id"] = "discovery"
    at.sidebar.radio(key="app_operating_mode").set_value("demo").run()
    assert not at.exception
    demo_sb_keys = {w.key for w in at.sidebar.slider} | {w.key for w in at.sidebar.number_input}
    assert "closed_loop_iterations" in demo_sb_keys
    assert "bo_oracle_seed" in demo_sb_keys

    # Simulate a Demo formulation plan and switch back to Custom Mode -> must NOT leak!
    at.session_state["extracted_formulation_plan"] = "DEMO_SENTINEL_PLAN"
    at.sidebar.radio(key="app_operating_mode").set_value("custom").run()
    assert not at.exception
    assert at.session_state["extracted_formulation_plan"] is None
    assert at.session_state["demo_formulation_plan"] == "DEMO_SENTINEL_PLAN"

    # 7. Confirm zero files leaked to ./reports/ or ./campaign_results/
    post_reports = set(reports_dir.rglob("*")) if reports_dir.exists() else set()
    post_campaigns = set(campaign_dir.rglob("*")) if campaign_dir.exists() else set()
    assert post_reports == pre_reports, f"Leaked files in ./reports/: {post_reports - pre_reports}"
    assert post_campaigns == pre_campaigns, f"Leaked files in ./campaign_results/: {post_campaigns - pre_campaigns}"
