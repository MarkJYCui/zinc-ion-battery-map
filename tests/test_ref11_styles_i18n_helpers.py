"""
REF-11 Regression Suite (`CQ1b-04`, `CQ1b-05`, `CQ1b-06`):
- Streamlined `ui/styles.py` (>50% LOC cut, `st.html(CUSTOM_CSS)`, zero dead `[data-theme]`/classes,
  all 19 live `.st-key-*` selectors preserved)
- Externalized & pruned `locales/{en,fr,zh}.json` + lean `localization.py` shim + Tab 3 DoE rationale
  keys + `upload_file_prompt` copy alignment + `ui/i18n.py` cleanup
- Expanded `ui/helpers.py` (`fmt_metric`, `safe_float_or_none`, `escape_with_safe_bold`,
  `is_unspecified_text`, `compute_esol_saturation_bounds`) & narrowed exception handlers.
"""

from __future__ import annotations

import ast
import json
import logging
import re
from pathlib import Path
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.unit

ROOT_DIR = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. CQ1b-04: Streamlined ui/styles.py & st.html(CUSTOM_CSS)
# ---------------------------------------------------------------------------


def test_styles_cut_over_50_percent_preserves_19_live_keys_and_uses_st_html():
    import streamlit as st
    from ui.styles import CUSTOM_CSS, inject_global_styles

    styles_path = ROOT_DIR / "ui" / "styles.py"
    src = styles_path.read_text(encoding="utf-8")
    loc = len(src.splitlines())
    # Baseline was 1,063 LOC; >50% reduction requires <= 531 LOC
    assert loc <= 531, f"Expected >50% LOC reduction (<= 531), got {loc}"
    assert "unsafe_allow_html" not in src
    assert "st.html(CUSTOM_CSS)" in src

    # Dead [data-theme], unused classes, and zero-height iframe rule removed
    assert "[data-theme=" not in CUSTOM_CSS
    for dead in (".badge-red", ".github-icon-svg", ".sidebar-link-card", 'iframe[height="0"]'):
        assert dead not in CUSTOM_CSS, f"Dead CSS selector '{dead}' leaked back into CUSTOM_CSS"

    # All 19 live .st-key-* selectors preserved
    expected_19_keys = {
        "st-key-batch_pdf_gemini_popover",
        "st-key-benchmark_scenario_step3",
        "st-key-btn_clear_uploaded_pdfs",
        "st-key-btn_formulate_t1_",
        "st-key-btn_formulate_t2_",
        "st-key-btn_load_benchmark_step3",
        "st-key-btn_process_batch_pdfs",
        "st-key-btn_tab1_run_campaign",
        "st-key-lit_search_append_checkbox",
        "st-key-lit_search_label_row",
        "st-key-lit_search_limit_select",
        "st-key-lit_search_options_label_row",
        "st-key-lit_search_query_input",
        "st-key-lit_search_sort_select",
        "st-key-lit_search_submit_btn",
        "st-key-online_search_gemini_popover",
        "st-key-tab1_run_action_row",
        "st-key-tab5_btn_dl_",
        "st-key-uploader_step3_cycler_file",
    }
    found_keys = set(re.findall(r"st-key-[A-Za-z0-9_]+", CUSTOM_CSS))
    assert found_keys == expected_19_keys

    # Invalid CSS selector `:is(> ...)` must never appear
    assert ":is(>" not in CUSTOM_CSS.replace(" ", "")

    # Theme-adaptive .tech-file-banner & primary button protection preserved
    assert ".tech-file-banner" in CUSTOM_CSS
    assert "@media (prefers-color-scheme: dark)" in CUSTOM_CSS
    assert 'button[kind="primary"]' in CUSTOM_CSS
    assert "stBaseButton-primary" in CUSTOM_CSS

    # inject_global_styles() delegates directly to st.html(CUSTOM_CSS)
    with patch.object(st, "html") as mock_html:
        inject_global_styles()
        mock_html.assert_called_once_with(CUSTOM_CSS)


# ---------------------------------------------------------------------------
# 2. CQ1b-05: Externalized locales/*.json, Pruned Keys, Tab 3 Rationale & i18n
# ---------------------------------------------------------------------------


def test_locales_json_externalized_pruned_and_shim_lean(caplog):
    import localization

    loc_src = (ROOT_DIR / "localization.py").read_text(encoding="utf-8")
    assert len(loc_src.splitlines()) <= 70, "localization.py should stay a lean JSON-loading shim"

    locales_dir = ROOT_DIR / "locales"
    for lang in ("en", "fr", "zh"):
        p = locales_dir / f"{lang}.json"
        assert p.exists()
        raw = json.loads(p.read_text(encoding="utf-8"))
        assert raw == localization.TRANSLATIONS[lang]

    # Sample of pruned unused-anywhere, legacy test-only, and deduplicated keys must be absent
    pruned_samples = (
        "active_formula_label",
        "al_opt_fastest",
        "badge_step2",
        "btn_dl_template_mpt",
        "dqdv_chart_title",
        "tab3_status_viable",
        "tab3_ledger_empty_notice",
        "demo_campaign_modal_winner_summary",
        "batch_pdf_processing_title",
        "engine_status_gemini_tip",
        "no_additive_found_online",
        "card_source",
        "card_extracted_additive_label",
        "fc_trace_ce",
        "edit_baseline_salt_label",
        "edit_formula_label",
        "card_reported_conc_label",
        "card_baseline_salt_label",
        "chart_cv_x",
    )
    for key in pruned_samples:
        for lang in ("en", "fr", "zh"):
            assert key not in localization.TRANSLATIONS[lang], f"Pruned key '{key}' still present in {lang}"

    # Gendered French unspecified pair must remain distinct
    assert localization.get_text("baseline_salt_unspecified", lang="fr") == "Non spécifié / Non rapporté"
    assert localization.get_text("card_reported_conc_unspecified", lang="fr") == "Non spécifiée / Non rapportée"

    # upload_file_prompt matches _render_upload_popover accepted extensions (.csv/.tsv/.xlsx/.txt/.json/.sdf; no .xls)
    for lang in ("en", "fr", "zh"):
        prompt = localization.get_text("upload_file_prompt", lang=lang)
        for ext in (".csv", ".tsv", ".xlsx", ".txt", ".json", ".sdf"):
            assert ext in prompt, f"Expected '{ext}' in upload_file_prompt ({lang}): {prompt}"
        assert ".xls," not in prompt and ".xls、" not in prompt

    # Narrowed formatting exception handler logs warning on bad format spec/type/key
    with caplog.at_level(logging.WARNING, logger="localization"):
        fallback = localization.get_text("suggested_additive_applied_toast", lang="en", name="Glycine", ceiling="not-a-float")
    assert "{ceiling:.1f}" in fallback
    assert any("Localization formatting failed" in rec.message for rec in caplog.records)


def test_tab3_doe_rationale_keys_trilingual_and_xss_safe():
    import localization
    from ui.helpers import escape_with_safe_bold

    required_keys = (
        "doe_rationale_ref_exploratory",
        "doe_rationale_ref_literature",
        "doe_rationale_anchor_scaled",
        "doe_rationale_anchor_matched",
        "doe_rationale_solubility_na",
        "doe_rationale_solubility_capped",
        "doe_rationale_solubility_uncapped",
        "doe_rationale_salt_window",
    )
    for lang in ("en", "fr", "zh"):
        for k in required_keys:
            assert k in localization.TRANSLATIONS[lang]
            assert "<strong>" not in localization.TRANSLATIONS[lang][k]

        ref_lbl = localization.get_text("doe_rationale_ref_literature", lang=lang)
        scaled_html = escape_with_safe_bold(
            localization.get_text(
                "doe_rationale_anchor_scaled",
                lang=lang,
                shifted_conc="12.5",
                target_elyte="1.0 M Zn(OTf)₂<script>x</script>",
                ref_type=ref_lbl,
                pub_conc="15.0",
                parent_elyte="2 M ZnSO₄",
                scaling_factor="0.83",
            )
        )
        assert "<strong>12.5 mM</strong>" in scaled_html
        assert "<strong>0.83×</strong>" in scaled_html
        assert "<script>" not in scaled_html
        assert "&lt;script&gt;x&lt;/script&gt;" in scaled_html

        na_html = escape_with_safe_bold(
            localization.get_text("doe_rationale_solubility_na", lang=lang, min_conc="1.0", max_conc="25.0")
        )
        assert "N/A" in na_html and "<strong>1.0</strong>" in na_html and "<strong>25.0 mM</strong>" in na_html

        salt_html = escape_with_safe_bold(
            localization.get_text(
                "doe_rationale_salt_window", lang=lang, salt_min="0.5", salt_max="3.0", salt_base="2.0"
            )
        )
        assert "<strong>0.5 M</strong>" in salt_html and "<strong>3.0 M</strong>" in salt_html


def test_ui_i18n_removed_redundant_fg_display_map_and_preserves_format_fg_label():
    import ui
    import ui.i18n as ui_i18n

    assert not hasattr(ui_i18n, "FG_DISPLAY_MAP")
    assert not hasattr(ui, "FG_DISPLAY_MAP")
    assert "FG_DISPLAY_MAP" not in ui.__all__

    for fg in (
        "polyol",
        "amide_urea",
        "thiocarbonyl",
        "quaternary_ammonium",
        "sulfoxide",
        "ether_polyether",
        "carboxylate",
        "general",
    ):
        for lang in ("en", "fr", "zh"):
            lbl = ui_i18n.format_fg_label(fg, lang=lang)
            assert lbl and not lbl.startswith("fg_name_")

    assert ui_i18n.format_fg_label("novel_fluorinated_ester", lang="en") == "Novel Fluorinated Ester"


# ---------------------------------------------------------------------------
# 3. CQ1b-06: Promoted ui/helpers.py Utilities & Narrowed Exception Handlers
# ---------------------------------------------------------------------------


def test_promoted_ui_helpers_reexported_and_edge_cases():
    import ui
    import ui.helpers as helpers

    promoted = (
        "fmt_metric",
        "safe_float_or_none",
        "escape_with_safe_bold",
        "is_unspecified_text",
        "compute_esol_saturation_bounds",
    )
    for name in promoted:
        assert name in ui.__all__
        assert getattr(ui, name) is getattr(helpers, name)

    # safe_float_or_none
    assert helpers.safe_float_or_none(None) is None
    assert helpers.safe_float_or_none(True) is None
    assert helpers.safe_float_or_none(False) is None
    for blank in ("", "   ", "nan", "NaN", "none", "null", "N/A", "-"):
        assert helpers.safe_float_or_none(blank) is None
    assert helpers.safe_float_or_none(float("nan")) is None
    assert helpers.safe_float_or_none(float("inf")) is None
    assert helpers.safe_float_or_none(" 42.5 ") == pytest.approx(42.5)
    assert helpers.safe_float_or_none(0) == pytest.approx(0.0)

    # fmt_metric
    assert helpers.fmt_metric(None) == "N/A"
    assert helpers.fmt_metric(True) == "N/A"
    assert helpers.fmt_metric(float("nan")) == "N/A"
    assert helpers.fmt_metric(float("-inf")) == "N/A"
    assert helpers.fmt_metric("bad") == "N/A"
    assert helpers.fmt_metric(12.345, ".2f", " mV") == "12.35 mV"
    assert helpers.fmt_metric(0.0, ".1f", " h") == "0.0 h"

    # escape_with_safe_bold
    assert helpers.escape_with_safe_bold(None) == ""
    assert (
        helpers.escape_with_safe_bold("Based on **D-Sorbitol** & <img src=x> (**0.91**)")
        == "Based on <strong>D-Sorbitol</strong> &amp; &lt;img src=x&gt; (<strong>0.91</strong>)"
    )
    assert (
        helpers.escape_with_safe_bold("**<script>alert(1)</script>**")
        == "<strong>&lt;script&gt;alert(1)&lt;/script&gt;</strong>"
    )

    # is_unspecified_text
    for val in (None, "", "   ", "Unspecified", "Unspecified / Not reported", "Not reported in abstract"):
        assert helpers.is_unspecified_text(val) is True
    for val in ("2 M ZnSO4", "Zn(OTf)2", "0", "Trehalose"):
        assert helpers.is_unspecified_text(val) is False

    # compute_esol_saturation_bounds
    assert helpers.compute_esol_saturation_bounds(-1.0) == (100.0, 80.0)
    assert helpers.compute_esol_saturation_bounds(0.0) == (1000.0, 800.0)
    assert helpers.compute_esol_saturation_bounds(-1.0, safety_fraction=0.75) == (100.0, 75.0)
    assert helpers.compute_esol_saturation_bounds(-1.0, esol_applicable=False) == (None, None)
    assert helpers.compute_esol_saturation_bounds(None) == (None, None)
    assert helpers.compute_esol_saturation_bounds(float("nan")) == (None, None)
    assert helpers.compute_esol_saturation_bounds(500.0) == (None, None)


def test_zero_broad_except_exception_in_ui_and_localization():
    targets = [
        ROOT_DIR / "localization.py",
        ROOT_DIR / "ui" / "styles.py",
        ROOT_DIR / "ui" / "helpers.py",
        ROOT_DIR / "ui" / "i18n.py",
        ROOT_DIR / "ui" / "components.py",
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except in {path.name}:{node.lineno}"
                if isinstance(node.type, ast.Name):
                    assert node.type.id != "Exception", (
                        f"Broad `except Exception` remains in {path.name}:{node.lineno}"
                    )
