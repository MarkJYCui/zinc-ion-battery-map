"""
Global CSS styling and theme-adaptive layout rules for the ZIB MAP Streamlit Dashboard.

Base palette, light/dark colors, and typography are governed natively by `.streamlit/config.toml`.
This module injects only high-contrast inheritance, custom card/badge components, and targeted
`.st-key-*` layout alignments via Streamlit 1.68 `st.html()`.
"""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS: str = """
<style>
    /* Universal High-Contrast Inheritance & Primary Button Contrast Protection */
    .stApp :is(
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *, small,
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
        [data-testid="stMetricValue"], [data-testid="stMetricValue"] *,
        label[data-testid="stWidgetLabel"], label[data-testid="stWidgetLabel"] *,
        [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
        [data-testid="stExpander"] summary, [data-testid="stExpander"] summary *,
        [data-testid="stFileUploaderDropzoneInstructions"] *,
        [data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] span,
        [data-baseweb="tab"]:not([aria-selected="true"]) *,
        .tech-file-banner .banner-text, .tech-file-banner .banner-sep
    ) {
        color: inherit !important;
        opacity: 1 !important;
    }

    .stApp :is(
        button[kind="primary"], button[kind="primary"] *,
        button[kind="primary"] [data-testid="stMarkdownContainer"] p,
        button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primary"] *,
        button[data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"] p
    ) {
        color: #ffffff !important;
        opacity: 1 !important;
    }

    /* Step 3 Tech File Info Banner (Theme-Adaptive Light & Dark Mode) */
    .tech-file-banner {
        background: rgba(2, 132, 199, 0.08);
        border: 1px solid rgba(2, 132, 199, 0.25);
        border-left: 5px solid #0284c7;
        padding: 11px 16px;
        border-radius: 6px;
        margin-bottom: 16px;
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        align-items: center;
        font-size: 0.92rem;
        color: inherit !important;
    }
    .tech-file-banner .banner-code {
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.86rem;
        background: rgba(2, 132, 199, 0.12);
        color: inherit !important;
        opacity: 1 !important;
    }
    .tech-file-banner .banner-metric { color: #0284c7; font-weight: 700; }
    @media (prefers-color-scheme: dark) {
        .tech-file-banner { background: rgba(2, 132, 199, 0.16); border-color: rgba(56, 189, 248, 0.35); }
        .tech-file-banner .banner-code { background: rgba(56, 189, 248, 0.2); }
        .tech-file-banner .banner-metric { color: #38bdf8; }
    }

    /* Step 3 Cycler File Uploader Compact 42px Layout */
    .st-key-uploader_step3_cycler_file [data-testid="stFileUploaderDropzone"] {
        min-height: 42px !important;
        height: auto !important;
        padding: 4px 12px !important;
        box-sizing: border-box !important;
        display: flex !important;
        flex-direction: row !important;
        align-items: center !important;
        justify-content: space-between !important;
        gap: 8px !important;
        overflow: hidden !important;
    }
    .st-key-uploader_step3_cycler_file [data-testid="stFileUploaderDropzone"] button {
        min-height: 32px !important;
        height: 32px !important;
        padding: 2px 10px !important;
        font-size: 0.85rem !important;
        line-height: 1.1 !important;
    }
    .st-key-uploader_step3_cycler_file [data-testid="stFileUploaderDropzoneInstructions"] {
        display: flex !important;
        flex-direction: row !important;
        align-items: center !important;
        gap: 6px !important;
        font-size: 0.82rem !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }

    /* BaseWeb Select & Popover: Full Text Wrapping Without Ellipsis */
    div[data-baseweb="select"] { width: 100% !important; }
    div[data-baseweb="select"] > div {
        min-height: 38px !important;
        height: auto !important;
        max-height: none !important;
        padding-top: 3px !important;
        padding-bottom: 3px !important;
    }
    div[data-baseweb="select"] > div > div {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        flex-wrap: wrap !important;
    }
    div[data-baseweb="select"] :is(span, div),
    :is(div[data-baseweb="popover"], ul[data-testid="stSelectboxVirtualDropdown"]) li[role="option"] * {
        white-space: normal !important;
        text-overflow: clip !important;
        overflow: visible !important;
        word-break: break-word !important;
        overflow-wrap: anywhere !important;
        line-height: 1.35 !important;
    }
    div[data-baseweb="popover"] { max-width: 95vw !important; width: max-content !important; min-width: 240px !important; }
    div[data-baseweb="popover"] > div,
    div[data-baseweb="popover"] :is([data-baseweb="menu"], ul[role="listbox"]),
    ul[data-testid="stSelectboxVirtualDropdown"] {
        max-height: 360px !important;
        max-width: min(92vw, 540px) !important;
        width: 100% !important;
    }
    :is(div[data-baseweb="popover"], ul[data-testid="stSelectboxVirtualDropdown"]) li[role="option"] {
        white-space: normal !important;
        word-break: break-word !important;
        overflow-wrap: anywhere !important;
        height: auto !important;
        min-height: 38px !important;
        padding: 8px 12px !important;
        line-height: 1.35 !important;
        align-items: flex-start !important;
    }

    /* Adaptive Metric Cards, Hero Typography & Badges */
    .metric-card, .metric-card-hero, .callout-box, .stage1-card, .stage2-card, .tech-pill {
        background: rgba(128, 128, 128, 0.08) !important;
        color: inherit !important;
    }
    .metric-card {
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 14px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.03);
    }
    .metric-card-hero {
        border: 1.5px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 22px 26px;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06);
    }
    .hero-card-title { margin: 0; color: inherit !important; font-weight: 700; font-size: 1.35rem; }
    .hero-card-subtitle { font-size: 0.88rem; color: inherit !important; margin-top: 4px; }
    .hero-stat-label { font-size: 0.85rem; color: inherit !important; font-weight: 700; letter-spacing: 0.4px; }
    .hero-stat-sub { font-size: 0.80rem; color: inherit !important; margin-top: 2px; }
    .hero-stat-val-teal, .hero-stat-val-blue, .hero-stat-val-green, .hero-stat-val-amber { font-size: 1.5rem; font-weight: 700; }
    .hero-stat-val-teal { color: #00A896 !important; }
    .hero-stat-val-blue { color: #1E90FF !important; }
    .hero-stat-val-green { color: #10B981 !important; }
    .hero-stat-val-amber { color: #F59E0B !important; }

    .badge-tag {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 14px;
        font-size: 0.80rem;
        font-weight: 600;
        margin: 0 6px 4px 0;
        color: inherit !important;
        white-space: nowrap !important;
        flex-shrink: 0 !important;
    }
    .badge-teal { background-color: rgba(0, 168, 150, 0.18) !important; color: #00A896 !important; border: 1px solid rgba(0, 168, 150, 0.45) !important; }
    .badge-blue { background-color: rgba(30, 144, 255, 0.18) !important; color: #1E90FF !important; border: 1px solid rgba(30, 144, 255, 0.45) !important; }
    .badge-amber { background-color: rgba(245, 158, 11, 0.18) !important; color: #D97706 !important; border: 1px solid rgba(245, 158, 11, 0.45) !important; }
    .badge-green { background-color: rgba(16, 185, 129, 0.18) !important; color: #059669 !important; border: 1px solid rgba(16, 185, 129, 0.45) !important; }
    .badge-gold { background-color: rgba(245, 158, 11, 0.18) !important; color: #D97706 !important; border: 1px solid rgba(245, 158, 11, 0.5) !important; font-weight: 700; }
    .badge-purple { background-color: rgba(139, 92, 246, 0.18) !important; color: #7C3AED !important; border: 1px solid rgba(139, 92, 246, 0.45) !important; }

    /* Titles, Paper Cards, Callouts & Stage Cards */
    .hero-sub { font-size: 1.05rem; color: inherit !important; margin: -10px 0 18px 0; }
    .section-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: inherit !important;
        border-bottom: 2px solid rgba(128, 128, 128, 0.25);
        padding-bottom: 6px;
        margin: 18px 0 14px 0;
    }
    .literature-paper-card {
        background: rgba(128, 128, 128, 0.07) !important;
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 14px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        color: inherit !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .literature-paper-card:hover { border-color: rgba(0, 168, 150, 0.45); box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08); }
    .paper-card-title { font-size: 1.12rem; font-weight: 700; line-height: 1.4; margin-bottom: 6px; color: inherit !important; }
    .paper-card-meta { font-size: 0.88rem; color: inherit !important; margin-bottom: 8px; line-height: 1.5; }
    .paper-abstract-box, .paper-analysis-box {
        border-radius: 8px;
        color: inherit !important;
    }
    .paper-abstract-box {
        font-size: 0.90rem;
        line-height: 1.55;
        padding: 12px 14px;
        background: rgba(128, 128, 128, 0.05);
        border: 1px solid rgba(128, 128, 128, 0.16);
        margin: 6px 0 12px 0;
    }
    .paper-analysis-box {
        font-size: 0.88rem;
        line-height: 1.5;
        padding: 14px 18px;
        background: rgba(0, 168, 150, 0.06);
        border: 1px solid rgba(0, 168, 150, 0.3);
        margin: 10px 0 14px 0;
    }
    .callout-box {
        border: 1px solid rgba(128, 128, 128, 0.15);
        border-left: 4px solid currentColor;
        padding: 12px 18px;
        border-radius: 6px;
        margin: 10px 0 16px 0;
        font-size: 0.95rem;
        line-height: 1.5;
    }
    .callout-box :is(strong, b) { color: inherit !important; font-weight: 700; }
    .callout-box em { color: inherit !important; }
    .stage1-card, .stage2-card { border-left: 5px solid currentColor; border-radius: 8px; padding: 14px 18px; }
    .stage1-title, .stage2-title { margin-top: 0; color: inherit !important; font-weight: 700; }
    .stage-desc { font-size: 0.85rem; color: inherit !important; }

    /* Sidebar Logo, Credits & Tech Stack Pills */
    .sidebar-logo-container { width: 100%; margin-bottom: 12px; color: inherit !important; }
    .sidebar-logo-container svg { width: 100%; height: auto; display: block; color: inherit !important; }
    .sidebar-logo-container :is(text, tspan, .logo-title-zib, .logo-title-map, .logo-badge-txt, .logo-sub-txt) {
        fill: currentColor !important;
        color: inherit !important;
    }
    .sidebar-section-title { font-size: 0.96rem; font-weight: 700; margin: 18px 0 8px 0; color: inherit !important; letter-spacing: 0.2px; }
    .sidebar-credits-box {
        background: rgba(128, 128, 128, 0.06) !important;
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 8px;
        padding: 12px 14px;
        font-size: 0.86rem;
        margin-bottom: 12px;
        color: inherit !important;
    }
    .sidebar-credits-box :is(strong, div) { color: inherit !important; }
    .tech-icon-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; margin-top: 8px; }
    .tech-pill {
        display: flex;
        align-items: center;
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 5px 8px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* Step 1: Batch PDF & Online Search Action Rows (13" & 31" Screen Alignment) */
    :is(
        .st-key-btn_process_batch_pdfs, .st-key-btn_clear_uploaded_pdfs,
        .st-key-batch_pdf_gemini_popover, .st-key-online_search_gemini_popover,
        .st-key-lit_search_submit_btn,
        div[data-testid="stColumn"]:has(.st-key-online_search_gemini_popover),
        div[data-testid="stColumn"]:has(.st-key-lit_search_submit_btn)
    ) :is(button, [data-testid="stPopoverButton"]) {
        height: auto !important;
        min-height: 48px !important;
        max-height: none !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        line-height: 1.2 !important;
        padding: 4px 10px !important;
        box-sizing: border-box !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    :is(.st-key-online_search_gemini_popover, .st-key-batch_pdf_gemini_popover) [data-testid="stPopover"] {
        height: auto !important;
        min-height: 48px !important;
        max-height: none !important;
    }
    :is(
        .st-key-btn_process_batch_pdfs, .st-key-btn_clear_uploaded_pdfs,
        .st-key-batch_pdf_gemini_popover, .st-key-online_search_gemini_popover,
        .st-key-lit_search_submit_btn
    ) :is(button div[data-testid="stMarkdownContainer"], button p, [data-testid="stPopoverButton"] div) {
        margin: 0 !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
        line-height: 1.2 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    div:is(
        .st-key-batch_pdf_gemini_popover, .st-key-online_search_gemini_popover,
        .st-key-lit_search_submit_btn, .st-key-btn_process_batch_pdfs, .st-key-btn_clear_uploaded_pdfs
    ) {
        display: flex !important;
        align-items: center !important;
        width: 100% !important;
    }

    /* Step 1 Online Search: Equal 48px Height, Overflow Protection & Label Row Alignment */
    .st-key-lit_search_query_input :is(div[data-baseweb="input"], div[data-baseweb="base-input"], input) {
        height: 48px !important;
        min-height: 48px !important;
        max-height: 48px !important;
        box-sizing: border-box !important;
    }
    .st-key-lit_search_query_input input { line-height: 48px !important; }
    :is(.st-key-lit_search_sort_select, .st-key-lit_search_limit_select) :is(div[data-baseweb="select"], div[data-baseweb="select"] > div) {
        min-height: 48px !important;
        height: auto !important;
        max-height: none !important;
        display: flex !important;
        align-items: center !important;
        box-sizing: border-box !important;
    }
    :is(.st-key-lit_search_sort_select, .st-key-lit_search_limit_select) div[data-baseweb="select"] span {
        font-size: 0.88rem !important;
        line-height: 1.25 !important;
    }
    div[data-testid="stColumn"]:has(
        .st-key-lit_search_query_input, .st-key-lit_search_sort_select,
        .st-key-lit_search_limit_select, .st-key-online_search_gemini_popover, .st-key-lit_search_submit_btn
    ) { min-width: 0 !important; }

    .st-key-lit_search_label_row { margin-bottom: -10px !important; }
    .st-key-lit_search_options_label_row { margin-top: 6px !important; margin-bottom: -10px !important; }
    :is(.st-key-lit_search_label_row, .st-key-lit_search_options_label_row) div[data-testid="stColumn"] {
        min-width: 0 !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
        min-height: 24px !important;
        height: auto !important;
    }
    :is(.st-key-lit_search_label_row, .st-key-lit_search_options_label_row) .lit-search-label,
    .st-key-lit_search_label_row :is(
        .st-key-lit_search_append_checkbox,
        .st-key-lit_search_append_checkbox div[data-testid="stCheckbox"],
        div[data-testid="stCheckbox"],
        .st-key-lit_search_append_checkbox label,
        .st-key-lit_search_append_checkbox label[data-testid="stWidgetLabel"],
        .st-key-lit_search_append_checkbox label div[data-testid="stMarkdownContainer"],
        .st-key-lit_search_append_checkbox label p
    ) {
        min-height: 24px !important;
        height: auto !important;
        margin: 0 !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
    }
    :is(.st-key-lit_search_label_row, .st-key-lit_search_options_label_row) .lit-search-label,
    .st-key-lit_search_label_row .st-key-lit_search_append_checkbox label :is(div[data-testid="stMarkdownContainer"], p) {
        font-size: 0.86rem !important;
        font-weight: 600 !important;
        line-height: 1.25 !important;
        white-space: normal !important;
        overflow-wrap: break-word !important;
    }
    .st-key-lit_search_label_row .st-key-lit_search_append_checkbox :is(label, label[data-testid="stWidgetLabel"]) {
        display: inline-flex !important;
        gap: 6px !important;
        white-space: normal !important;
    }
    .st-key-lit_search_label_row .st-key-lit_search_append_checkbox label > div:first-child,
    .st-key-lit_search_label_row .st-key-lit_search_append_checkbox label svg { margin-top: 0 !important; }

    /* Step 3 Benchmark, Step 2 Card Deck & Active Banner, Tab 5 & Tab 1 Layout */
    .st-key-btn_load_benchmark_step3 button { height: 42px !important; min-height: 42px !important; }
    .st-key-benchmark_scenario_step3 div[role="radiogroup"] { display: flex; align-items: center; gap: 16px; }

    .candidate-card-deck-box {
        height: 205px !important;
        min-height: 205px !important;
        max-height: 205px !important;
        overflow-y: auto !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: space-between !important;
        box-sizing: border-box !important;
        padding: 10px 12px !important;
        margin-bottom: 8px !important;
    }
    .candidate-card-deck-box .badge-tag { margin: 0 !important; white-space: nowrap !important; flex-shrink: 0 !important; }
    .candidate-card-clamp {
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    div:is([class*="st-key-btn_formulate_t1_"], [class*="st-key-btn_formulate_t2_"]) button {
        height: 42px !important;
        min-height: 42px !important;
        max-height: 42px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }

    .active-banner-transfer-row {
        display: flex !important;
        align-items: center !important;
        justify-content: flex-end !important;
        gap: 8px !important;
        flex-wrap: nowrap !important;
        width: 100% !important;
    }
    .active-banner-elyte-box {
        width: fit-content !important;
        min-width: 150px !important;
        max-width: 240px !important;
        min-height: 52px !important;
        padding: 8px 12px !important;
        border-radius: 6px !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
        box-sizing: border-box !important;
    }
    @media (max-width: 1440px) {
        .active-banner-elyte-box { min-width: 140px !important; max-width: 220px !important; padding: 6px 10px !important; }
    }

    .dl-center-col-header {
        min-height: 2.75rem !important;
        display: flex !important;
        align-items: flex-end !important;
        font-weight: 700 !important;
        line-height: 1.25 !important;
        margin-bottom: 6px !important;
    }
    div[class*="st-key-tab5_btn_dl_"] :is(button, [data-testid="stDownloadButton"] > button) {
        min-height: 52px !important;
        height: auto !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
        line-height: 1.25 !important;
        padding: 6px 10px !important;
        white-space: normal !important;
        box-sizing: border-box !important;
    }
    div[class*="st-key-tab5_btn_dl_"] button :is(p, div[data-testid="stMarkdownContainer"]) {
        margin: 0 !important;
        line-height: 1.25 !important;
        text-align: center !important;
        white-space: normal !important;
    }

    .st-key-tab1_run_action_row div[data-testid="stHorizontalBlock"] { align-items: center !important; }
    .st-key-tab1_run_action_row div[data-testid="stColumn"] { display: flex !important; flex-direction: column !important; justify-content: center !important; }
    .st-key-tab1_run_action_row :is(div[data-testid="stElementContainer"], div[data-testid="stMarkdown"], div[data-testid="stMarkdownContainer"], .stButton),
    .st-key-btn_tab1_run_campaign button :is(p, div[data-testid="stMarkdownContainer"]),
    .tab1-experiment-setup-info {
        margin: 0 !important;
        padding: 0 !important;
    }
    .st-key-btn_tab1_run_campaign button {
        min-height: 44px !important;
        height: auto !important;
        padding: 8px 16px !important;
        margin: 0 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }
    .st-key-btn_tab1_run_campaign button :is(p, div[data-testid="stMarkdownContainer"]),
    .tab1-experiment-setup-info {
        font-size: 1.0rem !important;
        line-height: 1.35 !important;
    }
    .tab1-experiment-setup-info { min-height: 44px !important; display: flex !important; align-items: center !important; }

    /* Prevent SVG legend clipPath from truncating legend labels in Plotly charts */
    .js-plotly-plot .legend .scrollbox, .plotly .legend .scrollbox, .js-plotly-plot g.legend {
        clip-path: none !important;
        overflow: visible !important;
    }
</style>
"""


def inject_global_styles() -> None:
    """Inject global CSS styles into the active Streamlit page via `st.html()`."""
    st.html(CUSTOM_CSS)
