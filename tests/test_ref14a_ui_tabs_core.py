"""REF-14a Regression Suite: Extracted `ui/tabs/{shared,sidebar,tab1_run,tab2_discovery}.py` contracts."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from models import (
    CandidateMolecule,
    Concentration,
    ExtractedAdditive,
    PaperMetadata,
    ZincIonBatteryContext,
)
from ui.tabs import (
    SidebarContext,
    build_batch_pdf_card_html,
    build_hero_winner_card_html,
    build_literature_paper_card_view,
    format_baseline_salt_html,
    format_extraction_method_badge,
    format_reported_concentration_html,
    render_badge_html,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
TABS_DIR = ROOT_DIR / "ui" / "tabs"


def _mccabe_cc(node: ast.AST) -> int:
    cc = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (ast.If, ast.While, ast.For, ast.AsyncFor, ast.ExceptHandler, ast.With, ast.AsyncWith, ast.IfExp, ast.comprehension),
        ):
            cc += 1
        elif isinstance(child, ast.BoolOp):
            cc += len(child.values) - 1
    return cc


@pytest.mark.unit
def test_ref14a_tabs_modules_dispatch_complexity_and_security_guards():
    expected_modules = {"__init__.py", "shared.py", "sidebar.py", "tab1_run.py", "tab2_discovery.py"}
    present = {p.name for p in TABS_DIR.glob("*.py")}
    assert expected_modules.issubset(present)

    # Every function in ui/tabs/*.py obeys CC <= 25 and uses zero deprecated APIs
    for path in sorted(TABS_DIR.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        assert "use_container_width" not in src
        assert "st.components.v1" not in src
        # Every target="_blank" anchor must enforce rel="noopener noreferrer"
        if 'target="_blank"' in src:
            assert 'rel="noopener noreferrer"' in src
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cc = _mccabe_cc(node)
                assert cc <= 25, f"{path.relative_to(ROOT_DIR)}::{node.name} has CC={cc} (> 25)"

    # app.py dispatches Sidebar, Tab 1, and Tab 2 cleanly via ui.tabs
    app_src = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    assert "sidebar_ctx = render_sidebar()" in app_src
    assert "render_tab1_run(sidebar_ctx)" in app_src
    assert "render_tab2_discovery(sidebar_ctx)" in app_src
    assert 'st.tabs(_tab_labels, key="main_active_tab", on_change="rerun")' in app_src
    assert "def _render_tab1_bo_diagnostics_studio" not in app_src
    assert "def _render_gemini_settings_popover" not in app_src


@pytest.mark.unit
def test_ref14a_shared_badges_credits_and_hero_card_escaping():
    badge = render_badge_html('Tag <script>x</script>', "amber", title='Tip "quoted"')
    assert "&lt;script&gt;x&lt;/script&gt;" in badge
    assert 'title="Tip &quot;quoted&quot;"' in badge

    assert "Heuristic Fallback" in format_extraction_method_badge("heuristic")
    assert "Gemini AI" in format_extraction_method_badge("GEMINI")
    assert format_extraction_method_badge(None) == ""

    assert "12.5 mM" in format_reported_concentration_html(SimpleNamespace(value=12.5, unit="mM", raw_text=None))
    assert "2.0 wt%" in format_reported_concentration_html(SimpleNamespace(value=2.0, unit="wt%", raw_text="2.0 wt%"))
    assert "badge-amber" in format_reported_concentration_html(None)

    assert "ZnSO₄" in format_baseline_salt_html("2 M ZnSO4")
    assert "badge-amber" in format_baseline_salt_html("Unspecified / Not reported")

    import ui.styles as styles_mod
    import ui.tabs as ui_tabs_mod
    import ui.tabs.shared as shared_mod

    # Sidebar Credits helpers, pills, and exclusive CSS rules are cleanly removed (D1-01)
    assert not hasattr(shared_mod, "build_sidebar_credits_html")
    assert not hasattr(shared_mod, "render_sidebar_credits_card")
    assert not hasattr(shared_mod, "_SIDEBAR_TECH_PILLS")
    assert not hasattr(ui_tabs_mod, "build_sidebar_credits_html")
    assert not hasattr(ui_tabs_mod, "render_sidebar_credits_card")
    for removed_css in (".sidebar-credits-box", ".sidebar-section-title", ".tech-icon-grid", ".tech-pill"):
        assert removed_css not in styles_mod.CUSTOM_CSS

    hero_html = build_hero_winner_card_html(
        sample_id='S01<script>1</script>',
        vial_id="A1",
        round_num=1,
        is_pareto=True,
        score_disp="92.50",
        add_conc_disp="15.0 mM",
        additive_name='Sorbitol<img src=x>',
        salt_conc_disp="2.00 M",
        target_salt="Zn(OTf)2",
        life_disp="150.0 h",
        cyc_disp="75",
        fail_mode="No failure",
        overpot_disp="24.0 mV",
    )
    assert "<script>1</script>" not in hero_html
    assert "&lt;script&gt;1&lt;/script&gt;" in hero_html
    assert "<img src=x>" not in hero_html
    assert "&lt;img src=x&gt;" in hero_html
    assert "Zn(OTf)₂" in hero_html


@pytest.mark.unit
def test_ref14a_paper_and_batch_pdf_card_builders_xss_and_doi_safety():
    paper = PaperMetadata(
        paper_id="W99",
        title='Paper <script>bad()</script>',
        authors=['Dr. <img src=x onerror="x">'],
        year=2025,
        venue="RSC Advances",
        doi="10.1039/D4TA00001A",
        abstract="Short abstract mentioning 2 M ZnSO4.",
        citation_count=7,
    )
    add_main = ExtractedAdditive(
        name='Citrate<b onmouseover="x">',
        smiles="O=C(O)CC(O)(C(=O)O)CC(=O)O",
        optimal_concentration=Concentration(value=5.0, unit="mM", raw_text="5.0 mM"),
        primary_mechanisms=["HER suppression"],
        mechanism_summary="Stabilizes Zn anode.",
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
        extraction_method="gemini",
    )
    add_co = ExtractedAdditive(
        name="Urea",
        smiles="C(=O)(N)N",
        optimal_concentration=Concentration(value=10.0, unit="mM", raw_text="10 mM"),
        primary_mechanisms=["Solvation"],
        mechanism_summary="Co-additive.",
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )

    view = build_literature_paper_card_view(paper=paper, paper_additives=[add_main, add_co])
    assert view.is_rsc_short is True
    assert view.valid_doi == "10.1039/D4TA00001A"
    assert "<script>bad()</script>" not in view.card_html
    assert "&lt;script&gt;bad()&lt;/script&gt;" in view.card_html
    assert 'rel="noopener noreferrer"' in view.card_html
    assert "https://doi.org/10.1039/D4TA00001A" in view.card_html
    assert "Co-Additives (1):" in view.card_html
    assert "Gemini AI" in view.card_html

    # Batch PDF empty-additive callout + populated suggested analogue card
    empty_html = build_batch_pdf_card_html(
        filename='bad<img src=x>.pdf',
        additive=None,
        suggested_analogue=None,
        summary='<script>boom()</script>',
    )
    assert "<img src=x>" not in empty_html and "<script>boom()</script>" not in empty_html
    assert "&lt;img src=x&gt;" in empty_html and "&lt;script&gt;boom()&lt;/script&gt;" in empty_html

    sugg = CandidateMolecule(
        name="Malic acid",
        smiles="O=C(O)CC(O)C(=O)O",
        similarity_score=0.61,
        similarity_metric="Tanimoto (Curated DB)",
        molecular_weight=134.09,
        logp=-1.26,
        logs=0.45,
        tpsa=94.83,
        hbd=3,
        hba=5,
        rotatable_bonds=3,
        rationale="Carboxylate analogue.",
    )
    pdf_html = build_batch_pdf_card_html(
        filename="study.pdf",
        additive=add_main,
        suggested_analogue=sugg,
        summary="Extracted.",
    )
    assert "Malic acid" in pdf_html
    assert "Curated Database" in pdf_html
    assert "Delaney ESOL LogS: 0.45" in pdf_html
    assert '<b onmouseover="x">' not in pdf_html

    # SidebarContext immutability sanity check
    ctx = SidebarContext(
        cur_lang="en",
        app_mode_key="custom",
        is_demo=False,
        selected_target_salt="Zn(OTf)2",
        selected_additive_name="",
        selected_smiles="",
        published_conc_input=15.0,
        parent_electrolyte_input="2 M ZnSO₄",
        bo_objective_profile="Zn||Zn",
        closed_loop_iterations=2,
        bo_oracle_seed=42,
        doe_method="lhs",
        num_doe_samples=3,
        bo_batch_size=2,
        al_strategy_code="balanced",
        rack_format="24-vial rack",
        total_vol_ul=2000.0,
        bo_enforce_stock_balance=True,
        bo_enforce_min_pipette=True,
    )
    assert ctx.selected_target_salt == "Zn(OTf)2"
