"""REF-14b Regression & Closure Suite: Thin `app.py` shell, zero first-party mypy ignores, CC <= 25, & shared Tab 3-5 contracts."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path
from typing import List

import pytest

from ui.tabs import (
    build_active_formulation_additive_html,
    build_active_formulation_transfer_html,
    build_demo_guide_grid_html,
    build_doe_rationale_card_html,
    build_tech_file_banner_html,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = ROOT_DIR / "app.py"
TABS_DIR = ROOT_DIR / "ui" / "tabs"


def _mccabe_cc(node: ast.AST) -> int:
    cc = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (
                ast.If,
                ast.While,
                ast.For,
                ast.AsyncFor,
                ast.ExceptHandler,
                ast.With,
                ast.AsyncWith,
                ast.IfExp,
                ast.comprehension,
            ),
        ):
            cc += 1
        elif isinstance(child, ast.BoolOp):
            cc += len(child.values) - 1
    return cc


@pytest.mark.unit
def test_ref14b_thin_app_shell_bounds_and_tab_dispatch():
    app_src = APP_PATH.read_text(encoding="utf-8")
    app_lines = app_src.splitlines()
    assert len(app_lines) <= 160, f"app.py exceeded thin-shell bound ({len(app_lines)} LOC > 160)"

    app_tree = ast.parse(app_src)
    top_level_defs = [
        node.name for node in app_tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    assert top_level_defs == [], f"app.py should be a pure thin shell without helper defs: {top_level_defs}"

    # Native lazy st.tabs routing and complete delegation to ui.tabs
    for expected in (
        "st.set_page_config(",
        "inject_global_styles()",
        "init_session_state()",
        "sidebar_ctx = render_sidebar()",
        'st.tabs(_tab_labels, key="main_active_tab", on_change="rerun")',
        "render_tab1_run(sidebar_ctx)",
        "render_tab2_discovery(sidebar_ctx)",
        "render_tab3_formulation(sidebar_ctx)",
        "render_tab4_analysis(sidebar_ctx)",
        "render_tab5_summary(sidebar_ctx)",
    ):
        assert expected in app_src, f"Missing thin-shell dispatch contract '{expected}' in app.py"

    # Full modular ui/tabs suite present
    expected_tabs = {
        "__init__.py",
        "shared.py",
        "sidebar.py",
        "tab1_run.py",
        "tab2_discovery.py",
        "tab3_formulation.py",
        "tab4_analysis.py",
        "tab5_summary.py",
    }
    assert expected_tabs.issubset({p.name for p in TABS_DIR.glob("*.py")})


@pytest.mark.unit
def test_ref14b_zero_first_party_mypy_ignores_ruff_tightening_and_cc_cap():
    pyproject = tomllib.loads((ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8"))

    # Zero first-party modules ignored in mypy (only vendored third_party allowed)
    ignored_modules: List[str] = []
    for ov in pyproject.get("tool", {}).get("mypy", {}).get("overrides", []):
        if ov.get("ignore_errors") is True:
            mod = ov.get("module", [])
            ignored_modules.extend([mod] if isinstance(mod, str) else list(mod))
    non_vendored = [m for m in ignored_modules if "third_party" not in m]
    assert non_vendored == [], f"First-party modules still in mypy ignore_errors: {non_vendored}"

    # E731 tightened out of Ruff ignore list
    ruff_ignores = set(pyproject.get("tool", {}).get("ruff", {}).get("lint", {}).get("ignore", []))
    assert "E731" not in ruff_ignores

    # CC <= 25, zero deprecated Streamlit calls, rel="noopener noreferrer", & accessible alt= on every display call
    alt_required_calls = {"plotly_chart", "dataframe", "data_editor", "iframe", "image"}
    for path in [APP_PATH, *sorted(TABS_DIR.glob("*.py"))]:
        src = path.read_text(encoding="utf-8")
        assert "use_container_width" not in src, f"Deprecated use_container_width in {path.name}"
        assert "st.components.v1" not in src, f"Deprecated st.components.v1 in {path.name}"
        if 'target="_blank"' in src:
            assert 'rel="noopener noreferrer"' in src, f"Missing rel=noopener noreferrer in {path.name}"

        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cc = _mccabe_cc(node)
                assert cc <= 25, f"{path.relative_to(ROOT_DIR)}::{node.name} has CC={cc} (> 25)"
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "st"
                and node.func.attr in alt_required_calls
            ):
                kw_names = {kw.arg for kw in node.keywords if kw.arg}
                assert "alt" in kw_names, (
                    f"{path.relative_to(ROOT_DIR)}:{node.lineno} st.{node.func.attr}(...) missing alt="
                )


@pytest.mark.unit
def test_ref14b_shared_tabs345_html_builders_xss_and_css_contracts():
    guide_html = build_demo_guide_grid_html()
    assert "grid-template-columns: repeat(2" in guide_html
    assert "#1f77b4" in guide_html and "#ff7f0e" in guide_html

    add_html = build_active_formulation_additive_html(
        'Sorbitol<script>bad()</script>',
        "C₆H₁₄O₆",
        'OCC<img src=x>',
    )
    assert 'class="active-banner-smiles"' in add_html
    assert "<script>bad()</script>" not in add_html
    assert "&lt;script&gt;bad()&lt;/script&gt;" in add_html
    assert "<img src=x>" not in add_html
    assert "&lt;img src=x&gt;" in add_html

    transfer_html = build_active_formulation_transfer_html(
        parent_electrolyte="2 M ZnSO₄",
        parent_conc_label='15.0 mM<script>x</script>',
        target_electrolyte="2 M Zn(OTf)₂",
        scaling_factor=1.25,
    )
    assert 'class="active-banner-transfer-row"' in transfer_html
    assert "active-banner-parent-box" in transfer_html
    assert "active-banner-target-box" in transfer_html
    assert "Factor: 1.25x" in transfer_html
    assert "<script>x</script>" not in transfer_html

    rationale_html = build_doe_rationale_card_html(
        method='lhs<b>x</b>',
        anchor_desc_html="Anchor OK",
        solubility_desc_html="Solubility N/A",
        sampling_desc_html="LHS OK",
        salt_desc_html="Salt OK",
    )
    assert 'class="badge-tag badge-blue"' in rationale_html
    assert "<b>x</b>" not in rationale_html
    assert "&lt;B&gt;X&lt;/B&gt;" in rationale_html

    banner_html = build_tech_file_banner_html(
        tech_display_name='EIS<script>1</script>',
        file_source='cell_<img src=x>.mpt',
        points_count=1250,
        dur_label="Freq Span",
        dur_display="1 Hz – 100 kHz",
    )
    assert 'class="tech-file-banner"' in banner_html
    assert 'Data Points: <b class="banner-metric">1,250</b>' in banner_html
    assert "<script>1</script>" not in banner_html
    assert "<img src=x>" not in banner_html
    assert "&lt;img src=x&gt;" in banner_html
