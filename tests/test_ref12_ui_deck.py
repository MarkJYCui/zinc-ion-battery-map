"""
REF-12 Regression Suite:
Verifies `ui/components.py` thin facade + `ui/deck/*` modular split (`CQ1b-01`),
intra-file deduplication & defect fixes (`CQ1b-02`), and stale/mirrored `session_state`
key cleanup (`CQ1b-03`).
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
UI_DIR = ROOT_DIR / "ui"
DECK_DIR = UI_DIR / "deck"


def _mccabe_cc(node: ast.AST) -> int:
    cc = 1
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.For, ast.While, ast.With, ast.ExceptHandler, ast.IfExp, ast.comprehension)):
            cc += 1
        elif isinstance(child, ast.BoolOp):
            cc += len(child.values) - 1
    return cc


@pytest.mark.unit
def test_ref12_facade_reexport_parity_complexity_and_mypy_override():
    import ui
    import ui.components as comps
    import ui.deck as deck
    from ui.deck import candidate_state, card_deck, dialogs, dossier

    # 100% public & private re-export parity on ui.components and ui.__init__
    expected_on_components = (
        "get_all_additives",
        "get_similarity_engine",
        "cached_generate_template_csv",
        "cached_generate_template_xlsx",
        "get_curated_molecules_df",
        "render_rdkit_mol_image",
        "compute_similarity_ranking",
        "apply_candidate_to_session",
        "remove_candidate_at",
        "_apply_card_candidate",
        "_apply_modal_merge_choice",
        "_merge_candidates_into_session",
        "_ensure_candidate_provenance",
        "_resolve_candidate_concentration_mM",
        "_load_verified_demo_candidates",
        "is_formulation_reminder_hidden",
        "_render_post_extraction_reminder_dialog",
        "_render_upload_popover",
        "_render_edit_additive_popover",
        "_render_candidate_chemical_dossier",
        "render_two_tier_card_deck",
    )
    for sym in expected_on_components:
        assert hasattr(comps, sym), f"Missing {sym} on ui.components"

    assert comps.render_two_tier_card_deck is card_deck.render_two_tier_card_deck
    assert comps._render_candidate_chemical_dossier is dossier._render_candidate_chemical_dossier
    assert comps._render_upload_popover is dialogs._render_upload_popover
    assert comps._render_edit_additive_popover is dialogs._render_edit_additive_popover
    assert comps._render_post_extraction_reminder_dialog is dialogs._render_post_extraction_reminder_dialog
    assert comps.apply_candidate_to_session is candidate_state.apply_candidate_to_session
    assert comps.remove_candidate_at is candidate_state.remove_candidate_at
    assert comps.render_two_tier_card_deck is deck.render_two_tier_card_deck
    assert ui.render_two_tier_card_deck is comps.render_two_tier_card_deck
    assert ui.apply_candidate_to_session is comps.apply_candidate_to_session
    assert ui.remove_candidate_at is comps.remove_candidate_at

    # ui/components.py stays a thin facade (<= 200 LOC) and all refactored modules keep CC < 25
    facade_lines = (UI_DIR / "components.py").read_text(encoding="utf-8").splitlines()
    assert len(facade_lines) <= 200, f"ui/components.py facade grew to {len(facade_lines)} LOC"

    checked_files = [
        UI_DIR / "components.py",
        UI_DIR / "i18n.py",
        *sorted(DECK_DIR.glob("*.py")),
    ]
    for path in checked_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                cc = _mccabe_cc(node)
                assert cc < 25, f"{path.relative_to(ROOT_DIR)}::{node.name} has CC={cc} (>= 25)"

    # "ui.components" must be cleared from [tool.mypy.overrides] ignore_errors
    pyproject = tomllib.loads((ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    ignored_modules: list[str] = []
    for ov in pyproject.get("tool", {}).get("mypy", {}).get("overrides", []):
        if ov.get("ignore_errors") is True:
            mod = ov.get("module", [])
            ignored_modules.extend([mod] if isinstance(mod, str) else list(mod))
    assert "ui.components" not in ignored_modules
    assert not any(m.startswith("ui.deck") for m in ignored_modules)


@pytest.mark.unit
def test_ref12_stale_session_keys_pruned_and_single_baseline_writer():
    targets = [ROOT_DIR / "app.py", UI_DIR / "components.py", *sorted(DECK_DIR.glob("*.py"))]
    for path in targets:
        src = path.read_text(encoding="utf-8")
        rel = path.relative_to(ROOT_DIR)
        assert "active_concentration_unit_warning" not in src, f"Stale key in {rel}"
        assert "_last_inspect_mol_select" not in src, f"Stale key in {rel}"
        assert 'session_state["extracted_additives"]' not in src, f"Stale extracted_additives write in {rel}"
        assert "session_state.get(\"extracted_additives\"" not in src, f"Stale extracted_additives read in {rel}"

    # Inside ui/deck/, only candidate_state.py::apply_candidate_to_session writes is_active_baseline_unspecified
    deck_writers = []
    for path in sorted(DECK_DIR.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        if "is_active_baseline_unspecified" in src:
            deck_writers.append((path.name, src.count("is_active_baseline_unspecified")))
    assert deck_writers == [("candidate_state.py", 1)]


@pytest.mark.unit
def test_ref12_unified_provenance_deduplication():
    from models import CandidateMolecule
    from ui.components import _ensure_candidate_provenance
    from ui.i18n import get_candidate_provenance, infer_candidate_provenance_key

    base = dict(
        name="TestCand",
        smiles="CCO",
        similarity_score=1.0,
        molecular_weight=46.07,
        logp=-0.31,
        logs=0.5,
        tpsa=20.23,
        hbd=1,
        hba=1,
        rotatable_bonds=0,
    )

    # 1. is_literature_additive + source_paper_title resolves to online_mined consistently in both helpers
    c_paper = CandidateMolecule(
        **base,
        similarity_metric="Custom Metric",
        rationale="Generic note.",
        is_literature_additive=True,
        source_paper_title="Batteries 2024 Study",
    )
    assert infer_candidate_provenance_key(c_paper) == "online_mined"
    assert get_candidate_provenance(c_paper, lang="en")[0] == "online_mined"
    _ensure_candidate_provenance(c_paper)
    assert c_paper.provenance == "online_mined"

    # 2. default_provenance applies only when explicit provenance is absent
    c_def = CandidateMolecule(**base, similarity_metric="Tanimoto", rationale="Scaffold")
    assert infer_candidate_provenance_key(c_def, default_provenance="uploaded") == "uploaded"
    _ensure_candidate_provenance(c_def, default_provenance="batch_pdf")
    assert c_def.provenance == "batch_pdf"
    # Once explicit provenance is set, default_provenance does not override it
    _ensure_candidate_provenance(c_def, default_provenance="curated")
    assert c_def.provenance == "batch_pdf"

    # 3. Tricky Batch PDF rationale mentioning "user uploaded" still resolves to batch_pdf
    c_tricky = CandidateMolecule(
        **base,
        similarity_metric="Batch PDF Ingestion",
        rationale="Extracted from user uploaded PDF paper.",
    )
    assert infer_candidate_provenance_key(c_tricky) == "batch_pdf"
    assert get_candidate_provenance(c_tricky, lang="en")[0] == "batch_pdf"


@pytest.mark.ui
def test_ref12_apply_candidate_to_session_centralizes_mirrors_and_rename():
    from streamlit.testing.v1 import AppTest

    snippet = """
import streamlit as st
from models import CandidateMolecule
from ui.components import apply_candidate_to_session

st.session_state["custom_additives"] = [{"name": "OldName", "smiles": "CCO"}]
cand = CandidateMolecule(
    name="NewName",
    smiles="OCCO",
    similarity_score=1.0,
    similarity_metric="User Uploaded Additive",
    molecular_weight=62.07,
    logp=-1.0,
    logs=0.6,
    tpsa=40.46,
    hbd=2,
    hba=2,
    rotatable_bonds=1,
    rationale="Uploaded candidate.",
    parent_baseline_electrolyte="Unspecified / Not reported",
    reported_concentration=3.0,
    reported_concentration_unit="wt%",
    is_literature_additive=True,
    provenance="uploaded",
)
anchor, plan, _ = apply_candidate_to_session(
    cand=cand,
    selected_target_salt="Zn(OTf)2",
    trigger_rerun=False,
    tier="tier1",
    tier_idx=1,
    replace_custom_name="OldName",
    unspecified_salt_fallback="2 M ZnSO4",
    custom_notice="Updated NewName",
)
st.session_state["anchor_warn"] = anchor.unit_conversion_warning
st.session_state["anchor_unit"] = anchor.published_unit
st.session_state["plan_n"] = len(plan.formulations)
"""
    at = AppTest.from_string(snippet, default_timeout=25.0).run()
    assert not at.exception

    # All active mirrors centralized
    for k in (
        "selected_additive_name",
        "selected_tier1_name",
        "tab2_mol_select",
        "_last_inspect_mol_widget",
        "_last_sidebar_additive_widget",
        "custom_additive_name",
        "tab2_custom_additive_name_input",
    ):
        assert at.session_state[k] == "NewName"
    assert at.session_state["custom_smiles"] == "OCCO"
    assert at.session_state["tab2_custom_smiles_input"] == "OCCO"
    assert at.session_state["custom_additives"] == [{"name": "NewName", "smiles": "OCCO"}]
    assert at.session_state["parent_electrolyte_input"] == "2 M ZnSO4"
    assert at.session_state["is_active_baseline_unspecified"] is True
    assert at.session_state["last_extracted_notice"] == "Updated NewName"
    assert at.session_state["anchor_unit"] == "wt%"
    assert "wt%" in str(at.session_state["anchor_warn"])
    assert at.session_state["plan_n"] == 3

    # Stale keys must NOT exist
    assert "active_concentration_unit_warning" not in at.session_state
    assert "_last_inspect_mol_select" not in at.session_state
    assert "extracted_additives" not in at.session_state


@pytest.mark.ui
def test_ref12_remove_candidate_at_tier1_tier2_and_empty_fallbacks():
    from streamlit.testing.v1 import AppTest

    snippet = """
import streamlit as st
from models import CandidateMolecule
from ui.components import remove_candidate_at

def _mk(name: str, is_lit: bool):
    return CandidateMolecule(
        name=name,
        smiles="CCO",
        similarity_score=1.0 if is_lit else 0.8,
        similarity_metric="Direct Literature Extraction" if is_lit else "Tanimoto (Morgan)",
        molecular_weight=46.07,
        logp=-0.31,
        logs=0.5,
        tpsa=20.23,
        hbd=1,
        hba=1,
        rotatable_bonds=0,
        rationale="Test candidate.",
        parent_baseline_electrolyte="2 M ZnSO4",
        reported_concentration=15.0 if is_lit else None,
        reported_concentration_unit="mM",
        is_literature_additive=is_lit,
        provenance="online_mined" if is_lit else "curated",
    )

if "init" not in st.session_state:
    st.session_state["init"] = True
    st.session_state["selected_target_salt"] = "ZnSO4"
    st.session_state["mined_literature_additives"] = [_mk("LitA", True), _mk("LitB", True)]
    st.session_state["ai_suggested_additives"] = [_mk("AiX", False)]
    st.session_state["suggested_candidates"] = list(st.session_state["ai_suggested_additives"])

if st.button("Rm T1[0]", key="rm_t1"):
    remove_candidate_at("tier1", 0, is_demo=False)
if st.button("Rm T2[0]", key="rm_t2"):
    remove_candidate_at("tier2", 0, is_demo=False)
"""
    at = AppTest.from_string(snippet, default_timeout=25.0).run()
    assert not at.exception

    # 1. Remove first Tier 1 -> LitB remains and becomes active
    at.button(key="rm_t1").click().run()
    assert not at.exception
    assert [c.name for c in at.session_state["mined_literature_additives"]] == ["LitB"]
    assert at.session_state["selected_tier1_name"] == "LitB"
    assert at.session_state["selected_additive_name"] == "LitB"

    # 2. Remove last Tier 1 while Tier 2 exists -> falls back cleanly to AiX
    at.button(key="rm_t1").click().run()
    assert not at.exception
    assert at.session_state["mined_literature_additives"] == []
    assert "selected_tier1_name" not in at.session_state
    assert at.session_state["selected_tier2_name"] == "AiX"
    assert at.session_state["selected_additive_name"] == "AiX"

    # 3. Remove last Tier 2 -> both ai_suggested_additives and suggested_candidates cleared
    at.button(key="rm_t2").click().run()
    assert not at.exception
    assert at.session_state["ai_suggested_additives"] == []
    assert at.session_state["suggested_candidates"] == []
    assert "selected_tier2_name" not in at.session_state
    assert "selected_suggested_idx" not in at.session_state


@pytest.mark.ui
def test_ref12_tier2_top_and_bottom_dropdown_bidirectional_sync_guard():
    """Regression test for CQ1b-02 #4: Tier 2 top dropdown sets `_tier2_top_changed_this_run`
    so the bottom Tier 2 dropdown mirrors the change cleanly without stale mismatch."""
    from streamlit.testing.v1 import AppTest

    snippet = """
import streamlit as st
from models import CandidateMolecule
from ui.components import render_two_tier_card_deck

def _mk(name: str, is_lit: bool):
    return CandidateMolecule(
        name=name,
        smiles="OCCO",
        similarity_score=1.0 if is_lit else 0.85,
        similarity_metric="Direct Literature Extraction" if is_lit else "Tanimoto (Morgan)",
        molecular_weight=62.07,
        logp=-1.0,
        logs=0.6,
        tpsa=40.46,
        hbd=2,
        hba=2,
        rotatable_bonds=1,
        rationale="Test.",
        parent_baseline_electrolyte="2 M ZnSO4",
        reported_concentration=10.0 if is_lit else None,
        reported_concentration_unit="mM",
        is_literature_additive=is_lit,
        provenance="online_mined" if is_lit else "curated",
    )

if "seeded" not in st.session_state:
    st.session_state["seeded"] = True
    st.session_state["app_language"] = "en"
    st.session_state["active_step2_tier_tab"] = "tier2"
    st.session_state["mined_literature_additives"] = [_mk("Lit1", True)]
    t2 = [_mk("Ana0", False), _mk("Ana1", False), _mk("Ana2", False)]
    st.session_state["ai_suggested_additives"] = t2
    st.session_state["suggested_candidates"] = t2

render_two_tier_card_deck(selected_target_salt="ZnSO4")
"""
    at = AppTest.from_string(snippet, default_timeout=25.0).run()
    assert not at.exception
    assert at.session_state["tab2_suggested_additives_dropdown"] == 0
    assert at.session_state["step2_tier2_bottom_dropdown"] == 0

    # Change Tier 2 top dropdown 0 -> 2: bottom dropdown MUST follow to 2 without reverting
    at.selectbox(key="tab2_suggested_additives_dropdown").set_value(2).run()
    assert not at.exception
    assert at.session_state["selected_tier2_name"] == "Ana2"
    assert at.session_state["selected_additive_name"] == "Ana2"
    assert at.session_state["step2_tier2_bottom_dropdown"] == 2
    assert at.session_state["last_bottom_tier2_choice"] == 2

    # Change Tier 2 bottom dropdown 2 -> 1: top dropdown MUST follow to 1
    at.selectbox(key="step2_tier2_bottom_dropdown").set_value(1).run()
    assert not at.exception
    assert at.session_state["selected_tier2_name"] == "Ana1"
    assert at.session_state["selected_additive_name"] == "Ana1"
    assert at.session_state["tab2_suggested_additives_dropdown"] == 1
    assert at.session_state["last_suggested_choice"] == 1


@pytest.mark.ui
def test_ref12_reminder_dialog_no_arg_compat_and_standalone_dossier():
    from streamlit.testing.v1 import AppTest

    snippet = """
import streamlit as st
from ui.components import (
    _render_candidate_chemical_dossier,
    _render_post_extraction_reminder_dialog,
)

st.session_state.setdefault("app_language", "en")
_render_candidate_chemical_dossier(
    cand_name="Glycerol",
    cand_smiles="OCC(O)CO",
    is_tier2=False,
    parent_electrolyte_input="2 M ZnSO4",
    cur_lang="en",
    key_prefix="standalone",
)
if st.session_state.get("show_formulation_reminder_modal"):
    _render_post_extraction_reminder_dialog()
"""
    at = AppTest.from_string(snippet, default_timeout=25.0).run()
    assert not at.exception
    sb_keys = {sb.key for sb in at.selectbox}
    assert "step2_tier1_bottom_dropdown" not in sb_keys
    assert "step2_tier2_bottom_dropdown" not in sb_keys

    at.session_state["show_formulation_reminder_modal"] = True
    at.run()
    assert not at.exception
    assert any(b.key == "btn_reminder_modal_got_it" for b in at.button)
