"""
Stage 3 Micro-Task T12a Verification Suite:
Hardening `ui/components.py` — `@st.dialog` KeyError fix, Edit Additive popover
validation/rename/ESOL-gating/unit-preservation, `wt%`/`vol%` non-coercion,
XSS HTML escaping, `persistent_expander` state retention & lazy `.open`,
`DEFAULT_DOE_SAMPLES == 3`, explicit provenance, verified CC BY 4.0 demo loader,
bounded caches, modern Morgan generator (zero RDKit deprecation warnings),
and zero workspace disk leaks.
"""

from __future__ import annotations

import ast
import inspect
import warnings
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
COMPONENTS_PATH = ROOT_DIR / "ui" / "components.py"


def _snapshot_output_dirs():
    reports_dir = ROOT_DIR / "reports"
    campaign_dir = ROOT_DIR / "campaign_results"
    rep = set(reports_dir.rglob("*")) if reports_dir.exists() else set()
    camp = set(campaign_dir.rglob("*")) if campaign_dir.exists() else set()
    return rep, camp


def _make_candidate(
    name: str = "TestAdd",
    smiles: str = "CCO",
    *,
    conc: float | None = 15.0,
    unit: str | None = "mM",
    salt: str = "2 M ZnSO4",
    is_lit: bool = True,
    rationale: str = "Direct literature finding.",
    mechanisms: list[str] | None = None,
    compat_note: str = "Compatible across zinc salts.",
    formula: str | None = None,
    provenance: str | None = None,
    logs: float | None = 0.5,
):
    from models import CandidateMolecule

    return CandidateMolecule(
        name=name,
        smiles=smiles,
        similarity_score=1.0 if is_lit else 0.72,
        similarity_metric="Direct Literature Extraction" if is_lit else "Tanimoto (Morgan R=2, Curated DB)",
        molecular_weight=46.07,
        logp=-0.31,
        logs=logs,
        tpsa=20.23,
        hbd=1,
        hba=1,
        rotatable_bonds=0,
        rationale=rationale,
        parent_baseline_electrolyte=salt,
        electrolyte_compatibility_note=compat_note,
        chemical_formula=formula,
        reported_concentration=conc,
        reported_concentration_unit=unit,
        reported_mechanisms=mechanisms or ["Solvation sheath modulation"],
        mechanism_summary=", ".join(mechanisms or ["Solvation sheath modulation"]),
        is_literature_additive=is_lit,
        provenance=provenance,
    )


# ---------------------------------------------------------------------------
# 1. Static Hygiene, Cache Bounds, DEFAULT_DOE_SAMPLES & Zero Deprecations
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_components_static_hygiene_defaults_and_cache_bounds():
    src = COMPONENTS_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # Zero deprecated JS embeds, dead focusable buttons, fabricated offline fallbacks, or legacy Morgan API
    assert "st.components.v1.html" not in src
    assert "btn_sync_tier1_active_tab" not in src
    assert "btn_sync_tier2_active_tab" not in src
    assert "OFFLINE_SAMPLE_PAPERS" not in src
    assert "PaperExtractor" not in src
    assert "GetMorganFingerprintAsBitVect" not in src
    assert "st.expander(" not in src

    # Every @st.cache_data / @st.cache_resource decorator must specify both max_entries and ttl
    cache_decorators = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                    if dec.func.attr in ("cache_data", "cache_resource"):
                        kw_names = {kw.arg for kw in dec.keywords}
                        cache_decorators.append((node.name, dec.func.attr, kw_names))
                elif isinstance(dec, ast.Attribute) and dec.attr in ("cache_data", "cache_resource"):
                    pytest.fail(f"Unbounded @{dec.attr} on {node.name} (missing max_entries/ttl)")

    assert len(cache_decorators) >= 6
    for fn_name, dec_name, kw_names in cache_decorators:
        assert "max_entries" in kw_names, f"@{dec_name} on {fn_name} missing max_entries"
        assert "ttl" in kw_names, f"@{dec_name} on {fn_name} missing ttl"

    # DEFAULT_DOE_SAMPLES == 3 wired across component signatures and defaults
    from ui.helpers import DEFAULT_DOE_SAMPLES
    import ui.components as comps

    assert DEFAULT_DOE_SAMPLES == 3
    sig_apply = inspect.signature(comps._apply_card_candidate)
    sig_deck = inspect.signature(comps.render_two_tier_card_deck)
    assert sig_apply.parameters["num_doe_samples"].default == 3
    assert sig_deck.parameters["num_doe_samples"].default == 3
    assert 'num_doe_samples", 5)' not in src


@pytest.mark.unit
def test_compute_similarity_ranking_zero_rdkit_deprecation_warnings():
    from rdkit import RDLogger
    import ui.components as comps

    RDLogger.DisableLog("rdApp.info")
    RDLogger.EnableLog("rdApp.warning")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Clear cache to guarantee fresh execution under warning capture
        comps.compute_similarity_ranking.clear()
        df = comps.compute_similarity_ranking("O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO")
        comps.get_curated_molecules_df.clear()
        curated_df = comps.get_curated_molecules_df()

    assert not df.empty
    assert df.iloc[0]["Candidate Molecule"] == "D-Sorbitol"
    assert df.iloc[0]["Tanimoto Similarity"] == pytest.approx(1.0)
    assert not curated_df.empty

    deprecations = [
        str(w.message)
        for w in caught
        if issubclass(w.category, DeprecationWarning)
        or "GetMorganFingerprintAsBitVect" in str(w.message)
        or "DEPRECATION" in str(w.message).upper()
    ]
    assert not deprecations, f"Unexpected RDKit deprecation warnings: {deprecations}"


@pytest.mark.unit
def test_verified_demo_candidate_loader_and_explicit_provenance():
    import ui.components as comps

    t1, t2, adds = comps._load_verified_demo_candidates(include_curated_preview=False)
    assert len(t1) >= 1
    assert t1[0].name == "Sodium citrate"
    assert t1[0].reported_concentration == pytest.approx(1.0)
    assert t1[0].reported_concentration_unit == "mM"
    assert t1[0].provenance == "online_mined"
    assert t1[0].logs is None  # Ionic salt outside Delaney ESOL domain
    assert len(t2) >= 1
    assert all(c.provenance == "curated" for c in t2)
    assert len(adds) >= 1

    t1_prev, t2_prev, _ = comps._load_verified_demo_candidates(include_curated_preview=True)
    assert len(t1_prev) > len(t1)
    assert any(c.provenance == "curated" for c in t1_prev)
    assert all(c.provenance in ("online_mined", "curated") for c in t1_prev + t2_prev)


# ---------------------------------------------------------------------------
# 2. Streamlit 1.68 @st.dialog Append vs Replace Without KeyError (A8-04)
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_dialog_append_vs_replace_no_keyerror_with_mounted_outer_dropdown():
    from streamlit.testing.v1 import AppTest

    pre_rep, pre_camp = _snapshot_output_dirs()

    snippet = """
import streamlit as st
from models import CandidateMolecule
from ui.components import (
    _merge_candidates_into_session,
    _render_post_extraction_reminder_dialog,
    render_two_tier_card_deck,
)

if "initialized" not in st.session_state:
    st.session_state["initialized"] = True
    st.session_state["app_language"] = "en"
    st.session_state["mined_literature_additives"] = [
        CandidateMolecule(
            name="PriorAdd",
            smiles="CCO",
            similarity_score=1.0,
            similarity_metric="User Uploaded Additive",
            molecular_weight=46.07,
            logp=-0.31,
            logs=0.5,
            tpsa=20.23,
            hbd=1,
            hba=1,
            rotatable_bonds=0,
            rationale="User uploaded additive.",
            parent_baseline_electrolyte="2 M ZnSO4",
            reported_concentration=25.0,
            reported_concentration_unit="mM",
            is_literature_additive=True,
            provenance="uploaded",
        ),
        CandidateMolecule(
            name="PriorSecond",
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
            rationale="User uploaded additive.",
            parent_baseline_electrolyte="2 M ZnSO4",
            reported_concentration=10.0,
            reported_concentration_unit="mM",
            is_literature_additive=True,
            provenance="uploaded",
        ),
    ]
    st.session_state["ai_suggested_additives"] = []

if st.button("Trigger Conflict", key="btn_trigger_conflict"):
    new_cand = CandidateMolecule(
        name="Trehalose",
        smiles="OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
        similarity_score=1.0,
        similarity_metric="Direct Literature Extraction",
        molecular_weight=342.3,
        logp=-5.0,
        logs=0.8,
        tpsa=189.53,
        hbd=8,
        hba=11,
        rotatable_bonds=4,
        rationale="Extracted from literature paper.",
        parent_baseline_electrolyte="2 M ZnSO4",
        reported_concentration=10.0,
        reported_concentration_unit="mM",
        is_literature_additive=True,
    )
    _merge_candidates_into_session([new_cand], [], prompt_on_conflict=True)
    st.rerun()

# Mount the outer card deck (including step2_tier1_additive_dropdown) alongside the dialog!
render_two_tier_card_deck(selected_target_salt="ZnSO4")
if st.session_state.get("show_formulation_reminder_modal"):
    _render_post_extraction_reminder_dialog(is_demo_mode=False)
"""
    at = AppTest.from_string(snippet, default_timeout=25.0).run()
    assert not at.exception, f"Initial render failed: {at.exception}"

    # Select index 1 on outer dropdown BEFORE opening dialog so outer widget is mounted at idx=1
    at.selectbox(key="step2_tier1_additive_dropdown").set_value(1).run()
    assert not at.exception

    # Trigger conflict modal while outer dropdown is mounted
    at.button(key="btn_trigger_conflict").click().run()
    assert not at.exception
    assert at.session_state["show_formulation_reminder_modal"] is True
    assert at.session_state["has_merge_conflict_prompt"] is True

    # Verify newly merged candidate received explicit provenance
    merged_names = {c.name: c.provenance for c in at.session_state["mined_literature_additives"]}
    assert merged_names["Trehalose"] == "online_mined"
    assert merged_names["PriorAdd"] == "uploaded"

    # Toggle radio to "Replace existing list" — MUST NOT crash with KeyError or eagerly replace yet!
    radio = at.radio(key="modal_extraction_merge_mode_radio")
    replace_opt = radio.options[1]
    radio.set_value(replace_opt).run()
    assert not at.exception, f"Toggling Replace raised KeyError: {at.exception}"
    # Before Confirm, prior items are still preserved (no eager destructive mutation on radio toggle)
    assert "PriorAdd" in [c.name for c in at.session_state["mined_literature_additives"]]

    # Now click Confirm — replaces cleanly and resets outer dropdown without KeyError!
    at.button(key="btn_reminder_modal_got_it").click().run()
    assert not at.exception, f"Confirming Replace raised: {at.exception}"
    final_names = [c.name for c in at.session_state["mined_literature_additives"]]
    assert final_names == ["Trehalose"]
    assert at.session_state["has_merge_conflict_prompt"] is False
    assert at.session_state["show_formulation_reminder_modal"] is False
    assert at.session_state["step2_tier1_additive_dropdown"] == 0

    post_rep, post_camp = _snapshot_output_dirs()
    assert post_rep == pre_rep and post_camp == pre_camp


# ---------------------------------------------------------------------------
# 3. Edit Popover: Invalid SMILES, ESOL Gating, Rename & Unit Preservation
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_edit_popover_invalid_smiles_esol_gating_rename_and_unit_preservation():
    from streamlit.testing.v1 import AppTest

    pre_rep, pre_camp = _snapshot_output_dirs()

    snippet = """
import streamlit as st
from models import CandidateMolecule
from ui.components import render_two_tier_card_deck

if "seeded" not in st.session_state:
    st.session_state["seeded"] = True
    st.session_state["app_language"] = "en"
    st.session_state["mined_literature_additives"] = [
        CandidateMolecule(
            name="AlphaMol",
            smiles="CCO",
            similarity_score=1.0,
            similarity_metric="User Uploaded Additive",
            molecular_weight=46.07,
            logp=-0.31,
            logs=0.5,
            tpsa=20.23,
            hbd=1,
            hba=1,
            rotatable_bonds=0,
            rationale="First candidate.",
            parent_baseline_electrolyte="2 M ZnSO4",
            reported_concentration=10.0,
            reported_concentration_unit="mM",
            is_literature_additive=True,
            provenance="uploaded",
        ),
        CandidateMolecule(
            name="BetaMol",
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
            rationale="Second candidate.",
            parent_baseline_electrolyte="2 M ZnSO4",
            reported_concentration=2.5,
            reported_concentration_unit="wt%",
            is_literature_additive=True,
            provenance="uploaded",
        ),
    ]
    st.session_state["selected_tier1_name"] = "BetaMol"
    st.session_state["selected_additive_name"] = "BetaMol"
    st.session_state["pending_tier1_choice"] = 1
    st.session_state["pending_tier1_bottom_choice"] = 1

render_two_tier_card_deck(selected_target_salt="ZnSO4")
"""
    at = AppTest.from_string(snippet, default_timeout=25.0).run()
    assert not at.exception
    assert at.session_state["step2_tier1_additive_dropdown"] == 1
    # BetaMol is 2.5 wt% -> MUST NOT be coerced to 2.5 mM and MUST surface a warning!
    assert at.session_state["published_conc_input"] != pytest.approx(2.5)
    assert at.session_state["published_conc_input"] == pytest.approx(10.0)
    assert any("wt%" in w.value for w in at.warning), "Non-molar wt% warning must be shown"
    assert at.session_state["edit_unit_in_1"] == "wt%"
    assert at.session_state["edit_conc_in_1"] == pytest.approx(2.5)

    # 1. Invalid SMILES must trigger st.error and NOT overwrite candidate or set success toast
    if "last_extracted_notice" in at.session_state:
        del at.session_state["last_extracted_notice"]
    at.text_input(key="edit_smiles_in_1").set_value("NOT_A_VALID_SMILES$$$").run()
    at.button(key="btn_save_edit_1").click().run()
    assert not at.exception
    assert len(at.error) >= 1, "Invalid SMILES must show st.error"
    assert at.session_state["mined_literature_additives"][1].smiles == "OCCO"
    assert "last_extracted_notice" not in at.session_state

    # 2. Rename BetaMol -> BetaRenamed with ionic salt SMILES ([Na+].[Cl-]) while keeping wt% unit
    at.text_input(key="edit_name_in_1").set_value("BetaRenamed").run()
    at.text_input(key="edit_smiles_in_1").set_value("[Na+].[Cl-]").run()
    at.button(key="btn_save_edit_1").click().run()
    assert not at.exception

    edited = at.session_state["mined_literature_additives"][1]
    assert edited.name == "BetaRenamed"
    assert edited.reported_concentration == pytest.approx(2.5)
    assert edited.reported_concentration_unit == "wt%"  # Unit preserved, NOT forced to "mM"!
    assert edited.logs is None  # Ionic salt gated through is_esol_applicable -> None!
    # Rename MUST NOT snap selection back to index 0!
    assert at.session_state["selected_tier1_name"] == "BetaRenamed"
    assert at.session_state["step2_tier1_additive_dropdown"] == 1
    # Verify selection stays at index 1 on a subsequent rerun too
    at.run()
    assert not at.exception
    assert at.session_state["selected_tier1_name"] == "BetaRenamed"
    assert at.session_state["step2_tier1_additive_dropdown"] == 1
    # Verify non-molar wt% still not coerced to 2.5 mM after save
    assert at.session_state["published_conc_input"] != pytest.approx(2.5)
    assert "wt%" in str(at.session_state["last_extracted_notice"])

    post_rep, post_camp = _snapshot_output_dirs()
    assert post_rep == pre_rep and post_camp == pre_camp


# ---------------------------------------------------------------------------
# 4. wt% / vol% Non-Coercion in _apply_card_candidate (A8-04)
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_apply_card_candidate_wt_and_vol_percent_not_coerced_to_mM():
    from streamlit.testing.v1 import AppTest

    pre_rep, pre_camp = _snapshot_output_dirs()

    snippet = """
import streamlit as st
from models import CandidateMolecule
from ui.components import _apply_card_candidate

for tag, val, unit in [("wt", 2.0, "wt%"), ("vol", 5.0, "vol%")]:
    cand = CandidateMolecule(
        name=f"NonMolar_{tag}",
        smiles="OCCO",
        similarity_score=1.0,
        similarity_metric="Direct Literature Extraction",
        molecular_weight=62.07,
        logp=-1.0,
        logs=0.6,
        tpsa=40.46,
        hbd=2,
        hba=2,
        rotatable_bonds=1,
        rationale="Non-molar reported additive.",
        parent_baseline_electrolyte="2 M ZnSO4",
        reported_concentration=val,
        reported_concentration_unit=unit,
        is_literature_additive=True,
        provenance="online_mined",
    )
    anchor, plan, _ = _apply_card_candidate(
        cand=cand,
        selected_target_salt="ZnSO4",
        trigger_rerun=False,
    )
    st.session_state[f"res_{tag}_conc"] = st.session_state["published_conc_input"]
    st.session_state[f"res_{tag}_warn"] = anchor.unit_conversion_warning
    st.session_state[f"res_{tag}_unit"] = anchor.published_unit
    st.session_state[f"res_{tag}_n_samples"] = len(plan.formulations)
"""
    at = AppTest.from_string(snippet, default_timeout=25.0).run()
    assert not at.exception

    assert at.session_state["res_wt_conc"] == pytest.approx(10.0)
    assert at.session_state["res_wt_conc"] != pytest.approx(2.0)
    assert at.session_state["res_wt_unit"] == "wt%"
    assert "wt%" in (at.session_state["res_wt_warn"] or "")
    # DEFAULT_DOE_SAMPLES == 3
    assert at.session_state["res_wt_n_samples"] == 3

    assert at.session_state["res_vol_conc"] == pytest.approx(10.0)
    assert at.session_state["res_vol_conc"] != pytest.approx(5.0)
    assert at.session_state["res_vol_unit"] == "vol%"
    assert "vol%" in (at.session_state["res_vol_warn"] or "")
    assert at.session_state["res_vol_n_samples"] == 3

    post_rep, post_camp = _snapshot_output_dirs()
    assert post_rep == pre_rep and post_camp == pre_camp


# ---------------------------------------------------------------------------
# 5. XSS Escaping Across Cards, AI Rationale & Compatibility Drawer (A8-01)
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_xss_escaping_across_cards_rationale_and_no_script_breakout():
    from streamlit.testing.v1 import AppTest

    snippet = """
import streamlit as st
from models import CandidateMolecule
from ui.components import render_two_tier_card_deck

payload_name = 'Evil --> <script>alert(1)</script>'
payload_img = '<img src=x onerror="alert(2)">'

if "xss_seeded" not in st.session_state:
    st.session_state["xss_seeded"] = True
    st.session_state["app_language"] = "en"
    st.session_state["mined_literature_additives"] = [
        CandidateMolecule(
            name=payload_name,
            smiles="CCO",
            similarity_score=1.0,
            similarity_metric="User Uploaded Additive",
            molecular_weight=46.07,
            logp=-0.31,
            logs=0.5,
            tpsa=20.23,
            hbd=1,
            hba=1,
            rotatable_bonds=0,
            rationale=f"Malicious rationale {payload_img}",
            parent_baseline_electrolyte=f"2 M ZnSO4 {payload_img}",
            chemical_formula=f"C2H6O{payload_img}",
            reported_concentration=10.0,
            reported_concentration_unit=f"mM{payload_img}",
            reported_mechanisms=[f"Mech {payload_img}"],
            mechanism_summary=f"Mech {payload_img}",
            is_literature_additive=True,
            provenance="uploaded",
        )
    ]
    st.session_state["ai_suggested_additives"] = [
        CandidateMolecule(
            name=f"Analogue {payload_img}",
            smiles="OCCO",
            similarity_score=0.75,
            similarity_metric="Tanimoto (Morgan R=2, Curated DB)",
            molecular_weight=62.07,
            logp=-1.0,
            logs=0.6,
            tpsa=40.46,
            hbd=2,
            hba=2,
            rotatable_bonds=1,
            rationale="Analogue rationale",
            parent_scaffold_name=payload_name,
            parent_baseline_electrolyte="2 M ZnSO4",
            electrolyte_compatibility_note=f"Compat {payload_img}",
            is_literature_additive=False,
            provenance="curated",
        )
    ]
    # Open both card-deck expanders so all card HTML renders
    st.session_state["_expander_open_states"] = {
        "step2_tier1_card_deck_expander": True,
        "step2_tier2_card_deck_expander": True,
        "step2_tier1_detailed_rationale_expander": True,
        "step2_tier2_detailed_rationale_expander": True,
    }
    st.session_state["step2_tier1_card_deck_expander"] = True
    st.session_state["step2_tier2_card_deck_expander"] = True
    st.session_state["step2_tier1_detailed_rationale_expander"] = True
    st.session_state["step2_tier2_detailed_rationale_expander"] = True

render_two_tier_card_deck(selected_target_salt="ZnSO4")
"""
    at = AppTest.from_string(snippet, default_timeout=25.0).run()
    assert not at.exception

    all_markdown = "\n".join(m.value for m in at.markdown)
    # Raw unescaped tags must NEVER appear in rendered markdown HTML
    assert "<script>alert(1)</script>" not in all_markdown
    assert '<img src=x onerror="alert(2)">' not in all_markdown
    # Escaped forms MUST appear (confirming cards and rationale actually rendered!)
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in all_markdown
    assert "&lt;img src=x onerror=&quot;alert(2)&quot;&gt;" in all_markdown
    # No dead focusable sync buttons rendered
    btn_keys = {b.key for b in at.button}
    assert "btn_sync_tier1_active_tab" not in btn_keys
    assert "btn_sync_tier2_active_tab" not in btn_keys


# ---------------------------------------------------------------------------
# 6. Persistent Expanders State Retention & Lazy .open Rendering (A8-06)
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_components_persistent_expanders_lazy_and_survive_language_switch():
    from streamlit.testing.v1 import AppTest

    snippet = """
import streamlit as st
from models import CandidateMolecule
from ui.components import render_two_tier_card_deck

if "exp_seeded" not in st.session_state:
    st.session_state["exp_seeded"] = True
    st.session_state["app_language"] = "en"
    st.session_state["mined_literature_additives"] = [
        CandidateMolecule(
            name="D-Sorbitol",
            smiles="O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO",
            similarity_score=1.0,
            similarity_metric="Direct Literature Extraction",
            molecular_weight=182.17,
            logp=-3.0,
            logs=0.8,
            tpsa=121.38,
            hbd=6,
            hba=6,
            rotatable_bonds=5,
            rationale="Literature finding.",
            parent_baseline_electrolyte="2 M ZnSO4",
            reported_concentration=15.0,
            reported_concentration_unit="mM",
            is_literature_additive=True,
            provenance="online_mined",
        )
    ]
    st.session_state["ai_suggested_additives"] = [
        CandidateMolecule(
            name="D-Mannitol",
            smiles="O[C@@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO",
            similarity_score=0.95,
            similarity_metric="Tanimoto (Morgan R=2, Curated DB)",
            molecular_weight=182.17,
            logp=-3.0,
            logs=0.8,
            tpsa=121.38,
            hbd=6,
            hba=6,
            rotatable_bonds=5,
            rationale="Curated analogue.",
            parent_scaffold_name="D-Sorbitol",
            parent_baseline_electrolyte="2 M ZnSO4",
            is_literature_additive=False,
            provenance="curated",
        )
    ]

render_two_tier_card_deck(selected_target_salt="ZnSO4")
"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        at = AppTest.from_string(snippet, default_timeout=25.0).run()
        assert not at.exception

        # Initially collapsed -> lazy .open prevents card buttons from mounting
        btn_keys_closed = {b.key for b in at.button}
        assert "btn_formulate_t1_0" not in btn_keys_closed
        assert "btn_formulate_t2_0" not in btn_keys_closed

        # Open Tier 1 card deck, Tier 2 card deck, and Tier 1 detailed rationale expander
        for k in (
            "step2_tier1_card_deck_expander",
            "step2_tier2_card_deck_expander",
            "step2_tier1_detailed_rationale_expander",
        ):
            at.session_state[k] = True
            at.session_state["_expander_open_states"][k] = True
        at.run()
        assert not at.exception
        btn_keys_open = {b.key for b in at.button}
        assert "btn_formulate_t1_0" in btn_keys_open
        assert "btn_formulate_t2_0" in btn_keys_open

        # Switch UI language EN -> FR -> ZH -> EN: all 3 expanders must stay open!
        for lang in ("fr", "zh", "en"):
            at.session_state["app_language"] = lang
            at.session_state["_lang_changed_this_run"] = True
            at.run()
            assert not at.exception
            assert at.session_state["step2_tier1_card_deck_expander"] is True
            assert at.session_state["step2_tier2_card_deck_expander"] is True
            assert at.session_state["step2_tier1_detailed_rationale_expander"] is True
            assert at.session_state["step2_tier2_detailed_rationale_expander"] is False
            btn_keys_lang = {b.key for b in at.button}
            assert "btn_formulate_t1_0" in btn_keys_lang
            assert "btn_formulate_t2_0" in btn_keys_lang

        # Verify zero Streamlit deprecation warnings from ui/components.py
        st_deprecations = [
            str(w.message)
            for w in caught
            if "use_container_width" in str(w.message) or "components.v1.html" in str(w.message)
        ]
        assert not st_deprecations, f"Streamlit deprecation warnings found: {st_deprecations}"


# ---------------------------------------------------------------------------
# 7. Demo Empty-State Verified Sample Button & Reminder Opt-Out Flow
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_demo_empty_state_loads_verified_sample_and_reminder_opt_out():
    from streamlit.testing.v1 import AppTest

    pre_rep, pre_camp = _snapshot_output_dirs()

    snippet = """
import streamlit as st
from ui.components import (
    _render_post_extraction_reminder_dialog,
    is_formulation_reminder_hidden,
    render_two_tier_card_deck,
)

st.session_state.setdefault("app_language", "en")
st.session_state.setdefault("mined_literature_additives", [])
st.session_state.setdefault("ai_suggested_additives", [])

render_two_tier_card_deck(selected_target_salt="ZnSO4", is_demo=True)

if st.session_state.get("show_formulation_reminder_modal"):
    _render_post_extraction_reminder_dialog(is_demo_mode=True)
st.session_state["reminder_hidden_now"] = is_formulation_reminder_hidden()
"""
    at = AppTest.from_string(snippet, default_timeout=25.0).run()
    assert not at.exception
    assert at.session_state["reminder_hidden_now"] is False

    # Click Demo empty-state button -> loads verified CC BY 4.0 Sodium citrate (1.0 mM)
    at.button(key="btn_load_sample_candidates_t1").click().run()
    assert not at.exception
    t1 = at.session_state["mined_literature_additives"]
    assert len(t1) >= 1 and t1[0].name == "Sodium citrate"
    assert t1[0].provenance == "online_mined"
    assert t1[0].reported_concentration == pytest.approx(1.0)
    assert t1[0].logs is None

    # Open non-conflict workflow reminder modal, tick "Do not show again", click Go to Formulation
    at.session_state["show_formulation_reminder_modal"] = True
    at.session_state["has_merge_conflict_prompt"] = False
    at.run()
    assert not at.exception

    at.checkbox(key="chk_dont_show_formulation_reminder").set_value(True).run()
    assert not at.exception
    at.button(key="btn_reminder_modal_go_formulation").click().run()
    assert not at.exception

    assert at.session_state["hide_formulation_reminder"] is True
    assert at.session_state["reminder_hidden_now"] is True
    assert at.session_state["show_formulation_reminder_modal"] is False
    assert at.session_state["trigger_switch_to_formulation_tab"] is True

    post_rep, post_camp = _snapshot_output_dirs()
    assert post_rep == pre_rep and post_camp == pre_camp

