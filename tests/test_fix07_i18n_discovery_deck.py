"""
FIX-07 Regression Suite (Wave C i18n Part 1):
- D2a-01: Multi-Electrolyte Compatibility Matrix EN/FR/ZH localization, canonical `status_code` /
  `eff_code`, and badge CSS preservation (`badge-teal`, `badge-amber`, `badge-blue`) in FR/ZH
- D2a-04: 15 Delaney ESOL reasons in EN/FR/ZH, `fg_name_alcohol`, stripped English
  `"Outside ESOL domain"` in FR/ZH `hypothesis_esol_outside`, and localized dossier labels/tooltips/alt
- D2a-05: Step 2 Card Deck dynamic EN <-> FR <-> ZH switching on session-cached Tier 1 provenance
  rationale & Tier 2 compatibility notes, dropdown `Sim:`/`similarity_metric`, dialog labels, and
  localized `resolve_concentration_to_mM` unit warnings
- D2a-06 & D2b-06: `mining_stage_extracting` presence in EN/FR/ZH, zero `"mM mM"` double-unit
  in `extraction_success_toast` calls, and localized Tab 2 notices/badges/alt
- Strict 3-locale key, `{placeholder}`, and HTML-tag parity + UI McCabe CC < 25 check.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
from unittest.mock import patch

import pytest
from rdkit import Chem

from discovery.chem.compatibility import (
    COMPATIBILITY_MATRIX,
    COMPATIBILITY_MATRIX_CODES,
    PRIMARY_GROUP_PRIORITY,
    assess_electrolyte_compatibility,
    localize_candidate_compatibility_note,
    resolve_compatibility_status_code,
)
from discovery.chem.descriptors import is_esol_applicable
from discovery.chem.registry import SUPPORTED_SALTS
from localization import TRANSLATIONS, get_text
from models import (
    CandidateMolecule,
    Concentration,
    ElectrolyteCompatibilityDetail,
    ExtractedAdditive,
    PaperMetadata,
    ZincIonBatteryContext,
)
from optimization.concentration_anchor import resolve_concentration_to_mM
from ui.deck.candidate_state import format_tier_option
from ui.i18n import format_fg_label, format_similarity_metric

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCALES_DIR = ROOT_DIR / "locales"
PLACEHOLDER_RE = re.compile(r"\{[A-Za-z0-9_]+(?::[^}]+)?\}")
HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")


def _mccabe_cc(node: ast.AST) -> int:
    cc = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (ast.If, ast.For, ast.While, ast.With, ast.ExceptHandler, ast.IfExp, ast.comprehension),
        ):
            cc += 1
        elif isinstance(child, ast.BoolOp):
            cc += len(child.values) - 1
    return cc


# ---------------------------------------------------------------------------
# 1. Strict 3-Locale Parity & UI Complexity / Hygiene Gate
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_fix07_strict_three_locale_parity_and_ui_complexity():
    catalogs = {
        lang: json.loads((LOCALES_DIR / f"{lang}.json").read_text(encoding="utf-8"))
        for lang in ("en", "fr", "zh")
    }
    assert set(catalogs["en"]) == set(catalogs["fr"]) == set(catalogs["zh"])
    assert TRANSLATIONS["en"] == catalogs["en"]
    assert TRANSLATIONS["fr"] == catalogs["fr"]
    assert TRANSLATIONS["zh"] == catalogs["zh"]

    for key in catalogs["en"]:
        phs = [set(PLACEHOLDER_RE.findall(catalogs[lg][key])) for lg in ("en", "fr", "zh")]
        assert phs[0] == phs[1] == phs[2], f"Placeholder mismatch on '{key}': {phs}"
        tags = [sorted(HTML_TAG_RE.findall(catalogs[lg][key])) for lg in ("en", "fr", "zh")]
        assert tags[0] == tags[1] == tags[2], f"HTML tag mismatch on '{key}': {tags}"

    # No literal English "Outside ESOL domain" in FR/ZH hypothesis_esol_outside
    assert "Outside ESOL domain" not in catalogs["fr"]["hypothesis_esol_outside"]
    assert "Outside ESOL domain" not in catalogs["zh"]["hypothesis_esol_outside"]

    # mining_stage_extracting present in all 3 locales with [2/5]
    for lg in ("en", "fr", "zh"):
        assert "mining_stage_extracting" in catalogs[lg]
        assert "[2/5]" in catalogs[lg]["mining_stage_extracting"]
        # extraction_success_toast must not embed duplicate literal "mM"
        assert "mM" not in catalogs[lg]["extraction_success_toast"]

    # All modified UI files stay strictly below CC <= 25 with zero deprecated Streamlit calls
    ui_targets = [
        ROOT_DIR / "ui" / "i18n.py",
        ROOT_DIR / "ui" / "deck" / "dossier.py",
        ROOT_DIR / "ui" / "deck" / "candidate_state.py",
        ROOT_DIR / "ui" / "deck" / "card_deck.py",
        ROOT_DIR / "ui" / "deck" / "dialogs.py",
        ROOT_DIR / "ui" / "tabs" / "tab2_discovery.py",
    ]
    for path in ui_targets:
        src = path.read_text(encoding="utf-8")
        assert "use_container_width" not in src
        assert "st.components.v1" not in src
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                cc = _mccabe_cc(node)
                assert cc <= 25, f"{path.name}::{node.name} has CC={cc} (> 25)"


# ---------------------------------------------------------------------------
# 2. D2a-01: Multi-Electrolyte Compatibility Matrix (EN/FR/ZH) & Badge Codes
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_fix07_compatibility_matrix_trilingual_and_canonical_codes():
    assert set(COMPATIBILITY_MATRIX_CODES.keys()) == set(PRIMARY_GROUP_PRIORITY) | {"general"}
    assert set(COMPATIBILITY_MATRIX.keys()) == set(COMPATIBILITY_MATRIX_CODES.keys())

    # Thiourea (thiocarbonyl): ZnSO4 validated, Zn(OTf)2 highly_compatible, Zn(ClO4)2 compatible, ZnCl2 caution
    thiourea = Chem.MolFromSmiles("C(=S)(N)N")
    notes_by_lang = {}
    bds_by_lang = {}
    for lang in ("en", "fr", "zh"):
        note, bd = assess_electrolyte_compatibility(thiourea, baseline_electrolyte="2 M ZnSO4", lang=lang)
        notes_by_lang[lang] = note
        bds_by_lang[lang] = bd
        assert set(bd.keys()) == set(SUPPORTED_SALTS)
        assert bd["ZnSO4"].status_code == "validated"
        assert bd["ZnSO4"].eff_code == "high"
        assert bd["Zn(OTf)2"].status_code == "highly_compatible"
        assert bd["Zn(OTf)2"].eff_code == "high"
        assert bd["Zn(ClO4)2"].status_code == "compatible"
        assert bd["Zn(ClO4)2"].eff_code == "moderate"
        assert bd["ZnCl2"].status_code == "caution"
        assert bd["ZnCl2"].eff_code == "conditional"
        for salt in SUPPORTED_SALTS:
            assert resolve_compatibility_status_code(bd[salt]) == bd[salt].status_code

    # Localized text differs genuinely across EN/FR/ZH while English matches default
    assert notes_by_lang["fr"] != notes_by_lang["en"]
    assert notes_by_lang["zh"] != notes_by_lang["en"]
    assert bds_by_lang["fr"]["ZnSO4"].status == "Validé"
    assert bds_by_lang["zh"]["ZnSO4"].status == "已验证"
    assert bds_by_lang["fr"]["ZnCl2"].status == "Prudence / Conditionnel"
    assert bds_by_lang["zh"]["ZnCl2"].status == "谨慎 / 有条件适用"
    assert bds_by_lang["fr"]["ZnCl2"].notes != bds_by_lang["en"]["ZnCl2"].notes
    assert bds_by_lang["zh"]["ZnCl2"].notes != bds_by_lang["en"]["ZnCl2"].notes

    # Legacy ElectrolyteCompatibilityDetail without status_code still resolves cleanly
    legacy_caution = ElectrolyteCompatibilityDetail(
        salt="ZnCl2",
        status="Prudence / Conditionnel",
        expected_effectiveness="Conditionnelle",
        notes="Test",
    )
    assert resolve_compatibility_status_code(legacy_caution) == "caution"

    # Unspecified baseline summary localizes across all 3 languages
    u_en, _ = assess_electrolyte_compatibility(thiourea, baseline_electrolyte=None, lang="en")
    u_fr, _ = assess_electrolyte_compatibility(thiourea, baseline_electrolyte=None, lang="fr")
    u_zh, _ = assess_electrolyte_compatibility(thiourea, baseline_electrolyte=None, lang="zh")
    assert "Parent electrolyte not specified" in u_en
    assert "non spécifié" in u_fr
    assert "未指定" in u_zh


# ---------------------------------------------------------------------------
# 3. D2a-04: Delaney ESOL Reasons (EN/FR/ZH) & fg_name_alcohol
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_fix07_esol_reasons_trilingual_and_fg_name_alcohol():
    # Missing fg_name_alcohol now resolves cleanly in all 3 locales
    assert format_fg_label("alcohol", lang="en") == "Alcohol"
    assert format_fg_label("alcohol", lang="fr") == "Alcool"
    assert format_fg_label("alcohol", lang="zh") == "醇类"

    cases = [
        (None, None),                                                                           # valid_smiles
        ("NOT_VALID", None),                                                                    # valid_smiles
        ("[Na+].[Cl-]", None),                                                                  # ionic_salt
        ("CCO.O", None),                                                                        # neutral_hydrate
        ("CCO.CC(=O)O", None),                                                                  # multicomponent
        ("O", None),                                                                            # inorganic
        ("[Cu+2].[O-]S(=O)(=O)[O-]", None),                                                     # ionic / metal
        ("[Fe](C)(C)", None),                                                                   # metal_inorganic
        ("CC[N+](CC)(CC)CC", None),                                                             # charged_ion
        ("C[N+](C)(C)CC(=O)[O-]", None),                                                        # zwitterion_ionic
        ("O=C=O", None),                                                                        # volatile_gas
        ("CCC", None),                                                                          # light_hydrocarbon
        ("NCC(=O)O", None),                                                                     # aqueous_zwitterion
        ("O=P(O)(O)OC1C(OP(=O)(O)O)C(OP(=O)(O)O)C(OP(=O)(O)O)C(OP(=O)(O)O)C1OP(=O)(O)O", None),  # high_mw
        ("OCC(O)CO", -12.0),                                                                    # logs_too_low
        ("OCC(O)CO", 2.0),                                                                      # logs_exceeds_water
    ]
    for smi, logs in cases:
        ok_en, r_en = is_esol_applicable(smi, logs, lang="en")
        ok_fr, r_fr = is_esol_applicable(smi, logs, lang="fr")
        ok_zh, r_zh = is_esol_applicable(smi, logs, lang="zh")
        assert ok_en is False and ok_fr is False and ok_zh is False
        assert r_en and r_fr and r_zh
        assert r_fr != r_en, f"FR ESOL reason stayed English for {smi!r}: {r_fr}"
        assert r_zh != r_en, f"ZH ESOL reason stayed English for {smi!r}: {r_zh}"
        assert "outside esol domain" not in r_fr.lower()
        assert "outside esol domain" not in r_zh.lower()
        assert "valid smiles required" not in r_fr.lower()
        assert "valid smiles required" not in r_zh.lower()


# ---------------------------------------------------------------------------
# 4. D2a-05: Unit Warning, Tier 2 Option Formatting & Dynamic Card Switching
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_fix07_unit_warning_and_tier2_option_localization():
    _, _, _, is_mol_fr, warn_fr = resolve_concentration_to_mM(2.0, "wt%", fallback_conc_mM=10.0, lang="fr")
    _, _, _, is_mol_zh, warn_zh = resolve_concentration_to_mM(2.0, "wt%", fallback_conc_mM=10.0, lang="zh")
    _, _, _, is_mol_z0, warn_z0_zh = resolve_concentration_to_mM(0.0, "mM", fallback_conc_mM=10.0, lang="zh")
    assert not is_mol_fr and not is_mol_zh and not is_mol_z0
    assert warn_fr is not None and "non convertible" in warn_fr and "wt%" in warn_fr
    assert warn_zh is not None and "无法换算的浓度单位" in warn_zh and "wt%" in warn_zh
    assert warn_z0_zh is not None and "0 mM" in warn_z0_zh and "10 mM" in warn_z0_zh

    cand_t2 = CandidateMolecule(
        name="Citric Acid",
        smiles="C(C(=O)O)C(CC(=O)O)(C(=O)O)O",
        similarity_score=0.52,
        similarity_metric="Tanimoto (Morgan R=2, Curated DB, Core-Standardized) (below threshold fallback)",
        molecular_weight=192.12,
        logp=-1.25,
        logs=0.085,
        tpsa=132.13,
        hbd=4,
        hba=7,
        rotatable_bonds=5,
        rationale="Analogue.",
        parent_baseline_electrolyte="2 M ZnSO4",
        electrolyte_compatibility_note=get_text("compat_summary_znso4_carboxylate", lang="en"),
        is_literature_additive=False,
        provenance="curated",
    )
    opt_en = format_tier_option("tier2", cand_t2, cur_lang="en")
    opt_fr = format_tier_option("tier2", cand_t2, cur_lang="fr")
    opt_zh = format_tier_option("tier2", cand_t2, cur_lang="zh")
    assert "Sim: 0.52" in opt_en and "Curated DB" in opt_en and "below threshold fallback" in opt_en
    assert "Sim.: 0.52" in opt_fr and "Base curée" in opt_fr and "repli sous seuil" in opt_fr
    assert "相似度: 0.52" in opt_zh and "精选库" in opt_zh and "低于阈值回退" in opt_zh
    assert "PubChem en direct" in format_similarity_metric("Tanimoto (Morgan R=2, PubChem Live)", lang="fr")
    assert "PubChem 实时" in format_similarity_metric("Tanimoto (Morgan R=2, PubChem Live)", lang="zh")

    # Cached compatibility note dynamically localizes across EN/FR/ZH
    c_fr = localize_candidate_compatibility_note(cand_t2, lang="fr")
    c_zh = localize_candidate_compatibility_note(cand_t2, lang="zh")
    assert "Validé pour la chimie sulfate" in c_fr
    assert "已在硫酸盐体系验证" in c_zh


@pytest.mark.ui
def test_fix07_dossier_badges_and_cached_deck_dynamic_language_switch():
    """Switching EN -> FR -> ZH updates session-cached Tier 1/Tier 2 cards, dossier compatibility,
    badge colors (badge-teal / badge-amber / badge-blue), and ESOL reasons without re-running discovery."""
    from streamlit.testing.v1 import AppTest

    snippet = """
import streamlit as st
from models import CandidateMolecule
from ui.components import render_two_tier_card_deck

if "seeded" not in st.session_state:
    st.session_state["seeded"] = True
    st.session_state["app_language"] = "en"
    st.session_state["mined_literature_additives"] = [
        CandidateMolecule(
            name="Thiourea",
            smiles="C(=S)(N)N",
            similarity_score=1.0,
            similarity_metric="Direct Literature Extraction",
            molecular_weight=76.12,
            logp=-0.95,
            logs=-0.25,
            tpsa=32.09,
            hbd=2,
            hba=2,
            rotatable_bonds=0,
            rationale="Extracted from literature paper: Planar Zn Deposition with Thiourea",
            parent_baseline_electrolyte="2 M ZnSO4",
            reported_concentration=2.0,
            reported_concentration_unit="wt%",
            is_literature_additive=True,
            provenance="online_mined",
        ),
        CandidateMolecule(
            name="Sodium citrate",
            smiles="[Na+].[Na+].[Na+].O=C([O-])CC(O)(C(=O)[O-])CC(=O)[O-]",
            similarity_score=1.0,
            similarity_metric="Direct Literature Finding",
            molecular_weight=258.07,
            logp=-14.24,
            logs=None,
            tpsa=140.62,
            hbd=1,
            hba=7,
            rotatable_bonds=5,
            rationale="Direct literature finding: Sodium citrate (1.0 mM) in 2 M ZnSO4.",
            parent_baseline_electrolyte="2 M ZnSO4",
            reported_concentration=1.0,
            reported_concentration_unit="mM",
            is_literature_additive=True,
            provenance="online_mined",
        ),
    ]
    st.session_state["ai_suggested_additives"] = [
        CandidateMolecule(
            name="Ethanol",
            smiles="CCO",
            similarity_score=0.61,
            similarity_metric="Tanimoto (Morgan R=2, PubChem Live)",
            molecular_weight=46.07,
            logp=-0.31,
            logs=0.5,
            tpsa=20.23,
            hbd=1,
            hba=1,
            rotatable_bonds=0,
            rationale="Analogue.",
            parent_scaffold_name="Thiourea",
            parent_baseline_electrolyte="2 M ZnSO4",
            electrolyte_compatibility_note="Validated for sulfate chemistry; verify compatibility before using in other electrolytes; evaluate electrolyte-specific solvation and interphase behavior.",
            is_literature_additive=False,
            provenance="curated",
        )
    ]
    st.session_state["suggested_candidates"] = list(st.session_state["ai_suggested_additives"])
    st.session_state["_expander_open_states"] = {
        "step2_tier1_card_deck_expander": True,
        "step2_tier2_card_deck_expander": True,
        "step2_tier1_detailed_rationale_expander": True,
        "step2_tier2_detailed_rationale_expander": True,
    }
    for k in (
        "step2_tier1_card_deck_expander",
        "step2_tier2_card_deck_expander",
        "step2_tier1_detailed_rationale_expander",
        "step2_tier2_detailed_rationale_expander",
    ):
        st.session_state[k] = True

render_two_tier_card_deck(selected_target_salt="ZnSO4")
"""
    at = AppTest.from_string(snippet, default_timeout=30.0).run()
    assert not at.exception

    # Switch to French without mutating cached candidates
    at.session_state["app_language"] = "fr"
    at.session_state["_lang_changed_this_run"] = True
    at.run()
    assert not at.exception
    md_fr = "\n".join(str(m.value) for m in at.markdown)
    # Tier 1 cached provenance rationale & Tier 2 source badge + compatibility note localized dynamically
    assert "Extrait de l&#x27;article scientifique" in md_fr
    assert "Planar Zn Deposition with Thiourea" in md_fr
    assert "Résultat direct de la littérature" in md_fr
    assert "Recherche PubChem en direct" in md_fr
    assert "Validé pour la chimie sulfate" in md_fr
    # Badge CSS preserved for Thiourea in FR: Validé -> badge-teal, Prudence / Conditionnel -> badge-amber, Compatible -> badge-blue
    assert '<span class="badge-tag badge-teal">Validé</span>' in md_fr
    assert '<span class="badge-tag badge-amber">Prudence / Conditionnel</span>' in md_fr
    assert '<span class="badge-tag badge-blue">Compatible</span>' in md_fr
    # Alcohol functional group badge localized for Ethanol in Tier 2 dossier
    assert ">Alcool</span>" in md_fr
    # Non-molar wt% unit warning localized in FR
    assert any("non convertible" in str(w.value) for w in at.warning)

    # Switch to Chinese without mutating cached candidates
    at.session_state["app_language"] = "zh"
    at.session_state["_lang_changed_this_run"] = True
    at.run()
    assert not at.exception
    md_zh = "\n".join(str(m.value) for m in at.markdown)
    assert "提取自学术文献：Planar Zn Deposition with Thiourea" in md_zh
    assert "文献直接报道：Sodium citrate" in md_zh
    assert "PubChem 实时检索" in md_zh
    assert "已在硫酸盐体系验证" in md_zh
    assert '<span class="badge-tag badge-teal">已验证</span>' in md_zh
    assert '<span class="badge-tag badge-amber">谨慎 / 有条件适用</span>' in md_zh
    assert '<span class="badge-tag badge-blue">兼容</span>' in md_zh
    assert ">醇类</span>" in md_zh
    assert any("无法换算的浓度单位" in str(w.value) for w in at.warning)


# ---------------------------------------------------------------------------
# 5. D2a-06 & D2b-06: Double-Unit Toast Fix & Offline mining_stage_extracting
# ---------------------------------------------------------------------------

@pytest.mark.ui
def test_fix07_tab2_no_double_unit_toast_and_mining_stage_extracting():
    """Verify zero 'mM mM' double units across extraction_success_toast paths and
    no raw 'mining_stage_extracting' key leak on offline search across EN/FR/ZH."""
    from streamlit.testing.v1 import AppTest

    snippet = """
import streamlit as st
from models import Concentration, ExtractedAdditive, ZincIonBatteryContext
from ui.tabs.tab2_discovery import _build_first_extracted_notice

adds = [
    ExtractedAdditive(
        name="Trehalose",
        smiles="OCC1OC(OC2OC(CO)C(O)C(O)C2O)C(O)C(O)C1O",
        optimal_concentration=Concentration(value=10.0, unit="mM", raw_text="10.0 mM"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    ),
    ExtractedAdditive(
        name="Glycine",
        smiles="NCC(=O)O",
        optimal_concentration=None,
        battery_context=ZincIonBatteryContext(baseline_electrolyte="Unspecified / Not reported"),
    ),
    ExtractedAdditive(
        name="Citrate",
        smiles="[Na+].[Na+].[Na+].O=C([O-])CC(O)(C(=O)[O-])CC(=O)[O-]",
        optimal_concentration=Concentration(value=2.0, unit="wt%", raw_text="2.0 wt%"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    ),
]

out = {}
for lang in ("en", "fr", "zh"):
    st.session_state["app_language"] = lang
    out[lang] = [_build_first_extracted_notice(a) for a in adds]
st.session_state["notices"] = out
"""
    at = AppTest.from_string(snippet, default_timeout=25.0).run()
    assert not at.exception
    notices = at.session_state["notices"]
    for lang in ("en", "fr", "zh"):
        molar_msg, default_msg, wt_msg = notices[lang]
        assert "mM mM" not in molar_msg, f"Double unit in {lang} molar toast: {molar_msg}"
        assert "10.0 mM" in molar_msg
        assert "mM mM" not in default_msg, f"Double unit in {lang} default toast: {default_msg}"
        assert "mM mM" not in wt_msg and "wt% mM" not in wt_msg, f"Bad unit in {lang} wt% toast: {wt_msg}"
        assert "2 wt%" in wt_msg
        if lang != "en":
            assert "Unspecified" not in default_msg
            assert "(default)" not in default_msg

    # Verify offline online-search execution in FR renders localized mining_stage_extracting (never raw key)
    paper = PaperMetadata(
        paper_id="W_OFF_1",
        title="Thiourea Additive in ZnSO4",
        authors=["A. Researcher"],
        year=2024,
        venue="Batteries",
        doi="10.3390/batteries10030097",
        abstract="10 mM thiourea in 2 M ZnSO4.",
    )
    add_obj = ExtractedAdditive(
        name="Thiourea",
        smiles="C(=S)(N)N",
        optimal_concentration=Concentration(value=10.0, unit="mM", raw_text="10 mM"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
        extraction_method="heuristic",
    )
    t1_c = CandidateMolecule(
        name="Thiourea",
        smiles="C(=S)(N)N",
        similarity_score=1.0,
        molecular_weight=76.12,
        logp=-0.95,
        logs=-0.25,
        tpsa=32.09,
        hbd=2,
        hba=2,
        rotatable_bonds=0,
        rationale="Direct literature extraction.",
        is_literature_additive=True,
    )

    def _fake_batch(self, papers, batch_size=5, batch_callback=None):
        res = [{"paper": papers[0], "additive": add_obj, "additives": [add_obj]}]
        if batch_callback is not None:
            batch_callback(1, 1, papers, res)
        return res

    with (
        patch("discovery.search.SemanticScholarClient.search_papers", return_value=[paper]),
        patch("discovery.extractor.PaperExtractor.extract_batch_from_papers", _fake_batch),
        patch(
            "discovery.literature_engine.LiteratureDiscoveryEngine.generate_two_tier_candidates",
            return_value=([t1_c], []),
        ),
    ):
        at_app = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=35.0)
        at_app.session_state["app_language"] = "fr"
        at_app.session_state["gemini_key_cleared"] = True
        at_app.session_state["gemini_api_key"] = ""
        at_app.run()
        assert not at_app.exception

        at_app.text_input(key="lit_search_query_input").set_value("thiourea zinc")
        at_app.button(key="lit_search_submit_btn").click().run()
        assert not at_app.exception
        all_md = "\n".join(str(m.value) for m in at_app.markdown)
        assert "mining_stage_extracting" not in all_md
        assert "Extraction heuristique hors ligne" in all_md
        assert "Articles 1–1 / 1" in all_md
