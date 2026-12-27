"""
Fast Offline Unit Tests Extracted from Legacy `tests/test_ui.py` (`A8-07`, `A7-09`, `A8-08`).

Covers pure non-UI logic without instantiating `AppTest` or importing `app.py`:
- Export engine OpenXML (.xlsx / .docx) & literature dossier (.csv / .xlsx) generation
- Trilingual EN/FR/ZH localization parity & phrasing contracts
- Chemical formula normalization & IUPAC anti-mangling guards (`discovery.formula_utils`)
- Additive importer multi-format parsing, condition-aware deduplication & zero-fabrication checks
- Candidate provenance detection (`ui.i18n.get_candidate_provenance`)
- Theme configuration, `ui.styles.CUSTOM_CSS` & `assets/logo.svg` visual hygiene
- GitHub Actions workflows (`.github/workflows/keep-alive.yml`, `ci.yml`) & `prepare_release.py`
- Repo-wide Streamlit 1.68 deprecation & accessibility AST guardrails
"""

from __future__ import annotations

import ast
import io
import json
import re
import tomllib
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_export_engine_formats_generation():
    """Validate OpenXML (.xlsx, .docx), formatted text (.txt), and literature dossier exports."""
    from export_engine import (
        generate_dispensing_schedule_docx,
        generate_dispensing_schedule_txt,
        generate_dispensing_schedule_xlsx,
        generate_mined_literature_csv,
        generate_mined_literature_xlsx,
    )
    from models import (
        Concentration,
        DispensingSchedule,
        ExtractedAdditive,
        PaperMetadata,
        RoboticVial,
        ZincIonBatteryContext,
    )

    vials = [
        RoboticVial(
            vial_id="A1",
            rack_format="opentrons_24_tuberack_generic_2ml_screwcap",
            row="A",
            col=1,
            additive_conc_mM=25.0,
            salt_conc_M=2.0,
            target_volume_uL=1000.0,
            additive_stock_uL=200.0,
            salt_stock_uL=500.0,
            water_uL=300.0,
            warnings=[],
            slot=1,
            aspiration_rate_ul_s=50.0,
            dispense_rate_ul_s=50.0,
        )
    ]
    sched = DispensingSchedule(
        schedule_id="SCHED_001",
        target_electrolyte_salt="Zn(OTf)2",
        electrolyte_adjustment_rationale="Solvation sheath screening",
        rack_format="opentrons_24_tuberack_generic_2ml_screwcap",
        total_vials=1,
        total_volume_per_vial_uL=1000.0,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=4.0,
        salt_stock_name="Zn(OTf)2 4M Stock",
        vials=vials,
        warnings=[],
        ot2_deck_slot=1,
        default_aspiration_rate_ul_s=50.0,
        default_dispense_rate_ul_s=50.0,
    )

    xlsx_bytes = generate_dispensing_schedule_xlsx(sched)
    assert len(xlsx_bytes) > 0
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as z:
        assert "[Content_Types].xml" in z.namelist()
        ET.fromstring(z.read("xl/worksheets/sheet1.xml"))

    docx_bytes = generate_dispensing_schedule_docx(sched)
    assert len(docx_bytes) > 0
    with zipfile.ZipFile(io.BytesIO(docx_bytes)) as z:
        assert "word/document.xml" in z.namelist()
        ET.fromstring(z.read("word/document.xml"))

    txt_str = generate_dispensing_schedule_txt(sched)
    assert "OPENTRONS OT-2 ROBOTIC DISPENSING SCHEDULE" in txt_str
    assert "SCHED_001" in txt_str

    # Mined literature CSV & XLSX dossier exports (using synthetic fixture metadata)
    sample_paper = PaperMetadata(
        paper_id="syn_exp_01",
        title="Synthetic Trehalose Electrolyte Study",
        authors=["Test Researcher A", "Test Researcher B"],
        year=2025,
        venue="Synthetic Electrochemistry Journal",
        doi="10.5555/test-zib-exp-0001",
        open_access_pdf_url="https://example.invalid/papers/syn_exp_01.pdf",
        citation_count=42,
        abstract="Trehalose additive at 15 mM stabilizes 2 M ZnSO4 electrolyte.",
    )
    sample_add = ExtractedAdditive(
        name="Trehalose",
        smiles="C(C1C(C(C(C(O1)OC2C(C(C(C(O2)CO)O)O)O)O)O)O)O",
        optimal_concentration=Concentration(value=15.0, unit="mM", raw_text="15 mM"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
        primary_mechanisms=["Dendrite suppression", "Water structure modification"],
        mechanism_summary="Suppress Zn dendrites via hydrogen bonding",
    )
    records = [{"paper": sample_paper, "additive": sample_add}]
    csv_out = generate_mined_literature_csv(records)
    assert "Trehalose" in csv_out
    assert "10.5555/test-zib-exp-0001" in csv_out
    assert "https://doi.org/10.5555/test-zib-exp-0001" in csv_out
    assert "https://example.invalid/papers/syn_exp_01.pdf" in csv_out
    assert "15 mM" in csv_out
    assert "2 M ZnSO4" in csv_out

    lit_xlsx = generate_mined_literature_xlsx(records)
    assert isinstance(lit_xlsx, bytes) and len(lit_xlsx) > 100

    batch_records = [
        {
            "filename": "synthetic_manuscript.pdf",
            "additive": sample_add,
            "suggested_analogue": None,
            "summary": "Extracted from synthetic test manuscript",
        }
    ]
    assert "synthetic_manuscript.pdf" in generate_mined_literature_csv(batch_records)
    assert len(generate_mined_literature_xlsx(batch_records)) > 100


def test_batch_pdf_trilingual_localization_parity():
    """Verify all batch PDF keys are translated across English, French, and Chinese with 100% parity."""
    from localization import TRANSLATIONS

    batch_pdf_keys = [
        "subtab_online_search",
        "subtab_batch_pdf",
        "sec_batch_pdf_title",
        "sec_batch_pdf_desc",
        "batch_pdf_online_opt_notice",
        "get_free_gemini_key_link",
        "upload_batch_pdf_label",
        "upload_batch_pdf_help",
        "btn_process_batch_pdfs",
        "btn_load_sample_pdf",
        "btn_load_sample_pdf_help",
        "batch_pdf_progress_text",
        "batch_pdf_success_notice",
        "batch_summary_title",
        "batch_summary_caption",
        "col_pdf_filename",
        "col_pdf_additive",
        "col_pdf_formula",
        "col_pdf_concentration",
        "col_pdf_baseline_salt",
        "col_pdf_mechanism",
        "col_pdf_suggested_additive",
        "btn_apply_pdf_additive",
        "btn_apply_pdf_additive_help",
        "btn_apply_suggested_pdf_additive",
        "btn_apply_suggested_pdf_additive_help",
        "sec_suggested_additives_db",
        "suggested_additive_notice_db",
        "no_additive_identified_title",
        "no_additive_identified_desc",
        "suggested_analogue_card_label",
        "engine_status_gemini_active",
        "engine_status_offline_heuristic",
        "gemini_api_key_label",
        "gemini_api_key_help",
        "btn_save_key",
        "btn_clear_uploaded_pdfs",
        "btn_clear_uploaded_pdfs_help",
        "batch_pdf_cleared_notice",
        "no_pdf_uploaded_tip",
        "no_pdf_uploaded_tip_custom",
    ]
    for lang in ("en", "fr", "zh"):
        assert lang in TRANSLATIONS
        for k in batch_pdf_keys:
            assert k in TRANSLATIONS[lang], f"Key '{k}' missing from '{lang}'"
            assert len(TRANSLATIONS[lang][k]) > 0


def test_step2_trilingual_localization_parity():
    """Verify 100% trilingual dictionary parity across EN/FR/ZH for Step 2 rationale & provenance keys."""
    from localization import TRANSLATIONS, get_text

    keys_to_verify = [
        "ai_suggestion_rationale_title",
        "rationale_parent_anchor_label",
        "rationale_functional_motifs_label",
        "rationale_physical_hypothesis_label",
        "rationale_anchored_to",
        "fg_rationale_polyol",
        "fg_rationale_amide_urea",
        "fg_rationale_thiocarbonyl",
        "fg_rationale_quaternary_ammonium",
        "fg_rationale_sulfoxide",
        "fg_rationale_ether_polyether",
        "fg_rationale_carboxylate",
        "fg_rationale_general",
        "hypothesis_high_solubility",
        "hypothesis_esol_capped",
        "metric_assumed_baseline",
        "unspecified_in_upload_tag",
        "standard_ref_label",
        "in_salt_label",
        "fg_name_polyol",
        "fg_name_amide_urea",
        "fg_name_thiocarbonyl",
        "fg_name_quaternary_ammonium",
        "fg_name_sulfoxide",
        "fg_name_ether_polyether",
        "fg_name_carboxylate",
        "fg_name_general",
        "provenance_uploaded",
        "provenance_online_mined",
        "provenance_batch_pdf",
        "provenance_curated",
        "card_provenance_label",
    ]
    for lang in ("en", "fr", "zh"):
        assert lang in TRANSLATIONS
        for k in keys_to_verify:
            assert k in TRANSLATIONS[lang], f"Key '{k}' missing from '{lang}'"
            val = get_text(k, lang=lang, parent="TestParent", score="0.90", ceiling=50.0, salt="2 M ZnSO4")
            assert not val.startswith("[") and len(val) > 0


def test_post_extraction_reminder_modal_localization():
    """Verify modal keys exist in EN/FR/ZH and never hardcode 'Step 1' / 'Step 2'."""
    from localization import get_text

    keys = [
        "modal_extraction_complete_title",
        "modal_extraction_complete_body",
        "modal_merge_conflict_notice",
        "modal_merge_mode_label",
        "modal_dont_show_again",
        "modal_btn_got_it",
        "modal_btn_go_formulation",
        "modal_merge_conflict_title",
        "modal_btn_confirm_merge",
    ]
    for lang in ("en", "fr", "zh"):
        for k in keys:
            val = get_text(k, lang=lang, existing_count=2, new_count=1)
            assert val and not val.startswith("[")
            if "title" in k or "body" in k or "notice" in k:
                val_lower = val.lower()
                for forbidden in ("step 1", "step 2", "étape 1", "étape 2", "步骤 1", "步骤1", "步骤 2", "步骤2"):
                    assert forbidden not in val_lower, f"Forbidden '{forbidden}' in {k} ({lang})"

    assert "Electrolyte Formulation & Planning" in get_text("modal_extraction_complete_body", lang="en")
    assert "Formulation & Planification d'Électrolyte" in get_text("modal_extraction_complete_body", lang="fr")
    assert "电解液配方与实验规划" in get_text("modal_extraction_complete_body", lang="zh")


def test_step1_and_batch_localization_contracts():
    """Verify Step 1 search tiers, Gemini quota text, guardrail tips, and ESOL tooltip cleanliness."""
    from localization import get_text

    for lang in ("en", "fr", "zh"):
        # Clean Step 1 headings (no stale Solubility Limits wording)
        assert "Solubility Limits" not in get_text("tab_step1", lang=lang)
        assert "Solubility Limits" not in get_text("tab2_title", lang=lang)
        assert "Delaney ESOL 80%" not in get_text("tab2_desc", lang=lang)

        # Time-less depth tier labels
        for tier in (25, 50, 100, 150):
            lbl = get_text(f"depth_tier_{tier}", lang=lang)
            assert not lbl.startswith("[")
            assert "~" not in lbl and "30s" not in lbl and "min" not in lbl

        # Batch guardrail & refreshed Gemini model-tier / AI Studio quota copy (FIX-03)
        assert "25" in get_text("pdf_batch_guardrail_tip", lang=lang)
        pop_help = get_text("gemini_popover_button_help", lang=lang)
        assert "5" in pop_help and "AI Studio" in pop_help
        quota_html = get_text("gemini_quota_card_html", lang=lang)
        assert "5" in quota_html and "15" in quota_html and "AI Studio" in quota_html
        assert "Helium" in quota_html and "Neon" in quota_html and "Carbon" in quota_html
        for retired_txt in ("gemini-2.5-flash", "4 Argon", "3.1 Pro", "3.8 Flash"):
            assert retired_txt not in quota_html
        assert "gemini-2.5-flash" not in get_text("gemini_model_custom_placeholder", lang=lang)
        assert "1/5" in get_text("mining_stage_retrieval", lang=lang)
        assert "5/5" in get_text("mining_stage_finalizing", lang=lang)

        # Custom-mode empty PDF tip must not mention Demo-only benchmark button
        assert "Load Benchmark Sample PDF" not in get_text("no_pdf_uploaded_tip_custom", lang=lang)

        # Clean ESOL tooltip text without double spaces or space before period
        raw_esol = f"{get_text('esol_callout_title', lang=lang)} {get_text('esol_callout_body', lang=lang, ceiling=15.0)}"
        clean = re.sub(r"</?(?:strong|em|b|i)\b[^>]*>", "", raw_esol, flags=re.IGNORECASE)
        clean = re.sub(r"(?:<br\s*/?>\s*){2,}", "\n\n", clean, flags=re.IGNORECASE)
        clean = re.sub(r"<br\s*/?>", "\n", clean, flags=re.IGNORECASE)
        clean = re.sub(r"<[^>]+>", "", clean)
        clean = re.sub(r"[ \t]+", " ", clean)
        clean = re.sub(r" *\n *", "\n", clean).strip()
        assert "  " not in clean and " ." not in clean and "\n\n" in clean


def test_fix03_gemini_presets_and_legacy_model_migration_unit():
    """Verify FIX-03 5-preset+Custom lineup order and legacy session model migration shim."""
    from ui.tabs.tab2_discovery import (
        _get_active_gemini_model,
        _get_gemini_model_options_map,
        _migrate_legacy_gemini_model,
    )

    opts_map = _get_gemini_model_options_map()
    assert list(opts_map.values()) == [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-helium",
        "gemini-4-neon",
        "gemini-4-carbon",
        "custom",
    ]

    for legacy_id, target_id in (
        ("gemini-4-argon", "gemini-4-carbon"),
        ("gemini-3.1-pro", "gemini-4-neon"),
        ("gemini-3.1-pro-preview", "gemini-4-neon"),
        ("gemini-3.8-flash", "gemini-helium"),
        ("gemini-2.5-flash", "gemini-3.5-flash-lite"),
        ("gemini-2.5-flash-lite", "gemini-3.5-flash-lite"),
        ("gemini-2.5-pro", "gemini-4-neon"),
        ("gemini-2.5-pro-exp-03-25", "gemini-4-neon"),
        ("gemini-2.5-flash-preview-09-2025", "gemini-3.5-flash-lite"),
        ("", "gemini-3.5-flash-lite"),
        (None, "gemini-3.5-flash-lite"),
    ):
        assert _migrate_legacy_gemini_model(legacy_id) == target_id

    # Active presets & custom models pass through unchanged
    for keep_id in (
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-helium",
        "gemini-4-neon",
        "gemini-4-carbon",
        "gemini-4-hydrogen",
        "gemma-4-31b-it",
    ):
        assert _migrate_legacy_gemini_model(keep_id) == keep_id

    # _get_active_gemini_model migrates in-place inside session mapping
    ss = {"gemini_selected_model": "gemini-4-argon"}
    assert _get_active_gemini_model(ss) == "gemini-4-carbon"
    assert ss["gemini_selected_model"] == "gemini-4-carbon"


def test_universal_conventional_chemical_formulas():
    """Verify conventional inorganic formula ordering and Hill organic formulas without importing app.py."""
    from discovery.formula_utils import (
        format_chem_formula,
        get_chemical_formula,
        normalize_formula_to_conventional,
    )

    assert get_chemical_formula(smiles="[Li+].[Cl-]", name="Lithium chloride") == "LiCl"
    assert get_chemical_formula(smiles="[Li+].[Cl-]") == "LiCl"
    assert get_chemical_formula(name="Lithium chloride") == "LiCl"
    assert get_chemical_formula(smiles="[Na+].[Cl-]") == "NaCl"
    assert get_chemical_formula(smiles="[K+].[Cl-]") == "KCl"
    assert get_chemical_formula(smiles="[Zn+2].[Cl-].[Cl-]") == "ZnCl₂"
    assert get_chemical_formula(smiles="[Zn+2].[O-]S(=O)(=O)[O-]") == "ZnSO₄"
    assert get_chemical_formula(smiles="[Mg+2].[O-]S(=O)(=O)[O-]") == "MgSO₄"
    assert get_chemical_formula(smiles="[Na+].[OH-]") == "NaOH"
    assert get_chemical_formula(smiles="[NH4+].[Cl-]") == "NH₄Cl"

    for raw, expected in [
        ("ClLi", "LiCl"),
        ("ClNa", "NaCl"),
        ("ClK", "KCl"),
        ("Cl2Zn", "ZnCl₂"),
        ("O4SZn", "ZnSO₄"),
        ("MgO4S", "MgSO₄"),
        ("FNa", "NaF"),
        ("BrK", "KBr"),
        ("ILi", "LiI"),
        ("C6H12O6", "C₆H₁₂O₆"),
    ]:
        assert normalize_formula_to_conventional(raw) == expected

    assert format_chem_formula("ClLi") == "LiCl"
    assert format_chem_formula("Cl2Zn") == "ZnCl₂"
    assert format_chem_formula("O4SZn") == "ZnSO₄"
    assert get_chemical_formula(smiles="OCC(O)CO") == "C₃H₈O₃"
    assert get_chemical_formula(smiles="C2H6O2", name="Ethylene Glycol") == "C₂H₆O₂"


def test_iupac_chemical_names_never_mangled_to_subscripts():
    """Verify IUPAC chemical names with locants/hyphens are never mangled into subscripts."""
    from discovery.formula_utils import (
        format_chem_formula,
        get_chemical_formula,
        is_chemical_formula,
        normalize_formula_to_conventional,
    )

    assert is_chemical_formula("2-(N-morpholino)ethanesulfonic acid") is False
    assert is_chemical_formula("3-(Hydroxy(phenyl)phosphoryl)propanoic acid") is False
    assert is_chemical_formula("Lithium chloride") is False
    assert is_chemical_formula("Ethylene Glycol") is False
    assert is_chemical_formula("LiCl") is True
    assert is_chemical_formula("ZnSO4") is True
    assert is_chemical_formula("C₆H₁₃NO₄S") is True

    uncured = "3-(Hydroxy(phenyl)phosphoryl)propanoic acid"
    assert normalize_formula_to_conventional(uncured) == uncured
    assert format_chem_formula(uncured) == uncured
    assert get_chemical_formula(name=uncured) == ""

    assert get_chemical_formula(name="2-(N-morpholino)ethanesulfonic acid") == "C₆H₁₃NO₄S"
    assert get_chemical_formula(name="MES") == "C₆H₁₃NO₄S"
    assert get_chemical_formula(smiles="C1COCCN1CCS(=O)(=O)O") == "C₆H₁₃NO₄S"


def test_additive_importer_all_formats_and_deduplication():
    """Verify CSV, XLSX, JSON, and TXT additive parsing, template generation, and deduplication."""
    from discovery.additive_importer import (
        deduplicate_and_resolve_additives,
        generate_template_csv,
        generate_template_xlsx,
        parse_additive_file,
    )

    csv_bytes = generate_template_csv()
    assert len(csv_bytes) > 50 and b"Trehalose" in csv_bytes
    xlsx_bytes = generate_template_xlsx()
    assert len(xlsx_bytes) > 500

    csv_records, _ = parse_additive_file(csv_bytes, "template.csv")
    assert len(csv_records) == 4
    assert {"Trehalose", "Glycine"}.issubset({r["name"] for r in csv_records})

    xlsx_records, _ = parse_additive_file(xlsx_bytes, "template.xlsx")
    assert len(xlsx_records) == 4
    assert any(r["name"] == "Thiourea" for r in xlsx_records)

    sample_json = json.dumps(
        [
            {"Additive": "Ascorbic Acid", "Conc (mM)": 20.0, "Salt": "2 M ZnSO4"},
            {"Additive": "Ascorbic Acid", "Conc (mM)": 20.0, "Salt": "2 M ZnSO4"},
            {"Additive": "Glucose", "Conc (mM)": 10.0, "Salt": "1 M Zn(OTf)2"},
        ]
    ).encode("utf-8")
    json_records, _ = parse_additive_file(sample_json, "batch.json")
    assert len(json_records) == 3

    txt_records, _ = parse_additive_file(b"Trehalose\nGlycine\nThiourea\n", "list.txt")
    assert len(txt_records) == 3

    cands, stats = deduplicate_and_resolve_additives(
        csv_records + json_records, max_limit=5000, resolve_pubchem=False
    )
    assert len(cands) == 6
    assert stats["total_records_parsed"] == 7
    assert stats["unique_additives_count"] == 6
    assert stats["truncated"] is False

    asc = next(c for c in cands if c.name == "Ascorbic Acid")
    assert asc.chemical_formula in ("C6H8O6", "C₆H₈O₆")
    assert asc.molecular_weight > 170.0
    assert "2 citation(s)" in asc.rationale


def test_condition_aware_deduplication_and_combine():
    """Verify same additive under distinct conc/salt/unit stays distinct while exact matches collapse."""
    from discovery.additive_importer import deduplicate_and_resolve_additives
    from discovery.formula_utils import normalize_condition_key

    records = [
        {"name": "Glucose", "concentration": 10.0, "unit": "mM", "salt": "2 M ZnSO4", "smiles": "C(C1C(C(C(C(O1)O)O)O)O)O"},
        {"name": "Glucose", "concentration": 50.0, "unit": "mM", "salt": "2 M ZnSO4", "smiles": "C(C1C(C(C(C(O1)O)O)O)O)O"},
        {"name": "Glucose", "concentration": 10.0, "unit": "mM", "salt": "1 M Zn(OTf)2", "smiles": "C(C1C(C(C(C(O1)O)O)O)O)O"},
        {"name": "Glucose", "concentration": 10.0, "unit": "mM", "salt": "2 M ZnSO4", "smiles": "C(C1C(C(C(C(O1)O)O)O)O)O"},
    ]
    cands, stats = deduplicate_and_resolve_additives(records, max_limit=5000, resolve_pubchem=False)
    assert len(cands) == 3
    assert stats["total_records_parsed"] == 4

    cand_10_so4 = next(c for c in cands if c.reported_concentration == 10.0 and "znso4" in c.parent_baseline_electrolyte.lower())
    assert "2 citation(s)" in cand_10_so4.rationale

    # Verify unit-aware condition key separates 1.0 mM vs 1.0 wt%
    k_mm = normalize_condition_key("Glucose", 1.0, "2 M ZnSO4", unit="mM")
    k_wt = normalize_condition_key("Glucose", 1.0, "2 M ZnSO4", unit="wt%")
    assert k_mm != k_wt


def test_upload_only_names_no_fabricated_defaults():
    """Uploading only additive names must never fabricate concentrations, salts, mechanisms, or LogS."""
    from discovery.additive_importer import deduplicate_and_resolve_additives, parse_additive_file

    raw_names = "\n".join(f"Experimental Molecule {i}" for i in range(110)).encode("utf-8")
    parsed, _ = parse_additive_file(raw_names, "raw_names.txt")
    assert len(parsed) == 110
    assert parsed[0]["concentration"] is None
    assert parsed[0]["salt"] == "Unspecified / Not reported"
    assert parsed[0]["smiles"] == ""

    cands, _ = deduplicate_and_resolve_additives(parsed, max_limit=5000, resolve_pubchem=False)
    assert len(cands) == 110
    sample = cands[0]
    assert sample.reported_concentration is None
    assert sample.parent_baseline_electrolyte == "Unspecified / Not reported"
    assert sample.reported_mechanisms == []
    assert sample.mechanism_summary == "Unspecified / Not reported"
    assert sample.logs is None


def test_candidate_provenance_classification_and_trilingual_labels():
    """Verify `ui.i18n.get_candidate_provenance` directly without importing app.py."""
    from models import CandidateMolecule
    from ui.i18n import get_candidate_provenance

    cases = [
        ("uploaded", "📤", "User Uploaded", "badge-teal", "User Uploaded Additive", "User uploaded additive."),
        ("batch_pdf", "📑", "Batch Ingested PDF", "badge-amber", "Batch PDF Ingestion", "Extracted from PDF."),
        ("online_mined", "🌐", "Online Mined Paper", "badge-purple", "Direct Literature Extraction", "Extracted from paper."),
        ("curated", "📚", "Curated Library", "badge-blue", "Tanimoto (Morgan)", "Direct literature finding."),
    ]
    for prov, icon, en_lbl, badge_cls, metric, rationale in cases:
        cand = CandidateMolecule(
            name=f"Cand_{prov}",
            smiles="OCCO",
            similarity_score=1.0,
            similarity_metric=metric,
            molecular_weight=62.07,
            logp=-1.36,
            logs=0.35,
            tpsa=40.46,
            hbd=2,
            hba=2,
            rotatable_bonds=1,
            rationale=rationale,
            provenance=prov,
        )
        p_key, p_lbl, p_cls, p_icon = get_candidate_provenance(cand, lang="en")
        assert (p_key, p_lbl, p_cls, p_icon) == (prov, en_lbl, badge_cls, icon)

    _, fr_lbl, _, _ = get_candidate_provenance(
        CandidateMolecule(
            name="Up",
            smiles="OCCO",
            similarity_score=1.0,
            molecular_weight=62.07,
            logp=-1.3,
            tpsa=40.5,
            hbd=2,
            hba=2,
            rotatable_bonds=1,
            rationale="Uploaded",
            provenance="uploaded",
        ),
        lang="fr",
    )
    assert fr_lbl == "Téléversé par l'utilisateur"


def test_theme_config_styles_and_logo_no_forbidden_dark_blue():
    """Verify dual theme config, CUSTOM_CSS, and assets/logo.svg without bare `import app`."""
    from ui.styles import CUSTOM_CSS

    cfg = tomllib.loads((ROOT_DIR / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert "light" in cfg["theme"] and "dark" in cfg["theme"]

    # Theme-adaptive contrast inheritance (zero dead [data-theme] overrides) and selectbox wrapping rules
    assert "[data-theme=" not in CUSTOM_CSS
    assert "color: inherit !important" in CUSTOM_CSS
    assert "prefers-color-scheme: dark" in CUSTOM_CSS
    assert 'div[data-baseweb="select"]' in CUSTOM_CSS
    assert "word-break: break-word" in CUSTOM_CSS

    # Forbidden dark-blue palette must never appear in CUSTOM_CSS or logo.svg
    dark_blues = ("#0f172a", "#004e89", "#1a365d", "#0b2545", "#1e293b", "#334155")
    for db in dark_blues:
        assert not re.findall(re.escape(db), CUSTOM_CSS, re.IGNORECASE), f"Forbidden {db} in CUSTOM_CSS"

    logo_path = ROOT_DIR / "assets" / "logo.svg"
    if logo_path.exists():
        logo_svg = logo_path.read_text(encoding="utf-8", errors="ignore")
        for db in dark_blues:
            assert not re.findall(re.escape(db), logo_svg, re.IGNORECASE), f"Forbidden {db} in logo.svg"


def test_github_workflows_and_release_packaging():
    """Verify real `.github/workflows/keep-alive.yml` (hyphen), `ci.yml`, and `prepare_release.py`."""
    keep_alive = ROOT_DIR / ".github" / "workflows" / "keep-alive.yml"
    assert keep_alive.exists(), ".github/workflows/keep-alive.yml must exist"
    wf_text = keep_alive.read_text(encoding="utf-8")
    assert "schedule:" in wf_text and "cron:" in wf_text
    assert "workflow_dispatch" in wf_text
    assert "playwright" in wf_text.lower() and "chromium" in wf_text.lower()
    assert "Yes, get this app back up" in wf_text
    assert '[data-testid="stAppViewContainer"]' in wf_text

    ci_wf = ROOT_DIR / ".github" / "workflows" / "ci.yml"
    assert ci_wf.exists(), ".github/workflows/ci.yml must exist"
    ci_text = ci_wf.read_text(encoding="utf-8")
    assert 'pytest -q -m "not network"' in ci_text
    assert "ruff check" in ci_text
    assert "mypy" in ci_text
    assert "pypdf" in ci_text and "requests" in ci_text
    assert '"refactor/**"' in ci_text and '"fix/**"' in ci_text

    prep_path = ROOT_DIR / "prepare_release.py"
    if prep_path.exists():
        assert '".github"' in prep_path.read_text(encoding="utf-8")


def test_repo_wide_zero_streamlit_deprecations_and_accessibility_guards():
    """Confirm zero Streamlit 1.68 deprecated calls (`use_container_width`, `components.v1`) and full `alt=` coverage."""
    targets = [ROOT_DIR / "app.py", *sorted((ROOT_DIR / "ui").rglob("*.py"))]
    for path in targets:
        rel_path = path.relative_to(ROOT_DIR)
        src = path.read_text(encoding="utf-8")
        assert "use_container_width" not in src, f"Deprecated use_container_width found in {rel_path}"
        assert "use_column_width" not in src, f"Deprecated use_column_width found in {rel_path}"
        assert "st.components.v1.html" not in src, f"Deprecated st.components.v1.html found in {rel_path}"
        assert "st.components.v1.iframe" not in src, f"Deprecated st.components.v1.iframe found in {rel_path}"

        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "st":
                    kw = {k.arg for k in node.keywords if k.arg}
                    if node.func.attr in ("plotly_chart", "dataframe", "data_editor", "image", "iframe", "table", "pyplot"):
                        assert "alt" in kw, f"Missing alt= on st.{node.func.attr} at {rel_path}:{node.lineno}"
                    if node.func.attr in (
                        "text_input",
                        "number_input",
                        "text_area",
                        "selectbox",
                        "multiselect",
                        "radio",
                        "slider",
                        "checkbox",
                        "toggle",
                        "file_uploader",
                    ):
                        if node.args and isinstance(node.args[0], ast.Constant):
                            assert node.args[0].value != "", (
                                f"Empty accessible label on st.{node.func.attr} at {rel_path}:{node.lineno}"
                            )


def test_conftest_run_analysis_positional_isolation_preserves_active_mass_mg(tmp_path: Path):
    """Regression test (CQ3-06 / CQ4-07): positional `run_analysis(path, technique, area, active_mass_mg)`
    must preserve `active_mass_mg` while redirecting workspace `./reports/` output into `tmp_path`."""
    import analysis.analyzer_cli as analyzer_cli
    from discovery.pubchem_client import _get_runtime_cache_path

    # Global autouse fixture must isolate PubChem runtime cache inside tmp_path
    cache_path = _get_runtime_cache_path().resolve()
    assert tmp_path.resolve() in cache_path.parents

    # Build minimal synthetic 1-cycle full-cell CSV
    csv_path = tmp_path / "synthetic_full_cell.csv"
    rows = ["Time (s),Voltage (V),Current (mA),Cycle"]
    for idx in range(10):
        rows.append(f"{idx * 100.0},1.50,1.0,1")
    for idx in range(10):
        rows.append(f"{(10 + idx) * 100.0},1.30,-1.0,1")
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    workspace_reports = (ROOT_DIR / "reports").resolve()

    # 1. 4-positional-arg call: args[3] is active_mass_mg=2.5 (previously corrupted to output_dir!)
    report = analyzer_cli.run_analysis(csv_path, "galvanostatic_full_cell", 1.13, 2.5)
    assert report.geometry.area_cm2 == pytest.approx(1.13)
    assert report.geometry.active_mass_mg == pytest.approx(2.5)
    assert report.full_cell is not None
    assert report.full_cell.capacity_unit == "mAh/g"
    assert report.visualization_html_path is not None
    html_out = Path(report.visualization_html_path).resolve()
    assert html_out.exists()
    assert tmp_path.resolve() in html_out.parents
    assert workspace_reports not in html_out.parents

    # 2. 8-positional-arg call: args[7] is output_dir targeting workspace ./reports/nested_guard
    nested_workspace = workspace_reports / "nested_guard_ref01"
    report_pos_out = analyzer_cli.run_analysis(
        csv_path, "galvanostatic_full_cell", 1.13, 2.5, None, None, None, nested_workspace
    )
    assert report_pos_out.geometry.active_mass_mg == pytest.approx(2.5)
    assert report_pos_out.visualization_html_path is not None
    html_pos_out = Path(report_pos_out.visualization_html_path).resolve()
    assert html_pos_out.exists()
    assert (tmp_path / "isolated_reports" / "nested_guard_ref01").resolve() in html_pos_out.parents
    assert not nested_workspace.exists()


def test_render_stage_metric_card_renders_inline_code_and_escapes_html(monkeypatch):
    """Stage 1/2 cards must render backtick formulas as <code> while escaping raw HTML."""
    import streamlit as st
    from localization import get_text
    from ui.tabs.shared import render_stage_metric_card

    captured: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        st,
        "markdown",
        lambda body, unsafe_allow_html=False, **_kwargs: captured.append((str(body), bool(unsafe_allow_html))),
    )

    for lang in ("en", "fr", "zh"):
        captured.clear()
        desc = get_text("stage1_desc", lang=lang)
        assert "<code>" not in desc and "`" in desc
        render_stage_metric_card(1, get_text("stage1_header", lang=lang), desc)
        assert len(captured) == 1
        html_out, is_html = captured[0]
        assert is_html is True
        assert "<code>" in html_out and "</code>" in html_out
        assert "&lt;code&gt;" not in html_out

    captured.clear()
    render_stage_metric_card(1, "<img src=x>", "Formula `a < b` & <script>alert(1)</script>")
    html_xss = captured[0][0]
    assert "&lt;img src=x&gt;" in html_xss
    assert "<code>a &lt; b</code>" in html_xss
    assert "<script>" not in html_xss
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_xss
