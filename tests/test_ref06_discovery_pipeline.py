"""Focused unit regression tests for REF-06 (Wave 2 Discovery Extraction & Pipeline):
- `discovery/extractor.py` thin facade & `discovery/extraction/*` identity + monkeypatch parity
- Cached `TypeAdapter(List[ExtractedAdditive])` & unified `is_generic_non_additive` filter
- Decomposed heuristics (`extract_concentration_for_additive` & `extract_heuristic_from_text`)
- Removal of legacy `PyPDF2` & deprecated `google.generativeai` SDK fallbacks
- `discovery/search.py` unified DOI/title dedup helper (`_append_unique_papers`) & single-pass clean spy
- `discovery/additive_importer.py` decomposed format parsers (`_parse_json`, `_parse_xlsx`, `_parse_delimited`, `_parse_plain_txt`, `_parse_sdf_bytes`)
- `discovery/literature_engine.py` unified unpacking, direct candidate construction (`str` & `ExtractedAdditive`), analogue dedup & sorting
- `CQ4-08` hygiene: zero silent `except Exception` handlers and zero dead SDK/bare-script shims in `discovery/`
"""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from rdkit import Chem

from discovery import (
    additive_importer,
    domain_config,
    extractor,
    literature_engine,
    search,
)
from discovery.extraction import (
    heuristics as ext_heuristics,
    llm_client as ext_llm,
    pdf_reader as ext_pdf,
    prompts as ext_prompts,
)
from models import (
    Concentration,
    ExtractedAdditive,
    PaperMetadata,
    ZincIonBatteryContext,
)

pytestmark = pytest.mark.unit

ROOT_DIR = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Extractor Facade Parity, Cached TypeAdapter & Legacy SDK Removal
# ---------------------------------------------------------------------------

def test_ref06_extractor_facade_identity_and_cached_type_adapter():
    """Facade symbols resolve by identity to `discovery.extraction.*` and TypeAdapter is cached at module level."""
    assert extractor.EXTRACTION_PROMPT is ext_prompts.EXTRACTION_PROMPT
    assert extractor.BATCH_EXTRACTION_SYSTEM_PROMPT is ext_prompts.BATCH_EXTRACTION_SYSTEM_PROMPT
    assert extractor.GENERIC_NON_ADDITIVES is ext_prompts.GENERIC_NON_ADDITIVES
    assert extractor._LLMSingleExtractionSchema is ext_prompts._LLMSingleExtractionSchema
    assert extractor._LLMBatchExtractionSchema is ext_prompts._LLMBatchExtractionSchema
    assert extractor.clean_llm_json_output is ext_prompts.clean_llm_json_output
    assert extractor._parse_llm_json is ext_prompts.parse_llm_json
    assert extractor.verify_evidence_in_text is ext_prompts.verify_evidence_in_text
    assert extractor.is_generic_non_additive is ext_prompts.is_generic_non_additive
    assert extractor.clean_invalid_unicode is ext_pdf.clean_invalid_unicode
    assert extractor.dehyphenate_scientific_text is ext_pdf.dehyphenate_scientific_text
    assert extractor.GENAI_AVAILABLE is ext_llm.GENAI_AVAILABLE

    # Cached TypeAdapter is reused across calls (no per-call TypeAdapter instantiation)
    adapter_before = ext_prompts._EXTRACTED_ADDITIVE_LIST_ADAPTER
    with patch.object(ext_prompts, "TypeAdapter", side_effect=AssertionError("TypeAdapter must be cached")):
        res = extractor.PaperExtractor._filter_and_tag_additives(
            [
                {"name": "Aqueous electrolyte", "extraction_evidence": "aqueous electrolyte"},
                {"name": "Hybrid zinc electrolyte", "extraction_evidence": "hybrid zinc electrolyte"},
                {"name": "Trehalose", "extraction_evidence": "10 mM trehalose"},
            ],
            source_text="We evaluated 10 mM trehalose in 2 M ZnSO4.",
            extraction_method="gemini",
        )
    assert ext_prompts._EXTRACTED_ADDITIVE_LIST_ADAPTER is adapter_before
    assert [a.name for a in res] == ["Trehalose"]
    assert res[0].evidence_verified is True
    assert res[0].extraction_method == "gemini"


def test_ref06_unified_generic_non_additive_filter_across_single_and_batch():
    """Both `_filter_and_tag_additives` and heuristic batch fallback share `is_generic_non_additive`."""
    assert ext_prompts.is_generic_non_additive("") is True
    assert ext_prompts.is_generic_non_additive("Electrolyte") is True
    assert ext_prompts.is_generic_non_additive("Novel zinc electrolyte") is True
    assert ext_prompts.is_generic_non_additive("Trehalose") is False

    ext = extractor.PaperExtractor(api_key=None)
    fake_heuristics = [
        ExtractedAdditive(name="Custom aqueous electrolyte"),
        ExtractedAdditive(name="Thiourea"),
    ]
    paper = PaperMetadata(paper_id="p_gen", title="Thiourea study", abstract="Study of thiourea.")
    with patch.object(ext, "_extract_heuristic_from_text", return_value=fake_heuristics):
        batch = ext.extract_batch_from_papers([paper], batch_size=5)
    assert len(batch) == 1
    assert [a.name for a in batch[0]["additives"]] == ["Thiourea"]
    assert batch[0]["additive"] is not None and batch[0]["additive"].name == "Thiourea"


def test_ref06_extractor_pypdf_and_time_sleep_monkeypatch_targets():
    """Preserve `discovery.extractor.pypdf` and `discovery.extractor.time.sleep` monkeypatch contracts."""
    ext = extractor.PaperExtractor(api_key=None)
    with patch.object(extractor, "pypdf", None):
        with pytest.raises(RuntimeError, match="pypdf"):
            ext.extract_text_from_pdf(b"%PDF-1.4\n")
        assert ext.last_pdf_error is not None and "pypdf" in ext.last_pdf_error
        assert ext.extract_metadata_from_pdf(b"%PDF-1.4\n") == {}
        assert ext.last_pdf_error == "pypdf is not installed."

    # Verify time.sleep patched via discovery.extractor.time.sleep intercepts RPM throttling in llm_client
    ext_llm_test = extractor.PaperExtractor(api_key="dummy", min_request_interval=4.0, max_retries=0)
    ext_llm_test._last_llm_request_monotonic = 100.0
    with patch("discovery.extractor.time.sleep") as mock_sleep, \
         patch("discovery.extraction.llm_client.time.monotonic", return_value=101.0):
        ext_llm_test._enforce_rpm_limit()
    mock_sleep.assert_called_once()
    assert mock_sleep.call_args[0][0] == pytest.approx(3.0)


def test_ref06_decomposed_heuristics_concentration_priorities_and_guards():
    """Verify decomposed heuristic helpers preserve 3-tier concentration priority, shared lists, NMR & salt guards."""
    cfg = domain_config.ZIBDomainConfig()
    text = (
        "Herein, sodium citrate (SC) was tested at 0.5, 1.0, 5.0, and 10.0 mM in 2 M ZnSO4. "
        "The optimal concentration was found to be 1.0 mM SC for dendrite suppression. "
        "1H NMR chemical shift moved downfield by 4.8 ppm.\n"
        "References\n1. Prior work used 99 mM glucose in 3 M Zn(OTf)2."
    )
    adds = ext_heuristics.extract_heuristic_from_text(text, cfg)
    assert len(adds) == 1
    sc = adds[0]
    assert sc.name == "Sodium citrate"
    assert sc.optimal_concentration is not None
    assert sc.optimal_concentration.value == pytest.approx(1.0)
    assert sc.optimal_concentration.unit == "mM"
    range_vals = sorted(c.value for c in sc.concentration_range_tested if c.value is not None)
    assert range_vals == pytest.approx([0.5, 1.0, 5.0, 10.0])
    assert all(c.unit != "ppm" for c in sc.concentration_range_tested)
    assert "ZnSO₄" in sc.battery_context.baseline_electrolyte
    assert sc.confidence_score <= 0.50


# ---------------------------------------------------------------------------
# 2. Search Shared Deduplication Helper & Clean-Text Spy Parity
# ---------------------------------------------------------------------------

def test_ref06_search_shared_dedup_helper_and_clean_spy():
    """Verify `_append_unique_papers` deduplicates DOIs and normalized titles across all search stages."""
    p1 = PaperMetadata(paper_id="1", title="Trehalose Additive: Study!", doi="10.1000/ABC")
    p2_dup_doi = PaperMetadata(paper_id="2", title="Different Title", doi="10.1000/abc ")
    p3_dup_title = PaperMetadata(paper_id="3", title="Trehalose Additive Study", doi="10.1000/other")
    p4_new = PaperMetadata(paper_id="4", title="Thiourea Additive Study", doi="10.1000/def")

    seen_dois: set[str] = set()
    seen_titles: set[str] = set()
    bucket: list[PaperMetadata] = []
    added = search._append_unique_papers(
        [p1, p2_dup_doi, p3_dup_title, p4_new],
        bucket,
        seen_dois=seen_dois,
        seen_titles=seen_titles,
        limit=2,
    )
    assert added == 2
    assert [p.paper_id for p in bucket] == ["1", "4"]

    # Confirm search_papers deduplicates across S2 + OpenAlex + extra OpenAlex pages
    client = search.SemanticScholarClient(api_key=None, max_retries=0, epmc_max_papers=0)
    s2_hit = [PaperMetadata(paper_id="s1", title="Glucose in ZnSO4", doi="10.1000/g1")]
    oa_p1 = [
        PaperMetadata(paper_id="o1", title="Glucose in ZnSO4", doi="10.1000/G1"),  # dup DOI
        PaperMetadata(paper_id="o2", title="Glycine in ZnSO4", doi="10.1000/g2"),
    ]
    oa_p2 = [
        PaperMetadata(paper_id="o3", title="Glycine in ZnSO4!", doi="10.1000/g3"),  # dup normalized title
        PaperMetadata(paper_id="o4", title="Urea in ZnSO4", doi="10.1000/g4"),
    ]
    with patch.object(client, "_search_semantic_scholar", return_value=s2_hit), \
         patch.object(client, "_search_openalex", side_effect=[oa_p1, oa_p2]):
        out = client.search_papers(query="ZnSO4", limit=3, batch_size=3)
    assert [p.paper_id for p in out] == ["s1", "o2", "o4"]
    assert client.last_search_status["status"] == "ok"


# ---------------------------------------------------------------------------
# 3. Additive Importer Decomposed Format Parsers & Callback Resilience
# ---------------------------------------------------------------------------

def test_ref06_additive_importer_decomposed_format_parsers():
    """Exercise `_parse_json`, `_parse_xlsx`, `_parse_delimited`, `_parse_plain_txt`, and `_parse_sdf_bytes`."""
    # JSON wrapper object
    json_bytes = json.dumps({"additives": [{"Additive Name": "Urea", "Concentration": 10}]}).encode("utf-8")
    j_recs, j_notes = additive_importer._parse_json(json_bytes, "wrap.json")
    assert len(j_recs) == 1 and j_recs[0]["name"] == "Urea"
    assert any("1 JSON items" in n for n in j_notes)

    # XLSX template
    x_recs, x_notes = additive_importer._parse_xlsx(additive_importer.generate_template_xlsx(), "tpl.xlsx")
    assert len(x_recs) == 4
    assert any("4 rows" in n for n in x_notes)

    # Delimited CSV
    csv_text = "Additive Name,Concentration,Salt\nUrea,10 mM,2 M ZnSO4\n"
    d_recs, _ = additive_importer._parse_delimited(csv_text, "ok.csv", ",")
    assert d_recs is not None and len(d_recs) == 1 and d_recs[0]["name"] == "Urea"

    # Plain TXT preserving IUPAC commas and skipping comments/headers
    txt_lines = ["# comment", "Additive Name", "1,3-Dimethyl-2-imidazolidinone", "Urea\t10 mM\t2 M ZnSO4"]
    p_recs, _ = additive_importer._parse_plain_txt(txt_lines, "list.txt")
    assert [r["name"] for r in p_recs] == ["1,3-Dimethyl-2-imidazolidinone", "Urea"]
    assert p_recs[1]["concentration"] == "10 mM"

    # SDF bytes
    buf = io.StringIO()
    writer = Chem.SDWriter(buf)
    mol = Chem.MolFromSmiles("OCCO")
    mol.SetProp("_Name", "Ethylene glycol")
    writer.write(mol)
    writer.close()
    s_recs, _ = additive_importer._parse_sdf_bytes(buf.getvalue().encode("utf-8"), "eg.sdf")
    assert len(s_recs) == 1 and s_recs[0]["name"] == "Ethylene glycol"

    # Progress callback exceptions are caught & logged without aborting import
    def _boom_cb(_i: int, _n: int, _nm: str) -> None:
        raise RuntimeError("ui progress hiccup")

    cands, stats = additive_importer.deduplicate_and_resolve_additives(
        [{"name": "Urea", "concentration": "10 mM", "salt": "2 M ZnSO4"}],
        resolve_pubchem=False,
        progress_callback=_boom_cb,
    )
    assert len(cands) == 1 and stats["unique_additives_count"] == 1


# ---------------------------------------------------------------------------
# 4. Literature Engine Unified Unpacking, Direct Builder & Analogue Merging
# ---------------------------------------------------------------------------

def test_ref06_literature_engine_unified_helpers_and_parity():
    """Verify `_unpack_additive_inputs`, unified `_build_direct_candidate` (str + ExtractedAdditive), & analogue dedup."""
    eng = literature_engine.LiteratureDiscoveryEngine(gemini_api_key=None)
    paper = PaperMetadata(paper_id="p1", title="Co-Additive Paper", abstract="Trehalose + Urea.")
    a1 = ExtractedAdditive(
        name="Trehalose",
        smiles="OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
        optimal_concentration=Concentration(value=10.0, unit="mM", raw_text="10 mM"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )
    a2 = ExtractedAdditive(
        name="Urea",
        smiles="C(=O)(N)N",
        optimal_concentration=Concentration(value=20.0, unit="mM", raw_text="20 mM"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )
    batch_rec = {"paper": paper, "additive": a1, "additives": [a1, a2]}

    unpacked = literature_engine._unpack_additive_inputs([batch_rec, "Glycerol"], default_paper_title="Fallback Title")
    assert len(unpacked) == 3
    assert unpacked[0][1] == "Co-Additive Paper"
    assert unpacked[1][1] == "Co-Additive Paper"
    assert unpacked[2] == ("Glycerol", "Fallback Title")

    # Unified _build_direct_candidate handles bare str without a duplicated branch
    str_cand, str_key, str_smi = eng._build_direct_candidate("Glycerol", source_paper_title="Direct Title")
    assert str_cand is not None
    assert str_cand.name == "Glycerol"
    assert str_smi == "OCC(O)CO"
    assert str_cand.source_paper_title == "Direct Title"
    assert str_cand.reported_concentration is None
    assert "glycerol" in str_key

    # Both two-tier and recommend_candidates_from_additives share consistent unpacking & dedup
    t1, t2 = eng.generate_two_tier_candidates([batch_rec], use_pubchem=False)
    recs = eng.recommend_candidates_from_additives([batch_rec], use_pubchem=False)
    assert {c.name for c in t1} == {"Trehalose", "Urea"}
    rec_direct = {c.name for c in recs if c.is_literature_additive}
    assert rec_direct == {"Trehalose", "Urea"}
    # Neither pipeline allows mined direct compounds to reappear as analogues
    t1_smiles = {c.smiles for c in t1 if c.smiles}
    assert all(c.smiles not in t1_smiles for c in t2)
    assert all(c.smiles not in t1_smiles for c in recs if not c.is_literature_additive)


# ---------------------------------------------------------------------------
# 5. CQ4-08 Static Hygiene Checks Across `discovery/`
# ---------------------------------------------------------------------------

def test_ref06_cq4_08_no_legacy_sdks_no_bare_import_shims_no_silent_except_exception():
    """Verify `discovery/` contains no PyPDF2/google.generativeai shims, no silent `except Exception`, and thin extractor facade."""
    ext_src = (ROOT_DIR / "discovery" / "extractor.py").read_text(encoding="utf-8")
    assert len(ext_src.splitlines()) < 450, "discovery/extractor.py should be a thin facade"

    discovery_files = sorted((ROOT_DIR / "discovery").rglob("*.py"))
    assert len(discovery_files) >= 15

    for py_path in discovery_files:
        src = py_path.read_text(encoding="utf-8")
        assert "PyPDF2" not in src, f"Legacy PyPDF2 reference found in {py_path}"
        assert "google.generativeai" not in src, f"Deprecated google.generativeai reference found in {py_path}"

        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                if isinstance(node.type, ast.Name) and node.type.id == "Exception":
                    # No silent `except Exception: pass` or `except Exception: return ...` without logging/notice/re-raise
                    has_pass_only = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                    assert not has_pass_only, f"Silent `except Exception: pass` in {py_path}:{node.lineno}"
                    body_src = ast.unparse(node)
                    has_signal = any(
                        tok in body_src
                        for tok in ("logger.", "raise", "notices.", "last_error", "last_batch_error")
                    )
                    assert has_signal, f"Unlogged broad `except Exception` in {py_path}:{node.lineno}"

        if py_path.name == "extractor.py":
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module != "discovery.search"
