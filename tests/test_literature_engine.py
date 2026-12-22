"""
Dedicated offline unit & integration tests for LiteratureDiscoveryEngine and
Phase 1A -> Phase 2 handoff integrity (deduplicated from tests/test_discovery.py; A3-01, A3-03, A3-07, A3-09).
"""

import io
import json
from unittest.mock import MagicMock, patch
import pytest

from discovery.literature_engine import (
    LiteratureDiscoveryEngine,
    format_cli_output,
    parse_llm_response,
)
from discovery.pubchem_client import PubChemClient, reset_pubchem_cache
from models import (
    CandidateMolecule,
    Concentration,
    ExtractedAdditive,
    ExtractionResult,
    PaperMetadata,
    ZincIonBatteryContext,
)


@pytest.fixture(autouse=True)
def _isolate_runtime_cache(tmp_path):
    reset_pubchem_cache(tmp_path / "pubchem_runtime_cache.json")
    yield
    reset_pubchem_cache(None)


def test_run_demo_pipeline_uses_verified_cc_by_sample():
    """A3-01 / A3-03: run_demo_pipeline loads verified CC-BY-4.0 sample (no fabricated Nature Energy DOI)."""
    engine = LiteratureDiscoveryEngine(gemini_api_key=None)
    result = engine.run_demo_pipeline()
    assert isinstance(result, ExtractionResult)
    assert result.paper_metadata.doi == "10.3390/batteries10030097"
    assert result.paper_metadata.license == "CC-BY-4.0"
    assert result.paper_metadata.data_origin == "verified_oa_sample"
    assert result.paper_metadata.venue == "Batteries"
    assert "10.1038/s41560-024-00000-0" not in (result.paper_metadata.doi or "")
    assert len(result.additives) == 1
    assert result.additives[0].name == "Sodium citrate"
    assert result.additives[0].optimal_concentration.value == pytest.approx(1.0)
    assert result.additives[0].evidence_verified is True


def test_a3_03_nanomaterial_smiles_none_never_resolves_to_methane():
    """A3-03: Graphene oxide & polymers with smiles=None must never resolve to methane 'C' or bogus ESOL."""
    engine = LiteratureDiscoveryEngine(gemini_api_key=None)
    go_add = ExtractedAdditive(
        name="Graphene oxide",
        smiles=None,
        optimal_concentration=Concentration(value=0.5, unit="mg/mL", raw_text="0.5 mg/mL"),
        functional_groups=["2D nanomaterial"],
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )
    pam_add = ExtractedAdditive(
        name="Polyacrylamide",
        smiles=None,
        optimal_concentration=Concentration(value=2.0, unit="wt%", raw_text="2.0 wt%"),
        functional_groups=["polymer"],
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )

    with patch.object(engine.similarity_engine, "resolve_chemical_name_to_smiles", return_value="C") as mock_res:
        t1, t2 = engine.generate_two_tier_candidates([go_add, pam_add], use_pubchem=False)
        mock_res.assert_not_called()
        recs = engine.recommend_candidates_from_additives([go_add, pam_add], use_pubchem=False)
        mock_res.assert_not_called()
        analogues = engine.recommend_candidates_for_additive(go_add, use_pubchem=False)
        mock_res.assert_not_called()

    assert len(t1) == 2
    assert t2 == []
    assert analogues == []
    for cand in t1 + recs:
        assert cand.smiles == ""
        assert cand.molecular_weight == 0.0
        assert cand.logs is None
        assert "Non-small-molecule" in cand.sdl_formulation_notes


def test_a3_03_esol_gated_everywhere_no_bogus_logs_or_minus_two():
    """A3-03: Ionic salts (Sodium citrate) receive logs=None (never 7.862); invalid SMILES never gets -2.0."""
    engine = LiteratureDiscoveryEngine(gemini_api_key=None)
    sc_add = ExtractedAdditive(
        name="Sodium citrate",
        smiles="[Na+].[Na+].[Na+].C(C(=O)[O-])C(CC(=O)[O-])(C(=O)[O-])O",
        optimal_concentration=Concentration(value=1.0, unit="mM", raw_text="1.0 mM"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )
    bad_smiles_add = ExtractedAdditive(
        name="Custom Unresolved Complex",
        smiles="NOT_VALID_SMILES",
        optimal_concentration=Concentration(value=5.0, unit="mM", raw_text="5.0 mM"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )

    t1, _ = engine.generate_two_tier_candidates([sc_add, bad_smiles_add], use_pubchem=False)
    by_name = {c.name: c for c in t1}
    assert by_name["Sodium citrate"].logs is None
    assert "Outside ESOL domain" in by_name["Sodium citrate"].sdl_formulation_notes
    assert by_name["Custom Unresolved Complex"].logs is None

    recs = engine.recommend_candidates_from_additives([sc_add, bad_smiles_add], use_pubchem=False)
    rec_by_name = {c.name: c for c in recs if c.is_literature_additive}
    assert rec_by_name["Sodium citrate"].logs is None
    assert rec_by_name["Custom Unresolved Complex"].logs is None


def test_a3_03_tier2_sort_order_prefers_higher_solubility_and_handles_zero_and_none():
    """A3-03: Equal-Tanimoto Tier-2 candidates sort logs=+1.0 > logs=0.0 > logs=-4.0 > logs=None."""
    engine = LiteratureDiscoveryEngine(gemini_api_key=None)
    parent = ExtractedAdditive(
        name="Glycerol",
        smiles="OCC(O)CO",
        optimal_concentration=Concentration(value=10.0, unit="mM", raw_text="10 mM"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )

    def _mk_hit(name: str, smi: str, logs):
        return CandidateMolecule(
            name=name,
            smiles=smi,
            similarity_score=0.50,
            similarity_metric="Tanimoto (Morgan R=2)",
            molecular_weight=100.0,
            logp=0.0,
            logs=logs,
            tpsa=40.0,
            hbd=1,
            hba=2,
            rotatable_bonds=1,
            rationale="Synthetic equal-similarity candidate",
            sdl_formulation_notes="",
        )

    fake_hits = [
        _mk_hit("Insoluble_Neg4", "CCCCCCC", -4.0),
        _mk_hit("Missing_None", "CCCCCC", None),
        _mk_hit("Neutral_Zero", "CCCCC", 0.0),
        _mk_hit("Soluble_Pos1", "CCCCO", 1.0),
    ]

    with patch.object(engine.similarity_engine, "find_similar_candidates", return_value=fake_hits):
        _, t2 = engine.generate_two_tier_candidates([parent], use_pubchem=False)

    assert [c.name for c in t2] == [
        "Soluble_Pos1",
        "Neutral_Zero",
        "Insoluble_Neg4",
        "Missing_None",
    ]


def test_a3_03_deduplication_no_dummy_15mM_shadowing_and_canonical_smiles_and_units():
    """A3-03: Unspecified str/CandidateMolecule must not shadow 15 mM / 2 M ZnSO4; wt% != mM; non-canonical SMILES dedup."""
    engine = LiteratureDiscoveryEngine(gemini_api_key=None)

    real_15mM = ExtractedAdditive(
        name="D-Sorbitol",
        smiles="O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO",
        optimal_concentration=Concentration(value=15.0, unit="mM", raw_text="15 mM"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )
    # Earlier bare string 'D-Sorbitol' has unspecified conc/salt and must NOT shadow real_15mM!
    t1, _ = engine.generate_two_tier_candidates(["D-Sorbitol", real_15mM], use_pubchem=False)
    assert len(t1) == 2
    assert any(c.reported_concentration is None for c in t1)
    assert any(c.reported_concentration == pytest.approx(15.0) and c.reported_concentration_unit == "mM" for c in t1)

    # Distinct units (2.0 wt% vs 2.0 mM) must remain separate in Tier 1, and wt% gets non-molar warning
    wt_add = ExtractedAdditive(
        name="Glucose",
        smiles="OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
        optimal_concentration=Concentration(value=2.0, unit="wt%", raw_text="2.0 wt%"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )
    mm_add = ExtractedAdditive(
        name="Glucose",
        smiles="OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
        optimal_concentration=Concentration(value=2.0, unit="mM", raw_text="2.0 mM"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )
    t1_units, _ = engine.generate_two_tier_candidates([wt_add, mm_add], use_pubchem=False)
    assert len(t1_units) == 2
    wt_cand = next(c for c in t1_units if c.reported_concentration_unit == "wt%")
    assert "non-molar unit" in wt_cand.sdl_formulation_notes.lower()

    # Non-canonical SMILES of identical condition deduplicate; distinct concentrations of same SMILES survive
    urea_a = ExtractedAdditive(
        name="Urea",
        smiles="C(=O)(N)N",
        optimal_concentration=Concentration(value=10.0, unit="mM", raw_text="10 mM"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )
    urea_b_dup = ExtractedAdditive(
        name="Urea",
        smiles="NC(N)=O",
        optimal_concentration=Concentration(value=10.0, unit="mM", raw_text="10 mM"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )
    urea_c_diff_conc = ExtractedAdditive(
        name="Urea",
        smiles="NC(N)=O",
        optimal_concentration=Concentration(value=50.0, unit="mM", raw_text="50 mM"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="2 M ZnSO4"),
    )
    recs = engine.recommend_candidates_from_additives([urea_a, urea_b_dup, urea_c_diff_conc], use_pubchem=False)
    direct_urea = [c for c in recs if c.is_literature_additive and c.name == "Urea"]
    assert len(direct_urea) == 2
    c10 = next(c for c in direct_urea if c.reported_concentration == pytest.approx(10.0))
    assert c10.citation_count == 2


def test_a3_03_source_paper_title_propagation_and_multi_additive_papers():
    """A3-03: source_paper_title propagates across process_paper_text and recommend_candidates_from_papers with co-additives."""
    engine = LiteratureDiscoveryEngine(gemini_api_key=None)
    paper = PaperMetadata(
        paper_id="dual_001",
        title="Synergistic Trehalose and Thiourea Co-Additives in Aqueous ZnSO4",
        abstract="Here, 10 mM trehalose and 5 mM thiourea were evaluated as co-additives in 2 M ZnSO4.",
    )
    with patch.object(PubChemClient, "search_similar_compounds", return_value=[]):
        res = engine.process_paper_text(paper, f"{paper.title}\n{paper.abstract}", use_pubchem=False)

    assert len(res.additives) == 2
    assert {a.name for a in res.additives} == {"Trehalose", "Thiourea"}
    # Both direct literature findings AND analogues must be present and carry source_paper_title
    direct_names = {c.name for c in res.candidate_molecules if c.is_literature_additive}
    assert {"Trehalose", "Thiourea"}.issubset(direct_names)
    assert all(c.source_paper_title == paper.title for c in res.candidate_molecules)

    # Batch path also preserves both co-additives and source_paper_title
    batch_cands = engine.recommend_candidates_from_papers([paper], use_pubchem=False)
    batch_direct = {c.name for c in batch_cands if c.is_literature_additive}
    assert {"Trehalose", "Thiourea"}.issubset(batch_direct)
    assert all(c.source_paper_title == paper.title for c in batch_cands)


def test_a3_03_format_cli_output_handles_none_concentration_and_context(capsys):
    """A3-03: format_cli_output must not crash when optimal_concentration or battery_context is None."""
    result = ExtractionResult(
        paper_metadata=PaperMetadata(
            paper_id="cli_none_01",
            title="Graphene Oxide Study Without Concentration",
            citation_count=12,
        ),
        additives=[
            ExtractedAdditive(
                name="Graphene oxide",
                smiles=None,
                optimal_concentration=None,
                battery_context=None,
                confidence_score=0.35,
                extraction_method="heuristic",
                extraction_evidence="Graphene oxide additive study.",
            )
        ],
        candidate_molecules=[],
        extraction_summary="Heuristic extraction.",
        source_type="text",
    )
    format_cli_output(result)
    out = capsys.readouterr().out
    assert "Graphene oxide" in out
    assert "Unspecified / Not reported" in out
    assert "Citations: 12" in out


def test_parse_llm_response_handles_none_preamble_and_arrays():
    """A3-04: parse_llm_response safely handles None, preamble prose, markdown fences, and JSON arrays."""
    assert parse_llm_response(None)["additives"] == []
    assert parse_llm_response("")["additives"] == []

    preamble_fenced = 'Sure! Here is the result (note {meta}):\n```json\n{"additives": [{"name": "Urea"}], "summary": "OK"}\n```\nDone.'
    parsed = parse_llm_response(preamble_fenced)
    assert parsed["additives"][0]["name"] == "Urea"

    arr_parsed = parse_llm_response('[{"name": "Thiourea"}]')
    assert arr_parsed["additives"][0]["name"] == "Thiourea"


def test_process_paper_pdf_surfaces_encrypted_and_oversized_errors_cleanly():
    """A3-05: process_paper_pdf surfaces PDF encryption / size errors cleanly in ExtractionResult."""
    engine = LiteratureDiscoveryEngine(gemini_api_key=None)
    oversized_stream = io.BytesIO(b"%PDF-1.4\n" + b"0" * 5000)
    oversized_stream.name = "huge.pdf"

    with patch.object(engine.extractor, "extract_text_from_pdf", side_effect=ValueError("PDF is encrypted / password-protected")):
        res = engine.process_paper_pdf(oversized_stream, use_pubchem=False)
    assert res.source_type == "pdf"
    assert res.additives == []
    assert "encrypted" in res.extraction_summary.lower()
