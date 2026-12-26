"""Focused unit regression tests for REF-05 (Wave 2 Discovery Chem Consolidation):
- Unified chemical registries (`discovery/chem/registry.py`) & facade identity parity
- 4-way unified ZIB salt parser (`discovery/chem/salt_parser.py`) across all 4 callers
- 2-way unified unit normalizer & concentration converter (`discovery/chem/concentration.py`)
- Unified name -> SMILES resolver (`discovery/chem/resolver.py`) closing offline alias drift in `additive_importer`
- Declarative 8x6 `COMPATIBILITY_MATRIX` & localized `generate_chemoinformatic_rationale` (EN/FR/ZH + `lang` propagation)
- Pre-compiled `discovery/text_formatting.py` & `discovery/chem/formula_parser.py`
- Unified `discovery/http_client.py` (`math.isfinite`-guarded `Retry-After`, backoff, close-on-retry, rate limiter)
- Facade compactness & `extractor.py` decoupling from `discovery.search`
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
from typing import List
from unittest.mock import MagicMock, patch

import pytest
from rdkit import Chem
import requests

from discovery import (
    additive_importer,
    domain_config,
    extractor,
    formula_utils,
    http_client,
    pubchem_client,
    search,
    similarity,
    text_formatting,
)
from discovery.chem import (
    compatibility,
    concentration,
    descriptors,
    formula_parser,
    registry,
    resolver,
    salt_parser,
    similarity_engine,
)
from localization import TRANSLATIONS, get_text
from optimization import concentration_anchor

pytestmark = pytest.mark.unit

ROOT_DIR = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Registry Single-Source-of-Truth & Thin Facade Identity Parity
# ---------------------------------------------------------------------------

def test_ref05_registry_single_source_of_truth_and_facade_identity():
    """All legacy modules re-export the exact registry objects and chem functions."""
    assert extractor.KNOWN_ADDITIVES is registry.KNOWN_ADDITIVES
    assert similarity.DEFAULT_POOL is registry.DEFAULT_POOL
    assert similarity.CURATED_ZIB_ADDITIVES is registry.DEFAULT_POOL
    assert similarity.SUPPORTED_SALTS is registry.SUPPORTED_SALTS
    assert formula_utils.CURATED_FORMULAS is registry.CURATED_FORMULAS
    assert pubchem_client.NON_SMALL_MOLECULE_BLOCKLIST is registry.NON_SMALL_MOLECULE_BLOCKLIST
    assert pubchem_client.is_non_small_molecule is registry.is_non_small_molecule
    assert search.clean_scientific_text is text_formatting.clean_scientific_text

    # Similarity facade exports match discovery.chem.* by identity
    assert similarity.FG_PATTERNS is descriptors.FG_PATTERNS
    assert similarity.standardize_organic_core is descriptors.standardize_organic_core
    assert similarity.get_morgan_fingerprint is descriptors.get_morgan_fingerprint
    assert similarity.calculate_esol is descriptors.calculate_esol
    assert similarity.get_aromatic_proportion is descriptors.get_aromatic_proportion
    assert similarity.calculate_delaney_esol is descriptors.calculate_delaney_esol
    assert similarity.is_esol_applicable is descriptors.is_esol_applicable
    assert similarity.compute_mol_descriptors is descriptors.compute_mol_descriptors
    assert similarity.detect_functional_groups is descriptors.detect_functional_groups
    assert similarity.normalize_baseline_salt is salt_parser.normalize_baseline_salt
    assert similarity.COMPATIBILITY_MATRIX is compatibility.COMPATIBILITY_MATRIX
    assert similarity.assess_electrolyte_compatibility is compatibility.assess_electrolyte_compatibility
    assert similarity.generate_chemoinformatic_rationale is compatibility.generate_chemoinformatic_rationale
    assert similarity.RDKitSimilarityEngine is similarity_engine.RDKitSimilarityEngine

    # Formula utils facade exports match discovery.chem.* by identity
    assert formula_utils.is_chemical_formula is formula_parser.is_chemical_formula
    assert formula_utils.mol_to_conventional_formula is formula_parser.mol_to_conventional_formula
    assert formula_utils.normalize_formula_to_conventional is formula_parser.normalize_formula_to_conventional
    assert formula_utils.get_chemical_formula is formula_parser.get_chemical_formula
    assert formula_utils.format_chem_formula is formula_parser.format_chem_formula
    assert formula_utils._canonicalize_condition_salt is salt_parser.canonicalize_condition_salt
    assert formula_utils.normalize_condition_key is concentration.normalize_condition_key
    assert formula_utils.parse_and_convert_concentration is concentration.parse_and_convert_concentration
    assert formula_utils.convert_concentration_to_mM is concentration.convert_concentration_to_mM
    assert formula_utils.format_solubility_conc is concentration.format_solubility_conc
    assert formula_utils.normalize_unit is concentration.normalize_unit


def test_ref05_facades_are_thin_and_extractor_decoupled_from_search():
    """Verify similarity.py and formula_utils.py are thin facades and extractor.py does not import discovery.search."""
    sim_lines = (ROOT_DIR / "discovery" / "similarity.py").read_text(encoding="utf-8").splitlines()
    fu_lines = (ROOT_DIR / "discovery" / "formula_utils.py").read_text(encoding="utf-8").splitlines()
    assert len(sim_lines) < 100
    assert len(fu_lines) < 100

    ext_tree = ast.parse((ROOT_DIR / "discovery" / "extractor.py").read_text(encoding="utf-8"))
    for node in ast.walk(ext_tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.module != "discovery.search", "extractor.py must import clean_scientific_text from discovery.text_formatting"


# ---------------------------------------------------------------------------
# 2. 4-Way Unified Salt Parser Parity
# ---------------------------------------------------------------------------

def test_ref05_unified_salt_parser_structured_and_four_caller_parity():
    """Structured parse_salt matches all 4 downstream salt normalizers across aliases, units, and multi-salt WiSE."""
    cfg = domain_config.ZIBDomainConfig()

    # Structured fields
    p_otf = salt_parser.parse_salt("1 M Zn(CF3SO3)2")
    assert p_otf.canonical_salt == "Zn(OTf)2"
    assert p_otf.conc_value == pytest.approx(1.0)
    assert p_otf.conc_unit == "M"
    assert p_otf.is_multi_salt is False
    assert p_otf.is_unspecified is False

    p_wise = salt_parser.parse_salt("20 m LiTFSI + 1 M Zn(TFSI)2")
    assert p_wise.is_multi_salt is True
    assert p_wise.canonical_salt == "Zn(TFSI)2"
    assert p_wise.conc_value == pytest.approx(1.0)
    assert p_wise.conc_unit == "M"
    assert len(p_wise.parts) == 2

    p_unspec = salt_parser.parse_salt("Unspecified / Not reported")
    assert p_unspec.is_unspecified is True
    assert p_unspec.canonical_salt is None

    # 4-way cross-caller agreement
    cases = [
        ("2 M ZnSO₄", "ZnSO4", "2 M ZnSO4", "2Mznso4", ("ZnSO4", 2.0)),
        ("1 M Zn(CF3SO3)2", "Zn(OTf)2", "1 M Zn(OTf)2", "1Mznotf2", ("Zn(OTf)2", 1.0)),
        ("1.5 M Zn(OAc)2", "Zn(CH3COO)2", "1.5 M Zn(CH3COO)2", "1.5Mznch3coo2", ("Zn(CH3COO)2", 1.5)),
        ("1.2 M Zn(CH3CO2)2", "Zn(CH3COO)2", "1.2 M Zn(CH3COO)2", "1.2Mznch3coo2", ("Zn(CH3COO)2", 1.2)),
        ("30 m ZnCl2", "ZnCl2", "30 m ZnCl2", "30mzncl2", ("ZnCl2", 5.0)),
        ("zinc sulfate", "ZnSO4", "ZnSO4", "znso4", ("ZnSO4", 2.0)),
        ("2 M Zn(OTf)2 vs ZnSO4", "Zn(OTf)2", "2 M Zn(OTf)2", "2Mznotf2", ("Zn(OTf)2", 2.0)),
        ("20 m LiTFSI + 1 m Zn(TFSI)2", "Zn(TFSI)2", "1 m Zn(TFSI)2", "1mzntfsi2+20mlitfsi", ("Zn(TFSI)2", 4.0)),
        ("20 M LiTFSI + 1 M Zn(TFSI)2", "Zn(TFSI)2", "1 M Zn(TFSI)2", "1Mzntfsi2+20Mlitfsi", ("Zn(TFSI)2", 1.0)),
        ("2 mol/kg ZnSO4", "ZnSO4", "2 mol/kg ZnSO4", "2mznso4", ("ZnSO4", 2.0)),
    ]
    for raw, exp_base, exp_label, exp_cond, exp_anchor in cases:
        assert similarity.normalize_baseline_salt(raw) == exp_base
        assert cfg.normalize_salt(raw) == exp_label
        assert formula_utils._canonicalize_condition_salt(raw) == exp_cond
        assert concentration_anchor.parse_salt_string(raw) == exp_anchor


# ---------------------------------------------------------------------------
# 3. Unified Unit Normalization & Concentration Conversion
# ---------------------------------------------------------------------------

def test_ref05_unified_unit_normalization_and_ppb_liter_drift_closed():
    """domain_config.normalize_unit and concentration.normalize_unit share one implementation without drift."""
    cfg = domain_config.ZIBDomainConfig()
    unit_cases = [
        ("", "mM"),
        ("mM", "mM"),
        ("mm", "mm"),
        ("M", "M"),
        ("m", "m"),
        ("mol/L", "M"),
        ("mol·L⁻¹", "M"),
        ("mol/liter", "M"),
        ("mmol/litre", "mM"),
        ("mol/kg", "mol/kg"),
        ("molal", "mol/kg"),
        ("uM", "µM"),
        ("µM", "µM"),
        ("µm", "µm"),
        ("nM", "nM"),
        ("nm", "nm"),
        ("weight %", "wt%"),
        ("vol %", "vol%"),
        ("mol %", "mol%"),
        ("g/L", "g/L"),
        ("mg/mL", "mg/mL"),
        ("mg/L", "mg/L"),
        ("ug/mL", "µg/mL"),
        ("ppm", "ppm"),
        ("PPB", "ppb"),
    ]
    for raw_u, expected in unit_cases:
        assert cfg.normalize_unit(raw_u) == expected
        assert concentration.normalize_unit(raw_u, default="mM") == expected

    # Empty-string default is explicit & configurable
    assert concentration.normalize_unit("", default="") == ""

    # ppb and liter/litre conversions work consistently
    val_ppb, unit_ppb, is_mol_ppb = concentration.parse_and_convert_concentration(180.16, "ppb", mw=180.16)
    assert val_ppb == pytest.approx(0.001)
    assert unit_ppb == "mM"
    assert is_mol_ppb is True
    assert concentration.parse_and_convert_concentration(50.0, "ppb", mw=None) == (50.0, "ppb", False)
    assert concentration.parse_and_convert_concentration(0.5, "mol/litre") == (500.0, "mM", True)


# ---------------------------------------------------------------------------
# 4. Unified Name -> SMILES Resolver Closing Offline Alias Drift
# ---------------------------------------------------------------------------

def test_ref05_unified_resolver_closes_offline_alias_drift_in_importer():
    """TEABr, EDTA-CuNa2, SC, DMSO, CTAB, SDS, DU, DMI resolve offline in BOTH similarity and additive_importer."""
    aliases = ["TEABr", "EDTA-CuNa2", "SC", "DMSO", "CTAB", "SDS", "DU", "DMI", "CuSO4", "MnSO4"]
    sim_engine = similarity.RDKitSimilarityEngine(pubchem_client=None)

    records = [{"name": a, "concentration": "10 mM", "salt": "2 M ZnSO4"} for a in aliases]
    cands, stats = additive_importer.deduplicate_and_resolve_additives(records, resolve_pubchem=False)
    assert stats["pubchem_resolved"] == 0
    assert len(cands) == len(aliases)

    by_name = {c.name: c for c in cands}
    for alias in aliases:
        sim_smi = sim_engine.resolve_chemical_name_to_smiles(alias)
        assert sim_smi is not None, f"RDKitSimilarityEngine failed to resolve offline alias '{alias}'"
        imp_cand = by_name[alias]
        assert imp_cand.smiles != "", f"additive_importer failed to resolve offline alias '{alias}'"
        # Canonical RDKit structures match identically
        sim_canon = Chem.MolToSmiles(Chem.MolFromSmiles(sim_smi), canonical=True, isomericSmiles=True)
        imp_canon = Chem.MolToSmiles(Chem.MolFromSmiles(imp_cand.smiles), canonical=True, isomericSmiles=True)
        assert imp_canon == sim_canon
        assert imp_cand.molecular_weight > 0.0

    # Blocklisted nanomaterials remain blocked unless valid SMILES is explicitly supplied
    blocked_res = resolver.resolve_chemical_structure("Graphene oxide", pubchem_client=None)
    assert blocked_res.source == "blocked"
    assert blocked_res.smiles is None

    explicit_res = resolver.resolve_chemical_structure(
        "Custom Molecule", provided_smiles="C(=O)(N)N", pubchem_client=None
    )
    assert explicit_res.source == "provided_smiles"
    assert explicit_res.smiles == "NC(N)=O"


# ---------------------------------------------------------------------------
# 5. Declarative Compatibility Matrix & Localized Rationale (EN/FR/ZH)
# ---------------------------------------------------------------------------

def test_ref05_declarative_compatibility_matrix_completeness():
    """COMPATIBILITY_MATRIX covers all 8 functional groups x all 6 SUPPORTED_SALTS with non-empty entries."""
    expected_groups = set(compatibility.PRIMARY_GROUP_PRIORITY) | {"general"}
    assert set(compatibility.COMPATIBILITY_MATRIX.keys()) == expected_groups

    for group, salt_map in compatibility.COMPATIBILITY_MATRIX.items():
        assert set(salt_map.keys()) == set(registry.SUPPORTED_SALTS), f"Missing salts for group '{group}'"
        for salt, (status, eff, notes) in salt_map.items():
            assert status in ("Highly Compatible", "Compatible", "Caution / Conditional")
            assert eff in ("High", "Moderate", "Conditional")
            assert len(notes) > 20, f"Empty note for {group}/{salt}"

    # Representative molecules for all 8 functional groups across all 6 baselines + None
    rep_smiles = {
        "polyol": "OCC(O)CO",
        "amide_urea": "C(=O)(N)N",
        "thiocarbonyl": "C(=S)(N)N",
        "quaternary_ammonium": "CC[N+](CC)(CC)CC.[Br-]",
        "sulfoxide": "CS(=O)C",
        "ether_polyether": "COCCOC",
        "carboxylate": "C(CC(=O)O)C(=O)O",
        "general": "c1ccccc1",
    }
    for _grp, smi in rep_smiles.items():
        mol = Chem.MolFromSmiles(smi)
        for baseline in [*registry.SUPPORTED_SALTS, None]:
            note, breakdown = compatibility.assess_electrolyte_compatibility(mol, baseline_electrolyte=baseline)
            assert len(note) > 20
            assert len(breakdown) == 6
            if baseline is not None:
                assert breakdown[baseline].status == "Validated"
                assert breakdown[baseline].expected_effectiveness == "High"


def test_ref05_localized_rationale_keys_and_find_similar_candidates_lang():
    """generate_chemoinformatic_rationale uses localization.py keys cleanly in EN/FR/ZH and find_similar_candidates honors lang."""
    for lang in ("en", "fr", "zh"):
        for key in ("rationale_anchored_to", "hypothesis_esol_outside", "hypothesis_ultra_high_solubility"):
            assert key in TRANSLATIONS[lang], f"Missing localization key '{key}' for '{lang}'"
        # No raw <strong> tags in rationale_anchored_to (UI renders **...** via _escape_with_safe_bold)
        assert "<strong>" not in TRANSLATIONS[lang]["rationale_anchored_to"]
        assert "**{parent}**" in TRANSLATIONS[lang]["rationale_anchored_to"]

    glycerol = Chem.MolFromSmiles("OCC(O)CO")
    sodium_citrate = Chem.MolFromSmiles("[Na+].[Na+].[Na+].C(C(=O)[O-])C(CC(=O)[O-])(C(=O)[O-])O")
    for lang in ("en", "fr", "zh"):
        # Branch 1: Outside ESOL domain (ionic salt)
        r_out = compatibility.generate_chemoinformatic_rationale(
            "Sodium citrate", sodium_citrate, "Citric Acid", 0.42, logs=5.0, lang=lang
        )
        expected_out_marker = {
            "en": "Outside ESOL domain",
            "fr": "hors du domaine d'applicabilité Delaney ESOL",
            "zh": "超出 Delaney ESOL 适用域",
        }[lang]
        assert expected_out_marker in r_out["physical_hypothesis"]
        if lang != "en":
            assert "Outside ESOL domain" not in r_out["physical_hypothesis"]
        assert "**Citric Acid**" in r_out["parent_anchor"]
        assert "<strong>" not in r_out["parent_anchor"]

        # Branch 2: Ultra-high solubility (LogS > 1.0)
        r_ultra = compatibility.generate_chemoinformatic_rationale(
            "Glycerol", glycerol, "D-Sorbitol", 0.65, logs=1.25, lang=lang
        )
        assert "LogS > 1.0" in r_ultra["physical_hypothesis"]

        # Branch 3: High solubility (-2.0 < LogS <= 1.0)
        r_high = compatibility.generate_chemoinformatic_rationale(
            "Glycerol", glycerol, "D-Sorbitol", 0.65, logs=-0.5, lang=lang
        )
        expected_high = get_text("hypothesis_high_solubility", lang=lang, parent="D-Sorbitol", ceiling=round((10.0 ** -0.5) * 1000.0, 1))
        assert r_high["physical_hypothesis"] == expected_high

        # Branch 4: Low solubility capped (LogS <= -2.0)
        r_cap = compatibility.generate_chemoinformatic_rationale(
            "Glycerol", glycerol, "D-Sorbitol", 0.65, logs=-3.0, lang=lang
        )
        expected_cap = get_text("hypothesis_esol_capped", lang=lang, parent="D-Sorbitol", ceiling=0.8)
        assert r_cap["physical_hypothesis"] == expected_cap

    # find_similar_candidates honors lang='fr' and lang='zh' instead of hardcoding English
    eng = similarity.RDKitSimilarityEngine(pubchem_client=None)
    hits_en = eng.find_similar_candidates("OCC(O)CO", top_n=1, threshold=0.20, use_pubchem=False, parent_name="Glycerol", lang="en")
    hits_fr = eng.find_similar_candidates("OCC(O)CO", top_n=1, threshold=0.20, use_pubchem=False, parent_name="Glycerol", lang="fr")
    hits_zh = eng.find_similar_candidates("OCC(O)CO", top_n=1, threshold=0.20, use_pubchem=False, parent_name="Glycerol", lang="zh")
    assert hits_en and hits_fr and hits_zh
    assert "Based on reference literature molecule" in (hits_en[0].ai_rationale or "")
    assert "Basé sur la molécule de la littérature" in (hits_fr[0].ai_rationale or "")
    assert "基于文献已验证分子" in (hits_zh[0].ai_rationale or "")


# ---------------------------------------------------------------------------
# 6. Pre-Compiled Text Formatting
# ---------------------------------------------------------------------------

def test_ref05_text_formatting_rules_are_precompiled_and_accurate():
    """Verify all clean_scientific_text and formula boundary regexes are pre-compiled Pattern objects."""
    assert len(text_formatting._CLEAN_SCIENTIFIC_RULES) >= 150
    for pat, _ in text_formatting._CLEAN_SCIENTIFIC_RULES:
        assert isinstance(pat, re.Pattern)
    for pat, _ in text_formatting._BOUNDARY_FORMULA_RULES:
        assert isinstance(pat, re.Pattern)

    assert text_formatting.clean_scientific_text("2 M Zn(CF3SO3)2 at 2 mA cm-2 with Zn2+ ions") == (
        "2 M Zn(CF₃SO₃)₂ at 2 mA/cm² with Zn²⁺ ions"
    )
    assert formula_utils.format_chem_formula("Cl-rich interphase in 2 M ZnSO4") == "Cl-rich interphase in 2 M ZnSO₄"


# ---------------------------------------------------------------------------
# 7. Unified HTTP Client (Retry-After math.isfinite Guard, Backoff, Limiter)
# ---------------------------------------------------------------------------

def test_ref05_http_client_retry_after_isfinite_guard_and_backoff():
    """parse_retry_after rejects NaN/inf/negative strings; request_with_retry handles backoff, closing, and rate limiting."""
    assert http_client.parse_retry_after("nan") is None
    assert http_client.parse_retry_after("inf") is None
    assert http_client.parse_retry_after("-inf") is None
    assert http_client.parse_retry_after("-3.0") is None
    assert http_client.parse_retry_after("Wed, 21 Oct 2026 07:28:00 GMT") is None
    assert http_client.parse_retry_after(None) is None
    assert http_client.parse_retry_after("2.5", max_delay=5.0) == pytest.approx(2.5)
    assert http_client.parse_retry_after("99.0", max_delay=5.0) == pytest.approx(5.0)

    # Non-finite Retry-After falls back cleanly to exponential backoff instead of crashing or sleeping forever
    assert http_client.compute_retry_delay(0, backoff_base=0.5, retry_after_header="nan", max_retry_after=5.0) == pytest.approx(0.5)
    assert http_client.compute_retry_delay(1, backoff_base=0.5, retry_after_header="inf", max_retry_after=5.0) == pytest.approx(1.0)
    assert http_client.compute_retry_delay(0, backoff_base=0.5, retry_after_header="0.1", max_retry_after=10.0, floor_retry_after_to_backoff=True) == pytest.approx(0.5)
    assert http_client.compute_retry_delay(0, backoff_base=0.5, retry_after_header="0.1", max_retry_after=5.0, floor_retry_after_to_backoff=False) == pytest.approx(0.1)

    # Verify request_with_retry closes retryable response, calls throttle_fn, and succeeds on retry
    closed_flags: List[bool] = []
    throttled_calls: List[int] = []
    slept: List[float] = []

    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "nan"})
    resp_429.close.side_effect = lambda: closed_flags.append(True)
    resp_200 = MagicMock(status_code=200, headers={})

    sess = MagicMock(spec=requests.Session)
    sess.get.side_effect = [resp_429, resp_200]

    with patch("discovery.http_client.time.sleep", side_effect=lambda d: slept.append(d)):
        out = http_client.request_with_retry(
            sess,
            "GET",
            "https://example.org/api",
            max_retries=2,
            backoff_base=0.25,
            max_retry_after=5.0,
            throttle_fn=lambda: throttled_calls.append(1),
        )

    assert out is resp_200
    assert len(closed_flags) == 1
    assert len(throttled_calls) == 2
    assert len(slept) == 1 and math.isfinite(slept[0]) and slept[0] == pytest.approx(0.25)

    # SemanticScholarClient._request_with_retry also guards NaN Retry-After via shared http_client
    s2_slept: List[float] = []
    s2_resp_503 = MagicMock(status_code=503, headers={"Retry-After": "inf"})
    s2_resp_ok = MagicMock(status_code=200, headers={})
    s2_sess = MagicMock(spec=requests.Session)
    s2_sess.get.side_effect = [s2_resp_503, s2_resp_ok]
    s2_client = search.SemanticScholarClient(session=s2_sess, max_retries=2, backoff_base=0.2)
    with patch("discovery.http_client.time.sleep", side_effect=lambda d: s2_slept.append(d)):
        res_s2 = s2_client._request_with_retry("https://api.openalex.org/works")
    assert res_s2 is s2_resp_ok
    assert s2_slept == [pytest.approx(0.2)]

    # MonotonicRateLimiter enforces spacing when interval > elapsed
    limiter = http_client.MonotonicRateLimiter()
    lim_sleeps: List[float] = []
    clock_vals = iter([10.0, 10.0, 10.05, 10.25])
    with patch("discovery.http_client.time.monotonic", side_effect=lambda: next(clock_vals)), \
         patch("discovery.http_client.time.sleep", side_effect=lambda d: lim_sleeps.append(d)):
        limiter.wait(0.25)  # first call sets baseline 10.0
        limiter.wait(0.25)  # 0.05s elapsed -> sleeps 0.20s
    assert len(lim_sleeps) == 1
    assert lim_sleeps[0] == pytest.approx(0.20)
