"""
Isolated Synthetic Literature & Formulation Test Fixtures.

STRICTLY FOR AUTOMATED TESTS INSIDE `tests/`.
Uses obviously fictitious placeholder author names, synthetic venue names,
and CrossRef's reserved `10.5555/` test DOI prefix — never real people,
real institutions, or plausible-looking fake DOIs, and never bundled into
user-facing `samples/` or production demo modes.
"""

from __future__ import annotations

from typing import List, Optional

from models import (
    CandidateMolecule,
    Concentration,
    ExtractedAdditive,
    ExtractionResult,
    PaperMetadata,
    ZincIonBatteryContext,
)


_SYNTHETIC_SEED_ENTRIES = [
    (
        "Trehalose",
        "10 mM",
        "2 M ZnSO4",
        "Regulating Solvation Sheaths via Trehalose Additive for Dendrite-Free Aqueous Zinc Batteries",
        "In this synthetic study, adding 10 mM trehalose to 2 M ZnSO4 aqueous electrolyte "
        "modulates the primary Zn2+ solvation sheath, suppresses hydrogen evolution, and enables "
        "reversible Zn plating/stripping at 1 mA/cm2 for over 1200 hours.",
        2025,
        142,
    ),
    (
        "D-Sorbitol",
        "15 mM",
        "2 M ZnSO4",
        "Polyol Coordination Chemistry with D-Sorbitol Additive in Aqueous Zinc Anodes",
        "Synthetic screening demonstrates that 15 mM D-Sorbitol in 2 M ZnSO4 forms a zincophilic "
        "adsorption layer on the Zn metal surface, lowering nucleation overpotential at 2 mA/cm2.",
        2024,
        118,
    ),
    (
        "Thiourea",
        "10 mM",
        "2 M ZnSO4",
        "Interfacial Adsorption of Thiourea Electrolyte Additive for Stable Zinc Stripping",
        "A synthetic benchmark showing 10 mM thiourea in 2 M ZnSO4 regulates electric double-layer "
        "structure and inhibits dendritic growth at 1 mA/cm2 across extended symmetric cycling.",
        2024,
        96,
    ),
    (
        "Glycine",
        "30 mM",
        "2 M ZnSO4",
        "Zwitterionic Glycine Additive for Buffering Interfacial pH in Aqueous Zn Batteries",
        "Adding 30 mM glycine into 2 M ZnSO4 buffers interfacial pH swings and suppresses "
        "byproduct formation on Zn anodes tested at 2 mA/cm2.",
        2024,
        85,
    ),
    (
        "Glucose",
        "20 mM",
        "2 M ZnSO4",
        "Monosaccharide Glucose Solvation Modifier for Long-Life Aqueous Zn-Ion Electrolytes",
        "Introduction of 20 mM glucose into 2 M ZnSO4 reduces active free water activity and "
        "suppresses parasitic HER at 1 mA/cm2.",
        2023,
        74,
    ),
    (
        "Urea",
        "25 mM",
        "2 M ZnSO4",
        "Hydrogen-Bond Network Reconstruction via Urea Additive in Aqueous Zinc Sulfate",
        "Formulating 25 mM urea in 2 M ZnSO4 disrupts the bulk hydrogen-bonding network and "
        "promotes uniform (002)-textured Zn electrodeposition at 2 mA/cm2.",
        2023,
        63,
    ),
    (
        "Succinic acid",
        "12 mM",
        "2 M ZnSO4",
        "Dicarboxylate Chelation by Succinic Acid Additive for Corrosion-Resistant Zn Anodes",
        "In 2 M ZnSO4 electrolyte, 12 mM succinic acid coordinates Zn2+ ions and reduces corrosion "
        "current density during resting and cycling at 1 mA/cm2.",
        2023,
        52,
    ),
    (
        "Tetraethylammonium bromide",
        "50 mM",
        "2 M ZnSO4",
        "Electrostatic Shielding via Tetraethylammonium Bromide Additive for Zinc Metal Anodes",
        "A 50 mM tetraethylammonium bromide additive in 2 M ZnSO4 provides cationic electrostatic "
        "shielding at dendrite tips, stabilizing symmetric cells at 5 mA/cm2.",
        2022,
        41,
    ),
]


def build_synthetic_literature_corpus(total: int = 60) -> List[PaperMetadata]:
    """Build a deterministic corpus of synthetic PaperMetadata entries for offline UI pagination tests."""
    papers: List[PaperMetadata] = []
    n_seeds = len(_SYNTHETIC_SEED_ENTRIES)
    for idx in range(total):
        add_name, conc_str, salt_str, base_title, base_abs, base_year, base_cit = _SYNTHETIC_SEED_ENTRIES[
            idx % n_seeds
        ]
        batch_num = (idx // n_seeds) + 1
        suffix = "" if batch_num == 1 else f" — Series {batch_num} (Case {idx + 1})"
        papers.append(
            PaperMetadata(
                paper_id=f"syn_paper_{idx + 1:03d}",
                title=f"{base_title}{suffix}",
                authors=[f"Test Researcher {idx + 1}A", f"Test Researcher {idx + 1}B"],
                year=max(2019, base_year - (batch_num - 1) % 3),
                venue="Synthetic Electrochemistry Test Journal",
                doi=f"10.5555/test-zib-{idx + 1:04d}",
                open_access_pdf_url=f"https://example.invalid/papers/syn_{idx + 1:03d}.pdf",
                citation_count=max(1, base_cit - idx),
                abstract=f"{base_abs} [Synthetic test record #{idx + 1}: {conc_str} {add_name} in {salt_str}.]",
                source="synthetic_test_fixture",
                data_origin="synthetic_fixture",
            )
        )
    return papers


SYNTHETIC_TEST_PAPERS: List[PaperMetadata] = build_synthetic_literature_corpus(60)


def query_synthetic_test_papers(
    query: str = "",
    limit: int = 25,
    sort: str = "relevance",
    offset: int = 0,
) -> List[PaperMetadata]:
    """Rank, sort, and paginate isolated synthetic test papers without touching `samples/` or live APIs."""
    pool = [p.model_copy(deep=True) for p in SYNTHETIC_TEST_PAPERS]
    safe_offset = max(0, int(offset or 0))
    safe_limit = max(0, int(limit or 0))
    if not pool or safe_limit <= 0 or safe_offset >= len(pool):
        return []

    if query and query.strip():
        terms = [t.lower().strip('"\'.,;()[]') for t in query.split() if len(t) > 1]
        scored = []
        for pos, p in enumerate(pool):
            title_l = (p.title or "").lower()
            abs_l = (p.abstract or "").lower()
            score = sum(3 if t in title_l else (1 if t in abs_l else 0) for t in terms)
            scored.append((score, -pos, p))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        pool = [p for _, _, p in scored]

    if sort == "date":
        pool.sort(key=lambda p: p.year or 0, reverse=True)
    elif sort == "citations":
        pool.sort(key=lambda p: p.citation_count or 0, reverse=True)

    return pool[safe_offset : safe_offset + safe_limit]


def make_synthetic_extraction(
    *,
    additive_name: str = "D-Sorbitol",
    smiles: str = "O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO",
    conc_value: float = 15.0,
    conc_unit: str = "mM",
    baseline_electrolyte: str = "2 M ZnSO4",
    paper_id: str = "syn_ext_001",
    title: str = "Synthetic Polyol Electrolyte Additive Test Case",
) -> ExtractionResult:
    """Create an isolated synthetic ExtractionResult for offline pipeline/BO tests."""
    return ExtractionResult(
        paper_metadata=PaperMetadata(
            paper_id=paper_id,
            title=title,
            authors=["Test Researcher A"],
            year=2025,
            venue="Synthetic Electrochemistry Test Journal",
            doi="10.5555/test-zib-ext-001",
            abstract=f"Synthetic fixture testing {conc_value:g} {conc_unit} {additive_name} in {baseline_electrolyte}.",
            source="synthetic_test_fixture",
            data_origin="synthetic_fixture",
        ),
        additives=[
            ExtractedAdditive(
                name=additive_name,
                smiles=smiles,
                optimal_concentration=Concentration(
                    value=conc_value,
                    unit=conc_unit,
                    raw_text=f"{conc_value:g} {conc_unit}",
                ),
                primary_mechanisms=["Zn2+ solvation sheath modulation", "Dendrite suppression"],
                mechanism_summary="Synthetic test mechanism for formulation pipeline validation.",
                battery_context=ZincIonBatteryContext(
                    baseline_electrolyte=baseline_electrolyte,
                    cell_type="Zn||Zn symmetric",
                ),
                confidence_score=0.95,
                extraction_method="synthetic_test_fixture",
                evidence_verified=True,
            )
        ],
        candidate_molecules=[],
        extraction_summary=f"Synthetic test extraction for {additive_name}.",
        source_type="text",
        data_origin="synthetic_fixture",
    )


def make_synthetic_candidate(
    *,
    name: str = "Test Polyol Alpha",
    smiles: str = "OCC(O)CO",
    conc: Optional[float] = 15.0,
    unit: Optional[str] = "mM",
    salt: str = "2 M ZnSO4",
    is_literature_additive: bool = True,
    similarity_score: Optional[float] = None,
    logs: Optional[float] = 0.45,
    provenance: Optional[str] = None,
    formula: Optional[str] = "C3H8O3",
) -> CandidateMolecule:
    """Build a synthetic CandidateMolecule for isolated UI and backend unit tests."""
    sim = (1.0 if is_literature_additive else 0.85) if similarity_score is None else similarity_score
    return CandidateMolecule(
        name=name,
        smiles=smiles,
        similarity_score=sim,
        similarity_metric="Direct Literature Finding" if is_literature_additive else "Tanimoto (Morgan R=2)",
        molecular_weight=92.09,
        logp=-1.76,
        logs=logs,
        tpsa=60.69,
        hbd=3,
        hba=3,
        rotatable_bonds=2,
        rationale="Synthetic test candidate fixture.",
        chemical_formula=formula,
        reported_concentration=conc,
        reported_concentration_unit=unit,
        parent_baseline_electrolyte=salt,
        is_literature_additive=is_literature_additive,
        provenance=provenance or ("online_mined" if is_literature_additive else "curated"),
    )
