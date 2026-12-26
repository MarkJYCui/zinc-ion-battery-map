"""
Phase 1 literature discovery runner and curated RDKit fallback builder.

Extracted from `map_orchestrator.py` (`CQ2-01` / `CQ2-08`) to keep literature
iteration, narrowed error logging, and curated ZIB additive descriptor fallback
cohesive and independently testable.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, Union

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from discovery.formula_utils import format_chem_formula
from discovery.literature_engine import LiteratureDiscoveryEngine
from discovery.similarity import (
    CURATED_ZIB_ADDITIVES,
    compute_mol_descriptors,
    detect_functional_groups,
)
from models import (
    CandidateMolecule,
    Concentration,
    ExtractedAdditive,
    ExtractionResult,
    PaperMetadata,
    ZincIonBatteryContext,
)

logger = logging.getLogger("MAPOrchestrator")

_PAPER_EXTRACTION_ERRORS: Tuple[Type[BaseException], ...] = (
    RuntimeError,
    ValueError,
    TypeError,
    LookupError,
    OSError,
)


def _select_curated_matches(query: str) -> List[Dict[str, Any]]:
    """Select curated ZIB additives matching `query`, preferring small molecules with valid SMILES."""
    q_lower = query.lower()
    q_tokens = [w for w in re.split(r"\W+", q_lower) if len(w) >= 2]
    matched: List[Dict[str, Any]] = [
        m
        for m in CURATED_ZIB_ADDITIVES
        if q_lower in str(m["name"]).lower()
        or any(w in str(m["name"]).lower() for w in q_tokens)
    ]
    if not matched:
        matched = [m for m in CURATED_ZIB_ADDITIVES if not m.get("is_polymer") and m.get("smiles")][:3]

    matched_small = [m for m in matched if not m.get("is_polymer") and m.get("smiles")]
    return matched_small + [m for m in matched if m not in matched_small]


def _build_curated_candidate(item: Dict[str, Any], query: str) -> CandidateMolecule:
    """Build a `CandidateMolecule` from a curated additive entry using real RDKit descriptors."""
    name = str(item["name"])
    smi = str(item.get("smiles") or "").strip()
    mol = Chem.MolFromSmiles(smi) if smi else None

    if mol is not None and mol.GetNumAtoms() > 0:
        desc = compute_mol_descriptors(mol)
        formula = format_chem_formula(rdMolDescriptors.CalcMolFormula(mol))
        logs_val = desc["logs"]
        esol_note = (
            f"Delaney ESOL LogS={logs_val:.2f}"
            if logs_val is not None
            else f"Outside ESOL domain ({desc['esol_reason']})"
        )
        return CandidateMolecule(
            name=name,
            smiles=smi,
            similarity_score=1.0,
            molecular_weight=desc["molecular_weight"],
            logp=desc["logp"],
            logs=logs_val,
            tpsa=desc["tpsa"],
            hbd=desc["hbd"],
            hba=desc["hba"],
            rotatable_bonds=desc["rotatable_bonds"],
            chemical_formula=formula,
            rationale=f"Selected from curated ZIB pool matching '{query}' (RDKit descriptors computed; {esol_note}).",
            sdl_formulation_notes=(
                f"Curated fallback baseline (not extracted from live paper); {esol_note}."
            ),
            parent_baseline_electrolyte="2 M ZnSO4",
        )

    return CandidateMolecule(
        name=name,
        smiles="",
        similarity_score=1.0,
        molecular_weight=0.0,
        logp=0.0,
        logs=None,
        tpsa=0.0,
        hbd=0,
        hba=0,
        rotatable_bonds=0,
        rationale=(
            f"Selected from curated ZIB pool matching '{query}' "
            "(polymer / non-small-molecule; RDKit descriptors inapplicable)."
        ),
        sdl_formulation_notes=(
            "Polydisperse polymer / macromolecule; verify experimental solubility before dispensing."
        ),
        parent_baseline_electrolyte="2 M ZnSO4",
    )


def build_curated_fallback_extraction(query: str) -> ExtractionResult:
    """Build a fallback `ExtractionResult` from `CURATED_ZIB_ADDITIVES` with real RDKit descriptors."""
    ordered_matched = _select_curated_matches(query)
    candidates = [_build_curated_candidate(item, query) for item in ordered_matched]

    first = ordered_matched[0]
    first_name = str(first["name"])
    first_smi = str(first.get("smiles") or "").strip() or None
    first_mol = Chem.MolFromSmiles(first_smi) if first_smi else None
    first_fgs = detect_functional_groups(first_mol, first_name)

    additives = [
        ExtractedAdditive(
            name=first_name,
            smiles=first_smi,
            optimal_concentration=Concentration(
                value=15.0,
                unit="mM",
                raw_text="15 mM (curated default baseline)",
            ),
            concentration_range_tested=[],
            functional_groups=first_fgs,
            primary_mechanisms=["Solvation modulation", "HER suppression"],
            mechanism_summary=(
                "Curated ZIB additive baseline (fallback when live literature extraction returned no additives)."
            ),
            battery_context=ZincIonBatteryContext(
                baseline_electrolyte="2 M ZnSO4",
                solvent="H2O",
                anode_material="Zn foil",
                cell_format="Symmetric",
            ),
            confidence_score=0.35,
            extraction_evidence="Curated ZIB additive pool fallback (not extracted from a retrieved publication).",
            extraction_method="curated_fallback",
            evidence_verified=False,
            data_origin="curated_fallback",
        )
    ]
    return ExtractionResult(
        paper_metadata=PaperMetadata(
            paper_id="curated_zib_database",
            title="Curated Aqueous Zinc-Ion Battery Additives Database (Fallback)",
            year=2024,
            data_origin="curated_fallback",
        ),
        additives=additives,
        candidate_molecules=candidates,
        extraction_summary=(
            f"Fallback curated pool selected {len(additives)} additive and "
            f"{len(candidates)} candidate(s) matching '{query}' with computed RDKit descriptors."
        ),
        source_type="curated_database",
        data_origin="curated_fallback",
    )


def run_discovery_phase(
    query: Optional[str] = None,
    from_extraction: Optional[Union[str, Path]] = None,
    candidate_pool: Optional[List[Dict[str, str]]] = None,
    limit: int = 5,
) -> ExtractionResult:
    """
    Execute Phase 1 discovery or ingest an existing extraction JSON file.

    Iterates through `papers[:limit]` before falling back to curated ZIB additives,
    computing real RDKit descriptors (with domain-gated Delaney ESOL) on fallback entries.
    """
    if from_extraction:
        ext_path = Path(from_extraction)
        if not ext_path.is_file():
            raise FileNotFoundError(f"Extraction file not found: {ext_path}")
        with open(ext_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ExtractionResult.model_validate(data)

    if not query:
        raise ValueError("Must provide either 'query' or 'from_extraction' to run discovery.")

    logger.info("Running autonomous literature discovery for query: '%s'", query)
    engine = LiteratureDiscoveryEngine(candidate_pool=candidate_pool)
    papers = engine.search_literature(query=query, limit=limit)

    for paper in papers[: max(1, int(limit))]:
        text = f"{paper.title or ''}\n{paper.abstract or ''}".strip()
        if not text:
            continue
        try:
            res = engine.process_paper_text(paper_metadata=paper, text=text)
            if res.additives or res.candidate_molecules:
                return res
        except _PAPER_EXTRACTION_ERRORS as exc:
            logger.warning(
                "Paper extraction encountered error on '%s': %s; trying next paper.",
                paper.paper_id,
                exc,
            )

    logger.info("Semantic search returned no extractable additives; using curated ZIB additive pool.")
    return build_curated_fallback_extraction(query)
