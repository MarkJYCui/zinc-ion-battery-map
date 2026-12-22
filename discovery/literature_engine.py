"""
Literature Discovery and Extraction Engine.
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Designed for Self-Driving Laboratories (SDLs) to:
1. Query open-access literature via Semantic Scholar / OpenAlex APIs
2. Extract text from academic PDFs
3. Extract tested electrolyte additives, optimal concentrations, mechanisms, and metrics via LLM / heuristics
4. Generate structurally/chemically similar candidate molecules using RDKit for robotic screening campaigns.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import textwrap
from typing import Any, Dict, List, Optional, Tuple

from rdkit import Chem

from discovery.extractor import (
    GENERIC_NON_ADDITIVES,
    PaperExtractor,
    _parse_llm_json,
    clean_llm_json_output,
)
from discovery.formula_utils import (
    format_chem_formula,
    get_chemical_formula,
    normalize_condition_key,
    parse_and_convert_concentration,
)
from discovery.pubchem_client import is_non_small_molecule
from discovery.search import SemanticScholarClient
from discovery.similarity import (
    RDKitSimilarityEngine,
    assess_electrolyte_compatibility,
    compute_mol_descriptors,
)
from models import (
    CandidateMolecule,
    Concentration,
    CyclingCondition,
    ExtractedAdditive,
    ExtractionResult,
    PaperMetadata,
    PerformanceMetrics,
    ZincIonBatteryContext,
)

logger = logging.getLogger("LiteratureDiscoveryEngine")

_VERIFIED_EXTRACTION_SAMPLE_PATH = (
    Path(__file__).resolve().parent.parent / "samples" / "test_extraction.json"
)
_NON_SMALL_MOL_FG_HINTS = (
    "nanomaterial",
    "2d nanomaterial",
    "carbon nanomaterial",
    "carbonaceous material",
    "polymer",
)


def parse_llm_response(raw_response: Optional[str]) -> Dict[str, Any]:
    """
    Safely parse raw LLM output into a dictionary, stripping markdown code fences
    and prose preambles. Returns an explicit empty-additives error dict on parse failure.
    """
    try:
        parsed = _parse_llm_json(raw_response)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"additives": parsed, "summary": "Parsed JSON list response."}
        return {"additives": [], "summary": f"Unexpected JSON type: {type(parsed).__name__}"}
    except Exception as e:
        logger.error(f"Failed to parse LLM response as JSON: {e}")
        return {"additives": [], "summary": f"Failed to parse JSON response: {e}"}


def extract_additive_info(raw_response: Optional[str]) -> Dict[str, Any]:
    """Alias for parse_llm_response."""
    return parse_llm_response(raw_response)


def _is_non_small_molecule_additive(
    name: str,
    functional_groups: Optional[List[str]] = None,
) -> bool:
    """Return True if an additive is a nanomaterial, polymer, or complex mixture without a small-molecule SMILES."""
    if is_non_small_molecule(name):
        return True
    for fg in functional_groups or []:
        fg_low = str(fg or "").lower()
        if any(hint in fg_low for hint in _NON_SMALL_MOL_FG_HINTS):
            return True
    return False


def _canonical_smiles_from_mol(mol: Optional[Chem.Mol]) -> str:
    if mol is None or mol.GetNumAtoms() == 0:
        return ""
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


class LiteratureDiscoveryEngine:
    """
    Orchestrates the entire discovery, extraction, and candidate recommendation pipeline.
    """

    def parse_llm_response(self, raw_response: Optional[str]) -> Dict[str, Any]:
        """Safely parse raw LLM output into a dictionary, stripping markdown code fences."""
        return parse_llm_response(raw_response)

    def extract_additive_info(self, raw_response: Optional[str]) -> Dict[str, Any]:
        """Alias for parse_llm_response."""
        return parse_llm_response(raw_response)

    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        semantic_scholar_api_key: Optional[str] = None,
        candidate_pool: Optional[List[Dict[str, str]]] = None,
        llm_model: str = "gemini-3.5-flash-lite",
    ):
        self.search_client = SemanticScholarClient(api_key=semantic_scholar_api_key)
        self.similarity_engine = RDKitSimilarityEngine(candidate_pool=candidate_pool)
        self.extractor = PaperExtractor(api_key=gemini_api_key, model_name=llm_model)

    def search_literature(
        self,
        query: str = '"zinc-ion battery" "electrolyte additive"',
        limit: int = 5,
        year: Optional[str] = None,
        sort: str = "relevance",
        batch_size: int = 25,
        pause_seconds: float = 0.3,
        batch_callback: Optional[Any] = None,
    ) -> List[PaperMetadata]:
        """Search academic literature for papers on zinc-ion battery additives."""
        logger.info(f"Querying literature with: '{query}' (limit={limit}, sort={sort})")
        papers = self.search_client.search_papers(
            query=query,
            limit=limit,
            year=year,
            sort=sort,
            batch_size=batch_size,
            pause_seconds=pause_seconds,
            batch_callback=batch_callback,
        )
        logger.info(f"Discovered {len(papers)} papers from academic search.")
        return papers

    def _build_direct_candidate(
        self,
        additive: ExtractedAdditive,
        *,
        source_paper_title: Optional[str] = None,
        source_label: Optional[str] = None,
    ) -> Tuple[Optional[CandidateMolecule], str, str]:
        """
        Convert a validated ExtractedAdditive into a direct Tier-1 CandidateMolecule with:
        - Strict nanomaterial/polymer SMILES protection (respects smiles=None; never resolves GO to methane)
        - Gated Delaney ESOL via compute_mol_descriptors (never raw calculate_delaney_esol or -2.0)
        - Honest concentration conversion flagging unconvertible wt%/vol%/molal units
        - Condition-aware 4-arg dedup key (never inventing 15.0 mM or 2 M ZnSO4)
        Returns ``(candidate_or_None, cond_key, canon_smiles)``.
        """
        name_clean = (getattr(additive, "name", None) or "").strip()
        if not name_clean or name_clean.lower() in GENERIC_NON_ADDITIVES:
            return None, "", ""

        bc = getattr(additive, "battery_context", None)
        base_salt = (
            bc.baseline_electrolyte
            if (bc and getattr(bc, "baseline_electrolyte", None))
            else getattr(additive, "parent_baseline_electrolyte", None) or "Unspecified / Not reported"
        )
        opt_c = getattr(additive, "optimal_concentration", None)
        raw_conc_val = (
            float(opt_c.value)
            if (opt_c and getattr(opt_c, "value", None) is not None)
            else getattr(additive, "reported_concentration", None)
        )
        raw_conc_unit = (
            getattr(opt_c, "unit", None)
            if opt_c
            else getattr(additive, "reported_concentration_unit", None)
        )
        raw_conc_text = getattr(opt_c, "raw_text", None) if opt_c else None

        fg_list = getattr(additive, "functional_groups", None) or []
        non_small = _is_non_small_molecule_additive(name_clean, fg_list)

        smi = getattr(additive, "smiles", None)
        if isinstance(smi, str):
            smi = smi.strip() or None
        if non_small and not smi:
            # Respect explicit smiles=None on nanomaterials/polymers; NEVER resolve via PubChem/cache
            smi = None
        elif non_small and smi:
            # Even if a bogus SMILES leaked onto a blocklisted nanomaterial, keep smiles None
            smi = None
        elif not smi:
            smi = self.similarity_engine.resolve_chemical_name_to_smiles(name_clean)

        mol = Chem.MolFromSmiles(smi, sanitize=True) if smi else None
        if mol is not None and mol.GetNumAtoms() == 0:
            mol = None
        canon_smi = _canonical_smiles_from_mol(mol)

        desc = compute_mol_descriptors(mol) if mol is not None else None
        mw_val = desc["molecular_weight"] if desc else 0.0
        esol = desc["logs"] if desc else None

        conc_val, conc_unit, is_molar = parse_and_convert_concentration(
            value=raw_conc_val,
            unit=raw_conc_unit,
            mw=mw_val if mw_val > 0 else None,
            raw_text=raw_conc_text,
        )
        stored_unit = conc_unit if conc_val is not None else None
        cond_key = normalize_condition_key(
            name_clean,
            conc_val,
            base_salt,
            unit=stored_unit,
        )

        if mol is not None:
            compat_note, compat_breakdown = assess_electrolyte_compatibility(
                mol=mol,
                baseline_electrolyte=base_salt,
            )
        else:
            compat_note, compat_breakdown = ("Baseline unassessed", {})

        # Construct honest SDL formulation notes (non-small-molecule, outside ESOL domain, non-molar unit)
        notes_parts: List[str] = []
        if non_small:
            notes_parts.append(
                "Non-small-molecule additive (nanomaterial/polymer); outside RDKit small-molecule & Delaney ESOL domain."
            )
        elif mol is not None and desc is not None and not desc.get("esol_applicable", True):
            notes_parts.append(
                f"Outside ESOL domain ({desc.get('esol_reason', 'inapplicable')}); verify empirical aqueous solubility."
            )
        elif mol is None:
            notes_parts.append("Chemical structure unresolved; verify solubility empirically.")
        else:
            notes_parts.append("Mined from peer-reviewed ZIB study.")

        if conc_val is not None and not is_molar:
            notes_parts.append(
                f"Reported in non-molar unit ({stored_unit}); requires empirical density/MW conversion before molar BO bounds."
            )
        sdl_notes = " ".join(notes_parts)

        if opt_c and getattr(opt_c, "raw_text", None):
            conc_label = f" ({opt_c.raw_text})"
        elif conc_val is not None and stored_unit:
            conc_label = f" ({conc_val:g} {stored_unit})"
        else:
            conc_label = ""

        formula_str = get_chemical_formula(canon_smi or None, name_clean)
        resolved_paper_title = source_paper_title or getattr(additive, "source_paper_title", None)

        cand = CandidateMolecule(
            name=name_clean,
            smiles=canon_smi,
            similarity_score=1.0,
            similarity_metric="Direct Literature Finding",
            molecular_weight=mw_val,
            logp=desc["logp"] if desc else 0.0,
            logs=esol,
            tpsa=desc["tpsa"] if desc else 0.0,
            hbd=desc["hbd"] if desc else 0,
            hba=desc["hba"] if desc else 0,
            rotatable_bonds=desc["rotatable_bonds"] if desc else 0,
            rationale=source_label or f"Direct literature finding: {name_clean}{conc_label} in {base_salt}.",
            sdl_formulation_notes=sdl_notes,
            parent_baseline_electrolyte=base_salt,
            electrolyte_compatibility_note=compat_note,
            electrolyte_compatibility_breakdown=compat_breakdown,
            chemical_formula=formula_str,
            reported_concentration=conc_val,
            reported_concentration_unit=stored_unit,
            reported_mechanisms=getattr(additive, "primary_mechanisms", None)
            or getattr(additive, "reported_mechanisms", None)
            or [],
            mechanism_summary=getattr(additive, "mechanism_summary", "") or "Unspecified / Not reported",
            source_paper_title=resolved_paper_title,
            is_literature_additive=True,
            citation_count=1,
        )
        return cand, cond_key, canon_smi

    def generate_two_tier_candidates(
        self,
        additives: List[Any],
        threshold: float = 0.15,
        top_n_analogues_per_scaffold: int = 4,
        use_pubchem: bool = True,
        source_paper_title: Optional[str] = None,
    ) -> Tuple[List[CandidateMolecule], List[CandidateMolecule]]:
        """
        Partition additive knowledge into two strictly separated tiers:
        Tier 1 (Mined Literature Additives): All unique validated extracted additives from literature
               (deduplicated strictly by 4-arg condition key without inventing default concentrations/salts).
        Tier 2 (AI-Suggested Untested Additives): Strictly distinct candidate molecules generated via
               RDKit Morgan fingerprints and optional PubChem similarity matching anchored to Tier 1 scaffolds,
               sorted by (similarity_score DESC, logs DESC with None last).
        """
        tier1_candidates: List[CandidateMolecule] = []
        tier1_by_key: Dict[str, CandidateMolecule] = {}
        mined_canon_smiles = set()
        mined_names_lower = set()

        # Normalize mixed inputs: supports ExtractedAdditive, CandidateMolecule, str, or batch record dicts
        expanded_entries: List[Tuple[Any, Optional[str]]] = []
        for item in additives or []:
            if item is None:
                continue
            if isinstance(item, dict) and ("additive" in item or "additives" in item):
                p_obj = item.get("paper")
                p_title = (
                    getattr(p_obj, "title", None)
                    if not isinstance(p_obj, dict)
                    else p_obj.get("title")
                ) or source_paper_title
                rec_adds = item.get("additives")
                if isinstance(rec_adds, list) and rec_adds:
                    for a in rec_adds:
                        if a is not None:
                            expanded_entries.append((a, p_title))
                elif item.get("additive") is not None:
                    expanded_entries.append((item["additive"], p_title))
            else:
                expanded_entries.append((item, source_paper_title))

        for item, item_paper_title in expanded_entries:
            if isinstance(item, CandidateMolecule):
                name_clean = item.name.strip()
                if not name_clean or name_clean.lower() in GENERIC_NON_ADDITIVES:
                    continue
                name_lower = name_clean.lower()
                conc_val = item.reported_concentration
                conc_unit = item.reported_concentration_unit if conc_val is not None else None
                salt_val = item.parent_baseline_electrolyte or "Unspecified / Not reported"
                cond_key = normalize_condition_key(name_clean, conc_val, salt_val, unit=conc_unit)
                if cond_key in tier1_by_key:
                    tier1_by_key[cond_key].citation_count += 1
                    continue
                cand_copy = item.model_copy(deep=True)
                if not cand_copy.source_paper_title and item_paper_title:
                    cand_copy.source_paper_title = item_paper_title
                tier1_candidates.append(cand_copy)
                tier1_by_key[cond_key] = cand_copy
                mined_names_lower.add(name_lower)
                if cand_copy.smiles:
                    mol_c = Chem.MolFromSmiles(cand_copy.smiles, sanitize=True)
                    csmi = _canonical_smiles_from_mol(mol_c) or cand_copy.smiles
                    if csmi:
                        mined_canon_smiles.add(csmi)
                continue

            if isinstance(item, str):
                name_clean = item.strip()
                if not name_clean or name_clean.lower() in GENERIC_NON_ADDITIVES:
                    continue
                name_lower = name_clean.lower()
                cond_key = normalize_condition_key(
                    name_clean, None, "Unspecified / Not reported", unit=None
                )
                if cond_key in tier1_by_key:
                    tier1_by_key[cond_key].citation_count += 1
                    continue
                non_small = _is_non_small_molecule_additive(name_clean)
                smi = None if non_small else self.similarity_engine.resolve_chemical_name_to_smiles(name_clean)
                mol = Chem.MolFromSmiles(smi, sanitize=True) if smi else None
                if mol is not None and mol.GetNumAtoms() == 0:
                    mol = None
                canon_smi = _canonical_smiles_from_mol(mol)
                desc = compute_mol_descriptors(mol) if mol is not None else None
                esol = desc["logs"] if desc else None
                formula_str = get_chemical_formula(canon_smi or None, name_clean)
                if non_small:
                    notes_s = "Non-small-molecule additive (nanomaterial/polymer); outside RDKit small-molecule & Delaney ESOL domain."
                elif desc is not None and not desc.get("esol_applicable", True):
                    notes_s = f"Outside ESOL domain ({desc.get('esol_reason', 'inapplicable')}); verify empirical aqueous solubility."
                else:
                    notes_s = "Imported / mined study."
                cand1 = CandidateMolecule(
                    name=name_clean,
                    smiles=canon_smi,
                    similarity_score=1.0,
                    similarity_metric="Direct Literature Finding",
                    molecular_weight=desc["molecular_weight"] if desc else 0.0,
                    logp=desc["logp"] if desc else 0.0,
                    logs=esol,
                    tpsa=desc["tpsa"] if desc else 0.0,
                    hbd=desc["hbd"] if desc else 0,
                    hba=desc["hba"] if desc else 0,
                    rotatable_bonds=desc["rotatable_bonds"] if desc else 0,
                    rationale=f"Direct literature finding: {name_clean}.",
                    sdl_formulation_notes=notes_s,
                    parent_baseline_electrolyte="Unspecified / Not reported",
                    electrolyte_compatibility_note="Baseline unassessed",
                    electrolyte_compatibility_breakdown={},
                    chemical_formula=formula_str,
                    reported_concentration=None,
                    reported_concentration_unit=None,
                    reported_mechanisms=[],
                    mechanism_summary="Unspecified / Not reported",
                    source_paper_title=item_paper_title,
                    is_literature_additive=True,
                    citation_count=1,
                )
                tier1_candidates.append(cand1)
                tier1_by_key[cond_key] = cand1
                mined_names_lower.add(name_lower)
                if canon_smi:
                    mined_canon_smiles.add(canon_smi)
                continue

            # ExtractedAdditive (or duck-typed equivalent)
            cand1, cond_key, canon_smi = self._build_direct_candidate(
                item,
                source_paper_title=item_paper_title,
            )
            if cand1 is None:
                continue
            if cond_key in tier1_by_key:
                tier1_by_key[cond_key].citation_count += 1
                continue
            tier1_candidates.append(cand1)
            tier1_by_key[cond_key] = cand1
            mined_names_lower.add(cand1.name.lower())
            if canon_smi:
                mined_canon_smiles.add(canon_smi)

        # Generate Tier 2 AI-suggested novel analogues anchored to the mined literature scaffolds
        tier2_dict: Dict[str, CandidateMolecule] = {}

        for t1_cand in tier1_candidates:
            if not t1_cand.smiles:
                continue
            similar_hits = self.similarity_engine.find_similar_candidates(
                query_smiles=t1_cand.smiles,
                top_n=top_n_analogues_per_scaffold,
                threshold=threshold,
                baseline_electrolyte=t1_cand.parent_baseline_electrolyte,
                use_pubchem=use_pubchem,
                parent_name=t1_cand.name,
            )
            for hit in similar_hits:
                hit_name_lower = hit.name.strip().lower()
                if hit_name_lower in mined_names_lower:
                    continue

                hit_mol = Chem.MolFromSmiles(hit.smiles, sanitize=True) if hit.smiles else None
                hit_canon = _canonical_smiles_from_mol(hit_mol)
                if not hit_canon or hit_canon in mined_canon_smiles:
                    continue

                if hit.similarity_score >= 1.0 or "Direct Literature Finding" in hit.similarity_metric:
                    continue

                hit.smiles = hit_canon
                hit.chemical_formula = get_chemical_formula(hit_canon, hit.name)
                hit.is_literature_additive = False
                hit.parent_baseline_electrolyte = t1_cand.parent_baseline_electrolyte
                hit.parent_scaffold_name = t1_cand.name
                hit.parent_scaffold_smiles = t1_cand.smiles
                hit.parent_scaffold_similarity = hit.similarity_score
                if t1_cand.source_paper_title and not hit.source_paper_title:
                    hit.source_paper_title = t1_cand.source_paper_title

                if hit_canon not in tier2_dict or hit.similarity_score > tier2_dict[hit_canon].similarity_score:
                    tier2_dict[hit_canon] = hit

        tier2_candidates = list(tier2_dict.values())
        # Higher Tanimoto first; tie-break by HIGHER solubility (larger logs first, None last at -99.0)
        tier2_candidates.sort(
            key=lambda c: (c.similarity_score, c.logs if c.logs is not None else -99.0),
            reverse=True,
        )

        return tier1_candidates, tier2_candidates

    def recommend_candidates_from_papers(
        self,
        papers: List[PaperMetadata],
        top_n: Optional[int] = None,
        threshold: float = 0.15,
        use_pubchem: bool = True,
        extracted_additives: Optional[List[ExtractedAdditive]] = None,
    ) -> List[CandidateMolecule]:
        """
        Extract reported additives from a batch of papers and recommend a ranked pool
        of candidate molecules (both reported entities and structurally similar analogues),
        preserving multiple co-additives per paper and propagating ``source_paper_title``.
        """
        if extracted_additives is not None:
            return self.recommend_candidates_from_additives(
                additives=extracted_additives,
                top_n=top_n,
                threshold=threshold,
                use_pubchem=use_pubchem,
            )

        batch_records = self.extractor.extract_batch_from_papers(papers)
        return self.recommend_candidates_from_additives(
            additives=batch_records,
            top_n=top_n,
            threshold=threshold,
            use_pubchem=use_pubchem,
        )

    def recommend_candidates_from_additives(
        self,
        additives: List[Any],
        top_n: Optional[int] = None,
        threshold: float = 0.15,
        source_label: Optional[str] = None,
        use_pubchem: bool = True,
        source_paper_title: Optional[str] = None,
    ) -> List[CandidateMolecule]:
        """
        Extract reported additives and recommend a ranked pool of candidate molecules
        (both direct findings and structurally similar analogues computed via RDKit Morgan fingerprints).
        """
        all_candidates: List[CandidateMolecule] = []
        seen_direct_keys: Dict[str, CandidateMolecule] = {}
        seen_analogue_smiles = set()
        direct_canon_smiles = set()

        # Unpack either plain ExtractedAdditive lists or batch record dicts {'paper': ..., 'additives': [...]}
        entries: List[Tuple[ExtractedAdditive, Optional[str]]] = []
        for item in additives or []:
            if item is None:
                continue
            if isinstance(item, dict) and ("additive" in item or "additives" in item):
                p_obj = item.get("paper")
                p_title = (
                    getattr(p_obj, "title", None)
                    if not isinstance(p_obj, dict)
                    else p_obj.get("title")
                ) or source_paper_title
                rec_adds = item.get("additives")
                if isinstance(rec_adds, list) and rec_adds:
                    for a in rec_adds:
                        if a is not None and getattr(a, "name", None):
                            entries.append((a, p_title))
                elif item.get("additive") is not None and getattr(item["additive"], "name", None):
                    entries.append((item["additive"], p_title))
            elif getattr(item, "name", None):
                entries.append((item, source_paper_title))

        valid_entries = [
            (a, p_title)
            for a, p_title in entries
            if a.name.lower().strip() not in GENERIC_NON_ADDITIVES
        ]

        for additive, p_title in valid_entries:
            cand, cond_key, canon_smi = self._build_direct_candidate(
                additive,
                source_paper_title=p_title,
                source_label=source_label,
            )
            if cand is not None:
                if cond_key in seen_direct_keys:
                    seen_direct_keys[cond_key].citation_count += 1
                else:
                    all_candidates.append(cand)
                    seen_direct_keys[cond_key] = cand
                    if canon_smi:
                        direct_canon_smiles.add(canon_smi)

            if not canon_smi:
                continue

            sim_n = top_n if (top_n is not None and top_n > 0) else 5
            similar = self.recommend_candidates_for_additive(
                additive,
                top_n=sim_n,
                threshold=threshold,
                use_pubchem=use_pubchem,
                source_paper_title=p_title,
            )
            for sc in similar:
                sc_mol = Chem.MolFromSmiles(sc.smiles, sanitize=True) if sc.smiles else None
                sc_canon = _canonical_smiles_from_mol(sc_mol) or sc.smiles
                if not sc_canon or sc_canon in direct_canon_smiles or sc_canon in seen_analogue_smiles:
                    continue
                sc.smiles = sc_canon
                sc.chemical_formula = get_chemical_formula(sc_canon, sc.name)
                if p_title and not sc.source_paper_title:
                    sc.source_paper_title = p_title
                all_candidates.append(sc)
                seen_analogue_smiles.add(sc_canon)

        # Higher Tanimoto first; tie-break by HIGHER solubility (larger logs first, None last at -99.0)
        all_candidates.sort(
            key=lambda c: (c.similarity_score, c.logs if c.logs is not None else -99.0),
            reverse=True,
        )
        if top_n is not None:
            return all_candidates[:top_n]
        return all_candidates

    def recommend_candidates_for_additive(
        self,
        additive: ExtractedAdditive,
        top_n: int = 5,
        threshold: float = 0.15,
        use_pubchem: bool = True,
        source_paper_title: Optional[str] = None,
    ) -> List[CandidateMolecule]:
        """
        Use RDKit cheminformatics to find candidate molecules similar to the extracted additive.
        Respects ``smiles=None`` on nanomaterials and polydisperse polymers.
        """
        name_clean = (getattr(additive, "name", None) or "").strip()
        fg_list = getattr(additive, "functional_groups", None) or []
        if _is_non_small_molecule_additive(name_clean, fg_list):
            logger.info(
                f"Skipping small-molecule RDKit similarity for non-small-molecule additive '{name_clean}'."
            )
            return []

        query_smiles = additive.smiles
        if not query_smiles:
            query_smiles = self.similarity_engine.resolve_chemical_name_to_smiles(name_clean)

        if not query_smiles:
            logger.warning(f"No valid SMILES found for additive '{name_clean}'; cannot compute RDKit similarity.")
            return []

        baseline = None
        if additive.battery_context and additive.battery_context.baseline_electrolyte:
            baseline = additive.battery_context.baseline_electrolyte

        candidates = self.similarity_engine.find_similar_candidates(
            query_smiles=query_smiles,
            top_n=top_n,
            threshold=threshold,
            baseline_electrolyte=baseline,
            use_pubchem=use_pubchem,
            parent_name=name_clean,
        )
        resolved_title = source_paper_title or getattr(additive, "source_paper_title", None)
        for cand in candidates:
            cand.parent_scaffold_name = name_clean
            cand.parent_scaffold_smiles = query_smiles
            cand.parent_scaffold_similarity = cand.similarity_score
            if resolved_title and not cand.source_paper_title:
                cand.source_paper_title = resolved_title
        return candidates

    def process_paper_text(
        self,
        paper_metadata: PaperMetadata,
        text: str,
        top_n_candidates: int = 5,
        use_pubchem: bool = True,
    ) -> ExtractionResult:
        """
        Process raw manuscript text: extract additive details and build candidate pool
        (both direct literature findings and RDKit similar analogues) with paper title provenance.
        """
        logger.info(f"Extracting additive knowledge from text for paper: {paper_metadata.title[:60]}...")
        additives, summary = self.extractor.extract_from_text(text)

        tier1, tier2 = self.generate_two_tier_candidates(
            additives=additives,
            top_n_analogues_per_scaffold=top_n_candidates,
            use_pubchem=use_pubchem,
            source_paper_title=paper_metadata.title,
        )
        all_candidates: List[CandidateMolecule] = list(tier1) + list(tier2)

        return ExtractionResult(
            paper_metadata=paper_metadata,
            additives=additives,
            candidate_molecules=all_candidates,
            extraction_summary=summary,
            source_type="text",
        )

    def process_paper_pdf(
        self,
        pdf_path: Any,
        paper_metadata: Optional[PaperMetadata] = None,
        max_pages: Optional[int] = None,
        top_n_candidates: int = 5,
        use_pubchem: bool = True,
    ) -> ExtractionResult:
        """
        Process a local PDF file, path, or stream: extract text, parse additives via LLM/heuristics,
        and recommend candidate molecules. Surfaces PDF encryption/size/missing-pypdf errors cleanly.
        """
        if isinstance(pdf_path, (str, os.PathLike)):
            if not os.path.exists(pdf_path):
                raise FileNotFoundError(f"PDF not found: {pdf_path}")
            pdf_title = os.path.basename(str(pdf_path))
            pdf_id = os.path.splitext(pdf_title)[0]
        else:
            pdf_title = getattr(pdf_path, "name", "uploaded_paper.pdf")
            pdf_id = os.path.splitext(pdf_title)[0]

        logger.info(f"Reading PDF from: {pdf_title}")
        try:
            text = self.extractor.extract_text_from_pdf(pdf_path, max_pages=max_pages)
        except (ValueError, RuntimeError) as pdf_err:
            logger.error(f"PDF extraction failed for '{pdf_title}': {pdf_err}")
            err_meta = paper_metadata or PaperMetadata(
                paper_id=pdf_id,
                title=pdf_title,
                abstract="",
                data_origin="pdf_upload",
            )
            return ExtractionResult(
                paper_metadata=err_meta,
                additives=[],
                candidate_molecules=[],
                extraction_summary=f"PDF extraction error: {pdf_err}",
                source_type="pdf",
            )

        if not paper_metadata:
            embedded_meta = self.extractor.extract_metadata_from_pdf(pdf_path)
            emb_title = (embedded_meta.get("title") or "").strip()
            emb_author = (embedded_meta.get("author") or "").strip()
            resolved_title = emb_title if len(emb_title) >= 5 else pdf_title
            authors = [a.strip() for a in emb_author.split(",") if a.strip()] if emb_author else None
            paper_metadata = PaperMetadata(
                paper_id=pdf_id,
                title=resolved_title,
                authors=authors,
                abstract=text[:500] if text else "Extracted from local PDF file.",
                data_origin="pdf_upload",
            )

        result = self.process_paper_text(
            paper_metadata=paper_metadata,
            text=text,
            top_n_candidates=top_n_candidates,
            use_pubchem=use_pubchem,
        )
        result.source_type = "pdf"
        return result

    def process_multiple_pdfs(
        self,
        pdf_paths: List[Any],
        max_pages: Optional[int] = None,
        top_n_candidates: int = 5,
        use_pubchem: bool = True,
    ) -> List[ExtractionResult]:
        """
        Process multiple local PDF files, directories, or uploaded streams in batch:
        extracts text, parses additives via LLM/heuristics, and recommends candidate molecules for each.
        """
        resolved: List[Any] = []
        for p in pdf_paths:
            if isinstance(p, (str, os.PathLike)):
                if os.path.isdir(p):
                    for f in sorted(os.listdir(p)):
                        if f.lower().endswith(".pdf"):
                            resolved.append(os.path.join(p, f))
                elif os.path.isfile(p):
                    resolved.append(p)
                else:
                    logger.warning(f"PDF path not found or invalid: {p}")
            else:
                resolved.append(p)

        results: List[ExtractionResult] = []
        for pdf_file in resolved:
            f_display = (
                os.path.basename(str(pdf_file))
                if isinstance(pdf_file, (str, os.PathLike))
                else getattr(pdf_file, "name", "stream.pdf")
            )
            logger.info(f"Processing PDF batch item: {f_display}")
            res = self.process_paper_pdf(
                pdf_path=pdf_file,
                max_pages=max_pages,
                top_n_candidates=top_n_candidates,
                use_pubchem=use_pubchem,
            )
            results.append(res)
        return results

    def run_demo_pipeline(
        self,
        sample_extraction_path: Optional[Path] = None,
    ) -> ExtractionResult:
        """
        Demonstration pipeline loading the verified Gold Open Access (CC-BY-4.0)
        extraction bundle from ``samples/test_extraction.json`` (Liu et al.,
        Batteries 2024, 10(3), 97, DOI 10.3390/batteries10030097).
        Never fabricates papers, authors, or DOIs.
        """
        target_path = (
            Path(sample_extraction_path)
            if sample_extraction_path is not None
            else _VERIFIED_EXTRACTION_SAMPLE_PATH
        )
        if not target_path.is_file():
            raise FileNotFoundError(
                f"Verified CC-BY sample extraction bundle not found at {target_path}."
            )
        raw_payload = json.loads(target_path.read_text(encoding="utf-8"))
        return ExtractionResult.model_validate(raw_payload)


def format_cli_output(result: ExtractionResult):
    """Render clean terminal output for MAP researchers and SDL engineers (None-safe)."""
    print("=" * 80)
    print("MATERIALS ACCELERATION PLATFORM (MAP) - MODULE 1: LITERATURE EXTRACTION")
    print("=" * 80)
    p = result.paper_metadata
    print("\n[PAPER METADATA]")
    print(f"  Title:   {p.title}")
    print(f"  Authors: {', '.join(p.authors) if p.authors else 'N/A'}")
    print(f"  Venue:   {p.venue or 'N/A'} ({p.year or 'N/A'})")
    print(f"  DOI:     {p.doi or 'N/A'}")
    if p.citation_count is not None:
        print(f"  Citations: {p.citation_count}")
    print(f"  Source:  {result.source_type.upper()}")

    print(f"\n[EXTRACTED ADDITIVES] (Found: {len(result.additives)})")
    for idx, add in enumerate(result.additives, 1):
        print(f"\n  --- Additive #{idx}: {add.name} ---")
        print(f"    SMILES:          {add.smiles or 'N/A'}")
        if add.optimal_concentration and add.optimal_concentration.value is not None:
            conc_str = f"{add.optimal_concentration.value:g} {add.optimal_concentration.unit or ''}".strip()
        elif add.optimal_concentration and add.optimal_concentration.raw_text:
            conc_str = add.optimal_concentration.raw_text
        else:
            conc_str = "Unspecified / Not reported"
        print(f"    Optimal Conc:    {conc_str}")
        if add.battery_context:
            print(
                f"    Base Electrolyte:{add.battery_context.baseline_electrolyte} "
                f"in {add.battery_context.solvent}"
            )
        else:
            print("    Base Electrolyte:Unspecified / Not reported")
        print(f"    Mechanisms:      {', '.join(add.primary_mechanisms) if add.primary_mechanisms else 'N/A'}")
        print(f"    Mechanism Note:  {add.mechanism_summary or 'N/A'}")
        if add.performance_metrics:
            m = add.performance_metrics
            if m.symmetric_cell_performance:
                perf = m.symmetric_cell_performance[0]
                print(
                    f"    Lifespan:        {perf.lifespan_hours if perf.lifespan_hours is not None else 'N/A'} h "
                    f"(at {perf.current_density_mA_cm2 if perf.current_density_mA_cm2 is not None else 'N/A'} mA/cm2)"
                )
            print(f"    Coulombic Eff:   {m.coulombic_efficiency_percent if m.coulombic_efficiency_percent is not None else 'N/A'}%")
            print(f"    Overpotential:   {m.overpotential_mV if m.overpotential_mV is not None else 'N/A'} mV")
        method_tag = f" [{add.extraction_method}]" if add.extraction_method else ""
        print(f"    Confidence:      {add.confidence_score * 100:.1f}%{method_tag}")
        print(f"    Evidence Quote:  \"{add.extraction_evidence}\"")

    print(
        f"\n[RDKIT SIMILAR CANDIDATE RECOMMENDATIONS FOR SDL SCREENING] "
        f"(Count: {len(result.candidate_molecules)})"
    )
    for idx, cand in enumerate(result.candidate_molecules, 1):
        print(f"\n  Candidate #{idx}: {cand.name}")
        print(f"    SMILES:          {cand.smiles or 'N/A'}")
        print(f"    Tanimoto Sim:    {cand.similarity_score:.4f} ({cand.similarity_metric})")
        print(
            f"    MW / LogP / TPSA:{cand.molecular_weight} g/mol | LogP: {cand.logp} | "
            f"LogS: {cand.logs if cand.logs is not None else 'N/A'} | TPSA: {cand.tpsa} A^2"
        )
        print(f"    HBD / HBA / RotB:{cand.hbd} donors | {cand.hba} acceptors | {cand.rotatable_bonds} rotatable")
        print(f"    SDL Rationale:   {cand.rationale}")
        print(f"    Formulation Note:{cand.sdl_formulation_notes}")
        if cand.source_paper_title:
            print(f"    Source Paper:    {cand.source_paper_title}")
        if cand.parent_baseline_electrolyte:
            print(f"    Parent Baseline: {cand.parent_baseline_electrolyte}")
        if cand.electrolyte_compatibility_note:
            print(f"    Compatibility:   {cand.electrolyte_compatibility_note}")
        if cand.electrolyte_compatibility_breakdown:
            print("    Multi-Electrolyte Compatibility Breakdown:")
            for salt, detail in cand.electrolyte_compatibility_breakdown.items():
                print(
                    f"      * {salt:<13} [{detail.status:<18} | {detail.expected_effectiveness} Eff]: "
                    f"{detail.notes}"
                )

    print("\n" + "=" * 80)
    print("STATUS: Machine-actionable JSON payload ready for SDL Formulation Robot.")
    print("=" * 80)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(
        description="Zinc-Ion Battery Literature Discovery & Extraction Engine (MAP Module 1)"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demonstration pipeline with verified CC-BY-4.0 open-access paper bundle",
    )
    parser.add_argument("--search", type=str, help="Search query for Semantic Scholar / OpenAlex APIs")
    parser.add_argument("--limit", type=int, default=3, help="Max papers to search")
    parser.add_argument(
        "--export-abstracts",
        type=str,
        help="Export searched paper titles and abstracts to a specified JSON file path",
    )
    parser.add_argument(
        "--pdf",
        nargs="+",
        help="Path(s) to one or more PDF files or directories for batch text extraction & LLM parsing",
    )
    parser.add_argument("--json", action="store_true", help="Output raw JSON payload")
    args = parser.parse_args()

    engine = LiteratureDiscoveryEngine()

    if args.demo or (len(sys.argv) == 1):
        result = engine.run_demo_pipeline()
        if args.json:
            print(result.model_dump_json(indent=2))
        else:
            format_cli_output(result)
        return

    if args.search:
        papers = engine.search_literature(query=args.search, limit=args.limit)

        if args.export_abstracts:
            export_data = [{"title": p.title, "abstract": p.abstract} for p in papers]
            try:
                with open(args.export_abstracts, "w", encoding="utf-8") as f:
                    json.dump(export_data, f, indent=2)
                print(f"\nSuccessfully exported {len(papers)} titles and abstracts to {args.export_abstracts}")
            except Exception as e:
                logger.error(f"Failed to export abstracts to {args.export_abstracts}: {e}")

        if args.json:
            print(json.dumps([p.model_dump() for p in papers], indent=2))
        else:
            print(f"\nDiscovered {len(papers)} papers:\n")
            if engine.search_client.last_search_warning:
                print(f"  [Search Status] {engine.search_client.last_search_warning}\n")
            for i, p in enumerate(papers, 1):
                print(f"{i}. [{p.year or 'N/A'}] {p.title}")
                print(f"   Authors: {', '.join(p.authors[:3]) if p.authors else 'N/A'}")
                print(f"   DOI: {p.doi or 'N/A'} | OpenAccess PDF: {p.open_access_pdf_url or 'None'}")

                abstract_text = p.abstract if p.abstract else "No abstract available."
                wrapped_abstract = textwrap.fill(
                    abstract_text,
                    width=100,
                    initial_indent="   Abstract: ",
                    subsequent_indent="             ",
                )
                print(f"{wrapped_abstract}\n")
        return

    if args.pdf:
        results = engine.process_multiple_pdfs(args.pdf)
        if not results:
            print("No valid PDF files found to process.")
            return

        if len(results) == 1 and len(args.pdf) == 1 and not os.path.isdir(args.pdf[0]):
            if args.json:
                print(results[0].model_dump_json(indent=2))
            else:
                format_cli_output(results[0])
        else:
            if args.json:
                print(json.dumps([r.model_dump() for r in results], indent=2))
            else:
                for idx, r in enumerate(results, 1):
                    print(f"\n{'#' * 80}")
                    print(f"# BATCH PDF INGESTION [{idx}/{len(results)}]: {r.paper_metadata.title}")
                    print(f"{'#' * 80}")
                    format_cli_output(r)
        return


if __name__ == "__main__":
    main()
