"""
RDKit Tanimoto Similarity Engine for Aqueous ZIB Additive Discovery.
Extracted from ``discovery/similarity.py`` into ``discovery/chem/similarity_engine.py``.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rdkit import Chem
from rdkit.DataStructs import TanimotoSimilarity

from discovery.chem.compatibility import (
    assess_electrolyte_compatibility,
    generate_chemoinformatic_rationale,
)
from discovery.chem.descriptors import (
    compute_mol_descriptors,
    detect_functional_groups,
    get_morgan_fingerprint,
)
from discovery.chem.registry import DEFAULT_POOL
from discovery.chem.resolver import resolve_chemical_name_to_smiles
from discovery.pubchem_client import PubChemClient
from models import CandidateMolecule

logger = logging.getLogger("RDKitSimilarityEngine")

# Module-level cache for precomputed default pool fingerprints & descriptors
_DEFAULT_POOL_CACHE_LOCK = threading.Lock()
_DEFAULT_POOL_COMPILED: Optional[List[Dict[str, Any]]] = None


def _compile_pool_items(pool: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    compiled: List[Dict[str, Any]] = []
    seen_canon: set[str] = set()
    for item in pool:
        if item.get("is_polymer"):
            continue
        smi = str(item.get("smiles") or "").strip()
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi, sanitize=True)
        if mol is None or int(mol.GetNumAtoms()) == 0:
            continue
        canon_smiles = str(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
        if canon_smiles in seen_canon:
            continue
        seen_canon.add(canon_smiles)
        fp = get_morgan_fingerprint(mol, standardize_core=False)
        core_fp = get_morgan_fingerprint(mol, standardize_core=True)
        functional_groups = detect_functional_groups(mol, name=str(item.get("name", "")))
        descriptors = compute_mol_descriptors(mol)
        compiled.append({
            "name": str(item["name"]),
            "smiles": smi,
            "canon_smiles": canon_smiles,
            "mol": mol,
            "fp": fp,
            "core_fp": core_fp,
            "functional_groups": functional_groups,
            "descriptors": descriptors,
        })
    return compiled


def _get_default_pool_compiled() -> List[Dict[str, Any]]:
    global _DEFAULT_POOL_COMPILED
    with _DEFAULT_POOL_CACHE_LOCK:
        if _DEFAULT_POOL_COMPILED is None:
            _DEFAULT_POOL_COMPILED = _compile_pool_items(DEFAULT_POOL)
        return _DEFAULT_POOL_COMPILED


def _format_solubility_warning(logs: Optional[float], esol_reason: str) -> str:
    if logs is None:
        return (
            f"Outside ESOL domain ({esol_reason or 'non-neutral/ionic/inorganic/macromolecular species'}): "
            "verify experimental aqueous solubility before automated liquid handling."
        )
    if logs < -4.0:
        return "WARNING: Low intrinsic solubility (LogS < -4). Requires heated stirring or co-solvent during SDL dispensing."
    if logs > 1.0:
        return "Highly water-soluble (ESOL LogS > 1.0 upper extrapolation regime); confirm stock solubility and viscosity experimentally."
    return "Aqueous solubility limits optimal for automated liquid handling."


def _deduplicate_scored_candidates(candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    unique_cands: Dict[str, Dict[str, Any]] = {}
    for cand in candidates:
        c_canon = str(
            cand.get("canon_smiles")
            or Chem.MolToSmiles(cand["mol"], canonical=True, isomericSmiles=True)
        )
        existing = unique_cands.get(c_canon)
        if existing is None:
            unique_cands[c_canon] = cand
        elif float(cand["sim"]) > float(existing["sim"]):
            unique_cands[c_canon] = cand
        elif (
            float(cand["sim"]) == float(existing["sim"])
            and existing.get("source") != "Curated DB"
            and cand.get("source") == "Curated DB"
        ):
            unique_cands[c_canon] = cand
    scored_list = list(unique_cands.values())
    scored_list.sort(key=lambda x: float(x["sim"]), reverse=True)
    return scored_list


class RDKitSimilarityEngine:
    """Morgan-fingerprint Tanimoto similarity search, descriptor cache, and name->SMILES resolver."""

    def __init__(
        self,
        candidate_pool: Optional[List[Dict[str, Any]]] = None,
        pubchem_client: Optional[Any] = None,
    ) -> None:
        self._using_default_pool = candidate_pool is None
        self.candidate_pool: List[Dict[str, Any]] = (
            candidate_pool if candidate_pool is not None else DEFAULT_POOL
        )
        self._descriptors_cache: Dict[str, Dict[str, Any]] = {}
        self._fp_cache: Dict[Tuple[str, bool], Any] = {}
        self.pubchem_client: Any = pubchem_client if pubchem_client is not None else PubChemClient()

        if self._using_default_pool:
            self.pool_mols: List[Dict[str, Any]] = list(_get_default_pool_compiled())
        else:
            self.pool_mols = _compile_pool_items(self.candidate_pool)

        for entry in self.pool_mols:
            canon = str(entry["canon_smiles"])
            raw_smi = str(entry["smiles"])
            self._descriptors_cache[canon] = entry["descriptors"]
            self._descriptors_cache[raw_smi] = entry["descriptors"]
            self._fp_cache[(canon, False)] = entry["fp"]
            self._fp_cache[(canon, True)] = entry["core_fp"]

    @staticmethod
    def _compute_mol_descriptors(mol: Any) -> Dict[str, Any]:
        """Compute physicochemical descriptors and domain-gated Delaney ESOL from an RDKit Mol."""
        return compute_mol_descriptors(mol)

    def calculate_descriptors(self, smiles: str) -> Optional[Dict[str, Any]]:
        """Calculate physicochemical descriptors (with gated ESOL) for a given SMILES string."""
        if not smiles or not isinstance(smiles, str) or not smiles.strip():
            logger.warning("Invalid SMILES string for descriptor calculation: %s", smiles)
            return None
        s = smiles.strip()
        cached = self._descriptors_cache.get(s)
        if cached is not None:
            return dict(cached)

        mol = Chem.MolFromSmiles(s, sanitize=True)
        if mol is None or int(mol.GetNumAtoms()) == 0:
            logger.warning("Invalid SMILES string for descriptor calculation: %s", smiles)
            return None

        canon_smiles = str(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
        cached_canon = self._descriptors_cache.get(canon_smiles)
        if cached_canon is not None:
            self._descriptors_cache[s] = cached_canon
            return dict(cached_canon)

        desc = self._compute_mol_descriptors(mol)
        self._descriptors_cache[s] = desc
        self._descriptors_cache[canon_smiles] = desc
        return dict(desc)

    def _get_fp_for_smiles(self, smiles: str, standardize_core: bool = False) -> Any:
        if not smiles or not isinstance(smiles, str) or not smiles.strip():
            return None
        mol = Chem.MolFromSmiles(smiles.strip(), sanitize=True)
        if mol is None or int(mol.GetNumAtoms()) == 0:
            return None
        canon = str(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
        cache_key = (canon, bool(standardize_core))
        fp = self._fp_cache.get(cache_key)
        if fp is None:
            fp = get_morgan_fingerprint(mol, standardize_core=standardize_core)
            self._fp_cache[cache_key] = fp
        return fp

    def compute_tanimoto(
        self,
        smiles1: str,
        smiles2: str,
        standardize_core: bool = False,
    ) -> Optional[float]:
        """
        Compute chirality-aware Morgan Fingerprint (radius=2, 2048-bit) Tanimoto similarity.
        When ``standardize_core=True``, organic salts/ions are desalted & uncharged first
        (LargestFragmentChooser + Uncharger) so e.g. Sodium citrate matches Citric Acid (1.0).
        """
        fp1 = self._get_fp_for_smiles(smiles1, standardize_core=standardize_core)
        fp2 = self._get_fp_for_smiles(smiles2, standardize_core=standardize_core)
        if fp1 is None or fp2 is None:
            logger.warning("Invalid SMILES string for Tanimoto computation: %s, %s", smiles1, smiles2)
            return None
        return float(TanimotoSimilarity(fp1, fp2))

    def resolve_chemical_name_to_smiles(self, name: str) -> Optional[str]:
        """
        Resolve a chemical name to a valid SMILES string via the unified resolver
        (blocklist -> curated pool -> offline alias map -> PubChem fallback).
        """
        return resolve_chemical_name_to_smiles(
            name,
            candidate_pool=self.candidate_pool,
            pubchem_client=self.pubchem_client,
            canonicalize=False,
            swallow_pubchem_errors=True,
        )

    def _collect_pool_candidates(
        self,
        query_fp: Any,
        query_canon_smi: str,
        *,
        standardize_core: bool,
        parent_name: Optional[str],
    ) -> List[Dict[str, Any]]:
        fp_field = "core_fp" if standardize_core else "fp"
        metric_suffix = ", Core-Standardized" if standardize_core else ""
        parent_lower = parent_name.strip().lower() if parent_name else None
        out: List[Dict[str, Any]] = []
        for item in self.pool_mols:
            cand_canon = str(item["canon_smiles"])
            if cand_canon == query_canon_smi:
                continue
            if parent_lower is not None and str(item["name"]).strip().lower() == parent_lower:
                continue
            sim = float(TanimotoSimilarity(query_fp, item[fp_field]))
            if sim >= 1.0:
                sim = 0.99
            out.append({
                "name": item["name"],
                "smiles": item["smiles"],
                "canon_smiles": cand_canon,
                "mol": item["mol"],
                "descriptors": item["descriptors"],
                "functional_groups": item["functional_groups"],
                "sim": sim,
                "source": "Curated DB",
                "metric": f"Tanimoto (Morgan R=2, Curated DB{metric_suffix})",
            })
        return out

    def _collect_pubchem_candidates(
        self,
        query_smiles: str,
        query_fp: Any,
        query_canon_smi: str,
        *,
        threshold: float,
        standardize_core: bool,
    ) -> List[Dict[str, Any]]:
        if not self.pubchem_client:
            return []
        metric_suffix = ", Core-Standardized" if standardize_core else ""
        out: List[Dict[str, Any]] = []
        try:
            pubchem_cutoff = max(70, min(95, int(threshold * 100)))
            pubchem_hits = self.pubchem_client.search_similar_compounds(
                query_smiles=query_smiles,
                threshold=pubchem_cutoff,
                max_records=15,
            )
            for hit in pubchem_hits:
                h_smi = hit.get("smiles")
                if not h_smi:
                    continue
                h_mol = Chem.MolFromSmiles(h_smi, sanitize=True)
                if h_mol is None or int(h_mol.GetNumAtoms()) == 0:
                    continue
                h_canon = str(Chem.MolToSmiles(h_mol, canonical=True, isomericSmiles=True))
                if h_canon == query_canon_smi:
                    continue
                h_fp = get_morgan_fingerprint(h_mol, standardize_core=standardize_core)
                h_sim = float(TanimotoSimilarity(query_fp, h_fp))
                if h_sim >= 1.0:
                    h_sim = 0.99
                out.append({
                    "name": hit.get("name") or f"PubChem CID {hit.get('cid')}",
                    "smiles": h_smi,
                    "canon_smiles": h_canon,
                    "mol": h_mol,
                    "sim": h_sim,
                    "source": "PubChem Live",
                    "metric": f"Tanimoto (Morgan R=2, PubChem Live{metric_suffix})",
                })
        except Exception as exc:
            logger.warning("Dynamic PubChem similarity search encountered an error: %s", exc)
        return out

    def _build_candidate_molecule(
        self,
        item: Dict[str, Any],
        *,
        query_smiles: str,
        threshold: float,
        used_fallback: bool,
        baseline_electrolyte: Optional[str],
        parent_name: Optional[str],
        lang: str,
    ) -> CandidateMolecule:
        mol = item["mol"]
        sim = float(item["sim"])
        desc: Dict[str, Any] = item.get("descriptors") or self._compute_mol_descriptors(mol)

        mw = float(desc["molecular_weight"])
        logp = float(desc["logp"])
        logs: Optional[float] = desc["logs"]
        esol_reason = str(desc.get("esol_reason", ""))
        tpsa = float(desc["tpsa"])
        hbd = int(desc["hbd"])
        hba = int(desc["hba"])
        rot_bonds = int(desc["rotatable_bonds"])

        solubility_warning = _format_solubility_warning(logs, esol_reason)
        source_tag = f" [{item['source']}]" if "source" in item else ""
        metric_str = str(item.get("metric", "Tanimoto (Morgan R=2)"))
        if used_fallback or sim < threshold:
            metric_str = f"{metric_str} (below threshold fallback)"
            rationale = (
                f"Below-threshold fallback analogue (Tanimoto similarity: {sim:.2f} < {threshold:.2f}){source_tag}. "
                f"Features functional motifs ({hbd} H-bond donors, {hba} acceptors)."
            )
        else:
            rationale = (
                f"Tanimoto similarity of {sim:.2f} to target{source_tag}. "
                f"Shares structural motifs with {hbd} H-bond donors and {hba} acceptors."
            )

        compat_note, compat_breakdown = assess_electrolyte_compatibility(
            mol=mol,
            baseline_electrolyte=baseline_electrolyte,
            lang=lang,
        )
        parent_scaffold_name = parent_name or "Literature Reference Scaffold"
        chemo_rationale = generate_chemoinformatic_rationale(
            cand_name=str(item["name"]),
            cand_mol=mol,
            parent_name=parent_scaffold_name,
            similarity_score=sim,
            logs=logs,
            lang=lang,
        )

        return CandidateMolecule(
            name=str(item["name"]),
            smiles=str(item["smiles"]),
            similarity_score=sim,
            similarity_metric=metric_str,
            molecular_weight=mw,
            logp=logp,
            logs=logs,
            tpsa=tpsa,
            hbd=hbd,
            hba=hba,
            rotatable_bonds=rot_bonds,
            rationale=rationale,
            sdl_formulation_notes=solubility_warning,
            parent_baseline_electrolyte=baseline_electrolyte,
            electrolyte_compatibility_note=compat_note,
            electrolyte_compatibility_breakdown=compat_breakdown,
            parent_scaffold_name=parent_scaffold_name,
            parent_scaffold_smiles=query_smiles,
            parent_scaffold_similarity=sim,
            ai_rationale=chemo_rationale["full_rationale"],
            functional_motif_rationale=chemo_rationale["functional_motifs"],
            physical_hypothesis=chemo_rationale["physical_hypothesis"],
        )

    def find_similar_candidates(
        self,
        query_smiles: str,
        top_n: int = 5,
        threshold: float = 0.15,
        baseline_electrolyte: Optional[str] = None,
        use_pubchem: bool = True,
        parent_name: Optional[str] = None,
        standardize_core: bool = False,
        allow_fallback: bool = False,
        lang: str = "en",
    ) -> List[CandidateMolecule]:
        """
        Rank molecules based on chirality-aware Morgan fingerprint Tanimoto similarity.
        Optionally searches NCBI PubChem dynamically for structural analogues and integrates
        them with the curated reference library. Computes domain-gated ESOL aqueous solubility,
        evaluates 6-salt compatibility, and builds localized chemoinformatic rationales in ``lang``.
        """
        if not query_smiles or not isinstance(query_smiles, str) or not query_smiles.strip():
            logger.error("Invalid SMILES provided for similarity search: %s", query_smiles)
            return []

        query_mol = Chem.MolFromSmiles(query_smiles.strip(), sanitize=True)
        if query_mol is None or int(query_mol.GetNumAtoms()) == 0:
            logger.error("Invalid SMILES provided for similarity search: %s", query_smiles)
            return []

        query_canon_smi = str(Chem.MolToSmiles(query_mol, canonical=True, isomericSmiles=True))
        query_fp = get_morgan_fingerprint(query_mol, standardize_core=standardize_core)

        candidates_to_score = self._collect_pool_candidates(
            query_fp,
            query_canon_smi,
            standardize_core=standardize_core,
            parent_name=parent_name,
        )
        if use_pubchem:
            candidates_to_score.extend(
                self._collect_pubchem_candidates(
                    query_smiles,
                    query_fp,
                    query_canon_smi,
                    threshold=threshold,
                    standardize_core=standardize_core,
                )
            )

        scored_list = _deduplicate_scored_candidates(candidates_to_score)
        filtered_matches = [c for c in scored_list if float(c["sim"]) >= threshold]
        used_fallback = False
        if filtered_matches:
            top_matches = filtered_matches[:top_n]
        elif allow_fallback:
            top_matches = scored_list[:top_n]
            used_fallback = True
        else:
            return []

        return [
            self._build_candidate_molecule(
                item,
                query_smiles=query_smiles,
                threshold=threshold,
                used_fallback=used_fallback,
                baseline_electrolyte=baseline_electrolyte,
                parent_name=parent_name,
                lang=lang,
            )
            for item in top_matches
        ]


__all__ = [
    "RDKitSimilarityEngine",
    "_compile_pool_items",
    "_get_default_pool_compiled",
]
