"""
Unified Chemical Name -> SMILES & RDKit Structure Resolver.
Shared by ``RDKitSimilarityEngine.resolve_chemical_name_to_smiles`` and
``discovery/additive_importer.py`` so offline aliases (``TEABr``, ``EDTA-CuNa2``,
``SC``, ``DMSO``, ``CTAB``, ``SDS``, ``DU``, ``DMI``, etc.), parenthetical stripping,
and nanomaterial/polymer blocklisting behave identically everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rdkit import Chem

from discovery.chem.registry import (
    CHEMICAL_ALIAS_MAP,
    DEFAULT_POOL,
    is_non_small_molecule,
    normalize_registry_key,
)

logger = logging.getLogger(__name__)

_TRAILING_PAREN_RE: re.Pattern[str] = re.compile(r"^(.*?)\s*\(([^()]+)\)\s*$")
_NORMALIZED_ALIAS_MAP: Dict[str, str] = {
    normalize_registry_key(k): v
    for k, v in CHEMICAL_ALIAS_MAP.items()
    if len(normalize_registry_key(k)) >= 4
}


@dataclass(frozen=True)
class StructureResolutionResult:
    """Structured result of resolving a chemical name/SMILES to an RDKit Mol and SMILES."""

    smiles: Optional[str]
    mol: Optional[Any]
    source: str  # "provided_smiles" | "curated_pool" | "alias_map" | "pubchem" | "blocked" | "unresolved"

    @property
    def used_pubchem(self) -> bool:
        return self.source == "pubchem"


def _parse_valid_mol(smiles: str) -> Tuple[Optional[Any], Optional[str]]:
    cleaned = smiles.strip()
    if not cleaned:
        return None, None
    try:
        mol = Chem.MolFromSmiles(cleaned, sanitize=True)
        if mol is None or int(mol.GetNumAtoms()) == 0:
            return None, None
        canon = str(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
        return mol, canon
    except (RuntimeError, ValueError, TypeError):
        return None, None


def _extract_name_variants(cleaned_name: str) -> Tuple[List[str], Optional[str]]:
    """Return lowercase candidate lookup variants and optional parenthetical-stripped base name."""
    variants: List[str] = [cleaned_name.lower()]
    base_name_raw: Optional[str] = None
    m_paren = _TRAILING_PAREN_RE.match(cleaned_name)
    if m_paren:
        base_name_raw = m_paren.group(1).strip()
        inner_raw = m_paren.group(2).strip()
        if base_name_raw and base_name_raw.lower() not in variants:
            variants.append(base_name_raw.lower())
        if inner_raw and inner_raw.lower() not in variants:
            variants.append(inner_raw.lower())
    return variants, base_name_raw


def _lookup_curated_pool(
    variants: Sequence[str],
    norm_keys: Sequence[str],
    pool: Sequence[Mapping[str, Any]],
) -> Optional[str]:
    """Match name variants against curated pool entries (skipping flagged polymers/empty SMILES)."""
    valid_items: List[Tuple[str, str, str]] = []
    for item in pool:
        if item.get("is_polymer"):
            continue
        smi = str(item.get("smiles") or "").strip()
        item_name = str(item.get("name") or "").strip()
        if not smi or not item_name:
            continue
        valid_items.append((item_name.lower(), normalize_registry_key(item_name), smi))

    for v in variants:
        for name_low, _, smi in valid_items:
            if name_low == v:
                return smi

    for nk in norm_keys:
        if not nk:
            continue
        for _, name_norm, smi in valid_items:
            if name_norm == nk:
                return smi

    return None


def _lookup_alias_map(variants: Sequence[str], norm_keys: Sequence[str]) -> Optional[str]:
    for v in variants:
        hit = CHEMICAL_ALIAS_MAP.get(v)
        if hit is not None:
            return hit
    for nk in norm_keys:
        if len(nk) >= 4:
            hit = _NORMALIZED_ALIAS_MAP.get(nk)
            if hit is not None:
                return hit
    return None


def _finalize_local_match(raw_smiles: str, source: str, canonicalize_local: bool) -> StructureResolutionResult:
    mol, canon = _parse_valid_mol(raw_smiles)
    if mol is None or canon is None:
        return StructureResolutionResult(None, None, "unresolved")
    return StructureResolutionResult(
        smiles=canon if canonicalize_local else raw_smiles,
        mol=mol,
        source=source,
    )


def resolve_chemical_structure(
    name: str,
    *,
    provided_smiles: Optional[str] = None,
    candidate_pool: Optional[Sequence[Mapping[str, Any]]] = None,
    pubchem_client: Optional[Any] = None,
    canonicalize_local: bool = True,
    swallow_pubchem_errors: bool = True,
) -> StructureResolutionResult:
    """
    Resolve a chemical name (and optional pre-supplied SMILES) to an RDKit Mol + SMILES:
    1. Explicit valid ``provided_smiles`` -> RDKit sanitized & canonicalized.
    2. Blocklist check (``is_non_small_molecule``) -> blocked (no fake small-molecule SMILES).
    3. Curated pool lookup (exact lowercase + stripped parenthetical + normalized key).
    4. Shared offline ``CHEMICAL_ALIAS_MAP`` lookup (``TEABr``, ``EDTA-CuNa2``, ``SC``, ``DMSO``, ``CTAB``, ``SDS``, etc.).
    5. Optional live/cached ``pubchem_client.name_to_smiles(...)`` fallback (full name then base name).
    """
    if provided_smiles and isinstance(provided_smiles, str) and provided_smiles.strip():
        mol_p, canon_p = _parse_valid_mol(provided_smiles)
        if mol_p is not None and canon_p is not None:
            return StructureResolutionResult(canon_p, mol_p, "provided_smiles")

    if not name or not isinstance(name, str) or not name.strip():
        return StructureResolutionResult(None, None, "unresolved")

    cleaned_name = name.strip()
    if is_non_small_molecule(cleaned_name):
        return StructureResolutionResult(None, None, "blocked")

    variants, base_name_raw = _extract_name_variants(cleaned_name)
    norm_keys = [normalize_registry_key(cleaned_name)]
    if base_name_raw:
        base_nk = normalize_registry_key(base_name_raw)
        if base_nk and base_nk not in norm_keys:
            norm_keys.append(base_nk)

    pool = candidate_pool if candidate_pool is not None else DEFAULT_POOL
    pool_hit = _lookup_curated_pool(variants, norm_keys, pool)
    if pool_hit is not None:
        return _finalize_local_match(pool_hit, "curated_pool", canonicalize_local)

    alias_hit = _lookup_alias_map(variants, norm_keys)
    if alias_hit is not None:
        return _finalize_local_match(alias_hit, "alias_map", canonicalize_local)

    if pubchem_client is not None:
        query_names: List[str] = [cleaned_name]
        if base_name_raw and base_name_raw not in query_names:
            query_names.append(base_name_raw)
        for qn in query_names:
            try:
                smi = pubchem_client.name_to_smiles(qn)
            except Exception as exc:
                if not swallow_pubchem_errors:
                    raise
                logger.debug("PubChem name resolution failed for '%s': %s", qn, exc)
                continue
            if smi and isinstance(smi, str):
                mol_pc, canon_pc = _parse_valid_mol(smi)
                if mol_pc is not None and canon_pc is not None:
                    return StructureResolutionResult(canon_pc, mol_pc, "pubchem")

    return StructureResolutionResult(None, None, "unresolved")


def resolve_chemical_name_to_smiles(
    name: str,
    *,
    candidate_pool: Optional[Sequence[Mapping[str, Any]]] = None,
    pubchem_client: Optional[Any] = None,
    canonicalize: bool = False,
    swallow_pubchem_errors: bool = True,
) -> Optional[str]:
    """Resolve a chemical name to a validated SMILES string (or ``None`` if blocked/unresolved)."""
    result = resolve_chemical_structure(
        name,
        candidate_pool=candidate_pool,
        pubchem_client=pubchem_client,
        canonicalize_local=canonicalize,
        swallow_pubchem_errors=swallow_pubchem_errors,
    )
    return result.smiles


__all__ = [
    "StructureResolutionResult",
    "resolve_chemical_name_to_smiles",
    "resolve_chemical_structure",
]
