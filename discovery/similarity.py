# ----------------------------------------------------------------------
# Portions of this file incorporate ideas, algorithms, or code adapted
# from ChemCrow (https://github.com/ur-whitelab/chemcrow-public)
# Copyright (c) ChemCrow Contributors. Licensed under the MIT License.
# See third_party_licenses/ChemCrow-LICENSE.txt for the full license text.
# ----------------------------------------------------------------------

"""
RDKit Similarity & Electrolyte Compatibility Reasoner (Thin Backward-Compatible Facade).
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Delegates to canonical modules under ``discovery/chem/``:
- ``discovery.chem.registry`` (``DEFAULT_POOL``, ``CURATED_ZIB_ADDITIVES``, ``SUPPORTED_SALTS``)
- ``discovery.chem.descriptors`` (fingerprints, standardization, ESOL, functional groups)
- ``discovery.chem.salt_parser`` (``normalize_baseline_salt``)
- ``discovery.chem.compatibility`` (``COMPATIBILITY_MATRIX``, compatibility & localized rationale)
- ``discovery.chem.similarity_engine`` (``RDKitSimilarityEngine``)
"""

from __future__ import annotations

from discovery.chem.compatibility import (
    COMPATIBILITY_MATRIX as COMPATIBILITY_MATRIX,
    assess_electrolyte_compatibility as assess_electrolyte_compatibility,
    generate_chemoinformatic_rationale as generate_chemoinformatic_rationale,
    localize_candidate_compatibility_note as localize_candidate_compatibility_note,
    resolve_compatibility_status_code as resolve_compatibility_status_code,
)
from discovery.chem.descriptors import (
    FG_PATTERNS as FG_PATTERNS,
    _ESOL_ALLOWED_ATOMIC_NUMS as _ESOL_ALLOWED_ATOMIC_NUMS,
    _ESOL_EXCLUDED_GASES as _ESOL_EXCLUDED_GASES,
    _ESOL_MAX_LOGS as _ESOL_MAX_LOGS,
    _ESOL_MAX_MW_DA as _ESOL_MAX_MW_DA,
    _ESOL_MIN_LOGS as _ESOL_MIN_LOGS,
    _is_neutral_aqueous_zwitterion as _is_neutral_aqueous_zwitterion,
    calculate_delaney_esol as calculate_delaney_esol,
    calculate_esol as calculate_esol,
    compute_mol_descriptors as compute_mol_descriptors,
    detect_functional_groups as detect_functional_groups,
    get_aromatic_proportion as get_aromatic_proportion,
    get_morgan_fingerprint as get_morgan_fingerprint,
    is_esol_applicable as is_esol_applicable,
    standardize_organic_core as standardize_organic_core,
)
from discovery.chem.registry import (
    CURATED_ZIB_ADDITIVES as CURATED_ZIB_ADDITIVES,
    DEFAULT_POOL as DEFAULT_POOL,
    SUPPORTED_SALTS as SUPPORTED_SALTS,
    is_non_small_molecule as is_non_small_molecule,
)
from discovery.chem.resolver import (
    resolve_chemical_name_to_smiles as resolve_chemical_name_to_smiles,
    resolve_chemical_structure as resolve_chemical_structure,
)
from discovery.chem.salt_parser import (
    normalize_baseline_salt as normalize_baseline_salt,
)
from discovery.chem.similarity_engine import (
    RDKitSimilarityEngine as RDKitSimilarityEngine,
    _compile_pool_items as _compile_pool_items,
    _get_default_pool_compiled as _get_default_pool_compiled,
)
from discovery.pubchem_client import PubChemClient as PubChemClient

__all__ = [
    "COMPATIBILITY_MATRIX",
    "CURATED_ZIB_ADDITIVES",
    "DEFAULT_POOL",
    "FG_PATTERNS",
    "PubChemClient",
    "RDKitSimilarityEngine",
    "SUPPORTED_SALTS",
    "assess_electrolyte_compatibility",
    "calculate_delaney_esol",
    "calculate_esol",
    "compute_mol_descriptors",
    "detect_functional_groups",
    "generate_chemoinformatic_rationale",
    "get_aromatic_proportion",
    "get_morgan_fingerprint",
    "is_esol_applicable",
    "is_non_small_molecule",
    "localize_candidate_compatibility_note",
    "normalize_baseline_salt",
    "resolve_chemical_name_to_smiles",
    "resolve_chemical_structure",
    "resolve_compatibility_status_code",
    "standardize_organic_core",
]
