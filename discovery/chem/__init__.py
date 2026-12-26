"""
Canonical chemical registries, parsers, descriptors, compatibility reasoning,
and similarity engine for Phase 1 Discovery (ZIB MAP).
"""

from __future__ import annotations

from discovery.chem.compatibility import (
    COMPATIBILITY_MATRIX,
    COMPATIBILITY_MATRIX_CODES,
    PRIMARY_GROUP_PRIORITY,
    assess_electrolyte_compatibility,
    generate_chemoinformatic_rationale,
    localize_candidate_compatibility_note,
    resolve_compatibility_status_code,
    select_primary_group,
)
from discovery.chem.concentration import (
    convert_concentration_to_mM,
    format_solubility_conc,
    normalize_condition_key,
    normalize_unit,
    parse_and_convert_concentration,
)
from discovery.chem.descriptors import (
    FG_PATTERNS,
    calculate_delaney_esol,
    calculate_esol,
    compute_mol_descriptors,
    detect_functional_groups,
    get_aromatic_proportion,
    get_morgan_fingerprint,
    is_esol_applicable,
    standardize_organic_core,
)
from discovery.chem.formula_parser import (
    format_chem_formula,
    get_chemical_formula,
    is_chemical_formula,
    mol_to_conventional_formula,
    normalize_formula_to_conventional,
)
from discovery.chem.registry import (
    CHEMICAL_ALIAS_MAP,
    CURATED_FORMULAS,
    CURATED_ZIB_ADDITIVES,
    DEFAULT_POOL,
    KNOWN_ADDITIVES,
    NON_SMALL_MOLECULE_BLOCKLIST,
    SUPPORTED_SALTS,
    is_non_small_molecule,
)
from discovery.chem.resolver import (
    StructureResolutionResult,
    resolve_chemical_name_to_smiles,
    resolve_chemical_structure,
)
from discovery.chem.salt_parser import (
    DEFAULT_SALT_MOLARITIES,
    ParsedSalt,
    canonicalize_condition_salt,
    normalize_baseline_salt,
    normalize_salt_label,
    parse_salt,
    parse_salt_with_molarity,
)
from discovery.chem.similarity_engine import RDKitSimilarityEngine

__all__ = [
    "CHEMICAL_ALIAS_MAP",
    "COMPATIBILITY_MATRIX",
    "COMPATIBILITY_MATRIX_CODES",
    "CURATED_FORMULAS",
    "CURATED_ZIB_ADDITIVES",
    "DEFAULT_POOL",
    "DEFAULT_SALT_MOLARITIES",
    "FG_PATTERNS",
    "KNOWN_ADDITIVES",
    "NON_SMALL_MOLECULE_BLOCKLIST",
    "PRIMARY_GROUP_PRIORITY",
    "ParsedSalt",
    "RDKitSimilarityEngine",
    "SUPPORTED_SALTS",
    "StructureResolutionResult",
    "assess_electrolyte_compatibility",
    "calculate_delaney_esol",
    "calculate_esol",
    "canonicalize_condition_salt",
    "compute_mol_descriptors",
    "convert_concentration_to_mM",
    "detect_functional_groups",
    "format_chem_formula",
    "format_solubility_conc",
    "generate_chemoinformatic_rationale",
    "get_aromatic_proportion",
    "get_chemical_formula",
    "get_morgan_fingerprint",
    "is_chemical_formula",
    "is_esol_applicable",
    "is_non_small_molecule",
    "localize_candidate_compatibility_note",
    "mol_to_conventional_formula",
    "normalize_baseline_salt",
    "normalize_condition_key",
    "normalize_formula_to_conventional",
    "normalize_salt_label",
    "normalize_unit",
    "parse_and_convert_concentration",
    "parse_salt",
    "parse_salt_with_molarity",
    "resolve_chemical_name_to_smiles",
    "resolve_chemical_structure",
    "resolve_compatibility_status_code",
    "select_primary_group",
    "standardize_organic_core",
]
