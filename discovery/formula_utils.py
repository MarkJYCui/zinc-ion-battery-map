"""
Chemical Formula and Conventional Notation Utilities (Thin Backward-Compatible Facade).
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Delegates to canonical modules under ``discovery/chem/``:
- ``discovery.chem.registry`` (``CURATED_FORMULAS``)
- ``discovery.chem.formula_parser`` (formula detection, Hill/inorganic ordering, Unicode formatting)
- ``discovery.chem.concentration`` (unit normalization, mM conversion, condition keys)
- ``discovery.chem.salt_parser`` (condition salt canonicalization)
"""

from __future__ import annotations

from discovery.chem.concentration import (
    convert_concentration_to_mM as convert_concentration_to_mM,
    format_solubility_conc as format_solubility_conc,
    normalize_condition_key as normalize_condition_key,
    normalize_unit as normalize_unit,
    parse_and_convert_concentration as parse_and_convert_concentration,
)
from discovery.chem.formula_parser import (
    DIGIT_ONLY_TO_SUB as DIGIT_ONLY_TO_SUB,
    DIGIT_TO_SUB as DIGIT_TO_SUB,
    INORGANIC_ELEMENT_PRIORITY as INORGANIC_ELEMENT_PRIORITY,
    INORGANIC_METALS as INORGANIC_METALS,
    KNOWN_FORMULA_ABBREVIATIONS as KNOWN_FORMULA_ABBREVIATIONS,
    PERIODIC_TABLE_ELEMENTS as PERIODIC_TABLE_ELEMENTS,
    SUB_TO_DIGIT as SUB_TO_DIGIT,
    SUPER_TO_ASCII as SUPER_TO_ASCII,
    _LIGAND_ABBREVIATIONS as _LIGAND_ABBREVIATIONS,
    _NON_FORMULA_ACRONYMS as _NON_FORMULA_ACRONYMS,
    _order_and_format_counts as _order_and_format_counts,
    format_chem_formula as format_chem_formula,
    get_chemical_formula as get_chemical_formula,
    is_chemical_formula as is_chemical_formula,
    mol_to_conventional_formula as mol_to_conventional_formula,
    normalize_formula_to_conventional as normalize_formula_to_conventional,
)
from discovery.chem.registry import CURATED_FORMULAS as CURATED_FORMULAS
from discovery.chem.salt_parser import (
    canonicalize_condition_salt as _canonicalize_condition_salt,
)

__all__ = [
    "CURATED_FORMULAS",
    "DIGIT_ONLY_TO_SUB",
    "DIGIT_TO_SUB",
    "INORGANIC_ELEMENT_PRIORITY",
    "INORGANIC_METALS",
    "KNOWN_FORMULA_ABBREVIATIONS",
    "PERIODIC_TABLE_ELEMENTS",
    "SUB_TO_DIGIT",
    "SUPER_TO_ASCII",
    "_LIGAND_ABBREVIATIONS",
    "_NON_FORMULA_ACRONYMS",
    "_canonicalize_condition_salt",
    "_order_and_format_counts",
    "convert_concentration_to_mM",
    "format_chem_formula",
    "format_solubility_conc",
    "get_chemical_formula",
    "is_chemical_formula",
    "mol_to_conventional_formula",
    "normalize_condition_key",
    "normalize_formula_to_conventional",
    "normalize_unit",
    "parse_and_convert_concentration",
]
