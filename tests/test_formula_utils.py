"""
Dedicated unit & regression tests for discovery/formula_utils.py (A4-02, A4-05, A4-08).
Covers:
- Chemical formula detection, conventional inorganic/organic formatting, and acronym protection
- Parenthesized & hydrate formula subscripting and prose word-boundary protection
- Condition-aware deduplication key normalization (Unicode, units, sub-mM, all 6 salts, M vs mM vs m)
- Concentration parsing & conversion (no trailing-digit unit theft, scientific notation,
  case-sensitive M/m/mM/mm, nM, ppm, NaN/inf/negative/range rejection, strict_molar contract)
"""

import pytest
from rdkit import Chem

from discovery.formula_utils import (
    is_chemical_formula,
    mol_to_conventional_formula,
    normalize_formula_to_conventional,
    get_chemical_formula,
    format_chem_formula,
    normalize_condition_key,
    parse_and_convert_concentration,
    convert_concentration_to_mM,
    format_solubility_conc,
)

pytestmark = pytest.mark.unit


def test_inorganic_and_organic_conventional_formulas():
    """Verify Hill-to-conventional normalization for inorganic salts, hydroxides, and organic molecules."""
    assert get_chemical_formula(smiles="[Li+].[Cl-]", name="Lithium chloride") == "LiCl"
    assert get_chemical_formula(smiles="[Li+].[Cl-]") == "LiCl"
    assert get_chemical_formula(smiles="[Na+].[Cl-]") == "NaCl"
    assert get_chemical_formula(smiles="[K+].[Cl-]") == "KCl"
    assert get_chemical_formula(smiles="[Zn+2].[Cl-].[Cl-]") == "ZnCl₂"
    assert get_chemical_formula(smiles="[Zn+2].[O-]S(=O)(=O)[O-]") == "ZnSO₄"
    assert get_chemical_formula(smiles="[Mg+2].[O-]S(=O)(=O)[O-]") == "MgSO₄"
    assert get_chemical_formula(smiles="[Na+].[OH-]") == "NaOH"
    assert get_chemical_formula(smiles="[NH4+].[Cl-]") == "NH₄Cl"
    assert get_chemical_formula(smiles="OCC(O)CO") == "C₃H₈O₃"

    for hill, expected in (
        ("ClLi", "LiCl"),
        ("ClNa", "NaCl"),
        ("ClK", "KCl"),
        ("Cl2Zn", "ZnCl₂"),
        ("O4SZn", "ZnSO₄"),
        ("MgO4S", "MgSO₄"),
        ("FNa", "NaF"),
        ("BrK", "KBr"),
        ("ILi", "LiI"),
        ("C6H12O6", "C₆H₁₂O₆"),
    ):
        assert normalize_formula_to_conventional(hill) == expected
        assert format_chem_formula(hill) == expected


def test_a4_05_formula_mangling_fixes_acronyms_oxacids_and_hydrates():
    """Verify A4-05 fixes: LiTFSI, PVP, PC, SiC, AcOH, HNO3, NH3, NO2, KH2PO4, NaHCO3, (NH4)2SO4, parenthesized/hydrates."""
    # Ligand salts & chemical acronyms must NEVER be scrambled into bogus compounds
    assert normalize_formula_to_conventional("LiTFSI") == "LiTFSI"
    assert format_chem_formula("LiTFSI") == "LiTFSI"
    assert normalize_formula_to_conventional("PVP") == "PVP"
    assert format_chem_formula("PVP") == "PVP"
    assert get_chemical_formula(name="PVP") == "(C₆H₉NO)ₙ"
    assert normalize_formula_to_conventional("PC") == "PC"
    assert format_chem_formula("PC") == "PC"
    assert normalize_formula_to_conventional("SiC") == "SiC"
    assert normalize_formula_to_conventional("AcOH") == "AcOH"

    # Oxacids, ammonia, oxides, acid salts & ammonium sulfate (both string and RDKit Mol)
    assert normalize_formula_to_conventional("HNO3") == "HNO₃"
    assert mol_to_conventional_formula(Chem.MolFromSmiles("O=[N+]([O-])O")) == "HNO₃"
    assert normalize_formula_to_conventional("NH3") == "NH₃"
    assert mol_to_conventional_formula(Chem.MolFromSmiles("N")) == "NH₃"
    assert normalize_formula_to_conventional("NO2") == "NO₂"
    assert mol_to_conventional_formula(Chem.MolFromSmiles("[O-][N+]=O")) == "NO₂"
    assert normalize_formula_to_conventional("KH2PO4") == "KH₂PO₄"
    assert mol_to_conventional_formula(Chem.MolFromSmiles("[K+].O=P(O)(O)[O-]")) == "KH₂PO₄"
    assert normalize_formula_to_conventional("NaHCO3") == "NaHCO₃"
    assert mol_to_conventional_formula(Chem.MolFromSmiles("[Na+].O=C(O)[O-]")) == "NaHCO₃"
    assert normalize_formula_to_conventional("(NH4)2SO4") == "(NH₄)₂SO₄"
    assert mol_to_conventional_formula(Chem.MolFromSmiles("[NH4+].[NH4+].[O-]S(=O)(=O)[O-]")) == "(NH₄)₂SO₄"

    # Parenthesized formulas & hydrates preserve structure and leading hydrate stoichiometry
    assert normalize_formula_to_conventional("Zn(CF3SO3)2") == "Zn(CF₃SO₃)₂"
    assert normalize_formula_to_conventional("Al2(SO4)3") == "Al₂(SO₄)₃"
    assert normalize_formula_to_conventional("Mg(NO3)2") == "Mg(NO₃)₂"
    assert normalize_formula_to_conventional("Zn(OH)2") == "Zn(OH)₂"
    assert normalize_formula_to_conventional("CuSO4·5H2O") == "CuSO₄·5H₂O"
    assert format_chem_formula("Zn(CF3SO3)2") == "Zn(CF₃SO₃)₂"
    assert format_chem_formula("Al2(SO4)3") == "Al₂(SO₄)₃"
    assert format_chem_formula("CuSO4·5H2O") == "CuSO₄·5H₂O"


def test_a4_05_format_chem_formula_word_boundaries_and_iupac_safety():
    """Verify hyphenated prose ('Cl-rich', 'F-doped', 'I-V curve') and IUPAC names are never corrupted."""
    assert format_chem_formula("Cl-rich interphase") == "Cl-rich interphase"
    assert format_chem_formula("F-doped carbon host") == "F-doped carbon host"
    assert format_chem_formula("I-V curve measurement") == "I-V curve measurement"
    assert format_chem_formula("Br-substituted ligand") == "Br-substituted ligand"

    # Standalone ions still convert to Unicode superscripts
    assert format_chem_formula("Cl- and F- and OH- anions") == "Cl⁻ and F⁻ and OH⁻ anions"

    # IUPAC names remain unmangled
    iupac = "3-(Hydroxy(phenyl)phosphoryl)propanoic acid"
    assert is_chemical_formula(iupac) is False
    assert normalize_formula_to_conventional(iupac) == iupac
    assert format_chem_formula(iupac) == iupac


def test_a4_05_normalize_condition_key_unicode_units_precision_and_salts():
    """Verify normalize_condition_key handles Unicode subscripts, units, sub-mM precision, all 6 salts, and M/mM/m."""
    # Unicode vs ASCII baseline salts deduplicate identically
    assert (
        normalize_condition_key("Trehalose", 10.0, "2 M ZnSO₄")
        == normalize_condition_key("Trehalose", 10.0, "2 M ZnSO4")
    )

    # Units prevent wt% vs mM collisions
    assert (
        normalize_condition_key("Glucose", 2.0, "2 M ZnSO4", unit="wt%")
        != normalize_condition_key("Glucose", 2.0, "2 M ZnSO4", unit="mM")
    )

    # Sub-mM precision preserved (10 uM vs 40 uM must NOT collide at 0.0)
    assert (
        normalize_condition_key("Glucose", 0.01, "2 M ZnSO4", unit="mM")
        != normalize_condition_key("Glucose", 0.04, "2 M ZnSO4", unit="mM")
    )

    # All 6 salt aliases unified cleanly
    assert (
        normalize_condition_key("Urea", 10.0, "1 M Zn(CF3SO3)2")
        == normalize_condition_key("Urea", 10.0, "1 M Zn(OTf)2")
    )
    assert (
        normalize_condition_key("Urea", 10.0, "1 M Zn(OAc)2")
        == normalize_condition_key("Urea", 10.0, "1 M Zn(CH3COO)2")
    )

    # Case-sensitive M vs mM vs m (molal) and no invented default molarity
    assert (
        normalize_condition_key("Urea", 10.0, "10 mM ZnSO4")
        != normalize_condition_key("Urea", 10.0, "10 M ZnSO4")
    )
    assert (
        normalize_condition_key("Urea", 10.0, "2 m ZnSO4")
        != normalize_condition_key("Urea", 10.0, "2 M ZnSO4")
    )
    assert (
        normalize_condition_key("Urea", 10.0, "ZnSO4")
        != normalize_condition_key("Urea", 10.0, "2 M ZnSO4")
    )
    # Multi-salt WiSE must not attach LiTFSI's 20 m to Zn(TFSI)2
    assert (
        normalize_condition_key("Urea", 10.0, "20 m LiTFSI + 1 m Zn(TFSI)2")
        != normalize_condition_key("Urea", 10.0, "20 M Zn(TFSI)2")
    )


def test_a4_02_convert_concentration_trailing_digits_scientific_case_and_contract():
    """Verify A4-02 fixes for convert_concentration_to_mM, parse_and_convert_concentration, and format_solubility_conc."""
    # Trailing digits in bare numeric raw_text must NEVER be stolen as units
    assert convert_concentration_to_mM(25.0, "mM", raw_text="25.0") == (25.0, "mM")
    assert convert_concentration_to_mM("25.0", "mM", raw_text="25.0") == (25.0, "mM")
    assert convert_concentration_to_mM(30.0, "mM", raw_text="30.0") == (30.0, "mM")
    assert convert_concentration_to_mM(10.0, None, raw_text="10") == (10.0, "mM")
    assert convert_concentration_to_mM(100, "mM", raw_text="100") == (100.0, "mM")

    # Scientific notation
    assert convert_concentration_to_mM("1e-3 M") == (1.0, "mM")
    assert convert_concentration_to_mM("1.5e2 mM") == (150.0, "mM")
    assert convert_concentration_to_mM("2.5E-4 M") == (0.25, "mM")

    # Case-sensitive M (Molar) vs m (molal), mM vs mm (length), uM/nM vs um/nm
    assert parse_and_convert_concentration(0.1, "M") == (100.0, "mM", True)
    assert parse_and_convert_concentration(20.0, "m") == (20.0, "m", False)
    assert parse_and_convert_concentration(20.0, "mol/kg") == (20.0, "mol/kg", False)
    assert parse_and_convert_concentration(10.0, "mM") == (10.0, "mM", True)
    assert parse_and_convert_concentration(10.0, "mm") == (10.0, "mm", False)
    assert parse_and_convert_concentration(500.0, "nM") == (0.0005, "mM", True)
    assert parse_and_convert_concentration(500.0, "nm") == (500.0, "nm", False)

    # MW-based ppm and preserved µg/mL without MW
    val_ppm, unit_ppm, is_mol_ppm = parse_and_convert_concentration(180.16, "ppm", mw=180.16)
    assert val_ppm == pytest.approx(1.0)
    assert unit_ppm == "mM"
    assert is_mol_ppm is True
    assert parse_and_convert_concentration(100.0, "ppm", mw=None) == (100.0, "ppm", False)
    assert parse_and_convert_concentration(10.0, "µg/mL", mw=None) == (10.0, "µg/mL", False)

    # Strict molar mode prevents callers from confusing wt%/vol%/molal/mm with mM
    assert convert_concentration_to_mM(2.0, "wt%", strict_molar=True) == (None, "wt%")
    assert convert_concentration_to_mM(2.0, "vol%", strict_molar=True) == (None, "vol%")
    assert convert_concentration_to_mM(20.0, "m", strict_molar=True) == (None, "m")
    assert convert_concentration_to_mM(10.0, "mm", strict_molar=True) == (None, "mm")
    assert convert_concentration_to_mM(2.0, "wt%") == (2.0, "wt%")

    # Reject NaN, inf, negative values, and ambiguous ranges
    for bad_val in (float("nan"), float("inf"), float("-inf"), -5.0, "-5.0 mM", "5-10 mM", "5–10 mM"):
        v, _, is_mol = parse_and_convert_concentration(bad_val, "mM")
        assert v is None
        assert is_mol is False

    # format_solubility_conc rejects non-finite and negative values
    assert format_solubility_conc(float("nan")) == "N/A"
    assert format_solubility_conc(float("inf")) == "N/A"
    assert format_solubility_conc(-5.0) == "N/A"
    assert format_solubility_conc(None) == "N/A"
    assert format_solubility_conc(25.0) == "25.0 mM"
    assert format_solubility_conc(250.0) == "0.25 M"
