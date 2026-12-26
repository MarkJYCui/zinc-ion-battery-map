"""Tests for core.formulation_utils volumetric balance, physical feasibility polytope, and sampling."""
import warnings
import numpy as np
import pytest
from core.formulation_utils import (
    Component,
    calculate_diluent_volume,
    check_point_feasibility,
    compute_dispense_volumes,
    compute_polytope_vertices,
    is_point_feasible,
    is_points_feasible_batch,
    max_feasible_additive_mM,
    sample_feasible_candidates,
)
from core.exceptions import OversaturatedFormulationWarning
from models import FormulationConstraints

pytestmark = pytest.mark.unit


def test_calculate_diluent_volume_normal():
    components = [Component(volume=50.0), Component(volume=100.0)]
    diluent = calculate_diluent_volume(components, target_vol=200.0)
    assert diluent == 50.0


def test_calculate_diluent_volume_oversaturated_triggers_warning():
    components = [Component(volume=150.0), Component(volume=100.0)]
    with pytest.warns(OversaturatedFormulationWarning) as record:
        diluent = calculate_diluent_volume(components, target_vol=200.0)
    
    assert diluent == 0.0
    assert len(record) == 1
    assert "exceeded by stock components" in str(record[0].message)
    assert "Clamping diluent volume to 0.0" in str(record[0].message)


def test_calculate_diluent_volume_exact_match():
    components = [Component(volume=120.0), Component(volume=80.0)]
    diluent = calculate_diluent_volume(components, target_vol=200.0)
    assert diluent == 0.0


def test_convert_concentration_to_mM_and_solubility_formatting():
    from discovery.formula_utils import convert_concentration_to_mM, format_solubility_conc
    from discovery.domain_config import ZIBDomainConfig
    from models import ExtractedAdditive, Concentration, ZincIonBatteryContext
    from optimization.concentration_anchor import ConcentrationAnchorEngine
    from discovery.literature_engine import LiteratureDiscoveryEngine

    # 1. Molar (M, mol L-1, mol/L, mol dm-3) -> mM (* 1000)
    assert convert_concentration_to_mM(0.1, "M") == (100.0, "mM")
    assert convert_concentration_to_mM(0.1, "mol L-1") == (100.0, "mM")
    assert convert_concentration_to_mM(0.05, "mol/L") == (50.0, "mM")
    assert convert_concentration_to_mM(0.2, "mol·L⁻¹") == (200.0, "mM")
    # Even if unit was defaulted to mM, raw_text with mol L-1 is recognized
    assert convert_concentration_to_mM(0.1, "mM", raw_text="0.1 mol L-1") == (100.0, "mM")

    # 2. Micromolar (uM, µM, umol/L) -> mM (/ 1000)
    assert convert_concentration_to_mM(500.0, "µM") == (0.5, "mM")
    assert convert_concentration_to_mM(250.0, "uM") == (0.25, "mM")

    # 3. Mass/volume (g/L, mg/mL) -> mM when MW > 0, preserved when MW == 0
    val_mm, unit_mm = convert_concentration_to_mM(18.217, "g/L", mw=182.17)
    assert val_mm == pytest.approx(100.0, rel=1e-3)
    assert unit_mm == "mM"
    assert convert_concentration_to_mM(10.0, "mg/mL", mw=0.0) == (10.0, "mg/mL")

    # 4. format_solubility_conc switches from mM to M at >= 100 mM
    assert format_solubility_conc(45.6) == "45.6 mM"
    assert format_solubility_conc(99.9) == "99.9 mM"
    assert format_solubility_conc(100.0) == "0.10 M"
    assert format_solubility_conc(1850.0) == "1.85 M"

    # 5. Domain config normalize_unit handles mol L-1 and Unicode superscripts
    cfg = ZIBDomainConfig()
    assert cfg.normalize_unit("mol L-1") == "M"
    assert cfg.normalize_unit("mol·L⁻¹") == "M"
    assert cfg.normalize_unit("mmol L-1") == "mM"

    # 6. LiteratureDiscoveryEngine & ConcentrationAnchorEngine convert 0.1 M -> 100.0 mM
    add_molar = ExtractedAdditive(
        name="D-Sorbitol",
        smiles="O[C@H]([C@H](O)[C@@H](O)[C@H](O)CO)CO",
        optimal_concentration=Concentration(value=0.1, unit="M", raw_text="0.1 mol L-1"),
        battery_context=ZincIonBatteryContext(baseline_electrolyte="Unspecified / Not reported"),
    )
    lit_eng = LiteratureDiscoveryEngine()
    t1, _ = lit_eng.generate_two_tier_candidates([add_molar], use_pubchem=False)
    assert len(t1) == 1
    assert t1[0].reported_concentration == pytest.approx(100.0)
    assert t1[0].reported_concentration_unit == "mM"
    assert t1[0].parent_baseline_electrolyte == "Unspecified / Not reported"

    anchor_eng = ConcentrationAnchorEngine()
    anchor = anchor_eng.anchor_from_extracted_additive(add_molar, target_electrolyte="2 M ZnSO4")
    assert anchor.published_concentration == pytest.approx(100.0)
    assert anchor.is_baseline_unspecified is True


def test_calculate_diluent_volume_input_validation_and_strict_mode():
    """Verify A1-04 input validation (target_vol > 0, non-negative finite volumes) and strict mode."""
    with pytest.raises(ValueError, match="target_vol"):
        calculate_diluent_volume([Component(50.0)], target_vol=0.0)
    with pytest.raises(ValueError, match="target_vol"):
        calculate_diluent_volume([Component(50.0)], target_vol=-100.0)
    with pytest.raises(ValueError, match="target_vol"):
        calculate_diluent_volume([Component(50.0)], target_vol=float("nan"))
    with pytest.raises(ValueError, match="target_vol"):
        calculate_diluent_volume([Component(50.0)], target_vol=float("inf"))

    with pytest.raises(ValueError, match="Component.volume"):
        Component(-5.0)
    with pytest.raises(ValueError, match="Component.volume"):
        Component(float("nan"))
    with pytest.raises(ValueError, match="stock_components"):
        calculate_diluent_volume([-10.0, 50.0], target_vol=200.0)

    # Strict mode raises instead of clamping
    with pytest.raises(ValueError, match="negative diluent"):
        calculate_diluent_volume([Component(150.0), Component(100.0)], target_vol=200.0, strict=True)

    # Tiny floating-point rounding epsilon around exact match absorbs cleanly without warning
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        dil = calculate_diluent_volume([100.0 + 1e-12, 100.0], target_vol=200.0, strict=True)
        assert dil == 0.0
        assert len(rec) == 0


def test_is_point_feasible_box_esol_stock_and_pipette_rules():
    """Verify shared is_point_feasible checks (a) box+ESOL, (b) stock balance, (c) 5.0 uL pipette floor."""
    fc = FormulationConstraints(
        additive_min_mM=0.0,
        additive_max_mM=100.0,
        salt_min_M=0.0,
        salt_max_M=3.0,
        solubility_ceiling_mM=40.0,
        solubility_applicable=True,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=3.0,
        total_volume_uL=2000.0,
        min_pipette_uL=5.0,
        enforce_stock_balance=True,
        enforce_min_pipette=True,
    )

    # Feasible interior point: v_add = 200 uL, v_salt = 1000 uL, v_water = 800 uL
    assert is_point_feasible(10.0, 1.5, fc) is True

    # (a) Exceeds gated ESOL 80% ceiling (40 mM) even though box max is 100 mM
    ok, reasons = check_point_feasibility(45.0, 1.0, fc)
    assert ok is False
    assert any("ESOL 80% ceiling" in r for r in reasons)

    # Ungated ESOL ignores solubility_ceiling_mM
    fc_ungated = fc.model_copy(update={"solubility_applicable": False})
    assert is_point_feasible(45.0, 1.0, fc_ungated) is True

    # (b) Linear stock-volume balance: 30/100 + 2.4/3.0 = 0.3 + 0.8 = 1.1 > 1.0 -> infeasible
    ok, reasons = check_point_feasibility(30.0, 2.4, fc)
    assert ok is False
    assert any("Stock volume fraction" in r for r in reasons)

    # Exact stock-sum == 1.0 (v_water == 0.0 uL): 20/100 + 2.4/3.0 = 1.0 -> ALLOWED!
    assert is_point_feasible(20.0, 2.4, fc) is True

    # (c) Minimum pipetting floor (5.0 uL):
    # - Additive == 0 mM (control) is ALLOWED
    assert is_point_feasible(0.0, 1.5, fc) is True
    # - Trace positive additive: 0.1 mM -> v_add = 2.0 uL < 5.0 uL -> REJECTED
    ok, reasons = check_point_feasibility(0.1, 1.5, fc)
    assert ok is False
    assert any("Additive stock dispense volume" in r for r in reasons)
    # - Exact threshold additive: 0.25 mM -> v_add = 5.0 uL -> ALLOWED
    assert is_point_feasible(0.25, 1.5, fc) is True

    # - Salt < 5.0 uL (including 0.0 M) -> REJECTED
    ok_zero_salt, _ = check_point_feasibility(10.0, 0.0, fc)
    assert ok_zero_salt is False
    ok_low_salt, reasons = check_point_feasibility(10.0, 0.005, fc)  # v_salt = 3.33 uL
    assert ok_low_salt is False
    assert any("Salt stock dispense volume" in r for r in reasons)

    # - Water in (0, 5.0) uL: f_add + f_salt = 0.999 -> v_water = 2.0 uL < 5.0 uL -> REJECTED
    ok_low_water, reasons = check_point_feasibility(19.9, 2.4, fc)  # 0.199 + 0.8 = 0.999 -> 2 uL water
    assert ok_low_water is False
    assert any("Diluent water dispense volume" in r for r in reasons)

    # Compute dispense volumes helper consistency
    vols = compute_dispense_volumes(10.0, 1.5, fc)
    assert vols["additive_stock_uL"] == pytest.approx(200.0)
    assert vols["salt_stock_uL"] == pytest.approx(1000.0)
    assert vols["water_uL"] == pytest.approx(800.0)
    assert vols["stock_fraction"] == pytest.approx(0.6)
    assert max_feasible_additive_mM(2.4, fc) == pytest.approx(20.0)


def test_is_points_feasible_batch_matches_scalar_3d():
    """Verify vectorized batch feasibility matches scalar predicate identically (including temperature)."""
    fc = FormulationConstraints(
        additive_min_mM=0.0,
        additive_max_mM=50.0,
        salt_min_M=0.5,
        salt_max_M=2.5,
        temperature_min_C=20.0,
        temperature_max_C=60.0,
        solubility_ceiling_mM=35.0,
        additive_stock_conc_mM=100.0,
        salt_stock_conc_M=3.0,
        total_volume_uL=2000.0,
        min_pipette_uL=5.0,
    )
    pts = np.array([
        [0.0, 1.0, 25.0],       # feasible (c_add == 0)
        [0.1, 1.0, 25.0],       # infeasible (v_add = 2 uL < 5 uL)
        [10.0, 1.5, 40.0],      # feasible
        [36.0, 1.0, 30.0],      # infeasible (ESOL ceiling 35)
        [25.0, 2.5, 25.0],      # infeasible (0.25 + 0.833 = 1.083 > 1)
        [10.0, 1.5, 70.0],      # infeasible (temp > 60)
        [20.0, 2.4, 25.0],      # feasible (v_water == 0)
        [19.9, 2.4, 25.0],      # infeasible (v_water = 2 uL < 5 uL)
    ])
    batch_mask = is_points_feasible_batch(pts, fc)
    scalar_mask = np.array([
        is_point_feasible(float(p[0]), float(p[1]), fc, temperature_C=float(p[2]))
        for p in pts
    ])
    assert np.array_equal(batch_mask, scalar_mask)
    assert batch_mask.tolist() == [True, False, True, False, False, False, True, False]


def test_sample_feasible_candidates_lhs_and_sobol_polytope():
    """Verify polytope-feasible LHS & Sobol sampling (zero warnings, 100% feasible, LHS stratification)."""
    # 1. Unconstrained box LHS preserves exact 1-sample-per-stratum marginal stratification
    fc_box = FormulationConstraints(
        additive_min_mM=2.0,
        additive_max_mM=32.0,
        salt_min_M=0.5,
        salt_max_M=2.5,
        enforce_stock_balance=False,
        enforce_min_pipette=False,
    )
    n = 12
    pts_lhs = sample_feasible_candidates(fc_box, n_samples=n, method="lhs", seed=42)
    assert pts_lhs.shape == (n, 2)
    # Check 1 sample per equal-width stratum in each dimension
    add_bins = np.floor((pts_lhs[:, 0] - 2.0) / (30.0 / n)).astype(int)
    salt_bins = np.floor((pts_lhs[:, 1] - 0.5) / (2.0 / n)).astype(int)
    assert sorted(add_bins.tolist()) == list(range(n))
    assert sorted(salt_bins.tolist()) == list(range(n))

    # 2. Coupled stock-balance + min-pipette constrained polytope (3D with temperature)
    fc_tight = FormulationConstraints(
        additive_min_mM=0.5,
        additive_max_mM=60.0,
        salt_min_M=0.5,
        salt_max_M=2.8,
        temperature_min_C=20.0,
        temperature_max_C=55.0,
        solubility_ceiling_mM=50.0,
        additive_stock_conc_mM=60.0,
        salt_stock_conc_M=3.0,
        total_volume_uL=200.0,  # 96-well plate -> tight 5 uL floor!
        min_pipette_uL=5.0,
        enforce_stock_balance=True,
        enforce_min_pipette=True,
    )

    verts = compute_polytope_vertices(fc_tight)
    assert len(verts) > 0
    assert np.all(is_points_feasible_batch(verts, fc_tight))

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        pts_sobol = sample_feasible_candidates(fc_tight, n_samples=15, method="sobol", seed=7)
        pts_lhs_tight = sample_feasible_candidates(fc_tight, n_samples=15, method="lhs", seed=7)
        # Zero SciPy Sobol balance warnings even for non-power-of-2 n=15
        assert len(rec) == 0

    assert pts_sobol.shape == (15, 3)
    assert pts_lhs_tight.shape == (15, 3)
    assert np.all(is_points_feasible_batch(pts_sobol, fc_tight))
    assert np.all(is_points_feasible_batch(pts_lhs_tight, fc_tight))

    # 3. Impossible constraints raise ValueError cleanly
    fc_impossible = FormulationConstraints(
        additive_min_mM=40.0,
        additive_max_mM=50.0,
        salt_min_M=2.0,
        salt_max_M=2.5,
        additive_stock_conc_mM=50.0,
        salt_stock_conc_M=2.5,
        total_volume_uL=2000.0,
        min_pipette_uL=5.0,
        enforce_stock_balance=True,
    )
    with pytest.raises(ValueError, match="No feasible formulation"):
        sample_feasible_candidates(fc_impossible, n_samples=5, method="sobol")

    with pytest.raises(ValueError, match="n_samples"):
        sample_feasible_candidates(fc_box, n_samples=0, method="lhs")



