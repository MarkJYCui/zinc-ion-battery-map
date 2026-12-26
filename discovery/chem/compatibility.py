"""
Declarative Multi-Electrolyte Compatibility Matrix & Localized Chemoinformatic Rationale.
Replaces the 398-LOC procedural compatibility switch and 125-LOC hardcoded EN/FR/ZH prose
from ``discovery/similarity.py`` with a declarative ``COMPATIBILITY_MATRIX[primary_group][salt]``
table and ``localization.py``-backed rationale synthesis.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

from discovery.chem.descriptors import (
    _ESOL_MAX_LOGS,
    _ESOL_MIN_LOGS,
    calculate_delaney_esol,
    detect_functional_groups,
    is_esol_applicable,
)
from discovery.chem.registry import SUPPORTED_SALTS
from discovery.chem.salt_parser import normalize_baseline_salt
from localization import get_text
from models import ElectrolyteCompatibilityDetail

PRIMARY_GROUP_PRIORITY: Tuple[str, ...] = (
    "polyol",
    "amide_urea",
    "thiocarbonyl",
    "quaternary_ammonium",
    "sulfoxide",
    "ether_polyether",
    "carboxylate",
)

# Declarative compatibility matrix: primary_group -> salt -> (status, expected_effectiveness, notes)
COMPATIBILITY_MATRIX: Dict[str, Dict[str, Tuple[str, str, str]]] = {
    "polyol": {
        "ZnSO4": (
            "Highly Compatible",
            "High",
            "Reconstructs Zn²⁺ solvation sheath by displacing active water, suppresses byproduct basic zinc sulfate (BZS) passivation, and elevates HER overpotential for uniform (002) deposition.",
        ),
        "Zn(OTf)2": (
            "Highly Compatible",
            "High",
            "Theoretically compatible with Zn(OTf)2 due to neutral non-ionic solvation sheath modulation; works synergistically with bulky OTf- anions to promote in situ ZnF2-rich SEI while displacing coordinated water.",
        ),
        "Zn(ClO4)2": (
            "Highly Compatible",
            "High",
            "Weakly coordinating ClO4- enables rapid Zn²⁺ desolvation kinetics; neutral polyols modulate water activity and suppress HER without impeding the ultrafast charge transfer kinetics of perchlorate.",
        ),
        "Zn(TFSI)2": (
            "Highly Compatible",
            "High",
            "In water-in-salt (WiSE) or concentrated Zn(TFSI)2 systems, polyols bind residual free water molecules, expanding the electrochemical stability window (ESW > 2.2 V) and suppressing water splitting.",
        ),
        "ZnCl2": (
            "Compatible",
            "Moderate",
            "Concentrated ZnCl2 exhibits rich chlorozinc complex anions ([ZnCl4]2-); polyols intercalate into the complex network to reduce solution viscosity, though high acidity at elevated ZnCl2 concentrations must be monitored.",
        ),
        "Zn(CH3COO)2": (
            "Compatible",
            "Moderate",
            "Acetate buffers electrolyte pH (~5-6); polyols synergistically regulate Zn²⁺ nucleation morphology without perturbing the mild acetate buffer equilibrium.",
        ),
    },
    "amide_urea": {
        "ZnSO4": (
            "Highly Compatible",
            "High",
            "Carbonyl O coordinates Zn²⁺ preferentially over H2O, disrupting water hydrogen bonding, eliminating BZS accumulation, and mitigating hydrogen evolution.",
        ),
        "Zn(OTf)2": (
            "Highly Compatible",
            "High",
            "Strongly compatible; amide coordination reconstructs the Zn²⁺ sheath alongside OTf- to promote a stable, compact fluoride/organic hybrid interphase.",
        ),
        "Zn(ClO4)2": (
            "Highly Compatible",
            "High",
            "Amide carbonyls moderate the electric field and coordinate Zn²⁺, balancing the ultra-rapid desolvation of weakly coordinating ClO4- to prevent localized runaway dendrites.",
        ),
        "Zn(TFSI)2": (
            "Highly Compatible",
            "High",
            "Amides readily participate in deep eutectic solvents (DES) or hybrid solvates with Zn(TFSI)2, significantly suppressing free water activity and widening the cathodic stability window.",
        ),
        "ZnCl2": (
            "Highly Compatible",
            "High",
            "Readily forms low-temperature deep eutectic electrolytes (e.g., ZnCl2-urea DES), altering [ZnClx(H2O)y]2-x speciation, lowering freezing point, and inhibiting dendrites.",
        ),
        "Zn(CH3COO)2": (
            "Compatible",
            "Moderate",
            "Co-exists stably with acetate anions, contributing solvation sheath modulation while acetate maintains mild pH buffering.",
        ),
    },
    "thiocarbonyl": {
        "ZnSO4": (
            "Highly Compatible",
            "High",
            "Adsorbs strongly via soft sulfur on Zn (002) facets, regulating 2D zinc ion diffusion and suppressing parasitic HER and BZS formation.",
        ),
        "Zn(OTf)2": (
            "Highly Compatible",
            "High",
            "Synergistic dual-protection mechanism: sulfur interfacial adsorption directs smooth planar plating while OTf- reduction generates a fluorinated SEI.",
        ),
        "Zn(ClO4)2": (
            "Compatible",
            "Moderate",
            "Interfacial thiocarbonyl adsorption acts as a kinetic regulator, moderating the rapid deposition flux induced by non-coordinating ClO4- anions.",
        ),
        "Zn(TFSI)2": (
            "Compatible",
            "Moderate",
            "Acts effectively as an interfacial adsorption leveler; retains surface-directing capability in fluorinated WiSE formulations.",
        ),
        "ZnCl2": (
            "Caution / Conditional",
            "Conditional",
            "High nucleophilic Cl- anion concentrations competitively adsorb on the Zn surface, potentially displacing thiocarbonyl ligands; concentration optimization is required to maintain effective surface coverage.",
        ),
        "Zn(CH3COO)2": (
            "Compatible",
            "Moderate",
            "Operates effectively under acetate's buffered pH; sulfur adsorption guides planar zinc deposition without interfering with acetate coordination.",
        ),
    },
    "quaternary_ammonium": {
        "ZnSO4": (
            "Highly Compatible",
            "High",
            "Classic dynamic electrostatic shielding layer (DESL); selectively adsorbs at electric-field concentrations to eliminate dendrite initiation.",
        ),
        "Zn(OTf)2": (
            "Highly Compatible",
            "High",
            "Cationic shielding operates synergistically with OTf- anion decomposition, creating a dual electrostatic and fluorinated interphase barrier against dendrites.",
        ),
        "Zn(ClO4)2": (
            "Highly Compatible",
            "High",
            "Counteracts perchlorate's high ionic conductivity and fast kinetics by preventing localized charge clustering and rapid tip growth.",
        ),
        "Zn(TFSI)2": (
            "Caution / Conditional",
            "Conditional",
            "Bulky organic quaternary ammonium cations may form low-solubility hydrophobic ion pairs [NR4][TFSI] with bulky TFSI- anions, risking phase separation or precipitation; verify solubility limits before robotic formulation.",
        ),
        "ZnCl2": (
            "Compatible",
            "Moderate",
            "Electrostatic shielding is active, but high ionic strength in concentrated ZnCl2 compacts the electric double layer (EDL); additive dosage may need upward adjustment to sustain effective shielding.",
        ),
        "Zn(CH3COO)2": (
            "Compatible",
            "Moderate",
            "Fully compatible with acetate buffer electrolytes; electrostatic shielding functions without altering bulk electrolyte equilibrium.",
        ),
    },
    "sulfoxide": {
        "ZnSO4": (
            "Highly Compatible",
            "High",
            "High Gutmann donor number S=O coordinates Zn²⁺ preferentially, replaces inner-sphere water, lowers water activity, suppresses hydrogen evolution, and eliminates basic zinc sulfate precipitation.",
        ),
        "Zn(OTf)2": (
            "Highly Compatible",
            "High",
            "Hybrid sulfoxide-triflate solvation suppresses water reactivity while assisting OTf- anion participation in the inner sheath to form a robust ZnF2-rich interphase.",
        ),
        "Zn(ClO4)2": (
            "Highly Compatible",
            "High",
            "Strongly coordinates Zn²⁺ in non-coordinating ClO4- electrolytes, providing robust solvation protection and wide electrochemical stability windows without compromising rate capability.",
        ),
        "Zn(TFSI)2": (
            "Highly Compatible",
            "High",
            "Highly effective in hybrid water-in-salt / molecular co-solvent electrolytes; depresses electrolyte freezing point, widens the voltage window beyond 2.5 V, and suppresses water reduction.",
        ),
        "ZnCl2": (
            "Compatible",
            "Moderate",
            "Modulates [ZnClx(H2O)y]2-x coordination and lowers solution viscosity; however, strong Zn²⁺-sulfoxide coordination alters chlorozincate equilibrium and should be dosed cautiously.",
        ),
        "Zn(CH3COO)2": (
            "Compatible",
            "Moderate",
            "Synergistically modulates solvation with acetate ligands, lowering water activity while maintaining stable pH buffering.",
        ),
    },
    "ether_polyether": {
        "ZnSO4": (
            "Highly Compatible",
            "High",
            "Flexible Lewis-basic ether oxygens chelate Zn²⁺ gently, displacing inner-sphere water, suppressing BZS flakes, and smoothing interfacial desolvation.",
        ),
        "Zn(OTf)2": (
            "Highly Compatible",
            "High",
            "Neutral ether/glyme ligands co-solvate Zn²⁺ alongside bulky OTf- anions, lowering water activity and fostering a compact ZnF2-rich protective interphase.",
        ),
        "Zn(ClO4)2": (
            "Highly Compatible",
            "High",
            "Weak-to-moderate ether chelation tempers the rapid desolvation kinetics of ClO4-, promoting uniform planar Zn nucleation.",
        ),
        "Zn(TFSI)2": (
            "Highly Compatible",
            "High",
            "Glyme and polyether ligands integrate seamlessly into concentrated Zn(TFSI)2 electrolytes, depressing free water activity and expanding the electrochemical stability window.",
        ),
        "ZnCl2": (
            "Compatible",
            "Moderate",
            "Ether oxygens help dissociate bulky chlorozincate clusters and lower viscosity; confirm phase miscibility at very high ZnCl2 concentrations.",
        ),
        "Zn(CH3COO)2": (
            "Compatible",
            "Moderate",
            "Non-ionic ether coordination operates cleanly alongside mild acetate pH buffering without perturbing bulk salt solubility.",
        ),
    },
    "carboxylate": {
        "ZnSO4": (
            "Highly Compatible",
            "High",
            "Chelating carboxylate groups coordinate Zn²⁺ strongly, buffer local pH to inhibit basic zinc sulfate (BZS) flakes, and promote dense organic-inorganic SEI formation.",
        ),
        "Zn(OTf)2": (
            "Highly Compatible",
            "High",
            "Carboxylate interfacial chelation works synergistically with OTf- anion reduction to form a hybrid organic-ZnF2 protective interphase.",
        ),
        "Zn(ClO4)2": (
            "Compatible",
            "Moderate",
            "Strong carboxylate chelation moderates fast ClO4- deposition kinetics and stabilizes local pH near the zinc interface.",
        ),
        "Zn(TFSI)2": (
            "Compatible",
            "Moderate",
            "Coordinates Zn²⁺ and buffers interfacial pH in TFSI- systems; verify multivalent carboxylate salt solubility in concentrated WiSE formulations.",
        ),
        "ZnCl2": (
            "Caution / Conditional",
            "Conditional",
            "Highly acidic concentrated ZnCl2 electrolytes protonate weak carboxylates and excess Cl- competes for Zn²⁺ coordination; verify pH stability and solubility limits.",
        ),
        "Zn(CH3COO)2": (
            "Highly Compatible",
            "High",
            "Shares native carboxylate ligand chemistry with acetate buffer, providing seamless pH stabilization and uniform Zn nucleation.",
        ),
    },
    "general": {
        "ZnSO4": (
            "Compatible",
            "Moderate",
            "Standard aqueous baseline; observe whether additive prevents basic zinc sulfate (BZS) passivating flakes and stabilizes plating overpotentials.",
        ),
        "Zn(OTf)2": (
            "Compatible",
            "Moderate",
            "Triflate electrolyte; assess interfacial synergy with in situ formed ZnF2-rich protective interphase.",
        ),
        "Zn(ClO4)2": (
            "Compatible",
            "Moderate",
            "Perchlorate system with weakly coordinated ClO4-; check compatibility with high desolvation rate and fast mass transport.",
        ),
        "Zn(TFSI)2": (
            "Compatible",
            "Moderate",
            "Water-in-salt / concentrated TFSI- regime; evaluate compatibility with expanded electrochemical stability window and solubility in high-concentration salt.",
        ),
        "ZnCl2": (
            "Compatible",
            "Moderate",
            "Concentrated chloride complexation; evaluate stability against chlorozinc coordination and acidic solution environments.",
        ),
        "Zn(CH3COO)2": (
            "Compatible",
            "Moderate",
            "Acetate buffer system; evaluate additive interaction with weakly acidic pH environment and acetate ligands.",
        ),
    },
}

# Validated baseline note templates: primary_group -> (znso4_note_or_None, other_salt_template)
_VALIDATED_BASELINE_NOTES: Dict[str, Tuple[Optional[str], str]] = {
    "polyol": (
        "Validated for sulfate chemistry; reconstructs Zn²⁺ solvation sheath by displacing active water, "
        "suppresses byproduct basic zinc sulfate (BZS) passivation, and elevates HER overpotential for uniform (002) deposition.",
        "Validated baseline in {salt} chemistry; modulates solvation structure and elevates HER overpotential.",
    ),
    "amide_urea": (
        "Validated for sulfate chemistry; carbonyl O coordinates Zn²⁺ preferentially over H2O, "
        "disrupting water hydrogen bonding, eliminating BZS accumulation, and mitigating hydrogen evolution.",
        "Validated baseline in {salt} chemistry; strong carbonyl dipole reconstructs Zn²⁺ coordination sphere.",
    ),
    "thiocarbonyl": (
        "Validated for sulfate chemistry; adsorbs strongly via soft sulfur on Zn (002) facets, "
        "regulating 2D zinc ion diffusion and suppressing parasitic HER and BZS formation.",
        "Validated baseline in {salt} chemistry; sulfur interfacial adsorption guides planar Zn deposition.",
    ),
    "quaternary_ammonium": (
        "Validated for sulfate chemistry; classic dynamic electrostatic shielding layer (DESL); "
        "selectively adsorbs at electric-field concentrations to eliminate dendrite initiation.",
        "Validated baseline in {salt} chemistry; dynamic electrostatic shielding repels dendrite-forming Zn²⁺ accumulation.",
    ),
    "sulfoxide": (
        "Validated for sulfate chemistry; high Gutmann donor number S=O coordinates Zn²⁺ preferentially, "
        "replaces inner-sphere water, lowers water activity, suppresses hydrogen evolution, and eliminates basic zinc sulfate precipitation.",
        "Validated baseline in {salt} chemistry; strong donor coordination modulates primary solvation sheath.",
    ),
    "ether_polyether": (
        "Validated for sulfate chemistry; flexible Lewis-basic ether oxygens chelate Zn²⁺ gently, "
        "reducing active water coordination and smoothing interfacial desolvation without excessive polarization.",
        "Validated baseline in {salt} chemistry; flexible ether oxygen coordination moderates Zn²⁺ solvation and transport.",
    ),
    "carboxylate": (
        "Validated for sulfate chemistry; chelating carboxylate groups coordinate Zn²⁺ strongly, "
        "buffer interfacial pH to suppress basic zinc sulfate (BZS) precipitation, and guide compact SEI formation.",
        "Validated baseline in {salt} chemistry; carboxylate chelation regulates Zn²⁺ flux and buffers interfacial pH.",
    ),
    "general": (
        None,
        "Validated baseline in {salt} chemistry; confirms experimental efficacy in reported cell format.",
    ),
}

_ZNSO4_SUMMARY_SUFFIX: Dict[str, str] = {
    "polyol": "; theoretically compatible with Zn(OTf)2 due to neutral non-ionic solvation sheath modulation.",
    "amide_urea": "; theoretically compatible with Zn(OTf)2 and Zn(ClO4)2 due to strong carbonyl coordination.",
    "thiocarbonyl": "; theoretically compatible with Zn(OTf)2; exercise caution in ZnCl2 due to competitive Cl- adsorption.",
    "quaternary_ammonium": "; theoretically compatible with Zn(OTf)2; caution with Zn(TFSI)2 due to possible ion-pair precipitation.",
    "sulfoxide": "; theoretically compatible with Zn(OTf)2, Zn(ClO4)2, and Zn(TFSI)2 via strong donor coordination.",
    "ether_polyether": "; theoretically compatible with Zn(OTf)2, Zn(ClO4)2, and Zn(TFSI)2 via flexible ether oxygen coordination.",
    "carboxylate": "; theoretically compatible with Zn(OTf)2 and Zn(CH3COO)2 via chelating pH-buffering coordination; exercise caution in acidic ZnCl2.",
    "general": "; evaluate electrolyte-specific solvation and interphase behavior.",
}

_NON_ZNSO4_SUMMARY_NOTES: Dict[str, str] = {
    "Zn(OTf)2": "Validated for triflate chemistry; verify compatibility before using in other electrolytes; monitor basic zinc sulfate (BZS) suppression in sulfate chemistries.",
    "Zn(ClO4)2": "Validated for perchlorate chemistry; verify compatibility before using in other electrolytes.",
    "Zn(TFSI)2": "Validated for TFSI chemistry (water-in-salt); verify compatibility before using in other electrolytes.",
    "ZnCl2": "Validated for zinc chloride chemistry; verify compatibility before using in other electrolytes.",
    "Zn(CH3COO)2": "Validated for acetate chemistry; verify compatibility before using in other electrolytes.",
}


def select_primary_group(groups: Sequence[str]) -> str:
    """Return the dominant electrochemical functional group according to mechanistic priority."""
    for candidate in PRIMARY_GROUP_PRIORITY:
        if candidate in groups:
            return candidate
    return "general"


def assess_electrolyte_compatibility(
    mol: Any,
    baseline_electrolyte: Optional[str] = None,
) -> Tuple[str, Dict[str, ElectrolyteCompatibilityDetail]]:
    """
    Evaluate compatibility and expected electrochemical effectiveness across all
    6 major aqueous ZIB electrolyte chemistries via ``COMPATIBILITY_MATRIX``.

    Returns:
        ``(electrolyte_compatibility_note, electrolyte_compatibility_breakdown)``
    """
    primary = select_primary_group(detect_functional_groups(mol))
    baseline_salt = normalize_baseline_salt(baseline_electrolyte)
    salt_profiles = COMPATIBILITY_MATRIX[primary]
    znso4_val_note, other_val_template = _VALIDATED_BASELINE_NOTES[primary]

    breakdown: Dict[str, ElectrolyteCompatibilityDetail] = {}
    for salt in SUPPORTED_SALTS:
        if salt == baseline_salt:
            notes = znso4_val_note if (salt == "ZnSO4" and znso4_val_note is not None) else other_val_template.format(salt=salt)
            breakdown[salt] = ElectrolyteCompatibilityDetail(
                salt=salt,
                status="Validated",
                expected_effectiveness="High",
                notes=notes,
            )
        else:
            status, eff, notes = salt_profiles[salt]
            breakdown[salt] = ElectrolyteCompatibilityDetail(
                salt=salt,
                status=status,
                expected_effectiveness=eff,
                notes=notes,
            )

    if baseline_salt == "ZnSO4":
        note = (
            "Validated for sulfate chemistry; verify compatibility before using in other electrolytes"
            + _ZNSO4_SUMMARY_SUFFIX[primary]
        )
    elif baseline_salt is not None and baseline_salt in _NON_ZNSO4_SUMMARY_NOTES:
        note = _NON_ZNSO4_SUMMARY_NOTES[baseline_salt]
    else:
        note = "Parent electrolyte not specified; verify baseline salt compatibility (e.g., 2 M ZnSO4) prior to SDL execution."

    return note, breakdown


def generate_chemoinformatic_rationale(
    cand_name: str,
    cand_mol: Optional[Any],
    parent_name: str,
    similarity_score: float,
    logs: Optional[float] = None,
    lang: str = "en",
) -> Dict[str, str]:
    """
    Generate localized chemoinformatic rationale for Tier 2 AI-suggested novel analogues
    using ``localization.py`` translation keys across EN/FR/ZH.

    Strictly gates Delaney ESOL saturation statements on ``is_esol_applicable`` so ionic salts,
    zwitterions, inorganics, gases, and macromolecules never emit unphysical saturation figures.
    """
    resolved_lang = (lang or "en").strip().lower()
    groups = detect_functional_groups(cand_mol, name=cand_name) if (cand_mol or cand_name) else ["general"]
    primary = select_primary_group(groups)

    esol_ok = False
    esol_reason = "Outside ESOL domain"
    valid_logs: Optional[float] = None
    if cand_mol is not None:
        esol_ok, esol_reason = is_esol_applicable(cand_mol, logs)
        if esol_ok:
            valid_logs = logs if logs is not None else calculate_delaney_esol(cand_mol)
            if valid_logs is None:
                esol_ok = False
    elif logs is not None and math.isfinite(float(logs)) and _ESOL_MIN_LOGS < float(logs) <= _ESOL_MAX_LOGS:
        esol_ok = True
        valid_logs = float(logs)

    theor_sat_mm: Optional[float] = None
    hard_ceil_mm: Optional[float] = None
    if esol_ok and valid_logs is not None:
        theor_sat_mm = round((10.0 ** valid_logs) * 1000.0, 1)
        hard_ceil_mm = round(0.80 * theor_sat_mm, 1)

    anchor_txt = get_text(
        "rationale_anchored_to",
        lang=resolved_lang,
        parent=parent_name,
        score=f"{similarity_score:.2f}",
    )
    motif_txt = get_text(f"fg_rationale_{primary}", lang=resolved_lang)

    if not esol_ok or valid_logs is None or theor_sat_mm is None or hard_ceil_mm is None:
        hypo_txt = get_text(
            "hypothesis_esol_outside",
            lang=resolved_lang,
            parent=parent_name,
            reason=esol_reason,
        )
    elif valid_logs > 1.0:
        hypo_txt = get_text(
            "hypothesis_ultra_high_solubility",
            lang=resolved_lang,
            parent=parent_name,
        )
    elif valid_logs > -2.0:
        hypo_txt = get_text(
            "hypothesis_high_solubility",
            lang=resolved_lang,
            parent=parent_name,
            ceiling=theor_sat_mm,
        )
    else:
        hypo_txt = get_text(
            "hypothesis_esol_capped",
            lang=resolved_lang,
            parent=parent_name,
            ceiling=hard_ceil_mm,
        )

    full_txt = f"{anchor_txt} {motif_txt} {hypo_txt}"
    return {
        "parent_anchor": anchor_txt,
        "functional_motifs": motif_txt,
        "physical_hypothesis": hypo_txt,
        "full_rationale": full_txt,
    }


__all__ = [
    "COMPATIBILITY_MATRIX",
    "PRIMARY_GROUP_PRIORITY",
    "assess_electrolyte_compatibility",
    "generate_chemoinformatic_rationale",
    "select_primary_group",
]
