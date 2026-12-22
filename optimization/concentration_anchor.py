"""
Electrolyte-Aware Concentration Anchoring Engine for Zinc-Ion Batteries (ZIB).
Module 2: Autonomous Design of Experiments (DoE) & Robotic Dispensing.

Dynamically shifts additive anchor concentrations, establishes realistic exploration
windows, and enforces aqueous solubility ceilings (Delaney ESOL) when transferring
literature-reported additives to alternative electrolyte chemistries.
"""

import logging
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import Descriptors

from discovery.formula_utils import parse_and_convert_concentration
from discovery.similarity import (
    calculate_delaney_esol,
    detect_functional_groups,
    is_esol_applicable,
)
from models import (
    CandidateMolecule,
    ConcentrationAnchor,
    ExtractedAdditive,
    ExtractionResult,
)

logger = logging.getLogger(__name__)

# Maximum physical aqueous solubility bound matching Delaney ESOL domain (pure water ~55.5 M -> log10 ~ 1.744)
_ESOL_MIN_LOGS = -10.0
_ESOL_MAX_LOGS = 1.74

CANONICAL_ELECTROLYTE_PROFILES: Dict[str, Dict[str, Any]] = {
    'ZnSO4': {
        'salt_name': 'ZnSO4',
        'display_name': 'Zinc Sulfate (Standard Baseline)',
        'default_molarity': 2.0,
        'molarity_range': [1.0, 3.0],
        'default_stock_molarity': 3.5,
        'anion_type': 'sulfate',
        'description': 'Conventional baseline chemistry; prone to basic zinc sulfate (BZS) byproduct passivation.',
    },
    'Zn(OTf)2': {
        'salt_name': 'Zn(OTf)2',
        'display_name': 'Zinc Trifluoromethanesulfonate / Triflate',
        'default_molarity': 1.0,
        'molarity_range': [0.5, 2.5],
        'default_stock_molarity': 3.0,
        'anion_type': 'triflate',
        'description': 'Fluorinated interphase chemistry; bulky OTf⁻ anions decompose to form ZnF₂-rich protective SEI.',
    },
    'Zn(ClO4)2': {
        'salt_name': 'Zn(ClO4)2',
        'display_name': 'Zinc Perchlorate',
        'default_molarity': 2.0,
        'molarity_range': [1.0, 3.5],
        'default_stock_molarity': 4.0,
        'anion_type': 'perchlorate',
        'description': 'Weakly coordinating anion enabling ultrafast Zn²⁺ desolvation kinetics and high rate capability.',
    },
    'Zn(TFSI)2': {
        'salt_name': 'Zn(TFSI)2',
        'display_name': 'Zinc Bis(trifluoromethanesulfonyl)imide (WiSE)',
        'default_molarity': 4.0,
        'molarity_range': [2.0, 7.5],
        'default_stock_molarity': 8.0,
        'anion_type': 'tfsi',
        'description': 'Water-in-salt / high-concentration fluorinated electrolyte; wide electrochemical stability window.',
    },
    'ZnCl2': {
        'salt_name': 'ZnCl2',
        'display_name': 'Zinc Chloride (Concentrated / Complexation)',
        'default_molarity': 5.0,
        'molarity_range': [2.0, 10.0],
        'default_stock_molarity': 12.0,
        'anion_type': 'chloride',
        'description': 'High ionic strength, chlorozinc complexation ([ZnCl₄]²⁻); prone to EDL compaction and high viscosity.',
    },
    'Zn(CH3COO)2': {
        'salt_name': 'Zn(CH3COO)2',
        'display_name': 'Zinc Acetate (Buffer)',
        'default_molarity': 1.0,
        'molarity_range': [0.5, 1.8],
        'default_stock_molarity': 2.0,
        'anion_type': 'acetate',
        'description': 'Mild pH-buffered electrolyte (~5-6); suppresses HER while maintaining stable complexation equilibrium (<= 1.8 M keeps room-temperature 2.0 M stock feasible).',
    },
}

DEMAND_RATIOS: Dict[str, float] = {
    'ZnSO4': 1.0,
    'Zn(OTf)2': 0.7,
    'Zn(ClO4)2': 0.9,
    'Zn(TFSI)2': 0.6,
    'ZnCl2': 1.2,
    'Zn(CH3COO)2': 0.9,
}

ELECTROLYTE_SCALING_RULES: Dict[str, Dict[str, Any]] = {
    'polyol': {
        'Zn(OTf)2': {
            'factor': 0.7,
            'rationale': (
                'Synergistic OTf⁻ solvation participation: Bulky triflate anions reconstruct the inner Zn²⁺ '
                'solvation sheath and promote in situ ZnF₂ interphase formation, reducing the required polyol additive dosage by ~30%.'
            ),
        },
        'Zn(TFSI)2': {
            'trace_factor': 0.6,
            'cosolvent_factor': 0.8,
            'rationale_trace': (
                'Water-in-salt (WiSE) Zn(TFSI)₂ regime: Free water activity is severely constrained (~1.8 H₂O:Zn²⁺), '
                'drastically decreasing the quantity of bulk water molecules needing additive solvation coordination.'
            ),
            'rationale_cosolvent': (
                'Co-solvent WiSE regime: Formulates hybrid organic-aqueous solvate; moderate concentration '
                'reduction to maintain broad electrochemical stability window.'
            ),
        },
        'ZnCl2': {
            'factor': 1.2,
            'rationale': (
                'Rich chlorozinc complex anions ([ZnCl₄]²⁻) increase solution viscosity; moderate polyol dosage '
                'elevation promotes uniform fluidic transport and suppresses dendritic growth.'
            ),
        },
        'Zn(ClO4)2': {
            'factor': 0.9,
            'rationale': (
                'Weakly coordinating perchlorate anions induce ultra-fast desolvation kinetics; polyol regulates '
                'water activity without impeding charge-transfer dynamics.'
            ),
        },
        'Zn(CH3COO)2': {
            'factor': 0.9,
            'rationale': (
                'Acetate buffer stabilizes electrolyte pH (~5–6); polyol coordinates residual free water while '
                'respecting buffer equilibrium.'
            ),
        },
    },
    'quaternary_ammonium': {
        'ZnCl2': {
            'factor': 1.75,
            'rationale': (
                'High ionic strength in concentrated ZnCl₂ (5.0 M) drastically compacts the electrical double '
                'layer (EDL). A 1.75x multiplier is applied to maintain effective dynamic electrostatic shielding against dendrites.'
            ),
        },
        'Zn(TFSI)2': {
            'factor': 0.5,
            'rationale': (
                'Precipitation risk alert: Bulky organic quaternary ammonium cations readily form insoluble '
                'hydrophobic [NR₄][TFSI] ion pairs with fluorinated TFSI⁻ anions; applying conservative 0.5x dosage '
                'and requiring experimental solubility verification (Delaney ESOL does not model ionic salts).'
            ),
        },
        'Zn(OTf)2': {
            'factor': 0.85,
            'rationale': (
                'Synergistic electrostatic shielding and OTf⁻ decomposition to form a robust organic-fluoride hybrid protective layer.'
            ),
        },
        'Zn(ClO4)2': {
            'factor': 1.0,
            'rationale': 'Dynamic electrostatic shielding balances non-coordinating perchlorate rapid tip growth.',
        },
        'Zn(CH3COO)2': {
            'factor': 1.0,
            'rationale': 'Electrostatic shielding functions stably within acetate buffer matrix.',
        },
    },
    'thiocarbonyl': {
        'ZnCl2': {
            'factor': 1.5,
            'rationale': (
                'Competitive adsorption compensation: High nucleophilic Cl⁻ anion concentration competitively '
                'adsorbs on Zn (002) facets. A 1.5x additive multiplier is required to maintain preferential thiocarbonyl surface anchoring.'
            ),
        },
        'Zn(OTf)2': {
            'factor': 0.8,
            'rationale': (
                'Dual interfacial protection: Thiocarbonyl sulfur adsorption directs planar (002) plating while '
                'OTf⁻ reduction generates a thin fluorinated interphase.'
            ),
        },
        'Zn(TFSI)2': {
            'factor': 0.7,
            'rationale': 'Interfacial leveling in fluorinated WiSE; lower free water allows reduced dosage.',
        },
        'Zn(ClO4)2': {
            'factor': 1.0,
            'rationale': 'Thiocarbonyl moderates rapid deposition flux induced by non-coordinating ClO₄⁻ anions.',
        },
        'Zn(CH3COO)2': {
            'factor': 1.0,
            'rationale': 'Thiocarbonyl operates harmoniously with acetate buffer without altering surface coordination.',
        },
    },
    'amide_urea': {
        'ZnCl2': {
            'factor': 1.2,
            'rationale': (
                'Intercalates into chlorozinc speciation network; forms deep eutectic solvates that reduce viscosity '
                'and eliminate dendrite initiation.'
            ),
        },
        'Zn(TFSI)2': {
            'factor': 0.75,
            'rationale': (
                'Deep eutectic coordination with TFSI⁻ further suppresses free water activity, widening the cathodic '
                'electrochemical stability window.'
            ),
        },
        'Zn(OTf)2': {
            'factor': 0.85,
            'rationale': 'Amide carbonyl coordination works synergistically with OTf⁻ decomposition into a dense hybrid SEI.',
        },
        'Zn(ClO4)2': {
            'factor': 0.9,
            'rationale': 'Carbonyl dipole regulates electric field and coordinates Zn²⁺, balancing perchlorate fast desolvation.',
        },
        'Zn(CH3COO)2': {
            'factor': 1.0,
            'rationale': 'Amide co-exists stably with acetate buffer equilibrium.',
        },
    },
    'sulfoxide': {
        'ZnCl2': {
            'factor': 1.2,
            'rationale': 'Sulfoxide coordinates Zn²⁺ in chlorozinc network to reduce viscosity.',
        },
        'Zn(OTf)2': {
            'factor': 0.8,
            'rationale': 'Sulfoxide modifies solvation sheath synergistically with OTf⁻ anions.',
        },
        'Zn(TFSI)2': {
            'factor': 0.7,
            'rationale': 'Sulfoxide binds residual free water in WiSE electrolyte.',
        },
        'Zn(ClO4)2': {
            'factor': 1.0,
            'rationale': 'Standard solvation coordination alongside ClO₄⁻.',
        },
        'Zn(CH3COO)2': {
            'factor': 1.0,
            'rationale': 'Functions stably with acetate buffer.',
        },
    },
}

# Explicit Zn salt patterns (highest precedence; earliest match wins across mixed strings)
_EXPLICIT_ZN_SALT_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ('ZnSO4', re.compile(r'\bzn\s*so4\b|\bzinc\s+sulfate\b', re.IGNORECASE)),
    (
        'Zn(OTf)2',
        re.compile(
            r'\bzn\s*\(\s*(?:otf|cf3so3)\s*\)\s*2\b|\bzinc\s+(?:trifluoromethanesulfonate|triflate)\b',
            re.IGNORECASE,
        ),
    ),
    ('Zn(ClO4)2', re.compile(r'\bzn\s*\(\s*clo4\s*\)\s*2\b|\bzinc\s+perchlorate\b', re.IGNORECASE)),
    (
        'Zn(TFSI)2',
        re.compile(
            r'\bzn\s*\(\s*tfsi\s*\)\s*2\b|\bzinc\s+bis\s*\(\s*trifluoromethanesulfonyl\s*\)\s*imide\b',
            re.IGNORECASE,
        ),
    ),
    ('ZnCl2', re.compile(r'\bzn\s*cl2\b|\bzinc\s+chloride\b', re.IGNORECASE)),
    (
        'Zn(CH3COO)2',
        re.compile(
            r'\bzn\s*\(\s*(?:ch3coo|ch3co2|oac|ac)\s*\)\s*2\b|\bzinc\s+acetate\b',
            re.IGNORECASE,
        ),
    ),
]

# Fallback anion/generic patterns when 'Zn'/'Zinc' prefix is omitted
_GENERIC_SALT_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ('ZnSO4', re.compile(r'\bsulfate\b', re.IGNORECASE)),
    ('Zn(OTf)2', re.compile(r'\b(?:trifluoromethanesulfonate|triflate|cf3so3|otf)\b', re.IGNORECASE)),
    ('Zn(ClO4)2', re.compile(r'\b(?:perchlorate|clo4)\b', re.IGNORECASE)),
    (
        'Zn(TFSI)2',
        re.compile(r'\b(?:bis\s*\(\s*trifluoromethanesulfonyl\s*\)\s*imide|tfsi)\b', re.IGNORECASE),
    ),
    ('ZnCl2', re.compile(r'\bchloride\b', re.IGNORECASE)),
    ('Zn(CH3COO)2', re.compile(r'\b(?:acetate|ch3coo|ch3co2|oac)\b', re.IGNORECASE)),
]

# Case-sensitive molarity regex: matches uppercase 'M' or explicit 'molar'/'mol/L'/'mol dm-3',
# NEVER misparsing lowercase molality 'm' (e.g. '30 m ZnCl2' or '20 m LiTFSI').
_MOLARITY_RE = re.compile(
    r'(?<!\d)(\d+(?:\.\d+)?)\s*(?:M(?![A-Za-z])|[mM]olar\b|[mM]ol\s*(?:/|\s+)\s*(?:[lL]|dm\s*3|dm-3|[lL]-1)\b)'
)
_CLAUSE_SPLIT_RE = re.compile(r'\s*(?:\+|;|,|\bvs\.?\b)\s*', re.IGNORECASE)


def parse_salt_string(electrolyte_str: str) -> Tuple[str, float]:
    """Parse an electrolyte string into canonical zinc salt key and molarity (M).

    - Recognizes all 6 canonical ZIB salts and common aliases (`CF3SO3`, `bis(trifluoromethanesulfonyl)imide`,
      `Ac`, `OAc`, `CH3CO2`, Unicode subscripts).
    - Prefers explicit zinc salts by earliest occurrence (handling `'2 M Zn(OTf)2 vs ZnSO4'` and
      mixed WiSE `'20 m LiTFSI + 1 M Zn(TFSI)2'`).
    - Distinguishes case-sensitive molarity (`M`, `molar`, `mol/L`) from molality (`m`), falling back to
      the canonical salt default molarity when only molality or no molarity is reported.
    """
    if not electrolyte_str or not isinstance(electrolyte_str, str):
        return ('ZnSO4', 2.0)

    sub_map = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁺⁻·", "0123456789+- ")
    s_norm = electrolyte_str.strip().translate(sub_map)
    if not s_norm:
        return ('ZnSO4', 2.0)

    def _find_earliest(patterns: List[Tuple[str, re.Pattern]]) -> Tuple[Optional[str], Optional[re.Match]]:
        best_salt: Optional[str] = None
        best_match: Optional[re.Match] = None
        for salt_key, pat in patterns:
            m = pat.search(s_norm)
            if m is not None and (best_match is None or m.start() < best_match.start()):
                best_salt = salt_key
                best_match = m
        return best_salt, best_match

    salt, salt_match = _find_earliest(_EXPLICIT_ZN_SALT_PATTERNS)
    if salt is None:
        salt, salt_match = _find_earliest(_GENERIC_SALT_PATTERNS)
    if salt is None:
        salt = 'ZnSO4'

    molarity: Optional[float] = None

    # First search inside the specific clause containing the matched Zn salt (avoids grabbing LiTFSI conc in mixtures)
    if salt_match is not None:
        clauses = list(_CLAUSE_SPLIT_RE.split(s_norm))
        # Find exact clause slice overlapping salt_match.start()
        cursor = 0
        target_clause = s_norm
        rel_salt_pos = salt_match.start()
        for sep_m in _CLAUSE_SPLIT_RE.finditer(s_norm):
            if cursor <= salt_match.start() < sep_m.start():
                target_clause = s_norm[cursor : sep_m.start()]
                rel_salt_pos = salt_match.start() - cursor
                break
            cursor = sep_m.end()
        else:
            target_clause = s_norm[cursor:]
            rel_salt_pos = max(0, salt_match.start() - cursor)

        clause_matches = list(_MOLARITY_RE.finditer(target_clause))
        if clause_matches:
            # Prefer the closest molarity immediately preceding the salt token in the same clause
            preceding = [m for m in clause_matches if m.end() <= rel_salt_pos]
            chosen = preceding[-1] if preceding else clause_matches[0]
            val = float(chosen.group(1))
            if math.isfinite(val) and val > 0.0:
                molarity = val
        elif len(clauses) == 1:
            # Single-clause fallback
            m_any = _MOLARITY_RE.search(s_norm)
            if m_any is not None:
                val = float(m_any.group(1))
                if math.isfinite(val) and val > 0.0:
                    molarity = val
    else:
        m_any = _MOLARITY_RE.search(s_norm)
        if m_any is not None:
            val = float(m_any.group(1))
            if math.isfinite(val) and val > 0.0:
                molarity = val

    if molarity is None:
        molarity = float(CANONICAL_ELECTROLYTE_PROFILES[salt]['default_molarity'])

    return (salt, molarity)


def resolve_concentration_to_mM(
    value: Any,
    unit: Optional[str] = None,
    *,
    smiles: Optional[str] = None,
    mw: Optional[float] = None,
    raw_text: Optional[str] = None,
    fallback_conc_mM: float = 10.0,
) -> Tuple[float, float, str, bool, Optional[str]]:
    """Convert a reported additive concentration into mM using MW-aware conversion.

    Never silently relabels unconvertible non-molar units (`wt%`, `vol%`, molal `m`, `mg/mL` without MW)
    as `mM`: returns the original value & unit for honest provenance reporting alongside an explicit
    warning and safe fallback `conc_mM`.

    Returns:
        `(conc_mM, published_value, published_unit, is_molar_converted, warning_msg)`
    """
    valid_mw: Optional[float] = None
    if mw is not None and not isinstance(mw, bool):
        try:
            mw_f = float(mw)
            if math.isfinite(mw_f) and mw_f > 0.0:
                valid_mw = mw_f
        except (ValueError, TypeError):
            valid_mw = None

    if valid_mw is None and smiles:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None and mol.GetNumAtoms() > 0:
                mw_calc = float(Descriptors.MolWt(mol))
                if math.isfinite(mw_calc) and mw_calc > 0.0:
                    valid_mw = mw_calc
        except Exception:
            valid_mw = None

    conv_val, conv_unit, is_molar = parse_and_convert_concentration(
        value=value,
        unit=unit,
        mw=valid_mw,
        raw_text=raw_text,
    )

    if conv_val is None:
        return (float(fallback_conc_mM), float(fallback_conc_mM), "mM", False, None)

    if is_molar:
        if conv_val > 0.0:
            return (float(conv_val), float(conv_val), "mM", True, None)
        warn = (
            f"Reported concentration is 0 mM; falling back to {fallback_conc_mM:g} mM "
            f"anchor baseline to construct a positive exploration window."
        )
        return (float(fallback_conc_mM), 0.0, "mM", False, warn)

    # Unconvertible non-molar unit (e.g., wt%, vol%, mol%, molal m, mg/mL without MW)
    warn = (
        f"Unconvertible concentration unit '{conv_unit}' (reported: {conv_val:g} {conv_unit}) "
        f"cannot be converted to molarity (mM) without solution density/MW; "
        f"using {fallback_conc_mM:g} mM fallback anchor instead of mislabeling '{conv_unit}' as mM."
    )
    logger.warning(warn)
    return (float(fallback_conc_mM), float(conv_val), conv_unit, False, warn)


identify_functional_groups = detect_functional_groups


def _round_solubility(val_mM: float) -> float:
    """Round positive solubility values without collapsing ultra-low solubilities to 0.0 mM."""
    if val_mM < 0.01:
        return round(val_mM, 6)
    return round(val_mM, 3)


class ConcentrationAnchorEngine:
    """Dynamically calculates concentration anchors for alternative electrolyte chemistries."""

    def __init__(self):
        self.profiles = CANONICAL_ELECTROLYTE_PROFILES
        self.scaling_rules = ELECTROLYTE_SCALING_RULES

    def get_canonical_profiles(self) -> Dict[str, Any]:
        """Return canonical electrolyte profiles dictionary."""
        return self.profiles

    def calculate_anchor(
        self,
        additive_name: str,
        published_conc_mM: float,
        parent_electrolyte: str = "2 M ZnSO4",
        target_electrolyte: str = "1 M Zn(OTf)2",
        smiles: Optional[str] = None,
        ratio_min: float = 0.2,
        ratio_max: float = 3.0,
        esol_logs_override: Optional[float] = None,
        is_baseline_unspecified: bool = False,
        reported_in_file: bool = True,
        published_unit: str = "mM",
        published_concentration_raw: Optional[float] = None,
        unit_conversion_warning: Optional[str] = None,
    ) -> ConcentrationAnchor:
        """Calculate electrolyte-adjusted concentration anchor and exploration bounds."""
        if (
            isinstance(published_conc_mM, bool)
            or not isinstance(published_conc_mM, (int, float))
            or not math.isfinite(float(published_conc_mM))
            or float(published_conc_mM) <= 0.0
        ):
            raise ValueError(
                f"published_conc_mM must be a finite positive number, got {published_conc_mM!r}"
            )
        if (
            isinstance(ratio_min, bool)
            or isinstance(ratio_max, bool)
            or not math.isfinite(float(ratio_min))
            or not math.isfinite(float(ratio_max))
            or float(ratio_min) < 0.0
            or float(ratio_max) <= 0.0
            or float(ratio_min) >= float(ratio_max)
        ):
            raise ValueError(
                f"Invalid exploration ratios: require 0 <= ratio_min < ratio_max (got {ratio_min!r}, {ratio_max!r})"
            )
        if esol_logs_override is not None:
            if isinstance(esol_logs_override, bool) or not math.isfinite(float(esol_logs_override)):
                raise ValueError(f"esol_logs_override must be finite, got {esol_logs_override!r}")

        published_conc_mM = float(published_conc_mM)
        ratio_min = float(ratio_min)
        ratio_max = float(ratio_max)

        parent_salt, parent_molarity = parse_salt_string(parent_electrolyte)
        target_salt, target_molarity = parse_salt_string(target_electrolyte)

        mol = None
        if smiles and isinstance(smiles, str) and smiles.strip():
            try:
                mol = Chem.MolFromSmiles(smiles.strip())
                if mol is not None and mol.GetNumAtoms() == 0:
                    mol = None
            except Exception as e:
                logger.warning(f"Failed to parse SMILES '{smiles}': {e}")
                mol = None

        functional_groups = identify_functional_groups(mol, name=additive_name)

        # Prioritize strong ionic/interfacial adsorption motifs over generic polyol classification
        primary_fg = 'general'
        for candidate in ('quaternary_ammonium', 'thiocarbonyl', 'amide_urea', 'sulfoxide', 'polyol'):
            if candidate in functional_groups:
                primary_fg = candidate
                break

        def _get_salt_demand(salt: str, conc: float) -> Tuple[float, Optional[str]]:
            if salt == 'ZnSO4':
                return 1.0, None
            if primary_fg in self.scaling_rules and salt in self.scaling_rules[primary_fg]:
                rule = self.scaling_rules[primary_fg][salt]
                if 'factor' in rule:
                    return float(rule['factor']), rule.get('rationale')
                elif primary_fg == 'polyol' and salt == 'Zn(TFSI)2':
                    if conc < 100.0:
                        return float(rule['trace_factor']), rule.get('rationale_trace')
                    else:
                        return float(rule['cosolvent_factor']), rule.get('rationale_cosolvent')
            return DEMAND_RATIOS.get(salt, 1.0), None

        # Extract demand constants (default to 1.0 for standard ZnSO4 baseline)
        parent_demand, _ = _get_salt_demand(parent_salt, published_conc_mM)
        target_demand, r_target = _get_salt_demand(target_salt, published_conc_mM)

        # Calculate relative cross-salt scaling ratio
        relative_ratio = target_demand / parent_demand
        scaling_factor = round(relative_ratio, 4)
        rationale = ''

        if parent_salt == target_salt:
            scaling_factor = 1.0
            if abs(parent_molarity - target_molarity) < 0.1:
                rationale = (
                    f"Target electrolyte matches published parent baseline ({parent_electrolyte}); "
                    f"anchor maintained at 1.0x baseline."
                )
            else:
                rationale = (
                    f"Same-salt molarity shift within {target_salt} ({parent_molarity:g} M -> {target_molarity:g} M): "
                    f"maintaining 1.0x baseline anchor while adapting salt exploration bounds to the target "
                    f"{target_salt} concentration regime."
                )
        elif parent_salt == 'ZnSO4':
            if r_target:
                rationale = r_target
            else:
                rationale = (
                    f"General functional group behavior: Transitioning from {parent_salt} to {target_salt}. "
                    "Anchor centered on literature baseline with standard exploration margins."
                )
        else:
            if target_salt == 'ZnSO4':
                if parent_salt == 'Zn(OTf)2':
                    rationale = (
                        f"Cross-salt transition from Zn(OTf)2 to baseline ZnSO4: Rescaled by {scaling_factor:.3f}x "
                        f"without Zn(OTf)2 co-ion assistance; higher additive concentration required in baseline "
                        f"ZnSO4 to effectively displace active water from the solvation sheath and suppress BZS passivation."
                    )
                elif parent_salt == 'ZnCl2':
                    rationale = (
                        f"Cross-salt transition from ZnCl2 to baseline ZnSO4: Rescaled by {scaling_factor:.3f}x; "
                        f"ZnSO4 lacks the intense competitive Cl- adsorption and severe EDL compaction of concentrated "
                        f"chloride electrolytes, allowing lower additive dosage."
                    )
                elif parent_salt == 'Zn(TFSI)2':
                    rationale = (
                        f"Cross-salt transition from Zn(TFSI)2 to baseline ZnSO4: Rescaled by {scaling_factor:.3f}x; "
                        f"baseline ZnSO4 features abundant free water requiring increased additive solvation participation."
                    )
                else:
                    rationale = (
                        f"Cross-salt transition from {parent_salt} to baseline ZnSO4: Rescaled anchor by {scaling_factor:.3f}x "
                        f"(demand ratio {target_demand:.2f}/{parent_demand:.2f}) to match baseline ZnSO4 solvation demands."
                    )
            else:
                rationale = (
                    f"Cross-salt transition from {parent_salt} to {target_salt}: Relative electrolyte demand ratio "
                    f"({target_demand:.2f} in {target_salt} vs {parent_demand:.2f} in {parent_salt}) scales the anchor "
                    f"concentration by {scaling_factor:.3f}x for {primary_fg} additives."
                )

        shifted_anchor_conc = round(published_conc_mM * scaling_factor, 4)

        solubility_limit_mM: Optional[float] = None
        solubility_ceiling_mM: Optional[float] = None
        is_capped = False

        if mol is not None:
            esol_ok, esol_reason = is_esol_applicable(mol, esol_logs_override)
            if esol_ok:
                logs = esol_logs_override if esol_logs_override is not None else calculate_delaney_esol(mol)
                if logs is not None and math.isfinite(float(logs)):
                    raw_sat = math.pow(10.0, float(logs) + 3.0)
                    solubility_limit_mM = _round_solubility(raw_sat)
                    solubility_ceiling_mM = _round_solubility(0.8 * raw_sat)
            else:
                rationale += (
                    f" Note: Delaney ESOL solubility ceiling is not applicable ({esol_reason}); "
                    f"verify aqueous solubility experimentally."
                )
        elif esol_logs_override is not None and _ESOL_MIN_LOGS < float(esol_logs_override) <= _ESOL_MAX_LOGS:
            raw_sat = math.pow(10.0, float(esol_logs_override) + 3.0)
            solubility_limit_mM = _round_solubility(raw_sat)
            solubility_ceiling_mM = _round_solubility(0.8 * raw_sat)

        raw_max_conc = round(ratio_max * shifted_anchor_conc, 4)

        if solubility_ceiling_mM is not None and (
            raw_max_conc > solubility_ceiling_mM or shifted_anchor_conc > solubility_ceiling_mM
        ):
            is_capped = True
            rationale += (
                f" Exploration upper bound capped at Delaney ESOL 80% saturation solubility ceiling "
                f"({solubility_ceiling_mM:.2f} mM) to avoid precipitation."
            )
            if shifted_anchor_conc > solubility_ceiling_mM:
                shifted_anchor_conc = solubility_ceiling_mM
            max_conc = min(raw_max_conc, solubility_ceiling_mM)
        else:
            max_conc = raw_max_conc

        # Compute min_conc from post-capped anchor & strictly prevent zero-width collapse (min_conc >= max_conc)
        min_conc = round(ratio_min * shifted_anchor_conc, 4)
        if max_conc > 0.0 and min_conc >= max_conc:
            min_conc = round(max_conc * (ratio_min / ratio_max), 4)
            if min_conc >= max_conc:
                min_conc = round(max_conc * 0.5, 6)

        if 'quaternary_ammonium' in functional_groups and target_salt == 'Zn(TFSI)2':
            rationale += (
                " [CRITICAL ALERT: Quaternary ammonium cation paired with Zn(TFSI)2 risks "
                "hydrophobic [NR4][TFSI] ion-pair precipitation.]"
            )

        if unit_conversion_warning:
            rationale += f" [UNIT WARNING: {unit_conversion_warning}]"

        pub_val_record = (
            float(published_concentration_raw)
            if published_concentration_raw is not None
            else published_conc_mM
        )

        return ConcentrationAnchor(
            additive_name=additive_name,
            smiles=smiles,
            published_concentration=pub_val_record,
            published_unit=published_unit,
            parent_electrolyte=parent_electrolyte,
            parent_salt=parent_salt,
            parent_molarity=parent_molarity,
            target_electrolyte=target_electrolyte,
            target_electrolyte_salt=target_salt,
            target_salt_molarity=target_molarity,
            scaling_factor=scaling_factor,
            shifted_anchor_conc=shifted_anchor_conc,
            anchor_unit='mM',
            min_conc=min_conc,
            max_conc=max_conc,
            solubility_limit_mM=solubility_limit_mM,
            solubility_ceiling_mM=solubility_ceiling_mM,
            is_capped_by_solubility=is_capped,
            electrolyte_adjustment_rationale=rationale.strip(),
            functional_groups=functional_groups,
            is_baseline_unspecified=is_baseline_unspecified,
            reported_in_file=reported_in_file,
            unit_conversion_warning=unit_conversion_warning,
        )

    def anchor_from_extracted_additive(
        self,
        additive: ExtractedAdditive,
        target_electrolyte: str = "1 M Zn(OTf)2",
        fallback_conc_mM: float = 10.0,
        ratio_min: float = 0.2,
        ratio_max: float = 3.0,
    ) -> ConcentrationAnchor:
        """
        Direct Phase 1 -> Phase 2 handoff: calculate ConcentrationAnchor from an ExtractedAdditive.
        Extracts optimal published concentration (with MW-aware unit conversion), baseline electrolyte, and SMILES.
        """
        conc_mM = float(fallback_conc_mM)
        pub_val_raw: Optional[float] = None
        pub_unit = "mM"
        unit_warn: Optional[str] = None
        has_reported_molar_conc = False

        if additive.optimal_concentration and additive.optimal_concentration.value is not None:
            conc_mM, pub_val_raw, pub_unit, is_molar, unit_warn = resolve_concentration_to_mM(
                additive.optimal_concentration.value,
                additive.optimal_concentration.unit,
                smiles=additive.smiles,
                raw_text=additive.optimal_concentration.raw_text,
                fallback_conc_mM=fallback_conc_mM,
            )
            has_reported_molar_conc = is_molar
        elif additive.concentration_range_tested and len(additive.concentration_range_tested) > 0:
            c0 = additive.concentration_range_tested[0]
            if c0.value is not None:
                conc_mM, pub_val_raw, pub_unit, is_molar, unit_warn = resolve_concentration_to_mM(
                    c0.value,
                    c0.unit,
                    smiles=additive.smiles,
                    raw_text=c0.raw_text,
                    fallback_conc_mM=fallback_conc_mM,
                )
                has_reported_molar_conc = is_molar

        parent_electrolyte = "2 M ZnSO4"
        has_reported_salt = False
        if additive.battery_context and additive.battery_context.baseline_electrolyte:
            raw_salt = additive.battery_context.baseline_electrolyte
            if raw_salt and "unspecified" not in str(raw_salt).lower() and "not reported" not in str(raw_salt).lower():
                parent_electrolyte = raw_salt
                has_reported_salt = True

        is_unspec = not (has_reported_molar_conc and has_reported_salt)

        return self.calculate_anchor(
            additive_name=additive.name,
            published_conc_mM=conc_mM,
            parent_electrolyte=parent_electrolyte,
            target_electrolyte=target_electrolyte,
            smiles=additive.smiles,
            ratio_min=ratio_min,
            ratio_max=ratio_max,
            is_baseline_unspecified=is_unspec,
            reported_in_file=not is_unspec,
            published_unit=pub_unit,
            published_concentration_raw=pub_val_raw,
            unit_conversion_warning=unit_warn,
        )

    def anchor_from_candidate_molecule(
        self,
        candidate: CandidateMolecule,
        target_electrolyte: str = "1 M Zn(OTf)2",
        parent_conc_mM: Optional[float] = None,
        parent_electrolyte: Optional[str] = None,
        ratio_min: float = 0.2,
        ratio_max: float = 3.0,
        fallback_conc_mM: float = 10.0,
    ) -> ConcentrationAnchor:
        """
        Direct Phase 1 -> Phase 2 handoff: calculate ConcentrationAnchor for a CandidateMolecule.
        Uses candidate.reported_concentration (with MW-aware unit conversion) when present, falling
        back to parent_conc_mM (or fallback_conc_mM), and passes candidate.logs as esol_logs_override.
        """
        parent_elyte = parent_electrolyte or candidate.parent_baseline_electrolyte or "2 M ZnSO4"
        effective_fallback = float(parent_conc_mM) if parent_conc_mM is not None else float(fallback_conc_mM)

        conc_mM = effective_fallback
        pub_val_raw: Optional[float] = None
        pub_unit = "mM"
        unit_warn: Optional[str] = None
        has_reported_molar_conc = False

        if candidate.reported_concentration is not None:
            conc_mM, pub_val_raw, pub_unit, is_molar, unit_warn = resolve_concentration_to_mM(
                candidate.reported_concentration,
                candidate.reported_concentration_unit,
                smiles=candidate.smiles,
                mw=candidate.molecular_weight if candidate.molecular_weight > 0.0 else None,
                fallback_conc_mM=effective_fallback,
            )
            has_reported_molar_conc = is_molar
        elif parent_conc_mM is not None:
            conc_mM = float(parent_conc_mM)

        has_reported_salt = bool(
            candidate.parent_baseline_electrolyte
            and "unspecified" not in str(candidate.parent_baseline_electrolyte).lower()
            and "not reported" not in str(candidate.parent_baseline_electrolyte).lower()
        )
        is_unspec = not (has_reported_molar_conc and has_reported_salt)

        return self.calculate_anchor(
            additive_name=candidate.name,
            published_conc_mM=conc_mM,
            parent_electrolyte=parent_elyte,
            target_electrolyte=target_electrolyte,
            smiles=candidate.smiles,
            ratio_min=ratio_min,
            ratio_max=ratio_max,
            esol_logs_override=candidate.logs,
            is_baseline_unspecified=is_unspec,
            reported_in_file=not is_unspec,
            published_unit=pub_unit,
            published_concentration_raw=pub_val_raw,
            unit_conversion_warning=unit_warn,
        )

    def anchor_from_extraction_result(
        self,
        extraction: ExtractionResult,
        target_electrolyte: str = "1 M Zn(OTf)2",
        additive_index: int = 0,
        candidate_index: Optional[int] = None,
        ratio_min: float = 0.2,
        ratio_max: float = 3.0,
    ) -> ConcentrationAnchor:
        """
        Complete Phase 1 -> Phase 2 handoff: calculate ConcentrationAnchor from an ExtractionResult object.
        If candidate_index is specified, anchors for the AI-discovered candidate molecule, inheriting
        the literature parent additive's published concentration and baseline electrolyte context when
        the candidate does not carry its own reported concentration.
        """
        if not extraction.additives:
            if extraction.candidate_molecules:
                idx = 0 if candidate_index is None else candidate_index
                if idx < 0 or idx >= len(extraction.candidate_molecules):
                    raise IndexError(
                        f"candidate_index {idx} out of range (found {len(extraction.candidate_molecules)} candidates)."
                    )
                return self.anchor_from_candidate_molecule(
                    candidate=extraction.candidate_molecules[idx],
                    target_electrolyte=target_electrolyte,
                    ratio_min=ratio_min,
                    ratio_max=ratio_max,
                )
            raise ValueError("ExtractionResult contains no extracted additives or candidate molecules.")

        if additive_index < 0 or additive_index >= len(extraction.additives):
            raise IndexError(
                f"additive_index {additive_index} out of range (found {len(extraction.additives)} additives)."
            )

        parent_add = extraction.additives[additive_index]
        parent_conc = 10.0
        parent_pub_raw: Optional[float] = None
        parent_pub_unit = "mM"
        parent_unit_warn: Optional[str] = None
        if parent_add.optimal_concentration and parent_add.optimal_concentration.value is not None:
            parent_conc, parent_pub_raw, parent_pub_unit, _, parent_unit_warn = resolve_concentration_to_mM(
                parent_add.optimal_concentration.value,
                parent_add.optimal_concentration.unit,
                smiles=parent_add.smiles,
                raw_text=parent_add.optimal_concentration.raw_text,
                fallback_conc_mM=10.0,
            )

        parent_elyte = (
            parent_add.battery_context.baseline_electrolyte
            if (parent_add.battery_context and parent_add.battery_context.baseline_electrolyte)
            else "2 M ZnSO4"
        )

        if candidate_index is not None:
            if candidate_index < 0 or candidate_index >= len(extraction.candidate_molecules):
                raise IndexError(
                    f"candidate_index {candidate_index} out of range (found {len(extraction.candidate_molecules)} candidates)."
                )
            cand = extraction.candidate_molecules[candidate_index]
            anchor_cand = self.anchor_from_candidate_molecule(
                candidate=cand,
                target_electrolyte=target_electrolyte,
                parent_conc_mM=parent_conc,
                parent_electrolyte=parent_elyte,
                ratio_min=ratio_min,
                ratio_max=ratio_max,
            )
            if cand.reported_concentration is None and parent_unit_warn is not None:
                anchor_cand = anchor_cand.model_copy(
                    update={
                        "published_concentration": parent_pub_raw if parent_pub_raw is not None else anchor_cand.published_concentration,
                        "published_unit": parent_pub_unit,
                        "unit_conversion_warning": parent_unit_warn,
                        "is_baseline_unspecified": True,
                        "reported_in_file": False,
                        "electrolyte_adjustment_rationale": (
                            f"{anchor_cand.electrolyte_adjustment_rationale} [UNIT WARNING: {parent_unit_warn}]"
                        ).strip(),
                    }
                )
            return anchor_cand

        return self.anchor_from_extracted_additive(
            additive=parent_add,
            target_electrolyte=target_electrolyte,
            fallback_conc_mM=parent_conc,
            ratio_min=ratio_min,
            ratio_max=ratio_max,
        )
