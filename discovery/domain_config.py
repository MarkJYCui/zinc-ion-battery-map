"""
Domain Configuration & Declarative Extraction Specification for Zinc-Ion Battery Additives.
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Inspired by LeMat-Synth:
Portions of this code are adapted from LeMat-Synth:
Apache License, Version 2.0
Copyright (c) LeMaterial Team
(See third_party_licenses/LeMat-Synth-LICENSE.txt)

Provides declarative domain specifications, structured extraction prompts,
unit normalization, and Pydantic validation rules for electrolyte additives.
"""

from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from models import Concentration, ExtractedAdditive, ZincIonBatteryContext


@dataclass
class ZIBDomainConfig:
    """
    Declarative domain configuration for electrolyte additive extraction in aqueous ZIBs.
    Encapsulates extraction prompt instructions, canonical vocabulary, unit standards,
    and Pydantic validation heuristics.
    """

    domain_name: str = "aqueous_zinc_ion_battery_electrolyte_additives"

    # Supported concentration units in order of standard representation
    supported_units: List[str] = field(default_factory=lambda: [
        "mM", "M", "µM", "nM", "wt%", "vol%", "mol%", "ppm", "mg/mL", "g/L", "mol/L", "mmol/L"
    ])

    # Canonical baseline salts evaluated in MAP SDL
    canonical_salts: List[str] = field(default_factory=lambda: [
        "ZnSO4", "Zn(OTf)2", "Zn(ClO4)2", "Zn(TFSI)2", "ZnCl2", "Zn(CH3COO)2"
    ])

    # Standard electrochemical mechanisms in ZIB literature
    standard_mechanisms: List[str] = field(default_factory=lambda: [
        "Zn²⁺ solvation sheath modulation",
        "HER suppression",
        "Dynamic electrostatic shielding",
        "In situ alloy interphase",
        "Interfacial adsorption",
        "Preferred (002) texture deposition",
        "Water hydrogen-bonding disruption",
        "Dendrite suppression",
    ])

    # Core LLM System & User prompt instructions (Zero-Fabrication Mandate)
    extraction_instructions: str = (
        "You are an expert materials science AI assisting an autonomous Self-Driving Laboratory (SDL).\n"
        "Analyze the provided text from an academic research manuscript regarding aqueous zinc-ion batteries (ZIBs).\n"
        "Extract electrolyte additives investigated in the study into the requested structured JSON schema.\n\n"
        "CRITICAL RULES:\n"
        "1. Identify the primary electrolyte additive tested (clean chemical name and SMILES if identifiable; set 'smiles': null for nanomaterials/polymers).\n"
        "2. Extract the precise optimal concentration found by the authors (e.g. 5 mM, 10 mM, 0.1 mol L-1, 2 wt%). "
        "ZERO FABRICATION FOR CONCENTRATION: If the manuscript does not explicitly state an optimal additive concentration, "
        "set 'optimal_concentration': null and 'concentration_range_tested': []. Do NOT guess or assume 10 mM or 15 mM.\n"
        "3. List all concentration ranges investigated in the experiments.\n"
        "4. Identify the baseline electrolyte salt and concentration (e.g. 2 M ZnSO4, 1 M Zn(OTf)2, 3 M Zn(OTf)2) and solvent (typically H2O). "
        "ZERO FABRICATION FOR BASELINE SALT: If no baseline zinc salt is explicitly mentioned in the manuscript text, "
        "set 'baseline_electrolyte': 'Unspecified / Not reported'. Do NOT guess or assume 2 M ZnSO4 when none is reported.\n"
        "5. Extract key electrochemical mechanisms (Zn²⁺ solvation sheath modulation, HER suppression, electrostatic shielding, etc.).\n"
        "6. ZERO FABRICATION RULE: If NO electrolyte additive is tested in the text (e.g. paper focuses on "
        "cathode synthesis, separator coatings, or pure zinc foil metallurgy without liquid additives), "
        "return an empty additives list: {\"additives\": [], \"summary\": \"No electrolyte additives investigated in this manuscript.\"}. "
        "Do NOT hallucinate or guess additives."
    )

    def normalize_unit(self, raw_unit: str) -> str:
        """
        Normalize raw unit string to standard abbreviation while preserving
        case-sensitive distinctions between molar ('M') vs molal ('m'),
        millimolar ('mM') vs millimeter ('mm'), micromolar ('µM') vs micrometer ('µm'),
        and nanomolar ('nM') vs nanometer ('nm').
        """
        if not raw_unit or not str(raw_unit).strip():
            return "mM"

        u_case = (
            str(raw_unit)
            .strip()
            .replace("⁻¹", "-1")
            .replace("⁻³", "-3")
            .replace("³", "3")
            .replace("¹", "1")
            .replace("·", " ")
            .replace("⋅", " ")
            .replace("•", " ")
            .replace("−", "-")
            .replace("–", "-")
            .replace("—", "-")
        )
        u_case = " ".join(u_case.split())
        u_lower = u_case.lower()

        # Case-sensitive length/molal units must NEVER be coerced into molarity
        if u_case == "mm":
            return "mm"
        if u_case == "m":
            return "m"
        if u_case in ("um", "µm", "μm"):
            return u_case
        if u_case == "nm":
            return "nm"

        if u_case == "mM" or u_lower in (
            "millimolar", "mmolar", "mmol/l", "mmol l-1", "mmol dm-3", "mmol/dm3"
        ):
            return "mM"
        if u_case == "M" or u_lower in (
            "molar", "mol/l", "mol l-1", "mol dm-3", "mol/dm3"
        ):
            return "M"
        if u_lower in ("molal", "mol/kg", "mol kg-1"):
            return "mol/kg"
        if u_case in ("uM", "µM", "μM") or u_lower in (
            "micromolar", "umol/l", "µmol/l", "μmol/l", "umol l-1", "µmol l-1", "μmol l-1"
        ):
            return "µM"
        if u_case == "nM" or u_lower in (
            "nanomolar", "nmol/l", "nmol l-1", "nmol dm-3", "nmol/dm3"
        ):
            return "nM"
        if u_lower in ("wt%", "wt %", "wt.%", "weight%", "weight %", "w/w%", "w/w"):
            return "wt%"
        if u_lower in ("vol%", "vol %", "vol.%", "volume%", "volume %", "v/v%", "v/v"):
            return "vol%"
        if u_lower in ("mol%", "mol %", "mol.%"):
            return "mol%"
        if u_lower == "ppm":
            return "ppm"
        if u_lower in ("mg/ml", "mg ml-1"):
            return "mg/mL"
        if u_lower in ("g/l", "g l-1", "g dm-3", "g/dm3"):
            return "g/L"
        if u_lower in ("mg/l", "mg l-1", "mg dm-3", "mg/dm3"):
            return "mg/L"
        if u_lower in ("ug/ml", "µg/ml", "μg/ml", "ug ml-1", "µg ml-1", "μg ml-1"):
            return "µg/mL"
        return str(raw_unit).strip()

    def normalize_salt(self, raw_salt: str) -> str:
        """
        Normalize a raw baseline electrolyte string into canonical ZIB salt notation,
        preserving any explicitly reported molarity/molality without fabricating a
        default concentration (e.g., never turning 'zinc sulfate' or '1 M ZnSO4' into '2 M ZnSO4').
        """
        if not raw_salt or not str(raw_salt).strip():
            return "Unspecified / Not reported"
        raw_str = str(raw_salt).strip()
        raw_low = raw_str.lower()
        if "unspecified" in raw_low or "not reported" in raw_low:
            return "Unspecified / Not reported"

        sub_map = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻−–—", "01234567890123456789+----")
        s_ascii = raw_str.translate(sub_map)

        # Extract optional concentration + case-sensitive unit BEFORE uppercasing salt body
        conc_prefix = ""
        salt_body = s_ascii
        m_conc = re.search(
            r'(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\s*(mM|M|m|mol\s*/\s*L|mol\s*L-1|mol\s*/\s*kg|mol\s*kg-1)\b',
            s_ascii,
        )
        if m_conc:
            num_str = f"{float(m_conc.group(1)):g}"
            u_raw = re.sub(r'\s+', ' ', m_conc.group(2)).strip()
            u_norm = self.normalize_unit(u_raw)
            conc_prefix = f"{num_str} {u_norm}"
            salt_body = (s_ascii[:m_conc.start()] + " " + s_ascii[m_conc.end():]).strip()

        b_upper = salt_body.upper()
        b_compact = re.sub(r'[\s_\-\(\)\[\]/\\.,;:\"\'#]', '', b_upper)

        canon_salt: Optional[str] = None
        if "ZNSO4" in b_compact or "SULFATE" in b_upper or "SULPHATE" in b_upper:
            canon_salt = "ZnSO4"
        elif (
            "ZNOTF2" in b_compact
            or "ZNCF3SO32" in b_compact
            or "CF3SO3" in b_compact
            or "TRIFLATE" in b_upper
            or "TRIFLUOROMETHANESULFONATE" in b_upper
            or "OTF" in b_upper
        ):
            canon_salt = "Zn(OTf)2"
        elif "ZNCLO42" in b_compact or "PERCHLORATE" in b_upper:
            canon_salt = "Zn(ClO4)2"
        elif (
            "ZNTFSI2" in b_compact
            or "BIS(TRIFLUOROMETHANESULFONYL)IMIDE" in b_upper
            or "TFSI" in b_upper
        ):
            canon_salt = "Zn(TFSI)2"
        elif "ZNCL2" in b_compact or "CHLORIDE" in b_upper:
            canon_salt = "ZnCl2"
        elif (
            "ZNCH3COO2" in b_compact
            or "ZNCH3CO22" in b_compact
            or "ZNOAC2" in b_compact
            or "ZNAC2" in b_compact
            or "ACETATE" in b_upper
        ):
            canon_salt = "Zn(CH3COO)2"

        if canon_salt is not None:
            return f"{conc_prefix} {canon_salt}".strip() if conc_prefix else canon_salt
        return raw_str

    def get_extraction_prompt(self, manuscript_text: str = "") -> str:
        """Build the complete structured extraction prompt with Zero-Fabrication Mandate."""
        text_section = f"\n\nMANUSCRIPT TEXT TO ANALYZE:\n{manuscript_text}\n" if manuscript_text else ""
        return (
            f"{self.extraction_instructions}\n\n"
            f"Zinc-Ion Battery Domain Extraction Schema: optimal_concentration in {self.supported_units}\n"
            f"Zero-Fabrication Mandate: Never hallucinate additives.\n"
            f"{text_section}"
        )

    def normalize_concentration(
        self,
        raw_value: Any,
        raw_unit: Optional[str],
        raw_text: Optional[str] = None,
    ) -> Optional[Concentration]:
        """Normalize raw numerical concentration and unit string."""
        if raw_value is None or isinstance(raw_value, bool):
            return None
        try:
            val = float(raw_value)
        except (ValueError, TypeError):
            return None
        if not math.isfinite(val) or val < 0.0:
            return None

        norm_unit = self.normalize_unit(raw_unit or "mM")

        return Concentration(
            value=val,
            unit=norm_unit,
            raw_text=raw_text or f"{val:g} {norm_unit}",
        )

    def validate_additive(self, additive: ExtractedAdditive) -> Tuple[bool, List[str]]:
        """
        Validate an extracted additive against physical domain constraints.
        Returns (is_valid, validation_errors).
        """
        errors = []
        if not additive.name or not additive.name.strip():
            errors.append("Additive name is empty.")
        if additive.optimal_concentration is not None and additive.optimal_concentration.value is not None:
            if additive.optimal_concentration.value < 0:
                errors.append(
                    f"Optimal concentration cannot be negative: {additive.optimal_concentration.value}"
                )
        if additive.battery_context and additive.battery_context.electrolyte_pH is not None:
            if not (0.0 <= additive.battery_context.electrolyte_pH <= 14.0):
                errors.append(
                    f"Electrolyte pH out of physical range (0-14): {additive.battery_context.electrolyte_pH}"
                )

        return (len(errors) == 0, errors)

    @property
    def supported_concentration_units(self) -> List[str]:
        """Alias for supported_units for compatibility."""
        return self.supported_units


DEFAULT_ZIB_DOMAIN_CONFIG = ZIBDomainConfig()
