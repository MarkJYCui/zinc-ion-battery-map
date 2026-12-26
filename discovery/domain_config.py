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
from typing import Any, List, Optional, Tuple

from discovery.chem.concentration import normalize_unit as _normalize_unit
from discovery.chem.registry import SUPPORTED_SALTS
from discovery.chem.salt_parser import normalize_salt_label as _normalize_salt_label
from models import Concentration, ExtractedAdditive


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
    canonical_salts: List[str] = field(default_factory=lambda: list(SUPPORTED_SALTS))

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
        return _normalize_unit(raw_unit, default="mM")

    def normalize_salt(self, raw_salt: str) -> str:
        """
        Normalize a raw baseline electrolyte string into canonical ZIB salt notation,
        preserving any explicitly reported molarity/molality without fabricating a
        default concentration (e.g., never turning 'zinc sulfate' or '1 M ZnSO4' into '2 M ZnSO4').
        """
        return _normalize_salt_label(raw_salt)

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
