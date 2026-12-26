"""Objective specifications and technique-adaptive presets for Constrained Multi-Objective BO."""

from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from models import OptimizationObservation


class ObjectiveSpec(BaseModel):
    """Specification for a single BO objective and its statistical transform."""

    name: str = Field(description="Canonical metric key (e.g., 'active_lifespan_hours')")
    direction: Literal["maximize", "minimize"] = "maximize"
    transform: Literal["identity", "log10", "neg_log10_inefficiency"] = "identity"
    right_censored_capable: bool = Field(
        default=False,
        description="Enable damped Tobit-EM right-censoring when observation.is_censored is True",
    )
    source_key: Optional[str] = Field(
        default=None,
        description="Optional override key in observation.objectives / extra_metrics (defaults to name)",
    )
    fallback_keys: Tuple[str, ...] = Field(
        default=(),
        description="Fallback keys checked in objectives / extra_metrics if primary key is absent",
    )
    display_name: Optional[str] = None
    unit: str = ""
    ref_value: Optional[float] = Field(
        default=None,
        description="Optional physical reference value (in transformed space) for monotonic HV reporting",
    )

    @property
    def sign(self) -> float:
        """+1.0 for maximization, -1.0 for minimization."""
        return 1.0 if self.direction == "maximize" else -1.0

    @property
    def label(self) -> str:
        return self.display_name or self.name

    def apply_transform(self, value: float) -> float:
        """Map raw physical metric to GP modeling space."""
        v = float(value)
        if self.transform == "log10":
            return math.log10(max(v, 1e-9))
        if self.transform == "neg_log10_inefficiency":
            # Models CE% in -log10(1 - CE/100) space so 99.0%->2.0, 99.9%->3.0, 99.99%->4.0
            frac = min(max(v / 100.0, 0.0), 1.0 - 1e-6)
            return -math.log10(max(1.0 - frac, 1e-6))
        return v

    def extract_raw(self, obs: OptimizationObservation) -> Optional[float]:
        """Extract raw finite physical value for this objective from an OptimizationObservation."""
        keys = [self.source_key or self.name, *self.fallback_keys]
        for k in keys:
            if k in obs.objectives and obs.objectives[k] is not None:
                val = float(obs.objectives[k])  # type: ignore[arg-type]
                if math.isfinite(val):
                    return val
            if k in obs.extra_metrics and obs.extra_metrics[k] is not None:
                val = float(obs.extra_metrics[k])  # type: ignore[arg-type]
                if math.isfinite(val):
                    return val
        if (self.source_key or self.name) == "performance_score" and obs.performance_score is not None:
            val = float(obs.performance_score)
            if math.isfinite(val):
                return val
        return None

    def extract_transformed(self, obs: OptimizationObservation) -> Optional[float]:
        """Extract transformed finite modeling target from an OptimizationObservation."""
        raw = self.extract_raw(obs)
        if raw is None:
            return None
        t_val = self.apply_transform(raw)
        return t_val if math.isfinite(t_val) else None


TECHNIQUE_OBJECTIVE_PRESETS: Dict[str, List[ObjectiveSpec]] = {
    "Zn||Zn": [
        ObjectiveSpec(
            name="active_lifespan_hours",
            direction="maximize",
            transform="identity",
            right_censored_capable=True,
            display_name="Active Lifespan",
            unit="h",
            ref_value=0.0,
        ),
        ObjectiveSpec(
            name="mean_overpotential_mv",
            direction="minimize",
            transform="identity",
            display_name="Mean Overpotential",
            unit="mV",
            ref_value=250.0,
        ),
    ],
    "Zn||Cu": [
        ObjectiveSpec(
            name="average_ce_percent",
            direction="maximize",
            transform="neg_log10_inefficiency",
            display_name="-log10(1 - CE/100)",
            unit="-log10(ineff)",
            ref_value=0.0,
        ),
        ObjectiveSpec(
            name="mean_nucleation_overpotential_mv",
            direction="minimize",
            transform="identity",
            display_name="Nucleation Overpotential",
            unit="mV",
            ref_value=250.0,
        ),
    ],
    "Full Cell": [
        ObjectiveSpec(
            name="capacity_retention_percent",
            direction="maximize",
            transform="identity",
            display_name="Capacity Retention",
            unit="%",
            ref_value=0.0,
        ),
        ObjectiveSpec(
            name="average_energy_efficiency_percent",
            direction="maximize",
            transform="identity",
            fallback_keys=("energy_efficiency_percent",),
            display_name="Average Energy Efficiency",
            unit="%",
            ref_value=0.0,
        ),
    ],
    "EIS": [
        ObjectiveSpec(
            name="asr_rct_ohm_cm2",
            direction="minimize",
            transform="log10",
            fallback_keys=("charge_transfer_resistance_rct_ohm",),
            display_name="log10(Rct·A)",
            unit="log10(Ω·cm²)",
            ref_value=5.0,
        ),
        ObjectiveSpec(
            name="asr_rs_ohm_cm2",
            direction="minimize",
            transform="log10",
            fallback_keys=("solution_resistance_rs_ohm",),
            display_name="log10(Rs·A)",
            unit="log10(Ω·cm²)",
            ref_value=4.0,
        ),
    ],
    "LSV": [
        ObjectiveSpec(
            name="electrochemical_stability_window_v",
            direction="maximize",
            transform="identity",
            display_name="ESW",
            unit="V",
            ref_value=0.0,
        ),
        ObjectiveSpec(
            name="corrosion_current_jcorr_ma_cm2",
            direction="minimize",
            transform="log10",
            display_name="log10(j_corr)",
            unit="log10(mA/cm²)",
            ref_value=3.0,
        ),
    ],
    "CV": [
        ObjectiveSpec(
            name="nucleation_overpotential_mv",
            direction="minimize",
            transform="identity",
            display_name="Nucleation Overpotential",
            unit="mV",
            ref_value=250.0,
        ),
        ObjectiveSpec(
            name="peak_separation_delta_ep_mv",
            direction="minimize",
            transform="identity",
            display_name="Peak Separation ΔEp",
            unit="mV",
            ref_value=500.0,
        ),
    ],
}

_TECHNIQUE_ALIASES: Dict[str, str] = {
    "zn||zn": "Zn||Zn",
    "zn-zn": "Zn||Zn",
    "symmetric": "Zn||Zn",
    "galvanostatic_symmetric": "Zn||Zn",
    "zn||cu": "Zn||Cu",
    "zn-cu": "Zn||Cu",
    "zn||ti": "Zn||Cu",
    "asymmetric": "Zn||Cu",
    "galvanostatic_asymmetric": "Zn||Cu",
    "full cell": "Full Cell",
    "full_cell": "Full Cell",
    "full-cell": "Full Cell",
    "galvanostatic_full_cell": "Full Cell",
    "eis": "EIS",
    "lsv": "LSV",
    "cv": "CV",
}


def get_default_objectives(technique: str = "Zn||Zn") -> List[ObjectiveSpec]:
    """Return fresh ObjectiveSpec copies for a named electrochemical technique."""
    key = _TECHNIQUE_ALIASES.get((technique or "Zn||Zn").strip().lower())
    if key is None:
        raise ValueError(
            f"Unsupported technique preset '{technique}'. Expected one of: "
            f"{list(TECHNIQUE_OBJECTIVE_PRESETS.keys())}"
        )
    return [spec.model_copy(deep=True) for spec in TECHNIQUE_OBJECTIVE_PRESETS[key]]


def infer_objectives_from_observations(
    observations: Sequence[OptimizationObservation],
    default_technique: str = "Zn||Zn",
) -> List[ObjectiveSpec]:
    """Infer matching ObjectiveSpec list from populated keys on OptimizationObservations."""
    if not observations:
        return get_default_objectives(default_technique)

    for tech_name in ("Zn||Zn", "Zn||Cu", "Full Cell", "EIS", "LSV", "CV"):
        specs = TECHNIQUE_OBJECTIVE_PRESETS[tech_name]
        if any(
            any(spec.extract_raw(obs) is not None for spec in specs)
            for obs in observations
        ):
            present = [
                spec.model_copy(deep=True)
                for spec in specs
                if any(spec.extract_raw(obs) is not None for obs in observations)
            ]
            return present if present else get_default_objectives(tech_name)

    if any(obs.performance_score is not None for obs in observations):
        return [
            ObjectiveSpec(
                name="performance_score",
                direction="maximize",
                transform="identity",
                display_name="Performance Score",
                unit="score",
                ref_value=0.0,
            )
        ]

    return get_default_objectives(default_technique)
