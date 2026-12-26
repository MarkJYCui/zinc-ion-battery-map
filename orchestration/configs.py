"""
Typed request and policy configuration bundles for the Autonomous MAP Orchestrator.

Allows callers to pass compact typed config objects (`FormulationConfig`,
`AnalysisConfig`, `BOConfig`, `CampaignConfig`) via `config=` across `MAPOrchestrator`
methods while keeping full backward-compatible keyword arguments intact.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from models import FormulationConstraints
from optimization.bo_engine import ObjectiveSpec
from optimization.synthetic_oracle import SyntheticElectrolyteOracle

DEFAULT_DOE_SAMPLES: int = 3

ProgressCallback = Callable[[int, int, Dict[str, Any]], None]


def resolve_objectives(
    objectives: Optional[Sequence[Union[ObjectiveSpec, Dict[str, Any]]]],
) -> Optional[List[ObjectiveSpec]]:
    """Coerce a sequence of `ObjectiveSpec` or serialized dicts into validated `ObjectiveSpec` objects."""
    if not objectives:
        return None
    return [
        obj if isinstance(obj, ObjectiveSpec) else ObjectiveSpec.model_validate(obj)
        for obj in objectives
    ]


@dataclass(frozen=True)
class FormulationConfig:
    """Typed Phase 2 formulation, DoE, and robotic dispensing configuration."""

    target_salt: str = "Zn(OTf)2"
    method: str = "lhs"
    num_samples: int = 9
    rack_format: str = "24-vial rack"
    total_volume_uL: Optional[float] = None
    additive_stock_conc_mM: Optional[float] = None
    salt_stock_conc_M: Optional[float] = None
    published_conc_override: Optional[float] = None
    published_unit_override: Optional[str] = None
    parent_electrolyte_override: Optional[str] = None
    additive_name_override: Optional[str] = None
    smiles_override: Optional[str] = None
    candidate_index: Optional[int] = None
    salt_range_override: Optional[Sequence[float]] = None
    temperature_range: Optional[Sequence[float]] = None
    ccd_center_points: int = 3
    alpha_mode: str = "orthogonal"
    esol_logs_override: Optional[float] = None
    constraints: Optional[FormulationConstraints] = None
    min_pipette_uL: float = 5.0
    seed: int = 42
    deck_slot: int = 1
    aspiration_rate_ul_s: Optional[float] = None
    dispense_rate_ul_s: Optional[float] = None
    lang: str = "en"


@dataclass(frozen=True)
class AnalysisConfig:
    """Typed Phase 3 electrochemical characterization and windowing configuration."""

    technique: str = "auto"
    area_cm2: float = 1.13097
    sample_id: Optional[str] = None
    file_source: Optional[str] = None
    output_dir: Optional[Union[str, Path]] = None
    active_mass_mg: Optional[float] = None
    drop_rest_min: Optional[float] = None
    no_html: bool = False
    output_json: Optional[str] = None
    output_html: Optional[str] = None
    max_time_hours: Optional[float] = None
    max_cycles: Optional[int] = None
    time_window: Optional[Sequence[float]] = None
    trim_post_failure: bool = False
    polarization_cutoff_v: Optional[float] = None
    short_circuit_threshold_mv: Optional[float] = None
    plating_polarity: Optional[int] = None


@dataclass(frozen=True)
class BOConfig:
    """Typed Bayesian Optimization Ask/Tell and adaptive iteration configuration."""

    batch_size: int = 3
    al_strategy: str = "balanced"
    iteration_round: Optional[int] = None
    seed: int = 42
    rack_format: str = "24-vial rack"
    total_volume_uL: Optional[float] = None
    additive_stock_conc_mM: Optional[float] = None
    salt_stock_conc_M: Optional[float] = None
    deck_slot: int = 1
    aspiration_rate_ul_s: Optional[float] = None
    dispense_rate_ul_s: Optional[float] = None
    initial_vial_offset: int = 0
    start_sample_index: Optional[int] = None
    objectives: Optional[Sequence[Union[ObjectiveSpec, Dict[str, Any]]]] = None
    min_dist_norm: float = 0.03
    kernel_factory: Optional[Callable[[int], Any]] = None
    min_pipette_uL: float = 5.0
    lang: str = "en"


@dataclass(frozen=True)
class CampaignConfig:
    """Typed end-to-end single-round and closed-loop multi-round campaign configuration."""

    # Phase 1 discovery / manual input
    query: Optional[str] = None
    from_extraction: Optional[Union[str, Path]] = None
    additive_name: Optional[str] = None
    published_conc_mM: Optional[float] = None
    smiles: Optional[str] = None
    parent_electrolyte: Optional[str] = None

    # Phase 2 formulation & BO policy
    target_salt: str = "Zn(OTf)2"
    doe_method: str = "lhs"
    num_samples: int = 9
    initial_samples: int = DEFAULT_DOE_SAMPLES
    max_iterations: int = 2
    samples_per_iteration: int = DEFAULT_DOE_SAMPLES
    rack_format: str = "24-vial rack"
    total_volume_uL: Optional[float] = None
    additive_stock_conc_mM: Optional[float] = None
    salt_stock_conc_M: Optional[float] = None
    seed: int = 42
    al_strategy: str = "balanced"
    min_pipette_uL: float = 5.0
    enforce_stock_balance: bool = True
    enforce_min_pipette: bool = True
    objectives: Optional[Sequence[Union[ObjectiveSpec, Dict[str, Any]]]] = None
    min_dist_norm: float = 0.03
    kernel_factory: Optional[Callable[[int], Any]] = None

    # Phase 3 characterization & benchmark oracle
    cycler_data: Optional[Union[str, Path]] = None
    use_benchmark: bool = False
    output_dir: Optional[Union[str, Path]] = None
    technique: str = "galvanostatic_symmetric"
    area_cm2: float = 1.13097
    active_mass_mg: Optional[float] = None
    drop_rest_min: Optional[float] = None
    no_html: bool = False
    oracle: Optional[SyntheticElectrolyteOracle] = None
    oracle_protocol_max_hours: float = 180.0
    progress_callback: Optional[ProgressCallback] = None
    lang: str = "en"
