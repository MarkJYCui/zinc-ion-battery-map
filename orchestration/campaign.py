"""
Campaign lifecycle helpers and headless Phase 2 formulation pipeline synchronizer.

Provides:
- Pure helpers used by `MAPOrchestrator` (`resolve_discovery_input`,
  `resolve_adaptive_constraints`, `collect_previously_assigned_files`,
  `resolve_adaptive_analysis_params`, `merge_adaptive_round_results`).
- Headless `sync_custom_formulation_pipeline` (`CQ2-03`): defaults `num_samples=3`
  (aligned with `DEFAULT_DOE_SAMPLES`), normalizes rack format early, supports full
  constraint & anchor metadata overrides, and never imports Streamlit in core.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, MutableMapping, Optional, Sequence, Set, Tuple, Union

from core.formulation_utils import coerce_observations
from models import (
    BODiagnostics,
    CampaignResult,
    ConcentrationAnchor,
    DispensingSchedule,
    DoEPlan,
    ExtractionResult,
    FormulatedCellResult,
    FormulationConstraints,
    OptimizationObservation,
)
from optimization.concentration_anchor import ConcentrationAnchorEngine
from optimization.dispenser import RoboticDispenserEngine, normalize_rack_format
from optimization.doe_engine import DoEEngine
from orchestration.configs import DEFAULT_DOE_SAMPLES, CampaignConfig
from orchestration.scoring import compute_observations_hypervolume
from orchestration.snapshots import (
    _build_locked_constraints,
    _extract_temperature_range_from_plan,
)

logger = logging.getLogger("MAPOrchestrator")

DiscoveryRunnerFn = Callable[..., ExtractionResult]


def compute_campaign_pareto_hypervolume(
    observations: Sequence[OptimizationObservation],
) -> Optional[float]:
    """Compute canonical clamped Pareto hypervolume across viable observations."""
    return compute_observations_hypervolume(observations, ndigits=4, empty_value=None)


def resolve_discovery_input(
    run_discovery_fn: DiscoveryRunnerFn,
    cfg: CampaignConfig,
) -> Tuple[Union[ExtractionResult, Dict[str, Any]], Dict[str, Any]]:
    """Resolve Phase 1 campaign input (`from_extraction`, `query`, or manual additive/conc)."""
    if cfg.from_extraction:
        extraction = run_discovery_fn(from_extraction=cfg.from_extraction)
        summary: Dict[str, Any] = {
            "source": str(cfg.from_extraction),
            "title": extraction.paper_metadata.title,
            "additives_found": len(extraction.additives),
            "candidates_found": len(extraction.candidate_molecules),
        }
        if cfg.additive_name:
            summary["override_additive_name"] = cfg.additive_name
        if cfg.published_conc_mM is not None:
            summary["override_published_conc_mM"] = cfg.published_conc_mM
        if cfg.parent_electrolyte is not None:
            summary["override_parent_electrolyte"] = cfg.parent_electrolyte
        return extraction, summary

    if cfg.query:
        extraction = run_discovery_fn(query=cfg.query)
        return extraction, {
            "query": cfg.query,
            "title": extraction.paper_metadata.title,
            "additives_found": len(extraction.additives),
            "candidates_found": len(extraction.candidate_molecules),
            "data_origin": extraction.data_origin,
        }

    if cfg.additive_name and cfg.published_conc_mM is not None:
        effective_parent = cfg.parent_electrolyte or "2 M ZnSO4"
        manual_extraction: Dict[str, Any] = {
            "name": cfg.additive_name,
            "published_concentration": cfg.published_conc_mM,
            "published_unit": "mM",
            "parent_electrolyte": effective_parent,
            "smiles": cfg.smiles,
        }
        return manual_extraction, {
            "manual_input": True,
            "additive_name": cfg.additive_name,
            "published_concentration_mM": cfg.published_conc_mM,
            "parent_electrolyte": effective_parent,
        }

    raise ValueError(
        "Either provide extraction data (via 'from_extraction' or 'query') "
        "or both 'additive_name' and 'published_conc_mM'."
    )


def resolve_adaptive_constraints(
    campaign: CampaignResult,
    *,
    rack_format: Optional[str],
    total_volume_uL: Optional[float],
    constraints: Optional[FormulationConstraints],
) -> Tuple[DoEPlan, str, float, FormulationConstraints]:
    """Ensure Round 0 history containers exist and resolve locked constraints for an adaptive round."""
    if not campaign.formulation_plans:
        campaign.formulation_plans = [campaign.formulation_plan]
    if not campaign.dispensing_schedules:
        campaign.dispensing_schedules = [campaign.dispensing_schedule.model_copy(deep=True)]

    base_plan = campaign.formulation_plans[0]
    base_anchor = base_plan.anchor
    rf = rack_format or campaign.dispensing_schedule.rack_format
    tot_vol = (
        float(total_volume_uL)
        if total_volume_uL is not None
        else float(campaign.dispensing_schedule.total_volume_per_vial_uL)
    )

    if constraints is not None:
        locked_constraints = constraints
    elif campaign.constraints is not None and total_volume_uL is None:
        locked_constraints = campaign.constraints
    else:
        locked_constraints = _build_locked_constraints(
            anchor=base_anchor,
            salt_range=(
                float(base_plan.target_salt_molarity_range[0]),
                float(base_plan.target_salt_molarity_range[1]),
            ),
            temperature_range=_extract_temperature_range_from_plan(base_plan),
            additive_stock_conc_mM=campaign.dispensing_schedule.additive_stock_conc_mM,
            salt_stock_conc_M=campaign.dispensing_schedule.salt_stock_conc_M,
            total_volume_uL=tot_vol,
            min_pipette_uL=campaign.constraints.min_pipette_uL if campaign.constraints else 5.0,
            enforce_stock_balance=(
                campaign.constraints.enforce_stock_balance if campaign.constraints else True
            ),
            enforce_min_pipette=(
                campaign.constraints.enforce_min_pipette if campaign.constraints else True
            ),
        )
        if campaign.constraints is None:
            campaign.constraints = locked_constraints

    return base_plan, rf, tot_vol, locked_constraints


def collect_previously_assigned_files(cell_results: Sequence[FormulatedCellResult]) -> Set[Path]:
    """Return resolved paths of cycler files already assigned in prior campaign rounds."""
    assigned: Set[Path] = set()
    for prev_cell in cell_results:
        sp = (prev_cell.metadata or {}).get("source_path")
        if sp:
            try:
                assigned.add(Path(str(sp)).resolve())
            except OSError as exc:
                logger.debug("Skipping unresolvable source_path %r: %s", sp, exc)
    return assigned


def resolve_adaptive_analysis_params(
    campaign: CampaignResult,
    *,
    technique: Optional[str],
    area_cm2: Optional[float],
    active_mass_mg: Optional[float],
    drop_rest_min: Optional[float],
    no_html: Optional[bool],
) -> Tuple[str, float, Optional[float], Optional[float], bool]:
    """Inherit Phase 3 analysis settings from campaign metadata unless explicitly overridden."""
    eff_technique = technique or str(campaign.metadata.get("technique") or "galvanostatic_symmetric")
    eff_area = (
        float(area_cm2)
        if area_cm2 is not None
        else float(campaign.metadata.get("area_cm2", 1.13097))
    )
    raw_mass = active_mass_mg if active_mass_mg is not None else campaign.metadata.get("active_mass_mg")
    eff_mass = float(raw_mass) if raw_mass is not None else None
    raw_rest = drop_rest_min if drop_rest_min is not None else campaign.metadata.get("drop_rest_min")
    eff_rest = float(raw_rest) if raw_rest is not None else None
    eff_no_html = (
        bool(no_html)
        if no_html is not None
        else bool(campaign.metadata.get("no_html", False))
    )
    return eff_technique, eff_area, eff_mass, eff_rest, eff_no_html


def merge_adaptive_round_results(
    campaign: CampaignResult,
    *,
    adaptive_plan: DoEPlan,
    schedule: DispensingSchedule,
    bo_diag: BODiagnostics,
    new_cell_results: List[FormulatedCellResult],
    new_observations: List[OptimizationObservation],
    next_round: int,
    pareto_candidates: List[FormulatedCellResult],
    best_cand: Optional[FormulatedCellResult],
) -> Tuple[Optional[float], int]:
    """Merge an adaptive BO round into `campaign`, preserving full Round 0..N histories & warnings."""
    campaign.cell_results.extend(new_cell_results)
    if len(campaign.observations) == len(campaign.cell_results) - len(new_cell_results):
        campaign.observations.extend(new_observations)
    else:
        campaign.observations = coerce_observations(campaign.cell_results)

    campaign.formulation_plans.append(adaptive_plan)
    campaign.formulation_plan = adaptive_plan

    campaign.dispensing_schedules.append(schedule.model_copy(deep=True))
    campaign.dispensing_schedule.vials.extend(schedule.vials)
    campaign.dispensing_schedule.total_vials = len(campaign.dispensing_schedule.vials)
    campaign.dispensing_schedule.iteration_round = next_round
    campaign.dispensing_schedule.requires_cosolvent_or_solid_dosing = (
        campaign.dispensing_schedule.requires_cosolvent_or_solid_dosing
        or schedule.requires_cosolvent_or_solid_dosing
    )
    for w in schedule.warnings:
        if w not in campaign.dispensing_schedule.warnings:
            campaign.dispensing_schedule.warnings.append(w)

    campaign.iteration_round = next_round
    campaign.total_iterations = max(campaign.total_iterations + 1, next_round + 1)
    campaign.metadata["al_strategy"] = bo_diag.strategy

    campaign.pareto_optimal_candidates = pareto_candidates
    campaign.pareto_sample_ids = [c.sample_id for c in pareto_candidates]
    campaign.best_candidate = best_cand
    campaign.best_sample_id = best_cand.sample_id if best_cand else None

    hv_now = compute_campaign_pareto_hypervolume(campaign.observations)
    n_viable_now = sum(
        1 for o in campaign.observations if o.status != "pending_cycling" and o.is_viable
    )

    campaign.history.append({
        "iteration_round": next_round,
        "method": adaptive_plan.method,
        "al_strategy": bo_diag.strategy,
        "acquisition_function": bo_diag.acquisition_function,
        "bo_solve_time_ms": bo_diag.solve_time_ms,
        "new_samples": len(new_cell_results),
        "total_cells": len(campaign.cell_results),
        "n_viable": n_viable_now,
        "n_pareto": len(pareto_candidates),
        "pareto_hypervolume": hv_now,
        "best_sample_id": best_cand.sample_id if best_cand else None,
        "best_score": best_cand.performance_score if best_cand else None,
    })
    return hv_now, n_viable_now


def sync_custom_formulation_pipeline(
    additive_name: str,
    published_conc_mM: float,
    parent_electrolyte: str,
    target_electrolyte: str,
    smiles: Optional[str] = None,
    doe_method: str = "lhs",
    num_samples: int = DEFAULT_DOE_SAMPLES,
    seed: int = 42,
    rack_format: str = "24-vial rack",
    total_volume_uL: Optional[float] = None,
    session_state: Optional[MutableMapping[str, Any]] = None,
    update_custom: bool = True,
    additive_stock_conc_mM: Optional[float] = None,
    salt_stock_conc_M: Optional[float] = None,
    constraints: Optional[FormulationConstraints] = None,
    *,
    enforce_stock_balance: Optional[bool] = None,
    enforce_min_pipette: Optional[bool] = None,
    min_pipette_uL: float = 5.0,
    esol_logs_override: Optional[float] = None,
    is_baseline_unspecified: bool = False,
    reported_in_file: bool = True,
    published_unit: str = "mM",
    published_concentration_raw: Optional[float] = None,
    unit_conversion_warning: Optional[str] = None,
    lang: str = "en",
) -> Tuple[ConcentrationAnchor, DoEPlan, DispensingSchedule]:
    """
    Headlessly compute the `ConcentrationAnchor`, `DoEPlan`, and OT-2 `DispensingSchedule`
    for an additive/electrolyte pair, optionally syncing into a caller-provided `session_state`.

    - Defaults `num_samples=3` (aligned with canonical `DEFAULT_DOE_SAMPLES`).
    - Normalizes `rack_format` early so default vial/well volumes match dispenser geometry.
    - Supports stock-balance/min-pipette constraints and anchor provenance metadata.
    - Pure core function: never imports Streamlit; only mutates `session_state` when passed.
    """
    canonical_rf, _, _, default_vol_uL = normalize_rack_format(rack_format)
    eff_total_vol = float(total_volume_uL) if total_volume_uL is not None else default_vol_uL
    dispenser_min_pip = 0.0 if enforce_min_pipette is False else float(min_pipette_uL)

    anchor = ConcentrationAnchorEngine().calculate_anchor(
        additive_name=additive_name,
        published_conc_mM=float(published_conc_mM),
        parent_electrolyte=parent_electrolyte,
        target_electrolyte=target_electrolyte,
        smiles=smiles,
        esol_logs_override=esol_logs_override,
        is_baseline_unspecified=is_baseline_unspecified,
        reported_in_file=reported_in_file,
        published_unit=published_unit,
        published_concentration_raw=published_concentration_raw,
        unit_conversion_warning=unit_conversion_warning,
        lang=lang,
    )
    plan = DoEEngine().create_plan(
        anchor=anchor,
        method=doe_method,
        num_samples=num_samples,
        seed=seed,
        constraints=constraints,
        additive_stock_conc_mM=additive_stock_conc_mM,
        salt_stock_conc_M=salt_stock_conc_M,
        total_volume_uL=eff_total_vol,
        min_pipette_uL=float(min_pipette_uL),
        enforce_stock_balance=enforce_stock_balance,
        enforce_min_pipette=enforce_min_pipette,
        lang=lang,
    )
    schedule = RoboticDispenserEngine().generate_schedule(
        plan=plan,
        rack_format=canonical_rf,
        total_volume_uL=eff_total_vol,
        additive_stock_conc_mM=additive_stock_conc_mM,
        salt_stock_conc_M=salt_stock_conc_M,
        min_pipette_uL=dispenser_min_pip,
        lang=lang,
    )

    if session_state is not None:
        session_state["extracted_formulation_plan"] = plan
        session_state["extracted_dispensing_schedule"] = schedule
        if update_custom:
            session_state["custom_formulation_plan"] = plan
            session_state["custom_dispensing_schedule"] = schedule

    return plan.anchor, plan, schedule
