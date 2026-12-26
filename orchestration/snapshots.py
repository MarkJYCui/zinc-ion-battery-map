"""
Portable wet-lab campaign snapshot serialization, locked constraint builders,
and collision-free sample index resolution.

Extracted from `map_orchestrator.py` (`CQ2-01`) to keep campaign serialization
and constraint locking cohesive, strictly typed, and independently testable.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from core.formulation_utils import coerce_observations, compute_polytope_vertices
from models import (
    CampaignResult,
    ConcentrationAnchor,
    DispensingSchedule,
    DoEPlan,
    FormulatedCellResult,
    FormulationConstraints,
    OptimizationObservation,
    RoboticVial,
    WetLabCampaignSnapshot,
)
from optimization.bo_engine import ObjectiveSpec

logger = logging.getLogger("MAPOrchestrator")

_NON_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_SAMPLE_NUM_RE = re.compile(r"^[A-Za-z]+(\d+)$")


def _slugify_token(text: str, fallback: str = "SALT") -> str:
    """Convert an arbitrary salt/label string into a filesystem- and URL-safe identifier slug."""
    if not text or not isinstance(text, str):
        return fallback
    cleaned = _NON_SLUG_RE.sub("_", text.strip())
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_-")
    return cleaned or fallback


def _extract_temperature_range_from_plan(plan: DoEPlan) -> Optional[Tuple[float, float]]:
    """Return `(min_C, max_C)` when `plan` includes an active temperature factor."""
    for p in plan.parameters:
        if p.name == "temperature_C" and p.max_val > p.min_val:
            return (float(p.min_val), float(p.max_val))
    return None


def _build_locked_constraints(
    anchor: ConcentrationAnchor,
    salt_range: Tuple[float, float],
    *,
    temperature_range: Optional[Tuple[float, float]] = None,
    additive_stock_conc_mM: Optional[float] = None,
    salt_stock_conc_M: Optional[float] = None,
    total_volume_uL: float = 2000.0,
    min_pipette_uL: float = 5.0,
    enforce_stock_balance: bool = True,
    enforce_min_pipette: bool = True,
) -> FormulationConstraints:
    """
    Build locked `FormulationConstraints` combining box + ESOL + stock-volume balance + OT-2 pipette floor.

    Hard-enforces stock-volume balance (eliminating `OversaturatedFormulationWarning` in Round 1+)
    and OT-2 minimum pipetting floor by default. If `enforce_min_pipette=True` alone yields an empty
    polytope (e.g., sub-mM additive in 200 uL well with 50 mM stock), relaxes ONLY `enforce_min_pipette`
    while keeping linear stock-volume conservation strictly enforced.
    """
    add_stock = (
        float(additive_stock_conc_mM)
        if additive_stock_conc_mM is not None and float(additive_stock_conc_mM) > 0.0
        else None
    )
    salt_stock = (
        float(salt_stock_conc_M)
        if salt_stock_conc_M is not None and float(salt_stock_conc_M) > 0.0
        else None
    )

    constraints = FormulationConstraints.from_anchor(
        anchor=anchor,
        salt_range=(float(salt_range[0]), float(salt_range[1])),
        temperature_range=temperature_range,
        additive_stock_conc_mM=add_stock,
        salt_stock_conc_M=salt_stock,
        total_volume_uL=float(total_volume_uL),
        min_pipette_uL=float(min_pipette_uL),
        enforce_stock_balance=enforce_stock_balance,
        enforce_min_pipette=enforce_min_pipette,
    )

    if enforce_min_pipette and (add_stock is not None or salt_stock is not None):
        verts = compute_polytope_vertices(constraints)
        if len(verts) == 0:
            relaxed = constraints.model_copy(update={"enforce_min_pipette": False})
            if len(compute_polytope_vertices(relaxed)) > 0:
                logger.warning(
                    "Locked stocks (additive=%s mM, salt=%s M) in %.1f uL leave no point >= %.1f uL "
                    "minimum pipette volume inside [%.3g, %.3g] mM; relaxing min_pipette floor while "
                    "preserving hard stock-volume conservation.",
                    add_stock,
                    salt_stock,
                    total_volume_uL,
                    min_pipette_uL,
                    constraints.additive_min_mM,
                    constraints.effective_additive_max_mM,
                )
                return relaxed

    return constraints


def _next_sample_index(
    observations: Sequence[OptimizationObservation],
    existing_vials: Optional[Sequence[RoboticVial]] = None,
) -> int:
    """Compute a collision-free 1-based next sample index from existing observations and vials."""
    max_num = len(observations)
    for obs in observations:
        m = _SAMPLE_NUM_RE.match((obs.sample_id or "").strip())
        if m:
            max_num = max(max_num, int(m.group(1)))
    if existing_vials:
        max_num = max(max_num, len(existing_vials))
        for v in existing_vials:
            m = _SAMPLE_NUM_RE.match((v.sample_id or "").strip())
            if m:
                max_num = max(max_num, int(m.group(1)))
    return max_num + 1


def _resolve_snapshot_from_campaign(
    campaign: CampaignResult,
    *,
    anchor: Optional[ConcentrationAnchor],
    observations: Optional[
        Sequence[Union[OptimizationObservation, FormulatedCellResult, Dict[str, Any]]]
    ],
    constraints: Optional[FormulationConstraints],
    round_plans: Optional[Sequence[DoEPlan]],
    round_schedules: Optional[Sequence[DispensingSchedule]],
    campaign_id: Optional[str],
    target_salt: Optional[str],
    al_strategy: Optional[str],
    history: Optional[List[Dict[str, Any]]],
    discovery_summary: Optional[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Extract normalized snapshot fields from an existing `CampaignResult` with optional overrides."""
    resolved_plans = (
        list(round_plans)
        if round_plans is not None
        else list(campaign.formulation_plans or [campaign.formulation_plan])
    )
    resolved_schedules = (
        list(round_schedules)
        if round_schedules is not None
        else list(campaign.dispensing_schedules or [campaign.dispensing_schedule])
    )
    resolved_anchor = anchor or resolved_plans[0].anchor
    resolved_obs = (
        coerce_observations(observations)
        if observations is not None
        else (
            list(campaign.observations)
            if campaign.observations
            else coerce_observations(campaign.cell_results)
        )
    )
    resolved_constraints = constraints or campaign.constraints
    if resolved_constraints is None:
        base_plan = resolved_plans[0]
        resolved_constraints = _build_locked_constraints(
            anchor=resolved_anchor,
            salt_range=(
                float(base_plan.target_salt_molarity_range[0]),
                float(base_plan.target_salt_molarity_range[1]),
            ),
            temperature_range=_extract_temperature_range_from_plan(base_plan),
            additive_stock_conc_mM=campaign.dispensing_schedule.additive_stock_conc_mM,
            salt_stock_conc_M=campaign.dispensing_schedule.salt_stock_conc_M,
            total_volume_uL=campaign.dispensing_schedule.total_volume_per_vial_uL,
        )
    resolved_meta = dict(campaign.metadata)
    if metadata:
        resolved_meta.update(metadata)

    return {
        "campaign_id": campaign_id or campaign.campaign_id,
        "target_salt": target_salt or campaign.target_salt,
        "anchor": resolved_anchor,
        "constraints": resolved_constraints,
        "observations": resolved_obs,
        "round_plans": resolved_plans,
        "round_schedules": resolved_schedules,
        "al_strategy": al_strategy or str(resolved_meta.get("al_strategy") or "balanced"),
        "iteration_round": campaign.iteration_round,
        "total_iterations": campaign.total_iterations,
        "history": list(history) if history is not None else list(campaign.history),
        "discovery_summary": (
            dict(discovery_summary)
            if discovery_summary is not None
            else dict(campaign.discovery_summary)
        ),
        "metadata": resolved_meta,
    }


def _resolve_snapshot_manual(
    *,
    anchor: Optional[ConcentrationAnchor],
    observations: Optional[
        Sequence[Union[OptimizationObservation, FormulatedCellResult, Dict[str, Any]]]
    ],
    constraints: Optional[FormulationConstraints],
    round_plans: Optional[Sequence[DoEPlan]],
    round_schedules: Optional[Sequence[DispensingSchedule]],
    campaign_id: Optional[str],
    target_salt: Optional[str],
    al_strategy: Optional[str],
    history: Optional[List[Dict[str, Any]]],
    discovery_summary: Optional[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Assemble normalized snapshot fields from standalone wet-lab Ask/Tell artifacts."""
    if anchor is None:
        raise ValueError(
            "Must provide either 'campaign' or 'anchor' to export_campaign_snapshot()."
        )
    resolved_target_salt = target_salt or anchor.target_electrolyte_salt
    resolved_plans = list(round_plans) if round_plans is not None else []
    resolved_schedules = list(round_schedules) if round_schedules is not None else []
    resolved_obs = coerce_observations(observations) if observations is not None else []
    resolved_round = max(
        [p.iteration_round for p in resolved_plans] + [o.iteration_round for o in resolved_obs],
        default=0,
    )
    return {
        "campaign_id": campaign_id or f"WETLAB_{_slugify_token(resolved_target_salt)}_{uuid.uuid4().hex[:6]}",
        "target_salt": resolved_target_salt,
        "anchor": anchor,
        "constraints": constraints,
        "observations": resolved_obs,
        "round_plans": resolved_plans,
        "round_schedules": resolved_schedules,
        "al_strategy": al_strategy or "balanced",
        "iteration_round": resolved_round,
        "total_iterations": max(len(resolved_plans), resolved_round + 1, 1),
        "history": list(history) if history is not None else [],
        "discovery_summary": dict(discovery_summary) if discovery_summary is not None else {},
        "metadata": dict(metadata) if metadata is not None else {},
    }


def _serialize_objectives(
    objectives: Optional[Sequence[Union[ObjectiveSpec, Dict[str, Any]]]],
) -> List[Dict[str, Any]]:
    if objectives is None:
        return []
    serialized: List[Dict[str, Any]] = []
    for obj in objectives:
        if isinstance(obj, ObjectiveSpec):
            serialized.append(obj.model_dump(mode="json"))
        elif isinstance(obj, dict):
            serialized.append(dict(obj))
    return serialized


def export_campaign_snapshot(
    campaign: Optional[CampaignResult] = None,
    *,
    filepath: Optional[Union[str, Path]] = None,
    anchor: Optional[ConcentrationAnchor] = None,
    observations: Optional[
        Sequence[Union[OptimizationObservation, FormulatedCellResult, Dict[str, Any]]]
    ] = None,
    constraints: Optional[FormulationConstraints] = None,
    round_plans: Optional[Sequence[DoEPlan]] = None,
    round_schedules: Optional[Sequence[DispensingSchedule]] = None,
    campaign_id: Optional[str] = None,
    target_salt: Optional[str] = None,
    objectives: Optional[Sequence[Union[ObjectiveSpec, Dict[str, Any]]]] = None,
    al_strategy: Optional[str] = None,
    history: Optional[List[Dict[str, Any]]] = None,
    discovery_summary: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Export a portable, slim JSON snapshot (`OptimizationObservation` + `FormulationConstraints`
    + round plans/schedules, ZERO raw time-series arrays) for multi-week wet-lab sessions.
    """
    if campaign is not None:
        fields = _resolve_snapshot_from_campaign(
            campaign,
            anchor=anchor,
            observations=observations,
            constraints=constraints,
            round_plans=round_plans,
            round_schedules=round_schedules,
            campaign_id=campaign_id,
            target_salt=target_salt,
            al_strategy=al_strategy,
            history=history,
            discovery_summary=discovery_summary,
            metadata=metadata,
        )
    else:
        fields = _resolve_snapshot_manual(
            anchor=anchor,
            observations=observations,
            constraints=constraints,
            round_plans=round_plans,
            round_schedules=round_schedules,
            campaign_id=campaign_id,
            target_salt=target_salt,
            al_strategy=al_strategy,
            history=history,
            discovery_summary=discovery_summary,
            metadata=metadata,
        )

    slim_plans: List[DoEPlan] = []
    for p in fields["round_plans"]:
        p_copy = p.model_copy(deep=True)
        p_copy.prior_observations = coerce_observations(p_copy.prior_observations)
        slim_plans.append(p_copy)

    resolved_constraints: Optional[FormulationConstraints] = fields["constraints"]
    snapshot = WetLabCampaignSnapshot(
        exported_at=datetime.now(timezone.utc).isoformat(),
        campaign_id=fields["campaign_id"],
        target_salt=fields["target_salt"],
        anchor=fields["anchor"].model_copy(deep=True),
        constraints=resolved_constraints.model_copy(deep=True) if resolved_constraints is not None else None,
        observations=[o.model_copy(deep=True) for o in fields["observations"]],
        round_plans=slim_plans,
        round_schedules=[s.model_copy(deep=True) for s in fields["round_schedules"]],
        objectives=_serialize_objectives(objectives),
        al_strategy=fields["al_strategy"],
        iteration_round=fields["iteration_round"],
        total_iterations=fields["total_iterations"],
        history=fields["history"],
        discovery_summary=fields["discovery_summary"],
        metadata=fields["metadata"],
    )

    payload: Dict[str, Any] = snapshot.model_dump(mode="json")
    if filepath is not None:
        out_path = Path(filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Wet-lab campaign snapshot exported to: %s", out_path)

    return payload


def import_campaign_snapshot(
    source: Union[str, Path, Dict[str, Any], WetLabCampaignSnapshot],
) -> WetLabCampaignSnapshot:
    """
    Import and validate a portable wet-lab campaign snapshot from a file path, raw JSON string,
    dict, or `WetLabCampaignSnapshot` instance.
    """
    if isinstance(source, WetLabCampaignSnapshot):
        return source.model_copy(deep=True)
    if isinstance(source, dict):
        return WetLabCampaignSnapshot.model_validate(source)
    if isinstance(source, Path):
        if not source.is_file():
            raise FileNotFoundError(f"Campaign snapshot file not found: {source}")
        return WetLabCampaignSnapshot.model_validate_json(source.read_text(encoding="utf-8"))
    if isinstance(source, str):
        stripped = source.strip()
        if stripped.startswith("{"):
            return WetLabCampaignSnapshot.model_validate_json(stripped)
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Campaign snapshot file not found: {path}")
        return WetLabCampaignSnapshot.model_validate_json(path.read_text(encoding="utf-8"))
    raise TypeError(f"Unsupported campaign snapshot source type: {type(source).__name__}")
