"""
Autonomous Materials Acceleration Platform (MAP) Orchestrator for Zinc-Ion Batteries (ZIB).
Executes end-to-end sequential & closed-loop Bayesian Optimization workflows:
Phase 1 (Discovery & Literature Mining) ➔
Phase 2 (Electrolyte Formulation, Constrained Multi-Objective BO & Robotic Dispensing) ➔
Phase 3 (Electrochemical Analysis, Failure-Aware Windowing & Adaptive Reporting)

Also provides decoupled Wet-Lab Ask/Tell orchestration (`suggest_next_batch`,
`export_campaign_snapshot`, `import_campaign_snapshot`) for multi-week experimental campaigns.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import uuid
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from analysis.analyzer_cli import run_analysis
from core.formulation_utils import compute_polytope_vertices
from discovery.formula_utils import format_chem_formula
from discovery.literature_engine import LiteratureDiscoveryEngine
from discovery.similarity import (
    CURATED_ZIB_ADDITIVES,
    compute_mol_descriptors,
    detect_functional_groups,
)
from models import (
    BODiagnostics,
    CampaignResult,
    CandidateMolecule,
    Concentration,
    ConcentrationAnchor,
    DispensingSchedule,
    DoEPlan,
    ElectrochemicalAnalysisReport,
    ExtractedAdditive,
    ExtractionResult,
    FormulatedCellResult,
    FormulationConstraints,
    OptimizationObservation,
    PaperMetadata,
    RoboticVial,
    WetLabCampaignSnapshot,
    ZincIonBatteryContext,
)
from optimization.bo_engine import (
    ObjectiveSpec,
    compute_pareto_front,
    compute_pareto_hypervolume,
    infer_objectives_from_observations,
)
from optimization.concentration_anchor import (
    CANONICAL_ELECTROLYTE_PROFILES,
    ConcentrationAnchorEngine,
    resolve_concentration_to_mM,
)
from optimization.dispenser import RoboticDispenserEngine, normalize_rack_format
from optimization.doe_engine import DoEEngine, _coerce_prior_observations
from optimization.synthetic_oracle import OracleEvaluation, SyntheticElectrolyteOracle

logger = logging.getLogger("MAPOrchestrator")

# Supported raw experimental cycler / potentiostat file extensions across Phase 3 parsers
SUPPORTED_CYCLER_EXTENSIONS = frozenset({
    ".csv",
    ".txt",
    ".mpt",
    ".dat",
    ".dta",
    ".xlsx",
    ".xlsm",
    ".xltx",
    ".xltm",
    ".mpr",
})

_NON_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_SAMPLE_NUM_RE = re.compile(r"^[A-Za-z]+(\d+)$")

ProgressCallback = Callable[[int, int, Dict[str, Any]], None]


def _slugify_token(text: str, fallback: str = "SALT") -> str:
    """Convert an arbitrary salt/label string into a filesystem- and URL-safe identifier slug."""
    if not text or not isinstance(text, str):
        return fallback
    cleaned = _NON_SLUG_RE.sub("_", text.strip())
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_-")
    return cleaned or fallback


def _sha256_file(path: Path) -> Optional[str]:
    """Return SHA-256 hex digest of a file on disk for experimental data provenance."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _token_matches_stem(token: str, stem: str) -> bool:
    """Match sample_id / vial_id strictly at non-alphanumeric boundaries (S1 never matches S10)."""
    tok = (token or "").strip()
    if not tok or not stem:
        return False
    pattern = rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])"
    return re.search(pattern, stem, flags=re.IGNORECASE) is not None


def _list_supported_cycler_files(directory: Path) -> List[Path]:
    """Return deterministically sorted files in `directory` with supported cycler extensions."""
    files = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_CYCLER_EXTENSIONS
    ]
    files.sort(key=lambda p: (p.name.lower(), str(p)))
    return files


def _resolve_cycler_file_for_vial(
    cd_path: Path,
    sample_id: str,
    vial_id: str,
    assigned_files: Set[Path],
    batch_size: int,
    dir_files: Optional[List[Path]] = None,
) -> Optional[Path]:
    """
    Deterministically match an experimental cycler file to `(sample_id, vial_id)` without
    substring collisions or assigning one file to multiple distinct vials (fixes A1-07).
    """
    if cd_path.is_file():
        if cd_path.suffix.lower() not in SUPPORTED_CYCLER_EXTENSIONS:
            raise ValueError(
                f"Unsupported cycler file extension '{cd_path.suffix}' for '{cd_path.name}'. "
                f"Supported extensions: {sorted(SUPPORTED_CYCLER_EXTENSIONS)}"
            )
        resolved = cd_path.resolve()
        if resolved in assigned_files:
            return None
        if batch_size == 1:
            assigned_files.add(resolved)
            return cd_path
        if _token_matches_stem(sample_id, cd_path.stem) or _token_matches_stem(vial_id, cd_path.stem):
            assigned_files.add(resolved)
            return cd_path
        return None

    if cd_path.is_dir():
        candidates = dir_files if dir_files is not None else _list_supported_cycler_files(cd_path)
        available = [p for p in candidates if p.resolve() not in assigned_files]
        for token in (sample_id, vial_id):
            if not token:
                continue
            for cand in available:
                if _token_matches_stem(token, cand.stem):
                    assigned_files.add(cand.resolve())
                    return cand
        return None

    raise FileNotFoundError(f"Cycler data path not found: {cd_path}")


def _emit_progress(
    callback: Optional[ProgressCallback],
    round_idx: int,
    total_rounds: int,
    event: Dict[str, Any],
) -> None:
    """Safely invoke an optional UI streaming progress callback."""
    if callback is None:
        return
    try:
        callback(int(round_idx), int(total_rounds), dict(event))
    except Exception as exc:
        logger.warning("Progress callback raised an exception: %s", exc)


def compute_cell_performance_score(
    report: Optional[ElectrochemicalAnalysisReport],
) -> Optional[float]:
    """
    Centralized, NaN/None/negative-safe multi-technique performance merit scorer (fixes A1-05).

    - Symmetric cells (`Zn||Zn`): returns `0.0` for Cycle-1 instant shorts/passivation or
      zero-active-cycle failures; otherwise `round(active_h / (1.0 + max(0.0, overpot_mv) / 50.0), 3)`.
    - Asymmetric cells (`Zn||Cu`): `round(ce_clamped / (1.0 + max(0.0, nuc_mv) / 100.0), 3)`.
    - Full cells: retention weighted by energy efficiency (or retention alone if EE is absent).
    - EIS / LSV / CV: bounded positive scalar merit derived from primary electrochemical metrics.
    """
    if report is None:
        return None

    if report.symmetric_cell is not None:
        symm = report.symmetric_cell
        act = symm.active_cycling_metrics or report.active_cycling_metrics
        tot = symm.total_test_summary or report.total_test_summary

        failure_mode = str(
            (tot.get("failure_mode") if tot is not None and tot.get("failure_mode") else None)
            or symm.failure_mode
            or "none"
        )
        failure_cycle = (
            tot.get("failure_cycle")
            if tot is not None and tot.get("failure_cycle") is not None
            else symm.failure_cycle
        )
        short_detected = bool(
            symm.short_circuit_detected
            or symm.soft_short_detected
            or (tot is not None and tot.get("short_circuit_detected"))
            or failure_mode in {"dendritic_short", "soft_short", "short_circuit"}
        )
        is_passivated = failure_mode in {"polarization_cut_off", "passivation"}
        active_cycles = (
            int(act["active_cycles"])
            if act is not None and act.get("active_cycles") is not None
            else int(symm.total_cycles)
        )
        active_h_raw = (
            act.get("active_lifespan_hours")
            if act is not None
            else symm.total_lifespan_hours
        )
        overpot_raw = (
            act.get("mean_overpotential_mv")
            if act is not None
            else symm.mean_overpotential_mv
        )

        is_cycle1_failure = (failure_cycle == 1) and (short_detected or is_passivated)
        is_zero_active_failure = (active_cycles < 1) and (
            short_detected or is_passivated or failure_mode != "none"
        )
        if is_cycle1_failure or is_zero_active_failure or overpot_raw is None or active_h_raw is None:
            return 0.0

        try:
            active_h = float(active_h_raw)
            overpot_mv = float(overpot_raw)
        except (TypeError, ValueError):
            return 0.0
        if not (math.isfinite(active_h) and math.isfinite(overpot_mv)):
            return 0.0

        active_h = max(0.0, active_h)
        overpot_mv = max(0.0, overpot_mv)
        return round(active_h / (1.0 + overpot_mv / 50.0), 3)

    if report.asymmetric_cell is not None:
        asym = report.asymmetric_cell
        if asym.total_cycles < 1 or asym.average_ce_percent > 105.0:
            return 0.0
        ce = float(asym.average_ce_percent)
        nuc = float(asym.mean_nucleation_overpotential_mv)
        if not (math.isfinite(ce) and math.isfinite(nuc)):
            return 0.0
        ce_clamped = min(max(ce, 0.0), 100.0)
        return round(ce_clamped / (1.0 + max(0.0, nuc) / 100.0), 3)

    if report.full_cell is not None:
        fc = report.full_cell
        if fc.total_cycles < 1:
            return 0.0
        ret = float(fc.capacity_retention_percent)
        if not math.isfinite(ret):
            return 0.0
        ret_pos = max(0.0, ret)
        ee_raw = fc.average_energy_efficiency_percent
        if ee_raw is not None and math.isfinite(float(ee_raw)):
            ee_clamped = min(max(float(ee_raw), 0.0), 100.0)
            return round(ret_pos * (0.5 + 0.5 * ee_clamped / 100.0), 3)
        return round(ret_pos, 3)

    if report.eis is not None:
        eis = report.eis
        rct = eis.charge_transfer_resistance_rct_ohm
        rs = eis.solution_resistance_rs_ohm
        if rct is None or not math.isfinite(float(rct)):
            return None
        rct_pos = max(0.0, float(rct))
        rs_pos = max(0.0, float(rs)) if (rs is not None and math.isfinite(float(rs))) else 0.0
        return round(1000.0 / (1.0 + rct_pos + rs_pos), 3)

    if report.lsv is not None:
        lsv = report.lsv
        esw = lsv.electrochemical_stability_window_v
        jcorr = lsv.corrosion_current_jcorr_ma_cm2
        if esw is None or not math.isfinite(float(esw)):
            return None
        esw_pos = max(0.0, float(esw))
        jc_pos = max(0.0, float(jcorr)) if (jcorr is not None and math.isfinite(float(jcorr))) else 0.0
        return round((esw_pos * 50.0) / (1.0 + jc_pos), 3)

    if report.cv is not None:
        cv = report.cv
        metric = (
            cv.nucleation_overpotential_mv
            if cv.nucleation_overpotential_mv is not None
            else cv.peak_separation_delta_ep_mv
        )
        if metric is None or not math.isfinite(float(metric)):
            return None
        return round(100.0 / (1.0 + max(0.0, float(metric)) / 50.0), 3)

    return None


def _extract_pareto_vector(
    cell: FormulatedCellResult,
) -> Tuple[bool, Optional[Tuple[float, ...]]]:
    """
    Determine Pareto eligibility and maximization-oriented objective vector for a cell (fixes A1-05).

    Hard viability gate:
    - Any cell with `is_viable == False`, failed/shorted Cycle-1 status, missing (`None`) or
      non-finite (`NaN`/`inf`) or physically negative overpotential is NEVER Pareto-optimal.
    """
    meta = cell.metadata or {}
    if meta.get("is_viable") is False:
        return False, None
    if cell.status in {"failed", "error", "pending_cycling"}:
        return False, None

    report = cell.analysis_report
    if report is None:
        if cell.status in {"shorted", "passivated"}:
            return False, None
        score = cell.performance_score
        if score is None or not math.isfinite(float(score)):
            return False, None
        return True, (float(score),)

    try:
        obs = OptimizationObservation.from_cell_result(cell)
    except Exception:
        return False, None
    if not obs.is_viable:
        return False, None

    if report.symmetric_cell is not None:
        symm = report.symmetric_cell
        act = symm.active_cycling_metrics or report.active_cycling_metrics
        active_h = (
            act.get("active_lifespan_hours")
            if act is not None
            else obs.objectives.get("active_lifespan_hours")
        )
        overpot_mv = (
            act.get("mean_overpotential_mv")
            if act is not None
            else obs.objectives.get("mean_overpotential_mv")
        )
        if active_h is None or overpot_mv is None:
            return False, None
        try:
            ah = float(active_h)
            ov = float(overpot_mv)
        except (TypeError, ValueError):
            return False, None
        if not (math.isfinite(ah) and math.isfinite(ov)):
            return False, None
        if ah <= 0.0 or ov < 0.0:
            return False, None
        return True, (ah, -ov)

    if report.asymmetric_cell is not None:
        ce = obs.objectives.get("average_ce_percent")
        nuc = obs.objectives.get("mean_nucleation_overpotential_mv")
        if ce is None or nuc is None or not (math.isfinite(ce) and math.isfinite(nuc)):
            return False, None
        if ce < 0.0 or nuc < 0.0:
            return False, None
        return True, (float(ce), -float(nuc))

    if report.full_cell is not None:
        ret = obs.objectives.get("capacity_retention_percent")
        ee = obs.objectives.get("average_energy_efficiency_percent")
        if ret is None or not math.isfinite(ret) or ret < 0.0:
            return False, None
        if ee is not None and math.isfinite(ee) and ee >= 0.0:
            return True, (float(ret), float(ee))
        return True, (float(ret),)

    if report.eis is not None:
        rct = obs.objectives.get("charge_transfer_resistance_rct_ohm")
        rs = obs.objectives.get("solution_resistance_rs_ohm")
        if rct is None or not math.isfinite(rct) or rct < 0.0:
            return False, None
        if rs is not None and math.isfinite(rs) and rs >= 0.0:
            return True, (-float(rct), -float(rs))
        return True, (-float(rct),)

    if report.lsv is not None:
        esw = obs.objectives.get("electrochemical_stability_window_v")
        jc = obs.objectives.get("corrosion_current_jcorr_ma_cm2")
        if esw is None or not math.isfinite(esw) or esw < 0.0:
            return False, None
        if jc is not None and math.isfinite(jc) and jc >= 0.0:
            return True, (float(esw), -float(jc))
        return True, (float(esw),)

    if report.cv is not None:
        nuc = obs.objectives.get("nucleation_overpotential_mv")
        dep = obs.objectives.get("peak_separation_delta_ep_mv")
        vals: List[float] = []
        if nuc is not None and math.isfinite(nuc) and nuc >= 0.0:
            vals.append(-float(nuc))
        if dep is not None and math.isfinite(dep) and dep >= 0.0:
            vals.append(-float(dep))
        if not vals:
            return False, None
        return True, tuple(vals)

    score = cell.performance_score
    if score is not None and math.isfinite(float(score)):
        return True, (float(score),)
    return False, None


def _is_unspecified_electrolyte(val: Optional[str]) -> bool:
    if not val or not isinstance(val, str):
        return True
    low = val.strip().lower()
    return (not low) or ("unspecified" in low) or ("not reported" in low) or (low in {"none", "n/a", "unknown"})


def _resolve_formulation_inputs(
    extraction: Union[ExtractionResult, CandidateMolecule, ExtractedAdditive, Dict[str, Any]],
    *,
    published_conc_override: Optional[float] = None,
    published_unit_override: Optional[str] = None,
    parent_electrolyte_override: Optional[str] = None,
    additive_name_override: Optional[str] = None,
    smiles_override: Optional[str] = None,
    candidate_index: Optional[int] = None,
    esol_logs_override: Optional[float] = None,
    fallback_conc_mM: float = 15.0,
) -> Dict[str, Any]:
    """
    Single MW-aware formulation input & unit resolver across ExtractionResult, ExtractedAdditive,
    CandidateMolecule, and dict payloads (fixes A1-03 & A2-07).

    Never silently treats unconvertible non-molar units (`wt%`, `vol%`, molal `m`, `mg/mL` without MW)
    as `mM`: flags `unit_conversion_warning` and preserves original `(published_value, published_unit)`.
    """
    additive_name = ""
    smiles: Optional[str] = None
    mw: Optional[float] = None
    parent_electrolyte = "2 M ZnSO4"
    raw_conc_value: Any = None
    raw_conc_unit: Optional[str] = None
    raw_conc_text: Optional[str] = None
    resolved_esol_override: Optional[float] = esol_logs_override
    conc_reported_in_source = False

    # Allow ExtractionResult-shaped dicts to follow the canonical ExtractionResult branch
    if isinstance(extraction, dict) and (
        "additives" in extraction or "candidate_molecules" in extraction
    ) and "paper_metadata" in extraction:
        extraction = ExtractionResult.model_validate(extraction)

    if isinstance(extraction, ExtractionResult):
        if not extraction.additives and not extraction.candidate_molecules:
            raise ValueError("ExtractionResult contains no additives or candidate molecules.")

        # Determine base values from first additive (if present) or first candidate fallback
        base_name = ""
        base_smiles: Optional[str] = None
        base_mw: Optional[float] = None
        base_parent = "2 M ZnSO4"
        base_val: Any = None
        base_unit: Optional[str] = None
        base_raw_text: Optional[str] = None
        base_esol: Optional[float] = None

        if extraction.additives:
            first_add = extraction.additives[0]
            base_name = first_add.name
            base_smiles = first_add.smiles
            if first_add.optimal_concentration is not None and first_add.optimal_concentration.value is not None:
                base_val = first_add.optimal_concentration.value
                base_unit = first_add.optimal_concentration.unit
                base_raw_text = first_add.optimal_concentration.raw_text
            if first_add.battery_context is not None and not _is_unspecified_electrolyte(
                first_add.battery_context.baseline_electrolyte
            ):
                base_parent = str(first_add.battery_context.baseline_electrolyte)
            # Recover SMILES/MW from matching CandidateMolecule if missing on ExtractedAdditive
            if not base_smiles or base_mw is None:
                match_c = next(
                    (c for c in extraction.candidate_molecules if c.name.lower() == base_name.lower()),
                    None,
                )
                if match_c is not None:
                    base_smiles = base_smiles or match_c.smiles
                    if match_c.molecular_weight > 0.0:
                        base_mw = match_c.molecular_weight
        else:
            first_cand = extraction.candidate_molecules[0]
            base_name = first_cand.name
            base_smiles = first_cand.smiles
            base_mw = first_cand.molecular_weight if first_cand.molecular_weight > 0.0 else None
            base_esol = first_cand.logs
            if not _is_unspecified_electrolyte(first_cand.parent_baseline_electrolyte):
                base_parent = str(first_cand.parent_baseline_electrolyte)
            if first_cand.reported_concentration is not None:
                base_val = first_cand.reported_concentration
                base_unit = first_cand.reported_concentration_unit

        additive_name = base_name
        smiles = base_smiles
        mw = base_mw
        parent_electrolyte = base_parent
        raw_conc_value = base_val
        raw_conc_unit = base_unit
        raw_conc_text = base_raw_text
        if resolved_esol_override is None:
            resolved_esol_override = base_esol

        if candidate_index is not None:
            if candidate_index < 0 or candidate_index >= len(extraction.candidate_molecules):
                raise ValueError(
                    f"candidate_index {candidate_index} out of range "
                    f"({len(extraction.candidate_molecules)} candidates available)."
                )
            cand = extraction.candidate_molecules[candidate_index]
            additive_name = cand.name
            smiles = cand.smiles
            mw = cand.molecular_weight if cand.molecular_weight > 0.0 else None
            if resolved_esol_override is None:
                resolved_esol_override = cand.logs
            if not _is_unspecified_electrolyte(cand.parent_baseline_electrolyte):
                parent_electrolyte = str(cand.parent_baseline_electrolyte)
            if cand.reported_concentration is not None:
                raw_conc_value = cand.reported_concentration
                raw_conc_unit = cand.reported_concentration_unit
                raw_conc_text = None
        elif additive_name_override:
            ov_low = additive_name_override.strip().lower()
            matched_cand = next(
                (c for c in extraction.candidate_molecules if c.name.lower() == ov_low),
                None,
            )
            matched_add = next(
                (a for a in extraction.additives if a.name.lower() == ov_low),
                None,
            )
            if matched_cand is not None:
                additive_name = matched_cand.name
                smiles = matched_cand.smiles
                mw = matched_cand.molecular_weight if matched_cand.molecular_weight > 0.0 else None
                if resolved_esol_override is None:
                    resolved_esol_override = matched_cand.logs
                if not _is_unspecified_electrolyte(matched_cand.parent_baseline_electrolyte):
                    parent_electrolyte = str(matched_cand.parent_baseline_electrolyte)
                if matched_cand.reported_concentration is not None:
                    raw_conc_value = matched_cand.reported_concentration
                    raw_conc_unit = matched_cand.reported_concentration_unit
                    raw_conc_text = None
            elif matched_add is not None:
                additive_name = matched_add.name
                smiles = matched_add.smiles
                if matched_add.optimal_concentration is not None and matched_add.optimal_concentration.value is not None:
                    raw_conc_value = matched_add.optimal_concentration.value
                    raw_conc_unit = matched_add.optimal_concentration.unit
                    raw_conc_text = matched_add.optimal_concentration.raw_text
                if matched_add.battery_context is not None and not _is_unspecified_electrolyte(
                    matched_add.battery_context.baseline_electrolyte
                ):
                    parent_electrolyte = str(matched_add.battery_context.baseline_electrolyte)
            else:
                additive_name = str(additive_name_override)
                smiles = None
                mw = None

    elif isinstance(extraction, ExtractedAdditive):
        additive_name = extraction.name
        smiles = extraction.smiles
        if extraction.optimal_concentration is not None and extraction.optimal_concentration.value is not None:
            raw_conc_value = extraction.optimal_concentration.value
            raw_conc_unit = extraction.optimal_concentration.unit
            raw_conc_text = extraction.optimal_concentration.raw_text
        if extraction.battery_context is not None and not _is_unspecified_electrolyte(
            extraction.battery_context.baseline_electrolyte
        ):
            parent_electrolyte = str(extraction.battery_context.baseline_electrolyte)

    elif isinstance(extraction, CandidateMolecule):
        additive_name = extraction.name
        smiles = extraction.smiles
        mw = extraction.molecular_weight if extraction.molecular_weight > 0.0 else None
        if resolved_esol_override is None:
            resolved_esol_override = extraction.logs
        if not _is_unspecified_electrolyte(extraction.parent_baseline_electrolyte):
            parent_electrolyte = str(extraction.parent_baseline_electrolyte)
        if extraction.reported_concentration is not None:
            raw_conc_value = extraction.reported_concentration
            raw_conc_unit = extraction.reported_concentration_unit

    elif isinstance(extraction, dict):
        additive_name = str(
            extraction.get("name") or extraction.get("additive_name") or "Unknown Additive"
        )
        smiles = extraction.get("smiles")
        raw_mw = extraction.get("molecular_weight", extraction.get("mw"))
        if raw_mw is not None and not isinstance(raw_mw, bool):
            try:
                mw_f = float(raw_mw)
                if math.isfinite(mw_f) and mw_f > 0.0:
                    mw = mw_f
            except (TypeError, ValueError):
                mw = None
        if resolved_esol_override is None and extraction.get("logs") is not None:
            try:
                logs_f = float(extraction["logs"])
                if math.isfinite(logs_f):
                    resolved_esol_override = logs_f
            except (TypeError, ValueError):
                pass

        opt_c = extraction.get("optimal_concentration")
        if isinstance(opt_c, dict) and opt_c.get("value") is not None:
            raw_conc_value = opt_c.get("value")
            raw_conc_unit = opt_c.get("unit")
            raw_conc_text = opt_c.get("raw_text")
        elif opt_c is not None and not isinstance(opt_c, dict):
            raw_conc_value = opt_c
            raw_conc_unit = extraction.get("unit")
        elif extraction.get("reported_concentration") is not None:
            raw_conc_value = extraction.get("reported_concentration")
            raw_conc_unit = extraction.get("reported_concentration_unit") or extraction.get("unit")
        elif extraction.get("published_concentration") is not None:
            raw_conc_value = extraction.get("published_concentration")
            raw_conc_unit = extraction.get("published_unit") or extraction.get("unit") or "mM"
        elif extraction.get("published_conc_mM") is not None:
            raw_conc_value = extraction.get("published_conc_mM")
            raw_conc_unit = extraction.get("published_unit") or "mM"

        b_ctx = extraction.get("battery_context")
        if isinstance(b_ctx, dict) and not _is_unspecified_electrolyte(b_ctx.get("baseline_electrolyte")):
            parent_electrolyte = str(b_ctx["baseline_electrolyte"])
        elif not _is_unspecified_electrolyte(extraction.get("parent_electrolyte")):
            parent_electrolyte = str(extraction["parent_electrolyte"])
        elif not _is_unspecified_electrolyte(extraction.get("parent_baseline_electrolyte")):
            parent_electrolyte = str(extraction["parent_baseline_electrolyte"])
    else:
        raise TypeError(f"Unsupported extraction input type: {type(extraction).__name__}")

    # Apply explicit overrides with clear precedence
    if additive_name_override is not None:
        additive_name = str(additive_name_override)
    if smiles_override is not None:
        smiles = str(smiles_override)
        # Recompute MW from overridden SMILES rather than stale source MW
        mw = None
    if parent_electrolyte_override is not None and not _is_unspecified_electrolyte(parent_electrolyte_override):
        parent_electrolyte = str(parent_electrolyte_override)

    # Convert concentration using shared MW-aware resolver
    if published_conc_override is not None:
        conc_reported_in_source = True
        if published_unit_override and published_unit_override.strip().lower() != "mm":
            conc_mM, pub_raw, pub_unit, is_molar, unit_warn = resolve_concentration_to_mM(
                published_conc_override,
                published_unit_override,
                smiles=smiles,
                mw=mw,
                fallback_conc_mM=fallback_conc_mM,
            )
        else:
            conc_mM = float(published_conc_override)
            pub_raw = conc_mM
            pub_unit = "mM"
            is_molar = True
            unit_warn = None
    elif raw_conc_value is not None:
        conc_reported_in_source = True
        conc_mM, pub_raw, pub_unit, is_molar, unit_warn = resolve_concentration_to_mM(
            raw_conc_value,
            raw_conc_unit,
            smiles=smiles,
            mw=mw,
            raw_text=raw_conc_text,
            fallback_conc_mM=fallback_conc_mM,
        )
    else:
        conc_reported_in_source = False
        conc_mM = float(fallback_conc_mM)
        pub_raw = float(fallback_conc_mM)
        pub_unit = "mM"
        is_molar = False
        unit_warn = None

    return {
        "additive_name": additive_name or "Unknown Additive",
        "smiles": smiles,
        "published_conc_mM": conc_mM,
        "published_concentration_raw": pub_raw,
        "published_unit": pub_unit,
        "is_molar_converted": is_molar,
        "unit_conversion_warning": unit_warn,
        "is_baseline_unspecified": (not conc_reported_in_source) or bool(unit_warn),
        "reported_in_file": conc_reported_in_source and not bool(unit_warn),
        "parent_electrolyte": parent_electrolyte,
        "esol_logs_override": resolved_esol_override,
    }


def _extract_temperature_range_from_plan(plan: DoEPlan) -> Optional[Tuple[float, float]]:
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


def _compute_campaign_pareto_hypervolume(
    observations: Sequence[OptimizationObservation],
) -> Optional[float]:
    """Compute 2D Pareto hypervolume across viable observations (returns None if < 1 viable point)."""
    viable = [o for o in observations if o.status != "pending_cycling" and o.is_viable]
    if not viable:
        return None
    objectives = infer_objectives_from_observations(viable)
    if len(objectives) != 2:
        return None

    pts: List[List[float]] = []
    for obs in viable:
        v0 = objectives[0].extract_transformed(obs)
        v1 = objectives[1].extract_transformed(obs)
        if v0 is not None and v1 is not None:
            pts.append([objectives[0].sign * v0, objectives[1].sign * v1])
    if not pts:
        return None

    arr = np.asarray(pts, dtype=float)
    ref_vals: List[float] = []
    for j, spec in enumerate(objectives):
        if spec.ref_value is not None:
            ref_vals.append(spec.sign * float(spec.ref_value))
        else:
            col_min = float(np.min(arr[:, j]))
            span = max(float(np.ptp(arr[:, j])), abs(col_min) * 0.1, 1.0)
            ref_vals.append(col_min - 0.1 * span)
    ref = np.asarray(ref_vals, dtype=float)
    front = compute_pareto_front(arr)
    return round(float(compute_pareto_hypervolume(front, ref)), 4)


def create_benchmark_cycler_file(
    filepath: Union[str, Path],
    duration_hours: float = 100.0,
    short_at_hour: Optional[float] = 60.0,
    plateau_voltage_v: float = 0.035,
    current_ma: float = 1.13097,
    point_interval_s: float = 60.0,
    plating_stripping_period_s: float = 7200.0,
) -> Path:
    """
    Generate synthetic Zn||Zn symmetric cell cycling data in standard Landt/Arbin CSV format.

    Args:
        filepath: Destination path for the CSV file.
        duration_hours: Total nominal testing duration in hours.
        short_at_hour: Hour at which dendrite short-circuit flatline commences.
        plateau_voltage_v: Baseline stripping/plating plateau voltage magnitude (V).
        current_ma: Applied cycling current (mA). Standard ~1.131 mA for 1 mA/cm2 on 12mm disc.
        point_interval_s: Sampling interval in seconds (default 60s).
        plating_stripping_period_s: Full cycle period in seconds (default 7200s = 1h strip, 1h plate).

    Returns:
        Path to generated CSV file.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    total_seconds = int(duration_hours * 3600.0)
    times = np.arange(0, total_seconds, point_interval_s, dtype=float)
    half_period_s = plating_stripping_period_s / 2.0

    phase = (times % plating_stripping_period_s) < half_period_s
    current = np.where(phase, current_ma, -current_ma)
    voltage = np.where(phase, plateau_voltage_v, -plateau_voltage_v)

    seed_key = f"{path.name}_{duration_hours:.2f}_{short_at_hour or 0.0:.2f}_{plateau_voltage_v:.4f}"
    rng = np.random.default_rng(zlib.adler32(seed_key.encode("utf-8")))
    noise = rng.normal(0, 0.0005, size=len(times))
    voltage += noise

    if short_at_hour is not None:
        short_s = short_at_hour * 3600.0
        short_mask = times >= short_s
        voltage[short_mask] = 0.001 * np.where(phase[short_mask], 1.0, -1.0) + noise[short_mask] * 0.1

    capacity_step = (np.abs(current) * point_interval_s) / 3600.0
    cumulative_capacity = np.cumsum(capacity_step)

    lines = ["Time(s),Voltage(V),Current(mA),Capacity(mAh)\n"]
    lines.extend(
        f"{t:.1f},{v:.6f},{i:.4f},{c:.4f}\n"
        for t, v, i, c in zip(times, voltage, current, cumulative_capacity)
    )

    path.write_text("".join(lines), encoding="utf-8")
    return path


class MAPOrchestrator:
    """
    End-to-End Orchestrator for the autonomous Materials Acceleration Platform (MAP).
    Seamlessly links Discovery ➔ Constrained BO Formulation & Robotics ➔ Characterization.
    """

    def __init__(self, output_dir: Union[str, Path] = "./campaign_results"):
        self.output_dir = Path(output_dir)

        self.anchor_engine = ConcentrationAnchorEngine()
        self.doe_engine = DoEEngine()
        self.dispenser_engine = RoboticDispenserEngine()

    def run_discovery(
        self,
        query: Optional[str] = None,
        from_extraction: Optional[Union[str, Path]] = None,
        candidate_pool: Optional[List[Dict[str, str]]] = None,
        limit: int = 5,
    ) -> ExtractionResult:
        """
        Execute Phase 1 discovery or ingest an existing extraction JSON file.

        Iterates through `papers[:limit]` before falling back to curated ZIB additives,
        and computes real RDKit descriptors (with gated Delaney ESOL) on curated fallback
        molecules rather than fabricated placeholder constants (fixes A1-10).
        """
        if from_extraction:
            ext_path = Path(from_extraction)
            if not ext_path.is_file():
                raise FileNotFoundError(f"Extraction file not found: {ext_path}")
            with open(ext_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return ExtractionResult.model_validate(data)

        if not query:
            raise ValueError("Must provide either 'query' or 'from_extraction' to run discovery.")

        logger.info("Running autonomous literature discovery for query: '%s'", query)
        engine = LiteratureDiscoveryEngine(candidate_pool=candidate_pool)
        papers = engine.search_literature(query=query, limit=limit)

        # Iterate through all retrieved papers up to `limit` before falling back (fixes A1-10)
        if papers:
            for paper in papers[: max(1, int(limit))]:
                text = f"{paper.title or ''}\n{paper.abstract or ''}".strip()
                if not text:
                    continue
                try:
                    res = engine.process_paper_text(paper_metadata=paper, text=text)
                    if res.additives or res.candidate_molecules:
                        return res
                except Exception as exc:
                    logger.warning(
                        "Paper extraction encountered error on '%s': %s; trying next paper.",
                        paper.paper_id,
                        exc,
                    )

        # Curated fallback with real RDKit descriptors & domain-gated Delaney ESOL (fixes A1-10)
        logger.info("Semantic search returned no extractable additives; using curated ZIB additive pool.")
        q_lower = query.lower()
        q_tokens = [w for w in re.split(r"\W+", q_lower) if len(w) >= 2]
        matched = [
            m
            for m in CURATED_ZIB_ADDITIVES
            if q_lower in m["name"].lower()
            or any(w in m["name"].lower() for w in q_tokens)
        ]
        if not matched:
            matched = [m for m in CURATED_ZIB_ADDITIVES if not m.get("is_polymer") and m.get("smiles")][:3]

        # Prefer small-molecule entries with valid SMILES ahead of polymers
        matched_small = [m for m in matched if not m.get("is_polymer") and m.get("smiles")]
        ordered_matched = matched_small + [m for m in matched if m not in matched_small]

        candidates: List[CandidateMolecule] = []
        for item in ordered_matched:
            smi = (item.get("smiles") or "").strip()
            mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is not None and mol.GetNumAtoms() > 0:
                desc = compute_mol_descriptors(mol)
                formula = format_chem_formula(rdMolDescriptors.CalcMolFormula(mol))
                esol_note = (
                    f"Delaney ESOL LogS={desc['logs']:.2f}"
                    if desc["logs"] is not None
                    else f"Outside ESOL domain ({desc['esol_reason']})"
                )
                cand = CandidateMolecule(
                    name=item["name"],
                    smiles=smi,
                    similarity_score=1.0,
                    molecular_weight=desc["molecular_weight"],
                    logp=desc["logp"],
                    logs=desc["logs"],
                    tpsa=desc["tpsa"],
                    hbd=desc["hbd"],
                    hba=desc["hba"],
                    rotatable_bonds=desc["rotatable_bonds"],
                    chemical_formula=formula,
                    rationale=f"Selected from curated ZIB pool matching '{query}' (RDKit descriptors computed; {esol_note}).",
                    sdl_formulation_notes=(
                        f"Curated fallback baseline (not extracted from live paper); {esol_note}."
                    ),
                    parent_baseline_electrolyte="2 M ZnSO4",
                )
            else:
                cand = CandidateMolecule(
                    name=item["name"],
                    smiles="",
                    similarity_score=1.0,
                    molecular_weight=0.0,
                    logp=0.0,
                    logs=None,
                    tpsa=0.0,
                    hbd=0,
                    hba=0,
                    rotatable_bonds=0,
                    rationale=f"Selected from curated ZIB pool matching '{query}' (polymer / non-small-molecule; RDKit descriptors inapplicable).",
                    sdl_formulation_notes="Polydisperse polymer / macromolecule; verify experimental solubility before dispensing.",
                    parent_baseline_electrolyte="2 M ZnSO4",
                )
            candidates.append(cand)

        first = ordered_matched[0]
        first_smi = (first.get("smiles") or "").strip() or None
        first_mol = Chem.MolFromSmiles(first_smi) if first_smi else None
        first_fgs = detect_functional_groups(first_mol, first["name"])

        additives = [
            ExtractedAdditive(
                name=first["name"],
                smiles=first_smi,
                optimal_concentration=Concentration(
                    value=15.0,
                    unit="mM",
                    raw_text="15 mM (curated default baseline)",
                ),
                concentration_range_tested=[],
                functional_groups=first_fgs,
                primary_mechanisms=["Solvation modulation", "HER suppression"],
                mechanism_summary="Curated ZIB additive baseline (fallback when live literature extraction returned no additives).",
                battery_context=ZincIonBatteryContext(
                    baseline_electrolyte="2 M ZnSO4",
                    solvent="H2O",
                    anode_material="Zn foil",
                    cell_format="Symmetric",
                ),
                confidence_score=0.35,
                extraction_evidence="Curated ZIB additive pool fallback (not extracted from a retrieved publication).",
                extraction_method="curated_fallback",
                evidence_verified=False,
                data_origin="curated_fallback",
            )
        ]
        return ExtractionResult(
            paper_metadata=PaperMetadata(
                paper_id="curated_zib_database",
                title="Curated Aqueous Zinc-Ion Battery Additives Database (Fallback)",
                year=2024,
                data_origin="curated_fallback",
            ),
            additives=additives,
            candidate_molecules=candidates,
            extraction_summary=(
                f"Fallback curated pool selected {len(additives)} additive and "
                f"{len(candidates)} candidate(s) matching '{query}' with computed RDKit descriptors."
            ),
            source_type="curated_database",
            data_origin="curated_fallback",
        )

    def run_formulation(
        self,
        extraction: Union[ExtractionResult, CandidateMolecule, ExtractedAdditive, Dict[str, Any]],
        target_salt: str = "Zn(OTf)2",
        method: str = "lhs",
        num_samples: int = 9,
        rack_format: str = "24-vial rack",
        total_volume_uL: Optional[float] = None,
        additive_stock_conc_mM: Optional[float] = None,
        salt_stock_conc_M: Optional[float] = None,
        published_conc_override: Optional[float] = None,
        published_unit_override: Optional[str] = None,
        parent_electrolyte_override: Optional[str] = None,
        additive_name_override: Optional[str] = None,
        smiles_override: Optional[str] = None,
        candidate_index: Optional[int] = None,
        salt_range_override: Optional[List[float]] = None,
        temperature_range: Optional[List[float]] = None,
        ccd_center_points: int = 3,
        alpha_mode: str = "orthogonal",
        esol_logs_override: Optional[float] = None,
        constraints: Optional[FormulationConstraints] = None,
        min_pipette_uL: float = 5.0,
        seed: int = 42,
        deck_slot: int = 1,
        aspiration_rate_ul_s: Optional[float] = None,
        dispense_rate_ul_s: Optional[float] = None,
    ) -> Tuple[DoEPlan, DispensingSchedule]:
        """
        Execute Phase 2: MW-aware unit resolution, salt-aware anchoring, constrained DoE/BO matrix,
        and robotic dispensing schedule (fixes A1-03 & A2-07).
        """
        resolved = _resolve_formulation_inputs(
            extraction=extraction,
            published_conc_override=published_conc_override,
            published_unit_override=published_unit_override,
            parent_electrolyte_override=parent_electrolyte_override,
            additive_name_override=additive_name_override,
            smiles_override=smiles_override,
            candidate_index=candidate_index,
            esol_logs_override=esol_logs_override,
            fallback_conc_mM=15.0,
        )

        # 1. Salt-Aware Concentration Anchoring & Delaney ESOL Capping
        anchor = self.anchor_engine.calculate_anchor(
            additive_name=resolved["additive_name"],
            published_conc_mM=resolved["published_conc_mM"],
            parent_electrolyte=resolved["parent_electrolyte"],
            target_electrolyte=target_salt,
            smiles=resolved["smiles"],
            esol_logs_override=resolved["esol_logs_override"],
            is_baseline_unspecified=resolved["is_baseline_unspecified"],
            reported_in_file=resolved["reported_in_file"],
            published_unit=resolved["published_unit"],
            published_concentration_raw=resolved["published_concentration_raw"],
            unit_conversion_warning=resolved["unit_conversion_warning"],
        )

        # Normalize rack format early so volume passed to constraints matches dispenser default
        canonical_rf, _, _, default_vol_uL = normalize_rack_format(rack_format)
        eff_total_vol = float(total_volume_uL) if total_volume_uL is not None else default_vol_uL

        # 2. Multi-Factor DoE / BO Formulation Matrix (LHS / Sobol / CCD / Bayesian)
        plan = self.doe_engine.create_plan(
            anchor=anchor,
            method=method,
            num_samples=num_samples,
            seed=seed,
            salt_range_override=salt_range_override,
            temperature_range=temperature_range,
            ccd_center_points=ccd_center_points,
            alpha_mode=alpha_mode,
            constraints=constraints,
            additive_stock_conc_mM=additive_stock_conc_mM,
            salt_stock_conc_M=salt_stock_conc_M,
            total_volume_uL=eff_total_vol,
            min_pipette_uL=min_pipette_uL,
        )

        # 3. Robotic Liquid Handling Schedule
        schedule = self.dispenser_engine.generate_schedule(
            plan=plan,
            rack_format=canonical_rf,
            total_volume_uL=eff_total_vol,
            additive_stock_conc_mM=additive_stock_conc_mM,
            salt_stock_conc_M=salt_stock_conc_M,
            deck_slot=deck_slot,
            aspiration_rate_ul_s=aspiration_rate_ul_s,
            dispense_rate_ul_s=dispense_rate_ul_s,
            min_pipette_uL=min_pipette_uL,
        )

        return plan, schedule

    def run_analysis(
        self,
        data_source: Union[str, Path],
        technique: str = "auto",
        area_cm2: float = 1.13097,
        sample_id: Optional[str] = None,
        file_source: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
        active_mass_mg: Optional[float] = None,
        drop_rest_min: Optional[float] = None,
        no_html: bool = False,
    ) -> ElectrochemicalAnalysisReport:
        """
        Execute Phase 3: ingest cycler data, normalize, analyze failure modes, and generate reports.
        """
        if area_cm2 <= 0.0 or not math.isfinite(float(area_cm2)):
            raise ValueError(f"area_cm2 must be a finite positive number, got {area_cm2!r}")

        dest_dir = Path(output_dir) if output_dir else self.output_dir
        dest_dir.mkdir(parents=True, exist_ok=True)

        report = run_analysis(
            filepath=data_source,
            technique_str=technique,
            area_cm2=area_cm2,
            active_mass_mg=active_mass_mg,
            drop_rest_min=drop_rest_min,
            output_dir=dest_dir,
            no_html=no_html,
            sample_id=sample_id,
            file_source=file_source,
        )

        if sample_id:
            report.sample_id = sample_id

        return report

    def _evaluate_batch(
        self,
        plan: DoEPlan,
        schedule: DispensingSchedule,
        *,
        iteration_round: int,
        target_dir: Path,
        cycler_data: Optional[Union[str, Path]] = None,
        use_benchmark: bool = False,
        oracle: Optional[SyntheticElectrolyteOracle] = None,
        assigned_files: Optional[Set[Path]] = None,
        technique: str = "galvanostatic_symmetric",
        area_cm2: float = 1.13097,
        active_mass_mg: Optional[float] = None,
        drop_rest_min: Optional[float] = None,
        no_html: bool = False,
        progress_callback: Optional[ProgressCallback] = None,
        total_rounds: int = 1,
    ) -> Tuple[List[FormulatedCellResult], List[OptimizationObservation]]:
        """
        Evaluate a planned/dispensed batch through Phase 3 using either real experimental cycler
        files or the stationary `SyntheticElectrolyteOracle` (fixes A1-01, A1-05, A1-07).
        """
        if cycler_data is not None and use_benchmark:
            raise ValueError(
                "Cannot combine real experimental 'cycler_data' with synthetic 'use_benchmark=True'. "
                "Disable 'use_benchmark' when evaluating experimental cycler files so real and "
                "synthetic observations are never silently mixed."
            )

        cd_path: Optional[Path] = Path(cycler_data) if cycler_data is not None else None
        dir_files: Optional[List[Path]] = None
        claimed: Set[Path] = assigned_files if assigned_files is not None else set()
        batch_size = len(schedule.vials)

        if cd_path is not None:
            if not cd_path.exists():
                raise FileNotFoundError(f"Cycler data path not found: {cd_path}")
            if cd_path.is_file():
                if cd_path.suffix.lower() not in SUPPORTED_CYCLER_EXTENSIONS:
                    raise ValueError(
                        f"Unsupported cycler file extension '{cd_path.suffix}' for '{cd_path.name}'."
                    )
                if batch_size > 1:
                    matches_any = any(
                        _token_matches_stem(
                            (plan.formulations[idx].sample_id if idx < len(plan.formulations) else v.vial_id),
                            cd_path.stem,
                        )
                        or _token_matches_stem(v.vial_id, cd_path.stem)
                        for idx, v in enumerate(schedule.vials)
                    )
                    if not matches_any:
                        raise ValueError(
                            f"Cannot assign single cycler file '{cd_path.name}' unambiguously across "
                            f"{batch_size} distinct vials; supply a directory of per-sample files or "
                            f"name the file with a boundary-delimited sample_id/vial_id."
                        )
            elif cd_path.is_dir():
                dir_files = _list_supported_cycler_files(cd_path)

        cycler_dir = target_dir / "cycler_data"
        if use_benchmark:
            cycler_dir.mkdir(parents=True, exist_ok=True)

        cell_results: List[FormulatedCellResult] = []
        observations: List[OptimizationObservation] = []

        for i, vial in enumerate(schedule.vials):
            form_pt = plan.formulations[i] if i < len(plan.formulations) else None
            sample_id = form_pt.sample_id if form_pt else (vial.sample_id or vial.vial_id)
            point_type = form_pt.point_type if form_pt else ("adaptive" if iteration_round > 0 else "center")
            temp_c = form_pt.temperature_C if form_pt else vial.temperature_C
            vial_id = vial.vial_id

            report: Optional[ElectrochemicalAnalysisReport] = None
            performance_score: Optional[float] = None
            cycler_file: Optional[Path] = None
            oracle_eval: Optional[OracleEvaluation] = None
            data_origin = "pending"
            source_sha256: Optional[str] = None
            source_path_str: Optional[str] = None

            if cd_path is not None:
                cycler_file = _resolve_cycler_file_for_vial(
                    cd_path=cd_path,
                    sample_id=sample_id,
                    vial_id=vial_id,
                    assigned_files=claimed,
                    batch_size=batch_size,
                    dir_files=dir_files,
                )
                if cycler_file is not None:
                    data_origin = "experimental_file"
                    source_sha256 = _sha256_file(cycler_file)
                    source_path_str = str(cycler_file.resolve())
            elif use_benchmark:
                if oracle is None:
                    raise ValueError("SyntheticElectrolyteOracle must be provided when use_benchmark=True.")
                cycler_file = cycler_dir / f"{sample_id}_{vial_id}_oracle_cycling.csv"
                cycler_file, oracle_eval = oracle.write_cycler_csv(
                    filepath=cycler_file,
                    additive_conc_mM=vial.additive_conc_mM,
                    salt_conc_M=vial.salt_conc_M,
                    temperature_C=temp_c,
                )
                data_origin = "synthetic_oracle"
                source_sha256 = _sha256_file(cycler_file)
                source_path_str = str(cycler_file.resolve())

            if cycler_file is not None and cycler_file.exists():
                try:
                    report = self.run_analysis(
                        data_source=cycler_file,
                        technique=technique,
                        area_cm2=area_cm2,
                        sample_id=sample_id,
                        file_source=cycler_file.name,
                        output_dir=target_dir,
                        active_mass_mg=active_mass_mg,
                        drop_rest_min=drop_rest_min,
                        no_html=no_html,
                    )
                    performance_score = compute_cell_performance_score(report)

                    report.summary_metrics.update({
                        "sample_id": sample_id,
                        "vial_id": vial.vial_id,
                        "point_type": point_type,
                        "additive_conc_mM": vial.additive_conc_mM,
                        "salt_conc_M": vial.salt_conc_M,
                        "rack_format": vial.rack_format,
                        "well_coordinate": f"{vial.row}{vial.col}",
                        "slot": vial.slot,
                        "aspiration_rate_ul_s": vial.aspiration_rate_ul_s,
                        "dispense_rate_ul_s": vial.dispense_rate_ul_s,
                        "iteration_round": iteration_round,
                        "data_origin": data_origin,
                    })
                    if report.processed_data is not None:
                        report.processed_data.metadata.update({
                            "sample_id": sample_id,
                            "vial_id": vial.vial_id,
                            "point_type": point_type,
                            "additive_conc_mM": vial.additive_conc_mM,
                            "salt_conc_M": vial.salt_conc_M,
                            "iteration_round": iteration_round,
                            "data_origin": data_origin,
                        })
                except Exception as exc:
                    logger.error("Failed to analyze cycler file '%s': %s", cycler_file, exc)

            cell_meta: Dict[str, Any] = {
                "additive_stock_uL": vial.additive_stock_uL,
                "salt_stock_uL": vial.salt_stock_uL,
                "water_uL": vial.water_uL,
                "is_feasible": vial.is_feasible,
                "warnings": list(vial.warnings),
                "data_origin": data_origin,
            }
            if cycler_file is not None:
                cell_meta["source_filename"] = cycler_file.name
                if source_path_str is not None:
                    cell_meta["source_path"] = source_path_str
                if source_sha256 is not None:
                    cell_meta["source_sha256"] = source_sha256
            if oracle_eval is not None:
                cell_meta["oracle_is_censored"] = oracle_eval.is_censored
                cell_meta["oracle_failure_mode"] = oracle_eval.failure_mode
                cell_meta["oracle_protocol_max_hours"] = oracle_eval.protocol_max_hours

            cell = FormulatedCellResult(
                sample_id=sample_id,
                vial_id=vial.vial_id,
                point_type=point_type,
                rack_format=vial.rack_format,
                row=vial.row,
                col=vial.col,
                slot=vial.slot,
                aspiration_rate_ul_s=vial.aspiration_rate_ul_s,
                dispense_rate_ul_s=vial.dispense_rate_ul_s,
                additive_conc_mM=vial.additive_conc_mM,
                salt_conc_M=vial.salt_conc_M,
                target_volume_uL=vial.target_volume_uL,
                temperature_C=temp_c,
                analysis_report=report,
                performance_score=performance_score,
                status="completed" if report is not None else "pending_cycling",
                data_origin=data_origin,
                iteration_round=iteration_round,
                metadata=cell_meta,
            )

            censor_thresh = (
                oracle.protocol_max_hours * 0.95
                if (oracle is not None and data_origin == "synthetic_oracle")
                else None
            )
            obs = OptimizationObservation.from_cell_result(
                cell,
                data_origin=data_origin,
                source_filename=cycler_file.name if cycler_file is not None else None,
                source_sha256=source_sha256,
                censor_threshold_hours=censor_thresh,
            )
            cell.metadata["is_viable"] = obs.is_viable
            cell.metadata["is_censored"] = obs.is_censored
            cell.metadata["failure_mode"] = obs.failure_mode

            cell_results.append(cell)
            observations.append(obs)

            _emit_progress(
                progress_callback,
                iteration_round,
                total_rounds,
                {
                    "phase": "evaluation",
                    "sample_id": sample_id,
                    "vial_id": vial_id,
                    "cell_index": i + 1,
                    "batch_size": batch_size,
                    "status": obs.status,
                    "is_viable": obs.is_viable,
                    "is_censored": obs.is_censored,
                    "performance_score": performance_score,
                    "data_origin": data_origin,
                    "progress_fraction": min(
                        0.95,
                        (iteration_round + 0.35 + 0.60 * ((i + 1) / max(batch_size, 1)))
                        / max(total_rounds, 1),
                    ),
                    "message": (
                        f"Round {iteration_round}: evaluated {sample_id} ({vial_id}) "
                        f"[{i + 1}/{batch_size}] — status={obs.status}"
                    ),
                },
            )

        return cell_results, observations

    def compute_pareto_frontier(
        self,
        cells: List[FormulatedCellResult],
    ) -> Tuple[List[FormulatedCellResult], Optional[FormulatedCellResult]]:
        """
        Identify multi-objective Pareto-optimal candidates and champion cell (fixes A1-05).

        - Gates strictly against failed / Cycle-1 shorted / non-viable cells (`is_viable == False`
          can NEVER enter the Pareto frontier or become `best_candidate`).
        - Uses object identity (`c1 is c2`) rather than O(T) deep Pydantic equality (`c1 == c2`).
        - Sanitizes `None`, `NaN`, `inf`, and negative overpotentials cleanly.
        - Supports symmetric, asymmetric, full-cell, EIS, LSV, and CV techniques.
        """
        for c in cells:
            c.is_pareto_optimal = False

        eligible: List[Tuple[FormulatedCellResult, Tuple[float, ...]]] = []
        for c in cells:
            is_ok, vec = _extract_pareto_vector(c)
            if is_ok and vec is not None:
                eligible.append((c, vec))

        if not eligible:
            return [], None

        pareto_candidates: List[FormulatedCellResult] = []
        for c1, v1 in eligible:
            is_dominated = False
            for c2, v2 in eligible:
                if c1 is c2:
                    continue
                if len(v1) != len(v2):
                    continue
                if all(b >= a for a, b in zip(v1, v2)) and any(b > a for a, b in zip(v1, v2)):
                    is_dominated = True
                    break
            if not is_dominated:
                c1.is_pareto_optimal = True
                pareto_candidates.append(c1)

        frontier = pareto_candidates if pareto_candidates else [c for c, _ in eligible]
        best_cand = max(
            frontier,
            key=lambda c: (
                float(c.performance_score)
                if (c.performance_score is not None and math.isfinite(float(c.performance_score)))
                else float("-inf")
            ),
        )
        return pareto_candidates, best_cand

    # =========================================================================
    # Decoupled Wet-Lab Ask/Tell & Portable Snapshot APIs
    # =========================================================================

    def suggest_next_batch(
        self,
        anchor: ConcentrationAnchor,
        observations: Sequence[Union[OptimizationObservation, FormulatedCellResult, Dict[str, Any]]],
        constraints: Optional[FormulationConstraints] = None,
        batch_size: int = 3,
        al_strategy: str = "balanced",
        existing_vials: Optional[List[RoboticVial]] = None,
        *,
        iteration_round: Optional[int] = None,
        seed: int = 42,
        rack_format: str = "24-vial rack",
        total_volume_uL: Optional[float] = None,
        additive_stock_conc_mM: Optional[float] = None,
        salt_stock_conc_M: Optional[float] = None,
        deck_slot: int = 1,
        aspiration_rate_ul_s: Optional[float] = None,
        dispense_rate_ul_s: Optional[float] = None,
        initial_vial_offset: int = 0,
        start_sample_index: Optional[int] = None,
        objectives: Optional[Sequence[Union[ObjectiveSpec, Dict[str, Any]]]] = None,
        min_dist_norm: float = 0.03,
        kernel_factory: Optional[Any] = None,
        min_pipette_uL: float = 5.0,
    ) -> Tuple[DoEPlan, DispensingSchedule, BODiagnostics]:
        """
        Decoupled Wet-Lab **Ask** step: propose the next BO formulation batch & OT-2 dispensing
        schedule from accumulated experimental `observations` without forcing immediate Phase 3 cycling.

        Returns:
            `(next_plan, next_schedule, bo_diagnostics)`
        """
        slim_obs = _coerce_prior_observations(observations)
        resolved_objectives: Optional[List[ObjectiveSpec]] = None
        if objectives is not None and len(objectives) > 0:
            resolved_objectives = [
                obj if isinstance(obj, ObjectiveSpec) else ObjectiveSpec.model_validate(obj)
                for obj in objectives
            ]
        resolved_round = (
            int(iteration_round)
            if iteration_round is not None
            else (max((o.iteration_round for o in slim_obs), default=-1) + 1 if slim_obs else 0)
        )
        resolved_start_idx = (
            int(start_sample_index)
            if start_sample_index is not None
            else _next_sample_index(slim_obs, existing_vials)
        )

        canonical_rf, _, _, default_vol_uL = normalize_rack_format(rack_format)

        if constraints is not None:
            active_constraints = constraints
            eff_total_vol = (
                float(total_volume_uL)
                if total_volume_uL is not None
                else float(constraints.total_volume_uL)
            )
            eff_add_stock = (
                additive_stock_conc_mM
                if additive_stock_conc_mM is not None
                else constraints.additive_stock_conc_mM
            )
            eff_salt_stock = (
                salt_stock_conc_M
                if salt_stock_conc_M is not None
                else constraints.salt_stock_conc_M
            )
            eff_min_pip = float(constraints.min_pipette_uL)
        else:
            profile = CANONICAL_ELECTROLYTE_PROFILES.get(
                anchor.target_electrolyte_salt, CANONICAL_ELECTROLYTE_PROFILES["ZnSO4"]
            )
            salt_range = (
                float(profile["molarity_range"][0]),
                float(profile["molarity_range"][1]),
            )
            eff_total_vol = float(total_volume_uL) if total_volume_uL is not None else default_vol_uL
            eff_add_stock = additive_stock_conc_mM
            eff_salt_stock = salt_stock_conc_M
            eff_min_pip = float(min_pipette_uL)
            has_stocks = (eff_add_stock is not None) or (eff_salt_stock is not None)
            active_constraints = _build_locked_constraints(
                anchor=anchor,
                salt_range=salt_range,
                additive_stock_conc_mM=eff_add_stock,
                salt_stock_conc_M=eff_salt_stock,
                total_volume_uL=eff_total_vol,
                min_pipette_uL=eff_min_pip,
                enforce_stock_balance=has_stocks,
                enforce_min_pipette=has_stocks,
            )

        next_plan = self.doe_engine.generate_adaptive_plan(
            anchor=anchor,
            prior_results=slim_obs,
            num_samples=batch_size,
            iteration_round=resolved_round,
            seed=seed,
            start_sample_index=resolved_start_idx,
            al_strategy=al_strategy,
            constraints=active_constraints,
            objectives=resolved_objectives,
            min_dist_norm=min_dist_norm,
            kernel_factory=kernel_factory,
        )

        raw_diag = next_plan.metadata.get("bo_diagnostics")
        bo_diagnostics = (
            BODiagnostics.model_validate(raw_diag)
            if isinstance(raw_diag, dict)
            else BODiagnostics(iteration_round=resolved_round, strategy=al_strategy)
        )

        next_schedule = self.dispenser_engine.generate_schedule(
            plan=next_plan,
            rack_format=canonical_rf,
            total_volume_uL=eff_total_vol,
            additive_stock_conc_mM=eff_add_stock,
            salt_stock_conc_M=eff_salt_stock,
            deck_slot=deck_slot,
            aspiration_rate_ul_s=aspiration_rate_ul_s,
            dispense_rate_ul_s=dispense_rate_ul_s,
            initial_vial_offset=initial_vial_offset,
            existing_vials=existing_vials,
            iteration_round=resolved_round,
            min_pipette_uL=eff_min_pip,
        )

        return next_plan, next_schedule, bo_diagnostics

    def export_campaign_snapshot(
        self,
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
            resolved_campaign_id = campaign_id or campaign.campaign_id
            resolved_target_salt = target_salt or campaign.target_salt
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
                _coerce_prior_observations(observations)
                if observations is not None
                else (
                    list(campaign.observations)
                    if campaign.observations
                    else _coerce_prior_observations(campaign.cell_results)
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
            resolved_round = campaign.iteration_round
            resolved_total_iters = campaign.total_iterations
            resolved_history = list(history) if history is not None else list(campaign.history)
            resolved_disc = (
                dict(discovery_summary)
                if discovery_summary is not None
                else dict(campaign.discovery_summary)
            )
            resolved_meta = dict(campaign.metadata)
            if metadata:
                resolved_meta.update(metadata)
            resolved_strategy = al_strategy or str(resolved_meta.get("al_strategy") or "balanced")
        else:
            if anchor is None:
                raise ValueError(
                    "Must provide either 'campaign' or 'anchor' to export_campaign_snapshot()."
                )
            resolved_anchor = anchor
            resolved_target_salt = target_salt or anchor.target_electrolyte_salt
            resolved_campaign_id = campaign_id or (
                f"WETLAB_{_slugify_token(resolved_target_salt)}_{uuid.uuid4().hex[:6]}"
            )
            resolved_plans = list(round_plans) if round_plans is not None else []
            resolved_schedules = list(round_schedules) if round_schedules is not None else []
            resolved_obs = _coerce_prior_observations(observations) if observations is not None else []
            resolved_constraints = constraints
            resolved_round = max(
                [p.iteration_round for p in resolved_plans]
                + [o.iteration_round for o in resolved_obs],
                default=0,
            )
            resolved_total_iters = max(len(resolved_plans), resolved_round + 1, 1)
            resolved_history = list(history) if history is not None else []
            resolved_disc = dict(discovery_summary) if discovery_summary is not None else {}
            resolved_meta = dict(metadata) if metadata is not None else {}
            resolved_strategy = al_strategy or "balanced"

        # Guarantee all plans inside snapshot carry only slim OptimizationObservations
        slim_plans: List[DoEPlan] = []
        for p in resolved_plans:
            p_copy = p.model_copy(deep=True)
            p_copy.prior_observations = _coerce_prior_observations(p_copy.prior_observations)
            slim_plans.append(p_copy)

        serialized_objectives: List[Dict[str, Any]] = []
        if objectives is not None:
            for obj in objectives:
                if isinstance(obj, ObjectiveSpec):
                    serialized_objectives.append(obj.model_dump(mode="json"))
                elif isinstance(obj, dict):
                    serialized_objectives.append(dict(obj))

        snapshot = WetLabCampaignSnapshot(
            exported_at=datetime.now(timezone.utc).isoformat(),
            campaign_id=resolved_campaign_id,
            target_salt=resolved_target_salt,
            anchor=resolved_anchor.model_copy(deep=True),
            constraints=resolved_constraints.model_copy(deep=True) if resolved_constraints is not None else None,
            observations=[o.model_copy(deep=True) for o in resolved_obs],
            round_plans=slim_plans,
            round_schedules=[s.model_copy(deep=True) for s in resolved_schedules],
            objectives=serialized_objectives,
            al_strategy=resolved_strategy,
            iteration_round=resolved_round,
            total_iterations=resolved_total_iters,
            history=resolved_history,
            discovery_summary=resolved_disc,
            metadata=resolved_meta,
        )

        payload = snapshot.model_dump(mode="json")
        if filepath is not None:
            out_path = Path(filepath)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            logger.info("Wet-lab campaign snapshot exported to: %s", out_path)

        return payload

    def import_campaign_snapshot(
        self,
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

    # =========================================================================
    # Full Campaign & Multi-Round Closed-Loop BO Orchestration
    # =========================================================================

    def run_full_campaign(
        self,
        query: Optional[str] = None,
        from_extraction: Optional[Union[str, Path]] = None,
        additive_name: Optional[str] = None,
        published_conc_mM: Optional[float] = None,
        smiles: Optional[str] = None,
        parent_electrolyte: Optional[str] = None,
        target_salt: str = "Zn(OTf)2",
        doe_method: str = "lhs",
        num_samples: int = 9,
        rack_format: str = "24-vial rack",
        total_volume_uL: Optional[float] = None,
        additive_stock_conc_mM: Optional[float] = None,
        salt_stock_conc_M: Optional[float] = None,
        cycler_data: Optional[Union[str, Path]] = None,
        use_benchmark: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
        seed: int = 42,
        technique: str = "galvanostatic_symmetric",
        area_cm2: float = 1.13097,
        active_mass_mg: Optional[float] = None,
        drop_rest_min: Optional[float] = None,
        no_html: bool = False,
        oracle: Optional[SyntheticElectrolyteOracle] = None,
        oracle_protocol_max_hours: float = 180.0,
        min_pipette_uL: float = 5.0,
        enforce_stock_balance: bool = True,
        enforce_min_pipette: bool = True,
        progress_callback: Optional[ProgressCallback] = None,
        _total_rounds_hint: int = 1,
    ) -> CampaignResult:
        """
        Execute Round 0 end-to-end MAP campaign across all three phases:
        Phase 1 (Discovery) ➔ Phase 2 (Formulation & Dispensing) ➔ Phase 3 (Analysis & Reporting).
        """
        if cycler_data is not None and use_benchmark:
            raise ValueError(
                "Cannot combine real experimental 'cycler_data' with synthetic 'use_benchmark=True'."
            )

        target_dir = Path(output_dir) if output_dir else self.output_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        campaign_id = f"CAMP_{_slugify_token(target_salt)}_{uuid.uuid4().hex[:6]}"
        logger.info("Starting End-to-End MAP Campaign: %s", campaign_id)

        _emit_progress(
            progress_callback,
            0,
            _total_rounds_hint,
            {
                "phase": "discovery",
                "stage": "start",
                "campaign_id": campaign_id,
                "progress_fraction": 0.05 / max(_total_rounds_hint, 1),
                "message": "Phase 1: Resolving additive discovery input & physicochemical baseline...",
            },
        )

        # -------------------------------------------------------------
        # Phase 1: Discovery & Literature Mining
        # -------------------------------------------------------------
        extraction: Any = None
        discovery_summary: Dict[str, Any] = {}

        if from_extraction:
            extraction = self.run_discovery(from_extraction=from_extraction)
            discovery_summary = {
                "source": str(from_extraction),
                "title": extraction.paper_metadata.title,
                "additives_found": len(extraction.additives),
                "candidates_found": len(extraction.candidate_molecules),
            }
            if additive_name:
                discovery_summary["override_additive_name"] = additive_name
            if published_conc_mM is not None:
                discovery_summary["override_published_conc_mM"] = published_conc_mM
            if parent_electrolyte is not None:
                discovery_summary["override_parent_electrolyte"] = parent_electrolyte
        elif query:
            extraction = self.run_discovery(query=query)
            discovery_summary = {
                "query": query,
                "title": extraction.paper_metadata.title,
                "additives_found": len(extraction.additives),
                "candidates_found": len(extraction.candidate_molecules),
                "data_origin": extraction.data_origin,
            }
        elif additive_name and published_conc_mM is not None:
            effective_parent = parent_electrolyte or "2 M ZnSO4"
            extraction = {
                "name": additive_name,
                "published_concentration": published_conc_mM,
                "published_unit": "mM",
                "parent_electrolyte": effective_parent,
                "smiles": smiles,
            }
            discovery_summary = {
                "manual_input": True,
                "additive_name": additive_name,
                "published_concentration_mM": published_conc_mM,
                "parent_electrolyte": effective_parent,
            }
        else:
            raise ValueError(
                "Either provide extraction data (via 'from_extraction' or 'query') "
                "or both 'additive_name' and 'published_conc_mM'."
            )

        # -------------------------------------------------------------
        # Phase 2: Formulation Optimization & Robotic Dispensing
        # -------------------------------------------------------------
        logger.info("Executing Phase 2: Design of Experiments & Dispensing Schedule Generator")
        _emit_progress(
            progress_callback,
            0,
            _total_rounds_hint,
            {
                "phase": "formulation",
                "stage": "start",
                "method": doe_method,
                "num_samples": num_samples,
                "progress_fraction": 0.20 / max(_total_rounds_hint, 1),
                "message": f"Round 0: Planning {num_samples}-point {doe_method.upper()} matrix for {target_salt}...",
            },
        )

        # Pass parent_electrolyte ONLY when explicitly provided by caller (fixes A1-13)
        plan, schedule = self.run_formulation(
            extraction=extraction,
            target_salt=target_salt,
            method=doe_method,
            num_samples=num_samples,
            rack_format=rack_format,
            total_volume_uL=total_volume_uL,
            additive_stock_conc_mM=additive_stock_conc_mM,
            salt_stock_conc_M=salt_stock_conc_M,
            published_conc_override=published_conc_mM,
            parent_electrolyte_override=parent_electrolyte,
            additive_name_override=additive_name,
            smiles_override=smiles,
            min_pipette_uL=min_pipette_uL,
            seed=seed,
        )

        # Lock Round 0 deck stocks & feasibility bounds into campaign FormulationConstraints (fixes A1-04)
        locked_constraints = _build_locked_constraints(
            anchor=plan.anchor,
            salt_range=(
                float(plan.target_salt_molarity_range[0]),
                float(plan.target_salt_molarity_range[1]),
            ),
            temperature_range=_extract_temperature_range_from_plan(plan),
            additive_stock_conc_mM=schedule.additive_stock_conc_mM,
            salt_stock_conc_M=schedule.salt_stock_conc_M,
            total_volume_uL=schedule.total_volume_per_vial_uL,
            min_pipette_uL=min_pipette_uL,
            enforce_stock_balance=enforce_stock_balance,
            enforce_min_pipette=enforce_min_pipette,
        )

        # Write Phase 2 artifacts
        (target_dir / "doe_plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        (target_dir / "dispensing_schedule.json").write_text(
            schedule.model_dump_json(indent=2), encoding="utf-8"
        )

        # Construct stationary oracle once from locked constraints + seed (fixes A1-01)
        active_oracle = oracle
        if use_benchmark and active_oracle is None:
            active_oracle = SyntheticElectrolyteOracle.from_constraints(
                constraints=locked_constraints,
                solubility_limit_mM=plan.anchor.solubility_limit_mM,
                protocol_max_hours=oracle_protocol_max_hours,
                seed=seed,
            )

        # -------------------------------------------------------------
        # Phase 3: Characterization, Windowing & Aggregation
        # -------------------------------------------------------------
        logger.info("Executing Phase 3: Electrochemical Characterization & Ingestion")
        cell_results, observations = self._evaluate_batch(
            plan=plan,
            schedule=schedule,
            iteration_round=0,
            target_dir=target_dir,
            cycler_data=cycler_data,
            use_benchmark=use_benchmark,
            oracle=active_oracle,
            assigned_files=set(),
            technique=technique,
            area_cm2=area_cm2,
            active_mass_mg=active_mass_mg,
            drop_rest_min=drop_rest_min,
            no_html=no_html,
            progress_callback=progress_callback,
            total_rounds=_total_rounds_hint,
        )

        pareto_candidates, best_cand = self.compute_pareto_frontier(cell_results)
        hv_r0 = _compute_campaign_pareto_hypervolume(observations)
        n_viable_r0 = sum(1 for o in observations if o.status != "pending_cycling" and o.is_viable)

        round0_history_entry: Dict[str, Any] = {
            "iteration_round": 0,
            "method": plan.method,
            "new_samples": len(cell_results),
            "total_cells": len(cell_results),
            "n_viable": n_viable_r0,
            "n_pareto": len(pareto_candidates),
            "pareto_hypervolume": hv_r0,
            "best_sample_id": best_cand.sample_id if best_cand else None,
            "best_score": best_cand.performance_score if best_cand else None,
        }

        campaign = CampaignResult(
            campaign_id=campaign_id,
            target_salt=target_salt,
            discovery_summary=discovery_summary,
            formulation_plan=plan,
            formulation_plans=[plan],
            dispensing_schedule=schedule,
            dispensing_schedules=[schedule.model_copy(deep=True)],
            cell_results=cell_results,
            observations=observations,
            constraints=locked_constraints,
            pareto_optimal_candidates=pareto_candidates,
            pareto_sample_ids=[c.sample_id for c in pareto_candidates],
            best_candidate=best_cand,
            best_sample_id=best_cand.sample_id if best_cand else None,
            output_dir=str(target_dir),
            created_at=datetime.now(timezone.utc).isoformat(),
            iteration_round=0,
            total_iterations=1,
            history=[round0_history_entry],
            metadata={
                "oracle_seed": int(active_oracle.seed if active_oracle is not None else seed),
                "oracle_protocol_max_hours": float(
                    active_oracle.protocol_max_hours
                    if active_oracle is not None
                    else oracle_protocol_max_hours
                ),
                "technique": technique,
                "area_cm2": float(area_cm2),
                "active_mass_mg": active_mass_mg,
                "drop_rest_min": drop_rest_min,
                "no_html": no_html,
            },
        )

        summary_path = target_dir / "campaign_summary.json"
        summary_path.write_text(campaign.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Campaign execution completed. Summary saved to: %s", summary_path)

        _emit_progress(
            progress_callback,
            0,
            _total_rounds_hint,
            {
                "phase": "round_complete",
                "iteration_round": 0,
                "best_sample_id": campaign.best_sample_id,
                "best_score": best_cand.performance_score if best_cand else None,
                "pareto_hypervolume": hv_r0,
                "n_pareto": len(pareto_candidates),
                "n_viable": n_viable_r0,
                "n_total": len(cell_results),
                "progress_fraction": 1.0 / max(_total_rounds_hint, 1),
                "message": (
                    f"Round 0 complete: {len(cell_results)} cells evaluated "
                    f"({n_viable_r0} viable, {len(pareto_candidates)} Pareto-optimal)."
                ),
            },
        )

        return campaign

    def run_adaptive_iteration(
        self,
        campaign: CampaignResult,
        num_samples: int = 3,
        cycler_data: Optional[Union[str, Path]] = None,
        use_benchmark: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
        seed: int = 42,
        rack_format: Optional[str] = None,
        total_volume_uL: Optional[float] = None,
        al_strategy: str = "balanced",
        constraints: Optional[FormulationConstraints] = None,
        objectives: Optional[List[ObjectiveSpec]] = None,
        technique: Optional[str] = None,
        area_cm2: Optional[float] = None,
        active_mass_mg: Optional[float] = None,
        drop_rest_min: Optional[float] = None,
        no_html: Optional[bool] = None,
        oracle: Optional[SyntheticElectrolyteOracle] = None,
        oracle_protocol_max_hours: Optional[float] = None,
        min_dist_norm: float = 0.03,
        kernel_factory: Optional[Any] = None,
        progress_callback: Optional[ProgressCallback] = None,
        total_rounds: Optional[int] = None,
    ) -> CampaignResult:
        """
        Execute an adaptive Phase 3 ➔ Phase 2 Constrained Bayesian Optimization iteration.

        - Locks Round 0 deck stocks into `FormulationConstraints` passed directly into
          `DoEEngine.generate_adaptive_plan` / `BayesianOptimizationEngine` (eliminating
          `OversaturatedFormulationWarning` in adaptive rounds, fixes A1-04).
        - Evaluates benchmark candidates against a stationary `SyntheticElectrolyteOracle`
          anchored to Round 0's domain & seed (fixes A1-01).
        - Preserves per-round `formulation_plans` & `dispensing_schedules` history and merges
          adaptive dispensing `warnings` onto `campaign.dispensing_schedule` (fixes A1-06).
        """
        if cycler_data is not None and use_benchmark:
            raise ValueError(
                "Cannot combine real experimental 'cycler_data' with synthetic 'use_benchmark=True'."
            )

        target_dir = Path(output_dir) if output_dir else Path(campaign.output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        next_round = max(
            [c.iteration_round for c in campaign.cell_results]
            + [campaign.iteration_round],
            default=0,
        ) + 1
        eff_total_rounds = max(int(total_rounds or (next_round + 1)), next_round + 1)
        logger.info(
            "Executing Adaptive BO Iteration Round %d for campaign %s",
            next_round,
            campaign.campaign_id,
        )

        # Ensure Round 0 plans/schedules exist in history lists before appending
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

        # Lock deck stocks into FormulationConstraints for constrained BO (fixes A1-04)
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

        _emit_progress(
            progress_callback,
            next_round,
            eff_total_rounds,
            {
                "phase": "bo_propose",
                "stage": "start",
                "iteration_round": next_round,
                "al_strategy": al_strategy,
                "num_samples": num_samples,
                "progress_fraction": (next_round + 0.15) / eff_total_rounds,
                "message": (
                    f"Round {next_round}: Fitting constrained GP surrogates & proposing "
                    f"{num_samples} BO formulations ({al_strategy})..."
                ),
            },
        )

        prior_obs = (
            list(campaign.observations)
            if len(campaign.observations) == len(campaign.cell_results) and campaign.observations
            else _coerce_prior_observations(campaign.cell_results)
        )
        existing_vials = list(campaign.dispensing_schedule.vials)

        # 1 & 2. Constrained BO Proposal + Robotic Dispensing Schedule with rack continuity
        adaptive_plan, schedule, bo_diag = self.suggest_next_batch(
            anchor=base_anchor,
            observations=prior_obs,
            constraints=locked_constraints,
            batch_size=num_samples,
            al_strategy=al_strategy,
            existing_vials=existing_vials,
            iteration_round=next_round,
            seed=seed,
            rack_format=rf,
            total_volume_uL=tot_vol,
            additive_stock_conc_mM=locked_constraints.additive_stock_conc_mM,
            salt_stock_conc_M=locked_constraints.salt_stock_conc_M,
            deck_slot=campaign.dispensing_schedule.ot2_deck_slot,
            initial_vial_offset=len(existing_vials),
            start_sample_index=_next_sample_index(prior_obs, existing_vials),
            objectives=objectives,
            min_dist_norm=min_dist_norm,
            kernel_factory=kernel_factory,
            min_pipette_uL=locked_constraints.min_pipette_uL,
        )

        (target_dir / f"doe_plan_round_{next_round}.json").write_text(
            adaptive_plan.model_dump_json(indent=2), encoding="utf-8"
        )
        (target_dir / f"dispensing_schedule_round_{next_round}.json").write_text(
            schedule.model_dump_json(indent=2), encoding="utf-8"
        )

        _emit_progress(
            progress_callback,
            next_round,
            eff_total_rounds,
            {
                "phase": "bo_propose",
                "stage": "complete",
                "iteration_round": next_round,
                "al_strategy": bo_diag.strategy,
                "acquisition_function": bo_diag.acquisition_function,
                "is_cold_start": bo_diag.is_cold_start,
                "solve_time_ms": bo_diag.solve_time_ms,
                "gp_lengthscales": dict(bo_diag.gp_lengthscales),
                "best_viable_score": bo_diag.best_viable_score,
                "pareto_hypervolume": bo_diag.pareto_hypervolume,
                "progress_fraction": (next_round + 0.35) / eff_total_rounds,
                "message": (
                    f"Round {next_round}: BO proposed {len(adaptive_plan.formulations)} feasible "
                    f"candidates in {bo_diag.solve_time_ms:.1f} ms."
                ),
            },
        )

        # Build or reuse stationary oracle pinned to Round 0 domain & seed (fixes A1-01)
        active_oracle = oracle
        if use_benchmark and active_oracle is None:
            o_seed = int(campaign.metadata.get("oracle_seed", base_plan.metadata.get("seed", 42)))
            o_max_h = float(
                oracle_protocol_max_hours
                if oracle_protocol_max_hours is not None
                else campaign.metadata.get("oracle_protocol_max_hours", 180.0)
            )
            active_oracle = SyntheticElectrolyteOracle.from_constraints(
                constraints=locked_constraints,
                solubility_limit_mM=base_anchor.solubility_limit_mM,
                protocol_max_hours=o_max_h,
                seed=o_seed,
            )

        # Carry previously assigned experimental cycler files across rounds (fixes A1-07)
        previously_assigned: Set[Path] = set()
        for prev_cell in campaign.cell_results:
            sp = (prev_cell.metadata or {}).get("source_path")
            if sp:
                try:
                    previously_assigned.add(Path(sp).resolve())
                except OSError:
                    pass

        eff_technique = technique or str(campaign.metadata.get("technique") or "galvanostatic_symmetric")
        eff_area = (
            float(area_cm2)
            if area_cm2 is not None
            else float(campaign.metadata.get("area_cm2", 1.13097))
        )
        eff_mass = (
            active_mass_mg
            if active_mass_mg is not None
            else campaign.metadata.get("active_mass_mg")
        )
        eff_rest = (
            drop_rest_min
            if drop_rest_min is not None
            else campaign.metadata.get("drop_rest_min")
        )
        eff_no_html = (
            bool(no_html)
            if no_html is not None
            else bool(campaign.metadata.get("no_html", False))
        )

        # 3. Phase 3 Characterization & Evaluation
        new_cell_results, new_observations = self._evaluate_batch(
            plan=adaptive_plan,
            schedule=schedule,
            iteration_round=next_round,
            target_dir=target_dir,
            cycler_data=cycler_data,
            use_benchmark=use_benchmark,
            oracle=active_oracle,
            assigned_files=previously_assigned,
            technique=eff_technique,
            area_cm2=eff_area,
            active_mass_mg=eff_mass,
            drop_rest_min=eff_rest,
            no_html=eff_no_html,
            progress_callback=progress_callback,
            total_rounds=eff_total_rounds,
        )

        # 4. Aggregate across rounds while preserving full Round 0..N histories & warnings (fixes A1-06)
        campaign.cell_results.extend(new_cell_results)
        if len(campaign.observations) == len(campaign.cell_results) - len(new_cell_results):
            campaign.observations.extend(new_observations)
        else:
            campaign.observations = _coerce_prior_observations(campaign.cell_results)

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

        pareto_candidates, best_cand = self.compute_pareto_frontier(campaign.cell_results)
        campaign.pareto_optimal_candidates = pareto_candidates
        campaign.pareto_sample_ids = [c.sample_id for c in pareto_candidates]
        campaign.best_candidate = best_cand
        campaign.best_sample_id = best_cand.sample_id if best_cand else None

        hv_now = _compute_campaign_pareto_hypervolume(campaign.observations)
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

        summary_path = target_dir / "campaign_summary.json"
        summary_path.write_text(campaign.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Adaptive iteration %d completed. Summary saved to: %s", next_round, summary_path)

        _emit_progress(
            progress_callback,
            next_round,
            eff_total_rounds,
            {
                "phase": "round_complete",
                "iteration_round": next_round,
                "best_sample_id": campaign.best_sample_id,
                "best_score": best_cand.performance_score if best_cand else None,
                "pareto_hypervolume": hv_now,
                "n_pareto": len(pareto_candidates),
                "n_viable": n_viable_now,
                "n_total": len(campaign.cell_results),
                "progress_fraction": min(1.0, (next_round + 1) / eff_total_rounds),
                "message": (
                    f"Round {next_round} complete: {len(campaign.cell_results)} cumulative cells "
                    f"({len(pareto_candidates)} Pareto-optimal)."
                ),
            },
        )

        return campaign

    def run_closed_loop_campaign(
        self,
        query: Optional[str] = None,
        from_extraction: Optional[Union[str, Path]] = None,
        additive_name: Optional[str] = None,
        published_conc_mM: Optional[float] = None,
        smiles: Optional[str] = None,
        parent_electrolyte: Optional[str] = None,
        target_salt: str = "Zn(OTf)2",
        doe_method: str = "lhs",
        initial_samples: int = 3,
        max_iterations: int = 2,
        samples_per_iteration: int = 3,
        rack_format: str = "24-vial rack",
        total_volume_uL: Optional[float] = None,
        additive_stock_conc_mM: Optional[float] = None,
        salt_stock_conc_M: Optional[float] = None,
        cycler_data: Optional[Union[str, Path]] = None,
        use_benchmark: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
        seed: int = 42,
        al_strategy: str = "balanced",
        technique: str = "galvanostatic_symmetric",
        area_cm2: float = 1.13097,
        active_mass_mg: Optional[float] = None,
        drop_rest_min: Optional[float] = None,
        no_html: bool = False,
        oracle: Optional[SyntheticElectrolyteOracle] = None,
        oracle_protocol_max_hours: float = 180.0,
        min_pipette_uL: float = 5.0,
        enforce_stock_balance: bool = True,
        enforce_min_pipette: bool = True,
        objectives: Optional[List[ObjectiveSpec]] = None,
        min_dist_norm: float = 0.03,
        kernel_factory: Optional[Any] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> CampaignResult:
        """
        Execute an autonomous closed-loop Bayesian Optimization campaign across multiple rounds:
        Round 0 (Initial Space-Filling DoE & Phase 3 Evaluation) ➔ Feedback ➔
        Round 1..N-1 (Constrained Multi-Objective BO) ➔ Global Pareto Frontier Update.
        """
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
            raise ValueError(f"max_iterations must be an integer >= 1, got {max_iterations!r}")

        logger.info(
            "Launching Closed-Loop BO Campaign: Target %s, %d iterations, %d initial + %d per adaptive round",
            target_salt,
            max_iterations,
            initial_samples,
            samples_per_iteration,
        )

        # 1. Round 0 execution
        campaign = self.run_full_campaign(
            query=query,
            from_extraction=from_extraction,
            additive_name=additive_name,
            published_conc_mM=published_conc_mM,
            smiles=smiles,
            parent_electrolyte=parent_electrolyte,
            target_salt=target_salt,
            doe_method=doe_method,
            num_samples=initial_samples,
            rack_format=rack_format,
            total_volume_uL=total_volume_uL,
            additive_stock_conc_mM=additive_stock_conc_mM,
            salt_stock_conc_M=salt_stock_conc_M,
            cycler_data=cycler_data,
            use_benchmark=use_benchmark,
            output_dir=output_dir,
            seed=seed,
            technique=technique,
            area_cm2=area_cm2,
            active_mass_mg=active_mass_mg,
            drop_rest_min=drop_rest_min,
            no_html=no_html,
            oracle=oracle,
            oracle_protocol_max_hours=oracle_protocol_max_hours,
            min_pipette_uL=min_pipette_uL,
            enforce_stock_balance=enforce_stock_balance,
            enforce_min_pipette=enforce_min_pipette,
            progress_callback=progress_callback,
            _total_rounds_hint=max_iterations,
        )

        # Construct ONE stationary oracle shared across all rounds (fixes A1-01)
        shared_oracle = oracle
        if use_benchmark and shared_oracle is None and campaign.constraints is not None:
            shared_oracle = SyntheticElectrolyteOracle.from_constraints(
                constraints=campaign.constraints,
                solubility_limit_mM=campaign.formulation_plans[0].anchor.solubility_limit_mM,
                protocol_max_hours=oracle_protocol_max_hours,
                seed=seed,
            )

        # 2. Sequential adaptive BO rounds
        for round_idx in range(1, max_iterations):
            logger.info(
                "Closed-Loop Feedback: Triggering BO adaptive round %d / %d",
                round_idx,
                max_iterations - 1,
            )
            campaign = self.run_adaptive_iteration(
                campaign=campaign,
                num_samples=samples_per_iteration,
                cycler_data=cycler_data,
                use_benchmark=use_benchmark,
                output_dir=output_dir,
                seed=seed + round_idx * 17,
                rack_format=rack_format,
                total_volume_uL=total_volume_uL,
                al_strategy=al_strategy,
                constraints=campaign.constraints,
                objectives=objectives,
                technique=technique,
                area_cm2=area_cm2,
                active_mass_mg=active_mass_mg,
                drop_rest_min=drop_rest_min,
                no_html=no_html,
                oracle=shared_oracle,
                oracle_protocol_max_hours=oracle_protocol_max_hours,
                min_dist_norm=min_dist_norm,
                kernel_factory=kernel_factory,
                progress_callback=progress_callback,
                total_rounds=max_iterations,
            )

        _emit_progress(
            progress_callback,
            max_iterations - 1,
            max_iterations,
            {
                "phase": "campaign_complete",
                "campaign_id": campaign.campaign_id,
                "total_iterations": campaign.total_iterations,
                "total_cells": len(campaign.cell_results),
                "best_sample_id": campaign.best_sample_id,
                "best_score": campaign.best_candidate.performance_score if campaign.best_candidate else None,
                "progress_fraction": 1.0,
                "message": (
                    f"Campaign {campaign.campaign_id} finished: {len(campaign.cell_results)} cells "
                    f"across {campaign.total_iterations} round(s)."
                ),
            },
        )

        return campaign


def sync_custom_formulation_pipeline(
    additive_name: str,
    published_conc_mM: float,
    parent_electrolyte: str,
    target_electrolyte: str,
    smiles: Optional[str] = None,
    doe_method: str = "lhs",
    num_samples: int = 5,
    seed: int = 42,
    rack_format: str = "24-vial rack",
    total_volume_uL: float = 2000.0,
    session_state: Optional[Any] = None,
    update_custom: bool = True,
    additive_stock_conc_mM: Optional[float] = None,
    salt_stock_conc_M: Optional[float] = None,
    constraints: Optional[FormulationConstraints] = None,
) -> Tuple[ConcentrationAnchor, DoEPlan, DispensingSchedule]:
    """
    Synchronously compute the ConcentrationAnchor, DoEPlan, and OT-2 DispensingSchedule
    for a given additive and electrolyte pair, and update Streamlit session state.

    Supported `doe_method` values: `"lhs"`, `"sobol"`, `"ccd"`, `"bayesian"`.
    """
    anchor = ConcentrationAnchorEngine().calculate_anchor(
        additive_name=additive_name,
        published_conc_mM=float(published_conc_mM),
        parent_electrolyte=parent_electrolyte,
        target_electrolyte=target_electrolyte,
        smiles=smiles,
    )
    plan = DoEEngine().create_plan(
        anchor=anchor,
        method=doe_method,
        num_samples=num_samples,
        seed=seed,
        constraints=constraints,
        additive_stock_conc_mM=additive_stock_conc_mM,
        salt_stock_conc_M=salt_stock_conc_M,
        total_volume_uL=total_volume_uL,
    )
    schedule = RoboticDispenserEngine().generate_schedule(
        plan=plan,
        rack_format=rack_format,
        total_volume_uL=total_volume_uL,
        additive_stock_conc_mM=additive_stock_conc_mM,
        salt_stock_conc_M=salt_stock_conc_M,
    )

    if session_state is None:
        try:
            import streamlit as st

            session_state = st.session_state
        except Exception:
            session_state = None

    if session_state is not None:
        session_state["extracted_formulation_plan"] = plan
        session_state["extracted_dispensing_schedule"] = schedule
        if update_custom:
            session_state["custom_formulation_plan"] = plan
            session_state["custom_dispensing_schedule"] = schedule

    return anchor, plan, schedule
