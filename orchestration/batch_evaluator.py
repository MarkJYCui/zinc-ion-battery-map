"""
Phase 3 batch evaluation, deterministic cycler file matching, and provenance hashing.

Extracted from `map_orchestrator.py` (`CQ2-01` / `CQ2-08`) to keep file matching,
progress event dispatch, and per-vial Phase 3 analysis fault isolation modular and low-CC.
"""

from __future__ import annotations

import hashlib
import logging
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Type, Union

from localization import get_text
from models import (
    DispensingSchedule,
    DoEPlan,
    ElectrochemicalAnalysisReport,
    FormulatedCellResult,
    OptimizationObservation,
    RoboticVial,
)
from optimization.synthetic_oracle import OracleEvaluation, SyntheticElectrolyteOracle
from orchestration.configs import ProgressCallback
from orchestration.scoring import (
    DEFAULT_SYMMETRIC_CENSOR_FLOOR_HOURS,
    compute_cell_performance_score,
)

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

_PROGRESS_CALLBACK_ERRORS: Tuple[Type[BaseException], ...] = (
    RuntimeError,
    ValueError,
    TypeError,
    LookupError,
    AttributeError,
    OSError,
)

_ANALYSIS_FAILURE_ERRORS: Tuple[Type[BaseException], ...] = (
    ValueError,
    TypeError,
    LookupError,
    ArithmeticError,
    OSError,
    RuntimeError,
    zipfile.BadZipFile,
    ET.ParseError,
    struct.error,
)

AnalyzeCellFn = Callable[..., ElectrochemicalAnalysisReport]


def _sha256_file(path: Path) -> Optional[str]:
    """Return SHA-256 hex digest of a file on disk for experimental data provenance."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError as exc:
        logger.debug("Could not hash cycler file '%s': %s", path, exc)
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
    substring collisions or assigning one file to multiple distinct vials.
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


def emit_progress(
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
    except _PROGRESS_CALLBACK_ERRORS as exc:
        logger.warning("Progress callback raised an exception: %s", exc, exc_info=True)


def _validate_cycler_data_source(
    cd_path: Path,
    plan: DoEPlan,
    schedule: DispensingSchedule,
    batch_size: int,
) -> Optional[List[Path]]:
    """Validate `cd_path` before iterating vials and pre-list directory candidates when applicable."""
    if not cd_path.exists():
        raise FileNotFoundError(f"Cycler data path not found: {cd_path}")
    if cd_path.is_dir():
        return _list_supported_cycler_files(cd_path)
    if cd_path.is_file():
        if cd_path.suffix.lower() not in SUPPORTED_CYCLER_EXTENSIONS:
            raise ValueError(
                f"Unsupported cycler file extension '{cd_path.suffix}' for '{cd_path.name}'."
            )
        if batch_size > 1:
            matches_any = any(
                _token_matches_stem(
                    plan.formulations[idx].sample_id if idx < len(plan.formulations) else v.vial_id,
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
    return None


def _annotate_report_metadata(
    report: ElectrochemicalAnalysisReport,
    *,
    sample_id: str,
    vial: RoboticVial,
    point_type: str,
    iteration_round: int,
    data_origin: str,
) -> None:
    """Attach formulation, rack geometry, and provenance metadata to an analysis report."""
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


def _resolve_vial_source(
    *,
    vial: RoboticVial,
    sample_id: str,
    temp_c: Optional[float],
    cd_path: Optional[Path],
    dir_files: Optional[List[Path]],
    claimed: Set[Path],
    batch_size: int,
    use_benchmark: bool,
    oracle: Optional[SyntheticElectrolyteOracle],
    cycler_dir: Path,
) -> Tuple[Optional[Path], Optional[OracleEvaluation], str, Optional[str], Optional[str]]:
    """Resolve the cycler file (experimental or synthetic oracle) and provenance digest for one vial."""
    if cd_path is not None:
        cycler_file = _resolve_cycler_file_for_vial(
            cd_path=cd_path,
            sample_id=sample_id,
            vial_id=vial.vial_id,
            assigned_files=claimed,
            batch_size=batch_size,
            dir_files=dir_files,
        )
        if cycler_file is None:
            return None, None, "pending", None, None
        return cycler_file, None, "experimental_file", _sha256_file(cycler_file), str(cycler_file.resolve())

    if use_benchmark:
        if oracle is None:
            raise ValueError("SyntheticElectrolyteOracle must be provided when use_benchmark=True.")
        target_csv = cycler_dir / f"{sample_id}_{vial.vial_id}_oracle_cycling.csv"
        written_path, oracle_eval = oracle.write_cycler_csv(
            filepath=target_csv,
            additive_conc_mM=vial.additive_conc_mM,
            salt_conc_M=vial.salt_conc_M,
            temperature_C=temp_c,
        )
        return (
            written_path,
            oracle_eval,
            "synthetic_oracle",
            _sha256_file(written_path),
            str(written_path.resolve()),
        )

    return None, None, "pending", None, None


def _build_cell_metadata(
    *,
    vial: RoboticVial,
    data_origin: str,
    cycler_file: Optional[Path],
    source_path_str: Optional[str],
    source_sha256: Optional[str],
    analysis_error: Optional[str],
    oracle_eval: Optional[OracleEvaluation],
) -> Dict[str, Any]:
    """Assemble provenance, dispensing, error, and oracle metadata for a `FormulatedCellResult`."""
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
    if analysis_error is not None:
        cell_meta["analysis_error"] = analysis_error
        cell_meta["failure_mode"] = "analysis_error"
    if oracle_eval is not None:
        cell_meta["oracle_is_censored"] = oracle_eval.is_censored
        cell_meta["oracle_failure_mode"] = oracle_eval.failure_mode
        cell_meta["oracle_protocol_max_hours"] = oracle_eval.protocol_max_hours
    return cell_meta


def evaluate_batch(
    plan: DoEPlan,
    schedule: DispensingSchedule,
    *,
    analyze_fn: AnalyzeCellFn,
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
    censor_threshold_hours: Optional[float] = None,
    progress_callback: Optional[ProgressCallback] = None,
    total_rounds: int = 1,
    lang: str = "en",
) -> Tuple[List[FormulatedCellResult], List[OptimizationObservation]]:
    """
    Evaluate a planned/dispensed batch through Phase 3 using either real experimental cycler
    files or the stationary `SyntheticElectrolyteOracle`.

    Marks cells whose cycler file crashes Phase 3 analysis as `status="failed"` with
    `metadata["analysis_error"]` rather than misclassifying them as `"pending_cycling"`.
    """
    if cycler_data is not None and use_benchmark:
        raise ValueError(
            "Cannot combine real experimental 'cycler_data' with synthetic 'use_benchmark=True'. "
            "Disable 'use_benchmark' when evaluating experimental cycler files so real and "
            "synthetic observations are never silently mixed."
        )

    cd_path: Optional[Path] = Path(cycler_data) if cycler_data is not None else None
    claimed: Set[Path] = assigned_files if assigned_files is not None else set()
    batch_size = len(schedule.vials)
    dir_files = (
        _validate_cycler_data_source(cd_path, plan, schedule, batch_size)
        if cd_path is not None
        else None
    )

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

        cycler_file, oracle_eval, data_origin, source_sha256, source_path_str = _resolve_vial_source(
            vial=vial,
            sample_id=sample_id,
            temp_c=temp_c,
            cd_path=cd_path,
            dir_files=dir_files,
            claimed=claimed,
            batch_size=batch_size,
            use_benchmark=use_benchmark,
            oracle=oracle,
            cycler_dir=cycler_dir,
        )

        report: Optional[ElectrochemicalAnalysisReport] = None
        performance_score: Optional[float] = None
        analysis_error: Optional[str] = None

        if cycler_file is not None and cycler_file.exists():
            try:
                report = analyze_fn(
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
                _annotate_report_metadata(
                    report,
                    sample_id=sample_id,
                    vial=vial,
                    point_type=point_type,
                    iteration_round=iteration_round,
                    data_origin=data_origin,
                )
            except _ANALYSIS_FAILURE_ERRORS as exc:
                report = None
                performance_score = None
                analysis_error = f"{type(exc).__name__}: {exc}"
                logger.error("Failed to analyze cycler file '%s': %s", cycler_file, exc, exc_info=True)

        cell_meta = _build_cell_metadata(
            vial=vial,
            data_origin=data_origin,
            cycler_file=cycler_file,
            source_path_str=source_path_str,
            source_sha256=source_sha256,
            analysis_error=analysis_error,
            oracle_eval=oracle_eval,
        )

        if report is not None:
            cell_status = "completed"
        elif analysis_error is not None:
            cell_status = "failed"
        else:
            cell_status = "pending_cycling"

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
            status=cell_status,
            data_origin=data_origin,
            iteration_round=iteration_round,
            metadata=cell_meta,
        )

        if censor_threshold_hours is not None:
            censor_thresh: Optional[float] = float(censor_threshold_hours)
        elif oracle is not None and data_origin == "synthetic_oracle":
            censor_thresh = oracle.protocol_max_hours * 0.95
        else:
            censor_thresh = DEFAULT_SYMMETRIC_CENSOR_FLOOR_HOURS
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
        cell.metadata["observation_status"] = obs.status

        cell_results.append(cell)
        observations.append(obs)

        status_disp: str = obs.status
        if (lang or "en").strip().lower() != "en":
            st_key = (
                "bo_status_right_censored"
                if obs.status == "censored"
                else f"bo_status_{obs.status}"
            )
            st_loc = get_text(st_key, lang=lang)
            if st_loc != st_key:
                status_disp = st_loc

        emit_progress(
            progress_callback,
            iteration_round,
            total_rounds,
            {
                "phase": "evaluation",
                "sample_id": sample_id,
                "vial_id": vial.vial_id,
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
                "message": get_text(
                    "orch_msg_eval_cell",
                    lang=lang,
                    round_num=iteration_round,
                    sample_id=sample_id,
                    vial_id=vial.vial_id,
                    idx=i + 1,
                    batch_size=batch_size,
                    status=status_disp,
                ),
            },
        )

    return cell_results, observations
