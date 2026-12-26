"""
Autonomous Materials Acceleration Platform (MAP) Orchestrator for Zinc-Ion Batteries (ZIB).

Composes Phase 1 discovery (`discovery_fallback`), Phase 2 formulation/BO/robotics
(`ConcentrationAnchorEngine`, `DoEEngine`, `RoboticDispenserEngine`), Phase 3 batch
evaluation (`batch_evaluator`), canonical scoring/Pareto (`scoring`), and portable
wet-lab snapshots (`snapshots`) with typed config support (`configs`).
"""

from __future__ import annotations

import logging
import math
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from core.formulation_utils import coerce_observations
from localization import get_text
from models import (
    BODiagnostics,
    CampaignResult,
    CandidateMolecule,
    ConcentrationAnchor,
    DispensingSchedule,
    DoEPlan,
    ElectrochemicalAnalysisReport,
    ExtractedAdditive,
    ExtractionResult,
    FormulatedCellResult,
    FormulationConstraints,
    OptimizationObservation,
    RoboticVial,
    WetLabCampaignSnapshot,
)
from optimization.bo_engine import ObjectiveSpec
from optimization.concentration_anchor import (
    CANONICAL_ELECTROLYTE_PROFILES,
    ConcentrationAnchorEngine,
    resolve_formulation_inputs,
)
from optimization.dispenser import RoboticDispenserEngine, normalize_rack_format
from optimization.doe_engine import DoEEngine
from optimization.synthetic_oracle import SyntheticElectrolyteOracle
from orchestration.batch_evaluator import emit_progress, evaluate_batch
from orchestration.campaign import (
    collect_previously_assigned_files,
    compute_campaign_pareto_hypervolume,
    merge_adaptive_round_results,
    resolve_adaptive_analysis_params,
    resolve_adaptive_constraints,
    resolve_discovery_input,
)
from orchestration.configs import (
    DEFAULT_DOE_SAMPLES,
    AnalysisConfig,
    BOConfig,
    CampaignConfig,
    FormulationConfig,
    ProgressCallback,
    resolve_objectives,
)
from orchestration.discovery_fallback import run_discovery_phase
from orchestration.scoring import compute_pareto_frontier_cells
from orchestration.snapshots import (
    _build_locked_constraints,
    _extract_temperature_range_from_plan,
    _next_sample_index,
    _slugify_token,
    export_campaign_snapshot as export_snapshot_payload,
    import_campaign_snapshot as load_snapshot_payload,
)

logger = logging.getLogger("MAPOrchestrator")


class MAPOrchestrator:
    """
    End-to-End Orchestrator for the autonomous Materials Acceleration Platform (MAP).
    Links Discovery -> Constrained BO Formulation & Robotics -> Characterization.
    """

    def __init__(self, output_dir: Union[str, Path] = "./campaign_results") -> None:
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
        """Execute Phase 1 literature discovery or ingest an existing extraction JSON file."""
        return run_discovery_phase(
            query=query,
            from_extraction=from_extraction,
            candidate_pool=candidate_pool,
            limit=limit,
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
        *,
        lang: str = "en",
        config: Optional[FormulationConfig] = None,
    ) -> Tuple[DoEPlan, DispensingSchedule]:
        """
        Execute Phase 2: MW-aware unit resolution, salt-aware anchoring, constrained DoE/BO matrix,
        and robotic dispensing schedule. Accepts optional `config=FormulationConfig(...)`.
        """
        cfg = (
            config
            if config is not None
            else FormulationConfig(
                target_salt=target_salt,
                method=method,
                num_samples=num_samples,
                rack_format=rack_format,
                total_volume_uL=total_volume_uL,
                additive_stock_conc_mM=additive_stock_conc_mM,
                salt_stock_conc_M=salt_stock_conc_M,
                published_conc_override=published_conc_override,
                published_unit_override=published_unit_override,
                parent_electrolyte_override=parent_electrolyte_override,
                additive_name_override=additive_name_override,
                smiles_override=smiles_override,
                candidate_index=candidate_index,
                salt_range_override=salt_range_override,
                temperature_range=temperature_range,
                ccd_center_points=ccd_center_points,
                alpha_mode=alpha_mode,
                esol_logs_override=esol_logs_override,
                constraints=constraints,
                min_pipette_uL=min_pipette_uL,
                seed=seed,
                deck_slot=deck_slot,
                aspiration_rate_ul_s=aspiration_rate_ul_s,
                dispense_rate_ul_s=dispense_rate_ul_s,
                lang=lang,
            )
        )

        resolved = resolve_formulation_inputs(
            extraction=extraction,
            published_conc_override=cfg.published_conc_override,
            published_unit_override=cfg.published_unit_override,
            parent_electrolyte_override=cfg.parent_electrolyte_override,
            additive_name_override=cfg.additive_name_override,
            smiles_override=cfg.smiles_override,
            candidate_index=cfg.candidate_index,
            esol_logs_override=cfg.esol_logs_override,
            fallback_conc_mM=15.0,
            lang=cfg.lang,
        )

        anchor = self.anchor_engine.calculate_anchor(
            additive_name=resolved["additive_name"],
            published_conc_mM=resolved["published_conc_mM"],
            parent_electrolyte=resolved["parent_electrolyte"],
            target_electrolyte=cfg.target_salt,
            smiles=resolved["smiles"],
            esol_logs_override=resolved["esol_logs_override"],
            is_baseline_unspecified=resolved["is_baseline_unspecified"],
            reported_in_file=resolved["reported_in_file"],
            published_unit=resolved["published_unit"],
            published_concentration_raw=resolved["published_concentration_raw"],
            unit_conversion_warning=resolved["unit_conversion_warning"],
            lang=cfg.lang,
        )

        canonical_rf, _, _, default_vol_uL = normalize_rack_format(cfg.rack_format)
        eff_total_vol = float(cfg.total_volume_uL) if cfg.total_volume_uL is not None else default_vol_uL

        plan = self.doe_engine.create_plan(
            anchor=anchor,
            method=cfg.method,
            num_samples=cfg.num_samples,
            seed=cfg.seed,
            salt_range_override=list(cfg.salt_range_override) if cfg.salt_range_override is not None else None,
            temperature_range=list(cfg.temperature_range) if cfg.temperature_range is not None else None,
            ccd_center_points=cfg.ccd_center_points,
            alpha_mode=cfg.alpha_mode,
            constraints=cfg.constraints,
            additive_stock_conc_mM=cfg.additive_stock_conc_mM,
            salt_stock_conc_M=cfg.salt_stock_conc_M,
            total_volume_uL=eff_total_vol,
            min_pipette_uL=cfg.min_pipette_uL,
            lang=cfg.lang,
        )

        schedule = self.dispenser_engine.generate_schedule(
            plan=plan,
            rack_format=canonical_rf,
            total_volume_uL=eff_total_vol,
            additive_stock_conc_mM=cfg.additive_stock_conc_mM,
            salt_stock_conc_M=cfg.salt_stock_conc_M,
            deck_slot=cfg.deck_slot,
            aspiration_rate_ul_s=cfg.aspiration_rate_ul_s,
            dispense_rate_ul_s=cfg.dispense_rate_ul_s,
            min_pipette_uL=cfg.min_pipette_uL,
            lang=cfg.lang,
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
        output_json: Optional[str] = None,
        output_html: Optional[str] = None,
        max_time_hours: Optional[float] = None,
        max_cycles: Optional[int] = None,
        time_window: Optional[List[float]] = None,
        trim_post_failure: bool = False,
        *,
        polarization_cutoff_v: Optional[float] = None,
        short_circuit_threshold_mv: Optional[float] = None,
        plating_polarity: Optional[int] = None,
        config: Optional[AnalysisConfig] = None,
    ) -> ElectrochemicalAnalysisReport:
        """
        Execute Phase 3: ingest cycler data, normalize, analyze failure modes, and generate reports.
        Accepts optional `config=AnalysisConfig(...)`.
        """
        import analysis.analyzer_cli as analyzer_cli

        cfg = (
            config
            if config is not None
            else AnalysisConfig(
                technique=technique,
                area_cm2=area_cm2,
                sample_id=sample_id,
                file_source=file_source,
                output_dir=output_dir,
                active_mass_mg=active_mass_mg,
                drop_rest_min=drop_rest_min,
                no_html=no_html,
                output_json=output_json,
                output_html=output_html,
                max_time_hours=max_time_hours,
                max_cycles=max_cycles,
                time_window=time_window,
                trim_post_failure=trim_post_failure,
                polarization_cutoff_v=polarization_cutoff_v,
                short_circuit_threshold_mv=short_circuit_threshold_mv,
                plating_polarity=plating_polarity,
            )
        )

        if cfg.area_cm2 <= 0.0 or not math.isfinite(float(cfg.area_cm2)):
            raise ValueError(f"area_cm2 must be a finite positive number, got {cfg.area_cm2!r}")

        dest_dir = Path(cfg.output_dir) if cfg.output_dir else self.output_dir
        dest_dir.mkdir(parents=True, exist_ok=True)

        report = analyzer_cli.run_analysis(
            filepath=data_source,
            technique_str=cfg.technique,
            area_cm2=cfg.area_cm2,
            active_mass_mg=cfg.active_mass_mg,
            drop_rest_min=cfg.drop_rest_min,
            output_json=cfg.output_json,
            output_html=cfg.output_html,
            output_dir=dest_dir,
            no_html=cfg.no_html,
            max_time_hours=cfg.max_time_hours,
            max_cycles=cfg.max_cycles,
            time_window=list(cfg.time_window) if cfg.time_window is not None else None,
            trim_post_failure=cfg.trim_post_failure,
            sample_id=cfg.sample_id,
            file_source=cfg.file_source,
            polarization_cutoff_v=cfg.polarization_cutoff_v,
            short_circuit_threshold_mv=cfg.short_circuit_threshold_mv,
            plating_polarity=cfg.plating_polarity,
        )

        if cfg.sample_id:
            report.sample_id = cfg.sample_id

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
        lang: str = "en",
    ) -> Tuple[List[FormulatedCellResult], List[OptimizationObservation]]:
        """Delegate batch Phase 3 evaluation to `orchestration.batch_evaluator.evaluate_batch`."""
        return evaluate_batch(
            plan=plan,
            schedule=schedule,
            analyze_fn=self.run_analysis,
            iteration_round=iteration_round,
            target_dir=target_dir,
            cycler_data=cycler_data,
            use_benchmark=use_benchmark,
            oracle=oracle,
            assigned_files=assigned_files,
            technique=technique,
            area_cm2=area_cm2,
            active_mass_mg=active_mass_mg,
            drop_rest_min=drop_rest_min,
            no_html=no_html,
            progress_callback=progress_callback,
            total_rounds=total_rounds,
            lang=lang,
        )

    def compute_pareto_frontier(
        self,
        cells: List[FormulatedCellResult],
    ) -> Tuple[List[FormulatedCellResult], Optional[FormulatedCellResult]]:
        """Identify multi-objective Pareto-optimal candidates and champion cell."""
        return compute_pareto_frontier_cells(cells)

    # =========================================================================
    # Decoupled Wet-Lab Ask/Tell & Portable Snapshot APIs
    # =========================================================================

    def _resolve_suggest_constraints(
        self,
        anchor: ConcentrationAnchor,
        constraints: Optional[FormulationConstraints],
        cfg: BOConfig,
        default_vol_uL: float,
    ) -> Tuple[FormulationConstraints, float, Optional[float], Optional[float], float]:
        if constraints is not None:
            eff_total_vol = (
                float(cfg.total_volume_uL)
                if cfg.total_volume_uL is not None
                else float(constraints.total_volume_uL)
            )
            eff_add_stock = (
                cfg.additive_stock_conc_mM
                if cfg.additive_stock_conc_mM is not None
                else constraints.additive_stock_conc_mM
            )
            eff_salt_stock = (
                cfg.salt_stock_conc_M
                if cfg.salt_stock_conc_M is not None
                else constraints.salt_stock_conc_M
            )
            return constraints, eff_total_vol, eff_add_stock, eff_salt_stock, float(constraints.min_pipette_uL)

        profile = CANONICAL_ELECTROLYTE_PROFILES.get(
            anchor.target_electrolyte_salt, CANONICAL_ELECTROLYTE_PROFILES["ZnSO4"]
        )
        salt_range = (float(profile["molarity_range"][0]), float(profile["molarity_range"][1]))
        eff_total_vol = float(cfg.total_volume_uL) if cfg.total_volume_uL is not None else default_vol_uL
        eff_add_stock = cfg.additive_stock_conc_mM
        eff_salt_stock = cfg.salt_stock_conc_M
        eff_min_pip = float(cfg.min_pipette_uL)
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
        return active_constraints, eff_total_vol, eff_add_stock, eff_salt_stock, eff_min_pip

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
        kernel_factory: Optional[Callable[[int], Any]] = None,
        min_pipette_uL: float = 5.0,
        lang: str = "en",
        config: Optional[BOConfig] = None,
    ) -> Tuple[DoEPlan, DispensingSchedule, BODiagnostics]:
        """
        Decoupled Wet-Lab **Ask** step: propose the next BO formulation batch & OT-2 dispensing
        schedule from accumulated experimental `observations`. Accepts optional `config=BOConfig(...)`.
        """
        cfg = (
            config
            if config is not None
            else BOConfig(
                batch_size=batch_size,
                al_strategy=al_strategy,
                iteration_round=iteration_round,
                seed=seed,
                rack_format=rack_format,
                total_volume_uL=total_volume_uL,
                additive_stock_conc_mM=additive_stock_conc_mM,
                salt_stock_conc_M=salt_stock_conc_M,
                deck_slot=deck_slot,
                aspiration_rate_ul_s=aspiration_rate_ul_s,
                dispense_rate_ul_s=dispense_rate_ul_s,
                initial_vial_offset=initial_vial_offset,
                start_sample_index=start_sample_index,
                objectives=objectives,
                min_dist_norm=min_dist_norm,
                kernel_factory=kernel_factory,
                min_pipette_uL=min_pipette_uL,
                lang=lang,
            )
        )

        slim_obs = coerce_observations(observations)
        resolved_objectives = resolve_objectives(cfg.objectives)
        resolved_round = (
            int(cfg.iteration_round)
            if cfg.iteration_round is not None
            else (max((o.iteration_round for o in slim_obs), default=-1) + 1 if slim_obs else 0)
        )
        resolved_start_idx = (
            int(cfg.start_sample_index)
            if cfg.start_sample_index is not None
            else _next_sample_index(slim_obs, existing_vials)
        )

        canonical_rf, _, _, default_vol_uL = normalize_rack_format(cfg.rack_format)
        active_constraints, eff_total_vol, eff_add_stock, eff_salt_stock, eff_min_pip = (
            self._resolve_suggest_constraints(anchor, constraints, cfg, default_vol_uL)
        )

        next_plan = self.doe_engine.generate_adaptive_plan(
            anchor=anchor,
            prior_results=slim_obs,
            num_samples=cfg.batch_size,
            iteration_round=resolved_round,
            seed=cfg.seed,
            start_sample_index=resolved_start_idx,
            al_strategy=cfg.al_strategy,
            constraints=active_constraints,
            objectives=resolved_objectives,
            min_dist_norm=cfg.min_dist_norm,
            kernel_factory=cfg.kernel_factory,
            lang=cfg.lang,
        )

        raw_diag = next_plan.metadata.get("bo_diagnostics")
        bo_diagnostics = (
            BODiagnostics.model_validate(raw_diag)
            if isinstance(raw_diag, dict)
            else BODiagnostics(iteration_round=resolved_round, strategy=cfg.al_strategy)
        )

        next_schedule = self.dispenser_engine.generate_schedule(
            plan=next_plan,
            rack_format=canonical_rf,
            total_volume_uL=eff_total_vol,
            additive_stock_conc_mM=eff_add_stock,
            salt_stock_conc_M=eff_salt_stock,
            deck_slot=cfg.deck_slot,
            aspiration_rate_ul_s=cfg.aspiration_rate_ul_s,
            dispense_rate_ul_s=cfg.dispense_rate_ul_s,
            initial_vial_offset=cfg.initial_vial_offset,
            existing_vials=existing_vials,
            iteration_round=resolved_round,
            min_pipette_uL=eff_min_pip,
            lang=cfg.lang,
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
        """Export a portable slim JSON snapshot for multi-week wet-lab sessions."""
        return export_snapshot_payload(
            campaign=campaign,
            filepath=filepath,
            anchor=anchor,
            observations=observations,
            constraints=constraints,
            round_plans=round_plans,
            round_schedules=round_schedules,
            campaign_id=campaign_id,
            target_salt=target_salt,
            objectives=objectives,
            al_strategy=al_strategy,
            history=history,
            discovery_summary=discovery_summary,
            metadata=metadata,
        )

    def import_campaign_snapshot(
        self,
        source: Union[str, Path, Dict[str, Any], WetLabCampaignSnapshot],
    ) -> WetLabCampaignSnapshot:
        """Import and validate a portable wet-lab campaign snapshot."""
        return load_snapshot_payload(source)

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
        *,
        lang: str = "en",
        config: Optional[CampaignConfig] = None,
    ) -> CampaignResult:
        """
        Execute Round 0 end-to-end MAP campaign across all three phases.
        Accepts optional `config=CampaignConfig(...)`.
        """
        cfg = (
            config
            if config is not None
            else CampaignConfig(
                query=query,
                from_extraction=from_extraction,
                additive_name=additive_name,
                published_conc_mM=published_conc_mM,
                smiles=smiles,
                parent_electrolyte=parent_electrolyte,
                target_salt=target_salt,
                doe_method=doe_method,
                num_samples=num_samples,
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
                lang=lang,
            )
        )

        if cfg.cycler_data is not None and cfg.use_benchmark:
            raise ValueError(
                "Cannot combine real experimental 'cycler_data' with synthetic 'use_benchmark=True'."
            )

        target_dir = Path(cfg.output_dir) if cfg.output_dir else self.output_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        campaign_id = f"CAMP_{_slugify_token(cfg.target_salt)}_{uuid.uuid4().hex[:6]}"
        logger.info("Starting End-to-End MAP Campaign: %s", campaign_id)

        emit_progress(
            cfg.progress_callback,
            0,
            _total_rounds_hint,
            {
                "phase": "discovery",
                "stage": "start",
                "campaign_id": campaign_id,
                "progress_fraction": 0.05 / max(_total_rounds_hint, 1),
                "message": get_text("orch_msg_discovery_start", lang=cfg.lang),
            },
        )

        extraction, discovery_summary = resolve_discovery_input(self.run_discovery, cfg)

        logger.info("Executing Phase 2: Design of Experiments & Dispensing Schedule Generator")
        emit_progress(
            cfg.progress_callback,
            0,
            _total_rounds_hint,
            {
                "phase": "formulation",
                "stage": "start",
                "method": cfg.doe_method,
                "num_samples": cfg.num_samples,
                "progress_fraction": 0.20 / max(_total_rounds_hint, 1),
                "message": get_text(
                    "orch_msg_formulation_start",
                    lang=cfg.lang,
                    num_samples=cfg.num_samples,
                    method=cfg.doe_method.upper(),
                    target_salt=cfg.target_salt,
                ),
            },
        )

        plan, schedule = self.run_formulation(
            extraction=extraction,
            config=FormulationConfig(
                target_salt=cfg.target_salt,
                method=cfg.doe_method,
                num_samples=cfg.num_samples,
                rack_format=cfg.rack_format,
                total_volume_uL=cfg.total_volume_uL,
                additive_stock_conc_mM=cfg.additive_stock_conc_mM,
                salt_stock_conc_M=cfg.salt_stock_conc_M,
                published_conc_override=cfg.published_conc_mM,
                parent_electrolyte_override=cfg.parent_electrolyte,
                additive_name_override=cfg.additive_name,
                smiles_override=cfg.smiles,
                min_pipette_uL=cfg.min_pipette_uL,
                seed=cfg.seed,
                lang=cfg.lang,
            ),
        )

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
            min_pipette_uL=cfg.min_pipette_uL,
            enforce_stock_balance=cfg.enforce_stock_balance,
            enforce_min_pipette=cfg.enforce_min_pipette,
        )

        (target_dir / "doe_plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        (target_dir / "dispensing_schedule.json").write_text(
            schedule.model_dump_json(indent=2), encoding="utf-8"
        )

        active_oracle = cfg.oracle
        if cfg.use_benchmark and active_oracle is None:
            active_oracle = SyntheticElectrolyteOracle.from_constraints(
                constraints=locked_constraints,
                solubility_limit_mM=plan.anchor.solubility_limit_mM,
                protocol_max_hours=cfg.oracle_protocol_max_hours,
                seed=cfg.seed,
            )

        logger.info("Executing Phase 3: Electrochemical Characterization & Ingestion")
        cell_results, observations = self._evaluate_batch(
            plan=plan,
            schedule=schedule,
            iteration_round=0,
            target_dir=target_dir,
            cycler_data=cfg.cycler_data,
            use_benchmark=cfg.use_benchmark,
            oracle=active_oracle,
            assigned_files=set(),
            technique=cfg.technique,
            area_cm2=cfg.area_cm2,
            active_mass_mg=cfg.active_mass_mg,
            drop_rest_min=cfg.drop_rest_min,
            no_html=cfg.no_html,
            progress_callback=cfg.progress_callback,
            total_rounds=_total_rounds_hint,
            lang=cfg.lang,
        )

        pareto_candidates, best_cand = self.compute_pareto_frontier(cell_results)
        hv_r0 = compute_campaign_pareto_hypervolume(observations)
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
            target_salt=cfg.target_salt,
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
                "oracle_seed": int(active_oracle.seed if active_oracle is not None else cfg.seed),
                "oracle_protocol_max_hours": float(
                    active_oracle.protocol_max_hours
                    if active_oracle is not None
                    else cfg.oracle_protocol_max_hours
                ),
                "technique": cfg.technique,
                "area_cm2": float(cfg.area_cm2),
                "active_mass_mg": cfg.active_mass_mg,
                "drop_rest_min": cfg.drop_rest_min,
                "no_html": cfg.no_html,
            },
        )

        summary_path = target_dir / "campaign_summary.json"
        summary_path.write_text(campaign.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Campaign execution completed. Summary saved to: %s", summary_path)

        emit_progress(
            cfg.progress_callback,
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
                "message": get_text(
                    "orch_msg_round0_complete",
                    lang=cfg.lang,
                    total=len(cell_results),
                    viable=n_viable_r0,
                    pareto=len(pareto_candidates),
                ),
            },
        )

        return campaign

    def run_adaptive_iteration(
        self,
        campaign: CampaignResult,
        num_samples: int = DEFAULT_DOE_SAMPLES,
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
        kernel_factory: Optional[Callable[[int], Any]] = None,
        progress_callback: Optional[ProgressCallback] = None,
        total_rounds: Optional[int] = None,
        *,
        lang: str = "en",
        config: Optional[BOConfig] = None,
        analysis_config: Optional[AnalysisConfig] = None,
    ) -> CampaignResult:
        """
        Execute an adaptive Phase 3 -> Phase 2 Constrained Bayesian Optimization iteration.
        Accepts optional `config=BOConfig(...)` and `analysis_config=AnalysisConfig(...)`.
        """
        if cycler_data is not None and use_benchmark:
            raise ValueError(
                "Cannot combine real experimental 'cycler_data' with synthetic 'use_benchmark=True'."
            )

        eff_batch_size = config.batch_size if config is not None else num_samples
        eff_strategy = config.al_strategy if config is not None else al_strategy
        eff_seed = config.seed if config is not None else seed
        eff_rack_override = config.rack_format if config is not None else rack_format
        eff_vol_override = config.total_volume_uL if config is not None else total_volume_uL
        eff_objectives = resolve_objectives(config.objectives if config is not None else objectives)
        eff_min_dist = config.min_dist_norm if config is not None else min_dist_norm
        eff_kernel_factory = config.kernel_factory if config is not None else kernel_factory
        eff_lang = config.lang if config is not None else lang

        target_dir = Path(
            analysis_config.output_dir
            if (analysis_config is not None and analysis_config.output_dir is not None)
            else (output_dir if output_dir else campaign.output_dir)
        )
        target_dir.mkdir(parents=True, exist_ok=True)

        next_round = (
            max([c.iteration_round for c in campaign.cell_results] + [campaign.iteration_round], default=0)
            + 1
        )
        eff_total_rounds = max(int(total_rounds or (next_round + 1)), next_round + 1)
        logger.info(
            "Executing Adaptive BO Iteration Round %d for campaign %s",
            next_round,
            campaign.campaign_id,
        )

        base_plan, rf, tot_vol, locked_constraints = resolve_adaptive_constraints(
            campaign,
            rack_format=eff_rack_override,
            total_volume_uL=eff_vol_override,
            constraints=constraints,
        )
        base_anchor = base_plan.anchor

        strat_disp = eff_strategy
        if (eff_lang or "en").strip().lower() != "en":
            s_low = (eff_strategy or "balanced").strip().lower()
            s_norm = (
                "exploration"
                if any(tok in s_low for tok in ("fast", "explor", "ucb", "thompson"))
                else ("exploitation" if any(tok in s_low for tok in ("refin", "exploit", "greedy")) else "balanced")
            )
            s_loc = get_text(f"bo_strategy_mode_{s_norm}", lang=eff_lang)
            if s_loc != f"bo_strategy_mode_{s_norm}":
                strat_disp = s_loc

        emit_progress(
            progress_callback,
            next_round,
            eff_total_rounds,
            {
                "phase": "bo_propose",
                "stage": "start",
                "iteration_round": next_round,
                "al_strategy": eff_strategy,
                "num_samples": eff_batch_size,
                "progress_fraction": (next_round + 0.15) / eff_total_rounds,
                "message": get_text(
                    "orch_msg_bo_propose_start",
                    lang=eff_lang,
                    round_num=next_round,
                    num_samples=eff_batch_size,
                    strategy=strat_disp,
                ),
            },
        )

        prior_obs = (
            list(campaign.observations)
            if len(campaign.observations) == len(campaign.cell_results) and campaign.observations
            else coerce_observations(campaign.cell_results)
        )
        existing_vials = list(campaign.dispensing_schedule.vials)

        adaptive_plan, schedule, bo_diag = self.suggest_next_batch(
            anchor=base_anchor,
            observations=prior_obs,
            constraints=locked_constraints,
            existing_vials=existing_vials,
            config=BOConfig(
                batch_size=eff_batch_size,
                al_strategy=eff_strategy,
                iteration_round=next_round,
                seed=eff_seed,
                rack_format=rf,
                total_volume_uL=tot_vol,
                additive_stock_conc_mM=locked_constraints.additive_stock_conc_mM,
                salt_stock_conc_M=locked_constraints.salt_stock_conc_M,
                deck_slot=campaign.dispensing_schedule.ot2_deck_slot,
                initial_vial_offset=len(existing_vials),
                start_sample_index=_next_sample_index(prior_obs, existing_vials),
                objectives=eff_objectives,
                min_dist_norm=eff_min_dist,
                kernel_factory=eff_kernel_factory,
                min_pipette_uL=locked_constraints.min_pipette_uL,
                lang=eff_lang,
            ),
        )

        (target_dir / f"doe_plan_round_{next_round}.json").write_text(
            adaptive_plan.model_dump_json(indent=2), encoding="utf-8"
        )
        (target_dir / f"dispensing_schedule_round_{next_round}.json").write_text(
            schedule.model_dump_json(indent=2), encoding="utf-8"
        )

        emit_progress(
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
                "message": get_text(
                    "orch_msg_bo_propose_complete",
                    lang=eff_lang,
                    round_num=next_round,
                    count=len(adaptive_plan.formulations),
                    solve_ms=bo_diag.solve_time_ms,
                ),
            },
        )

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

        if analysis_config is not None:
            eff_technique = analysis_config.technique
            eff_area = float(analysis_config.area_cm2)
            eff_mass = analysis_config.active_mass_mg
            eff_rest = analysis_config.drop_rest_min
            eff_no_html = bool(analysis_config.no_html)
        else:
            eff_technique, eff_area, eff_mass, eff_rest, eff_no_html = resolve_adaptive_analysis_params(
                campaign,
                technique=technique,
                area_cm2=area_cm2,
                active_mass_mg=active_mass_mg,
                drop_rest_min=drop_rest_min,
                no_html=no_html,
            )

        new_cell_results, new_observations = self._evaluate_batch(
            plan=adaptive_plan,
            schedule=schedule,
            iteration_round=next_round,
            target_dir=target_dir,
            cycler_data=cycler_data,
            use_benchmark=use_benchmark,
            oracle=active_oracle,
            assigned_files=collect_previously_assigned_files(campaign.cell_results),
            technique=eff_technique,
            area_cm2=eff_area,
            active_mass_mg=eff_mass,
            drop_rest_min=eff_rest,
            no_html=eff_no_html,
            progress_callback=progress_callback,
            total_rounds=eff_total_rounds,
            lang=eff_lang,
        )

        pareto_candidates, best_cand = self.compute_pareto_frontier(
            list(campaign.cell_results) + list(new_cell_results)
        )
        hv_now, n_viable_now = merge_adaptive_round_results(
            campaign,
            adaptive_plan=adaptive_plan,
            schedule=schedule,
            bo_diag=bo_diag,
            new_cell_results=new_cell_results,
            new_observations=new_observations,
            next_round=next_round,
            pareto_candidates=pareto_candidates,
            best_cand=best_cand,
        )

        summary_path = target_dir / "campaign_summary.json"
        summary_path.write_text(campaign.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Adaptive iteration %d completed. Summary saved to: %s", next_round, summary_path)

        emit_progress(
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
                "message": get_text(
                    "orch_msg_round_complete",
                    lang=eff_lang,
                    round_num=next_round,
                    total=len(campaign.cell_results),
                    pareto=len(pareto_candidates),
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
        initial_samples: int = DEFAULT_DOE_SAMPLES,
        max_iterations: int = 2,
        samples_per_iteration: int = DEFAULT_DOE_SAMPLES,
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
        kernel_factory: Optional[Callable[[int], Any]] = None,
        progress_callback: Optional[ProgressCallback] = None,
        *,
        lang: str = "en",
        config: Optional[CampaignConfig] = None,
    ) -> CampaignResult:
        """
        Execute an autonomous closed-loop Bayesian Optimization campaign across multiple rounds.
        Accepts optional `config=CampaignConfig(...)`.
        """
        cfg = (
            config
            if config is not None
            else CampaignConfig(
                query=query,
                from_extraction=from_extraction,
                additive_name=additive_name,
                published_conc_mM=published_conc_mM,
                smiles=smiles,
                parent_electrolyte=parent_electrolyte,
                target_salt=target_salt,
                doe_method=doe_method,
                num_samples=initial_samples,
                initial_samples=initial_samples,
                max_iterations=max_iterations,
                samples_per_iteration=samples_per_iteration,
                rack_format=rack_format,
                total_volume_uL=total_volume_uL,
                additive_stock_conc_mM=additive_stock_conc_mM,
                salt_stock_conc_M=salt_stock_conc_M,
                cycler_data=cycler_data,
                use_benchmark=use_benchmark,
                output_dir=output_dir,
                seed=seed,
                al_strategy=al_strategy,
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
                objectives=objectives,
                min_dist_norm=min_dist_norm,
                kernel_factory=kernel_factory,
                progress_callback=progress_callback,
                lang=lang,
            )
        )

        if isinstance(cfg.max_iterations, bool) or not isinstance(cfg.max_iterations, int) or cfg.max_iterations < 1:
            raise ValueError(f"max_iterations must be an integer >= 1, got {cfg.max_iterations!r}")

        logger.info(
            "Launching Closed-Loop BO Campaign: Target %s, %d iterations, %d initial + %d per adaptive round",
            cfg.target_salt,
            cfg.max_iterations,
            cfg.initial_samples,
            cfg.samples_per_iteration,
        )

        round0_cfg = replace(cfg, num_samples=cfg.initial_samples)
        campaign = self.run_full_campaign(
            config=round0_cfg,
            _total_rounds_hint=cfg.max_iterations,
        )

        shared_oracle = cfg.oracle
        if cfg.use_benchmark and shared_oracle is None and campaign.constraints is not None:
            shared_oracle = SyntheticElectrolyteOracle.from_constraints(
                constraints=campaign.constraints,
                solubility_limit_mM=campaign.formulation_plans[0].anchor.solubility_limit_mM,
                protocol_max_hours=cfg.oracle_protocol_max_hours,
                seed=cfg.seed,
            )

        resolved_objectives = resolve_objectives(cfg.objectives)
        for round_idx in range(1, cfg.max_iterations):
            logger.info(
                "Closed-Loop Feedback: Triggering BO adaptive round %d / %d",
                round_idx,
                cfg.max_iterations - 1,
            )
            campaign = self.run_adaptive_iteration(
                campaign=campaign,
                num_samples=cfg.samples_per_iteration,
                cycler_data=cfg.cycler_data,
                use_benchmark=cfg.use_benchmark,
                output_dir=cfg.output_dir,
                seed=cfg.seed + round_idx * 17,
                rack_format=cfg.rack_format,
                total_volume_uL=cfg.total_volume_uL,
                al_strategy=cfg.al_strategy,
                constraints=campaign.constraints,
                objectives=resolved_objectives,
                technique=cfg.technique,
                area_cm2=cfg.area_cm2,
                active_mass_mg=cfg.active_mass_mg,
                drop_rest_min=cfg.drop_rest_min,
                no_html=cfg.no_html,
                oracle=shared_oracle,
                oracle_protocol_max_hours=cfg.oracle_protocol_max_hours,
                min_dist_norm=cfg.min_dist_norm,
                kernel_factory=cfg.kernel_factory,
                progress_callback=cfg.progress_callback,
                total_rounds=cfg.max_iterations,
                lang=cfg.lang,
            )

        emit_progress(
            cfg.progress_callback,
            cfg.max_iterations - 1,
            cfg.max_iterations,
            {
                "phase": "campaign_complete",
                "campaign_id": campaign.campaign_id,
                "total_iterations": campaign.total_iterations,
                "total_cells": len(campaign.cell_results),
                "best_sample_id": campaign.best_sample_id,
                "best_score": campaign.best_candidate.performance_score if campaign.best_candidate else None,
                "progress_fraction": 1.0,
                "message": get_text(
                    "orch_msg_campaign_complete",
                    lang=cfg.lang,
                    campaign_id=campaign.campaign_id,
                    total_cells=len(campaign.cell_results),
                    total_iterations=campaign.total_iterations,
                ),
            },
        )

        return campaign
