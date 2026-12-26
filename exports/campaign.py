"""Autonomous Campaign Dossier exporters (`.xlsx`, `.docx`, `.txt`) & BO_Trace provenance audit.

Shares a single campaign view-model, cell summary extractor, BO provenance extractor, and
6-technique diagnostic builder (`exports.electrochemistry.extract_technique_diagnostic_rows`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from exports.electrochemistry import extract_technique_diagnostic_rows
from exports.formatting import fmt_num, format_failure_mode, is_finite_number, round_or_na
from exports.formulation import analyze_schedule_safety
from exports.openxml import make_docx, make_multi_sheet_xlsx
from models import (
    CampaignResult,
    DoEPlan,
    FormulatedCellResult,
    OptimizationObservation,
)
from orchestration.scoring import resolve_active_symmetric_metric


# -----------------------------------------------------------------------------
# BO Dossier Trace Extraction Helpers
# -----------------------------------------------------------------------------

def has_bo_trace(campaign: CampaignResult) -> bool:
    """Return True when campaign carries BO diagnostics, BO strategy, or hypervolume trace metadata."""
    plans = list(getattr(campaign, "formulation_plans", None) or [])
    if campaign.formulation_plan not in plans:
        plans.append(campaign.formulation_plan)

    for p in plans:
        method_l = str(getattr(p, "method", "") or "").strip().lower()
        if method_l in ("bayesian", "bo", "bayesian_optimization"):
            return True
        meta = getattr(p, "metadata", None) or {}
        if isinstance(meta, dict) and meta.get("bo_diagnostics"):
            return True

    for h in campaign.history or []:
        if isinstance(h, dict) and any(
            k in h for k in ("acquisition_function", "al_strategy", "pareto_hypervolume")
        ):
            return True

    c_meta = getattr(campaign, "metadata", None) or {}
    if isinstance(c_meta, dict) and any(
        k in c_meta for k in ("al_strategy", "bo_kernel", "oracle_seed")
    ):
        return True

    return False


_BO_TRACE_OBS_DISPLAY_META: Dict[str, Tuple[str, str]] = {
    "active_lifespan_hours": ("Lifespan", "h"),
    "mean_overpotential_mv": ("Overpotential", "mV"),
    "average_ce_percent": ("Average CE", "%"),
    "mean_nucleation_overpotential_mv": ("Nucleation Overpotential", "mV"),
    "capacity_retention_percent": ("Capacity Retention", "%"),
    "average_energy_efficiency_percent": ("Average EE", "%"),
    "asr_rct_ohm_cm2": ("Rct·A", "Ω·cm²"),
    "charge_transfer_resistance_rct_ohm": ("Rct", "Ω"),
    "asr_rs_ohm_cm2": ("Rs·A", "Ω·cm²"),
    "solution_resistance_rs_ohm": ("Rs", "Ω"),
    "electrochemical_stability_window_v": ("ESW", "V"),
    "corrosion_current_jcorr_ma_cm2": ("j_corr", "mA/cm²"),
    "nucleation_overpotential_mv": ("Nucleation Overpotential", "mV"),
    "peak_separation_delta_ep_mv": ("Peak Separation ΔEp", "mV"),
}


def _resolve_bo_trace_objective_specs(
    campaign: CampaignResult,
    plans: Sequence[DoEPlan],
    obs_list: Sequence[OptimizationObservation],
) -> Tuple[Any, Optional[Any]]:
    """
    Resolve the primary and secondary `ObjectiveSpec` definitions for BO_Trace calibration
    reporting across all 6 electrochemical techniques (`Zn||Zn`, `Zn||Cu`, `Full Cell`, `EIS`,
    `LSV`, `CV`) and custom objective keys.
    """
    from optimization.bo_engine import (
        ObjectiveSpec,
        TECHNIQUE_OBJECTIVE_PRESETS,
        get_default_objectives,
    )

    spec_by_key: Dict[str, Any] = {}
    preset_by_key: Dict[str, List[Any]] = {}
    for preset_specs in TECHNIQUE_OBJECTIVE_PRESETS.values():
        for sp in preset_specs:
            spec_by_key[sp.name] = sp
            preset_by_key[sp.name] = list(preset_specs)
            for fb in sp.fallback_keys:
                spec_by_key.setdefault(fb, sp)
                preset_by_key.setdefault(fb, list(preset_specs))

    def _spec_for_name(obj_name: str) -> Any:
        matched = spec_by_key.get(obj_name)
        if matched is not None:
            return matched.model_copy(deep=True)
        return ObjectiveSpec(name=obj_name, display_name=obj_name)

    # 1. Explicit active_objectives / candidate prediction keys from latest BODiagnostics
    diag_obj_names: List[str] = []
    for p in reversed(plans):
        p_meta = getattr(p, "metadata", None) or {}
        raw_diag = p_meta.get("bo_diagnostics") if isinstance(p_meta, dict) else None
        diag = (
            raw_diag.model_dump()
            if (raw_diag is not None and hasattr(raw_diag, "model_dump"))
            else (raw_diag if isinstance(raw_diag, dict) else None)
        )
        if not diag:
            continue
        active_objs = diag.get("active_objectives") or []
        if isinstance(active_objs, (list, tuple)) and active_objs:
            diag_obj_names = [str(k) for k in active_objs if k]
            break
        for cand in diag.get("candidates") or []:
            cd = cand.model_dump() if hasattr(cand, "model_dump") else (cand if isinstance(cand, dict) else {})
            pm = cd.get("predicted_means") or {}
            if isinstance(pm, dict) and pm:
                diag_obj_names = [str(k) for k in pm.keys() if k]
                break
        if diag_obj_names:
            break

    if diag_obj_names:
        resolved = [_spec_for_name(k) for k in diag_obj_names[:2]]
        if len(resolved) == 1:
            preset_pair = preset_by_key.get(resolved[0].name)
            if preset_pair and len(preset_pair) >= 2:
                other = next((s.model_copy(deep=True) for s in preset_pair if s.name != resolved[0].name), None)
                return resolved[0], other
            return resolved[0], None
        return resolved[0], resolved[1]

    # 2. Campaign metadata objective profile (e.g., Custom Mode Tab 3/5)
    c_meta = getattr(campaign, "metadata", None) or {}
    profile = c_meta.get("bo_objective_profile") if isinstance(c_meta, dict) else None
    if isinstance(profile, str) and profile.strip():
        try:
            specs = get_default_objectives(profile)
            return specs[0], (specs[1] if len(specs) >= 2 else None)
        except ValueError:
            pass

    # 3. Infer from populated keys across campaign observations
    if obs_list:
        for tech_name in ("Zn||Zn", "Zn||Cu", "Full Cell", "EIS", "LSV", "CV"):
            preset_specs = TECHNIQUE_OBJECTIVE_PRESETS[tech_name]
            if any(any(sp.extract_raw(o) is not None for sp in preset_specs) for o in obs_list):
                copies = [sp.model_copy(deep=True) for sp in preset_specs]
                return copies[0], (copies[1] if len(copies) >= 2 else None)
        custom_keys: List[str] = []
        for o in obs_list:
            for k, v in (o.objectives or {}).items():
                if v is not None and k not in custom_keys:
                    custom_keys.append(k)
        if custom_keys:
            s1 = _spec_for_name(custom_keys[0])
            s2 = _spec_for_name(custom_keys[1]) if len(custom_keys) >= 2 else None
            return s1, s2

    # 4. Infer from attached electrochemical analysis reports
    for cell in campaign.cell_results or []:
        rep = getattr(cell, "analysis_report", None)
        tech = getattr(rep, "technique", None) if rep is not None else None
        tech_val = tech.value if (tech is not None and hasattr(tech, "value")) else (str(tech) if tech else "")
        if tech_val:
            try:
                specs = get_default_objectives(tech_val)
                return specs[0], (specs[1] if len(specs) >= 2 else None)
            except ValueError:
                pass

    default_specs = get_default_objectives("Zn||Zn")
    return default_specs[0], default_specs[1]


def _format_bo_trace_pred_header(spec: Optional[Any], fallback_label: str) -> str:
    if spec is None:
        return f"Predicted {fallback_label} μ ± σ"
    if spec.name == "active_lifespan_hours":
        return "Predicted Lifespan μ ± σ (h)"
    if spec.name == "mean_overpotential_mv":
        return "Predicted Overpotential μ ± σ (mV)"
    unit_sfx = f" ({spec.unit})" if getattr(spec, "unit", "") else ""
    return f"Predicted {spec.label} μ ± σ{unit_sfx}"


def _format_bo_trace_obs_header(spec: Optional[Any], fallback_label: str) -> str:
    if spec is None:
        return f"Observed {fallback_label}"
    label, unit = _BO_TRACE_OBS_DISPLAY_META.get(
        spec.name, (getattr(spec, "label", spec.name), getattr(spec, "unit", ""))
    )
    return f"Observed {label} ({unit})" if unit else f"Observed {label}"


def _extract_bo_trace_observed_value(obs: OptimizationObservation, spec: Optional[Any]) -> Any:
    if spec is None:
        return "N/A"
    raw = spec.extract_raw(obs)
    if raw is None and spec.name == "average_energy_efficiency_percent":
        fb = obs.objectives.get("energy_efficiency_percent")
        if fb is None:
            fb = obs.extra_metrics.get("energy_efficiency_percent")
        if is_finite_number(fb):
            raw = float(fb)
    if raw is None or not is_finite_number(raw):
        return "N/A"
    fval = float(raw)
    decimals = 4 if (0.0 < abs(fval) < 0.1) else 2
    return round_or_na(fval, decimals)


def _extract_bo_trace_predicted_str(
    pm: Dict[str, Any],
    ps: Dict[str, Any],
    spec: Optional[Any],
    fallback_keys: Sequence[str],
) -> str:
    keys: List[str] = []
    if spec is not None:
        for k in (spec.name, getattr(spec, "source_key", None), *getattr(spec, "fallback_keys", ())):
            if k and k not in keys:
                keys.append(str(k))
    for k in fallback_keys:
        if k and k not in keys:
            keys.append(str(k))
    for k in keys:
        if k in pm:
            m_v = pm.get(k)
            s_v = ps.get(k)
            if is_finite_number(m_v) and is_finite_number(s_v):
                return f"{float(m_v):.2f} ± {float(s_v):.2f}"
            return fmt_num(m_v, ".2f")
    return "N/A"


_PRED_OBJ1_FALLBACKS: Tuple[str, ...] = (
    "active_lifespan_hours",
    "average_ce_percent",
    "capacity_retention_percent",
    "asr_rct_ohm_cm2",
    "charge_transfer_resistance_rct_ohm",
    "electrochemical_stability_window_v",
    "nucleation_overpotential_mv",
)
_PRED_OBJ2_FALLBACKS: Tuple[str, ...] = (
    "mean_overpotential_mv",
    "mean_nucleation_overpotential_mv",
    "average_energy_efficiency_percent",
    "asr_rs_ohm_cm2",
    "solution_resistance_rs_ohm",
    "corrosion_current_jcorr_ma_cm2",
    "peak_separation_delta_ep_mv",
)


def _build_bo_round_row(
    r_idx: int,
    plan: DoEPlan,
    diag: Dict[str, Any],
    p_meta: Dict[str, Any],
    c_meta: Dict[str, Any],
    h_rec: Dict[str, Any],
    seed_val: Any,
    bo_strategies_seen: List[str],
    bo_acqs_seen: List[str],
) -> List[Any]:
    backend = str(diag.get("backend") or "sklearn_gp")
    kernel_name = str(
        p_meta.get("kernel")
        or c_meta.get("bo_kernel")
        or ("Matern(nu=2.5, ARD) + WhiteKernel" if "gp" in backend.lower() else backend)
    )
    strat = str(diag.get("strategy") or p_meta.get("al_strategy") or "balanced")
    acq_fn = str(diag.get("acquisition_function") or "feasible_ehvi")
    if strat not in bo_strategies_seen:
        bo_strategies_seen.append(strat)
    if acq_fn not in bo_acqs_seen:
        bo_acqs_seen.append(acq_fn)

    ls_map = diag.get("gp_lengthscales") or {}
    ls_parts = [
        f"{ok}:[{', '.join(fmt_num(x, '.2f') for x in lv)}]"
        for ok, lv in ls_map.items()
        if isinstance(lv, list)
    ]
    ls_str = "; ".join(ls_parts) if ls_parts else "N/A"

    v_n = diag.get("n_observations_viable", 0)
    f_n = diag.get("n_observations_failed", 0)
    c_n = diag.get("n_observations_censored", 0)
    hv_val = h_rec.get("pareto_hypervolume", diag.get("pareto_hypervolume"))
    best_sc = h_rec.get("best_score", diag.get("best_viable_score"))

    return [
        r_idx,
        str(plan.method).upper(),
        kernel_name,
        strat,
        acq_fn,
        len(plan.formulations),
        seed_val if seed_val is not None else "N/A",
        "Yes" if diag.get("is_cold_start") else "No",
        f"{v_n} / {f_n} / {c_n}",
        "Active" if diag.get("viability_classifier_active") else "Inactive",
        int(diag.get("tobit_em_iterations", 0)),
        ls_str,
        round_or_na(hv_val, 4),
        round_or_na(best_sc, 3),
        round_or_na(diag.get("solve_time_ms"), 2),
    ]


def _build_bo_candidate_row(
    r_idx: int,
    cand: Any,
    obs_by_sample: Dict[str, OptimizationObservation],
    spec1: Any,
    spec2: Optional[Any],
    matched_sample_ids: set[str],
) -> List[Any]:
    cd = cand.model_dump() if (cand is not None and hasattr(cand, "model_dump")) else (cand if isinstance(cand, dict) else {})
    sid = str(cd.get("sample_id") or "")
    matched_sample_ids.add(sid)
    obs = obs_by_sample.get(sid)
    pm = cd.get("predicted_means") or {}
    ps = cd.get("predicted_stds") or {}

    pred_obj1 = _extract_bo_trace_predicted_str(pm, ps, spec1, _PRED_OBJ1_FALLBACKS)
    pred_obj2 = _extract_bo_trace_predicted_str(pm, ps, spec2, _PRED_OBJ2_FALLBACKS)

    if obs is not None:
        obs_obj1: Any = _extract_bo_trace_observed_value(obs, spec1)
        obs_obj2: Any = _extract_bo_trace_observed_value(obs, spec2)
        obs_status = obs.status
        obs_fm = format_failure_mode(obs.failure_mode)
        obs_viable = "Yes" if obs.is_viable else "No"
        obs_cens = "Yes" if obs.is_censored else "No"
        obs_cb: Any = round_or_na(obs.censor_bound_hours, 2)
        obs_orig = obs.data_origin
    else:
        obs_obj1 = "Pending"
        obs_obj2 = "Pending"
        obs_status = "pending_cycling"
        obs_fm = "None"
        obs_viable = "Pending"
        obs_cens = "No"
        obs_cb = "N/A"
        obs_orig = "pending"

    return [
        r_idx,
        sid or "N/A",
        round_or_na(cd.get("additive_conc_mM"), 2),
        round_or_na(cd.get("salt_conc_M"), 2),
        round_or_na(cd.get("acquisition_value"), 4),
        round_or_na(cd.get("viability_probability"), 3),
        pred_obj1,
        obs_obj1,
        pred_obj2,
        obs_obj2,
        obs_status,
        obs_fm,
        obs_viable,
        obs_cens,
        obs_cb,
        obs_orig,
    ]


def extract_bo_trace_data(
    campaign: CampaignResult,
) -> Tuple[List[List[Any]], List[List[Any]], str]:
    """
    Build structured BO provenance tables from `campaign.formulation_plans`,
    `campaign.observations`, `campaign.cell_results`, `campaign.history`, and `campaign.metadata`.

    Returns:
        `(round_summary_rows, calibration_audit_rows, strategy_label)`
    """
    plans = list(getattr(campaign, "formulation_plans", None) or [campaign.formulation_plan])
    obs_list: List[OptimizationObservation] = list(getattr(campaign, "observations", None) or [])
    if not obs_list and campaign.cell_results:
        obs_list = [OptimizationObservation.from_cell_result(c) for c in campaign.cell_results]

    obs_by_sample: Dict[str, OptimizationObservation] = {o.sample_id: o for o in obs_list}
    hist_by_round: Dict[int, Dict[str, Any]] = {
        int(h["iteration_round"]): h
        for h in (campaign.history or [])
        if isinstance(h, dict) and h.get("iteration_round") is not None
    }

    raw_c_meta = getattr(campaign, "metadata", None)
    c_meta: Dict[str, Any] = raw_c_meta if isinstance(raw_c_meta, dict) else {}
    default_seed = c_meta.get("oracle_seed")
    spec1, spec2 = _resolve_bo_trace_objective_specs(campaign, plans, obs_list)

    round_rows: List[List[Any]] = [[
        "Round", "Method", "Surrogate / Kernel", "Acquisition Policy", "Acquisition Function",
        "Batch Size (q)", "Seed", "Cold Start", "Viable / Failed / Censored", "Viability Classifier",
        "Tobit-EM Iters", "GP Lengthscales", "Pareto Hypervolume", "Best Viable Score", "Solve Time (ms)",
    ]]
    calib_rows: List[List[Any]] = [[
        "Round", "Sample ID", "Additive (mM)", "Salt (M)", "Acquisition Value", "P(viable)",
        _format_bo_trace_pred_header(spec1, "Objective 1"),
        _format_bo_trace_obs_header(spec1, "Objective 1"),
        _format_bo_trace_pred_header(spec2, "Objective 2"),
        _format_bo_trace_obs_header(spec2, "Objective 2"),
        "Observed Status", "Failure Mode", "Is Viable", "Is Censored", "Censor Bound (h)", "Data Origin",
    ]]

    bo_strategies_seen: List[str] = []
    bo_acqs_seen: List[str] = []
    matched_sample_ids: set[str] = set()

    for p in plans:
        r_idx = int(getattr(p, "iteration_round", 0))
        raw_p_meta = getattr(p, "metadata", None)
        p_meta: Dict[str, Any] = raw_p_meta if isinstance(raw_p_meta, dict) else {}
        raw_diag = p_meta.get("bo_diagnostics")
        diag = (
            raw_diag.model_dump()
            if (raw_diag is not None and hasattr(raw_diag, "model_dump"))
            else (raw_diag if isinstance(raw_diag, dict) else None)
        )
        h_rec = hist_by_round.get(r_idx, {})
        seed_val = p_meta.get("seed", default_seed)

        if diag:
            round_rows.append(
                _build_bo_round_row(
                    r_idx, p, diag, p_meta, c_meta, h_rec, seed_val, bo_strategies_seen, bo_acqs_seen
                )
            )
            for cand in diag.get("candidates") or []:
                calib_rows.append(
                    _build_bo_candidate_row(r_idx, cand, obs_by_sample, spec1, spec2, matched_sample_ids)
                )
        else:
            r_obs = [o for o in obs_list if o.iteration_round == r_idx and o.status != "pending_cycling"]
            v_n = sum(1 for o in r_obs if o.is_viable)
            f_n = sum(1 for o in r_obs if not o.is_viable)
            c_n = sum(1 for o in r_obs if o.is_censored)
            round_rows.append([
                r_idx, str(p.method).upper(), "N/A (Initial DoE)", "space_filling", str(p.method).lower(),
                len(p.formulations), seed_val if seed_val is not None else "N/A", "Yes",
                f"{v_n} / {f_n} / {c_n}", "Inactive", 0, "N/A",
                round_or_na(h_rec.get("pareto_hypervolume"), 4),
                round_or_na(h_rec.get("best_score"), 3), "N/A",
            ])

    for o in obs_list:
        if o.sample_id in matched_sample_ids:
            continue
        calib_rows.append([
            o.iteration_round, o.sample_id, round_or_na(o.additive_conc_mM, 2), round_or_na(o.salt_conc_M, 2),
            "N/A", "N/A", "N/A (Initial DoE)", _extract_bo_trace_observed_value(o, spec1),
            "N/A (Initial DoE)", _extract_bo_trace_observed_value(o, spec2),
            o.status, format_failure_mode(o.failure_mode),
            "Yes" if o.is_viable else "No", "Yes" if o.is_censored else "No",
            round_or_na(o.censor_bound_hours, 2), o.data_origin,
        ])

    r0_method = str(plans[0].method).upper() if plans else "DOE"
    if bo_acqs_seen:
        strategy_label = (
            f"{r0_method} -> Bayesian Optimization ({', '.join(bo_acqs_seen)}; policy={', '.join(bo_strategies_seen)})"
        )
    else:
        strategy_label = str(getattr(campaign.formulation_plan, "method", r0_method) or r0_method).upper()

    return round_rows, calib_rows, strategy_label


# -----------------------------------------------------------------------------
# Shared Campaign Cell Summary & View-Model
# -----------------------------------------------------------------------------

def extract_cell_summary_columns(c: FormulatedCellResult) -> Tuple[Any, Any, str]:
    """None-safe extraction of `(active_lifespan_or_cycles, overpot_or_retention, failure_mode)`."""
    act_h: Any = "N/A"
    overpot: Any = "N/A"
    fail_mode = "None"
    rep = c.analysis_report
    if rep is None:
        meta = getattr(c, "metadata", None) or {}
        if isinstance(meta, dict):
            raw_objs = meta.get("objectives")
            objs: Dict[str, Any] = raw_objs if isinstance(raw_objs, dict) else {}
            if "active_lifespan_hours" in objs or "mean_overpotential_mv" in objs:
                act_h = round_or_na(objs.get("active_lifespan_hours"), 1)
                overpot = round_or_na(objs.get("mean_overpotential_mv"), 1)
            elif "average_ce_percent" in objs or "mean_nucleation_overpotential_mv" in objs:
                act_h = fmt_num(objs.get("average_ce_percent"), ".1f", "% CE")
                overpot = round_or_na(objs.get("mean_nucleation_overpotential_mv"), 1)
            elif "capacity_retention_percent" in objs:
                act_h = fmt_num(objs.get("capacity_retention_percent"), ".1f", "% ret")
                overpot = fmt_num(objs.get("average_energy_efficiency_percent"), ".1f", "% EE")
            elif "asr_rct_ohm_cm2" in objs or "charge_transfer_resistance_rct_ohm" in objs:
                rs_v = (
                    objs.get("asr_rs_ohm_cm2")
                    if objs.get("asr_rs_ohm_cm2") is not None
                    else objs.get("solution_resistance_rs_ohm")
                )
                rct_v = (
                    objs.get("asr_rct_ohm_cm2")
                    if objs.get("asr_rct_ohm_cm2") is not None
                    else objs.get("charge_transfer_resistance_rct_ohm")
                )
                act_h = fmt_num(rs_v, ".2f", " Ω Rs")
                overpot = fmt_num(rct_v, ".2f", " Ω Rct")
            elif "electrochemical_stability_window_v" in objs:
                act_h = fmt_num(objs.get("electrochemical_stability_window_v"), ".2f", " V ESW")
                overpot = fmt_num(objs.get("corrosion_current_jcorr_ma_cm2"), ".4f", " mA/cm²")
            elif "peak_separation_delta_ep_mv" in objs or "nucleation_overpotential_mv" in objs:
                act_h = fmt_num(objs.get("peak_separation_delta_ep_mv"), ".1f", " mV ΔEp")
                overpot = fmt_num(objs.get("nucleation_overpotential_mv"), ".1f", " mV η_nuc")
            if meta.get("failure_mode"):
                fail_mode = format_failure_mode(meta.get("failure_mode"))
        return act_h, overpot, fail_mode

    if rep.symmetric_cell is not None:
        symm = rep.symmetric_cell
        raw_h = resolve_active_symmetric_metric(symm, "active_lifespan_hours", "total_lifespan_hours")
        raw_op = resolve_active_symmetric_metric(symm, "mean_overpotential_mv", "mean_overpotential_mv")
        act_h = round_or_na(raw_h, 1)
        overpot = round_or_na(raw_op, 1)
        tts = symm.total_test_summary
        fm_raw = (tts.get("failure_mode") if tts is not None and tts.get("failure_mode") else None) or symm.failure_mode
        fail_mode = format_failure_mode(fm_raw)
    elif rep.asymmetric_cell is not None:
        asym = rep.asymmetric_cell
        act_h = f"{asym.total_cycles} cycles"
        overpot = round_or_na(asym.mean_nucleation_overpotential_mv, 1)
        fail_mode = "Anomalous CE" if getattr(asym, "anomalous_ce_detected", False) else "None"
    elif rep.full_cell is not None:
        fc = rep.full_cell
        act_h = f"{fc.total_cycles} cycles"
        overpot = fmt_num(fc.capacity_retention_percent, ".1f", "% ret")
        fail_mode = "Anomalous CE" if getattr(fc, "anomalous_ce_detected", False) else "None"
    elif rep.eis is not None:
        act_h = fmt_num(rep.eis.solution_resistance_rs_ohm, ".2f", " Ω Rs")
        overpot = fmt_num(rep.eis.charge_transfer_resistance_rct_ohm, ".2f", " Ω Rct")
        fail_mode = "None"
    elif rep.lsv is not None:
        act_h = fmt_num(rep.lsv.electrochemical_stability_window_v, ".2f", " V ESW")
        overpot = fmt_num(rep.lsv.corrosion_current_jcorr_ma_cm2, ".4f", " mA/cm²")
        fail_mode = "None"
    elif rep.cv is not None:
        act_h = fmt_num(rep.cv.peak_separation_delta_ep_mv, ".1f", " mV ΔEp")
        overpot = fmt_num(rep.cv.nucleation_overpotential_mv, ".1f", " mV η_nuc")
        fail_mode = "None"
    elif rep.summary_metrics:
        act_h = round_or_na(rep.summary_metrics.get("active_lifespan_hours"), 1)
        overpot = round_or_na(rep.summary_metrics.get("mean_overpotential_mv"), 1)
        fail_mode = format_failure_mode(rep.summary_metrics.get("failure_mode"))

    return act_h, overpot, fail_mode


@dataclass(frozen=True)
class _CampaignContext:
    show_bo_trace: bool
    bo_round_rows: List[List[Any]]
    bo_calib_rows: List[List[Any]]
    strategy_label: str
    best: Optional[FormulatedCellResult]
    best_id: str
    best_score_num: Any
    best_score_str: str
    best_conc: str
    best_salt: str
    ceil_str: str
    cap_status_xlsx: str
    cap_status_docx: str
    pareto_qual: str
    disp_safety: Dict[str, Any]
    obs_by_sample: Dict[str, OptimizationObservation]


def _build_campaign_context(
    campaign: CampaignResult,
    include_bo_trace: Optional[bool] = None,
) -> _CampaignContext:
    show_bo_trace = has_bo_trace(campaign) if include_bo_trace is None else bool(include_bo_trace)
    bo_round_rows, bo_calib_rows, strategy_label = extract_bo_trace_data(campaign)

    best = campaign.best_candidate
    best_id = best.sample_id if best else "N/A"
    best_score_num = round_or_na(best.performance_score, 3) if best else "N/A"
    best_score_str = fmt_num(best.performance_score, ".3f") if best else "N/A"
    best_conc = fmt_num(best.additive_conc_mM, ".1f", " mM") if best else "N/A"
    best_salt = fmt_num(best.salt_conc_M, ".2f", " M") if best else "N/A"

    anchor = campaign.formulation_plan.anchor
    ceil_str = fmt_num(anchor.solubility_ceiling_mM, ".1f", " mM")
    if anchor.solubility_ceiling_mM is None:
        cap_xlsx = "Not Applied (Outside ESOL Domain / No SMILES)"
        cap_docx = "Not Applied (Outside ESOL Domain)"
    elif anchor.is_capped_by_solubility:
        cap_xlsx = "Active (Enforced 80% Saturation Ceiling)"
        cap_docx = "Enforced 80% Saturation Ceiling"
    else:
        cap_xlsx = "Safe Margin (Below Saturation)"
        cap_docx = "Safe Margin (Sub-saturation)"

    if best and best.is_pareto_optimal:
        pareto_qual = "(Optimal Pareto non-dominated candidate)"
    elif best:
        pareto_qual = "(Highest composite merit score; not marked Pareto non-dominated)"
    else:
        pareto_qual = "(No viable champion candidate identified yet)"

    obs_by_sample: Dict[str, OptimizationObservation] = {
        o.sample_id: o for o in (getattr(campaign, "observations", None) or [])
    }

    return _CampaignContext(
        show_bo_trace=show_bo_trace,
        bo_round_rows=bo_round_rows,
        bo_calib_rows=bo_calib_rows,
        strategy_label=strategy_label,
        best=best,
        best_id=best_id,
        best_score_num=best_score_num,
        best_score_str=best_score_str,
        best_conc=best_conc,
        best_salt=best_salt,
        ceil_str=ceil_str,
        cap_status_xlsx=cap_xlsx,
        cap_status_docx=cap_docx,
        pareto_qual=pareto_qual,
        disp_safety=analyze_schedule_safety(campaign.dispensing_schedule),
        obs_by_sample=obs_by_sample,
    )


# -----------------------------------------------------------------------------
# Campaign Dossier Exporters (.xlsx, .docx, .txt)
# -----------------------------------------------------------------------------

def generate_campaign_summary_xlsx(
    campaign: CampaignResult,
    include_bo_trace: Optional[bool] = None,
) -> bytes:
    """
    Generate publication-grade multi-sheet Microsoft Excel master dossier summarizing
    the end-to-end closed-loop materials acceleration campaign.
    """
    ctx = _build_campaign_context(campaign, include_bo_trace)
    best = ctx.best
    anchor = campaign.formulation_plan.anchor

    overview_rows: List[List[Any]] = [
        ["Executive Audit Metric", "Recorded Value", "Unit / Scope", "Description"],
        ["Campaign Identifier", campaign.campaign_id, "String", "Unique autonomous campaign tracking code"],
        ["Target Electrolyte Salt", campaign.target_salt, "Salt Chemistry", "Host deployment electrolyte salt"],
        ["Tested Additive Candidate", campaign.formulation_plan.additive_name, "Molecule", "Target functional additive evaluated"],
        ["Champion Sample ID", ctx.best_id, "Sample", "Top-performing formulation discovered"],
        ["Champion Formulation", f"{ctx.best_conc} in {ctx.best_salt} {campaign.target_salt}", "Composition", "Optimal concentration balance"],
        ["Champion Performance Score", ctx.best_score_num, "Score", "Multi-objective composite merit score"],
        ["Total Optimization Iterations", campaign.total_iterations, "Rounds", "Number of closed-loop active learning rounds"],
        ["Total Formulations Evaluated", len(campaign.cell_results), "Formulations", "Total individual cell formulations synthesized & tested"],
        ["Pareto-Optimal Candidates", len(campaign.pareto_optimal_candidates), "Candidates", "Non-dominated candidates on the trade-off frontier"],
        ["Optimization Strategy", ctx.strategy_label, "Algorithm", "Sampling and Bayesian optimization policy"],
        ["Robotic Labware Format", campaign.dispensing_schedule.rack_format, "Labware", "Opentrons OT-2 vial rack configuration"],
        ["OT-2 Deck Slot", campaign.dispensing_schedule.ot2_deck_slot, "Slot Index", "Physical deck position on Opentrons OT-2"],
        ["Campaign Created Timestamp", campaign.created_at or "N/A", "ISO Timestamp", "Execution and archiving timestamp"],
    ]

    lit_rows: List[List[Any]] = [
        ["Literature / Physicochemical Metric", "Value", "Unit", "Physical Scaling Rationale & Mechanism"],
        ["Mined Candidate Molecule Name", campaign.formulation_plan.additive_name, "", "Functional additive extracted from peer-reviewed literature/patent corpus"],
        ["Literature Baseline Parent Salt", anchor.parent_salt, "", "Reference electrolyte salt system reported in source publication"],
        ["Published Literature Concentration", round_or_na(anchor.published_concentration, 2), anchor.published_unit, "Original reported additive dosing concentration"],
        ["Target Electrolyte Salt Chemistry", campaign.target_salt, "", "Deployment host electrolyte salt for autonomous testing"],
        ["Concentration Scaling Factor", round_or_na(anchor.scaling_factor, 3), "x", "Thermodynamic scaling factor aligning solvation coordination numbers"],
        ["Shifted Reference Concentration", round_or_na(anchor.shifted_anchor_conc, 2), anchor.anchor_unit, "Concentration shifted for target salt prior to DoE bounding"],
        ["DoE Exploration Min Concentration", round_or_na(anchor.min_conc, 2), "mM", "Lower boundary of parameter exploration space"],
        ["DoE Exploration Max Concentration", round_or_na(anchor.max_conc, 2), "mM", "Upper boundary of parameter exploration space"],
        ["Delaney ESOL Estimated Solubility", round_or_na(anchor.solubility_limit_mM, 2), "mM", "Thermodynamic saturation solubility limit estimated via Delaney ESOL model"],
        ["Delaney ESOL 80% Saturation Ceiling", round_or_na(anchor.solubility_ceiling_mM, 2), "mM", "Enforced safety boundary preventing salt precipitation in robotic channels"],
        ["Delaney ESOL Capping Status", ctx.cap_status_xlsx, "Status", "Guardrail enforcement state for autonomous robotic safety"],
        ["Physical Scaling Rationale", anchor.electrolyte_adjustment_rationale, "", "Mechanistic rationale for concentration shifting and solvation adjustment"],
        ["Identified Functional Groups", ", ".join(anchor.functional_groups) if anchor.functional_groups else "None detected", "", "Molecular motifs responsible for interphase regulation and desolvation"],
    ]
    if getattr(anchor, "unit_conversion_warning", None):
        lit_rows.append(["Unit Conversion Warning", anchor.unit_conversion_warning, "Alert", "Original reported unit could not be converted to molar concentration"])

    disp_rows: List[List[Any]] = [[
        "Vial ID", "Sample ID", "Deck Slot", "Rack Format", "Row", "Column",
        "Target Total Vol (µL)", "Additive Stock (µL)", "Salt Stock (µL)", "Water Diluent (µL)",
        "Additive Conc (mM)", "Salt Conc (M)", "Aspiration Rate (µL/s)", "Dispense Rate (µL/s)",
        "Feasible", "Warnings / Status",
    ]]
    for v in campaign.dispensing_schedule.vials:
        disp_rows.append([
            v.vial_id,
            getattr(v, "sample_id", None) or v.vial_id,
            getattr(v, "slot", campaign.dispensing_schedule.ot2_deck_slot),
            campaign.dispensing_schedule.rack_format,
            v.row,
            v.col,
            round_or_na(v.target_volume_uL, 1),
            round_or_na(v.additive_stock_uL, 1),
            round_or_na(v.salt_stock_uL, 1),
            round_or_na(v.water_uL, 1),
            round_or_na(v.additive_conc_mM, 2),
            round_or_na(v.salt_conc_M, 2),
            round_or_na(getattr(v, "aspiration_rate_ul_s", campaign.dispensing_schedule.default_aspiration_rate_ul_s), 1),
            round_or_na(getattr(v, "dispense_rate_ul_s", campaign.dispensing_schedule.default_dispense_rate_ul_s), 1),
            "Yes" if getattr(v, "is_feasible", True) else "No",
            "; ".join(v.warnings) if v.warnings else ("Ready" if getattr(v, "is_feasible", True) else "Infeasible"),
        ])

    eval_rows: List[List[Any]] = [[
        "Sample ID", "Vial ID", "Round", "Additive Conc (mM)", "Salt Conc (M)",
        "Active Lifespan (h)", "Mean Overpotential (mV)", "Failure Mode",
        "Score", "Pareto Optimal", "Is Viable", "Is Censored", "Data Origin",
    ]]
    for c in campaign.cell_results:
        act_h, overpot, fail_mode = extract_cell_summary_columns(c)
        obs = ctx.obs_by_sample.get(c.sample_id)
        is_viable_str = ("Yes" if obs.is_viable else "No") if obs is not None else "N/A"
        is_cens_str = ("Yes" if obs.is_censored else "No") if obs is not None else "No"
        data_origin = (
            getattr(c, "data_origin", None)
            or (obs.data_origin if obs is not None else None)
            or "N/A"
        )
        eval_rows.append([
            c.sample_id,
            c.vial_id,
            getattr(c, "iteration_round", 0),
            round_or_na(c.additive_conc_mM, 2),
            round_or_na(c.salt_conc_M, 2),
            act_h,
            overpot,
            fail_mode,
            round_or_na(c.performance_score, 3),
            "Yes" if c.is_pareto_optimal else "No",
            is_viable_str,
            is_cens_str,
            data_origin,
        ])

    diag_rows: List[List[Any]] = [["Diagnostic Metric", "Measured Value", "Unit", "Physical Meaning & Interpretation"]]
    if best is not None:
        diag_rows.extend([
            ["Champion Sample Identifier", best.sample_id, "", "Designated top-performing electrolyte formulation"],
            ["Robotic Vial Allocation", best.vial_id, "", "Assigned Opentrons OT-2 rack position"],
            ["Additive Dosing Concentration", round_or_na(best.additive_conc_mM, 2), "mM", f"Optimized {campaign.formulation_plan.additive_name} concentration"],
            ["Target Salt Molarity", round_or_na(best.salt_conc_M, 2), "M", f"Optimized concentration of {campaign.target_salt}"],
            ["Optimization Composite Score", round_or_na(best.performance_score, 3), "Score", "Pareto-weighted multi-objective merit score"],
            [
                "Pareto Frontier Status",
                "Optimal (Non-dominated)" if best.is_pareto_optimal else "Sub-optimal",
                "Status",
                "Non-dominated trade-off balance on Pareto frontier" if best.is_pareto_optimal else "Not marked Pareto non-dominated",
            ],
        ])
        if best.analysis_report is not None:
            rep = best.analysis_report
            tech_str = rep.technique.value if hasattr(rep.technique, "value") else str(rep.technique)
            diag_rows.extend([
                ["Electrochemical Technique", tech_str, "", "Diagnostic testing protocol executed on champion candidate"],
                ["Electrode Active Area", round_or_na(rep.geometry.area_cm2, 4), "cm²", "Working electrode geometric active area"],
                ["Anode Material", rep.geometry.anode_material or "Zn foil", "", "Negative working electrode substrate"],
                ["Cathode Material", rep.geometry.cathode_material or "Zn foil / Counter", "", "Positive or counter electrode substrate"],
                ["Data Source File", rep.file_source or "Autonomous Ingestion", "", "Raw data origin and ingestion source"],
            ])
            tech_diag_rows, _ = extract_technique_diagnostic_rows(rep, mode="campaign_xlsx")
            diag_rows.extend(tech_diag_rows)
    else:
        diag_rows.append(["Status", "No champion cell analyzed in this campaign run", "", "Diagnostic data pending"])

    sheets: Dict[str, List[List[Any]]] = {
        "1_Executive_Overview": overview_rows,
        "2_Literature_Baseline": lit_rows,
        "3_Robotic_Dispensing": disp_rows,
        "4_Evaluated_Cells": eval_rows,
        "5_Diagnostic_Summary": diag_rows,
    }
    if ctx.show_bo_trace:
        bo_sheet_rows: List[List[Any]] = []
        bo_sheet_rows.extend(ctx.bo_round_rows)
        bo_sheet_rows.append([])
        bo_sheet_rows.append(["PER-CANDIDATE SURROGATE CALIBRATION & CENSORING AUDIT"])
        bo_sheet_rows.extend(ctx.bo_calib_rows)
        sheets["BO_Trace"] = bo_sheet_rows

    return make_multi_sheet_xlsx(sheets)


def generate_campaign_summary_docx(
    campaign: CampaignResult,
    include_bo_trace: Optional[bool] = None,
) -> bytes:
    """
    Generate formal scientific executive report (.docx) summarizing the autonomous campaign
    with numbered sections and structured OpenXML tables across all 3 modules.
    """
    ctx = _build_campaign_context(campaign, include_bo_trace)
    best = ctx.best
    anchor = campaign.formulation_plan.anchor

    milestone_table = [
        ["Milestone Parameter", "Experimental Value / Configuration"],
        ["Campaign Identifier", str(campaign.campaign_id)],
        ["Target Electrolyte Salt Chemistry", str(campaign.target_salt)],
        ["Tested Functional Additive", str(campaign.formulation_plan.additive_name)],
        ["Optimization Strategy", ctx.strategy_label],
        ["Total Formulations Screened", str(len(campaign.cell_results))],
        ["Optimization Rounds Executed", str(campaign.total_iterations)],
        ["Pareto-Optimal Formulations", str(len(campaign.pareto_optimal_candidates))],
        ["Champion Sample Identifier", str(ctx.best_id)],
        ["Champion Formulation Composition", f"{ctx.best_conc} additive in {ctx.best_salt} {campaign.target_salt}"],
        ["Champion Performance Merit Score", str(ctx.best_score_str)],
        ["Dossier Generation Date", str(campaign.created_at or "N/A")],
    ]

    lit_table = [
        ["Physicochemical Parameter", "Literature Anchor", "MAP Scaled Formulation", "Guardrail & Status"],
        ["Host Electrolyte Salt", str(anchor.parent_salt), str(campaign.target_salt), "Host System Transfer"],
        [
            "Additive Baseline Concentration",
            f"{fmt_num(anchor.published_concentration, '.1f')} {anchor.published_unit}",
            f"{fmt_num(anchor.shifted_anchor_conc, '.2f')} {anchor.anchor_unit}",
            f"{fmt_num(anchor.scaling_factor, '.2f')}x Scaling Ratio",
        ],
        [
            "Parameter Exploration Range",
            "Single Data Point",
            f"[{fmt_num(anchor.min_conc, '.1f')}, {fmt_num(anchor.max_conc, '.1f')}] {anchor.anchor_unit}",
            "DoE Optimization Bounds",
        ],
        ["Delaney ESOL Solubility Ceiling", "Unreported", ctx.ceil_str, ctx.cap_status_docx],
        ["Mechanistic Scaling Rationale", "N/A", str(anchor.electrolyte_adjustment_rationale), "Solvation Sheath Coordination"],
    ]

    dispensing_table: List[List[str]] = [
        ["Vial ID", "Row/Col", "Deck Slot", "Additive Stock (µL)", "Salt Stock (µL)", "Water (µL)", "Additive (mM)", "Salt (M)", "Warnings"]
    ]
    for v in campaign.dispensing_schedule.vials:
        v_warn = "; ".join(v.warnings) if v.warnings else ("None" if getattr(v, "is_feasible", True) else "Infeasible")
        dispensing_table.append([
            v.vial_id,
            f"{v.row}{v.col}",
            str(getattr(v, "slot", campaign.dispensing_schedule.ot2_deck_slot)),
            fmt_num(v.additive_stock_uL, ".1f"),
            fmt_num(v.salt_stock_uL, ".1f"),
            fmt_num(v.water_uL, ".1f"),
            fmt_num(v.additive_conc_mM, ".1f"),
            fmt_num(v.salt_conc_M, ".2f"),
            v_warn,
        ])
    if len(dispensing_table) == 1:
        dispensing_table.append(["None", "-", "-", "0.0", "0.0", "0.0", "0.0", "0.00", "None"])

    form_table: List[List[str]] = [
        ["Sample ID", "Vial", "Round", "Additive (mM)", "Salt (M)", "Active Life (h)", "Overpot (mV)", "Failure Mode", "Score", "Pareto?"]
    ]
    for c in campaign.cell_results:
        act_h, overpot, fail_mode = extract_cell_summary_columns(c)
        act_disp = fmt_num(act_h, ".1f") if is_finite_number(act_h) else str(act_h)
        op_disp = fmt_num(overpot, ".1f") if is_finite_number(overpot) else str(overpot)
        form_table.append([
            c.sample_id,
            c.vial_id,
            str(getattr(c, "iteration_round", 0)),
            fmt_num(c.additive_conc_mM, ".1f"),
            fmt_num(c.salt_conc_M, ".2f"),
            act_disp,
            op_disp,
            fail_mode,
            fmt_num(c.performance_score, ".2f"),
            "Yes" if c.is_pareto_optimal else "No",
        ])
    if len(form_table) == 1:
        form_table.append(["None", "-", "0", "0.0", "0.00", "N/A", "N/A", "None", "N/A", "No"])

    hist_table: List[List[str]] = [["Round", "New Samples", "Total Cumulative Cells", "Champion Sample", "Champion Score"]]
    for h in campaign.history or []:
        hist_table.append([
            str(h.get("iteration_round", 0)),
            str(h.get("new_samples", 0)),
            str(h.get("total_cells", 0)),
            str(h.get("best_sample_id") or "N/A"),
            fmt_num(h.get("best_score"), ".2f"),
        ])

    diag_table: List[List[Any]] = [["Diagnostic Metric", "Measured Value", "Unit", "Physical Meaning & Interpretation"]]
    if best and best.analysis_report:
        rep = best.analysis_report
        tech_str = rep.technique.value if hasattr(rep.technique, "value") else str(rep.technique)
        diag_table.extend([
            ["Electrochemical Technique", tech_str, "", "Diagnostic testing protocol"],
            ["Electrode Active Area", fmt_num(rep.geometry.area_cm2, ".4f"), "cm²", "Working electrode geometric area"],
            ["Anode Substrate", rep.geometry.anode_material or "Zn foil", "", "Negative working electrode substrate"],
        ])
        tech_diag_rows, _ = extract_technique_diagnostic_rows(rep, mode="campaign_docx")
        diag_table.extend(tech_diag_rows)
    else:
        diag_table.append(["Diagnostic Status", "Pending", "", "Electrochemical analysis data pending or not evaluated"])

    if anchor.solubility_ceiling_mM is not None:
        esol_para = (
            f"To prevent solute precipitation, salt salting-out, or fluidic channel clogging during automated liquid dispensing, "
            f"aqueous solubility was estimated using the Delaney ESOL thermodynamic model. The platform enforced an 80% saturation "
            f"safety ceiling ({ctx.ceil_str}), resulting in a guardrail status of: {ctx.cap_status_docx}."
        )
    else:
        esol_para = (
            "Delaney ESOL 80% saturation capping was not applied because the additive falls outside the ESOL "
            "applicability domain or lacks a valid molecular structure; verify aqueous solubility experimentally."
        )

    sections: List[Tuple[str, Any]] = [
        ("heading", "1. Executive Summary & Autonomous MAP Campaign Overview"),
        (
            "paragraph",
            f"This executive dossier compiles the complete closed-loop Materials Acceleration Platform (MAP) experimental investigation "
            f"({campaign.campaign_id}) for next-generation aqueous zinc battery electrolytes. The autonomous workflow bridges "
            f"Module 1 literature knowledge mining and physical solubility scaling, Module 2 Design of Experiments (DoE) / Bayesian "
            f"Optimization formulation planning and Opentrons OT-2 robotic execution, and Module 3 multi-technique electrochemical "
            f"cycling and failure mode diagnostics.",
        ),
        (
            "paragraph",
            f"Across {campaign.total_iterations} sequential optimization iteration(s), a total of {len(campaign.cell_results)} candidate "
            f"electrolyte formulations were systematically synthesized, assembled, and electrochemically profiled. The platform identified "
            f"{len(campaign.pareto_optimal_candidates)} Pareto-optimal formulation(s) balancing kinetic polarization and operational lifespan, "
            f"converging on champion candidate {ctx.best_id} ({ctx.best_conc} additive in {ctx.best_salt} {campaign.target_salt}) with a performance "
            f"merit score of {ctx.best_score_str}.",
        ),
        ("table", milestone_table),
        ("heading", "2. Module 1 Literature Mining, Delaney ESOL Solubility Capping & Scaling"),
        (
            "paragraph",
            f"Module 1 extracts reported additive chemistries from peer-reviewed literature and patent corpora, establishing a baseline "
            f"formulation anchor. To transfer this knowledge safely to the target {campaign.target_salt} host electrolyte, physical "
            f"concentration scaling and thermodynamic solubility guardrails were evaluated.",
        ),
        (
            "paragraph",
            f"The reference literature reported {campaign.formulation_plan.additive_name} in {anchor.parent_salt} at "
            f"{fmt_num(anchor.published_concentration, '.1f')} {anchor.published_unit}. Applying a mechanistic scaling factor of "
            f"{fmt_num(anchor.scaling_factor, '.2f')}x shifted the anchor concentration to {fmt_num(anchor.shifted_anchor_conc, '.2f')} "
            f"{anchor.anchor_unit} for {campaign.target_salt} ({anchor.electrolyte_adjustment_rationale}).",
        ),
        ("paragraph", esol_para),
        ("table", lit_table),
        ("heading", "3. Module 2 DoE Formulation Matrix & Opentrons OT-2 Pipetting Protocol"),
        (
            "paragraph",
            f"Module 2 generated a formulation matrix using {ctx.strategy_label}, exploring additive concentrations "
            f"[{fmt_num(anchor.min_conc, '.1f')}, {fmt_num(anchor.max_conc, '.1f')}] mM against target salt molarity ranges. "
            f"The design points were automatically translated into an Opentrons OT-2 robotic dispensing schedule with deck labware "
            f"mapping and microfluidic flow rate parameters.",
        ),
        ("bullet", f"Opentrons OT-2 Labware Format: {campaign.dispensing_schedule.rack_format}"),
        ("bullet", f"Deck Allocation: Slot {campaign.dispensing_schedule.ot2_deck_slot} with {len(campaign.dispensing_schedule.vials)} total vials configured"),
        ("bullet", f"Pipetting Flow Dynamics: {fmt_num(campaign.dispensing_schedule.default_aspiration_rate_ul_s, '.1f')} µL/s aspiration rate, {fmt_num(campaign.dispensing_schedule.default_dispense_rate_ul_s, '.1f')} µL/s dispense rate"),
    ]
    for w_msg in ctx.disp_safety["all_warnings"]:
        sections.append(("bullet", f"Dispensing Alert: {w_msg}"))
    sections.extend([
        ("paragraph", "Robotic liquid handling formulation coordinates and stock dispensing instructions:"),
        ("table", dispensing_table),
        ("heading", "4. Module 3 Battery Cycling Evaluation, Polarization & Failure Diagnostics"),
        (
            "paragraph",
            "Module 3 executed rigorous electrochemical testing on all formulated cells. Voltage timeseries data were analyzed "
            "via a two-stage signal processing engine to compute active cycling lifespan, mean overpotential, voltage hysteresis, "
            "and identify early diagnostic failure mechanisms (including dendritic short circuits, soft shorts, and interfacial passivation).",
        ),
        ("paragraph", "The complete formulation evaluation matrix across all optimization rounds is summarized below:"),
        ("table", form_table),
    ])

    if campaign.history:
        sections.extend([
            ("paragraph", "Sequential active learning progression across optimization rounds:"),
            ("table", hist_table),
        ])

    if ctx.show_bo_trace:
        sections.extend([
            ("subheading", "4B. Bayesian Optimization Surrogate Provenance & Calibration Trace (BO_Trace)"),
            (
                "paragraph",
                "Surrogate kernel configuration, acquisition policy, batch size, seed, Tobit-EM censoring iterations, "
                "and per-round predicted μ ± σ vs. observed outcomes (including P(viable) and right-censoring flags):",
            ),
            ("table", ctx.bo_round_rows),
            ("paragraph", "Per-candidate surrogate prediction calibration & censoring audit:"),
            ("table", ctx.bo_calib_rows),
        ])

    sections.extend([
        ("heading", "5. Top Recommended Formulation & Future Screening Recommendations"),
        (
            "paragraph",
            f"Based on multi-objective Pareto trade-off optimization between cycling lifespan and polarization overpotential, "
            f"Sample {ctx.best_id} is designated as the champion electrolyte formulation for {campaign.target_salt} chemistry.",
        ),
        ("bullet", f"Recommended Formulation: {ctx.best_conc} {campaign.formulation_plan.additive_name} in {ctx.best_salt} {campaign.target_salt}"),
        ("bullet", f"Performance Merit Score: {ctx.best_score_str} {ctx.pareto_qual}"),
        ("paragraph", "Champion candidate electrochemical diagnostic profile:"),
        ("table", diag_table),
        ("paragraph", "Strategic Next Steps & Translation Recommendations:"),
        ("bullet", "Pouch Cell & Prototype Scaling: Transition champion formulation from coin cells to multi-layer pouch cells to evaluate performance under commercial areal capacities (>2 mAh/cm²)."),
        ("bullet", "Operando Interfacial Spectroscopy: Perform in situ Raman, FTIR, and XRD to confirm the molecular coordination structure in the Zn²⁺ inner solvation sheath and passivating SEI film."),
        ("bullet", "Narrow-Range BO Refinement: Launch an active learning round localized around champion coordinates with exploitation policy to pinpoint the global optimum."),
        ("bullet", "Accelerated Calendar & Temperature Aging: Conduct high-temperature (45°C) and resting float tests to quantify hydrogen evolution suppression and corrosion inhibition over 1000+ hours."),
    ])

    return make_docx("Autonomous Zinc Battery Optimization — Laboratory Experiment Dossier", sections)


def generate_campaign_summary_txt(
    campaign: CampaignResult,
    include_bo_trace: Optional[bool] = None,
) -> str:
    """Generate human-readable, editable text report of the complete laboratory experiment dossier."""
    ctx = _build_campaign_context(campaign, include_bo_trace)
    anchor = campaign.formulation_plan.anchor

    lines = [
        "=" * 96,
        "AUTONOMOUS MATERIALS ACCELERATION PLATFORM (MAP) - LABORATORY EXPERIMENT DOSSIER",
        "=" * 96,
        "",
        "SECTION 1: EXECUTIVE SUMMARY & AUTONOMOUS MAP CAMPAIGN OVERVIEW",
        "-" * 96,
        f"Campaign Identifier       : {campaign.campaign_id}",
        f"Target Electrolyte Salt   : {campaign.target_salt}",
        f"Tested Functional Additive: {campaign.formulation_plan.additive_name}",
        f"Optimization Strategy     : {ctx.strategy_label}",
        f"Optimization Iterations   : {campaign.total_iterations} Round(s)",
        f"Total Formulations Tested : {len(campaign.cell_results)} Candidates",
        f"Pareto Optimal Candidates : {len(campaign.pareto_optimal_candidates)}",
        f"Champion Sample Discovered: {ctx.best_id} ({ctx.best_conc} additive in {ctx.best_salt} {campaign.target_salt})",
        f"Champion Merit Score      : {ctx.best_score_str} {ctx.pareto_qual}",
        f"Created Timestamp         : {campaign.created_at or 'N/A'}",
        "",
        "SECTION 2: MODULE 1 LITERATURE MINING, DELANEY ESOL SOLUBILITY CAPPING & SCALING",
        "-" * 96,
        f"Literature Baseline Salt  : {anchor.parent_salt}",
        f"Reported Baseline Conc    : {fmt_num(anchor.published_concentration, '.1f')} {anchor.published_unit}",
        f"Concentration Scaling     : {fmt_num(anchor.scaling_factor, '.2f')}x",
        f"Shifted Reference Conc    : {fmt_num(anchor.shifted_anchor_conc, '.2f')} {anchor.anchor_unit}",
        f"Exploration Range         : [{fmt_num(anchor.min_conc, '.1f')}, {fmt_num(anchor.max_conc, '.1f')}] {anchor.anchor_unit}",
        f"Delaney ESOL Saturation Cap: {ctx.ceil_str} (Active Capping: {anchor.is_capped_by_solubility})",
        f"Scaling Rationale         : {anchor.electrolyte_adjustment_rationale}",
    ]
    if getattr(anchor, "unit_conversion_warning", None):
        lines.append(f"Unit Conversion Warning   : {anchor.unit_conversion_warning}")

    lines.extend([
        "",
        "SECTION 3: MODULE 2 DoE FORMULATION MATRIX & OPENTRONS OT-2 PIPETTING PROTOCOL",
        "-" * 96,
        f"Robotic Labware Format    : {campaign.dispensing_schedule.rack_format}",
        f"Opentrons OT-2 Deck Slot  : Slot {campaign.dispensing_schedule.ot2_deck_slot}",
        f"Aspiration / Dispense Rate: {fmt_num(campaign.dispensing_schedule.default_aspiration_rate_ul_s, '.1f')} µL/s / {fmt_num(campaign.dispensing_schedule.default_dispense_rate_ul_s, '.1f')} µL/s",
        f"Total Dispensing Vials    : {len(campaign.dispensing_schedule.vials)}",
        f"{'Vial ID':<8} | {'Pos':<5} | {'Slot':<5} | {'Additive (µL)':<14} | {'Salt (µL)':<10} | {'Water (µL)':<11} | {'Additive (mM)':<14} | {'Salt (M)':<9} | {'Warnings'}",
        "-" * 96,
    ])
    for v in campaign.dispensing_schedule.vials:
        v_warn = "; ".join(v.warnings) if v.warnings else ("None" if getattr(v, "is_feasible", True) else "Infeasible")
        lines.append(
            f"{v.vial_id:<8} | {f'{v.row}{v.col}':<5} | {getattr(v, 'slot', campaign.dispensing_schedule.ot2_deck_slot):<5} | "
            f"{fmt_num(v.additive_stock_uL, '.1f'):<14} | {fmt_num(v.salt_stock_uL, '.1f'):<10} | "
            f"{fmt_num(v.water_uL, '.1f'):<11} | {fmt_num(v.additive_conc_mM, '.1f'):<14} | "
            f"{fmt_num(v.salt_conc_M, '.2f'):<9} | {v_warn}"
        )
    if ctx.disp_safety["all_warnings"]:
        lines.append("Dispensing Alerts:")
        for w_msg in ctx.disp_safety["all_warnings"]:
            lines.append(f"  - {w_msg}")

    lines.extend([
        "",
        "SECTION 4: MODULE 3 BATTERY CYCLING EVALUATION, POLARIZATION & FAILURE DIAGNOSTICS",
        "-" * 96,
        f"{'Sample ID':<10} | {'Vial':<5} | {'Round':<6} | {'Additive (mM)':<14} | {'Salt (M)':<9} | {'Active (h)':<11} | {'Overpot (mV)':<13} | {'Failure Mode':<20} | {'Score':<6} | {'Pareto':<6}",
        "-" * 96,
    ])
    for c in campaign.cell_results:
        act_h, overpot, fail_mode = extract_cell_summary_columns(c)
        act_disp = fmt_num(act_h, ".1f") if is_finite_number(act_h) else str(act_h)
        op_disp = fmt_num(overpot, ".1f") if is_finite_number(overpot) else str(overpot)
        score_val = fmt_num(c.performance_score, ".2f")
        lines.append(
            f"{c.sample_id:<10} | {c.vial_id:<5} | {getattr(c, 'iteration_round', 0):<6} | "
            f"{fmt_num(c.additive_conc_mM, '.1f'):<14} | {fmt_num(c.salt_conc_M, '.2f'):<9} | "
            f"{act_disp:<11} | {op_disp:<13} | {fail_mode:<20} | {score_val:<6} | {'Yes' if c.is_pareto_optimal else 'No':<6}"
        )

    if campaign.history:
        lines.extend([
            "",
            "SEQUENTIAL ACTIVE LEARNING ITERATION PROGRESSION:",
            "-" * 96,
            f"{'Round':<6} | {'New Samples':<12} | {'Cumulative Cells':<17} | {'Champion Sample':<16} | {'Champion Score':<14}",
            "-" * 96,
        ])
        for h in campaign.history:
            lines.append(
                f"{h.get('iteration_round', 0):<6} | {h.get('new_samples', 0):<12} | {h.get('total_cells', 0):<17} | "
                f"{str(h.get('best_sample_id') or 'N/A'):<16} | {fmt_num(h.get('best_score'), '.2f'):<14}"
            )

    if ctx.show_bo_trace:
        lines.extend([
            "",
            "BO_TRACE — BAYESIAN OPTIMIZATION PROVENANCE & SURROGATE CALIBRATION:",
            "-" * 96,
        ])
        for row in ctx.bo_round_rows:
            lines.append(" | ".join(str(x) for x in row))
        lines.append("-" * 96)
        lines.append("PER-CANDIDATE PREDICTED vs OBSERVED CALIBRATION & CENSORING:")
        for row in ctx.bo_calib_rows:
            lines.append(" | ".join(str(x) for x in row))

    lines.extend([
        "",
        "SECTION 5: TOP RECOMMENDED FORMULATION & FUTURE SCREENING RECOMMENDATIONS",
        "-" * 96,
        f"Champion Formulation      : Sample {ctx.best_id} ({ctx.best_conc} in {ctx.best_salt} {campaign.target_salt})",
        f"Champion Score            : {ctx.best_score_str} {ctx.pareto_qual}",
        "Translation Roadmap:",
        "1. Prototype Scaling       : Assemble multilayer pouch cells (>2 mAh/cm²) to assess commercial viability.",
        "2. Operando Characterization: In situ Raman / FTIR / XRD to verify Zn desolvation kinetics and SEI formation.",
        "3. Active Learning Bounds  : Launch localized BO round around champion coordinates for fine-tuning.",
        "4. Long-Term Calendar Aging: 1000+ hour resting tests at elevated temperatures (45°C) for corrosion rate audit.",
        "=" * 96,
        "END OF LABORATORY EXPERIMENT DOSSIER",
        "=" * 96,
    ])
    return "\n".join(lines)


_has_bo_trace = has_bo_trace
_extract_bo_trace_data = extract_bo_trace_data
_extract_cell_summary_columns = extract_cell_summary_columns

__all__ = [
    "extract_bo_trace_data",
    "extract_cell_summary_columns",
    "generate_campaign_summary_docx",
    "generate_campaign_summary_txt",
    "generate_campaign_summary_xlsx",
    "has_bo_trace",
    "_extract_bo_trace_data",
    "_extract_cell_summary_columns",
    "_has_bo_trace",
]
