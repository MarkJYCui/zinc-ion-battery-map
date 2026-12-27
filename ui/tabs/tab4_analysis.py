"""Tab 4 (Step 3: Electrochemical Analysis & BO Tell Panel) renderer."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from analysis.analyzer_cli import run_analysis
from analysis.visualization import (
    SUPPORTED_COMPARISON_TECHNIQUES,
    build_technique_comparison_figure,
    create_asymmetric_figures,
    create_cv_figure,
    create_dqdv_figure,
    create_full_cell_figures,
    create_generic_figures,
    create_lsv_figures,
    create_symmetric_figures,
)
from map_orchestrator import create_benchmark_cycler_file
from models import (
    DispensingSchedule,
    DoEPlan,
    ElectrochemicalAnalysisReport,
    OptimizationObservation,
)
from orchestration.scoring import extract_symmetric_failure_state, resolve_full_cell_ee
from ui.helpers import (
    escape_html,
    fmt_metric as _fmt_metric,
    persistent_expander,
    safe_float_or_none as _safe_float_or_none,
)
from ui.i18n import format_failure_mode, get_current_lang, get_text, tr
from ui.services.bo_ledger import (
    _build_slim_observation_from_report,
    _coerce_ledger_observations,
    _count_report_data_points,
    _extract_tell_preview_from_report,
    _match_filename_to_vial,
    _parse_cycler_bytes_in_temp,
    _upsert_observations_into_ledger,
    build_batch_tell_rows,
    build_tell_vial_choices,
)
from ui.state import (
    cached_export_batch_electrochemistry_xlsx,
    cached_export_batch_electrochemistry_zip,
    cached_generate_electrochemical_dataset_csv,
    cached_generate_electrochemical_dataset_xlsx,
)
from ui.tabs.shared import (
    SidebarContext,
    render_section_title,
    render_stage_metric_card,
    render_tech_file_banner,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

_TECHNIQUE_KEYS: Tuple[str, ...] = (
    "auto",
    "galvanostatic_symmetric",
    "galvanostatic_asymmetric",
    "galvanostatic_full_cell",
    "cv",
    "lsv",
)

_BENCHMARK_SCENARIO_KEYS: Tuple[str, ...] = ("stable", "short_60h")


def _get_technique_labels() -> Dict[str, str]:
    """Return localized display labels for Tab 4's electrochemical technique selector."""
    return {
        "auto": tr("technique_auto"),
        "galvanostatic_symmetric": tr("technique_symmetric"),
        "galvanostatic_asymmetric": tr("technique_asymmetric"),
        "galvanostatic_full_cell": tr("technique_full_cell"),
        "cv": tr("technique_cv"),
        "lsv": tr("technique_lsv"),
    }


def _is_unsupported_eis_report(report: Optional[ElectrochemicalAnalysisReport]) -> bool:
    """Return True when a parsed report represents EIS raw data (unsupported in Tab 4)."""
    if report is None:
        return False
    tech_str = report.technique.value if hasattr(report.technique, "value") else str(report.technique)
    return bool(getattr(report, "eis", None) is not None or str(tech_str).strip().lower() == "eis")


def _render_unsupported_eis_notice(active_report: ElectrochemicalAnalysisReport) -> None:
    """Render localized unsupported-EIS guard directing users to ZView/RelaxIS and Tab 3 BO Studio."""
    raw_name = str(active_report.file_source or active_report.sample_id or "EIS")
    safe_name = raw_name.replace("`", "'").replace("\n", " ").replace("\r", " ")
    st.warning(
        tr("tab4_eis_unsupported_warning", filename=safe_name),
        title=tr("tab4_eis_unsupported_title"),
    )
    st.info(tr("tab4_eis_unsupported_bo_info"))


# -----------------------------------------------------------------------------
# Feed Result into BO Campaign Ledger (Tell) Panel
# -----------------------------------------------------------------------------


def _render_tab4_batch_tell_section(
    *,
    ss: Any,
    valid_batch: List[Dict[str, Any]],
    ledger: List[OptimizationObservation],
    active_plan: Optional[DoEPlan],
    active_sched: Optional[DispensingSchedule],
    bo_profile: str,
    cur_lang: str,
) -> None:
    """Render multi-file batch QA review editor & 1-click batch Tell commit."""
    st.markdown("---")
    st.markdown(f"**📦 {escape_html(tr('tab4_batch_qa_title'))}**")
    def_add_b = float(active_plan.anchor.shifted_anchor_conc) if (active_plan and active_plan.anchor) else 10.0
    def_salt_b = float(active_plan.target_salt_default_molarity) if active_plan else 2.0

    batch_rows = build_batch_tell_rows(valid_batch, ledger, active_plan, active_sched, lang=cur_lang)
    batch_sig = hashlib.sha256(
        "|".join(f"{it['filename']}:{it['sha256']}" for it in valid_batch).encode("utf-8")
    ).hexdigest()[:12]
    edited_batch_df = st.data_editor(
        pd.DataFrame(batch_rows),
        key=f"tab4_batch_tell_editor_{batch_sig}",
        hide_index=True,
        width="stretch",
        disabled=["Filename", "Technique", "Primary", "Secondary", "QA Flags"],
        column_config={
            "Commit": st.column_config.CheckboxColumn(tr("bo_col_commit"), default=True),
            "Filename": st.column_config.TextColumn(tr("bo_col_filename")),
            "Sample ID": st.column_config.TextColumn(tr("bo_col_sample_id")),
            "Vial ID": st.column_config.TextColumn(tr("bo_col_vial_id")),
            "Round": st.column_config.NumberColumn(tr("bo_col_round"), min_value=0, step=1, format="%d"),
            "Additive (mM)": st.column_config.NumberColumn(tr("bo_col_additive_mm"), min_value=0.0, format="%.3f"),
            "Salt (M)": st.column_config.NumberColumn(tr("bo_col_salt_m"), min_value=0.0, format="%.3f"),
            "Technique": st.column_config.TextColumn(tr("bo_col_technique")),
            "Primary": st.column_config.TextColumn(tr("bo_col_primary")),
            "Secondary": st.column_config.TextColumn(tr("bo_col_secondary")),
            "Right-Censored": st.column_config.CheckboxColumn(tr("bo_col_right_censored")),
            "QA Flags": st.column_config.TextColumn(tr("bo_col_qa_flags")),
        },
        alt=tr("alt_tab4_batch_tell_editor"),
    )

    selected_indices = [idx for idx, row in edited_batch_df.iterrows() if bool(row.get("Commit", False))]
    if st.button(
        f"📦 {tr('tab4_tell_btn_commit_batch', count=len(selected_indices))}",
        key="btn_tab4_tell_commit_batch",
        type="primary",
        disabled=(len(selected_indices) == 0),
        width="stretch",
    ):
        new_obs_batch: List[OptimizationObservation] = []
        rep_cache: Dict[str, ElectrochemicalAnalysisReport] = dict(ss.get("tab4_committed_reports") or {})
        for idx in selected_indices:
            row = edited_batch_df.loc[idx]
            b_item = valid_batch[int(idx)]
            b_rep: ElectrochemicalAnalysisReport = b_item["report"]
            b_sid = str(row.get("Sample ID") or b_rep.sample_id).strip()
            ex_obs = next((o for o in ledger if o.sample_id.strip().lower() == b_sid.lower()), None)
            obs_b = _build_slim_observation_from_report(
                report=b_rep,
                sample_id=b_sid,
                vial_id=str(row.get("Vial ID") or "").strip() or None,
                iteration_round=int(_safe_float_or_none(row.get("Round")) or 0),
                additive_conc_mM=float(_safe_float_or_none(row.get("Additive (mM)")) or def_add_b),
                salt_conc_M=float(_safe_float_or_none(row.get("Salt (M)")) or def_salt_b),
                right_censored=bool(row.get("Right-Censored", False)),
                source_filename=str(b_item["filename"]),
                source_sha256=str(b_item["sha256"]),
                active_bo_profile=bo_profile,
                existing_obs=ex_obs,
            )
            new_obs_batch.append(obs_b)
            rep_cache[obs_b.sample_id] = b_rep

        while len(rep_cache) > 12:
            rep_cache.pop(next(iter(rep_cache)), None)

        updated_ledger = _upsert_observations_into_ledger(ledger, new_obs_batch)
        ss["bo_campaign_ledger"] = updated_ledger
        ss["_bo_ledger_last_synced_digest"] = None
        ss["tab4_committed_reports"] = rep_cache

        obs_n = sum(1 for o in updated_ledger if o.status != "pending_cycling")
        viab_n = sum(1 for o in updated_ledger if o.status != "pending_cycling" and o.is_viable)
        st.toast(
            tr(
                "tab4_tell_batch_committed_toast",
                count=len(new_obs_batch),
                observed=obs_n,
                viable=viab_n,
            ),
            icon="📦",
        )
        st.rerun()


def _seed_tab4_tell_form_state(
    ss: Any,
    *,
    active_report: ElectrochemicalAnalysisReport,
    active_filename: str,
    active_sha256: str,
    sel_match_lbl: str,
    sel_meta: Optional[Dict[str, Any]],
    active_plan: Optional[DoEPlan],
    preview: Dict[str, Any],
) -> None:
    """Seed Tab 4 Tell override widget keys whenever file, SHA, or matched vial changes."""
    seed_key = (active_filename, active_sha256, sel_match_lbl)
    if ss.get("_tab4_tell_last_seed_key") == seed_key:
        return
    ss["_tab4_tell_last_seed_key"] = seed_key
    if sel_meta is not None:
        ss["tab4_tell_sample_id"] = sel_meta["sample_id"]
        ss["tab4_tell_vial_id"] = sel_meta["vial_id"]
        ss["tab4_tell_add_conc"] = float(sel_meta["additive_conc_mM"])
        ss["tab4_tell_salt_conc"] = float(sel_meta["salt_conc_M"])
        ss["tab4_tell_round"] = int(sel_meta["iteration_round"])
    else:
        ss["tab4_tell_sample_id"] = active_report.sample_id or Path(active_filename).stem
        ss["tab4_tell_vial_id"] = ""
        ss["tab4_tell_add_conc"] = (
            float(active_plan.anchor.shifted_anchor_conc) if (active_plan and active_plan.anchor) else 10.0
        )
        ss["tab4_tell_salt_conc"] = float(active_plan.target_salt_default_molarity) if active_plan else 2.0
        ss["tab4_tell_round"] = 0
    ss["tab4_tell_censor_toggle"] = bool(preview["default_right_censored"])


def _render_tab4_tell_inputs_and_preview(
    preview: Dict[str, Any],
) -> Tuple[str, str, float, float, int, bool]:
    """Render Tab 4 Tell sample/concentration inputs, extracted KPI preview, QA flags, & censor toggle."""
    c_o1, c_o2, c_o3, c_o4, c_o5 = st.columns([1.2, 0.9, 1.1, 1.0, 0.7])
    with c_o1:
        tell_sid = str(st.text_input(tr("bo_col_sample_id"), key="tab4_tell_sample_id") or "").strip()
    with c_o2:
        tell_vid = str(
            st.text_input(
                tr("bo_col_vial_id"),
                key="tab4_tell_vial_id",
                placeholder=tr("tab4_tell_vial_placeholder"),
            )
            or ""
        ).strip()
    with c_o3:
        tell_add_c = float(
            st.number_input(
                tr("bo_col_additive_mm"),
                min_value=0.0,
                step=0.5,
                format="%.3f",
                key="tab4_tell_add_conc",
            )
        )
    with c_o4:
        tell_salt_c = float(
            st.number_input(
                tr("bo_col_salt_m"),
                min_value=0.0,
                step=0.1,
                format="%.3f",
                key="tab4_tell_salt_conc",
            )
        )
    with c_o5:
        tell_round = int(
            st.number_input(tr("bo_col_round"), min_value=0, max_value=50, step=1, key="tab4_tell_round")
        )

    p_items = preview["preview_items"]
    if p_items:
        for p_col, (p_lbl, p_val) in zip(st.columns(len(p_items)), p_items):
            with p_col:
                st.metric(p_lbl, p_val)

    if preview["overpotential_masked"]:
        is_passivated_mask = (
            str(preview.get("status") or "").strip().lower() == "passivated"
            or str(preview.get("failure_mode") or "").strip().lower() in {"polarization_cut_off", "passivation"}
        )
        if is_passivated_mask:
            qa_warns = preview.get("qa_warnings") or []
            pass_warn = str(qa_warns[0]) if qa_warns else tr("qa_warn_c1_instant_passivation")
            st.warning(f"⚠️ {pass_warn}")
        else:
            st.warning(f"⚠️ {tr('tab4_cycle1_short_masked_note')}")
    elif preview["qa_warnings"]:
        st.warning(f"⚠️ **{tr('tab4_qa_review_flags_label')}:** " + " • ".join(preview["qa_warnings"]))

    right_censored_flag = False
    if preview["suggested_profile"] == "Zn||Zn" and preview["is_viable"] and preview["failure_mode"] == "none":
        right_censored_flag = bool(
            st.toggle(
                tr("tab4_tell_censor_toggle"),
                key="tab4_tell_censor_toggle",
                help=tr("tab4_tell_censor_help"),
            )
        )
    return tell_sid, tell_vid, tell_add_c, tell_salt_c, tell_round, right_censored_flag


def _commit_tab4_single_tell_observation(
    *,
    ss: Any,
    active_report: ElectrochemicalAnalysisReport,
    active_filename: str,
    active_sha256: str,
    ledger: List[OptimizationObservation],
    bo_profile: str,
    tell_sid: str,
    tell_vid: str,
    tell_add_c: float,
    tell_salt_c: float,
    tell_round: int,
    right_censored_flag: bool,
) -> None:
    """Commit a single slim `OptimizationObservation` from Tab 4 into the BO ledger & rerun."""
    sid_final = tell_sid or active_report.sample_id or Path(active_filename).stem
    existing_match = next((o for o in ledger if o.sample_id.strip().lower() == sid_final.lower()), None)
    slim_obs = _build_slim_observation_from_report(
        report=active_report,
        sample_id=sid_final,
        vial_id=tell_vid or None,
        iteration_round=tell_round,
        additive_conc_mM=tell_add_c,
        salt_conc_M=tell_salt_c,
        right_censored=right_censored_flag,
        source_filename=active_filename,
        source_sha256=active_sha256,
        active_bo_profile=bo_profile,
        existing_obs=existing_match,
    )
    updated_ledger = _upsert_observations_into_ledger(ledger, [slim_obs])
    ss["bo_campaign_ledger"] = updated_ledger
    ss["_bo_ledger_last_synced_digest"] = None

    rep_cache: Dict[str, ElectrochemicalAnalysisReport] = dict(ss.get("tab4_committed_reports") or {})
    rep_cache[slim_obs.sample_id] = active_report
    if len(rep_cache) > 12:
        rep_cache.pop(next(iter(rep_cache)), None)
    ss["tab4_committed_reports"] = rep_cache

    obs_n = sum(1 for o in updated_ledger if o.status != "pending_cycling")
    viab_n = sum(1 for o in updated_ledger if o.status != "pending_cycling" and o.is_viable)
    st.toast(
        tr("tab4_tell_committed_toast", sample_id=slim_obs.sample_id, observed=obs_n, viable=viab_n),
        icon="✅",
    )
    st.rerun()


def _render_tab4_bo_tell_panel(
    *,
    active_report: ElectrochemicalAnalysisReport,
    active_filename: str,
    active_sha256: str,
    parsed_batch: List[Dict[str, Any]],
) -> None:
    """Render the bordered 'Feed Result into BO Campaign Ledger (Tell)' panel in Tab 4."""
    ss = st.session_state
    bo_profile = str(ss.get("bo_objective_profile", "Zn||Zn"))
    cur_lang = str(ss.get("app_language", "en") or "en")
    ledger = _coerce_ledger_observations(ss.get("bo_campaign_ledger", []))
    active_plan: Optional[DoEPlan] = (
        ss.get("custom_formulation_plan")
        or ss.get("extracted_formulation_plan")
        or ss.get("demo_formulation_plan")
    )
    active_sched: Optional[DispensingSchedule] = (
        ss.get("custom_dispensing_schedule")
        or ss.get("extracted_dispensing_schedule")
        or ss.get("demo_dispensing_schedule")
    )

    preview = _extract_tell_preview_from_report(active_report, lang=cur_lang)
    matched = _match_filename_to_vial(active_filename, ledger, active_plan, active_sched)
    vial_choices, default_choice_label = build_tell_vial_choices(
        ledger, active_plan, active_sched, matched, lang=cur_lang
    )
    choice_labels = [lbl for lbl, _ in vial_choices]
    choice_map = dict(vial_choices)

    file_seed_token = (active_filename, active_sha256, default_choice_label)
    if ss.get("_tab4_tell_last_file_token") != file_seed_token:
        ss["_tab4_tell_last_file_token"] = file_seed_token
        ss["tab4_tell_vial_match_select"] = default_choice_label
        ss["_tab4_tell_last_seed_key"] = None

    with st.container(border=True):
        render_section_title(tr("tab4_tell_panel_title"), margin_top="0")
        st.caption(tr("tab4_tell_panel_desc"))

        if ss.get("tab4_tell_vial_match_select") not in choice_labels:
            ss["tab4_tell_vial_match_select"] = default_choice_label

        sel_match_lbl = str(
            st.selectbox(
                tr("tab4_tell_match_label"),
                options=choice_labels,
                key="tab4_tell_vial_match_select",
                help=tr("tab4_tell_match_help"),
            )
            or default_choice_label
        )
        _seed_tab4_tell_form_state(
            ss,
            active_report=active_report,
            active_filename=active_filename,
            active_sha256=active_sha256,
            sel_match_lbl=sel_match_lbl,
            sel_meta=choice_map.get(sel_match_lbl),
            active_plan=active_plan,
            preview=preview,
        )

        tell_sid, tell_vid, tell_add_c, tell_salt_c, tell_round, right_censored_flag = (
            _render_tab4_tell_inputs_and_preview(preview)
        )

        c_btn1, c_btn2 = st.columns([1.3, 1.2], vertical_alignment="center")
        with c_btn1:
            if st.button(
                f"📤 {tr('tab4_tell_btn_commit')}",
                key="btn_tab4_tell_commit_single",
                type="primary",
                width="stretch",
            ):
                _commit_tab4_single_tell_observation(
                    ss=ss,
                    active_report=active_report,
                    active_filename=active_filename,
                    active_sha256=active_sha256,
                    ledger=ledger,
                    bo_profile=bo_profile,
                    tell_sid=tell_sid,
                    tell_vid=tell_vid,
                    tell_add_c=tell_add_c,
                    tell_salt_c=tell_salt_c,
                    tell_round=tell_round,
                    right_censored_flag=right_censored_flag,
                )

        with c_btn2:
            if st.button(f"🧪 {tr('tab4_tell_btn_return_tab3')}", key="btn_tab4_return_tab3", width="stretch"):
                ss["_pending_active_tab_id"] = "formulation"
                st.rerun()

        obs_cnt = sum(1 for o in ledger if o.status != "pending_cycling")
        viab_cnt = sum(1 for o in ledger if o.status != "pending_cycling" and o.is_viable)
        st.caption(
            tr(
                "tab4_tell_provenance_caption",
                label=tr("bo_viable_count_label"),
                viable=viab_cnt,
                observed=obs_cnt,
                sha=active_sha256[:12],
            )
        )

        valid_batch = [
            item
            for item in (parsed_batch or [])
            if item.get("report") is not None and not _is_unsupported_eis_report(item.get("report"))
        ]
        if len(valid_batch) > 1:
            _render_tab4_batch_tell_section(
                ss=ss,
                valid_batch=valid_batch,
                ledger=ledger,
                active_plan=active_plan,
                active_sched=active_sched,
                bo_profile=bo_profile,
                cur_lang=cur_lang,
            )


# -----------------------------------------------------------------------------
# File Ingestion, Batch QA Summary & Demo Benchmark Loaders
# -----------------------------------------------------------------------------


def _load_demo_60h_short_benchmark() -> ElectrochemicalAnalysisReport:
    """Generate and analyze the synthetic 60 h dendritic-short symmetric benchmark in-memory."""
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        create_benchmark_cycler_file(
            tmp_path,
            duration_hours=100.0,
            short_at_hour=60.0,
            plateau_voltage_v=0.035,
        )
        return run_analysis(
            tmp_path,
            technique_str="galvanostatic_symmetric",
            no_html=True,
            sample_id="benchmark_zn_symmetric_60h_short",
            file_source="benchmark_zn_symmetric_60h_short.csv",
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _load_demo_stable_benchmark() -> Optional[ElectrochemicalAnalysisReport]:
    """Analyze the bundled stable symmetric benchmark CSV without writing report HTML to disk."""
    benchmark_csv = _REPO_ROOT / "samples" / "benchmark_zn_symmetric_cell.csv"
    if not benchmark_csv.exists():
        return None
    return run_analysis(
        str(benchmark_csv),
        technique_str="galvanostatic_symmetric",
        no_html=True,
        sample_id="benchmark_zn_symmetric_cell",
        file_source="benchmark_zn_symmetric_cell.csv",
    )


def _ingest_uploaded_cycler_files(
    uploaded_list: List[Any],
    selected_technique: str,
    cur_lang: str,
) -> List[Dict[str, Any]]:
    """Parse uploaded cycler files whenever `(filename, sha256, technique)` fingerprint changes."""
    parsed_batch: List[Dict[str, Any]] = list(st.session_state.get("custom_analysis_batch") or [])
    if not uploaded_list:
        return parsed_batch

    upload_payloads = [(str(f.name), bytes(f.getvalue())) for f in uploaded_list]
    batch_fingerprint = (
        tuple((fname, hashlib.sha256(raw).hexdigest()) for fname, raw in upload_payloads),
        selected_technique,
    )
    need_reparse = st.session_state.get("uploaded_cycler_fingerprint") != batch_fingerprint or not parsed_batch
    if not need_reparse:
        return parsed_batch

    new_batch: List[Dict[str, Any]] = []
    parse_errors: List[str] = []
    for fname, raw in upload_payloads:
        rep_parsed, err_msg, file_sha = _parse_cycler_bytes_in_temp(raw, fname, technique_str=selected_technique)
        prev_meta = _extract_tell_preview_from_report(rep_parsed, lang=cur_lang) if rep_parsed is not None else None
        new_batch.append(
            {
                "filename": fname,
                "sha256": file_sha,
                "report": rep_parsed,
                "error": err_msg,
                "preview": prev_meta,
            }
        )
        if err_msg:
            parse_errors.append(f"{fname}: {err_msg}")

    st.session_state["custom_analysis_batch"] = new_batch
    st.session_state["uploaded_cycler_fingerprint"] = batch_fingerprint

    first_supported = next(
        (
            it
            for it in new_batch
            if it.get("report") is not None and not _is_unsupported_eis_report(it.get("report"))
        ),
        None,
    )
    first_valid = first_supported or next((it for it in new_batch if it.get("report") is not None), None)
    if first_valid is not None:
        st.session_state["custom_analysis_report"] = first_valid["report"]
        st.session_state["tab4_active_batch_idx"] = new_batch.index(first_valid)
        if len(new_batch) == 1:
            if first_supported is not None:
                st.success(tr("tab4_parse_single_success", filename=first_valid["filename"]))
        else:
            n_ok = sum(
                1
                for it in new_batch
                if it.get("report") is not None and not _is_unsupported_eis_report(it.get("report"))
            )
            if n_ok > 0:
                st.success(tr("tab4_parse_batch_success", ok=n_ok, total=len(new_batch)))
    else:
        st.session_state["custom_analysis_report"] = None

    for err_line in parse_errors:
        st.error(tr("tab4_parse_error", detail=err_line))

    return new_batch


def _build_batch_qa_rows(
    parsed_batch: List[Dict[str, Any]],
    qa_ledger: List[OptimizationObservation],
    qa_plan: Optional[DoEPlan],
    qa_sched: Optional[DispensingSchedule],
    *,
    lang: str = "en",
) -> List[Dict[str, Any]]:
    """Build QA summary rows mapping each uploaded cycler file to its matched sample and flags."""
    qa_rows: List[Dict[str, Any]] = []
    for item in parsed_batch:
        it_rep = item.get("report")
        it_match = _match_filename_to_vial(str(item["filename"]), qa_ledger, qa_plan, qa_sched)
        if it_rep is None:
            err_detail = item.get("error") or get_text("tab4_qa_unknown_parse_error", lang=lang)
            qa_rows.append(
                {
                    "File": item["filename"],
                    "Technique": get_text("tab4_qa_parse_error", lang=lang),
                    "Matched Sample": it_match["sample_id"] if it_match else "—",
                    "Vial": it_match["vial_id"] if it_match else "—",
                    "Primary Metric": "N/A",
                    "Secondary Metric": "N/A",
                    "QA Flags": get_text("tab4_qa_error_prefix", lang=lang, error=err_detail),
                }
            )
            continue

        if _is_unsupported_eis_report(it_rep):
            qa_rows.append(
                {
                    "File": item["filename"],
                    "Technique": "EIS",
                    "Matched Sample": it_match["sample_id"] if it_match else it_rep.sample_id,
                    "Vial": it_match["vial_id"] if it_match else "—",
                    "Primary Metric": "N/A",
                    "Secondary Metric": "N/A",
                    "QA Flags": get_text("tab4_eis_unsupported_qa_flag", lang=lang),
                }
            )
            continue

        it_prev = _extract_tell_preview_from_report(it_rep, lang=lang)
        flags_txt = "; ".join(it_prev["qa_warnings"]) if it_prev["qa_warnings"] else get_text("bo_qa_ok", lang=lang)
        qa_rows.append(
            {
                "File": item["filename"],
                "Technique": it_prev["suggested_profile"],
                "Matched Sample": it_match["sample_id"] if it_match else it_rep.sample_id,
                "Vial": it_match["vial_id"] if it_match else "—",
                "Primary Metric": it_prev["primary_summary"],
                "Secondary Metric": it_prev["secondary_summary"],
                "QA Flags": flags_txt,
            }
        )
    return qa_rows


def _format_batch_file_option(item: Dict[str, Any], *, lang: Optional[str] = None) -> str:
    """Format an uploaded batch file entry for Tab 4's active-file inspection pills."""
    eff_lang = lang or get_current_lang()
    fname = str(item["filename"])
    if _is_unsupported_eis_report(item.get("report")):
        return f"{fname} (EIS — {get_text('tab4_eis_unsupported_title', lang=eff_lang)})"
    prev = item.get("preview")
    profile = prev["suggested_profile"] if prev else get_text("tab4_batch_option_parsed", lang=eff_lang)
    return f"{fname} ({profile})"


def _compute_batch_fingerprint(parsed_batch: List[Dict[str, Any]]) -> str:
    """Return a short deterministic fingerprint for an uploaded batch list."""
    raw = "|".join(f"{it.get('filename', '')}:{it.get('sha256', '')}" for it in parsed_batch)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _build_batch_export_items(
    parsed_batch: List[Dict[str, Any]],
    qa_rows: List[Dict[str, Any]],
) -> Tuple[Mapping[str, Any], ...]:
    """Build deterministic batch export entries pairing each report with resolved QA metadata."""
    export_items: List[Mapping[str, Any]] = []
    for idx, item in enumerate(parsed_batch):
        qa_row = qa_rows[idx] if idx < len(qa_rows) else {}
        matched = str(qa_row.get("Matched Sample") or "").strip()
        qa_flags = str(qa_row.get("QA Flags") or "").strip()
        export_items.append(
            {
                "filename": str(item.get("filename") or ""),
                "report": item.get("report"),
                "matched_sample": None if matched in ("", "—") else matched,
                "qa_flags": qa_flags or None,
                "error": item.get("error"),
            }
        )
    return tuple(export_items)


def _render_batch_export_controls(
    parsed_batch: List[Dict[str, Any]],
    qa_rows: List[Dict[str, Any]],
) -> None:
    """Render 1-click multi-sheet .xlsx and bundled .zip download buttons for the batch."""
    export_items = _build_batch_export_items(parsed_batch, qa_rows)
    st.caption(tr("tab4_batch_export_label"))
    col_bx1, col_bx2 = st.columns(2)
    with col_bx1:
        st.download_button(
            tr("tab4_btn_batch_export_xlsx"),
            data=cached_export_batch_electrochemistry_xlsx(export_items),
            file_name="ZIB_MAP_Batch_Analysis.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            icon=":material/table_view:",
            width="stretch",
            key="tab4_btn_batch_export_xlsx",
            help=tr("tab4_help_batch_export_xlsx"),
            on_click="ignore",
        )
    with col_bx2:
        st.download_button(
            tr("tab4_btn_batch_export_zip"),
            data=cached_export_batch_electrochemistry_zip(export_items),
            file_name="ZIB_MAP_Batch_Datasets.zip",
            mime="application/zip",
            icon=":material/folder_zip:",
            width="stretch",
            key="tab4_btn_batch_export_zip",
            help=tr("tab4_help_batch_export_zip"),
            on_click="ignore",
        )


def _group_comparable_batch_files(
    parsed_batch: List[Dict[str, Any]],
) -> Tuple[Dict[str, List[Tuple[int, Dict[str, Any]]]], int]:
    """Group valid non-EIS batch entries by supported comparison technique (`>= 2` files per group)."""
    by_tech: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    valid_supported_count = 0
    for idx, item in enumerate(parsed_batch):
        rep = item.get("report")
        if rep is None or _is_unsupported_eis_report(rep):
            continue
        tech_val = rep.technique.value if hasattr(rep.technique, "value") else str(rep.technique)
        tech_norm = str(tech_val).strip().lower()
        if tech_norm not in SUPPORTED_COMPARISON_TECHNIQUES:
            continue
        valid_supported_count += 1
        by_tech.setdefault(tech_norm, []).append((idx, item))
    comparable = {tech: entries for tech, entries in by_tech.items() if len(entries) >= 2}
    return comparable, valid_supported_count


def _build_unique_file_labels(entries: List[Tuple[int, Dict[str, Any]]]) -> Dict[int, str]:
    """Build clean, deduplicated file labels for comparison multiselect and chart legends."""
    counts: Dict[str, int] = {}
    for _, item in entries:
        fname = str(item.get("filename") or "file").strip() or "file"
        counts[fname] = counts.get(fname, 0) + 1
    seen: Dict[str, int] = {}
    labels: Dict[int, str] = {}
    for idx, item in entries:
        fname = str(item.get("filename") or "file").strip() or "file"
        if counts[fname] > 1:
            seen[fname] = seen.get(fname, 0) + 1
            labels[idx] = f"{fname} ({seen[fname]})"
        else:
            labels[idx] = fname
    return labels


def _sync_session_widget_value(widget_key: str, shadow_key: str) -> None:
    """Mirror a single-select widget value into a sticky shadow session-state key."""
    val = st.session_state.get(widget_key)
    if val is not None:
        st.session_state[shadow_key] = val


def _render_sticky_segmented_choice(
    *,
    label: str,
    options: List[str],
    format_func: Any,
    widget_key: str,
    shadow_key: str,
) -> str:
    """Render a single-select segmented control that stays sticky across reruns and language switches."""
    cur_val = st.session_state.get(shadow_key, options[0])
    if cur_val not in options:
        cur_val = options[0]
    st.session_state[shadow_key] = cur_val
    if widget_key not in st.session_state or st.session_state.get(widget_key) not in options:
        st.session_state[widget_key] = cur_val

    raw_val = st.segmented_control(
        label,
        options=options,
        format_func=format_func,
        selection_mode="single",
        required=True,
        key=widget_key,
        on_change=_sync_session_widget_value,
        args=(widget_key, shadow_key),
        persist_state="session",
    )
    chosen = str(raw_val) if (raw_val is not None and str(raw_val) in options) else str(cur_val)
    st.session_state[shadow_key] = chosen
    return chosen


def _render_compare_mode_controls(active_tech: str) -> Dict[str, Any]:
    """Render technique-specific comparison mode toggles for symmetric and full-cell overlays."""
    if active_tech == "galvanostatic_symmetric":
        symm_labels = {
            "overpotential": tr("tab4_compare_symm_mode_overpotential"),
            "voltage_envelope": tr("tab4_compare_symm_mode_voltage"),
        }
        symm_mode = _render_sticky_segmented_choice(
            label=tr("tab4_compare_symm_mode_label"),
            options=["overpotential", "voltage_envelope"],
            format_func=lambda k: symm_labels.get(k, k),
            widget_key="tab4_compare_symm_mode",
            shadow_key="_tab4_compare_symm_mode",
        )
        return {"mode": symm_mode}

    if active_tech == "galvanostatic_full_cell":
        fc_labels = {
            "both": tr("tab4_compare_fc_mode_both"),
            "capacity": tr("tab4_compare_fc_mode_capacity"),
            "retention": tr("tab4_compare_fc_mode_retention"),
        }
        fc_mode = _render_sticky_segmented_choice(
            label=tr("tab4_compare_fc_mode_label"),
            options=["both", "capacity", "retention"],
            format_func=lambda k: fc_labels.get(k, k),
            widget_key="tab4_compare_fc_mode",
            shadow_key="_tab4_compare_fc_mode",
        )
        return {"mode": fc_mode}

    return {}


def _sync_compare_multiselect_state(
    *,
    scope_sig: str,
    group_indices: List[int],
    ms_key: str,
    ms_shadow_key: str,
) -> None:
    """Keep comparison multiselect defaulted to all files on batch/technique switch and valid across reruns."""
    if st.session_state.get("_tab4_compare_scope_sig") != scope_sig:
        st.session_state["_tab4_compare_scope_sig"] = scope_sig
        st.session_state[ms_shadow_key] = list(group_indices)
        st.session_state[ms_key] = list(group_indices)
        return

    cur_widget_val = st.session_state.get(ms_key)
    if ms_key not in st.session_state or not isinstance(cur_widget_val, list):
        saved_sel = [i for i in (st.session_state.get(ms_shadow_key) or []) if i in group_indices]
        st.session_state[ms_key] = saved_sel if saved_sel else list(group_indices)
        return

    cleaned = [i for i in cur_widget_val if i in group_indices]
    if len(cleaned) != len(cur_widget_val):
        st.session_state[ms_key] = cleaned


def _render_batch_comparison_panel(
    parsed_batch: List[Dict[str, Any]],
    *,
    cur_lang: str,
) -> None:
    """Render 'Compare All Files' overlay chart panel when >=2 valid non-EIS files share a technique."""
    comparable_groups, valid_supported_count = _group_comparable_batch_files(parsed_batch)
    if not comparable_groups:
        if valid_supported_count >= 2:
            st.caption(tr("tab4_compare_no_shared_technique_hint"))
        return

    technique_labels = _get_technique_labels()
    tech_options = list(comparable_groups.keys())
    batch_sig = _compute_batch_fingerprint(parsed_batch)

    with st.container(border=True):
        render_section_title(tr("tab4_compare_title"), margin_top="0")
        st.caption(tr("tab4_compare_desc"))

        if len(tech_options) > 1:
            active_tech = _render_sticky_segmented_choice(
                label=tr("tab4_compare_technique_label"),
                options=tech_options,
                format_func=lambda k: f"{technique_labels.get(k, k)} ({len(comparable_groups[k])})",
                widget_key="tab4_compare_technique_select",
                shadow_key="_tab4_compare_technique",
            )
        else:
            active_tech = tech_options[0]
            st.session_state["_tab4_compare_technique"] = active_tech
            st.caption(
                tr(
                    "tab4_compare_group_caption",
                    count=len(comparable_groups[active_tech]),
                    technique=technique_labels.get(active_tech, active_tech),
                )
            )

        group_entries = comparable_groups[active_tech]
        group_indices = [idx for idx, _ in group_entries]
        file_labels = _build_unique_file_labels(group_entries)
        ms_key = "tab4_compare_files_multiselect"
        ms_shadow_key = "_tab4_compare_selected_files"
        _sync_compare_multiselect_state(
            scope_sig=f"{batch_sig}:{active_tech}",
            group_indices=group_indices,
            ms_key=ms_key,
            ms_shadow_key=ms_shadow_key,
        )

        selected_indices = [
            int(idx)
            for idx in (
                st.multiselect(
                    tr("tab4_compare_files_label"),
                    options=group_indices,
                    format_func=lambda idx: file_labels.get(idx, str(idx)),
                    key=ms_key,
                    help=tr("tab4_compare_files_help"),
                    placeholder=tr("tab4_compare_files_placeholder"),
                    persist_state="session",
                )
                or []
            )
            if int(idx) in file_labels
        ]
        st.session_state[ms_shadow_key] = list(selected_indices)

        mode_kwargs = _render_compare_mode_controls(active_tech)
        if not selected_indices:
            st.info(tr("tab4_compare_select_files_prompt"))
            return
        if len(selected_indices) == 1:
            st.caption(tr("tab4_compare_min_two_hint"))

        comparison_items = [
            (file_labels[idx], parsed_batch[idx]["report"])
            for idx in selected_indices
            if parsed_batch[idx].get("report") is not None
        ]
        fig_cmp = build_technique_comparison_figure(
            active_tech,
            comparison_items,
            lang=cur_lang,
            **mode_kwargs,
        )
        tech_disp = technique_labels.get(active_tech, active_tech)
        st.plotly_chart(
            fig_cmp,
            width="stretch",
            config={
                "toImageButtonOptions": {
                    "format": "svg",
                    "scale": 3,
                    "filename": f"zib_map_compare_{active_tech}",
                }
            },
            alt=tr("alt_tab4_compare_chart", technique=tech_disp, count=len(comparison_items)),
        )


def _sync_active_batch_idx_from_pills() -> None:
    """Mirror the selected per-file pill index into canonical `tab4_active_batch_idx`."""
    picked = st.session_state.get("tab4_active_batch_file_select")
    if picked is not None:
        st.session_state["tab4_active_batch_idx"] = int(picked)


def _render_active_file_pills(
    parsed_batch: List[Dict[str, Any]],
    valid_indices: List[int],
    *,
    cur_lang: str,
) -> int:
    """Render 1-click per-file pills to switch active single-file inspection in a multi-file batch."""
    pills_key = "tab4_active_batch_file_select"
    batch_sig = _compute_batch_fingerprint(parsed_batch)
    cur_idx = int(st.session_state.get("tab4_active_batch_idx", valid_indices[0]))
    if cur_idx not in valid_indices:
        cur_idx = valid_indices[0]

    prev_sig = st.session_state.get("_tab4_active_batch_pills_sig")
    prev_synced = st.session_state.get("_tab4_active_batch_last_idx")
    widget_val = st.session_state.get(pills_key)
    external_idx_change = (
        prev_synced is not None
        and cur_idx != prev_synced
        and widget_val == prev_synced
    )
    if (
        prev_sig != batch_sig
        or pills_key not in st.session_state
        or widget_val not in valid_indices
        or external_idx_change
    ):
        st.session_state[pills_key] = cur_idx
        st.session_state["_tab4_active_batch_pills_sig"] = batch_sig

    raw_sel = st.pills(
        tr("tab4_inspect_analyzed_file_label"),
        options=valid_indices,
        format_func=lambda idx: _format_batch_file_option(parsed_batch[idx], lang=cur_lang),
        selection_mode="single",
        required=True,
        key=pills_key,
        help=tr("tab4_inspect_file_pills_help"),
        on_change=_sync_active_batch_idx_from_pills,
        wrap=True,
        persist_state="session",
    )
    sel_idx = int(raw_sel) if (raw_sel is not None and int(raw_sel) in valid_indices) else cur_idx
    st.session_state["tab4_active_batch_idx"] = sel_idx
    st.session_state["_tab4_active_batch_last_idx"] = sel_idx
    return sel_idx


def _render_batch_qa_summary(
    parsed_batch: List[Dict[str, Any]],
    *,
    cur_lang: str = "en",
) -> Tuple[Optional[ElectrochemicalAnalysisReport], str, str]:
    """Render multi-file QA review, 1-click batch export, Compare All Files overlay, & per-file pills."""
    if len(parsed_batch) == 1 and parsed_batch[0].get("report") is not None:
        return parsed_batch[0]["report"], str(parsed_batch[0]["filename"]), str(parsed_batch[0]["sha256"])

    if len(parsed_batch) <= 1:
        return None, "", ""

    qa_ledger = _coerce_ledger_observations(st.session_state.get("bo_campaign_ledger", []))
    qa_plan = (
        st.session_state.get("custom_formulation_plan")
        or st.session_state.get("extracted_formulation_plan")
        or st.session_state.get("demo_formulation_plan")
    )
    qa_sched = (
        st.session_state.get("custom_dispensing_schedule")
        or st.session_state.get("extracted_dispensing_schedule")
        or st.session_state.get("demo_dispensing_schedule")
    )

    active_report: Optional[ElectrochemicalAnalysisReport] = None
    active_filename = ""
    active_sha256 = ""

    with st.container(border=True):
        st.markdown(
            f"**🔍 {escape_html(tr('tab4_batch_qa_title'))}** "
            f"({tr('tab4_batch_files_count', count=len(parsed_batch))})"
        )
        qa_rows = _build_batch_qa_rows(parsed_batch, qa_ledger, qa_plan, qa_sched, lang=cur_lang)
        st.dataframe(
            pd.DataFrame(qa_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "File": st.column_config.TextColumn(tr("tab4_qa_col_file")),
                "Technique": st.column_config.TextColumn(tr("bo_col_technique")),
                "Matched Sample": st.column_config.TextColumn(tr("tab4_qa_col_matched_sample")),
                "Vial": st.column_config.TextColumn(tr("bo_col_vial")),
                "Primary Metric": st.column_config.TextColumn(tr("tab4_qa_col_primary_metric")),
                "Secondary Metric": st.column_config.TextColumn(tr("tab4_qa_col_secondary_metric")),
                "QA Flags": st.column_config.TextColumn(tr("bo_col_qa_flags")),
            },
            alt=tr("alt_tab4_batch_qa_table"),
        )
        _render_batch_export_controls(parsed_batch, qa_rows)

    _render_batch_comparison_panel(parsed_batch, cur_lang=cur_lang)

    valid_indices = [idx for idx, it in enumerate(parsed_batch) if it.get("report") is not None]
    if valid_indices:
        sel_idx = _render_active_file_pills(parsed_batch, valid_indices, cur_lang=cur_lang)
        active_report = parsed_batch[sel_idx]["report"]
        active_filename = str(parsed_batch[sel_idx]["filename"])
        active_sha256 = str(parsed_batch[sel_idx]["sha256"])

    return active_report, active_filename, active_sha256


def _resolve_active_report(
    active_report: Optional[ElectrochemicalAnalysisReport],
    *,
    is_demo: bool,
) -> Optional[ElectrochemicalAnalysisReport]:
    """Resolve the active report from batch upload, session state, or Demo benchmark loader."""
    if active_report is not None:
        return active_report
    if not is_demo:
        return st.session_state.get("custom_analysis_report")

    if st.session_state.get("custom_analysis_report"):
        return st.session_state.get("custom_analysis_report")
    if st.session_state.get("benchmark_analysis_report"):
        return st.session_state.get("benchmark_analysis_report")

    bench_rep = _load_demo_60h_short_benchmark()
    st.session_state["benchmark_analysis_report"] = bench_rep
    return bench_rep


# -----------------------------------------------------------------------------
# 5-Technique Analysis Panels + Generic Fallback
# -----------------------------------------------------------------------------


def _render_demo_benchmark_switcher() -> None:
    """Render Demo Mode symmetric benchmark loader controls."""
    if "benchmark_scenario_step3" not in st.session_state:
        st.session_state["benchmark_scenario_step3"] = "short_60h"
    elif st.session_state["benchmark_scenario_step3"] not in _BENCHMARK_SCENARIO_KEYS:
        legacy_val = str(st.session_state["benchmark_scenario_step3"] or "")
        st.session_state["benchmark_scenario_step3"] = "short_60h" if "60 h" in legacy_val else "stable"

    scenario_labels = {
        "stable": tr("tab4_benchmark_stable"),
        "short_60h": tr("tab4_benchmark_short_60h"),
    }
    col_bench_act, col_bench_choice = st.columns([1, 2.2], vertical_alignment="center")
    with col_bench_act:
        load_benchmark_btn = st.button(
            tr("btn_load_benchmark"),
            key="btn_load_benchmark_step3",
            width="stretch",
        )
    with col_bench_choice:
        benchmark_choice = str(
            st.radio(
                tr("tab4_benchmark_scenario_label"),
                options=list(_BENCHMARK_SCENARIO_KEYS),
                format_func=lambda k: scenario_labels.get(k, k),
                horizontal=True,
                label_visibility="collapsed",
                key="benchmark_scenario_step3",
            )
            or "short_60h"
        )

    if not load_benchmark_btn:
        return

    new_rep = _load_demo_60h_short_benchmark() if benchmark_choice == "short_60h" else _load_demo_stable_benchmark()
    if new_rep is not None:
        st.session_state["benchmark_analysis_report"] = new_rep
        st.session_state["custom_analysis_report"] = None
        st.session_state["custom_analysis_batch"] = []
        st.session_state["uploaded_cycler_fingerprint"] = None
    st.rerun()


def _extract_symmetric_stage_metrics(symm: Any) -> Dict[str, Any]:
    """Extract Stage 1 (active) and Stage 2 (total/failure) display metrics for a symmetric cell."""
    state = extract_symmetric_failure_state(symm)
    tot_dur = (
        state.nominal_duration_hours
        if state.nominal_duration_hours is not None
        else symm.total_lifespan_hours
    )
    # Keep Short-Circuit Detected consistent with soft_short_detected & canonical state,
    # while never flagging a passivated cell as shorted.
    short_det = bool(state.short_detected and not state.is_passivated)
    return {
        "act_lifespan": state.active_lifespan_hours,
        "act_cycles": state.active_cycles,
        "act_overpot": state.mean_overpotential_mv,
        "act_hyst": state.mean_hysteresis_mv,
        "tot_dur": tot_dur,
        "fail_mode_raw": state.failure_mode,
        "fail_t": state.failure_time_hours,
        "short_det": short_det,
    }


def _render_symmetric_panel(
    active_report: ElectrochemicalAnalysisReport,
    *,
    is_demo: bool,
    safe_file_src_html: str,
) -> None:
    """Render Two-Stage Metrics and dual-range voltage/overpotential charts for Zn||Zn symmetric cells."""
    symm = active_report.symmetric_cell
    if symm is None:
        return
    d = active_report.processed_data
    m = _extract_symmetric_stage_metrics(symm)
    fail_t_num = _safe_float_or_none(m["fail_t"])

    render_section_title(tr("sec_two_stage_metrics"))
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        render_stage_metric_card(1, tr("stage1_header"), tr("stage1_desc"))
        t1_c1, t1_c2 = st.columns(2)
        with t1_c1:
            st.metric(tr("tab4_metric_stable_lifespan"), _fmt_metric(m["act_lifespan"], ".1f", " h"))
            st.metric(
                tr("tab4_metric_active_cycles"),
                str(int(m["act_cycles"])) if _safe_float_or_none(m["act_cycles"]) is not None else "N/A",
            )
        with t1_c2:
            st.metric(tr("tab4_metric_mean_overpotential"), _fmt_metric(m["act_overpot"], ".1f", " mV"))
            st.metric(tr("tab4_metric_mean_hysteresis"), _fmt_metric(m["act_hyst"], ".1f", " mV"))

    with col_m2:
        render_stage_metric_card(2, tr("stage2_header"), tr("stage2_desc"))
        t2_c1, t2_c2 = st.columns(2)
        with t2_c1:
            st.metric(tr("tab4_metric_total_duration"), _fmt_metric(m["tot_dur"], ".1f", " h"))
            st.metric(tr("tab4_metric_failure_mode"), format_failure_mode(m["fail_mode_raw"]))
        with t2_c2:
            st.metric(
                tr("tab4_metric_time_of_failure"),
                f"{fail_t_num:.1f} h" if fail_t_num is not None else tr("tab4_value_none"),
            )
            st.metric(
                tr("tab4_metric_short_detected"),
                tr("common_yes") if m["short_det"] else tr("common_no"),
            )

    render_section_title(tr("sec_cycling_profiles"))
    if is_demo:
        _render_demo_benchmark_switcher()

    view_mode_map = {
        "stable": tr("view_stable_cycles"),
        "full": tr("view_full_test"),
        "zoom": tr("view_zoom_24h"),
    }
    view_mode = str(
        st.radio(
            tr("view_window_label"),
            ["stable", "full", "zoom"],
            format_func=lambda k: view_mode_map.get(k, k),
            horizontal=True,
            index=0,
            key="step3_view_mode_radio",
        )
        or "stable"
    )

    t_unit = (d.time_unit or "h") if d is not None else "h"
    if fail_t_num is not None:
        fail_mode_txt = format_failure_mode(m["fail_mode_raw"])
        if symm.failure_cycle is not None:
            st.error(
                tr(
                    "tab4_failure_detected_with_cycle",
                    time_h=fail_t_num,
                    cycle=symm.failure_cycle,
                    mode=fail_mode_txt,
                )
            )
        else:
            st.error(tr("tab4_failure_detected", time_h=fail_t_num, mode=fail_mode_txt))

    cur_lang = get_current_lang()
    fig_v, fig_cyc = create_symmetric_figures(
        active_report,
        view_mode=view_mode,
        voltage_title=f"{escape_html(tr('chart_voltage_title'))} ({safe_file_src_html})",
        cycle_title=escape_html(tr("chart_overpotential_title")),
        lang=cur_lang,
    )
    st.plotly_chart(
        fig_v,
        width="stretch",
        config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_symmetric_voltage_profile"}},
        alt=tr("alt_symm_voltage", t_unit=t_unit, source=active_report.file_source),
    )

    if fig_cyc is not None:
        st.plotly_chart(
            fig_cyc,
            width="stretch",
            config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_symmetric_cycle_metrics"}},
            alt=tr("alt_symm_cycle", source=active_report.file_source),
        )


def _render_asymmetric_panel(
    active_report: ElectrochemicalAnalysisReport,
    *,
    safe_file_src_html: str,
) -> None:
    """Render Zn||Cu asymmetric half-cell metrics and voltage/CE charts."""
    asymm = active_report.asymmetric_cell
    if asymm is None:
        return
    d = active_report.processed_data

    render_section_title(tr("sec_asymmetric_metrics"))
    col_as1, col_as2, col_as3, col_as4 = st.columns(4)
    with col_as1:
        st.metric(tr("asymm_avg_ce"), _fmt_metric(asymm.average_ce_percent, ".1f", " %"))
    with col_as2:
        st.metric(tr("asymm_final_ce"), _fmt_metric(asymm.final_ce_percent, ".1f", " %"))
    with col_as3:
        st.metric(tr("asymm_cum_cap"), _fmt_metric(asymm.cumulative_capacity_mah_cm2, ".2f", " mAh/cm²"))
    with col_as4:
        st.metric(tr("asymm_nuc_overpot"), _fmt_metric(asymm.mean_nucleation_overpotential_mv, ".1f", " mV"))

    for w_msg in asymm.warnings or []:
        st.warning(f"⚠️ {w_msg}")

    cur_lang = get_current_lang()
    fig_v, fig_as, _ = create_asymmetric_figures(
        active_report,
        voltage_title=f"{escape_html(tr('chart_voltage_title'))} ({safe_file_src_html})",
        lang=cur_lang,
    )
    if d is not None and d.voltage_v:
        st.plotly_chart(
            fig_v,
            width="stretch",
            config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_asymmetric_voltage_profile"}},
            alt=tr("alt_asym_voltage", source=active_report.file_source),
        )

    if fig_as is not None:
        st.plotly_chart(
            fig_as,
            width="stretch",
            config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_asymmetric_ce_profile"}},
            alt=tr("alt_asym_ce", source=active_report.file_source),
        )


def _render_full_cell_panel(
    active_report: ElectrochemicalAnalysisReport,
    *,
    safe_file_src_html: str,
) -> None:
    """Render full-cell capacity retention/CE/EE metrics, charts, and lazy dQ/dV expander."""
    fc = active_report.full_cell
    if fc is None:
        return
    d = active_report.processed_data
    cap_unit = getattr(fc, "capacity_unit", None) or "mAh/g"
    ee_val = resolve_full_cell_ee(fc)

    render_section_title(tr("sec_full_cell_metrics"))
    col_fc1, col_fc2, col_fc3, col_fc4, col_fc5 = st.columns(5)
    with col_fc1:
        st.metric(tr("fc_retention"), _fmt_metric(fc.capacity_retention_percent, ".1f", " %"))
    with col_fc2:
        st.metric(tr("fc_init_cap"), _fmt_metric(fc.initial_discharge_capacity_mah_g, ".1f", f" {cap_unit}"))
    with col_fc3:
        st.metric(tr("fc_final_cap"), _fmt_metric(fc.final_discharge_capacity_mah_g, ".1f", f" {cap_unit}"))
    with col_fc4:
        st.metric(tr("fc_avg_ce"), _fmt_metric(fc.average_coulombic_efficiency_percent, ".2f", " %"))
    with col_fc5:
        st.metric(tr("fc_energy_eff"), _fmt_metric(ee_val, ".1f", " %"))

    for w_msg in fc.warnings or []:
        st.warning(f"⚠️ {w_msg}")

    cur_lang = get_current_lang()
    is_summary = bool(d.metadata.get("is_cycle_summary", False)) if (d is not None and isinstance(d.metadata, dict)) else True
    fig_fc, fig_v = create_full_cell_figures(
        active_report,
        capacity_title=f"{escape_html(tr('fc_chart_title'))} ({safe_file_src_html})",
        voltage_title=tr("fig_fc_voltage_title_with_source", source=safe_file_src_html),
        lang=cur_lang,
    )
    if fig_v is not None:
        st.plotly_chart(
            fig_v,
            width="stretch",
            config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_full_cell_voltage_profile"}},
            alt=tr("alt_fc_voltage", source=active_report.file_source),
        )

    if fc.cycle_numbers and len(fc.cycle_numbers) >= 1:
        st.plotly_chart(
            fig_fc,
            width="stretch",
            config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_full_cell_capacity_ce"}},
            alt=tr("alt_fc_capacity_ce", unit=cap_unit, source=active_report.file_source),
        )

    if d is not None and (not is_summary) and len(d.voltage_v or []) >= 15:
        exp_dqdv = persistent_expander(
            f"📈 {tr('tab4_dqdv_expander_title')}",
            state_key="tab4_dqdv_exp",
            default_expanded=False,
        )
        if exp_dqdv.open:
            with exp_dqdv:
                fig_dqdv = create_dqdv_figure(active_report, lang=cur_lang)
                st.plotly_chart(
                    fig_dqdv,
                    width="stretch",
                    config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_dqdv_profile"}},
                    alt=tr("alt_dqdv", source=active_report.file_source),
                )


def _filter_cv_report_by_cycle(
    active_report: ElectrochemicalAnalysisReport,
    target_cycle: int,
) -> ElectrochemicalAnalysisReport:
    """Return a shallow-copied report whose processed CV arrays are filtered to `target_cycle`."""
    d = active_report.processed_data
    if d is None or d.cycle_number is None:
        return active_report
    idxs = [i for i, c in enumerate(d.cycle_number) if c == target_cycle]
    if not idxs:
        return active_report
    n_orig = len(d.voltage_v)

    def _pick_seq(seq: Optional[List[Any]]) -> Optional[List[Any]]:
        if seq is None or len(seq) != n_orig:
            return seq
        return [seq[i] for i in idxs]

    sub_d = d.model_copy(
        update={
            "time_s": _pick_seq(d.time_s),
            "display_time": _pick_seq(d.display_time),
            "voltage_v": _pick_seq(d.voltage_v),
            "current_ma": _pick_seq(d.current_ma),
            "current_density_ma_cm2": _pick_seq(d.current_density_ma_cm2),
            "capacity_mah": _pick_seq(d.capacity_mah),
            "areal_capacity_mah_cm2": _pick_seq(d.areal_capacity_mah_cm2),
            "specific_capacity_mah_g": _pick_seq(d.specific_capacity_mah_g),
            "dq_dv": _pick_seq(d.dq_dv),
            "cycle_number": _pick_seq(d.cycle_number),
            "step_index": _pick_seq(d.step_index),
        }
    )
    return active_report.model_copy(update={"processed_data": sub_d})


def _render_cv_panel(
    active_report: ElectrochemicalAnalysisReport,
    *,
    safe_file_src_html: str,
) -> None:
    """Render Cyclic Voltammetry peak metrics, optional cycle filter, and voltammogram."""
    cv = active_report.cv
    if cv is None:
        return
    d = active_report.processed_data

    render_section_title(tr("sec_cv_metrics"))
    col_cv1, col_cv2, col_cv3, col_cv4, col_cv5 = st.columns(5)
    with col_cv1:
        st.metric(tr("cv_epa"), _fmt_metric(cv.anodic_peak_potential_epa_v, ".3f", " V"))
    with col_cv2:
        st.metric(tr("cv_epc"), _fmt_metric(cv.cathodic_peak_potential_epc_v, ".3f", " V"))
    with col_cv3:
        st.metric(tr("cv_delta_ep"), _fmt_metric(cv.peak_separation_delta_ep_mv, ".1f", " mV"))
    with col_cv4:
        st.metric(tr("cv_ratio"), _fmt_metric(cv.current_ratio_ipa_ipc, ".2f"))
    with col_cv5:
        st.metric(tr("cv_plating_onset"), _fmt_metric(cv.plating_onset_potential_v, ".3f", " V"))

    has_cyc = bool(d is not None and d.cycle_number is not None and len(d.cycle_number) == len(d.voltage_v))
    unique_cycs = sorted(set(d.cycle_number)) if (has_cyc and d is not None and d.cycle_number) else []

    if len(unique_cycs) > 1:
        cyc_opts = ["all"] + [str(c) for c in unique_cycs[:20]]
        cyc_labels = {
            "all": tr("view_full_test"),
            **{str(c): tr("tab4_cv_cycle_option", cycle=c) for c in unique_cycs[:20]},
        }
        sel_cyc = str(
            st.selectbox(
                tr("tab4_cv_cycle_filter_label"),
                options=cyc_opts,
                format_func=lambda k: cyc_labels.get(k, k),
                key="cv_cyc_filter",
            )
            or "all"
        )
    else:
        sel_cyc = "all"

    if d is None:
        st.warning(tr("tab4_cv_trace_unavailable"))
        return

    cv_plot_report = (
        _filter_cv_report_by_cycle(active_report, int(sel_cyc))
        if (has_cyc and sel_cyc != "all")
        else active_report
    )
    cur_lang = get_current_lang()
    fig_cv = create_cv_figure(
        cv_plot_report,
        title=f"{escape_html(tr('chart_cv_title'))} ({safe_file_src_html})",
        lang=cur_lang,
    )
    st.plotly_chart(
        fig_cv,
        width="stretch",
        config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_cyclic_voltammetry"}},
        alt=tr("alt_cv", source=active_report.file_source),
    )


def _render_lsv_panel(active_report: ElectrochemicalAnalysisReport) -> None:
    """Render Linear Sweep Voltammetry & Tafel metrics and side-by-side polarization plots."""
    lsv = active_report.lsv
    if lsv is None:
        return
    d = active_report.processed_data

    render_section_title(tr("sec_lsv_metrics"))
    col_lsv1, col_lsv2, col_lsv3, col_lsv4, col_lsv5 = st.columns(5)
    with col_lsv1:
        st.metric(tr("lsv_ecorr"), _fmt_metric(lsv.corrosion_potential_ecorr_v, ".3f", " V"))
    with col_lsv2:
        st.metric(tr("lsv_jcorr"), _fmt_metric(lsv.corrosion_current_jcorr_ma_cm2, ".4f", " mA/cm²"))
    with col_lsv3:
        st.metric(tr("lsv_beta_c"), _fmt_metric(lsv.tafel_slope_cathodic_mv_per_dec, ".1f", " mV/dec"))
    with col_lsv4:
        st.metric(tr("lsv_beta_a"), _fmt_metric(lsv.tafel_slope_anodic_mv_per_dec, ".1f", " mV/dec"))
    with col_lsv5:
        st.metric(tr("lsv_her_onset"), _fmt_metric(lsv.her_onset_potential_v, ".3f", " V"))

    if d is None:
        st.warning(tr("tab4_lsv_trace_unavailable"))
        return

    cur_lang = get_current_lang()
    fig_lsv, fig_tafel = create_lsv_figures(active_report, height=390, lang=cur_lang)
    col_plot1, col_plot2 = st.columns(2)
    with col_plot1:
        st.plotly_chart(
            fig_lsv,
            width="stretch",
            config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_lsv_polarization"}},
            alt=tr("alt_lsv", source=active_report.file_source),
        )
    with col_plot2:
        st.plotly_chart(
            fig_tafel,
            width="stretch",
            config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_tafel_slope"}},
            alt=tr("alt_tafel", source=active_report.file_source),
        )


def _render_generic_panel(
    active_report: ElectrochemicalAnalysisReport,
    *,
    safe_file_src_html: str,
) -> None:
    """Render fallback general electrochemical potential/current summary & charts."""
    d = active_report.processed_data
    if d is None:
        st.warning(tr("tab4_generic_trace_unavailable"))
        return

    fin_v = [float(v) for v in (d.voltage_v or []) if _safe_float_or_none(v) is not None]
    fin_t = [float(t) for t in (d.display_time or []) if _safe_float_or_none(t) is not None]
    t_unit = d.time_unit or "h"

    render_section_title(tr("sec_general_cycling_metrics"))
    col_g1, col_g2, col_g3, col_g4 = st.columns(4)
    with col_g1:
        st.metric(tr("general_duration"), f"{max(fin_t):.1f} {t_unit}" if fin_t else "N/A")
    with col_g2:
        st.metric(tr("general_data_points"), f"{len(d.voltage_v or []):,}")
    with col_g3:
        st.metric(tr("general_max_v"), f"{max(fin_v):.4f} V" if fin_v else "N/A")
    with col_g4:
        st.metric(tr("general_min_v"), f"{min(fin_v):.4f} V" if fin_v else "N/A")

    cur_lang = get_current_lang()
    fig_gen, fig_i = create_generic_figures(
        active_report,
        voltage_title=tr("fig_gen_voltage_title_with_source", source=safe_file_src_html),
        lang=cur_lang,
    )
    fig_gen.update_layout(yaxis_title=tr("chart_voltage_y"))
    st.plotly_chart(
        fig_gen,
        width="stretch",
        config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_general_potential"}},
        alt=tr("alt_gen_voltage", source=active_report.file_source),
    )

    if fig_i is not None:
        st.plotly_chart(
            fig_i,
            width="stretch",
            config={"toImageButtonOptions": {"format": "svg", "scale": 3, "filename": f"{active_report.sample_id}_general_current"}},
            alt=tr("alt_gen_current", source=active_report.file_source),
        )


def _render_tab4_dataset_exports(active_report: ElectrochemicalAnalysisReport) -> None:
    """Render clean OriginLab / GraphPad Prism XLSX and CSV dataset download buttons."""
    if active_report.processed_data is None:
        return
    render_section_title(tr("sec_dataset_export"))
    col_dl_ds1, col_dl_ds2 = st.columns(2)
    with col_dl_ds1:
        st.download_button(
            tr("btn_dl_dataset_xlsx"),
            data=cached_generate_electrochemical_dataset_xlsx(active_report),
            file_name=f"{active_report.sample_id}_Clean_Dataset.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
            key="step3_btn_dl_dataset_xlsx",
            help=tr("help_dl_dataset_xlsx"),
        )
    with col_dl_ds2:
        st.download_button(
            tr("btn_dl_dataset_csv"),
            data=cached_generate_electrochemical_dataset_csv(active_report),
            file_name=f"{active_report.sample_id}_Clean_Timeseries.csv",
            mime="text/csv",
            width="stretch",
            key="step3_btn_dl_dataset_csv",
            help=tr("help_dl_dataset_csv"),
        )


# -----------------------------------------------------------------------------
# Public Tab 4 Entrypoint
# -----------------------------------------------------------------------------


def render_tab4_analysis(ctx: SidebarContext) -> None:
    """Render Tab 4 (Step 3: Electrochemical Analysis, 5-Technique Panels, & BO Tell)."""
    st.markdown(f"### **{tr('tab4_title' if ctx.is_demo else 'tab4_title_custom')}**")
    st.markdown(tr("tab4_desc"))

    technique_labels = _get_technique_labels()
    if (
        "step3_technique_selector" in st.session_state
        and st.session_state["step3_technique_selector"] not in _TECHNIQUE_KEYS
    ):
        st.session_state["step3_technique_selector"] = "auto"

    col_u1, col_u2 = st.columns([2.0, 1.4], vertical_alignment="top")
    with col_u1:
        uploaded_cycler_files = st.file_uploader(
            tr("upload_cycler_label"),
            type=["mpr", "mpt", "csv", "xlsx", "xls", "dta", "txt", "dat"],
            accept_multiple_files=True,
            help=tr("tab4_upload_cycler_help"),
            key="uploader_step3_cycler_file",
        )
    with col_u2:
        selected_technique = str(
            st.selectbox(
                tr("technique_selector_label"),
                options=list(_TECHNIQUE_KEYS),
                format_func=lambda k: technique_labels.get(k, k),
                key="step3_technique_selector",
                help=tr("tab4_technique_selector_help"),
            )
            or "auto"
        )

    if uploaded_cycler_files is None:
        uploaded_list: List[Any] = []
    elif isinstance(uploaded_cycler_files, list):
        uploaded_list = [f for f in uploaded_cycler_files if f is not None]
    else:
        uploaded_list = [uploaded_cycler_files]

    parsed_batch = _ingest_uploaded_cycler_files(uploaded_list, selected_technique, ctx.cur_lang)
    active_report, active_filename, active_sha256 = _render_batch_qa_summary(parsed_batch, cur_lang=ctx.cur_lang)
    active_report = _resolve_active_report(active_report, is_demo=ctx.is_demo)

    if active_report is None:
        st.info(tr("custom_mode_step3_empty_notice"))
        return

    if _is_unsupported_eis_report(active_report):
        _render_unsupported_eis_notice(active_report)
        return

    if not active_filename:
        active_filename = active_report.file_source or f"{active_report.sample_id}.csv"
    if not active_sha256:
        active_sha256 = hashlib.sha256(
            f"{active_report.sample_id}|{active_filename}|{active_report.created_at or ''}".encode("utf-8")
        ).hexdigest()

    tech_str = active_report.technique.value if hasattr(active_report.technique, "value") else str(active_report.technique)
    tech_display_name = technique_labels.get(
        tech_str,
        tr("tab4_technique_general") if tech_str in ("unknown", "generic", "") else tech_str.replace("_", " ").title(),
    )
    pts_count, dur_label, dur_display = _count_report_data_points(active_report, lang=ctx.cur_lang)
    render_tech_file_banner(
        tech_display_name=tech_display_name,
        file_source=active_report.file_source,
        points_count=pts_count,
        dur_label=dur_label,
        dur_display=dur_display,
    )

    safe_file_src_html = escape_html(active_report.file_source)
    if active_report.symmetric_cell:
        _render_symmetric_panel(active_report, is_demo=ctx.is_demo, safe_file_src_html=safe_file_src_html)
    elif active_report.asymmetric_cell:
        _render_asymmetric_panel(active_report, safe_file_src_html=safe_file_src_html)
    elif active_report.full_cell:
        _render_full_cell_panel(active_report, safe_file_src_html=safe_file_src_html)
    elif active_report.cv:
        _render_cv_panel(active_report, safe_file_src_html=safe_file_src_html)
    elif active_report.lsv:
        _render_lsv_panel(active_report)
    else:
        _render_generic_panel(active_report, safe_file_src_html=safe_file_src_html)

    _render_tab4_bo_tell_panel(
        active_report=active_report,
        active_filename=active_filename,
        active_sha256=active_sha256,
        parsed_batch=parsed_batch,
    )
    _render_tab4_dataset_exports(active_report)


__all__ = [
    "_render_tab4_bo_tell_panel",
    "render_tab4_analysis",
]
