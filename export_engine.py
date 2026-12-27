"""Thin backward-compatible facade for the MAP Export Engine (`exports/*`).

Preserves all 15 public export functions and private/test monkeypatch contracts
(including `patch.object(export_engine, "generate_campaign_summary_xlsx")`).
"""

from __future__ import annotations

from exports.campaign import (
    _extract_bo_trace_data as _extract_bo_trace_data,
    _extract_cell_summary_columns as _extract_cell_summary_columns,
    _has_bo_trace as _has_bo_trace,
    generate_campaign_summary_docx,
    generate_campaign_summary_txt,
    generate_campaign_summary_xlsx,
)
from exports.electrochemistry import (
    _build_timeseries_rows as _build_timeseries_rows,
    export_batch_electrochemistry_xlsx,
    export_batch_electrochemistry_zip,
    generate_electrochemical_dataset_csv,
    generate_electrochemical_dataset_xlsx,
)
from exports.formatting import (
    _fmt_num as _fmt_num,
    _format_failure_mode as _format_failure_mode,
    _is_finite_number as _is_finite_number,
    _neutralize_csv_cell as _neutralize_csv_cell,
    _neutralize_csv_row as _neutralize_csv_row,
    _normalize_doi_and_url as _normalize_doi_and_url,
    _preserve_val as _preserve_val,
    _round_or_na as _round_or_na,
)
from exports.formulation import (
    _analyze_schedule_safety as _analyze_schedule_safety,
    generate_dispensing_schedule_docx,
    generate_dispensing_schedule_txt,
    generate_dispensing_schedule_xlsx,
    generate_doe_plan_docx,
    generate_doe_plan_txt,
    generate_doe_plan_xlsx,
)
from exports.literature import (
    _extract_additive_fields as _extract_additive_fields,
    _extract_paper_fields as _extract_paper_fields,
    generate_mined_literature_csv,
    generate_mined_literature_xlsx,
)
from exports.openxml import (
    _sanitize_sheet_names as _sanitize_sheet_names,
    _xml_clean as _xml_clean,
    _xml_escape as _xml_escape,
    _xml_escape_attr as _xml_escape_attr,
    make_docx,
    make_multi_sheet_xlsx,
)
from orchestration.scoring import (
    resolve_active_symmetric_metric,
    resolve_full_cell_ee as resolve_full_cell_ee,
)

_resolve_active_symmetric_metric = resolve_active_symmetric_metric

__all__ = [
    "make_multi_sheet_xlsx",
    "make_docx",
    "generate_dispensing_schedule_xlsx",
    "generate_dispensing_schedule_docx",
    "generate_dispensing_schedule_txt",
    "generate_doe_plan_xlsx",
    "generate_doe_plan_docx",
    "generate_doe_plan_txt",
    "generate_campaign_summary_xlsx",
    "generate_campaign_summary_docx",
    "generate_campaign_summary_txt",
    "generate_electrochemical_dataset_csv",
    "generate_electrochemical_dataset_xlsx",
    "export_batch_electrochemistry_xlsx",
    "export_batch_electrochemistry_zip",
    "generate_mined_literature_csv",
    "generate_mined_literature_xlsx",
]
