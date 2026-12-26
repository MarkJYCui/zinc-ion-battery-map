"""
Excel Multi-Sheet Workbook Parser for Cycler Exports (Landt, Neware, Arbin).
Zero-dependency streaming XML fallback ensures robust, memory-bounded parsing
even without openpyxl installed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import xml.etree.ElementTree as ET
import zipfile

from analysis.parsers.base import BaseCyclerParser, infer_datetime_format
from analysis.parsers.tabular import (
    TabularRowAccumulator,
    build_base_metadata,
    finalize_raw_data,
    find_header_schema,
)
from core.xlsx_reader import (
    DEFAULT_CYCLER_MAX_XML_BYTES,
    XlsxSecurityError,
    col_ref_to_index,
    parse_styles_date_formats,
    resolve_workbook_sheets,
    stream_shared_strings,
    stream_worksheet_rows,
)
from models import CyclerRawData

logger = logging.getLogger(__name__)


class _ExcelSchemaError(ValueError):
    """Workbook decoded cleanly, but no sheet contained valid cycler tabular columns/data."""


class _OpenpyxlLoadError(RuntimeError):
    """openpyxl failed to load or stream a workbook; eligible for builtin-zip fallback."""


class ExcelCyclerParser(BaseCyclerParser):
    """Excel workbook parser supporting both openpyxl and streaming zero-dependency fallback."""

    SUPPORTED_EXTENSIONS = frozenset({".xlsx", ".xlsm", ".xltx", ".xltm"})
    DEFAULT_MAX_ROWS = 250_000
    DEFAULT_MAX_XML_BYTES = DEFAULT_CYCLER_MAX_XML_BYTES

    def __init__(
        self,
        max_rows: Optional[int] = DEFAULT_MAX_ROWS,
        max_xml_bytes: int = DEFAULT_MAX_XML_BYTES,
    ) -> None:
        self.max_rows = max_rows
        self.max_xml_bytes = max_xml_bytes

    def can_parse(self, filepath: Union[str, Path]) -> bool:
        path = Path(filepath)
        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            return False
        return zipfile.is_zipfile(path)

    def parse(self, filepath: Union[str, Path]) -> CyclerRawData:
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        openpyxl_err: Optional[Exception] = None
        try:
            return self._parse_with_openpyxl(path)
        except (_ExcelSchemaError, XlsxSecurityError):
            # Legitimate schema mismatch or security rejection must NOT trigger full zip re-parse.
            raise
        except (ImportError, _OpenpyxlLoadError) as exc:
            openpyxl_err = exc
            logger.debug(
                "openpyxl parsing failed for %s (%s); trying streaming XML fallback.",
                path.name,
                exc,
            )

        try:
            return self._parse_with_builtin_zip(path)
        except (ValueError, OSError, zipfile.BadZipFile, ET.ParseError, KeyError, XlsxSecurityError) as zip_err:
            raise zip_err from openpyxl_err

    def _prioritize_sheets(self, sheetnames: List[str]) -> List[str]:
        """Order sheets by likely cycler-data priority while penalizing metadata/info sheets."""
        priorities = ("record", "channel", "data", "cycle", "raw", "sheet1")
        deprioritized = ("info", "meta", "global", "stat", "readme", "note", "summary_info")

        def _score(item: Tuple[int, str]) -> Tuple[int, int, int]:
            idx, name = item
            low = name.lower()
            is_info = 1 if any(d in low for d in deprioritized) else 0
            prio_idx = next((i for i, p in enumerate(priorities) if p in low), len(priorities))
            return (is_info, prio_idx, idx)

        return [name for _, name in sorted(enumerate(sheetnames), key=_score)]

    def _parse_with_openpyxl(self, path: Path) -> CyclerRawData:
        import openpyxl
        from openpyxl.utils.exceptions import (
            InvalidFileException,
            ReadOnlyWorkbookException,
        )

        load_errors = (
            InvalidFileException,
            ReadOnlyWorkbookException,
            zipfile.BadZipFile,
            ET.ParseError,
            OSError,
            KeyError,
            TypeError,
            ValueError,
        )
        try:
            wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        except load_errors as exc:
            raise _OpenpyxlLoadError(str(exc)) from exc

        try:
            epoch_obj = getattr(wb, "epoch", None)
            epoch_1904 = bool(epoch_obj is not None and getattr(epoch_obj, "year", 1899) == 1904)
            ordered_sheets = self._prioritize_sheets(list(wb.sheetnames))
            last_schema_error: Optional[ValueError] = None
            saw_non_empty_rows = False

            for sheet_name in ordered_sheets:
                rows, truncated = self._read_openpyxl_sheet_rows(wb[sheet_name], load_errors)
                if not rows:
                    continue
                saw_non_empty_rows = True
                try:
                    return self._extract_data_from_rows(
                        rows,
                        source_name=path.name,
                        sheet_name=sheet_name,
                        truncated=truncated,
                        epoch_1904=epoch_1904,
                    )
                except ValueError as exc:
                    last_schema_error = exc
                    logger.debug(
                        "Excel sheet '%s' in %s skipped (schema mismatch): %s",
                        sheet_name,
                        path.name,
                        exc,
                    )
                    continue

            if saw_non_empty_rows:
                msg = (
                    str(last_schema_error)
                    if last_schema_error is not None
                    else f"Could not identify valid tabular cycler columns in Excel workbook {path.name}"
                )
                raise _ExcelSchemaError(msg)
            raise _OpenpyxlLoadError(f"openpyxl returned no non-empty rows for {path.name}")
        finally:
            wb.close()

    def _read_openpyxl_sheet_rows(
        self,
        sheet: Any,
        load_errors: Tuple[type[BaseException], ...],
    ) -> Tuple[List[List[Any]], bool]:
        rows: List[List[Any]] = []
        truncated = False
        try:
            for row in sheet.iter_rows(values_only=True):
                if any(cell is not None for cell in row):
                    if self.max_rows is not None and len(rows) >= self.max_rows:
                        truncated = True
                        break
                    rows.append(list(row))
        except load_errors as exc:
            raise _OpenpyxlLoadError(str(exc)) from exc
        return rows, truncated

    def _parse_with_builtin_zip(self, path: Path) -> CyclerRawData:
        """Zero-dependency streaming parser for .xlsx workbooks via `core.xlsx_reader`."""
        with zipfile.ZipFile(path, "r") as zf:
            names_set = set(zf.namelist())
            shared_strings = stream_shared_strings(zf, max_entry_bytes=self.max_xml_bytes)
            style_date_kinds = parse_styles_date_formats(zf, max_entry_bytes=self.max_xml_bytes)
            wb_info = resolve_workbook_sheets(
                zf,
                max_entry_bytes=self.max_xml_bytes,
                include_unreferenced=True,
            )
            if not wb_info.sheets:
                raise ValueError(f"No worksheet XML found in {path.name}")

            candidate_pairs = self._order_zip_sheet_pairs(wb_info.sheets)
            last_error: Optional[Exception] = None

            for sheet_name, target_sheet_file in candidate_pairs:
                if target_sheet_file not in names_set:
                    continue
                try:
                    rows_data, truncated = stream_worksheet_rows(
                        zf=zf,
                        member_name=target_sheet_file,
                        shared_strings=shared_strings,
                        style_date_kinds=style_date_kinds,
                        epoch_1904=wb_info.epoch_1904,
                        max_rows=self.max_rows,
                        max_entry_bytes=self.max_xml_bytes,
                    )
                    if not rows_data:
                        continue
                    return self._extract_data_from_rows(
                        rows_data,
                        source_name=path.name,
                        sheet_name=sheet_name,
                        truncated=truncated,
                        epoch_1904=wb_info.epoch_1904,
                    )
                except XlsxSecurityError:
                    raise
                except (ValueError, KeyError, ET.ParseError, zipfile.BadZipFile, OSError) as exc:
                    last_error = exc
                    logger.debug(
                        "Streaming XML sheet '%s' in %s skipped: %s",
                        sheet_name,
                        path.name,
                        exc,
                    )
                    continue

            if last_error is not None:
                raise last_error
            raise ValueError(f"Could not identify valid tabular cycler columns in Excel workbook {path.name}")

    def _order_zip_sheet_pairs(
        self,
        sheets: List[Tuple[str, str]],
    ) -> List[Tuple[str, str]]:
        name_to_paths: Dict[str, List[str]] = {}
        ordered_unique_names: List[str] = []
        for sname, spath in sheets:
            if sname not in name_to_paths:
                ordered_unique_names.append(sname)
                name_to_paths[sname] = []
            name_to_paths[sname].append(spath)

        pairs: List[Tuple[str, str]] = []
        for sname in self._prioritize_sheets(ordered_unique_names):
            for spath in name_to_paths[sname]:
                pairs.append((sname, spath))
        return pairs

    def _col_ref_to_index(self, ref: str) -> int:
        idx = col_ref_to_index(ref)
        return idx if idx is not None else 0

    def _extract_data_from_rows(
        self,
        rows: List[List[Any]],
        source_name: str,
        sheet_name: str,
        truncated: bool = False,
        epoch_1904: bool = False,
    ) -> CyclerRawData:
        schema = find_header_schema(rows, max_scan_rows=30)
        if schema is None:
            raise ValueError(f"Could not identify valid tabular cycler columns in Excel workbook {source_name}")

        inferred_dt_fmt: Optional[str] = None
        if schema.time_col_idx is not None:
            t_col = schema.time_col_idx
            time_samples = [
                r[t_col] for r in rows[schema.data_start_idx :] if t_col < len(r) and r[t_col] is not None
            ]
            inferred_dt_fmt = infer_datetime_format(time_samples)

        extra_meta: Dict[str, Any] = {
            "sheet_name": sheet_name,
            "data_start_row": schema.data_start_idx,
            "truncated": truncated,
        }
        if inferred_dt_fmt is not None:
            extra_meta["inferred_date_format"] = inferred_dt_fmt
        if truncated:
            warning_msg = (
                f"Workbook '{source_name}' sheet '{sheet_name}' exceeded {self.max_rows} rows "
                f"and was truncated at {len(rows)} rows; lifespan and cycle counts may be underestimated."
            )
            extra_meta["row_limit"] = self.max_rows
            extra_meta["rows_read"] = len(rows)
            extra_meta["truncation_warning"] = warning_msg
            logger.warning(warning_msg)

        metadata = build_base_metadata(schema, source_name, extra=extra_meta)
        acc = TabularRowAccumulator(
            schema,
            inferred_dt_fmt=inferred_dt_fmt,
            epoch_1904=epoch_1904,
            allow_excel_serial_date=True,
            defer_calendar_datetimes=False,
        )
        for row in rows[schema.data_start_idx :]:
            acc.add_row(row)

        return finalize_raw_data(acc, metadata=metadata, error_label=f"Excel sheet {sheet_name}")
