"""
Excel Multi-Sheet Workbook Parser for Cycler Exports (Landt, Neware, Arbin).
Zero-dependency streaming XML fallback ensures robust, memory-bounded parsing
even without openpyxl installed.
"""

from datetime import datetime, timedelta, timezone
import logging
import math
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Any, Union

from models import CyclerRawData
from analysis.parsers.base import (
    BaseCyclerParser,
    match_canonical_channel,
    clean_numeric_cell,
    detect_channel_unit,
    excel_serial_to_seconds,
    infer_datetime_format,
    is_date_time_header,
    is_specific_capacity_unit,
    is_unit_row,
    is_z_imag_negated_header,
    parse_duration_to_seconds,
    resolve_best_column_mapping,
    split_generic_capacity_by_polarity,
)

logger = logging.getLogger(__name__)

# Built-in Excel date/time numFmtId codes
_BUILTIN_DATE_FMT_IDS = frozenset({14, 15, 16, 17, 22})
_BUILTIN_TIME_FMT_IDS = frozenset({18, 19, 20, 21, 45, 46, 47})


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _classify_excel_numfmt(fmt_code: str) -> Optional[str]:
    """Classify a custom Excel number format string as 'date', 'time', or None."""
    # Remove bracketed locale/color tags like [$-409], [Red], and quoted literals
    cleaned = re.sub(r'"[^"]*"', "", fmt_code)
    cleaned = re.sub(r'\[[^\]]*\]', "", cleaned)
    cleaned = re.sub(r'\\.', "", cleaned).lower()
    has_date = any(tok in cleaned for tok in ("yy", "dd", "d/", "/d", "d-", "-d"))
    has_time = any(tok in cleaned for tok in ("hh", "h:", ":mm", ":ss", "ss"))
    if has_date:
        return "date"
    if has_time:
        return "time"
    return None


class _BoundedZipXMLReader:
    """File-like wrapper enforcing decompressed byte cap and rejecting XML DTD/XXE declarations."""

    def __init__(self, raw_stream: Any, max_bytes: int, member_name: str):
        self._stream = raw_stream
        self._max_bytes = max_bytes
        self._member_name = member_name
        self._bytes_read = 0
        self._checked_header = False

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunk = self._stream.read(self._max_bytes - self._bytes_read + 1)
        else:
            chunk = self._stream.read(size)
        if not chunk:
            return b""
        self._bytes_read += len(chunk)
        if self._bytes_read > self._max_bytes:
            raise ValueError(
                f"Decompressed XML member '{self._member_name}' exceeds safety limit "
                f"of {self._max_bytes} bytes."
            )
        if not self._checked_header:
            self._checked_header = True
            head_upper = chunk[:4096].upper()
            if b"<!DOCTYPE" in head_upper or b"<!ENTITY" in head_upper:
                raise ValueError(
                    f"Unsafe XML declaration (DOCTYPE/ENTITY) rejected in '{self._member_name}'."
                )
        return chunk


class ExcelCyclerParser(BaseCyclerParser):
    """Excel workbook parser supporting both openpyxl and streaming zero-dependency fallback."""

    SUPPORTED_EXTENSIONS = frozenset({'.xlsx', '.xlsm', '.xltx', '.xltm'})
    DEFAULT_MAX_ROWS = 250_000
    DEFAULT_MAX_XML_BYTES = 100 * 1024 * 1024  # 100 MB decompressed XML cap

    def __init__(
        self,
        max_rows: Optional[int] = DEFAULT_MAX_ROWS,
        max_xml_bytes: int = DEFAULT_MAX_XML_BYTES,
    ):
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
        except Exception as exc:
            openpyxl_err = exc
            logger.debug("openpyxl parsing failed for %s (%s); trying streaming XML fallback.", path.name, exc)

        try:
            return self._parse_with_builtin_zip(path)
        except Exception as zip_err:
            raise zip_err from openpyxl_err

    def _prioritize_sheets(self, sheetnames: List[str]) -> List[str]:
        """Order sheets by likely cycler-data priority while penalizing metadata/info sheets."""
        priorities = ('record', 'channel', 'data', 'cycle', 'raw', 'sheet1')
        deprioritized = ('info', 'meta', 'global', 'stat', 'readme', 'note', 'summary_info')

        def _score(item: Tuple[int, str]) -> Tuple[int, int, int]:
            idx, name = item
            low = name.lower()
            is_info = 1 if any(d in low for d in deprioritized) else 0
            prio_idx = next((i for i, p in enumerate(priorities) if p in low), len(priorities))
            return (is_info, prio_idx, idx)

        return [name for _, name in sorted(enumerate(sheetnames), key=_score)]

    def _select_best_sheet(self, sheetnames: List[str]) -> str:
        prioritized = self._prioritize_sheets(sheetnames)
        return prioritized[0] if prioritized else "Sheet1"

    def _parse_with_openpyxl(self, path: Path) -> CyclerRawData:
        import openpyxl  # type: ignore

        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        try:
            epoch_obj = getattr(wb, "epoch", None)
            epoch_1904 = bool(epoch_obj is not None and getattr(epoch_obj, "year", 1899) == 1904)
            ordered_sheets = self._prioritize_sheets(list(wb.sheetnames))
            last_error: Optional[Exception] = None

            for sheet_name in ordered_sheets:
                sheet = wb[sheet_name]
                rows: List[List[Any]] = []
                truncated = False

                for row in sheet.iter_rows(values_only=True):
                    if any(cell is not None for cell in row):
                        if self.max_rows is not None and len(rows) >= self.max_rows:
                            truncated = True
                            break
                        rows.append(list(row))

                if not rows:
                    continue

                try:
                    return self._extract_data_from_rows(
                        rows,
                        source_name=path.name,
                        sheet_name=sheet_name,
                        truncated=truncated,
                        epoch_1904=epoch_1904,
                    )
                except Exception as exc:
                    last_error = exc
                    continue

            if last_error is not None:
                raise last_error
            raise ValueError(f"Could not identify valid tabular cycler columns in Excel workbook {path.name}")
        finally:
            wb.close()

    def _open_bounded_xml(self, zf: zipfile.ZipFile, member_name: str) -> _BoundedZipXMLReader:
        info = zf.getinfo(member_name)
        if info.file_size > self.max_xml_bytes:
            raise ValueError(
                f"Excel member '{member_name}' uncompressed size ({info.file_size} bytes) "
                f"exceeds safety limit ({self.max_xml_bytes} bytes)."
            )
        return _BoundedZipXMLReader(zf.open(member_name, "r"), self.max_xml_bytes, member_name)

    def _read_bounded_xml_bytes(self, zf: zipfile.ZipFile, member_name: str) -> bytes:
        reader = self._open_bounded_xml(zf, member_name)
        try:
            return reader.read()
        finally:
            reader._stream.close()

    def _parse_styles_date_formats(self, zf: zipfile.ZipFile) -> Dict[int, str]:
        """Parse xl/styles.xml to map cellXf style index -> 'date' or 'time'."""
        if "xl/styles.xml" not in zf.namelist():
            return {}
        try:
            styles_bytes = self._read_bounded_xml_bytes(zf, "xl/styles.xml")
            root = ET.fromstring(styles_bytes)
        except Exception:
            return {}

        custom_fmts: Dict[int, str] = {}
        for elem in root.iter():
            if _local_tag(elem.tag) == "numFmt":
                try:
                    fid = int(elem.attrib.get("numFmtId", "-1"))
                    fcode = elem.attrib.get("formatCode", "")
                    kind = _classify_excel_numfmt(fcode)
                    if kind:
                        custom_fmts[fid] = kind
                except ValueError:
                    continue

        style_kinds: Dict[int, str] = {}
        cell_xfs = None
        for elem in root.iter():
            if _local_tag(elem.tag) == "cellXfs":
                cell_xfs = elem
                break
        if cell_xfs is None:
            return {}

        xf_idx = 0
        for child in cell_xfs:
            if _local_tag(child.tag) != "xf":
                continue
            try:
                fid = int(child.attrib.get("numFmtId", "0"))
            except ValueError:
                fid = 0
            if fid in _BUILTIN_DATE_FMT_IDS:
                style_kinds[xf_idx] = "date"
            elif fid in _BUILTIN_TIME_FMT_IDS:
                style_kinds[xf_idx] = "time"
            elif fid in custom_fmts:
                style_kinds[xf_idx] = custom_fmts[fid]
            xf_idx += 1

        return style_kinds

    def _stream_shared_strings(self, zf: zipfile.ZipFile) -> List[str]:
        """Stream xl/sharedStrings.xml via ET.iterparse with bounded memory."""
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" not in zf.namelist():
            return shared_strings

        reader = self._open_bounded_xml(zf, "xl/sharedStrings.xml")
        try:
            for _, elem in ET.iterparse(reader, events=("end",)):
                if _local_tag(elem.tag) == "si":
                    texts = [t.text or "" for t in elem.iter() if _local_tag(t.tag) == "t"]
                    shared_strings.append("".join(texts))
                    elem.clear()
        finally:
            reader._stream.close()
        return shared_strings

    def _parse_with_builtin_zip(self, path: Path) -> CyclerRawData:
        """Zero-dependency streaming parser for .xlsx workbooks using zipfile and ET.iterparse."""
        with zipfile.ZipFile(path, 'r') as zf:
            names_set = set(zf.namelist())
            shared_strings = self._stream_shared_strings(zf)
            style_date_kinds = self._parse_styles_date_formats(zf)
            epoch_1904 = False

            # Map sheet names to worksheet XML files via workbook.xml and workbook.xml.rels
            sheet_map: Dict[str, str] = {}
            workbook_sheet_order: List[str] = []
            if 'xl/workbook.xml' in names_set:
                try:
                    wb_root = ET.fromstring(self._read_bounded_xml_bytes(zf, 'xl/workbook.xml'))
                    for elem in wb_root.iter():
                        ltag = _local_tag(elem.tag)
                        if ltag == "workbookPr":
                            if elem.attrib.get("date1904", "").lower() in ("1", "true"):
                                epoch_1904 = True

                    rid_to_target: Dict[str, str] = {}
                    if 'xl/_rels/workbook.xml.rels' in names_set:
                        rels_root = ET.fromstring(
                            self._read_bounded_xml_bytes(zf, 'xl/_rels/workbook.xml.rels')
                        )
                        for rel in rels_root:
                            rid = rel.attrib.get('Id')
                            target = rel.attrib.get('Target', '')
                            if rid and target:
                                if not target.startswith('xl/'):
                                    if target.startswith('/xl/'):
                                        target = target.lstrip('/')
                                    else:
                                        target = 'xl/' + target.lstrip('/')
                                rid_to_target[rid] = target

                    for s in wb_root.iter():
                        if _local_tag(s.tag) == 'sheet':
                            sname = s.attrib.get('name', '')
                            rid = (
                                s.attrib.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
                                or s.attrib.get('r:id')
                            )
                            if not rid:
                                for k, v in s.attrib.items():
                                    if (k.endswith('id') or 'id' in k.lower()) and v in rid_to_target:
                                        rid = v
                                        break
                            if sname and rid and rid in rid_to_target:
                                sheet_map[sname] = rid_to_target[rid]
                                workbook_sheet_order.append(sname)
                except ValueError:
                    raise
                except Exception:
                    pass

            all_sheet_files = sorted(
                f for f in zf.namelist() if f.startswith('xl/worksheets/sheet') and f.endswith('.xml')
            )
            if not all_sheet_files and not sheet_map:
                raise ValueError(f"No worksheet XML found in {path.name}")

            candidate_pairs: List[Tuple[str, str]] = []
            if sheet_map:
                ordered_names = self._prioritize_sheets(workbook_sheet_order or list(sheet_map.keys()))
                for sname in ordered_names:
                    candidate_pairs.append((sname, sheet_map[sname]))
            else:
                for sf in all_sheet_files:
                    candidate_pairs.append((Path(sf).stem, sf))

            seen_files: Set[str] = {p[1] for p in candidate_pairs}
            for sf in all_sheet_files:
                if sf not in seen_files:
                    candidate_pairs.append((Path(sf).stem, sf))

            last_error: Optional[Exception] = None
            for sheet_name, target_sheet_file in candidate_pairs:
                if target_sheet_file not in names_set:
                    continue
                try:
                    rows_data, truncated = self._stream_worksheet_rows(
                        zf=zf,
                        member_name=target_sheet_file,
                        shared_strings=shared_strings,
                        style_date_kinds=style_date_kinds,
                        epoch_1904=epoch_1904,
                    )
                    if not rows_data:
                        continue
                    return self._extract_data_from_rows(
                        rows_data,
                        source_name=path.name,
                        sheet_name=sheet_name,
                        truncated=truncated,
                        epoch_1904=epoch_1904,
                    )
                except ValueError as e:
                    # Do not swallow explicit safety rejections (zip bomb / XXE)
                    msg = str(e)
                    if "exceeds safety limit" in msg or "Unsafe XML declaration" in msg:
                        raise
                    last_error = e
                    continue
                except Exception as e:
                    last_error = e
                    continue

            if last_error:
                raise last_error
            raise ValueError(f"Could not identify valid tabular cycler columns in Excel workbook {path.name}")

    def _stream_worksheet_rows(
        self,
        zf: zipfile.ZipFile,
        member_name: str,
        shared_strings: List[str],
        style_date_kinds: Dict[int, str],
        epoch_1904: bool,
    ) -> Tuple[List[List[Any]], bool]:
        """Stream rows from a single worksheet XML via ET.iterparse with bounded memory."""
        rows_data: List[List[Any]] = []
        truncated = False
        reader = self._open_bounded_xml(zf, member_name)
        try:
            for _, elem in ET.iterparse(reader, events=("end",)):
                if _local_tag(elem.tag) != "row":
                    continue

                current_row: Dict[int, Any] = {}
                max_col = -1
                next_col_idx = 0

                for c in elem:
                    if _local_tag(c.tag) != "c":
                        continue

                    r_ref = c.attrib.get("r", "")
                    c_idx = self._col_ref_to_index(r_ref) if r_ref else next_col_idx
                    next_col_idx = c_idx + 1

                    t_type = c.attrib.get("t", "")
                    s_attr = c.attrib.get("s")
                    val: Any = None

                    if t_type == "inlineStr":
                        # Support both simple <is><t>...</t></is> and rich-text <is><r><t>...</t></r></is>
                        is_el = next((ch for ch in c if _local_tag(ch.tag) == "is"), None)
                        if is_el is not None:
                            runs = [t.text or "" for t in is_el.iter() if _local_tag(t.tag) == "t"]
                            if runs:
                                val = "".join(runs)
                    else:
                        v_el = next((ch for ch in c if _local_tag(ch.tag) == "v"), None)
                        if v_el is not None and v_el.text is not None:
                            val_str = v_el.text
                            if t_type == "s" and shared_strings:
                                try:
                                    val = shared_strings[int(val_str)]
                                except (ValueError, IndexError):
                                    val = val_str
                            elif t_type == "str":
                                val = val_str
                            elif t_type == "b":
                                val = bool(int(val_str))
                            elif t_type == "e":
                                val = None
                            else:
                                try:
                                    f_val = float(val_str)
                                    style_kind = None
                                    if s_attr is not None:
                                        try:
                                            style_kind = style_date_kinds.get(int(s_attr))
                                        except ValueError:
                                            style_kind = None
                                    if style_kind == "date" and math.isfinite(f_val):
                                        ts = excel_serial_to_seconds(f_val, epoch_1904=epoch_1904, time_only=False)
                                        val = datetime.fromtimestamp(ts, tz=timezone.utc)
                                    elif style_kind == "time" and math.isfinite(f_val):
                                        val = timedelta(seconds=excel_serial_to_seconds(f_val, epoch_1904=epoch_1904, time_only=True))
                                    else:
                                        val = f_val
                                except ValueError:
                                    val = val_str

                    current_row[c_idx] = val
                    if c_idx > max_col:
                        max_col = c_idx

                elem.clear()

                if max_col >= 0:
                    row_list = [current_row.get(i) for i in range(max_col + 1)]
                    if any(x is not None for x in row_list):
                        if self.max_rows is not None and len(rows_data) >= self.max_rows:
                            truncated = True
                            break
                        rows_data.append(row_list)
        finally:
            reader._stream.close()

        return rows_data, truncated

    def _col_ref_to_index(self, ref: str) -> int:
        match = re.match(r'([A-Za-z]+)', ref)
        if not match:
            return 0
        letters = match.group(1).upper()
        idx = 0
        for char in letters:
            idx = idx * 26 + (ord(char) - ord('A') + 1)
        return idx - 1

    def _extract_data_from_rows(
        self,
        rows: List[List[Any]],
        source_name: str,
        sheet_name: str,
        truncated: bool = False,
        epoch_1904: bool = False,
    ) -> CyclerRawData:
        header_idx = None
        data_start_idx = 1
        col_mapping: Dict[int, str] = {}
        header_units: Dict[int, str] = {}
        raw_headers: List[str] = []
        effective_headers: List[str] = []
        next_is_unit_selected = False
        unit_row_selected: List[Any] = []

        for r_idx, row in enumerate(rows[:30]):
            next_row = rows[r_idx + 1] if r_idx + 1 < len(rows) else []
            next_is_unit = is_unit_row(next_row)

            single_matches: Dict[int, str] = {}
            for c_idx, cell in enumerate(row):
                if cell is None:
                    continue
                canonical = match_canonical_channel(str(cell).strip())
                if canonical:
                    single_matches[c_idx] = canonical

            is_composite_header = (len(single_matches) < 2) and (not next_is_unit) and bool(next_row)

            matches: Dict[int, str] = {}
            units: Dict[int, str] = {}
            row_raw = [str(c).strip() if c is not None else '' for c in row]
            row_eff = list(row_raw)

            for c_idx, c_str in enumerate(row_raw):
                canonical = single_matches.get(c_idx)
                next_cell = (
                    str(next_row[c_idx]).strip()
                    if (c_idx < len(next_row) and next_row[c_idx] is not None)
                    else None
                )

                if not canonical and is_composite_header and next_cell:
                    comp_str = f"{c_str} {next_cell}".strip()
                    canonical = match_canonical_channel(comp_str)
                    if canonical:
                        row_eff[c_idx] = comp_str

                if not canonical:
                    continue

                matches[c_idx] = canonical
                unit_arg = next_cell if next_is_unit else None
                detected_u = detect_channel_unit(row_eff[c_idx], unit_arg, channel=canonical)
                if detected_u:
                    units[c_idx] = detected_u

            if len(matches) >= 2:
                header_idx = r_idx
                raw_headers = row_raw
                effective_headers = row_eff
                col_mapping = resolve_best_column_mapping(matches, effective_headers)
                header_units = {k: units[k] for k in col_mapping if k in units}
                next_is_unit_selected = next_is_unit
                unit_row_selected = next_row if next_is_unit else []
                data_start_idx = r_idx + 2 if (next_is_unit or is_composite_header) else r_idx + 1
                break

        if header_idx is None:
            raise ValueError(f"Could not identify valid tabular cycler columns in Excel workbook {source_name}")

        time_s: List[float] = []
        voltage_v: List[float] = []
        current_ma: List[float] = []
        step_index: List[int] = []
        cycle_number: List[int] = []
        cap_charge: List[float] = []
        cap_discharge: List[float] = []
        generic_cap_raw: List[Optional[float]] = []
        coulombic_efficiency: List[float] = []
        frequency_hz: List[float] = []
        z_real_ohm: List[float] = []
        z_imag_ohm: List[float] = []

        has_step = any(v == 'step_index' for v in col_mapping.values())
        has_cycle = any(v == 'cycle_number' for v in col_mapping.values())
        has_cap_chg = any(v == 'capacity_charge' for v in col_mapping.values())
        has_cap_dchg = any(v == 'capacity_discharge' for v in col_mapping.values())
        has_generic_cap = any(v == 'capacity' for v in col_mapping.values())
        has_ce = any(v == 'coulombic_efficiency' for v in col_mapping.values())
        has_voltage = any(v == 'voltage' for v in col_mapping.values())
        has_freq = any(v == 'frequency' for v in col_mapping.values())
        has_zreal = any(v == 'z_real' for v in col_mapping.values())
        has_zimag = any(v == 'z_imag' for v in col_mapping.values())

        generic_cap_header = ""
        capacity_is_specific = False
        z_imag_sign_convention: Optional[str] = None
        time_col_idx: Optional[int] = None
        time_col_is_date = False

        for col_idx, canon_name in col_mapping.items():
            eff_h = effective_headers[col_idx] if col_idx < len(effective_headers) else ""
            u_cell = (
                str(unit_row_selected[col_idx]).strip()
                if (next_is_unit_selected and col_idx < len(unit_row_selected) and unit_row_selected[col_idx] is not None)
                else None
            )
            if canon_name == 'capacity':
                generic_cap_header = eff_h
            if canon_name in ('capacity', 'capacity_charge', 'capacity_discharge'):
                if is_specific_capacity_unit(header_units.get(col_idx), eff_h, u_cell):
                    capacity_is_specific = True
            elif canon_name == 'z_imag':
                z_imag_sign_convention = (
                    "negative_imag" if is_z_imag_negated_header(eff_h) else "positive_imag"
                )
            elif canon_name == 'time':
                time_col_idx = col_idx
                time_col_is_date = is_date_time_header(eff_h)

        inferred_dt_fmt: Optional[str] = None
        if time_col_idx is not None:
            time_samples = [
                r[time_col_idx]
                for r in rows[data_start_idx:]
                if time_col_idx < len(r) and r[time_col_idx] is not None
            ]
            inferred_dt_fmt = infer_datetime_format(time_samples)

        is_cycle_summary = (
            not has_voltage
            and not has_zreal
            and (has_cycle or has_ce)
            and (has_generic_cap or has_cap_dchg or has_cap_chg or has_ce)
        )

        metadata: Dict[str, Any] = {
            'source_file': source_name,
            'sheet_name': sheet_name,
            'header_row': header_idx,
            'data_start_row': data_start_idx,
            'raw_columns': raw_headers,
            'mapped_channels': {effective_headers[k]: v for k, v in col_mapping.items() if k < len(effective_headers)},
            'detected_units': {effective_headers[k]: header_units[k] for k in header_units if k < len(effective_headers)},
            'has_unit_row': next_is_unit_selected,
            'is_cycle_summary': is_cycle_summary,
            'capacity_is_specific': capacity_is_specific,
            'truncated': truncated,
        }
        if z_imag_sign_convention is not None:
            metadata['z_imag_sign_convention'] = z_imag_sign_convention
        if inferred_dt_fmt is not None:
            metadata['inferred_date_format'] = inferred_dt_fmt
        if truncated:
            warning_msg = (
                f"Workbook '{source_name}' sheet '{sheet_name}' exceeded {self.max_rows} rows "
                f"and was truncated at {len(rows)} rows; lifespan and cycle counts may be underestimated."
            )
            metadata['row_limit'] = self.max_rows
            metadata['rows_read'] = len(rows)
            metadata['truncation_warning'] = warning_msg
            logger.warning(warning_msg)

        last_step_val = 0
        last_cycle_val = 0
        last_cap_chg_val = 0.0
        last_cap_dchg_val = 0.0

        for row in rows[data_start_idx:]:
            row_vals: Dict[str, float] = {}
            try:
                for col_idx, canon_name in col_mapping.items():
                    val_raw = row[col_idx] if col_idx < len(row) else None
                    if val_raw is None or (isinstance(val_raw, str) and not val_raw.strip()):
                        continue
                    unit = header_units.get(col_idx)

                    if canon_name == 'time':
                        # Decode unstyled numeric Excel serial dates in Date_Time columns
                        if (
                            time_col_is_date
                            and isinstance(val_raw, (int, float))
                            and not isinstance(val_raw, bool)
                            and math.isfinite(float(val_raw))
                            and 20000.0 <= float(val_raw) <= 80000.0
                        ):
                            val: Optional[float] = excel_serial_to_seconds(
                                float(val_raw), epoch_1904=epoch_1904, time_only=False
                            )
                        else:
                            try:
                                val = parse_duration_to_seconds(
                                    val_raw, unit=unit, date_format=inferred_dt_fmt
                                )
                            except ValueError:
                                val = clean_numeric_cell(val_raw)
                                if val is not None:
                                    if unit == 'h':
                                        val *= 3600.0
                                    elif unit == 'min':
                                        val *= 60.0
                                    elif unit == 'ms':
                                        val /= 1000.0
                    elif canon_name == 'step_time':
                        continue
                    else:
                        val = clean_numeric_cell(val_raw)
                        if val is not None:
                            if canon_name == 'current':
                                if unit == 'a':
                                    val *= 1000.0
                                elif unit == 'ua':
                                    val /= 1000.0
                            elif canon_name in ('capacity_charge', 'capacity_discharge', 'capacity'):
                                if unit in ('ah', 'ah/g'):
                                    val *= 1000.0
                                elif unit == 'uah':
                                    val /= 1000.0
                            elif canon_name == 'voltage':
                                if unit == 'mv':
                                    val /= 1000.0
                            elif canon_name == 'frequency':
                                if unit == 'khz':
                                    val *= 1000.0
                                elif unit == 'mhz':
                                    val *= 1e6
                            elif canon_name in ('z_real', 'z_imag'):
                                if unit == 'kohm':
                                    val *= 1000.0
                                elif unit == 'mohm':
                                    val /= 1000.0

                    if val is not None and math.isfinite(val):
                        row_vals[canon_name] = val

                if not row_vals:
                    continue

                if is_cycle_summary:
                    cyc = int(row_vals.get('cycle_number', len(cycle_number) + 1))
                    cap_val = float(
                        row_vals.get(
                            'capacity_discharge',
                            row_vals.get('capacity', row_vals.get('capacity_charge', 0.0)),
                        )
                    )

                    time_s.append(float((cyc - 1) * 3600.0))
                    voltage_v.append(1.2)  # Nominal full-cell potential for schema integrity
                    current_ma.append(1.0)
                    cycle_number.append(cyc)
                    cap_discharge.append(cap_val)
                    if has_cap_chg:
                        if 'capacity_charge' in row_vals:
                            last_cap_chg_val = float(row_vals['capacity_charge'])
                        cap_charge.append(last_cap_chg_val)
                    if has_ce:
                        if 'coulombic_efficiency' in row_vals:
                            ce_val = float(row_vals['coulombic_efficiency'])
                            if 0.0 < ce_val <= 1.05:
                                ce_val *= 100.0
                            coulombic_efficiency.append(ce_val)
                        else:
                            coulombic_efficiency.append(float('nan'))
                    continue

                if 'voltage' not in row_vals and 'z_real' not in row_vals:
                    continue

                curr_val = row_vals.get('current', 0.0)
                volt_val = row_vals.get('voltage', 0.0)
                time_s.append(row_vals.get('time', float(len(voltage_v))))
                voltage_v.append(volt_val)
                current_ma.append(curr_val)

                if has_step:
                    if 'step_index' in row_vals:
                        last_step_val = int(row_vals['step_index'])
                    step_index.append(last_step_val)
                if has_cycle:
                    if 'cycle_number' in row_vals:
                        last_cycle_val = int(row_vals['cycle_number'])
                    cycle_number.append(last_cycle_val)

                if has_cap_chg:
                    if 'capacity_charge' in row_vals:
                        last_cap_chg_val = float(row_vals['capacity_charge'])
                    cap_charge.append(last_cap_chg_val)
                if has_cap_dchg:
                    if 'capacity_discharge' in row_vals:
                        last_cap_dchg_val = float(row_vals['capacity_discharge'])
                    cap_discharge.append(last_cap_dchg_val)
                if has_generic_cap and not has_cap_chg and not has_cap_dchg:
                    generic_cap_raw.append(row_vals.get('capacity', None))

                if has_ce:
                    if 'coulombic_efficiency' in row_vals:
                        ce_v = float(row_vals['coulombic_efficiency'])
                        if 0.0 < ce_v <= 1.05:
                            ce_v *= 100.0
                        coulombic_efficiency.append(ce_v)
                    else:
                        coulombic_efficiency.append(float('nan'))

                if has_freq:
                    frequency_hz.append(float(row_vals.get('frequency', float('nan'))))
                if has_zreal:
                    z_real_ohm.append(float(row_vals.get('z_real', float('nan'))))
                if has_zimag:
                    z_imag_ohm.append(float(row_vals.get('z_imag', float('nan'))))
            except (ValueError, TypeError, IndexError):
                continue

        if not time_s:
            raise ValueError(f"No valid numeric data points parsed from Excel sheet {sheet_name}")

        if time_s and abs(time_s[0]) > 1e7:
            t0 = time_s[0]
            time_s = [round(t - t0, 4) for t in time_s]

        # A5-01: Unroll/difference single generic capacity BEFORE splitting by current polarity
        if not is_cycle_summary and has_generic_cap and not has_cap_chg and not has_cap_dchg:
            cap_charge, cap_discharge = split_generic_capacity_by_polarity(
                generic_cap_raw,
                current_ma,
                header_hint=generic_cap_header,
            )

        final_has_cap_chg = (
            (has_cap_chg and len(cap_charge) == len(time_s))
            or (not is_cycle_summary and has_generic_cap and len(cap_charge) == len(time_s))
        )
        final_has_cap_dchg = (
            (has_cap_dchg and len(cap_discharge) == len(time_s))
            or (has_generic_cap and len(cap_discharge) == len(time_s))
            or (is_cycle_summary and len(cap_discharge) == len(time_s))
        )
        final_has_ce = (
            has_ce
            and len(coulombic_efficiency) == len(time_s)
            and any(math.isfinite(x) for x in coulombic_efficiency)
        )

        if is_cycle_summary:
            if final_has_ce:
                metadata['summary_coulombic_efficiency'] = [
                    x if math.isfinite(x) else None for x in coulombic_efficiency
                ]
            metadata['summary_cycle_number'] = cycle_number
            metadata['summary_capacity'] = cap_discharge

        return CyclerRawData(
            time_s=time_s,
            voltage_v=voltage_v,
            current_ma=current_ma,
            step_index=step_index if has_step else None,
            cycle_number=cycle_number if (has_cycle or is_cycle_summary) else None,
            capacity_charge_mah=cap_charge if final_has_cap_chg else None,
            capacity_discharge_mah=cap_discharge if final_has_cap_dchg else None,
            coulombic_efficiency=coulombic_efficiency if final_has_ce else None,
            frequency_hz=frequency_hz if has_freq else None,
            z_real_ohm=z_real_ohm if has_zreal else None,
            z_imag_ohm=z_imag_ohm if has_zimag else None,
            metadata=metadata,
        )
