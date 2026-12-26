"""Bounded pure-Python OpenXML (`.xlsx`) reader with zip-bomb and XML XXE/DTD guards.

Zero third-party dependencies (standard library `zipfile` + `xml.etree.ElementTree`).
Single source of truth shared across:
- `discovery/additive_importer.py` (uploaded additive spreadsheet parsing)
- `analysis/parsers/excel_parser.py` (`ExcelCyclerParser._parse_with_builtin_zip` streaming fallback)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import io
import logging
import math
from pathlib import Path
import re
from typing import Any, Dict, IO, List, Optional, Set, Tuple
import xml.etree.ElementTree as ET
import zipfile

logger = logging.getLogger(__name__)

# Security caps against malicious / zip-bomb XLSX archives
DEFAULT_MAX_ENTRY_BYTES: int = 20 * 1024 * 1024        # 20 MB per XML entry
DEFAULT_MAX_TOTAL_BYTES: int = 50 * 1024 * 1024        # 50 MB cumulative read budget
DEFAULT_CYCLER_MAX_XML_BYTES: int = 100 * 1024 * 1024  # 100 MB cap for large cycler workbooks

# Built-in Excel date/time numFmtId codes
_BUILTIN_DATE_FMT_IDS = frozenset({14, 15, 16, 17, 22})
_BUILTIN_TIME_FMT_IDS = frozenset({18, 19, 20, 21, 45, 46, 47})

_COL_REF_RE = re.compile(r"^([A-Za-z]+)(?:\d+)?$")
_SHEET_NUM_RE = re.compile(r"sheet(\d+)\.xml$", re.IGNORECASE)
_R_ID_ATTR = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


class XlsxSecurityError(ValueError):
    """Raised when an XLSX archive violates decompressed size caps or XML DTD/XXE guards."""


def local_tag(tag: str) -> str:
    """Strip XML namespace URI prefix `{...}` from an ElementTree tag."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def col_ref_to_index(cell_ref: Optional[str]) -> Optional[int]:
    """Convert an Excel A1-style coordinate or column letters (e.g. `'D2'`, `'AA10'`) to 0-based index."""
    if not cell_ref:
        return None
    m = _COL_REF_RE.match(cell_ref.strip())
    if not m:
        return None
    col_str = m.group(1).upper()
    idx = 0
    for ch in col_str:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def excel_serial_to_seconds(
    serial_days: float,
    epoch_1904: bool = False,
    time_only: bool = False,
) -> float:
    """Convert an Excel serial date/time float (days) into Unix epoch seconds (or elapsed seconds)."""
    if not math.isfinite(serial_days):
        raise ValueError(f"Non-finite Excel serial date: {serial_days!r}")
    if time_only:
        return float(serial_days) * 86400.0
    epoch_offset_days = 24107.0 if epoch_1904 else 25569.0
    return (float(serial_days) - epoch_offset_days) * 86400.0


def classify_excel_numfmt(fmt_code: str) -> Optional[str]:
    """Classify a custom Excel number format string as `'date'`, `'time'`, or `None`."""
    cleaned = re.sub(r'"[^"]*"', "", fmt_code)
    cleaned = re.sub(r"\[[^\]]*\]", "", cleaned)
    cleaned = re.sub(r"\\.", "", cleaned).lower()
    has_date = any(tok in cleaned for tok in ("yy", "dd", "d/", "/d", "d-", "-d"))
    has_time = any(tok in cleaned for tok in ("hh", "h:", ":mm", ":ss", "ss"))
    if has_date:
        return "date"
    if has_time:
        return "time"
    return None


class BoundedZipXMLReader:
    """File-like wrapper enforcing per-entry/total decompressed byte caps and rejecting XML DTD/XXE."""

    _HEADER_INSPECT_BYTES = 4096

    def __init__(
        self,
        raw_stream: IO[bytes],
        max_entry_bytes: int,
        member_name: str,
        *,
        budget: Optional[List[int]] = None,
        max_total_bytes: Optional[int] = None,
    ) -> None:
        self._stream = raw_stream
        self._max_entry_bytes = int(max_entry_bytes)
        self._member_name = member_name
        self._budget = budget
        self._max_total_bytes = int(max_total_bytes) if max_total_bytes is not None else None
        self._bytes_read = 0
        self._header_buf = bytearray()
        self._header_done = False

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            rem_entry = self._max_entry_bytes - self._bytes_read + 1
            if self._budget is not None and self._max_total_bytes is not None:
                rem_total = self._max_total_bytes - self._budget[0] + 1
                to_read = max(1, min(rem_entry, rem_total))
            else:
                to_read = max(1, rem_entry)
            chunk = self._stream.read(to_read)
        else:
            chunk = self._stream.read(size)

        if not chunk:
            return b""

        n = len(chunk)
        self._bytes_read += n
        if self._budget is not None:
            self._budget[0] += n

        if self._bytes_read > self._max_entry_bytes:
            raise XlsxSecurityError(
                f"Decompressed XML member '{self._member_name}' exceeds safety limit "
                f"of {self._max_entry_bytes} bytes."
            )
        if (
            self._budget is not None
            and self._max_total_bytes is not None
            and self._budget[0] > self._max_total_bytes
        ):
            raise XlsxSecurityError(
                f"Decompressed XLSX workbook exceeds safety limit of {self._max_total_bytes} total bytes."
            )

        if not self._header_done:
            need = self._HEADER_INSPECT_BYTES - len(self._header_buf)
            if need > 0:
                self._header_buf.extend(chunk[:need])
            head_upper = bytes(self._header_buf).upper()
            if b"<!DOCTYPE" in head_upper or b"<!ENTITY" in head_upper:
                raise XlsxSecurityError(
                    f"Unsafe XML declaration (DOCTYPE/ENTITY) rejected in '{self._member_name}'."
                )
            if len(self._header_buf) >= self._HEADER_INSPECT_BYTES:
                self._header_done = True

        return chunk

    def close(self) -> None:
        self._stream.close()

    def __enter__(self) -> "BoundedZipXMLReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def open_bounded_zip_xml(
    zf: zipfile.ZipFile,
    member_name: str,
    *,
    max_entry_bytes: int = DEFAULT_MAX_ENTRY_BYTES,
    budget: Optional[List[int]] = None,
    max_total_bytes: Optional[int] = None,
) -> BoundedZipXMLReader:
    """Open an XML member from a ZIP archive with header + streaming byte caps and XXE guards."""
    info = zf.getinfo(member_name)
    if info.file_size > max_entry_bytes:
        raise XlsxSecurityError(
            f"Excel member '{member_name}' uncompressed size ({info.file_size} bytes) "
            f"exceeds safety limit ({max_entry_bytes} bytes)."
        )
    if budget is not None and max_total_bytes is not None and budget[0] + info.file_size > max_total_bytes:
        raise XlsxSecurityError(
            f"Excel workbook cumulative uncompressed size exceeds safety limit ({max_total_bytes} bytes)."
        )
    return BoundedZipXMLReader(
        zf.open(info, "r"),
        max_entry_bytes,
        member_name,
        budget=budget,
        max_total_bytes=max_total_bytes,
    )


def read_bounded_zip_xml_bytes(
    zf: zipfile.ZipFile,
    member_name: str,
    *,
    max_entry_bytes: int = DEFAULT_MAX_ENTRY_BYTES,
    budget: Optional[List[int]] = None,
    max_total_bytes: Optional[int] = None,
) -> bytes:
    """Read an entire ZIP XML member into bytes while enforcing byte caps and XXE checks."""
    with open_bounded_zip_xml(
        zf,
        member_name,
        max_entry_bytes=max_entry_bytes,
        budget=budget,
        max_total_bytes=max_total_bytes,
    ) as reader:
        chunks: List[bytes] = []
        while True:
            chunk = reader.read(65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)


def parse_bounded_zip_xml(
    zf: zipfile.ZipFile,
    member_name: str,
    *,
    max_entry_bytes: int = DEFAULT_MAX_ENTRY_BYTES,
    budget: Optional[List[int]] = None,
    max_total_bytes: Optional[int] = None,
) -> ET.Element:
    """Read and parse a ZIP XML member with decompressed size & XXE guards."""
    raw = read_bounded_zip_xml_bytes(
        zf,
        member_name,
        max_entry_bytes=max_entry_bytes,
        budget=budget,
        max_total_bytes=max_total_bytes,
    )
    return ET.fromstring(raw)


def parse_styles_date_formats(
    zf: zipfile.ZipFile,
    *,
    max_entry_bytes: int = DEFAULT_MAX_ENTRY_BYTES,
    budget: Optional[List[int]] = None,
    max_total_bytes: Optional[int] = None,
) -> Dict[int, str]:
    """Parse `xl/styles.xml` to map cellXf style index -> `'date'` or `'time'`."""
    if "xl/styles.xml" not in zf.namelist():
        return {}
    try:
        root = parse_bounded_zip_xml(
            zf,
            "xl/styles.xml",
            max_entry_bytes=max_entry_bytes,
            budget=budget,
            max_total_bytes=max_total_bytes,
        )
    except XlsxSecurityError:
        raise
    except (ET.ParseError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        logger.debug("Skipping malformed xl/styles.xml: %s", exc)
        return {}

    custom_fmts: Dict[int, str] = {}
    for elem in root.iter():
        if local_tag(elem.tag) == "numFmt":
            try:
                fid = int(elem.attrib.get("numFmtId", "-1"))
                fcode = elem.attrib.get("formatCode", "")
                kind = classify_excel_numfmt(fcode)
                if kind:
                    custom_fmts[fid] = kind
            except ValueError:
                continue

    cell_xfs: Optional[ET.Element] = None
    for elem in root.iter():
        if local_tag(elem.tag) == "cellXfs":
            cell_xfs = elem
            break
    if cell_xfs is None:
        return {}

    style_kinds: Dict[int, str] = {}
    xf_idx = 0
    for child in cell_xfs:
        if local_tag(child.tag) != "xf":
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


def stream_shared_strings(
    zf: zipfile.ZipFile,
    *,
    max_entry_bytes: int = DEFAULT_MAX_ENTRY_BYTES,
    budget: Optional[List[int]] = None,
    max_total_bytes: Optional[int] = None,
) -> List[str]:
    """Stream `xl/sharedStrings.xml` via `ET.iterparse` with bounded memory and XXE guards."""
    shared_strings: List[str] = []
    if "xl/sharedStrings.xml" not in zf.namelist():
        return shared_strings

    with open_bounded_zip_xml(
        zf,
        "xl/sharedStrings.xml",
        max_entry_bytes=max_entry_bytes,
        budget=budget,
        max_total_bytes=max_total_bytes,
    ) as reader:
        for _, elem in ET.iterparse(reader, events=("end",)):
            if local_tag(elem.tag) == "si":
                texts = [t.text or "" for t in elem.iter() if local_tag(t.tag) == "t"]
                shared_strings.append("".join(texts))
                elem.clear()
    return shared_strings


def _normalize_rel_target(target: str) -> str:
    cleaned = target.strip().replace("\\", "/")
    if cleaned.startswith("/"):
        cleaned = cleaned.lstrip("/")
    while cleaned.startswith("../"):
        cleaned = cleaned[3:]
    if not cleaned.startswith("xl/"):
        cleaned = f"xl/{cleaned.lstrip('/')}"
    return cleaned


def _numeric_sheet_sort_key(path: str) -> Tuple[int, str]:
    m = _SHEET_NUM_RE.search(path)
    return (int(m.group(1)) if m else 999_999, path)


@dataclass(frozen=True)
class WorkbookSheetInfo:
    """Resolved worksheet order `(sheet_name, zip_member_path)` and date-epoch metadata."""

    sheets: List[Tuple[str, str]]
    epoch_1904: bool = False


def resolve_workbook_sheets(
    zf: zipfile.ZipFile,
    *,
    max_entry_bytes: int = DEFAULT_MAX_ENTRY_BYTES,
    budget: Optional[List[int]] = None,
    max_total_bytes: Optional[int] = None,
    include_unreferenced: bool = True,
) -> WorkbookSheetInfo:
    """
    Resolve worksheet `(name, member_path)` entries in canonical `xl/workbook.xml` order,
    with numeric `sheet(\\d+).xml` fallback (never lexicographical `sheet10 < sheet2`).
    """
    names_list = zf.namelist()
    names_set = set(names_list)
    epoch_1904 = False
    resolved: List[Tuple[str, str]] = []

    if "xl/workbook.xml" in names_set:
        try:
            wb_root = parse_bounded_zip_xml(
                zf,
                "xl/workbook.xml",
                max_entry_bytes=max_entry_bytes,
                budget=budget,
                max_total_bytes=max_total_bytes,
            )
            for elem in wb_root.iter():
                if local_tag(elem.tag) == "workbookPr":
                    if elem.attrib.get("date1904", "").lower() in ("1", "true"):
                        epoch_1904 = True

            rid_to_target: Dict[str, str] = {}
            if "xl/_rels/workbook.xml.rels" in names_set:
                rels_root = parse_bounded_zip_xml(
                    zf,
                    "xl/_rels/workbook.xml.rels",
                    max_entry_bytes=max_entry_bytes,
                    budget=budget,
                    max_total_bytes=max_total_bytes,
                )
                for rel in rels_root.iter():
                    if local_tag(rel.tag) == "Relationship":
                        rid = rel.attrib.get("Id")
                        target = rel.attrib.get("Target", "")
                        if rid and target:
                            rid_to_target[rid] = _normalize_rel_target(target)

            for s in wb_root.iter():
                if local_tag(s.tag) == "sheet":
                    sname = s.attrib.get("name", "")
                    rid = s.attrib.get(_R_ID_ATTR) or s.attrib.get("r:id") or s.attrib.get("id")
                    if not rid or rid not in rid_to_target:
                        for k, v in s.attrib.items():
                            if (k.endswith("id") or "id" in k.lower()) and v in rid_to_target:
                                rid = v
                                break
                    if rid and rid in rid_to_target:
                        target_path = rid_to_target[rid]
                        if target_path in names_set:
                            resolved.append((sname or Path(target_path).stem, target_path))
        except XlsxSecurityError:
            raise
        except (ET.ParseError, KeyError, ValueError, zipfile.BadZipFile) as exc:
            logger.debug("workbook.xml sheet order resolution fallback: %s", exc)

    all_sheet_files = sorted(
        (f for f in names_list if f.startswith("xl/worksheets/sheet") and f.endswith(".xml")),
        key=_numeric_sheet_sort_key,
    )
    if not resolved:
        for sf in all_sheet_files:
            resolved.append((Path(sf).stem, sf))
    elif include_unreferenced:
        seen_paths: Set[str] = {p for _, p in resolved}
        for sf in all_sheet_files:
            if sf not in seen_paths:
                resolved.append((Path(sf).stem, sf))

    return WorkbookSheetInfo(sheets=resolved, epoch_1904=epoch_1904)


def _extract_inline_string(cell_elem: ET.Element) -> Optional[str]:
    """Extract plain `<is><t>` or rich-text `<is><r><t>` string content from a `<c>` element."""
    is_el = next((ch for ch in cell_elem if local_tag(ch.tag) == "is"), None)
    if is_el is None:
        return None
    runs = [t.text or "" for t in is_el.iter() if local_tag(t.tag) == "t"]
    return "".join(runs) if runs else None


def stream_worksheet_rows(
    zf: zipfile.ZipFile,
    member_name: str,
    *,
    shared_strings: Sequence[str],
    style_date_kinds: Optional[Mapping[int, str]] = None,
    epoch_1904: bool = False,
    max_rows: Optional[int] = None,
    max_entry_bytes: int = DEFAULT_CYCLER_MAX_XML_BYTES,
    budget: Optional[List[int]] = None,
    max_total_bytes: Optional[int] = None,
) -> Tuple[List[List[Any]], bool]:
    """
    Stream typed rows from a single worksheet XML via `ET.iterparse` with bounded memory.
    Returns `(rows_data, truncated)`.
    """
    rows_data: List[List[Any]] = []
    truncated = False
    date_kinds = style_date_kinds or {}

    with open_bounded_zip_xml(
        zf,
        member_name,
        max_entry_bytes=max_entry_bytes,
        budget=budget,
        max_total_bytes=max_total_bytes,
    ) as reader:
        for _, elem in ET.iterparse(reader, events=("end",)):
            if local_tag(elem.tag) != "row":
                continue

            current_row: Dict[int, Any] = {}
            max_col = -1
            next_col_idx = 0

            for c in elem:
                if local_tag(c.tag) != "c":
                    continue

                r_ref = c.attrib.get("r", "")
                parsed_idx = col_ref_to_index(r_ref) if r_ref else None
                c_idx = parsed_idx if parsed_idx is not None else next_col_idx
                next_col_idx = c_idx + 1

                t_type = c.attrib.get("t", "")
                s_attr = c.attrib.get("s")
                val: Any = None

                if t_type == "inlineStr":
                    val = _extract_inline_string(c)
                else:
                    v_el = next((ch for ch in c if local_tag(ch.tag) == "v"), None)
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
                                style_kind: Optional[str] = None
                                if s_attr is not None:
                                    try:
                                        style_kind = date_kinds.get(int(s_attr))
                                    except ValueError:
                                        style_kind = None
                                if style_kind == "date" and math.isfinite(f_val):
                                    ts = excel_serial_to_seconds(
                                        f_val, epoch_1904=epoch_1904, time_only=False
                                    )
                                    val = datetime.fromtimestamp(ts, tz=timezone.utc)
                                elif style_kind == "time" and math.isfinite(f_val):
                                    val = timedelta(
                                        seconds=excel_serial_to_seconds(
                                            f_val, epoch_1904=epoch_1904, time_only=True
                                        )
                                    )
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
                    if max_rows is not None and len(rows_data) >= max_rows:
                        truncated = True
                        break
                    rows_data.append(row_list)

    return rows_data, truncated


def read_xlsx_first_sheet_strings(
    file_bytes: bytes,
    *,
    max_entry_bytes: int = DEFAULT_MAX_ENTRY_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    raise_on_error: bool = False,
) -> List[List[str]]:
    """
    Parse the first worksheet (in `xl/workbook.xml` order) of an `.xlsx` byte payload
    into uniform-width stripped string rows with zip-bomb and XXE guards.
    """
    rows_data: List[List[str]] = []
    budget = [0]
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as zf:
            shared_strings = stream_shared_strings(
                zf,
                max_entry_bytes=max_entry_bytes,
                budget=budget,
                max_total_bytes=max_total_bytes,
            )
            wb_info = resolve_workbook_sheets(
                zf,
                max_entry_bytes=max_entry_bytes,
                budget=budget,
                max_total_bytes=max_total_bytes,
                include_unreferenced=False,
            )
            if not wb_info.sheets:
                return []

            _, first_sheet = wb_info.sheets[0]
            raw_rows: List[Dict[int, str]] = []
            max_col_seen = -1

            with open_bounded_zip_xml(
                zf,
                first_sheet,
                max_entry_bytes=max_entry_bytes,
                budget=budget,
                max_total_bytes=max_total_bytes,
            ) as reader:
                for _, elem in ET.iterparse(reader, events=("end",)):
                    if local_tag(elem.tag) != "row":
                        continue

                    row_map: Dict[int, str] = {}
                    next_col = 0
                    for c in elem:
                        if local_tag(c.tag) != "c":
                            continue
                        col_idx = col_ref_to_index(c.attrib.get("r"))
                        if col_idx is None:
                            col_idx = next_col
                        next_col = col_idx + 1

                        t_type = c.attrib.get("t", "")
                        val = ""
                        if t_type == "inlineStr":
                            val = _extract_inline_string(c) or ""
                        elif t_type == "s":
                            v_el = next((ch for ch in c if local_tag(ch.tag) == "v"), None)
                            if v_el is not None and v_el.text and v_el.text.strip().isdigit():
                                idx = int(v_el.text.strip())
                                val = shared_strings[idx] if idx < len(shared_strings) else ""
                        elif t_type == "b":
                            v_el = next((ch for ch in c if local_tag(ch.tag) == "v"), None)
                            val = "TRUE" if (v_el is not None and v_el.text == "1") else "FALSE"
                        else:
                            v_el = next((ch for ch in c if local_tag(ch.tag) == "v"), None)
                            val = v_el.text if (v_el is not None and v_el.text) else ""

                        cleaned_val = str(val).strip()
                        if cleaned_val:
                            row_map[col_idx] = cleaned_val
                            if col_idx > max_col_seen:
                                max_col_seen = col_idx

                    elem.clear()
                    if row_map:
                        raw_rows.append(row_map)

            if max_col_seen >= 0:
                width = max_col_seen + 1
                for row_map in raw_rows:
                    rows_data.append([row_map.get(i, "") for i in range(width)])
    except Exception as exc:
        if raise_on_error:
            raise
        logger.warning("pure-Python read_xlsx_first_sheet_strings failed: %s", exc)
    return rows_data
