"""
Export Engine for Autonomous Materials Acceleration Platform (MAP).
Provides hardened pure-Python generators for editable Office documents and datasets:
- Microsoft Excel Workbooks (.xlsx) via strict OpenXML SpreadsheetML (0 openpyxl warnings)
- Microsoft Word Documents (.docx) via strict OpenXML WordprocessingML
- Formatted Plain Text Reports (.txt)
- OriginLab / GraphPad Prism CSV Datasets (.csv) with formula-injection neutralization
All generators are self-contained in Python standard library (zipfile, xml.sax.saxutils, io, csv).
"""

from __future__ import annotations

import csv
import io
import math
import numbers
import re
import xml.sax.saxutils as saxutils
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from models import (
    CampaignResult,
    DispensingSchedule,
    DoEPlan,
    ElectrochemicalAnalysisReport,
    ElectrochemicalTechnique,
    FormulatedCellResult,
    OptimizationObservation,
)


# -----------------------------------------------------------------------------
# Shared XML 1.0 Sanitization, Numeric Safety, CSV Injection & Formatting Helpers
# -----------------------------------------------------------------------------

# Illegal XML 1.0 characters (preserves TAB 0x09, LF 0x0A, CR 0x0D)
_XML_ILLEGAL_CTRL_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x84\x86-\x9f\ud800-\udfff\ufffe\uffff]"
)
_EXCEL_FORBIDDEN_SHEET_CHARS_RE = re.compile(r"[\\/*?:\[\]]+")
_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)+", re.IGNORECASE)
_PLAIN_NEG_NUMBER_RE = re.compile(r"^-\d+(?:\.\d+)?$")


def _xml_clean(val: Any) -> str:
    """Convert any value to a string stripped of illegal XML 1.0 control characters."""
    if val is None:
        return ""
    return _XML_ILLEGAL_CTRL_RE.sub("", str(val))


def _xml_escape(val: Any) -> str:
    """Clean illegal XML 1.0 chars and escape XML element text."""
    return saxutils.escape(_xml_clean(val))


def _xml_escape_attr(val: Any) -> str:
    """Clean illegal XML 1.0 chars and escape XML attribute values (including quotes)."""
    return saxutils.escape(_xml_clean(val), {'"': "&quot;", "'": "&apos;"})


def _is_finite_number(val: Any) -> bool:
    """Return True iff `val` is a non-boolean finite real number."""
    if val is None or isinstance(val, bool):
        return False
    if isinstance(val, (int, float, numbers.Real)):
        try:
            return math.isfinite(float(val))
        except (TypeError, ValueError, OverflowError):
            return False
    return False


def _round_or_na(val: Any, ndigits: int = 2, default: Any = "N/A") -> Any:
    """Return rounded finite float or `default` when None/NaN/Inf."""
    if not _is_finite_number(val):
        return default
    return round(float(val), ndigits)


def _fmt_num(
    val: Any,
    fmt: str = ".2f",
    suffix: str = "",
    default: str = "N/A",
) -> str:
    """None-safe and NaN/Inf-safe numeric string formatter."""
    if not _is_finite_number(val):
        return default
    return f"{float(val):{fmt}}{suffix}"


def _preserve_val(val: Any) -> Any:
    """Preserve numeric 0 / 0.0 while mapping only None to empty string."""
    if val is None:
        return ""
    if isinstance(val, float) and not math.isfinite(val):
        return ""
    return val


def _normalize_doi_and_url(raw_doi: Any) -> Tuple[str, str]:
    """Strip existing DOI URL / 'doi:' prefixes so DOI URLs are never double-prefixed."""
    text = str(raw_doi or "").strip()
    if not text:
        return "", ""
    clean_doi = _DOI_PREFIX_RE.sub("", text).strip()
    if not clean_doi:
        return "", ""
    return clean_doi, f"https://doi.org/{clean_doi}"


def _neutralize_csv_cell(val: Any) -> Any:
    """
    Neutralize spreadsheet CSV formula injection (`=`, `+`, `-`, `@`, `\\t`, `\\r`)
    while preserving genuine numeric values (including negative floats like `-0.035`).
    """
    if val is None:
        return ""
    if _is_finite_number(val):
        return val
    if isinstance(val, float):
        return ""
    s = _xml_clean(val)
    if not s:
        return s
    first = s[0]
    if first in ("=", "+", "@", "\t", "\r"):
        return f"'{s}"
    if first == "-" and not _PLAIN_NEG_NUMBER_RE.match(s):
        return f"'{s}"
    return s


def _neutralize_csv_row(row: Sequence[Any]) -> List[Any]:
    return [_neutralize_csv_cell(c) for c in row]


def _sanitize_sheet_names(raw_names: Sequence[str]) -> List[str]:
    """
    Sanitize Excel worksheet names:
    - strip XML 1.0 illegal control characters
    - replace forbidden Excel chars (`\\ / * ? : [ ]`) with `_`
    - strip leading/trailing single quotes (`'`)
    - truncate to 31 characters
    - deduplicate case-insensitively (`_2`, `_3`, ...) while staying <= 31 chars
    """
    used_lower: set[str] = set()
    result: List[str] = []
    for idx, raw in enumerate(raw_names, 1):
        cleaned = _xml_clean(raw)
        cleaned = _EXCEL_FORBIDDEN_SHEET_CHARS_RE.sub("_", cleaned)
        cleaned = cleaned.strip().strip("'").strip()
        if not cleaned:
            cleaned = f"Sheet{idx}"
        base = cleaned[:31].rstrip("'") or f"Sheet{idx}"
        candidate = base
        suffix_num = 2
        while candidate.lower() in used_lower:
            suffix = f"_{suffix_num}"
            trimmed = base[: max(1, 31 - len(suffix))].rstrip("'") or f"S{idx}"
            candidate = f"{trimmed}{suffix}"
            suffix_num += 1
        used_lower.add(candidate.lower())
        result.append(candidate)
    return result


def _resolve_active_symmetric_metric(symm: Any, field_name: str, fallback_attr: str) -> Any:
    """Resolve active-cycling metric respecting explicit Cycle-1 masked `None` values."""
    if symm is None:
        return None
    act = getattr(symm, "active_cycling_metrics", None)
    if act is not None:
        fields_set = getattr(act, "model_fields_set", None)
        if fields_set is not None:
            if field_name in fields_set:
                return getattr(act, field_name)
            if getattr(act, "active_cycles", None) == 0 and (
                getattr(symm, "short_circuit_detected", False)
                or getattr(symm, "soft_short_detected", False)
                or str(getattr(symm, "failure_mode", "none") or "none").lower() != "none"
            ):
                return None
        elif isinstance(act, dict) and field_name in act:
            return act[field_name]
    return getattr(symm, fallback_attr, None)


def _format_failure_mode(mode: Optional[str]) -> str:
    """Format raw machine failure mode token into publication-grade human phrasing without underscores."""
    if not mode or str(mode).strip().lower() in ("none", "", "null", "n/a"):
        return "None"
    clean = str(mode).replace("_", " ").strip().title()
    if "Dendritic" in clean and "Circuit" not in clean:
        clean = "Dendritic Short Circuit"
    return clean


def _analyze_schedule_safety(schedule: DispensingSchedule) -> Dict[str, Any]:
    """Inspect real dispensing volumes, feasibility flags, and warnings for truthful protocol notes."""
    infeasible_vials: List[str] = []
    sub5_vials: List[str] = []
    vial_warning_items: List[str] = []
    throttled_vials: List[str] = []

    for v in schedule.vials:
        if not getattr(v, "is_feasible", True):
            infeasible_vials.append(v.vial_id)
        has_sub5 = (
            (v.additive_conc_mM > 0.0 and v.additive_stock_uL < 5.0 - 1e-6)
            or (v.salt_conc_M > 0.0 and v.salt_stock_uL < 5.0 - 1e-6)
            or (1e-6 < v.water_uL < 5.0 - 1e-6)
        )
        if has_sub5:
            sub5_vials.append(v.vial_id)
        if getattr(v, "aspiration_rate_ul_s", schedule.default_aspiration_rate_ul_s) < 50.0:
            throttled_vials.append(v.vial_id)
        if v.warnings:
            vial_warning_items.append(f"{v.vial_id}: {'; '.join(v.warnings)}")

    all_warnings: List[str] = []
    if getattr(schedule, "requires_cosolvent_or_solid_dosing", False):
        all_warnings.append(
            "Additive stock exceeds aqueous ESOL solubility limit; co-solvent or solid dosing is required."
        )
    for w in getattr(schedule, "warnings", None) or []:
        if w and w not in all_warnings:
            all_warnings.append(w)
    for vw in vial_warning_items:
        all_warnings.append(vw)

    return {
        "infeasible_vials": infeasible_vials,
        "sub5_vials": sub5_vials,
        "throttled_vials": throttled_vials,
        "all_warnings": all_warnings,
        "all_above_5uL": (len(infeasible_vials) == 0 and len(sub5_vials) == 0),
        "viscosity_throttled": (
            schedule.default_aspiration_rate_ul_s < 50.0 or len(throttled_vials) > 0
        ),
    }


# -----------------------------------------------------------------------------
# Pure-Python Hardened OpenXML Generators (.xlsx & .docx)
# -----------------------------------------------------------------------------

def make_multi_sheet_xlsx(sheets_dict: Dict[str, List[List[Any]]]) -> bytes:
    """
    Generate a valid Microsoft Excel .xlsx workbook containing multiple worksheets
    using pure Python standard library (zipfile + XML).

    Hardened against:
    - NaN / Inf numeric cells (written as string "N/A" instead of invalid `<v>nan</v>`)
    - Illegal XML 1.0 control characters (`\\x00-\\x08`, `\\x0b`, `\\x0c`, `\\x0e-\\x1f`)
    - Unescaped quotes, Excel-forbidden chars, and post-31-char collisions in sheet names
    - Missing `<cellStyles>` default style block (0 openpyxl warnings)
    """
    if not sheets_dict:
        sheets_items: List[Tuple[str, List[List[Any]]]] = [("Sheet1", [])]
    else:
        sheets_items = list(sheets_dict.items())

    raw_names = [name for name, _ in sheets_items]
    sanitized_names = _sanitize_sheet_names(raw_names)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        # [Content_Types].xml
        ct = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n',
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n',
            '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n',
            '  <Default Extension="xml" ContentType="application/xml"/>\n',
            '  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>\n',
            '  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>\n',
        ]
        for idx in range(1, len(sanitized_names) + 1):
            ct.append(
                f'  <Override PartName="/xl/worksheets/sheet{idx}.xml" '
                f'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>\n'
            )
        ct.append("</Types>")
        z.writestr("[Content_Types].xml", "".join(ct))

        # _rels/.rels
        rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>\n'
            "</Relationships>"
        )
        z.writestr("_rels/.rels", rels)

        # xl/_rels/workbook.xml.rels
        wb_rels = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n',
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n',
        ]
        for idx in range(1, len(sanitized_names) + 1):
            wb_rels.append(
                f'  <Relationship Id="rId{idx}" '
                f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                f'Target="worksheets/sheet{idx}.xml"/>\n'
            )
        styles_rid = len(sanitized_names) + 1
        wb_rels.append(
            f'  <Relationship Id="rId{styles_rid}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
            f'Target="styles.xml"/>\n'
        )
        wb_rels.append("</Relationships>")
        z.writestr("xl/_rels/workbook.xml.rels", "".join(wb_rels))

        # xl/styles.xml — includes <cellStyles> Normal builtinId="0" to eliminate openpyxl default-style warnings
        styles = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">\n'
            '  <fonts count="2">\n'
            '    <font><sz val="11"/><name val="Calibri"/></font>\n'
            '    <font><b/><sz val="11"/><name val="Calibri"/></font>\n'
            "  </fonts>\n"
            '  <fills count="2">\n'
            '    <fill><patternFill patternType="none"/></fill>\n'
            '    <fill><patternFill patternType="gray125"/></fill>\n'
            "  </fills>\n"
            '  <borders count="1">\n'
            "    <border><left/><right/><top/><bottom/><diagonal/></border>\n"
            "  </borders>\n"
            '  <cellStyleXfs count="1">\n'
            '    <xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>\n'
            "  </cellStyleXfs>\n"
            '  <cellXfs count="2">\n'
            '    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>\n'
            '    <xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>\n'
            "  </cellXfs>\n"
            '  <cellStyles count="1">\n'
            '    <cellStyle name="Normal" xfId="0" builtinId="0"/>\n'
            "  </cellStyles>\n"
            "</styleSheet>"
        )
        z.writestr("xl/styles.xml", styles)

        # xl/workbook.xml
        wb = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n',
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">\n',
            "  <sheets>\n",
        ]
        for idx, sname in enumerate(sanitized_names, 1):
            safe_sname = _xml_escape_attr(sname)
            wb.append(f'    <sheet name="{safe_sname}" sheetId="{idx}" r:id="rId{idx}"/>\n')
        wb.append("  </sheets>\n</workbook>")
        z.writestr("xl/workbook.xml", "".join(wb))

        # worksheets
        for idx, (_, rows) in enumerate(sheets_items, 1):
            sheet_xml = [
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n',
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">\n',
                "<sheetData>\n",
            ]
            for r_idx, row in enumerate(rows or [], 1):
                sheet_xml.append(f'<row r="{r_idx}">\n')
                is_header = (r_idx == 1)
                style_attr = ' s="1"' if is_header else ""
                for c_idx, val in enumerate(row, 1):
                    temp = c_idx
                    col_letter = ""
                    while temp > 0:
                        temp, rem = divmod(temp - 1, 26)
                        col_letter = chr(65 + rem) + col_letter
                    cell_ref = f"{col_letter}{r_idx}"
                    if not isinstance(val, bool) and isinstance(val, (int, float, numbers.Real)):
                        fval = float(val)
                        if math.isfinite(fval):
                            num_repr = str(int(val)) if isinstance(val, int) else repr(fval)
                            sheet_xml.append(f'<c r="{cell_ref}"{style_attr}><v>{num_repr}</v></c>')
                        else:
                            sheet_xml.append(
                                f'<c r="{cell_ref}"{style_attr} t="inlineStr">'
                                f'<is><t xml:space="preserve">N/A</t></is></c>'
                            )
                    else:
                        escaped = _xml_escape(val)
                        sheet_xml.append(
                            f'<c r="{cell_ref}"{style_attr} t="inlineStr">'
                            f'<is><t xml:space="preserve">{escaped}</t></is></c>'
                        )
                sheet_xml.append("</row>\n")
            sheet_xml.append("</sheetData>\n</worksheet>")
            z.writestr(f"xl/worksheets/sheet{idx}.xml", "".join(sheet_xml))

    return buffer.getvalue()


def make_docx(title: str, sections: List[Tuple[str, Any]]) -> bytes:
    """
    Generate a valid Microsoft Word .docx document using pure Python standard library.
    sections is a list of tuples:
      ('heading', text)
      ('subheading' | 'heading2', text)
      ('paragraph', text)
      ('bullet', text)
      ('table', list_of_rows) where list_of_rows is List[List[Any]]

    Hardened with XML 1.0 control-char stripping, `xml:space="preserve"` on all `<w:t>`,
    and schema-safe empty-table guards.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
            '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
            '  <Default Extension="xml" ContentType="application/xml"/>\n'
            '  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>\n'
            "</Types>"
        )
        z.writestr("[Content_Types].xml", content_types)

        rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>\n'
            "</Relationships>"
        )
        z.writestr("_rels/.rels", rels)

        doc_xml = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n',
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">\n',
            "<w:body>\n",
        ]

        # Document Title
        esc_title = _xml_escape(title)
        doc_xml.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="120" w:after="240"/></w:pPr>'
            f'<w:r><w:rPr><w:b/><w:sz w:val="36"/><w:color w:val="000000"/></w:rPr>'
            f'<w:t xml:space="preserve">{esc_title}</w:t></w:r></w:p>\n'
        )

        for sec_type, sec_val in sections:
            if sec_type == "heading":
                esc_h = _xml_escape(sec_val)
                doc_xml.append(
                    f'<w:p><w:pPr><w:spacing w:before="240" w:after="100"/></w:pPr>'
                    f'<w:r><w:rPr><w:b/><w:sz w:val="26"/><w:color w:val="000000"/></w:rPr>'
                    f'<w:t xml:space="preserve">{esc_h}</w:t></w:r></w:p>\n'
                )
            elif sec_type in ("subheading", "heading2"):
                esc_sh = _xml_escape(sec_val)
                doc_xml.append(
                    f'<w:p><w:pPr><w:spacing w:before="160" w:after="60"/></w:pPr>'
                    f'<w:r><w:rPr><w:b/><w:sz w:val="22"/><w:color w:val="1E3A8A"/></w:rPr>'
                    f'<w:t xml:space="preserve">{esc_sh}</w:t></w:r></w:p>\n'
                )
            elif sec_type == "paragraph":
                esc_p = _xml_escape(sec_val)
                doc_xml.append(
                    f'<w:p><w:pPr><w:spacing w:before="40" w:after="100"/></w:pPr>'
                    f'<w:r><w:rPr><w:sz w:val="22"/><w:color w:val="000000"/></w:rPr>'
                    f'<w:t xml:space="preserve">{esc_p}</w:t></w:r></w:p>\n'
                )
            elif sec_type == "bullet":
                esc_b = _xml_escape(sec_val)
                doc_xml.append(
                    f'<w:p><w:pPr><w:spacing w:before="20" w:after="60"/><w:ind w:left="360"/></w:pPr>'
                    f'<w:r><w:rPr><w:b/><w:sz w:val="22"/><w:color w:val="000000"/></w:rPr>'
                    f'<w:t xml:space="preserve">• </w:t></w:r>'
                    f'<w:r><w:rPr><w:sz w:val="22"/><w:color w:val="000000"/></w:rPr>'
                    f'<w:t xml:space="preserve">{esc_b}</w:t></w:r></w:p>\n'
                )
            elif sec_type == "table":
                valid_rows = [list(r) for r in (sec_val or []) if r is not None and len(r) > 0]
                if not valid_rows:
                    doc_xml.append(
                        '<w:p><w:pPr><w:spacing w:before="40" w:after="100"/></w:pPr>'
                        '<w:r><w:rPr><w:i/><w:sz w:val="20"/><w:color w:val="666666"/></w:rPr>'
                        '<w:t xml:space="preserve">No tabular records available.</w:t></w:r></w:p>\n'
                    )
                    continue
                max_cols = max(len(r) for r in valid_rows)
                doc_xml.append(
                    "<w:tbl><w:tblPr>"
                    '<w:tblW w:w="0" w:type="auto"/>'
                    "<w:tblBorders>"
                    '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                    '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                    '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D3D3D3"/>'
                    '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="D3D3D3"/>'
                    "</w:tblBorders>"
                    "</w:tblPr>\n"
                )
                for r_i, row in enumerate(valid_rows):
                    padded = row + [""] * (max_cols - len(row))
                    doc_xml.append("<w:tr>\n")
                    is_h = (r_i == 0)
                    for cell in padded:
                        esc_c = _xml_escape(cell)
                        bold_xml = "<w:b/>" if is_h else ""
                        bg_xml = '<w:shd w:val="clear" w:color="auto" w:fill="F4F4F5"/>' if is_h else ""
                        doc_xml.append(
                            f"<w:tc><w:tcPr>{bg_xml}<w:tcMar><w:top w:w=\"80\"/><w:bottom w:w=\"80\"/>"
                            f"<w:left w:w=\"120\"/><w:right w:w=\"120\"/></w:tcMar></w:tcPr>"
                            f'<w:p><w:r><w:rPr>{bold_xml}<w:sz w:val="20"/><w:color w:val="000000"/></w:rPr>'
                            f'<w:t xml:space="preserve">{esc_c}</w:t></w:r></w:p>'
                            f"</w:tc>\n"
                        )
                    doc_xml.append("</w:tr>\n")
                doc_xml.append("</w:tbl>\n")

        doc_xml.append("</w:body></w:document>")
        z.writestr("word/document.xml", "".join(doc_xml))

    return buffer.getvalue()


# -----------------------------------------------------------------------------
# Domain-Specific File Generators: Dispensing Schedule & DoE Plan
# -----------------------------------------------------------------------------

def generate_dispensing_schedule_xlsx(schedule: DispensingSchedule) -> bytes:
    """Generate Excel .xlsx workbook for Opentrons OT-2 dispensing schedule."""
    has_temp = any(getattr(v, "temperature_C", None) is not None for v in schedule.vials)
    headers = [
        "Vial ID",
        "Sample ID",
        "Row",
        "Column",
        "Well",
        "Additive Stock (µL)",
        "Salt Stock (µL)",
        "Water Diluent (µL)",
        "Target Total Vol (µL)",
        "Additive Conc (mM)",
        "Salt Conc (M)",
    ]
    if has_temp:
        headers.append("Temperature (°C)")
    headers.extend([
        "Aspiration Rate (µL/s)",
        "Dispense Rate (µL/s)",
        "Feasible",
        "Warnings",
    ])
    rows = [headers]
    for v in schedule.vials:
        row_data: List[Any] = [
            v.vial_id,
            getattr(v, "sample_id", None) or v.vial_id,
            v.row,
            v.col,
            f"{v.row}{v.col}",
            _round_or_na(v.additive_stock_uL, 2),
            _round_or_na(v.salt_stock_uL, 2),
            _round_or_na(v.water_uL, 2),
            _round_or_na(v.target_volume_uL, 2),
            _round_or_na(v.additive_conc_mM, 2),
            _round_or_na(v.salt_conc_M, 2),
        ]
        if has_temp:
            row_data.append(_round_or_na(getattr(v, "temperature_C", None), 1))
        row_data.extend([
            _round_or_na(v.aspiration_rate_ul_s, 1),
            _round_or_na(v.dispense_rate_ul_s, 1),
            "Yes" if getattr(v, "is_feasible", True) else "No",
            "; ".join(v.warnings) if v.warnings else "None",
        ])
        rows.append(row_data)
    return make_multi_sheet_xlsx({"Dispensing Schedule": rows})


def generate_dispensing_schedule_docx(schedule: DispensingSchedule) -> bytes:
    """Generate Word .docx protocol document for Opentrons OT-2 dispensing schedule."""
    created = getattr(schedule, "created_at", None) or "N/A"
    tot_vol = getattr(schedule, "total_volume_per_vial_uL", 2000.0)
    safety = _analyze_schedule_safety(schedule)

    table_rows = [
        ["Vial", "Well", "Additive (µL)", "Salt (µL)", "Water (µL)", "Total (µL)", "Additive (mM)", "Salt (M)", "Warnings"]
    ]
    for v in schedule.vials:
        v_warn = "; ".join(v.warnings) if v.warnings else ("None" if getattr(v, "is_feasible", True) else "Infeasible")
        table_rows.append([
            v.vial_id,
            f"{v.row}{v.col}",
            _fmt_num(v.additive_stock_uL, ".1f"),
            _fmt_num(v.salt_stock_uL, ".1f"),
            _fmt_num(v.water_uL, ".1f"),
            _fmt_num(v.target_volume_uL, ".1f"),
            _fmt_num(v.additive_conc_mM, ".2f"),
            _fmt_num(v.salt_conc_M, ".2f"),
            v_warn,
        ])

    qa_bullets: List[Tuple[str, Any]] = []
    if safety["all_above_5uL"]:
        qa_bullets.append((
            "bullet",
            "Minimum Liquid Transfer: All active pipetting transfers meet the >= 5.0 µL volumetric accuracy threshold.",
        ))
    else:
        issues = []
        if safety["sub5_vials"]:
            issues.append(f"sub-5.0 µL transfers on vial(s) {', '.join(safety['sub5_vials'])}")
        if safety["infeasible_vials"]:
            issues.append(f"infeasible stock balance on vial(s) {', '.join(safety['infeasible_vials'])}")
        qa_bullets.append((
            "bullet",
            f"WARNING — Pipetting Threshold Alert: Detected {'; '.join(issues)}. "
            "Review stock concentrations, serial dilution, or manual micro-pipetting before execution.",
        ))

    if safety["viscosity_throttled"]:
        qa_bullets.append((
            "bullet",
            "Viscosity Adaptation: Aspiration rates are throttled (< 50 µL/s) for viscous high-salinity electrolytes to prevent cavitation.",
        ))
    else:
        qa_bullets.append((
            "bullet",
            f"Standard Flow Rate Profile: Operating at default aspiration/dispense flow rates "
            f"({_fmt_num(schedule.default_aspiration_rate_ul_s, '.1f')} / {_fmt_num(schedule.default_dispense_rate_ul_s, '.1f')} µL/s).",
        ))

    qa_bullets.append((
        "bullet",
        "Diluent Continuity: Water diluent is balanced against stock volumes to maintain target electrolyte volume across feasible vials.",
    ))
    for w_msg in safety["all_warnings"]:
        qa_bullets.append(("bullet", f"Alert: {w_msg}"))

    sections: List[Tuple[str, Any]] = [
        ("heading", "1. Opentrons OT-2 Robot Deck Configuration"),
        ("bullet", f"Schedule Identifier: {schedule.schedule_id}"),
        ("bullet", f"Target Electrolyte Salt: {schedule.target_electrolyte_salt}"),
        ("bullet", f"Rack Format & Location: {schedule.rack_format} in Deck Slot {schedule.ot2_deck_slot}"),
        ("bullet", f"Target Dispense Volume: {_fmt_num(tot_vol, '.1f', ' µL')} per vial"),
        ("bullet", f"Additive Stock Concentration: {_fmt_num(schedule.additive_stock_conc_mM, '.2f', ' mM')}"),
        ("bullet", f"Salt Stock Concentration: {_fmt_num(schedule.salt_stock_conc_M, '.2f', ' M')} ({schedule.salt_stock_name})"),
        (
            "bullet",
            f"Fluid Flow Rates: Aspiration = {_fmt_num(schedule.default_aspiration_rate_ul_s, '.1f', ' µL/s')}, "
            f"Dispense = {_fmt_num(schedule.default_dispense_rate_ul_s, '.1f', ' µL/s')}",
        ),
        ("bullet", f"Created Timestamp: {created}"),
        ("heading", "2. Vial-by-Vial Liquid Pipetting Schedule"),
        ("paragraph", "The following pipetting steps are calibrated for volumetric delivery with automatic diluent water adjustment:"),
        ("table", table_rows),
        ("heading", "3. Quality Assurance, Warnings & Viscosity Guardrails"),
    ]
    sections.extend(qa_bullets)
    return make_docx("Opentrons OT-2 Robotic Liquid Handling Protocol", sections)


def generate_dispensing_schedule_txt(schedule: DispensingSchedule) -> str:
    """Generate human-readable, editable text report of Opentrons OT-2 dispensing schedule."""
    created = getattr(schedule, "created_at", None) or "N/A"
    tot_vol = getattr(schedule, "total_volume_per_vial_uL", 2000.0)
    safety = _analyze_schedule_safety(schedule)

    lines = [
        "=" * 100,
        "OPENTRONS OT-2 ROBOTIC DISPENSING SCHEDULE (FORMAL LABORATORY PROTOCOL)",
        "=" * 100,
        f"Schedule ID           : {schedule.schedule_id}",
        f"Target Salt           : {schedule.target_electrolyte_salt}",
        f"Created At            : {created}",
        f"Labware Rack Format   : {schedule.rack_format} (Deck Slot {schedule.ot2_deck_slot})",
        f"Total Target Volume   : {_fmt_num(tot_vol, '.1f', ' µL')} per vial",
        f"Additive Stock Conc   : {_fmt_num(schedule.additive_stock_conc_mM, '.2f', ' mM')}",
        f"Salt Stock Conc       : {_fmt_num(schedule.salt_stock_conc_M, '.2f', ' M')} ({schedule.salt_stock_name})",
        f"Default Flow Rates    : Aspiration = {_fmt_num(schedule.default_aspiration_rate_ul_s, '.1f', ' µL/s')}, "
        f"Dispense = {_fmt_num(schedule.default_dispense_rate_ul_s, '.1f', ' µL/s')}",
        "-" * 100,
        "VIAL-BY-VIAL PIPETTING INSTRUCTIONS (Editable Lab Protocol):",
        "-" * 100,
        f"{'Vial':<6} | {'Well':<5} | {'Additive (µL)':<13} | {'Salt (µL)':<10} | {'Water (µL)':<10} | {'Total (µL)':<10} | {'Additive (mM)':<13} | {'Salt (M)':<8} | {'Warnings'}",
        "-" * 100,
    ]
    for v in schedule.vials:
        v_warn = "; ".join(v.warnings) if v.warnings else ("None" if getattr(v, "is_feasible", True) else "Infeasible")
        lines.append(
            f"{v.vial_id:<6} | {f'{v.row}{v.col}':<5} | {_fmt_num(v.additive_stock_uL, '.1f'):<13} | "
            f"{_fmt_num(v.salt_stock_uL, '.1f'):<10} | {_fmt_num(v.water_uL, '.1f'):<10} | "
            f"{_fmt_num(v.target_volume_uL, '.1f'):<10} | {_fmt_num(v.additive_conc_mM, '.2f'):<13} | "
            f"{_fmt_num(v.salt_conc_M, '.2f'):<8} | {v_warn}"
        )

    lines.append("-" * 100)
    lines.append("SAFETY & PROTOCOL NOTES:")
    if safety["all_above_5uL"]:
        lines.append("1. All active liquid transfers meet the >= 5.0 µL minimum volume threshold for volumetric accuracy.")
    else:
        issues = []
        if safety["sub5_vials"]:
            issues.append(f"sub-5.0 µL transfer(s) on {', '.join(safety['sub5_vials'])}")
        if safety["infeasible_vials"]:
            issues.append(f"infeasible stock balance on {', '.join(safety['infeasible_vials'])}")
        lines.append(f"1. WARNING: Pipetting threshold violation detected ({'; '.join(issues)}). Verify stocks/dilution before running.")

    if safety["viscosity_throttled"]:
        lines.append("2. Viscous electrolyte aspiration throttling (< 50 µL/s) is active on this schedule.")
    else:
        lines.append(
            f"2. Standard aspiration/dispense flow rates ({_fmt_num(schedule.default_aspiration_rate_ul_s, '.1f')} / "
            f"{_fmt_num(schedule.default_dispense_rate_ul_s, '.1f')} µL/s) configured."
        )
    lines.append("3. Water diluent is calculated automatically to maintain total volume continuity across feasible vials.")

    if safety["all_warnings"]:
        lines.append("-" * 100)
        lines.append("ACTIVE WARNINGS & ALERTS:")
        for idx_w, w_msg in enumerate(safety["all_warnings"], 1):
            lines.append(f"  [{idx_w}] {w_msg}")

    lines.append("=" * 100)
    return "\n".join(lines)


def generate_doe_plan_xlsx(plan: DoEPlan) -> bytes:
    """Generate Excel .xlsx workbook for Electrolyte Formulation DoE Plan."""
    has_temp = any(getattr(f, "temperature_C", None) is not None for f in plan.formulations)
    matrix_headers = ["Sample ID", "Additive Conc (mM)", "Salt Conc (M)"]
    if has_temp:
        matrix_headers.append("Temperature (°C)")
    matrix_headers.append("Sampling Point Type")
    matrix_rows = [matrix_headers]
    for f in plan.formulations:
        row = [f.sample_id, _round_or_na(f.additive_conc_mM, 2), _round_or_na(f.salt_conc_M, 2)]
        if has_temp:
            row.append(_round_or_na(getattr(f, "temperature_C", None), 1))
        row.append(f.point_type)
        matrix_rows.append(row)

    anchor = plan.anchor
    ceil_str = _fmt_num(anchor.solubility_ceiling_mM, ".1f", " mM")
    param_headers = ["Design Parameter", "Configured Value"]
    param_rows = [
        param_headers,
        ["Plan Identifier", plan.plan_id],
        ["Sampling Method", plan.method.upper()],
        ["Created At", str(getattr(plan, "created_at", None) or "N/A")],
        ["Additive Name", anchor.additive_name],
        ["Target Salt System", anchor.target_electrolyte_salt],
        ["Literature Baseline", f"{_fmt_num(anchor.published_concentration, '.1f')} {anchor.published_unit} in {anchor.parent_salt}"],
        ["Concentration Scaling Factor", _fmt_num(anchor.scaling_factor, ".2f", "x")],
        ["Shifted Reference Center", f"{_fmt_num(anchor.shifted_anchor_conc, '.2f')} {anchor.anchor_unit}"],
        ["Exploration Range [Min, Max]", f"[{_fmt_num(anchor.min_conc, '.1f')}, {_fmt_num(anchor.max_conc, '.1f')}] {anchor.anchor_unit}"],
        ["Delaney ESOL 80% Safety Cap", f"{ceil_str} (Enforced: {anchor.is_capped_by_solubility})"],
        ["Scaling Rationale", anchor.electrolyte_adjustment_rationale],
    ]
    if getattr(anchor, "unit_conversion_warning", None):
        param_rows.append(["Unit Conversion Warning", anchor.unit_conversion_warning])

    return make_multi_sheet_xlsx({
        "Formulation Matrix": matrix_rows,
        "Design Parameters": param_rows,
    })


def generate_doe_plan_docx(plan: DoEPlan) -> bytes:
    """Generate Word .docx document for Electrolyte Formulation DoE Plan."""
    anchor = plan.anchor
    ceil_str = _fmt_num(anchor.solubility_ceiling_mM, ".1f", " mM")
    created = getattr(plan, "created_at", None) or "N/A"

    table_rows = [["Sample ID", "Additive Conc (mM)", "Salt Conc (M)", "Sampling Point Type"]]
    for f in plan.formulations:
        table_rows.append([
            f.sample_id,
            _fmt_num(f.additive_conc_mM, ".2f"),
            _fmt_num(f.salt_conc_M, ".2f"),
            f.point_type,
        ])

    if anchor.solubility_ceiling_mM is not None:
        esol_note = (
            f"The table below lists all planned electrolyte test formulations respecting the "
            f"Delaney ESOL 80% saturation ceiling ({ceil_str}; active capping: {anchor.is_capped_by_solubility}):"
        )
    else:
        esol_note = (
            "Delaney ESOL 80% saturation capping was not applied (additive is outside the ESOL "
            "applicability domain or SMILES is unavailable); verify solubility experimentally:"
        )

    sections: List[Tuple[str, Any]] = [
        ("heading", "1. Design of Experiments (DoE) Overview"),
        ("bullet", f"Plan Identifier: {plan.plan_id}"),
        ("bullet", f"Sampling Strategy: {plan.method.upper()}"),
        ("bullet", f"Additive Candidate: {anchor.additive_name}"),
        ("bullet", f"Target Salt System: {anchor.target_electrolyte_salt}"),
        ("bullet", f"Created Timestamp: {created}"),
        ("heading", "2. Concentration Scaling & Delaney ESOL Physical Limits"),
        ("bullet", f"Literature Baseline: {_fmt_num(anchor.published_concentration, '.1f')} {anchor.published_unit} in {anchor.parent_salt}"),
        ("bullet", f"Concentration Scaling Factor: {_fmt_num(anchor.scaling_factor, '.2f', 'x')}"),
        ("bullet", f"Shifted Reference Concentration: {_fmt_num(anchor.shifted_anchor_conc, '.2f')} {anchor.anchor_unit}"),
        ("bullet", f"Parameter Exploration Range: [{_fmt_num(anchor.min_conc, '.1f')}, {_fmt_num(anchor.max_conc, '.1f')}] {anchor.anchor_unit}"),
        ("bullet", f"Delaney ESOL 80% Safety Ceiling: {ceil_str} (Active Capping: {anchor.is_capped_by_solubility})"),
        ("bullet", f"Mechanistic Scaling Rationale: {anchor.electrolyte_adjustment_rationale}"),
    ]
    if getattr(anchor, "unit_conversion_warning", None):
        sections.append(("bullet", f"Unit Conversion Warning: {anchor.unit_conversion_warning}"))
    sections.extend([
        ("heading", "3. Planned Formulation Coordinates"),
        ("paragraph", esol_note),
        ("table", table_rows),
    ])
    return make_docx("Electrolyte Formulation Design of Experiments (DoE) Plan", sections)


def generate_doe_plan_txt(plan: DoEPlan) -> str:
    """Generate human-readable, editable text report of Formulation DoE Plan."""
    anchor = plan.anchor
    ceil_str = _fmt_num(anchor.solubility_ceiling_mM, ".1f", " mM")
    created = getattr(plan, "created_at", None) or "N/A"
    lines = [
        "=" * 80,
        "ELECTROLYTE FORMULATION DESIGN OF EXPERIMENTS (DoE) PLAN",
        "=" * 80,
        f"Plan ID               : {plan.plan_id}",
        f"Sampling Method       : {plan.method.upper()}",
        f"Created At            : {created}",
        f"Additive Name         : {anchor.additive_name}",
        f"Target Salt           : {anchor.target_electrolyte_salt}",
        "-" * 80,
        "CONCENTRATION SCALING & SAFETY GUARDRAILS:",
        "-" * 80,
        f"Reported Baseline     : {_fmt_num(anchor.published_concentration, '.1f')} {anchor.published_unit} in {anchor.parent_salt}",
        f"Scaling Factor        : {_fmt_num(anchor.scaling_factor, '.2f', 'x')}",
        f"Shifted Reference     : {_fmt_num(anchor.shifted_anchor_conc, '.2f')} {anchor.anchor_unit}",
        f"Exploration Range     : [{_fmt_num(anchor.min_conc, '.1f')}, {_fmt_num(anchor.max_conc, '.1f')}] {anchor.anchor_unit}",
        f"ESOL 80% Safety Cap   : {ceil_str} (Enforced: {anchor.is_capped_by_solubility})",
        f"Scaling Rationale     : {anchor.electrolyte_adjustment_rationale}",
    ]
    if getattr(anchor, "unit_conversion_warning", None):
        lines.append(f"Unit Conv Warning     : {anchor.unit_conversion_warning}")

    lines.extend([
        "-" * 80,
        "PLANNED FORMULATION POINTS (Modify parameters below as needed):",
        "-" * 80,
        f"{'Sample ID':<10} | {'Additive Conc (mM)':<18} | {'Salt Conc (M)':<13} | {'Sampling Point Type':<15}",
        "-" * 80,
    ])
    for f in plan.formulations:
        lines.append(
            f"{f.sample_id:<10} | {_fmt_num(f.additive_conc_mM, '.2f'):<18} | "
            f"{_fmt_num(f.salt_conc_M, '.2f'):<13} | {f.point_type:<15}"
        )

    if anchor.solubility_ceiling_mM is not None:
        esol_txt_note = (
            f"1. Proposed formulation concentrations respect the Delaney ESOL 80% saturation cap "
            f"({ceil_str}; active capping: {anchor.is_capped_by_solubility})."
        )
    else:
        esol_txt_note = (
            "1. Delaney ESOL 80% saturation cap was not applied (outside ESOL applicability domain "
            "or SMILES unavailable); verify solubility experimentally."
        )

    lines.extend([
        "-" * 80,
        "NOTES:",
        esol_txt_note,
        "2. Modify concentration targets above as required for manual benchtop testing or custom robot workflows.",
        "=" * 80,
    ])
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# BO Dossier Trace Extraction Helpers
# -----------------------------------------------------------------------------

def _has_bo_trace(campaign: CampaignResult) -> bool:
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


def _extract_bo_trace_data(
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
    hist_by_round: Dict[int, Dict[str, Any]] = {}
    for h in campaign.history or []:
        if isinstance(h, dict) and h.get("iteration_round") is not None:
            hist_by_round[int(h["iteration_round"])] = h

    c_meta = getattr(campaign, "metadata", None) or {}
    default_seed = c_meta.get("oracle_seed") if isinstance(c_meta, dict) else None

    round_headers = [
        "Round",
        "Method",
        "Surrogate / Kernel",
        "Acquisition Policy",
        "Acquisition Function",
        "Batch Size (q)",
        "Seed",
        "Cold Start",
        "Viable / Failed / Censored",
        "Viability Classifier",
        "Tobit-EM Iters",
        "GP Lengthscales",
        "Pareto Hypervolume",
        "Best Viable Score",
        "Solve Time (ms)",
    ]
    round_rows: List[List[Any]] = [round_headers]

    calib_headers = [
        "Round",
        "Sample ID",
        "Additive (mM)",
        "Salt (M)",
        "Acquisition Value",
        "P(viable)",
        "Predicted Lifespan μ ± σ (h)",
        "Observed Lifespan (h)",
        "Predicted Overpotential μ ± σ (mV)",
        "Observed Overpotential (mV)",
        "Observed Status",
        "Failure Mode",
        "Is Viable",
        "Is Censored",
        "Censor Bound (h)",
        "Data Origin",
    ]
    calib_rows: List[List[Any]] = [calib_headers]

    bo_strategies_seen: List[str] = []
    bo_acqs_seen: List[str] = []
    matched_sample_ids: set[str] = set()

    for p in plans:
        r_idx = int(getattr(p, "iteration_round", 0))
        p_meta = getattr(p, "metadata", None) or {}
        raw_diag = p_meta.get("bo_diagnostics") if isinstance(p_meta, dict) else None
        diag = raw_diag.model_dump() if hasattr(raw_diag, "model_dump") else (raw_diag if isinstance(raw_diag, dict) else None)
        h_rec = hist_by_round.get(r_idx, {})
        seed_val = p_meta.get("seed", default_seed) if isinstance(p_meta, dict) else default_seed

        if diag:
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
            ls_parts = []
            for ok, lv in ls_map.items():
                if isinstance(lv, list):
                    ls_parts.append(f"{ok}:[{', '.join(_fmt_num(x, '.2f') for x in lv)}]")
            ls_str = "; ".join(ls_parts) if ls_parts else "N/A"

            v_n = diag.get("n_observations_viable", 0)
            f_n = diag.get("n_observations_failed", 0)
            c_n = diag.get("n_observations_censored", 0)
            hv_val = h_rec.get("pareto_hypervolume", diag.get("pareto_hypervolume"))
            best_sc = h_rec.get("best_score", diag.get("best_viable_score"))

            round_rows.append([
                r_idx,
                str(p.method).upper(),
                kernel_name,
                strat,
                acq_fn,
                len(p.formulations),
                seed_val if seed_val is not None else "N/A",
                "Yes" if diag.get("is_cold_start") else "No",
                f"{v_n} / {f_n} / {c_n}",
                "Active" if diag.get("viability_classifier_active") else "Inactive",
                int(diag.get("tobit_em_iterations", 0)),
                ls_str,
                _round_or_na(hv_val, 4),
                _round_or_na(best_sc, 3),
                _round_or_na(diag.get("solve_time_ms"), 2),
            ])

            for cand in diag.get("candidates") or []:
                cd = cand.model_dump() if hasattr(cand, "model_dump") else (cand if isinstance(cand, dict) else {})
                sid = str(cd.get("sample_id") or "")
                matched_sample_ids.add(sid)
                obs = obs_by_sample.get(sid)
                pm = cd.get("predicted_means") or {}
                ps = cd.get("predicted_stds") or {}

                def _fmt_pred(keys: Sequence[str]) -> str:
                    for k in keys:
                        if k in pm:
                            m_v = pm.get(k)
                            s_v = ps.get(k)
                            if _is_finite_number(m_v) and _is_finite_number(s_v):
                                return f"{float(m_v):.2f} ± {float(s_v):.2f}"
                            return _fmt_num(m_v, ".2f")
                    return "N/A"

                pred_life = _fmt_pred(["active_lifespan_hours", "average_ce_percent", "capacity_retention_percent"])
                pred_op = _fmt_pred(["mean_overpotential_mv", "mean_nucleation_overpotential_mv", "charge_transfer_resistance_rct_ohm"])

                if obs is not None:
                    obs_life = _round_or_na(obs.objectives.get("active_lifespan_hours"), 2)
                    obs_op = _round_or_na(obs.objectives.get("mean_overpotential_mv"), 2)
                    obs_status = obs.status
                    obs_fm = _format_failure_mode(obs.failure_mode)
                    obs_viable = "Yes" if obs.is_viable else "No"
                    obs_cens = "Yes" if obs.is_censored else "No"
                    obs_cb = _round_or_na(obs.censor_bound_hours, 2)
                    obs_orig = obs.data_origin
                else:
                    obs_life = "Pending"
                    obs_op = "Pending"
                    obs_status = "pending_cycling"
                    obs_fm = "None"
                    obs_viable = "Pending"
                    obs_cens = "No"
                    obs_cb = "N/A"
                    obs_orig = "pending"

                calib_rows.append([
                    r_idx,
                    sid or "N/A",
                    _round_or_na(cd.get("additive_conc_mM"), 2),
                    _round_or_na(cd.get("salt_conc_M"), 2),
                    _round_or_na(cd.get("acquisition_value"), 4),
                    _round_or_na(cd.get("viability_probability"), 3),
                    pred_life,
                    obs_life,
                    pred_op,
                    obs_op,
                    obs_status,
                    obs_fm,
                    obs_viable,
                    obs_cens,
                    obs_cb,
                    obs_orig,
                ])
        else:
            # Initial DoE / non-BO round summary
            r_obs = [o for o in obs_list if o.iteration_round == r_idx and o.status != "pending_cycling"]
            v_n = sum(1 for o in r_obs if o.is_viable)
            f_n = sum(1 for o in r_obs if not o.is_viable)
            c_n = sum(1 for o in r_obs if o.is_censored)
            round_rows.append([
                r_idx,
                str(p.method).upper(),
                "N/A (Initial DoE)",
                "space_filling",
                str(p.method).lower(),
                len(p.formulations),
                seed_val if seed_val is not None else "N/A",
                "Yes",
                f"{v_n} / {f_n} / {c_n}",
                "Inactive",
                0,
                "N/A",
                _round_or_na(h_rec.get("pareto_hypervolume"), 4),
                _round_or_na(h_rec.get("best_score"), 3),
                "N/A",
            ])

    # Include Round 0 / non-predicted observations so every evaluated cell has censoring/viability auditability
    for o in obs_list:
        if o.sample_id in matched_sample_ids:
            continue
        calib_rows.append([
            o.iteration_round,
            o.sample_id,
            _round_or_na(o.additive_conc_mM, 2),
            _round_or_na(o.salt_conc_M, 2),
            "N/A",
            "N/A",
            "N/A (Initial DoE)",
            _round_or_na(o.objectives.get("active_lifespan_hours"), 2),
            "N/A (Initial DoE)",
            _round_or_na(o.objectives.get("mean_overpotential_mv"), 2),
            o.status,
            _format_failure_mode(o.failure_mode),
            "Yes" if o.is_viable else "No",
            "Yes" if o.is_censored else "No",
            _round_or_na(o.censor_bound_hours, 2),
            o.data_origin,
        ])

    # Build accurate campaign optimization strategy label (never hardcoded "Active Learning / BO")
    r0_method = str(plans[0].method).upper() if plans else "DOE"
    if bo_acqs_seen:
        strat_str = ", ".join(bo_strategies_seen)
        acq_str = ", ".join(bo_acqs_seen)
        strategy_label = f"{r0_method} -> Bayesian Optimization ({acq_str}; policy={strat_str})"
    else:
        strategy_label = str(getattr(campaign.formulation_plan, "method", r0_method) or r0_method).upper()

    return round_rows, calib_rows, strategy_label


# -----------------------------------------------------------------------------
# Campaign Dossier Exporters (.xlsx, .docx, .txt)
# -----------------------------------------------------------------------------

def _extract_cell_summary_columns(c: FormulatedCellResult) -> Tuple[Any, Any, str]:
    """None-safe extraction of `(active_lifespan_or_cycles, overpot_or_retention, failure_mode)`."""
    act_h: Any = "N/A"
    overpot: Any = "N/A"
    fail_mode = "None"
    rep = c.analysis_report
    if rep is None:
        meta = getattr(c, "metadata", None) or {}
        if isinstance(meta, dict):
            objs = meta.get("objectives") if isinstance(meta.get("objectives"), dict) else {}
            if "active_lifespan_hours" in objs or "mean_overpotential_mv" in objs:
                act_h = _round_or_na(objs.get("active_lifespan_hours"), 1)
                overpot = _round_or_na(objs.get("mean_overpotential_mv"), 1)
            elif "average_ce_percent" in objs or "mean_nucleation_overpotential_mv" in objs:
                act_h = _fmt_num(objs.get("average_ce_percent"), ".1f", "% CE")
                overpot = _round_or_na(objs.get("mean_nucleation_overpotential_mv"), 1)
            elif "capacity_retention_percent" in objs:
                act_h = _fmt_num(objs.get("capacity_retention_percent"), ".1f", "% ret")
                overpot = _fmt_num(objs.get("average_energy_efficiency_percent"), ".1f", "% EE")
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
                act_h = _fmt_num(rs_v, ".2f", " Ω Rs")
                overpot = _fmt_num(rct_v, ".2f", " Ω Rct")
            elif "electrochemical_stability_window_v" in objs:
                act_h = _fmt_num(objs.get("electrochemical_stability_window_v"), ".2f", " V ESW")
                overpot = _fmt_num(objs.get("corrosion_current_jcorr_ma_cm2"), ".4f", " mA/cm²")
            elif "peak_separation_delta_ep_mv" in objs or "nucleation_overpotential_mv" in objs:
                act_h = _fmt_num(objs.get("peak_separation_delta_ep_mv"), ".1f", " mV ΔEp")
                overpot = _fmt_num(objs.get("nucleation_overpotential_mv"), ".1f", " mV η_nuc")
            if meta.get("failure_mode"):
                fail_mode = _format_failure_mode(meta.get("failure_mode"))
        return act_h, overpot, fail_mode

    if rep.symmetric_cell is not None:
        symm = rep.symmetric_cell
        raw_h = _resolve_active_symmetric_metric(symm, "active_lifespan_hours", "total_lifespan_hours")
        raw_op = _resolve_active_symmetric_metric(symm, "mean_overpotential_mv", "mean_overpotential_mv")
        act_h = _round_or_na(raw_h, 1)
        overpot = _round_or_na(raw_op, 1)
        tts = symm.total_test_summary
        fm_raw = (tts.get("failure_mode") if tts is not None and tts.get("failure_mode") else None) or symm.failure_mode
        fail_mode = _format_failure_mode(fm_raw)
    elif rep.asymmetric_cell is not None:
        asym = rep.asymmetric_cell
        act_h = f"{asym.total_cycles} cycles"
        overpot = _round_or_na(asym.mean_nucleation_overpotential_mv, 1)
        fail_mode = "Anomalous CE" if getattr(asym, "anomalous_ce_detected", False) else "None"
    elif rep.full_cell is not None:
        fc = rep.full_cell
        act_h = f"{fc.total_cycles} cycles"
        overpot = _fmt_num(fc.capacity_retention_percent, ".1f", "% ret")
        fail_mode = "Anomalous CE" if getattr(fc, "anomalous_ce_detected", False) else "None"
    elif rep.eis is not None:
        act_h = _fmt_num(rep.eis.solution_resistance_rs_ohm, ".2f", " Ω Rs")
        overpot = _fmt_num(rep.eis.charge_transfer_resistance_rct_ohm, ".2f", " Ω Rct")
        fail_mode = "None"
    elif rep.lsv is not None:
        act_h = _fmt_num(rep.lsv.electrochemical_stability_window_v, ".2f", " V ESW")
        overpot = _fmt_num(rep.lsv.corrosion_current_jcorr_ma_cm2, ".4f", " mA/cm²")
        fail_mode = "None"
    elif rep.cv is not None:
        act_h = _fmt_num(rep.cv.peak_separation_delta_ep_mv, ".1f", " mV ΔEp")
        overpot = _fmt_num(rep.cv.nucleation_overpotential_mv, ".1f", " mV η_nuc")
        fail_mode = "None"
    elif rep.summary_metrics:
        act_h = _round_or_na(rep.summary_metrics.get("active_lifespan_hours"), 1)
        overpot = _round_or_na(rep.summary_metrics.get("mean_overpotential_mv"), 1)
        fail_mode = _format_failure_mode(rep.summary_metrics.get("failure_mode"))

    return act_h, overpot, fail_mode


def generate_campaign_summary_xlsx(
    campaign: CampaignResult,
    include_bo_trace: Optional[bool] = None,
) -> bytes:
    """
    Generate publication-grade multi-sheet Microsoft Excel master dossier summarizing
    the end-to-end closed-loop materials acceleration campaign.
    Worksheets:
      1. 1_Executive_Overview
      2. 2_Literature_Baseline
      3. 3_Robotic_Dispensing
      4. 4_Evaluated_Cells
      5. 5_Diagnostic_Summary
      6. BO_Trace (included automatically whenever BO diagnostics/trace are present, or when include_bo_trace=True)
    """
    show_bo_trace = _has_bo_trace(campaign) if include_bo_trace is None else bool(include_bo_trace)
    bo_round_rows, bo_calib_rows, strategy_label = _extract_bo_trace_data(campaign)

    best = campaign.best_candidate
    best_id = best.sample_id if best else "N/A"
    best_score = _round_or_na(best.performance_score, 3) if best else "N/A"
    best_conc = _fmt_num(best.additive_conc_mM, ".1f", " mM") if best else "N/A"
    best_salt = _fmt_num(best.salt_conc_M, ".2f", " M") if best else "N/A"

    obs_by_sample: Dict[str, OptimizationObservation] = {
        o.sample_id: o for o in (getattr(campaign, "observations", None) or [])
    }

    # Sheet 1: 1_Executive_Overview
    overview_headers = ["Executive Audit Metric", "Recorded Value", "Unit / Scope", "Description"]
    overview_rows = [
        overview_headers,
        ["Campaign Identifier", campaign.campaign_id, "String", "Unique autonomous campaign tracking code"],
        ["Target Electrolyte Salt", campaign.target_salt, "Salt Chemistry", "Host deployment electrolyte salt"],
        ["Tested Additive Candidate", campaign.formulation_plan.additive_name, "Molecule", "Target functional additive evaluated"],
        ["Champion Sample ID", best_id, "Sample", "Top-performing formulation discovered"],
        ["Champion Formulation", f"{best_conc} in {best_salt} {campaign.target_salt}", "Composition", "Optimal concentration balance"],
        ["Champion Performance Score", best_score, "Score", "Multi-objective composite merit score"],
        ["Total Optimization Iterations", campaign.total_iterations, "Rounds", "Number of closed-loop active learning rounds"],
        ["Total Formulations Evaluated", len(campaign.cell_results), "Formulations", "Total individual cell formulations synthesized & tested"],
        ["Pareto-Optimal Candidates", len(campaign.pareto_optimal_candidates), "Candidates", "Non-dominated candidates on the trade-off frontier"],
        ["Optimization Strategy", strategy_label, "Algorithm", "Sampling and Bayesian optimization policy"],
        ["Robotic Labware Format", campaign.dispensing_schedule.rack_format, "Labware", "Opentrons OT-2 vial rack configuration"],
        ["OT-2 Deck Slot", campaign.dispensing_schedule.ot2_deck_slot, "Slot Index", "Physical deck position on Opentrons OT-2"],
        ["Campaign Created Timestamp", campaign.created_at or "N/A", "ISO Timestamp", "Execution and archiving timestamp"],
    ]

    # Sheet 2: 2_Literature_Baseline
    anchor = campaign.formulation_plan.anchor
    ceil_val = _round_or_na(anchor.solubility_ceiling_mM, 2)
    lim_val = _round_or_na(anchor.solubility_limit_mM, 2)
    if anchor.solubility_ceiling_mM is None:
        cap_status = "Not Applied (Outside ESOL Domain / No SMILES)"
    elif anchor.is_capped_by_solubility:
        cap_status = "Active (Enforced 80% Saturation Ceiling)"
    else:
        cap_status = "Safe Margin (Below Saturation)"

    lit_headers = ["Literature / Physicochemical Metric", "Value", "Unit", "Physical Scaling Rationale & Mechanism"]
    lit_rows = [
        lit_headers,
        ["Mined Candidate Molecule Name", campaign.formulation_plan.additive_name, "", "Functional additive extracted from peer-reviewed literature/patent corpus"],
        ["Literature Baseline Parent Salt", anchor.parent_salt, "", "Reference electrolyte salt system reported in source publication"],
        ["Published Literature Concentration", _round_or_na(anchor.published_concentration, 2), anchor.published_unit, "Original reported additive dosing concentration"],
        ["Target Electrolyte Salt Chemistry", campaign.target_salt, "", "Deployment host electrolyte salt for autonomous testing"],
        ["Concentration Scaling Factor", _round_or_na(anchor.scaling_factor, 3), "x", "Thermodynamic scaling factor aligning solvation coordination numbers"],
        ["Shifted Reference Concentration", _round_or_na(anchor.shifted_anchor_conc, 2), anchor.anchor_unit, "Concentration shifted for target salt prior to DoE bounding"],
        ["DoE Exploration Min Concentration", _round_or_na(anchor.min_conc, 2), "mM", "Lower boundary of parameter exploration space"],
        ["DoE Exploration Max Concentration", _round_or_na(anchor.max_conc, 2), "mM", "Upper boundary of parameter exploration space"],
        ["Delaney ESOL Estimated Solubility", lim_val, "mM", "Thermodynamic saturation solubility limit estimated via Delaney ESOL model"],
        ["Delaney ESOL 80% Saturation Ceiling", ceil_val, "mM", "Enforced safety boundary preventing salt precipitation in robotic channels"],
        ["Delaney ESOL Capping Status", cap_status, "Status", "Guardrail enforcement state for autonomous robotic safety"],
        ["Physical Scaling Rationale", anchor.electrolyte_adjustment_rationale, "", "Mechanistic rationale for concentration shifting and solvation adjustment"],
        ["Identified Functional Groups", ", ".join(anchor.functional_groups) if anchor.functional_groups else "None detected", "", "Molecular motifs responsible for interphase regulation and desolvation"],
    ]
    if getattr(anchor, "unit_conversion_warning", None):
        lit_rows.append(["Unit Conversion Warning", anchor.unit_conversion_warning, "Alert", "Original reported unit could not be converted to molar concentration"])

    # Sheet 3: 3_Robotic_Dispensing
    disp_headers = [
        "Vial ID",
        "Sample ID",
        "Deck Slot",
        "Rack Format",
        "Row",
        "Column",
        "Target Total Vol (µL)",
        "Additive Stock (µL)",
        "Salt Stock (µL)",
        "Water Diluent (µL)",
        "Additive Conc (mM)",
        "Salt Conc (M)",
        "Aspiration Rate (µL/s)",
        "Dispense Rate (µL/s)",
        "Feasible",
        "Warnings / Status",
    ]
    disp_rows = [disp_headers]
    for v in campaign.dispensing_schedule.vials:
        disp_rows.append([
            v.vial_id,
            getattr(v, "sample_id", None) or v.vial_id,
            getattr(v, "slot", campaign.dispensing_schedule.ot2_deck_slot),
            campaign.dispensing_schedule.rack_format,
            v.row,
            v.col,
            _round_or_na(v.target_volume_uL, 1),
            _round_or_na(v.additive_stock_uL, 1),
            _round_or_na(v.salt_stock_uL, 1),
            _round_or_na(v.water_uL, 1),
            _round_or_na(v.additive_conc_mM, 2),
            _round_or_na(v.salt_conc_M, 2),
            _round_or_na(getattr(v, "aspiration_rate_ul_s", campaign.dispensing_schedule.default_aspiration_rate_ul_s), 1),
            _round_or_na(getattr(v, "dispense_rate_ul_s", campaign.dispensing_schedule.default_dispense_rate_ul_s), 1),
            "Yes" if getattr(v, "is_feasible", True) else "No",
            "; ".join(v.warnings) if v.warnings else ("Ready" if getattr(v, "is_feasible", True) else "Infeasible"),
        ])

    # Sheet 4: 4_Evaluated_Cells
    eval_headers = [
        "Sample ID",
        "Vial ID",
        "Round",
        "Additive Conc (mM)",
        "Salt Conc (M)",
        "Active Lifespan (h)",
        "Mean Overpotential (mV)",
        "Failure Mode",
        "Score",
        "Pareto Optimal",
        "Is Viable",
        "Is Censored",
        "Data Origin",
    ]
    eval_rows = [eval_headers]
    for c in campaign.cell_results:
        act_h, overpot, fail_mode = _extract_cell_summary_columns(c)
        obs = obs_by_sample.get(c.sample_id)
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
            _round_or_na(c.additive_conc_mM, 2),
            _round_or_na(c.salt_conc_M, 2),
            act_h,
            overpot,
            fail_mode,
            _round_or_na(c.performance_score, 3),
            "Yes" if c.is_pareto_optimal else "No",
            is_viable_str,
            is_cens_str,
            data_origin,
        ])

    # Sheet 5: 5_Diagnostic_Summary
    diag_headers = ["Diagnostic Metric", "Measured Value", "Unit", "Physical Meaning & Interpretation"]
    diag_rows = [diag_headers]

    if best:
        diag_rows.extend([
            ["Champion Sample Identifier", best.sample_id, "", "Designated top-performing electrolyte formulation"],
            ["Robotic Vial Allocation", best.vial_id, "", "Assigned Opentrons OT-2 rack position"],
            ["Additive Dosing Concentration", _round_or_na(best.additive_conc_mM, 2), "mM", f"Optimized {campaign.formulation_plan.additive_name} concentration"],
            ["Target Salt Molarity", _round_or_na(best.salt_conc_M, 2), "M", f"Optimized concentration of {campaign.target_salt}"],
            ["Optimization Composite Score", _round_or_na(best.performance_score, 3), "Score", "Pareto-weighted multi-objective merit score"],
            [
                "Pareto Frontier Status",
                "Optimal (Non-dominated)" if best.is_pareto_optimal else "Sub-optimal",
                "Status",
                "Non-dominated trade-off balance on Pareto frontier" if best.is_pareto_optimal else "Not marked Pareto non-dominated",
            ],
        ])

        if best.analysis_report:
            rep = best.analysis_report
            tech_str = rep.technique.value if hasattr(rep.technique, "value") else str(rep.technique)
            diag_rows.extend([
                ["Electrochemical Technique", tech_str, "", "Diagnostic testing protocol executed on champion candidate"],
                ["Electrode Active Area", _round_or_na(rep.geometry.area_cm2, 4), "cm²", "Working electrode geometric active area"],
                ["Anode Material", rep.geometry.anode_material or "Zn foil", "", "Negative working electrode substrate"],
                ["Cathode Material", rep.geometry.cathode_material or "Zn foil / Counter", "", "Positive or counter electrode substrate"],
                ["Data Source File", rep.file_source or "Autonomous Ingestion", "", "Raw data origin and ingestion source"],
            ])

            if rep.symmetric_cell:
                symm = rep.symmetric_cell
                tts = symm.total_test_summary
                act_hours = _resolve_active_symmetric_metric(symm, "active_lifespan_hours", "total_lifespan_hours")
                mean_op = _resolve_active_symmetric_metric(symm, "mean_overpotential_mv", "mean_overpotential_mv")
                mean_hyst = _resolve_active_symmetric_metric(symm, "mean_hysteresis_mv", "mean_hysteresis_mv")
                act_cyc = _resolve_active_symmetric_metric(symm, "active_cycles", "total_cycles")
                fm_raw = (tts.get("failure_mode") if tts is not None and tts.get("failure_mode") else None) or symm.failure_mode
                f_mode = _format_failure_mode(fm_raw)
                f_time = (tts.get("failure_time_hours") if tts is not None and tts.get("failure_time_hours") is not None else symm.failure_time_hours)
                short_sc = (tts.get("short_circuit_detected") if tts is not None and tts.get("short_circuit_detected") is not None else symm.short_circuit_detected)
                soft_sc = symm.soft_short_detected

                diag_rows.extend([
                    ["Active Cycling Lifespan", _round_or_na(act_hours, 2), "h", "Stable plating/stripping duration before catastrophic failure"],
                    ["Mean Cycling Overpotential", _round_or_na(mean_op, 2), "mV", "Average kinetic polarization during active cycling"],
                    ["Mean Voltage Hysteresis", _round_or_na(mean_hyst, 2), "mV", "Average voltage difference between plating and stripping plateau"],
                    ["Total Cycles Evaluated", symm.total_cycles if symm.total_cycles is not None else (act_cyc if act_cyc is not None else 0), "cycles", "Total completed plating/stripping cycles"],
                    ["Diagnosed Failure Mode", f_mode, "", "Dominant electrochemical degradation mechanism"],
                    ["Hard Short-Circuit Detected", "Yes" if short_sc else "No", "", "Dendritic micro-short penetrating the separator"],
                    ["Soft Short-Circuit Detected", "Yes" if soft_sc else "No", "", "Localized transient dendritic contact or micro-shorts"],
                    ["Time to Failure", _round_or_na(f_time, 2), "h", "Time elapsed when cell polarization or impedance runaway occurred"],
                ])

            if rep.asymmetric_cell:
                asym = rep.asymmetric_cell
                diag_rows.extend([
                    ["Average Coulombic Efficiency", _round_or_na(asym.average_ce_percent, 2), "%", "Average Zn plating/stripping reversibility across all cycles"],
                    ["Final Cycle Coulombic Efficiency", _round_or_na(asym.final_ce_percent, 2), "%", "End-of-test reversibility indicating interphase stability"],
                    ["Cumulative Capacity Stripped", _round_or_na(asym.cumulative_capacity_mah_cm2, 2), "mAh/cm²", "Total charge passed before cell cutoff"],
                    ["Mean Nucleation Overpotential", _round_or_na(asym.mean_nucleation_overpotential_mv, 2), "mV", "Thermodynamic energy barrier to initial Zn seed formation"],
                    ["Total Cycles Completed", asym.total_cycles, "cycles", "Reversibility cycling count"],
                ])

            if rep.full_cell:
                fc = rep.full_cell
                cap_unit = getattr(fc, "capacity_unit", None) or "mAh/g"
                ee_val = (
                    fc.average_energy_efficiency_percent
                    if fc.average_energy_efficiency_percent is not None
                    else fc.energy_efficiency_percent
                )
                diag_rows.extend([
                    ["Initial Discharge Capacity", _round_or_na(fc.initial_discharge_capacity_mah_g, 2), cap_unit, "Cathode-specific capacity in cycle 1"],
                    ["Final Discharge Capacity", _round_or_na(fc.final_discharge_capacity_mah_g, 2), cap_unit, "Cathode-specific capacity at final cycle"],
                    ["Capacity Retention", _round_or_na(fc.capacity_retention_percent, 2), "%", "Ratio of final to initial discharge capacity"],
                    ["Average Coulombic Efficiency", _round_or_na(fc.average_coulombic_efficiency_percent, 2), "%", "Mean charge-discharge coulombic reversibility"],
                    ["Average Energy Efficiency", _round_or_na(ee_val, 2), "%", "Round-trip energetic efficiency"],
                    ["Total Full Cell Cycles", fc.total_cycles, "cycles", "Full coin cell cycling lifespan"],
                ])

            if rep.cv:
                cv = rep.cv
                diag_rows.extend([
                    ["Anodic Peak Potential (Epa)", _round_or_na(cv.anodic_peak_potential_epa_v, 4), "V", "Stripping peak potential"],
                    ["Cathodic Peak Potential (Epc)", _round_or_na(cv.cathodic_peak_potential_epc_v, 4), "V", "Plating peak potential"],
                    ["Peak Potential Separation (ΔEp)", _round_or_na(cv.peak_separation_delta_ep_mv, 2), "mV", "Electrode kinetic reversibility index"],
                    ["Anodic Peak Current (Ipa)", _round_or_na(cv.anodic_peak_current_ipa_ma, 3), "mA", "Peak stripping current"],
                    ["Cathodic Peak Current (Ipc)", _round_or_na(cv.cathodic_peak_current_ipc_ma, 3), "mA", "Peak plating current"],
                    ["Current Ratio (Ipa/Ipc)", _round_or_na(cv.current_ratio_ipa_ipc, 3), "", "Stripping-to-plating current ratio"],
                    ["Plating Onset Potential", _round_or_na(cv.plating_onset_potential_v, 4), "V", "Onset of cathodic Zn reduction"],
                    ["Nucleation Overpotential", _round_or_na(cv.nucleation_overpotential_mv, 2), "mV", "Zn electrocrystallization nucleation barrier"],
                ])

            if rep.lsv:
                lsv = rep.lsv
                diag_rows.extend([
                    ["HER Onset Potential", _round_or_na(lsv.her_onset_potential_v, 4), "V", "Potential at which parasitic hydrogen evolution initiates"],
                    ["Corrosion Potential (Ecorr)", _round_or_na(lsv.corrosion_potential_ecorr_v, 4), "V", "Open-circuit resting thermodynamic corrosion potential"],
                    ["Corrosion Current Density (Jcorr)", _round_or_na(lsv.corrosion_current_jcorr_ma_cm2, 5), "mA/cm²", "Tafel-extrapolated spontaneous corrosion rate"],
                    ["Cathodic Tafel Slope", _round_or_na(lsv.tafel_slope_cathodic_mv_per_dec, 2), "mV/dec", "Hydrogen evolution reaction kinetic barrier"],
                    ["Anodic Tafel Slope", _round_or_na(lsv.tafel_slope_anodic_mv_per_dec, 2), "mV/dec", "Zinc dissolution reaction kinetic barrier"],
                    ["Electrochemical Stability Window", _round_or_na(lsv.electrochemical_stability_window_v, 3), "V", "Operating voltage range before electrolyte breakdown"],
                ])

            if rep.eis:
                eis = rep.eis
                diag_rows.extend([
                    ["Solution Resistance (Rs)", _round_or_na(eis.solution_resistance_rs_ohm, 3), "Ω", "Ohmic electrolyte and hardware bulk resistance"],
                    ["Charge Transfer Resistance (Rct)", _round_or_na(eis.charge_transfer_resistance_rct_ohm, 3), "Ω", "Interfacial electrochemical charge transfer resistance"],
                    ["Characteristic Frequency (f0)", _round_or_na(eis.characteristic_frequency_hz, 2), "Hz", "Apex relaxation frequency of high-frequency semicircle"],
                    ["Equivalent Circuit Model", eis.equivalent_circuit or "R(RQ)", "", "Fitted Randles equivalent electrical circuit"],
                ])
    else:
        diag_rows.append(["Status", "No champion cell analyzed in this campaign run", "", "Diagnostic data pending"])

    sheets: Dict[str, List[List[Any]]] = {
        "1_Executive_Overview": overview_rows,
        "2_Literature_Baseline": lit_rows,
        "3_Robotic_Dispensing": disp_rows,
        "4_Evaluated_Cells": eval_rows,
        "5_Diagnostic_Summary": diag_rows,
    }

    if show_bo_trace:
        # Combine round-level BO provenance + per-candidate calibration audit on BO_Trace sheet
        bo_sheet_rows: List[List[Any]] = []
        bo_sheet_rows.extend(bo_round_rows)
        bo_sheet_rows.append([])
        bo_sheet_rows.append(["PER-CANDIDATE SURROGATE CALIBRATION & CENSORING AUDIT"])
        bo_sheet_rows.extend(bo_calib_rows)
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
    show_bo_trace = _has_bo_trace(campaign) if include_bo_trace is None else bool(include_bo_trace)
    bo_round_rows, bo_calib_rows, strategy_label = _extract_bo_trace_data(campaign)

    best = campaign.best_candidate
    best_id = best.sample_id if best else "N/A"
    best_score = _fmt_num(best.performance_score, ".3f") if best else "N/A"
    best_conc = _fmt_num(best.additive_conc_mM, ".1f", " mM") if best else "N/A"
    best_salt = _fmt_num(best.salt_conc_M, ".2f", " M") if best else "N/A"
    anchor = campaign.formulation_plan.anchor
    ceil_str = _fmt_num(anchor.solubility_ceiling_mM, ".1f", " mM")
    if anchor.solubility_ceiling_mM is None:
        cap_status = "Not Applied (Outside ESOL Domain)"
    elif anchor.is_capped_by_solubility:
        cap_status = "Enforced 80% Saturation Ceiling"
    else:
        cap_status = "Safe Margin (Sub-saturation)"

    # Table 1: Campaign Milestones
    milestone_table = [
        ["Milestone Parameter", "Experimental Value / Configuration"],
        ["Campaign Identifier", str(campaign.campaign_id)],
        ["Target Electrolyte Salt Chemistry", str(campaign.target_salt)],
        ["Tested Functional Additive", str(campaign.formulation_plan.additive_name)],
        ["Optimization Strategy", strategy_label],
        ["Total Formulations Screened", str(len(campaign.cell_results))],
        ["Optimization Rounds Executed", str(campaign.total_iterations)],
        ["Pareto-Optimal Formulations", str(len(campaign.pareto_optimal_candidates))],
        ["Champion Sample Identifier", str(best_id)],
        ["Champion Formulation Composition", f"{best_conc} additive in {best_salt} {campaign.target_salt}"],
        ["Champion Performance Merit Score", str(best_score)],
        ["Dossier Generation Date", str(campaign.created_at or "N/A")],
    ]

    # Table 2: Literature & Physical Scaling Guardrails
    lit_table = [
        ["Physicochemical Parameter", "Literature Anchor", "MAP Scaled Formulation", "Guardrail & Status"],
        ["Host Electrolyte Salt", str(anchor.parent_salt), str(campaign.target_salt), "Host System Transfer"],
        [
            "Additive Baseline Concentration",
            f"{_fmt_num(anchor.published_concentration, '.1f')} {anchor.published_unit}",
            f"{_fmt_num(anchor.shifted_anchor_conc, '.2f')} {anchor.anchor_unit}",
            f"{_fmt_num(anchor.scaling_factor, '.2f')}x Scaling Ratio",
        ],
        [
            "Parameter Exploration Range",
            "Single Data Point",
            f"[{_fmt_num(anchor.min_conc, '.1f')}, {_fmt_num(anchor.max_conc, '.1f')}] {anchor.anchor_unit}",
            "DoE Optimization Bounds",
        ],
        ["Delaney ESOL Solubility Ceiling", "Unreported", ceil_str, cap_status],
        ["Mechanistic Scaling Rationale", "N/A", str(anchor.electrolyte_adjustment_rationale), "Solvation Sheath Coordination"],
    ]

    # Table 3: Opentrons OT-2 Dispensing Table
    disp_safety = _analyze_schedule_safety(campaign.dispensing_schedule)
    dispensing_table = [
        ["Vial ID", "Row/Col", "Deck Slot", "Additive Stock (µL)", "Salt Stock (µL)", "Water (µL)", "Additive (mM)", "Salt (M)", "Warnings"]
    ]
    for v in campaign.dispensing_schedule.vials:
        v_warn = "; ".join(v.warnings) if v.warnings else ("None" if getattr(v, "is_feasible", True) else "Infeasible")
        dispensing_table.append([
            v.vial_id,
            f"{v.row}{v.col}",
            str(getattr(v, "slot", campaign.dispensing_schedule.ot2_deck_slot)),
            _fmt_num(v.additive_stock_uL, ".1f"),
            _fmt_num(v.salt_stock_uL, ".1f"),
            _fmt_num(v.water_uL, ".1f"),
            _fmt_num(v.additive_conc_mM, ".1f"),
            _fmt_num(v.salt_conc_M, ".2f"),
            v_warn,
        ])
    if len(dispensing_table) == 1:
        dispensing_table.append(["None", "-", "-", "0.0", "0.0", "0.0", "0.0", "0.00", "None"])

    # Table 4: Evaluated Formulation Matrix
    form_table = [
        ["Sample ID", "Vial", "Round", "Additive (mM)", "Salt (M)", "Active Life (h)", "Overpot (mV)", "Failure Mode", "Score", "Pareto?"]
    ]
    for c in campaign.cell_results:
        act_h, overpot, fail_mode = _extract_cell_summary_columns(c)
        act_disp = _fmt_num(act_h, ".1f") if _is_finite_number(act_h) else str(act_h)
        op_disp = _fmt_num(overpot, ".1f") if _is_finite_number(overpot) else str(overpot)
        score_val = _fmt_num(c.performance_score, ".2f")
        form_table.append([
            c.sample_id,
            c.vial_id,
            str(getattr(c, "iteration_round", 0)),
            _fmt_num(c.additive_conc_mM, ".1f"),
            _fmt_num(c.salt_conc_M, ".2f"),
            act_disp,
            op_disp,
            fail_mode,
            score_val,
            "Yes" if c.is_pareto_optimal else "No",
        ])
    if len(form_table) == 1:
        form_table.append(["None", "-", "0", "0.0", "0.00", "N/A", "N/A", "None", "N/A", "No"])

    # Table 5: Active Learning Iteration Progression
    hist_table = [["Round", "New Samples", "Total Cumulative Cells", "Champion Sample", "Champion Score"]]
    if campaign.history:
        for h in campaign.history:
            hist_table.append([
                str(h.get("iteration_round", 0)),
                str(h.get("new_samples", 0)),
                str(h.get("total_cells", 0)),
                str(h.get("best_sample_id") or "N/A"),
                _fmt_num(h.get("best_score"), ".2f"),
            ])

    # Table 6: Champion Electrochemical Diagnostics
    diag_table = [["Diagnostic Metric", "Measured Value", "Unit", "Physical Meaning & Interpretation"]]
    if best and best.analysis_report:
        rep = best.analysis_report
        tech_str = rep.technique.value if hasattr(rep.technique, "value") else str(rep.technique)
        diag_table.append(["Electrochemical Technique", tech_str, "", "Diagnostic testing protocol"])
        diag_table.append(["Electrode Active Area", _fmt_num(rep.geometry.area_cm2, ".4f"), "cm²", "Working electrode geometric area"])
        diag_table.append(["Anode Substrate", rep.geometry.anode_material or "Zn foil", "", "Negative working electrode substrate"])

        if rep.symmetric_cell:
            symm = rep.symmetric_cell
            tts = symm.total_test_summary
            act_hours = _resolve_active_symmetric_metric(symm, "active_lifespan_hours", "total_lifespan_hours")
            mean_op = _resolve_active_symmetric_metric(symm, "mean_overpotential_mv", "mean_overpotential_mv")
            mean_hyst = _resolve_active_symmetric_metric(symm, "mean_hysteresis_mv", "mean_hysteresis_mv")
            fm_raw = (tts.get("failure_mode") if tts is not None and tts.get("failure_mode") else None) or symm.failure_mode
            f_mode = _format_failure_mode(fm_raw)
            diag_table.append(["Active Lifespan", _fmt_num(act_hours, ".1f"), "h", "Stable plating/stripping duration before failure"])
            diag_table.append(["Mean Overpotential", _fmt_num(mean_op, ".1f"), "mV", "Average kinetic polarization during active cycling"])
            diag_table.append(["Mean Voltage Hysteresis", _fmt_num(mean_hyst, ".1f"), "mV", "Difference between plating and stripping plateau"])
            diag_table.append(["Diagnosed Failure Mode", f_mode, "", "Dominant electrochemical degradation mechanism"])

        if rep.asymmetric_cell:
            asym = rep.asymmetric_cell
            diag_table.append(["Average Coulombic Efficiency", _fmt_num(asym.average_ce_percent, ".1f"), "%", "Average Zn plating/stripping reversibility"])
            diag_table.append(["Final Cycle Coulombic Efficiency", _fmt_num(asym.final_ce_percent, ".1f"), "%", "End-of-test reversibility indicating interphase stability"])
            diag_table.append(["Mean Nucleation Overpotential", _fmt_num(asym.mean_nucleation_overpotential_mv, ".1f"), "mV", "Energy barrier for Zn seed formation"])

        if rep.full_cell:
            fc = rep.full_cell
            cap_unit = getattr(fc, "capacity_unit", None) or "mAh/g"
            ee_val = (
                fc.average_energy_efficiency_percent
                if fc.average_energy_efficiency_percent is not None
                else fc.energy_efficiency_percent
            )
            diag_table.append(["Initial Discharge Capacity", _fmt_num(fc.initial_discharge_capacity_mah_g, ".1f"), cap_unit, "Cathode capacity in cycle 1"])
            diag_table.append(["Final Discharge Capacity", _fmt_num(fc.final_discharge_capacity_mah_g, ".1f"), cap_unit, "Cathode capacity at final cycle"])
            diag_table.append(["Capacity Retention", _fmt_num(fc.capacity_retention_percent, ".1f"), "%", "Final to initial discharge capacity ratio"])
            diag_table.append(["Average Coulombic Efficiency", _fmt_num(fc.average_coulombic_efficiency_percent, ".1f"), "%", "Mean charge-discharge reversibility"])
            diag_table.append(["Average Energy Efficiency", _fmt_num(ee_val, ".1f"), "%", "Mean round-trip energy efficiency"])

        if rep.cv:
            cv = rep.cv
            if cv.peak_separation_delta_ep_mv is not None:
                diag_table.append(["Peak Potential Separation (ΔEp)", _fmt_num(cv.peak_separation_delta_ep_mv, ".1f"), "mV", "Electrode kinetic reversibility index"])
            if cv.anodic_peak_current_ipa_ma is not None:
                diag_table.append(["Anodic Peak Current (Ipa)", _fmt_num(cv.anodic_peak_current_ipa_ma, ".2f"), "mA", "Peak stripping current"])

        if rep.lsv:
            lsv = rep.lsv
            if lsv.corrosion_potential_ecorr_v is not None:
                diag_table.append(["Corrosion Potential (Ecorr)", _fmt_num(lsv.corrosion_potential_ecorr_v, ".3f"), "V", "Open-circuit thermodynamic corrosion potential"])
            if lsv.tafel_slope_cathodic_mv_per_dec is not None:
                diag_table.append(["Cathodic Tafel Slope", _fmt_num(lsv.tafel_slope_cathodic_mv_per_dec, ".1f"), "mV/dec", "HER kinetic activation barrier"])

        if rep.eis:
            eis = rep.eis
            if eis.solution_resistance_rs_ohm is not None:
                diag_table.append(["Solution Resistance (Rs)", _fmt_num(eis.solution_resistance_rs_ohm, ".2f"), "Ω", "Bulk electrolyte and contact resistance"])
            if eis.charge_transfer_resistance_rct_ohm is not None:
                diag_table.append(["Charge Transfer Resistance (Rct)", _fmt_num(eis.charge_transfer_resistance_rct_ohm, ".2f"), "Ω", "Interfacial desolvation & charge transfer resistance"])
    else:
        diag_table.append(["Diagnostic Status", "Pending", "", "Electrochemical analysis data pending or not evaluated"])

    # Gate ESOL paragraph on actual ceiling availability
    if anchor.solubility_ceiling_mM is not None:
        esol_para = (
            f"To prevent solute precipitation, salt salting-out, or fluidic channel clogging during automated liquid dispensing, "
            f"aqueous solubility was estimated using the Delaney ESOL thermodynamic model. The platform enforced an 80% saturation "
            f"safety ceiling ({ceil_str}), resulting in a guardrail status of: {cap_status}."
        )
    else:
        esol_para = (
            "Delaney ESOL 80% saturation capping was not applied because the additive falls outside the ESOL "
            "applicability domain or lacks a valid molecular structure; verify aqueous solubility experimentally."
        )

    # Gate Pareto status text strictly on best.is_pareto_optimal
    if best and best.is_pareto_optimal:
        pareto_qual = "(Optimal Pareto non-dominated candidate)"
    elif best:
        pareto_qual = "(Highest composite merit score; not marked Pareto non-dominated)"
    else:
        pareto_qual = "(No viable champion candidate identified yet)"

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
            f"converging on champion candidate {best_id} ({best_conc} additive in {best_salt} {campaign.target_salt}) with a performance "
            f"merit score of {best_score}.",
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
            f"{_fmt_num(anchor.published_concentration, '.1f')} {anchor.published_unit}. Applying a mechanistic scaling factor of "
            f"{_fmt_num(anchor.scaling_factor, '.2f')}x shifted the anchor concentration to {_fmt_num(anchor.shifted_anchor_conc, '.2f')} "
            f"{anchor.anchor_unit} for {campaign.target_salt} ({anchor.electrolyte_adjustment_rationale}).",
        ),
        ("paragraph", esol_para),
        ("table", lit_table),

        ("heading", "3. Module 2 DoE Formulation Matrix & Opentrons OT-2 Pipetting Protocol"),
        (
            "paragraph",
            f"Module 2 generated a formulation matrix using {strategy_label}, exploring additive concentrations "
            f"[{_fmt_num(anchor.min_conc, '.1f')}, {_fmt_num(anchor.max_conc, '.1f')}] mM against target salt molarity ranges. "
            f"The design points were automatically translated into an Opentrons OT-2 robotic dispensing schedule with deck labware "
            f"mapping and microfluidic flow rate parameters.",
        ),
        ("bullet", f"Opentrons OT-2 Labware Format: {campaign.dispensing_schedule.rack_format}"),
        ("bullet", f"Deck Allocation: Slot {campaign.dispensing_schedule.ot2_deck_slot} with {len(campaign.dispensing_schedule.vials)} total vials configured"),
        ("bullet", f"Pipetting Flow Dynamics: {_fmt_num(campaign.dispensing_schedule.default_aspiration_rate_ul_s, '.1f')} µL/s aspiration rate, {_fmt_num(campaign.dispensing_schedule.default_dispense_rate_ul_s, '.1f')} µL/s dispense rate"),
    ]
    for w_msg in disp_safety["all_warnings"]:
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

    if show_bo_trace:
        sections.extend([
            ("subheading", "4B. Bayesian Optimization Surrogate Provenance & Calibration Trace (BO_Trace)"),
            (
                "paragraph",
                "Surrogate kernel configuration, acquisition policy, batch size, seed, Tobit-EM censoring iterations, "
                "and per-round predicted μ ± σ vs. observed outcomes (including P(viable) and right-censoring flags):",
            ),
            ("table", bo_round_rows),
            ("paragraph", "Per-candidate surrogate prediction calibration & censoring audit:"),
            ("table", bo_calib_rows),
        ])

    sections.extend([
        ("heading", "5. Top Recommended Formulation & Future Screening Recommendations"),
        (
            "paragraph",
            f"Based on multi-objective Pareto trade-off optimization between cycling lifespan and polarization overpotential, "
            f"Sample {best_id} is designated as the champion electrolyte formulation for {campaign.target_salt} chemistry.",
        ),
        ("bullet", f"Recommended Formulation: {best_conc} {campaign.formulation_plan.additive_name} in {best_salt} {campaign.target_salt}"),
        ("bullet", f"Performance Merit Score: {best_score} {pareto_qual}"),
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
    show_bo_trace = _has_bo_trace(campaign) if include_bo_trace is None else bool(include_bo_trace)
    bo_round_rows, bo_calib_rows, strategy_label = _extract_bo_trace_data(campaign)

    best = campaign.best_candidate
    best_id = best.sample_id if best else "N/A"
    best_score = _fmt_num(best.performance_score, ".3f") if best else "N/A"
    best_conc = _fmt_num(best.additive_conc_mM, ".1f", " mM") if best else "N/A"
    best_salt = _fmt_num(best.salt_conc_M, ".2f", " M") if best else "N/A"
    anchor = campaign.formulation_plan.anchor
    ceil_str = _fmt_num(anchor.solubility_ceiling_mM, ".1f", " mM")
    disp_safety = _analyze_schedule_safety(campaign.dispensing_schedule)

    if best and best.is_pareto_optimal:
        pareto_qual = "(Optimal Pareto non-dominated candidate)"
    elif best:
        pareto_qual = "(Highest composite merit score; not marked Pareto non-dominated)"
    else:
        pareto_qual = "(No viable champion candidate identified yet)"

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
        f"Optimization Strategy     : {strategy_label}",
        f"Optimization Iterations   : {campaign.total_iterations} Round(s)",
        f"Total Formulations Tested : {len(campaign.cell_results)} Candidates",
        f"Pareto Optimal Candidates : {len(campaign.pareto_optimal_candidates)}",
        f"Champion Sample Discovered: {best_id} ({best_conc} additive in {best_salt} {campaign.target_salt})",
        f"Champion Merit Score      : {best_score} {pareto_qual}",
        f"Created Timestamp         : {campaign.created_at or 'N/A'}",
        "",
        "SECTION 2: MODULE 1 LITERATURE MINING, DELANEY ESOL SOLUBILITY CAPPING & SCALING",
        "-" * 96,
        f"Literature Baseline Salt  : {anchor.parent_salt}",
        f"Reported Baseline Conc    : {_fmt_num(anchor.published_concentration, '.1f')} {anchor.published_unit}",
        f"Concentration Scaling     : {_fmt_num(anchor.scaling_factor, '.2f')}x",
        f"Shifted Reference Conc    : {_fmt_num(anchor.shifted_anchor_conc, '.2f')} {anchor.anchor_unit}",
        f"Exploration Range         : [{_fmt_num(anchor.min_conc, '.1f')}, {_fmt_num(anchor.max_conc, '.1f')}] {anchor.anchor_unit}",
        f"Delaney ESOL Saturation Cap: {ceil_str} (Active Capping: {anchor.is_capped_by_solubility})",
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
        f"Aspiration / Dispense Rate: {_fmt_num(campaign.dispensing_schedule.default_aspiration_rate_ul_s, '.1f')} µL/s / {_fmt_num(campaign.dispensing_schedule.default_dispense_rate_ul_s, '.1f')} µL/s",
        f"Total Dispensing Vials    : {len(campaign.dispensing_schedule.vials)}",
        f"{'Vial ID':<8} | {'Pos':<5} | {'Slot':<5} | {'Additive (µL)':<14} | {'Salt (µL)':<10} | {'Water (µL)':<11} | {'Additive (mM)':<14} | {'Salt (M)':<9} | {'Warnings'}",
        "-" * 96,
    ])
    for v in campaign.dispensing_schedule.vials:
        v_warn = "; ".join(v.warnings) if v.warnings else ("None" if getattr(v, "is_feasible", True) else "Infeasible")
        lines.append(
            f"{v.vial_id:<8} | {f'{v.row}{v.col}':<5} | {getattr(v, 'slot', campaign.dispensing_schedule.ot2_deck_slot):<5} | "
            f"{_fmt_num(v.additive_stock_uL, '.1f'):<14} | {_fmt_num(v.salt_stock_uL, '.1f'):<10} | "
            f"{_fmt_num(v.water_uL, '.1f'):<11} | {_fmt_num(v.additive_conc_mM, '.1f'):<14} | "
            f"{_fmt_num(v.salt_conc_M, '.2f'):<9} | {v_warn}"
        )
    if disp_safety["all_warnings"]:
        lines.append("Dispensing Alerts:")
        for w_msg in disp_safety["all_warnings"]:
            lines.append(f"  - {w_msg}")

    lines.extend([
        "",
        "SECTION 4: MODULE 3 BATTERY CYCLING EVALUATION, POLARIZATION & FAILURE DIAGNOSTICS",
        "-" * 96,
        f"{'Sample ID':<10} | {'Vial':<5} | {'Round':<6} | {'Additive (mM)':<14} | {'Salt (M)':<9} | {'Active (h)':<11} | {'Overpot (mV)':<13} | {'Failure Mode':<20} | {'Score':<6} | {'Pareto':<6}",
        "-" * 96,
    ])
    for c in campaign.cell_results:
        act_h, overpot, fail_mode = _extract_cell_summary_columns(c)
        act_disp = _fmt_num(act_h, ".1f") if _is_finite_number(act_h) else str(act_h)
        op_disp = _fmt_num(overpot, ".1f") if _is_finite_number(overpot) else str(overpot)
        score_val = _fmt_num(c.performance_score, ".2f")
        lines.append(
            f"{c.sample_id:<10} | {c.vial_id:<5} | {getattr(c, 'iteration_round', 0):<6} | "
            f"{_fmt_num(c.additive_conc_mM, '.1f'):<14} | {_fmt_num(c.salt_conc_M, '.2f'):<9} | "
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
                f"{str(h.get('best_sample_id') or 'N/A'):<16} | {_fmt_num(h.get('best_score'), '.2f'):<14}"
            )

    if show_bo_trace:
        lines.extend([
            "",
            "BO_TRACE — BAYESIAN OPTIMIZATION PROVENANCE & SURROGATE CALIBRATION:",
            "-" * 96,
        ])
        for row in bo_round_rows:
            lines.append(" | ".join(str(x) for x in row))
        lines.append("-" * 96)
        lines.append("PER-CANDIDATE PREDICTED vs OBSERVED CALIBRATION & CENSORING:")
        for row in bo_calib_rows:
            lines.append(" | ".join(str(x) for x in row))

    lines.extend([
        "",
        "SECTION 5: TOP RECOMMENDED FORMULATION & FUTURE SCREENING RECOMMENDATIONS",
        "-" * 96,
        f"Champion Formulation      : Sample {best_id} ({best_conc} in {best_salt} {campaign.target_salt})",
        f"Champion Score            : {best_score} {pareto_qual}",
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


# -----------------------------------------------------------------------------
# Clean Electrochemical Dataset Exporters (OriginLab / GraphPad Prism)
# -----------------------------------------------------------------------------

def _build_eis_spectrum_rows(report: ElectrochemicalAnalysisReport) -> Optional[List[List[Any]]]:
    """Build technique-native EIS frequency-domain spectrum table when EIS arrays exist."""
    pdata = report.processed_data
    meta = pdata.metadata if (hasattr(pdata, "metadata") and isinstance(pdata.metadata, dict)) else {}
    zr_raw = meta.get("z_real_ohm") or []
    zi_raw = meta.get("z_imag_ohm") or []
    freq_raw = meta.get("frequency_hz") or []
    if not zr_raw or not zi_raw:
        return None

    n = min(len(zr_raw), len(zi_raw))
    sign_conv = meta.get("z_imag_sign_convention")
    finite_zi = [float(z) for z in zi_raw[:n] if _is_finite_number(z)]
    if sign_conv == "negative_imag":
        zi_is_neg_im = True
    elif sign_conv == "positive_imag":
        zi_is_neg_im = False
    else:
        # Median > 0 indicates stored values are already -Z'' (capacitive positive)
        if finite_zi:
            s_zi = sorted(finite_zi)
            med = s_zi[len(s_zi) // 2]
            zi_is_neg_im = med >= 0.0
        else:
            zi_is_neg_im = False

    headers = ["Frequency (Hz)", "Z' (Ω)", "Z'' (Ω)", "-Z'' (Ω)", "|Z| (Ω)", "Phase (deg)"]
    rows: List[List[Any]] = [headers]
    for i in range(n):
        f_val = _round_or_na(freq_raw[i], 5) if i < len(freq_raw) else "N/A"
        zr_v = float(zr_raw[i]) if _is_finite_number(zr_raw[i]) else None
        zi_raw_v = float(zi_raw[i]) if _is_finite_number(zi_raw[i]) else None
        if zr_v is not None and zi_raw_v is not None:
            neg_zi = zi_raw_v if zi_is_neg_im else -zi_raw_v
            pos_zi = -neg_zi
            z_mag = math.hypot(zr_v, pos_zi)
            phase_deg = math.degrees(math.atan2(pos_zi, zr_v))
            rows.append([
                f_val,
                round(zr_v, 5),
                round(pos_zi, 5),
                round(neg_zi, 5),
                round(z_mag, 5),
                round(phase_deg, 3),
            ])
        else:
            rows.append([f_val, _round_or_na(zr_v, 5), "N/A", "N/A", "N/A", "N/A"])
    return rows


def _build_timeseries_rows(report: ElectrochemicalAnalysisReport) -> List[List[Any]]:
    """Build technique-adaptive primary data rows for CSV & Excel Sheet 1 (`Timeseries_Data`)."""
    tech_val = report.technique.value if hasattr(report.technique, "value") else str(report.technique)
    if tech_val == ElectrochemicalTechnique.EIS.value or (
        report.eis is not None and not report.symmetric_cell and not report.asymmetric_cell and not report.full_cell
    ):
        eis_rows = _build_eis_spectrum_rows(report)
        if eis_rows is not None:
            return eis_rows

    pdata = report.processed_data
    n_pts = len(pdata.voltage_v) if pdata.voltage_v else len(pdata.time_s)
    area = report.geometry.area_cm2 if (report.geometry and _is_finite_number(report.geometry.area_cm2) and report.geometry.area_cm2 > 0) else 1.0

    has_cycle = bool(pdata.cycle_number and len(pdata.cycle_number) >= n_pts and n_pts > 0)
    has_areal = bool(pdata.areal_capacity_mah_cm2 and len(pdata.areal_capacity_mah_cm2) >= n_pts and n_pts > 0)
    has_spec = bool(pdata.specific_capacity_mah_g and len(pdata.specific_capacity_mah_g) >= n_pts and n_pts > 0)
    has_dqdv = bool(pdata.dq_dv and len(pdata.dq_dv) >= n_pts and n_pts > 0)

    headers = ["Time (h)", "Potential (V)", "Current (mA)", "Current Density (mA/cm²)", "Capacity (mAh)"]
    if has_cycle:
        headers.append("Cycle Number")
    if has_areal:
        headers.append("Areal Capacity (mAh/cm²)")
    if has_spec:
        headers.append("Specific Capacity (mAh/g)")
    if has_dqdv:
        dq_unit = (pdata.metadata.get("dq_dv_unit") if isinstance(pdata.metadata, dict) else None) or "mAh/(cm²·V)"
        headers.append(f"dQ/dV ({dq_unit})")

    rows: List[List[Any]] = [headers]
    for i in range(n_pts):
        if pdata.time_s and i < len(pdata.time_s) and _is_finite_number(pdata.time_s[i]):
            t_h: Any = round(float(pdata.time_s[i]) / 3600.0, 5)
        elif pdata.display_time and i < len(pdata.display_time) and _is_finite_number(pdata.display_time[i]):
            dt_val = float(pdata.display_time[i])
            if pdata.time_unit == "h":
                t_h = round(dt_val, 5)
            elif pdata.time_unit == "min":
                t_h = round(dt_val / 60.0, 5)
            elif pdata.time_unit == "s":
                t_h = round(dt_val / 3600.0, 5)
            elif pdata.time_unit == "d":
                t_h = round(dt_val * 24.0, 5)
            else:
                t_h = round(dt_val, 5)
        else:
            t_h = 0.0

        v = _round_or_na(pdata.voltage_v[i], 5, default=0.0) if (pdata.voltage_v and i < len(pdata.voltage_v)) else 0.0
        curr = _round_or_na(pdata.current_ma[i], 5, default=0.0) if (pdata.current_ma and i < len(pdata.current_ma)) else 0.0

        if pdata.current_density_ma_cm2 and i < len(pdata.current_density_ma_cm2) and _is_finite_number(pdata.current_density_ma_cm2[i]):
            j = round(float(pdata.current_density_ma_cm2[i]), 5)
        else:
            j = round(float(curr) / area, 5) if _is_finite_number(curr) else 0.0

        cap = _round_or_na(pdata.capacity_mah[i], 5, default=0.0) if (pdata.capacity_mah and i < len(pdata.capacity_mah)) else 0.0

        row: List[Any] = [t_h, v, curr, j, cap]
        if has_cycle:
            row.append(pdata.cycle_number[i])
        if has_areal:
            row.append(_round_or_na(pdata.areal_capacity_mah_cm2[i], 5))
        if has_spec:
            row.append(_round_or_na(pdata.specific_capacity_mah_g[i], 4))
        if has_dqdv:
            row.append(_round_or_na(pdata.dq_dv[i], 4))
        rows.append(row)

    return rows


def generate_electrochemical_dataset_csv(report: ElectrochemicalAnalysisReport) -> str:
    """
    Generate clean, OriginLab / GraphPad Prism compatible CSV dataset.
    Exports EIS spectra for EIS reports and time-series (plus optional cycle/capacity/dQ/dV
    columns when present) for galvanostatic/CV/LSV reports, with CSV injection protection.
    """
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    rows = _build_timeseries_rows(report)
    if rows:
        writer.writerow(rows[0])
        for row in rows[1:]:
            writer.writerow(_neutralize_csv_row(row))
    return output.getvalue()


def generate_electrochemical_dataset_xlsx(report: ElectrochemicalAnalysisReport) -> bytes:
    """
    Generate multi-sheet Microsoft Excel workbook (.xlsx) with clean, publication-ready
    electrochemical datasets structured for OriginLab / GraphPad Prism:
    - Sheet 1 (Timeseries_Data): Technique-adaptive primary data (EIS spectra or Time-Series).
    - Sheet 2 (Cycle_Summary): Technique-adaptive cycle/summary metrics (correct asymmetric nucleation
      headers, full-cell discharge capacity + CE% + EE%, symmetric plateaus/hysteresis).
    - Sheet 3 (Technique_Diagnostics): Deduplicated, None-safe extracted technique metrics.
    """
    pdata = report.processed_data

    # Sheet 1: Timeseries_Data (technique-adaptive)
    timeseries_rows = _build_timeseries_rows(report)

    # Sheet 2: Cycle_Summary (technique-adaptive — fixes A6-06 mislabeling & missing full-cell columns)
    if report.symmetric_cell and report.symmetric_cell.cycle_metrics:
        cycle_rows: List[List[Any]] = [[
            "Cycle Number",
            "Plating Plateau (V)",
            "Stripping Plateau (V)",
            "Overpotential (mV)",
            "Voltage Hysteresis (mV)",
            "Areal Capacity (mAh/cm²)",
        ]]
        for m in report.symmetric_cell.cycle_metrics:
            cycle_rows.append([
                m.cycle_number,
                _round_or_na(m.plating_plateau_v, 4),
                _round_or_na(m.stripping_plateau_v, 4),
                _round_or_na(m.overpotential_mv, 2),
                _round_or_na(m.voltage_hysteresis_mv, 2),
                _round_or_na(m.areal_capacity_mah_cm2, 4),
            ])
    elif report.asymmetric_cell and report.asymmetric_cell.cycle_metrics:
        cycle_rows = [[
            "Cycle Number",
            "Plating Capacity (mAh/cm²)",
            "Stripping Capacity (mAh/cm²)",
            "Plateau Overpotential (mV)",
            "Nucleation Overpotential (mV)",
            "Coulombic Efficiency (%)",
        ]]
        for am in report.asymmetric_cell.cycle_metrics:
            cycle_rows.append([
                am.cycle_number,
                _round_or_na(am.plating_capacity_mah_cm2, 4),
                _round_or_na(am.stripping_capacity_mah_cm2, 4),
                _round_or_na(am.plateau_overpotential_mv, 2),
                _round_or_na(am.nucleation_overpotential_mv, 2),
                _round_or_na(am.coulombic_efficiency_percent, 2),
            ])
    elif report.full_cell and report.full_cell.cycle_numbers:
        fc = report.full_cell
        cap_unit = getattr(fc, "capacity_unit", None) or "mAh/g"
        cycle_rows = [[
            "Cycle Number",
            f"Discharge Capacity ({cap_unit})",
            "Coulombic Efficiency (%)",
            "Energy Efficiency (%)",
        ]]
        for idx, c_num in enumerate(fc.cycle_numbers):
            cap_v = _round_or_na(fc.discharge_capacities_mah_g[idx], 3) if idx < len(fc.discharge_capacities_mah_g) else "N/A"
            ce_v = _round_or_na(fc.coulombic_efficiencies[idx], 2) if idx < len(fc.coulombic_efficiencies) else "N/A"
            ee_v = _round_or_na(fc.energy_efficiencies[idx], 2) if idx < len(fc.energy_efficiencies) else "N/A"
            cycle_rows.append([c_num, cap_v, ce_v, ee_v])
    elif report.eis is not None:
        eis_r = report.eis
        cycle_rows = [
            ["Equivalent Circuit", "Solution Resistance Rs (Ω)", "Charge Transfer Resistance Rct (Ω)", "Characteristic Frequency f_apex (Hz)"],
            [
                eis_r.equivalent_circuit or "R(RQ)",
                _round_or_na(eis_r.solution_resistance_rs_ohm, 3),
                _round_or_na(eis_r.charge_transfer_resistance_rct_ohm, 3),
                _round_or_na(eis_r.characteristic_frequency_hz, 2),
            ],
        ]
    elif pdata.cycle_number and pdata.coulombic_efficiency:
        cycle_rows = [["Cycle Number", "Coulombic Efficiency (%)"]]
        seen_cycles: set[int] = set()
        for c_num, ce_val in zip(pdata.cycle_number, pdata.coulombic_efficiency):
            if c_num not in seen_cycles:
                seen_cycles.add(c_num)
                cycle_rows.append([c_num, _round_or_na(ce_val, 2)])
    else:
        cycle_rows = [[
            "Cycle Number",
            "Plating Plateau (V)",
            "Stripping Plateau (V)",
            "Overpotential (mV)",
            "Voltage Hysteresis (mV)",
            "Coulombic Efficiency (%)",
        ]]

    # Sheet 3: Technique_Diagnostics (None-safe & deduplicated)
    diag_headers = ["Diagnostic Metric", "Value", "Unit"]
    diag_rows: List[List[Any]] = [diag_headers]
    covered_summary_keys: set[str] = set()

    diag_rows.append(["Sample Identifier", report.sample_id, "-"])
    diag_rows.append(["File Source", report.file_source, "-"])
    tech_val = report.technique.value if hasattr(report.technique, "value") else str(report.technique)
    diag_rows.append(["Evaluated Technique", tech_val, "-"])
    if report.geometry:
        diag_rows.append(["Electrode Area", _round_or_na(report.geometry.area_cm2, 4), "cm²"])
        if report.geometry.active_mass_mg is not None:
            diag_rows.append(["Active Mass", _round_or_na(report.geometry.active_mass_mg, 4), "mg"])

    if report.symmetric_cell:
        symm = report.symmetric_cell
        act_h = _resolve_active_symmetric_metric(symm, "active_lifespan_hours", "total_lifespan_hours")
        act_cyc = _resolve_active_symmetric_metric(symm, "active_cycles", "total_cycles")
        mean_overpot = _resolve_active_symmetric_metric(symm, "mean_overpotential_mv", "mean_overpotential_mv")
        mean_hyst = _resolve_active_symmetric_metric(symm, "mean_hysteresis_mv", "mean_hysteresis_mv")

        diag_rows.append(["Total Cycles", symm.total_cycles, "cycles"])
        diag_rows.append(["Total Lifespan", _round_or_na(symm.total_lifespan_hours, 2), "h"])
        diag_rows.append(["Active Lifespan", _round_or_na(act_h, 2), "h"])
        diag_rows.append(["Active Cycles", act_cyc if act_cyc is not None else "N/A", "cycles"])
        diag_rows.append(["Mean Overpotential", _round_or_na(mean_overpot, 2), "mV"])
        diag_rows.append(["Mean Voltage Hysteresis", _round_or_na(mean_hyst, 2), "mV"])
        diag_rows.append(["Failure Mode", _format_failure_mode(symm.failure_mode), "-"])
        diag_rows.append(["Failure Cycle", symm.failure_cycle if symm.failure_cycle is not None else "None", "-"])
        if symm.failure_time_hours is not None:
            diag_rows.append(["Failure Time", _round_or_na(symm.failure_time_hours, 2), "h"])
        diag_rows.append(["Short Circuit Detected", "Yes" if symm.short_circuit_detected else "No", "-"])
        diag_rows.append(["Soft Short Detected", "Yes" if symm.soft_short_detected else "No", "-"])
        covered_summary_keys.update({
            "total_cycles", "total_lifespan_hours", "active_lifespan_hours", "active_cycles",
            "lifespan_h", "lifespan_hours", "mean_overpotential_mv", "overpotential_mv",
            "mean_hysteresis_mv", "hysteresis_mv", "failure_mode", "failure_cycle",
            "failure_time_hours", "short_circuit", "short_circuit_detected", "soft_short_detected",
        })

    if report.asymmetric_cell:
        asymm = report.asymmetric_cell
        diag_rows.append(["Total Cycles", asymm.total_cycles, "cycles"])
        diag_rows.append(["Average Coulombic Efficiency", _round_or_na(asymm.average_ce_percent, 2), "%"])
        diag_rows.append(["Final Coulombic Efficiency", _round_or_na(asymm.final_ce_percent, 2), "%"])
        diag_rows.append(["Cumulative Plating Capacity", _round_or_na(asymm.cumulative_capacity_mah_cm2, 3), "mAh/cm²"])
        diag_rows.append(["Mean Nucleation Overpotential", _round_or_na(asymm.mean_nucleation_overpotential_mv, 2), "mV"])
        if getattr(asymm, "anomalous_ce_detected", False):
            diag_rows.append(["Anomalous CE Detected", "Yes", "-"])
        if getattr(asymm, "warnings", None):
            diag_rows.append(["Diagnostic Warnings", "; ".join(asymm.warnings), "-"])
        covered_summary_keys.update({
            "total_cycles", "average_ce_percent", "final_ce_percent", "cumulative_capacity_mah_cm2",
            "mean_nucleation_overpotential_mv", "anomalous_ce_detected",
        })

    if report.full_cell:
        fc = report.full_cell
        cap_unit = getattr(fc, "capacity_unit", None) or "mAh/g"
        ee = (
            fc.average_energy_efficiency_percent
            if fc.average_energy_efficiency_percent is not None
            else fc.energy_efficiency_percent
        )
        diag_rows.append(["Total Cycles", fc.total_cycles, "cycles"])
        diag_rows.append(["Initial Discharge Capacity", _round_or_na(fc.initial_discharge_capacity_mah_g, 2), cap_unit])
        diag_rows.append(["Final Discharge Capacity", _round_or_na(fc.final_discharge_capacity_mah_g, 2), cap_unit])
        diag_rows.append(["Capacity Retention", _round_or_na(fc.capacity_retention_percent, 2), "%"])
        diag_rows.append(["Average Coulombic Efficiency", _round_or_na(fc.average_coulombic_efficiency_percent, 2), "%"])
        diag_rows.append(["Average Energy Efficiency", _round_or_na(ee, 2), "%"])
        if getattr(fc, "anomalous_ce_detected", False):
            diag_rows.append(["Anomalous CE Detected", "Yes", "-"])
        if getattr(fc, "warnings", None):
            diag_rows.append(["Diagnostic Warnings", "; ".join(fc.warnings), "-"])
        covered_summary_keys.update({
            "total_cycles", "initial_discharge_capacity_mah_g", "final_discharge_capacity_mah_g",
            "capacity_retention_percent", "average_coulombic_efficiency_percent",
            "average_energy_efficiency_percent", "energy_efficiency_percent", "capacity_unit",
        })

    if report.cv:
        cv_res = report.cv
        diag_rows.append(["Anodic Peak Potential (Epa)", _round_or_na(cv_res.anodic_peak_potential_epa_v, 4), "V"])
        diag_rows.append(["Cathodic Peak Potential (Epc)", _round_or_na(cv_res.cathodic_peak_potential_epc_v, 4), "V"])
        diag_rows.append(["Peak Separation (ΔEp)", _round_or_na(cv_res.peak_separation_delta_ep_mv, 2), "mV"])
        diag_rows.append(["Anodic Peak Current (Ipa)", _round_or_na(cv_res.anodic_peak_current_ipa_ma, 4), "mA"])
        diag_rows.append(["Cathodic Peak Current (Ipc)", _round_or_na(cv_res.cathodic_peak_current_ipc_ma, 4), "mA"])
        diag_rows.append(["Peak Current Ratio (|Ipa/Ipc|)", _round_or_na(cv_res.current_ratio_ipa_ipc, 3), "-"])
        diag_rows.append(["Plating Onset Potential", _round_or_na(cv_res.plating_onset_potential_v, 4), "V"])
        diag_rows.append(["Stripping Onset Potential", _round_or_na(cv_res.stripping_onset_potential_v, 4), "V"])
        diag_rows.append(["Nucleation Overpotential", _round_or_na(cv_res.nucleation_overpotential_mv, 2), "mV"])
        covered_summary_keys.update({
            "epa_v", "epc_v", "delta_ep_mv", "ipa_ma", "ipc_ma", "current_ratio_ipa_ipc",
            "peak_separation_delta_ep_mv", "nucleation_overpotential_mv",
        })

    if report.lsv:
        lsv_res = report.lsv
        diag_rows.append(["Corrosion Potential (E_corr)", _round_or_na(lsv_res.corrosion_potential_ecorr_v, 4), "V"])
        diag_rows.append(["Corrosion Current Density (j_corr)", _round_or_na(lsv_res.corrosion_current_jcorr_ma_cm2, 5), "mA/cm²"])
        diag_rows.append(["Cathodic Tafel Slope (βc)", _round_or_na(lsv_res.tafel_slope_cathodic_mv_per_dec, 2), "mV/dec"])
        diag_rows.append(["Anodic Tafel Slope (βa)", _round_or_na(lsv_res.tafel_slope_anodic_mv_per_dec, 2), "mV/dec"])
        diag_rows.append(["HER Onset Potential", _round_or_na(lsv_res.her_onset_potential_v, 4), "V"])
        diag_rows.append(["HER Threshold Current Density", _round_or_na(lsv_res.her_current_density_threshold_ma_cm2, 3), "mA/cm²"])
        diag_rows.append(["Electrochemical Stability Window", _round_or_na(lsv_res.electrochemical_stability_window_v, 3), "V"])
        covered_summary_keys.update({
            "ecorr_v", "jcorr_ma_cm2", "her_onset_v", "her_onset_potential_v",
            "tafel_slope_cathodic_mv_per_dec", "tafel_slope_anodic_mv_per_dec",
            "electrochemical_stability_window_v", "esw_v",
        })

    if report.eis:
        eis_res = report.eis
        diag_rows.append(["Solution Resistance (Rs)", _round_or_na(eis_res.solution_resistance_rs_ohm, 3), "Ω"])
        diag_rows.append(["Charge Transfer Resistance (Rct)", _round_or_na(eis_res.charge_transfer_resistance_rct_ohm, 3), "Ω"])
        diag_rows.append(["Characteristic Frequency (f_apex)", _round_or_na(eis_res.characteristic_frequency_hz, 2), "Hz"])
        diag_rows.append(["Equivalent Circuit Model", eis_res.equivalent_circuit or "R(RQ)", "-"])
        covered_summary_keys.update({
            "rs_ohm", "rct_ohm", "solution_resistance_rs_ohm", "charge_transfer_resistance_rct_ohm",
            "characteristic_frequency_hz", "equivalent_circuit",
        })

    if report.summary_metrics:
        existing_labels = {str(r[0]).lower() for r in diag_rows}
        for k, v in report.summary_metrics.items():
            k_norm = str(k).strip().lower()
            if k_norm in covered_summary_keys:
                continue
            readable_k = k.replace("_", " ").title()
            if readable_k.lower() in existing_labels or isinstance(v, (dict, list)):
                continue
            if _is_finite_number(v):
                val = round(float(v), 4) if isinstance(v, float) else v
            elif v is None:
                val = "N/A"
            else:
                val = v
            diag_rows.append([readable_k, val, "-"])

    return make_multi_sheet_xlsx({
        "Timeseries_Data": timeseries_rows,
        "Cycle_Summary": cycle_rows,
        "Technique_Diagnostics": diag_rows,
    })


# -----------------------------------------------------------------------------
# Mined Literature Exporters (.csv & .xlsx)
# -----------------------------------------------------------------------------

def _extract_paper_fields(paper: Any) -> Dict[str, Any]:
    if not paper:
        return {"title": "", "authors": "", "year": "", "venue": "", "doi": "", "doi_url": "", "oa": "", "cites": "", "abstract": ""}
    if isinstance(paper, dict):
        authors_raw = paper.get("authors", [])
        clean_doi, doi_url = _normalize_doi_and_url(paper.get("doi"))
        return {
            "title": str(paper.get("title") or ""),
            "authors": ", ".join(str(a) for a in authors_raw) if isinstance(authors_raw, list) else str(authors_raw or ""),
            "year": _preserve_val(paper.get("year")),
            "venue": str(paper.get("venue") or ""),
            "doi": clean_doi,
            "doi_url": doi_url,
            "oa": str(paper.get("open_access_pdf_url") or ""),
            "cites": _preserve_val(paper.get("citation_count")),
            "abstract": str(paper.get("abstract") or ""),
        }
    authors_raw = getattr(paper, "authors", []) or []
    clean_doi, doi_url = _normalize_doi_and_url(getattr(paper, "doi", ""))
    return {
        "title": str(getattr(paper, "title", None) or ""),
        "authors": ", ".join(str(a) for a in authors_raw) if isinstance(authors_raw, list) else str(authors_raw or ""),
        "year": _preserve_val(getattr(paper, "year", None)),
        "venue": str(getattr(paper, "venue", None) or ""),
        "doi": clean_doi,
        "doi_url": doi_url,
        "oa": str(getattr(paper, "open_access_pdf_url", None) or ""),
        "cites": _preserve_val(getattr(paper, "citation_count", None)),
        "abstract": str(getattr(paper, "abstract", None) or ""),
    }


def _extract_additive_fields(add: Any) -> Dict[str, Any]:
    if not add:
        return {
            "name": "Unspecified / No additive",
            "smiles": "",
            "formula": "",
            "c_val": "",
            "c_unit": "",
            "c_raw": "",
            "base_salt": "Unspecified / Not reported",
            "mech_str": "",
            "mech_sum": "",
            "conf": "",
            "evid": "",
        }
    if isinstance(add, dict):
        add_name = str(add.get("name") or "")
        add_smi = str(add.get("smiles") or "")
        add_formula = str(add.get("chemical_formula") or "")
        if not add_formula and (add_smi or add_name):
            from discovery.formula_utils import get_chemical_formula
            add_formula = get_chemical_formula(add_smi, add_name)
        opt_c = add.get("optimal_concentration")
        if isinstance(opt_c, dict):
            c_val = _preserve_val(opt_c.get("value"))
            c_unit = str(opt_c.get("unit") or "")
            c_raw = str(opt_c.get("raw_text") or "")
        elif opt_c is not None:
            c_val = _preserve_val(getattr(opt_c, "value", None))
            c_unit = str(getattr(opt_c, "unit", None) or "")
            c_raw = str(getattr(opt_c, "raw_text", None) or "")
        else:
            c_val = _preserve_val(add.get("reported_concentration"))
            c_unit = str(add.get("reported_concentration_unit") or "") if c_val != "" else ""
            c_raw = ""
        bc = add.get("battery_context")
        if isinstance(bc, dict):
            base_salt = bc.get("baseline_electrolyte")
        elif bc is not None:
            base_salt = getattr(bc, "baseline_electrolyte", None)
        else:
            base_salt = None
        if not base_salt:
            base_salt = add.get("parent_baseline_electrolyte")
        mechs = add.get("primary_mechanisms") or add.get("reported_mechanisms") or []
        mech_str = ", ".join(str(m) for m in mechs) if isinstance(mechs, list) else str(mechs or "")
        return {
            "name": add_name,
            "smiles": add_smi,
            "formula": add_formula,
            "c_val": c_val,
            "c_unit": c_unit,
            "c_raw": c_raw,
            "base_salt": str(base_salt or "Unspecified / Not reported"),
            "mech_str": mech_str,
            "mech_sum": str(add.get("mechanism_summary") or ""),
            "conf": _preserve_val(add.get("confidence_score")),
            "evid": str(add.get("extraction_evidence") or ""),
        }

    add_name = str(getattr(add, "name", None) or "")
    add_smi = str(getattr(add, "smiles", None) or "")
    add_formula = str(getattr(add, "chemical_formula", None) or "")
    if not add_formula and (add_smi or add_name):
        from discovery.formula_utils import get_chemical_formula
        add_formula = get_chemical_formula(add_smi, add_name)
    opt_c = getattr(add, "optimal_concentration", None)
    if opt_c is not None:
        c_val = _preserve_val(getattr(opt_c, "value", None))
        c_unit = str(getattr(opt_c, "unit", None) or "")
        c_raw = str(getattr(opt_c, "raw_text", None) or "")
    else:
        c_val = _preserve_val(getattr(add, "reported_concentration", None))
        c_unit = str(getattr(add, "reported_concentration_unit", None) or "") if c_val != "" else ""
        c_raw = ""
    bc = getattr(add, "battery_context", None)
    base_salt = getattr(bc, "baseline_electrolyte", None) if bc is not None else getattr(add, "parent_baseline_electrolyte", None)
    mechs = getattr(add, "primary_mechanisms", None) or getattr(add, "reported_mechanisms", None) or []
    mech_str = ", ".join(str(m) for m in mechs) if isinstance(mechs, list) else str(mechs or "")
    return {
        "name": add_name,
        "smiles": add_smi,
        "formula": add_formula,
        "c_val": c_val,
        "c_unit": c_unit,
        "c_raw": c_raw,
        "base_salt": str(base_salt or "Unspecified / Not reported"),
        "mech_str": mech_str,
        "mech_sum": str(getattr(add, "mechanism_summary", None) or ""),
        "conf": _preserve_val(getattr(add, "confidence_score", None)),
        "evid": str(getattr(add, "extraction_evidence", None) or ""),
    }


def generate_mined_literature_csv(records: List[Dict[str, Any]]) -> str:
    """
    Generate an editable CSV table of all mined academic papers and their extracted
    electrolyte additive formulations, baseline salts, and electrochemical mechanisms.
    Preserves numeric 0/0.0, normalizes DOIs, and neutralizes CSV formula injection.
    """
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow([
        "Index",
        "Paper Title",
        "Authors",
        "Year",
        "Venue",
        "DOI",
        "DOI URL",
        "Open Access PDF URL",
        "Citation Count",
        "Extracted Additive",
        "Chemical Formula",
        "SMILES",
        "Optimal Concentration",
        "Optimal Concentration Unit",
        "Optimal Concentration Raw Text",
        "Baseline Electrolyte Salt",
        "Primary Mechanisms",
        "Mechanism Summary",
        "Confidence Score",
        "Extraction Evidence",
        "Abstract",
    ])
    for idx, rec in enumerate(records or [], start=1):
        paper = rec.get("paper") if isinstance(rec, dict) else None
        if not paper and isinstance(rec, dict) and rec.get("filename"):
            paper = {"title": rec.get("filename"), "abstract": rec.get("summary", "")}
        add = rec.get("additive") if isinstance(rec, dict) else None

        p_info = _extract_paper_fields(paper)
        a_info = _extract_additive_fields(add)

        writer.writerow(_neutralize_csv_row([
            idx,
            p_info["title"],
            p_info["authors"],
            p_info["year"],
            p_info["venue"],
            p_info["doi"],
            p_info["doi_url"],
            p_info["oa"],
            p_info["cites"],
            a_info["name"],
            a_info["formula"],
            a_info["smiles"],
            a_info["c_val"],
            a_info["c_unit"],
            a_info["c_raw"],
            a_info["base_salt"],
            a_info["mech_str"],
            a_info["mech_sum"],
            a_info["conf"],
            a_info["evid"],
            p_info["abstract"],
        ]))
    return output.getvalue()


def generate_mined_literature_xlsx(records: List[Dict[str, Any]]) -> bytes:
    """
    Generate an editable multi-worksheet Excel workbook (.xlsx) containing mined literature
    papers, extracted additive formulations, and aggregated unique candidate summaries.
    """
    headers = [
        "Index", "Paper Title", "Authors", "Year", "Venue", "DOI", "DOI URL",
        "Open Access PDF URL", "Citations", "Extracted Additive", "Chemical Formula",
        "SMILES", "Optimal Conc", "Conc Unit", "Conc Raw Text", "Baseline Salt",
        "Primary Mechanisms", "Mechanism Summary", "Confidence Score", "Extraction Evidence",
    ]
    paper_rows: List[List[Any]] = [headers]
    unique_adds_map: Dict[str, Dict[str, Any]] = {}

    for idx, rec in enumerate(records or [], start=1):
        paper = rec.get("paper") if isinstance(rec, dict) else None
        if not paper and isinstance(rec, dict) and rec.get("filename"):
            paper = {"title": rec.get("filename"), "abstract": rec.get("summary", "")}
        add = rec.get("additive") if isinstance(rec, dict) else None

        p_info = _extract_paper_fields(paper)
        a_info = _extract_additive_fields(add)

        name_l = a_info["name"].strip().lower()
        if name_l and name_l != "unspecified / no additive":
            conc_disp = a_info["c_raw"] or (
                f"{a_info['c_val']} {a_info['c_unit']}".strip() if a_info["c_val"] != "" else ""
            )
            if name_l not in unique_adds_map:
                unique_adds_map[name_l] = {
                    "name": a_info["name"],
                    "formula": a_info["formula"],
                    "smiles": a_info["smiles"],
                    "concs": [conc_disp] if conc_disp else [],
                    "salts": [a_info["base_salt"]] if a_info["base_salt"] else [],
                    "mechs": [a_info["mech_str"]] if a_info["mech_str"] else [],
                    "papers": [p_info["title"]] if p_info["title"] else [],
                }
            else:
                entry = unique_adds_map[name_l]
                if not entry["formula"] and a_info["formula"]:
                    entry["formula"] = a_info["formula"]
                if not entry["smiles"] and a_info["smiles"]:
                    entry["smiles"] = a_info["smiles"]
                if conc_disp and conc_disp not in entry["concs"]:
                    entry["concs"].append(conc_disp)
                if a_info["base_salt"] and a_info["base_salt"] not in entry["salts"]:
                    entry["salts"].append(a_info["base_salt"])
                if a_info["mech_str"] and a_info["mech_str"] not in entry["mechs"]:
                    entry["mechs"].append(a_info["mech_str"])
                if p_info["title"] and p_info["title"] not in entry["papers"]:
                    entry["papers"].append(p_info["title"])

        paper_rows.append([
            idx, p_info["title"], p_info["authors"], p_info["year"], p_info["venue"],
            p_info["doi"], p_info["doi_url"], p_info["oa"], p_info["cites"],
            a_info["name"], a_info["formula"], a_info["smiles"], a_info["c_val"],
            a_info["c_unit"], a_info["c_raw"], a_info["base_salt"], a_info["mech_str"],
            a_info["mech_sum"], a_info["conf"], a_info["evid"],
        ])

    add_headers = [
        "Additive Name", "Chemical Formula", "SMILES",
        "Reported Optimal Conc", "Baseline Salt", "Mechanisms", "Source Paper",
    ]
    add_rows: List[List[Any]] = [add_headers]
    for entry in unique_adds_map.values():
        add_rows.append([
            entry["name"],
            entry["formula"],
            entry["smiles"],
            "; ".join(entry["concs"]),
            "; ".join(entry["salts"]),
            "; ".join(entry["mechs"]),
            "; ".join(entry["papers"]),
        ])

    return make_multi_sheet_xlsx({
        "Mined_Literature": paper_rows,
        "Unique_Additives": add_rows,
    })
