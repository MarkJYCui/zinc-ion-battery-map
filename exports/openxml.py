"""Pure-Python hardened OpenXML generators (`.xlsx` & `.docx`) and XML 1.0 sanitizers.

Zero third-party dependencies (standard library `zipfile` + `xml.sax.saxutils`).
Shared by `export_engine.py`, `discovery/additive_importer.py`, and
`analysis/parsers/template_generators.py` without coupling callers to the full export engine.
"""

from __future__ import annotations

import io
import math
import numbers
import re
from typing import Any, Dict, List, Sequence, Tuple
import xml.sax.saxutils as saxutils
import zipfile

# Illegal XML 1.0 characters (preserves TAB 0x09, LF 0x0A, CR 0x0D)
_XML_ILLEGAL_CTRL_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x84\x86-\x9f\ud800-\udfff\ufffe\uffff]"
)
_EXCEL_FORBIDDEN_SHEET_CHARS_RE = re.compile(r"[\\/*?:\[\]]+")


def xml_clean(val: Any) -> str:
    """Convert any value to a string stripped of illegal XML 1.0 control characters."""
    if val is None:
        return ""
    return _XML_ILLEGAL_CTRL_RE.sub("", str(val))


def xml_escape(val: Any) -> str:
    """Clean illegal XML 1.0 chars and escape XML element text."""
    return saxutils.escape(xml_clean(val))


def xml_escape_attr(val: Any) -> str:
    """Clean illegal XML 1.0 chars and escape XML attribute values (including quotes)."""
    return saxutils.escape(xml_clean(val), {'"': "&quot;", "'": "&apos;"})


def sanitize_sheet_names(raw_names: Sequence[str]) -> List[str]:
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
        cleaned = xml_clean(raw)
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


# Backward-compatible underscore aliases used by export_engine.py
_xml_clean = xml_clean
_xml_escape = xml_escape
_xml_escape_attr = xml_escape_attr
_sanitize_sheet_names = sanitize_sheet_names


def _col_index_to_letter(col_idx_1based: int) -> str:
    temp = col_idx_1based
    col_letter = ""
    while temp > 0:
        temp, rem = divmod(temp - 1, 26)
        col_letter = chr(65 + rem) + col_letter
    return col_letter


def make_multi_sheet_xlsx(sheets_dict: Dict[str, List[List[Any]]]) -> bytes:
    """
    Generate a valid Microsoft Excel `.xlsx` workbook containing multiple worksheets
    using pure Python standard library (`zipfile` + XML).

    Hardened against:
    - NaN / Inf numeric cells (written as string `"N/A"` instead of invalid `<v>nan</v>`)
    - Illegal XML 1.0 control characters (`\\x00-\\x08`, `\\x0b`, `\\x0c`, `\\x0e-\\x1f`)
    - Unescaped quotes, Excel-forbidden chars, and post-31-char collisions in sheet names
    - Missing `<cellStyles>` default style block (0 openpyxl warnings)
    """
    if not sheets_dict:
        sheets_items: List[Tuple[str, List[List[Any]]]] = [("Sheet1", [])]
    else:
        sheets_items = list(sheets_dict.items())

    raw_names = [name for name, _ in sheets_items]
    sanitized_names = sanitize_sheet_names(raw_names)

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

        # xl/styles.xml — includes <cellStyles> Normal builtinId="0" to eliminate openpyxl warnings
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
            safe_sname = xml_escape_attr(sname)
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
                style_attr = ' s="1"' if r_idx == 1 else ""
                for c_idx, val in enumerate(row, 1):
                    cell_ref = f"{_col_index_to_letter(c_idx)}{r_idx}"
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
                        escaped = xml_escape(val)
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
    Generate a valid Microsoft Word `.docx` document using pure Python standard library.

    `sections` is a list of tuples:
      - `('heading', text)`
      - `('subheading' | 'heading2', text)`
      - `('paragraph', text)`
      - `('bullet', text)`
      - `('table', list_of_rows)` where `list_of_rows` is `List[List[Any]]`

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
        esc_title = xml_escape(title)
        doc_xml.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="120" w:after="240"/></w:pPr>'
            f'<w:r><w:rPr><w:b/><w:sz w:val="36"/><w:color w:val="000000"/></w:rPr>'
            f'<w:t xml:space="preserve">{esc_title}</w:t></w:r></w:p>\n'
        )

        for sec_type, sec_val in sections:
            if sec_type == "heading":
                esc_h = xml_escape(sec_val)
                doc_xml.append(
                    f'<w:p><w:pPr><w:spacing w:before="240" w:after="100"/></w:pPr>'
                    f'<w:r><w:rPr><w:b/><w:sz w:val="26"/><w:color w:val="000000"/></w:rPr>'
                    f'<w:t xml:space="preserve">{esc_h}</w:t></w:r></w:p>\n'
                )
            elif sec_type in ("subheading", "heading2"):
                esc_sh = xml_escape(sec_val)
                doc_xml.append(
                    f'<w:p><w:pPr><w:spacing w:before="160" w:after="60"/></w:pPr>'
                    f'<w:r><w:rPr><w:b/><w:sz w:val="22"/><w:color w:val="1E3A8A"/></w:rPr>'
                    f'<w:t xml:space="preserve">{esc_sh}</w:t></w:r></w:p>\n'
                )
            elif sec_type == "paragraph":
                esc_p = xml_escape(sec_val)
                doc_xml.append(
                    f'<w:p><w:pPr><w:spacing w:before="40" w:after="100"/></w:pPr>'
                    f'<w:r><w:rPr><w:sz w:val="22"/><w:color w:val="000000"/></w:rPr>'
                    f'<w:t xml:space="preserve">{esc_p}</w:t></w:r></w:p>\n'
                )
            elif sec_type == "bullet":
                esc_b = xml_escape(sec_val)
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
                    is_h = r_i == 0
                    for cell in padded:
                        esc_c = xml_escape(cell)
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
