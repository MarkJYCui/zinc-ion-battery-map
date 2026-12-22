"""
Additive List Importer & Batch Processor for Autonomous ZIB Materials Acceleration Platform (MAP).
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Supports:
- File formats: .csv, .tsv, .xlsx, .txt, .json, .sdf
- Up to 5,000 additives with sub-second local RDKit parsing
- Automatic condition-aware deduplication and citation frequency tracking
- Smart column alias mapping without external AI calls
- Intelligent hybrid structure resolution:
    1. SMILES / SDF provided in file -> instant local RDKit validation (0 ms)
    2. Explicit nanomaterial/polymer blocklist (smiles=None)
    3. Curated ZIB additives dictionary lookup
    4. Smart NIH PubChem REST resolution with runtime disk caching
- Unified RDKit descriptors, domain-gated Delaney ESOL, and 6-salt compatibility via discovery.similarity
- Pure-Python template generation (.csv and .xlsx)
"""

import csv
import io
import json
import logging
import math
import re
import zipfile
import xml.etree.ElementTree as ET
from typing import List, Dict, Any, Tuple, Optional, Callable
from pathlib import Path
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from models import CandidateMolecule
from discovery.formula_utils import (
    get_chemical_formula,
    format_chem_formula,
    normalize_condition_key,
    parse_and_convert_concentration,
)
from discovery.similarity import (
    CURATED_ZIB_ADDITIVES,
    compute_mol_descriptors,
    assess_electrolyte_compatibility,
)
from discovery.pubchem_client import (
    PubChemClient,
    canonicalize_smiles,
    is_valid_smiles,
    is_non_small_molecule,
)
from export_engine import make_multi_sheet_xlsx

logger = logging.getLogger("AdditiveImporter")

# Security caps against malicious / zip-bomb XLSX archives
MAX_XLSX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MB total read budget
MAX_XLSX_ENTRY_BYTES = 20 * 1024 * 1024         # 20 MB per XML entry

# Explicitly unsupported binary/document extensions (never fall through to line-by-line text)
_UNSUPPORTED_BINARY_EXTENSIONS = frozenset({
    ".xls", ".mol", ".mol2", ".pdf", ".doc", ".docx", ".zip", ".gz", ".tar",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".webp",
    ".parquet", ".feather", ".pkl", ".pickle", ".h5", ".hdf5", ".exe", ".bin", ".mpr",
})

# Exact-match column alias mappings (normalized lowercase without whitespace/punctuation)
COLUMN_ALIASES = {
    "name": [
        "name", "additivename", "additive", "chemicalname", "compound",
        "compoundname", "molecule", "moleculename", "substance",
        "nom", "nomdeladditif", "添加剂", "添加剂名称", "化学品", "化合物",
    ],
    "concentration": [
        "concentration", "reportedconcentration", "reportedconcentrationmm",
        "concentrationmm", "conc", "concmm", "molarity", "molaritymm",
        "optimalconcentration", "concentrationrapportee", "浓度", "报告浓度", "浓度mm",
    ],
    "unit": [
        "unit", "concentrationunit", "concunit", "unite", "单位",
    ],
    "salt": [
        "baselinesalt", "baselineelectrolyte", "literaturebaselineelectrolyte",
        "parentelectrolyte", "electrolyte", "salt", "baseline",
        "electrolytedebase", "seldebase", "基准电解液", "文献基准电解液", "盐", "基准盐",
    ],
    "smiles": [
        "smiles", "canonicalsmiles", "isomericsmiles", "structure",
        "smilesstring", "smilesstructure", "structuresmiles", "smiles结构", "结构式",
    ],
    "formula": [
        "formula", "chemicalformula", "molecularformula", "conventionalformula",
        "structureformula", "structuralformula", "formule", "formulechimique", "化学式", "分子式",
    ],
    "mechanism": [
        "mechanism", "mechanisms", "reportedmechanisms", "function", "action",
        "mecanisme", "mecanismes", "作用机制", "机理",
    ],
}

# Tight fuzzy substring aliases (only unambiguous multi-word/specific stems; excludes
# overly generic words like 'value', 'name', 'structure', 'salt', 'electrolyte', 'baseline').
_FUZZY_COLUMN_ALIASES = {
    "name": [
        "additivename", "chemicalname", "compoundname", "moleculename", "nomdeladditif", "添加剂名称",
    ],
    "concentration": [
        "reportedconcentration", "optimalconcentration", "additiveconcentration",
        "concentrationmm", "concentrationrapportee", "concmm", "molarity", "报告浓度",
    ],
    "unit": [
        "concentrationunit", "concunit", "单位",
    ],
    "salt": [
        "baselineelectrolyte", "literaturebaselineelectrolyte", "parentelectrolyte",
        "baselinesalt", "electrolytedebase", "seldebase", "基准电解液", "文献基准电解液", "基准盐",
    ],
    "smiles": [
        "canonicalsmiles", "isomericsmiles", "smilesstring", "smilesstructure", "structuresmiles", "smiles",
    ],
    "formula": [
        "chemicalformula", "molecularformula", "conventionalformula", "structureformula",
        "structuralformula", "formulechimique", "formula", "化学式", "分子式",
    ],
    "mechanism": [
        "reportedmechanisms", "mechanisms", "mechanism", "mecanisme", "作用机制", "机理",
    ],
}

# Headers explicitly excluded from fuzzy matching to prevent scientific column mis-mapping
_EXCLUDED_FUZZY_HEADERS = frozenset({
    "phvalue", "targetvalue", "saltconcentration", "electrolyteconcentration",
    "saltmolarity", "electrolytemolarity", "electrolytename", "saltname",
})


def _clean_opt_str(val: Any) -> str:
    """Safely coerce an optional cell/JSON value to a stripped string without 'None'/'nan' leakage."""
    if val is None or isinstance(val, bool):
        return ""
    if isinstance(val, float) and not math.isfinite(val):
        return ""
    s = str(val).strip()
    if s.lower() in ("none", "null", "nan", "<na>", "nat"):
        return ""
    return s


def normalize_header(header: str) -> str:
    """Normalize a header string by removing non-alphanumeric chars and lowering case."""
    if not header:
        return ""
    return re.sub(r'[\s_\-\(\)\[\]/\\.,;:\"\'#]', '', str(header).lower())


def resolve_column_name(header: str) -> Optional[str]:
    """Map a raw column header to a canonical field key (name, concentration, unit, salt, smiles, formula, mechanism)."""
    clean = normalize_header(header)
    if not clean:
        return None

    # Pass 1: Exact match against alias list
    for canonical, aliases in COLUMN_ALIASES.items():
        if clean in aliases:
            return canonical

    if clean in _EXCLUDED_FUZZY_HEADERS:
        return None

    # Pass 2: Tight fuzzy substring match on unambiguous stems (prefer longest match)
    best_match = None
    best_len = 0
    for canonical, aliases in _FUZZY_COLUMN_ALIASES.items():
        for a in aliases:
            if a in clean and len(a) > best_len:
                best_match = canonical
                best_len = len(a)
    return best_match


def _col_ref_to_index(cell_ref: Optional[str]) -> Optional[int]:
    """Convert an Excel A1-style cell coordinate (e.g. 'D2', 'AA10') to a 0-based column index."""
    if not cell_ref:
        return None
    m = re.match(r'^([A-Za-z]+)\d+$', cell_ref.strip())
    if not m:
        return None
    col_str = m.group(1).upper()
    idx = 0
    for ch in col_str:
        idx = idx * 26 + (ord(ch) - ord('A') + 1)
    return idx - 1


def _safe_read_zip_xml(z: zipfile.ZipFile, member: str, budget: List[int]) -> ET.Element:
    """Read and parse an XML member from a ZIP archive with uncompressed size & XXE guards."""
    info = z.getinfo(member)
    if info.file_size > MAX_XLSX_ENTRY_BYTES:
        raise ValueError(f"XLSX XML entry '{member}' exceeds maximum allowed uncompressed size ({MAX_XLSX_ENTRY_BYTES} bytes).")
    if budget[0] + info.file_size > MAX_XLSX_UNCOMPRESSED_BYTES:
        raise ValueError(f"XLSX workbook exceeds total uncompressed size cap ({MAX_XLSX_UNCOMPRESSED_BYTES} bytes).")

    # Stream bounded chunks rather than trusting zip header file_size blindly
    chunks = []
    total_read = 0
    with z.open(info, "r") as stream:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > MAX_XLSX_ENTRY_BYTES or budget[0] + total_read > MAX_XLSX_UNCOMPRESSED_BYTES:
                raise ValueError(f"XLSX XML entry '{member}' exceeded decompressed size cap.")
            chunks.append(chunk)
    budget[0] += total_read
    raw_bytes = b"".join(chunks)

    # Guard against DTD / entity-expansion attacks
    head_upper = raw_bytes[:4096].upper()
    if b"<!DOCTYPE" in head_upper or b"<!ENTITY" in head_upper:
        raise ValueError(f"Unsafe XML DOCTYPE/ENTITY declaration rejected in '{member}'.")

    return ET.fromstring(raw_bytes)


def _locate_first_sheet_path(z: zipfile.ZipFile, budget: List[int]) -> Optional[str]:
    """Locate the true first worksheet path using xl/workbook.xml + rels, falling back to numeric sheet order."""
    names = set(z.namelist())
    if "xl/workbook.xml" in names and "xl/_rels/workbook.xml.rels" in names:
        try:
            wb_root = _safe_read_zip_xml(z, "xl/workbook.xml", budget)
            rels_root = _safe_read_zip_xml(z, "xl/_rels/workbook.xml.rels", budget)

            rid_to_target: Dict[str, str] = {}
            for rel in rels_root.iter():
                if rel.tag.endswith("Relationship"):
                    rid = rel.get("Id")
                    target = rel.get("Target")
                    if rid and target:
                        rid_to_target[rid] = target

            r_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
            for el in wb_root.iter():
                if el.tag.endswith("sheet"):
                    rid = el.get(r_ns) or el.get("r:id") or el.get("id")
                    if rid and rid in rid_to_target:
                        target = rid_to_target[rid].lstrip("/")
                        if not target.startswith("xl/"):
                            target = f"xl/{target}"
                        if target in names:
                            return target
        except Exception as e:
            logger.debug(f"workbook.xml sheet order resolution fallback: {e}")

    sheet_files = [
        f for f in z.namelist()
        if f.startswith("xl/worksheets/sheet") and f.endswith(".xml")
    ]
    if not sheet_files:
        return None

    def _sheet_num(path: str) -> Tuple[int, str]:
        m = re.search(r"sheet(\d+)\.xml$", path)
        return (int(m.group(1)) if m else 999999, path)

    sheet_files.sort(key=_sheet_num)
    return sheet_files[0]


def read_xlsx_bytes(file_bytes: bytes) -> List[List[str]]:
    """
    Parse a Microsoft Excel .xlsx workbook safely in pure Python.
    - Enforces uncompressed zip-bomb size limits and XML DOCTYPE/ENTITY guards.
    - Follows workbook.xml sheet order (never lexicographical sheet10 < sheet2).
    - Preserves sparse column coordinates via cell 'r' attributes (never shifts columns left).
    - Reads both plain and rich-text <is><r><t>...</t></r></is> inline strings & shared strings.
    """
    rows_data: List[List[str]] = []
    budget = [0]
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as z:
            ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
            shared_strings: List[str] = []
            if "xl/sharedStrings.xml" in z.namelist():
                ss_root = _safe_read_zip_xml(z, "xl/sharedStrings.xml", budget)
                for si in ss_root.iter(f"{ns}si"):
                    texts = [t.text or "" for t in si.iter(f"{ns}t")]
                    shared_strings.append("".join(texts))

            first_sheet = _locate_first_sheet_path(z, budget)
            if not first_sheet:
                return []

            root = _safe_read_zip_xml(z, first_sheet, budget)
            raw_rows: List[Dict[int, str]] = []
            max_col_seen = -1

            for row in root.iter(f"{ns}row"):
                row_map: Dict[int, str] = {}
                next_col = 0
                for c in row.findall(f"{ns}c"):
                    col_idx = _col_ref_to_index(c.get("r"))
                    if col_idx is None:
                        col_idx = next_col
                    next_col = col_idx + 1

                    t = c.get("t")
                    val = ""
                    if t == "inlineStr":
                        is_el = c.find(f"{ns}is")
                        if is_el is not None:
                            # Collect all <t> descendants to support both <is><t> and rich-text <is><r><t>
                            val = "".join(t_el.text or "" for t_el in is_el.iter(f"{ns}t"))
                    elif t == "s":
                        v_el = c.find(f"{ns}v")
                        if v_el is not None and v_el.text and v_el.text.strip().isdigit():
                            idx = int(v_el.text.strip())
                            val = shared_strings[idx] if idx < len(shared_strings) else ""
                    elif t == "b":
                        v_el = c.find(f"{ns}v")
                        val = "TRUE" if (v_el is not None and v_el.text == "1") else "FALSE"
                    else:
                        v_el = c.find(f"{ns}v")
                        val = v_el.text if (v_el is not None and v_el.text) else ""

                    cleaned_val = str(val).strip()
                    if cleaned_val:
                        row_map[col_idx] = cleaned_val
                        if col_idx > max_col_seen:
                            max_col_seen = col_idx

                if row_map:
                    raw_rows.append(row_map)

            if max_col_seen >= 0:
                width = max_col_seen + 1
                for row_map in raw_rows:
                    rows_data.append([row_map.get(i, "") for i in range(width)])
    except Exception as e:
        logger.warning(f"pure-Python read_xlsx_bytes failed: {e}")
    return rows_data


def _parse_sdf_bytes(file_bytes: bytes, filename: str, max_mols: int = 5000) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse an uploaded .sdf structure file safely using RDKit ForwardSDMolSupplier."""
    records: List[Dict[str, Any]] = []
    notices: List[str] = []
    skipped_invalid = 0
    try:
        supplier = Chem.ForwardSDMolSupplier(io.BytesIO(file_bytes), sanitize=True, removeHs=False)
        for idx, mol in enumerate(supplier, start=1):
            if len(records) >= max_mols:
                notices.append(f"SDF parser reached cap of {max_mols} valid structures in '{filename}'.")
                break
            if mol is None or mol.GetNumAtoms() == 0:
                skipped_invalid += 1
                continue
            smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            props = mol.GetPropsAsDict()
            rec: Dict[str, Any] = {"smiles": smi}
            for k, v in props.items():
                can_k = resolve_column_name(str(k))
                cleaned_v = _clean_opt_str(v)
                if not cleaned_v:
                    continue
                if can_k and can_k not in rec:
                    rec[can_k] = cleaned_v
            title = _clean_opt_str(mol.GetProp("_Name") if mol.HasProp("_Name") else "")
            if not rec.get("name"):
                rec["name"] = title or f"SDF_Molecule_{idx}"
            records.append(rec)
    except Exception as e:
        notices.append(f"SDF parsing error for '{filename}': {e}")
        return [], notices

    if skipped_invalid > 0:
        notices.append(f"Skipped {skipped_invalid} invalid/unsanitizable SDF record(s) in '{filename}'.")
    if not records:
        notices.append(f"No valid chemical structures found in SDF file '{filename}'.")
    else:
        notices.append(f"Parsed {len(records)} chemical structures from SDF file '{filename}'.")
    return records, notices


def _looks_like_delimited_txt(lines: List[str]) -> Optional[str]:
    """
    Determine whether a .txt file is genuinely a delimited table rather than a plain list
    of IUPAC chemical names containing locant commas (e.g. '1,3-Dimethyl-2-imidazolidinone',
    'N,N'-methylenebis(acrylamide)'). Returns the detected delimiter ('\\t', ';', ',') or None.
    """
    sample = [ln for ln in lines[:20] if ln and not ln.startswith("#")]
    if not sample:
        return None

    for sep in ("\t", ";"):
        counts = [ln.count(sep) for ln in sample]
        if counts[0] >= 1 and sum(1 for c in counts if c == counts[0]) >= max(1, int(0.8 * len(counts))):
            return sep

    # For commas in .txt: require either a clear header row (>= 2 recognized column aliases)
    # OR consistent multi-column rows whose commas are NOT IUPAC chemical-name commas.
    first_cells = [c.strip() for c in next(csv.reader([sample[0]]))]
    if len(first_cells) >= 2:
        recognized = sum(1 for c in first_cells if resolve_column_name(c) is not None)
        if recognized >= 2:
            return ","

    # Check if commas look like IUPAC locant commas (e.g., '1,3-...', 'N,N'...', '2,2'-...')
    iupac_comma_re = re.compile(r"(?:\d,\d|[A-Za-z],[A-Za-z][′'\-]|,\s*\d+[-–])")
    if len(sample) >= 2:
        parsed_lens = [len(next(csv.reader([ln]))) for ln in sample]
        if (
            parsed_lens[0] >= 2
            and all(n == parsed_lens[0] for n in parsed_lens)
            and not any(iupac_comma_re.search(ln) for ln in sample)
        ):
            # Confirm second column looks like concentration, salt, or SMILES (not IUPAC fragments)
            second_vals = [next(csv.reader([ln]))[1].strip() for ln in sample]
            has_structured_col2 = any(
                re.search(r"\d", v) or is_valid_smiles(v) or "zn" in v.lower()
                for v in second_vals
            )
            if has_structured_col2:
                return ","

    return None


def _split_plain_txt_line(line: str) -> List[str]:
    """
    Split a plain .txt line into optional columns while preserving IUPAC chemical names
    with embedded commas (e.g. '1,3-Dimethyl-2-imidazolidinone' or 'N,N'-methylenebis(acrylamide)').
    """
    if "\t" in line:
        return [p.strip() for p in line.split("\t") if p.strip()]
    if ";" in line:
        return [p.strip() for p in line.split(";") if p.strip()]

    # Only split on comma if the trailing field clearly looks like a concentration, salt, or SMILES
    if "," in line:
        iupac_comma_re = re.compile(r"(?:\d,\d|\b[NO],|[A-Za-z],[A-Za-z][′'\-])")
        if not iupac_comma_re.search(line):
            parts = [p.strip() for p in next(csv.reader([line])) if p.strip()]
            if len(parts) >= 2 and (
                re.search(r"\d", parts[1]) or is_valid_smiles(parts[1]) or "zn" in parts[1].lower()
            ):
                return parts
    return [line.strip()]


def parse_additive_file(file_bytes: bytes, filename: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Parse an uploaded additive file (.csv, .tsv, .xlsx, .txt, .json, .sdf).
    Rejects unsupported binary formats (.xls, .pdf, etc.) gracefully with clear notices.
    Returns (raw_records, notices).
    """
    notices: List[str] = []
    records: List[Dict[str, Any]] = []
    fname_lower = filename.lower().strip()
    ext = Path(fname_lower).suffix

    # 0. Explicit rejection for legacy .xls and other unsupported binary formats
    if ext == ".xls":
        notices.append(
            f"Legacy binary .xls format ('{filename}') is not supported. "
            "Please re-save the workbook as .xlsx or .csv and upload again."
        )
        return [], notices

    if ext == ".sdf":
        return _parse_sdf_bytes(file_bytes, filename)

    if ext in _UNSUPPORTED_BINARY_EXTENSIONS:
        notices.append(
            f"Unsupported file format '{ext}' for '{filename}'. "
            "Supported formats: .csv, .tsv, .xlsx, .txt, .json, .sdf."
        )
        return [], notices

    # 1. JSON Format
    if fname_lower.endswith(".json"):
        try:
            content = json.loads(file_bytes.decode("utf-8", errors="replace"))
            items = []
            if isinstance(content, list):
                items = content
            elif isinstance(content, dict):
                items = content.get("additives") or content.get("data") or content.get("candidates") or [content]

            for it in items:
                if not isinstance(it, dict):
                    continue
                mapped: Dict[str, Any] = {}
                for k, v in it.items():
                    can_key = resolve_column_name(str(k))
                    target_key = can_key if can_key else str(k)
                    if v is None:
                        mapped[target_key] = None
                    elif isinstance(v, (int, float)) and not isinstance(v, bool):
                        mapped[target_key] = v
                    else:
                        cleaned = _clean_opt_str(v)
                        mapped[target_key] = cleaned if cleaned else None
                if _clean_opt_str(mapped.get("name")):
                    mapped["name"] = _clean_opt_str(mapped.get("name"))
                    records.append(mapped)
            notices.append(f"Parsed {len(records)} JSON items from '{filename}'.")
            return records, notices
        except Exception as e:
            notices.append(f"JSON parsing error: {e}")
            return [], notices

    # 2. Excel .xlsx Format
    if fname_lower.endswith(".xlsx"):
        rows = read_xlsx_bytes(file_bytes)
        if not rows:
            # Optional openpyxl read-only fallback (closed cleanly in finally)
            wb = None
            try:
                import openpyxl
                wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
                ws = wb.active
                if ws is not None:
                    for row_vals in ws.iter_rows(values_only=True):
                        str_row = [_clean_opt_str(v) for v in row_vals]
                        if any(str_row):
                            rows.append(str_row)
            except Exception as e:
                logger.debug(f"openpyxl fallback failed for '{filename}': {e}")
            finally:
                if wb is not None:
                    try:
                        wb.close()
                    except Exception:
                        pass

        if not rows or len(rows) < 2:
            notices.append("Excel file is empty or missing a header row with data.")
            return [], notices

        headers = [_clean_opt_str(h) for h in rows[0]]
        col_mapping = {idx: resolve_column_name(h) for idx, h in enumerate(headers)}
        name_col_idx = next((idx for idx, k in col_mapping.items() if k == "name"), 0)

        for row in rows[1:]:
            rec: Dict[str, Any] = {}
            for idx, val in enumerate(row):
                key = col_mapping.get(idx)
                cleaned_val = _clean_opt_str(val)
                if key and cleaned_val:
                    rec[key] = cleaned_val
            if "name" not in rec and len(row) > name_col_idx:
                fallback_name = _clean_opt_str(row[name_col_idx])
                if fallback_name:
                    rec["name"] = fallback_name
            if rec.get("name"):
                records.append(rec)
        notices.append(f"Parsed {len(records)} rows from Excel file '{filename}'.")
        return records, notices

    # 3. CSV / TSV / TXT
    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1", errors="replace")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        notices.append("File is empty.")
        return [], notices

    detected_sep: Optional[str] = None
    if ext == ".csv":
        detected_sep = ","
    elif ext == ".tsv":
        detected_sep = "\t"
    else:
        detected_sep = _looks_like_delimited_txt(lines)

    if detected_sep is not None:
        bad_lines_count = 0
        try:
            def _on_bad_line(_bad_line):
                nonlocal bad_lines_count
                bad_lines_count += 1
                return None

            df = pd.read_csv(
                io.StringIO(text),
                sep=detected_sep,
                engine="python",
                on_bad_lines=_on_bad_line,
                dtype=str,
                keep_default_na=True,
            )
            col_mapping = {col: resolve_column_name(str(col)) for col in df.columns}
            name_col = next((col for col, k in col_mapping.items() if k == "name"), None)
            if not name_col and len(df.columns) > 0:
                name_col = df.columns[0]
                col_mapping[name_col] = "name"

            for _, row in df.iterrows():
                rec = {}
                for col in df.columns:
                    k = col_mapping.get(col)
                    val = row[col]
                    if pd.notna(val):
                        cleaned = _clean_opt_str(val)
                        if cleaned:
                            rec[k if k else str(col)] = cleaned
                if rec.get("name"):
                    records.append(rec)

            msg = f"Parsed {len(records)} tabular records from '{filename}'."
            if bad_lines_count > 0:
                msg += f" Skipped {bad_lines_count} malformed row(s)."
            notices.append(msg)
            return records, notices
        except Exception as e:
            notices.append(f"Delimited table parsing fallback: {e}")

    # 4. Fallback for plain .txt (one additive per line; preserves IUPAC commas)
    for line in lines:
        if line.startswith("#") or line.lower().startswith("additive name"):
            continue
        parts = _split_plain_txt_line(line)
        if not parts:
            continue
        name_val = parts[0]
        conc_raw: Optional[str] = parts[1] if len(parts) > 1 and parts[1].strip() else None
        salt_val = parts[2].strip() if len(parts) > 2 and parts[2].strip() else "Unspecified / Not reported"
        smi_val = parts[3].strip() if len(parts) > 3 else ""
        records.append({
            "name": name_val,
            "concentration": conc_raw,
            "salt": salt_val,
            "smiles": smi_val,
        })

    notices.append(f"Parsed {len(records)} additives line-by-line from '{filename}'.")
    return records, notices


def deduplicate_and_resolve_additives(
    raw_records: List[Dict[str, Any]],
    max_limit: int = 5000,
    resolve_pubchem: bool = True,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[List[CandidateMolecule], Dict[str, Any]]:
    """
    Resolve structure & MW before condition-aware deduplication, enforce the 5,000 capacity
    guardrail, and compute unified RDKit descriptors, domain-gated Delaney ESOL, and 6-salt
    electrolyte compatibility via discovery.similarity.
    Returns (candidate_molecules, summary_stats).
    """
    pubchem_client = PubChemClient() if resolve_pubchem else None
    curated_map = {
        re.sub(r'[\s_\-\(\)\[\]/\\.,;:\"\'#]', '', a["name"].lower()): a
        for a in CURATED_ZIB_ADDITIVES
        if not a.get("is_polymer") and (a.get("smiles") or "").strip()
    }

    # Cache structure resolution per (provided_smiles, normalized_name) so duplicate rows
    # only invoke RDKit / curated / PubChem resolution once.
    resolution_cache: Dict[Tuple[str, str], Tuple[Optional[Chem.Mol], str, bool]] = {}
    pubchem_lookups_count = 0

    def _resolve_structure(c_name: str, provided_smiles: str) -> Tuple[Optional[Chem.Mol], str]:
        nonlocal pubchem_lookups_count
        cache_k = (provided_smiles, c_name.lower())
        if cache_k in resolution_cache:
            mol_cached, smi_cached, _ = resolution_cache[cache_k]
            return mol_cached, smi_cached

        mol = None
        final_smi = ""
        used_pubchem = False

        # 1. Explicit valid SMILES provided in file
        if provided_smiles and is_valid_smiles(provided_smiles):
            can = canonicalize_smiles(provided_smiles)
            if can:
                mol = Chem.MolFromSmiles(can, sanitize=True)
                final_smi = can if mol is not None else ""

        # 2. Blocklist check for nanomaterials/polymers/minerals (only when valid SMILES wasn't explicitly supplied)
        if mol is None and is_non_small_molecule(c_name):
            resolution_cache[cache_k] = (None, "", False)
            return None, ""

        # 3. Curated ZIB Additives lookup (exact + stripped trailing parenthetical)
        if mol is None:
            norm_name_lookup = re.sub(r'[\s_\-\(\)\[\]/\\.,;:\"\'#]', '', c_name.lower())
            if norm_name_lookup in curated_map:
                cand_smi = curated_map[norm_name_lookup]["smiles"]
                mol = Chem.MolFromSmiles(cand_smi, sanitize=True)
                final_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol else ""

        if mol is None:
            clean_base_norm = re.sub(
                r'[\s_\-\(\)\[\]/\\.,;:\"\'#]', '',
                re.sub(r'\s*\([^)]*\)\s*$', '', c_name).lower(),
            )
            if clean_base_norm in curated_map:
                cand_smi = curated_map[clean_base_norm]["smiles"]
                mol = Chem.MolFromSmiles(cand_smi, sanitize=True)
                final_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol else ""

        # 4. PubChem resolution for unfamiliar small-molecule names
        if mol is None and pubchem_client is not None:
            resolved_smi = pubchem_client.name_to_smiles(c_name)
            if resolved_smi and is_valid_smiles(resolved_smi):
                can = canonicalize_smiles(resolved_smi)
                if can:
                    mol = Chem.MolFromSmiles(can, sanitize=True)
                    if mol is not None and mol.GetNumAtoms() > 0:
                        final_smi = can
                        used_pubchem = True
                        pubchem_lookups_count += 1

        resolution_cache[cache_k] = (mol, final_smi, used_pubchem)
        return mol, final_smi

    unique_candidates: Dict[str, Dict[str, Any]] = {}
    citation_counts: Dict[str, int] = {}
    total_parsed = len(raw_records)
    skipped_rows = 0

    # Stage 1: Resolve structure & MW FIRST, convert concentration with MW, then deduplicate with unit-aware key
    for rec in raw_records:
        raw_name = _clean_opt_str(rec.get("name"))
        if not raw_name or len(raw_name) < 2:
            skipped_rows += 1
            continue

        raw_smiles = _clean_opt_str(rec.get("smiles"))
        raw_formula = _clean_opt_str(rec.get("formula"))
        raw_mech = _clean_opt_str(rec.get("mechanism"))
        raw_unit = _clean_opt_str(rec.get("unit"))

        raw_salt_in = _clean_opt_str(rec.get("salt"))
        if not raw_salt_in or "unspecified" in raw_salt_in.lower() or "not reported" in raw_salt_in.lower():
            raw_salt = "Unspecified / Not reported"
        else:
            raw_salt = raw_salt_in

        mol, resolved_smiles = _resolve_structure(raw_name, raw_smiles)
        mw_pre = float(Descriptors.MolWt(mol)) if mol is not None else 0.0

        raw_conc = rec.get("concentration")
        conc_val: Optional[float] = None
        unit_val: Optional[str] = None
        if raw_conc is not None and _clean_opt_str(raw_conc) != "":
            conv_v, conv_u, _is_molar = parse_and_convert_concentration(
                raw_conc,
                unit=raw_unit if raw_unit else None,
                mw=mw_pre if mw_pre > 0.0 else None,
                raw_text=str(raw_conc),
            )
            if conv_v is not None:
                conc_val = conv_v
                unit_val = conv_u

        cond_key = normalize_condition_key(raw_name, conc_val, raw_salt, unit=unit_val)
        citation_counts[cond_key] = citation_counts.get(cond_key, 0) + 1

        if cond_key in unique_candidates:
            continue

        unique_candidates[cond_key] = {
            "name": raw_name,
            "conc": conc_val,
            "unit": unit_val,
            "salt": raw_salt,
            "smiles": resolved_smiles,
            "mol": mol,
            "formula": raw_formula,
            "mechanism": raw_mech,
        }

    # Apply 5,000 capacity guardrail
    all_keys = list(unique_candidates.keys())
    truncated = False
    if len(all_keys) > max_limit:
        all_keys = all_keys[:max_limit]
        truncated = True

    candidate_molecules: List[CandidateMolecule] = []

    for idx, key in enumerate(all_keys):
        item = unique_candidates[key]
        c_name = item["name"]
        if progress_callback:
            try:
                progress_callback(idx + 1, len(all_keys), c_name)
            except Exception:
                pass

        mol = item["mol"]
        c_smiles = item["smiles"]
        c_formula = item["formula"]
        c_salt = item["salt"]
        c_conc = item["conc"]
        c_unit = item["unit"]
        c_mech = item["mechanism"]
        citations = citation_counts.get(key, 1)

        # Unified RDKit descriptors, domain-gated ESOL, and 6-salt compatibility
        if mol is not None:
            desc = compute_mol_descriptors(mol)
            mw = desc["molecular_weight"]
            logp = desc["logp"]
            tpsa = desc["tpsa"]
            hbd = desc["hbd"]
            hba = desc["hba"]
            rot_bonds = desc["rotatable_bonds"]
            esol = desc["logs"]  # Already gated via is_esol_applicable
            esol_ok = desc["esol_applicable"]
            esol_reason = desc["esol_reason"]
            if not c_formula:
                c_formula = get_chemical_formula(c_smiles, c_name)
            compat_note, compat_breakdown = assess_electrolyte_compatibility(
                mol=mol,
                baseline_electrolyte=c_salt,
            )
            if not esol_ok:
                sdl_notes = (
                    f"Uploaded formulation candidate. Baseline: {c_salt}. "
                    f"Outside ESOL domain ({esol_reason}); verify experimental solubility."
                )
            else:
                sdl_notes = f"Uploaded formulation candidate. Baseline: {c_salt}."
        else:
            mw = 0.0
            logp = 0.0
            tpsa = 0.0
            hbd = 0
            hba = 0
            rot_bonds = 0
            esol = None
            if not c_formula:
                c_formula = get_chemical_formula("", c_name)
            compat_note = "Unassessed (chemical structure not provided)"
            compat_breakdown = None
            sdl_notes = f"Uploaded formulation candidate. Baseline: {c_salt}."

        notes = f"User uploaded additive. Reported in {citations} citation(s)."
        if citations > 1:
            notes += f" Highly cited chemistry ({citations}x mentions)."

        mechs = [m.strip() for m in re.split(r'[,;]', c_mech) if m.strip()] if c_mech else []
        mech_summary = ", ".join(mechs) if mechs else "Unspecified / Not reported"

        cand = CandidateMolecule(
            name=c_name,
            smiles=c_smiles or "",
            similarity_score=1.0,
            similarity_metric="User Uploaded Additive",
            molecular_weight=mw,
            logp=logp,
            logs=esol,
            tpsa=tpsa,
            hbd=hbd,
            hba=hba,
            rotatable_bonds=rot_bonds,
            rationale=notes,
            sdl_formulation_notes=sdl_notes,
            parent_baseline_electrolyte=c_salt,
            electrolyte_compatibility_note=compat_note,
            electrolyte_compatibility_breakdown=compat_breakdown,
            chemical_formula=c_formula,
            reported_concentration=c_conc,
            reported_concentration_unit=c_unit if c_conc is not None else None,
            reported_mechanisms=mechs,
            mechanism_summary=mech_summary,
            is_literature_additive=True,
            citation_count=citations,
        )
        candidate_molecules.append(cand)

    stats = {
        "total_records_parsed": total_parsed,
        "unique_additives_count": len(candidate_molecules),
        "skipped_rows": skipped_rows,
        "truncated": truncated,
        "max_limit": max_limit,
        "pubchem_resolved": pubchem_lookups_count,
    }
    return candidate_molecules, stats


def generate_template_csv() -> bytes:
    """Generate standard CSV template for user additive uploads."""
    rows = [
        "Additive Name,Reported Concentration (mM),Baseline Electrolyte,SMILES,Chemical Formula,Mechanisms",
        "Trehalose,25.0,2 M ZnSO4,OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O,C12H22O11,Solvation sheath modulation; Dendrite suppression",
        "Glycine,30.0,2 M ZnSO4,NCC(=O)O,C2H5NO2,SEI film formation; Corrosion inhibition",
        "Thiourea,10.0,2 M ZnSO4,C(=S)(N)N,CH4N2S,Zincophilic adsorption; HER suppression",
        "D-Sorbitol,20.0,2 M ZnSO4,O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO,C6H14O6,Hydrogen bond network reconstruction",
    ]
    return "\n".join(rows).encode("utf-8")


def generate_template_xlsx() -> bytes:
    """Generate standard Excel .xlsx template for user additive uploads."""
    sheet_data = [
        ["Additive Name", "Reported Concentration (mM)", "Baseline Electrolyte", "SMILES", "Chemical Formula", "Mechanisms"],
        ["Trehalose", 25.0, "2 M ZnSO4", "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O", "C12H22O11", "Solvation sheath modulation; Dendrite suppression"],
        ["Glycine", 30.0, "2 M ZnSO4", "NCC(=O)O", "C2H5NO2", "SEI film formation; Corrosion inhibition"],
        ["Thiourea", 10.0, "2 M ZnSO4", "C(=S)(N)N", "CH4N2S", "Zincophilic adsorption; HER suppression"],
        ["D-Sorbitol", 20.0, "2 M ZnSO4", "O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO", "C6H14O6", "Hydrogen bond network reconstruction"],
    ]
    return make_multi_sheet_xlsx({"ZIB_Additives_Template": sheet_data})
