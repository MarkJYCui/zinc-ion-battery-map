"""
Additive List Importer & Batch Processor for Autonomous ZIB Materials Acceleration Platform (MAP).
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Supports:
- File formats: .csv, .tsv, .xlsx, .txt, .json, .sdf
- Up to 5,000 additives with sub-second local RDKit parsing
- Automatic condition-aware deduplication and citation frequency tracking
- Smart column alias mapping without external AI calls
- Intelligent hybrid structure resolution via ``discovery.chem.resolver``
- Unified RDKit descriptors, domain-gated Delaney ESOL, and 6-salt compatibility via ``discovery.similarity``
- Pure-Python template generation (.csv and .xlsx)
"""

from __future__ import annotations

from contextlib import nullcontext
import csv
import io
import json
import logging
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from core.xlsx_reader import (
    DEFAULT_MAX_ENTRY_BYTES as MAX_XLSX_ENTRY_BYTES,
    DEFAULT_MAX_TOTAL_BYTES as MAX_XLSX_UNCOMPRESSED_BYTES,
    read_xlsx_first_sheet_strings,
)
from discovery.chem.resolver import resolve_chemical_structure
from discovery.formula_utils import (
    get_chemical_formula,
    normalize_condition_key,
    parse_and_convert_concentration,
)
from discovery.pubchem_client import (
    PubChemClient,
    is_valid_smiles,
)
from discovery.similarity import (
    assess_electrolyte_compatibility,
    compute_mol_descriptors,
)
from exports.openxml import make_multi_sheet_xlsx
from models import CandidateMolecule

logger = logging.getLogger("AdditiveImporter")

# Explicitly unsupported binary/document extensions (never fall through to line-by-line text)
_UNSUPPORTED_BINARY_EXTENSIONS = frozenset({
    ".xls", ".mol", ".mol2", ".pdf", ".doc", ".docx", ".zip", ".gz", ".tar",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".webp",
    ".parquet", ".feather", ".pkl", ".pickle", ".h5", ".hdf5", ".exe", ".bin", ".mpr",
})

# Exact-match column alias mappings (normalized lowercase without whitespace/punctuation)
COLUMN_ALIASES: Dict[str, List[str]] = {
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
_FUZZY_COLUMN_ALIASES: Dict[str, List[str]] = {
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

_HEADER_STRIP_RE = re.compile(r"[\s_\-\(\)\[\]/\\.,;:\"\'#]")
_IUPAC_DELIM_COMMA_RE = re.compile(r"(?:\d,\d|[A-Za-z],[A-Za-z][′'\-]|,\s*\d+[-–])")
_IUPAC_PLAIN_COMMA_RE = re.compile(r"(?:\d,\d|\b[NO],|[A-Za-z],[A-Za-z][′'\-])")
_MECH_SPLIT_RE = re.compile(r"[,;]")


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
    return _HEADER_STRIP_RE.sub("", str(header).lower())


def resolve_column_name(header: str) -> Optional[str]:
    """Map a raw column header to a canonical field key (name, concentration, unit, salt, smiles, formula, mechanism)."""
    clean = normalize_header(header)
    if not clean:
        return None

    for canonical, aliases in COLUMN_ALIASES.items():
        if clean in aliases:
            return canonical

    if clean in _EXCLUDED_FUZZY_HEADERS:
        return None

    best_match: Optional[str] = None
    best_len = 0
    for canonical, aliases in _FUZZY_COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in clean and len(alias) > best_len:
                best_match = canonical
                best_len = len(alias)
    return best_match


def read_xlsx_bytes(file_bytes: bytes) -> List[List[str]]:
    """
    Parse a Microsoft Excel ``.xlsx`` workbook safely in pure Python via ``core.xlsx_reader``.

    Enforces uncompressed zip-bomb limits, XML DOCTYPE/ENTITY guards, ``workbook.xml`` sheet
    ordering, sparse column coordinate preservation, and rich-text inline/shared strings.
    """
    return read_xlsx_first_sheet_strings(
        file_bytes,
        max_entry_bytes=MAX_XLSX_ENTRY_BYTES,
        max_total_bytes=MAX_XLSX_UNCOMPRESSED_BYTES,
        raise_on_error=False,
    )


# ---------------------------------------------------------------------------
# Format-Specific Parsers
# ---------------------------------------------------------------------------

def _parse_sdf_bytes(
    file_bytes: bytes,
    filename: str,
    max_mols: int = 5000,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse an uploaded ``.sdf`` structure file safely using RDKit ``ForwardSDMolSupplier``."""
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
            smi = str(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
            props = mol.GetPropsAsDict()
            rec: Dict[str, Any] = {"smiles": smi}
            for k, v in props.items():
                can_k = resolve_column_name(str(k))
                cleaned_v = _clean_opt_str(v)
                if can_k and cleaned_v and can_k not in rec:
                    rec[can_k] = cleaned_v
            title = _clean_opt_str(mol.GetProp("_Name") if mol.HasProp("_Name") else "")
            if not rec.get("name"):
                rec["name"] = title or f"SDF_Molecule_{idx}"
            records.append(rec)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        notices.append(f"SDF parsing error for '{filename}': {exc}")
        return [], notices

    if skipped_invalid > 0:
        notices.append(f"Skipped {skipped_invalid} invalid/unsanitizable SDF record(s) in '{filename}'.")
    if not records:
        notices.append(f"No valid chemical structures found in SDF file '{filename}'.")
    else:
        notices.append(f"Parsed {len(records)} chemical structures from SDF file '{filename}'.")
    return records, notices


def _parse_json(file_bytes: bytes, filename: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse an uploaded ``.json`` additive list or wrapper object."""
    records: List[Dict[str, Any]] = []
    notices: List[str] = []
    try:
        content = json.loads(file_bytes.decode("utf-8", errors="replace"))
        if isinstance(content, list):
            items: List[Any] = content
        elif isinstance(content, dict):
            raw_items = content.get("additives") or content.get("data") or content.get("candidates")
            items = raw_items if isinstance(raw_items, list) else [content]
        else:
            items = []

        for item in items:
            if not isinstance(item, dict):
                continue
            mapped: Dict[str, Any] = {}
            for k, v in item.items():
                can_key = resolve_column_name(str(k))
                target_key = can_key if can_key else str(k)
                if v is None:
                    mapped[target_key] = None
                elif isinstance(v, (int, float)) and not isinstance(v, bool):
                    mapped[target_key] = v
                else:
                    cleaned = _clean_opt_str(v)
                    mapped[target_key] = cleaned if cleaned else None
            clean_name = _clean_opt_str(mapped.get("name"))
            if clean_name:
                mapped["name"] = clean_name
                records.append(mapped)
        notices.append(f"Parsed {len(records)} JSON items from '{filename}'.")
        return records, notices
    except (UnicodeDecodeError, ValueError, TypeError, KeyError) as exc:
        notices.append(f"JSON parsing error: {exc}")
        return [], notices


def _read_xlsx_with_openpyxl_fallback(file_bytes: bytes, filename: str) -> List[List[str]]:
    """Read an ``.xlsx`` workbook via pure-Python ``core.xlsx_reader``, falling back to read-only ``openpyxl``."""
    rows = read_xlsx_bytes(file_bytes)
    if rows:
        return rows

    wb: Any = None
    try:
        import openpyxl

        wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
        ws = wb.active
        if ws is not None:
            for row_vals in ws.iter_rows(values_only=True):
                str_row = [_clean_opt_str(v) for v in row_vals]
                if any(str_row):
                    rows.append(str_row)
    except (ImportError, OSError, ValueError, KeyError, zipfile.BadZipFile, ET.ParseError) as exc:
        logger.debug("openpyxl fallback failed for '%s': %s", filename, exc)
    finally:
        if wb is not None:
            try:
                wb.close()
            except (OSError, AttributeError) as close_exc:
                logger.debug("Failed to close openpyxl workbook for '%s': %s", filename, close_exc)
    return rows


def _parse_xlsx(file_bytes: bytes, filename: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse an uploaded ``.xlsx`` spreadsheet into canonical additive records."""
    rows = _read_xlsx_with_openpyxl_fallback(file_bytes, filename)
    if not rows or len(rows) < 2:
        return [], ["Excel file is empty or missing a header row with data."]

    headers = [_clean_opt_str(h) for h in rows[0]]
    col_mapping = {idx: resolve_column_name(h) for idx, h in enumerate(headers)}
    name_col_idx = next((idx for idx, k in col_mapping.items() if k == "name"), 0)

    records: List[Dict[str, Any]] = []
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

    return records, [f"Parsed {len(records)} rows from Excel file '{filename}'."]


def _looks_like_delimited_txt(lines: List[str]) -> Optional[str]:
    """
    Determine whether a ``.txt`` file is genuinely a delimited table rather than a plain list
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

    first_cells = [c.strip() for c in next(csv.reader([sample[0]]))]
    if len(first_cells) >= 2:
        recognized = sum(1 for c in first_cells if resolve_column_name(c) is not None)
        if recognized >= 2:
            return ","

    if len(sample) >= 2:
        parsed_lens = [len(next(csv.reader([ln]))) for ln in sample]
        if (
            parsed_lens[0] >= 2
            and all(n == parsed_lens[0] for n in parsed_lens)
            and not any(_IUPAC_DELIM_COMMA_RE.search(ln) for ln in sample)
        ):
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
    Split a plain ``.txt`` line into optional columns while preserving IUPAC chemical names
    with embedded commas (e.g. '1,3-Dimethyl-2-imidazolidinone' or 'N,N'-methylenebis(acrylamide)').
    """
    if "\t" in line:
        return [p.strip() for p in line.split("\t") if p.strip()]
    if ";" in line:
        return [p.strip() for p in line.split(";") if p.strip()]

    if "," in line and not _IUPAC_PLAIN_COMMA_RE.search(line):
        parts = [p.strip() for p in next(csv.reader([line])) if p.strip()]
        if len(parts) >= 2 and (
            re.search(r"\d", parts[1]) or is_valid_smiles(parts[1]) or "zn" in parts[1].lower()
        ):
            return parts
    return [line.strip()]


def _parse_delimited(
    text: str,
    filename: str,
    sep: str,
) -> Tuple[Optional[List[Dict[str, Any]]], List[str]]:
    """Parse a delimited CSV/TSV/TXT table via pandas; returns ``(None, notices)`` on parser fallback."""
    bad_lines_count = 0

    def _on_bad_line(_bad_line: List[str]) -> Optional[List[str]]:
        nonlocal bad_lines_count
        bad_lines_count += 1
        return None

    try:
        df = pd.read_csv(
            io.StringIO(text),
            sep=sep,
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

        records: List[Dict[str, Any]] = []
        for _, row in df.iterrows():
            rec: Dict[str, Any] = {}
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
        return records, [msg]
    except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error, ValueError, KeyError, TypeError, OSError) as exc:
        return None, [f"Delimited table parsing fallback: {exc}"]


def _parse_plain_txt(lines: List[str], filename: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse a plain ``.txt`` additive list line-by-line while preserving IUPAC commas."""
    records: List[Dict[str, Any]] = []
    for line in lines:
        if line.startswith("#") or line.lower().startswith("additive name"):
            continue
        parts = _split_plain_txt_line(line)
        if not parts:
            continue
        records.append({
            "name": parts[0],
            "concentration": parts[1] if len(parts) > 1 and parts[1].strip() else None,
            "salt": parts[2].strip() if len(parts) > 2 and parts[2].strip() else "Unspecified / Not reported",
            "smiles": parts[3].strip() if len(parts) > 3 else "",
        })
    return records, [f"Parsed {len(records)} additives line-by-line from '{filename}'."]


def parse_additive_file(file_bytes: bytes, filename: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Parse an uploaded additive file (``.csv``, ``.tsv``, ``.xlsx``, ``.txt``, ``.json``, ``.sdf``).
    Rejects unsupported binary formats (``.xls``, ``.pdf``, etc.) gracefully with clear notices.
    Returns ``(raw_records, notices)``.
    """
    fname_lower = filename.lower().strip()
    ext = Path(fname_lower).suffix

    if ext == ".xls":
        return [], [
            f"Legacy binary .xls format ('{filename}') is not supported. "
            "Please re-save the workbook as .xlsx or .csv and upload again."
        ]
    if ext == ".sdf":
        return _parse_sdf_bytes(file_bytes, filename)
    if ext in _UNSUPPORTED_BINARY_EXTENSIONS:
        return [], [
            f"Unsupported file format '{ext}' for '{filename}'. "
            "Supported formats: .csv, .tsv, .xlsx, .txt, .json, .sdf."
        ]
    if fname_lower.endswith(".json"):
        return _parse_json(file_bytes, filename)
    if fname_lower.endswith(".xlsx"):
        return _parse_xlsx(file_bytes, filename)

    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1", errors="replace")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return [], ["File is empty."]

    detected_sep: Optional[str] = "," if ext == ".csv" else ("\t" if ext == ".tsv" else _looks_like_delimited_txt(lines))
    notices: List[str] = []
    if detected_sep is not None:
        delim_records, delim_notices = _parse_delimited(text, filename, detected_sep)
        notices.extend(delim_notices)
        if delim_records is not None:
            return delim_records, notices

    plain_records, plain_notices = _parse_plain_txt(lines, filename)
    notices.extend(plain_notices)
    return plain_records, notices


# ---------------------------------------------------------------------------
# Structure Resolution, Condition-Aware Deduplication & Candidate Assembly
# ---------------------------------------------------------------------------

def _normalize_salt_value(raw_val: Any) -> str:
    salt_in = _clean_opt_str(raw_val)
    if not salt_in or "unspecified" in salt_in.lower() or "not reported" in salt_in.lower():
        return "Unspecified / Not reported"
    return salt_in


def _collect_unique_records(
    raw_records: List[Dict[str, Any]],
    *,
    resolve_pubchem: bool,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int], int, int]:
    """
    Stage 1: Resolve chemical structure & MW before concentration conversion, then deduplicate
    with a unit-aware condition key while counting citation frequencies.
    """
    resolution_cache: Dict[Tuple[str, str], Tuple[Optional[Chem.Mol], str, bool]] = {}
    unique_candidates: Dict[str, Dict[str, Any]] = {}
    citation_counts: Dict[str, int] = {}
    pubchem_lookups_count = 0
    skipped_rows = 0

    with (PubChemClient() if resolve_pubchem else nullcontext(None)) as pubchem_client:
        for rec in raw_records:
            raw_name = _clean_opt_str(rec.get("name"))
            if not raw_name or len(raw_name) < 2:
                skipped_rows += 1
                continue

            raw_smiles = _clean_opt_str(rec.get("smiles"))
            cache_k = (raw_smiles, raw_name.lower())
            if cache_k in resolution_cache:
                mol, resolved_smiles, _ = resolution_cache[cache_k]
            else:
                resolved = resolve_chemical_structure(
                    raw_name,
                    provided_smiles=raw_smiles or None,
                    pubchem_client=pubchem_client,
                    canonicalize_local=True,
                    swallow_pubchem_errors=False,
                )
                if resolved.used_pubchem:
                    pubchem_lookups_count += 1
                mol = resolved.mol
                resolved_smiles = resolved.smiles or ""
                resolution_cache[cache_k] = (mol, resolved_smiles, resolved.used_pubchem)

            mw_pre = float(Descriptors.MolWt(mol)) if mol is not None else 0.0
            raw_salt = _normalize_salt_value(rec.get("salt"))
            raw_unit = _clean_opt_str(rec.get("unit"))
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
                "formula": _clean_opt_str(rec.get("formula")),
                "mechanism": _clean_opt_str(rec.get("mechanism")),
            }

    return unique_candidates, citation_counts, skipped_rows, pubchem_lookups_count


def _build_imported_candidate(item: Dict[str, Any], citations: int) -> CandidateMolecule:
    """Assemble a ``CandidateMolecule`` with unified RDKit descriptors, gated ESOL, and 6-salt compatibility."""
    c_name: str = item["name"]
    mol: Optional[Chem.Mol] = item["mol"]
    c_smiles: str = item["smiles"]
    c_formula: str = item["formula"]
    c_salt: str = item["salt"]
    c_conc: Optional[float] = item["conc"]
    c_unit: Optional[str] = item["unit"]
    c_mech: str = item["mechanism"]

    if mol is not None:
        desc = compute_mol_descriptors(mol)
        mw = float(desc["molecular_weight"])
        logp = float(desc["logp"])
        tpsa = float(desc["tpsa"])
        hbd = int(desc["hbd"])
        hba = int(desc["hba"])
        rot_bonds = int(desc["rotatable_bonds"])
        esol: Optional[float] = desc["logs"]
        if not c_formula:
            c_formula = get_chemical_formula(c_smiles, c_name)
        compat_note, compat_breakdown = assess_electrolyte_compatibility(
            mol=mol,
            baseline_electrolyte=c_salt,
        )
        if not desc["esol_applicable"]:
            sdl_notes = (
                f"Uploaded formulation candidate. Baseline: {c_salt}. "
                f"Outside ESOL domain ({desc['esol_reason']}); verify experimental solubility."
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

    mechs = [m.strip() for m in _MECH_SPLIT_RE.split(c_mech) if m.strip()] if c_mech else []
    mech_summary = ", ".join(mechs) if mechs else "Unspecified / Not reported"

    return CandidateMolecule(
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


def deduplicate_and_resolve_additives(
    raw_records: List[Dict[str, Any]],
    max_limit: int = 5000,
    resolve_pubchem: bool = True,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[List[CandidateMolecule], Dict[str, Any]]:
    """
    Resolve structure & MW before condition-aware deduplication, enforce the 5,000 capacity
    guardrail, and compute unified RDKit descriptors, domain-gated Delaney ESOL, and 6-salt
    electrolyte compatibility via ``discovery.similarity``.
    Returns ``(candidate_molecules, summary_stats)``.
    """
    unique_candidates, citation_counts, skipped_rows, pubchem_lookups_count = _collect_unique_records(
        raw_records,
        resolve_pubchem=resolve_pubchem,
    )

    all_keys = list(unique_candidates.keys())
    truncated = len(all_keys) > max_limit
    if truncated:
        all_keys = all_keys[:max_limit]

    candidate_molecules: List[CandidateMolecule] = []
    for idx, key in enumerate(all_keys):
        item = unique_candidates[key]
        if progress_callback is not None:
            try:
                progress_callback(idx + 1, len(all_keys), str(item["name"]))
            except Exception as cb_err:
                logger.debug("Progress callback error on item '%s': %s", item.get("name"), cb_err)
        candidate_molecules.append(_build_imported_candidate(item, citation_counts.get(key, 1)))

    stats: Dict[str, Any] = {
        "total_records_parsed": len(raw_records),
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
    """Generate standard Excel ``.xlsx`` template for user additive uploads."""
    sheet_data: List[List[Any]] = [
        ["Additive Name", "Reported Concentration (mM)", "Baseline Electrolyte", "SMILES", "Chemical Formula", "Mechanisms"],
        ["Trehalose", 25.0, "2 M ZnSO4", "OC[C@H]1O[C@H](O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@@H]1O", "C12H22O11", "Solvation sheath modulation; Dendrite suppression"],
        ["Glycine", 30.0, "2 M ZnSO4", "NCC(=O)O", "C2H5NO2", "SEI film formation; Corrosion inhibition"],
        ["Thiourea", 10.0, "2 M ZnSO4", "C(=S)(N)N", "CH4N2S", "Zincophilic adsorption; HER suppression"],
        ["D-Sorbitol", 20.0, "2 M ZnSO4", "O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO", "C6H14O6", "Hydrogen bond network reconstruction"],
    ]
    return make_multi_sheet_xlsx({"ZIB_Additives_Template": sheet_data})
