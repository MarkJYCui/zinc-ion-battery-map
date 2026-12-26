"""Mined Literature & Extracted Additive exporters (`.csv` & `.xlsx`).

Unifies dict vs object-attribute field extraction via `_get_field` and removes duplicate
lazy imports of `discovery.formula_utils`.
"""

from __future__ import annotations

from collections.abc import Mapping
import csv
import io
from typing import Any, Dict, List

from discovery.formula_utils import get_chemical_formula
from exports.formatting import (
    neutralize_csv_row,
    normalize_doi_and_url,
    preserve_val,
)
from exports.openxml import make_multi_sheet_xlsx


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Unified attribute/mapping lookup supporting both Pydantic models and plain dicts."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_paper_fields(paper: Any) -> Dict[str, Any]:
    if not paper:
        return {
            "title": "",
            "authors": "",
            "year": "",
            "venue": "",
            "doi": "",
            "doi_url": "",
            "oa": "",
            "cites": "",
            "abstract": "",
        }
    authors_raw = _get_field(paper, "authors", []) or []
    clean_doi, doi_url = normalize_doi_and_url(_get_field(paper, "doi"))
    return {
        "title": str(_get_field(paper, "title") or ""),
        "authors": (
            ", ".join(str(a) for a in authors_raw)
            if isinstance(authors_raw, list)
            else str(authors_raw or "")
        ),
        "year": preserve_val(_get_field(paper, "year")),
        "venue": str(_get_field(paper, "venue") or ""),
        "doi": clean_doi,
        "doi_url": doi_url,
        "oa": str(_get_field(paper, "open_access_pdf_url") or ""),
        "cites": preserve_val(_get_field(paper, "citation_count")),
        "abstract": str(_get_field(paper, "abstract") or ""),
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

    add_name = str(_get_field(add, "name") or "")
    add_smi = str(_get_field(add, "smiles") or "")
    add_formula = str(_get_field(add, "chemical_formula") or "")
    if not add_formula and (add_smi or add_name):
        add_formula = get_chemical_formula(add_smi, add_name)

    opt_c = _get_field(add, "optimal_concentration")
    if opt_c is not None:
        c_val = preserve_val(_get_field(opt_c, "value"))
        c_unit = str(_get_field(opt_c, "unit") or "")
        c_raw = str(_get_field(opt_c, "raw_text") or "")
    else:
        c_val = preserve_val(_get_field(add, "reported_concentration"))
        c_unit = str(_get_field(add, "reported_concentration_unit") or "") if c_val != "" else ""
        c_raw = ""

    bc = _get_field(add, "battery_context")
    base_salt = _get_field(bc, "baseline_electrolyte") if bc is not None else None
    if not base_salt:
        base_salt = _get_field(add, "parent_baseline_electrolyte")

    mechs = _get_field(add, "primary_mechanisms") or _get_field(add, "reported_mechanisms") or []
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
        "mech_sum": str(_get_field(add, "mechanism_summary") or ""),
        "conf": preserve_val(_get_field(add, "confidence_score")),
        "evid": str(_get_field(add, "extraction_evidence") or ""),
    }


def _unpack_record(rec: Any) -> tuple[Dict[str, Any], Dict[str, Any]]:
    paper = rec.get("paper") if isinstance(rec, Mapping) else None
    if not paper and isinstance(rec, Mapping) and rec.get("filename"):
        paper = {"title": rec.get("filename"), "abstract": rec.get("summary", "")}
    add = rec.get("additive") if isinstance(rec, Mapping) else None
    return _extract_paper_fields(paper), _extract_additive_fields(add)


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
        p_info, a_info = _unpack_record(rec)
        writer.writerow(neutralize_csv_row([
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
    headers: List[Any] = [
        "Index", "Paper Title", "Authors", "Year", "Venue", "DOI", "DOI URL",
        "Open Access PDF URL", "Citations", "Extracted Additive", "Chemical Formula",
        "SMILES", "Optimal Conc", "Conc Unit", "Conc Raw Text", "Baseline Salt",
        "Primary Mechanisms", "Mechanism Summary", "Confidence Score", "Extraction Evidence",
    ]
    paper_rows: List[List[Any]] = [headers]
    unique_adds_map: Dict[str, Dict[str, Any]] = {}

    for idx, rec in enumerate(records or [], start=1):
        p_info, a_info = _unpack_record(rec)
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

    add_rows: List[List[Any]] = [[
        "Additive Name", "Chemical Formula", "SMILES",
        "Reported Optimal Conc", "Baseline Salt", "Mechanisms", "Source Paper",
    ]]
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


__all__ = [
    "_extract_additive_fields",
    "_extract_paper_fields",
    "generate_mined_literature_csv",
    "generate_mined_literature_xlsx",
]
