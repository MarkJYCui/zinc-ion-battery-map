"""
Dedicated unit & regression tests for discovery/additive_importer.py (A4-02, A4-03, A4-04, A4-08).
Covers:
- Template CSV & XLSX round-trips verifying reported_concentration_unit == 'mM' (A4-02)
- Sparse XLSX coordinate preservation, rich-text <is><r><t> runs, workbook sheet order, zip-bomb/XXE guards
- Legacy .xls rejection, RDKit ForwardSDMolSupplier .sdf ingestion, unsupported binary rejection
- Plain .txt IUPAC comma preservation
- Tightened column alias resolution & JSON null safety
- Pre-dedup structure/MW resolution (g/L merges with mM; wt% stays separate; GO never resolves to methane)
- Unified HBD/HBA descriptors, gated Delaney ESOL, and 6-salt compatibility matching similarity.py
"""

import io
import json
import zipfile
from unittest.mock import patch
import pytest
from rdkit import Chem

from discovery.additive_importer import (
    resolve_column_name,
    read_xlsx_bytes,
    parse_additive_file,
    deduplicate_and_resolve_additives,
    generate_template_csv,
    generate_template_xlsx,
)
from discovery.similarity import RDKitSimilarityEngine
from discovery.pubchem_client import PubChemClient

pytestmark = pytest.mark.unit


def test_a4_02_template_csv_and_xlsx_roundtrip_unit_is_mM():
    """Round-tripping built-in CSV and XLSX templates must preserve unit == 'mM' on every row (never '5'/'0')."""
    for filename, payload in (
        ("template.csv", generate_template_csv()),
        ("template.xlsx", generate_template_xlsx()),
    ):
        recs, notices = parse_additive_file(payload, filename)
        assert len(recs) == 4
        cands, stats = deduplicate_and_resolve_additives(recs, resolve_pubchem=False)
        assert len(cands) == 4
        assert stats["unique_additives_count"] == 4
        for cand in cands:
            assert cand.reported_concentration is not None and cand.reported_concentration > 0
            assert cand.reported_concentration_unit == "mM", (
                f"Template {filename} row '{cand.name}' got corrupted unit '{cand.reported_concentration_unit}'"
            )
            assert cand.electrolyte_compatibility_breakdown is not None
            assert len(cand.electrolyte_compatibility_breakdown) == 6

        # Glycine is an aqueous zwitterion -> gated ESOL logs=None; Trehalose/Thiourea/D-Sorbitol have valid ESOL
        by_name = {c.name: c for c in cands}
        assert by_name["Glycine"].logs is None
        assert "Outside ESOL domain" in by_name["Glycine"].sdl_formulation_notes
        assert by_name["Thiourea"].logs is not None
        assert by_name["D-Sorbitol"].logs is not None
        assert by_name["Trehalose"].logs is not None


def _build_custom_xlsx(sheet_xml_map: dict, workbook_xml: str, rels_xml: str, shared_strings_xml: str = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("xl/workbook.xml", workbook_xml)
        z.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        if shared_strings_xml is not None:
            z.writestr("xl/sharedStrings.xml", shared_strings_xml)
        for path, xml_str in sheet_xml_map.items():
            z.writestr(path, xml_str)
    return buf.getvalue()


def test_a4_04_sparse_xlsx_richtext_sheet_order_and_xml_security():
    """Verify sparse cell 'r' coordinates, rich-text <is><r><t>, workbook.xml sheet order, and XXE guard."""
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    # Sheet 2 is listed FIRST in workbook.xml, and sheet10.xml is also present to test order
    wb_xml = (
        f'<workbook xmlns="{ns}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets>'
        f'<sheet name="Primary" sheetId="2" r:id="rId2"/>'
        f'<sheet name="Other" sheetId="10" r:id="rId10"/>'
        f'</sheets></workbook>'
    )
    rels_xml = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId2" Target="worksheets/sheet2.xml"/>'
        '<Relationship Id="rId10" Target="worksheets/sheet10.xml"/>'
        '</Relationships>'
    )
    # Row 2 has A2="Urea", blank B2 & C2, and rich-text D2="C(=O)(N)N"
    sheet2_xml = (
        f'<worksheet xmlns="{ns}"><sheetData>'
        f'<row r="1">'
        f'<c r="A1" t="inlineStr"><is><t>Additive Name</t></is></c>'
        f'<c r="B1" t="inlineStr"><is><t>Concentration</t></is></c>'
        f'<c r="C1" t="inlineStr"><is><t>Baseline Electrolyte</t></is></c>'
        f'<c r="D1" t="inlineStr"><is><t>SMILES</t></is></c>'
        f'</row>'
        f'<row r="2">'
        f'<c r="A2" t="inlineStr"><is><r><t>Ur</t></r><r><t>ea</t></r></is></c>'
        f'<c r="D2" t="inlineStr"><is><r><t>C(=O)</t></r><r><t>(N)N</t></r></is></c>'
        f'</row>'
        f'</sheetData></worksheet>'
    )
    sheet10_xml = (
        f'<worksheet xmlns="{ns}"><sheetData>'
        f'<row r="1"><c r="A1" t="inlineStr"><is><t>WRONG_SHEET</t></is></c></row>'
        f'</sheetData></worksheet>'
    )
    xlsx_bytes = _build_custom_xlsx(
        {"xl/worksheets/sheet2.xml": sheet2_xml, "xl/worksheets/sheet10.xml": sheet10_xml},
        wb_xml,
        rels_xml,
    )

    rows = read_xlsx_bytes(xlsx_bytes)
    assert rows[0] == ["Additive Name", "Concentration", "Baseline Electrolyte", "SMILES"]
    assert rows[1] == ["Urea", "", "", "C(=O)(N)N"]

    recs, _ = parse_additive_file(xlsx_bytes, "sparse.xlsx")
    assert len(recs) == 1
    assert recs[0]["name"] == "Urea"
    assert recs[0]["smiles"] == "C(=O)(N)N"
    assert "concentration" not in recs[0]

    # XXE / DOCTYPE declaration inside XML must be rejected safely
    xxe_sheet = f'<!DOCTYPE foo [<!ENTITY xxe "boom">]><worksheet xmlns="{ns}"><sheetData/></worksheet>'
    xxe_xlsx = _build_custom_xlsx({"xl/worksheets/sheet2.xml": xxe_sheet}, wb_xml, rels_xml)
    assert read_xlsx_bytes(xxe_xlsx) == []


def test_a4_04_xls_sdf_iupac_txt_fuzzy_headers_and_json_null():
    """Verify .xls rejection, .sdf RDKit parsing, IUPAC .txt preservation, header tightening, and JSON null safety."""
    # 1. Legacy .xls rejected gracefully
    recs_xls, notices_xls = parse_additive_file(b"\xd0\xcf\x11\xe0dummyxls", "legacy.xls")
    assert recs_xls == []
    assert any(".xls" in n.lower() for n in notices_xls)

    # 2. Unsupported binary extension rejected gracefully
    recs_pdf, notices_pdf = parse_additive_file(b"%PDF-1.7 binary", "paper.pdf")
    assert recs_pdf == []
    assert any("unsupported" in n.lower() for n in notices_pdf)

    # 3. Valid .sdf parsed via ForwardSDMolSupplier (never ingests 'RDKit 2D' or 'M  END')
    sdf_buf = io.StringIO()
    writer = Chem.SDWriter(sdf_buf)
    m_urea = Chem.MolFromSmiles("C(=O)(N)N")
    m_urea.SetProp("_Name", "Urea")
    m_urea.SetProp("Reported Concentration (mM)", "15 mM")
    m_urea.SetProp("Baseline Electrolyte", "2 M ZnSO4")
    writer.write(m_urea)
    writer.close()
    sdf_recs, sdf_notices = parse_additive_file(sdf_buf.getvalue().encode("utf-8"), "additives.sdf")
    assert len(sdf_recs) == 1
    assert sdf_recs[0]["name"] == "Urea"
    assert sdf_recs[0]["smiles"] == "NC(N)=O"
    assert all("M  END" not in r["name"] and "RDKit" not in r["name"] for r in sdf_recs)

    # 4. Plain .txt with IUPAC commas must NOT split chemical names as CSV
    iupac_txt = "1,3-Dimethyl-2-imidazolidinone\nN,N'-methylenebis(acrylamide)\n".encode("utf-8")
    txt_recs, _ = parse_additive_file(iupac_txt, "iupac_list.txt")
    assert [r["name"] for r in txt_recs] == [
        "1,3-Dimethyl-2-imidazolidinone",
        "N,N'-methylenebis(acrylamide)",
    ]

    # 5. Tightened fuzzy column alias matching
    assert resolve_column_name("pH Value") is None
    assert resolve_column_name("Target Value") is None
    assert resolve_column_name("Salt Concentration") is None
    assert resolve_column_name("Electrolyte Name") is None
    assert resolve_column_name("Structure Formula") == "formula"
    assert resolve_column_name("Reported Concentration (mM)") == "concentration"
    assert resolve_column_name("Additive Name") == "name"

    # 6. JSON null fields must NOT stringify to 'None'
    json_payload = json.dumps([
        {"name": "Urea", "smiles": None, "salt": None, "mechanism": None, "concentration": None}
    ]).encode("utf-8")
    json_recs, _ = parse_additive_file(json_payload, "nulls.json")
    cands, _ = deduplicate_and_resolve_additives(json_recs, resolve_pubchem=False)
    assert len(cands) == 1
    assert cands[0].smiles == "NC(N)=O"  # Resolved from curated pool, NOT literal "None"
    assert cands[0].parent_baseline_electrolyte == "Unspecified / Not reported"
    assert cands[0].mechanism_summary == "Unspecified / Not reported"


def test_a4_04_pre_dedup_mw_conversion_unit_separation_and_unified_descriptors():
    """Verify MW conversion before dedup, wt% vs mM separation, GO blocklist, and descriptor/ESOL parity with similarity.py."""
    records = [
        # Glucose 18.016 g/L (MW=180.16) == 100 mM -> MUST deduplicate with 100 mM row!
        {"name": "Glucose", "concentration": "18.016 g/L", "salt": "2 M ZnSO4"},
        {"name": "Glucose", "concentration": "100 mM", "salt": "2 M ZnSO₄"},
        # Glucose 2.0 wt% vs 2.0 mM -> MUST remain 2 distinct conditions!
        {"name": "Glucose", "concentration": "2.0 wt%", "salt": "2 M ZnSO4"},
        {"name": "Glucose", "concentration": "2.0 mM", "salt": "2 M ZnSO4"},
        # Graphene oxide 0.5 mg/mL -> MUST NOT resolve to methane (MW 16.04 -> 31.17 mM)!
        {"name": "Graphene oxide", "concentration": "0.5 mg/mL", "salt": "2 M ZnSO4"},
        # Ionic salt -> ESOL MUST be gated to None
        {"name": "Sodium citrate", "concentration": "1.0 mM", "salt": "2 M ZnSO4"},
        # Urea -> descriptors MUST match RDKitSimilarityEngine identically
        {"name": "Urea", "concentration": "10 mM", "salt": "2 M ZnSO4"},
    ]

    with patch.object(PubChemClient, "name_to_smiles", return_value=None):
        cands, stats = deduplicate_and_resolve_additives(records, resolve_pubchem=True)

    assert stats["total_records_parsed"] == 7
    assert len(cands) == 6  # Two 100 mM Glucose rows merged into 1

    gluc_100 = next(c for c in cands if c.name == "Glucose" and c.reported_concentration == pytest.approx(100.0, rel=1e-3))
    assert gluc_100.reported_concentration_unit == "mM"
    assert gluc_100.citation_count == 2

    gluc_wt = next(c for c in cands if c.name == "Glucose" and c.reported_concentration_unit == "wt%")
    gluc_mm = next(c for c in cands if c.name == "Glucose" and c.reported_concentration_unit == "mM" and c.reported_concentration == pytest.approx(2.0))
    assert gluc_wt.reported_concentration == pytest.approx(2.0)
    assert gluc_mm.reported_concentration == pytest.approx(2.0)

    go_cand = next(c for c in cands if c.name == "Graphene oxide")
    assert go_cand.smiles == ""
    assert go_cand.molecular_weight == 0.0
    assert go_cand.reported_concentration == pytest.approx(0.5)
    assert go_cand.reported_concentration_unit == "mg/mL"
    assert go_cand.logs is None

    sc_cand = next(c for c in cands if c.name == "Sodium citrate")
    assert sc_cand.logs is None
    assert "Outside ESOL domain" in sc_cand.sdl_formulation_notes
    assert sc_cand.electrolyte_compatibility_breakdown is not None
    assert sc_cand.electrolyte_compatibility_breakdown["ZnCl2"].status == "Caution / Conditional"

    # Parity check between additive_importer and RDKitSimilarityEngine on Urea
    urea_cand = next(c for c in cands if c.name == "Urea")
    sim_desc = RDKitSimilarityEngine().calculate_descriptors("C(=O)(N)N")
    assert urea_cand.hbd == sim_desc["hbd"]
    assert urea_cand.hba == sim_desc["hba"]
    assert urea_cand.tpsa == sim_desc["tpsa"]
    assert urea_cand.logp == sim_desc["logp"]
    assert urea_cand.logs == sim_desc["logs"]
    assert urea_cand.molecular_weight == sim_desc["molecular_weight"]


def test_cq4_04_deduplicate_closes_pubchem_client_session():
    """CQ4-04: deduplicate_and_resolve_additives must close PubChemClient via context manager."""
    close_calls: list[bool] = []
    orig_close = PubChemClient.close

    def _spy_close(self):
        close_calls.append(True)
        return orig_close(self)

    with patch.object(PubChemClient, "close", _spy_close), \
         patch.object(PubChemClient, "name_to_smiles", return_value=None):
        cands, _ = deduplicate_and_resolve_additives(
            [{"name": "UnknownTestCompoundXYZ", "concentration": "10 mM", "salt": "2 M ZnSO4"}],
            resolve_pubchem=True,
        )
    assert len(cands) == 1
    assert len(close_calls) == 1

    # Also closes cleanly if an exception interrupts resolution
    close_calls.clear()
    with patch.object(PubChemClient, "close", _spy_close), \
         patch.object(PubChemClient, "name_to_smiles", side_effect=RuntimeError("pubchem fail")):
        with pytest.raises(RuntimeError, match="pubchem fail"):
            deduplicate_and_resolve_additives(
                [{"name": "UnknownTestCompoundXYZ", "concentration": "10 mM", "salt": "2 M ZnSO4"}],
                resolve_pubchem=True,
            )
    assert len(close_calls) == 1
