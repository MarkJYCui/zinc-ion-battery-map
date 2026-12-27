"""
FIX-10b Regression Suite (Wave C i18n Part 4b):
- D2b-02 UI: Tab 3 (`ui/tabs/tab3_formulation.py`) Active Context Banner, Anchor
  KPIs (including `standard_ref_label`, `in_salt_label`, `esol_reason_outside_domain`,
  `Assumed`, `Shift to`, `Range`, `Capped: Yes/No`), DoE Table (`bo_col_vial`),
  OT-2 Alerts & Liquid-Handling KPIs, Wet-Lab BO Studio KPIs/controls/toasts/errors,
  `(Round N)`, non-`Zn||Zn` layer prefixes, and `ui/components.py` 9-column
  Similarity Pool headers + `format_fg_label` rendering across EN/FR/ZH.
- D2b-07 (Tab 3): All 5 remaining Tab 3 `st.dataframe`/`st.data_editor` `alt=`
  accessibility strings localized across EN/FR/ZH.
- Strict 3-locale key/`{placeholder}`/HTML-tag parity, McCabe CC <= 25,
  `ui/components.py <= 200 LOC`, and zero deprecated Streamlit API checks.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import patch

import pandas as pd
import pytest

from localization import get_text
from models import (
    BOCandidateSuggestion,
    BODiagnostics,
    ConcentrationAnchor,
    DispensingSchedule,
    DoEPlan,
    FormulationConstraints,
    FormulationPoint,
    OptimizationObservation,
    RoboticVial,
)
import ui.components as comps
from ui.services.bo_ledger import _BO_PROFILE_COLUMN_SPECS
import ui.tabs.tab3_formulation as tab3

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT_DIR / "app.py")
LOCALES_DIR = ROOT_DIR / "locales"
PLACEHOLDER_RE = re.compile(r"\{[A-Za-z0-9_]+(?::[^}]+)?\}")
HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")

FIX10B_TARGET_FILES = [
    ROOT_DIR / "ui" / "components.py",
    ROOT_DIR / "ui" / "tabs" / "tab3_formulation.py",
]

FIX10B_NEW_KEYS = [
    "tab3_assumed_conc_label",
    "tab3_shift_to_salt",
    "tab3_conc_range_delta",
    "tab3_esol_capped_yes",
    "tab3_esol_capped_no",
    "tab3_unit_alert",
    "tab3_cosolvent_alert",
    "tab3_infeasible_balance_alert",
    "tab3_metric_ot2_deck_slot",
    "tab3_metric_slot_value",
    "tab3_metric_aspiration_rate",
    "tab3_metric_dispense_rate",
    "tab3_metric_viscosity_throttle",
    "tab3_viscosity_slow",
    "tab3_viscosity_standard",
    "tab3_kpi_observed_total",
    "tab3_kpi_viable_cells",
    "tab3_kpi_shorted_failed",
    "tab3_kpi_free_ot2_wells",
    "tab3_btn_import_results",
    "tab3_import_results_toast",
    "tab3_import_results_masked_suffix",
    "tab3_import_results_error",
    "tab3_btn_restore_snapshot",
    "tab3_invalid_snapshot_error",
    "tab3_round_badge",
    "tab3_bo_layer_mu",
    "tab3_bo_layer_sigma",
    "tab3_ot2_capacity_reached_error",
    "tab3_bo_proposed_toast",
    "tab3_bo_proposal_failed_error",
    "tab3_sync_plan_error",
    "sim_col_candidate_molecule",
    "sim_col_tanimoto_similarity",
    "sim_col_chemical_formula",
    "sim_col_delaney_esol",
    "sim_col_aqueous_saturation",
    "sim_col_esol_ceiling_80",
    "sim_col_mw",
    "sim_col_clogp",
    "sim_col_primary_fg",
    "alt_ot2_schedule_table",
    "alt_bo_candidates_table",
    "alt_bo_ledger_editor",
    "alt_similarity_pool_table",
    "alt_doe_formulation_table",
]

_RAW_FG_SNAKE_KEYS = {
    "polyol",
    "quaternary_ammonium",
    "amide_urea",
    "thiocarbonyl",
    "sulfoxide",
    "carboxylate",
    "alcohol",
    "general",
    "ether_polyether",
}


def _mccabe_cc(node: ast.AST) -> int:
    cc = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (ast.If, ast.For, ast.While, ast.With, ast.ExceptHandler, ast.IfExp, ast.comprehension),
        ):
            cc += 1
        elif isinstance(child, ast.BoolOp):
            cc += len(child.values) - 1
    return cc


class _DummyCtx:
    def __enter__(self) -> _DummyCtx:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _make_sample_anchor_plan_schedule(
    *,
    solubility_ceiling_mM: float | None = 120.0,
    is_capped: bool = True,
    unit_warning: str | None = None,
    requires_cosolvent: bool = False,
    infeasible_first: bool = False,
    aspiration_rate: float = 50.0,
    target_salt: str = "Zn(OTf)2",
    rack_format: str = "24-vial rack",
) -> tuple[ConcentrationAnchor, DoEPlan, DispensingSchedule]:
    anchor = ConcentrationAnchor(
        additive_name="D-Sorbitol",
        smiles="OC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO",
        published_concentration=15.0,
        parent_electrolyte="2 M ZnSO4",
        parent_salt="ZnSO4",
        parent_molarity=2.0,
        target_electrolyte=f"2 M {target_salt}",
        target_electrolyte_salt=target_salt,
        target_salt_molarity=2.0,
        scaling_factor=0.7,
        shifted_anchor_conc=10.5,
        min_conc=5.0,
        max_conc=50.0,
        solubility_ceiling_mM=solubility_ceiling_mM,
        is_capped_by_solubility=is_capped,
        unit_conversion_warning=unit_warning,
        electrolyte_adjustment_rationale="Test scaling rationale.",
    )
    pts = [
        FormulationPoint(sample_id="S01", additive_conc_mM=10.0, salt_conc_M=2.0, point_type="lhs"),
        FormulationPoint(sample_id="S02", additive_conc_mM=25.0, salt_conc_M=2.5, point_type="lhs"),
    ]
    plan = DoEPlan(
        plan_id="PLAN_FIX10B",
        additive_name="D-Sorbitol",
        target_electrolyte_salt=target_salt,
        target_salt_default_molarity=2.0,
        target_salt_molarity_range=[1.0, 3.0],
        method="lhs",
        anchor=anchor,
        parameters=[],
        formulations=pts,
        electrolyte_adjustment_rationale="Test scaling rationale.",
    )
    vials = [
        RoboticVial(
            vial_id="A1",
            sample_id="S01",
            rack_format=rack_format,
            row="A",
            col=1,
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            target_volume_uL=2000.0,
            additive_stock_uL=0.0 if infeasible_first else 100.0,
            salt_stock_uL=0.0 if infeasible_first else 1000.0,
            water_uL=0.0 if infeasible_first else 900.0,
            is_feasible=not infeasible_first,
        ),
        RoboticVial(
            vial_id="A2",
            sample_id="S02",
            rack_format=rack_format,
            row="A",
            col=2,
            additive_conc_mM=25.0,
            salt_conc_M=2.5,
            target_volume_uL=2000.0,
            additive_stock_uL=250.0,
            salt_stock_uL=1250.0,
            water_uL=500.0,
            is_feasible=True,
        ),
    ]
    sched = DispensingSchedule(
        schedule_id="SCHED_FIX10B",
        target_electrolyte_salt=target_salt,
        electrolyte_adjustment_rationale="Test scaling rationale.",
        rack_format=rack_format,
        total_vials=len(vials),
        total_volume_per_vial_uL=2000.0,
        additive_stock_conc_mM=200.0,
        salt_stock_conc_M=4.0,
        salt_stock_name=target_salt,
        ot2_deck_slot=2,
        default_aspiration_rate_ul_s=aspiration_rate,
        default_dispense_rate_ul_s=aspiration_rate,
        requires_cosolvent_or_solid_dosing=requires_cosolvent,
        vials=vials,
    )
    return anchor, plan, sched


# ---------------------------------------------------------------------------
# 1. Locale Catalog Parity, Static Hygiene, CC <= 25 & Tab 3 `alt=` Coverage
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_fix10b_locale_parity_and_static_hygiene():
    catalogs = {
        lang: json.loads((LOCALES_DIR / f"{lang}.json").read_text(encoding="utf-8"))
        for lang in ("en", "fr", "zh")
    }
    en_keys = set(catalogs["en"])
    assert en_keys == set(catalogs["fr"]) == set(catalogs["zh"])

    for key in FIX10B_NEW_KEYS:
        assert key in en_keys, f"Missing FIX-10b locale key: {key}"
        en_val, fr_val, zh_val = catalogs["en"][key], catalogs["fr"][key], catalogs["zh"][key]
        assert en_val != fr_val, f"Untranslated FR key: {key} == {en_val!r}"
        assert en_val != zh_val, f"Untranslated ZH key: {key} == {en_val!r}"

    for key in sorted(en_keys):
        en_v, fr_v, zh_v = catalogs["en"][key], catalogs["fr"][key], catalogs["zh"][key]
        assert sorted(PLACEHOLDER_RE.findall(en_v)) == sorted(PLACEHOLDER_RE.findall(fr_v))
        assert sorted(PLACEHOLDER_RE.findall(en_v)) == sorted(PLACEHOLDER_RE.findall(zh_v))
        assert sorted(HTML_TAG_RE.findall(en_v)) == sorted(HTML_TAG_RE.findall(fr_v))
        assert sorted(HTML_TAG_RE.findall(en_v)) == sorted(HTML_TAG_RE.findall(zh_v))

    # ui/components.py thin-facade LOC limit (<= 200)
    comp_lines = (ROOT_DIR / "ui" / "components.py").read_text(encoding="utf-8").splitlines()
    assert len(comp_lines) <= 200, f"ui/components.py grew to {len(comp_lines)} LOC"

    ph_name_re = re.compile(r"\{([A-Za-z0-9_]+)(?::[^}]+)?\}")
    for path in FIX10B_TARGET_FILES:
        src = path.read_text(encoding="utf-8")
        assert "use_container_width" not in src, f"Deprecated use_container_width in {path.name}"
        assert "st.components.v1" not in src, f"Deprecated st.components.v1 in {path.name}"

        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cc = _mccabe_cc(node)
                assert cc <= 25, f"{path.name}::{node.name} exceeded CC <= 25 (CC={cc})"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("tr", "get_text"):
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    k = node.args[0].value
                    assert k in en_keys, f"{path.name}:{node.lineno} missing locale key {k!r}"
                    req = set(ph_name_re.findall(catalogs["en"][k]))
                    got = {kw.arg for kw in node.keywords if kw.arg and kw.arg != "lang"}
                    assert req == got, f"{path.name}:{node.lineno} tr({k!r}) kwargs mismatch: req={req}, got={got}"
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "st"
                and node.func.attr in ("dataframe", "data_editor", "plotly_chart")
            ):
                alt_kws = [kw for kw in node.keywords if kw.arg == "alt"]
                assert len(alt_kws) == 1, f"{path.name}:{node.lineno} st.{node.func.attr} missing alt="
                alt_val = alt_kws[0].value
                assert (
                    isinstance(alt_val, ast.Call)
                    and isinstance(alt_val.func, ast.Name)
                    and alt_val.func.id == "tr"
                ), f"{path.name}:{node.lineno} st.{node.func.attr} alt= must use tr(...)"


# ---------------------------------------------------------------------------
# 2. Curated Similarity Pool Headers & `format_fg_label` (`ui/components.py`)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_fix10b_similarity_pool_headers_and_fg_labels_en_fr_zh():
    en_hdrs = comps.get_similarity_pool_column_labels("en")
    fr_hdrs = comps.get_similarity_pool_column_labels("fr")
    zh_hdrs = comps.get_similarity_pool_column_labels("zh")

    expected_cols = [
        "Candidate Molecule",
        "Tanimoto Similarity",
        "Chemical Formula",
        "Delaney ESOL (LogS)",
        "Aqueous Saturation (mM)",
        "80% Ceiling (mM)",
        "MW (g/mol)",
        "cLogP",
        "Primary Functional Group",
    ]
    assert list(en_hdrs.keys()) == expected_cols
    assert list(fr_hdrs.keys()) == expected_cols
    assert list(zh_hdrs.keys()) == expected_cols
    for col in expected_cols:
        assert fr_hdrs[col] != en_hdrs[col], f"FR header unchanged for {col}"
        assert zh_hdrs[col] != en_hdrs[col], f"ZH header unchanged for {col}"

    sorbitol_smiles = "O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO"
    comps.compute_similarity_ranking.clear()
    comps.get_curated_molecules_df.clear()

    df_en = comps.compute_similarity_ranking(sorbitol_smiles, lang="en")
    df_fr = comps.compute_similarity_ranking(sorbitol_smiles, lang="fr")
    df_zh = comps.compute_similarity_ranking(sorbitol_smiles, lang="zh")

    for df in (df_en, df_fr, df_zh):
        assert list(df.columns) == expected_cols
        assert df.iloc[0]["Candidate Molecule"] == "D-Sorbitol"
        fg_vals = set(df["Primary Functional Group"].dropna().astype(str))
        assert fg_vals.isdisjoint(_RAW_FG_SNAKE_KEYS), f"Raw snake_case FG leaked: {fg_vals & _RAW_FG_SNAKE_KEYS}"

    assert "Polyol" in set(df_en["Primary Functional Group"])
    assert "Quaternary Ammonium" in set(df_en["Primary Functional Group"])
    assert "Ammonium quaternaire" in set(df_fr["Primary Functional Group"])
    assert "多元醇" in set(df_zh["Primary Functional Group"])
    assert "季铵盐" in set(df_zh["Primary Functional Group"])

    cur_zh = comps.get_curated_molecules_df(lang="zh")
    all_cur_zh_fg = " | ".join(cur_zh["Functional Groups"].astype(str))
    assert "多元醇" in all_cur_zh_fg
    assert "quaternary_ammonium" not in all_cur_zh_fg


# ---------------------------------------------------------------------------
# 3. Tab 3 Helper Localization Unit Tests Across EN / FR / ZH
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("lang", ["en", "fr", "zh"])
def test_fix10b_tab3_ot2_alerts_and_liquid_handling_metrics_en_fr_zh(lang: str):
    anchor, _, sched_visc = _make_sample_anchor_plan_schedule(
        unit_warning="2 wt% requires density",
        requires_cosolvent=True,
        infeasible_first=True,
        aspiration_rate=25.0,
        target_salt="ZnCl2",
    )
    _, _, sched_std = _make_sample_anchor_plan_schedule(aspiration_rate=50.0, target_salt="Zn(OTf)2")

    warnings_seen: List[str] = []
    errors_seen: List[str] = []
    metrics_seen: List[tuple[str, str]] = []

    with (
        patch.object(tab3, "tr", side_effect=lambda k, **kw: get_text(k, lang=lang, **kw)),
        patch.object(tab3.st, "warning", side_effect=lambda m, **kw: warnings_seen.append(str(m))),
        patch.object(tab3.st, "error", side_effect=lambda m, **kw: errors_seen.append(str(m))),
        patch.object(tab3.st, "info", lambda *a, **kw: None),
        patch.object(tab3.st, "success", lambda *a, **kw: None),
        patch.object(tab3, "render_section_title", lambda *a, **kw: None),
        patch.object(tab3.st, "columns", side_effect=lambda n, **kw: [_DummyCtx() for _ in range(n)]),
        patch.object(tab3.st, "metric", side_effect=lambda lbl, val, *a, **kw: metrics_seen.append((str(lbl), str(val)))),
    ):
        tab3._render_ot2_dispensing_alerts(anchor, sched_visc, [sched_visc.vials[0]])
        tab3._render_ot2_liquid_handling_metrics(sched_visc, "ZnCl2", [sched_visc.vials[0]])
        tab3._render_ot2_liquid_handling_metrics(sched_std, "Zn(OTf)2", [])

    assert warnings_seen[0] == get_text("tab3_unit_alert", lang=lang, warning="2 wt% requires density")
    assert get_text("bo_enforce_stock_balance", lang=lang) in errors_seen[1]
    if lang != "en":
        assert "Concentration Unit Alert" not in warnings_seen[0]
        assert "Co-Solvent or Solid Micro-Dosing Required" not in errors_seen[0]
        assert "Infeasible OT-2 Volumetric Balance" not in errors_seen[1]

    metric_dict_visc = dict(metrics_seen[:4])
    metric_dict_std = dict(metrics_seen[4:8])
    assert metric_dict_visc[get_text("tab3_metric_ot2_deck_slot", lang=lang)] == get_text(
        "tab3_metric_slot_value", lang=lang, slot=2
    )
    assert metric_dict_visc[get_text("tab3_metric_aspiration_rate", lang=lang)] == "25.0 µL/s"
    assert metric_dict_visc[get_text("tab3_metric_dispense_rate", lang=lang)] == "25.0 µL/s"
    assert metric_dict_visc[get_text("tab3_metric_viscosity_throttle", lang=lang)] == get_text(
        "tab3_viscosity_slow", lang=lang
    )
    assert metric_dict_std[get_text("tab3_metric_viscosity_throttle", lang=lang)] == get_text(
        "tab3_viscosity_standard", lang=lang
    )


@pytest.mark.unit
@pytest.mark.parametrize("lang", ["en", "fr", "zh"])
def test_fix10b_tab3_anchor_metrics_and_ledger_kpis_en_fr_zh(lang: str):
    anchor_unspec, _, sched = _make_sample_anchor_plan_schedule(solubility_ceiling_mM=None, is_capped=False)
    anchor_spec, _, _ = _make_sample_anchor_plan_schedule(solubility_ceiling_mM=120.0, is_capped=True)

    metrics_calls: List[tuple[str, str, Any, Any]] = []
    with (
        patch.object(tab3, "tr", side_effect=lambda k, **kw: get_text(k, lang=lang, **kw)),
        patch.object(tab3.st, "columns", side_effect=lambda n, **kw: [_DummyCtx() for _ in range(n)]),
        patch.object(tab3.st, "markdown", lambda *a, **kw: None),
        patch.object(tab3, "render_callout_box", lambda *a, **kw: None),
        patch.object(
            tab3.st,
            "metric",
            side_effect=lambda lbl, val, delta=None, **kw: metrics_calls.append(
                (str(lbl), str(val), delta, kw.get("help"))
            ),
        ),
    ):
        tab3._render_tab3_anchor_metrics(anchor_unspec, is_baseline_unspecified=True)
        tab3._render_tab3_anchor_metrics(anchor_spec, is_baseline_unspecified=False)

    # Unspecified anchor: uses standard_ref_label + esol_reason_outside_domain
    assert get_text("standard_ref_label", lang=lang, salt="2 M ZnSO₄") in str(metrics_calls[0][2])
    assert metrics_calls[1][2] == get_text("tab3_shift_to_salt", lang=lang, salt="2 M Zn(OTf)₂")
    assert metrics_calls[2][2] == get_text("tab3_conc_range_delta", lang=lang, min_conc="5.0", max_conc="50.0")
    assert metrics_calls[3][2] == get_text("esol_reason_outside_domain", lang=lang)

    # Specified anchor: uses in_salt_label (both delta & help=) + tab3_esol_capped_yes
    in_salt_expected = get_text("in_salt_label", lang=lang, salt="2 M ZnSO₄")
    assert metrics_calls[4][2] == in_salt_expected
    assert in_salt_expected in str(metrics_calls[4][3])
    assert metrics_calls[7][2] == get_text("tab3_esol_capped_yes", lang=lang)
    if lang != "en":
        assert "in 2 M ZnSO₄" not in str(metrics_calls[4][3])
        assert "Outside ESOL domain" not in str(metrics_calls[3][2])

    # Wet-Lab Ledger KPIs (with right-censored delta & localized rack format)
    obs = [
        OptimizationObservation(
            sample_id="S01",
            vial_id="A1",
            iteration_round=0,
            additive_conc_mM=10.0,
            salt_conc_M=2.0,
            objectives={"active_lifespan_hours": 180.0, "mean_overpotential_mv": 24.0},
            status="censored",
            is_viable=True,
            is_censored=True,
            censor_bound_hours=180.0,
        ),
        OptimizationObservation(
            sample_id="S02",
            vial_id="A2",
            iteration_round=0,
            additive_conc_mM=25.0,
            salt_conc_M=2.5,
            objectives={"active_lifespan_hours": 0.5, "mean_overpotential_mv": None},
            status="shorted",
            is_viable=False,
        ),
    ]
    kpi_calls: List[tuple[str, str, Any]] = []
    with (
        patch.object(tab3, "tr", side_effect=lambda k, **kw: get_text(k, lang=lang, **kw)),
        patch.object(tab3.st, "columns", side_effect=lambda n, **kw: [_DummyCtx() for _ in range(n)]),
        patch.object(tab3.st, "warning", lambda *a, **kw: None),
        patch.object(tab3.st, "info", lambda *a, **kw: None),
        patch.object(
            tab3.st,
            "metric",
            side_effect=lambda lbl, val, delta=None, **kw: kpi_calls.append((str(lbl), str(val), delta)),
        ),
    ):
        tab3._render_tab3_ledger_kpis(obs, masked_count=0, schedule=sched)

    assert kpi_calls[0][:2] == (get_text("tab3_kpi_observed_total", lang=lang), "2 / 2")
    assert kpi_calls[1] == (
        get_text("tab3_kpi_viable_cells", lang=lang),
        "1",
        get_text("bo_right_censored_delta", lang=lang, count=1),
    )
    assert kpi_calls[2][:2] == (get_text("tab3_kpi_shorted_failed", lang=lang), "1")
    assert kpi_calls[3] == (
        get_text("tab3_kpi_free_ot2_wells", lang=lang),
        "22 / 24",
        get_text("rack_24", lang=lang),
    )


@pytest.mark.unit
@pytest.mark.parametrize("lang", ["en", "fr", "zh"])
def test_fix10b_tab3_bo_suggestions_io_capacity_and_5_alt_strings_en_fr_zh(lang: str):
    anchor, plan, sched = _make_sample_anchor_plan_schedule()
    constraints = FormulationConstraints(
        additive_min_mM=5.0,
        additive_max_mM=50.0,
        salt_min_M=1.0,
        salt_max_M=3.0,
        total_volume_uL=2000.0,
    )
    diag = BODiagnostics(
        iteration_round=2,
        acquisition_function="qNEHVI",
        strategy="balanced",
        n_observations_total=4,
        n_observations_viable=3,
        n_observations_failed=1,
        is_cold_start=False,
        candidates=[
            BOCandidateSuggestion(
                sample_id="S03",
                additive_conc_mM=14.0,
                salt_conc_M=2.1,
                predicted_means={"average_ce_percent": 99.1, "mean_nucleation_overpotential_mv": 32.0},
                predicted_stds={"average_ce_percent": 0.4, "mean_nucleation_overpotential_mv": 3.5},
                viability_probability=0.92,
                acquisition_value=1.25,
                rationale="Balanced exploration.",
            )
        ],
    )

    captured_md: List[str] = []
    captured_df_alts: List[str] = []
    captured_df_cols: List[List[str]] = []
    captured_sim_col_cfg: Dict[str, Any] = {}
    captured_seg_labels: List[str] = []
    captured_errors: List[str] = []
    captured_buttons: List[str] = []

    def _spy_df(df: Any, *args: Any, **kwargs: Any) -> None:
        if "alt" in kwargs:
            captured_df_alts.append(str(kwargs["alt"]))
        if isinstance(df, pd.DataFrame):
            captured_df_cols.append(list(df.columns))
        if "column_config" in kwargs and "Candidate Molecule" in kwargs["column_config"]:
            captured_sim_col_cfg.update(kwargs["column_config"])

    def _spy_seg(_label: str, options: List[str], format_func: Any = None, **kwargs: Any) -> str:
        if format_func:
            captured_seg_labels.extend(str(format_func(o)) for o in options)
        return options[0]

    def _spy_data_editor(df: Any, **kwargs: Any) -> Any:
        captured_df_alts.append(str(kwargs.get("alt", "")))
        return df

    def _spy_button(lbl: str, **kwargs: Any) -> bool:
        captured_buttons.append(str(lbl))
        return False

    with (
        patch.object(tab3, "tr", side_effect=lambda k, **kw: get_text(k, lang=lang, **kw)),
        patch.object(tab3, "get_current_lang", return_value=lang),
        patch.object(tab3.st, "markdown", side_effect=lambda m, **kw: captured_md.append(str(m))),
        patch.object(tab3.st, "info", lambda *a, **kw: None),
        patch.object(tab3.st, "warning", lambda *a, **kw: None),
        patch.object(tab3.st, "success", lambda *a, **kw: None),
        patch.object(tab3.st, "error", side_effect=lambda m, **kw: captured_errors.append(str(m))),
        patch.object(tab3.st, "dataframe", side_effect=_spy_df),
        patch.object(tab3.st, "data_editor", side_effect=_spy_data_editor),
        patch.object(tab3.st, "plotly_chart", lambda *a, **kw: None),
        patch.object(tab3.st, "segmented_control", side_effect=_spy_seg),
        patch.object(tab3.st, "columns", side_effect=lambda n, **kw: [_DummyCtx() for _ in (range(n) if isinstance(n, int) else n)]),
        patch.object(tab3.st, "metric", lambda *a, **kw: None),
        patch.object(tab3, "render_section_title", lambda *a, **kw: None),
        patch.object(tab3, "_render_tab3_doe_rationale", lambda *a, **kw: None),
        patch.object(tab3, "_render_candidate_chemical_dossier", lambda *a, **kw: None),
        patch.object(tab3.st, "file_uploader", return_value=SimpleNamespace(name="bad.csv", getvalue=lambda: b"")),
        patch.object(tab3.st, "button", side_effect=_spy_button),
        patch.object(tab3.st, "container", return_value=_DummyCtx()),
    ):
        # 1) OT-2 dispensing table (alt #1)
        tab3._render_tab3_ot2_dispensing_section(
            plan=plan,
            schedule=sched,
            anchor=anchor,
            selected_target_salt="Zn(OTf)2",
            campaign_res=None,
            campaign_matches_plan=False,
            bo_ledger=[],
            bo_round_schedules=[sched],
        )
        # 2) BO suggestions panel for non-Zn||Zn profile (alt #2, Round badge, layer prefixes)
        tab3._render_tab3_bo_suggestions_panel(
            last_diag=diag,
            last_surf_pack={"surface_data": None, "constraints": constraints},
            synced_obs=[],
            schedule=sched,
            anchor=anchor,
            selected_target_salt="Zn(OTf)2",
            bo_objective_profile="Zn||Cu",
            col_specs=_BO_PROFILE_COLUMN_SPECS["Zn||Cu"],
            active_constraints=constraints,
        )
        # 3) Ledger data_editor (alt #3)
        mock_ss: Dict[str, Any] = {}
        tab3._render_tab3_ledger_editor(
            ss=mock_ss,
            plan=plan,
            schedule=sched,
            anchor=anchor,
            selected_target_salt="Zn(OTf)2",
            bo_objective_profile="Zn||Zn",
            col_specs=_BO_PROFILE_COLUMN_SPECS["Zn||Zn"],
        )
        # 4) Similarity Pool (alt #4 + all 9 column_config headers)
        ctx_stub = SimpleNamespace(is_demo=True, cur_lang=lang)
        tab3._render_tab3_dossier_and_similarity(
            ctx=ctx_stub,  # type: ignore[arg-type]
            target_name="D-Sorbitol",
            target_smiles="O[C@H]([C@@H](O)[C@H](O)[C@H](O)CO)CO",
            parent_electrolyte_input="2 M ZnSO4",
        )
        # 5) DoE formulation table (alt #5 + localized Vial column)
        tab3._render_tab3_doe_space_and_table(
            plan=plan,
            schedule=sched,
            anchor=anchor,
            selected_target_salt="Zn(OTf)2",
            is_demo=True,
            is_baseline_unspecified=False,
            campaign_res=None,
            campaign_matches_plan=False,
            bo_round_plans_active=[plan],
        )
        # 6) Capacity reached error & ledger IO + empty snapshot buttons
        tab3._execute_wetlab_bo_suggest_next_batch(
            ss={},
            base_plan=plan,
            schedule=sched,
            anchor=anchor,
            round_plans=[plan],
            round_schedules=[sched],
            synced_obs=[],
            active_constraints=constraints,
            bo_batch_size=2,
            free_wells=0,
            max_wells=24,
            al_strategy_code="balanced",
            bo_objective_profile="Zn||Zn",
            selected_target_salt="Zn(OTf)2",
        )
        tab3._render_tab3_ledger_io_controls({}, [], "Zn||Zn")
        tab3._render_tab3_empty_snapshot_restore(is_demo=False)

    # All 5 Tab 3 alt= strings match localized templates
    assert len(captured_df_alts) == 5
    assert captured_df_alts[0] == get_text("alt_ot2_schedule_table", lang=lang, additive="D-Sorbitol", salt="Zn(OTf)2")
    assert captured_df_alts[1] == get_text("alt_bo_candidates_table", lang=lang, round_num=2)
    assert captured_df_alts[2] == get_text(
        "alt_bo_ledger_editor", lang=lang, additive="D-Sorbitol", salt="Zn(OTf)2", profile="Zn||Zn"
    )
    assert captured_df_alts[3] == get_text("alt_similarity_pool_table", lang=lang, additive="D-Sorbitol")
    assert captured_df_alts[4] == get_text(
        "alt_doe_formulation_table", lang=lang, additive="D-Sorbitol", electrolyte="2 M Zn(OTf)₂"
    )

    # Round badge & non-Zn||Zn layer prefixes localized
    assert any(get_text("tab3_round_badge", lang=lang, round_num=2) in m for m in captured_md)
    ce_lbl = get_text("bo_col_average_ce_percent", lang=lang)
    assert get_text("tab3_bo_layer_mu", lang=lang, metric=ce_lbl) in captured_seg_labels
    assert get_text("tab3_bo_layer_sigma", lang=lang, metric=ce_lbl) in captured_seg_labels

    # Similarity Pool configured all 9 columns with localized labels
    assert len(captured_sim_col_cfg) == 9
    expected_sim_hdrs = comps.get_similarity_pool_column_labels(lang)
    for col_key, expected_lbl in expected_sim_hdrs.items():
        assert captured_sim_col_cfg[col_key]["label"] == expected_lbl

    # DoE formulation table uses localized Vial header (not hardcoded English "Vial" in FR/ZH)
    doe_cols = captured_df_cols[-1]
    assert get_text("bo_col_vial", lang=lang) in doe_cols
    if lang != "en":
        assert "Vial" not in doe_cols

    # Capacity-reached error & IO/Restore buttons localized
    assert captured_errors[0] == get_text(
        "tab3_ot2_capacity_reached_error",
        lang=lang,
        used=2,
        max_wells=24,
        rack=get_text("rack_24", lang=lang),
        rack_96=get_text("rack_96", lang=lang),
    )
    assert get_text("tab3_btn_import_results", lang=lang) in captured_buttons
    assert captured_buttons.count(get_text("tab3_btn_restore_snapshot", lang=lang)) == 2


# ---------------------------------------------------------------------------
# 4. End-to-End EN / FR / ZH Tab 3 `AppTest` Verification (Demo & Custom)
# ---------------------------------------------------------------------------


@pytest.mark.ui
@pytest.mark.parametrize("lang", ["en", "fr", "zh"])
def test_fix10b_tab3_apptest_demo_mode_en_fr_zh(lang: str):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=45.0)
    at.session_state["app_language"] = lang
    at.session_state["app_operating_mode"] = "demo"
    at.session_state["_last_operating_mode"] = "demo"
    at.session_state["_active_tab_id"] = "formulation"
    at.session_state["selected_additive_name"] = "D-Sorbitol"
    at.session_state["tab2_mol_select"] = "D-Sorbitol"
    at.run()

    assert not at.exception, f"Tab 3 Demo Mode ({lang}) raised: {at.exception}"

    metrics_by_lbl = {str(m.label): (str(m.value), str(m.delta or "")) for m in at.metric}
    assert get_text("tab3_metric_ot2_deck_slot", lang=lang) in metrics_by_lbl
    assert get_text("tab3_metric_aspiration_rate", lang=lang) in metrics_by_lbl
    assert get_text("tab3_metric_dispense_rate", lang=lang) in metrics_by_lbl
    assert get_text("tab3_metric_viscosity_throttle", lang=lang) in metrics_by_lbl

    slot_val, _ = metrics_by_lbl[get_text("tab3_metric_ot2_deck_slot", lang=lang)]
    assert slot_val == get_text("tab3_metric_slot_value", lang=lang, slot=1)

    scale_val, scale_delta = metrics_by_lbl[get_text("metric_scaling_factor", lang=lang)]
    assert scale_val.endswith("x")
    assert get_text("tab3_shift_to_salt", lang=lang, salt="").strip() in scale_delta

    _, cap_delta = metrics_by_lbl[get_text("metric_safety_cap", lang=lang)]
    assert cap_delta in (
        get_text("tab3_esol_capped_yes", lang=lang),
        get_text("tab3_esol_capped_no", lang=lang),
    )

    if lang != "en":
        all_metric_blob = "\n".join(f"{k} {v} {d}" for k, (v, d) in metrics_by_lbl.items())
        for leaked in ("OT-2 Deck Slot", "Aspiration Rate", "Dispense Rate", "Viscosity Throttle", "Shift to ", "Range: [", "Capped: "):
            assert leaked not in all_metric_blob, f"Leaked EN metric phrase {leaked!r} in lang={lang}"

    # Verify Similarity Pool dataframe has zero raw snake_case FG keys in rendered rows
    sim_dfs = [df_el.value for df_el in at.dataframe if "Primary Functional Group" in df_el.value.columns]
    assert sim_dfs, f"Expected Similarity Pool dataframe in Demo Mode ({lang})"
    fg_values = set(sim_dfs[0]["Primary Functional Group"].dropna().astype(str))
    assert fg_values.isdisjoint(_RAW_FG_SNAKE_KEYS), f"Raw FG keys leaked in {lang}: {fg_values & _RAW_FG_SNAKE_KEYS}"


@pytest.mark.ui
@pytest.mark.parametrize("lang", ["fr", "zh"])
def test_fix10b_tab3_apptest_custom_bo_studio_and_unspecified_baseline_fr_zh(lang: str):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=45.0)
    at.session_state["app_language"] = lang
    at.session_state["app_operating_mode"] = "custom"
    at.session_state["_last_operating_mode"] = "custom"
    at.session_state["_active_tab_id"] = "formulation"
    at.session_state["custom_additive_name"] = "IonicSaltTest"
    at.session_state["custom_smiles"] = "INVALID_SMILES_FOR_ESOL_NA"
    at.session_state["tab2_custom_additive_name_input"] = "IonicSaltTest"
    at.session_state["tab2_custom_smiles_input"] = "INVALID_SMILES_FOR_ESOL_NA"
    at.session_state["is_active_baseline_unspecified"] = True
    at.run()
    assert not at.exception, f"Custom Tab 3 ({lang}) initial render raised: {at.exception}"

    # Seed one right-censored viable cell & one shorted cell to verify BO KPI localization
    ledger = list(at.session_state["bo_campaign_ledger"])
    ledger[0] = ledger[0].model_copy(
        update={
            "objectives": {"active_lifespan_hours": 180.0, "mean_overpotential_mv": 25.0},
            "performance_score": 120.0,
            "status": "censored",
            "is_viable": True,
            "is_censored": True,
            "censor_bound_hours": 180.0,
        }
    )
    ledger[1] = ledger[1].model_copy(
        update={
            "objectives": {"active_lifespan_hours": 0.0, "mean_overpotential_mv": None},
            "performance_score": 0.0,
            "status": "shorted",
            "is_viable": False,
        }
    )
    at.session_state["bo_campaign_ledger"] = ledger
    at.run()
    assert not at.exception, f"Custom Tab 3 ({lang}) rerun raised: {at.exception}"

    metrics_by_lbl = {str(m.label): (str(m.value), str(m.delta or "")) for m in at.metric}
    md_all = "\n".join(str(m.value) for m in at.markdown)

    # Assumed baseline banner, Standard Reference delta, and Outside ESOL domain delta localized
    assert get_text("tab3_assumed_conc_label", lang=lang, conc="15.0") in md_all
    assert "Assumed 15.0 mM" not in md_all
    assert metrics_by_lbl[get_text("metric_safety_cap", lang=lang)][1] == get_text(
        "esol_reason_outside_domain", lang=lang
    )

    # All 4 Wet-Lab BO Studio KPI cards + right-censored delta + rack format delta localized
    assert metrics_by_lbl[get_text("tab3_kpi_observed_total", lang=lang)][0] == f"2 / {len(ledger)}"
    assert metrics_by_lbl[get_text("tab3_kpi_viable_cells", lang=lang)] == (
        "1",
        get_text("bo_right_censored_delta", lang=lang, count=1),
    )
    assert metrics_by_lbl[get_text("tab3_kpi_shorted_failed", lang=lang)][0] == "1"
    assert metrics_by_lbl[get_text("tab3_kpi_free_ot2_wells", lang=lang)][1] == get_text("rack_24", lang=lang)

    all_metric_blob = "\n".join(f"{k} {v} {d}" for k, (v, d) in metrics_by_lbl.items())
    for leaked in (
        "Observed / Total",
        "Viable Cells",
        "right-censored",
        "Shorted / Failed",
        "Free OT-2 Wells",
        "Outside ESOL domain",
        "Standard 2 M ZnSO₄ Reference",
    ):
        assert leaked not in all_metric_blob, f"Leaked EN KPI string {leaked!r} in lang={lang}"
