"""
UI localization helpers and display maps for the ZIB MAP Streamlit Dashboard.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import streamlit as st

from localization import get_text

SALT_DISPLAY_MAPS: Dict[str, Dict[str, str]] = {
    "en": {
        "ZnSO4": "ZnSO₄ — Zinc Sulfate (Standard Aqueous Baseline)",
        "Zn(OTf)2": "Zn(OTf)₂ — Zinc Triflate (Fluorinated Interphase)",
        "Zn(ClO4)2": "Zn(ClO₄)₂ — Zinc Perchlorate (Fast Desolvation)",
        "Zn(TFSI)2": "Zn(TFSI)₂ — Zinc TFSI (Water-in-Salt / High Voltage)",
        "ZnCl2": "ZnCl₂ — Zinc Chloride (High Concentration Hydrate)",
        "Zn(CH3COO)2": "Zn(CH₃COO)₂ — Zinc Acetate (Mild Buffer)",
    },
    "fr": {
        "ZnSO4": "ZnSO₄ — Sulfate de Zinc (Référence Aqueuse Standard)",
        "Zn(OTf)2": "Zn(OTf)₂ — Triflate de Zinc (Interphase Fluorée)",
        "Zn(ClO4)2": "Zn(ClO₄)₂ — Perchlorate de Zinc (Désolvatation Rapide)",
        "Zn(TFSI)2": "Zn(TFSI)₂ — TFSI de Zinc (Water-in-Salt / Haute Tension)",
        "ZnCl2": "ZnCl₂ — Chlorure de Zinc (Hydrate Haute Concentration)",
        "Zn(CH3COO)2": "Zn(CH₃COO)₂ — Acétate de Zinc (Tampon Doux)",
    },
    "zh": {
        "ZnSO4": "ZnSO₄ — 硫酸锌 (标准水系基准)",
        "Zn(OTf)2": "Zn(OTf)₂ — 三氟甲磺酸锌 (含氟界面相)",
        "Zn(ClO4)2": "Zn(ClO₄)₂ — 高氯酸锌 (快速去溶剂化)",
        "Zn(TFSI)2": "Zn(TFSI)₂ — 双三氟甲磺酰亚胺锌 (高浓度盐包水/高电压)",
        "ZnCl2": "ZnCl₂ — 氯化锌 (高浓度水合物)",
        "Zn(CH3COO)2": "Zn(CH₃COO)₂ — 乙酸锌 (温和缓冲体系)",
    },
}
SALT_DISPLAY_MAP: Dict[str, str] = SALT_DISPLAY_MAPS["en"]


def get_current_lang() -> str:
    """Return the active UI language code (`en`, `fr`, or `zh`)."""
    return str(st.session_state.get("app_language", "en") or "en")


def tr(key: str, **kwargs: Any) -> str:
    """Retrieve localized text for the active UI language."""
    return get_text(key, lang=get_current_lang(), **kwargs)


def format_failure_mode(mode: Optional[str]) -> str:
    """Format internal failure mode identifier to clean, human-readable scientific phrasing."""
    if not mode or mode in ("none", "None", ""):
        return tr("failure_none")
    key = f"failure_{mode}"
    localized = tr(key)
    if localized != key:
        return localized
    clean = str(mode).replace("_", " ").strip().title()
    if "Dendritic" in clean and "Circuit" not in clean:
        clean = "Dendritic Short Circuit"
    return clean


def format_fg_label(fg_key: str, lang: str = "en") -> str:
    """Format functional group key into a localized display label."""
    loc_key = f"fg_name_{fg_key}"
    translated = get_text(loc_key, lang=lang)
    if translated and translated != loc_key:
        return translated
    return fg_key.replace("_", " ").title()


def format_similarity_metric(metric: Optional[str], lang: str = "en") -> str:
    """Format a similarity_metric tag with localized source and qualifier labels."""
    raw = str(metric or "").strip()
    if not raw:
        return "Tanimoto"
    out = raw
    for src, loc_key in (
        ("Curated DB", "sim_source_curated_db"),
        ("PubChem Live", "sim_source_pubchem_live"),
        ("Core-Standardized", "sim_core_standardized"),
        ("below threshold fallback", "sim_below_threshold_fallback"),
    ):
        if src in out:
            out = out.replace(src, get_text(loc_key, lang=lang))
    return out


_PROVENANCE_SPEC: Dict[str, Tuple[str, str, str]] = {
    "uploaded": ("provenance_uploaded", "badge-teal", "📤"),
    "batch_pdf": ("provenance_batch_pdf", "badge-amber", "📑"),
    "online_mined": ("provenance_online_mined", "badge-purple", "🌐"),
    "curated": ("provenance_curated", "badge-blue", "📚"),
}

_EXPLICIT_PROVENANCE_ALIASES: Dict[str, str] = {
    "uploaded": "uploaded",
    "upload": "uploaded",
    "user_uploaded": "uploaded",
    "user_upload": "uploaded",
    "file_upload": "uploaded",
    "batch_pdf": "batch_pdf",
    "pdf": "batch_pdf",
    "pdf_upload": "batch_pdf",
    "batch_pdf_ingestion": "batch_pdf",
    "online_mined": "online_mined",
    "online": "online_mined",
    "openalex": "online_mined",
    "semantic_scholar": "online_mined",
    "europe_pmc": "online_mined",
    "literature_mined": "online_mined",
    "literature_online": "online_mined",
    "verified_oa_sample": "online_mined",
    "curated": "curated",
    "curated_library": "curated",
    "curated_pool": "curated",
    "pubchem_analogue": "curated",
    "similarity": "curated",
}


_PROV_BATCH_METRIC: Tuple[str, ...] = ("batch pdf",)
_PROV_BATCH_RAT: Tuple[str, ...] = ("batch literature pdf", "batch pdf")
_PROV_UPLOAD_METRIC: Tuple[str, ...] = ("user uploaded", "file upload")
_PROV_UPLOAD_RAT: Tuple[str, ...] = ("user uploaded additive", "uploaded additive")
_PROV_ONLINE_METRIC: Tuple[str, ...] = ("direct literature", "online", "semantic scholar", "openalex")
_PROV_ONLINE_RAT: Tuple[str, ...] = ("extracted from literature paper", "literature paper:")


def _contains_any(text: str, needles: Tuple[str, ...]) -> bool:
    return any(n in text for n in needles)


def _cand_field(cand: Any, key: str, default: Any = None) -> Any:
    return cand.get(key, default) if isinstance(cand, dict) else getattr(cand, key, default)


def infer_candidate_provenance_key(
    cand: Any,
    default_provenance: Optional[str] = None,
) -> str:
    """Resolve canonical candidate provenance key (`uploaded`, `batch_pdf`, `online_mined`, `curated`)."""
    for raw in (_cand_field(cand, "provenance") or _cand_field(cand, "data_origin"), default_provenance):
        if raw:
            norm = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
            if norm in _EXPLICIT_PROVENANCE_ALIASES:
                return _EXPLICIT_PROVENANCE_ALIASES[norm]

    metric = str(_cand_field(cand, "similarity_metric", "") or "").lower()
    rat = str(_cand_field(cand, "rationale", "") or "").lower()
    if _contains_any(metric, _PROV_BATCH_METRIC) or _contains_any(rat, _PROV_BATCH_RAT):
        return "batch_pdf"
    if _contains_any(metric, _PROV_UPLOAD_METRIC) or _contains_any(rat, _PROV_UPLOAD_RAT):
        return "uploaded"
    is_lit = bool(_cand_field(cand, "is_literature_additive", False))
    if (
        _contains_any(metric, _PROV_ONLINE_METRIC)
        or _contains_any(rat, _PROV_ONLINE_RAT)
        or (is_lit and bool(_cand_field(cand, "source_paper_title")))
    ):
        return "online_mined"
    return "curated"


def get_candidate_provenance(cand: Any, lang: str = "en") -> Tuple[str, str, str, str]:
    """
    Determine candidate provenance origin, preferring an explicit provenance field
    (`provenance` / `data_origin`) over tightened fallback heuristics:
    - User Uploaded ('uploaded')
    - Batch Ingested PDF ('batch_pdf')
    - Online Mined Paper ('online_mined')
    - Curated Library ('curated')
    Returns: (provenance_key, badge_label, badge_class, icon)
    """
    key = infer_candidate_provenance_key(cand)
    loc_key, badge_cls, icon = _PROVENANCE_SPEC[key]
    return key, get_text(loc_key, lang=lang), badge_cls, icon
