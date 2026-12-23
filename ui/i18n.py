"""
UI localization helpers and display maps for the ZIB MAP Streamlit Dashboard.
"""

from typing import Optional, Any, Tuple
import streamlit as st
from localization import get_text

SALT_DISPLAY_MAPS = {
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
SALT_DISPLAY_MAP = SALT_DISPLAY_MAPS["en"]

FG_DISPLAY_MAP = {
    "polyol": "Polyol",
    "amide_urea": "Amide / Urea",
    "thiocarbonyl": "Thiocarbonyl",
    "quaternary_ammonium": "Quaternary Ammonium",
    "sulfoxide": "Sulfoxide",
    "ether_polyether": "Ether / Polyether",
    "carboxylate": "Carboxylate",
    "general": "General Organic Motif",
}


def tr(key: str, **kwargs) -> str:
    """Retrieve localized text for the active UI language."""
    current_lang = st.session_state.get("app_language", "en")
    return get_text(key, lang=current_lang, **kwargs)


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
    return FG_DISPLAY_MAP.get(fg_key, fg_key.replace("_", " ").title())


_PROVENANCE_SPEC = {
    "uploaded": ("provenance_uploaded", "badge-teal", "📤"),
    "batch_pdf": ("provenance_batch_pdf", "badge-amber", "📑"),
    "online_mined": ("provenance_online_mined", "badge-purple", "🌐"),
    "curated": ("provenance_curated", "badge-blue", "📚"),
}

_EXPLICIT_PROVENANCE_ALIASES = {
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
    def _build(key: str) -> Tuple[str, str, str, str]:
        loc_key, badge_cls, icon = _PROVENANCE_SPEC[key]
        return key, get_text(loc_key, lang=lang), badge_cls, icon

    # 1. Prefer explicit provenance / data_origin attribute or dict field
    raw_explicit = None
    if isinstance(cand, dict):
        raw_explicit = cand.get("provenance") or cand.get("data_origin")
    else:
        raw_explicit = getattr(cand, "provenance", None) or getattr(cand, "data_origin", None)

    if raw_explicit:
        norm = str(raw_explicit).strip().lower().replace("-", "_").replace(" ", "_")
        if norm in _EXPLICIT_PROVENANCE_ALIASES:
            return _build(_EXPLICIT_PROVENANCE_ALIASES[norm])

    # 2. Tightened fallback heuristics (check specific batch-PDF tags before generic upload)
    metric = (
        (cand.get("similarity_metric", "") if isinstance(cand, dict) else getattr(cand, "similarity_metric", ""))
        or ""
    ).lower()
    rat = (
        (cand.get("rationale", "") if isinstance(cand, dict) else getattr(cand, "rationale", ""))
        or ""
    ).lower()

    if "batch pdf" in metric or "batch literature pdf" in rat or "batch pdf" in rat:
        return _build("batch_pdf")
    if "user uploaded" in metric or "file upload" in metric or "user uploaded additive" in rat or "uploaded additive" in rat:
        return _build("uploaded")
    if (
        "direct literature extraction" in metric
        or "online literature" in metric
        or "semantic scholar" in metric
        or "openalex" in metric
        or "extracted from literature paper" in rat
        or "literature paper:" in rat
    ):
        return _build("online_mined")
    return _build("curated")

