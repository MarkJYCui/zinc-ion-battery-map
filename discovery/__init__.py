"""
Phase 1: Literature Discovery & Extraction Engine for Zinc-Ion Batteries.
Modular package export.
"""

from .search import (
    SemanticScholarClient,
    clean_scientific_text,
    load_verified_sample_papers,
    VERIFIED_SAMPLE_PAPERS,
)
from .extractor import PaperExtractor, verify_evidence_in_text
from .similarity import (
    RDKitSimilarityEngine,
    CURATED_ZIB_ADDITIVES,
    calculate_delaney_esol,
    calculate_esol,
    get_aromatic_proportion,
)
from .literature_engine import LiteratureDiscoveryEngine, clean_llm_json_output

__all__ = [
    "SemanticScholarClient",
    "clean_scientific_text",
    "load_verified_sample_papers",
    "VERIFIED_SAMPLE_PAPERS",
    "PaperExtractor",
    "verify_evidence_in_text",
    "RDKitSimilarityEngine",
    "CURATED_ZIB_ADDITIVES",
    "calculate_delaney_esol",
    "calculate_esol",
    "get_aromatic_proportion",
    "LiteratureDiscoveryEngine",
    "clean_llm_json_output",
]

