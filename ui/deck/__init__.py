"""Decomposed Step 2 Candidate Deck, Chemical Dossier, Dialogs, and State Subpackage."""

from __future__ import annotations

from ui.deck.candidate_state import (
    PAGE_SIZE, _EDIT_UNIT_OPTIONS, _VALID_PROVENANCES, _VERIFIED_SAMPLE_EXTRACTION_PATH,
    _apply_card_candidate, _apply_modal_merge_choice, _ensure_candidate_provenance,
    _load_verified_demo_candidates, _merge_candidates_into_session,
    _resolve_candidate_concentration_mM, apply_candidate_to_session,
    get_all_additives, remove_candidate_at,
)
from ui.deck.card_deck import render_two_tier_card_deck
from ui.deck.dialogs import (
    _render_edit_additive_popover, _render_post_extraction_reminder_dialog,
    _render_upload_popover, is_formulation_reminder_hidden,
)
from ui.deck.dossier import _render_candidate_chemical_dossier

__all__ = [
    "PAGE_SIZE", "_EDIT_UNIT_OPTIONS", "_VALID_PROVENANCES", "_VERIFIED_SAMPLE_EXTRACTION_PATH",
    "get_all_additives", "_ensure_candidate_provenance", "_resolve_candidate_concentration_mM",
    "_load_verified_demo_candidates", "apply_candidate_to_session", "remove_candidate_at",
    "_apply_card_candidate", "_apply_modal_merge_choice", "_merge_candidates_into_session",
    "is_formulation_reminder_hidden", "_render_post_extraction_reminder_dialog",
    "_render_upload_popover", "_render_edit_additive_popover",
    "_render_candidate_chemical_dossier", "render_two_tier_card_deck",
]
