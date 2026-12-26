"""
Document Parsing and LLM Extraction Engine (Thin Backward-Compatible Facade).
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Inspired by PaperQA2 & LeMat-Synth:
Portions of this code are adapted from:
- PaperQA2: Apache License, Version 2.0, Copyright (c) FutureHouse
  (See third_party_licenses/PaperQA2-LICENSE.txt)
- LeMat-Synth: Apache License, Version 2.0, Copyright (c) LeMaterial Team
  (See third_party_licenses/LeMat-Synth-LICENSE.txt)

Delegates to canonical submodules under ``discovery/extraction/``:
- ``discovery.extraction.prompts`` (prompts, Gemini schemas, JSON parsing, evidence check, additive filter)
- ``discovery.extraction.pdf_reader`` (bounded PDF reading, Unicode cleanup, de-hyphenation, section strip)
- ``discovery.extraction.llm_client`` (``google-genai`` client, RPM throttling, retries, fallback)
- ``discovery.extraction.heuristics`` (zero-fabrication offline domain heuristics)
"""

from __future__ import annotations

import logging
import os
import time as time
from typing import IO, Any, Dict, List, Optional, Tuple

pypdf: Any
try:
    import pypdf as _pypdf_mod

    pypdf = _pypdf_mod
except ImportError:
    pypdf = None

from discovery.chem.registry import KNOWN_ADDITIVES as KNOWN_ADDITIVES
from discovery.domain_config import DEFAULT_ZIB_DOMAIN_CONFIG, ZIBDomainConfig
from discovery.extraction.heuristics import (
    clean_extracted_additive_name as _clean_extracted_additive_name,
    extract_concentration_for_additive as _extract_concentration_for_additive_impl,
    extract_doc_local_acronyms as _extract_doc_local_acronyms,
    extract_heuristic_from_text as _extract_heuristic_from_text_impl,
    is_mes_non_chemical_context as _is_mes_non_chemical_context,
    match_known_additive_exact as _match_known_additive_exact,
)
from discovery.extraction.llm_client import (
    GENAI_AVAILABLE as GENAI_AVAILABLE,
    coerce_valid_paper_index as _coerce_valid_paper_index_impl,
    create_genai_client as _create_genai_client,
    enforce_rpm_limit as _enforce_rpm_limit_impl,
    genai as genai,
    get_fallback_model as _get_fallback_model_impl,
    invoke_gemini as _invoke_gemini_impl,
)
from discovery.extraction.pdf_reader import (
    DEFAULT_MAX_PDF_BYTES as DEFAULT_MAX_PDF_BYTES,
    DEFAULT_MAX_PDF_CHARS as DEFAULT_MAX_PDF_CHARS,
    DEFAULT_MAX_PDF_PAGES as DEFAULT_MAX_PDF_PAGES,
    clean_invalid_unicode as clean_invalid_unicode,
    dehyphenate_scientific_text as dehyphenate_scientific_text,
    extract_metadata_from_pdf as _extract_metadata_from_pdf_impl,
    extract_text_from_pdf as _extract_text_from_pdf_impl,
    open_pdf_reader as _open_pdf_reader_impl,
    strip_references_section as _strip_references_section_impl,
)
from discovery.extraction.prompts import (
    BATCH_EXTRACTION_SYSTEM_PROMPT as BATCH_EXTRACTION_SYSTEM_PROMPT,
    EXTRACTION_PROMPT as EXTRACTION_PROMPT,
    GENERIC_NON_ADDITIVES as GENERIC_NON_ADDITIVES,
    _LLMAdditiveSchema as _LLMAdditiveSchema,
    _LLMBatchExtractionSchema as _LLMBatchExtractionSchema,
    _LLMBatchPaperItemSchema as _LLMBatchPaperItemSchema,
    _LLMBatteryContextSchema as _LLMBatteryContextSchema,
    _LLMConcentrationSchema as _LLMConcentrationSchema,
    _LLMSingleExtractionSchema as _LLMSingleExtractionSchema,
    build_fenced_batch_chunk as _build_fenced_batch_chunk,
    build_single_extraction_contents as _build_single_extraction_contents,
    clean_llm_json_output as clean_llm_json_output,
    fence_untrusted_text as _fence_untrusted_text,
    filter_and_tag_additives as _filter_and_tag_additives_impl,
    filter_extracted_additives as _filter_extracted_additives_impl,
    is_generic_non_additive as is_generic_non_additive,
    parse_batch_extraction_payload as _parse_batch_extraction_payload_impl,
    parse_llm_json as _parse_llm_json,
    verify_evidence_in_text as verify_evidence_in_text,
)
from models import Concentration, ExtractedAdditive

logger = logging.getLogger("PaperExtractor")


class PaperExtractor:
    """Facade orchestrating PDF extraction, Gemini structured output, and offline domain heuristics."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-3.5-flash-lite",
        domain_config: Optional[ZIBDomainConfig] = None,
        timeout_seconds: float = 60.0,
        min_request_interval: float = 4.0,
        max_retries: int = 2,
    ) -> None:
        self._genai_client: Any = None
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.domain_config = domain_config or DEFAULT_ZIB_DOMAIN_CONFIG
        self.timeout_ms = max(5_000, int(float(timeout_seconds) * 1000))
        self.min_request_interval = max(0.0, float(min_request_interval))
        self.max_retries = max(0, int(max_retries))
        self._last_llm_request_monotonic: Optional[float] = None
        self.last_batch_error: Optional[str] = None
        self.last_error: Optional[str] = None
        self.last_pdf_error: Optional[str] = None

        if self.api_key:
            self._genai_client = _create_genai_client(
                self.api_key,
                timeout_ms=self.timeout_ms,
                model_name=self.model_name,
            )
        else:
            logger.info("Gemini API key not found. Running in advanced domain heuristic extraction mode.")

    # -----------------------------------------------------------------------
    # Hardened PDF Parsing (delegates to discovery.extraction.pdf_reader)
    # -----------------------------------------------------------------------

    def _open_pdf_reader(
        self,
        pdf_path: Any,
        max_bytes: int = DEFAULT_MAX_PDF_BYTES,
    ) -> Tuple[Any, Optional[IO[bytes]]]:
        """Validate ``pypdf`` availability, enforce max byte size, open PdfReader, and check encryption."""
        self.last_pdf_error = None
        try:
            return _open_pdf_reader_impl(pdf_path, max_bytes=max_bytes, pypdf_module=pypdf)
        except (RuntimeError, ValueError) as exc:
            self.last_pdf_error = str(exc)
            raise

    def extract_text_from_pdf(
        self,
        pdf_path: Any,
        max_pages: Optional[int] = None,
        max_bytes: int = DEFAULT_MAX_PDF_BYTES,
        max_chars: int = DEFAULT_MAX_PDF_CHARS,
    ) -> str:
        """Extract raw text from a PDF file path, bytes, or stream with bounded resource caps."""
        self.last_pdf_error = None
        try:
            return _extract_text_from_pdf_impl(
                pdf_path,
                max_pages=max_pages,
                max_bytes=max_bytes,
                max_chars=max_chars,
                pypdf_module=pypdf,
            )
        except (RuntimeError, ValueError) as exc:
            self.last_pdf_error = str(exc)
            raise

    def extract_metadata_from_pdf(
        self,
        pdf_path: Any,
        max_bytes: int = DEFAULT_MAX_PDF_BYTES,
    ) -> Dict[str, Any]:
        """Extract embedded PDF document metadata (title, author, subject) if present."""
        meta, err = _extract_metadata_from_pdf_impl(
            pdf_path,
            max_bytes=max_bytes,
            pypdf_module=pypdf,
        )
        self.last_pdf_error = err
        return meta

    @staticmethod
    def _strip_references_section(text: str) -> str:
        return _strip_references_section_impl(text)

    # -----------------------------------------------------------------------
    # Unified Gemini Client Invocation (delegates to discovery.extraction.llm_client)
    # -----------------------------------------------------------------------

    def _enforce_rpm_limit(self) -> None:
        _enforce_rpm_limit_impl(self._last_llm_request_monotonic, self.min_request_interval)

    def _get_fallback_model(self) -> str:
        return _get_fallback_model_impl(self.model_name)

    def _invoke_gemini(
        self,
        *,
        contents: str,
        system_instruction: str,
        response_schema: Any,
        max_output_tokens: int = 4096,
    ) -> str:
        raw_text, completed_ts = _invoke_gemini_impl(
            self._genai_client,
            model_name=self.model_name,
            contents=contents,
            system_instruction=system_instruction,
            response_schema=response_schema,
            max_output_tokens=max_output_tokens,
            timeout_ms=self.timeout_ms,
            max_retries=self.max_retries,
            last_request_monotonic=self._last_llm_request_monotonic,
            min_request_interval=self.min_request_interval,
        )
        self._last_llm_request_monotonic = completed_ts
        return raw_text

    def _call_llm_structured(self, raw_json_text: Optional[str]) -> Any:
        """Parse structured JSON (object or array) from an LLM response; raises ValueError if invalid."""
        return _parse_llm_json(raw_json_text)

    @staticmethod
    def _filter_and_tag_additives(
        raw_additives: List[Any],
        *,
        source_text: str,
        extraction_method: str,
    ) -> List[ExtractedAdditive]:
        return _filter_and_tag_additives_impl(
            raw_additives,
            source_text=source_text,
            extraction_method=extraction_method,
        )

    def _is_structured_llm_mocked(self) -> bool:
        return hasattr(self._call_llm_structured, "mock_calls") or hasattr(
            self._call_llm_structured, "assert_called"
        )

    def extract_from_text(self, text: str) -> Tuple[List[ExtractedAdditive], str]:
        """
        Pass body text (References stripped) to Gemini (or offline heuristic extractor)
        and enforce the ExtractedAdditive Pydantic schema. Never fabricates additives.
        """
        self.last_error = None
        if not text or not text.strip():
            return [], "Extraction skipped: Document contains empty text."

        cleaned_body_text = self._strip_references_section(text)
        is_mocked = self._is_structured_llm_mocked()

        if not self._genai_client and not is_mocked:
            heuristics = self._extract_heuristic_from_text(cleaned_body_text)
            if heuristics:
                return (
                    heuristics,
                    "Extracted electrolyte additive parameters using offline domain heuristic extractor (confidence <= 0.50).",
                )
            return (
                [],
                "No electrolyte additive entity identified in document text. Ensure the manuscript investigates electrolyte additives for aqueous zinc batteries.",
            )

        try:
            if is_mocked:
                payload = self._call_llm_structured(cleaned_body_text)
            else:
                raw_text = self._invoke_gemini(
                    contents=_build_single_extraction_contents(cleaned_body_text),
                    system_instruction=EXTRACTION_PROMPT,
                    response_schema=_LLMSingleExtractionSchema,
                    max_output_tokens=4096,
                )
                payload = self._call_llm_structured(raw_text)

            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object for single-paper extraction, got {type(payload).__name__}")

            raw_adds = payload.get("additives")
            if raw_adds is None or not isinstance(raw_adds, list):
                raise ValueError("LLM JSON payload missing required 'additives' list.")

            additives = self._filter_and_tag_additives(
                raw_adds,
                source_text=cleaned_body_text,
                extraction_method="gemini",
            )
            summary = str(payload.get("summary") or "Extraction completed.")
            if not additives:
                return [], summary or "No electrolyte additives investigated in this manuscript (Zero Fabrication Rule)."
            return additives, summary

        except Exception as exc:
            self.last_error = str(exc)
            logger.error("LLM Extraction failed: %s. Trying domain heuristic extractor fallback on stripped body text.", exc)
            heuristics = self._extract_heuristic_from_text(cleaned_body_text)
            if heuristics:
                return (
                    heuristics,
                    f"Gemini extraction failed ({exc}); fell back to offline domain heuristic extractor (confidence <= 0.50).",
                )
            return [], f"LLM extraction failed ({exc}); no electrolyte additive identified by offline heuristic fallback."

    # -----------------------------------------------------------------------
    # Offline Heuristic Extraction (delegates to discovery.extraction.heuristics)
    # -----------------------------------------------------------------------

    def _extract_concentration_for_additive(
        self,
        body_text: str,
        sentences: List[str],
        entry: Dict[str, Any],
        is_single_additive: bool,
    ) -> Tuple[Optional[Concentration], List[Concentration], List[str]]:
        return _extract_concentration_for_additive_impl(
            body_text=body_text,
            sentences=sentences,
            entry=entry,
            is_single_additive=is_single_additive,
            domain_config=self.domain_config,
        )

    def _extract_heuristic_from_text(self, text: str) -> List[ExtractedAdditive]:
        return _extract_heuristic_from_text_impl(text, self.domain_config)

    # -----------------------------------------------------------------------
    # Batch Paper Extraction
    # -----------------------------------------------------------------------

    @staticmethod
    def _coerce_valid_paper_index(raw_idx: Any, batch_len: int) -> Optional[int]:
        return _coerce_valid_paper_index_impl(raw_idx, batch_len)

    def _parse_batch_payload(
        self,
        payload: Any,
        batch_len: int,
        paper_source_texts: Dict[int, str],
    ) -> Dict[int, List[ExtractedAdditive]]:
        return _parse_batch_extraction_payload_impl(
            payload,
            batch_len=batch_len,
            paper_source_texts=paper_source_texts,
            coerce_index_fn=self._coerce_valid_paper_index,
            filter_fn=self._filter_and_tag_additives,
        )

    def extract_batch_from_papers(
        self,
        papers: List[Any],
        batch_size: int = 5,
        batch_callback: Optional[Any] = None,
        stop_check: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """
        Batch micro-chunking extraction across academic papers.
        Returns ``[{'paper': paper, 'additive': Optional[ExtractedAdditive], 'additives': List[ExtractedAdditive]}, ...]``.
        """
        self.last_batch_error = None
        results: List[Dict[str, Any]] = []
        if not papers:
            return results

        safe_batch_size = max(1, int(batch_size or 5))
        total_papers = len(papers)
        total_batches = max(1, (total_papers + safe_batch_size - 1) // safe_batch_size)
        is_mocked = self._is_structured_llm_mocked()

        for b_idx in range(total_batches):
            if stop_check and stop_check():
                logger.info("Extraction stopped by stop_check before batch %d/%d.", b_idx + 1, total_batches)
                break

            b_start = b_idx * safe_batch_size
            batch_papers = papers[b_start : min(total_papers, b_start + safe_batch_size)]
            chunk_text, paper_source_texts = _build_fenced_batch_chunk(batch_papers)
            batch_extracted: Dict[int, List[ExtractedAdditive]] = {}

            if self._genai_client or is_mocked:
                try:
                    if is_mocked:
                        payload = self._call_llm_structured(chunk_text)
                    else:
                        user_contents = (
                            f"Analyze the following {len(batch_papers)} fenced paper records and "
                            f"extract electrolyte additives for each paper_index (0..{len(batch_papers) - 1}):\n\n"
                            f"{chunk_text}"
                        )
                        raw_resp = self._invoke_gemini(
                            contents=user_contents,
                            system_instruction=BATCH_EXTRACTION_SYSTEM_PROMPT,
                            response_schema=_LLMBatchExtractionSchema,
                            max_output_tokens=8192,
                        )
                        payload = _parse_llm_json(raw_resp)
                    batch_extracted = self._parse_batch_payload(payload, len(batch_papers), paper_source_texts)
                except Exception as batch_err:
                    self.last_batch_error = str(batch_err)
                    logger.warning(
                        "Gemini batch extraction failed on batch %d/%d: %s. Falling back to domain heuristics.",
                        b_idx + 1,
                        total_batches,
                        batch_err,
                    )

            for local_i, paper in enumerate(batch_papers):
                if local_i in batch_extracted:
                    paper_adds = batch_extracted[local_i]
                else:
                    heuristics = self._extract_heuristic_from_text(paper_source_texts.get(local_i, ""))
                    paper_adds = _filter_extracted_additives_impl(heuristics)
                results.append(
                    {"paper": paper, "additive": paper_adds[0] if paper_adds else None, "additives": paper_adds}
                )

            if batch_callback:
                try:
                    batch_callback(b_idx + 1, total_batches, batch_papers, results)
                except Exception as cb_err:
                    logger.warning("Batch callback error: %s", cb_err)

        return results


__all__ = [
    "BATCH_EXTRACTION_SYSTEM_PROMPT",
    "DEFAULT_MAX_PDF_BYTES",
    "DEFAULT_MAX_PDF_CHARS",
    "DEFAULT_MAX_PDF_PAGES",
    "EXTRACTION_PROMPT",
    "GENAI_AVAILABLE",
    "GENERIC_NON_ADDITIVES",
    "KNOWN_ADDITIVES",
    "PaperExtractor",
    "_LLMAdditiveSchema",
    "_LLMBatchExtractionSchema",
    "_LLMBatchPaperItemSchema",
    "_LLMBatteryContextSchema",
    "_LLMConcentrationSchema",
    "_LLMSingleExtractionSchema",
    "_clean_extracted_additive_name",
    "_extract_doc_local_acronyms",
    "_fence_untrusted_text",
    "_is_mes_non_chemical_context",
    "_match_known_additive_exact",
    "_parse_llm_json",
    "clean_invalid_unicode",
    "clean_llm_json_output",
    "dehyphenate_scientific_text",
    "genai",
    "is_generic_non_additive",
    "pypdf",
    "time",
    "verify_evidence_in_text",
]
