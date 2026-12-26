"""
Hardened PDF Text & Metadata Extraction with Bounded Resource Guards.
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Inspired by PaperQA2:
Portions of text cleaning & de-hyphenation logic are adapted from PaperQA2
(Apache License, Version 2.0, Copyright (c) FutureHouse).
"""

from __future__ import annotations

import io
import logging
import os
import re
from typing import IO, Any, Dict, List, Optional, Tuple

_default_pypdf: Any
_PDF_PARSE_ERRORS: Tuple[type[BaseException], ...]
_PDF_DECRYPT_ERRORS: Tuple[type[BaseException], ...]
try:
    import pypdf as _pypdf_pkg
    from pypdf.errors import PyPdfError as _PyPdfError

    _default_pypdf = _pypdf_pkg
    _PDF_PARSE_ERRORS = (_PyPdfError, OSError, ValueError, TypeError, RuntimeError, KeyError)
except ImportError:
    _default_pypdf = None
    _PDF_PARSE_ERRORS = (OSError, ValueError, TypeError, RuntimeError, KeyError)

_PDF_DECRYPT_ERRORS = _PDF_PARSE_ERRORS + (NotImplementedError,)

logger = logging.getLogger("PaperExtractor")

# Bounded PDF resource limits (prevents OOM/DoS on Streamlit Cloud)
DEFAULT_MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB
DEFAULT_MAX_PDF_PAGES = 100
DEFAULT_MAX_PDF_CHARS = 500_000

_UNSET = object()

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_STEREO_HYPHEN_RE = re.compile(r"\b([DLRSEZ])-[\t ]*\r?\n[\t ]*([A-Za-z0-9]+)\b")
_WORD_HYPHEN_RE = re.compile(r"(\b[A-Za-z0-9]+)-[\t ]*\r?\n[\t ]*([A-Za-z0-9]+\b)")
_REFERENCES_HEADING_RE = re.compile(
    r"(?:^|\r?\n)[ \t]*(?:\d+(?:\.\d+)?\.?[ \t]+)?"
    r"(?:References|REFERENCES|Bibliography|BIBLIOGRAPHY|Literature[ \t]+Cited|"
    r"Notes[ \t]+and[ \t]+references|Acknowledgements|ACKNOWLEDGEMENTS|"
    r"Acknowledgments|ACKNOWLEDGMENTS)"
    r"[ \t]*[:.]?[ \t]*(?=\r?\n|$)"
)


def clean_invalid_unicode(text: str) -> str:
    """
    Remove invalid unicode, surrogate characters, and non-printable control codes from extracted PDF text.
    (Adapted from PaperQA2 utils).
    """
    if not text:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    return cleaned.encode("utf-8", "ignore").decode("utf-8", "ignore")


def dehyphenate_scientific_text(text: str) -> str:
    """
    Rejoin hyphenated words broken across line breaks in academic PDFs.
    Example: 'ethylenediaminetetra-\\nacetate' -> 'ethylenediaminetetraacetate'
    Preserves stereochemical prefixes like 'D-\\nsorbitol' -> 'D-sorbitol'.
    (Adapted from PaperQA2 readers).
    """
    if not text:
        return ""
    rejoined = _STEREO_HYPHEN_RE.sub(r"\1-\2", text)
    return _WORD_HYPHEN_RE.sub(r"\1\2", rejoined)


def strip_references_section(text: str) -> str:
    """
    Strip trailing References / Bibliography / Acknowledgements section ONLY when
    appearing as a standalone section heading in the latter half of the document.
    Prevents mid-sentence truncation on wrapped lines like 'As shown in previous\\nReferences 1-3...'.
    """
    if not text:
        return ""
    min_pos = int(len(text) * (0.50 if len(text) >= 1000 else 0.40))
    for match in _REFERENCES_HEADING_RE.finditer(text):
        if match.start() >= min_pos:
            return text[: match.start()]
    return text


def _resolve_pdf_stream(pdf_path: Any, cap_bytes: int) -> Tuple[IO[bytes], Optional[IO[bytes]]]:
    """Open or wrap a PDF path, bytes payload, or file-like stream enforcing ``cap_bytes``."""
    if isinstance(pdf_path, (str, os.PathLike)):
        file_size = os.path.getsize(pdf_path)
        if file_size > cap_bytes:
            raise ValueError(f"PDF file exceeds maximum allowed size ({file_size} > {cap_bytes} bytes).")
        fh = open(pdf_path, "rb")
        return fh, fh

    if isinstance(pdf_path, bytes):
        if len(pdf_path) > cap_bytes:
            raise ValueError(f"PDF payload exceeds maximum allowed size ({len(pdf_path)} > {cap_bytes} bytes).")
        return io.BytesIO(pdf_path), None

    if hasattr(pdf_path, "read"):
        if hasattr(pdf_path, "seek"):
            try:
                pdf_path.seek(0)
            except (OSError, AttributeError, io.UnsupportedOperation) as exc:
                logger.debug("Could not seek PDF stream to position 0: %s", exc)
        raw_bytes = pdf_path.read(cap_bytes + 1)
        if not isinstance(raw_bytes, (bytes, bytearray)):
            raise ValueError(f"PDF stream must yield bytes, got {type(raw_bytes).__name__}.")
        if len(raw_bytes) > cap_bytes:
            raise ValueError(f"PDF stream exceeds maximum allowed size (> {cap_bytes} bytes).")
        return io.BytesIO(bytes(raw_bytes)), None

    raise ValueError(f"Unsupported PDF input type: {type(pdf_path)}")


def open_pdf_reader(
    pdf_path: Any,
    *,
    max_bytes: int = DEFAULT_MAX_PDF_BYTES,
    pypdf_module: Any = _UNSET,
) -> Tuple[Any, Optional[IO[bytes]]]:
    """
    Validate ``pypdf`` availability, enforce max byte size, open ``PdfReader``, and check encryption.
    Returns ``(reader, open_file_handle_or_None)``.
    """
    pypdf_mod = _default_pypdf if pypdf_module is _UNSET else pypdf_module
    if pypdf_mod is None:
        raise RuntimeError(
            "PDF parsing unavailable: 'pypdf' is not installed in the active Python environment."
        )

    cap_bytes = max(1024, int(max_bytes))
    stream, fh = _resolve_pdf_stream(pdf_path, cap_bytes)

    try:
        reader = pypdf_mod.PdfReader(stream)
    except _PDF_PARSE_ERRORS as exc:
        if fh is not None:
            fh.close()
        raise ValueError(f"Failed to parse PDF structure: {exc}") from exc

    if getattr(reader, "is_encrypted", False):
        decrypted = False
        try:
            decrypted = bool(reader.decrypt(""))
        except _PDF_DECRYPT_ERRORS as exc:
            logger.debug("Empty-password PDF decryption check failed: %s", exc)
            decrypted = False
        if not decrypted:
            if fh is not None:
                fh.close()
            raise ValueError("PDF is encrypted / password-protected and cannot be parsed without decryption.")

    return reader, fh


def extract_text_from_pdf(
    pdf_path: Any,
    *,
    max_pages: Optional[int] = None,
    max_bytes: int = DEFAULT_MAX_PDF_BYTES,
    max_chars: int = DEFAULT_MAX_PDF_CHARS,
    pypdf_module: Any = _UNSET,
) -> str:
    """
    Extract raw text from a PDF file path, bytes, or file-like stream with strict
    file-size, page-count, and character caps, plus explicit ``pypdf`` & encryption errors.
    """
    reader, fh = open_pdf_reader(pdf_path, max_bytes=max_bytes, pypdf_module=pypdf_module)
    text_pages: List[str] = []
    total_chars = 0
    page_cap = DEFAULT_MAX_PDF_PAGES if max_pages is None else max(1, int(max_pages))
    char_cap = max(1000, int(max_chars))

    try:
        num_pages = min(len(reader.pages), page_cap)
        if len(reader.pages) > page_cap:
            logger.warning(
                "PDF has %d pages; capping extraction to first %d pages.",
                len(reader.pages),
                page_cap,
            )

        for page_num in range(num_pages):
            p_text = reader.pages[page_num].extract_text() or ""
            if not p_text:
                continue
            remaining = char_cap - total_chars
            if remaining <= 0:
                logger.warning(
                    "PDF extracted text reached max_chars limit (%d); truncating remaining pages.",
                    char_cap,
                )
                break
            if len(p_text) > remaining:
                text_pages.append(p_text[:remaining])
                total_chars += remaining
                logger.warning(
                    "PDF extracted text reached max_chars limit (%d); truncating page %d.",
                    char_cap,
                    page_num + 1,
                )
                break
            text_pages.append(p_text)
            total_chars += len(p_text)

        combined_text = "\n\n".join(text_pages)
        return dehyphenate_scientific_text(clean_invalid_unicode(combined_text))
    finally:
        if fh is not None:
            fh.close()


def extract_metadata_from_pdf(
    pdf_path: Any,
    *,
    max_bytes: int = DEFAULT_MAX_PDF_BYTES,
    pypdf_module: Any = _UNSET,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """
    Extract embedded PDF document metadata (title, author, subject) if present.
    Returns ``(metadata_dict, error_message_or_None)``.
    """
    pypdf_mod = _default_pypdf if pypdf_module is _UNSET else pypdf_module
    if pypdf_mod is None:
        return {}, "pypdf is not installed."

    fh: Optional[IO[bytes]] = None
    try:
        reader, fh = open_pdf_reader(pdf_path, max_bytes=max_bytes, pypdf_module=pypdf_mod)
        meta = reader.metadata or {}
        return (
            {
                "title": getattr(meta, "title", None) or (meta.get("/Title") if isinstance(meta, dict) else None),
                "author": getattr(meta, "author", None) or (meta.get("/Author") if isinstance(meta, dict) else None),
                "subject": getattr(meta, "subject", None) or (meta.get("/Subject") if isinstance(meta, dict) else None),
            },
            None,
        )
    except _PDF_PARSE_ERRORS as exc:
        logger.debug("PDF metadata extraction skipped: %s", exc)
        return {}, str(exc)
    finally:
        if fh is not None:
            fh.close()
