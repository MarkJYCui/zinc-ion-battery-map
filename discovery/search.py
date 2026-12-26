"""
Open-Access Academic Search Client (Semantic Scholar, OpenAlex & Europe PMC).
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Queries open-access academic literature for zinc-ion battery electrolyte additives.
Features transparent fallback from Semantic Scholar to OpenAlex when unauthenticated
rate limits (HTTP 429) are encountered, plus bounded parallel Europe PMC abstract recovery.
Never fabricates papers or DOIs when live APIs fail or exhaust results.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

from pydantic import ValidationError
import requests

from discovery.http_client import (
    DEFAULT_RETRYABLE_STATUS_CODES as _RETRYABLE_STATUS_CODES,
    request_with_retry as _http_request_with_retry,
)
from discovery.text_formatting import clean_scientific_text as clean_scientific_text
from models import PaperMetadata

logger = logging.getLogger(__name__)

_DEFAULT_MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB hard cap for downloaded OA PDFs
_VERIFIED_SAMPLES_PATH = (
    Path(__file__).resolve().parent.parent / "samples" / "test_abstracts.json"
)
_NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9]")
_DOI_PREFIX_RE = re.compile(r"^https?://(?:dx\.)?doi\.org/", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _normalize_doi_key(doi: Optional[str]) -> str:
    return (doi or "").lower().strip()


def _normalize_title_key(title: Optional[str]) -> str:
    return _NON_ALNUM_RE.sub("", (title or "").lower())


def _append_unique_papers(
    candidates: Sequence[PaperMetadata],
    target: List[PaperMetadata],
    *,
    seen_dois: Set[str],
    seen_titles: Set[str],
    limit: int,
) -> int:
    """Append deduplicated papers into ``target`` up to ``limit``, updating seen DOI/title sets."""
    added = 0
    for paper in candidates:
        if len(target) >= limit:
            break
        doi_k = _normalize_doi_key(paper.doi)
        title_k = _normalize_title_key(paper.title)
        if doi_k and doi_k in seen_dois:
            continue
        if title_k and title_k in seen_titles:
            continue
        target.append(paper)
        added += 1
        if doi_k:
            seen_dois.add(doi_k)
        if title_k:
            seen_titles.add(title_k)
    return added


def load_verified_sample_papers(
    samples_path: Optional[Path] = None,
) -> List[PaperMetadata]:
    """
    Load verified Gold Open Access (CC-BY-4.0) ZIB sample papers from
    ``samples/test_abstracts.json``.

    Never fabricates papers, authors, or DOIs; returns ``[]`` if the verified
    sample bundle is absent or unreadable.
    """
    target_path = Path(samples_path) if samples_path is not None else _VERIFIED_SAMPLES_PATH
    if not target_path.is_file():
        return []
    try:
        raw_items = json.loads(target_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("Failed to read verified OA sample papers from %s: %s", target_path, exc)
        return []
    if not isinstance(raw_items, list):
        return []

    papers: List[PaperMetadata] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        rec = dict(item)
        if rec.get("title"):
            rec["title"] = clean_scientific_text(str(rec["title"]).strip())
        if rec.get("abstract"):
            rec["abstract"] = clean_scientific_text(str(rec["abstract"]).strip())
        rec.setdefault("data_origin", "verified_oa_sample")
        try:
            papers.append(PaperMetadata.model_validate(rec))
        except (ValidationError, ValueError, TypeError) as exc:
            logger.debug("Skipping invalid verified sample record: %s", exc)
    return papers


# Verified CC-BY-4.0 sample papers (strictly real OA records from samples/test_abstracts.json;
# NEVER injected into live SemanticScholarClient.search_papers results).
VERIFIED_SAMPLE_PAPERS: List[PaperMetadata] = load_verified_sample_papers()

# Backward-compatible export alias for demo UI modules (strictly verified OA papers, zero fabrication).
OFFLINE_SAMPLE_PAPERS: List[PaperMetadata] = VERIFIED_SAMPLE_PAPERS


def get_offline_sample_papers(
    query: str = "",
    limit: int = 25,
    sort: str = "relevance",
    offset: int = 0,
) -> List[PaperMetadata]:
    """
    Rank and slice ONLY the verified CC-BY-4.0 sample papers loaded from
    ``samples/test_abstracts.json``.

    Never synthesizes fabricated papers or placeholder DOIs, and is NEVER called
    by ``SemanticScholarClient.search_papers``.
    """
    pool = [p.model_copy(deep=True) for p in VERIFIED_SAMPLE_PAPERS]
    safe_offset = max(0, int(offset or 0))
    safe_limit = max(0, int(limit or 0))
    if not pool or safe_limit <= 0 or safe_offset >= len(pool):
        return []

    if query and query.strip() and query != SemanticScholarClient.DEFAULT_QUERY:
        raw_terms = [t.lower().strip('"\'.,;()[]') for t in query.split() if len(t) > 1]
        scored: List[Tuple[int, PaperMetadata]] = []
        for p in pool:
            title_l = (p.title or "").lower()
            abs_l = (p.abstract or "").lower()
            text = f"{title_l} {abs_l}"
            score = sum(2 if t in title_l else (1 if t in text else 0) for t in raw_terms)
            scored.append((score, p))
        scored.sort(key=lambda x: x[0], reverse=True)
        pool = [p for _, p in scored]

    if sort == "date":
        pool.sort(key=lambda p: p.year or 0, reverse=True)
    elif sort == "citations":
        pool.sort(key=lambda p: p.citation_count or 0, reverse=True)

    return pool[safe_offset : safe_offset + safe_limit]


def _build_openalex_year_filter(year: Optional[str]) -> Optional[str]:
    """Translate Semantic Scholar style year strings ('2023', '2020-2024', '2021-', '-2023') to OpenAlex filter syntax."""
    if not year or not str(year).strip():
        return None
    y_str = str(year).strip()
    m_single = re.fullmatch(r"(\d{4})", y_str)
    if m_single:
        return f"publication_year:{m_single.group(1)}"
    m_range = re.fullmatch(r"(\d{4})\s*-\s*(\d{4})", y_str)
    if m_range:
        start_y, end_y = int(m_range.group(1)), int(m_range.group(2))
        lo, hi = (start_y, end_y) if start_y <= end_y else (end_y, start_y)
        return f"publication_year:{lo}-{hi}"
    m_from = re.fullmatch(r"(\d{4})\s*-", y_str)
    if m_from:
        return f"publication_year:>{int(m_from.group(1)) - 1}"
    m_to = re.fullmatch(r"-\s*(\d{4})", y_str)
    if m_to:
        return f"publication_year:<{int(m_to.group(1)) + 1}"
    return None


def _is_safe_https_download_url(url: str) -> Tuple[bool, str]:
    """Validate that a PDF download URL uses HTTPS and does not point to loopback/private/link-local hosts."""
    if not url or not isinstance(url, str):
        return False, "Empty download URL"
    try:
        parsed = urlparse(url.strip())
    except (ValueError, AttributeError) as exc:
        logger.debug("Malformed PDF download URL '%s': %s", url, exc)
        return False, "Malformed URL"
    if parsed.scheme.lower() != "https":
        return False, f"Disallowed URL scheme '{parsed.scheme}'; only https:// is permitted"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "Missing hostname in URL"
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        return False, f"Disallowed local host '{host}'"
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            return False, f"Disallowed non-public IP '{host}'"
    except ValueError:
        pass
    return True, ""


def _coerce_non_negative_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        iv = int(val)
        return iv if iv >= 0 else None
    except (ValueError, TypeError):
        return None


class SemanticScholarClient:
    """
    Search client with primary support for Semantic Scholar and
    transparent fallback to OpenAlex when unauthenticated rate limits occur.

    Returns ONLY authentic API results plus explicit status/warning metadata
    (``last_search_status`` / ``last_search_warning``) when APIs fail or exhaust results.
    """

    SEMANTIC_SCHOLAR_BASE = "https://api.semanticscholar.org/graph/v1"
    OPENALEX_BASE = "https://api.openalex.org/works"
    EUROPEPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    DEFAULT_QUERY = '"zinc-ion battery" "electrolyte additive"'
    SEARCH_FIELDS = "paperId,title,abstract,authors,year,venue,externalIds,openAccessPdf,citationCount"

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout_seconds: int = 15,
        session: Optional[requests.Session] = None,
        mailto: Optional[str] = None,
        max_retries: int = 2,
        backoff_base: float = 0.5,
        epmc_max_papers: int = 10,
        epmc_total_budget_seconds: float = 10.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
        self.timeout = timeout_seconds
        self._owns_session = session is None
        self.session = session or requests.Session()
        self.mailto = (
            mailto
            or os.environ.get("MAP_CONTACT_EMAIL")
            or os.environ.get("OPENALEX_MAILTO")
            or None
        )
        self.max_retries = max(0, int(max_retries))
        self.backoff_base = max(0.0, float(backoff_base))
        self.epmc_max_papers = max(0, int(epmc_max_papers))
        self.epmc_total_budget_seconds = max(0.5, float(epmc_total_budget_seconds))
        self._last_s2_error: Optional[str] = None
        self._last_oa_error: Optional[str] = None
        self.last_search_status: Dict[str, Any] = {
            "status": "idle",
            "sources_used": [],
            "warnings": [],
            "errors": {},
            "requested_limit": 0,
            "returned_count": 0,
        }
        self.last_search_warning: Optional[str] = None

    def close(self) -> None:
        """Close the underlying HTTP session if owned by this client."""
        if self._owns_session and self.session is not None:
            try:
                self.session.close()
            except (OSError, requests.RequestException) as exc:
                logger.debug("Failed to close SemanticScholarClient session cleanly: %s", exc)

    def __enter__(self) -> SemanticScholarClient:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _get_headers(self, include_api_key: bool = True) -> Dict[str, str]:
        if self.mailto:
            ua = f"Autonomous-MAP-DiscoveryEngine/1.0 (Zinc-Ion Battery SDL; mailto:{self.mailto})"
        else:
            ua = "Autonomous-MAP-DiscoveryEngine/1.0 (Zinc-Ion Battery SDL)"
        headers = {"User-Agent": ua}
        if include_api_key and self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    def _request_with_retry(
        self,
        url: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        stream: bool = False,
        retry_on_429: bool = True,
        max_retries: Optional[int] = None,
    ) -> requests.Response:
        """Execute a GET request on the shared session with bounded exponential backoff on transient failures."""
        retries = self.max_retries if max_retries is None else max(0, int(max_retries))
        req_timeout = self.timeout if timeout is None else timeout
        return _http_request_with_retry(
            self.session,
            "GET",
            url,
            params=params,
            headers=headers,
            timeout=req_timeout,
            stream=stream,
            max_retries=retries,
            backoff_base=self.backoff_base,
            retryable_statuses=_RETRYABLE_STATUS_CODES,
            retry_on_429=retry_on_429,
            retry_on_exception=True,
            max_retry_after=5.0,
            floor_retry_after_to_backoff=False,
            close_on_retry=True,
        )

    def _fetch_europepmc_abstract(
        self,
        doi: str,
        timeout: Optional[float] = None,
    ) -> Optional[str]:
        """
        Lightweight fallback query to the Europe PMC REST API to recover full abstracts
        when a paper (especially RSC 10.1039/ DOIs) has a missing or short abstract (< 300 chars).
        Uses properly parameterized ``params=`` to safely encode special characters in DOIs.
        """
        if not doi or not str(doi).strip():
            return None
        clean_doi = _DOI_PREFIX_RE.sub("", str(doi).strip()).replace('"', "").strip()
        if not clean_doi:
            return None

        params = {
            "query": f'DOI:"{clean_doi}"',
            "resultType": "core",
            "format": "json",
        }
        try:
            response = self._request_with_retry(
                self.EUROPEPMC_SEARCH_URL,
                params=params,
                headers=self._get_headers(include_api_key=False),
                timeout=min(self.timeout, timeout if timeout is not None else 4.0),
                max_retries=1,
            )
            if getattr(response, "status_code", 0) == 200:
                data = response.json()
                if isinstance(data, dict):
                    results = data.get("resultList", {}).get("result", [])
                    if isinstance(results, list):
                        for item in results:
                            if not isinstance(item, dict):
                                continue
                            abs_text = item.get("abstractText")
                            if abs_text and isinstance(abs_text, str):
                                stripped_html = _HTML_TAG_RE.sub(" ", abs_text)
                                cleaned = clean_scientific_text(stripped_html)
                                if cleaned and cleaned.strip():
                                    return cleaned.strip()
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            logger.debug("Europe PMC abstract recovery skipped for DOI %s: %s", clean_doi, exc)
        return None

    def _recover_short_abstracts_parallel(
        self,
        batch_papers: List[PaperMetadata],
        warnings_list: List[str],
    ) -> None:
        """
        Concurrently recover missing or short abstracts (< 300 chars) via Europe PMC,
        bounded by ``epmc_max_papers`` and a strict total wall-clock budget.
        """
        if self.epmc_max_papers <= 0:
            return

        targets: List[Tuple[PaperMetadata, str]] = []
        for paper in batch_papers:
            curr_abs = (paper.abstract or "").strip()
            if paper.doi and len(curr_abs) < 300:
                targets.append((paper, paper.doi))
                if len(targets) >= self.epmc_max_papers:
                    break

        if not targets:
            return

        deadline = time.monotonic() + self.epmc_total_budget_seconds
        max_workers = min(4, len(targets))
        per_req_timeout = min(self.timeout, max(1.0, self.epmc_total_budget_seconds / 2.0), 4.0)

        executor = ThreadPoolExecutor(max_workers=max_workers)
        try:
            future_to_paper = {
                executor.submit(self._fetch_europepmc_abstract, doi, per_req_timeout): paper
                for paper, doi in targets
            }
            pending = set(future_to_paper.keys())
            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    for fut in pending:
                        fut.cancel()
                    warnings_list.append(
                        f"Europe PMC abstract recovery reached its {self.epmc_total_budget_seconds:.1f}s time budget; "
                        f"skipped {len(pending)} remaining abstract lookup(s)."
                    )
                    break
                done, pending = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
                if not done:
                    for fut in pending:
                        fut.cancel()
                    warnings_list.append(
                        f"Europe PMC abstract recovery reached its {self.epmc_total_budget_seconds:.1f}s time budget; "
                        f"skipped {len(pending)} remaining abstract lookup(s)."
                    )
                    break
                for fut in done:
                    paper = future_to_paper[fut]
                    try:
                        recovered_abs = fut.result()
                        curr_abs = (paper.abstract or "").strip()
                        if recovered_abs and len(recovered_abs) > len(curr_abs):
                            paper.abstract = recovered_abs
                    except Exception as exc:
                        logger.debug("Europe PMC worker error for %s: %s", paper.doi, exc)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _supplement_with_openalex(
        self,
        *,
        query: str,
        batch_papers: List[PaperMetadata],
        batch_limit: int,
        batch_offset: int,
        safe_batch_size: int,
        batch_num: int,
        num_batches: int,
        next_oa_page_cursor: int,
        sort: str,
        year: Optional[str],
        seen_dois: Set[str],
        seen_titles: Set[str],
        errors_map: Dict[str, str],
        sources_used: List[str],
    ) -> Tuple[bool, int]:
        """Supplement a partially filled batch from OpenAlex, advancing up to 4 extra pages on dedup collisions."""
        oa_succeeded = False
        remaining = batch_limit - len(batch_papers)
        oa_page = max((batch_offset // safe_batch_size) + 1, next_oa_page_cursor)
        logger.info(
            "Querying OpenAlex (batch %d/%d, page %d, need %d more)...",
            batch_num,
            num_batches,
            oa_page,
            remaining,
        )

        self._last_oa_error = None
        oa_papers = self._search_openalex(
            query=query,
            limit=max(remaining, batch_limit),
            sort=sort,
            page=oa_page,
            year=year,
        )
        next_oa_page_cursor = oa_page + 1
        if self._last_oa_error:
            errors_map["openalex"] = self._last_oa_error
        else:
            oa_succeeded = True
            if oa_papers and "openalex" not in sources_used:
                sources_used.append("openalex")

        _append_unique_papers(
            oa_papers,
            batch_papers,
            seen_dois=seen_dois,
            seen_titles=seen_titles,
            limit=batch_limit,
        )

        extra_pages_tried = 0
        last_oa_had_results = len(oa_papers) > 0
        while (
            len(batch_papers) < batch_limit
            and last_oa_had_results
            and extra_pages_tried < 4
        ):
            extra_pages_tried += 1
            self._last_oa_error = None
            extra_oa_papers = self._search_openalex(
                query=query,
                limit=50,
                sort=sort,
                page=next_oa_page_cursor,
                year=year,
            )
            next_oa_page_cursor += 1
            if self._last_oa_error:
                errors_map["openalex"] = self._last_oa_error
            else:
                oa_succeeded = True
            last_oa_had_results = len(extra_oa_papers) > 0
            if not extra_oa_papers:
                break
            if "openalex" not in sources_used:
                sources_used.append("openalex")
            _append_unique_papers(
                extra_oa_papers,
                batch_papers,
                seen_dois=seen_dois,
                seen_titles=seen_titles,
                limit=batch_limit,
            )

        return oa_succeeded, next_oa_page_cursor

    def _finalize_search_status(
        self,
        *,
        query: str,
        safe_limit: int,
        returned_count: int,
        errors_map: Dict[str, str],
        warnings_list: List[str],
        s2_succeeded_any: bool,
        oa_succeeded_any: bool,
    ) -> None:
        self.last_search_status["returned_count"] = returned_count
        if errors_map:
            err_detail = "; ".join(f"{k}: {v}" for k, v in errors_map.items())
            if returned_count == 0 and not s2_succeeded_any and not oa_succeeded_any:
                self.last_search_status["status"] = "error"
                warnings_list.append(
                    f"All live literature APIs failed ({err_detail}). "
                    "Returned 0 papers (no fabricated offline papers injected)."
                )
            elif returned_count < safe_limit:
                self.last_search_status["status"] = "partial"
                warnings_list.append(
                    f"Returned {returned_count}/{safe_limit} authentic papers; upstream error(s): {err_detail}"
                )
        elif returned_count == 0:
            self.last_search_status["status"] = "empty"
            warnings_list.append(f"Live literature APIs returned 0 matching papers for query '{query}'.")
        elif returned_count < safe_limit:
            self.last_search_status["status"] = "partial"
            warnings_list.append(
                f"Live literature APIs exhausted available unseen results ({returned_count}/{safe_limit} returned)."
            )
        else:
            self.last_search_status["status"] = "ok"

        self.last_search_warning = " | ".join(warnings_list) if warnings_list else None

    def search_papers(
        self,
        query: str = DEFAULT_QUERY,
        limit: int = 25,
        offset: int = 0,
        year: Optional[str] = None,
        sort: str = "relevance",
        batch_size: int = 25,
        pause_seconds: float = 0.3,
        batch_callback: Optional[Callable[[int, int, List[PaperMetadata], List[PaperMetadata]], Any]] = None,
        exclude_dois: Optional[Iterable[str]] = None,
        exclude_titles: Optional[Iterable[str]] = None,
    ) -> List[PaperMetadata]:
        """
        Search for authentic academic papers matching the query string using polite micro-batches.
        Attempts Semantic Scholar first; if rate-limited (HTTP 429) or insufficient hits are
        returned, transparently supplements/falls back to OpenAlex.

        NEVER fabricates papers or injects offline sample records when APIs fail or exhaust
        results. Inspect ``self.last_search_status`` / ``self.last_search_warning`` for
        explicit diagnostics on errors or partial coverage.
        """
        safe_limit = max(0, int(limit or 0))
        safe_offset = max(0, int(offset or 0))
        safe_batch_size = max(1, int(batch_size or 25))

        warnings_list: List[str] = []
        errors_map: Dict[str, str] = {}
        sources_used: List[str] = []

        self.last_search_status = {
            "status": "ok",
            "sources_used": sources_used,
            "warnings": warnings_list,
            "errors": errors_map,
            "requested_limit": safe_limit,
            "returned_count": 0,
        }
        self.last_search_warning = None

        if safe_limit == 0:
            self.last_search_status["status"] = "empty"
            return []

        papers: List[PaperMetadata] = []
        seen_dois: Set[str] = {_normalize_doi_key(str(d)) for d in (exclude_dois or []) if d}
        seen_titles: Set[str] = {_normalize_title_key(str(t)) for t in (exclude_titles or []) if t}

        num_batches = max(1, (safe_limit + safe_batch_size - 1) // safe_batch_size)
        next_oa_page_cursor = (safe_offset // safe_batch_size) + 1
        s2_succeeded_any = False
        oa_succeeded_any = False

        for b in range(1, num_batches + 1):
            batch_limit = min(safe_batch_size, safe_limit - len(papers))
            if batch_limit <= 0:
                break
            batch_offset = safe_offset + (b - 1) * safe_batch_size

            if b > 1 and pause_seconds > 0:
                time.sleep(pause_seconds)

            batch_papers: List[PaperMetadata] = []

            # 1. Try Semantic Scholar
            self._last_s2_error = None
            s2_papers = self._search_semantic_scholar(
                query=query,
                limit=batch_limit,
                offset=batch_offset,
                year=year,
                sort=sort,
            )
            if self._last_s2_error:
                errors_map["semantic_scholar"] = self._last_s2_error
            else:
                s2_succeeded_any = True
                if s2_papers and "semantic_scholar" not in sources_used:
                    sources_used.append("semantic_scholar")

            _append_unique_papers(
                s2_papers,
                batch_papers,
                seen_dois=seen_dois,
                seen_titles=seen_titles,
                limit=batch_limit,
            )

            # 2. Supplement with OpenAlex if Semantic Scholar returned fewer unique unseen papers than batch_limit
            if len(batch_papers) < batch_limit:
                oa_ok, next_oa_page_cursor = self._supplement_with_openalex(
                    query=query,
                    batch_papers=batch_papers,
                    batch_limit=batch_limit,
                    batch_offset=batch_offset,
                    safe_batch_size=safe_batch_size,
                    batch_num=b,
                    num_batches=num_batches,
                    next_oa_page_cursor=next_oa_page_cursor,
                    sort=sort,
                    year=year,
                    seen_dois=seen_dois,
                    seen_titles=seen_titles,
                    errors_map=errors_map,
                    sources_used=sources_used,
                )
                oa_succeeded_any = oa_succeeded_any or oa_ok

            # 3. Recover missing or short abstracts (< 300 chars) via bounded parallel Europe PMC calls
            self._recover_short_abstracts_parallel(batch_papers, warnings_list)

            # Note: titles and abstracts are already cleaned ONCE at parse/recovery time (A3-07).
            for paper in batch_papers:
                papers.append(paper)
                if len(papers) >= safe_limit:
                    break

            if batch_callback is not None:
                try:
                    batch_callback(b, num_batches, batch_papers, papers)
                except Exception as cb_err:
                    logger.debug("batch_callback exception: %s", cb_err)

            if len(papers) >= safe_limit or not batch_papers:
                break

        result = papers[:safe_limit]
        self._finalize_search_status(
            query=query,
            safe_limit=safe_limit,
            returned_count=len(result),
            errors_map=errors_map,
            warnings_list=warnings_list,
            s2_succeeded_any=s2_succeeded_any,
            oa_succeeded_any=oa_succeeded_any,
        )
        return result

    def _search_semantic_scholar(
        self,
        query: str,
        limit: int,
        offset: int,
        year: Optional[str],
        sort: str = "relevance",
    ) -> List[PaperMetadata]:
        url = f"{self.SEMANTIC_SCHOLAR_BASE}/paper/search"
        params: Dict[str, Any] = {
            "query": query,
            "limit": min(max(1, limit), 100),
            "offset": max(0, offset),
            "fields": self.SEARCH_FIELDS,
        }
        if year:
            params["year"] = year
        if sort == "date":
            params["sort"] = "publicationDate:desc"
        elif sort == "citations":
            params["sort"] = "citationCount:desc"

        try:
            response = self._request_with_retry(
                url,
                params=params,
                headers=self._get_headers(include_api_key=True),
                timeout=self.timeout,
                retry_on_429=bool(self.api_key),
            )
            status = getattr(response, "status_code", 200)
            if status >= 400:
                self._last_s2_error = f"HTTP {status}"
                logger.warning("Semantic Scholar API HTTP %s: rate limited or unavailable.", status)
                return []
            response.raise_for_status()
            data = response.json()
            return self._parse_semantic_scholar_response(data)
        except requests.exceptions.HTTPError as http_err:
            status_code: Any = http_err.response.status_code if http_err.response is not None else "Unknown"
            self._last_s2_error = f"HTTP {status_code}"
            logger.warning("Semantic Scholar API HTTP %s: rate limited or unavailable.", status_code)
            return []
        except requests.exceptions.RequestException as req_err:
            self._last_s2_error = str(req_err)
            logger.warning("Semantic Scholar network request failed: %s", req_err)
            return []
        except (ValueError, KeyError, TypeError) as exc:
            self._last_s2_error = str(exc)
            logger.error("Malformed Semantic Scholar response payload: %s", exc)
            return []

    def _search_openalex(
        self,
        query: str,
        limit: int,
        sort: str = "relevance",
        page: int = 1,
        year: Optional[str] = None,
    ) -> List[PaperMetadata]:
        """Query OpenAlex works API as a primary/fallback open-access academic search engine."""
        openalex_sort = "relevance_score:desc"
        if sort == "date":
            openalex_sort = "publication_date:desc"
        elif sort == "citations":
            openalex_sort = "cited_by_count:desc"

        year_filter = _build_openalex_year_filter(year)
        filters = ["has_abstract:true"]
        if year_filter:
            filters.append(year_filter)

        params: Dict[str, Any] = {
            "search": query,
            "filter": ",".join(filters),
            "per_page": min(max(1, limit), 50),
            "page": max(1, page),
            "sort": openalex_sort,
        }
        if self.mailto:
            params["mailto"] = self.mailto

        headers = self._get_headers(include_api_key=False)
        try:
            response = self._request_with_retry(
                self.OPENALEX_BASE,
                params=params,
                headers=headers,
                timeout=self.timeout,
                retry_on_429=True,
            )
            status = getattr(response, "status_code", 200)
            if status >= 400:
                self._last_oa_error = f"HTTP {status}"
                logger.warning("OpenAlex API HTTP %s", status)
                return []
            response.raise_for_status()
            results = self._parse_openalex_response(response.json())
            if results:
                return results

            # Retry WITHOUT has_abstract:true while preserving sort & year filter
            params_no_filter: Dict[str, Any] = {
                "search": query,
                "per_page": min(max(1, limit), 50),
                "page": max(1, page),
                "sort": openalex_sort,
            }
            if year_filter:
                params_no_filter["filter"] = year_filter
            if self.mailto:
                params_no_filter["mailto"] = self.mailto

            fallback_resp = self._request_with_retry(
                self.OPENALEX_BASE,
                params=params_no_filter,
                headers=headers,
                timeout=self.timeout,
                retry_on_429=True,
            )
            fb_status = getattr(fallback_resp, "status_code", 200)
            if fb_status >= 400:
                self._last_oa_error = f"HTTP {fb_status}"
                return []
            fallback_resp.raise_for_status()
            return self._parse_openalex_response(fallback_resp.json())
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            self._last_oa_error = str(exc)
            logger.warning("OpenAlex search failed: %s", exc)
            return []

    def _parse_semantic_scholar_response(self, response_data: Any) -> List[PaperMetadata]:
        if not isinstance(response_data, dict):
            return []
        items = response_data.get("data") or []
        if not isinstance(items, list) or not items:
            return []

        results: List[PaperMetadata] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            paper_id = item.get("paperId")
            title = item.get("title")
            if not paper_id or not title:
                continue

            authors_data = item.get("authors") or []
            authors = [
                str(a.get("name"))
                for a in authors_data
                if isinstance(a, dict) and a.get("name")
            ]

            external_ids = item.get("externalIds") or {}
            doi = external_ids.get("DOI") if isinstance(external_ids, dict) else None

            oa_data = item.get("openAccessPdf") or {}
            pdf_url = oa_data.get("url") if isinstance(oa_data, dict) else None

            raw_abstract = item.get("abstract")
            clean_abs = clean_scientific_text(raw_abstract) if raw_abstract else None

            results.append(
                PaperMetadata(
                    paper_id=str(paper_id),
                    title=clean_scientific_text(str(title).strip()) or str(title).strip(),
                    authors=authors,
                    year=_coerce_non_negative_int(item.get("year")),
                    venue=item.get("venue"),
                    doi=doi,
                    open_access_pdf_url=pdf_url,
                    abstract=clean_abs,
                    citation_count=_coerce_non_negative_int(item.get("citationCount")),
                    data_origin="semantic_scholar",
                )
            )
        return results

    def _parse_openalex_response(self, response_data: Any) -> List[PaperMetadata]:
        if not isinstance(response_data, dict):
            return []
        items = response_data.get("results") or []
        if not isinstance(items, list) or not items:
            return []

        results: List[PaperMetadata] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_id = item.get("id") or ""
            paper_id = str(raw_id).replace("https://openalex.org/", "").strip()
            title = item.get("title")
            if not paper_id or not title:
                continue

            authorships = item.get("authorships") or []
            authors = [
                str(a["author"]["display_name"])
                for a in authorships
                if isinstance(a, dict)
                and isinstance(a.get("author"), dict)
                and a["author"].get("display_name")
            ]

            raw_doi = item.get("doi")
            doi: Optional[str] = None
            if isinstance(raw_doi, str):
                doi = _DOI_PREFIX_RE.sub("", raw_doi.strip()) or None

            oa = item.get("open_access") or {}
            primary_loc = item.get("primary_location") or {}
            best_oa = item.get("best_oa_location") or {}
            pdf_url = (
                (oa.get("oa_url") if isinstance(oa, dict) else None)
                or (primary_loc.get("pdf_url") if isinstance(primary_loc, dict) else None)
                or (best_oa.get("pdf_url") if isinstance(best_oa, dict) else None)
            )
            license_id = (
                (primary_loc.get("license") if isinstance(primary_loc, dict) else None)
                or (best_oa.get("license") if isinstance(best_oa, dict) else None)
            )

            abstract: Optional[str] = None
            inv = item.get("abstract_inverted_index")
            if isinstance(inv, dict) and inv:
                wp = [
                    (pos, w)
                    for w, poss in inv.items()
                    if isinstance(poss, list)
                    for pos in poss
                ]
                if wp:
                    wp.sort(key=lambda x: x[0])
                    abstract = clean_scientific_text(" ".join(str(w) for _, w in wp))

            source_data = (primary_loc.get("source") or {}) if isinstance(primary_loc, dict) else {}
            venue = source_data.get("display_name") if isinstance(source_data, dict) else None

            results.append(
                PaperMetadata(
                    paper_id=paper_id,
                    title=clean_scientific_text(str(title).strip()) or str(title).strip(),
                    authors=authors,
                    year=_coerce_non_negative_int(item.get("publication_year")),
                    venue=venue,
                    doi=doi,
                    open_access_pdf_url=pdf_url,
                    abstract=abstract,
                    citation_count=_coerce_non_negative_int(item.get("cited_by_count")),
                    license=str(license_id) if license_id else None,
                    data_origin="openalex",
                )
            )
        return results

    def download_open_access_pdf(
        self,
        paper: PaperMetadata,
        output_path: str,
        max_bytes: int = _DEFAULT_MAX_PDF_BYTES,
    ) -> bool:
        """
        Safely download an open-access PDF from an HTTPS URL, validating:
        - ``https://`` scheme and non-private/non-loopback host (initial & redirected URL)
        - Non-HTML content type and ``%PDF-`` magic header
        - Strict maximum byte cap (default 25 MB)
        - Atomic destination write (never leaves corrupt HTML/partial files at ``output_path``)
        """
        url = (paper.open_access_pdf_url or "").strip() if paper else ""
        if not url:
            logger.warning("No open access PDF URL for paper: %s", getattr(paper, "title", "Unknown"))
            return False

        ok_url, reason = _is_safe_https_download_url(url)
        if not ok_url:
            logger.warning("Rejected PDF download URL '%s': %s", url, reason)
            return False

        max_cap = max(1024, int(max_bytes))
        tmp_path: Optional[str] = None
        try:
            response = self._request_with_retry(
                url,
                headers=self._get_headers(include_api_key=False),
                timeout=max(self.timeout, 30),
                stream=True,
                max_retries=1,
            )
            with response:
                response.raise_for_status()

                final_url = getattr(response, "url", None)
                if isinstance(final_url, str) and final_url.strip():
                    ok_final, final_reason = _is_safe_https_download_url(final_url)
                    if not ok_final:
                        logger.warning("Rejected redirected PDF URL '%s': %s", final_url, final_reason)
                        return False

                resp_headers = getattr(response, "headers", None) or {}
                content_type = str(resp_headers.get("Content-Type") or "").lower()
                if any(bad in content_type for bad in ("text/html", "application/xhtml+xml")):
                    logger.warning("Rejected non-PDF Content-Type '%s' from %s", content_type, url)
                    return False

                content_length = resp_headers.get("Content-Length")
                if content_length is not None:
                    try:
                        if int(content_length) > max_cap:
                            logger.warning(
                                "Rejected PDF download exceeding max size (%s > %d bytes): %s",
                                content_length,
                                max_cap,
                                url,
                            )
                            return False
                    except (ValueError, TypeError):
                        pass

                out_parent = os.path.dirname(os.path.abspath(output_path)) or "."
                os.makedirs(out_parent, exist_ok=True)
                fd, tmp_path = tempfile.mkstemp(prefix=".dl_pdf_", suffix=".tmp", dir=out_parent)
                total_bytes = 0
                header_buf = bytearray()
                header_checked = False

                with os.fdopen(fd, "wb") as tmp_file:
                    for chunk in response.iter_content(chunk_size=8192):
                        if not chunk:
                            continue
                        total_bytes += len(chunk)
                        if total_bytes > max_cap:
                            logger.warning("Aborted PDF download exceeding %d bytes from %s", max_cap, url)
                            tmp_file.close()
                            os.unlink(tmp_path)
                            tmp_path = None
                            return False
                        if not header_checked:
                            header_buf.extend(chunk)
                            if len(header_buf) >= 5:
                                if not bytes(header_buf[:5]).startswith(b"%PDF-"):
                                    logger.warning(
                                        "Rejected non-PDF payload (missing %%PDF- magic header) from %s",
                                        url,
                                    )
                                    tmp_file.close()
                                    os.unlink(tmp_path)
                                    tmp_path = None
                                    return False
                                header_checked = True
                        tmp_file.write(chunk)

                if not header_checked and not bytes(header_buf).startswith(b"%PDF-"):
                    logger.warning("Rejected empty/invalid PDF payload from %s", url)
                    if tmp_path and os.path.exists(tmp_path):
                        os.unlink(tmp_path)
                    tmp_path = None
                    return False

                os.replace(tmp_path, output_path)
                tmp_path = None
                logger.info("Downloaded verified PDF (%d bytes) to %s", total_bytes, output_path)
                return True
        except (requests.RequestException, OSError, ValueError, TypeError) as exc:
            logger.error("Failed to download PDF from %s: %s", url, exc)
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            return False
