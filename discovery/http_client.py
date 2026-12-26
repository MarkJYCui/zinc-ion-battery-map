"""
Unified HTTP Retry, Exponential Backoff, Retry-After & Rate-Throttling Client Helpers.
Shared by ``discovery/search.py`` and ``discovery/pubchem_client.py`` to ensure
consistent ``math.isfinite``-guarded Retry-After handling, response cleanup on retries,
and thread-safe monotonic request pacing.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Callable, Collection, Dict, FrozenSet, Optional

import requests

logger = logging.getLogger(__name__)

DEFAULT_RETRYABLE_STATUS_CODES: FrozenSet[int] = frozenset({429, 500, 502, 503, 504})


class MonotonicRateLimiter:
    """Thread-safe monotonic request rate limiter enforcing a minimum inter-request interval."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_monotonic = 0.0

    def wait(self, min_interval: float) -> None:
        """Sleep if needed so consecutive requests are separated by at least ``min_interval`` seconds."""
        if min_interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_monotonic
            if self._last_monotonic > 0.0 and elapsed < min_interval:
                sleep_for = min_interval - elapsed
                if sleep_for > 0.0:
                    time.sleep(sleep_for)
            self._last_monotonic = time.monotonic()

    def reset(self) -> None:
        """Reset recorded timestamp (primarily for deterministic tests)."""
        with self._lock:
            self._last_monotonic = 0.0


def parse_retry_after(
    header_value: Any,
    *,
    max_delay: float = 10.0,
) -> Optional[float]:
    """
    Parse a numeric HTTP ``Retry-After`` header with strict ``math.isfinite`` and
    non-negative bounds, clamped to ``[0.0, max_delay]``. Returns ``None`` on invalid,
    non-finite (NaN/inf), or negative values.
    """
    if header_value is None:
        return None
    try:
        parsed = float(header_value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed) or parsed < 0.0:
        return None
    return min(parsed, max(0.0, float(max_delay)))


def compute_retry_delay(
    attempt: int,
    *,
    backoff_base: float,
    retry_after_header: Any = None,
    max_retry_after: float = 10.0,
    floor_retry_after_to_backoff: bool = False,
) -> float:
    """Compute bounded retry delay combining exponential backoff and guarded ``Retry-After``."""
    backoff_delay: float = max(0.0, float(backoff_base)) * float(2 ** max(0, int(attempt)))
    parsed_ra = parse_retry_after(retry_after_header, max_delay=max_retry_after)
    if parsed_ra is None:
        return backoff_delay
    if floor_retry_after_to_backoff:
        return min(max(backoff_delay, parsed_ra), max(0.0, float(max_retry_after)))
    return parsed_ra


def request_with_retry(
    session: requests.Session,
    method: str,
    url: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    data: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: Optional[float] = None,
    stream: bool = False,
    max_retries: int = 2,
    backoff_base: float = 0.5,
    retryable_statuses: Collection[int] = DEFAULT_RETRYABLE_STATUS_CODES,
    retry_on_429: bool = True,
    retry_on_exception: bool = True,
    max_retry_after: float = 10.0,
    floor_retry_after_to_backoff: bool = False,
    throttle_fn: Optional[Callable[[], None]] = None,
    close_on_retry: bool = True,
) -> requests.Response:
    """
    Execute an HTTP ``GET`` or ``POST`` request on ``session`` with optional throttling,
    bounded exponential backoff, and ``math.isfinite``-guarded ``Retry-After`` parsing.

    ``max_retries`` specifies the number of retries after the initial attempt
    (total attempts = ``max_retries + 1``).
    """
    retries = max(0, int(max_retries))
    method_upper = method.upper()
    last_exc: Optional[requests.exceptions.RequestException] = None

    for attempt in range(retries + 1):
        if throttle_fn is not None:
            throttle_fn()
        try:
            if method_upper == "POST":
                post_kwargs: Dict[str, Any] = {
                    "data": data,
                    "headers": headers,
                    "timeout": timeout,
                }
                if params is not None:
                    post_kwargs["params"] = params
                if stream:
                    post_kwargs["stream"] = True
                resp = session.post(url, **post_kwargs)
            else:
                get_kwargs: Dict[str, Any] = {
                    "headers": headers,
                    "timeout": timeout,
                }
                if params is not None:
                    get_kwargs["params"] = params
                if stream:
                    get_kwargs["stream"] = True
                resp = session.get(url, **get_kwargs)
        except requests.exceptions.RequestException as exc:
            last_exc = exc
            if retry_on_exception and attempt < retries:
                delay = compute_retry_delay(
                    attempt,
                    backoff_base=backoff_base,
                    max_retry_after=max_retry_after,
                )
                if delay > 0.0:
                    time.sleep(delay)
                continue
            raise

        status = getattr(resp, "status_code", 200)
        should_retry = (
            status in retryable_statuses
            and (status != 429 or retry_on_429)
            and attempt < retries
        )
        if should_retry:
            resp_headers = getattr(resp, "headers", None)
            retry_after_hdr = resp_headers.get("Retry-After") if resp_headers else None
            if close_on_retry:
                close_fn = getattr(resp, "close", None)
                if callable(close_fn):
                    close_fn()
            delay = compute_retry_delay(
                attempt,
                backoff_base=backoff_base,
                retry_after_header=retry_after_hdr,
                max_retry_after=max_retry_after,
                floor_retry_after_to_backoff=floor_retry_after_to_backoff,
            )
            logger.debug(
                "HTTP %s %s returned %s (attempt %d/%d); backing off %.2fs",
                method_upper,
                url,
                status,
                attempt + 1,
                retries + 1,
                delay,
            )
            if delay > 0.0:
                time.sleep(delay)
            continue
        return resp

    if last_exc is not None:
        raise last_exc
    raise requests.exceptions.RequestException(f"Request failed for {url}")


__all__ = [
    "DEFAULT_RETRYABLE_STATUS_CODES",
    "MonotonicRateLimiter",
    "compute_retry_delay",
    "parse_retry_after",
    "request_with_retry",
]
