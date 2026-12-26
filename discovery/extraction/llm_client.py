"""
Unified Google Gemini (google-genai) Structured Output Client, RPM Throttling & Retry Helpers.
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Optional, Tuple

genai: Any
_genai_types: Any
try:
    from google import genai as _google_genai
    from google.genai import types as _google_genai_types

    genai = _google_genai
    _genai_types = _google_genai_types
    GENAI_AVAILABLE = True
except ImportError:
    genai = None
    _genai_types = None
    GENAI_AVAILABLE = False

logger = logging.getLogger("PaperExtractor")

DEFAULT_MODEL_NAME = "gemini-3.5-flash-lite"
FALLBACK_MODEL_NAME = "gemini-3.1-flash-lite"
DEFAULT_MAX_OUTPUT_TOKENS = 16_384
BATCH_MAX_OUTPUT_TOKENS = 32_768
THINKING_MODEL_MIN_OUTPUT_TOKENS = 32_768

_NON_TEXT_MODEL_TOKENS: Tuple[str, ...] = (
    "image",
    "tts",
    "live",
    "transcribe",
    "embedding",
    "decision",
    "omni",
    "lyria",
    "genie",
)

_MINIMAL_THINKING_PREFIXES: Tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3-flash",
)

_LOW_THINKING_PREFIXES: Tuple[str, ...] = (
    "gemini-helium",
    "gemini-4-",
    "gemini-3.8-flash",
    "gemini-3.1-pro",
    "gemini-3-pro",
)

TRANSIENT_ERROR_TOKENS: Tuple[str, ...] = (
    "503",
    "unavailable",
    "high demand",
    "spikes in demand",
    "rate",
    "429",
    "quota",
    "timeout",
    "resource_exhausted",
    "deadline",
)

_INT_STRING_RE = re.compile(r"-?\d+")


def _normalize_model_id(model_name: str) -> str:
    """Return lowercase model ID stripped of whitespace and optional ``models/`` prefix."""
    normalized = (model_name or "").strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/") :]
    return normalized


def create_genai_client(
    api_key: str,
    *,
    timeout_ms: int,
    model_name: str,
) -> Any:
    """Instantiate a ``google.genai.Client`` with bounded HTTP timeout, returning ``None`` on failure."""
    if not GENAI_AVAILABLE or genai is None or _genai_types is None:
        return None
    try:
        client = genai.Client(
            api_key=api_key,
            http_options=_genai_types.HttpOptions(timeout=timeout_ms),
        )
        logger.info("Initialized Gemini model: %s", model_name)
        return client
    except Exception as exc:
        logger.warning("Failed to initialize Gemini client: %s", exc)
        return None


def get_fallback_model(model_name: str) -> str:
    """Return the paired fallback Flash-Lite model name for automatic failover."""
    return FALLBACK_MODEL_NAME if _normalize_model_id(model_name) == DEFAULT_MODEL_NAME else DEFAULT_MODEL_NAME


def resolve_thinking_level(model_name: str) -> Optional[str]:
    """Return a compact ``ThinkingLevel`` name safe for ``model_name``, or ``None`` if unknown.

    Prevents Gemini 4 / Helium default ``high``/``medium`` thinking budgets from exhausting
    ``max_output_tokens`` during structured JSON extraction while never sending unsupported
    levels (e.g., ``MINIMAL`` is unsupported on Gemini 4 Neon/Carbon/Hydrogen).
    """
    bare = _normalize_model_id(model_name)
    if not bare or any(tok in bare for tok in _NON_TEXT_MODEL_TOKENS):
        return None
    if bare.startswith(_MINIMAL_THINKING_PREFIXES):
        return "MINIMAL"
    if bare.startswith(_LOW_THINKING_PREFIXES):
        return "LOW"
    return None


def resolve_max_output_tokens(model_name: str, requested_tokens: int) -> int:
    """Return a truncation-safe ``max_output_tokens`` budget for ``model_name``.

    On Gemini 4 and Helium models, thinking tokens share ``max_output_tokens`` with output text;
    enforcing at least 32,768 tokens avoids premature JSON truncation without requiring long decode.
    """
    safe_req = max(1, int(requested_tokens))
    bare = _normalize_model_id(model_name)
    if bare.startswith(("gemini-helium", "gemini-4-")) and not any(
        tok in bare for tok in _NON_TEXT_MODEL_TOKENS
    ):
        return max(safe_req, THINKING_MODEL_MIN_OUTPUT_TOKENS)
    return safe_req


def enforce_rpm_limit(
    last_request_monotonic: Optional[float],
    min_request_interval: float,
) -> None:
    """Enforce ``<= 15 RPM`` (default 4.0s minimum spacing) between consecutive Gemini API calls."""
    if last_request_monotonic is None or min_request_interval <= 0.0:
        return
    elapsed = time.monotonic() - last_request_monotonic
    wait_s = min_request_interval - elapsed
    if wait_s > 0.0:
        time.sleep(wait_s)


def is_transient_gemini_error(err: BaseException) -> bool:
    """Return True if an exception message indicates a retryable transient rate/availability spike."""
    err_str = str(err).lower()
    return any(tok in err_str for tok in TRANSIENT_ERROR_TOKENS)


def _build_generate_config(
    *,
    system_instruction: str,
    response_schema: Any,
    max_output_tokens: int,
    timeout_ms: int,
    model_name: str = DEFAULT_MODEL_NAME,
) -> Any:
    """Build a ``google.genai.types.GenerateContentConfig`` enforcing structured JSON output."""
    if _genai_types is None:
        raise RuntimeError("google-genai SDK is not installed in the active Python environment.")

    effective_max_tokens = resolve_max_output_tokens(model_name, max_output_tokens)
    config_kwargs: dict[str, Any] = {
        "system_instruction": system_instruction,
        "response_mime_type": "application/json",
        "response_schema": response_schema,
        "max_output_tokens": effective_max_tokens,
        "http_options": _genai_types.HttpOptions(timeout=timeout_ms),
    }

    thinking_level_name = resolve_thinking_level(model_name)
    if thinking_level_name is not None and hasattr(_genai_types, "ThinkingConfig"):
        level_enum = getattr(_genai_types, "ThinkingLevel", None)
        level_val = (
            getattr(level_enum, thinking_level_name, thinking_level_name)
            if level_enum is not None
            else thinking_level_name
        )
        config_kwargs["thinking_config"] = _genai_types.ThinkingConfig(thinking_level=level_val)

    return _genai_types.GenerateContentConfig(**config_kwargs)


def invoke_gemini(
    genai_client: Any,
    *,
    model_name: str,
    contents: str,
    system_instruction: str,
    response_schema: Any,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    timeout_ms: int = 60_000,
    max_retries: int = 2,
    last_request_monotonic: Optional[float] = None,
    min_request_interval: float = 4.0,
) -> Tuple[str, float]:
    """
    Unified Gemini API invocation with:
    - Pydantic ``response_schema`` enforcement + explicit ``HttpOptions(timeout=...)``
    - Model-aware compact ``ThinkingConfig`` & truncation-safe ``max_output_tokens``
    - Single-pass ``system_instruction`` separation (never duplicated in ``contents``)
    - True ``<= 15 RPM`` rate limiting across consecutive calls
    - Exponential backoff retries on transient 429/503/timeout spikes
    - Automatic fallback model swap if primary model fails
    - Explicit rejection of ``response.text is None`` / empty safety blocks

    Returns ``(raw_response_text, completed_monotonic_timestamp)``.
    """
    enforce_rpm_limit(last_request_monotonic, min_request_interval)

    fallback_model = get_fallback_model(model_name)
    models_to_try = [model_name]
    if _normalize_model_id(fallback_model) != _normalize_model_id(model_name):
        models_to_try.append(fallback_model)

    last_err: Optional[Exception] = None

    for model_idx, active_model in enumerate(models_to_try):
        for attempt in range(max_retries + 1):
            try:
                gen_config = _build_generate_config(
                    system_instruction=system_instruction,
                    response_schema=response_schema,
                    max_output_tokens=max_output_tokens,
                    timeout_ms=timeout_ms,
                    model_name=active_model,
                )
                response = genai_client.models.generate_content(
                    model=active_model,
                    contents=contents,
                    config=gen_config,
                )
                raw_text = getattr(response, "text", None)
                if not isinstance(raw_text, str) or not raw_text.strip():
                    raise ValueError(
                        f"Gemini model '{active_model}' returned empty or safety-blocked response."
                    )
                return raw_text, time.monotonic()
            except Exception as call_err:
                last_err = call_err
                if is_transient_gemini_error(call_err) and attempt < max_retries:
                    backoff_sec = 1.5 * (2 ** attempt)
                    logger.warning(
                        "Gemini transient error on '%s' attempt %d: %s. Backing off %.1fs before retry...",
                        active_model,
                        attempt + 1,
                        call_err,
                        backoff_sec,
                    )
                    time.sleep(backoff_sec)
                    continue
                break

        if model_idx + 1 < len(models_to_try):
            logger.warning(
                "Gemini model '%s' failed (%s); trying fallback model '%s'.",
                active_model,
                last_err,
                models_to_try[model_idx + 1],
            )

    if last_err is None:
        raise RuntimeError("Gemini invocation failed without an underlying error.")
    raise last_err


def coerce_valid_paper_index(raw_idx: Any, batch_len: int) -> Optional[int]:
    """Safely coerce ``paper_index`` (int or integer string like '0') into a valid ``[0, batch_len)`` int."""
    if raw_idx is None or isinstance(raw_idx, bool):
        return None
    if isinstance(raw_idx, float):
        if not raw_idx.is_integer():
            return None
        idx = int(raw_idx)
    elif isinstance(raw_idx, int):
        idx = raw_idx
    elif isinstance(raw_idx, str):
        s = raw_idx.strip()
        if not _INT_STRING_RE.fullmatch(s):
            return None
        idx = int(s)
    else:
        return None
    return idx if 0 <= idx < batch_len else None
