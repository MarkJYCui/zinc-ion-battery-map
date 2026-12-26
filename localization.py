"""
Localization & Multi-Language Support for Autonomous ZIB Materials Acceleration Platform (MAP).

Loads trilingual scientific catalogs (`en`, `fr`, `zh`) from `locales/*.json` and preserves
the `TRANSLATIONS` mapping and `get_text()` lookup contract with English fallback.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

logger = logging.getLogger(__name__)

SUPPORTED_LANGUAGES: Tuple[str, ...] = ("en", "fr", "zh")
_LOCALES_DIR: Path = Path(__file__).resolve().parent / "locales"


def _load_locale_catalog(lang: str) -> Dict[str, str]:
    """Load a single UTF-8 locale catalog JSON file and verify string key/value types."""
    locale_path = _LOCALES_DIR / f"{lang}.json"
    raw: Any = json.loads(locale_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Locale catalog '{locale_path}' must contain a JSON object.")
    return {str(k): str(v) for k, v in raw.items()}


TRANSLATIONS: Dict[str, Dict[str, str]] = {
    lang: _load_locale_catalog(lang) for lang in SUPPORTED_LANGUAGES
}


def get_text(key: str, lang: str = "en", **kwargs: Any) -> str:
    """Retrieve localized text for `key`, falling back to English (or `key`) if missing."""
    lang_dict = TRANSLATIONS.get(lang, TRANSLATIONS["en"])
    text = lang_dict.get(key, TRANSLATIONS["en"].get(key, key))
    if kwargs:
        try:
            return text.format(**kwargs)
        except (KeyError, ValueError, IndexError, TypeError) as exc:
            logger.warning(
                "Localization formatting failed for key '%s' (lang='%s'): %s",
                key,
                lang,
                exc,
            )
            return text
    return text
