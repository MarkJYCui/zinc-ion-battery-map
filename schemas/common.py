"""Shared schema helpers and dict-compatible base model for ZIB MAP schemas."""

from __future__ import annotations

from collections.abc import ItemsView, KeysView, ValuesView
import math
import re
from typing import Any, Dict, Optional

from pydantic import BaseModel

_SENTINEL_PHRASE = (
    r"(?:unspecified|not\s+reported|not\s+applicable|n/?a|none|null|unknown"
    r"|nan|[+-]?inf(?:inity)?)"
)
_SENTINEL_WHOLE_RE = re.compile(
    rf"^\s*{_SENTINEL_PHRASE}(?:\s*[/,;:\-–—]\s*{_SENTINEL_PHRASE})*\s*$",
    re.IGNORECASE,
)
_SENTINEL_LEADING_RE = re.compile(
    r"^\s*(?:unspecified|not\s+reported|not\s+applicable|n/?a|none|null|unknown)\b",
    re.IGNORECASE,
)
_THOUSANDS_RE = re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3})+)(?!\d)")
_SCI_FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def _coerce_optional_float(v: Any) -> Optional[float]:
    """Safely coerce LLM/tabular numeric inputs to finite Optional[float].

    Handles:
    - Rejects NaN / +/-inf (both float and string representations).
    - Whole-string or leading sentinel rejection ('Unspecified / Not reported',
      'N/A', 'None', 'null', 'unknown') without wiping chemical names or
      annotated strings containing those substrings (e.g. '10 mM quinone',
      '15 mM (pH unknown)').
    - Thousands-grouped integers ('1,200 h' -> 1200.0).
    - Scientific notation ('1e-3 M' -> 0.001, '2.5E+2' -> 250.0).
    """
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        val = float(v)
        return val if math.isfinite(val) else None
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        if _SENTINEL_WHOLE_RE.match(s) or _SENTINEL_LEADING_RE.match(s):
            return None
        s_norm = _THOUSANDS_RE.sub(lambda m: m.group(1).replace(",", ""), s)
        try:
            val = float(s_norm)
            return val if math.isfinite(val) else None
        except ValueError:
            m = _SCI_FLOAT_RE.search(s_norm)
            if m:
                try:
                    val = float(m.group(0))
                    return val if math.isfinite(val) else None
                except ValueError:
                    return None
            return None
    return None


class _DictCompatModel(BaseModel):
    """Pydantic model supporting lightweight dict-style lookup without deep model_dump()."""

    def _shallow_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {name: getattr(self, name) for name in type(self).model_fields}
        if self.model_extra:
            data.update(self.model_extra)
        return data

    def __getitem__(self, key: str) -> Any:
        if key in type(self).model_fields:
            return getattr(self, key)
        if self.model_extra and key in self.model_extra:
            return self.model_extra[key]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key in type(self).model_fields:
            val = getattr(self, key)
            if val is None and key not in self.model_fields_set:
                return default
            return val
        if self.model_extra and key in self.model_extra:
            return self.model_extra[key]
        return default

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return key in type(self).model_fields or (
            self.model_extra is not None and key in self.model_extra
        )

    def keys(self) -> KeysView[str]:
        if not self.model_extra:
            return type(self).model_fields.keys()
        combined: Dict[str, None] = dict.fromkeys(type(self).model_fields)
        combined.update(dict.fromkeys(self.model_extra))
        return combined.keys()

    def values(self) -> ValuesView[Any]:
        return self._shallow_dict().values()

    def items(self) -> ItemsView[str, Any]:
        return self._shallow_dict().items()


__all__ = [
    "_DictCompatModel",
    "_coerce_optional_float",
]
