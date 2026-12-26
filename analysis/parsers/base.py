"""
Base classes and channel heuristics for Potentiostat & Cycler Data Parsers.
Thin backward-compatible facade over `schema_aliases.py` and `units_time.py`.
Enhanced with cellpy-inspired canonical aliases and multi-row unit healers
(MIT License, see third_party_licenses/cellpy_LICENSE.txt).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union

from analysis.parsers.schema_aliases import (
    CHANNEL_ALIASES,
    clean_header_str,
    detect_delimiter,
    is_date_time_header,
    is_unit_row,
    is_z_imag_negated_header,
    match_canonical_channel,
    resolve_best_column_mapping,
    strip_channel_prefix,
)
from analysis.parsers.units_time import (
    COMMON_DATETIME_FORMATS,
    clean_numeric_cell,
    detect_channel_unit,
    excel_serial_to_seconds,
    infer_datetime_format,
    is_calendar_datetime_str,
    is_specific_capacity_unit,
    parse_duration_to_seconds,
    split_generic_capacity_by_polarity,
)
from models import CyclerRawData


class BaseCyclerParser(ABC):
    """Abstract base cycler parser interface."""

    @abstractmethod
    def can_parse(self, filepath: Union[str, Path]) -> bool:
        """Return True if this parser can handle the given file."""

    @abstractmethod
    def parse(self, filepath: Union[str, Path]) -> CyclerRawData:
        """Parse raw file and return standardized CyclerRawData."""


__all__ = [
    "BaseCyclerParser",
    "CHANNEL_ALIASES",
    "COMMON_DATETIME_FORMATS",
    "clean_header_str",
    "clean_numeric_cell",
    "detect_channel_unit",
    "detect_delimiter",
    "excel_serial_to_seconds",
    "infer_datetime_format",
    "is_calendar_datetime_str",
    "is_date_time_header",
    "is_specific_capacity_unit",
    "is_unit_row",
    "is_z_imag_negated_header",
    "match_canonical_channel",
    "parse_duration_to_seconds",
    "resolve_best_column_mapping",
    "split_generic_capacity_by_polarity",
    "strip_channel_prefix",
]
