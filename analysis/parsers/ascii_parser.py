"""
ASCII Delimited Cycler & Potentiostat Data Parser.
Supports CSV, TXT, MPT, DAT files from BioLogic (EC-Lab), Arbin, Landt, Neware, Gamry.
Enhanced with single-pass file probing, multi-row header auto-healing, and shared tabular ingestion.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, TextIO, Tuple, Union

from analysis.parsers.base import (
    BaseCyclerParser,
    clean_header_str,
    detect_delimiter,
    match_canonical_channel,
)
from analysis.parsers.tabular import (
    TabularRowAccumulator,
    build_base_metadata,
    finalize_raw_data,
    resolve_header_schema,
)
from models import CyclerRawData

logger = logging.getLogger(__name__)

_NB_HEADER_RE = re.compile(r"nb header lines\s*:\s*(\d+)")
_PROBE_ENCODINGS: Tuple[str, ...] = ("utf-8-sig", "utf-8", "gbk", "latin-1")
_MAX_PROBE_CACHE = 16


@dataclass(frozen=True)
class _AsciiProbeResult:
    """Cached single-pass header probe result for an ASCII cycler file."""

    encoding: str
    header_idx: int
    delimiter: str
    preamble_lines: List[str]
    eof_reached: bool
    decode_errors: str = "strict"


def _split_delimited_line(line: str, delimiter: str) -> List[str]:
    """Split a single delimited line using RFC-4180 csv.reader with safe fallback."""
    stripped = line.rstrip("\r\n")
    if not stripped:
        return []
    try:
        row = next(csv.reader([stripped], delimiter=delimiter))
        return [c.strip() for c in row]
    except (csv.Error, StopIteration):
        return [c.strip() for c in stripped.split(delimiter)]


def _count_channel_matches(line: str, delimiter: str) -> int:
    cols = [clean_header_str(c) for c in _split_delimited_line(line, delimiter)]
    return sum(1 for c in cols if match_canonical_channel(c) is not None)


class AsciiCyclerParser(BaseCyclerParser):
    """Parses delimited ASCII files from major battery cyclers and potentiostats."""

    SUPPORTED_EXTENSIONS = frozenset({".csv", ".txt", ".mpt", ".dat", ".dta"})

    def __init__(self) -> None:
        self._probe_cache: Dict[Tuple[str, int, int], Optional[_AsciiProbeResult]] = {}

    def _read_preamble_lines(
        self,
        f: TextIO,
        default_count: int = 250,
    ) -> Tuple[List[str], bool]:
        """Read preamble lines, expanding if 'Nb header lines : N' is found. Returns `(lines, eof_reached)`."""
        lines: List[str] = []
        target_count = default_count
        eof_reached = False
        for _ in range(600):
            line = f.readline()
            if not line:
                eof_reached = True
                break
            lines.append(line)
            if len(lines) <= 25:
                m = _NB_HEADER_RE.search(line.lower())
                if m:
                    target_count = max(target_count, int(m.group(1)) + 10)
            if len(lines) >= target_count:
                break
        return lines, eof_reached

    def _cache_key(self, path: Path) -> Optional[Tuple[str, int, int]]:
        try:
            st = path.stat()
            return (str(path.resolve()), st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _store_probe(
        self,
        key: Optional[Tuple[str, int, int]],
        result: Optional[_AsciiProbeResult],
    ) -> None:
        if key is None:
            return
        if len(self._probe_cache) >= _MAX_PROBE_CACHE and key not in self._probe_cache:
            self._probe_cache.pop(next(iter(self._probe_cache)))
        self._probe_cache[key] = result

    def _try_probe_encoding(
        self,
        path: Path,
        encoding: str,
        *,
        errors: str = "strict",
    ) -> Optional[_AsciiProbeResult]:
        with open(path, "r", encoding=encoding, errors=errors) as f:
            sample, eof_reached = self._read_preamble_lines(f)
        header_idx, delimiter = self._find_header_row(sample)
        if header_idx is None or delimiter is None:
            return None
        return _AsciiProbeResult(
            encoding=encoding,
            header_idx=header_idx,
            delimiter=delimiter,
            preamble_lines=sample,
            eof_reached=eof_reached,
            decode_errors=errors,
        )

    def _probe_file(self, path: Path, *, use_cache: bool = True) -> Optional[_AsciiProbeResult]:
        """Probe encoding, delimiter, header index, and preamble lines in a single cached pass."""
        key = self._cache_key(path)
        if use_cache and key is not None and key in self._probe_cache:
            return self._probe_cache[key]

        for enc in _PROBE_ENCODINGS:
            try:
                result = self._try_probe_encoding(path, enc, errors="strict")
                if result is not None:
                    self._store_probe(key, result)
                    return result
            except (OSError, UnicodeDecodeError) as exc:
                logger.debug("ASCII probe failed for %s with encoding=%s: %s", path.name, enc, exc)
                continue

        # Fallback for UTF-8 files containing an isolated invalid byte alongside valid headers
        try:
            fallback = self._try_probe_encoding(path, "utf-8", errors="ignore")
            self._store_probe(key, fallback)
            return fallback
        except OSError as exc:
            logger.debug("ASCII fallback probe failed for %s: %s", path.name, exc)
            self._store_probe(key, None)
            return None

    def _detect_encoding(self, path: Path) -> str:
        """Detect file encoding among UTF-8, GBK, and Latin-1 via the cached single-pass probe."""
        probe = self._probe_file(path)
        return probe.encoding if probe is not None else "utf-8"

    def can_parse(self, filepath: Union[str, Path]) -> bool:
        path = Path(filepath)
        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            return False
        if not path.is_file():
            return False
        return self._probe_file(path) is not None

    def _find_nb_header_hint(self, lines: List[str]) -> Tuple[Optional[int], Optional[str]]:
        for line in lines[:30]:
            m = _NB_HEADER_RE.search(line.lower())
            if m:
                nb_idx = int(m.group(1)) - 1
                if 0 <= nb_idx < len(lines):
                    delim = detect_delimiter([lines[nb_idx]])
                    if _count_channel_matches(lines[nb_idx], delim) >= 2:
                        return nb_idx, delim
                break
        return None, None

    def _find_gamry_curve_header(self, lines: List[str]) -> Tuple[Optional[int], Optional[str]]:
        for idx, line in enumerate(lines[:300]):
            line_upper = line.strip().upper()
            if (
                line_upper.startswith("CURVE")
                or line_upper.startswith("ZCURVE")
                or "CURVE\tTABLE" in line_upper
                or "ZCURVE\tTABLE" in line_upper
            ):
                for h_idx in range(idx + 1, min(idx + 6, len(lines))):
                    candidate = lines[h_idx].strip()
                    if candidate and not candidate.startswith("#"):
                        delim = detect_delimiter([candidate])
                        if _count_channel_matches(candidate, delim) >= 2:
                            return h_idx, delim
        return None, None

    def _find_header_row(self, lines: List[str]) -> Tuple[Optional[int], Optional[str]]:
        """Identify line index of column header and delimiter."""
        hinted = self._find_nb_header_hint(lines)
        if hinted[0] is not None:
            return hinted

        gamry = self._find_gamry_curve_header(lines)
        if gamry[0] is not None:
            return gamry

        for idx, line in enumerate(lines[:300]):
            delim = detect_delimiter([line])
            cols = [clean_header_str(c) for c in _split_delimited_line(line, delim)]
            if sum(1 for c in cols if match_canonical_channel(c) is not None) >= 2:
                return idx, delim

            if idx + 1 < len(lines):
                next_cols = [clean_header_str(c) for c in _split_delimited_line(lines[idx + 1], delim)]
                composite_cols = [f"{c1} {c2}".strip() for c1, c2 in zip(cols, next_cols)]
                if sum(1 for c in composite_cols if match_canonical_channel(c) is not None) >= 2:
                    return idx, delim

        return None, None

    def _ingest_lines(
        self,
        lines_iter: Iterable[str],
        delimiter: str,
        acc: TabularRowAccumulator,
    ) -> None:
        for line in lines_iter:
            line_str = line.strip()
            if not line_str or line_str.startswith("#") or line_str.startswith(";"):
                continue
            acc.add_row(_split_delimited_line(line, delimiter))

    def parse(self, filepath: Union[str, Path]) -> CyclerRawData:
        """Parse raw ASCII cycler file into CyclerRawData."""
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        probe = self._probe_file(path)
        if probe is None:
            raise ValueError(f"Could not identify valid tabular cycler columns in {path.name}")

        lines = probe.preamble_lines
        header_idx = probe.header_idx
        delimiter = probe.delimiter

        raw_headers = _split_delimited_line(lines[header_idx], delimiter)
        next_row = (
            _split_delimited_line(lines[header_idx + 1], delimiter)
            if header_idx + 1 < len(lines)
            else None
        )
        schema = resolve_header_schema(raw_headers, next_row, header_idx=header_idx)
        if schema is None:
            raise ValueError(f"Could not identify valid tabular cycler columns in {path.name}")

        metadata = build_base_metadata(schema, path.name, extra={"delimiter": delimiter})
        acc = TabularRowAccumulator(
            schema,
            allow_excel_serial_date=False,
            defer_calendar_datetimes=True,
        )

        data_start_line = schema.data_start_idx
        if probe.eof_reached:
            self._ingest_lines(lines[data_start_line:], delimiter, acc)
        else:
            with open(path, "r", encoding=probe.encoding, errors="ignore") as f:
                for _ in range(data_start_line):
                    f.readline()
                self._ingest_lines(f, delimiter, acc)

        return finalize_raw_data(acc, metadata=metadata, error_label=path.name)
