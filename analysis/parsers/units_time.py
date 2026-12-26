"""Unit detection, datetime/duration parsing, numeric cleaning, and capacity unrolling."""

from __future__ import annotations

from datetime import datetime, time as dt_time, timedelta, timezone
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from analysis.parsers.schema_aliases import clean_header_str
from core.xlsx_reader import excel_serial_to_seconds

_UNIT_FAMILIES_BY_CHANNEL: Dict[str, Tuple[str, ...]] = {
    "current": ("current",),
    "capacity": ("specific_capacity", "capacity"),
    "capacity_charge": ("specific_capacity", "capacity"),
    "capacity_discharge": ("specific_capacity", "capacity"),
    "voltage": ("voltage",),
    "time": ("time",),
    "step_time": ("time",),
    "frequency": ("frequency",),
    "z_real": ("impedance",),
    "z_imag": ("impedance",),
    "cycle_number": (),
    "step_index": (),
    "coulombic_efficiency": (),
}

_DEFAULT_UNIT_FAMILIES: Tuple[str, ...] = (
    "specific_capacity",
    "capacity",
    "current",
    "voltage",
    "time",
    "frequency",
    "impedance",
)

_UNIT_PATTERNS_BY_FAMILY: Dict[str, Tuple[Tuple[re.Pattern[str], str], ...]] = {
    "specific_capacity": (
        (re.compile(r"(?<![a-z0-9µ])(?:ma[.\*]?h|mah)(?:\s*/\s*|\s+|\s*·\s*|\s*\*\s*)(?:g(?:-?1|⁻¹)?)(?![a-z0-9µ])"), "mah/g"),
        (re.compile(r"(?<![a-z0-9µ])(?:a[.\*]?h|ah)(?:\s*/\s*|\s+|\s*·\s*|\s*\*\s*)(?:kg(?:-?1|⁻¹)?)(?![a-z0-9µ])"), "ah/kg"),
        (re.compile(r"(?<![a-z0-9µ])(?:a[.\*]?h|ah)(?:\s*/\s*|\s+|\s*·\s*|\s*\*\s*)(?:g(?:-?1|⁻¹)?)(?![a-z0-9µ])"), "ah/g"),
        (re.compile(r"(?<![a-z0-9µ])(?:ma[.\*]?h|mah)(?:\s*/\s*|\s+|\s*·\s*|\s*\*\s*)(?:cm(?:-?2|2|²|⁻²))(?![a-z0-9µ])"), "mah/cm2"),
    ),
    "capacity": (
        (re.compile(r"(?<![a-z0-9µ])(?:mah|ma[.\*]h|milliamp(?:ere)?-?hours?)(?![a-z0-9µ])"), "mah"),
        (re.compile(r"(?<![a-z0-9µ])(?:[uµ]ah|[uµ]a[.\*]h|microamp(?:ere)?-?hours?)(?![a-z0-9µ])"), "uah"),
        (re.compile(r"(?<![a-z0-9µ])(?:ah|a[.\*]h|amp(?:ere)?-?hours?)(?![a-z0-9µ])"), "ah"),
    ),
    "current": (
        (re.compile(r"(?<![a-z0-9µ])ma(?:\s*/\s*|\s+)g(?:-?1|⁻¹)?(?![a-z0-9µ])"), "ma/g"),
        (re.compile(r"(?<![a-z0-9µ])a(?:\s*/\s*|\s+)g(?:-?1|⁻¹)?(?![a-z0-9µ])"), "a/g"),
        (re.compile(r"(?<![a-z0-9µ])ma(?:\s*/\s*|\s+)cm(?:-?2|2|²|⁻²)(?![a-z0-9µ])"), "ma/cm2"),
        (re.compile(r"(?<![a-z0-9µ])(?:ma|milliamp(?:ere)?s?)(?![a-z0-9µ]|\.[a-z]|\*[a-z])"), "ma"),
        (re.compile(r"(?<![a-z0-9µ])(?:[uµ]a|microamp(?:ere)?s?)(?![a-z0-9µ]|\.[a-z]|\*[a-z])"), "ua"),
        (re.compile(r"(?<![a-z0-9µ])(?:a|amps?|amperes?)(?![a-z0-9µ]|\.[a-z]|\*[a-z])"), "a"),
    ),
    "voltage": (
        (re.compile(r"(?<![a-z0-9µ])(?:mv|millivolts?)(?![a-z0-9µ])"), "mv"),
        (re.compile(r"(?<![a-z0-9µ])(?:v|volts?)(?![a-z0-9µ])"), "v"),
    ),
    "time": (
        (re.compile(r"(?<![a-z0-9µ])(?:ms|msecs?|milliseconds?)(?![a-z0-9µ])"), "ms"),
        (re.compile(r"(?<![a-z0-9µ])(?:mins?|minutes?)(?![a-z0-9µ])"), "min"),
        (re.compile(r"(?<![a-z0-9µ.\*])(?:h|hrs?|hours?)(?![a-z0-9µ])"), "h"),
        (re.compile(r"(?<![a-z0-9µ])(?:s|secs?|seconds?)(?![a-z0-9µ])"), "s"),
    ),
    "frequency": (
        (re.compile(r"(?<![a-z0-9µ])mhz(?![a-z0-9µ])"), "mhz"),
        (re.compile(r"(?<![a-z0-9µ])khz(?![a-z0-9µ])"), "khz"),
        (re.compile(r"(?<![a-z0-9µ])hz(?![a-z0-9µ])"), "hz"),
    ),
    "impedance": (
        (re.compile(r"(?<![a-z0-9µ])(?:mohm|mω)(?![a-z0-9µ])"), "mohm"),
        (re.compile(r"(?<![a-z0-9µ])(?:kohm|kω)(?![a-z0-9µ])"), "kohm"),
        (re.compile(r"(?<![a-z0-9µ])(?:ohms?|ω)(?![a-z0-9µ])"), "ohm"),
    ),
}

_SINGLE_CHAR_UNITS = frozenset({"a", "v", "s", "h"})

COMMON_DATETIME_FORMATS: Tuple[str, ...] = (
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y/%m/%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
    "%m/%d/%Y %H:%M:%S.%f",
    "%d/%m/%Y %H:%M:%S.%f",
    "%m/%d/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M:%S",
    "%m-%d-%Y %H:%M:%S.%f",
    "%d-%m-%Y %H:%M:%S.%f",
    "%m-%d-%Y %H:%M:%S",
    "%d-%m-%Y %H:%M:%S",
)

_CALENDAR_DT_RE = re.compile(
    r"^\s*(\d{1,4})([/-])(\d{1,2})\2(\d{1,4})[ T](\d{1,2}):(\d{2}):(\d{2})(?:\.(\d+))?\s*$"
)
_DAY_DURATION_RE = re.compile(
    r"^\s*(\d+)\s*(?:d(?:ays?)?)?\s+(\d{1,3}):(\d{1,2}):(\d{1,2}(?:[.,]\d+)?)\s*$",
    re.IGNORECASE,
)
_THOUSANDS_COMMA_INT_RE = re.compile(r"^[+-]?[1-9]\d{0,2}(?:,\d{3})+$")
_THOUSANDS_DOT_EU_RE = re.compile(r"^[+-]?[1-9]\d{0,2}(?:\.\d{3})+,\d+$")
_SPACE_THOUSANDS_RE = re.compile(r"(?<=\d)[ \u00a0\u202f]+(?=\d{3}(?:\b|[.,]))")
_FIRST_NUM_TOKEN_RE = re.compile(
    r"[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:\.\d{3})+,\d+|\d+(?:[.,]\d+)?)(?:[eE][-+]?\d+)?"
)
_NON_NUMERIC_TOKENS = frozenset({
    "none", "nan", "null", "n/a", "na", "-", "--",
    "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity",
})


def _match_unit_in_span(
    span: str,
    families: Tuple[str, ...],
    allow_single_char: bool = True,
) -> Optional[str]:
    if not span:
        return None
    for family in families:
        for pattern, unit_code in _UNIT_PATTERNS_BY_FAMILY.get(family, ()):
            if not allow_single_char and unit_code in _SINGLE_CHAR_UNITS:
                continue
            if pattern.search(span):
                return unit_code
    return None


def detect_channel_unit(
    header_str: Any,
    unit_str: Any = None,
    channel: Optional[str] = None,
) -> Optional[str]:
    """
    Extract canonical SI unit from header string or dedicated unit row string.
    Channel-aware: checks compound units (mA.h, A.h, mAh/g, Ah/kg) before bare units,
    supports Greek mu (U+03BC) and micro sign (U+00B5), and prioritizes explicit
    unit spans (`unit_str`, parenthesized `(unit)`, slash `/unit`) over prose tokens.
    """
    if channel is not None:
        families = _UNIT_FAMILIES_BY_CHANNEL.get(channel, _DEFAULT_UNIT_FAMILIES)
        if not families:
            return None
    else:
        families = _DEFAULT_UNIT_FAMILIES

    # 1. Explicit dedicated unit row cell
    cleaned_unit = clean_header_str(unit_str)
    if cleaned_unit:
        u = _match_unit_in_span(cleaned_unit, families, allow_single_char=True)
        if u:
            return u

    cleaned_h = clean_header_str(header_str)
    if not cleaned_h:
        return None

    # 2. Parenthesized groups inside header (trailing first)
    for grp in reversed(re.findall(r"\(([^()]+)\)", cleaned_h)):
        u = _match_unit_in_span(grp.strip(), families, allow_single_char=True)
        if u:
            return u

    # 3. Slash-delimited unit suffixes (e.g. 'Q charge/A.h', 'Capacity/mAh/g', 'time/s')
    if "/" in cleaned_h:
        first_slash = cleaned_h.split("/", 1)[1].strip()
        u = _match_unit_in_span(first_slash, families, allow_single_char=True)
        if u:
            return u
        last_slash = cleaned_h.rsplit("/", 1)[1].strip()
        if last_slash != first_slash:
            u = _match_unit_in_span(last_slash, families, allow_single_char=True)
            if u:
                return u

    # 4. Fallback: full cleaned header for multi-char units (e.g. 'cur_ma', 'charge_capacity_ah')
    u = _match_unit_in_span(cleaned_h, families, allow_single_char=False)
    if u:
        return u

    # 5. Trailing single-char unit token (e.g. 'current a', 'time s') without matching mid-prose
    tokens = cleaned_h.split()
    if len(tokens) >= 2:
        u = _match_unit_in_span(tokens[-1], families, allow_single_char=True)
        if u:
            return u

    return None


def is_specific_capacity_unit(
    unit: Optional[str],
    header_str: Any = None,
    unit_str: Any = None,
) -> bool:
    """Return True if a capacity column is already normalized by active mass (e.g. mAh/g, Ah/kg)."""
    if unit in ("mah/g", "ah/kg", "ah/g"):
        return True
    combined = f"{clean_header_str(header_str)} {clean_header_str(unit_str)}".strip()
    if not combined:
        return False
    if any(
        tok in combined
        for tok in (
            "specific capacity",
            "specific discharge capacity",
            "specific charge capacity",
            "discharge specific capacity",
            "charge specific capacity",
            "比容量",
        )
    ):
        return True
    return _match_unit_in_span(combined, ("specific_capacity",), allow_single_char=False) in (
        "mah/g",
        "ah/kg",
        "ah/g",
    )


def _is_signed_capacity_series(
    raw_capacity: Sequence[Optional[float]],
    polarities: Sequence[int],
    header_hint: str,
) -> bool:
    header_l = clean_header_str(header_hint)
    if any(k in header_l for k in ("q-qo", "net capacity")):
        return True
    if any(q is not None and math.isfinite(q) and q < -1e-6 for q in raw_capacity):
        return True

    neg_discharge_diffs = 0
    pos_discharge_diffs = 0
    last_q_scan: Optional[float] = None
    last_pol_scan = 0
    for q_val, pol in zip(raw_capacity, polarities):
        if q_val is None or not math.isfinite(q_val):
            continue
        if last_q_scan is not None and last_pol_scan == -1 and pol == -1:
            d = q_val - last_q_scan
            if d < -1e-9:
                neg_discharge_diffs += 1
            elif d > 1e-9:
                pos_discharge_diffs += 1
        last_q_scan = q_val
        last_pol_scan = pol

    return neg_discharge_diffs >= 2 and neg_discharge_diffs > pos_discharge_diffs


def _accumulate_capacity_step(
    q: float,
    prev_q: float,
    cur_pol: int,
    prev_pol: int,
    *,
    has_active_current: bool,
    is_signed_series: bool,
) -> Tuple[float, float]:
    """Return `(chg_delta, dchg_delta)` for a single consecutive capacity sample."""
    diff = q - prev_q
    if not has_active_current:
        return (diff if diff > 0.0 else 0.0), 0.0
    if cur_pol == 0:
        return 0.0, 0.0

    if is_signed_series:
        if cur_pol == 1:
            if prev_pol == -1 and prev_q < 0.0 and q >= 0.0:
                return q, 0.0
            return (diff if diff > 0.0 else 0.0), 0.0
        if prev_pol == 1 and prev_q > 0.0 and q <= 0.0:
            return 0.0, abs(q)
        return 0.0, (-diff if diff < 0.0 else 0.0)

    if diff >= 0.0:
        dq = diff
    elif prev_pol != cur_pol and q > 0.0 and prev_q > 0.0 and q < 0.5 * prev_q:
        # Genuine step reset where the first logged point already accumulated one interval from 0.
        dq = q
    else:
        dq = 0.0

    return (dq, 0.0) if cur_pol == 1 else (0.0, dq)


def split_generic_capacity_by_polarity(
    raw_capacity: Sequence[Optional[float]],
    current_ma: Sequence[float],
    header_hint: str = "",
    current_threshold_ma: float = 0.005,
) -> Tuple[List[float], List[float]]:
    """
    Unroll/difference a single generic Capacity column BEFORE splitting by current polarity.
    Accumulates true non-negative per-step increments into monotonic charge/discharge
    capacity series instead of interleaving 0.0s on opposite-polarity rows.
    """
    n = len(current_ma)
    if n == 0 or len(raw_capacity) != n:
        return [], []

    polarities = [
        1 if c > current_threshold_ma else (-1 if c < -current_threshold_ma else 0)
        for c in current_ma
    ]
    has_active_current = any(p != 0 for p in polarities)
    is_signed_series = _is_signed_capacity_series(raw_capacity, polarities, header_hint)

    cap_charge: List[float] = []
    cap_discharge: List[float] = []
    cum_chg = 0.0
    cum_dchg = 0.0
    prev_q: Optional[float] = None
    prev_pol = 0

    for q_raw, cur_pol in zip(raw_capacity, polarities):
        if q_raw is None or not math.isfinite(q_raw):
            cap_charge.append(cum_chg)
            cap_discharge.append(cum_dchg)
            continue

        q = float(q_raw)
        if prev_q is not None:
            d_chg, d_dchg = _accumulate_capacity_step(
                q,
                prev_q,
                cur_pol,
                prev_pol,
                has_active_current=has_active_current,
                is_signed_series=is_signed_series,
            )
            cum_chg += d_chg
            cum_dchg += d_dchg

        cap_charge.append(cum_chg)
        cap_discharge.append(cum_dchg)
        prev_q = q
        prev_pol = cur_pol

    return cap_charge, cap_discharge


def is_calendar_datetime_str(val: Any) -> bool:
    """Return True if val is a string formatted as a calendar date + time."""
    if not isinstance(val, str):
        return False
    return bool(_CALENDAR_DT_RE.match(val))


def _parse_dt_with_date_order(s: str, date_fmt: str) -> Optional[datetime]:
    s_norm = s.strip().replace("T", " ")
    for time_fmt in ("%H:%M:%S.%f", "%H:%M:%S"):
        try:
            return datetime.strptime(s_norm, f"{date_fmt} {time_fmt}")
        except ValueError:
            continue
    return None


def infer_datetime_format(values: Sequence[Any]) -> Optional[str]:
    """
    Infer a single consistent calendar date format (`%Y-%m-%d`, `%Y/%m/%d`, `%d/%m/%Y`,
    `%m/%d/%Y`, `%d-%m-%Y`, `%m-%d-%Y`) across an entire column so mixed European/US
    timestamps never flip mid-file (e.g. 12/09/2026 -> 13/09/2026).
    """
    parsed_matches: List[Tuple[int, str, int, int, str]] = []
    for v in values:
        if not isinstance(v, str):
            continue
        m = _CALENDAR_DT_RE.match(v)
        if not m:
            continue
        parsed_matches.append((int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4)), v.strip()))

    if not parsed_matches:
        return None

    sep = parsed_matches[0][1]
    if any(p1 > 31 for p1, _, _, _, _ in parsed_matches):
        return f"%Y{sep}%m{sep}%d"

    eu_fmt = f"%d{sep}%m{sep}%Y"
    us_fmt = f"%m{sep}%d{sep}%Y"
    p1_gt_12 = any(p1 > 12 for p1, _, _, _, _ in parsed_matches)
    p2_gt_12 = any(p2 > 12 for _, _, p2, _, _ in parsed_matches)
    if p1_gt_12 and not p2_gt_12:
        return eu_fmt
    if p2_gt_12 and not p1_gt_12:
        return us_fmt

    sample_strings = [item[4] for item in parsed_matches]
    if len(sample_strings) > 200:
        step = max(1, len(sample_strings) // 200)
        sample_strings = sample_strings[::step] + [sample_strings[-1]]

    def _score_fmt(fmt: str) -> Tuple[int, int, float]:
        ts_list: List[float] = []
        for s in sample_strings:
            dt = _parse_dt_with_date_order(s, fmt)
            if dt is None:
                return (0, 0, float("inf"))
            ts_list.append(dt.replace(tzinfo=timezone.utc).timestamp())
        backwards = sum(1 for a, b in zip(ts_list, ts_list[1:]) if b < a - 1e-6)
        span = abs(ts_list[-1] - ts_list[0]) if len(ts_list) >= 2 else 0.0
        return (1, -backwards, -span)

    return eu_fmt if _score_fmt(eu_fmt) > _score_fmt(us_fmt) else us_fmt


def _scale_time_unit(value: float, unit: Optional[str]) -> float:
    if unit == "h":
        return value * 3600.0
    if unit == "min":
        return value * 60.0
    if unit == "ms":
        return value / 1000.0
    return value


def _parse_calendar_datetime_str(s: str, date_format: Optional[str]) -> Optional[float]:
    if date_format:
        dt = _parse_dt_with_date_order(s, date_format)
        if dt is not None:
            return dt.replace(tzinfo=timezone.utc).timestamp()
    s_norm = s.replace("T", " ")
    for fmt in COMMON_DATETIME_FORMATS:
        try:
            return datetime.strptime(s_norm, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    return None


def _parse_colon_duration_str(s: str) -> Optional[float]:
    parts = s.split(":")
    try:
        if len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2].replace(",", "."))
        if len(parts) == 2:
            return float(parts[0]) * 60.0 + float(parts[1].replace(",", "."))
    except ValueError:
        return None
    return None


def parse_duration_to_seconds(
    val: Any,
    unit: Optional[str] = None,
    date_format: Optional[str] = None,
) -> float:
    """
    Parse a time cell into float seconds, supporting float numbers, unit multipliers,
    Python datetime/time/timedelta objects, calendar datetime strings (with optional
    consistent `date_format`), Neware `d hh:mm:ss` multi-day durations, and `hh:mm:ss`.
    """
    if isinstance(val, bool):
        raise ValueError(f"Boolean is not a valid time duration: {val!r}")

    if isinstance(val, (int, float)):
        v = float(val)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite time value: {val!r}")
        return _scale_time_unit(v, unit)

    if isinstance(val, datetime):
        return (val.replace(tzinfo=timezone.utc) if val.tzinfo is None else val).timestamp()
    if isinstance(val, timedelta):
        return val.total_seconds()
    if isinstance(val, dt_time):
        return val.hour * 3600.0 + val.minute * 60.0 + val.second + val.microsecond / 1e6

    s = str(val or "").strip()
    while len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    if not s:
        return 0.0

    # 1. Neware multi-day duration strings: '1 02:30:00', '1d 02:30:00.5'
    m_day = _DAY_DURATION_RE.match(s)
    if m_day:
        return (
            float(m_day.group(1)) * 86400.0
            + float(m_day.group(2)) * 3600.0
            + float(m_day.group(3)) * 60.0
            + float(m_day.group(4).replace(",", "."))
        )

    # 2. Calendar datetimes (BioLogic / Arbin exports)
    if ("/" in s or "-" in s) and ":" in s:
        dt_ts = _parse_calendar_datetime_str(s, date_format)
        if dt_ts is not None:
            return dt_ts

    # 3. hh:mm:ss or mm:ss duration strings
    if ":" in s:
        dur = _parse_colon_duration_str(s)
        if dur is not None:
            return dur

    # 4. Numeric string (thousands-comma & European-decimal safe)
    v_num = clean_numeric_cell(s)
    if v_num is None:
        raise ValueError(f"Could not parse duration/time value: {val!r}")
    return _scale_time_unit(v_num, unit)


def _normalize_number_token(tok: str) -> str:
    if "," in tok and "." in tok:
        if _THOUSANDS_DOT_EU_RE.match(tok):
            return tok.replace(".", "").replace(",", ".")
        return tok.replace(",", "")
    if "," in tok:
        if _THOUSANDS_COMMA_INT_RE.match(tok):
            return tok.replace(",", "")
        return tok.replace(",", ".")
    return tok


def clean_numeric_cell(val_raw: Any) -> Optional[float]:
    """Clean and convert heterogeneous cycler cell values into a finite float."""
    if val_raw is None:
        return None
    if isinstance(val_raw, bool):
        return 1.0 if val_raw else 0.0
    if isinstance(val_raw, (int, float)):
        f = float(val_raw)
        return f if math.isfinite(f) else None

    s = str(val_raw).strip()
    while len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    s = s.replace("\xa0", " ").replace("\u202f", " ").strip()
    if not s or s.lower() in _NON_NUMERIC_TOKENS:
        return None

    s_norm = _SPACE_THOUSANDS_RE.sub("", s)
    try:
        f = float(_normalize_number_token(s_norm))
        return f if math.isfinite(f) else None
    except ValueError:
        pass

    m = _FIRST_NUM_TOKEN_RE.search(s_norm)
    if m:
        try:
            f = float(_normalize_number_token(m.group(0)))
            return f if math.isfinite(f) else None
        except ValueError:
            pass

    return None


__all__ = [
    "COMMON_DATETIME_FORMATS",
    "clean_numeric_cell",
    "detect_channel_unit",
    "excel_serial_to_seconds",
    "infer_datetime_format",
    "is_calendar_datetime_str",
    "is_specific_capacity_unit",
    "parse_duration_to_seconds",
    "split_generic_capacity_by_polarity",
]
