"""Canonical channel aliases, header normalization, delimiter detection, and column scoring."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

CHANNEL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "time": (
        "time/s", "time(s)", "time (s)", "time", "test_time(s)", "test_time",
        "test time (s)", "test time", "total_time(s)", "total time(s)", "total time", "total_time",
        "t/s", "t (s)", "t", "runtime(s)", "runtime", "elapsed_time", "elapsed time", "duration/s", "duration",
        "date_time", "datetime", "date time", "relative_time(s)", "relative_time", "file_time",
        "time/min", "time(min)", "time/h", "time(h)", "time/hr", "time(hr)", "time(ms)", "time/ms",
        "testtime", "cur_time", "curtime",
        "时间", "测试时间", "相对时间", "绝对时间",
    ),
    "step_time": (
        "step_time(s)", "step_time", "step time (s)", "step time", "sub_step_time",
        "step-time", "steptime", "工步时间",
    ),
    "voltage": (
        "ewe/v", "ewe(v)", "ewe (v)", "ewe", "ecell/v", "ecell(v)", "ecell (v)", "ecell", "<ecell>/v",
        "voltage/v", "voltage(v)", "voltage (v)", "voltage", "volt/v", "volt", "v", "vf", "vu", "vfield",
        "potential/v", "potential(v)", "potential", "cell_voltage", "cell voltage", "potential (v)",
        "we(1).potential (v)", "we(1).potential/v", "we(1).potential", "we.potential", "ewe-ece/v", "ewe-ece",
        "u/v", "u(v)", "u", "aux_voltage_1(v)", "aux_voltage_1", "reference_voltage(v)", "ref_voltage",
        "working_electrode_potential", "we_potential", "potential/mv", "potential(mv)", "voltage/mv", "voltage(mv)",
        "volt(v)", "v(v)", "u/mv", "u(mv)", "cell_volt", "cellvolt",
        "电压", "电位", "工作电极电位", "电池电压",
    ),
    "current": (
        "current/ma", "current(ma)", "current (ma)", "current/a", "current(a)",
        "current (a)", "current", "<i-ewe>/ma", "<i>/ma", "i/ma", "i(ma)",
        "i (ma)", "im", "i/a", "i(a)", "i (a)", "i", "curr", "curr/ma", "curr(ma)",
        "we(1).current (a)", "we(1).current/a", "we(1).current", "we(1).current (ma)", "we(1).current/ma", "we.current",
        "curr/a", "curr(a)", "cell_current", "cell current", "cur(ma)", "cur/ma", "cur(a)", "cur/a",
        "cur", "current(ua)", "current/ua", "current/µa", "current(µa)", "i/ua", "i(ua)",
        "cur_ma", "cur_a", "current_a", "current_ma", "<i-ewe>", "<i>",
        "电流", "工作电流", "电池电流",
    ),
    "step_index": (
        "step_index", "step index", "step_id", "step id", "step", "step_no",
        "step number", "step no", "state", "step type", "step(n)", "step_index(n)",
        "sub_step_index", "step-index", "step_idx", "stepidx", "ns", "step_name",
        "step_number(n)", "sub_step", "steptype", "step type(n)",
        "工步", "工步序号", "工步号", "步骤", "状态",
    ),
    "cycle_number": (
        "cycle_index", "cycle index", "cycle_number", "cycle number",
        "cycle", "cycle_no", "cycle no", "cyc#", "cycle count", "cycle(n)", "cyc",
        "cycle_id", "cycle id", "cycle-index", "cycle_idx", "cycleidx",
        "cycle_index(n)", "cycleno", "cycle#", "cycle(n)",
        "循环", "循环序号", "循环号", "圈数", "周次",
    ),
    "capacity_charge": (
        "charge_capacity(mah)", "charge capacity(mah)", "charge_capacity(ah)",
        "charge capacity (ah)", "charge capacity", "charge_capacity",
        "chg_cap(mah)", "chg. cap. (mah)", "capacity_charge", "q_charge",
        "charge capacity/mah", "chg_capacity", "q charge/ma.h", "q charge/mah",
        "charge_cap(ah)", "chg_cap(ah)", "chg_cap", "chg cap", "ccap", "q_chg",
        "q_charge(ah)", "charge_cap", "chg.cap(ah)", "charge capacity/ah",
        "charge_capacity(ua.h)", "charge_capacity(uah)", "q charge/a.h", "q charge/ah",
        "chg-cap(mah)", "chg-cap(ah)", "chg-cap", "chg_cap_mah", "chg_cap_ah", "chgcap",
        "charge_capacity_ah", "charge_capacity_mah", "chg_capacity(mah)", "chg_capacity(ah)",
        "c_cap(mah)", "c_cap(ah)", "c_capacity",
        "充电容量", "充电容量(mah)", "充电容量(ah)", "充电容量/mah", "充电容量/ah",
    ),
    "capacity_discharge": (
        "discharge_capacity(mah)", "discharge capacity(mah)", "discharge_capacity(ah)",
        "discharge capacity (ah)", "discharge capacity", "discharge_capacity",
        "dchg_cap(mah)", "dchg. cap. (mah)", "capacity_discharge", "q_discharge",
        "discharge capacity/mah", "dchg_capacity", "q discharge/ma.h", "q discharge/mah",
        "discharge_cap(ah)", "dchg_cap(ah)", "dchg_cap", "dchg cap", "dcap", "q_dchg",
        "q_discharge(ah)", "discharge_cap", "dchg.cap(ah)", "discharge capacity/ah",
        "discharge_capacity(ua.h)", "discharge_capacity(uah)", "q discharge/a.h", "q discharge/ah",
        "dchg-cap(mah)", "dchg-cap(ah)", "dchg-cap", "dchg_cap_mah", "dchg_cap_ah", "dchgcap",
        "discharge_capacity_ah", "discharge_capacity_mah", "dchg_capacity(mah)", "dchg_capacity(ah)",
        "d_cap(mah)", "d_cap(ah)", "d_capacity",
        "discharge capacity(mah/g)", "discharge capacity (mah/g)", "discharge capacity/mah/g",
        "specific discharge capacity", "discharge specific capacity", "specific_discharge_capacity",
        "放电容量", "放电容量(mah)", "放电容量(ah)", "放电容量/mah", "放电容量/ah", "放电比容量", "放电比容量(mah/g)",
    ),
    "capacity": (
        "capacity(mah)", "capacity (mah)", "capacity/mah", "capacity(ah)", "capacity (ah)", "capacity/ah",
        "capacity", "cap", "cap(mah)", "cap(ah)", "q", "q(mah)", "q(ah)", "(q-qo)/ma.h", "(q-qo)/mah",
        "total_capacity", "net_capacity", "cap/mah", "cap/ah", "capacity_mah", "capacity_ah",
        "specific capacity", "specific_capacity", "capacity(mah/g)", "capacity (mah/g)", "capacity/mah/g",
        "cap(mah/g)", "cap (mah/g)", "capacity(mah g-1)", "capacity (mah g-1)",
        "capacity / (mah/g)", "discharge capacity / (mah/g)", "capacity / mah g-1",
        "specific capacity (mah/g)", "specific capacity(mah/g)", "discharge specific capacity (mah/g)",
        "specific discharge capacity (mah/g)", "specific discharge capacity",
        "q charge/discharge/ma.h", "q charge/discharge/mah", "q charge/discharge",
        "q charge/discharge/a.h", "q charge/discharge/ah",
        "容量", "容量(mah)", "容量(ah)", "容量/mah", "容量/ah", "比容量", "比容量(mah/g)",
    ),
    "coulombic_efficiency": (
        "coulombic_efficiency", "coulombic efficiency", "coulombic efficiency(%)", "coulombic efficiency (%)",
        "coulombic_efficiency(%)", "coulombic_efficiency (%)", "coulombic eff(%)", "coulombic eff (%)",
        "coulombic eff", "coulombic_eff", "coulomb efficiency", "coulombic",
        "columbic_efficiency", "columbic efficiency", "columbic efficiency(%)", "columbic efficiency (%)",
        "columbic_efficiency(%)", "columbic_efficiency (%)", "columbic eff(%)", "columbic eff (%)",
        "columbic eff", "columbic_eff", "columb efficiency", "columbic",
        "coulombic efficiency/%", "columbic efficiency/%", "coulombic efficiency / %", "columbic efficiency / %",
        "coulomb efficiency (%)", "columb efficiency (%)", "coulomb efficiency(%)", "columb efficiency(%)",
        "coulombic-efficiency", "columbic-efficiency",
        "ce(%)", "ce (%)", "ce", "ce/%", "ce / %", "ce(pct)", "ce (pct)",
        "eff(%)", "eff (%)", "efficiency(%)", "efficiency (%)", "efficiency",
        "库仑效率", "库伦效率", "库仑效率(%)", "库伦效率(%)", "库仑效率 / %", "库伦效率 / %", "效率", "效率(%)",
    ),
    "frequency": (
        "freq/hz", "freq(hz)", "frequency/hz", "frequency(hz)", "frequency (hz)",
        "frequency", "freq", "f/hz", "f (hz)", "f", "frequency (f/hz)", "频率",
    ),
    "z_real": (
        "z_real", "z_real_ohm", "zreal", "z' / ohm", "z'/ohm",
        "re(z)", "zr", "z_re", "re(z)/ohm", "z real", "z' (ohm)", "real(z)", "z'(ohm)",
        "z' / ω", "z'/ω", "z_re(ohm)", "实部",
    ),
    "z_imag": (
        "z_imag", "z_imag_ohm", "zimag", "-z'' / ohm", "-z''/ohm",
        "-im(z)", "zim", "-z_im", "-im(z)/ohm", "z''/ohm", "z imag", "-z'' (ohm)",
        "imag(z)", "im(z)", "-z''(ohm)", "z'' (ohm)", "-z'' / ω", "-z''/ω", "z_im(ohm)", "虚部",
    ),
}

_UNIT_TOKENS = frozenset({
    "a", "ma", "ua", "µa", "ah", "mah", "uah", "µah",
    "ma.h", "a.h", "ua.h", "µa.h", "ma*h", "a*h",
    "v", "mv", "s", "sec", "secs", "min", "mins", "h", "hr", "hrs", "ms",
    "ohm", "ohms", "mohm", "kohm", "ω", "hz", "khz", "mhz", "w", "mw", "wh", "mwh",
    "mah/g", "mah g-1", "mah·g-1", "mah*g-1", "ah/kg", "ah kg-1", "ah/g",
    "mah/cm2", "mah cm-2", "ma/g", "a/g", "ma/cm2", "ma cm-2", "%", "pct",
    "deg", "°",
})

_CHANNEL_PREFIX_RE = re.compile(r"^(channel\s*\d+|ch\s*\d+|aux\s*\d+)\s*[:\-\s]\s*")
_BASE_NAME_SPLIT_RE = re.compile(r"[/(\[]")

# Declarative specificity rules for breaking channel collisions (highest matching tier wins).
_COLUMN_PRIORITY_RULES: Dict[str, Tuple[Tuple[float, Tuple[str, ...]], ...]] = {
    "time": (
        (100.0, ("test time", "test_time", "total time", "total_time", "runtime", "elapsed", "duration")),
        (80.0, ("time/s", "time(s)", "t/s", "t(s)", "time")),
        (50.0, ("relative", "file_time")),
    ),
    "voltage": (
        (100.0, ("ewe/v", "ewe(v)", "voltage/v", "voltage(v)", "cell voltage", "ecell", "potential/v")),
        (80.0, ("ewe", "voltage", "potential", "u/v", "u(v)", "u", "volt")),
    ),
    "current": (
        (100.0, ("current/ma", "current(ma)", "current/a", "current(a)", "i/ma", "i(ma)", "i/a", "i(a)", "<i", "we(1).current")),
        (80.0, ("current", "curr", "i")),
    ),
    "step_index": (
        (100.0, ("step index", "step_index", "step no", "step_no", "step number", "step id", "工步序号", "工步号")),
    ),
    "cycle_number": (
        (100.0, ("cycle index", "cycle_index", "cycle no", "cycle_no", "cycle number", "cycle_number", "cyc#", "循环序号", "循环号")),
    ),
    "capacity_charge": (
        (100.0, ("charge capacity", "charge_capacity", "chg cap", "chg_cap", "q charge", "q_charge", "充电容量")),
    ),
    "capacity_discharge": (
        (100.0, ("discharge capacity", "discharge_capacity", "dchg cap", "dchg_cap", "q discharge", "q_discharge", "放电容量")),
    ),
    "coulombic_efficiency": (
        (100.0, ("coulombic", "columbic", "库仑", "库伦")),
        (80.0, ("ce", "efficiency")),
    ),
}

_COLUMN_FALLBACK_SCORE: Dict[str, float] = {
    "time": 20.0,
    "voltage": 30.0,
    "current": 30.0,
    "step_index": 80.0,
    "cycle_number": 80.0,
    "capacity_charge": 60.0,
    "capacity_discharge": 60.0,
    "coulombic_efficiency": 50.0,
}


def clean_header_str(text: Any) -> str:
    """Normalize header string for channel matching."""
    s = str(text or "").strip()
    while len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    s = s.lower()
    s = s.replace("\u03bc", "\u00b5").replace("\u2126", "\u03c9")
    s = s.replace("[", "(").replace("]", ")")
    s = s.replace("{", "(").replace("}", ")")
    s = re.sub(r"[\r\n\t_]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*\(\s*", "(", s)
    s = re.sub(r"\s*\)\s*", ")", s)
    s = re.sub(r"\s*/\s*", "/", s)
    return s.strip()


def _build_cleaned_aliases() -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    return tuple(
        (canonical, tuple(clean_header_str(alias) for alias in aliases))
        for canonical, aliases in CHANNEL_ALIASES.items()
    )


_CLEANED_CHANNEL_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = _build_cleaned_aliases()


def strip_channel_prefix(cleaned: str) -> str:
    """Strip cycler channel prefixes like 'channel 1 current' or 'ch1_current'."""
    return _CHANNEL_PREFIX_RE.sub("", cleaned).strip()


def _exact_alias_match(candidates: Tuple[str, ...]) -> Optional[str]:
    for canonical, aliases in _CLEANED_CHANNEL_ALIASES:
        for cleaned_alias in aliases:
            if any(cand == cleaned_alias for cand in candidates):
                return canonical
    return None


def _boundary_alias_match(cleaned: str, stripped: str) -> Optional[str]:
    for canonical, aliases in _CLEANED_CHANNEL_ALIASES:
        for cleaned_alias in aliases:
            if len(cleaned_alias) <= 1:
                continue
            prefix = cleaned_alias + " "
            suffix = " " + cleaned_alias
            if (
                cleaned.startswith(prefix)
                or cleaned.endswith(suffix)
                or stripped.startswith(prefix)
                or stripped.endswith(suffix)
            ):
                return canonical
    return None


def match_canonical_channel(raw_header: Any) -> Optional[str]:
    """Match raw column header against canonical channel aliases."""
    if raw_header is None:
        return None
    cleaned = clean_header_str(raw_header)
    if not cleaned:
        return None

    stripped = strip_channel_prefix(cleaned)

    # 1. Exact match
    exact = _exact_alias_match((cleaned, stripped))
    if exact is not None:
        return exact

    # 2. Substring / word-boundary match
    boundary = _boundary_alias_match(cleaned, stripped)
    if boundary is not None:
        return boundary

    # 3. Base name before unit separator (/ or ()
    base_candidates = tuple(
        b
        for b in (
            _BASE_NAME_SPLIT_RE.split(cleaned)[0].strip(),
            _BASE_NAME_SPLIT_RE.split(stripped)[0].strip(),
        )
        if b and b != cleaned
    )
    if base_candidates:
        return _exact_alias_match(base_candidates)

    return None


def _score_channel_column(header_raw: str, canon: str) -> float:
    clean = clean_header_str(header_raw)
    for score, keywords in _COLUMN_PRIORITY_RULES.get(canon, ()):
        if any(k in clean for k in keywords):
            return score
    return _COLUMN_FALLBACK_SCORE.get(canon, 50.0)


def resolve_best_column_mapping(matches: Dict[int, str], raw_headers: List[str]) -> Dict[int, str]:
    """
    Resolve channel collisions when multiple columns map to the same canonical channel
    (e.g. Test_Time vs Date_Time, or Voltage vs Aux_Voltage), selecting the highest-specificity
    column for each canonical channel.
    """
    by_channel: Dict[str, List[int]] = {}
    for col_idx, canon in matches.items():
        by_channel.setdefault(canon, []).append(col_idx)

    resolved: Dict[int, str] = {}
    for canon, col_indices in by_channel.items():
        if len(col_indices) == 1:
            resolved[col_indices[0]] = canon
        else:
            best_col = max(
                col_indices,
                key=lambda c: (
                    _score_channel_column(raw_headers[c] if c < len(raw_headers) else "", canon),
                    -c,
                ),
            )
            resolved[best_col] = canon

    return resolved


def is_z_imag_negated_header(header_str: Any) -> bool:
    """Return True when the raw Z_imag header encodes -Im(Z) / -Z'' (negated imaginary part)."""
    cleaned = clean_header_str(header_str)
    return bool(
        cleaned.startswith("-")
        or "-im" in cleaned
        or "-z''" in cleaned
        or "-z_im" in cleaned
        or "-z im" in cleaned
        or "negimz" in cleaned
    )


def is_date_time_header(header_str: Any) -> bool:
    """Return True when a 'time' header represents a calendar date/time column rather than elapsed duration."""
    cleaned = clean_header_str(header_str)
    if any(k in cleaned for k in ("test time", "total time", "step time", "elapsed", "runtime", "duration", "relative")):
        return False
    return any(k in cleaned for k in ("date time", "datetime", "timestamp", "绝对时间"))


def is_unit_row(row_cells: Sequence[Any]) -> bool:
    """
    Check if a row consists of units (e.g., Row 2 of a multi-row header: s, V, A, Ah).
    Returns True if cells contain unit tokens and fail numeric conversion.
    """
    if not row_cells:
        return False

    unit_hits = 0
    numeric_count = 0
    non_empty = 0

    for cell in row_cells:
        if cell is None:
            continue
        c_str = str(cell).strip()
        if not c_str:
            continue
        non_empty += 1

        cleaned = clean_header_str(c_str).strip("()")
        if cleaned in _UNIT_TOKENS or f"({cleaned})" in _UNIT_TOKENS:
            unit_hits += 1

        try:
            float(c_str.replace(",", "."))
            numeric_count += 1
        except ValueError:
            pass

    return non_empty > 0 and unit_hits >= 1 and numeric_count == 0


def detect_delimiter(sample_lines: Sequence[str]) -> str:
    """Detect delimiter (comma, tab, semicolon, pipe) from sample lines, ignoring quoted fields."""
    delimiters = (",", "\t", ";", "|")
    scores: Dict[str, int] = {d: 0 for d in delimiters}
    for line in sample_lines:
        in_quotes = False
        for ch in line:
            if ch == '"':
                in_quotes = not in_quotes
            elif not in_quotes and ch in scores:
                scores[ch] += 1
    best_delim = max(scores, key=lambda d: scores[d])
    return best_delim if scores[best_delim] > 0 else ","


__all__ = [
    "CHANNEL_ALIASES",
    "clean_header_str",
    "detect_delimiter",
    "is_date_time_header",
    "is_unit_row",
    "is_z_imag_negated_header",
    "match_canonical_channel",
    "resolve_best_column_mapping",
    "strip_channel_prefix",
]
