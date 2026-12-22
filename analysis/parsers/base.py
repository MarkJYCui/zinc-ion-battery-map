"""
Base classes and channel heuristics for Potentiostat & Cycler Data Parsers.
Standardizes heterogeneous vendor column names into SI-aligned CyclerRawData.
Enhanced with cellpy-inspired canonical aliases and multi-row unit healers
(MIT License, see third_party_licenses/cellpy_LICENSE.txt).
"""

import math
import re
from datetime import datetime, time as dt_time, timedelta, timezone
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

from models import CyclerRawData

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

# Known unit regex tokens
_UNIT_TOKENS = frozenset({
    "a", "ma", "ua", "µa", "ah", "mah", "uah", "µah",
    "ma.h", "a.h", "ua.h", "µa.h", "ma*h", "a*h",
    "v", "mv", "s", "sec", "secs", "min", "mins", "h", "hr", "hrs", "ms",
    "ohm", "ohms", "mohm", "kohm", "ω", "hz", "khz", "mhz", "w", "mw", "wh", "mwh",
    "mah/g", "mah g-1", "mah·g-1", "mah*g-1", "ah/kg", "ah kg-1", "ah/g",
    "mah/cm2", "mah cm-2", "ma/g", "a/g", "ma/cm2", "ma cm-2", "%", "pct",
    "deg", "°",
})


def clean_header_str(text: Any) -> str:
    """Normalize header string for channel matching."""
    s = str(text or "").strip()
    # Strip enclosing RFC-4180 / spreadsheet quotes
    while len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    s = s.lower()
    # Normalize Greek mu (U+03BC) -> micro sign (U+00B5) and Ohm sign (U+2126) -> omega
    s = s.replace("\u03bc", "\u00b5").replace("\u2126", "\u03c9")
    # Normalize brackets and braces to parentheses
    s = s.replace("[", "(").replace("]", ")")
    s = s.replace("{", "(").replace("}", ")")
    # Replace line breaks, tabs, multiple spaces, underscores with single space
    s = re.sub(r'[\r\n\t_]+', ' ', s)
    s = re.sub(r'\s+', ' ', s)
    s = re.sub(r'\s*\(\s*', '(', s)
    s = re.sub(r'\s*\)\s*', ')', s)
    s = re.sub(r'\s*/\s*', '/', s)
    return s.strip()


def strip_channel_prefix(cleaned: str) -> str:
    """Strip cycler channel prefixes like 'channel 1 current' or 'ch1_current'."""
    return re.sub(r'^(channel\s*\d+|ch\s*\d+|aux\s*\d+)\s*[:\-\s]\s*', '', cleaned).strip()


def match_canonical_channel(raw_header: Any) -> Optional[str]:
    """Match raw column header against canonical channel aliases."""
    if raw_header is None:
        return None
    cleaned = clean_header_str(raw_header)
    if not cleaned:
        return None

    stripped = strip_channel_prefix(cleaned)

    # 1. Exact match
    for canonical, aliases in CHANNEL_ALIASES.items():
        for alias in aliases:
            cleaned_alias = clean_header_str(alias)
            if cleaned == cleaned_alias or stripped == cleaned_alias:
                return canonical

    # 2. Substring / boundary match
    for canonical, aliases in CHANNEL_ALIASES.items():
        for alias in aliases:
            cleaned_alias = clean_header_str(alias)
            if len(cleaned_alias) <= 1:
                continue
            # Match boundary separated by space
            if cleaned.startswith(cleaned_alias + ' ') or cleaned.endswith(' ' + cleaned_alias):
                return canonical
            if stripped.startswith(cleaned_alias + ' ') or stripped.endswith(' ' + cleaned_alias):
                return canonical

    # 3. Base name before unit separator (/ or ()
    base_name = re.split(r'[/(\[]', cleaned)[0].strip()
    base_stripped = re.split(r'[/(\[]', stripped)[0].strip()
    for b in (base_name, base_stripped):
        if b and b != cleaned:
            for canonical, aliases in CHANNEL_ALIASES.items():
                for alias in aliases:
                    cleaned_alias = clean_header_str(alias)
                    if b == cleaned_alias:
                        return canonical

    return None


def resolve_best_column_mapping(matches: Dict[int, str], raw_headers: List[str]) -> Dict[int, str]:
    """
    Given candidate {col_idx: canonical_channel} and raw_headers, resolves channel collisions
    when multiple columns map to the same canonical channel (e.g. Test_Time vs Date_Time,
    or Voltage vs Aux_Voltage). Returns a deduplicated {col_idx: canonical_channel} mapping
    with the highest-specificity column selected for each channel.
    """
    by_channel: Dict[str, List[int]] = {}
    for col_idx, canon in matches.items():
        by_channel.setdefault(canon, []).append(col_idx)

    resolved: Dict[int, str] = {}

    def score_col(c_idx: int, canon: str) -> float:
        header_raw = raw_headers[c_idx] if c_idx < len(raw_headers) else ""
        clean = clean_header_str(header_raw)

        if canon == "time":
            if any(k in clean for k in ("test time", "test_time", "total time", "total_time", "runtime", "elapsed", "duration")):
                return 100.0
            if any(k in clean for k in ("time/s", "time(s)", "t/s", "t(s)", "time")):
                return 80.0
            if any(k in clean for k in ("relative", "file_time")):
                return 50.0
            return 20.0  # date, datetime, timestamp

        elif canon == "voltage":
            if any(k in clean for k in ("ewe/v", "ewe(v)", "voltage/v", "voltage(v)", "cell voltage", "ecell", "potential/v")):
                return 100.0
            if any(k in clean for k in ("ewe", "voltage", "potential", "u/v", "u(v)", "u", "volt")):
                return 80.0
            return 30.0  # aux, ref, ewe-ece

        elif canon == "current":
            if any(k in clean for k in ("current/ma", "current(ma)", "current/a", "current(a)", "i/ma", "i(ma)", "i/a", "i(a)", "<i", "we(1).current")):
                return 100.0
            if any(k in clean for k in ("current", "curr", "i")):
                return 80.0
            return 30.0

        elif canon == "step_index":
            if any(k in clean for k in ("step index", "step_index", "step no", "step_no", "step number", "step id", "工步序号", "工步号")):
                return 100.0
            return 80.0

        elif canon == "cycle_number":
            if any(k in clean for k in ("cycle index", "cycle_index", "cycle no", "cycle_no", "cycle number", "cycle_number", "cyc#", "循环序号", "循环号")):
                return 100.0
            return 80.0

        elif canon == "capacity_charge":
            if any(k in clean for k in ("charge capacity", "charge_capacity", "chg cap", "chg_cap", "q charge", "q_charge", "充电容量")):
                return 100.0
            return 60.0

        elif canon == "capacity_discharge":
            if any(k in clean for k in ("discharge capacity", "discharge_capacity", "dchg cap", "dchg_cap", "q discharge", "q_discharge", "放电容量")):
                return 100.0
            return 60.0

        elif canon == "coulombic_efficiency":
            if any(k in clean for k in ("coulombic", "columbic", "库仑", "库伦")):
                return 100.0
            if any(k in clean for k in ("ce", "efficiency")):
                return 80.0
            return 50.0

        return 50.0

    for canon, col_indices in by_channel.items():
        if len(col_indices) == 1:
            resolved[col_indices[0]] = canon
        else:
            best_col = max(col_indices, key=lambda c: (score_col(c, canon), -c))
            resolved[best_col] = canon

    return resolved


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

_UNIT_PATTERNS_BY_FAMILY: Dict[str, Tuple[Tuple[re.Pattern, str], ...]] = {
    "specific_capacity": (
        (re.compile(r'(?<![a-z0-9µ])(?:ma[.\*]?h|mah)(?:\s*/\s*|\s+|\s*·\s*|\s*\*\s*)(?:g(?:-?1|⁻¹)?)(?![a-z0-9µ])'), "mah/g"),
        (re.compile(r'(?<![a-z0-9µ])(?:a[.\*]?h|ah)(?:\s*/\s*|\s+|\s*·\s*|\s*\*\s*)(?:kg(?:-?1|⁻¹)?)(?![a-z0-9µ])'), "ah/kg"),
        (re.compile(r'(?<![a-z0-9µ])(?:a[.\*]?h|ah)(?:\s*/\s*|\s+|\s*·\s*|\s*\*\s*)(?:g(?:-?1|⁻¹)?)(?![a-z0-9µ])'), "ah/g"),
        (re.compile(r'(?<![a-z0-9µ])(?:ma[.\*]?h|mah)(?:\s*/\s*|\s+|\s*·\s*|\s*\*\s*)(?:cm(?:-?2|2|²|⁻²))(?![a-z0-9µ])'), "mah/cm2"),
    ),
    "capacity": (
        (re.compile(r'(?<![a-z0-9µ])(?:mah|ma[.\*]h|milliamp(?:ere)?-?hours?)(?![a-z0-9µ])'), "mah"),
        (re.compile(r'(?<![a-z0-9µ])(?:[uµ]ah|[uµ]a[.\*]h|microamp(?:ere)?-?hours?)(?![a-z0-9µ])'), "uah"),
        (re.compile(r'(?<![a-z0-9µ])(?:ah|a[.\*]h|amp(?:ere)?-?hours?)(?![a-z0-9µ])'), "ah"),
    ),
    "current": (
        (re.compile(r'(?<![a-z0-9µ])ma(?:\s*/\s*|\s+)g(?:-?1|⁻¹)?(?![a-z0-9µ])'), "ma/g"),
        (re.compile(r'(?<![a-z0-9µ])a(?:\s*/\s*|\s+)g(?:-?1|⁻¹)?(?![a-z0-9µ])'), "a/g"),
        (re.compile(r'(?<![a-z0-9µ])ma(?:\s*/\s*|\s+)cm(?:-?2|2|²|⁻²)(?![a-z0-9µ])'), "ma/cm2"),
        (re.compile(r'(?<![a-z0-9µ])(?:ma|milliamp(?:ere)?s?)(?![a-z0-9µ]|\.[a-z]|\*[a-z])'), "ma"),
        (re.compile(r'(?<![a-z0-9µ])(?:[uµ]a|microamp(?:ere)?s?)(?![a-z0-9µ]|\.[a-z]|\*[a-z])'), "ua"),
        (re.compile(r'(?<![a-z0-9µ])(?:a|amps?|amperes?)(?![a-z0-9µ]|\.[a-z]|\*[a-z])'), "a"),
    ),
    "voltage": (
        (re.compile(r'(?<![a-z0-9µ])(?:mv|millivolts?)(?![a-z0-9µ])'), "mv"),
        (re.compile(r'(?<![a-z0-9µ])(?:v|volts?)(?![a-z0-9µ])'), "v"),
    ),
    "time": (
        (re.compile(r'(?<![a-z0-9µ])(?:ms|msecs?|milliseconds?)(?![a-z0-9µ])'), "ms"),
        (re.compile(r'(?<![a-z0-9µ])(?:mins?|minutes?)(?![a-z0-9µ])'), "min"),
        (re.compile(r'(?<![a-z0-9µ.\*])(?:h|hrs?|hours?)(?![a-z0-9µ])'), "h"),
        (re.compile(r'(?<![a-z0-9µ])(?:s|secs?|seconds?)(?![a-z0-9µ])'), "s"),
    ),
    "frequency": (
        (re.compile(r'(?<![a-z0-9µ])mhz(?![a-z0-9µ])'), "mhz"),
        (re.compile(r'(?<![a-z0-9µ])khz(?![a-z0-9µ])'), "khz"),
        (re.compile(r'(?<![a-z0-9µ])hz(?![a-z0-9µ])'), "hz"),
    ),
    "impedance": (
        (re.compile(r'(?<![a-z0-9µ])(?:mohm|mω)(?![a-z0-9µ])'), "mohm"),
        (re.compile(r'(?<![a-z0-9µ])(?:kohm|kω)(?![a-z0-9µ])'), "kohm"),
        (re.compile(r'(?<![a-z0-9µ])(?:ohms?|ω)(?![a-z0-9µ])'), "ohm"),
    ),
}

_SINGLE_CHAR_UNITS = frozenset({"a", "v", "s", "h"})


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

    # 1. Explicit dedicated unit row cell (only passed by callers when next_is_unit is True)
    cleaned_unit = clean_header_str(unit_str)
    if cleaned_unit:
        u = _match_unit_in_span(cleaned_unit, families, allow_single_char=True)
        if u:
            return u

    cleaned_h = clean_header_str(header_str)
    if not cleaned_h:
        return None

    # 2. Explicit unit delimiters inside header: parenthesized groups (trailing first)
    paren_groups = re.findall(r'\(([^()]+)\)', cleaned_h)
    for grp in reversed(paren_groups):
        u = _match_unit_in_span(grp.strip(), families, allow_single_char=True)
        if u:
            return u

    # 3. Explicit slash-delimited unit suffixes (e.g. 'Q charge/A.h', 'Capacity/mAh/g', 'time/s')
    if '/' in cleaned_h:
        # Check full substring after first '/' first (captures compound 'mah/g', 'ah/kg')
        first_slash = cleaned_h.split('/', 1)[1].strip()
        u = _match_unit_in_span(first_slash, families, allow_single_char=True)
        if u:
            return u
        # Also check segment after final '/' (captures 'q charge/discharge/a.h')
        last_slash = cleaned_h.rsplit('/', 1)[1].strip()
        if last_slash != first_slash:
            u = _match_unit_in_span(last_slash, families, allow_single_char=True)
            if u:
                return u

    # 4. Fallback: full cleaned header for multi-char units (e.g. 'cur_ma', 'charge_capacity_ah')
    u = _match_unit_in_span(cleaned_h, families, allow_single_char=False)
    if u:
        return u

    # 5. Trailing single-char unit token (e.g. 'current a', 'time s') without matching mid-prose 'Sample A'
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


def split_generic_capacity_by_polarity(
    raw_capacity: List[Optional[float]],
    current_ma: List[float],
    header_hint: str = "",
    current_threshold_ma: float = 0.005,
) -> Tuple[List[float], List[float]]:
    """
    Unroll/difference a single generic Capacity column BEFORE splitting by current polarity.
    Accumulates true non-negative per-step increments into monotonic charge/discharge
    capacity series instead of interleaving 0.0s on opposite-polarity rows (prevents O(N^2)
    unrolling explosion on cumulative single-column exports such as Landt/Neware/BioLogic).
    """
    n = len(current_ma)
    if n == 0 or len(raw_capacity) != n:
        return [], []

    polarities = [
        1 if c > current_threshold_ma else (-1 if c < -current_threshold_ma else 0)
        for c in current_ma
    ]
    has_active_current = any(p != 0 for p in polarities)

    # Detect whether the single generic column is a signed net capacity (e.g. BioLogic (Q-Qo)
    # or signed Q charge/discharge) vs an unsigned magnitude column (Landt/Neware Capacity).
    header_l = clean_header_str(header_hint)
    has_negative_q = any(q is not None and math.isfinite(q) and q < -1e-6 for q in raw_capacity)
    is_signed_header = any(k in header_l for k in ("q-qo", "net capacity"))

    neg_discharge_diffs = 0
    pos_discharge_diffs = 0
    last_q_scan: Optional[float] = None
    last_pol_scan: int = 0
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

    is_signed_series = (
        has_negative_q
        or is_signed_header
        or (neg_discharge_diffs >= 2 and neg_discharge_diffs > pos_discharge_diffs)
    )

    cap_charge: List[float] = []
    cap_discharge: List[float] = []
    cum_chg = 0.0
    cum_dchg = 0.0
    prev_q: Optional[float] = None
    prev_pol: int = 0

    for q_raw, cur_pol in zip(raw_capacity, polarities):
        if q_raw is None or not math.isfinite(q_raw):
            cap_charge.append(cum_chg)
            cap_discharge.append(cum_dchg)
            continue

        q = float(q_raw)
        if prev_q is None:
            cap_charge.append(cum_chg)
            cap_discharge.append(cum_dchg)
            prev_q = q
            prev_pol = cur_pol
            continue

        diff = q - prev_q
        dq = 0.0

        if not has_active_current:
            if diff > 0.0:
                dq = diff
            cum_chg += dq
        elif cur_pol == 0:
            dq = 0.0
        elif is_signed_series:
            if cur_pol == 1:
                if prev_pol == -1 and prev_q < 0.0 and q >= 0.0:
                    dq = q
                elif diff > 0.0:
                    dq = diff
                cum_chg += dq
            else:
                if prev_pol == 1 and prev_q > 0.0 and q <= 0.0:
                    dq = abs(q)
                elif diff < 0.0:
                    dq = -diff
                cum_dchg += dq
        else:
            if diff >= 0.0:
                dq = diff
            elif prev_pol != cur_pol and q > 0.0 and prev_q > 0.0 and q < 0.5 * prev_q:
                # Genuine step reset where the first logged point of the new half-cycle
                # already accumulated one sampling interval from 0.
                dq = q
            else:
                dq = 0.0

            if cur_pol == 1:
                cum_chg += dq
            else:
                cum_dchg += dq

        cap_charge.append(cum_chg)
        cap_discharge.append(cum_dchg)
        prev_q = q
        prev_pol = cur_pol

    return cap_charge, cap_discharge


def is_unit_row(row_cells: List[Any]) -> bool:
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
            float(c_str.replace(',', '.'))
            numeric_count += 1
        except ValueError:
            pass

    # A unit row must have at least one recognized unit token and very few or no numeric data points
    if non_empty > 0 and unit_hits >= 1 and numeric_count == 0:
        return True
    return False


COMMON_DATETIME_FORMATS = (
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
    r'^\s*(\d{1,4})([/-])(\d{1,2})\2(\d{1,4})[ T](\d{1,2}):(\d{2}):(\d{2})(?:\.(\d+))?\s*$'
)
_DAY_DURATION_RE = re.compile(
    r'^\s*(\d+)\s*(?:d(?:ays?)?)?\s+(\d{1,3}):(\d{1,2}):(\d{1,2}(?:[.,]\d+)?)\s*$',
    re.IGNORECASE,
)


def is_calendar_datetime_str(val: Any) -> bool:
    """Return True if val is a string formatted as a calendar date + time."""
    if not isinstance(val, str):
        return False
    return bool(_CALENDAR_DT_RE.match(val))


def excel_serial_to_seconds(
    serial_days: float,
    epoch_1904: bool = False,
    time_only: bool = False,
) -> float:
    """
    Convert an Excel serial date/time float (days) into Unix epoch seconds (or elapsed seconds
    when `time_only=True`). Uses the standard Excel 1900 epoch (1899-12-30) or 1904 epoch.
    """
    if not math.isfinite(serial_days):
        raise ValueError(f"Non-finite Excel serial date: {serial_days!r}")
    if time_only:
        return float(serial_days) * 86400.0
    # 1970-01-01 is serial day 25569 in the 1900 system and 24107 in the 1904 system
    epoch_offset_days = 24107.0 if epoch_1904 else 25569.0
    return (float(serial_days) - epoch_offset_days) * 86400.0


def _parse_dt_with_date_order(s: str, date_fmt: str) -> Optional[datetime]:
    s_norm = s.strip().replace("T", " ")
    for time_fmt in ("%H:%M:%S.%f", "%H:%M:%S"):
        try:
            return datetime.strptime(s_norm, f"{date_fmt} {time_fmt}")
        except ValueError:
            continue
    return None


def infer_datetime_format(values: List[Any]) -> Optional[str]:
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
        p1, sep, p2, p3 = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        parsed_matches.append((p1, sep, p2, p3, v.strip()))

    if not parsed_matches:
        return None

    sep = parsed_matches[0][1]
    # ISO YYYY-MM-DD or YYYY/MM/DD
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

    # Both components <= 12 across all samples: prefer the format that produces monotonic
    # timestamps with the smallest total elapsed span (e.g. 01/09 -> 02/09 is 1 day, not 31 days).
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

    score_us = _score_fmt(us_fmt)
    score_eu = _score_fmt(eu_fmt)
    if score_eu > score_us:
        return eu_fmt
    return us_fmt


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
        if unit == 'h':
            return v * 3600.0
        elif unit == 'min':
            return v * 60.0
        elif unit == 'ms':
            return v / 1000.0
        return v

    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc).timestamp()
        return val.timestamp()

    if isinstance(val, timedelta):
        return val.total_seconds()

    if isinstance(val, dt_time):
        return val.hour * 3600.0 + val.minute * 60.0 + val.second + val.microsecond / 1e6

    s = str(val or "").strip()
    while len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    if not s:
        return 0.0

    # 1. Handle Neware multi-day duration strings: '1 02:30:00', '1d 02:30:00.5'
    m_day = _DAY_DURATION_RE.match(s)
    if m_day:
        days = float(m_day.group(1))
        h = float(m_day.group(2))
        m = float(m_day.group(3))
        sec = float(m_day.group(4).replace(',', '.'))
        return days * 86400.0 + h * 3600.0 + m * 60.0 + sec

    # 2. Handle calendar datetimes (BioLogic / Arbin exports)
    if ('/' in s or '-' in s) and ':' in s:
        if date_format:
            dt = _parse_dt_with_date_order(s, date_format)
            if dt is not None:
                return dt.replace(tzinfo=timezone.utc).timestamp()
        s_norm = s.replace("T", " ")
        for fmt in COMMON_DATETIME_FORMATS:
            try:
                dt = datetime.strptime(s_norm, fmt)
                return dt.replace(tzinfo=timezone.utc).timestamp()
            except ValueError:
                pass

    # 3. Handle hh:mm:ss or mm:ss duration strings (e.g. 01:30:00.5, 100:05:10)
    if ':' in s:
        parts = s.split(':')
        try:
            if len(parts) == 3:
                h = float(parts[0])
                m = float(parts[1])
                sec = float(parts[2].replace(',', '.'))
                return h * 3600.0 + m * 60.0 + sec
            elif len(parts) == 2:
                m = float(parts[0])
                sec = float(parts[1].replace(',', '.'))
                return m * 60.0 + sec
        except ValueError:
            pass

    # 4. Numeric string (thousands-comma & European-decimal safe)
    v = clean_numeric_cell(s)
    if v is None:
        raise ValueError(f"Could not parse duration/time value: {val!r}")
    if unit == 'h':
        return v * 3600.0
    elif unit == 'min':
        return v * 60.0
    elif unit == 'ms':
        return v / 1000.0
    return v


def detect_delimiter(sample_lines: List[str]) -> str:
    """Detect delimiter (comma, tab, semicolon, pipe) from sample lines, ignoring quoted fields."""
    delimiters = [',', '\t', ';', '|']
    scores = {d: 0 for d in delimiters}
    for line in sample_lines:
        in_quotes = False
        for ch in line:
            if ch == '"':
                in_quotes = not in_quotes
            elif not in_quotes and ch in scores:
                scores[ch] += 1
    best_delim = max(scores, key=scores.get)
    return best_delim if scores[best_delim] > 0 else ','


_THOUSANDS_COMMA_INT_RE = re.compile(r'^[+-]?[1-9]\d{0,2}(?:,\d{3})+$')
_THOUSANDS_DOT_EU_RE = re.compile(r'^[+-]?[1-9]\d{0,2}(?:\.\d{3})+,\d+$')
_SPACE_THOUSANDS_RE = re.compile(r'(?<=\d)[ \u00a0\u202f]+(?=\d{3}(?:\b|[.,]))')


def clean_numeric_cell(val_raw: Any) -> Optional[float]:
    """
    Clean and convert heterogeneous cycler cell values into a finite float.
    Handles:
    - Pure finite numbers (int, float); rejects NaN and +/-inf
    - Booleans (checked before int)
    - Percent strings: '99.5%', '99.5 %', '100%' -> 99.5
    - Unit strings: '120.5 mAh/g', '120.5 mAh', '1.0 mA/cm2', '2.5 V' -> 120.5
    - Cycle prefixes: 'Cycle 1', 'Cyc 1', '#1', 'No. 1' -> 1.0
    - Thousands separators & localized decimals:
      '1,200' -> 1200.0, '1,200.5' -> 1200.5, '1 200,5' -> 1200.5, '120,5' -> 120.5
    - Whitespace & non-breaking space: ' 120.5 \xa0' -> 120.5
    - Scientific notation: '1.2e-3' -> 0.0012
    - None, empty, NaN, inf, '-', 'N/A' -> None
    """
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
    s = s.replace('\xa0', ' ').replace('\u202f', ' ').strip()
    if not s or s.lower() in ('none', 'nan', 'null', 'n/a', 'na', '-', '--', 'inf', '+inf', '-inf', 'infinity', '+infinity', '-infinity'):
        return None

    # Collapse space-grouped thousands separators (e.g. '1 200,5' -> '1200,5', '1 200 000' -> '1200000')
    s_norm = _SPACE_THOUSANDS_RE.sub('', s)

    def _normalize_number_token(tok: str) -> str:
        if ',' in tok and '.' in tok:
            if _THOUSANDS_DOT_EU_RE.match(tok):
                return tok.replace('.', '').replace(',', '.')
            return tok.replace(',', '')
        if ',' in tok:
            if _THOUSANDS_COMMA_INT_RE.match(tok):
                return tok.replace(',', '')
            return tok.replace(',', '.')
        return tok

    # Direct full-string parse
    cand = _normalize_number_token(s_norm)
    try:
        f = float(cand)
        return f if math.isfinite(f) else None
    except ValueError:
        pass

    # Extract first signed numeric token (including thousands groups or European decimal commas)
    m = re.search(
        r'[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:\.\d{3})+,\d+|\d+(?:[.,]\d+)?)(?:[eE][-+]?\d+)?',
        s_norm,
    )
    if m:
        try:
            f = float(_normalize_number_token(m.group(0)))
            return f if math.isfinite(f) else None
        except ValueError:
            pass

    return None


class BaseCyclerParser(ABC):
    """Abstract base cycler parser interface."""

    @abstractmethod
    def can_parse(self, filepath: Union[str, Path]) -> bool:
        """Return True if this parser can handle the given file."""
        pass

    @abstractmethod
    def parse(self, filepath: Union[str, Path]) -> CyclerRawData:
        """Parse raw file and return standardized CyclerRawData."""
        pass
