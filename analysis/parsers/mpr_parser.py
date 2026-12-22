"""
BioLogic Raw Binary (.mpr) Potentiostat Data Parser.
Decodes modular VMP3 / EC-Lab binary data blocks into standardized CyclerRawData.
Integrates battle-tested open-source galvani / cellpy binary decoders (MIT License,
see third_party_licenses/cellpy_LICENSE.txt) with resilience fallbacks for synthetic
and legacy test fixtures.
"""

import logging
import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np

from models import CyclerRawData
from analysis.parsers.base import (
    BaseCyclerParser,
    is_z_imag_negated_header,
    split_generic_capacity_by_polarity,
)
from analysis.parsers.third_party.biologic_mpr import read_mpr_modules, decode_mpr_data_module

logger = logging.getLogger(__name__)

LEGACY_BIOLOGIC_COL_IDS: Dict[int, Tuple[str, str]] = {
    0: ("mode", "int"),
    1: ("ox_red", "int"),
    2: ("error", "int"),
    3: ("control_changes", "int"),
    4: ("time", "time/s"),
    5: ("control_v", "V"),
    6: ("voltage", "Ewe/V"),
    7: ("current", "I/mA"),
    8: ("cycle_number", "cycle"),
    9: ("capacity_discharge", "Q/mA.h"),
    10: ("frequency", "freq/Hz"),
    11: ("z_mag", "|Z|/Ohm"),
    12: ("z_phase", "Phase(Z)/deg"),
    13: ("z_real", "Re(Z)/Ohm"),
    14: ("z_imag", "-Im(Z)/Ohm"),
    15: ("step_index", "step"),
    16: ("capacity_charge", "Q_charge/mA.h"),
}

_PRIMARY_CHANNEL_TOKENS = (
    "ewe",
    "voltage",
    "time",
    "re(z)",
    "rez",
    "z_real",
    "z'",
    "freq",
    "frequency",
    "im(z)",
)


class MprCyclerParser(BaseCyclerParser):
    """Parses BioLogic .mpr binary files."""

    SUPPORTED_EXTENSIONS = {".mpr"}

    def can_parse(self, filepath: Union[str, Path]) -> bool:
        path = Path(filepath)
        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            return False

        try:
            with open(path, "rb") as f:
                header = f.read(100)
            return b"BIO-LOGIC" in header or b"VMP" in header
        except Exception:
            return False

    def parse(self, filepath: Union[str, Path]) -> CyclerRawData:
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        primary_error: Optional[Exception] = None
        # 1. Primary: open-source modular galvani / cellpy decoder (authentic EC-Lab .mpr)
        try:
            modules = read_mpr_modules(path)
            data_mod = modules.get("VMP data") or modules.get("data")
            if data_mod:
                decoded = decode_mpr_data_module(data_mod)
                if decoded and any(
                    any(tok in k.lower() for tok in _PRIMARY_CHANNEL_TOKENS)
                    for k in decoded
                ):
                    return self._build_from_decoded_dict(decoded, path.name, list(modules.keys()))
        except Exception as exc:
            primary_error = exc
            logger.debug("Primary galvani/cellpy MPR decoder failed for %s: %s", path.name, exc)

        # 2. Resilient fallback: legacy VMP block parser (synthetic test fixtures)
        try:
            return self._decode_legacy_vmp_file(path)
        except Exception as legacy_err:
            if primary_error is not None:
                raise ValueError(
                    f"Failed to decode BioLogic .mpr file '{path.name}': "
                    f"primary error ({primary_error}); legacy fallback error ({legacy_err})"
                ) from legacy_err
            raise

    def _build_from_decoded_dict(
        self, decoded: Dict[str, np.ndarray], filename: str, module_names: List[str]
    ) -> CyclerRawData:
        time_arr = None
        for k in ("time/s", "time", "test_time"):
            if k in decoded:
                time_arr = decoded[k]
                break

        volt_arr = None
        for k in ("Ewe/V", "Ewe", "voltage", "Ewe-Ece/V", "<Ewe>/V"):
            if k in decoded:
                volt_arr = decoded[k]
                break

        curr_arr = None
        for k in ("I/mA", "I", "current", "<I>/mA"):
            if k in decoded:
                curr_arr = decoded[k]
                break

        freq_arr = None
        for k in ("freq/Hz", "Frequency/Hz", "freq", "frequency", "Frequency"):
            if k in decoded:
                freq_arr = decoded[k]
                break

        z_real_arr = None
        for k in ("Re(Z)/Ohm", "Re(Z)", "ReZ", "Z_real", "Z'", "Re(Z)/ohm"):
            if k in decoded:
                z_real_arr = decoded[k]
                break

        z_imag_arr = None
        z_imag_key: Optional[str] = None
        for k in ("-Im(Z)/Ohm", "-Im(Z)", "negImZ", "-Im(Z)/ohm", "-Z''", "Im(Z)/Ohm", "Im(Z)", "Z_imag"):
            if k in decoded:
                z_imag_arr = decoded[k]
                z_imag_key = k
                break

        # Support EIS-only .mpr files that contain Re(Z)/freq without Ewe/time
        n_pts = 0
        for candidate in (volt_arr, time_arr, z_real_arr, freq_arr, z_imag_arr, curr_arr):
            if candidate is not None and len(candidate) > 0:
                n_pts = len(candidate)
                break

        if n_pts == 0:
            raise ValueError(f"No data points decoded from {filename}")

        if volt_arr is None or len(volt_arr) != n_pts:
            volt_arr = np.zeros(n_pts, dtype=float)

        if time_arr is None or len(time_arr) != n_pts:
            time_arr = np.arange(n_pts, dtype=float)

        if curr_arr is None or len(curr_arr) != n_pts:
            curr_arr = np.zeros(n_pts, dtype=float)

        time_s = [float(t) for t in time_arr]
        voltage_v = [float(v) for v in volt_arr]
        current_ma = [float(i) for i in curr_arr]

        if time_s and abs(time_s[0]) > 1e7:
            t0 = time_s[0]
            time_s = [round(t - t0, 4) for t in time_s]

        step_index: Optional[List[int]] = None
        if "Ns" in decoded and len(decoded["Ns"]) == n_pts:
            step_index = [int(s) for s in decoded["Ns"]]
        elif "step" in decoded and len(decoded["step"]) == n_pts:
            step_index = [int(s) for s in decoded["step"]]
        elif "mode" in decoded and len(decoded["mode"]) == n_pts:
            step_index = [int(s) for s in decoded["mode"]]

        cycle_number: Optional[List[int]] = None
        cycle_source: Optional[str] = None
        for k in ("cycle number", "cycle", "z cycle", "half cycle"):
            if k in decoded and len(decoded[k]) == n_pts:
                cycle_source = k
                if k == "half cycle":
                    # BioLogic half cycle is 0-indexed (0,1 -> Cycle 1; 2,3 -> Cycle 2)
                    cycle_number = [int(c) // 2 + 1 for c in decoded[k]]
                else:
                    cycle_number = [int(c) for c in decoded[k]]
                break

        cap_charge: Optional[List[float]] = None
        cap_discharge: Optional[List[float]] = None

        if "Q charge/mA.h" in decoded and len(decoded["Q charge/mA.h"]) == n_pts:
            cap_charge = [float(q) for q in decoded["Q charge/mA.h"]]
        if "Q discharge/mA.h" in decoded and len(decoded["Q discharge/mA.h"]) == n_pts:
            cap_discharge = [float(q) for q in decoded["Q discharge/mA.h"]]

        if cap_charge is None and cap_discharge is None:
            for k in ("Q charge/discharge/mA.h", "(Q-Qo)/mA.h", "Capacity/mA.h", "dq/mA.h"):
                if k in decoded and len(decoded[k]) == n_pts:
                    raw_q: List[Optional[float]] = [
                        float(q) if math.isfinite(float(q)) else None for q in decoded[k]
                    ]
                    cap_charge, cap_discharge = split_generic_capacity_by_polarity(
                        raw_q, current_ma, header_hint=k
                    )
                    break

        freq_hz: Optional[List[float]] = (
            [float(f) for f in freq_arr] if freq_arr is not None and len(freq_arr) == n_pts else None
        )
        z_real: Optional[List[float]] = (
            [float(zr) for zr in z_real_arr] if z_real_arr is not None and len(z_real_arr) == n_pts else None
        )
        z_imag: Optional[List[float]] = (
            [float(zi) for zi in z_imag_arr] if z_imag_arr is not None and len(z_imag_arr) == n_pts else None
        )

        metadata: Dict[str, Any] = {
            "source_file": filename,
            "parser": "MprCyclerParser (galvani/cellpy backend)",
            "num_rows": n_pts,
            "modules": module_names,
            "detected_channels": list(decoded.keys()),
        }
        if cycle_source is not None:
            metadata["cycle_source"] = cycle_source
        if z_imag_key is not None:
            metadata["z_imag_source_column"] = z_imag_key
            metadata["z_imag_sign_convention"] = (
                "negative_imag" if is_z_imag_negated_header(z_imag_key) else "positive_imag"
            )

        return CyclerRawData(
            time_s=time_s,
            voltage_v=voltage_v,
            current_ma=current_ma,
            step_index=step_index,
            cycle_number=cycle_number,
            capacity_charge_mah=cap_charge,
            capacity_discharge_mah=cap_discharge,
            frequency_hz=freq_hz,
            z_real_ohm=z_real,
            z_imag_ohm=z_imag,
            metadata=metadata,
        )

    def _decode_legacy_vmp_file(self, path: Path) -> CyclerRawData:
        """Strictly bounds-checked fallback decoder for flat or synthetic VMP test files."""
        with open(path, "rb") as f:
            data = f.read()

        if len(data) < 20 or (b"BIO-LOGIC" not in data[:100] and b"VMP" not in data[:100]):
            raise ValueError(f"Invalid BioLogic .mpr binary header in {path.name}")

        vmp_pos = data.find(b"VMP data")
        if vmp_pos == -1:
            vmp_pos = data.find(b"data")
            if vmp_pos == -1:
                raise ValueError(f"No VMP data block found in {path.name}")

        ptr = vmp_pos + 10
        if ptr + 5 > len(data):
            raise ValueError(f"Truncated legacy VMP block header in {path.name}")

        found = False
        num_rows = 0
        num_cols = 0
        data_start = 0
        col_ids: List[int] = []

        scan_end = min(ptr + 256, len(data) - 5)
        for scan_ptr in range(ptr, scan_end + 1):
            potential_rows, potential_cols = struct.unpack_from("<IB", data, scan_ptr)
            if not (1 <= potential_rows <= 10_000_000 and 2 <= potential_cols <= 40):
                continue
            col_ptr = scan_ptr + 5
            cand_data_start = col_ptr + potential_cols
            cand_row_size = potential_cols * 4
            if cand_data_start + cand_row_size > len(data):
                continue
            candidate_col_ids = list(data[col_ptr:cand_data_start])
            if not all(c < 128 for c in candidate_col_ids):
                continue
            mapped_names = {
                LEGACY_BIOLOGIC_COL_IDS[c][0]
                for c in candidate_col_ids
                if c in LEGACY_BIOLOGIC_COL_IDS
            }
            # Require at least 2 recognized channels and a primary signal (voltage or z_real)
            if len(mapped_names) >= 2 and ("voltage" in mapped_names or "z_real" in mapped_names):
                num_rows = potential_rows
                num_cols = potential_cols
                col_ids = candidate_col_ids
                data_start = cand_data_start
                found = True
                break

        if not found:
            raise ValueError(
                f"Could not locate valid legacy VMP column header in {path.name}"
            )

        row_format = f"<{num_cols}f"
        row_size = struct.calcsize(row_format)
        if num_cols < 2 or row_size <= 0 or data_start + row_size > len(data):
            raise ValueError(f"Invalid legacy VMP binary layout in {path.name}")

        max_possible_rows = (len(data) - data_start) // row_size
        rows_to_read = min(num_rows, max_possible_rows)

        time_s: List[float] = []
        voltage_v: List[float] = []
        current_ma: List[float] = []
        cycle_number: List[int] = []
        step_index: List[int] = []
        frequency_hz: List[float] = []
        z_real_ohm: List[float] = []
        z_imag_ohm: List[float] = []

        mapped_col_names = {
            LEGACY_BIOLOGIC_COL_IDS[c][0]
            for c in col_ids
            if c in LEGACY_BIOLOGIC_COL_IDS
        }
        has_cycle = "cycle_number" in mapped_col_names
        has_step = "step_index" in mapped_col_names
        has_freq = "frequency" in mapped_col_names
        has_zreal = "z_real" in mapped_col_names
        has_zimag = "z_imag" in mapped_col_names

        curr_ptr = data_start
        non_finite_rows = 0

        for _ in range(rows_to_read):
            if curr_ptr + row_size > len(data):
                break
            vals = struct.unpack_from(row_format, data, curr_ptr)
            curr_ptr += row_size

            if not all(math.isfinite(v) for v in vals):
                non_finite_rows += 1
                continue

            row_dict: Dict[str, float] = {}
            for col_idx, val in enumerate(vals):
                cid = col_ids[col_idx] if col_idx < len(col_ids) else col_idx
                if cid in LEGACY_BIOLOGIC_COL_IDS:
                    row_dict[LEGACY_BIOLOGIC_COL_IDS[cid][0]] = val

            time_s.append(row_dict.get("time", float(len(voltage_v))))
            voltage_v.append(row_dict.get("voltage", 0.0))
            current_ma.append(row_dict.get("current", 0.0))
            if has_cycle:
                cycle_number.append(int(row_dict.get("cycle_number", 0)))
            if has_step:
                step_index.append(int(row_dict.get("step_index", 0)))
            if has_freq:
                frequency_hz.append(float(row_dict.get("frequency", float("nan"))))
            if has_zreal:
                z_real_ohm.append(float(row_dict.get("z_real", float("nan"))))
            if has_zimag:
                z_imag_ohm.append(float(row_dict.get("z_imag", float("nan"))))

        if not time_s:
            raise ValueError(
                f"Could not extract finite time series from legacy VMP block {path.name} "
                f"(rejected {non_finite_rows} non-finite rows)"
            )

        metadata: Dict[str, Any] = {
            "source_file": path.name,
            "parser": "MprCyclerParser (legacy VMP fallback)",
        }
        if has_zimag:
            metadata["z_imag_sign_convention"] = "negative_imag"

        return CyclerRawData(
            time_s=time_s,
            voltage_v=voltage_v,
            current_ma=current_ma,
            step_index=step_index if has_step else None,
            cycle_number=cycle_number if has_cycle else None,
            frequency_hz=frequency_hz if has_freq else None,
            z_real_ohm=z_real_ohm if has_zreal else None,
            z_imag_ohm=z_imag_ohm if has_zimag else None,
            metadata=metadata,
        )
