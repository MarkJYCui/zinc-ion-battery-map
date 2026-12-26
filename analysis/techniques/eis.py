"""
Electrochemical Impedance Spectroscopy (EIS) Equivalent Circuit & Nyquist Engine.
Extracts:
1. Ohmic electrolyte solution resistance (R_s) at high-frequency -Im(Z)=0 intercept (robust to inductive loops).
2. Charge transfer resistance (R_ct) via Taubin algebraic circle fitting for CPE-depressed semicircles.
3. Characteristic semicircle apex frequency (f_apex), robust to low-frequency Warburg diffusion tails.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.signal import find_peaks

from models import CyclerRawData, EISAnalysis, NormalizedElectrochemicalData


def _taubin_circle_fit(
    x: np.ndarray[Any, Any],
    y: np.ndarray[Any, Any],
) -> Optional[Tuple[float, float, float, float]]:
    """
    Algebraic Taubin circle fit (minimal small-arc bias for depressed CPE semicircles).
    Returns (x_center, y_center, radius, rel_rmse) or None if degenerate.
    """
    if len(x) < 3:
        return None

    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    u = x - x_mean
    v = y - y_mean
    z = u * u + v * v

    m_xx = float(np.mean(u * u))
    m_yy = float(np.mean(v * v))
    m_xy = float(np.mean(u * v))
    m_xz = float(np.mean(u * z))
    m_yz = float(np.mean(v * z))
    m_zz = float(np.mean(z * z))
    m_z = m_xx + m_yy

    cov_xy = m_xx * m_yy - m_xy * m_xy
    var_z = m_zz - m_z * m_z

    a3 = 4.0 * m_z
    a2 = -3.0 * m_z * m_z - m_zz
    a1 = var_z * m_z + 4.0 * cov_xy * m_z - m_xz * m_xz - m_yz * m_yz
    a0 = (
        m_xz * (m_xz * m_yy - m_yz * m_xy)
        + m_yz * (m_yz * m_xx - m_xz * m_xy)
        - var_z * cov_xy
    )

    eta = 0.0
    for _ in range(30):
        f_val = ((a3 * eta + a2) * eta + a1) * eta + a0
        df_val = (3.0 * a3 * eta + 2.0 * a2) * eta + a1
        if abs(df_val) < 1e-18:
            break
        step = f_val / df_val
        eta_next = eta - step
        if not math.isfinite(eta_next):
            break
        eta = eta_next
        if abs(step) < 1e-12:
            break

    det = eta * eta - eta * m_z + cov_xy
    if abs(det) < 1e-15 or not math.isfinite(det):
        return None

    uc = (m_xz * (m_yy - eta) - m_yz * m_xy) / (2.0 * det)
    vc = (m_yz * (m_xx - eta) - m_xz * m_xy) / (2.0 * det)
    r_sq = uc * uc + vc * vc + m_z
    if not math.isfinite(r_sq) or r_sq <= 1e-12:
        return None

    radius = math.sqrt(r_sq)
    xc = uc + x_mean
    yc = vc + y_mean
    if not (math.isfinite(xc) and math.isfinite(yc) and math.isfinite(radius)):
        return None

    radial_res = np.hypot(x - xc, y - yc) - radius
    rel_rmse = float(np.sqrt(np.mean(radial_res * radial_res))) / radius
    return xc, yc, radius, rel_rmse


def normalize_eis_arrays(
    freq_raw: Optional[Sequence[Any]],
    zr_raw: Optional[Sequence[Any]],
    zi_raw: Optional[Sequence[Any]],
    sign_convention: Optional[str] = None,
    *,
    min_points: int = 3,
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any], bool]:
    """
    Filter finite EIS points, normalize imaginary axis to `-Im(Z)` (capacitive positive),
    and sort by descending frequency. Returns `(zr, neg_zi, freq, has_freq)`.
    """
    empty: np.ndarray[Any, Any] = np.array([], dtype=float)
    try:
        freq = np.asarray(freq_raw, dtype=float) if freq_raw else empty
        zr = np.asarray(zr_raw, dtype=float) if zr_raw else empty
        zi = np.asarray(zi_raw, dtype=float) if zi_raw else empty
    except (TypeError, ValueError):
        return empty, empty, empty, False

    if len(zr) < min_points or len(zi) != len(zr):
        return empty, empty, empty, False

    has_freq = len(freq) == len(zr) and len(freq) > 0
    if has_freq:
        fin = np.isfinite(zr) & np.isfinite(zi) & np.isfinite(freq)
        freq = freq[fin]
    else:
        fin = np.isfinite(zr) & np.isfinite(zi)
    zr = zr[fin]
    zi = zi[fin]

    if len(zr) < min_points:
        return empty, empty, empty, False

    if sign_convention == "negative_imag":
        neg_zi = zi.copy()
    elif sign_convention == "positive_imag":
        neg_zi = -zi
    else:
        neg_zi = -zi if float(np.median(zi)) < 0.0 else zi.copy()
    neg_zi = np.where(neg_zi == 0.0, 0.0, neg_zi)

    if has_freq:
        sort_order = np.argsort(freq)[::-1]
        freq = freq[sort_order]
        zr = zr[sort_order]
        neg_zi = neg_zi[sort_order]

    return zr, neg_zi, freq, has_freq


def find_eis_hf_intercept(
    zr: np.ndarray[Any, Any],
    neg_zi: np.ndarray[Any, Any],
) -> Tuple[float, int, bool]:
    """Locate high-frequency `R_s` at `-Im(Z)=0` crossing (robust to HF inductive loops)."""
    n = len(zr)
    hf_cross_limit = max(1, min(n - 1, n // 2 + 1))
    for k in range(hf_cross_limit):
        y0, y1 = float(neg_zi[k]), float(neg_zi[k + 1])
        if (y0 <= 0.0 < y1) or (y0 < 0.0 <= y1):
            denom = y1 - y0
            frac = (0.0 - y0) / denom if denom != 0.0 else 0.0
            rs = float(zr[k] + frac * (zr[k + 1] - zr[k]))
            return rs, k + 1, y0 <= 0.0

    hf_window = max(2, min(n, max(2, n // 5)))
    rs_idx = int(np.argmin(np.abs(neg_zi[:hf_window])))
    return float(zr[rs_idx]), rs_idx, False


def find_eis_semicircle_apex_index(
    neg_zi: Sequence[float] | np.ndarray[Any, Any],
    semi_start_idx: Optional[int] = None,
) -> int:
    """
    Identify the high/mid-frequency capacitive semicircle apex index in `-Im(Z)`,
    robust to tall low-frequency Warburg diffusion tails. Reusable by visualization engines.
    """
    neg_arr = np.asarray(neg_zi, dtype=float)
    n = len(neg_arr)
    if n == 0:
        return 0

    if semi_start_idx is None:
        semi_start_idx = 0
        hf_limit = max(1, min(n - 1, n // 2 + 1))
        for k in range(hf_limit):
            if neg_arr[k] <= 0.0 < neg_arr[k + 1]:
                semi_start_idx = k + 1
                break

    cap = neg_arr[semi_start_idx:]
    if len(cap) >= 3:
        cap_span = float(np.max(cap) - np.min(cap))
        prom = max(0.03 * cap_span, 1e-6)
        peaks, _ = find_peaks(cap, prominence=prom)
        if len(peaks) > 0:
            return semi_start_idx + int(peaks[0])
        interior_peaks = [
            k
            for k in range(1, len(cap) - 1)
            if cap[k] >= cap[k - 1]
            and cap[k] >= cap[k + 1]
            and (cap[k] > cap[k - 1] or cap[k] > cap[k + 1])
        ]
        if interior_peaks:
            return semi_start_idx + interior_peaks[0]

    return semi_start_idx + int(np.argmax(cap)) if len(cap) > 0 else 0


def find_eis_semicircle_valley_index(
    neg_zi: np.ndarray[Any, Any],
    semi_start_idx: int,
    apex_idx: int,
) -> Tuple[Optional[int], bool]:
    """Locate the post-apex semicircle minimum separating the charge-transfer arc from Warburg tail."""
    n = len(neg_zi)
    if apex_idx + 1 >= n:
        return None, False

    cap = neg_zi[semi_start_idx:]
    apex_zi = float(neg_zi[apex_idx])
    best_min_idx = apex_idx + 1
    best_min_val = float(neg_zi[best_min_idx])
    rise_thresh = max(0.03 * max(apex_zi - float(np.min(cap)), 0.0), 0.2)
    has_warburg_tail = False

    for k in range(apex_idx + 1, n):
        yk = float(neg_zi[k])
        if yk < best_min_val:
            best_min_val = yk
            best_min_idx = k
        elif (yk - best_min_val) >= rise_thresh:
            has_warburg_tail = True
            break

    return best_min_idx, has_warburg_tail


def _fit_semicircle_taubin_rct(
    zr: np.ndarray[Any, Any],
    neg_zi: np.ndarray[Any, Any],
    rs: float,
    semi_start_idx: int,
    apex_idx: int,
    valley_idx: Optional[int],
    has_warburg_tail: bool,
) -> Tuple[Optional[float], Optional[float], float]:
    """Fit CPE-depressed semicircle via Taubin chord refinement. Returns `(rct, rs_circle, best_rmse)`."""
    if valley_idx is None or valley_idx - semi_start_idx < 3:
        return None, None, float("inf")

    apex_zi = float(neg_zi[apex_idx])
    valley_lifted = has_warburg_tail and (float(neg_zi[valley_idx]) >= 0.15 * max(apex_zi, 1e-6))
    min_end = min(valley_idx, max(semi_start_idx + 3, apex_idx + 1))

    if valley_lifted and valley_idx > apex_idx + 2:
        candidate_ends = sorted({
            min_end,
            apex_idx + max(1, (valley_idx - apex_idx) // 2),
            apex_idx + max(1, (2 * (valley_idx - apex_idx)) // 3),
            valley_idx - 1,
            valley_idx,
        })
    else:
        candidate_ends = [valley_idx]

    rct_circle: Optional[float] = None
    rs_circle: Optional[float] = None
    best_rmse = float("inf")

    for end_k in candidate_ends:
        if end_k < semi_start_idx + 2:
            continue
        x_arc = zr[semi_start_idx : end_k + 1]
        y_arc = neg_zi[semi_start_idx : end_k + 1]
        if semi_start_idx > 0 and neg_zi[semi_start_idx] > 0.0:
            x_arc = np.concatenate(([rs], x_arc))
            y_arc = np.concatenate(([0.0], y_arc))
        if len(x_arc) < 4:
            continue

        fit = _taubin_circle_fit(x_arc, y_arc)
        if fit is None:
            continue
        xc, yc, radius, rel_rmse = fit
        if not (rel_rmse < 0.06 and radius > 0.0 and radius * radius > yc * yc and yc <= 0.05 * radius):
            continue

        half_chord = math.sqrt(radius * radius - yc * yc)
        x_left = xc - half_chord
        x_right = xc + half_chord
        cand_rct = 2.0 * half_chord
        if (
            cand_rct > 0.0
            and x_right > rs
            and abs(x_left - rs) <= max(0.35 * cand_rct, 2.0)
            and rel_rmse < best_rmse
        ):
            best_rmse = rel_rmse
            rct_circle = cand_rct
            if x_left > 0.0:
                rs_circle = x_left

    return rct_circle, rs_circle, best_rmse


class EISAnalyzer:
    """Analyzes EIS Nyquist spectra for bulk electrolyte and charge-transfer resistances."""

    def analyze(self, data: Union[CyclerRawData, NormalizedElectrochemicalData]) -> EISAnalysis:
        if isinstance(data, CyclerRawData):
            meta = data.metadata or {}
            freq_raw, zr_raw, zi_raw = data.frequency_hz, data.z_real_ohm, data.z_imag_ohm
        elif isinstance(data, NormalizedElectrochemicalData):
            meta = data.metadata or {}
            freq_raw = meta.get("frequency_hz")
            zr_raw = meta.get("z_real_ohm")
            zi_raw = meta.get("z_imag_ohm")
        else:
            return EISAnalysis()

        zr, neg_zi, freq, has_freq = normalize_eis_arrays(
            freq_raw, zr_raw, zi_raw, sign_convention=meta.get("z_imag_sign_convention")
        )
        if len(zr) < 3:
            return EISAnalysis()

        rs, semi_start_idx, had_zero_crossing = find_eis_hf_intercept(zr, neg_zi)
        apex_idx = find_eis_semicircle_apex_index(neg_zi, semi_start_idx=semi_start_idx)
        f_apex = float(freq[apex_idx]) if has_freq and apex_idx < len(freq) else None
        apex_zi = float(neg_zi[apex_idx])

        valley_idx, has_warburg_tail = find_eis_semicircle_valley_index(neg_zi, semi_start_idx, apex_idx)
        rct_circle, rs_circle, best_rmse = _fit_semicircle_taubin_rct(
            zr, neg_zi, rs, semi_start_idx, apex_idx, valley_idx, has_warburg_tail
        )

        if (
            not had_zero_crossing
            and rs_circle is not None
            and best_rmse < 0.02
            and float(neg_zi[semi_start_idx]) > 0.02 * max(apex_zi, 1e-6)
        ):
            rs = rs_circle

        if rct_circle is not None:
            rct = rct_circle
        elif valley_idx is not None and valley_idx > apex_idx and float(zr[valley_idx] - rs) > 0.0:
            rct = float(zr[valley_idx] - rs)
        else:
            rct = 2.0 * max(apex_zi, 0.0)

        return EISAnalysis(
            solution_resistance_rs_ohm=round(max(0.01, rs), 2),
            charge_transfer_resistance_rct_ohm=round(max(0.01, rct), 2),
            characteristic_frequency_hz=round(f_apex, 1) if f_apex is not None else None,
            equivalent_circuit="R_s + R_ct // CPE",
        )

    def analyze_raw(self, raw_data: CyclerRawData) -> EISAnalysis:
        """Backward-compatible alias for analyze."""
        return self.analyze(raw_data)


__all__ = [
    "EISAnalyzer",
    "find_eis_hf_intercept",
    "find_eis_semicircle_apex_index",
    "find_eis_semicircle_valley_index",
    "normalize_eis_arrays",
]
