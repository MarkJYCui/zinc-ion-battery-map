"""
Linear Sweep Voltammetry (LSV) & Corrosion/HER Kinetics Engine.
Extracts:
1. Hydrogen Evolution Reaction (HER) onset potential at target current density threshold.
2. Corrosion potential (E_corr) and corrosion current density (j_corr).
3. Anodic and cathodic Tafel slopes (mV/decade) with sign and R² validation.
4. Electrochemical Stability Window (ESW) strictly from interpolated outward branch crossings.
"""

import math
from typing import Optional, Tuple
import numpy as np

from models import NormalizedElectrochemicalData, LSVAnalysis


def _fit_tafel_branch(
    v_branch: np.ndarray,
    j_branch: np.ndarray,
    expected_sign: int,
    min_points: int = 4,
    min_r2: float = 0.80,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Fit log10(|j|) = slope * V + intercept on a cathodic (expected_sign=-1) or
    anodic (expected_sign=+1) Tafel branch.
    Returns (beta_mv_per_dec, slope, intercept) or (None, None, None) if invalid.
    """
    if len(v_branch) < min_points:
        return None, None, None

    abs_j = np.abs(j_branch)
    valid = np.isfinite(v_branch) & np.isfinite(abs_j) & (abs_j > 1e-12)
    if int(np.sum(valid)) < min_points:
        return None, None, None

    x = v_branch[valid]
    y = np.log10(abs_j[valid])

    if float(np.ptp(x)) < 1e-4 or float(np.ptp(y)) < 1e-6:
        return None, None, None

    slope, intercept = np.polyfit(x, y, deg=1)
    slope = float(slope)
    intercept = float(intercept)
    if not (math.isfinite(slope) and math.isfinite(intercept)) or slope == 0.0:
        return None, None, None

    # Physical sign check: cathodic slope < 0 (|j| grows at more negative V); anodic slope > 0
    if expected_sign < 0 and slope >= 0.0:
        return None, None, None
    if expected_sign > 0 and slope <= 0.0:
        return None, None, None

    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 1e-15:
        return None, None, None
    r2 = 1.0 - (ss_res / ss_tot)
    if not math.isfinite(r2) or r2 < min_r2:
        return None, None, None

    beta_mv_dec = abs(1.0 / slope) * 1000.0
    if not math.isfinite(beta_mv_dec) or not (5.0 <= beta_mv_dec <= 2000.0):
        return None, None, None

    return beta_mv_dec, slope, intercept


class LSVAnalyzer:
    """Evaluates HER overpotential, ESW, and zinc corrosion kinetics from linear sweep data."""

    def __init__(self, her_threshold_ma_cm2: float = -1.0):
        self.her_threshold = float(her_threshold_ma_cm2)

    def analyze(self, data: NormalizedElectrochemicalData) -> LSVAnalysis:
        v_raw = np.asarray(data.voltage_v, dtype=float)
        j_raw = np.asarray(data.current_density_ma_cm2, dtype=float)

        if len(v_raw) != len(j_raw):
            return LSVAnalysis(her_current_density_threshold_ma_cm2=self.her_threshold)

        fin = np.isfinite(v_raw) & np.isfinite(j_raw)
        v = v_raw[fin]
        j = j_raw[fin]

        if len(v) < 5:
            return LSVAnalysis(her_current_density_threshold_ma_cm2=self.her_threshold)

        # Isolate active linear sweep from pre-sweep settling / OCP points
        if len(v) > 10:
            search_win = min(50, max(5, len(v) // 3))
            if v[-1] >= v[0]:  # Anodic sweep direction
                start_idx = int(np.argmin(v[:search_win]))
            else:  # Cathodic sweep direction
                start_idx = int(np.argmax(v[:search_win]))
            if len(v) - start_idx >= 5:
                v = v[start_idx:]
                j = j[start_idx:]

        # Orient ascending in potential (v[0] < v[-1]) so left=cathodic, right=anodic unambiguously
        if v[-1] < v[0]:
            v = v[::-1]
            j = j[::-1]

        # 1. Locate E_corr via interpolated j = 0 crossing (preferring cathodic -> anodic sign transition)
        has_zero_crossing = False
        ecorr: float
        left_start_idx: int
        right_start_idx: int

        crossings = []
        for k in range(len(j) - 1):
            j0, j1 = float(j[k]), float(j[k + 1])
            if j0 <= 0.0 <= j1 and (j0 < 0.0 or j1 > 0.0):
                crossings.append((0, k))  # Priority 0: physical cathodic -> anodic crossing
            elif j0 >= 0.0 >= j1 and (j0 > 0.0 or j1 < 0.0):
                crossings.append((1, k))  # Priority 1: reverse sign crossing

        if crossings:
            crossings.sort(key=lambda item: item[0])
            k_cross = crossings[0][1]
            j0, j1 = float(j[k_cross]), float(j[k_cross + 1])
            denom = abs(j0) + abs(j1)
            frac = (abs(j0) / denom) if denom > 0.0 else 0.0
            ecorr = float(v[k_cross] + frac * (v[k_cross + 1] - v[k_cross]))
            has_zero_crossing = True
            left_start_idx = k_cross
            right_start_idx = k_cross + 1
        else:
            min_idx = int(np.argmin(np.abs(j)))
            ecorr = float(v[min_idx])
            left_start_idx = min_idx
            right_start_idx = min_idx

        # 2. Walk OUTWARD from E_corr to find interpolated cathodic (HER) & anodic threshold crossings
        cath_thresh = -abs(self.her_threshold)
        anod_thresh = abs(self.her_threshold)

        her_onset: Optional[float] = None
        for k in range(left_start_idx, -1, -1):
            if j[k] <= cath_thresh:
                if k + 1 < len(v) and j[k + 1] > cath_thresh:
                    denom = float(j[k] - j[k + 1])
                    frac = (cath_thresh - float(j[k + 1])) / denom if denom != 0.0 else 0.0
                    her_onset = float(v[k + 1] + frac * (v[k] - v[k + 1]))
                else:
                    her_onset = float(v[k])
                break

        anodic_limit_v: Optional[float] = None
        for k in range(right_start_idx, len(v)):
            if j[k] >= anod_thresh:
                if k - 1 >= 0 and j[k - 1] < anod_thresh:
                    denom = float(j[k] - j[k - 1])
                    frac = (anod_thresh - float(j[k - 1])) / denom if denom != 0.0 else 0.0
                    anodic_limit_v = float(v[k - 1] + frac * (v[k] - v[k - 1]))
                else:
                    anodic_limit_v = float(v[k])
                break

        # 3. Electrochemical Stability Window strictly requires BOTH valid threshold crossings
        esw_v: Optional[float] = None
        if her_onset is not None and anodic_limit_v is not None and anodic_limit_v > her_onset:
            esw_v = round(float(anodic_limit_v - her_onset), 3)

        # 4. Validated Tafel slope analysis (30 mV to 200 mV away from E_corr; never fabricate defaults)
        cath_mask = (v < ecorr - 0.03) & (v > ecorr - 0.20) & (j < -1e-9)
        anod_mask = (v > ecorr + 0.03) & (v < ecorr + 0.20) & (j > 1e-9)

        beta_c, slope_c, inter_c = _fit_tafel_branch(v[cath_mask], j[cath_mask], expected_sign=-1)
        beta_a, slope_a, inter_a = _fit_tafel_branch(v[anod_mask], j[anod_mask], expected_sign=+1)

        j_corr: Optional[float] = None
        if (
            beta_c is not None
            and beta_a is not None
            and slope_c is not None
            and slope_a is not None
            and inter_c is not None
            and inter_a is not None
            and slope_c != slope_a
        ):
            v_corr = (inter_a - inter_c) / (slope_c - slope_a)
            if math.isfinite(v_corr) and abs(v_corr - ecorr) <= 0.25:
                log_jc = slope_a * v_corr + inter_a
            else:
                log_jc = 0.5 * ((slope_a * ecorr + inter_a) + (slope_c * ecorr + inter_c))
            if math.isfinite(log_jc) and -12.0 <= log_jc <= 3.0:
                j_corr = float(10.0 ** log_jc)
        elif beta_c is not None and slope_c is not None and inter_c is not None:
            log_jc = slope_c * ecorr + inter_c
            if math.isfinite(log_jc) and -12.0 <= log_jc <= 3.0:
                j_corr = float(10.0 ** log_jc)
        elif beta_a is not None and slope_a is not None and inter_a is not None:
            log_jc = slope_a * ecorr + inter_a
            if math.isfinite(log_jc) and -12.0 <= log_jc <= 3.0:
                j_corr = float(10.0 ** log_jc)
        elif has_zero_crossing:
            # No linear Tafel branch available
            j_corr = None

        return LSVAnalysis(
            her_onset_potential_v=round(her_onset, 3) if her_onset is not None else None,
            her_current_density_threshold_ma_cm2=self.her_threshold,
            corrosion_potential_ecorr_v=round(ecorr, 3),
            corrosion_current_jcorr_ma_cm2=(
                round(j_corr, 6) if j_corr is not None and math.isfinite(j_corr) else None
            ),
            tafel_slope_cathodic_mv_per_dec=round(beta_c, 1) if beta_c is not None else None,
            tafel_slope_anodic_mv_per_dec=round(beta_a, 1) if beta_a is not None else None,
            electrochemical_stability_window_v=esw_v,
        )
