"""
Cyclic Voltammetry (CV) Plating/Stripping Reversibility Engine.
Extracts:
1. Anodic peak potential (E_pa) and cathodic peak potential (E_pc) on separated sweeps.
2. Peak potential separation ΔE_p (mV) and peak current ratio (I_pa / |I_pc|).
3. Zinc plating and stripping onset potentials.
4. Zinc nucleation overpotential (NOP) from the reverse-scan crossover loop (E_co).
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from models import CVAnalysis, NormalizedElectrochemicalData


def _split_cv_sweeps(v: np.ndarray[Any, Any]) -> List[Tuple[int, int, int]]:
    """
    Split a CV potential trace into monotonic forward/reverse sweeps:
    returns list of (direction, start_idx, end_idx_inclusive) where +1 = anodic, -1 = cathodic.
    """
    n = len(v)
    if n < 2:
        return []

    v_span = float(np.ptp(v))
    if v_span < 1e-6:
        return []

    hyst = max(0.02 * v_span, 1e-4)

    direction = 0
    for k in range(1, n):
        diff = float(v[k] - v[0])
        if abs(diff) >= hyst:
            direction = 1 if diff > 0.0 else -1
            break
    if direction == 0:
        direction = 1 if v[-1] >= v[0] else -1

    sweeps: List[Tuple[int, int, int]] = []
    seg_start = 0
    ext_idx = 0
    ext_val = float(v[0])

    for k in range(1, n):
        vk = float(v[k])
        if direction == 1:
            if vk >= ext_val:
                ext_val, ext_idx = vk, k
            elif ext_val - vk >= hyst:
                sweeps.append((1, seg_start, ext_idx))
                seg_start, direction, ext_idx, ext_val = ext_idx, -1, k, vk
        else:
            if vk <= ext_val:
                ext_val, ext_idx = vk, k
            elif vk - ext_val >= hyst:
                sweeps.append((-1, seg_start, ext_idx))
                seg_start, direction, ext_idx, ext_val = ext_idx, 1, k, vk

    if n - 1 > seg_start:
        sweeps.append((direction, seg_start, n - 1))

    return sweeps


def _first_threshold_crossing(
    v_seg: np.ndarray[Any, Any],
    i_seg: np.ndarray[Any, Any],
    threshold: float,
    below: bool,
) -> Optional[float]:
    """Walk sequentially along a sweep and linearly interpolate the first threshold crossing."""
    for k in range(len(i_seg)):
        hit = (i_seg[k] <= threshold) if below else (i_seg[k] >= threshold)
        if hit:
            if k > 0:
                i0, i1 = float(i_seg[k - 1]), float(i_seg[k])
                prev_not_hit = (i0 > threshold) if below else (i0 < threshold)
                if prev_not_hit and i1 != i0:
                    frac = (threshold - i0) / (i1 - i0)
                    return float(v_seg[k - 1] + frac * (v_seg[k] - v_seg[k - 1]))
            return float(v_seg[k])
    return None


def _isolate_last_complete_cycle(
    v: np.ndarray[Any, Any],
    i: np.ndarray[Any, Any],
    cycle_number: Optional[List[int]],
    fin_mask: np.ndarray[Any, Any],
    raw_len: int,
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """When cycle_number labels multiple cycles, select the last cycle with >= 2 sweeps."""
    if cycle_number is None or len(cycle_number) != raw_len:
        return v, i
    cyc_arr = np.asarray(cycle_number, dtype=int)[fin_mask]
    unique_cycs = sorted(int(c) for c in set(cyc_arr.tolist()) if int(c) >= 0)
    if len(unique_cycs) <= 1:
        return v, i
    for c in reversed(unique_cycs):
        m = cyc_arr == c
        if int(np.sum(m)) >= 5 and len(_split_cv_sweeps(v[m])) >= 2:
            return v[m], i[m]
    return v, i


def _select_cycle_sweeps(
    v: np.ndarray[Any, Any],
    i: np.ndarray[Any, Any],
) -> Tuple[
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    Optional[Tuple[int, int]],
    Optional[Tuple[int, int]],
]:
    """Pair monotonic sweeps into complete cycles and return `(v_cyc, i_cyc, cath_sweep, anod_sweep)`."""
    sweeps = _split_cv_sweeps(v)
    paired_cycles: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    idx = 0
    while idx < len(sweeps) - 1:
        d1, s1, e1 = sweeps[idx]
        d2, s2, e2 = sweeps[idx + 1]
        if d1 != d2:
            paired_cycles.append(((s1, e1), (s2, e2)) if d1 == -1 else ((s2, e2), (s1, e1)))
            idx += 2
        else:
            idx += 1

    if paired_cycles:
        cath_sweep, anod_sweep = paired_cycles[-1]
        cyc_start = min(cath_sweep[0], anod_sweep[0])
        cyc_end = max(cath_sweep[1], anod_sweep[1])
        return v[cyc_start : cyc_end + 1], i[cyc_start : cyc_end + 1], cath_sweep, anod_sweep

    cath_sweep_single: Optional[Tuple[int, int]] = None
    anod_sweep_single: Optional[Tuple[int, int]] = None
    for d, s, e in sweeps:
        if d == -1 and cath_sweep_single is None:
            cath_sweep_single = (s, e)
        elif d == 1 and anod_sweep_single is None:
            anod_sweep_single = (s, e)
    return v, i, cath_sweep_single, anod_sweep_single


def _find_directional_peak(
    v_sweep: np.ndarray[Any, Any],
    i_sweep: np.ndarray[Any, Any],
    v_cyc: np.ndarray[Any, Any],
    i_cyc: np.ndarray[Any, Any],
    *,
    anodic: bool,
) -> Tuple[float, float]:
    """Find anodic (`anodic=True`) or cathodic (`anodic=False`) peak `(E_p, I_p)` with cycle fallback."""
    sweep_mask = (i_sweep > 1e-9) if anodic else (i_sweep < -1e-9)
    if np.any(sweep_mask):
        sub_idx = int(np.argmax(i_sweep[sweep_mask]) if anodic else np.argmin(i_sweep[sweep_mask]))
        return float(v_sweep[sweep_mask][sub_idx]), float(i_sweep[sweep_mask][sub_idx])

    cyc_mask = (i_cyc > 1e-9) if anodic else (i_cyc < -1e-9)
    if np.any(cyc_mask):
        sub_idx = int(np.argmax(i_cyc[cyc_mask]) if anodic else np.argmin(i_cyc[cyc_mask]))
        return float(v_cyc[cyc_mask][sub_idx]), float(i_cyc[cyc_mask][sub_idx])

    ext_idx = int(np.argmax(i_cyc) if anodic else np.argmin(i_cyc))
    return float(v_cyc[ext_idx]), float(i_cyc[ext_idx])


def _find_reverse_crossover_v(
    v_anod: np.ndarray[Any, Any],
    i_anod: np.ndarray[Any, Any],
) -> Optional[float]:
    """Locate equilibrium crossover E_co where reverse anodic sweep transitions from cathodic to anodic."""
    if len(i_anod) < 2:
        return None
    seen_cathodic = False
    for k in range(len(i_anod) - 1):
        if i_anod[k] < -1e-6:
            seen_cathodic = True
        if seen_cathodic and (
            (i_anod[k] <= 0.0 and i_anod[k + 1] > 0.0)
            or (i_anod[k] < 0.0 and i_anod[k + 1] >= 0.0)
        ):
            denom = float(i_anod[k + 1] - i_anod[k])
            frac = (0.0 - float(i_anod[k])) / denom if denom != 0.0 else 0.0
            return float(v_anod[k] + frac * (v_anod[k + 1] - v_anod[k]))
    return None


class CVAnalyzer:
    """Analyzes cyclic voltammograms for zinc deposition/dissolution reversibility."""

    def analyze(self, data: NormalizedElectrochemicalData) -> CVAnalysis:
        v_raw = np.asarray(data.voltage_v, dtype=float)
        i_raw = np.asarray(data.current_ma, dtype=float)
        if len(v_raw) != len(i_raw):
            return CVAnalysis()

        fin = np.isfinite(v_raw) & np.isfinite(i_raw)
        v = v_raw[fin]
        i = i_raw[fin]
        if len(v) < 5:
            return CVAnalysis()

        v, i = _isolate_last_complete_cycle(v, i, data.cycle_number, fin, len(v_raw))
        v_cyc, i_cyc, cath_sweep, anod_sweep = _select_cycle_sweeps(v, i)

        v_anod = v[anod_sweep[0] : anod_sweep[1] + 1] if anod_sweep is not None else v_cyc
        i_anod = i[anod_sweep[0] : anod_sweep[1] + 1] if anod_sweep is not None else i_cyc
        v_cath = v[cath_sweep[0] : cath_sweep[1] + 1] if cath_sweep is not None else v_cyc
        i_cath = i[cath_sweep[0] : cath_sweep[1] + 1] if cath_sweep is not None else i_cyc

        epa, ipa = _find_directional_peak(v_anod, i_anod, v_cyc, i_cyc, anodic=True)
        epc, ipc = _find_directional_peak(v_cath, i_cath, v_cyc, i_cyc, anodic=False)

        has_anodic_peak = ipa > 1e-9
        has_cathodic_peak = ipc < -1e-9

        delta_ep_mv = abs(epa - epc) * 1000.0 if (has_anodic_peak and has_cathodic_peak) else None
        ratio = (
            abs(ipa / ipc)
            if (has_anodic_peak and has_cathodic_peak and abs(ipc) > 1e-9)
            else None
        )

        plating_onset_v: Optional[float] = None
        if has_cathodic_peak:
            plating_onset_v = _first_threshold_crossing(v_cath, i_cath, threshold=0.05 * ipc, below=True)
            if plating_onset_v is None:
                plating_onset_v = epc

        stripping_onset_v: Optional[float] = None
        if has_anodic_peak:
            stripping_onset_v = _first_threshold_crossing(v_anod, i_anod, threshold=0.05 * ipa, below=False)
            if stripping_onset_v is None:
                stripping_onset_v = epa

        crossover_v = _find_reverse_crossover_v(v_anod, i_anod) if anod_sweep is not None else None
        nucleation_overpot_mv: Optional[float] = None
        if plating_onset_v is not None:
            if crossover_v is not None:
                nucleation_overpot_mv = max(0.0, (crossover_v - plating_onset_v) * 1000.0)
            elif stripping_onset_v is not None:
                nucleation_overpot_mv = abs(stripping_onset_v - plating_onset_v) * 1000.0

        return CVAnalysis(
            anodic_peak_potential_epa_v=round(epa, 3),
            cathodic_peak_potential_epc_v=round(epc, 3),
            anodic_peak_current_ipa_ma=round(ipa, 3),
            cathodic_peak_current_ipc_ma=round(ipc, 3),
            peak_separation_delta_ep_mv=round(delta_ep_mv, 1) if delta_ep_mv is not None else None,
            current_ratio_ipa_ipc=round(ratio, 3) if ratio is not None else None,
            plating_onset_potential_v=round(plating_onset_v, 3) if plating_onset_v is not None else None,
            stripping_onset_potential_v=round(stripping_onset_v, 3) if stripping_onset_v is not None else None,
            nucleation_overpotential_mv=(
                round(nucleation_overpot_mv, 1) if nucleation_overpot_mv is not None else None
            ),
        )


__all__ = ["CVAnalyzer"]
