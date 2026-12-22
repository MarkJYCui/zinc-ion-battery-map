"""
Cyclic Voltammetry (CV) Plating/Stripping Reversibility Engine.
Extracts:
1. Anodic peak potential (E_pa) and cathodic peak potential (E_pc) on separated sweeps.
2. Peak potential separation ΔE_p (mV) and peak current ratio (I_pa / |I_pc|).
3. Zinc plating and stripping onset potentials.
4. Zinc nucleation overpotential (NOP) from the reverse-scan crossover loop (E_co).
"""

from typing import List, Optional, Tuple
import numpy as np

from models import NormalizedElectrochemicalData, CVAnalysis


def _split_cv_sweeps(v: np.ndarray) -> List[Tuple[int, int, int]]:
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

    # Determine initial sweep direction once potential moves by >= hyst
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
                ext_val = vk
                ext_idx = k
            elif ext_val - vk >= hyst:
                sweeps.append((1, seg_start, ext_idx))
                seg_start = ext_idx
                direction = -1
                ext_idx = k
                ext_val = vk
        else:
            if vk <= ext_val:
                ext_val = vk
                ext_idx = k
            elif vk - ext_val >= hyst:
                sweeps.append((-1, seg_start, ext_idx))
                seg_start = ext_idx
                direction = 1
                ext_idx = k
                ext_val = vk

    if n - 1 > seg_start:
        sweeps.append((direction, seg_start, n - 1))

    return sweeps


def _first_threshold_crossing(
    v_seg: np.ndarray,
    i_seg: np.ndarray,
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

        # If cycle_number cleanly identifies multiple cycles, isolate the last complete cycle
        if data.cycle_number is not None and len(data.cycle_number) == len(v_raw):
            cyc_arr = np.asarray(data.cycle_number, dtype=int)[fin]
            unique_cycs = sorted(int(c) for c in set(cyc_arr.tolist()) if int(c) >= 0)
            if len(unique_cycs) > 1:
                selected_mask = None
                for c in reversed(unique_cycs):
                    m = cyc_arr == c
                    if int(np.sum(m)) >= 5 and len(_split_cv_sweeps(v[m])) >= 2:
                        selected_mask = m
                        break
                if selected_mask is not None:
                    v = v[selected_mask]
                    i = i[selected_mask]

        # Split into monotonic forward / reverse sweeps and pair into complete cycles
        sweeps = _split_cv_sweeps(v)
        cath_sweep: Optional[Tuple[int, int]] = None
        anod_sweep: Optional[Tuple[int, int]] = None

        paired_cycles: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        idx = 0
        while idx < len(sweeps) - 1:
            d1, s1, e1 = sweeps[idx]
            d2, s2, e2 = sweeps[idx + 1]
            if d1 != d2:
                if d1 == -1:
                    paired_cycles.append(((s1, e1), (s2, e2)))
                else:
                    paired_cycles.append(((s2, e2), (s1, e1)))
                idx += 2
            else:
                idx += 1

        if paired_cycles:
            # Select the last complete paired cycle
            cath_sweep, anod_sweep = paired_cycles[-1]
            cyc_start = min(cath_sweep[0], anod_sweep[0])
            cyc_end = max(cath_sweep[1], anod_sweep[1])
            v_cyc = v[cyc_start : cyc_end + 1]
            i_cyc = i[cyc_start : cyc_end + 1]
        else:
            v_cyc = v
            i_cyc = i
            for d, s, e in sweeps:
                if d == -1 and cath_sweep is None:
                    cath_sweep = (s, e)
                elif d == 1 and anod_sweep is None:
                    anod_sweep = (s, e)

        # 1. Anodic peak (E_pa, I_pa) — prefer anodic sweep, fallback to cycle anodic points
        v_anod = v[anod_sweep[0] : anod_sweep[1] + 1] if anod_sweep is not None else v_cyc
        i_anod = i[anod_sweep[0] : anod_sweep[1] + 1] if anod_sweep is not None else i_cyc

        epa: Optional[float] = None
        ipa: Optional[float] = None
        anod_pos = i_anod > 1e-9
        if np.any(anod_pos):
            sub_idx = int(np.argmax(i_anod[anod_pos]))
            epa = float(v_anod[anod_pos][sub_idx])
            ipa = float(i_anod[anod_pos][sub_idx])
        elif np.any(i_cyc > 1e-9):
            mask = i_cyc > 1e-9
            sub_idx = int(np.argmax(i_cyc[mask]))
            epa = float(v_cyc[mask][sub_idx])
            ipa = float(i_cyc[mask][sub_idx])
        else:
            max_idx = int(np.argmax(i_cyc))
            epa = float(v_cyc[max_idx])
            ipa = float(i_cyc[max_idx])

        # 2. Cathodic peak (E_pc, I_pc) — prefer cathodic sweep, fallback to cycle cathodic points
        v_cath = v[cath_sweep[0] : cath_sweep[1] + 1] if cath_sweep is not None else v_cyc
        i_cath = i[cath_sweep[0] : cath_sweep[1] + 1] if cath_sweep is not None else i_cyc

        epc: Optional[float] = None
        ipc: Optional[float] = None
        cath_neg = i_cath < -1e-9
        if np.any(cath_neg):
            sub_idx = int(np.argmin(i_cath[cath_neg]))
            epc = float(v_cath[cath_neg][sub_idx])
            ipc = float(i_cath[cath_neg][sub_idx])
        elif np.any(i_cyc < -1e-9):
            mask = i_cyc < -1e-9
            sub_idx = int(np.argmin(i_cyc[mask]))
            epc = float(v_cyc[mask][sub_idx])
            ipc = float(i_cyc[mask][sub_idx])
        else:
            min_idx = int(np.argmin(i_cyc))
            epc = float(v_cyc[min_idx])
            ipc = float(i_cyc[min_idx])

        has_anodic_peak = ipa is not None and ipa > 1e-9
        has_cathodic_peak = ipc is not None and ipc < -1e-9

        delta_ep_mv: Optional[float] = None
        if has_anodic_peak and has_cathodic_peak and epa is not None and epc is not None:
            delta_ep_mv = abs(epa - epc) * 1000.0

        # Never fabricate ratio = 1.0 when ipc == 0 (or non-cathodic)
        ratio: Optional[float] = None
        if has_anodic_peak and has_cathodic_peak and ipc is not None and abs(ipc) > 1e-9:
            ratio = abs(ipa / ipc)

        # 3. Plating onset on cathodic sweep (at 5% of peak cathodic current)
        plating_onset_v: Optional[float] = None
        if has_cathodic_peak and ipc is not None:
            plating_onset_v = _first_threshold_crossing(
                v_cath, i_cath, threshold=0.05 * ipc, below=True
            )
            if plating_onset_v is None:
                plating_onset_v = epc

        # 4. Stripping onset on anodic sweep (at 5% of peak anodic current)
        stripping_onset_v: Optional[float] = None
        if has_anodic_peak and ipa is not None:
            stripping_onset_v = _first_threshold_crossing(
                v_anod, i_anod, threshold=0.05 * ipa, below=False
            )
            if stripping_onset_v is None:
                stripping_onset_v = epa

        # 5. Zn nucleation overpotential from reverse-scan crossover loop (E_co)
        # On the reverse anodic sweep, Zn continues plating (i < 0) until equilibrium crossover E_co
        # where i crosses from cathodic (negative) to anodic (positive).
        crossover_v: Optional[float] = None
        has_reverse_crossover = False
        if anod_sweep is not None and len(i_anod) >= 2:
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
                    crossover_v = float(v_anod[k] + frac * (v_anod[k + 1] - v_anod[k]))
                    has_reverse_crossover = True
                    break

        nucleation_overpot_mv: Optional[float] = None
        if plating_onset_v is not None:
            if has_reverse_crossover and crossover_v is not None:
                nucleation_overpot_mv = max(0.0, (crossover_v - plating_onset_v) * 1000.0)
            elif stripping_onset_v is not None:
                # Non-crossover redox CV fallback (e.g. symmetric duck CV without reverse-scan loop)
                nucleation_overpot_mv = abs(stripping_onset_v - plating_onset_v) * 1000.0

        return CVAnalysis(
            anodic_peak_potential_epa_v=round(epa, 3) if epa is not None else None,
            cathodic_peak_potential_epc_v=round(epc, 3) if epc is not None else None,
            anodic_peak_current_ipa_ma=round(ipa, 3) if ipa is not None else None,
            cathodic_peak_current_ipc_ma=round(ipc, 3) if ipc is not None else None,
            peak_separation_delta_ep_mv=round(delta_ep_mv, 1) if delta_ep_mv is not None else None,
            current_ratio_ipa_ipc=round(ratio, 3) if ratio is not None else None,
            plating_onset_potential_v=(
                round(plating_onset_v, 3) if plating_onset_v is not None else None
            ),
            stripping_onset_potential_v=(
                round(stripping_onset_v, 3) if stripping_onset_v is not None else None
            ),
            nucleation_overpotential_mv=(
                round(nucleation_overpot_mv, 1) if nucleation_overpot_mv is not None else None
            ),
        )
