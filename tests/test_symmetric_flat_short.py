"""Synthetic electrochemical regression tests for dual-baseline flat-curve resistive short detection."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pytest

from analysis.processing.normalizer import ElectrochemicalNormalizer
from analysis.techniques.galvanostatic.symmetric import (
    SymmetricCellAnalyzer,
    _compute_half_cycle_shape_variation,
)
from models import CyclerRawData, ElectrodeGeometry, NormalizedElectrochemicalData


def _synthesize_symmetric_trace(
    etas_mv: Sequence[float],
    shapes: Sequence[float],
    *,
    n_pts: int = 40,
    dt_half_h: float = 1.0,
    currents_ma: Optional[Sequence[float]] = None,
    dc_offset_mv: float = 0.0,
    shape_mode: str = "both",
    leading_rest_h: float = 0.0,
    trailing_rest_h: float = 0.0,
    relay_glitch_last_neg: bool = False,
    trailing_half_eta_mv: Optional[float] = None,
    trailing_half_shape: float = 0.0,
    noise_rel: float = 0.002,
    seed: int = 7,
) -> NormalizedElectrochemicalData:
    """Build a synthetic Zn||Zn symmetric cell trace with controllable overpotential and waveform shape."""
    rng = np.random.default_rng(seed)
    t_parts: List[np.ndarray] = []
    v_parts: List[np.ndarray] = []
    i_parts: List[np.ndarray] = []
    t_cur = 0.0

    if leading_rest_h > 0.0:
        n_rest = max(4, int(leading_rest_h * 10))
        t_parts.append(np.linspace(0.0, leading_rest_h * 3600.0, n_rest, endpoint=False))
        v_parts.append(np.full(n_rest, dc_offset_mv / 1000.0))
        i_parts.append(np.zeros(n_rest))
        t_cur = leading_rest_h * 3600.0

    u = np.linspace(0.0, 1.0, n_pts, endpoint=False)

    def _make_half(pol: float, eta_mv: float, sh: float, cur_ma: float) -> None:
        nonlocal t_cur
        if shape_mode == "both":
            curve = 0.35 * sh * np.exp(-u / 0.08) + 0.85 * sh * (u**4)
        elif shape_mode == "nuc_only":
            curve = 1.2 * sh * np.exp(-u / 0.10)
        elif shape_mode == "diff_only":
            curve = 0.9 * sh * (u**2)
        else:
            raise ValueError(f"Unknown shape_mode={shape_mode!r}")
        noise = rng.normal(0.0, noise_rel * max(eta_mv, 1.0), size=n_pts) if noise_rel > 0.0 else 0.0
        v_seg = (dc_offset_mv + pol * (eta_mv * (1.0 + curve) + noise)) / 1000.0
        if relay_glitch_last_neg and pol < 0.0 and n_pts >= 8:
            # Emulate single-sample relay-switch drop logged at step termination
            v_seg[-1] = (dc_offset_mv + pol * (0.62 * eta_mv)) / 1000.0
        t_seg = t_cur + u * (dt_half_h * 3600.0)
        t_parts.append(t_seg)
        v_parts.append(v_seg)
        i_parts.append(np.full(n_pts, pol * cur_ma))
        t_cur += dt_half_h * 3600.0

    for k, (eta_mv, sh) in enumerate(zip(etas_mv, shapes)):
        cur_ma = float(currents_ma[k]) if currents_ma is not None else 2.5
        _make_half(+1.0, float(eta_mv), float(sh), cur_ma)
        _make_half(-1.0, float(eta_mv), float(sh), cur_ma)

    if trailing_half_eta_mv is not None:
        last_cur = float(currents_ma[-1]) if currents_ma is not None else 2.5
        _make_half(+1.0, float(trailing_half_eta_mv), float(trailing_half_shape), last_cur)

    if trailing_rest_h > 0.0:
        n_rest = max(4, int(trailing_rest_h * 10))
        t_parts.append(t_cur + np.linspace(0.0, trailing_rest_h * 3600.0, n_rest))
        v_parts.append(np.full(n_rest, dc_offset_mv / 1000.0))
        i_parts.append(np.zeros(n_rest))

    t_arr = np.concatenate(t_parts)
    v_arr = np.concatenate(v_parts)
    i_arr = np.concatenate(i_parts)
    area_cm2 = 1.13097
    dt = np.diff(t_arr, prepend=t_arr[0])
    cum_q = np.cumsum(np.abs(i_arr) * np.maximum(dt, 0.0) / 3600.0)
    return NormalizedElectrochemicalData(
        time_s=t_arr.tolist(),
        display_time=(t_arr / 3600.0).tolist(),
        time_unit="h",
        voltage_v=v_arr.tolist(),
        current_ma=i_arr.tolist(),
        current_density_ma_cm2=(i_arr / area_cm2).tolist(),
        capacity_mah=cum_q.tolist(),
        areal_capacity_mah_cm2=(cum_q / area_cm2).tolist(),
        metadata={"area_cm2": area_cm2},
    )


def test_moderate_drop_flat_ohmic_short_with_transition_cycle_around_50h() -> None:
    """
    Mirror the ~50 h partial resistive short physics:
    25 healthy 2 h cycles (~50-55 mV with nucleation peak + concentration-polarization arch
    and a single-sample step-end relay glitch on negative half-cycles), 1 turbulent bridge-
    formation transition cycle (~35 mV sliding/settling), then 7 flat ohmic square-wave cycles.
    """
    n_pts = 60
    u = np.linspace(0.0, 1.0, n_pts, endpoint=False)
    rng = np.random.default_rng(11)

    # 25 healthy cycles gently settling from 56 -> 50.5 mV (50.0 h active)
    healthy_etas = [56.5] + np.linspace(54.5, 50.5, 24).tolist()
    healthy_shapes = [0.55] * 25
    base = _synthesize_symmetric_trace(
        healthy_etas,
        healthy_shapes,
        n_pts=n_pts,
        dt_half_h=1.0,
        relay_glitch_last_neg=True,
        seed=11,
    )
    t_list = [np.asarray(base.time_s, dtype=float)]
    v_list = [np.asarray(base.voltage_v, dtype=float)]
    i_list = [np.asarray(base.current_ma, dtype=float)]
    t_cur = 50.0 * 3600.0

    # Cycle 26 (50-52 h): transition cycle (H1 slides downward 40 -> 29 mV; H2 settles 29 -> 35 mV)
    v_c26_h1 = (np.linspace(40.0, 29.0, n_pts) + rng.normal(0.0, 0.12, n_pts)) / 1000.0
    v_c26_h2 = -(np.concatenate([np.linspace(29.0, 34.5, 12), np.linspace(34.5, 35.5, n_pts - 12)])) / 1000.0
    v_c26_h2[-1] = -0.022  # relay-switch glitch
    for pol, v_seg in ((+1.0, v_c26_h1), (-1.0, v_c26_h2)):
        t_list.append(t_cur + u * 3600.0)
        v_list.append(v_seg)
        i_list.append(np.full(n_pts, pol * 2.5))
        t_cur += 3600.0

    # Cycles 27-33 (52-66 h): flat ohmic square wave at ~34 mV (~35-38% drop, well under 60%)
    for _ in range(7):
        for pol in (+1.0, -1.0):
            v_seg = pol * (34.0 + rng.normal(0.0, 0.08, n_pts)) / 1000.0
            if pol < 0.0:
                v_seg[-1] = -0.021  # single-sample relay glitch must not mask flatness
            t_list.append(t_cur + u * 3600.0)
            v_list.append(v_seg)
            i_list.append(np.full(n_pts, pol * 2.5))
            t_cur += 3600.0

    t_arr = np.concatenate(t_list)
    v_arr = np.concatenate(v_list)
    i_arr = np.concatenate(i_list)
    area_cm2 = 1.13097
    dt = np.diff(t_arr, prepend=t_arr[0])
    cum_q = np.cumsum(np.abs(i_arr) * np.maximum(dt, 0.0) / 3600.0)
    data = NormalizedElectrochemicalData(
        time_s=t_arr.tolist(),
        display_time=(t_arr / 3600.0).tolist(),
        time_unit="h",
        voltage_v=v_arr.tolist(),
        current_ma=i_arr.tolist(),
        current_density_ma_cm2=(i_arr / area_cm2).tolist(),
        capacity_mah=cum_q.tolist(),
        areal_capacity_mah_cm2=(cum_q / area_cm2).tolist(),
        metadata={"area_cm2": area_cm2},
    )

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "dendritic_short"
    assert res.short_circuit_detected is True
    assert res.soft_short_detected is False
    assert res.failure_cycle == 26
    assert res.failure_time_hours == pytest.approx(50.0, abs=0.25)
    assert res.active_cycling_metrics.active_cycles == 25
    assert res.active_cycling_metrics.active_lifespan_hours == pytest.approx(50.0, abs=0.25)
    assert res.active_cycling_metrics.mean_overpotential_mv is not None
    assert res.active_cycling_metrics.mean_overpotential_mv > 48.0
    assert "Resistive/Partial Short" in res.total_test_summary.diagnostic_message
    assert "flat ohmic square-wave" in res.total_test_summary.diagnostic_message


def test_gradual_ramp_down_resistive_short_caught_by_frozen_baseline() -> None:
    """Gradual multi-cycle transition must not wash out the dual baseline reference."""
    etas = [58.0, 55.0, 55.0, 55.0, 54.5, 51.0, 48.0, 45.0, 42.0, 39.0, 36.0, 35.0, 35.0, 35.0]
    shapes = [0.45, 0.40, 0.40, 0.40, 0.38, 0.32, 0.25, 0.18, 0.10, 0.04, 0.01, 0.01, 0.01, 0.01]
    data = _synthesize_symmetric_trace(etas, shapes)

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "dendritic_short"
    assert res.short_circuit_detected is True
    assert res.failure_cycle is not None
    assert 8 <= res.failure_cycle <= 11
    assert "flat ohmic square-wave" in res.total_test_summary.diagnostic_message


def test_upward_aging_then_moderate_flat_short_caught_by_local_baseline() -> None:
    """When polarization rises above the frozen baseline before shorting, the local baseline catches it."""
    etas = [35.0, 35.0, 35.0, 35.0, 42.0, 50.0, 58.0, 65.0, 70.0, 70.0, 45.0, 45.0, 45.0]
    shapes = [0.35] * 10 + [0.01] * 3
    data = _synthesize_symmetric_trace(etas, shapes)

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "dendritic_short"
    assert res.short_circuit_detected is True
    assert res.failure_cycle == 11
    assert res.failure_time_hours == pytest.approx(20.0, abs=0.2)


@pytest.mark.parametrize("shape_mode", ["nuc_only", "diff_only"])
def test_single_curvature_healthy_profiles_detect_flat_ohmic_short(shape_mode: str) -> None:
    """Both nucleation-spike-only and diffusion-ramp-only healthy baselines trigger when flattening."""
    etas = [55.0] * 5 + [36.0] * 4
    shapes = [0.35] * 5 + [0.01] * 4
    data = _synthesize_symmetric_trace(etas, shapes, shape_mode=shape_mode)

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "dendritic_short"
    assert res.short_circuit_detected is True
    assert res.failure_cycle == 6


def test_dc_offset_flat_resistive_short() -> None:
    """Non-zero DC offset is removed prior to amplitude and self-normalized flatness scoring."""
    etas = [50.0] * 5 + [32.0] * 4
    shapes = [0.35] * 5 + [0.01] * 4
    data = _synthesize_symmetric_trace(etas, shapes, dc_offset_mv=20.0)

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "dendritic_short"
    assert res.short_circuit_detected is True
    assert res.failure_cycle == 6


def test_standalone_60pct_abrupt_drop_on_flat_baseline() -> None:
    """Standalone >= 60% drop still triggers even when the healthy baseline itself is flat."""
    etas = [50.0] * 5 + [18.0] * 4
    shapes = [0.0] * 9
    data = _synthesize_symmetric_trace(etas, shapes)

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "dendritic_short"
    assert res.short_circuit_detected is True
    assert res.failure_cycle == 6
    assert "Overpotential collapsed" in res.total_test_summary.diagnostic_message


def test_stepped_60pct_drop_on_flat_baseline_caught_by_frozen_baseline() -> None:
    """A two-step drop (50 -> 35 -> 18 mV) still triggers >= 60% collapse via the frozen baseline."""
    etas = [50.0] * 5 + [35.0] * 3 + [18.0] * 3
    shapes = [0.0] * 11
    data = _synthesize_symmetric_trace(etas, shapes)

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "dendritic_short"
    assert res.short_circuit_detected is True
    assert res.failure_cycle == 9
    assert "Overpotential collapsed" in res.total_test_summary.diagnostic_message


def test_benign_steep_sei_conditioning_no_false_positive() -> None:
    """Steep early SEI/surface conditioning with healthy curved waveforms must stay healthy."""
    etas = [100.0, 82.0, 70.0, 62.0, 56.0, 52.0, 49.0, 47.0, 46.0, 45.0, 45.0, 45.0, 45.0, 45.0, 45.0]
    shapes = [0.50, 0.42, 0.38, 0.35, 0.32, 0.30, 0.28, 0.28, 0.28, 0.28, 0.28, 0.28, 0.28, 0.28, 0.28]
    data = _synthesize_symmetric_trace(etas, shapes)

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "none"
    assert res.short_circuit_detected is False
    assert res.soft_short_detected is False
    assert res.failure_cycle is None


def test_benign_slow_sei_conditioning_and_moderate_curvature_softening_no_false_positive() -> None:
    """Gradual overpotential decrease with moderate nucleation softening (still curved) must stay healthy."""
    etas = [75.0, 70.0, 66.0, 62.0, 58.0, 54.0, 50.0, 47.0, 45.0, 44.0, 43.0, 42.0, 42.0, 42.0, 42.0]
    shapes = [0.40, 0.35, 0.32, 0.28, 0.25, 0.22, 0.20, 0.18, 0.17, 0.16, 0.16, 0.16, 0.16, 0.16, 0.16]
    data = _synthesize_symmetric_trace(etas, shapes)

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "none"
    assert res.short_circuit_detected is False
    assert res.failure_cycle is None


def test_benign_sei_conditioning_followed_by_later_flat_short() -> None:
    """Frozen post-conditioning baseline waits until SEI settles, then catches a later flat short."""
    etas = [100.0, 82.0, 70.0, 62.0, 56.0, 52.0, 49.0, 47.0, 46.0, 45.0, 45.0, 45.0, 45.0, 45.0, 45.0] + [30.0] * 4
    shapes = [0.50, 0.42, 0.38, 0.35, 0.32, 0.30, 0.28] + [0.28] * 8 + [0.01] * 4
    data = _synthesize_symmetric_trace(etas, shapes)

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "dendritic_short"
    assert res.short_circuit_detected is True
    assert res.failure_cycle == 16
    assert res.failure_time_hours == pytest.approx(30.0, abs=0.2)


def test_flat_synthetic_baseline_moderate_drop_does_not_false_trigger() -> None:
    """A flat baseline with no normal curvature cannot trigger the flat-short rule on a 30% drop."""
    etas = [50.0] * 5 + [35.0] * 5
    shapes = [0.0] * 10
    data = _synthesize_symmetric_trace(etas, shapes)

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "none"
    assert res.short_circuit_detected is False


def test_hard_dendrite_short_below_5mv_unchanged() -> None:
    """Classic hard short (< 5 mV) retains standard hard-short diagnosis and onset."""
    etas = [50.0] * 4 + [2.0] * 3
    shapes = [0.35] * 4 + [0.0] * 3
    data = _synthesize_symmetric_trace(etas, shapes, noise_rel=0.0)

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "dendritic_short"
    assert res.short_circuit_detected is True
    assert res.failure_cycle == 5
    assert "Potential < 5.0 mV" in res.total_test_summary.diagnostic_message


def test_passivation_cutoff_1v_unchanged() -> None:
    """Classic passivation (>= 1.0 V) retains standard polarization cutoff diagnosis."""
    etas = [50.0, 55.0, 70.0, 120.0, 1100.0]
    shapes = [0.35] * 5
    data = _synthesize_symmetric_trace(etas, shapes, noise_rel=0.0)

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "polarization_cut_off"
    assert res.short_circuit_detected is False
    assert res.failure_cycle == 5
    assert "Potential >= 1.0 V" in res.total_test_summary.diagnostic_message


def test_soft_short_oscillations_not_misclassified_as_flat_short() -> None:
    """High-frequency micro-oscillations at depressed overpotential trigger soft_short, not flat short."""
    base = _synthesize_symmetric_trace([55.0] * 5, [0.35] * 5, n_pts=40, seed=19)
    t_list = [np.asarray(base.time_s, dtype=float)]
    v_list = [np.asarray(base.voltage_v, dtype=float)]
    i_list = [np.asarray(base.current_ma, dtype=float)]
    t_cur = 10.0 * 3600.0
    u = np.linspace(0.0, 1.0, 40, endpoint=False)
    osc = np.where(np.arange(40) % 2 == 0, 12.0, -12.0)

    for _ in range(3):
        for pol in (+1.0, -1.0):
            t_list.append(t_cur + u * 3600.0)
            v_list.append((pol * 38.0 + osc) / 1000.0)
            i_list.append(np.full(40, pol * 2.5))
            t_cur += 3600.0

    t_arr = np.concatenate(t_list)
    v_arr = np.concatenate(v_list)
    i_arr = np.concatenate(i_list)
    area_cm2 = 1.13097
    data = NormalizedElectrochemicalData(
        time_s=t_arr.tolist(),
        display_time=(t_arr / 3600.0).tolist(),
        time_unit="h",
        voltage_v=v_arr.tolist(),
        current_ma=i_arr.tolist(),
        current_density_ma_cm2=(i_arr / area_cm2).tolist(),
        capacity_mah=[0.0] * len(t_arr),
        areal_capacity_mah_cm2=[0.0] * len(t_arr),
        metadata={"area_cm2": area_cm2},
    )

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "soft_short"
    assert res.soft_short_detected is True
    assert res.short_circuit_detected is False
    assert res.failure_cycle == 6


def test_rate_capability_step_down_resets_baselines_no_false_positive() -> None:
    """Dropping applied current density resets both rolling and frozen baselines cleanly."""
    etas = [55.0] * 5 + [27.0] * 5
    shapes = [0.40] * 5 + [0.02] * 5
    currents = [2.5] * 5 + [1.25] * 5
    data = _synthesize_symmetric_trace(etas, shapes, currents_ma=currents)

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "none"
    assert res.short_circuit_detected is False


def test_short_run_before_frozen_baseline_locks_still_detects_flat_short() -> None:
    """A short 6-cycle trace catches flat ohmic short at Cycle 4 using the local baseline."""
    etas = [55.0, 55.0, 55.0, 35.0, 35.0, 35.0]
    shapes = [0.35, 0.35, 0.35, 0.01, 0.01, 0.01]
    data = _synthesize_symmetric_trace(etas, shapes)

    res = SymmetricCellAnalyzer().analyze(data)
    assert res.failure_mode == "dendritic_short"
    assert res.short_circuit_detected is True
    assert res.failure_cycle == 4


def test_isolated_single_flat_half_cycle_does_not_trigger() -> None:
    """One isolated depressed flat half-cycle followed by recovery must not trigger failure."""
    data = _synthesize_symmetric_trace([55.0] * 8, [0.35] * 8, n_pts=40, seed=23)
    v_arr = np.asarray(data.voltage_v, dtype=float)
    # Overwrite only Cycle 6 H1 (half-cycle index 10 -> samples 400..440) with a flat 35 mV wave
    v_arr[400:440] = 0.035
    patched = data.model_copy(update={"voltage_v": v_arr.tolist()})

    res = SymmetricCellAnalyzer().analyze(patched)
    assert res.failure_mode == "none"
    assert res.short_circuit_detected is False


def test_trailing_unpaired_half_cycle_completes_flat_short() -> None:
    """Flat short starting on the final half-cycle of the last full cycle locks on the trailing half-cycle."""
    data = _synthesize_symmetric_trace(
        [55.0] * 6,
        [0.35] * 6,
        n_pts=40,
        trailing_half_eta_mv=35.0,
        trailing_half_shape=0.01,
    )
    v_arr = np.asarray(data.voltage_v, dtype=float)
    # Make Cycle 6 H2 (samples 440..480) the first flat depressed half-cycle; trailing H1 (480..520) is second
    v_arr[440:480] = -0.035
    patched = data.model_copy(update={"voltage_v": v_arr.tolist()})

    res = SymmetricCellAnalyzer().analyze(patched)
    assert res.failure_mode == "dendritic_short"
    assert res.short_circuit_detected is True
    assert res.failure_cycle == 6


def test_rest_periods_and_rest_trimming_preserve_active_lifespan() -> None:
    """Leading and trailing OCV rest do not distort flat-short detection or active lifespan."""
    etas = [55.0] * 5 + [35.0] * 4
    shapes = [0.35] * 5 + [0.01] * 4
    untrimmed = _synthesize_symmetric_trace(
        etas, shapes, leading_rest_h=2.0, trailing_rest_h=3.0, n_pts=40
    )

    res_untrimmed = SymmetricCellAnalyzer().analyze(untrimmed)
    assert res_untrimmed.failure_mode == "dendritic_short"
    assert res_untrimmed.failure_cycle == 6
    assert res_untrimmed.failure_time_hours == pytest.approx(12.0, abs=0.2)
    assert res_untrimmed.active_cycling_metrics.active_lifespan_hours == pytest.approx(10.0, abs=0.2)

    raw = CyclerRawData(
        time_s=untrimmed.time_s,
        voltage_v=untrimmed.voltage_v,
        current_ma=untrimmed.current_ma,
    )
    trimmed = ElectrochemicalNormalizer(geometry=ElectrodeGeometry(area_cm2=1.13097)).process(
        raw, auto_trim_rest=True, compute_dq_dv=False
    )
    res_trimmed = SymmetricCellAnalyzer().analyze(trimmed)
    assert res_trimmed.failure_mode == "dendritic_short"
    assert res_trimmed.failure_cycle == 6
    assert res_trimmed.failure_time_hours == pytest.approx(10.0, abs=0.2)
    assert res_trimmed.active_cycling_metrics.active_lifespan_hours == pytest.approx(10.0, abs=0.2)


def test_coarse_sampling_below_min_shape_samples_stays_safe() -> None:
    """Half-cycles with < 8 samples return None for shape variation and never crash."""
    v_short = np.array([0.05, 0.055, 0.05, 0.05, 0.052, 0.05])
    assert _compute_half_cycle_shape_variation(v_short, 0, len(v_short)) is None

    etas = [55.0] * 5 + [35.0] * 4
    shapes = [0.35] * 5 + [0.01] * 4
    coarse = _synthesize_symmetric_trace(etas, shapes, n_pts=6)
    res = SymmetricCellAnalyzer().analyze(coarse)
    assert res.failure_mode == "none"
    assert res.total_cycles == 9
