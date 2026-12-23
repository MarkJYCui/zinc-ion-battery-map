"""
Stationary, Deterministic 2D Physics-Inspired Synthetic Electrochemical Oracle (Fixes A1-01).

Evaluates aqueous Zn||Zn symmetric cell performance purely as a stationary function of
physical formulation coordinates `(additive_conc_mM, salt_conc_M[, temperature_C])` —
completely independent of `iteration_round`, `sample_id`, `vial_id`, or batch ordering.

Physics encoded:
1. Coupled additive–salt solvation ridge for active lifespan (higher salt ionic strength
   shifts optimal additive demand along a tilted 2D ridge, defeating 1D additive-only search).
2. Rising interfacial impedance overpotential with additive adsorption + U-shaped salt
   conductivity/viscosity curve, creating a genuine non-trivial 2D Pareto frontier between
   ultra-long lifespan and ultra-low overpotential.
3. Realistic failure cliffs & survivor regimes:
   - Cycle-1 instant dendritic short (`dendritic_short`, `is_viable=False`, `mean_overpotential_mv=None`)
     in additive-starved regimes.
   - Precipitation / passivation cutoff (`polarization_cut_off`, `|V| >= 1.0 V`) in high-additive,
     high-salt salting-out or oversaturated regimes.
   - Soft-short voltage micro-oscillation band (`soft_short`) in under-protected intermediate regimes.
   - Standard late dendritic shorts (`dendritic_short`, viable with exact pre-failure metrics).
   - Right-censored survivors (`failure_mode="none"`, `is_censored=True`) reaching `protocol_max_hours`.
4. Realistic symmetric cycler CSV writer (`write_cycler_csv`) directly compatible with Phase 3
   `SymmetricCellAnalyzer` and `analysis.analyzer_cli.run_analysis()`.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

from models import (
    ConcentrationAnchor,
    FormulationConstraints,
    ObservationStatus,
    OptimizationObservation,
)


@dataclass(frozen=True)
class OracleEvaluation:
    """Stationary deterministic electrochemical evaluation at a single physical formulation."""

    additive_conc_mM: float
    salt_conc_M: float
    temperature_C: Optional[float]
    latent_lifespan_hours: float
    observed_lifespan_hours: float
    mean_overpotential_mv: Optional[float]
    failure_mode: str
    status: ObservationStatus
    is_viable: bool
    is_censored: bool
    censor_bound_hours: Optional[float]
    performance_score: float
    protocol_max_hours: float

    def to_observation(
        self,
        sample_id: str,
        *,
        vial_id: Optional[str] = None,
        iteration_round: int = 0,
        data_origin: str = "synthetic_oracle",
    ) -> OptimizationObservation:
        """Convert evaluation directly into a slim OptimizationObservation for BO .tell()."""
        return OptimizationObservation(
            sample_id=sample_id,
            vial_id=vial_id,
            iteration_round=iteration_round,
            additive_conc_mM=self.additive_conc_mM,
            salt_conc_M=self.salt_conc_M,
            temperature_C=self.temperature_C,
            objectives={
                "active_lifespan_hours": self.observed_lifespan_hours,
                "mean_overpotential_mv": self.mean_overpotential_mv,
            },
            extra_metrics={
                "latent_lifespan_hours": self.latent_lifespan_hours,
                "protocol_max_hours": self.protocol_max_hours,
            },
            performance_score=self.performance_score,
            status=self.status,
            failure_mode=self.failure_mode,
            is_viable=self.is_viable,
            is_censored=self.is_censored,
            censor_bound_hours=self.censor_bound_hours,
            data_origin=data_origin,
        )


class SyntheticElectrolyteOracle:
    """
    Stationary, deterministic 2D (+ optional temperature) physics-inspired ZIB symmetric-cell oracle.

    Guarantees:
    - Identical `(additive_conc_mM, salt_conc_M, temperature_C)` inputs ALWAYS yield identical
      latent physics, measurement noise, failure classification, and CSV trajectories regardless
      of iteration round, vial index, or sample ordering.
    """

    def __init__(
        self,
        additive_bounds_mM: Tuple[float, float] = (0.0, 40.0),
        salt_bounds_M: Tuple[float, float] = (0.5, 2.5),
        *,
        temperature_bounds_C: Optional[Tuple[float, float]] = None,
        solubility_limit_mM: Optional[float] = None,
        protocol_max_hours: float = 180.0,
        noise_std_fraction: float = 0.025,
        seed: int = 42,
    ):
        add_lo, add_hi = float(additive_bounds_mM[0]), float(additive_bounds_mM[1])
        salt_lo, salt_hi = float(salt_bounds_M[0]), float(salt_bounds_M[1])
        if add_lo < 0.0 or add_hi <= add_lo:
            raise ValueError(f"Invalid additive_bounds_mM: {additive_bounds_mM!r}")
        if salt_lo < 0.0 or salt_hi <= salt_lo:
            raise ValueError(f"Invalid salt_bounds_M: {salt_bounds_M!r}")
        if protocol_max_hours <= 4.0:
            raise ValueError(f"protocol_max_hours must be > 4.0 h, got {protocol_max_hours}")

        self.additive_bounds_mM = (add_lo, add_hi)
        self.salt_bounds_M = (salt_lo, salt_hi)
        self.temperature_bounds_C = (
            (float(temperature_bounds_C[0]), float(temperature_bounds_C[1]))
            if temperature_bounds_C is not None
            else None
        )
        self.solubility_limit_mM = (
            float(solubility_limit_mM)
            if solubility_limit_mM is not None and solubility_limit_mM > 0.0
            else None
        )
        self.protocol_max_hours = float(protocol_max_hours)
        self.noise_std_fraction = max(0.0, float(noise_std_fraction))
        self.seed = int(seed)

    @classmethod
    def from_constraints(
        cls,
        constraints: FormulationConstraints,
        *,
        solubility_limit_mM: Optional[float] = None,
        protocol_max_hours: float = 180.0,
        noise_std_fraction: float = 0.025,
        seed: int = 42,
    ) -> "SyntheticElectrolyteOracle":
        """Construct a stationary oracle aligned to a FormulationConstraints domain."""
        add_lo = float(constraints.additive_min_mM)
        add_hi = float(constraints.effective_additive_max_mM)
        if add_hi <= add_lo:
            add_hi = add_lo + 1.0
        salt_lo = float(constraints.salt_min_M)
        salt_hi = float(constraints.salt_max_M)
        if salt_hi <= salt_lo:
            salt_hi = salt_lo + 0.5
        t_bounds = (
            (float(constraints.temperature_min_C), float(constraints.temperature_max_C))
            if constraints.include_temperature
            else None
        )
        sol_lim = solubility_limit_mM
        if sol_lim is None and constraints.solubility_applicable and constraints.solubility_ceiling_mM is not None:
            sol_lim = float(constraints.solubility_ceiling_mM) / 0.8
        return cls(
            additive_bounds_mM=(add_lo, add_hi),
            salt_bounds_M=(salt_lo, salt_hi),
            temperature_bounds_C=t_bounds,
            solubility_limit_mM=sol_lim,
            protocol_max_hours=protocol_max_hours,
            noise_std_fraction=noise_std_fraction,
            seed=seed,
        )

    @classmethod
    def from_anchor(
        cls,
        anchor: ConcentrationAnchor,
        salt_bounds_M: Tuple[float, float],
        *,
        temperature_bounds_C: Optional[Tuple[float, float]] = None,
        protocol_max_hours: float = 180.0,
        noise_std_fraction: float = 0.025,
        seed: int = 42,
    ) -> "SyntheticElectrolyteOracle":
        """Construct a stationary oracle from a Phase 2 ConcentrationAnchor and salt bounds."""
        add_lo = float(anchor.min_conc)
        add_hi = float(anchor.max_conc)
        if anchor.solubility_ceiling_mM is not None:
            add_hi = min(add_hi, float(anchor.solubility_ceiling_mM))
        if add_hi <= add_lo:
            add_hi = add_lo + 1.0
        return cls(
            additive_bounds_mM=(add_lo, add_hi),
            salt_bounds_M=salt_bounds_M,
            temperature_bounds_C=temperature_bounds_C,
            solubility_limit_mM=anchor.solubility_limit_mM,
            protocol_max_hours=protocol_max_hours,
            noise_std_fraction=noise_std_fraction,
            seed=seed,
        )

    def _coord_rng(
        self,
        additive_conc_mM: float,
        salt_conc_M: float,
        temperature_C: Optional[float],
        tag: str = "eval",
    ) -> np.random.Generator:
        """Deterministic per-coordinate RNG completely independent of round, sample_id, or vial order."""
        t_str = f"{round(float(temperature_C), 2):.2f}" if temperature_C is not None else "none"
        key = f"{self.seed}|{tag}|{round(float(additive_conc_mM), 4):.4f}|{round(float(salt_conc_M), 4):.4f}|{t_str}"
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        seed_int = int.from_bytes(digest, byteorder="little", signed=False)
        return np.random.default_rng(seed_int)

    def _normalize_coords(
        self,
        additive_conc_mM: float,
        salt_conc_M: float,
    ) -> Tuple[float, float]:
        u = (float(additive_conc_mM) - self.additive_bounds_mM[0]) / (
            self.additive_bounds_mM[1] - self.additive_bounds_mM[0]
        )
        v = (float(salt_conc_M) - self.salt_bounds_M[0]) / (
            self.salt_bounds_M[1] - self.salt_bounds_M[0]
        )
        return float(u), float(v)

    def evaluate(
        self,
        additive_conc_mM: float,
        salt_conc_M: float,
        temperature_C: Optional[float] = None,
    ) -> OracleEvaluation:
        """
        Deterministically evaluate stationary 2D physics at `(additive_conc_mM, salt_conc_M[, temperature_C])`.
        """
        c_add = float(additive_conc_mM)
        c_salt = float(salt_conc_M)
        temp_c = float(temperature_C) if temperature_C is not None else None
        u, v = self._normalize_coords(c_add, c_salt)
        u_c = float(np.clip(u, 0.0, 1.5))
        v_c = float(np.clip(v, 0.0, 1.5))

        rng = self._coord_rng(c_add, c_salt, temp_c, tag="eval")

        # 1. Coupled additive-salt solvation ridge for true latent lifespan (hours)
        # Higher salt molarity increases ionic strength and shifts optimal additive demand upward
        u_ridge = 0.38 + 0.36 * v_c
        d_ridge = u_c - u_ridge
        l_primary = 215.0 * math.exp(-((d_ridge / 0.17) ** 2) - (((v_c - 0.38) / 0.28) ** 2))
        # Secondary low-overpotential / high-conductivity region creating a genuine 2D Pareto trade-off
        l_secondary = 115.0 * math.exp(-(((u_c - 0.22) / 0.14) ** 2) - (((v_c - 0.62) / 0.22) ** 2))
        l_base = 18.0 + 12.0 * max(0.0, 1.0 - abs(v_c - 0.5))
        latent_life = l_base + l_primary + l_secondary

        # 2. Rising interfacial adsorption overpotential + salt conductivity/viscosity U-curve (mV)
        latent_eta = (
            16.0
            + 22.0 * ((v_c - 0.60) ** 2)
            + 28.0 * (max(u_c, 0.0) ** 1.35)
            + 10.0 * max(u_c, 0.0) * max(v_c, 0.0)
        )

        # Optional smooth temperature coupling (Arrhenius kinetics vs elevated-T HER acceleration)
        if temp_c is not None:
            dt = (temp_c - 25.0) / 25.0
            latent_life *= max(0.45, math.exp(-0.35 * max(dt, 0.0) - 0.15 * max(-dt, 0.0)))
            latent_eta *= max(0.65, 1.0 - 0.18 * dt + 0.10 * (dt ** 2))

        # Apply deterministic coordinate-hashed observation noise
        if self.noise_std_fraction > 0.0:
            life_noise = float(rng.normal(0.0, self.noise_std_fraction * max(latent_life, 10.0)))
            eta_noise = float(rng.normal(0.0, self.noise_std_fraction * max(latent_eta, 5.0)))
        else:
            life_noise = 0.0
            eta_noise = 0.0

        noisy_life = max(0.0, latent_life + life_noise)
        noisy_eta = max(8.0, latent_eta + eta_noise)

        # 3. Failure cliff & survivor regime classification
        # (a) Precipitation / passivation cliff (salting-out corner or oversaturated solution)
        precip_index = 0.70 * u_c + 0.65 * v_c
        is_oversaturated = (
            self.solubility_limit_mM is not None and c_add > 0.98 * self.solubility_limit_mM
        )
        if is_oversaturated or precip_index > 1.15:
            # Deep passivation cliff -> Cycle-1 instant polarization cutoff (non-viable, masked overpotential)
            return OracleEvaluation(
                additive_conc_mM=c_add,
                salt_conc_M=c_salt,
                temperature_C=temp_c,
                latent_lifespan_hours=0.0,
                observed_lifespan_hours=0.0,
                mean_overpotential_mv=None,
                failure_mode="polarization_cut_off",
                status="passivated",
                is_viable=False,
                is_censored=False,
                censor_bound_hours=None,
                performance_score=0.0,
                protocol_max_hours=self.protocol_max_hours,
            )

        # (b) Immediate Cycle-1 dendritic short cliff (additive-starved anode)
        if u_c < 0.05 or (u_c < 0.085 and v_c > 0.68):
            return OracleEvaluation(
                additive_conc_mM=c_add,
                salt_conc_M=c_salt,
                temperature_C=temp_c,
                latent_lifespan_hours=0.0,
                observed_lifespan_hours=0.0,
                mean_overpotential_mv=None,
                failure_mode="dendritic_short",
                status="shorted",
                is_viable=False,
                is_censored=False,
                censor_bound_hours=None,
                performance_score=0.0,
                protocol_max_hours=self.protocol_max_hours,
            )

        # (c) Mild high-additive passivation transition band (cycles cleanly, then hits cutoff)
        if precip_index > 1.03:
            pass_life = round(max(10.0, min(noisy_life * 0.55, self.protocol_max_hours - 10.0)), 2)
            # Align to even 2-hour cycle boundary (>= 6 h) so CSV & direct evaluation stay tightly consistent
            pass_life = max(6.0, round(pass_life / 2.0) * 2.0)
            eta_out = round(noisy_eta * 1.15, 2)
            score = round(pass_life / (1.0 + eta_out / 50.0), 3)
            return OracleEvaluation(
                additive_conc_mM=c_add,
                salt_conc_M=c_salt,
                temperature_C=temp_c,
                latent_lifespan_hours=round(pass_life, 2),
                observed_lifespan_hours=float(pass_life),
                mean_overpotential_mv=eta_out,
                failure_mode="polarization_cut_off",
                status="passivated",
                is_viable=True,
                is_censored=False,
                censor_bound_hours=None,
                performance_score=score,
                protocol_max_hours=self.protocol_max_hours,
            )

        # (d) Right-censored survivor reaching protocol test duration T_max without failure
        if noisy_life >= self.protocol_max_hours:
            obs_life = round(self.protocol_max_hours, 2)
            eta_out = round(noisy_eta, 2)
            score = round(obs_life / (1.0 + eta_out / 50.0), 3)
            return OracleEvaluation(
                additive_conc_mM=c_add,
                salt_conc_M=c_salt,
                temperature_C=temp_c,
                latent_lifespan_hours=round(noisy_life, 2),
                observed_lifespan_hours=obs_life,
                mean_overpotential_mv=eta_out,
                failure_mode="none",
                status="censored",
                is_viable=True,
                is_censored=True,
                censor_bound_hours=obs_life,
                performance_score=score,
                protocol_max_hours=self.protocol_max_hours,
            )

        # (e) Soft-short voltage micro-oscillation regime in under-protected intermediate band
        if 0.08 <= u_c <= 0.22 and noisy_life < 75.0:
            soft_life = max(10.0, round(noisy_life / 2.0) * 2.0)
            eta_out = round(noisy_eta, 2)
            score = round(soft_life / (1.0 + eta_out / 50.0), 3)
            return OracleEvaluation(
                additive_conc_mM=c_add,
                salt_conc_M=c_salt,
                temperature_C=temp_c,
                latent_lifespan_hours=round(noisy_life, 2),
                observed_lifespan_hours=float(soft_life),
                mean_overpotential_mv=eta_out,
                failure_mode="soft_short",
                status="shorted",
                is_viable=True,
                is_censored=False,
                censor_bound_hours=None,
                performance_score=score,
                protocol_max_hours=self.protocol_max_hours,
            )

        # (f) Standard late dendritic short after viable cycling
        fail_life = max(6.0, min(self.protocol_max_hours - 4.0, round(noisy_life / 2.0) * 2.0))
        eta_out = round(noisy_eta, 2)
        score = round(fail_life / (1.0 + eta_out / 50.0), 3)
        return OracleEvaluation(
            additive_conc_mM=c_add,
            salt_conc_M=c_salt,
            temperature_C=temp_c,
            latent_lifespan_hours=round(noisy_life, 2),
            observed_lifespan_hours=float(fail_life),
            mean_overpotential_mv=eta_out,
            failure_mode="dendritic_short",
            status="shorted",
            is_viable=True,
            is_censored=False,
            censor_bound_hours=None,
            performance_score=score,
            protocol_max_hours=self.protocol_max_hours,
        )

    def write_cycler_csv(
        self,
        filepath: Union[str, Path],
        additive_conc_mM: float,
        salt_conc_M: float,
        temperature_C: Optional[float] = None,
        *,
        current_ma: float = 1.13097,
        point_interval_s: float = 120.0,
        plating_stripping_period_s: float = 7200.0,
    ) -> Tuple[Path, OracleEvaluation]:
        """
        Synthesize a realistic Landt/Arbin Zn||Zn symmetric cell cycler CSV strictly matching
        `evaluate(additive_conc_mM, salt_conc_M, temperature_C)` and fully compatible with Phase 3
        `SymmetricCellAnalyzer` and `analysis.analyzer_cli.run_analysis()`.

        Returns `(Path, OracleEvaluation)`.
        """
        ev = self.evaluate(additive_conc_mM, salt_conc_M, temperature_C=temperature_C)
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        rng = self._coord_rng(additive_conc_mM, salt_conc_M, temperature_C, tag="csv")
        half_period_s = plating_stripping_period_s / 2.0

        # Determine nominal duration in hours (including clean post-failure tail for detection)
        if not ev.is_viable:
            nominal_h = 10.0
        elif ev.is_censored or ev.failure_mode == "none":
            nominal_h = self.protocol_max_hours
        else:
            nominal_h = min(self.protocol_max_hours, ev.observed_lifespan_hours + 12.0)
            nominal_h = max(nominal_h, ev.observed_lifespan_hours + 4.0)

        total_seconds = max(plating_stripping_period_s * 2.0, nominal_h * 3600.0)
        # Include final timestamp at total_seconds so total_lifespan_hours matches nominal_h cleanly
        times = np.arange(0.0, total_seconds + 0.5 * point_interval_s, point_interval_s, dtype=float)
        phase = (times % plating_stripping_period_s) < half_period_s
        sign = np.where(phase, 1.0, -1.0)
        current = sign * float(current_ma)

        plateau_v = (float(ev.mean_overpotential_mv) / 1000.0) if ev.mean_overpotential_mv is not None else 0.045
        noise = rng.normal(0.0, 0.0004, size=len(times))
        voltage = sign * plateau_v + noise

        if ev.failure_mode == "dendritic_short":
            if not ev.is_viable:
                # Cycle-1 immediate ohmic short (< 2 mV from t = 0)
                voltage = sign * 0.001 + noise * 0.1
            else:
                fail_s = ev.observed_lifespan_hours * 3600.0
                mask = times >= fail_s
                voltage[mask] = sign[mask] * 0.001 + noise[mask] * 0.1

        elif ev.failure_mode == "polarization_cut_off":
            if not ev.is_viable:
                # Cycle-1 immediate passivation spike exceeding 1.0 V cutoff
                voltage = sign * 1.18 + noise * 2.0
            else:
                fail_s = ev.observed_lifespan_hours * 3600.0
                mask = times >= fail_s
                voltage[mask] = sign[mask] * 1.18 + noise[mask] * 2.0

        elif ev.failure_mode == "soft_short":
            # Healthy cycles up to failure_time (>= 8 h -> >3 cycles), then pronounced voltage
            # micro-oscillations (std ~ 25 mV > 15 mV soft-short threshold) while staying strictly
            # above hard-short floor (>= 10 mV) and below passivation cutoff (< 0.25 V).
            fail_s = max(8.0, ev.observed_lifespan_hours) * 3600.0
            mask = times >= fail_s
            n_post = int(np.sum(mask))
            if n_post > 0:
                idx_post = np.arange(n_post, dtype=float)
                osc = 0.026 * np.where((idx_post.astype(int) % 2) == 0, 1.0, -1.0) + rng.normal(0.0, 0.008, size=n_post)
                mag = np.clip(max(plateau_v, 0.045) + osc, 0.012, 0.25)
                voltage[mask] = sign[mask] * mag

        # Cumulative capacity in mAh
        capacity_step = (np.abs(current) * point_interval_s) / 3600.0
        cumulative_capacity = np.cumsum(capacity_step)

        lines = ["Time(s),Voltage(V),Current(mA),Capacity(mAh)\n"]
        lines.extend(
            f"{t:.1f},{v:.6f},{i:.4f},{c:.4f}\n"
            for t, v, i, c in zip(times, voltage, current, cumulative_capacity)
        )
        path.write_text("".join(lines), encoding="utf-8")
        return path, ev

    def reference_pareto_front(self, grid_size: int = 61) -> Tuple[np.ndarray, float]:
        """
        Compute dense grid approximation of the oracle's true viable 2D Pareto frontier
        (active_lifespan_hours, -mean_overpotential_mv) and best viable score (noise-free reference).
        """
        from optimization.bo_engine import compute_pareto_front

        noiseless = SyntheticElectrolyteOracle(
            additive_bounds_mM=self.additive_bounds_mM,
            salt_bounds_M=self.salt_bounds_M,
            temperature_bounds_C=self.temperature_bounds_C,
            solubility_limit_mM=self.solubility_limit_mM,
            protocol_max_hours=self.protocol_max_hours,
            noise_std_fraction=0.0,
            seed=self.seed,
        )
        adds = np.linspace(self.additive_bounds_mM[0], self.additive_bounds_mM[1], grid_size)
        salts = np.linspace(self.salt_bounds_M[0], self.salt_bounds_M[1], grid_size)
        pts = []
        best_score = 0.0
        for a in adds:
            for s in salts:
                ev = noiseless.evaluate(float(a), float(s))
                if ev.is_viable and ev.mean_overpotential_mv is not None:
                    pts.append([ev.observed_lifespan_hours, -ev.mean_overpotential_mv])
                    if ev.performance_score > best_score:
                        best_score = ev.performance_score
        if not pts:
            return np.zeros((0, 2), dtype=float), 0.0
        return compute_pareto_front(np.asarray(pts, dtype=float)), round(best_score, 3)
