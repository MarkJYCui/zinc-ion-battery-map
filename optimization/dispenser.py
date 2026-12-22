"""
Robotic Dispensing Schedule Generator for Zinc-Ion Batteries (ZIB).
Module 2: Autonomous Design of Experiments (DoE) & Robotic Dispensing.

Generates volumetric liquid handling pipetting schedules for automated liquid handlers
(e.g., Opentrons OT-2, Hamilton Microlab STAR, Tecan Fluent).
Computes exact stock solution requirements, maps coordinates to 24-vial racks or 96-well plates,
enforces volumetric conservation and aqueous stock solubility checks, and reports liquid handling alerts.
"""

import math
import uuid
import warnings
from datetime import datetime, timezone
from typing import List, Optional, Tuple

from core.exceptions import OversaturatedFormulationWarning
from core.formulation_utils import calculate_diluent_volume
from models import DispensingSchedule, DoEPlan, RoboticVial
from optimization.concentration_anchor import CANONICAL_ELECTROLYTE_PROFILES

_STANDARD_ADDITIVE_STOCK_LADDER = (50.0, 100.0, 250.0, 500.0, 1000.0)


def normalize_rack_format(rack_format: str) -> Tuple[str, int, int, float]:
    """Normalize rack format aliases to canonical labware specification.

    Returns:
        `(canonical_format, max_capacity, cols_per_row, default_volume_uL)`
    """
    if not isinstance(rack_format, str):
        raise ValueError(f"Unsupported container format: {rack_format}")
    fmt = rack_format.strip()
    if fmt in ("24-vial rack", "vial_rack_24"):
        return ("24-vial rack", 24, 6, 2000.0)
    if fmt in ("96-well plate", "well_plate_96"):
        return ("96-well plate", 96, 12, 200.0)
    raise ValueError(f"Unsupported container format: {rack_format}")


def _validate_positive_float(val: float, name: str) -> float:
    """Validate that a required physical parameter is finite and strictly > 0."""
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {val!r}")
    return float(val)


def _format_molarity(val: float) -> str:
    """Format stock molarity cleanly without truncating 2-decimal stocks (e.g. 3.0 -> '3.0', 2.88 -> '2.88')."""
    r2 = round(float(val), 2)
    if abs(r2 - round(r2, 1)) < 1e-9:
        return f"{r2:.1f}"
    return f"{r2:.2f}"


def _well_index_from_vial(vial: RoboticVial, cols_per_row: int) -> Optional[int]:
    """Compute flat 0-based rack index from a RoboticVial's row/col when valid."""
    if not vial.row or len(vial.row) != 1 or not vial.row.isalpha():
        return None
    row_idx = ord(vial.row.upper()) - 65
    if row_idx < 0 or vial.col < 1 or vial.col > cols_per_row:
        return None
    return row_idx * cols_per_row + (vial.col - 1)


class RoboticDispenserEngine:
    """Calculates robotic liquid handling dispensing volumes and coordinates."""

    def __init__(self):
        self.profiles = CANONICAL_ELECTROLYTE_PROFILES

    def generate_coordinate_grid(
        self,
        rack_format: str,
        count: int,
        offset: int = 0,
    ) -> List[Tuple[str, str, int]]:
        """
        Generate physical coordinate layout `(vial_id, row, col)`.

        Supported formats (and aliases):
            - `'24-vial rack'` (`'vial_rack_24'`): 4 rows (A-D) x 6 columns (1-6)
            - `'96-well plate'` (`'well_plate_96'`): 8 rows (A-H) x 12 columns (1-12)
        """
        canonical_format, max_capacity, cols_per_row, _ = normalize_rack_format(rack_format)

        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"count must be a non-negative integer, got {count!r}")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError(f"initial_vial_offset must be a non-negative integer, got {offset!r}")

        if offset + count > max_capacity:
            raise ValueError(
                f"Deck capacity overflow: {count} new samples with an offset of {offset} "
                f"exceeds the maximum {max_capacity} wells for a {canonical_format}."
            )

        coords: List[Tuple[str, str, int]] = []
        for i in range(count):
            well_idx = offset + i
            row_letter = chr(65 + (well_idx // cols_per_row))
            col_number = (well_idx % cols_per_row) + 1
            coords.append((f"{row_letter}{col_number}", row_letter, col_number))

        return coords

    def generate_schedule(
        self,
        plan: DoEPlan,
        rack_format: str = "24-vial rack",
        total_volume_uL: Optional[float] = None,
        additive_stock_conc_mM: Optional[float] = None,
        salt_stock_conc_M: Optional[float] = None,
        deck_slot: int = 1,
        aspiration_rate_ul_s: Optional[float] = None,
        dispense_rate_ul_s: Optional[float] = None,
        initial_vial_offset: int = 0,
        existing_vials: Optional[List[RoboticVial]] = None,
        iteration_round: Optional[int] = None,
        min_pipette_uL: float = 5.0,
    ) -> DispensingSchedule:
        """
        Generate a complete DispensingSchedule from a DoEPlan without mutating `plan.formulations`.

        Enforces:
        - Early canonical `rack_format` normalization (e.g., `'well_plate_96'` -> `'96-well plate'`, 200 uL).
        - Non-negative offset validation and collision detection against `existing_vials`.
        - Aqueous stock solubility checks against `plan.anchor.solubility_limit_mM`.
        - Strict volumetric conservation (marking infeasible vials `is_feasible=False` with 0.0 uL dispense
          volumes instead of silently overflowing a vessel by clamping negative diluent to 0.0).
        - `< 5.0 uL` pipetting accuracy warnings for every positive concentration (including trace values
          that round to `0.0 uL`).
        - Aligned viscosity warnings and flow-rate throttling thresholds for `ZnCl2` and `Zn(TFSI)2`.
        """
        # 1. Normalize rack format BEFORE defaulting total_volume_uL
        canonical_format, max_capacity, cols_per_row, default_vol_uL = normalize_rack_format(rack_format)

        if isinstance(initial_vial_offset, bool) or not isinstance(initial_vial_offset, int) or initial_vial_offset < 0:
            raise ValueError(f"initial_vial_offset must be a non-negative integer, got {initial_vial_offset!r}")
        if isinstance(deck_slot, bool) or not isinstance(deck_slot, int) or deck_slot < 1:
            raise ValueError(f"deck_slot must be an integer >= 1, got {deck_slot!r}")
        if isinstance(min_pipette_uL, bool) or not math.isfinite(float(min_pipette_uL)) or float(min_pipette_uL) < 0.0:
            raise ValueError(f"min_pipette_uL must be finite and >= 0, got {min_pipette_uL!r}")
        min_pip_uL = float(min_pipette_uL)

        if total_volume_uL is None:
            total_vol = default_vol_uL
        else:
            total_vol = _validate_positive_float(total_volume_uL, "total_volume_uL")

        if aspiration_rate_ul_s is not None:
            _validate_positive_float(aspiration_rate_ul_s, "aspiration_rate_ul_s")
        if dispense_rate_ul_s is not None:
            _validate_positive_float(dispense_rate_ul_s, "dispense_rate_ul_s")

        # 2. Resolve vial offset and guard against collisions with existing_vials
        vial_offset = initial_vial_offset
        existing_ids = {v.vial_id for v in existing_vials} if existing_vials else set()
        if existing_vials and vial_offset == 0:
            occupied_indices = [
                idx for idx in (_well_index_from_vial(v, cols_per_row) for v in existing_vials) if idx is not None
            ]
            max_next = (max(occupied_indices) + 1) if occupied_indices else 0
            vial_offset = max(len(existing_vials), max_next)

        coords = self.generate_coordinate_grid(
            rack_format=canonical_format,
            count=len(plan.formulations),
            offset=vial_offset,
        )

        if existing_ids:
            collisions = [vid for (vid, _, _) in coords if vid in existing_ids]
            if collisions:
                raise ValueError(
                    f"Deck coordinate collision: well(s) {sorted(collisions)} already occupied by existing vials."
                )

        if iteration_round is None:
            iteration_round = getattr(plan, 'iteration_round', 0)

        target_salt = plan.target_electrolyte_salt
        profile = self.profiles.get(target_salt, self.profiles['ZnSO4'])

        max_add_conc = max((f.additive_conc_mM for f in plan.formulations), default=0.0)
        max_salt_conc = max((f.salt_conc_M for f in plan.formulations), default=1.0)

        # 3. Validate or auto-size stock concentrations
        if salt_stock_conc_M is None:
            default_stock = float(profile.get('default_stock_molarity', 3.5))
            salt_stock = max(default_stock, round(max_salt_conc * 1.15, 2))
        else:
            salt_stock = _validate_positive_float(salt_stock_conc_M, "salt_stock_conc_M")

        sol_limit = plan.anchor.solubility_limit_mM
        sol_ceil = plan.anchor.solubility_ceiling_mM
        if sol_ceil is None and sol_limit is not None and sol_limit > 0.0:
            sol_ceil = round(0.8 * sol_limit, 3)

        schedule_warnings: List[str] = []
        requires_cosolvent_or_solid_dosing = False

        if additive_stock_conc_mM is None:
            if max_add_conc <= 0.0:
                add_stock = 100.0
            else:
                min_feasible_exact = 0.0
                for f in plan.formulations:
                    if f.additive_conc_mM <= 0.0:
                        continue
                    rem_frac = 1.0 - (f.salt_conc_M / salt_stock)
                    if rem_frac > 1e-6:
                        min_feasible_exact = max(min_feasible_exact, f.additive_conc_mM / rem_frac)

                suggested = max(max_add_conc * 2.0, min_feasible_exact * 1.05)

                # Snap to standard stock ladder unless aqueous solubility cap recommends a lower feasible stock
                snapped = next((lvl for lvl in _STANDARD_ADDITIVE_STOCK_LADDER if suggested <= lvl), round(suggested, 2))

                if sol_limit is not None and sol_limit > 0.0 and sol_ceil is not None and snapped > sol_ceil:
                    if min_feasible_exact <= sol_ceil + 1e-9:
                        # A sub-saturation aqueous stock IS feasible: keep it strictly within the 80% ESOL ceiling
                        add_stock = round(min(suggested, sol_ceil), 2)
                        if add_stock < min_feasible_exact:
                            add_stock = round(sol_ceil, 2)
                    else:
                        # Even the minimum volumetrically feasible stock exceeds 80% ESOL ceiling
                        add_stock = round(max(suggested, min_feasible_exact * 1.02), 2)
                        if add_stock > sol_limit:
                            requires_cosolvent_or_solid_dosing = True
                            schedule_warnings.append(
                                f"Aqueous stock solubility alert: Required additive stock concentration "
                                f"({add_stock:g} mM) exceeds Delaney ESOL aqueous saturation limit "
                                f"({sol_limit:.2f} mM; 80% ceiling {sol_ceil:.2f} mM) for {plan.additive_name}. "
                                f"An aqueous stock cannot be prepared at this concentration — use a water-miscible "
                                f"co-solvent stock or direct solid/neat micro-dosing."
                            )
                        else:
                            schedule_warnings.append(
                                f"Aqueous stock saturation caution: Auto-selected additive stock ({add_stock:g} mM) "
                                f"exceeds the 80% Delaney ESOL safety ceiling ({sol_ceil:.2f} mM) for {plan.additive_name}; "
                                f"inspect stock bottle for crystallization before dispensing."
                            )
                else:
                    add_stock = snapped
        else:
            add_stock = _validate_positive_float(additive_stock_conc_mM, "additive_stock_conc_mM")
            if sol_limit is not None and sol_limit > 0.0 and max_add_conc > 0.0:
                if add_stock > sol_limit:
                    requires_cosolvent_or_solid_dosing = True
                    schedule_warnings.append(
                        f"Aqueous stock solubility alert: Provided additive stock concentration "
                        f"({add_stock:g} mM) exceeds Delaney ESOL aqueous saturation limit "
                        f"({sol_limit:.2f} mM) for {plan.additive_name}. "
                        f"Use a water-miscible co-solvent stock or direct solid/neat micro-dosing."
                    )
                elif sol_ceil is not None and add_stock > sol_ceil:
                    schedule_warnings.append(
                        f"Aqueous stock saturation caution: Provided additive stock ({add_stock:g} mM) "
                        f"exceeds 80% Delaney ESOL safety ceiling ({sol_ceil:.2f} mM) for {plan.additive_name}."
                    )

        salt_stock_name = f"{target_salt} stock solution ({_format_molarity(salt_stock)} M)"

        # 4. Aligned viscosity warnings and flow-rate throttling predicates
        is_viscous_zncl2 = (target_salt == 'ZnCl2') and (max_salt_conc >= 4.0 or salt_stock >= 5.0)
        is_viscous_zntfsi2 = (target_salt == 'Zn(TFSI)2') and (max_salt_conc >= 4.0 or salt_stock >= 4.0)
        is_viscous = is_viscous_zncl2 or is_viscous_zntfsi2

        if is_viscous_zncl2:
            schedule_warnings.append(
                f"High viscosity alert: ZnCl2 electrolyte at high concentration (up to {max_salt_conc:.1f} M; "
                f"stock {_format_molarity(salt_stock)} M) exhibits elevated dynamic viscosity (> 10 mPa·s). "
                f"Recommend reverse pipetting or slow aspiration speed (50%) on automated liquid handlers."
            )

        if is_viscous_zntfsi2:
            schedule_warnings.append(
                "High viscosity alert: Concentrated Zn(TFSI)2 WiSE electrolyte displays high kinematic viscosity "
                "and low surface tension. Recommend using positive displacement pipetting or extended equilibration delays."
            )

        if target_salt == 'Zn(TFSI)2' and 'quaternary_ammonium' in plan.anchor.functional_groups:
            schedule_warnings.append(
                "Precipitation risk alert: Quaternary ammonium cation paired with Zn(TFSI)2 electrolyte risks "
                "hydrophobic [NR4][TFSI] ion-pair precipitation. Inspect vials post-mixing."
            )

        calculated_asp_rate = 25.0 if is_viscous else 50.0
        calculated_disp_rate = 25.0 if is_viscous else 50.0

        effective_asp_rate = float(aspiration_rate_ul_s) if aspiration_rate_ul_s is not None else calculated_asp_rate
        effective_disp_rate = float(dispense_rate_ul_s) if dispense_rate_ul_s is not None else calculated_disp_rate

        # 5. Compute per-vial liquid volumes without mutating plan.formulations
        vials: List[RoboticVial] = []
        has_low_volume_warning = False
        has_negative_water = False

        for formulation, (vial_id, row, col) in zip(plan.formulations, coords):
            vial_warns: List[str] = []

            raw_add = (formulation.additive_conc_mM / add_stock) * total_vol
            raw_salt = (formulation.salt_conc_M / salt_stock) * total_vol
            raw_stock_total = raw_add + raw_salt

            if raw_stock_total > total_vol + 1e-6:
                warnings.warn(
                    f"Target volume ({total_vol:g} uL) exceeded by stock components ({raw_stock_total:.2f} uL). "
                    f"Marking vial {vial_id} infeasible with 0.0 uL dispense volumes to prevent overflow.",
                    OversaturatedFormulationWarning,
                    stacklevel=2,
                )
                is_feasible = False
                v_add_stock = 0.0
                v_salt_stock = 0.0
                v_water = 0.0
                vial_warns.append(
                    f"Infeasible formulation (Negative water balance): Required stock volumes "
                    f"({raw_add:.2f} uL additive + {raw_salt:.2f} uL salt = {raw_stock_total:.2f} uL) "
                    f"exceed target volume ({total_vol:g} uL). Stock concentrations are too low; "
                    f"dispense volumes set to 0.0 uL to enforce volume conservation."
                )
                has_negative_water = True
            else:
                is_feasible = True
                v_add_stock = round(raw_add, 2)
                v_salt_stock = round(raw_salt, 2)

                # Trim 0.01 uL rounding overshoot at exact volumetric boundary so strict conservation holds
                if v_add_stock + v_salt_stock > total_vol:
                    excess = round(v_add_stock + v_salt_stock - total_vol, 2)
                    if v_salt_stock >= v_add_stock and v_salt_stock >= excess:
                        v_salt_stock = round(v_salt_stock - excess, 2)
                    elif v_add_stock >= excess:
                        v_add_stock = round(v_add_stock - excess, 2)

                v_water = round(calculate_diluent_volume([v_add_stock, v_salt_stock], total_vol, strict=True), 2)
                raw_water = max(0.0, total_vol - raw_stock_total)

                # Check < min_pip_uL for ALL positive target concentrations (including values rounding to 0.0 uL)
                if min_pip_uL > 0.0:
                    if formulation.additive_conc_mM > 0.0 and (raw_add < min_pip_uL - 1e-9 or v_add_stock < min_pip_uL):
                        if v_add_stock == 0.0:
                            vial_warns.append(
                                f"Pipette volume for additive stock ({raw_add:.4g} uL, rounds to 0.0 uL) is below "
                                f"robotic accuracy threshold ({min_pip_uL:.1f} uL). Recommend preparing a more dilute intermediate stock."
                            )
                        else:
                            vial_warns.append(
                                f"Pipette volume for additive stock ({v_add_stock:.2f} uL) is below robotic accuracy "
                                f"threshold ({min_pip_uL:.1f} uL). Recommend preparing a more dilute intermediate stock."
                            )
                        has_low_volume_warning = True

                    if formulation.salt_conc_M > 0.0 and (raw_salt < min_pip_uL - 1e-9 or v_salt_stock < min_pip_uL):
                        if v_salt_stock == 0.0:
                            vial_warns.append(
                                f"Pipette volume for salt stock ({raw_salt:.4g} uL, rounds to 0.0 uL) is below "
                                f"robotic accuracy threshold ({min_pip_uL:.1f} uL)."
                            )
                        else:
                            vial_warns.append(
                                f"Pipette volume for salt stock ({v_salt_stock:.2f} uL) is below robotic accuracy "
                                f"threshold ({min_pip_uL:.1f} uL)."
                            )
                        has_low_volume_warning = True

                    if raw_water > 1e-6 and (raw_water < min_pip_uL - 1e-9 or 0.0 < v_water < min_pip_uL):
                        vial_warns.append(
                            f"Pipette volume for diluent water ({v_water:.2f} uL) is below robotic accuracy "
                            f"threshold ({min_pip_uL:.1f} uL)."
                        )
                        has_low_volume_warning = True

            if sol_limit is not None and sol_limit > 0.0:
                if formulation.additive_conc_mM > 0.75 * sol_limit:
                    vial_warns.append(
                        f"Solubility risk alert: Additive concentration ({formulation.additive_conc_mM:.1f} mM) "
                        f"exceeds 75% of saturation limit ({sol_limit:.1f} mM); "
                        f"risk of crystallization during storage."
                    )

            vials.append(
                RoboticVial(
                    vial_id=vial_id,
                    sample_id=formulation.sample_id,
                    rack_format=canonical_format,
                    row=row,
                    col=col,
                    additive_conc_mM=formulation.additive_conc_mM,
                    salt_conc_M=formulation.salt_conc_M,
                    temperature_C=formulation.temperature_C,
                    target_volume_uL=total_vol,
                    additive_stock_uL=v_add_stock,
                    salt_stock_uL=v_salt_stock,
                    water_uL=v_water,
                    is_feasible=is_feasible,
                    warnings=vial_warns,
                    slot=deck_slot,
                    aspiration_rate_ul_s=effective_asp_rate,
                    dispense_rate_ul_s=effective_disp_rate,
                )
            )

        if has_low_volume_warning:
            schedule_warnings.append(
                f"One or more pipetting steps are below the {min_pip_uL:.1f} uL robotic accuracy threshold; "
                f"consider adjusting stock concentrations or scaling up total volume."
            )

        if has_negative_water:
            schedule_warnings.append(
                "Stock feasibility alert: One or more formulations require stock solutions more concentrated than provided."
            )
            schedule_warnings.append(
                "Negative water balance alert: Infeasible vials have been flagged (is_feasible=False) with 0.0 uL dispense volumes."
            )

        schedule_id = f"SCHED_{target_salt}_{plan.additive_name.replace(' ', '_')}_{uuid.uuid4().hex[:6]}"

        return DispensingSchedule(
            schedule_id=schedule_id,
            target_electrolyte_salt=target_salt,
            electrolyte_adjustment_rationale=plan.electrolyte_adjustment_rationale,
            rack_format=canonical_format,
            total_vials=len(vials),
            total_volume_per_vial_uL=total_vol,
            additive_stock_conc_mM=add_stock,
            salt_stock_conc_M=salt_stock,
            salt_stock_name=salt_stock_name,
            vials=vials,
            warnings=schedule_warnings,
            requires_cosolvent_or_solid_dosing=requires_cosolvent_or_solid_dosing,
            ot2_deck_slot=deck_slot,
            default_aspiration_rate_ul_s=effective_asp_rate,
            default_dispense_rate_ul_s=effective_disp_rate,
            created_at=datetime.now(timezone.utc).isoformat(),
            iteration_round=iteration_round,
        )
