"""
Robotic Dispensing Schedule Generator for Zinc-Ion Batteries (ZIB).
Module 2: Autonomous Design of Experiments (DoE) & Robotic Dispensing.

Generates volumetric liquid handling pipetting schedules for automated liquid handlers
(e.g., Opentrons OT-2, Hamilton Microlab STAR, Tecan Fluent).
Computes exact stock solution requirements, maps coordinates to 24-vial racks or 96-well plates,
enforces volumetric conservation and aqueous stock solubility checks, and reports liquid handling alerts.
"""

from __future__ import annotations

import uuid
import warnings
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.exceptions import OversaturatedFormulationWarning
from core.formulation_utils import (
    WATER_ZERO_EPS_UL,
    calculate_diluent_volume,
    compute_dispense_volumes,
    validate_finite_float,
)
from models import (
    DispensingSchedule,
    DoEPlan,
    FormulationConstraints,
    FormulationPoint,
    RoboticVial,
)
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


def _auto_size_additive_stock(
    plan: DoEPlan,
    max_add_conc: float,
    salt_stock: float,
    sol_limit: Optional[float],
    sol_ceil: Optional[float],
) -> Tuple[float, bool, List[str]]:
    """Auto-size additive stock concentration respecting volumetric feasibility and ESOL ceilings."""
    stock_warnings: List[str] = []
    requires_cosolvent = False

    if max_add_conc <= 0.0:
        return 100.0, False, stock_warnings

    min_feasible_exact = 0.0
    for f in plan.formulations:
        if f.additive_conc_mM <= 0.0:
            continue
        rem_frac = 1.0 - (f.salt_conc_M / salt_stock)
        if rem_frac > 1e-6:
            min_feasible_exact = max(min_feasible_exact, f.additive_conc_mM / rem_frac)

    suggested = max(max_add_conc * 2.0, min_feasible_exact * 1.05)
    snapped = next((lvl for lvl in _STANDARD_ADDITIVE_STOCK_LADDER if suggested <= lvl), round(suggested, 2))

    if sol_limit is not None and sol_limit > 0.0 and sol_ceil is not None and snapped > sol_ceil:
        if min_feasible_exact <= sol_ceil + 1e-9:
            add_stock = round(min(suggested, sol_ceil), 2)
            if add_stock < min_feasible_exact:
                add_stock = round(sol_ceil, 2)
            return add_stock, False, stock_warnings

        add_stock = round(max(suggested, min_feasible_exact * 1.02), 2)
        if add_stock > sol_limit:
            requires_cosolvent = True
            stock_warnings.append(
                f"Aqueous stock solubility alert: Required additive stock concentration "
                f"({add_stock:g} mM) exceeds Delaney ESOL aqueous saturation limit "
                f"({sol_limit:.2f} mM; 80% ceiling {sol_ceil:.2f} mM) for {plan.additive_name}. "
                f"An aqueous stock cannot be prepared at this concentration — use a water-miscible "
                f"co-solvent stock or direct solid/neat micro-dosing."
            )
        else:
            stock_warnings.append(
                f"Aqueous stock saturation caution: Auto-selected additive stock ({add_stock:g} mM) "
                f"exceeds the 80% Delaney ESOL safety ceiling ({sol_ceil:.2f} mM) for {plan.additive_name}; "
                f"inspect stock bottle for crystallization before dispensing."
            )
        return add_stock, requires_cosolvent, stock_warnings

    return snapped, False, stock_warnings


class RoboticDispenserEngine:
    """Calculates robotic liquid handling dispensing volumes and coordinates."""

    def __init__(self) -> None:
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

    def _resolve_vial_coords(
        self,
        canonical_format: str,
        cols_per_row: int,
        count: int,
        initial_vial_offset: int,
        existing_vials: Optional[Sequence[RoboticVial]],
    ) -> List[Tuple[str, str, int]]:
        """Resolve deck offset, generate physical rack coordinates, and reject collisions."""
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
            count=count,
            offset=vial_offset,
        )

        if existing_ids:
            collisions = [vid for (vid, _, _) in coords if vid in existing_ids]
            if collisions:
                raise ValueError(
                    f"Deck coordinate collision: well(s) {sorted(collisions)} already occupied by existing vials."
                )
        return coords

    def _size_stock_concentrations(
        self,
        plan: DoEPlan,
        profile: Dict[str, Any],
        salt_stock_conc_M: Optional[float],
        additive_stock_conc_mM: Optional[float],
    ) -> Tuple[float, float, Optional[float], float, float, bool, List[str]]:
        """Validate or auto-size salt and additive stock concentrations with ESOL alerts."""
        max_add_conc = max((f.additive_conc_mM for f in plan.formulations), default=0.0)
        max_salt_conc = max((f.salt_conc_M for f in plan.formulations), default=1.0)

        if salt_stock_conc_M is None:
            default_stock = float(profile.get("default_stock_molarity", 3.5))
            salt_stock = max(default_stock, round(max_salt_conc * 1.15, 2))
        else:
            salt_stock = validate_finite_float(salt_stock_conc_M, "salt_stock_conc_M", allow_zero=False)

        sol_limit = plan.anchor.solubility_limit_mM
        sol_ceil = plan.anchor.solubility_ceiling_mM
        if sol_ceil is None and sol_limit is not None and sol_limit > 0.0:
            sol_ceil = round(0.8 * sol_limit, 3)

        if additive_stock_conc_mM is None:
            add_stock, requires_cosolvent, stock_warnings = _auto_size_additive_stock(
                plan, max_add_conc, salt_stock, sol_limit, sol_ceil
            )
            return add_stock, salt_stock, sol_limit, max_add_conc, max_salt_conc, requires_cosolvent, stock_warnings

        add_stock = validate_finite_float(additive_stock_conc_mM, "additive_stock_conc_mM", allow_zero=False)
        stock_warnings = []
        requires_cosolvent = False
        if sol_limit is not None and sol_limit > 0.0 and max_add_conc > 0.0:
            if add_stock > sol_limit:
                requires_cosolvent = True
                stock_warnings.append(
                    f"Aqueous stock solubility alert: Provided additive stock concentration "
                    f"({add_stock:g} mM) exceeds Delaney ESOL aqueous saturation limit "
                    f"({sol_limit:.2f} mM) for {plan.additive_name}. "
                    f"Use a water-miscible co-solvent stock or direct solid/neat micro-dosing."
                )
            elif sol_ceil is not None and add_stock > sol_ceil:
                stock_warnings.append(
                    f"Aqueous stock saturation caution: Provided additive stock ({add_stock:g} mM) "
                    f"exceeds 80% Delaney ESOL safety ceiling ({sol_ceil:.2f} mM) for {plan.additive_name}."
                )
        return add_stock, salt_stock, sol_limit, max_add_conc, max_salt_conc, requires_cosolvent, stock_warnings

    @staticmethod
    def _evaluate_viscosity_and_rates(
        target_salt: str,
        max_salt_conc: float,
        salt_stock: float,
        functional_groups: Sequence[str],
        aspiration_rate_ul_s: Optional[float],
        dispense_rate_ul_s: Optional[float],
    ) -> Tuple[float, float, List[str]]:
        """Evaluate electrolyte viscosity/precipitation alerts and default OT-2 pipetting flow rates."""
        visc_warnings: List[str] = []
        is_viscous_zncl2 = (target_salt == "ZnCl2") and (max_salt_conc >= 4.0 or salt_stock >= 5.0)
        is_viscous_zntfsi2 = (target_salt == "Zn(TFSI)2") and (max_salt_conc >= 4.0 or salt_stock >= 4.0)
        is_viscous = is_viscous_zncl2 or is_viscous_zntfsi2

        if is_viscous_zncl2:
            visc_warnings.append(
                f"High viscosity alert: ZnCl2 electrolyte at high concentration (up to {max_salt_conc:.1f} M; "
                f"stock {_format_molarity(salt_stock)} M) exhibits elevated dynamic viscosity (> 10 mPa·s). "
                f"Recommend reverse pipetting or slow aspiration speed (50%) on automated liquid handlers."
            )
        if is_viscous_zntfsi2:
            visc_warnings.append(
                "High viscosity alert: Concentrated Zn(TFSI)2 WiSE electrolyte displays high kinematic viscosity "
                "and low surface tension. Recommend using positive displacement pipetting or extended equilibration delays."
            )
        if target_salt == "Zn(TFSI)2" and "quaternary_ammonium" in functional_groups:
            visc_warnings.append(
                "Precipitation risk alert: Quaternary ammonium cation paired with Zn(TFSI)2 electrolyte risks "
                "hydrophobic [NR4][TFSI] ion-pair precipitation. Inspect vials post-mixing."
            )

        default_rate = 25.0 if is_viscous else 50.0
        effective_asp_rate = float(aspiration_rate_ul_s) if aspiration_rate_ul_s is not None else default_rate
        effective_disp_rate = float(dispense_rate_ul_s) if dispense_rate_ul_s is not None else default_rate
        return effective_asp_rate, effective_disp_rate, visc_warnings

    @staticmethod
    def _check_pipette_floor_warnings(
        formulation: FormulationPoint,
        raw_add: float,
        raw_salt: float,
        raw_water: float,
        v_add_stock: float,
        v_salt_stock: float,
        v_water: float,
        min_pip_uL: float,
    ) -> List[str]:
        """Return OT-2 minimum pipetting accuracy warnings for positive concentration steps."""
        if min_pip_uL <= 0.0:
            return []

        warns: List[str] = []
        if formulation.additive_conc_mM > 0.0 and (raw_add < min_pip_uL - 1e-9 or v_add_stock < min_pip_uL):
            if v_add_stock == 0.0:
                warns.append(
                    f"Pipette volume for additive stock ({raw_add:.4g} uL, rounds to 0.0 uL) is below "
                    f"robotic accuracy threshold ({min_pip_uL:.1f} uL). Recommend preparing a more dilute intermediate stock."
                )
            else:
                warns.append(
                    f"Pipette volume for additive stock ({v_add_stock:.2f} uL) is below robotic accuracy "
                    f"threshold ({min_pip_uL:.1f} uL). Recommend preparing a more dilute intermediate stock."
                )

        if formulation.salt_conc_M > 0.0 and (raw_salt < min_pip_uL - 1e-9 or v_salt_stock < min_pip_uL):
            if v_salt_stock == 0.0:
                warns.append(
                    f"Pipette volume for salt stock ({raw_salt:.4g} uL, rounds to 0.0 uL) is below "
                    f"robotic accuracy threshold ({min_pip_uL:.1f} uL)."
                )
            else:
                warns.append(
                    f"Pipette volume for salt stock ({v_salt_stock:.2f} uL) is below robotic accuracy "
                    f"threshold ({min_pip_uL:.1f} uL)."
                )

        if raw_water > WATER_ZERO_EPS_UL and (raw_water < min_pip_uL - 1e-9 or 0.0 < v_water < min_pip_uL):
            warns.append(
                f"Pipette volume for diluent water ({v_water:.2f} uL) is below robotic accuracy "
                f"threshold ({min_pip_uL:.1f} uL)."
            )
        return warns

    def _compute_vial_dispense(
        self,
        formulation: FormulationPoint,
        vial_coord: Tuple[str, str, int],
        *,
        canonical_format: str,
        total_vol: float,
        dispense_constraints: FormulationConstraints,
        min_pip_uL: float,
        sol_limit: Optional[float],
        deck_slot: int,
        effective_asp_rate: float,
        effective_disp_rate: float,
    ) -> Tuple[RoboticVial, bool, bool]:
        """Compute volumetric dispensing steps and safety warnings for a single vial."""
        vial_id, row, col = vial_coord
        vial_warns: List[str] = []
        has_low_vol_warn = False
        has_neg_water = False

        vols = compute_dispense_volumes(
            formulation.additive_conc_mM,
            formulation.salt_conc_M,
            dispense_constraints,
        )
        raw_add = float(vols["additive_stock_uL"] or 0.0)
        raw_salt = float(vols["salt_stock_uL"] or 0.0)
        raw_stock_total = raw_add + raw_salt

        if raw_stock_total > total_vol + 1e-6:
            warnings.warn(
                f"Target volume ({total_vol:g} uL) exceeded by stock components ({raw_stock_total:.2f} uL). "
                f"Marking vial {vial_id} infeasible with 0.0 uL dispense volumes to prevent overflow.",
                OversaturatedFormulationWarning,
                stacklevel=3,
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
            has_neg_water = True
        else:
            is_feasible = True
            v_add_stock = round(raw_add, 2)
            v_salt_stock = round(raw_salt, 2)

            if v_add_stock + v_salt_stock > total_vol:
                excess = round(v_add_stock + v_salt_stock - total_vol, 2)
                if v_salt_stock >= v_add_stock and v_salt_stock >= excess:
                    v_salt_stock = round(v_salt_stock - excess, 2)
                elif v_add_stock >= excess:
                    v_add_stock = round(v_add_stock - excess, 2)

            v_water = round(calculate_diluent_volume([v_add_stock, v_salt_stock], total_vol, strict=True), 2)
            raw_water = max(0.0, float(vols["water_uL"] if vols["water_uL"] is not None else total_vol - raw_stock_total))

            pip_warns = self._check_pipette_floor_warnings(
                formulation,
                raw_add,
                raw_salt,
                raw_water,
                v_add_stock,
                v_salt_stock,
                v_water,
                min_pip_uL,
            )
            if pip_warns:
                vial_warns.extend(pip_warns)
                has_low_vol_warn = True

        if sol_limit is not None and sol_limit > 0.0 and formulation.additive_conc_mM > 0.75 * sol_limit:
            vial_warns.append(
                f"Solubility risk alert: Additive concentration ({formulation.additive_conc_mM:.1f} mM) "
                f"exceeds 75% of saturation limit ({sol_limit:.1f} mM); "
                f"risk of crystallization during storage."
            )

        vial = RoboticVial(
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
        return vial, has_low_vol_warn, has_neg_water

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
        """
        canonical_format, _, cols_per_row, default_vol_uL = normalize_rack_format(rack_format)

        if isinstance(initial_vial_offset, bool) or not isinstance(initial_vial_offset, int) or initial_vial_offset < 0:
            raise ValueError(f"initial_vial_offset must be a non-negative integer, got {initial_vial_offset!r}")
        if isinstance(deck_slot, bool) or not isinstance(deck_slot, int) or deck_slot < 1:
            raise ValueError(f"deck_slot must be an integer >= 1, got {deck_slot!r}")

        min_pip_uL = validate_finite_float(min_pipette_uL, "min_pipette_uL", allow_zero=True)
        total_vol = (
            default_vol_uL
            if total_volume_uL is None
            else validate_finite_float(total_volume_uL, "total_volume_uL", allow_zero=False)
        )
        if aspiration_rate_ul_s is not None:
            validate_finite_float(aspiration_rate_ul_s, "aspiration_rate_ul_s", allow_zero=False)
        if dispense_rate_ul_s is not None:
            validate_finite_float(dispense_rate_ul_s, "dispense_rate_ul_s", allow_zero=False)

        coords = self._resolve_vial_coords(
            canonical_format=canonical_format,
            cols_per_row=cols_per_row,
            count=len(plan.formulations),
            initial_vial_offset=initial_vial_offset,
            existing_vials=existing_vials,
        )

        resolved_round = getattr(plan, "iteration_round", 0) if iteration_round is None else iteration_round
        target_salt = plan.target_electrolyte_salt
        profile = self.profiles.get(target_salt, self.profiles["ZnSO4"])

        (
            add_stock,
            salt_stock,
            sol_limit,
            max_add_conc,
            max_salt_conc,
            requires_cosolvent_or_solid_dosing,
            stock_warnings,
        ) = self._size_stock_concentrations(plan, profile, salt_stock_conc_M, additive_stock_conc_mM)

        salt_stock_name = f"{target_salt} stock solution ({_format_molarity(salt_stock)} M)"
        effective_asp_rate, effective_disp_rate, visc_warnings = self._evaluate_viscosity_and_rates(
            target_salt=target_salt,
            max_salt_conc=max_salt_conc,
            salt_stock=salt_stock,
            functional_groups=plan.anchor.functional_groups,
            aspiration_rate_ul_s=aspiration_rate_ul_s,
            dispense_rate_ul_s=dispense_rate_ul_s,
        )

        schedule_warnings: List[str] = [*stock_warnings, *visc_warnings]
        dispense_constraints = FormulationConstraints(
            additive_min_mM=0.0,
            additive_max_mM=max(max_add_conc, 1.0),
            salt_min_M=0.0,
            salt_max_M=max(max_salt_conc, 1.0),
            additive_stock_conc_mM=add_stock,
            salt_stock_conc_M=salt_stock,
            total_volume_uL=total_vol,
            min_pipette_uL=min_pip_uL,
            enforce_stock_balance=False,
            enforce_min_pipette=False,
        )

        vials: List[RoboticVial] = []
        has_low_volume_warning = False
        has_negative_water = False

        for formulation, coord in zip(plan.formulations, coords):
            vial, low_vol, neg_water = self._compute_vial_dispense(
                formulation,
                coord,
                canonical_format=canonical_format,
                total_vol=total_vol,
                dispense_constraints=dispense_constraints,
                min_pip_uL=min_pip_uL,
                sol_limit=sol_limit,
                deck_slot=deck_slot,
                effective_asp_rate=effective_asp_rate,
                effective_disp_rate=effective_disp_rate,
            )
            vials.append(vial)
            has_low_volume_warning = has_low_volume_warning or low_vol
            has_negative_water = has_negative_water or neg_water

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
            iteration_round=resolved_round,
        )
