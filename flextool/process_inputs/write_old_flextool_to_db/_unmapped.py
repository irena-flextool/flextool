"""FT2 inputs the importer does not translate: the tables of read and unread columns, the per-input checks and
:func:`_collect_unmapped`.

Part of :mod:`flextool.process_inputs.write_old_flextool_to_db` (see the package docstring)."""

from __future__ import annotations

from typing import Any

from flextool.process_inputs.read_old_flextool import (
    OldFlexToolData,
    SensitivityOverride,
    UncachedFormula,
)
from flextool.process_inputs.write_old_flextool_to_db._report import (
    UnmappedItem,
)
from flextool.process_inputs.write_old_flextool_to_db._helpers import (
    _get_master_param,
    _get_unit_name,
    _get_unit_type_param,
    _needs_charger_discharger,
    _norm_key,
    _positive,
    _unit_flag,
)
from flextool.process_inputs.write_old_flextool_to_db._units import (
    _GENERATION_LIMITS,
)


# ---------------------------------------------------------------------------
# Inputs the importer does not translate (reported, never silently dropped)
# ---------------------------------------------------------------------------

#: master parameters the importer reads (normalised names).
_MASTER_MAPPED = frozenset({
    "co2 cost", "loss of load penalty", "loss of reserves penalty",
    "lack of inertia penalty", "lack of capacity penalty",
    "time period duration", "use capacity margin", "use online", "use ramps",
    "use non synchronous", "use inertia limit", "mode invest", "mode dispatch",
})

#: unit_type parameters the importer reads, or need not read (annuity: FT4
#: computes it from interest and lifetime; :func:`_annuity_mismatch_items`
#: reports an FT2 annuity that is not that value).
_UNIT_TYPE_MAPPED = frozenset({
    "efficiency", "min load", "eff at min load", "ramp up (p.u. per min)",
    "ramp down (p.u. per min)", "o&m cost/mwh", "availability", "max reserve",
    "inertia constant (mws/mw)", "fixed cost/kw/year", "inv.cost/kw",
    "inv.cost/kwh", "fixed kw/kwh ratio", "startup cost", "min uptime (h)",
    "min downtime (h)", "eff charge", "self discharge loss", "lifetime",
    "interest", "annuity", "non synchronous",
})

#: ``units`` columns kept in ``extra_params`` that the importer reads.
_UNITS_EXTRA_MAPPED = frozenset(column for column, _, _ in _GENERATION_LIMITS)

#: ``ts_unit`` parameters the importer reads.
_TS_UNIT_MAPPED = frozenset({"efficiency"} | {p for _, p, _ in _GENERATION_LIMITS})

#: Known FT2 inputs without an FT4 counterpart the v56 importer can write.
#: (sheet, normalised column) → plain-language reason with what to do.
_UNMAPPED: dict[tuple[str, str], str] = {
    ("master", "curtailment penalty"): (
        "FlexTool 2 charges this price for each MWh of wind, solar or inflow "
        "energy that is curtailed. FlexTool 4 has no curtailment cost, so "
        "curtailment is free there. Nothing to set; expect more curtailment "
        "where FlexTool 2 avoided it because of the cost."
    ),
    ("master", "reserve duration"): (
        "FlexTool 2 lets a storage hold reserve only while it has energy for "
        "this many hours. The import cannot write this. To keep it, set "
        "reserve_duration on the reserve__upDown__group entity of each "
        "reserve in FlexTool 4 by hand."
    ),
    ("unit_type", "conversion eff"): (
        "FlexTool 2 uses it as the output / input ratio of a unit that takes "
        "its input from a node (for example the COP of a heat pump). Not "
        "carried over: set the FlexTool 4 unit's efficiency to this value by "
        "hand (where the unit has no efficiency time series)."
    ),
    ("unit_type", "availability"): (
        "FlexTool 2 uses availability only in the capacity margin: a unit "
        "counts there with availability x capacity. It does not reduce the "
        "unit's generation. FlexTool 4 has no input for a unit's share in the "
        "capacity margin, so the import leaves availability out: generation "
        "is as in FlexTool 2, but in the capacity margin these units count "
        "with their full capacity. This matters only when the capacity margin "
        "is used; then raise the group's capacity_margin_absolute by the "
        "capacity the availability took away, or lower the units' capacity by "
        "hand."
    ),
    ("units", "use min online"): (
        "FlexTool 2 keeps at least the ts_unit 'min_online' share of the "
        "capacity online. FlexTool 4 has no time series for the minimum "
        "online capacity, so the unit can go offline there. To keep a "
        "minimum, give the unit a lower_limit profile on its output by hand "
        "(it limits the generation, not the online capacity)."
    ),
    ("units", "fueluse increase eq x output2"): (
        "FlexTool 2's model (the fuel use equation in flexModel.mod) adds "
        "this fuel only when output2 is on the unit's own output node, so in "
        "this workbook it adds no fuel in FlexTool 2 either, and the import "
        "ignores it. Nothing to do, unless your FlexTool 2 version did add "
        "the fuel: then compare the fuel use of the unit."
    ),
    ("gridNode", "import (mwh)"): (
        "FlexTool 2 adds the ts_import series, scaled to this annual energy, "
        "to the node. Not carried over, so the node gets no import. To keep "
        "it, add the import as a positive inflow of the node by hand (or as "
        "a unit with a fixed profile)."
    ),
}

_GENERIC_REASON = (
    "the importer does not read this column, so it is not in the FlexTool 4 "
    "model. Check whether it matters for your study; if it does, set the "
    "FlexTool 4 counterpart by hand."
)

#: Relative difference above which two time scalings count as different.
_SCALING_TOLERANCE = 0.01


def _is_cosmetic(column: str) -> bool:
    """Output-only FT2 columns (printing, colours): nothing to translate."""
    return column.startswith("print") or column.startswith("color")


def _nonzero(value: Any) -> bool:
    return value is not None and value != 0 and value != ""


def _time_in_years_item(data: OldFlexToolData) -> UnmappedItem | None:
    """``time_in_years`` that differs from the hours the time series covers.

    FT2 (``flexModel.mod``): ``time_in_use_in_years = |time_in_use| / |time|
    × time_in_years`` and ``scale_to_annual = (time_period_duration / 60) /
    time_in_use_in_years`` multiplies the operating costs (fuel, CO2, O&M,
    start-ups and every penalty) in the objective; investment annuities and
    fixed costs are annual and not scaled.  FT4 scales the operating costs of
    a period by ``1 / period_share`` with ``period_share = Σ step_duration /
    8760``.  Per MW in a step in use the two weights are
    ``dur·|time| / (|time_in_use|·time_in_years)`` (FT2) and
    ``8760 / |time_in_use|`` (FT4), so they agree exactly when
    ``time_in_years = |time| × dur / 8760``.  FT4 derives ``period_share``
    from the step durations only (``timeset_weights`` and representative
    period weights are normalised), so it has no input for this: report it.
    """
    tiy = _get_master_param(data, "time in years", default=1.0)
    n_steps = len(data.time_steps)
    if not n_steps or not tiy or tiy <= 0:
        return None
    duration = _get_master_param(data, "time period duration")
    duration_h = duration / 60.0 if duration > 0 else 1.0
    covered = n_steps * duration_h / 8760.0
    factor = tiy / covered
    if abs(factor - 1.0) <= _SCALING_TOLERANCE:
        return None
    heavier = "more" if factor > 1 else "less"
    return UnmappedItem(
        "master", f"time_in_years = {tiy:g}", [],
        f"FlexTool 2 counts the {n_steps} time steps of {duration_h:g} h as "
        f"{tiy:g} year(s), but they cover {covered:.4g} year(s). FlexTool 4 "
        "always uses the hours the time steps cover and scales their "
        "operating costs (fuel, CO2, O&M, start-ups, penalties) to a full "
        f"year. So FlexTool 4 weighs the operating costs {factor:.4g} times "
        f"as much as FlexTool 2 did ({heavier} than FlexTool 2), compared with "
        "the investment and fixed costs, and it will choose other "
        "investments. FlexTool 4 has no input that changes this. To get "
        "FlexTool 2's balance, multiply the investment and fixed costs "
        "(invest_cost and fixed_cost of the units and connections, "
        f"invest_cost_energy and fixed_cost_energy of the storages) by {factor:.4g}; the reported investment and fixed costs are "
        f"then {factor:.4g} times FlexTool 2's.",
    )


def _profile_scaling_items(data: OldFlexToolData) -> list[UnmappedItem]:
    """cf and inflow profiles that FT2 rescales over the time steps in use.

    FT2 (``flexModel.mod`` ``p_scaleCf`` / ``p_scaleInflow``) multiplies a
    capacity factor or inflow series by ``mean over the whole series / mean
    over the steps in use``, so a sample of the year keeps the annual mean.
    FT4 uses the values as they are.  The steps in use are those of the run:
    ``in_use_invest`` in an investment run, ``in_use`` in a dispatch run.
    """
    steps = data.time_steps
    runs: list[tuple[str, set[str]]] = []
    if _get_master_param(data, "mode invest") == 1:
        runs.append(("investment", {t.time_id for t in steps if t.in_use_invest}))
    if _get_master_param(data, "mode dispatch") == 1 or not runs:
        runs.append(("dispatch", {t.time_id for t in steps if t.in_use}))
    items: list[UnmappedItem] = []
    for sheet, kind, profiles in (("ts_cf", "capacity factor", data.cf_profiles),
                                  ("ts_inflow", "inflow", data.inflow_profiles)):
        for profile in profiles:
            values = list(profile.data.values())
            if not values or not sum(values):
                continue
            mean_all = sum(values) / len(values)
            factors: dict[str, str] = {}
            for run, in_use in runs:
                used = [v for t, v in profile.data.items() if t in in_use]
                if not used or len(used) == len(values) or not sum(used):
                    continue
                factor = mean_all / (sum(used) / len(used))
                if abs(factor - 1.0) > _SCALING_TOLERANCE:
                    factors[run] = f"{factor:.4g}"
            if factors:
                if len(factors) > 1 and len(set(factors.values())) == 1:
                    by = f"{next(iter(factors.values()))} in both runs"
                else:
                    by = " and ".join(f"{f} in the {run} run"
                                      for run, f in factors.items())
                items.append(UnmappedItem(
                    sheet, profile.name, [],
                    f"FlexTool 2 multiplies this {kind} series by "
                    f"{by}, so that its mean over the time "
                    "steps in use equals its mean over the whole series. "
                    "FlexTool 4 uses the values as they are, so this source "
                    "gives a different amount of energy. To match FlexTool 2, "
                    "multiply the FlexTool 4 profile (or inflow) by that "
                    "factor.",
                ))
    return items


def _availability_item(data: OldFlexToolData) -> UnmappedItem | None:
    """Units whose FT2 ``availability`` < 1 (FT2: capacity margin only)."""
    names = []
    for unit in data.units:
        if unit.cf_profile:
            continue  # FT2 counts a cf unit by its generation, not availability
        avail = _get_unit_type_param(data, unit, "availability")
        if avail is not None and avail < 1.0:
            names.append(f"{_get_unit_name(unit)} {avail:g}")
    if not names:
        return None
    return UnmappedItem("unit_type", "availability", names,
                        _UNMAPPED[("unit_type", "availability")])


_INVESTED_CAPACITY_REASON = (
    "imported as existing capacity (added to 'capacity'), so it is in "
    "every solve, as in FlexTool 2. FlexTool 2 also adds its investment "
    "annuity to the total cost; FlexTool 4 does not, so the FlexTool 4 "
    "total cost is lower by that fixed amount. The dispatch and the other "
    "investments are the same. Nothing to do, unless you compare total "
    "costs."
)


def ft2_annuity(interest: float, lifetime: float) -> float:
    """FT2's annuity factor, ``-PMT(interest, lifetime, 1)`` in its workbook: ``r / (1 - (1 + r)^-n)``, and
    ``1 / n`` at an interest of 0 (Excel's PMT at rate 0).  FlexTool 4 sizes its annuity of ``discount_rate`` and
    ``lifetime`` so the payments are worth the investment cost at the rate (at the default
    ``discount_offset_investment`` 0, FT2's factor divided by ``1 + interest``), so the importer maps ``interest`` to
    ``discount_rate`` (0 included) and drops the column."""
    if abs(interest) < 1e-9:
        return 1.0 / lifetime
    return interest / (1.0 - (1.0 + interest) ** -lifetime)


_ANNUITY_MISMATCH_REASON = (
    "The annuity in the workbook is not the one its interest and lifetime "
    "give, so it was typed over the formula. FlexTool 4 computes the annuity "
    "from 'interest' (as discount_rate) and 'lifetime' and ignores this "
    "column, so the investment costs differ from FlexTool 2. Set the interest "
    "or the lifetime to give the annuity you meant."
)


def _annuity_mismatch_items(data: OldFlexToolData) -> list[UnmappedItem]:
    """An FT2 ``annuity`` that differs from :func:`ft2_annuity` of its ``interest`` and ``lifetime`` (a value typed
    over the workbook formula): FT4 uses only interest and lifetime.  A blank annuity, interest or lifetime is not
    checked."""
    def mismatch(annuity: Any, interest: Any, lifetime: Any) -> bool:
        if not all(isinstance(v, (int, float)) for v in (annuity, interest, lifetime)) or lifetime <= 0:
            return False
        expected = ft2_annuity(float(interest), float(lifetime))
        return abs(float(annuity) - expected) > 1e-6 * max(1.0, abs(expected))

    items = []
    types = [ut.name for ut in data.unit_types
             if mismatch(ut.params.get("annuity"), ut.params.get("interest"), ut.params.get("lifetime"))]
    if types:
        items.append(UnmappedItem("unit_type", "annuity", types, _ANNUITY_MISMATCH_REASON))
    conns = [f"{c.node1}_{c.node2}" for c in data.connections if mismatch(c.annuity, c.interest, c.lifetime)]
    if conns:
        items.append(UnmappedItem("nodeNode", "annuity", conns, _ANNUITY_MISMATCH_REASON))
    return items


_UNCACHED_FORMULA_REASON = (
    "these cells hold a formula without a stored value: the workbook was saved without Excel calculating it "
    "(for example written by a script), so the import read them as empty. Open the workbook in Excel, save it, "
    "and import again."
)


def uncached_formula_items(found: list[UncachedFormula]) -> list[UnmappedItem]:
    """One report line per sheet and column of formula cells without a stored value, naming each cell and its
    formula (:func:`~flextool.process_inputs.read_old_flextool.uncached_formulas`)."""
    by_column: dict[tuple[str, str], list[str]] = {}
    for cell in found:
        # The sensitivity sheet's first row is a section header, not the column's.
        header = None if cell.sheet == "Sensitivity definitions" else cell.header
        by_column.setdefault((cell.sheet, header or f"column {cell.cell.rstrip('0123456789')}"),
                             []).append(f"{cell.cell} ({cell.formula})")
    return [UnmappedItem(sheet, column, cells, _UNCACHED_FORMULA_REASON)
            for (sheet, column), cells in by_column.items()]


def _invested_capacity_items(data: OldFlexToolData) -> list[UnmappedItem]:
    """FT2 ``invested capacity (MW)`` / ``invested storage (MWh)``: imported as
    existing capacity (:func:`_ft2_capacity`); FT2 adds its annuity to the
    objective as a constant, FT4 does not.  Only where that annuity is not 0
    (an investment cost is given)."""
    items = []
    units_mw = [_get_unit_name(u) for u in data.units
                if _positive(u.invested_capacity_mw)
                and _positive(_get_unit_type_param(data, u, "inv.cost/kw"))]
    units_mwh = [_get_unit_name(u) for u in data.units
                 if _positive(u.invested_storage_mwh)
                 and _positive(_get_unit_type_param(data, u, "inv.cost/kwh"))]
    conns = [f"{c.node1}_{c.node2}" for c in data.connections
             if _positive(c.invested_capacity_mw) and _positive(c.invest_cost_per_kw)]
    for sheet, column, names in (("units", "invested capacity (MW)", units_mw),
                                 ("units", "invested storage (MWh)", units_mwh),
                                 ("nodeNode", "invested capacity (MW)", conns)):
        if names:
            items.append(UnmappedItem(sheet, column, names, _INVESTED_CAPACITY_REASON))
    return items


def _sensitivity_invested_capacity_items(
    sensitivities: dict[str, list[SensitivityOverride]], data: OldFlexToolData,
) -> list[UnmappedItem]:
    """:func:`_invested_capacity_items` for the invested capacity a
    sensitivity gives (the base import reports its own): an override > 0 of
    an entity with an investment cost (the scenario's unit_type / nodeNode
    cost override, else the base cost)."""
    found: dict[tuple[str, str], list[str]] = {}
    for scenario, overrides in sensitivities.items():
        for ov in overrides:
            param = ov.param_name.lower()
            if not _positive(ov.value) or "invested" not in param:
                continue
            if ov.section == "units":
                unit_type = ov.entity_ids.get("unittype")
                unit = next((u for u in data.units if u.unit_type == unit_type
                             and u.output_node == ov.entity_ids.get("output node")), None)
                if unit is None:
                    continue
                storage = "invested storage" in param
                cost_column = "inv.cost/kwh" if storage else "inv.cost/kw"
                cost = _get_unit_type_param(data, unit, cost_column)
                for other in overrides:
                    if (other.section == "unit_type"
                            and other.entity_ids.get("unit type") == unit_type
                            and _norm_key(other.param_name) == cost_column):
                        cost = other.value
                key = ("units", "invested storage (MWh)" if storage
                       else "invested capacity (MW)")
                name = _get_unit_name(unit)
            elif ov.section == "nodeNode" and "invested capacity" in param:
                node1, node2 = ov.entity_ids.get("node1"), ov.entity_ids.get("node2")
                conn = next((c for c in data.connections
                             if c.node1 == node1 and c.node2 == node2), None)
                cost = None if conn is None else conn.invest_cost_per_kw
                for other in overrides:
                    if (other.section == "nodeNode"
                            and other.entity_ids.get("node1") == node1
                            and other.entity_ids.get("node2") == node2
                            and ("inv.cost/kw" in other.param_name.lower()
                                 or "inv cost" in other.param_name.lower())):
                        cost = other.value
                key = ("nodeNode", "invested capacity (MW)")
                name = f"{node1}_{node2}"
            else:
                continue
            if _positive(cost):
                found.setdefault(key, []).append(f"{name} [{scenario}]")
    return [UnmappedItem(f"Sensitivity definitions / {sheet}", column, names,
                         _INVESTED_CAPACITY_REASON)
            for (sheet, column), names in found.items()]


def _collect_unmapped(data: OldFlexToolData) -> list[UnmappedItem]:
    """Every non-empty FT2 input the importer does not translate, by entity."""
    found: dict[tuple[str, str], UnmappedItem] = {}

    def note(sheet: str, column: str, entity: str | None,
             label: str | None = None) -> None:
        item = found.get((sheet, column))
        if item is None:
            item = found[(sheet, column)] = UnmappedItem(
                sheet, label or column, [],
                _UNMAPPED.get((sheet, column), _GENERIC_REASON))
        if entity is not None and entity not in item.entities:
            item.entities.append(entity)

    for key, value in data.master.params.items():
        column = _norm_key(key)
        if column in _MASTER_MAPPED or column == "time in years" or _is_cosmetic(column):
            continue
        if _nonzero(value):
            note("master", column, None)

    for ut in data.unit_types:
        for key, value in ut.params.items():
            column = _norm_key(key)
            if column in _UNIT_TYPE_MAPPED or _is_cosmetic(column):
                continue
            if _nonzero(value):
                note("unit_type", column, ut.name)

    for unit in data.units:
        name = _get_unit_name(unit)
        for key, value in unit.extra_params.items():
            column = _norm_key(key)
            if column in _UNITS_EXTRA_MAPPED or _is_cosmetic(column):
                continue
            if _nonzero(value):
                note("units", column, name)
        if _nonzero(unit.fueluse_increase_eq):
            note("units", "fueluse increase eq x output2", name)
        if _needs_charger_discharger(unit, data):
            for column, _, _ in _GENERATION_LIMITS:
                if _unit_flag(unit, column):
                    found.setdefault(("units", column + " (storage)"), UnmappedItem(
                        "units", column, [],
                        "the import does not carry the generation limits of a "
                        "storage unit (it becomes a charger and a discharger "
                        "in FlexTool 4). To keep the limit, give the "
                        "discharger a profile on its output node by hand.",
                    )).entities.append(name)

    for uts in data.unit_ts:
        param = _norm_key(uts.param_name).replace(" ", "_")
        # min_online: FT2 reads it only with the unit's 'use min online' flag,
        # and that flag is reported above (its reason covers the series).
        if param in _TS_UNIT_MAPPED or param == "min_online":
            continue
        if any(_nonzero(v) for v in uts.data.values()):
            note("ts_unit", uts.param_name,
                 f"{uts.grid}/{uts.node}/{uts.unit}")

    for gn in data.grid_nodes:
        if _nonzero(gn.import_mwh):
            note("gridNode", "import (mwh)", gn.node, label="import (MWh)")

    items = list(found.values())
    availability = _availability_item(data)
    if availability is not None:
        items.append(availability)
    items.extend(_profile_scaling_items(data))
    items.extend(_invested_capacity_items(data))
    items.extend(_annuity_mismatch_items(data))
    items.extend(uncached_formula_items(data.uncached_formulas))
    # time_in_years first: it changes the balance of every cost.
    tiy = _time_in_years_item(data)
    return ([tiy] if tiy is not None else []) + items
