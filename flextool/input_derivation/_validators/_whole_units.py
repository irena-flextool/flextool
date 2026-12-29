"""Capacity decided in whole units (``capacity_integrality_method`` *integer*): the entities that ask for it, and whether their
size and their own limits allow it.

A limit of an entity is in MW; a decision is k whole units of ``virtual_unitsize``, so a part of a unit in ``existing`` cannot be
retired.  An error where no k meets the entity's own minimum and maximum in a period in which a solve invests: the solve would be
infeasible.  A warning where the maximum allows no unit in any of these periods.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from flextool import run_warnings
from flextool.engine.input._lifetime_roles import (
    AGE_AT_MODEL_START,
    BUILD_YEAR,
    LIFE_EXTENSION_YEARS,
    LIFETIME_TECHNICAL,
    START_YEAR,
    existing_age,
    resolve_lifetime_method,
)
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess._reduce_detail import unit_parts
from flextool.engine.preprocess.params._existing import DIVEST_NOT_ALLOWED, INVEST_NOT_ALLOWED, LIMIT_METHODS
from flextool.input_derivation._validators._common import _effective_values, _explicit_values, _parsed_then_evict, _pv_rows
from flextool.input_derivation._validators._limits import given_limit
from flextool.input_derivation._validators._sanity import _INVEST_PAIRS, _keyed_numbers
from flextool.input_derivation._validators._time_facts import _used_solve_periods, solve_facts

#: The classes with the parameter ``capacity_integrality_method``.
WHOLE_UNIT_CLASSES: tuple[str, ...] = ("connection",)
#: What a maximum stops, by its first word.
_STOPS = {"invest": "no unit can be built", "retire": "no unit can be retired", "cumulative": "no unit can be in service"}
#: Units: 1e-9 of a unit does not decide whether a limit holds a whole one.
_EPS = 1e-9


def whole_unit_entities(src, cls: str) -> list[str]:
    """The entities of *cls* whose capacity decisions are whole units."""
    return sorted(e for e, (method, _default) in _effective_values(src, cls, "capacity_integrality_method").items()
                  if method == "integer")


def _values(src, cls: str, name: str) -> dict[str, dict[str, float]]:
    """``{entity: {period or "" for a constant: value}}``."""
    out = {pv["entity_byname"][0]: _keyed_numbers(_parsed_then_evict(pv)) for pv in _pv_rows(src, cls, name)
           if pv["type"] is not None}
    return {entity: values for entity, values in out.items() if values}


def _at(values: dict[str, float], period: str, other: float) -> float:
    return values.get(period, values.get("", other))


def _whole(mw: float, size: float) -> float:
    """The capacity of the whole units within *mw*, MW (``inf`` without a limit)."""
    return mw if math.isinf(mw) else math.floor(mw / size + _EPS) * size


def _is_whole(units: float) -> bool:
    return abs(units - round(units)) <= _EPS


def _units_between(low: float, high: float, size: float, rest: float) -> bool:
    """Whether *rest* and some whole number of units, not below 0, lie between *low* and *high* (all MW)."""
    least = max(0, math.ceil((low - rest) / size - _EPS)) if low > 0.0 else 0
    return rest + least * size <= high + _EPS * size


@dataclass(frozen=True)
class _Connection:
    """What the checks of one entity read; a period map or a constant is ``{period or "": value}``."""

    #: ``connection 'link'``.
    what: str
    invest_method: str
    #: The size of a unit, MW.
    size: float
    #: ``{limit: its values}``, MW, of the limits that the method reads.
    limits: dict[str, dict[str, float]]
    #: Units.
    existing: dict[str, float]
    #: Whether the part of a unit in ``existing`` is in service in every period of the run.
    part_stays: bool
    #: Whether capacity comes online in the period of its decision.
    no_lead_time: bool

    def rests(self, period: str) -> list[float]:
        """The part of a unit, MW, that can be in service in *period* beside the whole units.  Only whole units are retired, so the
        part that ``existing`` has stays until its lifetime ends."""
        units = _at(self.existing, period, 0.0)
        rest = 0.0 if _is_whole(units) else (units % 1.0) * self.size
        return [rest] if self.part_stays or rest == 0.0 else [rest, 0.0]

    def most_retired(self, periods: list[str]) -> float:
        """The most that can be retired, MW: the whole units of ``existing`` and those that the solves can build in *periods*."""
        most = _whole(max(self.existing.values(), default=0.0) * self.size, self.size)
        if self.invest_method in INVEST_NOT_ALLOWED:
            return most
        by_period, total = self.limits.get("invest_max_period"), self.limits.get("invest_max_total", {})
        built = _whole(_at(total, "", math.inf), self.size)
        if by_period is not None:
            built = min(built, sum(_whole(_at(by_period, d, math.inf), self.size) for d in periods))
        return most + built


def _limit_errors(c: _Connection, invest_periods: list[str], some_relaxed: bool) -> list[str]:
    """The pairs of own limits of *c* that no whole number of units meets in *invest_periods*, those of the solves that decide
    whole units, one error per pair.  With *some_relaxed* other solves of the run decide any size: only the limits of one period's
    investments are then those of whole units alone."""
    errors = []
    for low_name, high_name, word, kind in _INVEST_PAIRS:
        if low_name not in c.limits and (word != "cumulative" or high_name not in c.limits):
            continue
        if word == "invest" and kind == "period" and not c.no_lead_time:
            continue    # the limits are those of the periods in which the capacity comes online
        if some_relaxed and (word, kind) != ("invest", "period"):
            continue
        lows, highs = c.limits.get(low_name, {}), c.limits.get(high_name, {})
        for period in [""] if kind == "total" else invest_periods:
            low, own_high = _at(lows, period, 0.0), _at(highs, period, math.inf)
            if low > own_high:
                continue    # an error of its own (validate_basic_sanity)
            high, limit, rests = own_high, f"{high_name} {own_high:g} MW", [0.0]
            if word == "retire" and c.most_retired(invest_periods) < high:
                high = c.most_retired(invest_periods)
                limit = f"the {high:g} MW that whole units of existing" + (
                    "" if c.invest_method in INVEST_NOT_ALLOWED else " and of what can be built") + " allow to retire"
            elif word == "cumulative":
                rests = c.rests(period)
            if any(_units_between(low, high, c.size, rest) for rest in rests):
                continue
            beside = (f", beside the {rests[0]:g} MW of existing that are a part of a unit and cannot be retired,"
                      if len(rests) == 1 and rests[0] > 0.0 else "")
            between = f"between {low_name} {low:g} MW and {limit}" if low > 0.0 else f"within {limit}"
            errors.append(
                f"{c.what} has capacity_integrality_method integer and units of {c.size:g} MW (virtual_unitsize), but no whole number "
                f"of units{beside} is {between}{f' in period {period}' if period else ''}. Change the "
                "limits, existing or virtual_unitsize, or use linear.")
            break
    return errors


def _run_years(src) -> float:
    """The years that the periods of the scenario represent together, at most."""
    years: dict[str, float] = dict.fromkeys(_used_solve_periods(src), 1.0)
    for values in _values(src, "solve", "years_represented").values():
        for period, value in values.items():
            years[period] = max(years.get(period, 0.0), value)
    return sum(years.values())


def _existing_stays(src, cls: str, existing: dict[str, dict[str, float]]) -> set[str]:
    """The entities whose ``existing`` is in service in the whole run: given per period, renewed at its end of life
    (*reinvest_automatic*), or with a lifetime past the end of the run."""
    methods = _effective_values(src, cls, "lifetime_method")
    lifetimes, ages, built = (_values(src, cls, name) for name in (LIFETIME_TECHNICAL, AGE_AT_MODEL_START, BUILD_YEAR))
    start = next((values[""] for values in _values(src, "model", START_YEAR).values() if "" in values), None)
    run_years = _run_years(src)

    def stays(entity: str) -> bool:
        if "" not in existing[entity]:
            return True
        lifetime = min(lifetimes.get(entity, {"": 0.0}).values())
        if resolve_lifetime_method(methods.get(entity, (None,))[0], entity in lifetimes) == "reinvest_automatic":
            return True
        age, _error = existing_age(ages.get(entity, {}).get(""), built.get(entity, {}).get(""), start)
        return lifetime - age >= run_years

    return {entity for entity in existing if stays(entity)}


def validate_whole_units(src) -> None:
    """The errors of :func:`_limit_errors` and of a missing ``virtual_unitsize`` for the entities whose capacity can be decided
    (``invest_method``, life extension), in one :class:`FlexToolConfigError`; W-0232 for a maximum below one unit."""
    errors: list[str] = []
    for cls in WHOLE_UNIT_CLASSES:
        names = whole_unit_entities(src, cls)
        if not names:
            continue
        methods = {e: m for e, (m, _default) in _effective_values(src, cls, "invest_method").items()}
        extended = given_limit(src, cls, LIFE_EXTENSION_YEARS).own
        sizes = {e: v[0] for e, v in _explicit_values(getattr(src, "_db", src), cls, "virtual_unitsize").items() if v}
        existing = _values(src, cls, "existing")
        stays = _existing_stays(src, cls, existing)
        lead_times = given_limit(src, cls, "construction_lead_time").own
        limits = {name: _values(src, cls, name) for pair in _INVEST_PAIRS for name in pair[:2]}
        investing = solve_facts(src).invest_periods
        relaxed = {solve for solve, (value, _default) in _effective_values(src, "solve", "reduce_unit_detail_method").items()
                   if solve in investing and "integers" in unit_parts(value)}
        invest_periods = sorted(set().union(*(periods for solve, periods in investing.items() if solve not in relaxed)))
        for entity in names:
            method = methods.get(entity, "not_allowed")
            if method in INVEST_NOT_ALLOWED and method in DIVEST_NOT_ALLOWED and entity not in extended:
                continue
            what, size = f"{cls} '{entity}'", sizes.get(entity, 0.0)
            if size <= 0.0:
                errors.append(f"{what} has capacity_integrality_method integer, which needs the size of one unit: give it a "
                              "virtual_unitsize above 0 (existing is then a number of units), or use linear.")
                continue
            if not invest_periods:
                continue
            own = {name: values[entity] for name, values in limits.items() if entity in values and method in LIMIT_METHODS[name]}
            found = _limit_errors(_Connection(what, method, size, own, existing.get(entity, {}), entity in stays,
                                              entity not in lead_times), invest_periods, bool(relaxed))
            errors += found
            if found:
                continue
            for _low, name, word, kind in _INVEST_PAIRS:
                most = max(_at(own[name], period, 0.0) for period in ([""] if kind == "total" else invest_periods)) if name in own else 0.0
                if 0.0 < most < size * (1.0 - _EPS):
                    run_warnings.warn("W-0232", entity, cls=cls, details={
                        entity: f"{name} is at most {most:g} MW, one unit is {size:g} MW: {_STOPS[word]}"})
    if errors:
        raise FlexToolConfigError("Capacity in whole units:\n  " + "\n  ".join(errors))


def validate_one_new_unit(src, cls: str, names: set[str]) -> None:
    """Raise :class:`FlexToolConfigError` for the new AC lines *names* with a minimum of a period above one unit: they can have one at
    most, because their ``reactance`` is that of one unit."""
    if not names:
        return
    methods = {e: m for e, (m, _default) in _effective_values(src, cls, "invest_method").items()}
    sizes = {e: v[0] for e, v in _explicit_values(getattr(src, "_db", src), cls, "virtual_unitsize").items() if v}
    errors = []
    for limit in ("invest_min_period", "cumulative_min_capacity"):
        for entity, values in sorted(_values(src, cls, limit).items()):
            if entity in names and methods.get(entity) in LIMIT_METHODS[limit] and max(values.values()) > sizes[entity] * (1.0 + _EPS):
                errors.append(f"{cls} '{entity}' has {limit} {max(values.values()):g} MW, but a new AC line (modelled with the DC power flow) "
                              f"with capacity_integrality_method integer is built as one unit of {sizes[entity]:g} MW (virtual_unitsize), whose "
                              "reactance it has. Give each circuit as a connection of its own, or raise virtual_unitsize.")
    if errors:
        raise FlexToolConfigError("Capacity in whole units:\n  " + "\n  ".join(errors))
