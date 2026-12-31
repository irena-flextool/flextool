"""Capacity decided in whole units (``capacity_integrality_method`` *integer*): the entities that ask for it, and whether their
size and their own limits allow it.

A limit of an entity is in MW; a decision is k whole units of ``virtual_unitsize``, so a part of a unit in ``existing`` cannot be
retired.  An error where no k meets the entity's own minimum and maximum in a period in which a solve invests: the solve would be
infeasible.  A warning where the maximum allows no unit in any of these periods.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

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
from flextool.engine.preprocess._reduce_detail import network_parts
from flextool.engine.preprocess.params._existing import DIVEST_NOT_ALLOWED, INVEST_NOT_ALLOWED, LIMIT_METHODS
from flextool.input_derivation._validators._common import chosen, keyed_numbers, numbers_of
from flextool.input_derivation._validators._limits import given_limit
from flextool.input_derivation._validators._sanity import _INVEST_PAIRS
from flextool.input_derivation._validators._time_facts import TimeFacts, rows

if TYPE_CHECKING:
    from flextool.input_data import InputData

#: The classes with the parameter ``capacity_integrality_method``.
WHOLE_UNIT_CLASSES: tuple[str, ...] = ("connection",)
#: What a maximum stops, by its first word.
_STOPS = {"invest": "no unit can be built", "retire": "no unit can be retired", "cumulative": "no unit can be in service"}
#: Units: 1e-9 of a unit does not decide whether a limit holds a whole one.
_EPS = 1e-9


def whole_unit_entities(data: InputData, cls: str) -> list[str]:
    """The entities of *cls* whose capacity decisions are whole units."""
    return sorted(e for e, (method, _default) in chosen(data, cls, "capacity_integrality_method").items()
                  if method == "integer")


def _values(data: InputData, cls: str, name: str) -> dict[str, dict[str, float]]:
    """``{entity: {period or "" for a constant: value}}``."""
    out = {entity: keyed_numbers(value) for (entity,), _, value in rows(data.values(cls, name))}
    return {entity: values for entity, values in out.items() if values}


def _unit_sizes(data: InputData, cls: str) -> dict[str, float]:
    return {entity: sizes[0] for (entity,), sizes in numbers_of(data.values(cls, "virtual_unitsize")).items()}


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


def _run_years(data: InputData, facts: TimeFacts) -> float:
    """The years that the periods of the scenario represent together, at most."""
    years: dict[str, float] = dict.fromkeys(facts.used_solve_periods, 1.0)
    for values in _values(data, "solve", "years_represented").values():
        for period, value in values.items():
            years[period] = max(years.get(period, 0.0), value)
    return sum(years.values())


def _existing_stays(data: InputData, facts: TimeFacts, cls: str, existing: dict[str, dict[str, float]]) -> set[str]:
    """The entities whose ``existing`` is in service in the whole run: given per period, renewed at its end of life
    (*reinvest_automatic*), or with a lifetime past the end of the run."""
    methods = chosen(data, cls, "lifetime_method")
    lifetimes, ages, built = (_values(data, cls, name) for name in (LIFETIME_TECHNICAL, AGE_AT_MODEL_START, BUILD_YEAR))
    start = next((values[""] for values in _values(data, "model", START_YEAR).values() if "" in values), None)
    run_years = _run_years(data, facts)

    def stays(entity: str) -> bool:
        if "" not in existing[entity]:
            return True
        lifetime = min(lifetimes.get(entity, {"": 0.0}).values())
        if resolve_lifetime_method(methods.get(entity, (None,))[0], entity in lifetimes) == "reinvest_automatic":
            return True
        age, _error = existing_age(ages.get(entity, {}).get(""), built.get(entity, {}).get(""), start)
        return lifetime - age >= run_years

    return {entity for entity in existing if stays(entity)}


def validate_whole_units(data: InputData, facts: TimeFacts) -> None:
    """The errors of :func:`_limit_errors` and of a missing ``virtual_unitsize`` for the entities whose capacity can be decided
    (``invest_method``, life extension), in one :class:`FlexToolConfigError`; W-0232 for a maximum below one unit."""
    errors: list[str] = []
    for cls in WHOLE_UNIT_CLASSES:
        names = whole_unit_entities(data, cls)
        if not names:
            continue
        methods = {e: m for e, (m, _default) in chosen(data, cls, "invest_method").items()}
        extended = given_limit(data, cls, LIFE_EXTENSION_YEARS).own
        sizes = _unit_sizes(data, cls)
        existing = _values(data, cls, "existing")
        stays = _existing_stays(data, facts, cls, existing)
        lead_times = given_limit(data, cls, "construction_lead_time").own
        limits = {name: _values(data, cls, name) for pair in _INVEST_PAIRS for name in pair[:2]}
        investing = facts.solves.invest_periods
        relaxed = {solve for solve, (value, _default) in chosen(data, "solve", "reduce_network_detail_method").items()
                   if solve in investing and "whole_units" in network_parts(value)}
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


def _can_be_built_again(data: InputData, facts: TimeFacts, cls: str, names: set[str], methods: dict[str, str]) -> set[str]:
    """Those of *names* whose unit can go, by retirement or at the end of its life in the run, so that a later solve period builds another."""
    lifetimes = _values(data, cls, LIFETIME_TECHNICAL)
    lifetime_methods = chosen(data, cls, "lifetime_method")
    run_years = _run_years(data, facts)

    def ends(entity: str) -> bool:
        return (resolve_lifetime_method(lifetime_methods.get(entity, (None,))[0], entity in lifetimes) != "reinvest_automatic"
                and min(lifetimes.get(entity, {"": 0.0}).values()) < run_years)

    return {entity for entity in names if methods.get(entity) not in DIVEST_NOT_ALLOWED or ends(entity)}


def validate_one_new_unit(data: InputData, facts: TimeFacts, cls: str, names: set[str]) -> None:
    """The new AC lines *names* can have one unit in service at most, because their ``reactance`` is that of one unit: raise
    :class:`FlexToolConfigError` for a minimum above one unit in a period in which a solve invests, and for a minimum of the total investment that
    building the line once in each of these periods, or once where nothing takes it away, does not reach.  Note W-0415 where the limits allow more
    than one unit."""
    periods = sorted(set().union(*facts.solves.invest_periods.values()))
    if not names or not periods:
        return
    methods = {e: m for e, (m, _default) in chosen(data, cls, "invest_method").items()}
    sizes = _unit_sizes(data, cls)
    lead_times = given_limit(data, cls, "construction_lead_time").own
    again = _can_be_built_again(data, facts, cls, names, methods)
    own = {name: {e: values for e, values in _values(data, cls, name).items() if e in names and methods.get(e) in LIMIT_METHODS[name]}
           for name in ("invest_min_period", "cumulative_min_capacity", "invest_min_total",
                        "invest_max_period", "cumulative_max_capacity", "invest_max_total")}

    def most(limit: str, entity: str, other: float) -> float:
        """The largest value of the *limit* in the periods in which a solve invests; *other* without the limit."""
        values = own[limit].get(entity)
        if values is None:
            return other
        return _at(values, "", other) if limit.endswith("_total") else max(_at(values, d, 0.0) for d in periods)

    errors, more = [], {}
    for entity in sorted(names):
        size = sizes[entity]
        times = len(periods) if entity in again else 1
        for limit, units in (("invest_min_period", 1), ("cumulative_min_capacity", 1), ("invest_min_total", times)):
            if limit == "invest_min_period" and entity in lead_times:
                continue    # a limit of the periods in which the capacity comes online
            least = most(limit, entity, 0.0)
            if least > units * size * (1.0 + _EPS):
                errors.append(f"{cls} '{entity}' has {limit} {least:g} MW, but a new AC line (modelled with the DC power flow) "
                              f"with capacity_integrality_method integer is built as one unit of {size:g} MW (virtual_unitsize), whose "
                              f"reactance it has{f', at most {units} times in the run' if units > 1 else ''}. Give each circuit as a connection "
                              "of its own, or raise virtual_unitsize.")
        highest = min(most(limit, entity, math.inf) for limit in ("invest_max_period", "cumulative_max_capacity", "invest_max_total"))
        if highest > size * (1.0 + _EPS):
            more[entity] = "no limit" if math.isinf(highest) else f"the limits allow {highest:g} MW, one unit is {size:g} MW"
    if errors:
        raise FlexToolConfigError("Capacity in whole units:\n  " + "\n  ".join(errors))
    if more:
        run_warnings.note("W-0415", sorted(more), per_run=True, details=more)
