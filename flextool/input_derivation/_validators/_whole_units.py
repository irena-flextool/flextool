"""Capacity decided in whole units (``capacity_integrality_method`` *integer*): the entities that ask for it, and whether their
size and their own limits allow it.

A limit of an entity is in MW; a decision is k whole units of ``virtual_unitsize``.  An error where no k lies between the
entity's own minimum and maximum: the solve would be infeasible.  A warning where the maximum allows no unit in any period.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import math

from flextool import run_warnings
from flextool.engine.input._lifetime_roles import LIFE_EXTENSION_YEARS
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess.params._existing import DIVEST_NOT_ALLOWED, INVEST_NOT_ALLOWED, LIMIT_METHODS
from flextool.input_derivation._validators._common import _effective_values, _explicit_values, _parsed_then_evict, _pv_rows
from flextool.input_derivation._validators._limits import given_limit
from flextool.input_derivation._validators._sanity import _INVEST_PAIRS, _keyed_numbers
from flextool.input_derivation._validators._time_facts import solve_facts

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


def _parts(existing: dict[str, float], period: str) -> set[float]:
    """The part of a unit, in units, that is in service in *period* beside the whole units: that of ``existing``, or none
    after its lifetime."""
    return {_at(existing, period, 0.0) % 1.0, 0.0}


def _units_between(low: float, high: float, size: float, part: float) -> bool:
    """Whether *part* and some whole number of units, not below 0, lie between *low* and *high* (MW)."""
    least = max(0, math.ceil(low / size - part - _EPS)) if low > 0.0 else 0
    return (least + part) * size <= high + _EPS * size


def _limit_errors(what: str, method: str, size: float, limits: dict[str, dict[str, float]], existing: dict[str, float]) -> list[str]:
    """The pairs of own limits of *what* without a whole number of units between them, one error per pair."""
    errors = []
    most_existing = max(existing.values(), default=0.0)
    for low_name, high_name, word, _kind in _INVEST_PAIRS:
        if method not in LIMIT_METHODS[low_name] or low_name not in limits:
            continue
        lows, highs = limits[low_name], limits.get(high_name, {})
        periods = set(lows) | set(highs) | (set(existing) if word == "cumulative" else set())
        for period in sorted(periods - {""}) or [""]:
            low, high = _at(lows, period, 0.0), _at(highs, period, math.inf)
            text = f"{high_name} {high:g} MW"
            if word == "retire" and method in INVEST_NOT_ALLOWED and math.floor(most_existing + _EPS) * size < high:
                high, text = math.floor(most_existing + _EPS) * size, f"the whole units of existing, {most_existing:g} units"
            parts = _parts(existing, period) if word == "cumulative" else {0.0}
            # A minimum above its maximum is an error of its own (validate_basic_sanity).
            if low <= _at(highs, period, math.inf) and not any(_units_between(low, high, size, part) for part in parts):
                errors.append(
                    f"{what} has capacity_integrality_method integer and units of {size:g} MW (virtual_unitsize), but no whole number "
                    f"of units is between {low_name} {low:g} MW and {text}{f' in period {period}' if period else ''}. Change the "
                    "limits or virtual_unitsize, or use linear.")
                break
    return errors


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
        limits = {name: _values(src, cls, name) for pair in _INVEST_PAIRS for name in pair[:2]}
        invests = solve_facts(src).invests
        for entity in names:
            method = methods.get(entity, "not_allowed")
            if method in INVEST_NOT_ALLOWED and method in DIVEST_NOT_ALLOWED and entity not in extended:
                continue
            what, size = f"{cls} '{entity}'", sizes.get(entity, 0.0)
            if size <= 0.0:
                errors.append(f"{what} has capacity_integrality_method integer, which needs the size of one unit: give it a "
                              "virtual_unitsize above 0 (existing is then a number of units), or use linear.")
                continue
            if not invests:
                continue
            own = {name: values[entity] for name, values in limits.items() if entity in values}
            found = _limit_errors(what, method, size, own, existing.get(entity, {}))
            errors += found
            if found:
                continue
            for _low, name, word, _kind in _INVEST_PAIRS:
                if method in LIMIT_METHODS[name] and own.get(name) and 0.0 < max(own[name].values()) < size * (1.0 - _EPS):
                    run_warnings.warn("W-0232", entity, cls=cls, details={
                        entity: f"{name} is at most {max(own[name].values()):g} MW, one unit is {size:g} MW: {_STOPS[word]}"})
    if errors:
        raise FlexToolConfigError("Capacity in whole units:\n  " + "\n  ".join(errors))
