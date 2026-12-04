"""The lifetime and salvage parameters of units, nodes and connections, and the payback-time rule.

An entity gives three numbers:

* ``lifetime_technical`` — how long the capacity operates: the end of life of existing capacity, the investment
  and retirement windows;
* ``payback_time`` — the years over which the investment is annualised (the annuity factor); an entity without
  it pays back over its ``lifetime_technical``;
* ``net_salvage_value`` — the value of retired capacity;

and optionally a life extension: ``life_extension_cost`` (a one-off cost per capacity) keeps capacity reaching
its end of life in service ``life_extension_years`` longer (both or neither).

The payback time is read, per entity, from the first name of :data:`ROLE_CHAIN` under which the entity has a value
(:func:`role_sources`): ``payback_time``, else ``lifetime_technical``, for all its periods.  A period map of either
describes the plant as constructed: an investment with a construction lead time reads both, as its
``invest_cost``, at the period its capacity comes online
(:func:`flextool.engine.preprocess.params._period_values.at_online_period`).  The database readers and
the input checks each pass :func:`role_sources` their own way of listing the entities that have a value of a
parameter.  The ``lifetime_method`` value :data:`NO_REINVESTMENT` retires the capacity at
the end of its technical lifetime and allows investment only in the first technical lifetime; an entity without a
``lifetime_technical`` never reaches an end of life (:func:`resolve_lifetime_method`).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource

LIFETIME_TECHNICAL = "lifetime_technical"
PAYBACK_TIME = "payback_time"
NET_SALVAGE_VALUE = "net_salvage_value"
LIFE_EXTENSION_COST = "life_extension_cost"
LIFE_EXTENSION_YEARS = "life_extension_years"
#: The parameters of a life extension: an entity gives both or neither.
LIFE_EXTENSION: tuple[str, str] = (LIFE_EXTENSION_COST, LIFE_EXTENSION_YEARS)

#: Role → the parameter names it is read from, in order: an entity takes the first one it has a value of.
#: ``payback_time`` falls back to the technical lifetime of the same entity.
ROLE_CHAIN: Mapping[str, tuple[str, ...]] = {
    PAYBACK_TIME: (PAYBACK_TIME, LIFETIME_TECHNICAL),
}

NO_REINVESTMENT = "no_reinvestment"
REINVEST_AUTOMATIC = "reinvest_automatic"
REINVEST_CHOICE = "reinvest_choice"
#: The ``lifetime_method`` of an entity without one (the schema default; a database without the definition).
LIFETIME_METHOD_DEFAULT = REINVEST_CHOICE

AGE_AT_MODEL_START = "age_at_model_start"
BUILD_YEAR = "build_year"
#: ``model.start_year``: the calendar year the first period of the model's first solve starts in.
START_YEAR = "start_year"
END_OF_LIFE_METHOD = "end_of_life_method"
#: The ``end_of_life_method`` values: how an end of life is rounded to a period start (``_run_calendar``).
END_OF_LIFE_METHODS: tuple[str, ...] = ("closest_seam", "previous_seam", "next_seam")
#: The ``end_of_life_method`` of an entity without one (the schema default; a database without the definition).
END_OF_LIFE_METHOD_DEFAULT = "closest_seam"

ENTITY_CLASSES = ("unit", "node", "connection")


def existing_age(age: float | None, build_year: float | None,
                 start_year: float | None) -> tuple[float, str | None]:
    """``(age, error)``: the age of an entity's existing capacity at the model start from its
    ``age_at_model_start`` (``age``), or from its ``build_year`` and ``model.start_year`` (``start_year −
    build_year``), else 0 (new at the model start).  ``error`` names what makes the age undefined (the age is then
    0): both given, a negative age, a build year without a start year, a build year after the start year.  The
    input checks and the engine reader share it."""
    if age is not None and build_year is not None:
        return 0.0, f"has both {AGE_AT_MODEL_START} {age:g} and {BUILD_YEAR} {build_year:g}: give one of them"
    if age is not None:
        if age < 0.0:
            return 0.0, f"{AGE_AT_MODEL_START} = {age:g}: the age must be 0 or more"
        return float(age), None
    if build_year is None:
        return 0.0, None
    if start_year is None:
        return 0.0, (f"has {BUILD_YEAR} {build_year:g} but the model has no {START_YEAR}: give model.{START_YEAR}, "
                     f"or use {AGE_AT_MODEL_START}")
    if build_year > start_year:
        return 0.0, (f"{BUILD_YEAR} {build_year:g} is after model.{START_YEAR} {start_year:g}: capacity built after "
                     "the model start is an investment")
    return float(start_year) - float(build_year), None


def resolve_lifetime_method(method: str | None, has_lifetime: bool) -> str:
    """The ``lifetime_method`` an entity's capacity follows: without a ``lifetime_technical`` value the capacity
    never reaches an end of life whatever the method says (``reinvest_automatic``, one plant to the horizon);
    otherwise its own method (explicit, or the schema default the source broadcasts), else
    :data:`LIFETIME_METHOD_DEFAULT`.  The engine readers and the input checks share it."""
    if not has_lifetime:
        return REINVEST_AUTOMATIC
    return method or LIFETIME_METHOD_DEFAULT


def role_sources(role: str, entities_with: Callable[[str], Iterable[str]]) -> dict[str, str]:
    """``{entity: parameter name}``: for each entity with a value of ``role``, the name it is read from.

    ``entities_with(name)``: the entities that have a value of parameter ``name`` (none when the parameter is not
    defined), within one entity class (or the classes read together).  Each entity takes the first name of
    ``ROLE_CHAIN[role]`` it has a value of, for all its periods: a ``payback_time`` map that lacks a period leaves
    that period without a payback time (it does not fall back to the technical lifetime for that period).  An
    entity without any is not in the result.
    """
    out: dict[str, str] = {}
    for name in ROLE_CHAIN[role]:
        for e in sorted({str(e) for e in entities_with(name)}):
            out.setdefault(e, name)
    return out


def source_entities_with(source: "InputSource", entity_class: str) -> Callable[[str], set[str]]:
    """``entities_with`` of :func:`role_sources` for ``entity_class`` of the database ``source``: the entities
    with an explicit, non-null value (a schema default is not a value of the entity: an entity without an explicit
    ``payback_time`` falls back to its technical lifetime whatever the definition's default)."""
    def entities_with(name: str) -> set[str]:
        try:
            frame = source.parameter_explicit(entity_class, name)
        except (KeyError, AttributeError):
            return set()
        if frame.height == 0 or "name" not in frame.columns:
            return set()
        return {str(e) for e in frame.filter(frame["value"].is_not_null())["name"].to_list()}

    return entities_with


def source_role_sources(source: "InputSource", entity_class: str, role: str) -> dict[str, str]:
    """:func:`role_sources` of ``entity_class`` in the database ``source``."""
    return role_sources(role, source_entities_with(source, entity_class))
