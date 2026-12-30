"""Limits that a method or a switch needs and the scenario does not give: the investment and retirement maxima that an
``invest_method`` reads, and the group limits that a method or flag switches on (:data:`GROUP_LIMITS`).

A limit counts as given when a number is stored for it (:func:`given_limit`).  A missing one is an error where
it would act on the run (:func:`missing_limits`): a setting without effect stops no run.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from flextool.engine.input._lifetime_roles import LIFE_EXTENSION_YEARS
from flextool.engine.input._storage_view import GROUP_STORAGE_NODE, STORAGE_STATE_NODE
from flextool.engine.preprocess.params._existing import (
    DIVEST_NOT_ALLOWED,
    INVEST_NOT_ALLOWED,
    LIMIT_METHODS,
    REQUIRED_MAXIMA,
)
from flextool.input_derivation._validators._common import chosen, first_bad, own_values, texts, with_value
from flextool.input_derivation._validators._time_facts import SolveFacts

if TYPE_CHECKING:
    from flextool.input_data import InputData


class GroupLimit(NamedTuple):
    """A limit of a ``group`` that a method or flag switches on."""

    limit: str
    switch: str
    on: str
    #: What the limit does at 0 ("0 ...").
    zero: str
    #: The value that means no limit, as advice ("" where 0 already asks for nothing).
    no_limit: str
    #: Whether a 0 limits anything: a 0 on a group without the switch is then a forgotten switch too.
    zero_acts: bool
    #: The ``reduce_system_detail_method`` part that leaves the limit out of a solve; "" for a capacity margin, which
    #: only a solve that invests has.
    part: str


_MARGIN_ZERO = "asks for capacity to cover the demand without a margin"
GROUP_LIMITS: tuple[GroupLimit, ...] = (
    GroupLimit("capacity_margin_absolute", "capacity_margin_method", "absolute", _MARGIN_ZERO,
               "-inf sets no requirement", True, ""),
    GroupLimit("capacity_margin_relative", "capacity_margin_method", "relative_of_peak_demand", _MARGIN_ZERO,
               "-inf sets no requirement", True, ""),
    GroupLimit("inertia_limit", "has_inertia", "yes", "sets no requirement", "", False, "inertia"),
    GroupLimit("non_synchronous_limit", "has_non_synchronous", "yes",
               "allows no non-synchronous supply without the penalty", "inf sets no limit", True, "non_synchronous"),
)

#: What a 0 does, for each of :data:`REQUIRED_MAXIMA` by its first word.
_ZERO_MAXIMUM = {"invest": "forbids the investment", "retire": "forbids the retirement",
                 "cumulative": "allows no capacity in service"}

#: The membership classes of a group's investment limits and the engine class of the member (``group_entity``).
_CAPACITY_MEMBERS = (("group__unit", "unit"), ("group__connection", "connection"), ("group__node", "node"),
                     (GROUP_STORAGE_NODE, "node"))


class GivenLimit(NamedTuple):
    """The values stored for one limit of a class (:func:`given_limit`)."""

    #: The entities with a number: the limit is given.
    own: frozenset[str]
    #: The entities with any value stored, one without a number (an empty map) included.
    stored: frozenset[str]


def given_limit(data: InputData, cls: str, limit: str) -> GivenLimit:
    """The entities of *cls* that have a value of *limit*.  An empty map, which cancels the value of a lower
    alternative, holds no number.  (None of these limits has a default.)"""
    table = own_values(data, cls, limit)
    return GivenLimit(frozenset(hit.entity[0] for hit in first_bad(table, lambda v: v == v)),
                      frozenset(entity[0] for entity in with_value(table)))


def _not_given(what: str, name: str, value: str, limit: str, advice: str) -> str:
    """The error for a method or switch *name* = *value* of *what* that reads *limit*, which is not given."""
    return (f"{what} has {name} {value}, which reads {limit}, but the scenario gives no {limit}. Give it a value: "
            f"{advice}.")


def _limited_groups(data: InputData, modelled: InputData) -> dict[str, set[str]]:
    """``{first word of a maximum: the groups it limits}``: those with a member whose capacity the solves decide, one
    that may invest (``invest``), retire (``retire``), or either or be extended (``cumulative``)."""
    state_node = dict(modelled.entities(STORAGE_STATE_NODE))
    able: dict[str, set[tuple[str, str]]] = {"invest": set(), "retire": set(), "cumulative": set()}
    for cls in ("unit", "connection", "storage"):
        extended = given_limit(data, cls, LIFE_EXTENSION_YEARS).own
        for ent, (method, _default) in chosen(data, cls, "invest_method").items():
            member = ("node", state_node.get(ent, ent)) if cls == "storage" else (cls, ent)
            invests, retires = method not in INVEST_NOT_ALLOWED, method not in DIVEST_NOT_ALLOWED
            for word, can in (("invest", invests), ("retire", retires),
                              ("cumulative", invests or retires or ent in extended)):
                if can:
                    able[word].add(member)
    members = [(group, (dim, member)) for cls, dim in _CAPACITY_MEMBERS for group, member in modelled.entities(cls)]
    return {word: {group for group, member in members if member in can} for word, can in able.items()}


def _missing_maxima(data: InputData, modelled: InputData, solves: SolveFacts) -> list[str]:
    """The units, connections, storages and groups whose ``invest_method`` reads a maximum
    (:data:`REQUIRED_MAXIMA`) that is not given (:func:`given_limit`).  A missing maximum has no
    meaning of its own: 0 forbids the investment, the retirement or all capacity in service, ``inf`` sets no limit.

    It is an error where the maximum would act: a solve decides investments, and the group has a member they are about
    (:func:`_limited_groups`).  An entity's own method with nothing stored for the limit (for the cumulative one: nor
    a ``cumulative_min_capacity``) is an unfinished input, an error in every run."""
    limited = _limited_groups(data, modelled) if solves.invests else {}
    errors: list[str] = []
    for cls in ("unit", "connection", "storage", "group"):  # a node has no invest_method of its own
        given = {name: given_limit(data, cls, name) for name in REQUIRED_MAXIMA}
        minimum = given_limit(data, cls, "cumulative_min_capacity").stored
        for (ent,), method in sorted(texts(own_values(data, cls, "invest_method")).items()):
            for name in REQUIRED_MAXIMA:
                if method not in LIMIT_METHODS[name] or ent in given[name].own:
                    continue
                word = name.split("_")[0]
                acts = solves.invests and (cls != "group" or ent in limited[word])
                unfinished = ent not in given[name].stored and not (
                    word == "cumulative" and ent in minimum)
                if acts or unfinished:
                    errors.append(_not_given(f"{cls} '{ent}'", "invest_method", method, name,
                                             f"0 {_ZERO_MAXIMUM[word]}, inf sets no limit"))
    return errors


def _missing_group_limits(data: InputData, modelled: InputData, solves: SolveFacts) -> list[str]:
    """The groups whose method or flag switches on a limit
    (:data:`GROUP_LIMITS`) that is not given, where the limit would act: the group has a node with a balance (a CO2
    group of fuel nodes has none), and some solve has the limit."""
    commodities = {node for node, (kind, _default) in chosen(modelled, "node", "node_type").items() if kind == "commodity"}
    with_nodes = {group for group, node in modelled.entities("group__node") if node not in commodities}
    errors: list[str] = []
    for row in GROUP_LIMITS:
        if not (solves.invests if row.part == "" else row.part not in solves.left_out):
            continue
        given = given_limit(data, "group", row.limit).own
        errors.extend(_not_given(f"group '{group}'", row.switch, row.on, row.limit,
                                 f"0 {row.zero}" + (f", {row.no_limit}" if row.no_limit else ""))
                      for (group,), value in sorted(texts(data.values("group", row.switch)).items())
                      if value == row.on and group in with_nodes and group not in given)
    return errors


def missing_limits(data: InputData, modelled: InputData, solves: SolveFacts) -> list[str]:
    """The errors of ``validate_basic_sanity`` for limits that a method or switch needs and the scenario does not
    give.  *data* is the input as the user gave it; the members of the groups are read from *modelled*, where a storage
    is the node that holds its state."""
    return _missing_maxima(data, modelled, solves) + _missing_group_limits(data, modelled, solves)
