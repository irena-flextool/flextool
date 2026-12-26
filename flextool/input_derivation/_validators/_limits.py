"""Limits that a method or a switch needs and the scenario does not give: the investment and retirement maxima that an
``invest_method`` reads, and the group limits that a method or flag switches on (:data:`GROUP_LIMITS`).

A limit counts as given when the engine reads a number for it (:func:`given_limit`).  A missing one is an error where
it would act on the run (:func:`missing_limits`): a setting without effect stops no run.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

from typing import NamedTuple

from flextool.engine.input._db_reader import parameter_definition_default
from flextool.engine.input._lifetime_roles import LIFE_EXTENSION_YEARS
from flextool.engine.input._storage_view import GROUP_STORAGE_NODE, STORAGE_STATE_NODE
from flextool.engine.preprocess.params._existing import (
    DIVEST_NOT_ALLOWED,
    INVEST_NOT_ALLOWED,
    LIMIT_METHODS,
    REQUIRED_MAXIMA,
)
from flextool.input_derivation._validators._common import _effective_values, _has_hit, _pv_rows, _str_values
from flextool.input_derivation._validators._time_facts import SolveFacts, solve_facts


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
    """What the engine reads of one limit of a class (:func:`given_limit`)."""

    #: The entities with a number of their own.
    own: frozenset[str]
    #: The entities with any value stored, one without a number (an empty map) included.
    stored: frozenset[str]
    #: The parameter's default where the engine reads it, for every entity of the class; None where it does not.
    default: float | None
    #: Why a default that is there is not read (a sentence for the error; "" otherwise).
    unread: str

    def holds(self, entity: str) -> bool:
        return self.default is not None or entity in self.own


def given_limit(src, cls: str, limit: str) -> GivenLimit:
    """What the engine reads of ``cls.limit``.

        own     = { e : a number is stored for e }      an empty map, which cancels the value of a lower
                                                        alternative, holds none
        default = the definition's default, if it is a number, nothing is stored for any entity of the class (the
                  reader takes the default only then: ``_param_shapes._source._try_parameter_frame``) and the limit is
                  not a total (``..._total``: read from the stored values only)
    """
    rows = [pv for pv in _pv_rows(src, cls, limit) if pv["type"] is not None]
    own = frozenset(pv["entity_byname"][0] for pv in rows if _has_hit(pv, lambda v: v == v))
    stored = frozenset(pv["entity_byname"][0] for pv in rows)
    default = parameter_definition_default(getattr(src, "_db", src), cls, limit)
    if isinstance(default, bool) or not isinstance(default, (int, float)):
        return GivenLimit(own, stored, None, "")
    if limit.endswith("_total"):
        return GivenLimit(own, stored, None, f" The parameter's default, {default:g}, is not read for this limit.")
    if stored:
        return GivenLimit(own, stored, None, f" The parameter's default, {default:g}, is read only while no {cls} "
                          "has a value of its own.")
    return GivenLimit(own, stored, float(default), "")


def _not_given(what: str, name: str, value: str, default: bool, limit: str, advice: str, unread: str) -> str:
    """The error for a method or switch *name* = *value* (*default*: from the parameter's default value) of *what*
    that reads *limit*, which is not given."""
    return (f"{what} has {name} {value}{' (the default)' if default else ''}, which reads {limit}, but the scenario "
            f"gives no {limit}. Give it a value: {advice}.{unread}")


def _names(db, entity_class: str) -> list[tuple[str, ...]]:
    return [tuple(ent["entity_byname"]) for ent in db.find_entities(entity_class_name=entity_class)]


def _limited_groups(src) -> dict[str, set[str]]:
    """``{first word of a maximum: the groups it limits}``: those with a member whose capacity the solves decide, one
    that may invest (``invest``), retire (``retire``), or either or be extended (``cumulative``)."""
    db = src._db
    state_node = dict(_names(db, STORAGE_STATE_NODE))
    able: dict[str, set[tuple[str, str]]] = {"invest": set(), "retire": set(), "cumulative": set()}
    for cls in ("unit", "connection", "storage"):
        extended = given_limit(src, cls, LIFE_EXTENSION_YEARS)
        for ent, (method, _default) in _effective_values(src, cls, "invest_method").items():
            member = ("node", state_node.get(ent, ent)) if cls == "storage" else (cls, ent)
            invests, retires = method not in INVEST_NOT_ALLOWED, method not in DIVEST_NOT_ALLOWED
            for word, can in (("invest", invests), ("retire", retires),
                              ("cumulative", invests or retires or extended.holds(ent))):
                if can:
                    able[word].add(member)
    members = [(group, (dim, member)) for cls, dim in _CAPACITY_MEMBERS for group, member in _names(db, cls)]
    return {word: {group for group, member in members if member in can} for word, can in able.items()}


def _missing_maxima(src, solves: SolveFacts) -> list[str]:
    """The units, connections, storages and groups whose ``invest_method`` (their own, or the parameter's default)
    reads a maximum (:data:`REQUIRED_MAXIMA`) that is not given (:func:`given_limit`).  A missing maximum has no
    meaning of its own: 0 forbids the investment, the retirement or all capacity in service, ``inf`` sets no limit.

    It is an error where the maximum would act: a solve decides investments, and the group has a member they are about
    (:func:`_limited_groups`).  An entity's own method with nothing stored for the limit (for the cumulative one: nor
    a ``cumulative_min_capacity``) is an unfinished input, an error in every run."""
    limited = _limited_groups(src) if solves.invests else {}
    errors: list[str] = []
    for cls in ("unit", "connection", "storage", "group"):  # a node has no invest_method of its own
        given = {name: given_limit(src, cls, name) for name in REQUIRED_MAXIMA}
        minimum = given_limit(src, cls, "cumulative_min_capacity").stored
        for ent, (method, default) in sorted(_effective_values(src, cls, "invest_method").items()):
            for name in REQUIRED_MAXIMA:
                if method not in LIMIT_METHODS[name] or given[name].holds(ent):
                    continue
                word = name.split("_")[0]
                acts = solves.invests and (cls != "group" or ent in limited[word])
                unfinished = not default and ent not in given[name].stored and not (
                    word == "cumulative" and ent in minimum)
                if acts or unfinished:
                    errors.append(_not_given(f"{cls} '{ent}'", "invest_method", method, default, name,
                                             f"0 {_ZERO_MAXIMUM[word]}, inf sets no limit", given[name].unread))
    return errors


def _missing_group_limits(src, solves: SolveFacts) -> list[str]:
    """The groups whose method or flag (their own, or the parameter's default) switches on a limit
    (:data:`GROUP_LIMITS`) that is not given, where the limit would act: the group has a node with a balance (a CO2
    group of fuel nodes has none), and some solve has the limit."""
    db = src._db
    node_types = {names[0]: value for names, value in _str_values(db, "node", "node_type").items()}
    default_type = str(parameter_definition_default(db, "node", "node_type") or "balance")
    with_nodes = {group for group, node in _names(db, "group__node")
                  if node_types.get(node, default_type) != "commodity"}
    errors: list[str] = []
    for row in GROUP_LIMITS:
        if not (solves.invests if row.part == "" else row.part not in solves.left_out):
            continue
        given = given_limit(src, "group", row.limit)
        errors.extend(_not_given(f"group '{group}'", row.switch, row.on, default, row.limit,
                                 f"0 {row.zero}" + (f", {row.no_limit}" if row.no_limit else ""), given.unread)
                      for group, (value, default) in sorted(_effective_values(src, "group", row.switch).items())
                      if value == row.on and group in with_nodes and not given.holds(group))
    return errors


def missing_limits(src) -> list[str]:
    """The errors of ``validate_basic_sanity`` for limits that a method or switch needs and the scenario does not
    give; *src* is its ``_UserRows``."""
    solves = solve_facts(src)
    return _missing_maxima(src, solves) + _missing_group_limits(src, solves)
