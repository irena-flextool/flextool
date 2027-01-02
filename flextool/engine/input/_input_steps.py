"""The steps between the run's input and what the engine reads: the hidden start-up arcs and the solves that FlexTool
makes itself.

Each step takes an :class:`~flextool.input_data.InputData` and gives a changed one; the object it got stays as it is.
The storages are a step of their own (:mod:`._storage_step`).  :func:`rows_of` is the engine's reading of a parameter,
for the steps and the reader; :func:`given_values` and :func:`plain_values` are the solve and timeline configurations'.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_data import ArrayValue, InputChange, InputData, MapValue, UnreadValue

ByName = tuple[str, ...]

#: The ``unit__inputNode`` parameters that a hidden ``startup_only`` arc keeps (read through
#: ``SpineDbReader.startup_arcs`` and ``params._direct.p_startup_energy_from_source``).
STARTUP_ARC_PARAMETERS: tuple[str, ...] = ("startup_input_method", "startup_energy")


#: The classes of the time structure: a null entry of a map is no entry in them, and a map or an array without another
#: entry is no value, as ``SolveConfig`` and ``TimelineConfig`` read them (a null time step length stops the run there).
TIME_STRUCTURE: frozenset[str] = frozenset(("model", "solve", "timeset"))


def rows_of(data: InputData, cls: str, name: str) -> Iterator[tuple[ByName, Any, Any, int]]:
    """``(entity, value, table, row)`` of each explicit value of a parameter.  The value is ``None`` for a null, for a map
    without a number of a parameter with a shape entry, and for a map or an array of a :data:`TIME_STRUCTURE` class with
    nothing but nulls in it: it says nothing for its entity, and must not tell the shape of the other entities'
    values."""
    from flextool.engine.input._param_shapes import PARAM_ALLOWED_SHAPES

    table, shaped = data.values(cls, name), (cls, name) in PARAM_ALLOWED_SHAPES
    for row, entity in enumerate(table.entity.tolist()):
        nothing = shaped and table.holds_nothing(row) or cls in TIME_STRUCTURE and table.says_nothing(row)
        value = None if nothing else table.held(row)
        yield table.entity_names[entity], value, table, row


def explicit_values(data: InputData, cls: str, name: str) -> dict[ByName, Any]:
    """The explicit value of each entity (:func:`rows_of`)."""
    return {byname: value for byname, value, _table, _row in rows_of(data, cls, name)}


def given_values(data: InputData, cls: str, name: str, *, keep_empty: bool = False) -> dict[str, Any]:
    """``{entity: value}`` of a parameter of a class without dimensions, in the input's order, without the values that
    say nothing: a null, an empty array and a map without a leaf.  *keep_empty* keeps the empty arrays and maps, for a
    parameter where they have a meaning of their own."""
    table, out = data.values(cls, name), {}
    for row, position in enumerate(table.entity.tolist()):
        value, entity = table.held(row), table.entity_names[position][0]
        if isinstance(value, UnreadValue):
            value.refuse()
            raise FlexToolConfigError(f"{cls} '{entity}': {name} has a value of a type that FlexTool does not take.")
        empty = table.holds_nothing(row) or isinstance(value, ArrayValue) and not value.values
        if value is not None and (keep_empty or not empty):
            out[entity] = value
    return out


def plain_values(data: InputData, cls: str, name: str, *, text_as_list: bool = False) -> dict[str, Any]:
    """:func:`given_values` in the form of the ``SolveConfig`` and ``TimelineConfig`` fields: a number as its text, a text as it is (in
    a list with *text_as_list*), an array as a list, a map as its ``(key, value)`` tuples in map order (numbers when
    the first value is one) and a nested map as rows ``[key, ..., value]`` of one length (``None`` at the end of a
    short one).  A null inside a map says nothing for its key: no row.  A boolean is no value of these parameters."""
    out: dict[str, Any] = {}
    for entity, value in given_values(data, cls, name).items():
        if isinstance(value, MapValue):
            leaves = value.values
            if not any(leaf is None or isinstance(leaf, MapValue) for leaf in leaves):
                # (one level without a null, such as an hourly series: the same as below without a list per row)
                out[entity] = list(zip(value.indexes, map(float, leaves) if isinstance(leaves[0], float) else leaves,
                                       strict=True))
                continue
            rows = list(_map_rows(value))
            if not rows:
                continue
            width = max(map(len, rows))
            if width > 2:
                out[entity] = [row + [None] * (width - len(row)) for row in rows]
            else:
                numbers = isinstance(rows[0][1], float)
                out[entity] = [(key, float(leaf) if numbers else leaf) for key, leaf in rows]
        elif isinstance(value, ArrayValue):
            out[entity] = value.values
        elif isinstance(value, float):
            out[entity] = str(value)
        elif isinstance(value, str):
            out[entity] = [value] if text_as_list else value
    return out


def _map_rows(value: MapValue) -> Iterator[list]:
    """``[key, ..., leaf]`` of each leaf of a map that is no null."""
    for key, under in zip(value.indexes, value.values, strict=True):
        if isinstance(under, MapValue):
            yield from ([key, *row] for row in _map_rows(under))
        elif under is not None:
            yield [key, under]


def without_startup_only_arcs(data: InputData) -> tuple[InputData, list[tuple[str, str, str]]]:
    """*data* without the ``unit__inputNode`` arcs whose ``startup_input_method`` is ``startup_only``, and the
    ``(unit, node, method)`` of every arc with a start-up role, sorted (``startup_and_input`` arcs stay ordinary arcs).

    A ``startup_only`` arc is not an arc of the model: the unit only takes start-up energy from the node, through the
    units started.  Like an entity switched off by an entity alternative, it is no entity of the class and has none
    of its parameter values, so no arc consumer (process topology, method fork, conversion, capacity, input shares,
    ramps, profiles, user constraints, reserves) sees it.  Its :data:`STARTUP_ARC_PARAMETERS` stay readable under its
    unit and node."""
    cls, parameter = "unit__inputNode", "startup_input_method"
    if (cls, parameter) not in data.definitions:
        return data, []
    explicit, default = explicit_values(data, cls, parameter), data.definition(cls, parameter).default
    methods = {arc: explicit.get(arc, default) for arc in data.entities(cls)}
    hidden = [arc for arc, method in methods.items() if method == "startup_only"]
    if hidden:
        change = InputChange(data)
        change.remove_entities(cls, hidden, keep=STARTUP_ARC_PARAMETERS)
        data = change.build()
    return data, sorted((*arc, method) for arc, method in methods.items()
                        if method in ("startup_and_input", "startup_only"))


@dataclass(frozen=True)
class DerivedSolve:
    """A solve that FlexTool makes from the solve *parent*: its values, without those of the parameters in *drop* and
    with those in *replace* (``None``: no value) instead."""

    parent: str
    name: str
    drop: Collection[str] = ()
    replace: Mapping[str, Any] = field(default_factory=dict)


def with_derived_solves(data: InputData, solves: Iterable[DerivedSolve]) -> InputData:
    """*data* with these *solves* after its own, in their order.  A solve whose name is there already is left as it is.
    Raises :class:`FlexToolConfigError` when the ``solve`` class, a parent or a parameter is absent."""
    if "solve" not in data.classes:
        raise FlexToolConfigError("register_derived_solve: no 'solve' entity class in the DB.")
    parameters = {name for cls, name in data.definitions if cls == "solve"}
    present, change = set(data.entities("solve")), InputChange(data)
    for solve in solves:
        changed = {*solve.drop, *solve.replace}
        if unknown := sorted(changed - parameters):
            raise FlexToolConfigError(f"register_derived_solve: no 'solve' parameter {unknown} in the DB.")
        if (solve.name,) in present:
            continue
        if (solve.parent,) not in present:
            raise FlexToolConfigError(
                f"register_derived_solve: parent solve {solve.parent!r} not found in the 'solve' entity class.")
        change.copy_entity("solve", (solve.parent,), (solve.name,), without=changed)
        for parameter, value in solve.replace.items():
            if value is not None:
                change.add_value("solve", parameter, (solve.name,), value)
        present.add((solve.name,))
    return data if len(present) == len(data.entities("solve")) else change.build()


def without_solve_values(data: InputData, parameters: Mapping[str, Iterable[str]]) -> InputData:
    """*data* without the values of these *parameters*, by solve (a parameter that is not defined has none)."""
    change = InputChange(data)
    for solve, names in parameters.items():
        for name in names:
            if ("solve", name) in data.definitions:
                change.remove_values("solve", name, [(solve,)])
    return change.build()
