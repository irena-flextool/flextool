"""The steps between the run's input and what the engine reads: the hidden start-up arcs and the solves that FlexTool
makes itself.

Each step takes an :class:`~flextool.input_data.InputData` and gives a changed one; the object it got stays as it is.
The storages are a step of their own (:mod:`._storage_step`).  :func:`rows_of` is the engine's reading of a parameter,
for the steps and the reader.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_data import InputChange, InputData

ByName = tuple[str, ...]

#: The ``unit__inputNode`` parameters that a hidden ``startup_only`` arc keeps (read through
#: ``SpineDbReader.startup_arcs`` and ``params._direct.p_startup_energy_from_source``).
STARTUP_ARC_PARAMETERS: tuple[str, ...] = ("startup_input_method", "startup_energy")


def rows_of(data: InputData, cls: str, name: str) -> Iterator[tuple[ByName, Any, Any, int]]:
    """``(entity, value, table, row)`` of each explicit value of a parameter.  The value is ``None`` for a null, and for
    a map without a number of a parameter with a shape entry: it says nothing for its entity, and must not tell the
    shape of the other entities' values."""
    from flextool.engine.input._param_shapes import PARAM_ALLOWED_SHAPES

    table, shaped = data.values(cls, name), (cls, name) in PARAM_ALLOWED_SHAPES
    for row, entity in enumerate(table.entity.tolist()):
        value = None if shaped and table.holds_nothing(row) else table.held(row)
        yield table.entity_names[entity], value, table, row


def explicit_values(data: InputData, cls: str, name: str) -> dict[ByName, Any]:
    """The explicit value of each entity (:func:`rows_of`)."""
    return {byname: value for byname, value, _table, _row in rows_of(data, cls, name)}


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
    return data, sorted((unit, node, method) for (unit, node), method in methods.items()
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
