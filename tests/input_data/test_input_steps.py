"""The hidden start-up arcs and the solves that FlexTool makes itself, as steps of the input object
(``engine/input/_input_steps.py``), and the operations of ``input_data/_change.py`` they use.  The expected values are
worked out by hand from the values given."""

from __future__ import annotations

import numpy as np
import pytest

from flextool.engine.input._input_steps import (
    DerivedSolve,
    with_derived_solves,
    without_solve_values,
    without_startup_only_arcs,
)
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._spinedb_reader import SpineDbReader
from flextool.input_data import ArrayValue, InputBuilder, InputChange, InputData, MapValue

ARC = "unit__inputNode"


def _periods(**values: float) -> MapValue:
    return MapValue("period", "str", list(values), list(values.values()))


def _input(cls: str, entities: dict[tuple[str, ...], dict]) -> InputData:
    """The input of a scenario with these *entities* of the class *cls* and their values, all in ``base``."""
    builder = InputBuilder(["base"], {"s": ["base"]}, "s")
    for name, dimensions in (("unit", ()), ("node", ()), (ARC, ("unit", "node")), ("solve", ()), ("storage", ())):
        builder.add_class(name, dimensions)
    if cls == ARC:
        for of_class, at in (("unit", 0), ("node", 1)):
            for name in sorted({entity[at] for entity in entities}):
                builder.add_entity(of_class, (name,))
    for entity, values in entities.items():
        builder.add_entity(cls, entity)
        for parameter, value in values.items():
            stored = {MapValue: "map", ArrayValue: "array", str: "str", float: "float"}[type(value)]
            builder.add_value(cls, parameter, entity, "base", value, stored)
    return builder.build()


def _rows(data: InputData, cls: str, parameter: str) -> dict[str, object]:
    return {",".join(value.entity): value.value for value in data.values(cls, parameter)}


def _state(data: InputData, cls: str) -> tuple:
    """The entities of the class, and the tables with a copy of their numbers and entities."""
    return list(data.entities(cls)), {
        key: (table, table.numbers.copy(), table.entity.copy()) for key, table in data.tables.items()}


def _assert_same(before: tuple, after: tuple) -> None:
    assert before[0] == after[0] and before[1].keys() == after[1].keys()
    for key, (table, numbers, entity) in before[1].items():
        now = after[1][key]
        assert now[0] is table and np.array_equal(now[1], numbers, equal_nan=True) and np.array_equal(now[2], entity)


@pytest.fixture
def arcs() -> InputData:
    """Unit ``u`` with a start-up-only arc from ``a`` and an ordinary one from ``b``; ``v`` starts and runs from ``b``."""
    return _input(ARC, {
        ("v", "b"): {"startup_input_method": "startup_and_input", "startup_energy": 3.0},
        ("u", "a"): {"startup_input_method": "startup_only", "startup_energy": _periods(p1=2.0, p2=4.0),
                     "conversion_flow_coeff": 0.5, "other_operational_cost": 9.0},
        ("u", "b"): {"conversion_flow_coeff": 0.7}})


def test_a_startup_only_arc_is_hidden_and_its_startup_values_stay(arcs) -> None:
    before = _state(arcs, ARC)
    data, roles = without_startup_only_arcs(arcs)
    assert roles == [("u", "a", "startup_only"), ("v", "b", "startup_and_input")]
    assert list(data.entities(ARC)) == [("v", "b"), ("u", "b")]
    assert _rows(data, ARC, "conversion_flow_coeff") == {"u,b": 0.7}
    assert _rows(data, ARC, "other_operational_cost") == {}
    assert list(_rows(data, ARC, "startup_energy")) == ["v,b", "u,a"]
    # The kept values are the same tables; the first object has its arc and values still.
    assert data.values(ARC, "startup_energy") is arcs.values(ARC, "startup_energy")
    assert _rows(arcs, ARC, "conversion_flow_coeff") == {"u,a": 0.5, "u,b": 0.7}
    _assert_same(before, _state(arcs, ARC))


def test_the_reader_names_the_unit_and_node_of_a_hidden_arc(arcs) -> None:
    reader = SpineDbReader("sqlite:///none.sqlite", "s", data=arcs)
    assert reader.entities(ARC).rows() == [("u", "b"), ("v", "b")]
    assert reader.parameter_explicit(ARC, "startup_energy").rows() == [
        ("u", "a", "p1", 2.0), ("u", "a", "p2", 4.0), ("v", "b", None, 3.0)]
    assert reader.startup_arcs().rows() == [("u", "a", "startup_only"), ("v", "b", "startup_and_input")]


def test_without_a_startup_only_arc_the_input_is_the_same_object() -> None:
    data = _input(ARC, {("u", "b"): {"startup_input_method": "startup_and_input"}})
    assert without_startup_only_arcs(data) == (data, [("u", "b", "startup_and_input")])


@pytest.fixture
def solves() -> InputData:
    return _input("solve", {
        ("y1",): {"solve_mode": "single_solve", "years_represented": _periods(p1=1.0, p2=5.0),
                  "invest_periods": ArrayValue("i", "str", ["p1"]), "realized_periods": ArrayValue("i", "str", ["p1", "p2"])},
        ("other",): {"solve_mode": "rolling_window"}})


def test_a_derived_solve_has_the_values_of_its_parent_without_the_dropped_ones(solves) -> None:
    before = _state(solves, "solve")
    data = with_derived_solves(solves, [DerivedSolve(
        "y1", "y1_p2", drop=["invest_periods"], replace={"years_represented": _periods(p2=5.0), "realized_periods": None})])
    assert list(data.entities("solve")) == [("y1",), ("other",), ("y1_p2",)]
    assert _rows(data, "solve", "solve_mode") == {"y1": "single_solve", "other": "rolling_window", "y1_p2": "single_solve"}
    assert list(_rows(data, "solve", "invest_periods")) == list(_rows(data, "solve", "realized_periods")) == ["y1"]
    years = _rows(data, "solve", "years_represented")
    assert {solve: dict(zip(value.indexes, value.values)) for solve, value in years.items()} == {
        "y1": {"p1": 1.0, "p2": 5.0}, "y1_p2": {"p2": 5.0}}
    # The replacement stands in a table too, so that the frame is made of columns.
    given = data.values("solve", "years_represented")
    assert [given.held(row).number_columns()[1].tolist() for row in range(2)] == [[1.0, 5.0], [5.0]]
    _assert_same(before, _state(solves, "solve"))


def test_a_solve_can_be_derived_from_a_derived_one_and_a_known_name_stays(solves) -> None:
    data = with_derived_solves(solves, [
        DerivedSolve("y1", "b", replace={"solve_mode": "rolling_window"}), DerivedSolve("b", "c"),
        DerivedSolve("y1", "other")])
    assert list(data.entities("solve")) == [("y1",), ("other",), ("b",), ("c",)]
    assert _rows(data, "solve", "solve_mode") == {
        "y1": "single_solve", "other": "rolling_window", "b": "rolling_window", "c": "rolling_window"}
    assert with_derived_solves(solves, [DerivedSolve("y1", "other")]) is solves


@pytest.mark.parametrize("solve, message", [
    (DerivedSolve("none", "x"), "parent solve 'none' not found in the 'solve' entity class"),
    (DerivedSolve("y1", "x", drop=["zz"], replace={"aa": 1.0}), r"no 'solve' parameter \['aa', 'zz'\] in the DB"),
])
def test_an_unknown_parent_or_parameter_raises(solves, solve, message) -> None:
    with pytest.raises(FlexToolConfigError, match=message):
        with_derived_solves(solves, [solve])


def test_removed_solve_values_are_gone_from_that_solve_only(solves) -> None:
    before = _state(solves, "solve")
    data = without_solve_values(solves, {"y1": ["solve_mode", "years_represented", "not_a_parameter"]})
    assert _rows(data, "solve", "solve_mode") == {"other": "rolling_window"}
    assert _rows(data, "solve", "years_represented") == {}
    assert data.values("solve", "invest_periods") is solves.values("solve", "invest_periods")
    _assert_same(before, _state(solves, "solve"))


def test_a_removed_entity_can_be_among_those_the_change_added(solves) -> None:
    change = InputChange(solves)
    change.copy_entity("solve", ("y1",), ("z",))
    change.remove_entities("solve", [("y1",)], keep=["years_represented"])
    data = change.build()
    assert list(data.entities("solve")) == [("other",), ("z",)]
    assert list(_rows(data, "solve", "years_represented")) == ["y1", "z"]
    assert _rows(data, "solve", "solve_mode") == {"other": "rolling_window", "z": "single_solve"}
