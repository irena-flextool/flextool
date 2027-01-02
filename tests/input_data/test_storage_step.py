"""The storages as nodes, as a step of the input object (``engine/input/_storage_step.py``), and the changed input it is made
with (``input_data/_change.py``).  The expected values are worked out by hand from the values given."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._spinedb_reader import SpineDbReader
from flextool.engine.input._storage_step import with_storages
from flextool.engine.input._storage_view import fee_to_state_unit
from flextool.input_data import (
    TIME_SERIES,
    ClassInfo,
    Definition,
    InputBuilder,
    InputChange,
    InputData,
    MapValue,
    MapView,
    SharedRows,
)
from tests._support.coded_warnings import capture_coded

CLASSES = {"node": (), "storage": (), "connection": (), "storage__node": ("storage", "node"),
           "connection__node__node": ("connection", "node", "node"), "profile": (),
           "storage__profile": ("storage", "profile")}


def _time(*values: float) -> MapValue:
    return MapValue("time", "str", [f"t{at}" for at in range(1, len(values) + 1)], list(values))


def _input(storages: dict[str, dict], links: list[tuple[str, str]], nodes: dict[str, dict]) -> InputData:
    """The input of a scenario with these *nodes* and *storages* (their values, all in ``base``), and their *links*."""
    builder = InputBuilder(["other", "base"], {"s": ["base"]}, "s")
    for name, dimensions in CLASSES.items():
        builder.add_class(name, dimensions)
    for cls, entities in (("node", nodes), ("storage", storages)):
        for entity, values in entities.items():
            builder.add_entity(cls, (entity,))
            for parameter, value in values.items():
                stored = "map" if isinstance(value, MapValue) else "str" if isinstance(value, str) else "float"
                builder.add_value(cls, parameter, (entity,), "base", value, stored)
    for link in links:
        builder.add_entity("storage__node", link)
    return builder.build()


def _rows(data: InputData, cls: str, parameter: str) -> dict[str, object]:
    return {",".join(value.entity): value.value for value in data.values(cls, parameter)}


@pytest.fixture
def own_node() -> InputData:
    """Storage ``bat`` that is node ``x``; ``y`` is an ordinary node."""
    return _input({"bat": {"storage_method": "node_is_the_storage", "unit_size_energy": 50.0,
                           "self_discharge_loss": _time(0.1, 0.2)}}, [("bat", "x")], {"y": {}, "x": {}})


@pytest.fixture
def in_kg() -> InputData:
    """A built-in storage in kg on node ``x`` in MWh, 0.5 MWh per kg."""
    return _input(
        {"tank": {"storage_method": "round_trip_combined_limit", "unit_of_measure": "kg", "unit_conversion": 0.5,
                  "unit_size_energy": 100.0, "unit_size_flow": 8.0, "inflow": _time(4.0, -6.0), "penalty_up": 10.0,
                  "efficiency": 0.81, "self_discharge_loss": _time(0.1, 0.2)}},
        [("tank", "x")], {"x": {"inflow": _time(-1.0, -2.0)}})


def test_a_storage_value_is_under_its_node_without_copied_numbers(own_node):
    data, view = with_storages(own_node)
    assert dict(view.node_of) == {"bat": "x"}
    assert _rows(data, "node", "self_discharge_loss") == {"x": _time(0.1, 0.2)}
    source, moved = own_node.values("storage", "self_discharge_loss"), data.values("node", "self_discharge_loss")
    assert isinstance(moved, SharedRows)
    assert np.shares_memory(moved.held(0).number_columns()[1], source.numbers)
    assert moved.keys_of(0) is source.keys_of(0)
    (row,) = moved
    assert (row.entity, row.alternative, row.type) == (("x",), "base", "map")
    assert moved.frame().rows() == [("x", "t1", 0.1), ("x", "t2", 0.2)]
    assert _rows(data, "node", "virtual_unitsize") == {"x": 50.0}
    assert _rows(data, "node", "node_type") == {"x": "storage"}


def test_the_definitions_come_with_the_storage_parameters(own_node):
    """The node parameter has the storage's default; ``existing`` has none, as a count of 0 is no capacity."""
    data, _view = with_storages(own_node)
    assert data.definition("node", "self_discharge_loss").default == \
        own_node.definition("storage", "self_discharge_loss").default
    assert data.definition("node", "existing").default is None
    with pytest.raises(KeyError):
        own_node.definition("node", "existing")


def test_a_unit_conversion_makes_new_numbers_under_the_same_keys(in_kg):
    """In MWh: the inflow and the size x 0.5, the price per kg / 0.5, the loss (a share) as it is."""
    data, _view = with_storages(in_kg)
    assert data.entities("node") == [("x",), ("tank|state",)]
    assert _rows(data, "node", "inflow") == {"x": _time(-1.0, -2.0), "tank|state": _time(2.0, -3.0)}
    assert _rows(data, "node", "penalty_up") == {"tank|state": 20.0}
    assert _rows(data, "node", "virtual_unitsize") == {"tank|state": 50.0}
    assert _rows(data, "connection", "virtual_unitsize") == {"tank|flow": 4.0}
    assert _rows(data, "connection", "efficiency") == {"tank|flow": pytest.approx(0.9, abs=1e-15)}
    given, inflow = in_kg.values("storage", "inflow"), data.values("node", "inflow")
    assert inflow.keys_of(1) is given.keys_of(0)
    assert not np.shares_memory(inflow.held(1).number_columns()[1], given.numbers)
    # An unconverted map of the same storage is still the stored one.
    loss = data.values("node", "self_discharge_loss").held(0).number_columns()[1]
    assert np.shares_memory(loss, in_kg.values("storage", "self_discharge_loss").numbers)
    # The view works out the values that no storage parameter holds: they are in no alternative.
    assert [(v.value, v.alternative) for v in data.values("connection", "transfer_method")] == [("regular", None)]


def test_a_null_inside_a_map_stays_a_null_in_the_unit_of_the_node():
    """As without a conversion, where the map is under the node as it is: in the inflow (x 0.5), in a price (/ 0.5), in the
    efficiency (a square root in each direction) and in the fee of a profile (/ 0.5)."""
    storage = {"storage_method": "round_trip_combined_limit", "unit_of_measure": "kg", "unit_conversion": 0.5, "unit_size_energy": 100.0,
               "unit_size_flow": 8.0, "inflow": _time(4.0, None, -6.0), "penalty_up": _time(10.0, None), "efficiency": _time(0.81, None)}
    data, _view = with_storages(_input({"tank": storage}, [("tank", "x")], {"x": {}}))
    assert _rows(data, "node", "inflow") == {"tank|state": _time(2.0, None, -3.0)}
    assert _rows(data, "node", "penalty_up") == {"tank|state": _time(20.0, None)}
    assert _rows(data, "connection", "efficiency") == {"tank|flow": _time(0.9, None)}
    plain, _view = with_storages(_input({"tank": {**storage, "unit_conversion": 1.0}}, [("tank", "x")], {"x": {}}))
    assert _rows(plain, "node", "inflow") == {"tank|state": _time(4.0, None, -6.0)}
    assert fee_to_state_unit(_time(3.0, None), 0.5) == _time(6.0, None)


def test_the_values_of_the_internal_parts_keep_where_they_come_from():
    """Each value that a storage parameter holds has the alternative and the origin of the storage's value, with its own
    numbers or new ones; a default and what the view works out are in no alternative.  A null cancels the value and the
    default: no value."""
    given = {"storage_method": ("base", "round_trip_combined_limit"), "unit_size_energy": ("base", 100.0),
             "unit_size_flow": ("base", 8.0), "unit_conversion": ("base", 0.5), "inflow": ("low", _time(4.0, -6.0)),
             "efficiency": ("high", _time(0.81, 0.64)), "other_operational_cost": ("low", 3.0),
             "constraint_charge_coeff": ("high", _time(1.0, 2.0)), "constraint_discharge_coeff": ("low", _time(3.0, 4.0)),
             "number_of_existing_storages": ("high", 2.0), "lifetime_technical": ("low", 20.0),
             "self_discharge_loss": ("high", _time(0.1, 0.2)), "penalty_down": ("high", None)}
    builder = InputBuilder(["base", "low", "high"], {"s": ["base", "low", "high"]}, "s")
    for name, dimensions in {**CLASSES, "connection__node": ("connection", "node")}.items():
        builder.add_class(name, dimensions)
    builder.add_entity("node", ("x",))
    builder.add_entity("storage", ("tank",))
    builder.add_entity("storage__node", ("tank", "x"))
    for name, (alternative, value) in given.items():
        kind = "map" if isinstance(value, MapValue) else "str" if isinstance(value, str) else "float"
        series = TIME_SERIES if name in ("inflow", "efficiency", "self_discharge_loss") else None
        builder.add_value("storage", name, ("tank",), alternative, value, None if value is None else kind, series)
    data, _view = with_storages(builder.build())

    def source(cls: str, name: str) -> dict[str, tuple]:
        return {",".join(v.entity): (v.alternative, v.origin) for v in data.values(cls, name)}

    flow, state = "tank|flow", "tank|state"
    assert source("connection", "efficiency") == {flow: ("high", TIME_SERIES)}
    assert source("connection", "other_operational_cost") == {flow: ("low", None)}
    assert source("connection", "virtual_unitsize") == {flow: ("base", None)}
    assert source("connection", "existing") == {flow: ("high", None)}
    assert source("connection", "lifetime_technical") == {flow: ("low", None)}
    assert source("connection__node", "constraint_flow_coeff") == {
        f"{flow},{state}": ("high", None), f"{flow},x": ("low", None)}
    assert source("node", "inflow") == {state: ("low", TIME_SERIES)}
    assert source("node", "self_discharge_loss") == {state: ("high", TIME_SERIES)}
    assert source("node", "virtual_unitsize") == {state: ("base", None)}
    for cls, name, entity in (("connection", "availability", flow), ("connection", "transfer_method", flow),
                              ("node", "penalty_method", state)):
        assert source(cls, name) == {entity: (None, None)}, name
    assert source("node", "penalty_down") == {}


def test_the_frame_of_a_converted_map_comes_from_the_columns(in_kg, monkeypatch):
    reader = SpineDbReader("sqlite:///not_read.sqlite", "s", data=in_kg)

    def refused(self):
        raise AssertionError("a map was read value by value")

    monkeypatch.setattr(MapView, "indexes", property(refused))
    monkeypatch.setattr(MapView, "values", property(refused))
    assert reader.parameter_explicit("node", "inflow").rows() == [
        ("tank|state", "t1", 2.0), ("tank|state", "t2", -3.0), ("x", "t1", -1.0), ("x", "t2", -2.0)]


def test_the_first_object_stays_as_it_is(in_kg):
    tables, entities, definitions = dict(in_kg.tables), in_kg.entities("node").copy(), dict(in_kg.definitions)
    numbers = {key: table.numbers.copy() for key, table in tables.items()}
    data, _view = with_storages(in_kg)
    assert in_kg.entities("node") == entities == [("x",)]
    assert in_kg.definitions == definitions
    assert in_kg.tables.keys() == tables.keys() and all(in_kg.tables[key] is tables[key] for key in tables)
    assert all(np.array_equal(tables[key].numbers, numbers[key], equal_nan=True) for key in tables)
    assert "storage__tie" not in in_kg.classes and data.entities("storage__tie") == [("tank|flow", "tank|state")]
    # What did not change is shared, and the facts of the source are the source's.
    assert data.tables["storage", "inflow"] is in_kg.tables["storage", "inflow"]
    assert data.whole is in_kg.whole


def test_the_input_errors_are_raised_by_the_step():
    data = _input({"bat": {"storage_method": "node_is_the_storage"}}, [("bat", "x")], {"x": {}})
    with pytest.raises(FlexToolConfigError, match="storage bat has no unit_size_energy above 0"):
        with_storages(data)


@pytest.mark.parametrize("asked", [{}, {"warn": True}], ids=["silent", "warn"])
def test_the_step_warns_only_when_asked(asked):
    """The input derivation asks for the warnings of the storages, the engine's reader of the same input does not."""
    data = _input({"idle": {"storage_method": "node_is_the_storage", "unit_size_energy": 1.0}}, [], {"x": {}})
    with capture_coded() as got:
        with_storages(data, **asked)
    assert got.names("W-0313") == (["idle"] if asked else [])


# -- the change itself ---------------------------------------------------------------------------------------


def _nested(first: MapValue, second: MapValue) -> MapValue:
    return MapValue("period", "str", ["p1", "p2"], [first, second])


def test_other_values_under_the_keys_of_a_nested_map():
    """An empty branch stays one; the map given stays as it is."""
    given = _nested(_time(1.0, 2.0), _time())
    held = _input({}, [], {"x": {"inflow": given}}).values("node", "inflow").held(0)
    doubled = held.with_values([_time(2.0, 4.0), _time()])
    assert isinstance(doubled, MapView)
    assert doubled == _nested(_time(2.0, 4.0), _time())
    assert held == given
    with pytest.raises(ValueError, match="3 values for a map of 2"):
        _input({}, [], {"x": {"inflow": _time(1.0, 2.0)}}).values("node", "inflow").held(0).with_values([1.0, 2.0, 3.0])


def test_a_changed_input():
    data = _input({}, [], {"a": {"inflow": 1.0, "penalty_up": 5.0}, "b": {"inflow": _time(2.0, 3.0)}})
    change = InputChange(data)
    change.add_class("made", ("node",))
    change.define(Definition("made", "level", 7.0, "float"))
    change.add_entity("made", ("a",))
    change.add_value("made", "level", ("a",), "high")
    change.add_entity("node", ("c",))
    change.share_value("node", "inflow", ("c",), data.values("node", "inflow"), 1)
    change.add_value("node", "inflow", ("a",), None, "base")
    change.remove_values("node", "penalty_up", {("a",)})
    changed = change.build()
    assert changed.classes["made"] == ClassInfo("made", ("node",), True, installed=False)
    assert changed.definition("made", "level").default == 7.0
    assert _rows(changed, "made", "level") == {"a": "high"}
    inflow = changed.values("node", "inflow")
    assert (inflow.height, len(inflow)) == (4, 3)  # (the null is a row, not a value)
    assert [(v.entity[0], v.type) for v in inflow.stored()] == [
        ("a", "float"), ("b", "map"), ("c", "map"), ("a", None)]
    assert inflow.frame().rows() == [
        ("a", None, 1.0), ("b", "t1", 2.0), ("b", "t2", 3.0), ("c", "t1", 2.0), ("c", "t2", 3.0)]
    ((keys, rows),) = inflow.key_lists()
    assert keys.keys.equals(pl.DataFrame({"k0": ["t1", "t2"]})) and rows.tolist() == [1, 2]
    assert ("node", "penalty_up") not in changed.tables and len(changed.values("node", "penalty_up")) == 0


def test_a_change_of_a_changed_input_shares_the_first_ones_tables():
    data = _input({}, [], {"a": {"inflow": _time(2.0, 3.0)}})
    for name in ("b", "c"):
        change = InputChange(data)
        change.add_entity("node", (name,))
        change.share_value("node", "inflow", (name,), data.values("node", "inflow"), data.values("node", "inflow").height - 1)
        data = change.build()
    inflow = data.values("node", "inflow")
    assert _rows(data, "node", "inflow") == dict.fromkeys("abc", _time(2.0, 3.0))
    assert len({id(table) for table, _row in inflow.places}) == 1


def test_a_class_or_parameter_that_the_input_lacks_cannot_be_filled():
    change = InputChange(_input({}, [], {"a": {}}))
    with pytest.raises(KeyError, match="no class 'made'"):
        change.add_entity("made", ("a",))
    with pytest.raises(KeyError, match="no parameter 'level' of class 'node'"):
        change.add_value("node", "level", ("a",), 1.0)
