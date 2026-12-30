"""The frames that the engine's reader makes of the input object: straight from its columns where they hold all of a
parameter, value by value where they do not.  The expected rows are written out by hand from the values given."""

from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._inmemory_reader import InMemoryReader
from flextool.engine.input._spinedb_reader import SpineDbReader
from flextool.input_data import MapValue, MapView
from tests.db_utils import b64, new_db

AVAILABILITY = ("unit", "availability")  # its levels are placed by period / time
PROFILE = ("profile", "profile")  # its levels are placed by their depth


def _map(values: dict, *names: str) -> dict:
    """The stored form of a map; *names* are the index names by level."""
    data = [[key, {"type": "map", **_map(v, *names[1:])} if isinstance(v, dict) else v] for key, v in values.items()]
    return {"index_type": "str", "index_name": names[0], "data": data}


def _reader(tmp_path, parameter: tuple[str, str], values: dict, **options) -> SpineDbReader:
    """A reader of one parameter: *values* by entity, a map as ``(dict, index names...)``."""
    entity_class, name = parameter
    url = new_db(
        tmp_path / "input.sqlite",
        alternatives=[["base", ""]],
        scenarios=[["s", False, ""]],
        scenario_alternatives=[["s", "base", None]],
        entities=[[entity_class, entity] for entity in values],
        entity_alternatives=[[entity_class, entity, "base", True] for entity in values],
        parameter_values=[
            [entity_class, entity, name, b64(_map(*value), "map") if isinstance(value, tuple) else value, "base"]
            for entity, value in values.items()],
    )
    return SpineDbReader(url, "s", **options)


@pytest.fixture
def no_value_is_read(monkeypatch):
    """Asking a map for the list of its keys or values fails."""

    def refused(self):
        raise AssertionError("a map was read value by value")

    monkeypatch.setattr(MapView, "indexes", property(refused))
    monkeypatch.setattr(MapView, "values", property(refused))


def _check(frame: pl.DataFrame, schema: dict, rows: list[tuple]) -> None:
    assert dict(frame.schema) == {**schema, "value": pl.Float64}
    assert frame.rows() == rows


TEXT = pl.String


@pytest.mark.parametrize("parameter", [AVAILABILITY, PROFILE])
def test_maps_with_the_same_keys_beside_a_number(tmp_path, no_value_is_read, parameter):
    reader = _reader(tmp_path, parameter, {
        "a": ({"t1": 1.0, "t2": 2.0}, "time"), "b": ({"t1": 3.0, "t2": 4.0}, "time"), "c": 5.0})
    _check(reader.parameter_explicit(*parameter), {"name": TEXT, "t": TEXT},
           [("a", "t1", 1.0), ("a", "t2", 2.0), ("b", "t1", 3.0), ("b", "t2", 4.0), ("c", None, 5.0)])


def test_the_order_of_a_map_and_of_its_keys(tmp_path, no_value_is_read):
    reader = _reader(tmp_path, PROFILE, {"a": ({"t9": 1.0, "t10": 2.0}, "time")})
    schema = {"name": TEXT, "t": TEXT}
    _check(reader.parameter_in_map_order(*PROFILE), schema, [("a", "t9", 1.0), ("a", "t10", 2.0)])
    _check(reader.parameter(*PROFILE), schema, [("a", "t10", 2.0), ("a", "t9", 1.0)])


def test_each_value_has_its_own_levels_by_period_and_time(tmp_path, no_value_is_read):
    """A time map does not land in the period column, although both are the first level of their value."""
    reader = _reader(tmp_path, AVAILABILITY, {
        "a": ({"p1": 0.1, "p2": 0.2}, "period"),
        "b": ({"p1": {"t1": 0.3}, "p2": {"t1": 0.4}}, "period", "time"),
        "c": ({"t1": 0.5}, "time")})
    _check(reader.parameter_explicit(*AVAILABILITY), {"name": TEXT, "period": TEXT, "t": TEXT},
           [("a", "p1", None, 0.1), ("a", "p2", None, 0.2), ("b", "p1", "t1", 0.3), ("b", "p2", "t1", 0.4),
            ("c", None, "t1", 0.5)])


def test_a_branch_that_ends_earlier(tmp_path, no_value_is_read):
    reader = _reader(tmp_path, PROFILE, {"a": ({"p1": {"t1": 1.0, "t2": 2.0}, "p2": 7.0}, "period", "time")})
    _check(reader.parameter_explicit(*PROFILE), {"name": TEXT, "period": TEXT, "t": TEXT},
           [("a", "p1", "t1", 1.0), ("a", "p1", "t2", 2.0), ("a", "p2", None, 7.0)])


@pytest.mark.parametrize("parameter", [AVAILABILITY, PROFILE])
def test_an_empty_branch_has_no_row(tmp_path, parameter):
    reader = _reader(tmp_path, parameter, {"a": ({"p1": {}, "p2": {"t1": 3.0}}, "period", "time"), "b": 4.0})
    _check(reader.parameter_explicit(*parameter), {"name": TEXT, "period": TEXT, "t": TEXT},
           [("a", "p2", "t1", 3.0), ("b", None, None, 4.0)])


def test_an_empty_map_beside_a_number_leaves_a_column_without_keys(tmp_path):
    reader = _reader(tmp_path, PROFILE, {"a": ({}, "time"), "b": 4.0})
    _check(reader.parameter_explicit(*PROFILE), {"name": TEXT, "t": pl.Null}, [("b", None, 4.0)])


def test_a_text_and_a_null_in_a_map(tmp_path):
    """A number that is stored as text is read as the number, also beside a map that the columns hold completely."""
    reader = _reader(tmp_path, PROFILE, {"a": ({"t1": "1.5", "t2": None}, "time"), "b": ({"t1": 2.0}, "time")})
    _check(reader.parameter_explicit(*PROFILE), {"name": TEXT, "t": TEXT},
           [("a", "t1", 1.5), ("a", "t2", None), ("b", "t1", 2.0)])


def test_the_keys_that_the_scenario_does_not_have_are_dropped(tmp_path, no_value_is_read):
    """In axis-Enum mode: t3 is no time step of the scenario; the row without a key stays."""
    steps = pl.Enum(["t1", "t2"])
    reader = _reader(tmp_path, PROFILE, {"a": ({"t1": 1.0, "t3": 3.0}, "time"), "b": 4.0}, axis_enums={"t": steps})
    _check(reader.parameter_explicit(*PROFILE), {"name": TEXT, "t": steps}, [("a", "t1", 1.0), ("b", None, 4.0)])


def test_the_explicit_values_of_both_readers(tmp_path):
    """The in-memory reader makes of its rows the values that the database reader has."""
    expected = {
        ("a",): MapValue("period", "str", ["p1", "p2"], [MapValue("time", "str", ["t1"], [1.0]),
                                                      MapValue("time", "str", ["t1"], [2.0])]),
        ("b",): MapValue("time", "str", ["t1", "t2"], [3.0, 4.0]),
        ("c",): 5.0}
    reader = _reader(tmp_path, PROFILE, {
        "a": ({"p1": {"t1": 1.0}, "p2": {"t1": 2.0}}, "period", "time"), "b": ({"t1": 3.0, "t2": 4.0}, "time"), "c": 5.0})
    rows = pl.DataFrame(
        [("a", "p1", "t1", 1.0), ("a", "p2", "t1", 2.0), ("b", None, "t1", 3.0), ("b", None, "t2", 4.0), ("c", None, None, 5.0)],
        schema=["name", "period", "t", "value"], orient="row")
    memory = InMemoryReader({"profile": pl.DataFrame({"name": ["a", "b", "c"]})}, {PROFILE: rows})
    for source in (reader, memory):
        assert source.explicit_values(*PROFILE) == expected
        with pytest.raises(KeyError):
            source.explicit_values("profile", "no_such_parameter")
