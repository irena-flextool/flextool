"""The DB reader's parameter frames: memoised for the reader's lifetime, unrolled one level of leaves at a time.

Memo (``SpineDbReader._frame_memo``): a frame is a pure function of the reader's input object, which changes after
construction only for the ``solve`` class (``register_derived_solve``, ``remove_solve_values``).  Those two drop
the ``solve`` frames, so a read after them sees the change; every other frame is the same object on every read.

Unroll: a map of scalars (a Spine time series is read as the map of its stamps) and an array are written one level at
a time.  The expected frames below
are written out by hand from the values the fixture stores.

The database is the shipped schema with a class and parameters of its own, built in the pytest tmp dir (never a
checked-in ``.sqlite``).
"""
from __future__ import annotations


import polars as pl
import pytest

import spinedb_api as api
from spinedb_api import DatabaseMapping

from flextool.engine import SpineDbReader
from tests.db_utils import new_db


def _add(db, cls: str, byname: tuple, par: str, value) -> None:
    v, t = api.to_database(value)
    db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=par,
                           alternative_name="Base", value=v, type=t)


@pytest.fixture
def url(tmp_path) -> str:
    url = new_db(tmp_path / "reader.sqlite", alternatives=["Base"])
    db = DatabaseMapping(url)
    db.add_entity_class(name="unit__node", dimension_name_list=("node", "node"))
    for par in ("flat", "ts", "arr", "jagged", "dup", "scalar"):
        db.add_parameter_definition(entity_class_name="node", name=par)
    db.add_parameter_definition(entity_class_name="unit__node", name="cost")
    db.add_scenario(name="s")
    db.add_scenario_alternative(scenario_name="s", alternative_name="Base", rank=1)
    for n in ("a", "b"):
        db.add_entity(entity_class_name="node", name=n)
        db.add_entity_alternative(entity_class_name="node", entity_byname=(n,), alternative_name="Base", active=True)
    db.add_entity(entity_class_name="unit__node", element_name_list=("a", "b"))
    db.add_entity(entity_class_name="solve", name="y1")
    _add(db, "node", ("a",), "flat", api.Map(["k1", "k2", "k3"], [1.0, 2.0, 3.0]))
    _add(db, "node", ("b",), "flat", api.Map(["k1"], [5.0]))
    _add(db, "node", ("a",), "ts", api.TimeSeriesFixedResolution("2020-01-01T00:00", "1h", [0.5, 0.25], False, False))
    _add(db, "node", ("a",), "arr", api.Array(["x", "y", "z"]))
    # Jagged: a Map whose values mix a Map and a scalar (walked per child; the inner Map is one level of leaves).
    _add(db, "node", ("a",), "jagged", api.Map(["p1", "p2"], [api.Map(["t1", "t2"], [8.0, 9.0]), 7.0]))
    # Both levels named ``x``: the inner level is the column ``x_2``.
    _add(db, "node", ("a",), "dup", api.Map(["o1", "o2"], [api.Map(["i1"], [1.0], index_name="x"),
                                                           api.Map(["i2", "i3"], [2.0, 3.0], index_name="x")],
                                            index_name="x"))
    _add(db, "node", ("a",), "scalar", 4.0)
    _add(db, "unit__node", ("a", "b"), "cost", api.Map(["c1", "c2"], [10.0, 20.0]))
    _add(db, "solve", ("y1",), "solve_mode", "single_solve")
    _add(db, "solve", ("y1",), "years_represented", api.Map(["p1", "p2"], [1.0, 5.0], index_name="period"))
    db.commit_session("reader")
    db.close()
    return url


def _rows(df: pl.DataFrame) -> list[tuple]:
    return [tuple(r) for r in df.iter_rows()]


def test_flat_map_rows(url) -> None:
    df = SpineDbReader(url, "s").parameter("node", "flat")
    assert df.columns == ["name", "x", "value"]
    assert _rows(df) == [("a", "k1", 1.0), ("a", "k2", 2.0), ("a", "k3", 3.0), ("b", "k1", 5.0)]


def test_relationship_map_rows(url) -> None:
    df = SpineDbReader(url, "s").parameter("unit__node", "cost")
    assert df.columns == ["node_1", "node_2", "x", "value"]
    assert _rows(df) == [("a", "b", "c1", 10.0), ("a", "b", "c2", 20.0)]


def test_time_series_and_array_rows(url) -> None:
    r = SpineDbReader(url, "s")
    ts = r.parameter("node", "ts")
    assert ts.columns == ["name", "t", "value"]
    # A Spine time series is read as the time map of its stamps as text (spinedb_backend._time_series_maps): the
    # form date-time timelines name their steps in, so the rows join the timeline's steps.
    assert _rows(ts) == [("a", "2020-01-01T00:00:00", 0.5), ("a", "2020-01-01T01:00:00", 0.25)]
    arr = r.parameter_in_map_order("node", "arr")
    assert arr.columns == ["name", "_array_index", "value"]
    assert _rows(arr) == [("a", 0, "x"), ("a", 1, "y"), ("a", 2, "z")]


def test_jagged_and_duplicate_label_rows(url) -> None:
    r = SpineDbReader(url, "s")
    jag = r.parameter_in_map_order("node", "jagged")
    # Index columns come from the first child (two unnamed levels: Spine's default label ``x``, then ``x_2``); the
    # scalar leaf pads the inner level with null.
    assert jag.columns == ["name", "x", "x_2", "value"]
    assert _rows(jag) == [("a", "p1", "t1", 8.0), ("a", "p1", "t2", 9.0), ("a", "p2", None, 7.0)]
    dup = r.parameter("node", "dup")
    assert dup.columns == ["name", "x", "x_2", "value"]
    assert _rows(dup) == [("a", "o1", "i1", 1.0), ("a", "o2", "i2", 2.0), ("a", "o2", "i3", 3.0)]


def test_frames_memoised_per_reader(url) -> None:
    r = SpineDbReader(url, "s")
    for read in (r.parameter, r.parameter_explicit, r.parameter_in_map_order):
        assert read("node", "flat") is read("node", "flat")
    assert r.parameter_for_entities("node", "flat", ["b"]) is r.parameter_for_entities("node", "flat", {"b"})
    assert _rows(r.parameter_for_entities("node", "flat", ["b"])) == [("b", "k1", 5.0)]
    # The three kinds are separate entries: the explicit frame of a scalar parameter has no default rows.
    assert r.parameter("node", "flat") is not r.parameter_explicit("node", "flat")


def test_register_derived_solve_drops_solve_frames(url) -> None:
    r = SpineDbReader(url, "s")
    node_frame = r.parameter("node", "flat")
    assert _rows(r.parameter("solve", "solve_mode")) == [("y1", "single_solve")]
    assert _rows(r.parameter_explicit("solve", "years_represented")) == [("y1", "p1", 1.0), ("y1", "p2", 5.0)]
    r.register_derived_solve("y1", "y1__copy", drop=("years_represented",))
    assert _rows(r.parameter("solve", "solve_mode")) == [("y1", "single_solve"), ("y1__copy", "single_solve")]
    assert _rows(r.parameter_explicit("solve", "years_represented")) == [("y1", "p1", 1.0), ("y1", "p2", 5.0)]
    assert r.parameter("node", "flat") is node_frame  # other classes keep their frames


def test_remove_solve_values_drops_solve_frames(url) -> None:
    r = SpineDbReader(url, "s")
    assert r.parameter("solve", "years_represented").height == 2
    r.remove_solve_values({"y1": ["years_represented"]})
    assert r.parameter("solve", "years_represented").height == 0
    assert r.parameter_explicit("solve", "years_represented").height == 0


def test_without_entities_view_has_its_own_frames(url) -> None:
    r = SpineDbReader(url, "s")
    full = r.parameter("node", "flat")
    view = r.without_entities("node", "flat", [("a",)])
    assert _rows(view.parameter("node", "flat")) == [("b", "k1", 5.0)]
    assert r.parameter("node", "flat") is full


def test_view_sees_a_solve_registered_after_it(url) -> None:
    """A view follows the reader's input: a solve registered on the reader after the view read the ``solve`` frame shows
    in the view's next read too (its frames of that class are dropped with the reader's), and a value removed from the
    reader is gone from the view.  The view keeps what it leaves out."""
    r = SpineDbReader(url, "s")
    view = r.without_entities("node", "flat", [("a",)])
    assert _rows(view.parameter("solve", "solve_mode")) == [("y1", "single_solve")]
    r.register_derived_solve("y1", "y1__copy")
    assert _rows(view.parameter("solve", "solve_mode")) == [("y1", "single_solve"), ("y1__copy", "single_solve")]
    r.remove_solve_values({"y1": ["years_represented"]})
    assert _rows(view.parameter("solve", "years_represented")) == [("y1__copy", "p1", 1.0), ("y1__copy", "p2", 5.0)]
    assert _rows(view.parameter("node", "flat")) == [("b", "k1", 5.0)]
