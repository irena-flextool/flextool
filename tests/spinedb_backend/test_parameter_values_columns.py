"""``SpineDBBackend.parameter_values_many`` builds each spec frame column by column, one read per parameter.

The frames are the text the legacy row loop wrote: ``str()`` of every value and index (``1e-05``, not polars'
``0.00001``), ``convert_map_to_table`` rows for a map deeper than one level (padded with ``None``, the leaf as
text), the header's width (shorter rows padded with ``""``, longer ones truncated), and the rows in the spec's
``cl_pars`` order, then the database order of the values.  Expected frames are written out by hand from the
values below.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from flextool.update_flextool.db_handle import open_database_mapping


def _build_db(sqlite_path: Path) -> str:
    """Class ``widget``; parameter ``coef`` on four entities, ``coef2`` on one:

    * ``a``: Map time → {t1: 1e-05, t2: 2.5} (rank 1)
    * ``b``: 0.1 (float)
    * ``c``: Map period → {p1: Map time → {t1: 3.0, t2: 4.0}} (rank 2)
    * ``d``: Map {p1: Map {t1: 1.0}, p2: 5.0} (rank 2, branches of different depth)
    * ``coef2`` of ``b``: 7.0
    """
    from spinedb_api.parameter_value import Map, to_database

    url = f"sqlite:///{sqlite_path.as_posix()}"
    values = [
        ("coef", "a", Map(["t1", "t2"], [1e-05, 2.5], index_name="time")),
        ("coef", "b", 0.1),
        ("coef", "c", Map(["p1"], [Map(["t1", "t2"], [3.0, 4.0], index_name="time")], index_name="period")),
        ("coef", "d", Map(["p1", "p2"], [Map(["t1"], [1.0]), 5.0])),
        ("coef2", "b", 7.0),
    ]
    with open_database_mapping(url, create=True) as db:
        db.add_scenario_item(name="Base")
        db.add_scenario_alternative_item(scenario_name="Base", alternative_name="Base", rank=1)
        db.add_entity_class_item(name="widget")
        for par in ("coef", "coef2"):
            db.add_parameter_definition_item(name=par, entity_class_name="widget")
        for name in ("a", "b", "c", "d"):
            db.add_entity_item(entity_class_name="widget", name=name)
        for par, name, value in values:
            db_val, db_type = to_database(value)
            db.add_parameter_value_item(
                entity_class_name="widget", parameter_definition_name=par,
                entity_byname=(name,), alternative_name="Base", value=db_val, type=db_type)
        db.commit_session("seed")
    return url


@pytest.fixture
def backend(tmp_path: Path):
    from flextool.spinedb_backend import SpineDBBackend

    b = SpineDBBackend(_build_db(tmp_path / "widget.sqlite"), "Base")
    yield b
    b.close()


COEF = [("widget", "coef")]
SPECS = [
    # 0: rank-1 maps: (entity, index, str(value)); 1e-05 stays as Python writes it
    dict(cl_pars=COEF, header="widget,time,v", filter_in_type=["1d_map"]),
    # 1: rank-2 maps: convert_map_to_table rows; d's short branch is padded with None, its leaf the text "None"
    dict(cl_pars=COEF, header="widget,period,time,v", filter_in_type=["2d_map"]),
    # 2: the scalar
    dict(cl_pars=COEF, header="widget,v", filter_in_type=["float"]),
    # 3: no_value: the index only
    dict(cl_pars=COEF, header="widget,time", filter_in_type=["1d_map"], no_value=True),
    # 4: param_print: the parameter name after the entity; coef2 first (cl_pars order), then coef
    dict(cl_pars=[("widget", "coef2"), ("widget", "coef")], header="widget,param,v", filter_in_type=["float"],
         param_print=True),
    # 5: a header narrower than the rows truncates, a wider one pads with ""
    dict(cl_pars=COEF, header="widget,time", filter_in_type=["1d_map"]),
    dict(cl_pars=COEF, header="widget,time,v,extra", filter_in_type=["1d_map"]),
]


def _frame(header: str, rows: list[tuple[str, ...]]) -> pl.DataFrame:
    cols = header.split(",")
    return pl.DataFrame([list(r) for r in rows], schema={c: pl.Utf8 for c in cols}, orient="row")


EXPECTED = [
    _frame("widget,time,v", [("a", "t1", "1e-05"), ("a", "t2", "2.5")]),
    _frame("widget,period,time,v", [("c", "p1", "t1", "3.0"), ("c", "p1", "t2", "4.0"),
                                    ("d", "p1", "t1", "1.0"), ("d", "p2", "5.0", "None")]),
    _frame("widget,v", [("b", "0.1")]),
    _frame("widget,time", [("a", "t1"), ("a", "t2")]),
    _frame("widget,param,v", [("b", "coef2", "7.0"), ("b", "coef", "0.1")]),
    _frame("widget,time", [("a", "t1"), ("a", "t2")]),
    _frame("widget,time,v,extra", [("a", "t1", "1e-05", ""), ("a", "t2", "2.5", "")]),
]


def test_frames_are_the_hand_derived_text(backend) -> None:
    frames = backend.parameter_values_many(SPECS)
    for i, (got, want) in enumerate(zip(frames, EXPECTED)):
        assert got.schema == want.schema, i
        assert got.equals(want), (i, got, want)


def test_one_spec_at_a_time_gives_the_same_frames(backend) -> None:
    for spec, want in zip(SPECS, EXPECTED):
        assert backend.parameter_values(**spec).equals(want)


def test_no_value_is_left_parsed_on_the_items(backend) -> None:
    """The values are decoded without spinedb-api's per-item parse cache, so no parsed series outlives its
    row (the memory contract the input derivation relies on for large time series)."""
    backend.parameter_values_many(SPECS)
    items = backend.parameter_value_items("widget", "coef") + backend.parameter_value_items("widget", "coef2")
    assert len(items) == 5
    assert not any(item.mapped_item.has_value_been_parsed() for item in items)


def test_decode_value_matches_spinedb_api() -> None:
    """``decode_value`` gives spinedb-api's parse and dimension count from one decode."""
    from spinedb_api.parameter_value import Map, from_database, from_database_to_dimension_count, to_database

    from flextool.spinedb_backend._backend import decode_value

    for value in (2.5, "x", True, Map(["t1"], [1.0]), Map(["p1"], [Map(["t1"], [1.0])])):
        raw, typ = to_database(value)
        parsed, rank = decode_value(raw, typ)
        assert parsed == from_database(raw, typ)
        assert rank == from_database_to_dimension_count(raw, typ)
    raw, typ = to_database(Map(["p1"], [Map(["t1"], [1.0])]))
    assert decode_value(raw, typ, map_ranks=(1,)) == (None, 2)
