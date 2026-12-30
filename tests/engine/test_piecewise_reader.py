"""The engine reader of ``unit.piecewise_linear_efficiency`` and the process classification (T3 / T7 reader side).

* :func:`_param_shapes.piecewise_curve_frame` reads a curve (1 level: load share -> efficiency, float or string
  keys, any index name but period / time) and a curve per period (2 levels) into ``(p, d, load, eff)``, the load
  keys bit-equal to the authored floats, with the axis enums on (a key is never cast or trimmed against the
  period vocabulary); a constant or a deeper value is the shape resolver's error.
* A constant curve and the equivalent period map classify the same and give the same lines in every period.
* The engine's piecewise flags (``params/_derived._process_method._piecewise_flags``) equal the input derivation's,
  and the input derivation (``derive_process_method``, whose ``input/process_method`` the engine reads) gives
  every unit its method and classification columns.
* The ``seg`` axis vocabulary is ``"0"`` .. the most points of a curve.

The database is built from ``schemas/spinedb_schema.json`` (the session ``schema_db_url``, copied).
"""
from __future__ import annotations

import logging

import polars as pl
import pytest
from spinedb_api import Map, to_database

from flextool.engine.input._piecewise_curve import curve_lines, unit_flags, unit_flags_frame
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.update_flextool.db_handle import open_database_mapping

from tests.db_utils import new_db

O1 = [(0.4, 0.30), (0.7, 0.40), (1.0, 0.42)]
ELECTROLYSER = [(0.2, 0.70), (0.6, 0.66), (1.0, 0.60)]
PERIODS = ["p2030", "p2035"]


def _curve(points, **kw) -> Map:
    return Map([k for k, _ in points], [e for _, e in points], **kw)


CURVES = {
    "A": _curve(O1),                                                   # constant, float keys, unnamed
    "B": Map(["0.4", "0.7", "1"], [0.30, 0.40, 0.42]),                 # constant, string keys, unnamed
    "C": Map(PERIODS, [_curve(O1), _curve(O1)], index_name="period"),  # the equivalent period map of A
    "D": _curve(ELECTROLYSER, index_name="load_share"),
    "E": Map(PERIODS, [_curve([(0.5, 0.40), (1.0, 0.50)]), _curve([(0.5, 0.55), (1.0, 0.50)])]),  # O4, unnamed
    "F": _curve([(0.4, 0.30), (1.0, 0.42)]),                           # one rising line
}


def _db(tmp_path_factory, curves: dict) -> str:
    path = tmp_path_factory.mktemp("piecewise_reader") / "db.sqlite"
    new_db(path)
    url = f"sqlite:///{path}"
    with open_database_mapping(url) as db:
        db.add_scenario(name="s")
        db.add_scenario_alternative(scenario_name="s", alternative_name="base", rank=1)
        ents = [("node", ("fuel",)), ("node", ("elec",)), ("solve", ("s1",))]
        for u in curves:
            ents += [("unit", (u,)), ("unit__inputNode", (u, "fuel")), ("unit__outputNode", (u, "elec"))]
        for cls, byname in ents:
            db.add_entity(entity_class_name=cls, entity_byname=byname)
            if cls in ("node", "unit"):
                db.add_entity_alternative(entity_class_name=cls, entity_byname=byname, alternative_name="base",
                                          active=True)
        vals = [("solve", ("s1",), "years_represented", Map(PERIODS, [1.0, 1.0], index_name="period"))]
        for u, curve in curves.items():
            vals += [("unit", (u,), "conversion_method", "piecewise_linear"),
                     ("unit", (u,), "piecewise_linear_efficiency", curve)]
        for cls, byname, param, value in vals:
            val, typ = to_database(value)
            db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=param,
                                   alternative_name="base", value=val, type=typ)
        db.commit_session("piecewise reader test")
    return url


def _reader(url: str):
    from flextool.engine.input._spinedb_reader import SpineDbReader
    from flextool.input_data import load_input
    from flextool.spinedb_backend._axis_enums import build_scenario_axis_enums

    enums, contract = build_scenario_axis_enums(load_input(url, "s"))
    return SpineDbReader(url, "s", axis_enums=enums, contract=contract), enums


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    url = _db(tmp_path_factory, CURVES)
    reader, enums = _reader(url)
    return url, reader, enums


def test_reader_shapes(built) -> None:
    from flextool.engine.input._param_shapes import piecewise_curve_frame

    _url, reader, _enums = built
    frame = piecewise_curve_frame(reader)
    assert frame.schema == pl.Schema({"p": pl.Utf8, "d": pl.Utf8, "load": pl.Float64, "eff": pl.Float64})
    got = {(p, d): [] for p, d in frame.select("p", "d").unique().rows()}
    for p, d, load, eff in frame.rows():
        got[(p, d)].append((load, eff))
    expected = {("A", None): O1, ("B", None): O1, ("C", "p2030"): O1, ("C", "p2035"): O1,
                ("D", None): ELECTROLYSER, ("E", "p2030"): [(0.5, 0.40), (1.0, 0.50)],
                ("E", "p2035"): [(0.5, 0.55), (1.0, 0.50)], ("F", None): [(0.4, 0.30), (1.0, 0.42)]}
    assert got == expected  # exact floats: 0.4 / 0.7 read bit-equal from float and string keys


def test_constant_curve_equals_its_period_map(built) -> None:
    from flextool.engine.input._param_shapes import piecewise_curve_frame

    frame = piecewise_curve_frame(built[1])
    flags = unit_flags(frame)
    assert flags["A"] == flags["B"] == flags["C"]
    for online in ({"A", "C"}, set()):
        lines = curve_lines(frame.filter(pl.col("p").is_in(["A", "C"])), online)
        by_unit = {p: lines.filter(pl.col("p") == p).drop("p", "d") for p in ("A", "C")}
        c = lines.filter(pl.col("p") == "C")
        assert set(c["d"].to_list()) == set(PERIODS)
        for d in PERIODS:
            assert c.filter(pl.col("d") == d).drop("p", "d").equals(by_unit["A"])


def test_flags_and_methods(built) -> None:
    """Flags: engine (SpineDbReader) = input derivation (the curves of the input object); the methods of the run's process
    classification (``input/process_method``, which the engine reads)."""
    from flextool.engine.preprocess.params._derived._process_method import _piecewise_flags
    from flextool.input_data import load_input
    from flextool.input_derivation._piecewise import parse_piecewise_curves
    from flextool.input_derivation._process_method import derive_process_method

    url, reader, _enums = built
    data = load_input(url, alternatives="all")
    parsed = parse_piecewise_curves(data)
    frames: dict[str, pl.DataFrame] = {}

    class _Provider:
        def has(self, key):
            return key in frames

        def get(self, key):
            return frames[key]

        def put(self, key, frame):
            frames[key] = frame

    derive_process_method(data, _Provider(), logging.getLogger("test_piecewise_reader"), ct_method_overrides={},
                          curves=parsed.frame)
    assert {unit: parsed.errors(unit, set(PERIODS)) for unit in parsed.by_unit} == dict.fromkeys(CURVES, [])
    assert _piecewise_flags(reader).equals(unit_flags_frame(parsed.frame))
    pm = frames["input/process_method"]
    methods = dict(zip(pm["process"].to_list(), pm["method"].to_list()))
    assert {u: methods[u] for u in CURVES} == {
        "A": "method_1way_nvar_LP", "B": "method_1way_nvar_LP", "C": "method_1way_nvar_LP",
        "D": "method_1way_nvar_off", "E": "method_1way_nvar_LP", "F": "method_1way_1var_LP"}
    # The classification columns the engine reads: nvar = a forked unit (two or more lines), LP = start-ups
    # (the automatic linear ones of a curve that rises from its first point).
    rows = {p: (ct, st, fk, kl) for p, ct, st, fk, kl in pm.select("process", "ct", "startup", "fork", "klass").rows()}
    assert {u: rows[u] for u in CURVES} == {
        u: ("piecewise_linear", "linear" if methods[u].endswith("_LP") else "no_startup",
            "fork_yes" if "_nvar_" in methods[u] else "fork_no", "unit") for u in CURVES}


def test_seg_axis_vocabulary(built) -> None:
    assert built[2]["seg"].categories.to_list() == ["0", "1", "2", "3"]


def test_a_constant_curve_is_refused_before_the_reader(tmp_path_factory) -> None:
    """A constant ``piecewise_linear_efficiency`` (the schema allows only maps of 1 or 2 levels) stops the scenario's
    build at the value-type check, before a reader is made."""
    url = _db(tmp_path_factory, {"A": 0.4})
    with pytest.raises(FlexToolConfigError, match="unit 'A', parameter 'piecewise_linear_efficiency' \\(alternative "
                                                  "'base'\\): a number; piecewise_linear_efficiency takes a map with 1 "
                                                  "or 2 index levels"):
        _reader(url)
