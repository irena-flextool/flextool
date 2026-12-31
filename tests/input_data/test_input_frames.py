"""The frames of the spec lists (``input_derivation/_input_frames.py``).

Every cell is the ``str()`` of a name, a key or a value (``1e-05``, not polars' ``0.00001``).  A map deeper than one level
gives a row per leaf; a leaf above the deepest level stands right after its keys and the last column is then ``None``.  A
row shorter than the header is filled with ``""``, a longer one cut.  The rows follow the spec's ``cl_pars``, then the
input's order.  The expected frames are written out by hand from the values given."""

from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._input_steps import without_startup_only_arcs
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_data import ArrayValue, InputBuilder, MapValue, UnreadValue
from flextool.input_derivation import _input_frames
from flextool.input_derivation._input_frames import InputFrames

COEF = [("widget", "coef")]


def _map(label: str = "x", **values) -> MapValue:
    return MapValue(label, "str", list(values), list(values.values()))


def _frames(values: list[tuple], *, defaults: dict[str, object] | None = None) -> InputFrames:
    """Class ``widget`` with the entities and *values* ``(parameter, entity, value)`` given, and a class ``pair`` of two
    widgets with the entity (a, b).  A value of :class:`UnreadValue` is a duration."""
    builder = InputBuilder(["base"], {"s": ["base"]}, "s")
    builder.add_class("widget")
    builder.add_class("pair", ("widget", "widget"))
    for name in dict.fromkeys(["a", "b", *(entity for _, entity, _ in values if isinstance(entity, str))]):
        builder.add_entity("widget", (name,))
    builder.add_entity("pair", ("a", "b"))
    for parameter in dict.fromkeys(["coef", *(defaults or {}), *(parameter for parameter, *_ in values)]):
        default = (defaults or {}).get(parameter)
        kind = {str: "str", bool: "bool", int: "float", float: "float", type(None): None}.get(type(default), "map")
        for cls in ("widget", "pair"):
            builder.add_definition(cls, parameter, default, kind)
    for parameter, entity, value in values:
        kind = {MapValue: "map", ArrayValue: "array", str: "str", bool: "bool", float: "float", UnreadValue: "duration",
                type(None): None}[type(value)]
        cls, byname = ("widget", (entity,)) if isinstance(entity, str) else ("pair", entity)
        builder.add_value(cls, parameter, byname, "base", value, kind)
    return InputFrames(builder.build())


def _frame(header: str, rows: list[tuple[str, ...]]) -> pl.DataFrame:
    return pl.DataFrame([list(row) for row in rows], schema=dict.fromkeys(header.split(","), pl.String), orient="row")


def _assert_frame(got: pl.DataFrame, header: str, rows: list[tuple[str, ...]]) -> None:
    want = _frame(header, rows)
    assert got.schema == want.schema
    assert got.rows() == want.rows()


@pytest.fixture
def frames() -> InputFrames:
    """``coef`` of a: time → {t1: 1e-05, t2: 2.5}; b: 0.1; c: period → time → {p1: {t1: 3, t2: 4}}; d: {p1: {t1: 1}, p2: 5},
    branches of different depth.  ``coef2`` of b: 7."""
    return _frames([
        ("coef", "a", _map("time", t1=1e-05, t2=2.5)),
        ("coef", "b", 0.1),
        ("coef", "c", _map("period", p1=_map("time", t1=3.0, t2=4.0))),
        ("coef", "d", _map(p1=_map(t1=1.0), p2=5.0)),
        ("coef2", "b", 7.0)])


SPECS = [
    (dict(cl_pars=COEF, header="widget,time,v", filter_in_type=["1d_map"]), [("a", "t1", "1e-05"), ("a", "t2", "2.5")]),
    (dict(cl_pars=COEF, header="widget,period,time,v", filter_in_type=["2d_map"]),
     [("c", "p1", "t1", "3.0"), ("c", "p1", "t2", "4.0"), ("d", "p1", "t1", "1.0"), ("d", "p2", "5.0", "None")]),
    (dict(cl_pars=COEF, header="widget,v", filter_in_type=["float"]), [("b", "0.1")]),
    (dict(cl_pars=COEF, header="widget,time", filter_in_type=["1d_map"], no_value=True), [("a", "t1"), ("a", "t2")]),
    (dict(cl_pars=COEF, header="widget,period,time", filter_in_type=["2d_map"], no_value=True),
     [("c", "p1", "t1"), ("c", "p1", "t2"), ("d", "p1", "t1"), ("d", "p2", "5.0")]),
    # The parameter's name after the entity; the order of cl_pars.
    (dict(cl_pars=[("widget", "coef2"), ("widget", "coef")], header="widget,param,v", filter_in_type=["float"],
          param_print=True), [("b", "coef2", "7.0"), ("b", "coef", "0.1")]),
    (dict(cl_pars=COEF, header="param,v", filter_in_type=["float"], param_print=True, no_entity=True), [("coef", "0.1")]),
    # A header narrower than the rows cuts them, a wider one fills them.
    (dict(cl_pars=COEF, header="widget,time", filter_in_type=["1d_map"]), [("a", "t1"), ("a", "t2")]),
    (dict(cl_pars=COEF, header="widget,time,v,extra", filter_in_type=["1d_map"]),
     [("a", "t1", "1e-05", ""), ("a", "t2", "2.5", "")]),
    # Without a type filter: every value in the input's order, each with its own cells.
    (dict(cl_pars=COEF, header="widget,k,v"),
     [("a", "t1", "1e-05"), ("a", "t2", "2.5"), ("b", "0.1", ""), ("c", "p1", "t1"), ("c", "p1", "t2"), ("d", "p1", "t1"),
      ("d", "p2", "5.0")]),
    (dict(cl_pars=COEF, header="widget,v", filter_in_type=["str"]), []),
]


@pytest.mark.parametrize(("spec", "rows"), SPECS)
def test_a_frame_holds_the_texts_of_the_values(frames, spec, rows) -> None:
    _assert_frame(frames.values(**spec), spec["header"], rows)


@pytest.mark.parametrize(("spec", "rows"), SPECS)
def test_the_rows_do_not_depend_on_how_many_are_laid_out_at_a_time(frames, monkeypatch, spec, rows) -> None:
    monkeypatch.setattr(_input_frames, "_ROWS_AT_A_TIME", 1)
    _assert_frame(frames.values(**spec), spec["header"], rows)


def test_values_with_one_and_with_several_key_lists_keep_their_order() -> None:
    frames = _frames([("coef", "a", _map(t1=1.0, t2=2.0)), ("coef", "b", _map(t3=3.0)), ("coef", "c", _map(t1=2.0, t2=1.0))])
    _assert_frame(frames.values(cl_pars=COEF, header="widget,time,v"), "widget,time,v", [
        ("a", "t1", "1.0"), ("a", "t2", "2.0"), ("b", "t3", "3.0"), ("c", "t1", "2.0"), ("c", "t2", "1.0")])


def test_a_number_is_written_as_python_writes_it() -> None:
    numbers = MapValue("x", "float", [1.0, 2.5, 1e-07, 4.0, 5.0], [0.0, -0.0, 1e16, 0.1 + 0.2, float("nan")])
    _assert_frame(_frames([("coef", "a", numbers)]).values(cl_pars=COEF, header="widget,k,v"), "widget,k,v", [
        ("a", "1.0", "0.0"), ("a", "2.5", "-0.0"), ("a", "1e-07", "1e+16"), ("a", "4.0", "0.30000000000000004"),
        ("a", "5.0", "nan")])


def test_texts_nulls_booleans_arrays_and_empty_maps() -> None:
    frames = _frames([
        ("coef", "a", _map(k1="low", k2=None, k3=2.0)), ("coef", "b", True), ("coef", "c", ArrayValue("i", "str", ["p1", "p2"])),
        ("coef", "d", _map()), ("coef", "e", None), ("coef", "f", _map(p1=_map(), p2=_map(t1=6.0)))])
    _assert_frame(frames.values(cl_pars=COEF, header="widget,k,v,w"), "widget,k,v,w", [
        ("a", "k1", "low", ""), ("a", "k2", "None", ""), ("a", "k3", "2.0", ""), ("b", "True", "", ""), ("c", "p1", "", ""),
        ("c", "p2", "", ""), ("f", "p2", "t1", "6.0")])
    # An array keeps its values without the parameter's name.
    _assert_frame(frames.values(cl_pars=COEF, header="widget,param,v", filter_in_type=["array"], param_print=True, no_value=True),
                  "widget,param,v", [("c", "p1", ""), ("c", "p2", "")])


@pytest.fixture
def labelled() -> InputFrames:
    """Maps with the outer label ``period``, ``time`` and none (``x``), and a number."""
    return _frames([("coef", "explicit_period", _map("period", p1=1.0, p2=2.0)), ("coef", "explicit_time", _map("time", t1=3.0)),
                    ("coef", "silent", _map(p1=5.0)), ("coef", "scalar", 7.0)])


def test_the_index_filters_choose_maps_by_their_outer_label(labelled) -> None:
    """A period name that is also a time step name (#76): only the map with the label counts as given by period."""
    maps = dict(cl_pars=COEF, header="widget,idx,coef", filter_in_type=["1d_map"])
    _assert_frame(labelled.values(**maps, filter_in_index="period"), "widget,idx,coef",
                  [("explicit_period", "p1", "1.0"), ("explicit_period", "p2", "2.0")])
    assert labelled.values(**maps, filter_out_index="period")["widget"].to_list() == ["explicit_time", "silent"]
    assert labelled.values(**maps)["widget"].to_list() == ["explicit_period", "explicit_period", "explicit_time", "silent"]


def test_the_index_filters_leave_a_number_alone(labelled) -> None:
    frame = labelled.values(cl_pars=COEF, header="widget,coef", filter_in_type=["float"], filter_in_index="period")
    assert frame.rows() == [("scalar", "7.0")]


def test_a_value_filter_takes_a_value_or_a_set() -> None:
    frames = _frames([("coef", "a", "yes"), ("coef", "b", "no"), ("coef", "c", "both")])
    assert frames.values(cl_pars=COEF, header="widget", filter_in_value="yes", no_value=True).rows() == [("a",)]
    assert frames.values(cl_pars=COEF, header="widget,v", filter_in_value=frozenset({"yes", "both"})).rows() == [
        ("a", "yes"), ("c", "both")]


def test_the_default_fills_the_entities_without_a_value() -> None:
    frames = _frames([("coef", "a", "yes"), ("coef", "b", None), ("coef", "c", "yes"), ("other", "d", 1.0)],
                     defaults={"coef": "no"})
    assert frames.values(cl_pars=COEF, header="widget,v", fill_default=True).rows() == [
        ("a", "yes"), ("c", "yes"), ("b", "no"), ("d", "no")]


def test_dimens_orders_the_names_of_an_entity() -> None:
    """(a, b): a goes to column 1 and b to column 0."""
    frames = _frames([("coef", ("a", "b"), 2.0)])
    assert frames.values(cl_pars=[("pair", "coef")], header="second,first,v", dimens=[1, 0]).rows() == [("b", "a", "2.0")]


def test_the_defaults() -> None:
    """A whole number is a float, as among the values."""
    frames = _frames([], defaults={"count": 3, "word": "low", "flag": False, "none": None})
    pars = [("widget", name) for name in ("word", "count", "flag", "none")]
    _assert_frame(frames.defaults(cl_pars=pars, header="class,param,default", filter_in_type=["float", "str", "bool"]),
                  "class,param,default", [("widget", "word", "low"), ("widget", "count", "3.0"), ("widget", "flag", "False")])
    with pytest.raises(FlexToolConfigError) as info:
        frames.defaults(cl_pars=pars, header="class,param,default")
    assert str(info.value) == ("Default_value found in a parameter definition not of supported default type"
                               "\nParameter: none")


def test_the_entities_of_several_classes() -> None:
    frames = _frames([])
    assert frames.entities(classes=["widget", "widget"], header="widget").rows() == [("a",), ("b",), ("a",), ("b",)]
    _assert_frame(frames.entities(classes=["pair"], header="second,first", entity_dimens=[[1, 0]]), "second,first",
                  [("b", "a")])


def test_a_hidden_startup_arc_has_no_row() -> None:
    """The arc keeps its start-up values in the input; its frames have neither the arc nor a value of it."""
    arc = "unit__inputNode"
    builder = InputBuilder(["base"], {"s": ["base"]}, "s")
    for name, dimensions in (("unit", ()), ("node", ()), (arc, ("unit", "node"))):
        builder.add_class(name, dimensions)
    for cls, entity in (("unit", ("u",)), ("node", ("fuel",)), ("node", ("oil",)), (arc, ("u", "fuel")), (arc, ("u", "oil"))):
        builder.add_entity(cls, entity)
    builder.add_value(arc, "startup_input_method", ("u", "oil"), "base", "startup_only", "str")
    builder.add_value(arc, "startup_energy", ("u", "oil"), "base", 2.0, "float")
    data = without_startup_only_arcs(builder.build())[0]
    assert len(data.values(arc, "startup_energy")) == 1
    frames = InputFrames(data)
    assert frames.entities(classes=[arc], header="unit,node").rows() == [("u", "fuel")]
    assert frames.values(cl_pars=[(arc, "startup_energy")], header="unit,node,v").height == 0


def test_a_type_that_cannot_be_written_is_an_input_error() -> None:
    frames = _frames([("coef", ("a", "b"), UnreadValue(b'{"data": "three hours"}'))])
    with pytest.raises(FlexToolConfigError) as info:
        frames.values(cl_pars=[("pair", "coef")], header="a,b,v")
    assert str(info.value) == (
        "Input data found in a parameter not of supported type.\nEntity: a,b\nParameter: coef"
        "\nSupported types: ['bool', 'str', 'float', 'array', 'map']\nParameter type: duration")
    assert frames.values(cl_pars=[("pair", "coef")], header="a,b,v", filter_in_type=["float"]).height == 0


def test_the_first_value_that_fails_gives_the_error() -> None:
    """The refused type of the first parameter, not the IndexError that ``dimens`` meets on the second."""
    frames = _frames([("coef", ("a", "b"), UnreadValue(b"{}")), ("coef", "a", 2.0)])
    with pytest.raises(FlexToolConfigError, match="not of supported type"):
        frames.values(cl_pars=[("pair", "coef"), *COEF], header="v,w,x", dimens=[1, 0])
    with pytest.raises(IndexError):
        frames.values(cl_pars=COEF, header="v,w,x", dimens=[1, 0])


def test_a_spec_with_two_map_depths_is_refused() -> None:
    with pytest.raises(FlexToolConfigError, match="two different dimensionalities"):
        _frames([]).values(cl_pars=COEF, header="widget,v", filter_in_type=["1d_map", "2d_map"])
