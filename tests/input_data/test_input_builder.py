"""The input object as a loader of any format fills it: every form of value comes back as it was given, equal keys are
held once, and the frames have the hand-written rows."""

from __future__ import annotations

import subprocess
import sys

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._input_steps import given_values
from flextool.input_data import (
    TIME_SERIES,
    ArrayValue,
    InputBuilder,
    InputChange,
    MapValue,
    MapView,
    SourceDetails,
    UnreadValue,
)
from flextool.input_derivation._validators import validate_value_types


def periods(*pairs, label="period"):
    return MapValue(label, "str", [key for key, _ in pairs], [value for _, value in pairs])


def builder(scenario="s", **options) -> InputBuilder:
    b = InputBuilder(["low", "high"], {"s": ["low", "high"], "swapped": ["high", "low"]}, scenario, **options)
    b.add_class("node")
    b.add_class("connection")
    b.add_class("connection__node__node", ("connection", "node", "node"))
    for node in ("west", "east", "north"):
        b.add_entity("node", (node,), active=node != "north")
    b.add_entity("connection", ("line",))
    b.add_entity("connection__node__node", ("line", "west", "east"))
    return b


NESTED = MapValue("branch", "str", ["up", "down"], [periods(("p1", 1.0), ("p2", 2.0)), periods(("p1", 3.0))])
FOUR_LEVELS = MapValue(
    "branch",
    "str",
    ["b"],
    [MapValue("period", "str", ["p1"], [MapValue("time", "str", ["t1"], [periods(("t2", 4.0), label="to")])])],
)

FORMS = {
    "number": (5.0, "float"),
    "text": ("yes", "str"),
    "boolean": (True, "bool"),
    "numbers": (ArrayValue("i", "float", [1.0, 2.0]), "array"),
    "texts": (ArrayValue("solve", "str", ["a", "b"]), "array"),
    "empty array": (ArrayValue("i", "str", []), "array"),
    "map": (periods(("p1", 1.0), ("p2", 2.0)), "map"),
    "map of texts and numbers": (periods(("p1", "text"), ("p2", 2.0)), "map"),
    "null inside a map": (periods(("p1", None), ("p2", 2.0)), "map"),
    "empty map": (periods(), "map"),
    "two levels": (NESTED, "map"),
    "four levels": (FOUR_LEVELS, "map"),
    "branches of different depth": (
        periods(("p1", 1.0), ("p2", periods(("t1", 2.0), label="time")), ("p3", 3.0)),
        "map",
    ),
    "empty branch": (periods(("p1", periods(label="time")), ("p2", periods(("t1", 2.0), label="time"))), "map"),
    "only an empty branch": (periods(("p1", periods(label="time"))), "map"),
    "branches with different labels": (
        MapValue("branch", "str", ["a", "b"], [periods(("p1", 1.0)), periods(("t1", 2.0), label="time")]),
        "map",
    ),
    "branches with different key types": (
        MapValue(
            "branch",
            "str",
            ["a", "b"],
            [MapValue("x", "float", [1.0, 2.5], [1.0, 2.0]), MapValue("x", "str", ["t1"], [3.0])],
        ),
        "map",
    ),
    "different labels below number keys": (
        MapValue("k", "float", [1.0, 2.0], [periods(("p1", 1.0)), periods(("t1", 2.0), label="time")]),
        "map",
    ),
    "number keys": (MapValue("load", "float", [0.5, 1.0], [0.3, 0.4]), "map"),
    "date-time keys": (MapValue("time", "date_time", ["2020-01-01T00:00:00"], [1.0]), "map"),
    "a type FlexTool does not take": (UnreadValue(b'{"data": {}}'), "time_pattern"),
}


@pytest.mark.parametrize("form", FORMS)
def test_a_value_comes_back_as_it_was_given(form):
    """Beside a number and a text of other entities, whose leaves stand before and after it in the table."""
    value, type_ = FORMS[form]
    b = builder()
    b.add_value("node", "inflow", ("west",), "low", 7.0, "float")
    b.add_value("node", "inflow", ("east",), "high", value, type_)
    b.add_value("node", "inflow", ("north",), "low", "last", "str")
    first, given, last = b.build().values("node", "inflow")
    assert (first.value, last.value) == (7.0, "last")
    assert (given.entity, given.alternative, given.type, given.origin) == (("east",), "high", type_, None)
    assert given.value == value
    assert type(given.value) is type(value)


def test_a_boolean_inside_a_map_is_a_number():
    b = builder()
    b.add_value("node", "inflow", ("west",), "low", periods(("p1", True), ("p2", False)), "map")
    (stored,) = b.build().values("node", "inflow")
    assert [(type(v), v) for v in stored.value.values] == [(float, 1.0), (float, 0.0)]


def test_a_null_is_a_row_but_no_value():
    b = builder()
    b.add_value("node", "inflow", ("west",), "high", None, None)
    b.add_value("node", "inflow", ("east",), "low", 2.0, "float")
    table = b.build().values("node", "inflow")
    assert [(v.entity, v.value) for v in table] == [(("east",), 2.0)]
    assert [(v.entity, v.type, v.value) for v in table.stored()] == [(("west",), None, None), (("east",), "float", 2.0)]
    assert (len(table), table.height) == (1, 2)


def test_values_with_the_same_keys_share_one_key_list():
    """Three series over two parameters have the keys p1, p2; one has them in the other order, one another label."""
    b = builder()
    b.add_value("node", "inflow", ("west",), "low", periods(("p1", 1.0), ("p2", 2.0)), "map")
    b.add_value("node", "inflow", ("east",), "low", periods(("p1", 3.0), ("p2", 4.0)), "map")
    b.add_value("node", "inflow", ("north",), "low", periods(("p2", 5.0), ("p1", 6.0)), "map")
    b.add_value("node", "penalty_up", ("west",), "low", periods(("p1", 7.0), ("p2", 8.0)), "map")
    b.add_value("node", "penalty_up", ("east",), "low", periods(("p1", 7.0), ("p2", 8.0), label="time"), "map")
    data = b.build()
    inflow, penalty = data.values("node", "inflow"), data.values("node", "penalty_up")
    assert [(keys.keys["k0"].to_list(), rows.tolist()) for keys, rows in inflow.key_lists()] == [
        (["p1", "p2"], [0, 1]),
        (["p2", "p1"], [2]),
    ]
    assert inflow.keys_of(0) is inflow.keys_of(1) is penalty.keys_of(0)
    assert penalty.keys_of(1) is not penalty.keys_of(0)


def test_a_held_map_reads_its_keys_and_values_in_place():
    """A map of two levels whose branches differ: p1 has two steps, p2 an empty map and p3 a number."""
    b = builder()
    inner = MapValue("time", "str", ["t1", "t2"], [1.0, 2.0])
    empty = MapValue("time", "str", [], [])
    stored = MapValue("period", "str", ["p1", "p2", "p3"], [inner, empty, 5.0])
    b.add_value("node", "inflow", ("west",), "low", stored, "map")
    b.add_value("node", "inflow", ("east",), "low", 4.0, "float")
    b.add_value("node", "inflow", ("north",), "low", MapValue("period", "str", ["p1"], [empty]), "map")
    table = b.build().values("node", "inflow")
    held = table.held(0)
    assert (type(held), held.index_name, held.key_type, held.size) == (MapView, "period", "str", 3)
    assert held.indexes == ["p1", "p2", "p3"]
    assert (held.at(0).indexes, held.at(0).values, held.at(0).at(1)) == (["t1", "t2"], [1.0, 2.0], 2.0)
    assert (held.at(1), held.at(2)) == (empty, 5.0)
    assert held == stored and held.copied() == table.row(0).value == stored
    named = held.renamed(("d", "t"))
    assert (named.index_name, named.at(0).index_name, named.at(1).index_name) == ("d", "t", "t")
    assert named.at(0).values == [1.0, 2.0] and held.index_name == "period"
    assert table.held(1) == 4.0
    assert [table.holds_nothing(row) for row in range(3)] == [False, False, True]


def test_keys_that_join_to_the_same_text_are_not_the_same_keys():
    separator = "\x1f"
    b = builder()
    b.add_value("node", "inflow", ("west",), "low", periods((f"a{separator}b", 1.0), ("c", 2.0)), "map")
    b.add_value("node", "inflow", ("east",), "low", periods(("a", 1.0), (f"b{separator}c", 2.0)), "map")
    assert [v.value.indexes for v in b.build().values("node", "inflow")] == [
        [f"a{separator}b", "c"],
        ["a", f"b{separator}c"],
    ]


def test_values_come_in_the_order_of_the_entities_and_alternatives():
    b = builder(scenario=None)
    for node, alternative in (("east", "high"), ("west", "high"), ("east", "low"), ("west", "low")):
        b.add_value("node", "inflow", (node,), alternative, f"{node} {alternative}", "str")
    b.add_value("node", "penalty_up", ("east",), "low", periods(("t1", 1.0), label="time"), "map", TIME_SERIES)
    b.add_value("node", "penalty_up", ("west",), "low", UnreadValue(b"{}"), "time_series")
    data = b.build()
    assert [v.value for v in data.values("node", "inflow")] == ["west low", "west high", "east low", "east high"]
    assert [(v.type, v.origin) for v in data.values("node", "penalty_up")] == [
        ("time_series", None),
        ("map", "time_series"),
    ]
    assert data.scenario is None and data.alternatives == ("low", "high")


def test_the_frame_has_a_row_per_number_in_map_order():
    b = builder()
    b.add_value(
        "connection__node__node", "p", ("line", "west", "east"), "low", periods(("p2", 1.0), ("p1", 2.0)), "map"
    )
    assert (
        b.build()
        .values("connection__node__node", "p")
        .frame()
        .equals(
            pl.DataFrame(
                {
                    "connection": ["line", "line"],
                    "node_1": ["west", "west"],
                    "node_2": ["east", "east"],
                    "k0": ["p2", "p1"],
                    "value": [1.0, 2.0],
                }
            )
        )
    )


def test_the_frame_of_values_of_different_forms():
    """A scalar has no keys, a short branch no second one; the empty branch p3 and the null of north have no row, the
    null inside the map has one."""
    b = builder()
    b.add_value(
        "node",
        "inflow",
        ("east",),
        "low",
        periods(
            ("p1", 1.0), ("p2", periods(("t1", "text"), ("t2", None), label="time")), ("p3", periods(label="time"))
        ),
        "map",
    )
    b.add_value("node", "inflow", ("west",), "low", 5.0, "float")
    b.add_value("node", "inflow", ("north",), "low", None, None)
    assert b.build().values("node", "inflow").frame().rows() == [
        ("west", None, None, 5.0, None),
        ("east", "p1", None, 1.0, None),
        ("east", "p2", "t1", None, "text"),
        ("east", "p2", "t2", None, None),
    ]


def test_the_frame_keeps_number_keys_and_writes_them_as_texts_beside_other_keys():
    b = builder()
    b.add_value("node", "curve", ("west",), "low", MapValue("x", "float", [0.5], [1.0]), "map")
    b.add_value("node", "mixed", ("west",), "low", MapValue("x", "float", [0.5], [1.0]), "map")
    b.add_value("node", "mixed", ("east",), "low", periods(("p1", 2.0)), "map")
    data = b.build()
    assert data.values("node", "curve").frame()["k0"].to_list() == [0.5]
    assert data.values("node", "mixed").frame()["k0"].to_list() == ["0.5", "p1"]


@pytest.mark.parametrize(
    "value",
    [
        periods(("p2020", 20.0), ("p2025", 1.0), ("p2020", 30.0)),
        MapValue("branch", "str", ["a"], [periods(("p2020", 20.0), ("p2020", 30.0))]),
        periods(("p2020", periods(("t1", 20.0))), ("p2020", periods(("t2", 30.0)))),
    ],
)
def test_a_key_that_stands_twice_is_an_input_error(value):
    b = builder()
    for _ in range(2):  # the second time the key list is known already
        with pytest.raises(FlexToolConfigError) as error:
            b.add_value("node", "penalty_up", ("west",), "high", value, "map")
        assert str(error.value) == (
            "The key 'p2020' stands twice in a map of the input data, so FlexTool cannot tell which value to use. Remove one of the two."
            "\nEntity class: node\nEntity: west\nAlternative: high\nParameter: penalty_up"
        )


def test_the_same_key_in_two_branches_is_no_error():
    b = builder()
    b.add_value("node", "inflow", ("west",), "low", NESTED, "map")
    assert next(iter(b.build().values("node", "inflow"))).value == NESTED


def test_a_repeated_key_of_a_whole_database_value_stops_only_the_scenario_that_uses_it():
    twice = MapValue("t", "str", ["t1", "t1"], [1.0, 1.0])
    b = builder()
    b.add_class("timeline")
    b.add_entity("timeline", ("y",))
    b.add_whole_value("timeline", "timestep_duration", ("y",), "high", twice, "map")
    with pytest.raises(FlexToolConfigError, match="'t1' stands twice"):
        b.add_value("timeline", "timestep_duration", ("y",), "high", twice, "map")
    (stored,) = b.build().whole.values["timeline", "timestep_duration"]
    assert stored.value.indexes == ["t1", "t1"]


def test_a_value_that_could_not_be_read_refuses_its_use_only():
    b = builder(scenario=None)
    b.add_value("node", "inflow", ("east",), "low", 1.0, "float")
    b.add_value("node", "inflow", ("west",), "low", UnreadValue(b"?", "West is broken."), "map")
    b.add_value("node", "penalty_up", ("west",), "low", UnreadValue(b"{}"), "time_pattern")
    data = b.build()
    inflow, penalty = data.values("node", "inflow"), data.values("node", "penalty_up")
    assert [v.value for v in inflow] == [UnreadValue(b"?", "West is broken."), 1.0] == [inflow.held(0), inflow.held(1)]
    copied = InputChange(data)
    copied.add_value("node", "penalty_up", ("east",), inflow.held(0))
    copied.share_value("node", "penalty_up", ("north",), inflow, 0)
    for table in (inflow, copied.build().values("node", "penalty_up")):
        with pytest.raises(FlexToolConfigError, match=r"^West is broken\.$"):
            table.frame()
    with pytest.raises(FlexToolConfigError, match=r"^West is broken\.$"):
        given_values(data, "node", "inflow")
    with pytest.raises(FlexToolConfigError, match=r"West is broken\."):
        validate_value_types(data)
    ((stored,), _) = penalty, penalty.value(0).refuse()  # (a type that no parameter takes: the reader words it)
    assert stored.value.problem is None and penalty.frame().height == 0


def test_the_details_are_what_the_loader_tells():
    b = builder(scenario=None)
    b.add_details(
        SourceDetails(
            version=7,
            alternative_descriptions={"low": "dry", "high": ""},
            entity_descriptions={"node": {("west",): None, ("east",): "windy"}},
        )
    )
    details = b.build().whole.details
    assert (details.version, details.alternative_descriptions) == (7, {"low": "dry"})
    assert details.entity_descriptions == {"node": {("east",): "windy"}}
    assert details.metadata == () and details.activity == {} and details.parameter_groups == {}
    assert builder().build().whole.details is None


def test_entities_and_the_shipped_schema():
    data = builder(read=[("node", "inflow")]).build()
    assert list(data.entities("node")) == [("west",), ("east",)]
    assert data.whole.entities["node"] == (("west",), ("east",), ("north",))
    # The source above has three classes and no definition: the others are FlexTool's.
    assert data.classes["node"].installed and not data.classes["storage"].installed
    assert list(data.entities("storage")) == []
    penalty = data.definition("node", "penalty_up")
    assert (penalty.default, penalty.default_type, penalty.installed) == (10000.0, "float", False)
    assert len(data.values("node", "inflow")) == 0 and data.values("node", "inflow").frame().columns == [
        "name",
        "value",
    ]
    with pytest.raises(KeyError, match="'node.penalty_up' were not read"):
        data.values("node", "penalty_up")
    with pytest.raises(KeyError, match="no parameter 'penalty_upp'"):
        data.values("node", "penalty_upp")
    with pytest.raises(KeyError, match="no class 'nodes'"):
        data.entities("nodes")


def test_an_input_is_made_without_spinedb_api():
    """The object and its builder know nothing of Spine: another format fills them without the library."""
    code = (
        "import sys\n"
        "import flextool.input_data as d\n"
        "b = d.InputBuilder(['a'], {}); b.add_class('node'); b.add_entity('node', ('n',))\n"
        "b.add_value('node', 'inflow', ('n',), 'a', d.MapValue('period', 'str', ['p1'], [1.0]), 'map')\n"
        "print('spinedb_api' in sys.modules)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", check=True)
    assert done.stdout.split() == ["False"]


NAN = float("nan")


@pytest.mark.parametrize("value, type_, key", [
    (NAN, "float", None),
    (periods(("p1", 1.0), ("p2", NAN)), "map", "p2"),
    (MapValue("period", "str", ["p1"], [MapValue("time", "str", ["t1", "t2"], ["text", NAN])]), "map", "p1, t2"),
    (ArrayValue("i", "float", [1.0, NAN]), "array", "entry 2")])
def test_a_nan_is_refused_with_its_place(value, type_, key):
    b = builder()
    with pytest.raises(FlexToolConfigError) as error:
        b.add_value("node", "inflow", ("west",), "low", value, type_)
    assert str(error.value) == (
        "A value of the input data is NaN (not a number), so FlexTool cannot calculate with it. Give a number, or remove the value."
        "\nEntity class: node\nEntity: west\nAlternative: low\nParameter: inflow" + (f"\nKey: {key}" if key else ""))


def test_infinite_numbers_and_a_nan_that_nothing_is_calculated_with_are_kept():
    b = builder()
    both = periods(("p1", float("inf")), ("p2", float("-inf")))  # (their sum is a NaN)
    b.add_value("node", "inflow", ("west",), "low", both, "map")
    b.add_value("node", "my_own", ("west",), "low", NAN, "float")
    data = b.build()
    assert [v.value.values for v in data.values("node", "inflow").stored()] == [both.values]
    assert str([v.value for v in data.values("node", "my_own").stored()]) == "[nan]"
