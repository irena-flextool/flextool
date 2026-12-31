"""A Spine database read into the input object: which values and entities a scenario has, the facts of the whole
database, the errors, and that the file is closed. The rows of the small databases and their expected values stand in
the tests; the last one compares with Spine's scenario filter."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from spinedb_api import SpineDBAPIError, from_database
from spinedb_api.filters.renamer import parameter_renamer_config
from spinedb_api.filters.scenario_filter import apply_scenario_filter_to_subqueries, scenario_filter_config
from spinedb_api.filters.tools import append_filter_config
from spinedb_api.filters.value_transformer import value_transformer_config
from spinedb_api.spine_db_server import closing_spine_db_server

from flextool._child_python import quoted_for
from flextool._resources import package_data_path
from flextool.input_data import _database_checks
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_data import TIME_SERIES, ArrayValue, MapValue, ParameterGroup, UnreadValue, load_input
from flextool.input_data._time_series_maps import read_time_series_as_maps
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.initialize_database import initialize_database
from tests.db_utils import FIXTURES, b64, b64_map, new_db

ALTERNATIVES = [["low", ""], ["high", ""], ["other", ""]]
SCENARIOS = [["s", False, ""], ["swapped", False, ""], ["low_only", False, ""]]
#: A scenario's alternatives, each before the next higher one.
CHAINS = [
    ["s", "low", "high"],
    ["s", "high", None],
    ["swapped", "high", "low"],
    ["swapped", "low", None],
    ["low_only", "low", None],
]


def database(folder: Path, **rows) -> str:
    return new_db(
        folder / "input.sqlite", alternatives=ALTERNATIVES, scenarios=SCENARIOS, scenario_alternatives=CHAINS, **rows
    )


def nodes_with(folder: Path, *values: list) -> str:
    """A database with the nodes west and east, active in low, and *values* ``[entity, parameter, value,
    alternative]`` of them."""
    return database(
        folder,
        entities=[["node", "west"], ["node", "east"]],
        entity_alternatives=[["node", "west", "low", True], ["node", "east", "low", True]],
        parameter_values=[["node", *row] for row in values],
    )


def change(url: str, statement: str) -> None:
    con = sqlite3.connect(url.removeprefix("sqlite:///"))
    try:
        assert con.execute(statement).rowcount == 1
        con.commit()
    finally:
        con.close()


def got(data, entity_class: str, parameter: str) -> list:
    return [(*v.entity, v.alternative, v.value) for v in data.values(entity_class, parameter)]


def test_the_highest_alternative_of_the_scenario_wins(tmp_path):
    url = nodes_with(
        tmp_path,
        ["west", "penalty_up", 1.0, "low"],
        ["west", "penalty_up", 2.0, "high"],
        ["west", "penalty_up", 3.0, "other"],
        ["east", "penalty_up", 4.0, "low"],
    )
    assert got(load_input(url, "s"), "node", "penalty_up") == [("west", "high", 2.0), ("east", "low", 4.0)]
    assert got(load_input(url, "swapped"), "node", "penalty_up") == [("west", "low", 1.0), ("east", "low", 4.0)]
    assert load_input(url, "s").alternatives == ("low", "high")
    assert load_input(url, "swapped").alternatives == ("high", "low")


def test_a_null_of_a_higher_alternative_clears_the_value(tmp_path):
    url = nodes_with(tmp_path, ["west", "penalty_up", 1.0, "low"], ["west", "penalty_up", None, "high"])
    assert got(load_input(url, "s"), "node", "penalty_up") == []
    assert got(load_input(url, "low_only"), "node", "penalty_up") == [("west", "low", 1.0)]


def test_an_inactive_entity_and_its_relationships_are_left_out(tmp_path):
    """high switches east off, so line, whose element east is, goes too, though nothing says so of line itself. Of
    swapped the higher alternative low says that east is active."""
    url = database(
        tmp_path,
        entities=[
            ["node", "west"],
            ["node", "east"],
            ["connection", "line"],
            ["connection__node__node", ["line", "west", "east"]],
        ],
        entity_alternatives=[
            ["node", "west", "low", True],
            ["node", "east", "low", True],
            ["node", "east", "high", False],
            ["connection", "line", "low", True],
            ["connection__node__node", ["line", "west", "east"], "low", True],
        ],
        parameter_values=[["node", "east", "penalty_up", 1.0, "low"], ["node", "west", "penalty_up", 2.0, "low"]],
    )
    data = load_input(url, "s")
    assert list(data.entities("node")) == [("west",)]
    assert list(data.entities("connection")) == [("line",)]
    assert list(data.entities("connection__node__node")) == []
    assert got(data, "node", "penalty_up") == [("west", "low", 2.0)]
    assert data.whole.entities["connection__node__node"] == (("line", "west", "east"),)
    swapped = load_input(url, "swapped")
    assert list(swapped.entities("node")) == [("west",), ("east",)]
    assert list(swapped.entities("connection__node__node")) == [("line", "west", "east")]


@pytest.mark.parametrize("default, expected", [(True, [("west",)]), (False, [])])
def test_an_entity_no_alternative_speaks_of_has_the_activity_of_its_class(tmp_path, monkeypatch, default, expected):
    monkeypatch.setattr(_database_checks, "check_defaults", lambda db: None)  # (one of the two is not FlexTool's)
    url = database(tmp_path, entities=[["node", "west"]])
    change(url, f"UPDATE entity_class SET active_by_default = {int(default)} WHERE name = 'node'")
    data = load_input(url, "s")
    assert list(data.entities("node")) == expected
    assert data.classes["node"].active_by_default is default


HOURS = {"start": "2020-01-01 00:00:00", "resolution": "1h", "ignore_year": False, "repeat": False}
STAMPS = ["2020-01-01T00:00:00", "2020-01-01T01:00:00"]
REPEATING = {"index": {**HOURS, "repeat": True}, "data": [1.0, 2.0]}
ARRAY_IN_A_MAP = {"index_type": "str", "data": [["p1", {"type": "array", "value_type": "float", "data": [1.0]}]]}

#: ``{form: (stored JSON, stored type, the value read, its type)}``.
STORED = {
    "whole number": (5, "float", 5.0, "float"),
    "boolean": (True, "bool", True, "bool"),
    "null with a type": (None, "float", None, None),
    "map without a label": (
        {"index_type": "str", "data": [["p1", 1], ["p2", None], ["p3", True]]},
        "map",
        MapValue("x", "str", ["p1", "p2", "p3"], [1.0, None, 1.0]),
        "map",
    ),
    "map with a blank label": (
        {"index_type": "str", "index_name": "", "data": []},
        "map",
        MapValue("x", "str", [], []),
        "map",
    ),
    "map as an object": (
        {"index_type": "str", "index_name": "period", "data": {"p1": 1.0}},
        "map",
        MapValue("period", "str", ["p1"], [1.0]),
        "map",
    ),
    "number keys": (
        {"index_type": "float", "data": [["0.5", 1.0], [1, 2.0]]},
        "map",
        MapValue("x", "float", [0.5, 1.0], [1.0, 2.0]),
        "map",
    ),
    "date-time keys": (
        {
            "index_type": "date_time",
            "index_name": "time",
            "data": [["2020-01-01 00:00", 1.0], ["2020-01-01T01:00:00", 2.0]],
        },
        "map",
        MapValue("time", "date_time", STAMPS, [1.0, 2.0]),
        "map",
    ),
    "duration keys": (
        {"index_type": "duration", "data": [["1h", 1.0], ["2 days", 2.0]]},
        "map",
        MapValue("x", "duration", ["1h", "2D"], [1.0, 2.0]),
        "map",
    ),
    "map of maps": (
        {
            "index_type": "str",
            "index_name": "period",
            "data": [
                ["p1", {"type": "map", "index_type": "str", "index_name": "time", "data": [["t1", 1.0]]}],
                ["p2", 2.0],
            ],
        },
        "map",
        MapValue("period", "str", ["p1", "p2"], [MapValue("time", "str", ["t1"], [1.0]), 2.0]),
        "map",
    ),
    "array of numbers": ({"data": [1, 2]}, "array", ArrayValue("i", "float", [1.0, 2.0]), "array"),
    "array of texts": (
        {"value_type": "str", "index_name": "solve", "data": ["a"]},
        "array",
        ArrayValue("solve", "str", ["a"]),
        "array",
    ),
    "array with a null": ({"value_type": "str", "data": ["a", None]}, "array", ArrayValue("i", "str", ["a", None]), "array"),
    "time series": (
        {"index": HOURS, "data": [1.0, 2.0]},
        "time_series",
        MapValue("time", "str", STAMPS, [1.0, 2.0]),
        "map",
    ),
    "time series in a map": (
        {
            "index_type": "str",
            "index_name": "branch",
            "data": [["up", {"type": "time_series", "index": HOURS, "data": [3.0]}]],
        },
        "map",
        MapValue("branch", "str", ["up"], [MapValue("time", "str", STAMPS[:1], [3.0])]),
        "map",
    ),
    "series that repeats": (REPEATING, "time_series", UnreadValue(json.dumps(REPEATING).encode()), "time_series"),
    "array in a map": (ARRAY_IN_A_MAP, "map", UnreadValue(json.dumps(ARRAY_IN_A_MAP).encode()), "map"),
    "time series and an array in a map": (
        {"index_type": "str", "data": [["up", {"type": "time_series", "index": HOURS, "data": [3.0]}], *ARRAY_IN_A_MAP["data"]]},
        "map",
        UnreadValue(
            json.dumps(
                {
                    "index_type": "str",
                    "data": [
                        ["up", {"type": "map", "index_type": "str", "rank": 1, "index_name": "time", "data": [[STAMPS[0], 3.0]]}],
                        *ARRAY_IN_A_MAP["data"],
                    ],
                    "type": "map",
                }
            ).encode()
        ),
        "map",
    ),
    "time pattern": ({"data": {"D1-7": 1.0}}, "time_pattern", UnreadValue(b'{"data": {"D1-7": 1.0}}'), "time_pattern"),
    "text date": (
        {"data": "2020-01-01T00:00:00"},
        "date_time",
        UnreadValue(b'{"data": "2020-01-01T00:00:00"}'),
        "date_time",
    ),
}


def test_every_stored_form_is_read(tmp_path):
    """One profile per form. The series start at midnight with hourly steps; a duration of days is written D by
    Spine."""
    url = database(
        tmp_path,
        entities=[["profile", form] for form in STORED],
        parameter_values=[["profile", form, "profile", 0.0, "low"] for form in STORED],
    )
    con = sqlite3.connect(url.removeprefix("sqlite:///"))
    try:
        for form, (value, type_, _, _) in STORED.items():
            con.execute(
                "UPDATE parameter_value SET value = ?, type = ? WHERE entity_id = (SELECT id FROM entity WHERE name = ?)",
                (json.dumps(value).encode(), type_, form),
            )
        con.commit()
    finally:
        con.close()
    stored = {v.entity[0]: v for v in load_input(url, "s").values("profile", "profile").stored()}
    assert {form: (v.value, v.type) for form, v in stored.items()} == {
        form: (value, type_) for form, (_, _, value, type_) in STORED.items()
    }
    assert {form for form, v in stored.items() if v.origin == TIME_SERIES} == {
        "time series",
        "time series in a map",
        "time series and an array in a map",
    }


def test_definitions_have_the_defaults_and_value_lists_of_the_database(tmp_path):
    """Values from schemas/spinedb_schema.json; the changed default is the one of the database, which a load of every
    alternative takes and a load of a scenario, the input of a run, refuses."""
    url = nodes_with(tmp_path)
    change(
        url,
        "UPDATE parameter_definition SET default_value = CAST('77' AS BLOB) WHERE name = 'penalty_down' AND entity_class_id = "
        "(SELECT id FROM entity_class WHERE name = 'node')",
    )
    with pytest.raises(FlexToolConfigError, match="node.penalty_down: 77"):
        load_input(url, "s")
    data = load_input(url, alternatives="all")
    up, down, integrality = (
        data.definition(*key)
        for key in (("node", "penalty_up"), ("node", "penalty_down"), ("connection", "capacity_integrality_method"))
    )
    assert (up.default, up.default_type, up.installed) == (10000.0, "float", True)
    assert down.default == 77.0
    assert (integrality.default, integrality.value_list) == ("linear", "capacity_integrality_methods")
    assert data.value_lists["capacity_integrality_methods"] == ("linear", "integer")
    assert data.definition("model", "version").default == 91.0


def test_a_database_without_the_extensions_has_the_shipped_definitions(tmp_path):
    path = tmp_path / "core.sqlite"
    initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(path), verbose=False, extensions=())
    data = load_input(path, alternatives="all")
    assert not data.classes["reserve"].installed and data.classes["node"].installed
    assert list(data.entities("reserve")) == []
    penalty = data.definition("reserve__upDown__group", "penalty_reserve")
    assert (penalty.default, penalty.default_type, penalty.installed) == (5000.0, "float", False)
    assert len(data.values("reserve__upDown__group", "penalty_reserve")) == 0


def whole_database_rows() -> dict:
    """The period p2025, a profile and a storage have values only in alternatives that s leaves out or that a filter
    would hide."""
    return dict(
        entities=[
            ["timeline", "y"],
            ["solve", "one"],
            ["profile", "wind"],
            ["profile", "none"],
            ["constraint", "limit"],
            ["storage", "battery"],
        ],
        entity_alternatives=[["storage", "battery", "low", False], ["constraint", "limit", "high", False]],
        parameter_values=[
            ["timeline", "y", "timestep_duration", b64_map({"t1": 1.0}, "time"), "low"],
            ["solve", "one", "period_timeset", b64_map({"p2020": "set"}), "low"],
            ["solve", "one", "period_timeset", b64_map({"p2025": "set"}), "other"],
            ["profile", "wind", "profile", 0.5, "other"],
            ["profile", "none", "profile", None, "low"],
            ["storage", "battery", "availability", 1.0, "low"],
            ["storage", "battery", "availability", 2.0, "other"],
        ],
    )


@pytest.mark.parametrize("filtered", [False, True])
def test_the_facts_of_the_whole_database_do_not_depend_on_the_url(tmp_path, filtered):
    """The Spine Toolbox URL names the scenario by a filter; the facts are those of every alternative all the same."""
    url = database(tmp_path, **whole_database_rows())
    data = load_input(f"{url}?spinedbfilter=cfg%3Ascenario%3As") if filtered else load_input(url, "s")
    assert data.scenario == "s"
    assert got(data, "solve", "period_timeset") == [("one", "low", MapValue("period", "str", ["p2020"], ["set"]))]
    whole = data.whole
    assert [(v.alternative, v.value.indexes) for v in whole.values["solve", "period_timeset"]] == [
        ("low", ["p2020"]),
        ("other", ["p2025"]),
    ]
    assert whole.profile_alternatives == {("wind",): ["other"]}
    assert whole.storage_alternatives == {("battery",): ["low", "other"]}
    assert list(data.entities("storage")) == [] and list(data.entities("constraint")) == []
    assert whole.entities["constraint"] == (("limit",),) and whole.entities["storage"] == (("battery",),)
    assert whole.scenarios == {"s": ("low", "high"), "swapped": ("high", "low"), "low_only": ("low",)}


def test_all_alternatives(tmp_path):
    url = database(tmp_path, **whole_database_rows())
    data = load_input(url, alternatives="all")
    assert data.scenario is None
    assert set(data.alternatives) >= {"low", "high", "other"}
    assert got(data, "storage", "availability") == [("battery", "low", 1.0), ("battery", "other", 2.0)]
    assert list(data.entities("storage")) == [("battery",)]


def test_only_the_listed_values_are_read(tmp_path):
    url = database(tmp_path, **whole_database_rows())
    data = load_input(url, alternatives="all", parameters=["storage", ("solve", "period_timeset")])
    assert set(data.tables) == {("storage", "availability"), ("solve", "period_timeset")}
    assert len(data.values("storage", "build_year")) == 0
    with pytest.raises(KeyError, match="'profile.profile' were not read"):
        data.values("profile", "profile")
    with pytest.raises(ValueError, match="no such class or parameter: storages, node.inflows"):
        load_input(url, "s", parameters=["storages", ("node", "inflows")])


def test_names_only(tmp_path):
    data = load_input(database(tmp_path, **whole_database_rows()), "s", parameters="names")
    assert list(data.entities("profile")) == [("wind",), ("none",)]
    assert data.tables == {} and data.whole.values == {}
    assert list(data.whole.scenarios) == ["s", "swapped", "low_only"]


@pytest.mark.parametrize(
    "version, says", [("90", "needs version 91"), ("92", "newer than this FlexTool"), ("null", "cannot be read")]
)
def test_another_data_version_stops_before_a_value_is_read(tmp_path, version, says):
    """The value is no JSON: reading it first would give another message."""
    url = nodes_with(tmp_path, ["west", "penalty_up", 1.0, "low"])
    change(url, "UPDATE parameter_value SET value = CAST('{' AS BLOB)")
    change(url, f"UPDATE parameter_definition SET default_value = CAST('{version}' AS BLOB) WHERE name = 'version'")
    with pytest.raises(FlexToolConfigError, match=says) as error:
        load_input(url, "s")
    if version == "90":  # the file itself, not the read-only address it was opened by
        assert f"flextool-migrate-database {quoted_for(Path(url.removeprefix('sqlite:///')))}\n" in str(error.value)


def test_an_older_spine_schema_is_named(tmp_path):
    url = nodes_with(tmp_path)
    change(url, "UPDATE alembic_version SET version_num = 'e9f2c2330cf8'")
    with pytest.raises(FlexToolConfigError, match="The SpineDB schema of the input database is older"):
        load_input(url, "s")


@pytest.mark.parametrize(
    "arguments, says",
    [({"scenario": "nothing"}, "The input database has no scenario 'nothing'"), ({}, "No scenario to read")],
)
def test_a_scenario_that_is_not_there(tmp_path, arguments, says):
    with pytest.raises(FlexToolConfigError, match=says):
        load_input(nodes_with(tmp_path), **arguments)


def everything(data) -> tuple:
    """What a load gave, in a form that compares."""
    tables = {key: [(v.entity, v.alternative, v.type, walked(v.value)) for v in t] for key, t in data.tables.items()}
    whole = data.whole
    return (
        data.scenario,
        data.alternatives,
        {key: rows for key, rows in tables.items() if rows},
        {name: list(data.entities(name)) for name in whole.entities},
        {key: [(v.entity, v.alternative, walked(v.value)) for v in values] for key, values in whole.values.items()},
        (whole.scenarios, whole.entities, whole.profile_alternatives, whole.storage_alternatives),
    )


def with_filters(url: str, *configs: dict) -> str:
    for config in configs:
        url = append_filter_config(url, config)
    return url


def test_the_address_of_a_spine_db_server_is_the_database_behind_it(tmp_path):
    """Spine Toolbox gives a tool this address, never the URL with the filter: also the facts of the whole database are
    those of the file."""
    url = with_filters(database(tmp_path, **whole_database_rows()), scenario_filter_config("s"))
    with closing_spine_db_server(url) as server:
        assert server.startswith("http://")
        got_from_server = everything(load_input(server))
        assert load_input(server, "low_only").scenario == "low_only"
    assert got_from_server == everything(load_input(url)) and got_from_server[0] == "s"
    with pytest.raises(SpineDBAPIError, match=f"{server} does not answer"):
        load_input(server)


def test_the_filters_that_change_the_data_act_before_the_scenario_is_read(tmp_path):
    """A value transformer (numbers, time series and the facts of the whole database) and a renamer, wherever they stand
    beside the scenario filter, in the URL and behind a Spine DB server."""
    url = database(
        tmp_path,
        entities=[["node", "west"], ["solve", "one"]],
        entity_alternatives=[["node", "west", "low", True]],
        parameter_values=[
            ["node", "west", "penalty_up", 3.0, "low"],
            ["node", "west", "penalty_up", 4.0, "other"],
            ["node", "west", "inflow", b64_map({"t1": -1.5, "t2": 2.0}, "time"), "low"],
            ["node", "west", "penalty_down", 5.0, "low"],
            ["solve", "one", "years_represented", b64_map({"p2020": 1.0}), "low"],
            ["solve", "one", "years_represented", b64_map({"p2025": 2.0}), "other"],
        ],
    )
    double = [{"operation": "multiply", "rhs": 2.0}]
    transformer = value_transformer_config(
        {"node": {"penalty_up": double, "inflow": double}, "solve": {"years_represented": double}}
    )
    renamer = parameter_renamer_config({"node": {"penalty_down": "existing"}})
    scenario = scenario_filter_config("s")
    for filters in ((scenario, transformer, renamer), (renamer, transformer, scenario)):
        filtered = with_filters(url, *filters)
        data = load_input(filtered)
        assert got(data, "node", "penalty_up") == [("west", "low", 6.0)]
        assert got(data, "node", "inflow") == [("west", "low", MapValue("time", "str", ["t1", "t2"], [-3.0, 4.0]))]
        assert got(data, "node", "existing") == [("west", "low", 5.0)] and got(data, "node", "penalty_down") == []
        whole = data.whole.values["solve", "years_represented"]
        assert [(v.alternative, v.value.indexes, v.value.values) for v in whole] == [
            ("low", ["p2020"], [2.0]),
            ("other", ["p2025"], [4.0]),
        ]
        with closing_spine_db_server(filtered) as server:
            assert everything(load_input(server)) == everything(data)


def test_a_transformer_that_cannot_change_a_value_names_it(tmp_path):
    """1 / 0: an input error in the scenario; a value of another alternative does not stop it."""
    url = database(
        tmp_path,
        entities=[["node", "west"], ["solve", "one"]],
        entity_alternatives=[["node", "west", "low", True]],
        parameter_values=[
            ["node", "west", "penalty_up", 0.0, "low"],
            ["solve", "one", "years_represented", b64_map({"p2020": 0.0}), "other"],
        ],
    )
    invert = [{"operation": "invert"}]
    with pytest.raises(FlexToolConfigError, match=r"(?s)Entity: west.*Parameter: penalty_up"):
        load_input(with_filters(url, value_transformer_config({"node": {"penalty_up": invert}})), "s")
    load_input(with_filters(url, value_transformer_config({"solve": {"years_represented": invert}})), "s")


def test_a_renamer_onto_the_name_of_another_parameter_is_refused(tmp_path):
    url = database(tmp_path, entities=[["node", "west"]])
    renamed = with_filters(url, parameter_renamer_config({"node": {"penalty_down": "penalty_up"}}))
    with pytest.raises(FlexToolConfigError, match=r"Two parameters .* have the same name: node\.penalty_up\."):
        load_input(renamed, "s")


def test_a_value_transformer_changes_more_than_500_values(tmp_path):
    """Spine's own filter puts each value into one SQL statement as a SELECT, of which SQLite takes 500."""
    names = [f"n{i}" for i in range(501)]
    url = database(
        tmp_path,
        entities=[["node", name] for name in names],
        entity_alternatives=[["node", names[0], "low", True]],
        parameter_values=[["node", name, "penalty_up", 1.5, "low"] for name in names],
    )
    transformer = value_transformer_config({"node": {"penalty_up": [{"operation": "negate"}]}})
    assert got(load_input(with_filters(url, transformer), "s"), "node", "penalty_up")[0] == (names[0], "low", -1.5)


def test_a_missing_file_is_not_created(tmp_path):
    with pytest.raises(SpineDBAPIError, match="does not exist"):
        load_input(tmp_path / "none.sqlite", "s")
    assert not (tmp_path / "none.sqlite").exists()


def test_a_period_that_stands_twice_names_the_price(tmp_path):
    """Item 1199: the values 20 and 30 of p2020 were added up."""
    twice = b64({"index_type": "str", "index_name": "period", "data": [["p2020", 20.0], ["p2020", 30.0]]}, "map")
    url = database(
        tmp_path, entities=[["commodity", "coal"]], parameter_values=[["commodity", "coal", "price", twice, "high"]]
    )
    with pytest.raises(
        FlexToolConfigError,
        match="The key 'p2020' stands twice.*\nEntity class: commodity\nEntity: coal\nAlternative: high\nParameter: price$",
    ):
        load_input(url, "s")
    assert got(load_input(url, "low_only"), "commodity", "price") == []


@pytest.mark.parametrize(
    "stored, reason",
    [
        ('{"data": [[', "Could not decode the value"),
        ('{"index_type": "float", "data": [["a", 1.0]]}', "Failed to read index"),
        ('{"index_type": "str", "data": [["p1"]]}', "is not a nested two column array"),
        ('{"index_type": "str", "data": [["p1", [1.0]]]}', "Unsupported value type for Map"),
        ('{"index_type": "week", "data": [["p1", 1.0]]}', "Unknown index_type"),
    ],
)
def test_a_value_that_cannot_be_read_is_named(tmp_path, stored, reason):
    url = nodes_with(tmp_path, ["west", "penalty_up", b64_map({"p1": 1.0}), "high"])
    change(url, f"UPDATE parameter_value SET value = CAST('{stored}' AS BLOB)")
    with pytest.raises(FlexToolConfigError) as error:
        load_input(url, "s")
    assert str(error.value).startswith(
        "Input data found in a parameter could not be read.\nEntity class: node\nEntity: west\nAlternative: high\n"
        "Parameter: penalty_up\nParameter type: map\nReason: "
    )
    assert reason in str(error.value)


def test_an_unreadable_value_of_another_alternative_does_not_stop_the_scenario(tmp_path):
    url = database(tmp_path, **whole_database_rows())
    change(
        url,
        "UPDATE parameter_value SET value = CAST('{' AS BLOB) WHERE alternative_id = (SELECT id FROM alternative WHERE name = 'other') "
        "AND type = 'map'",
    )
    data = load_input(url, "s")
    assert [v.value for v in data.whole.values["solve", "period_timeset"]] == [
        MapValue("period", "str", ["p2020"], ["set"]),
        UnreadValue(b"{"),
    ]


def test_an_unreadable_value_does_not_stop_the_load_of_every_alternative(tmp_path):
    """Of the values of low, one is no JSON and one has a key twice. Each is kept with the message that stops the
    scenario; the values beside them are read."""
    url = nodes_with(
        tmp_path,
        ["west", "penalty_up", 1.0, "low"],
        ["east", "penalty_up", 2.0, "low"],
        ["west", "penalty_down", b64({"index_type": "str", "data": [["p1", 1.0], ["p1", 2.0]]}, "map"), "low"],
        ["east", "penalty_down", 3.0, "low"],
    )
    change(url, "UPDATE parameter_value SET value = CAST('{' AS BLOB) WHERE value = CAST('1.0' AS BLOB)")
    data = load_input(url, alternatives="all")
    for parameter, stored, type_, good in (
        ("penalty_up", b"{", "float", 2.0),
        ("penalty_down", b'{"index_type": "str", "data": [["p1", 1.0], ["p1", 2.0]]}', "map", 3.0),
    ):
        with pytest.raises(FlexToolConfigError, match=f"Entity: west\nAlternative: low\nParameter: {parameter}") as stops:
            load_input(url, "s", parameters=[("node", parameter)])
        table = data.values("node", parameter)
        bad, beside = table
        assert bad == (("west",), "low", type_, UnreadValue(stored, str(stops.value)), None)
        assert (beside.entity, beside.value) == (("east",), good)
        for use in (bad.value.refuse, table.frame):
            with pytest.raises(FlexToolConfigError) as error:
                use()
            assert str(error.value) == str(stops.value)


def test_an_unreadable_value_without_a_type_is_no_null(tmp_path):
    url = nodes_with(tmp_path, ["west", "penalty_up", 1.0, "low"])
    change(url, """UPDATE parameter_value SET value = CAST('{"data": []}' AS BLOB), type = NULL""")
    (stored,) = load_input(url, alternatives="all").values("node", "penalty_up")
    assert stored.value.stored == b'{"data": []}' and "Entity: west" in stored.value.problem


def test_an_unreadable_default_does_not_stop_the_load_of_every_alternative(tmp_path):
    """Neither does a member of a value list. A whole number is a float, as in the values."""
    url = nodes_with(tmp_path)
    for value, name in (("{", "penalty_up"), ("7", "penalty_down")):
        change(
            url,
            f"UPDATE parameter_definition SET default_value = CAST('{value}' AS BLOB) WHERE name = '{name}' AND "
            "entity_class_id = (SELECT id FROM entity_class WHERE name = 'node')",
        )
    change(
        url,
        "UPDATE list_value SET value = CAST('[' AS BLOB) WHERE value = CAST('\"integer\"' AS BLOB) AND parameter_value_list_id = "
        "(SELECT id FROM parameter_value_list WHERE name = 'capacity_integrality_methods')",
    )
    data = load_input(url, alternatives="all")
    broken, whole_number = data.definition("node", "penalty_up").default, data.definition("node", "penalty_down").default
    assert broken.stored == b"{"
    assert broken.problem.startswith("The default value of parameter 'penalty_up' of class 'node' could not be read: ")
    assert (type(whole_number), whole_number) == (float, 7.0)
    first, member = data.value_lists["capacity_integrality_methods"]
    assert (first, member.stored) == ("linear", b"[")
    assert member.problem.startswith("A member of the value list 'capacity_integrality_methods' could not be read: ")


def test_the_details_of_the_whole_database(tmp_path):
    """What is not asked for by a run: a load of a scenario leaves it out."""
    url = new_db(
        tmp_path / "input.sqlite",
        alternatives=[["low", "a dry year"], ["high", ""], ["other", ""]],
        scenarios=[["s", False, "the first"], ["swapped", False, ""], ["low_only", False, ""]],
        scenario_alternatives=CHAINS,
        entities=[
            ["node", "west", "windy"],
            ["node", "east"],
            ["connection", "line"],
            ["connection__node__node", ["line", "west", "east"]],
        ],
        entity_alternatives=[["node", "west", "low", True], ["node", "west", "high", False]],
    )
    change(url, "UPDATE entity SET name = 'my line' WHERE name = 'line__west__east'")
    con = sqlite3.connect(url.removeprefix("sqlite:///"))
    try:
        con.execute("DELETE FROM metadata")
        con.executemany("INSERT INTO metadata (name, value) VALUES (?, ?)", [("author", "b"), ("author", "a")])
        con.commit()
    finally:
        con.close()
    renamer = parameter_renamer_config({"node": {"penalty_down": "existing"}})
    details = load_input(with_filters(url, renamer), alternatives="all").whole.details
    assert details.version == 91
    assert details.metadata == (("author", "b"), ("author", "a"))
    assert details.alternative_descriptions["low"] == "a dry year" and "high" not in details.alternative_descriptions
    assert details.scenario_descriptions == {"s": "the first"}
    assert details.entity_descriptions["node"] == {("west",): "windy"}
    assert details.entity_names == {"connection__node__node": {("line", "west", "east"): "my line"}}
    assert details.activity["node"] == {("west",): {"low": True, "high": False}}
    # Values from schemas/spinedb_schema.json.
    schema = json.loads(package_data_path("schemas/spinedb_schema.json").read_text(encoding="utf-8"))
    types = {}
    for cls, parameter, type_, rank in schema["parameter_types"]:
        types.setdefault((cls, parameter), set()).add(f"{rank}d_map" if type_ == "map" else type_)
    assert set(details.parameter_types["node", "inflow"]) == types["node", "inflow"]
    assert set(details.parameter_types["node", "existing"]) == types["node", "penalty_down"]
    (colour, priority) = next((c, p) for name, c, p in schema["parameter_groups"] if name == "emission")
    assert details.parameter_groups["emission"] == ParameterGroup(priority, colour)
    assert details.group_of["commodity", "co2_content"] == "emission"
    assert ("node", "existing") in details.group_of and ("node", "penalty_down") not in details.group_of
    assert load_input(url, "s").whole.details is None


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "UPDATE parameter_value SET value = CAST('{' AS BLOB)",
        "UPDATE parameter_definition SET default_value = CAST('90' AS BLOB) WHERE name = 'version'",
        "UPDATE alembic_version SET version_num = 'e9f2c2330cf8'",
    ],
)
def test_the_file_is_closed_after_a_load(tmp_path, monkeypatch, fault):
    """Every connection made is closed when load_input returns or raises; Windows shows it by the deleted file, the
    count shows it everywhere."""
    url = nodes_with(tmp_path, ["west", "penalty_up", 1.0, "low"])
    if fault:
        change(url, fault)
    opened, closed = [], []
    connect = sqlite3.connect

    class Counted(sqlite3.Connection):
        def close(self):
            closed.append(self)
            super().close()

    def counted(database, *args, **kwargs):
        opened.append(str(database))
        return connect(database, *args, **{**kwargs, "factory": Counted})

    monkeypatch.setattr(sqlite3, "connect", counted)
    monkeypatch.setattr(sqlite3.dbapi2, "connect", counted)
    before = Path(url.removeprefix("sqlite:///")).read_bytes()
    if fault:
        with pytest.raises(FlexToolConfigError):
            load_input(url, "s")
    else:
        load_input(url, "s")
    assert opened and all("mode=ro" in name for name in opened)
    assert {id(c) for c in closed} and len({id(c) for c in closed}) == len(opened)
    path = Path(url.removeprefix("sqlite:///"))
    assert path.read_bytes() == before
    path.unlink()


@pytest.fixture(scope="module")
def fixture_url(tmp_path_factory) -> str:
    return new_db(tmp_path_factory.mktemp("loader") / "tests.sqlite", FIXTURES / "tests.json")


def walked(value):
    """A value of spinedb-api or of the input object as plain tuples; both name their parts alike."""
    if not hasattr(value, "indexes"):
        return value
    return value.index_name, tuple(
        (str(key), walked(leaf)) for key, leaf in zip(value.indexes, value.values, strict=True)
    )


@pytest.mark.parametrize("scenario", ["coal", "lossless_2way", "all"])
def test_the_loader_reads_what_the_run_reads_today(fixture_url, scenario):
    """Against Spine's scenario filter with the time series of today's readers: the entities, the values, their order
    and types. coal and lossless_2way leave entities out."""
    data = load_input(fixture_url, scenario)
    with open_database_mapping(fixture_url) as db:
        read_time_series_as_maps(db)
        apply_scenario_filter_to_subqueries(db, scenario)
        classes = {c.id: c.name for c in db.query(db.entity_class_sq)}
        definitions = {p.id: p.name for p in db.query(db.parameter_definition_sq)}
        alternatives = {a.id: a.name for a in db.query(db.alternative_sq)}
        entities: dict[str, list] = {name: [] for name in classes.values()}
        bynames = {}
        for e in db.query(db.wide_entity_sq):
            bynames[e.id] = tuple(e.element_name_list.split(",")) if e.element_name_list else (e.name,)
            entities[classes[e.class_id]].append(bynames[e.id])
        values: dict[tuple, list] = {}
        for v in db.query(db.parameter_value_sq):
            parsed = from_database(v.value, v.type)
            if parsed is not None:
                values.setdefault((classes[v.entity_class_id], definitions[v.parameter_definition_id]), []).append(
                    (bynames[v.entity_id], alternatives[v.alternative_id], v.type, walked(parsed))
                )
    assert {name: list(data.entities(name)) for name in classes.values()} == entities
    assert {
        key: [(v.entity, v.alternative, v.type, walked(v.value)) for v in table]
        for key, table in data.tables.items()
        if len(table)
    } == values
