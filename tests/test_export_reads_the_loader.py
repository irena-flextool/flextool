"""What the workbook export takes from the input loader (``export_to_tabular/db_reader.read_database``), and the databases
that it refuses: the command ends with the message, and a workbook that is there already stays as it was."""
from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import openpyxl
import pytest
from spinedb_api import (
    Array,
    DateTime,
    Duration,
    Map,
    TimeSeriesFixedResolution,
    TimeSeriesVariableResolution,
    to_database,
)

from flextool._child_python import quoted_for
from flextool._errors import FlexToolConfigError
from flextool.cli import cmd_export_to_tabular
from flextool.export_to_tabular.db_reader import UnexportableValueError, read_database
from flextool.export_to_tabular.export_to_excel import export_to_excel
from flextool.input_data import ArrayValue, MapValue
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping

from tests.db_utils import new_db, plain, round_trip, stored_values
from tests.update_flextool._value_list_cases import make_hit

NODES = [("node", "west"), ("node", "east")]


def _database(folder: Path, values: list = (), *, raw: tuple[str, str] | None = None) -> str:
    """The shipped schema with two nodes and *values* ``(entity, parameter, alternative, value)`` of them; *raw* is the
    text and the type that ``east penalty_down`` has in ``base``."""
    url = new_db(folder / "source.sqlite", alternatives=["base", "high"], entities=NODES)
    with open_database_mapping(url) as db:
        rows = [(entity, name, alternative, *to_database(value)) for entity, name, alternative, value in values]
        if raw is not None:
            rows.append(("east", "penalty_down", "base", raw[0].encode(), raw[1]))
        for entity, name, alternative, stored, kind in rows:
            db.add_parameter_value(entity_class_name="node", entity_byname=(entity,), parameter_definition_name=name,
                                   alternative_name=alternative, value=stored, type=kind)
        if rows:
            db.commit_session("values")
    return url


def _values(url: str) -> dict:
    return {(byname[0], name, alternative): value
            for (_cls, byname, name, alternative), value in read_database(url).parameter_values.items()}


def test_values_have_the_form_that_the_sheet_writers_take(tmp_path) -> None:
    hours = ["2030-01-01T00:00:00", "2030-01-01T01:00:00"]
    url = _database(tmp_path, [
        ("west", "penalty_up", "base", Map([DateTime(h) for h in hours], [1.0, None], index_name="time")),
        ("west", "penalty_up", "high", Map([Duration("1h"), Duration("2h")], [1.0, 2.0])),
        ("east", "penalty_up", "base", Map([1.0, 10.5], [1.0, 2.0], index_name="load")),
        ("east", "penalty_up", "high", Map(["p2", "p1"], [Map(["t1"], [3.0], index_name="time"), Map([], [], str)],
                                           index_name="period")),
        ("west", "inflow", "base", TimeSeriesFixedResolution(hours[0], "1h", [5.0, 6.0], False, False)),
        ("east", "inflow", "base", None),
        ("east", "inflow", "high", Map([], [], str)),
    ], raw=("7", "float"))
    values = _values(url)
    assert values == {
        ("west", "penalty_up", "base"): MapValue("time", "date_time", hours, [1.0, None]),
        ("west", "penalty_up", "high"): MapValue("x", "duration", ["1h", "2h"], [1.0, 2.0]),
        ("east", "penalty_up", "base"): MapValue("load", "float", [1.0, 10.5], [1.0, 2.0]),
        ("east", "penalty_up", "high"): MapValue("period", "str", ["p2", "p1"], [
            MapValue("time", "str", ["t1"], [3.0]), MapValue("x", "str", [], [])]),
        ("west", "inflow", "base"): MapValue("time", "str", hours, [5.0, 6.0]),  # (a time series: its hours as texts)
        ("east", "inflow", "base"): None,
        ("east", "inflow", "high"): MapValue("x", "str", [], []),
        ("east", "penalty_down", "base"): 7.0,
    }
    assert type(values["east", "penalty_down", "base"]) is float


def test_a_value_of_a_type_that_no_parameter_takes_stops_the_export(tmp_path) -> None:
    """The message names each and says what it is; the value that a sheet can hold is not named."""
    url = _database(tmp_path, [
        ("west", "inflow", "base", Map(["p1", "p2"], [Array([1.0, 2.0]), Array([3.0])])),
        ("west", "inflow", "high", Map(["p1"], [Duration("1h")])),
        ("west", "penalty_up", "base", DateTime("2030-01-01T00:00")),
        ("west", "penalty_up", "high", Array([Duration("1h")])),
        ("east", "inflow", "base", 5.0),
    ])
    with pytest.raises(UnexportableValueError) as refused:
        export_to_excel(url, str(tmp_path / "book.xlsx"), verbose=False)
    message = str(refused.value)
    assert message.startswith("The workbook cannot hold 4 values of the database")
    for named in ("node west inflow in alternative base (a map that holds other values than numbers, texts and maps)",
                  "node west inflow in alternative high (a map that holds other values than numbers, texts and maps)",
                  "node west penalty_up in alternative base (a DateTime value)",
                  "node west penalty_up in alternative high (an array of other values than numbers and texts)"):
        assert named in message
    assert "east" not in message and not (tmp_path / "book.xlsx").exists()


def test_the_default_of_a_parameter_of_the_users_own_is_shown_as_text(tmp_path) -> None:
    url = _database(tmp_path)
    defaults = {
        "my_whole": (5, "5.0"), "my_date": (DateTime("2030-01-01T00:00"), "2030-01-01T00:00:00"),
        "my_span": (Duration("90m"), "90m"), "my_map": (Map([1.0, 2.0], [1, "a"]), "{1.0: 1.0, 2.0: a}"),
        "my_dates": (Map([DateTime("2030-01-01T00:00")], [1]), "{2030-01-01T00:00:00: 1.0}"),
        "my_array": (Array([1.0, 2.0]), "[1.0, 2.0]"), "my_empty": (Map([], [], str), "{}"),
        "my_arrays": (Map(["p1"], [Array([1.0, 2.0])]), "{p1: [1.0, 2.0]}"),
    }
    with open_database_mapping(url) as db:
        for name, (value, _text) in defaults.items():
            stored, kind = to_database(value)
            db.add_parameter_definition(entity_class_name="node", name=name, default_value=stored, default_type=kind)
        db.commit_session("definitions")
    export_to_excel(url, str(tmp_path / "book.xlsx"), verbose=False)
    book = openpyxl.load_workbook(tmp_path / "book.xlsx")
    rows = list(book["node_c"].iter_rows(values_only=True))
    names = next(row for row in rows if "my_date" in row)
    texts = next(row for row in rows if "default" in row)
    assert {name: texts[names.index(name)] for name in defaults} == {name: text for name, (_, text) in defaults.items()}


def test_what_the_database_has_besides_its_values(tmp_path) -> None:
    url = new_db(tmp_path / "source.sqlite", alternatives=[("base", "the base"), "high"],
                 entities=[*NODES, ("connection", "line"), ("connection__node__node", ("line", "west", "east"))],
                 entity_alternatives=[("node", "west", "high", True), ("node", "west", "base", False)],
                 scenarios=[("s", False, "the scenario")], scenario_alternatives=[("s", "high", "base"), ("s", "base")])
    contents = read_database(url)
    assert contents.alternatives == ["base", "high"] and contents.alternative_descriptions == {"base": "the base"}
    assert contents.scenarios == [
        {"name": "s", "description": "the scenario", "alternatives": [("high", 1), ("base", 2)]}]
    assert contents.entity_alternatives == {("node", ("west",), "high"): True, ("node", ("west",), "base"): False}
    assert [e["entity_byname"] for e in contents.entities["node"]] == [("west",), ("east",)]
    assert [e["entity_byname"] for e in contents.entities["connection__node__node"]] == [("line", "west", "east")]


def test_a_class_that_the_database_lacks_is_not_in_the_workbook(tmp_path) -> None:
    """The loader adds the classes and parameters of FlexTool's schema that a database does not have."""
    url = _database(tmp_path)
    with open_database_mapping(url) as db:
        db.remove_item("entity_class", db.get_item("entity_class", name="reserve__upDown__group")["id"])
        db.remove_item("parameter_definition", db.get_item("parameter_definition", entity_class_name="node",
                                                           name="penalty_up")["id"])
        db.commit_session("less")
    contents = read_database(url)
    assert "reserve__upDown__group" not in {c["name"] for c in contents.entity_classes}
    assert "reserve__upDown__group" not in contents.parameter_definitions
    names = {d["name"] for d in contents.parameter_definitions["node"]}
    assert "penalty_down" in names and "penalty_up" not in names


def test_a_series_that_repeats_is_left_out_with_a_warning(tmp_path, capsys) -> None:
    hours = ["2030-01-01T00:00:00", "2030-01-01T01:00:00"]
    repeats = TimeSeriesVariableResolution(hours, [1.0, 2.0], False, True)
    url = _database(tmp_path, [("west", "inflow", "base", repeats), ("west", "inflow", "high", Map(["p1"], [repeats])),
                               ("east", "inflow", "base", 5.0)])
    assert _values(url) == {("east", "inflow", "base"): 5.0}
    assert capsys.readouterr().out == (
        "Warning: 2 value(s) stored as a Spine time series that repeats or ignores the year are not exported (FlexTool "
        "cannot read them): node west inflow (alternative 'base'), node west inflow (alternative 'high').\n")


def test_a_key_that_stands_twice_has_a_row_for_each(tmp_path) -> None:
    """A run and the import refuse the map; in the workbook the user sees both rows."""
    twice = {"index_type": "str", "rank": 1, "index_name": "period", "data": [["p1", 1.0], ["p1", 2.0]]}
    url = _database(tmp_path, raw=(json.dumps(twice), "map"))
    export_to_excel(url, str(tmp_path / "book.xlsx"), verbose=False)
    book = openpyxl.load_workbook(tmp_path / "book.xlsx")
    lines = list(book["node_p"].iter_rows(values_only=True))
    book.close()
    head = next(line for line in lines if line[0] == "alternative")
    places = [head.index(name) for name in ("alternative", "entity: node", "index: period", "penalty_down")]
    assert [tuple(line[place] for place in places) for line in lines if line[1] == "east"] == [
        ("base", "east", "p1", 1.0), ("base", "east", "p1", 2.0)]


@pytest.mark.parametrize("raw", [("{", "map"), ('{"value_type": "float", "data": [1.0, null]}', "array"),
                                 ('{"data": [1.0]}', "unknown")], ids=["no JSON", "null in an array", "unknown type"])
def test_a_value_that_cannot_be_read_stops_the_export(tmp_path, raw) -> None:
    url = _database(tmp_path, [("west", "penalty_up", "base", 1.0)], raw=raw)
    with pytest.raises(UnexportableValueError) as refused:
        export_to_excel(url, str(tmp_path / "book.xlsx"), verbose=False)
    message = str(refused.value)
    assert message.startswith("The workbook is not written: the database has a value that FlexTool cannot use.")
    assert all(name in message for name in ("node", "east", "penalty_down", "base")) and "west" not in message
    assert not (tmp_path / "book.xlsx").exists()


# -- refused databases, from the command line: the window's conversion starts the same command ---------------


def _refused_by_the_command(url: str, folder: Path, monkeypatch) -> str:
    """The message with which the command ends; the workbook that was there is as it was."""
    book = folder / "book.xlsx"
    book.write_bytes(b"the user's workbook")
    monkeypatch.setattr(sys, "argv", ["cmd_export_to_tabular", url, str(book)])
    with pytest.raises(SystemExit) as ended:
        cmd_export_to_tabular.main()
    assert book.read_bytes() == b"the user's workbook"
    assert isinstance(ended.value.code, str)
    return ended.value.code


def _with_default(url: str, cls: str, name: str, value) -> str:
    stored, kind = to_database(value)
    with open_database_mapping(url) as db:
        db.update_parameter_definition(id=db.get_item("parameter_definition", entity_class_name=cls, name=name)["id"],
                                       default_value=stored, default_type=kind)
        db.commit_session("a default")
    return url


#: The database as the user names it (the commands run in its folder), and as the commands of a message do.
AS_GIVEN = "sqlite:///source.sqlite"


def _whole_path(folder: Path) -> str:
    return quoted_for(folder / "source.sqlite")


def test_an_older_database_is_to_be_upgraded_first(tmp_path, monkeypatch) -> None:
    _with_default(_database(tmp_path), "model", "version", 81.0)
    monkeypatch.chdir(tmp_path)
    assert _refused_by_the_command(AS_GIVEN, tmp_path, monkeypatch) == (
        "source.sqlite was not exported. The input database is at FlexTool data version 81; this FlexTool needs version "
        f"{FLEXTOOL_DB_VERSION}. FlexTool does not export a database that has not been migrated.\n"
        f"Migrate it first:  flextool-migrate-database {_whole_path(tmp_path)}\n"
        "A frozen database is not migrated in place: add --copy-to NEW.sqlite to migrate a copy and export that.\n"
        "(In the FlexTool window, Refresh migrates the input sources.)")


def test_a_newer_database_needs_a_newer_flextool(tmp_path, monkeypatch) -> None:
    _with_default(_database(tmp_path), "model", "version", 9999.0)
    monkeypatch.chdir(tmp_path)
    assert _refused_by_the_command(AS_GIVEN, tmp_path, monkeypatch) == (
        "source.sqlite was not exported. The input database is at FlexTool data version 9999, newer than this FlexTool "
        f"(version {FLEXTOOL_DB_VERSION}). Update FlexTool (flextool-update, or pip install --upgrade flextool) to export it.")


def test_an_older_spine_schema_is_refused_for_the_export(tmp_path, monkeypatch) -> None:
    _database(tmp_path)
    with closing(sqlite3.connect(tmp_path / "source.sqlite")) as con:
        con.execute("UPDATE alembic_version SET version_num = '989fccf80441'")
        con.commit()
    monkeypatch.chdir(tmp_path)
    assert _refused_by_the_command(AS_GIVEN, tmp_path, monkeypatch) == (
        "source.sqlite was not exported. The SpineDB schema of the input database is older than this FlexTool's spinedb_api, "
        "and FlexTool does not upgrade it when it reads it.\n"
        f"Migrate it first:  flextool-migrate-database {quoted_for('source.sqlite')}\n"
        "A frozen database is not migrated in place: add --copy-to NEW.sqlite to migrate a copy and export that.\n"
        "(In the FlexTool window, Refresh migrates the input sources.)")


def test_changed_defaults_are_refused_because_the_workbook_does_not_carry_them(tmp_path, monkeypatch) -> None:
    _with_default(_database(tmp_path), "unit", "efficiency", 0.9)
    monkeypatch.chdir(tmp_path)
    assert _refused_by_the_command(AS_GIVEN, tmp_path, monkeypatch) == (
        "source.sqlite was not exported. The input database has 1 default that differs from FlexTool's:\n"
        "  unit.efficiency: 0.9 (FlexTool: 1)\n"
        "A workbook does not carry changed defaults, so the imported model would give other results.\n"
        "To put it right, give the value to the entities that should have it and set the default back to FlexTool's.\n"
        f"This command does both:  flextool-reset-defaults {_whole_path(tmp_path)}")


def test_the_defaults_of_the_old_spine_fault_are_refused_with_the_repair_command(schema_db_url, tmp_path, monkeypatch) -> None:
    case = make_hit(tmp_path, schema_db_url, name="source.sqlite")
    monkeypatch.chdir(case.path.parent)
    assert _refused_by_the_command(AS_GIVEN, tmp_path, monkeypatch) == (
        "source.sqlite was not exported. The input database has 3 defaults that differ from FlexTool's:\n"
        "  connection.invest_method: cumulative_limits (FlexTool: not_allowed)\n"
        "  storage.invest_method: cumulative_limits (FlexTool: not_allowed)\n"
        "  unit.invest_method: cumulative_limits (FlexTool: not_allowed)\n"
        "A workbook does not carry changed defaults, so the imported model would give other results.\n"
        "An old fault in a Spine library has probably changed connection.invest_method, storage.invest_method and "
        "unit.invest_method to cumulative_limits (warning W-0490). Do not give this value to the entities. This command "
        f"writes a repaired copy of the database, to export instead:  flextool-repair-value-list {quoted_for(case.path)}")


def test_an_address_with_a_scenario_filter_is_refused(tmp_path, monkeypatch) -> None:
    from spinedb_api.filters.renamer import entity_class_renamer_config
    from spinedb_api.filters.scenario_filter import scenario_filter_config
    from spinedb_api.filters.tools import append_filter_config

    url = append_filter_config(_database(tmp_path), scenario_filter_config("s"))
    monkeypatch.chdir(tmp_path)
    why = (" was not exported. Its address has a scenario or alternative filter, and a workbook holds the whole "
           "database.\nExport it without the filter")
    assert _refused_by_the_command(f"{AS_GIVEN}?spinedbfilter=cfg%3Ascenario%3As", tmp_path, monkeypatch) == (
        f"source.sqlite{why}:  flextool-export-to-tabular {quoted_for(AS_GIVEN)} MODEL.xlsx")
    # The command would lose the renamer.
    url = append_filter_config(url, entity_class_renamer_config(node="bus"))
    with pytest.raises(FlexToolConfigError) as refused:
        read_database(url)
    assert str(refused.value) == f"{tmp_path / 'source.sqlite'}{why}."


def test_a_database_that_is_not_there(tmp_path, monkeypatch) -> None:
    message = _refused_by_the_command(f"sqlite:///{(tmp_path / 'none.sqlite').as_posix()}", tmp_path, monkeypatch)
    assert "none.sqlite" in message


def test_a_round_trip_gives_the_same_database(tmp_path) -> None:
    values = [("west", "inflow", "base", Map(["t1", "t2"], [0.1 + 0.2, None], index_name="time")),
              ("west", "penalty_up", "high", 3.0), ("east", "unit_of_measure", "base", "t")]
    url = _database(tmp_path, values)
    back = {key: plain(value) for key, value in stored_values(round_trip(url, tmp_path)).items()}
    assert back == {("node", (entity,), name, alternative): plain(value) for entity, name, alternative, value in values}
    book = openpyxl.load_workbook(tmp_path / "book.xlsx", read_only=True)
    try:
        assert book.sheetnames[0] == "navigate"
    finally:
        book.close()


def test_an_array_keeps_its_index_name(tmp_path) -> None:
    url = new_db(tmp_path / "source.sqlite", alternatives=["base"], entities=[("solve", "s")])
    with open_database_mapping(url) as db:
        for name, array in (("realized_periods", Array(["p1", "p2"], index_name="mine")), ("invest_periods", Array([], str))):
            stored, kind = to_database(array)
            db.add_parameter_value(entity_class_name="solve", entity_byname=("s",), parameter_definition_name=name,
                                   alternative_name="base", value=stored, type=kind)
        db.commit_session("arrays")
    found = {name: value for (_cls, _byname, name, _alt), value in read_database(url).parameter_values.items()}
    assert found == {"realized_periods": ArrayValue("mine", "str", ["p1", "p2"]), "invest_periods": ArrayValue("i", "str", [])}
