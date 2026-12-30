"""A run reads its scenario into the input object once, before the input checks, and its reader takes everything from
that object."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import subprocess
import sys

import pytest
from spinedb_api import DatabaseMapping
from spinedb_api.filters.execution_filter import execution_filter_config
from spinedb_api.filters.scenario_filter import scenario_filter_config
from spinedb_api.filters.tools import append_filter_config
from spinedb_api.spine_db_server import closing_spine_db_server

from flextool import input_derivation
from flextool.engine import run_chain_from_db
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._spinedb_reader import SpineDbReader
from flextool.input_data import MapView, load_input, spine
from flextool.update_flextool.db_handle import scenario_names, url_filters
from tests.db_utils import FIXTURES, b64, b64_map, new_db


def test_a_key_that_stands_twice_stops_the_run(tmp_path, monkeypatch):
    """Item 1199: coal's price of p2020 as 20 and 30 was read as 50.  The run stops before it derives any input."""
    twice = b64({"index_type": "str", "index_name": "period", "data": [["p2020", 20.0], ["p2020", 30.0]]}, "map")
    url = new_db(
        tmp_path / "input.sqlite",
        FIXTURES / "tests.json",
        alternatives=[["two_prices", ""]],
        scenarios=[["coal_two_prices", False, ""]],
        scenario_alternatives=[
            ["coal_two_prices", "two_prices", None],
            ["coal_two_prices", "coal", "two_prices"],
            ["coal_two_prices", "west", "coal"],
            ["coal_two_prices", "init", "west"],
        ],
        parameter_values=[["commodity", "coal", "price", twice, "two_prices"]],
    )
    derived = []
    monkeypatch.setattr(input_derivation, "run", lambda *args, **kwargs: derived.append(args))
    with pytest.raises(FlexToolConfigError) as error:
        run_chain_from_db(url, "coal_two_prices", work_folder=tmp_path / "work")
    assert str(error.value).splitlines() == [
        "The key 'p2020' stands twice in a map of the input data, so FlexTool cannot tell which value to use. "
        "Remove one of the two.",
        "Entity class: commodity",
        "Entity: coal",
        "Alternative: two_prices",
        "Parameter: price",
    ]
    assert not derived


@pytest.mark.solver
def test_a_run_loads_its_input_once(tmp_path, monkeypatch):
    """A run of four solves: one load, and the reader is made on the object that it gave."""
    loaded, given = [], []
    original, init = spine.load_input, SpineDbReader.__init__

    def load(*args, **kwargs):
        loaded.append(original(*args, **kwargs))
        return loaded[-1]

    def made(self, *args, data=None, **kwargs):
        given.append(data)
        init(self, *args, data=data, **kwargs)

    monkeypatch.setattr(spine, "load_input", load)
    monkeypatch.setattr(SpineDbReader, "__init__", made)
    url = new_db(tmp_path / "input.sqlite", FIXTURES / "tests.json")
    assert len(run_chain_from_db(url, "multi_year", work_folder=tmp_path / "work")) == 4
    assert len(loaded) == len(given) == 1 and given[0] is loaded[0]


def test_the_scenario_of_a_toolbox_url_is_read_from_the_url(tmp_path):
    """No database is there to open; the scenario filter counts wherever it stands among the filters."""
    url = f"sqlite:///{(tmp_path / 'missing.sqlite').as_posix()}"
    assert scenario_names(url_filters(url)) == []
    execution = execution_filter_config({"execution_item": "run", "scenarios": ["coal"], "timestamp": "2026-12-30T12:00:00"})
    url = append_filter_config(url, execution)
    assert scenario_names(url_filters(url)) == []
    assert scenario_names(url_filters(append_filter_config(url, scenario_filter_config("coal")))) == ["coal"]


def _is_open(connection: sqlite3.Connection) -> bool:
    try:
        connection.total_changes  # noqa: B018 - (a closed connection raises)
    except sqlite3.ProgrammingError:
        return False
    return True


def _opener() -> str:
    """The value-list check of W-0490 when it is on the call stack, else the run."""
    frame = sys._getframe(2)
    while frame is not None:
        if frame.f_globals.get("__name__") == "flextool.update_flextool.value_list_history":
            return "value-list check"
        frame = frame.f_back
    return "run"


@pytest.mark.solver
@pytest.mark.parametrize("form", ["plain_url", "filter_in_the_url", "spine_db_server"])
def test_a_run_opens_the_input_database_once(tmp_path, monkeypatch, form):
    """The loader's open is the only one, and it is closed when the input derivation starts.  The one exception is the
    check of the migration history (W-0490), which reads the commit table with sqlite3 before the run's first log line."""
    url = new_db(tmp_path / "counted_input.sqlite", FIXTURES / "tests.json")
    connections: list[tuple[str, sqlite3.Connection]] = []
    mappings: list[str] = []
    open_at_derivation: list[bool] = []
    connect, made, derive = sqlite3.connect, DatabaseMapping.__init__, input_derivation.run

    def counted(database, *args, **kwargs):
        connection = connect(database, *args, **kwargs)
        if "counted_input" in str(database):
            connections.append((_opener(), connection))
        return connection

    def counted_mapping(self, db_url, *args, **kwargs):
        if "counted_input" in str(db_url):
            mappings.append(_opener())
        made(self, db_url, *args, **kwargs)

    def derived(*args, **kwargs):
        open_at_derivation.extend(_is_open(connection) for _opened_by, connection in connections)
        return derive(*args, **kwargs)

    if form != "plain_url":
        url = append_filter_config(url, scenario_filter_config("coal"))
    # (the server opens the database for itself, in a process of its own)
    with closing_spine_db_server(url) if form == "spine_db_server" else contextlib.nullcontext(url) as address:
        monkeypatch.setattr(sqlite3, "connect", counted)
        monkeypatch.setattr(sqlite3.dbapi2, "connect", counted)  # (the one that SQLAlchemy calls)
        monkeypatch.setattr(DatabaseMapping, "__init__", counted_mapping)
        monkeypatch.setattr(input_derivation, "run", derived)
        run_chain_from_db(address, "coal", work_folder=tmp_path / "work")
    assert mappings == ["run"]
    assert [opened_by for opened_by, _connection in connections] == ["value-list check", "run"]
    assert open_at_derivation == [False, False]


@pytest.mark.solver
def test_the_run_command_of_spine_toolbox(tmp_path):
    """Toolbox passes the address of a Spine DB server and no scenario name: the scenario is that of the filter behind
    it, and the run record names the database file."""
    path = tmp_path / "input.sqlite"
    url = append_filter_config(new_db(path, FIXTURES / "tests.json"), scenario_filter_config("coal"))
    with closing_spine_db_server(url) as server:
        done = subprocess.run(
            [sys.executable, "-m", "flextool.cli.cmd_run_flextool", server, "--write-methods", "parquet"]
            + ["--output-location", str(tmp_path), "--work-folder", str(tmp_path / "work")],
            cwd=tmp_path, env=os.environ, capture_output=True, text=True, encoding="utf-8", timeout=300,
        )
    assert done.returncode == 0, done.stdout + done.stderr
    record = json.loads((tmp_path / "output_parquet" / "coal" / "_run_status.json").read_text(encoding="utf-8"))
    assert record["input"]["scenario"] == "coal" and record["input"]["db_path"] == str(path.resolve())


def test_arcs_whose_names_join_alike_keep_their_own_values(tmp_path):
    """The arcs (a__b, c) and (a, b__c) are both a__b__c when their names are joined."""
    arcs = {("a__b", "c"): 1.0, ("a", "b__c"): 2.0}
    entities = [["unit", "a__b"], ["unit", "a"], ["node", "c"], ["node", "b__c"]]
    url = new_db(
        tmp_path / "input.sqlite",
        alternatives=[["base", ""]],
        scenarios=[["s", False, ""]],
        scenario_alternatives=[["s", "base", None]],
        entities=[*entities, *(["unit__inputNode", arc] for arc in arcs)],
        entity_alternatives=[[cls, name, "base", True] for cls, name in entities],
        parameter_values=[["unit__inputNode", arc, "other_operational_cost", value, "base"] for arc, value in arcs.items()],
    )
    frame = SpineDbReader(url, "s").parameter_explicit("unit__inputNode", "other_operational_cost")
    assert {(unit, node): value for unit, node, value in frame.rows()} == arcs


def test_the_reader_keeps_its_maps_in_the_columns(tmp_path):
    """The values that the reader holds between two frames, also under another index name: no list of keys or numbers."""
    url = new_db(
        tmp_path / "input.sqlite",
        alternatives=[["base", ""]],
        scenarios=[["s", False, ""]],
        scenario_alternatives=[["s", "base", None]],
        entities=[["node", "west"]],
        entity_alternatives=[["node", "west", "base", True]],
        parameter_values=[["node", "west", "inflow", b64_map({"t1": -1.0, "t2": -2.0}), "base"]],
    )
    given = SpineDbReader(url, "s", data=load_input(url, "s"))
    named = given.with_index_names("node", "inflow", {("west",): ("time",)})
    for reader, column in ((SpineDbReader(url, "s"), "period"), (given, "period"), (named, "t")):
        frame = reader.parameter("node", "inflow")
        assert frame.columns == ["name", column, "value"]
        assert frame.rows() == [("west", "t1", -1.0), ("west", "t2", -2.0)]
        assert [type(value) for value in reader.explicit_values("node", "inflow").values()] == [MapView]
