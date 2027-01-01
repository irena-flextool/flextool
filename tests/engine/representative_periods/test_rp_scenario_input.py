"""The representative-period tools read their scenario through the input loader: what it refuses, that they see what was
written a moment ago, and the form of what they write.

The model (``_build_iter_db``): node n1 with the demand 10, 40, 80, 20, 15, 90, 30, 25 at the steps t01 ... t08 and the
wind unit; the base periods of two steps start at t01, t03, t05 and t07.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing

import pytest
import spinedb_api as api
from spinedb_api import DateTime, Map

import flextool.representative_periods.netload_iterate as ni
from flextool._errors import FlexToolConfigError
from flextool.cli import cmd_export_to_tabular
from flextool.representative_periods import _scenario_input, preprocess
from flextool.representative_periods._built_in_storages import built_in_storages
from flextool.representative_periods._scenario_input import read_scenario
from flextool.representative_periods.netload_inputs import read_netload_inputs
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from tests._support.coded_warnings import capture_coded
from tests.db_utils import database_rows
from tests.engine.representative_periods.test_netload_iterate import _KEYS, _build_iter_db

_OLDER = (f"UPDATE parameter_definition SET default_value = CAST('{FLEXTOOL_DB_VERSION - 1}.0' AS BLOB) "
          "WHERE name = 'version'")
_CHANGED_DEFAULT = ("UPDATE parameter_definition SET default_value = CAST('77' AS BLOB) WHERE name = 'penalty_down' AND "
                    "entity_class_id = (SELECT id FROM entity_class WHERE name = 'node')")


def _change(url: str, statement: str) -> None:
    con = sqlite3.connect(url.removeprefix("sqlite:///"))
    try:
        assert con.execute(statement).rowcount == 1
        con.commit()
    finally:
        con.close()


def _import(url: str, **rows) -> None:
    with open_database_mapping(url) as db:
        _count, errors = api.import_data(db, on_conflict="replace", **rows)
        assert not errors
        db.commit_session("change")


def _peak_period(url: str) -> tuple[str, ...]:
    """The start of the one representative period: the one with the highest demand."""
    name = preprocess.preprocess_representative_periods(
        url, "base", 1, 2, force_peak_load=True, vg_weight=0.0, alternative_name="rp_alt")
    return ni._read_rep_starts(url, name, "rp_alt")


@pytest.mark.parametrize("statement, message", [
    (_OLDER, f"is at FlexTool data version {FLEXTOOL_DB_VERSION - 1}"),
    (_CHANGED_DEFAULT, "node.penalty_down"),
])
@pytest.mark.parametrize("command", ["preprocess", "preprocess_solves", "netload_iterate", "netload_iterate_solves"])
def test_the_commands_refuse_what_a_run_refuses(tmp_path, monkeypatch, capsys, command, statement, message) -> None:
    """A database at an older data version and one with a changed default stop both commands with the loader's message and
    exit code 1, also with the solves named on the command line; nothing is written."""
    url = _build_iter_db(tmp_path / "refused.sqlite")
    _change(url, statement)
    if command.startswith("preprocess"):
        solves = ["--solves", "invest_solve"] if command.endswith("solves") else []
        monkeypatch.setattr(sys, "argv", ["preprocess", url, "base", "2", "2", *solves])
        with pytest.raises(SystemExit) as stop:
            preprocess.main()
        code = stop.value.code
    else:
        solves = ["--invest-solves", "invest_solve"] if command.endswith("solves") else []
        code = ni.main([url, "base", "--n-rp", "2", "--period-length", "2", "--iterations", "0", *solves,
                        "--work-dir", str(tmp_path / "work"), "--output-location", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert code == 1
    assert message in err and "Traceback" not in err
    if statement == _OLDER:
        assert "Migrate it first:  flextool-migrate-database" in err
        assert "flextool-run" not in err            # (the --migrate of a run does not help here)
        assert "FlexTool does not use a database that has not been migrated." in err and "a copy and use that." in err
    with open_database_mapping(url) as db:
        assert [a["name"] for a in db.find_alternatives()] == ["base"]


def test_the_commands_take_the_path_of_a_database(tmp_path, monkeypatch) -> None:
    """A path does what the address ``sqlite:///...`` does, in both commands (the iteration up to its first solve)."""
    url = _build_iter_db(tmp_path / "path.sqlite")
    path = str(tmp_path / "path.sqlite")
    monkeypatch.setattr(sys, "argv", ["preprocess", path, "base", "2", "2", "--alternative-name", "by_path"])
    preprocess.main()

    def stop(*_args, **_kwargs):
        raise ni.NetloadIterError("the first solve")

    monkeypatch.setattr(ni, "run_solve", stop)
    assert ni.main([path, "base", "--n-rp", "2", "--period-length", "2", "--iterations", "0",
                    "--work-dir", str(tmp_path / "work"), "--output-location", str(tmp_path / "out")]) == 1
    with open_database_mapping(url) as db:
        assert {a["name"] for a in db.find_alternatives()} == {"base", "by_path", "netload_2rp_2h"}


def _text(path) -> None:
    path.write_text("hello, not a database" * 40, encoding="utf-8")


def _of_another_program(path) -> None:
    con = sqlite3.connect(path)
    try:
        con.execute("CREATE TABLE prices (hour INTEGER)")
        con.commit()
    finally:
        con.close()


def _of_a_newer_spine(path) -> None:
    _build_iter_db(path)
    _change(f"sqlite:///{path}", "UPDATE alembic_version SET version_num = 'aaaa'")


_NO_DATABASE = "the file is not a database of FlexTool or Spine Toolbox"


@pytest.mark.parametrize("make, message", [
    (lambda path: None, "the database file does not exist"),
    (lambda path: path.touch(), "the database file is empty"),
    (_text, _NO_DATABASE),
    (_of_another_program, _NO_DATABASE),
    (_of_a_newer_spine, "is not the expected version"),
], ids=["missing", "empty", "text", "another_program", "newer_spine"])
@pytest.mark.parametrize("command", ["preprocess", "netload_iterate", "export"])
def test_a_file_that_is_no_database_gives_a_message(tmp_path, monkeypatch, capsys, command, make, message) -> None:
    """One message with the path that the user gave, not FlexTool's own read-only address of it, and no traceback."""
    folder = tmp_path / "a folder"
    folder.mkdir()
    path = folder / "input #1.sqlite"
    make(path)
    if command == "netload_iterate":
        assert ni.main([str(path), "base", "--n-rp", "2", "--period-length", "2", "--iterations", "0"]) == 1
        said = capsys.readouterr().err
    else:
        module, arguments = {"preprocess": (preprocess, ["base", "2", "2"]),
                             "export": (cmd_export_to_tabular, [str(folder / "book.xlsx")])}[command]
        monkeypatch.setattr(sys, "argv", [command, f"sqlite:///{path}", *arguments])
        with pytest.raises(SystemExit) as stop:
            module.main()
        said = f"{capsys.readouterr().err}{stop.value.code}"
    assert message in said and str(path) in said
    assert "mode=ro" not in said and "Traceback" not in said


def test_the_iteration_refuses_a_filtered_address_before_it_writes(tmp_path, capsys) -> None:
    """The scenario filter of Spine Toolbox hides the alternative that the selection writes: it stayed behind in no
    scenario, and the command ended in a traceback."""
    path = tmp_path / "filtered.sqlite"
    url = _build_iter_db(path)
    before = path.read_bytes()
    assert ni.main([f"{url}?spinedbfilter=cfg:scenario:base", "base", "--n-rp", "2", "--period-length", "2",
                    "--iterations", "0", "--work-dir", str(tmp_path / "work"),
                    "--output-location", str(tmp_path / "out")]) == 1
    assert "has a scenario or alternative filter" in capsys.readouterr().err
    assert path.read_bytes() == before


def test_a_selection_reads_what_was_written_since_the_last_one(tmp_path) -> None:
    """The highest demand, 90, is in the period from t05.  With 200 at t01 in the database the next selection, into the same
    alternative, is the period from t01, and that is what is read back."""
    url = _build_iter_db(tmp_path / "again.sqlite")
    assert _peak_period(url) == ("t05",)
    demand = Map(_KEYS, [-200.0, -40.0, -80.0, -20.0, -15.0, -90.0, -30.0, -25.0])
    _import(url, parameter_values=[("node", "n1", "inflow", demand, "base")])
    assert _peak_period(url) == ("t01",)


def test_a_selection_reads_the_database_once_and_warns_once(tmp_path, monkeypatch) -> None:
    """Every part of a selection takes the one input that it loaded; storage *lone* without a node is named once
    (W-0313)."""
    url = _build_iter_db(tmp_path / "once.sqlite")
    _import(url, entities=[("storage", "lone")], entity_alternatives=[("storage", "lone", "base", True)])
    loads = []
    load = _scenario_input.load_when_free
    monkeypatch.setattr(_scenario_input, "load_when_free", lambda *a, **kw: loads.append(a) or load(*a, **kw))
    with capture_coded() as got:
        preprocess.preprocess_representative_periods(url, "base", 2, 2, netload_clustering=True)
    assert loads == [(url, "base")]
    assert [call.names for call in got.calls if call.code == "W-0313"] == [["lone"]]


def test_the_dates_of_a_timeline_stay_dates(tmp_path) -> None:
    """The timeline and the demand have date-time keys: the keys of the written maps are date-times as well, 04:00 being
    the start of the period with the highest demand."""
    url = _build_iter_db(tmp_path / "dates.sqlite")
    hours = [DateTime(f"2050-01-01T{hour:02d}:00:00") for hour in range(8)]
    demand = Map(hours, [-10.0, -40.0, -80.0, -20.0, -15.0, -90.0, -30.0, -25.0])
    _import(url, parameter_values=[("timeline", "main", "timestep_duration", Map(hours, [1.0] * 8), "base"),
                                   ("node", "n1", "inflow", demand, "base")])
    assert _peak_period(url) == ("2050-01-01T04:00:00",)
    with open_database_mapping(url) as db:
        written = {pv["parameter_definition_name"]: pv["parsed_value"]
                   for pv in db.find_parameter_values(entity_class_name="timeset", alternative_name="rp_alt")}
    assert list(written["timeset_duration"].indexes) == [hours[4]]
    assert list(written["representative_period_weights"].values[0].indexes) == [hours[4]]


def test_a_null_profile_method_is_the_default(tmp_path) -> None:
    """A higher alternative clears the unit's ``profile_method`` *fixed*: the unit is limited by its profile again
    (``upper_limit``, the default), so it is variable generation."""
    url = _build_iter_db(tmp_path / "cleared.sqlite")
    arc = ("wind", "n1", "wind_profile")
    _import(url, alternatives=["fix", "clear"], scenarios=[("fixed", False), ("cleared", False)],
            scenario_alternatives=[("fixed", "base", "fix"), ("fixed", "fix"), ("cleared", "base", "fix"),
                                   ("cleared", "fix", "clear"), ("cleared", "clear")],
            parameter_values=[("unit__node__profile", arc, "profile_method", "fixed", "fix"),
                              ("unit__node__profile", arc, "profile_method", None, "clear")])
    units = {}
    for scenario in ("fixed", "cleared"):
        data = read_scenario(url, scenario)
        units[scenario] = list(read_netload_inputs(data, built_in_storages(data)).vre)
    assert units == {"fixed": [], "cleared": ["wind"]}


def _commits(url: str) -> int:
    with open_database_mapping(url) as db:
        return len(db.get_items("commit"))


def test_a_selection_replaces_the_earlier_one_in_one_commit(tmp_path) -> None:
    """Three periods, then two into the same alternative: its maps have the two only.  Period t05 has the highest demand."""
    url = _build_iter_db(tmp_path / "again.sqlite")
    preprocess.preprocess_representative_periods(url, "base", 3, 2, alternative_name="rp", add_to_scenario=True)
    commits = _commits(url)
    preprocess.preprocess_representative_periods(url, "base", 2, 2, alternative_name="rp", add_to_scenario=True)
    assert _commits(url) == commits + 1
    rows = database_rows(url.removeprefix("sqlite:///"))
    durations = json.loads(rows["values"]["timeset", ("rp",), "timeset_duration", "rp"][1])["data"]
    assert len(durations) == 2 and ["t05", 2.0] in durations
    assert rows["scenarios"]["base"][1] == ("base", "rp")


def test_a_selection_that_cannot_be_written_leaves_the_earlier_one(tmp_path, monkeypatch, capsys) -> None:
    """The database refuses the new values, after the alternative was changed: the earlier selection stays whole, and the command
    gives one message."""
    url = _build_iter_db(tmp_path / "earlier.sqlite")
    path = url.removeprefix("sqlite:///")
    preprocess.preprocess_representative_periods(url, "base", 3, 2, alternative_name="rp")
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TRIGGER full BEFORE UPDATE ON parameter_value BEGIN SELECT RAISE(ABORT, 'the disk is full'); END")
    before = database_rows(path)
    monkeypatch.setattr(sys, "argv", ["preprocess", url, "base", "2", "2", "--alternative-name", "rp", "--alternative-description", "new"])
    with pytest.raises(SystemExit) as ended:
        preprocess.main()
    out, err = capsys.readouterr()
    assert (ended.value.code, err) == (1, "Error: earlier.sqlite could not be written: the disk is full.  It was not changed.\n")
    assert "Representative period starts: ['t0" in out      # (what it found is in the log)
    assert database_rows(path) == before


def test_a_database_in_use_ends_the_selection_with_its_name(tmp_path) -> None:
    """Another program is committing: neither the read of the scenario nor anything after it goes on."""
    url = _build_iter_db(tmp_path / "busy.sqlite")
    with closing(sqlite3.connect(url.removeprefix("sqlite:///"), isolation_level=None)) as other:
        other.execute("BEGIN EXCLUSIVE")
        with pytest.raises(FlexToolConfigError, match=r"^busy.sqlite is in use by another program \(waited 0.2 s\): close it"):
            preprocess.preprocess_representative_periods(url, "base", 2, 2, wait=0.2)
