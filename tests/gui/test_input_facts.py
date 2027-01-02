"""The facts that the window keeps of an input database (:mod:`flextool.gui.input_facts`): each is read once for a state
of the file, and what a database that cannot be used gives."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from spinedb_api import Array

from flextool._errors import FlexToolConfigError
from flextool import scenario_solves
from flextool.gui import input_facts
from flextool.scenario_solves import SolveInfo
from flextool.sqlite_url import sqlite_url_string
from flextool.update_flextool.db_handle import open_database_mapping
from tests.db_utils import new_db


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """The options of every load."""
    seen: list[dict] = []
    load = input_facts.load_input

    def counted(source, scenario=None, **options):
        seen.append(options)
        return load(source, scenario, **options)

    monkeypatch.setattr(input_facts, "load_input", counted)
    monkeypatch.setattr(scenario_solves, "load_input", counted)
    return seen


def _database(path: Path, **more) -> Path:
    """Nodes a at (60, 24), b without a longitude and c without anything; unit u from a to b; connection l from a to b.
    Scenario ``low`` runs the solves invest and dispatch, ``high`` dispatch alone."""
    new_db(path, alternatives=[("base", ""), ("top", "")], scenarios=[("low", True, ""), ("high", True, "")],
           scenario_alternatives=[("low", "base"), ("high", "base"), ("high", "top", None)],
           entities=[("node", "a", None), ("node", "b", None), ("node", "c", None), ("unit", "u", None),
                     ("connection", "l", None), ("unit__inputNode", ("u", "a"), None),
                     ("unit__outputNode", ("u", "b"), None), ("connection__node__node", ("l", "a", "b"), None),
                     ("model", "m", None), ("solve", "invest", None), ("solve", "dispatch", None)],
           parameter_definitions=[("node", "lat"), ("node", "longitude"), *more.pop("parameter_definitions", [])],
           parameter_values=[("node", "a", "lat", 60.0, "base"), ("node", "a", "longitude", 24.0, "top"),
                             ("node", "b", "lat", 61.0, "base"),
                             ("model", "m", "solves", Array(["invest", "dispatch", "gone"]), "base"),
                             ("model", "m", "solves", Array(["dispatch"]), "top"),
                             ("solve", "invest", "invest_periods", Array(["p2030"]), "base")])
    return path


def test_each_fact_is_read_once_until_the_file_changes(tmp_path: Path, loads: list[dict]) -> None:
    path = _database(tmp_path / "a.sqlite")
    for _ in range(2):
        assert input_facts.scenarios(path) == ("low", "high")
    assert len(loads) == 1
    network = input_facts.network(path)
    assert network == input_facts.Network(("a", "b", "c"), {"a": (60.0, 24.0)}, ("u",), (("u", "a"),), (("u", "b"),),
                                          (("l", "a", "b"),))
    assert input_facts.network(path) is network
    assert len(loads) == 3      # the nodes with their locations, then the units and connections
    for _ in range(2):
        assert input_facts.scenario_solves(path, "low") == (SolveInfo("invest", True), SolveInfo("dispatch", False))
        assert input_facts.scenario_solves(path, "high") == (SolveInfo("dispatch", False),)
    assert len(loads) == 5
    assert all(options["lock_timeout"] == input_facts.LOCK_TIMEOUT_S for options in loads)

    with open_database_mapping(sqlite_url_string(path)) as db:
        db.add_scenario(name="new")
        db.commit_session("a scenario")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))     # (a coarse clock of the file system)
    assert input_facts.scenarios(path) == ("low", "high", "new")
    assert len(loads) == 6


def test_the_names_for_the_plot_colors(tmp_path: Path, loads: list[dict]) -> None:
    """Group g1 has a node, g2 has none.  Of the flow groups, ``either`` is *both* in one alternative and *none* in the
    other; ``bad`` holds a text that is no JSON.  The changed default of ``penalty_up`` stops runs, not colors."""
    path = _database(tmp_path / "a.sqlite", parameter_definitions=[("node", "penalty_up", 5.0)])
    with open_database_mapping(sqlite_url_string(path)) as db:
        for name in ("g2", "g1"):
            db.add_entity(entity_class_name="group", name=name)
        db.add_entity(entity_class_name="group__node", entity_byname=("g1", "a"))
        db.add_entity(entity_class_name="storage", name="s")
        db.add_entity(entity_class_name="commodity", name="coal")
        for name in ("either", "band", "alone", "off", "bad", "unset"):
            db.add_entity(entity_class_name="flowGroup", name=name)
        for name, alternative, value in (
                ("either", "base", "none"), ("either", "top", "both"), ("band", "top", "dispatch_plots_only"),
                ("alone", "base", "standalone_aggregator_only"), ("off", "base", "none"), ("bad", "base", "both")):
            db.add_parameter_value(entity_class_name="flowGroup", entity_byname=(name,), alternative_name=alternative,
                                   parameter_definition_name="flow_aggregator", parsed_value=value)
        db.commit_session("groups")
    con = sqlite3.connect(path)     # (spinedb-api refuses a text that is no JSON; a member of a value list is a link)
    try:
        done = con.execute("UPDATE parameter_value SET type = 'str', value = CAST('\"both' AS BLOB) "
                           "WHERE entity_id = (SELECT id FROM entity WHERE name = 'bad')")
        assert done.rowcount == 1
        con.commit()
    finally:
        con.close()
    names = input_facts.plot_names(path)
    assert names.entities == {
        "nodeGroup": ("g1",), "flowGroup": ("alone", "bad", "band", "either", "off", "unset"), "unit": ("u",),
        "connection": ("l",), "node": ("a", "b", "c"), "storage": ("s",)}
    assert names.dispatch_flow_groups == {"either", "band"}
    assert input_facts.plot_names(path) is names
    assert len(loads) == 1


def test_no_names_for_the_plot_colors_of_a_database_that_cannot_be_read(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """A missing file (a workbook not converted yet) says nothing; no database, another data version and a locked file
    one warning each."""
    monkeypatch.setattr(input_facts, "LOCK_TIMEOUT_S", 0.1)
    assert input_facts.plot_names(tmp_path / "missing.sqlite") is None
    assert not (tmp_path / "missing.sqlite").exists()
    assert not caplog.records
    text = tmp_path / "text.sqlite"
    text.write_text("no database", encoding="utf-8")
    old = _database(tmp_path / "old.sqlite")
    con = sqlite3.connect(old)
    try:
        con.execute("UPDATE parameter_definition SET default_value = CAST('90.0' AS BLOB) WHERE name = 'version'")
        con.commit()
    finally:
        con.close()
    locked = _database(tmp_path / "locked.sqlite")
    other = sqlite3.connect(locked, isolation_level=None)
    try:
        other.execute("BEGIN EXCLUSIVE")
        for path, reason in ((text, "not a database"), (old, "data version 90"), (locked, "another program")):
            caplog.clear()
            assert input_facts.plot_names(path) is None
            assert [reason in record.getMessage() for record in caplog.records] == [True]
    finally:
        other.close()
    assert input_facts.plot_names(locked).entities["unit"] == ("u",)


def test_a_failed_read_is_not_kept(tmp_path: Path) -> None:
    path = tmp_path / "a.sqlite"
    with pytest.raises(FileNotFoundError):
        input_facts.scenarios(path)
    path.write_text("no database", encoding="utf-8")
    for _ in range(2):
        with pytest.raises(Exception, match="not a database"):
            input_facts.scenarios(path)
    path.unlink()
    assert input_facts.scenarios(_database(path)) == ("low", "high")


def test_a_database_with_changed_defaults_lists_its_scenarios_and_refuses_its_solves(tmp_path: Path) -> None:
    """``node.penalty_up`` with the default 5 instead of FlexTool's: a run of it stops."""
    path = _database(tmp_path / "a.sqlite", parameter_definitions=[("node", "penalty_up", 5.0)])
    assert input_facts.scenarios(path) == ("low", "high")
    assert input_facts.network(path).located == {"a": (60.0, 24.0)}
    with pytest.raises(FlexToolConfigError, match="penalty_up"):
        input_facts.scenario_solves(path, "low")


def test_the_alternatives_and_changed_defaults_come_with_the_scenarios(tmp_path: Path, loads: list[dict]) -> None:
    """One read gives all three; an alternative that a tool has added is there at the next question."""
    path = _database(tmp_path / "a.sqlite", parameter_definitions=[("node", "penalty_up", 5.0)])
    assert input_facts.scenarios(path) == ("low", "high")
    assert input_facts.alternatives(path) == ("base", "top")
    difference, = input_facts.changed_defaults(path)
    assert (difference.entity_class, difference.parameter, difference.value) == ("node", "penalty_up", 5.0)
    assert len(loads) == 1
    with open_database_mapping(sqlite_url_string(path)) as db:
        db.add_alternative(name="added")
        db.commit_session("an alternative")
    assert input_facts.alternatives(path) == ("base", "top", "added")


def test_the_scenarios_are_read_without_the_engine() -> None:
    """The window's first refresh is on its thread: loading the engine, with every solver library, takes a second."""
    code = ("import sys\nfrom flextool.gui import input_facts\nfrom flextool.input_data import spine\n"
            "print('flextool.engine' in sys.modules)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", check=True)
    assert done.stdout.split() == ["False"]
