"""A run stops when a default in the database is not FlexTool's, and names the defaults.

Databases: the shipped schema, or ``tests/fixtures/tests.json`` where a run is started, with a default changed.  The
shipped defaults used here (``schemas/spinedb_schema.json``): ``unit.efficiency`` 1, ``node.node_type`` *balance*,
``group.has_inertia`` *no*, no ``group.inertia_limit``; the class ``unit`` is not active by default.  The expected texts
are written by hand.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest
from spinedb_api import Array, Duration, Map, to_database

from flextool._child_python import quoted_for
from flextool.input_data import _database_checks
from flextool.input_data._database_checks import check_defaults
from flextool.engine.input._inmemory_reader import InMemoryReader
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._spinedb_reader import SpineDbReader
from flextool.run_record import read_status_file
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool import value_list_answers as va
from flextool.update_flextool import value_list_repair as vr
from flextool.update_flextool import value_list_suspects as vs
from flextool.update_flextool import value_list_write as vw
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.initialize_database import initialize_database
from flextool.update_flextool.shipped_defaults import DefaultDifference, differences_message
from tests.db_utils import FIXTURES, new_db, stored_values
from tests.update_flextool._foreign_list import NOT_FLEXTOOLS, WHAT_WORKS, foreign_list_db
from tests.update_flextool._rerun import restamp
from tests.update_flextool._value_list_cases import make_hit

REPO = Path(__file__).resolve().parents[2]
WHY = "FlexTool does not run such a database: a changed default would count for some entities and not for others.\n"
REMEDY = "To put it right, give the value to the entities that should have it and set the default back to FlexTool's."
ONLY_EMPTY = "FlexTool does not run such a database. To put it right, set the defaults to FlexTool's."
#: The last line; :func:`_message` writes DB for the path of the database.
BOTH = "\nThis command does both:  flextool-reset-defaults DB"
IT = "\nThis command does it:  flextool-reset-defaults DB"
CLASSES = "For an entity class, set active_by_default back and give the entities their own entity alternatives."


def _set(db, changes: dict) -> None:
    """*changes* ``{(class, parameter): default}``; ``(class, None)``: the class's ``active_by_default``."""
    for (cls, parameter), value in changes.items():
        if parameter is None:
            db.update_entity_class(id=db.get_item("entity_class", name=cls)["id"], active_by_default=value)
            continue
        raw, kind = to_database(value) if value is not None else (None, None)
        pdef = db.get_item("parameter_definition", entity_class_name=cls, name=parameter)
        db.update_parameter_definition(id=pdef["id"], default_value=raw, default_type=kind)


def _changed(schema_db_url: str, tmp_path: Path, changes: dict, version: int | None = None) -> str:
    path = tmp_path / "model.sqlite"
    shutil.copy(schema_db_url.removeprefix("sqlite:///"), path)
    url = f"sqlite:///{path.as_posix()}"
    with open_database_mapping(url) as db:
        _set(db, changes)
        if version is not None:
            restamp(db, version)
        db.commit_session("defaults changed")
    return url


def _shown_path(url: str) -> str:
    """The path of the database *url* as the message writes it: with the separators of this system."""
    return str(Path(url.removeprefix("sqlite:///")))


def _check(url: str) -> None:
    with open_database_mapping(url) as db:
        check_defaults(db, purpose="run")


def _message(url: str) -> str:
    with pytest.raises(FlexToolConfigError) as err:
        _check(url)
    return str(err.value).replace(_shown_path(url), "DB")


# ── the message ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_one_changed_default(schema_db_url, tmp_path) -> None:
    assert _message(_changed(schema_db_url, tmp_path, {("unit", "efficiency"): 0.9})) == (
        "The input database has 1 default that differs from FlexTool's:\n"
        "  unit.efficiency: 0.9 (FlexTool: 1)\n" + WHY + REMEDY + BOTH)


def test_several_kinds_in_one_message(schema_db_url, tmp_path) -> None:
    """Sorted by class; the class itself would come before its parameters."""
    assert _message(_changed(schema_db_url, tmp_path, {
        ("unit", None): True, ("node", "node_type"): None, ("group", "inertia_limit"): 200.0,
        ("group", "has_inertia"): "yes", ("unit", "efficiency"): 0.9})) == (
        "The input database has 5 defaults that differ from FlexTool's:\n"
        "  group.has_inertia: yes (FlexTool: no)\n"
        "  group.inertia_limit: 200 (FlexTool: empty)\n"
        "  node.node_type: empty (FlexTool: balance)\n"
        "  unit (entity class): active_by_default yes (FlexTool: no)\n"
        "  unit.efficiency: 0.9 (FlexTool: 1)\n" + WHY + REMEDY + "\n" + CLASSES + BOTH)


def test_a_class_flag_alone(schema_db_url, tmp_path) -> None:
    """``group`` is active by default as shipped."""
    assert _message(_changed(schema_db_url, tmp_path, {("group", None): False})) == (
        "The input database has 1 default that differs from FlexTool's:\n"
        "  group (entity class): active_by_default no (FlexTool: yes)\n"
        "FlexTool does not run such a database.\n" + CLASSES + IT)


def test_empty_defaults_alone_are_not_called_changed(schema_db_url, tmp_path) -> None:
    assert _message(_changed(schema_db_url, tmp_path, {
        ("node", "node_type"): None, ("unit", "startup_method"): None})) == (
        "The input database has 2 defaults that differ from FlexTool's:\n"
        "  node.node_type: empty (FlexTool: balance)\n"
        "  unit.startup_method: empty (FlexTool: no_startup)\n" + ONLY_EMPTY + IT)


#: Eleven parameters without a shipped default, in the order of the message.
_ELEVEN = [("connection", "existing"), ("connection", "fixed_cost"), ("connection", "invest_cost"), ("node", "inflow"),
           ("unit", "existing"), ("unit", "fixed_cost"), ("unit", "invest_cost"), ("unit", "min_downtime"),
           ("unit", "min_load"), ("unit", "min_uptime"), ("unit", "startup_cost")]


@pytest.mark.parametrize(("count", "more"), [(10, ""), (11, "  and 1 more\n")])
def test_at_most_ten_are_named(schema_db_url, tmp_path, count, more) -> None:
    lines = "".join(f"  {cls}.{name}: 5 (FlexTool: empty)\n" for cls, name in _ELEVEN[:10])
    assert _message(_changed(schema_db_url, tmp_path, dict.fromkeys(_ELEVEN[:count], 5.0))) == (
        f"The input database has {count} defaults that differ from FlexTool's:\n{lines}{more}{WHY}{REMEDY}{BOTH}")


@pytest.mark.parametrize(("key", "value", "line"), [
    (("unit", "efficiency"), 1000000.5, "unit.efficiency: 1000000.5 (FlexTool: 1)"),
    (("unit", "efficiency"), float("inf"), "unit.efficiency: inf (FlexTool: 1)"),
    (("unit", "efficiency"), None, "unit.efficiency: empty (FlexTool: 1)"),
    (("unit", "efficiency"), "1", 'unit.efficiency: "1" (text) (FlexTool: 1)'),
    (("unit", "efficiency"), Map(["p2020"], [1.0]), "unit.efficiency: a map (FlexTool: 1)"),
    (("unit", "efficiency"), Array([1.0]), "unit.efficiency: an array (FlexTool: 1)"),
    (("unit", "efficiency"), Duration("3h"), "unit.efficiency: a duration (FlexTool: 1)"),
    (("model", "max_flow_for_unconstrained_variables"), 5.0,
     "model.max_flow_for_unconstrained_variables: 5 (FlexTool: 1000000)"),
    (("node", "unit_of_measure"), "MWh ", 'node.unit_of_measure: "MWh " (FlexTool: MWh)'),
    # defaults that a run read before, one way or another
    (("unit", "invest_method"), "invest_period", "unit.invest_method: invest_period (FlexTool: not_allowed)"),
    (("unit", "invest_method"), "cumulative_limits", "unit.invest_method: cumulative_limits (FlexTool: not_allowed)"),
    (("storage", "invest_method"), "cumulative_limits",
     "storage.invest_method: cumulative_limits (FlexTool: not_allowed)"),
    (("unit", "cumulative_max_capacity"), 800.0, "unit.cumulative_max_capacity: 800 (FlexTool: empty)"),
    (("unit", "invest_max_total"), 50.0, "unit.invest_max_total: 50 (FlexTool: empty)"),
    (("group", "capacity_margin_absolute"), 100.0, "group.capacity_margin_absolute: 100 (FlexTool: empty)"),
    (("group", "capacity_margin_relative"), 0.5, "group.capacity_margin_relative: 0.5 (FlexTool: empty)"),
    (("group", "non_synchronous_limit"), 0.5, "group.non_synchronous_limit: 0.5 (FlexTool: empty)"),
    (("unit__outputNode", "ramp_speed_up"), 0.0, "unit__outputNode.ramp_speed_up: 0 (FlexTool: empty)"),
    (("unit__outputNode", "ramp_speed_up"), -0.1, "unit__outputNode.ramp_speed_up: -0.1 (FlexTool: empty)"),
    (("unit", "lifetime_method"), "reinvest_automatic",
     "unit.lifetime_method: reinvest_automatic (FlexTool: reinvest_choice)"),
    (("unit", "startup_method"), "linear", "unit.startup_method: linear (FlexTool: no_startup)"),
    (("unit", "minimum_time_method"), "none", "unit.minimum_time_method: none (FlexTool: empty)"),
    (("unit", "minimum_time_method"), "min_uptime", "unit.minimum_time_method: min_uptime (FlexTool: empty)"),
    (("unit", "payback_time"), 5.0, "unit.payback_time: 5 (FlexTool: empty)"),
], ids=lambda v: ".".join(v) if isinstance(v, tuple) else None)
def test_the_line_of_a_default(schema_db_url, tmp_path, key, value, line) -> None:
    assert _message(_changed(schema_db_url, tmp_path, {key: value})).splitlines()[1:-3 if value is not None else -2] == [
        "  " + line]


def _store(url: str, value: bytes, kind: str) -> None:
    """The stored default of ``unit.efficiency``, as no FlexTool or Spine tool would write it."""
    con = sqlite3.connect(url.removeprefix("sqlite:///"))
    try:
        con.execute("UPDATE parameter_definition SET default_value = ?, default_type = ? WHERE name = 'efficiency' AND "
                    "entity_class_id = (SELECT id FROM entity_class WHERE name = 'unit')", (value, kind))
        con.commit()
    finally:
        con.close()


#: Stored defaults (value, type) that hold nothing a parameter can have, and a table, which Spine reads as a list.
BROKEN = [(b"{oops", "float", "unreadable"), (b'{"a": 1}', "map", "unreadable"),
          (b'{"index_type": "str", "data": 3}', "map", "unreadable"), (b'{"a": 1}', "no_such_type", "unreadable"),
          (b"[1]", "float", "unreadable"), (b'[{"name": "a", "type": "float", "values": [1.0]}]', "table", "a table")]


@pytest.mark.parametrize(("value", "kind", "shown"), BROKEN)
def test_a_default_that_cannot_be_read_is_named(schema_db_url, tmp_path, value, kind, shown) -> None:
    url = _changed(schema_db_url, tmp_path, {("unit", "efficiency"): 0.9})
    _store(url, value, kind)
    assert _message(url) == ("The input database has 1 default that differs from FlexTool's:\n"
                             f"  unit.efficiency: {shown} (FlexTool: 1)\n" + WHY + REMEDY + BOTH)


# ── a default that an old Spine library changed (W-0490) ────────────────────────────────────────────────────────

THREE = ("  connection.invest_method: cumulative_limits (FlexTool: not_allowed)\n"
         "  storage.invest_method: cumulative_limits (FlexTool: not_allowed)\n")
OLD_FAULT = ("An old fault in a Spine library has probably changed connection.invest_method, storage.invest_method and "
             "unit.invest_method to cumulative_limits (warning W-0490). Do not give this value to the entities. The "
             "command flextool-repair-value-list writes a repaired copy of the database.")


def test_the_defaults_of_the_old_fault_point_to_the_repair_tool(schema_db_url, tmp_path) -> None:
    """``make_hit``: the three ``invest_method`` defaults read *cumulative_limits*, and the history has the session.
    A run of the repaired copy does not stop."""
    case = make_hit(tmp_path, schema_db_url)
    url = f"sqlite:///{case.path.as_posix()}"
    assert _message(url) == (
        "The input database has 3 defaults that differ from FlexTool's:\n" + THREE
        + "  unit.invest_method: cumulative_limits (FlexTool: not_allowed)\n"
        "FlexTool does not run such a database.\n" + OLD_FAULT)
    output = tmp_path / "repaired.sqlite"
    a = vr.analyse(vr.snapshot(case.path, tmp_path, name="snapshot.sqlite"))
    found = vs.suspects(a)
    vw.write_copy(a, va.make_plan(a, found, {s.item: va.Answer(va.SET, "not_allowed") for s in found}), output,
                  source=case.path)
    _check(f"sqlite:///{output.as_posix()}")


@pytest.mark.parametrize(("key", "value", "line", "why", "rest"), [
    (("unit", "efficiency"), 0.9, "  unit.efficiency: 0.9 (FlexTool: 1)\n", WHY,
     "\nFor the others, in the repaired copy: give the value to the entities that should have it and set the default back "
     "to FlexTool's."),
    (("unit", "efficiency"), None, "  unit.efficiency: empty (FlexTool: 1)\n", "FlexTool does not run such a database.\n",
     "\nFor the others, in the repaired copy: set the defaults to FlexTool's."),
    (("unit", None), True, "  unit (entity class): active_by_default yes (FlexTool: no)\n",
     "FlexTool does not run such a database.\n", "\n" + CLASSES),
], ids=["changed", "empty", "class"])
def test_other_differences_beside_the_old_fault(schema_db_url, tmp_path, key, value, line, why, rest) -> None:
    case = make_hit(tmp_path, schema_db_url)
    url = f"sqlite:///{case.path.as_posix()}"
    with open_database_mapping(url) as db:
        _set(db, {key: value})
        db.commit_session("another default")
    assert _message(url) == (
        "The input database has 4 defaults that differ from FlexTool's:\n" + THREE + line
        + "  unit.invest_method: cumulative_limits (FlexTool: not_allowed)\n" + why + OLD_FAULT + rest)


def test_the_same_default_without_the_history_is_the_users(schema_db_url, tmp_path) -> None:
    text = _message(_changed(schema_db_url, tmp_path, {("unit", "invest_method"): "cumulative_limits"}))
    assert text.endswith(REMEDY + BOTH) and "W-0490" not in text


FOREIGN = ("The input database has {count} from FlexTool's:\n"
           "  storage.storage_method: {default} (FlexTool: round_trip_combined_limit)\n")


def test_a_value_list_that_is_not_flextools(tmp_path) -> None:
    """The reset command could not set the default back, so the message names the list and what works instead."""
    url = foreign_list_db(tmp_path / "model.sqlite")
    with pytest.raises(FlexToolConfigError) as err:
        _check(url)
    assert str(err.value) == (FOREIGN.format(count="1 default that differs", default="round_trip") + WHY + NOT_FLEXTOOLS
                              + WHAT_WORKS.format(url=quoted_for(url)))


def test_a_value_list_that_is_not_flextools_beside_other_differences(tmp_path) -> None:
    """An emptied default needs the member too, and the reset command helps no difference while one cannot be set back."""
    url = foreign_list_db(tmp_path / "model.sqlite")
    with open_database_mapping(url) as db:
        _set(db, {("storage", "storage_method"): None, ("unit", "efficiency"): 0.9, ("unit", None): True})
        db.commit_session("more")
    with pytest.raises(FlexToolConfigError) as err:
        _check(url)
    assert str(err.value) == (
        FOREIGN.format(count="3 defaults that differ", default="empty")
        + "  unit (entity class): active_by_default yes (FlexTool: no)\n  unit.efficiency: 0.9 (FlexTool: 1)\n" + WHY
        + NOT_FLEXTOOLS + WHAT_WORKS.format(url=quoted_for(url)))


def test_the_new_database_that_the_message_describes_runs(tmp_path, monkeypatch) -> None:
    """The two commands as the message gives them: the new database has the data and FlexTool's defaults.  A value of the
    old list is named, nothing is made then, and the corrected workbook works."""
    from openpyxl import load_workbook

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    url = foreign_list_db(tmp_path / "model.sqlite", method="round_trip")
    with pytest.raises(FlexToolConfigError) as err:
        _check(url)
    commands = [shlex.split(line) for line in str(err.value).splitlines() if line.startswith("    flextool-")] \
        if os.name != "nt" else [["flextool-export-to-tabular", url, "MODEL.xlsx"],
                                 ["flextool-read-tabular-input", "sqlite:///NEW.sqlite", "--tabular-file-path",
                                  "MODEL.xlsx"]]
    scripts = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]

    def run(command: list[str]) -> subprocess.CompletedProcess:
        module = scripts[command[0]].partition(":")[0]
        return subprocess.run([sys.executable, "-P", "-m", module, *command[1:]], capture_output=True, text=True,
                              encoding="utf-8", timeout=300)

    export, read = commands
    assert run(export).returncode == 0
    refused = run(read)
    assert refused.returncode != 0 and "round_trip" in refused.stdout + refused.stderr
    assert not (tmp_path / "NEW.sqlite").exists()
    book = load_workbook("MODEL.xlsx")
    cells = [cell for sheet in book for row in sheet.iter_rows() for cell in row if cell.value == "round_trip"]
    _default_row, own_value = cells                     # the import does not read the row of the defaults
    own_value.value = "round_trip_combined_limit"
    book.save("MODEL.xlsx")
    assert run(read).returncode == 0
    new = f"sqlite:///{(tmp_path / 'NEW.sqlite').as_posix()}"
    _check(new)
    assert stored_values(new) == {("storage", ("battery",), "unit_size_energy", "base"): 5.0,
                                  ("storage", ("battery",), "storage_method", "base"): "round_trip_combined_limit"}


@pytest.mark.skipif(os.name == "nt", reason="the PowerShell and cmd forms: test_quoted_for")
@pytest.mark.parametrize("name", ["plain", "with space", "R&D", "it's $HOME", 'a"b', "a;b (1)"])
def test_the_command_of_the_message_works_in_a_shell(schema_db_url, tmp_path, name) -> None:
    folder = tmp_path / name
    folder.mkdir()
    url = _changed(schema_db_url, folder, {("unit", "efficiency"): 0.9})
    with pytest.raises(FlexToolConfigError) as err:
        _check(url)
    arguments = str(err.value).splitlines()[-1].partition("flextool-reset-defaults ")[2]
    out = subprocess.run(f"printf %s {arguments}", shell=True, capture_output=True, text=True, check=True).stdout
    assert out == str(folder / "model.sqlite")


def test_quoted_for() -> None:
    """A path that needs no quotes has none; PowerShell doubles its quote characters, cmd has double quotes only."""
    path = r"C:\R&D\it's.sqlite"
    assert quoted_for(r"C:\a\b.sqlite", "powershell") == quoted_for(r"C:\a\b.sqlite", "cmd") == r"C:\a\b.sqlite"
    assert quoted_for(path, "powershell") == r"'C:\R&D\it''s.sqlite'"
    assert quoted_for(path, "cmd") == '"' + path + '"'
    assert quoted_for("/a b", "posix") == "'/a b'" and quoted_for("/a", "posix") == "/a"


def test_every_command_that_the_message_names_exists() -> None:
    changed = DefaultDifference("unit", "efficiency", 0.9, 1.0)
    texts = [differences_message(found, overwritten, "model.sqlite") for overwritten in ((), ("unit.efficiency",))
             for found in ([changed], [changed._replace(value=None)], [DefaultDifference("unit", None, True, False), changed],
                           [changed._replace(lacking_list="efficiencies")])]
    named = set(re.findall(r"flextool-[a-z-]+", " ".join(texts)))
    assert named == {"flextool-reset-defaults", "flextool-repair-value-list", "flextool-export-to-tabular",
                     "flextool-read-tabular-input"}
    assert named <= set(tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"])


# ── no stop ─────────────────────────────────────────────────────────────────────────────────────────────────────


def _initialized(tmp_path: Path, extensions) -> str:
    path = tmp_path / "new.sqlite"
    initialize_database(str(REPO / "flextool" / "schemas" / "spinedb_schema.json"), str(path), extensions=extensions)
    return f"sqlite:///{path.as_posix()}"


def test_a_new_database_runs(schema_db_url, tmp_path) -> None:
    _check(schema_db_url)
    _check(_initialized(tmp_path, ()))


def test_the_default_of_an_extension(schema_db_url, tmp_path) -> None:
    """``constraint.sense`` is of the extension user constraints: a core-only database lacks it."""
    assert _message(_changed(schema_db_url, tmp_path, {("constraint", "sense"): "greater_than"})).splitlines()[1] == (
        "  constraint.sense: greater_than (FlexTool: equal)")
    with open_database_mapping(_initialized(tmp_path, ())) as db:
        assert not db.find_parameter_definitions(entity_class_name="constraint")
        check_defaults(db)


def test_the_repository_databases_run(tmp_path) -> None:
    fixtures = sorted(FIXTURES.glob("*.json"))
    canonical = sorted((REPO / "flextool" / "schemas" / "canonical_databases").glob("*.json"))
    assert len(fixtures) >= 20 and len(canonical) >= 10
    for source in fixtures:
        _check(new_db(tmp_path / f"f_{source.stem}.sqlite", source))
    for source in canonical:
        initialize_database(str(source), str(tmp_path / f"c_{source.stem}.sqlite"))
        _check(f"sqlite:///{(tmp_path / f'c_{source.stem}.sqlite').as_posix()}")


def test_a_database_of_another_version_is_left_to_the_version_check(schema_db_url, tmp_path) -> None:
    url = _changed(schema_db_url, tmp_path, {("unit", "efficiency"): 0.9}, version=FLEXTOOL_DB_VERSION - 1)
    _check(url)


# ── where a run and a Python caller meet it ─────────────────────────────────────────────────────────────────────


@pytest.fixture
def tests_db(tmp_path) -> str:
    """``tests.json`` with case 1."""
    url = new_db(tmp_path / "input.sqlite", FIXTURES / "tests.json")
    with open_database_mapping(url) as db:
        _set(db, {("unit", "efficiency"): 0.9})
        db.commit_session("default changed")
    return url


def _run_cli(url: str, tmp_path: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, POLARS_MAX_THREADS="2", PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO), env.get("PYTHONPATH", "")) if p)
    return subprocess.run([sys.executable, "-m", "flextool.cli.cmd_run_flextool", url, "--scenario-name", "coal",
                           "--write-methods", "parquet", "--work-folder", str(tmp_path / "work"), "--output-location",
                           str(tmp_path / "out")], cwd=tmp_path, env=env, capture_output=True, text=True,
                          encoding="utf-8", timeout=600)


def test_the_run_stops_with_the_message_only(tests_db, tmp_path) -> None:
    result = _run_cli(tests_db, tmp_path)
    assert result.returncode == 1, result.stdout[-2000:] + result.stderr[-2000:]
    expected = ("The input database has 1 default that differs from FlexTool's:\n  unit.efficiency: 0.9 (FlexTool: 1)\n"
                + WHY + REMEDY + BOTH.replace("DB", _shown_path(tests_db)))
    status = read_status_file(tmp_path / "out" / "output_parquet" / "coal")
    assert status["state"] == "failed" and status["exit_code"] == 1
    assert status["error"] == {"type": "FlexToolConfigError", "message": expected}
    text = result.stdout + result.stderr
    assert "  unit.efficiency: 0.9 (FlexTool: 1)" in text
    assert "W-0" not in text and "Traceback" not in text


def test_the_version_message_comes_for_an_older_database(tests_db, tmp_path) -> None:
    with open_database_mapping(tests_db) as db:
        restamp(db, FLEXTOOL_DB_VERSION - 1)
        db.commit_session("older")
    result = _run_cli(tests_db, tmp_path)
    text = result.stdout + result.stderr
    assert result.returncode == 1 and f"needs version {FLEXTOOL_DB_VERSION}" in text
    assert "differs from FlexTool's" not in text


def test_a_calibration_stops_with_the_message(tests_db, tmp_path, capsys) -> None:
    """The sizing reads the database before the first run."""
    from flextool.calibrate import _cli

    assert _cli.main([tests_db, "multi_year", "--iterations", "1", "--work-dir", str(tmp_path / "work"),
                      "--output-location", str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert err.endswith("calibration failed: The input database has 1 default that differs from FlexTool's:\n"
                        "  unit.efficiency: 0.9 (FlexTool: 1)\n" + WHY.replace("run", "use") + REMEDY
                        + BOTH.replace("DB", _shown_path(tests_db)) + "\n")


def test_the_database_reader_refuses(tests_db) -> None:
    with pytest.raises(FlexToolConfigError, match=r"unit\.efficiency: 0\.9 \(FlexTool: 1\)"):
        SpineDbReader(tests_db, "coal")


def test_the_in_memory_reader_has_the_shipped_defaults() -> None:
    reader = InMemoryReader({}, {})
    assert reader.parameter_default("node", "penalty_up") == 10000.0
    assert reader.parameter_default("node", "node_type") == "balance"
    assert reader.parameter_default("unit", "payback_time") is None


@pytest.mark.solver
@pytest.mark.parametrize(("scenario", "solves"), [("coal", 1), ("multi_year", 4)])
def test_a_run_checks_once_not_per_solve(tmp_path, monkeypatch, scenario, solves) -> None:
    """The load of the input object checks, however many LPs the run solves."""
    from flextool.engine import run_chain_from_db

    calls = []
    original = _database_checks.check_defaults
    monkeypatch.setattr(_database_checks, "check_defaults", lambda db, **said: (calls.append(1), original(db, **said)))
    steps = run_chain_from_db(new_db(tmp_path / "d.sqlite", FIXTURES / "tests.json"), scenario,
                              work_folder=tmp_path / "work")
    assert len(steps) == solves
    assert len(calls) == 1


def test_the_check_takes_a_fraction_of_a_second(schema_db_url) -> None:
    """0.05 s here; the owner's limit is 0.3 s with every extension.  The best of three: a loaded machine is no
    slower check."""
    def seconds() -> float:
        with open_database_mapping(schema_db_url) as db:
            start = time.perf_counter()
            check_defaults(db)
            return time.perf_counter() - start

    assert min(seconds() for _ in range(3)) <= 0.3
