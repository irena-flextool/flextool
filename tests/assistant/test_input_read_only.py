"""The input and discovery tools only read: nothing under the project changes, no file appears, no file stays open.

The project path has a space, ``#``, ``%25`` and ``ä``: an unencoded SQLite URI breaks there and makes SQLite create
another file next to the project, which the folder listing would show.  A database is opened through the read-only
URI, fetched and closed (the closed mapping answers every fetched item type); a conversion replaced between two
calls is read again; an exclusive lock gives the busy message after the assistant's SQLite timeout; a database at another
data version is answered with its version and what to do.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import pytest

from flextool.assistant.context import make_context
from flextool.assistant.errors import MESSAGES, ToolError, message
from flextool.assistant.inputs import _db
from flextool.assistant.registry import call_tool
from flextool.update_flextool import FLEXTOOL_DB_VERSION

from tests.assistant.conftest import compare_rows, make_project

pytestmark = pytest.mark.usefixtures("nothing_loaded")      # each test checks what a first read does

CALLS = [
    ("get_gui_context", {}),
    ("list_sources", {}),
    ("list_runs", {}),
    ("list_runs", {"source": "1", "scenario": "coal"}),
    ("list_entities", {"entity_class": "unit", "scenario": "coal"}),
    ("list_entities", {"entity_class": "unit__outputNode", "member": "heat"}),
    ("get_entity", {"name": ["west"], "scenario": "coal"}),
    ("get_parameter", {"entity_class": "node", "parameter": "inflow", "entity": ["west"], "scenario": "coal"}),
    ("get_parameter", {"entity_class": "unit", "parameter": "existing", "scenario": "all"}),
    ("describe_parameter", {"entity_class": "unit", "parameter": "existing"}),
    ("compare_inputs", {"scenario_a": "coal", "scenario_b": "coal_chp"}),
]


def _snapshot(root: Path) -> dict[str, tuple]:
    """Every path under *root*: (kind, size, mtime_ns, sha256 of a file)."""
    out: dict[str, tuple] = {}
    for path in sorted(root.rglob("*")):
        st = path.stat()
        if path.is_dir():
            out[path.relative_to(root).as_posix()] = ("dir",)
        else:
            out[path.relative_to(root).as_posix()] = ("file", st.st_size, st.st_mtime_ns,
                                                      hashlib.sha256(path.read_bytes()).hexdigest())
    return out


def _open_files_under(folder: Path) -> list[str]:
    out = []
    for fd in Path("/proc/self/fd").iterdir():
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if target.startswith(str(folder)):
            out.append(target)
    return out


_HAS_PROC = Path("/proc/self/fd").is_dir()


@pytest.mark.parametrize("tool,args", CALLS, ids=[f"{t}-{i}" for i, (t, _) in enumerate(CALLS)])
def test_a_tool_call_changes_nothing_and_leaves_nothing_open(assistant_project: Path, tool: str, args: dict) -> None:
    root = assistant_project.parent           # the folder around the project too: a stray file appears there
    before = _snapshot(root)
    out = call_tool(make_context(assistant_project), tool, args)
    assert out.ok, out.message
    assert _snapshot(root) == before
    if _HAS_PROC:
        assert _open_files_under(root) == []


def _is_open(connection: sqlite3.Connection) -> bool:
    try:
        return connection.total_changes >= 0
    except sqlite3.ProgrammingError:            # "Cannot operate on a closed database."
        return False


def _open_sqlite_connections() -> int:
    """The open connections among the objects the garbage collector tracks, garbage not yet collected included."""
    return sum(isinstance(obj, sqlite3.Connection) and _is_open(obj) for obj in gc.get_objects())


@pytest.mark.filterwarnings("error::ResourceWarning")
def test_a_file_it_cannot_read_leaves_no_connection_open(tmp_path: Path, tests_db: Path) -> None:
    """``spinedb_api`` connects before it finds the file is no database and drops that connection without closing
    it; ``database_mapping`` closes it.  Before: the connection stayed open (Windows locks the file) until a garbage
    collection in some later test finalised it, which Python 3.13+ reports as an unclosed-database ResourceWarning
    there."""
    project = make_project(tmp_path, tests_db)
    path = project / "input_sources" / "tests.sqlite"
    path.write_bytes(b"not a database" * 100)
    gc.collect()
    before = _open_sqlite_connections()
    with pytest.raises(ToolError) as info:
        _db.load_uncached(path)
    assert info.value.key == "not_flextool"
    assert _open_sqlite_connections() == before
    if _HAS_PROC:
        assert _open_files_under(project) == []
    gc.collect()                                          # a connection left behind would warn here


def test_a_database_of_another_program_is_not_a_flextool_one(tmp_path: Path) -> None:
    """A SQLite file without the tables of Spine: named as no FlexTool database, not as a failed read."""
    path = tmp_path / "other.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE prices (hour INTEGER)")
    con.commit()
    con.close()
    with pytest.raises(ToolError) as info:
        _db.load_uncached(path)
    assert (info.value.key, info.value.fields) == ("not_flextool", {"name": "other.sqlite"})


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX reads //tmp/x as /tmp/x; Windows reads it as a share")
def test_a_double_slash_path_opens(tmp_path: Path, tests_db: Path) -> None:
    copy = tmp_path / "copy.sqlite"
    shutil.copy(tests_db, copy)
    doubled = Path("/" + str(copy))                  # pathlib keeps the two leading slashes, as of a UNC path
    assert doubled.as_posix().startswith("//")
    assert _db.load_uncached(doubled).version is not None


def test_scenario_views_are_kept_in_a_small_lru(ctx) -> None:
    """C3-m8.  At most two views per database; a hit is refreshed; a comparison after an eviction is unchanged
    (tests.json: commodity coal price 20 in alternative coal only; unit coal_chp existing coal 1200, coal_chp
    1000)."""
    db = _db.load(ctx.project_path / "input_sources" / "tests.sqlite")
    coal = db.view("coal")
    every = db.view("all")
    assert db.view("coal") is coal                       # a hit, now the most recent
    db.view("coal_chp")                                  # evicts "all", the least recent
    assert len(db._views) == 2 and list(db._views) == ["coal", "coal_chp"]
    assert db.view("coal") is coal
    assert db.view("all") is not every
    out = call_tool(ctx, "compare_inputs", {"scenario_a": "coal", "scenario_b": "coal_chp", "max_rows": 500})
    assert out.ok, out.message
    diffs = compare_rows(json.loads(out.text))
    assert (diffs[("commodity", ("coal",), "price")]["a"], diffs[("commodity", ("coal",), "price")]["b"]) == (
        20.0, None)
    assert (diffs[("unit", ("coal_chp",), "existing")]["a"], diffs[("unit", ("coal_chp",), "existing")]["b"]) == (
        1200.0, 1000.0)
    assert len(db._views) == 2


@pytest.mark.skipif(sys.platform != "win32", reason="a drive letter is Windows only")
def test_a_windows_drive_path_opens(assistant_project: Path) -> None:
    path = assistant_project / "input_sources" / "tests.sqlite"
    assert _db.load_uncached(path).version is not None


def _write_value(db_path: Path, value: float) -> None:
    """Set unit coal_plant existing of alternative coal to *value* (a synthetic change on a tmp copy)."""
    from spinedb_api import to_database

    from flextool.update_flextool.db_handle import open_database_mapping

    with open_database_mapping(f"sqlite:///{db_path.as_posix()}") as db:
        item = db.get_parameter_value_item(entity_class_name="unit", entity_byname=("coal_plant",),
                                           parameter_definition_name="existing", alternative_name="coal")
        raw, value_type = to_database(value)
        db.update_parameter_value_item(id=item["id"], value=raw, type=value_type)
        db.commit_session("test: change one value")


def test_a_conversion_replaced_between_calls_is_read_again(tmp_path: Path, tests_db: Path) -> None:
    project = tmp_path / "G #2 ä%25x project"
    (project / "input_sources").mkdir(parents=True)
    (project / "intermediate").mkdir()
    sheet = project / "input_sources" / "model.xlsx"
    sheet.write_bytes(b"the tools read the conversion of a spreadsheet, not the spreadsheet")
    (project / "settings.yaml").write_text("input_source_numbers:\n  model.xlsx: 1\n", encoding="utf-8")
    conversion = project / "intermediate" / "model.sqlite"
    shutil.copy(tests_db, conversion)
    now = time.time()
    os.utime(sheet, (now - 100, now - 100))
    os.utime(conversion, (now - 50, now - 50))          # older than 10 s: not being converted
    ctx = make_context(project)
    args = {"entity_class": "unit", "parameter": "existing", "entity": ["coal_plant"], "scenario": "coal",
            "source": "model.xlsx"}
    first = call_tool(ctx, "get_parameter", args)
    assert first.ok, first.message
    # tests.json: unit coal_plant existing in alternative coal is 500.
    assert json.loads(first.text)["value"] == 500.0
    if _HAS_PROC:
        assert _open_files_under(project) == []
    changed = tmp_path / "changed.sqlite"
    shutil.copy(tests_db, changed)
    _write_value(changed, 750.0)
    os.replace(changed, conversion)                      # as the window does: the conversion is a new file
    os.utime(conversion, (now - 40, now - 40))
    second = call_tool(ctx, "get_parameter", args)
    assert second.ok, second.message
    assert json.loads(second.text)["value"] == 750.0
    if _HAS_PROC:
        assert _open_files_under(project) == []


def test_spreadsheet_states(tmp_path: Path, tests_db: Path) -> None:
    project = tmp_path / "p"
    (project / "input_sources").mkdir(parents=True)
    (project / "input_sources" / "model.xlsx").write_bytes(b"x")
    ctx = make_context(project)
    args = {"entity_class": "unit", "parameter": "existing", "entity": ["coal_plant"], "scenario": "coal"}
    out = call_tool(ctx, "get_parameter", args)
    assert not out.ok and out.message == MESSAGES["not_converted"]
    (project / "intermediate").mkdir()
    shutil.copy(tests_db, project / "intermediate" / "model.sqlite")    # just written: being converted
    out = call_tool(ctx, "get_parameter", args)
    assert not out.ok and out.message == MESSAGES["converting"]


@pytest.mark.timeout(120)
def test_an_exclusive_lock_gives_the_busy_message(tmp_path: Path, tests_db: Path, monkeypatch) -> None:
    """A locked database is given up after the assistant's SQLite timeout, not after the database library's
    default of 1 800 s: the engine is created with the assistant's timeout (1 s here) and the call ends with the busy
    message.  No wall-clock bound: SQLite's busy handler counts its nominal sleeps, which a loaded macOS or Windows
    runner oversleeps (9.2 s for the 5 s timeout in CI); the test's own timeout only stops a hang."""
    from spinedb_api import DatabaseMapping

    args = {"entity_class": "unit", "parameter": "existing", "entity": ["coal_plant"], "scenario": "coal"}
    monkeypatch.setattr(_db, "SQLITE_TIMEOUT_S", 1)
    timeouts: list[float] = []
    create_engine = DatabaseMapping.create_engine

    def recording_create_engine(*a, **kw):
        timeouts.append(kw.get("sqlite_timeout"))
        return create_engine(*a, **kw)

    monkeypatch.setattr(DatabaseMapping, "create_engine", staticmethod(recording_create_engine))
    project = make_project(tmp_path, tests_db)
    db_path = project / "input_sources" / "tests.sqlite"
    holder = sqlite3.connect(db_path)
    try:
        holder.execute("BEGIN EXCLUSIVE")
        out = call_tool(make_context(project), "get_parameter", args)
    finally:
        holder.rollback()
        holder.close()
    assert not out.ok and out.message == MESSAGES["busy"]
    assert timeouts == [1]


def _at_version(db_path: Path, version: object) -> None:
    from spinedb_api import to_database

    from flextool.update_flextool.db_handle import open_database_mapping

    with open_database_mapping(f"sqlite:///{db_path.as_posix()}") as db:
        item = db.get_parameter_definition_item(entity_class_name="model", name="version")
        raw, value_type = to_database(version)
        db.update_parameter_definition_item(id=item["id"], default_value=raw, default_type=value_type)
        db.commit_session("test: another data version")


@pytest.mark.parametrize(("version", "key", "status"), [(77, "needs_migration", "needs_migration"),
                                                         (999, "newer_database", "newer")])
def test_a_database_at_another_version_is_answered_with_what_to_do(tmp_path: Path, tests_db: Path, version: int, key: str,
                                                                    status: str) -> None:
    """Every input tool answers with the version of the file and the way out; list_sources still lists the source."""
    project = make_project(tmp_path, tests_db)
    _at_version(project / "input_sources" / "tests.sqlite", float(version))
    ctx = make_context(project)
    said = message(key, db=version, tool=FLEXTOOL_DB_VERSION)
    assert f"at version {version}" in said and ("flextool-migrate-database" in said) == (version == 77)
    for tool, args in (("get_parameter", {"entity_class": "unit", "parameter": "existing", "entity": ["coal_plant"],
                                          "scenario": "coal"}),
                       ("get_entity", {"name": ["west"], "scenario": "coal"}),
                       ("compare_inputs", {"scenario_a": "coal", "scenario_b": "coal_chp"})):
        out = call_tool(ctx, tool, args)
        assert not out.ok and out.message == said
    chosen = make_context(project, input_source="tests.sqlite", scenario="coal", front_end="terminal")
    assert json.loads(call_tool(chosen, "get_gui_context", {}).text)["model_facts"] == said
    assert ("frozen" in said and "--copy-to" in said) == (version == 77)
    [row] = json.loads(call_tool(ctx, "list_sources", {}).text)["sources"]
    assert (row["database_version"], row["version_status"], row["version_note"]) == (version, status, said)
    assert row["scenarios"] is None and "problem" not in row


def test_a_version_that_is_no_number_is_named_without_the_path(tmp_path: Path, tests_db: Path) -> None:
    project = make_project(tmp_path, tests_db)
    _at_version(project / "input_sources" / "tests.sqlite", "abc")
    [row] = json.loads(call_tool(make_context(project), "list_sources", {}).text)["sources"]
    assert row["version_status"] == "unreadable" and "model.version is 'abc'" in row["problem"]
    assert str(project) not in row["problem"]
