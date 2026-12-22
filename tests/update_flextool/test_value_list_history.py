"""W-0490: a migration history that the spinedb_api 0.31-0.34 value-list bug may have hit (design D, rev 3).

Each database is built from the current schema, then its ``commit`` table gets the version commits of the case.
The expected findings are hand-derived from the design's rule: a session (consecutive version commits a → N) that
ends in 2024-04-29 .. 2025-07-07 and whose first list-value step in (a, N] appends to an existing list.
"""
from __future__ import annotations

import inspect
import re
import shutil
import sqlite3
from pathlib import Path

import pytest

from flextool import run_warnings
from flextool.update_flextool import db_migration
from flextool.update_flextool.db_migration import common, runner
from flextool.update_flextool import value_list_history as vlh
from flextool.update_flextool.value_list_history import Finding
from tests._support.coded_warnings import capture_coded
from tests.update_flextool._rerun import patch_migration

_PREFIX = "Updated Flextool data structure to version "


def _add_commits(path: Path, commits: list[tuple[str, str]]) -> None:
    con = sqlite3.connect(path)
    with con:
        con.executemany('INSERT INTO "commit" (comment, date, user) VALUES (?, ?, ?)',
                        [("Added new parameter value lists" if v == "list" else _PREFIX + v, f"{d} 12:00:00",
                          "spinedb_api") for v, d in commits])
    con.close()


@pytest.fixture
def make(schema_db_url: str, tmp_path: Path):
    template = Path(schema_db_url.removeprefix("sqlite:///"))

    def _make(commits: list[tuple[str, str]], name: str = "model.sqlite", folder: Path = tmp_path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        shutil.copy2(template, path)
        _add_commits(path, commits)
        return path
    return _make


AFFECTED_HISTORY = [("20", "2024-05-27"), ("21", "2024-07-17"), ("22", "2024-09-19")]


@pytest.mark.parametrize("commits, expected", [
    pytest.param(AFFECTED_HISTORY, [Finding(22, ("invest_methods",), 21, 22, "2024-09-19")], id="a_v21_to_v22"),
    pytest.param([("19", "2024-08-28"), ("22", "2024-08-28")], [], id="b_template_19_to_22"),
    pytest.param([("21", "2024-07-17"), ("22", "2025-08-01")], [], id="c_after_window"),
    pytest.param([], [], id="d_json_built"),
    pytest.param([("21", "2024-07-17"), ("23", "2025-04-14")],
                 [Finding(22, ("invest_methods",), 21, 23, "2025-04-14")], id="e_v21_to_v23"),
    pytest.param([("3.0", "2024-05-01"), ("10", "2024-05-02"), ("10", "2024-05-03"), ("19", "2024-05-04")], [],
                 id="f_duplicates_and_float"),
    pytest.param([("21", "2024-07-17"), ("22", "2025-07-07")],
                 [Finding(22, ("invest_methods",), 21, 22, "2025-07-07")], id="window_end_inclusive"),
    pytest.param([("21", "2024-07-17"), ("22", "2025-07-08")], [], id="day_after_window_end"),
    pytest.param([("21", "2024-04-01"), ("22", "2024-04-28")], [], id="day_before_window_start"),
    pytest.param([("22", "2024-09-19")], [], id="first_commit_has_no_start"),
    pytest.param([("21", "2024-07-17"), ("list", "2024-09-19"), ("list", "2025-08-01"), ("22", "2025-08-01")],
                 [Finding(22, ("invest_methods",), 21, 22, "2024-09-19")], id="failed_in_window_retried_after"),
    pytest.param([("21", "2024-07-17"), ("list", "2025-08-01"), ("22", "2025-08-01")], [],
                 id="list_step_after_window"),
])
def test_findings(make, commits, expected) -> None:
    assert vlh.possible_value_list_overwrite_ro(make(commits)) == expected


def test_an_unreadable_file_gives_no_finding(tmp_path: Path) -> None:
    bad = tmp_path / "x.sqlite"
    bad.write_bytes(b"not a database")
    assert vlh.possible_value_list_overwrite_ro(bad) == []
    assert vlh.possible_value_list_overwrite_ro(tmp_path / "missing.sqlite") == []
    with pytest.raises(sqlite3.Error):   # the GUI's check: a failed read is not "no finding"
        vlh.possible_value_list_overwrite_ro(bad, strict=True)


def _step_blocks() -> dict[int, str]:
    """``{N: source of step N}``, the helper functions it calls included (four levels deep)."""
    parts = re.split(r"elif next_version == (\d+):", inspect.getsource(runner._apply_step))

    package = db_migration.__name__

    def expand(text: str, scope: dict, depth: int, seen: set[str]) -> str:
        out = text
        for name in sorted(set(re.findall(r"\b(\w+)\(", text)) - seen):
            func = scope.get(name)
            if depth and inspect.isfunction(func) and (func.__module__ + ".").startswith(package + "."):
                seen.add(name)
                out += expand(inspect.getsource(func), func.__globals__, depth - 1, seen)
        return out
    scope = runner._apply_step.__globals__
    return {int(parts[i]): expand(parts[i + 1], scope, 4, set()) for i in range(1, len(parts), 2)}


def test_touch_and_append_match_the_migration_steps() -> None:
    """Every step whose code imports or looks up list values is in TOUCH (53 binds a list to a definition, the
    design's survey; 82 of FlexTool 4.6.x - 4.8.0 appended the v81 list members a development build of v81 had
    left out, a repair since removed: TOUCH records what released code did); every APPEND list is named by its
    step."""
    marks = ("add_value_list_manual(", "add_new_parameters(", "change_optional_output_type(", '"list_value"',
             "'list_value'", "update_timestructure(")
    blocks = _step_blocks()
    touching = {n for n, text in blocks.items() if any(m in text for m in marks)}
    assert touching - vlh.TOUCH == set()
    assert vlh.TOUCH - touching - set(range(1, 12)) <= {53, 82}
    for step, lists in vlh.APPEND.items():
        assert "add_value_list_manual(" in blocks[step]
        assert all(f'"{name}"' in blocks[step] for name in lists), step


def test_warning_once_per_run(make) -> None:
    path = make(AFFECTED_HISTORY)
    run_warnings.start_run()
    with capture_coded() as got:
        vlh.warn_at_run_start(f"sqlite:///{path}")
        vlh.warn_at_run_start(f"sqlite:///{path}")
    assert got.lines() == ["Warning: a spinedb_api bug may have changed the value list on 2024-09-19 "
                           "('invest_methods') [W-0490]"]
    assert got.detail("W-0490", "invest_methods").startswith("migrated from data version 21 to 22 on 2024-09-19")
    run_warnings.start_run()
    with capture_coded() as got:
        vlh.warn_at_run_start(f"sqlite:///{path}")
    assert len(got.lines()) == 1, "a new run warns again (no silencing)"


def test_no_warning_for_an_unaffected_history(make) -> None:
    with capture_coded() as got:
        vlh.warn_at_run_start(f"sqlite:///{make([('19', '2024-08-28'), ('22', '2024-08-28')])}")
    assert got.calls == []


@pytest.mark.solver
def test_a_run_warns_once_at_its_start(tmp_path_factory) -> None:
    """The engine run (``run_chain_from_db``) gives W-0490 once for its input database."""
    from tests.engine._unit_db import make_db, run

    url, scenario = make_db(tmp_path_factory, alt="w0490", values=[], base_chain=["Base", "lossless_2way"])
    _add_commits(Path(url.removeprefix("sqlite:///")), AFFECTED_HISTORY)
    with capture_coded() as got:
        run(tmp_path_factory, url, scenario)
    assert [c.names for c in got.calls if c.code == "W-0490"] == [["invest_methods"]]
    assert sum("[W-0490]" in line for line in got.lines()) == 1


def test_gui_lists_the_flagged_file_at_every_check(make, tmp_path: Path) -> None:
    """The GUI's message list asks at every recompute: the flagged file stays flagged (W-0490 has no Dismiss message)."""
    from flextool.gui.data_models import ProjectSettings
    from flextool.gui.input_sources import InputSourceManager

    project = tmp_path / "project"
    affected = make(AFFECTED_HISTORY, "affected.sqlite", project / "input_sources")
    make([("19", "2024-08-28"), ("22", "2024-08-28")], "fine.sqlite", project / "input_sources")
    mgr = InputSourceManager(project, ProjectSettings())
    notes = mgr.plan_db_migrations()[3]
    assert not [n for n in notes if "W-0490" in n.text], "not with the migration notes (its own message)"
    for _ in range(2):
        assert [(path, [(f.step, f.date) for f in found]) for path, found in mgr.value_list_findings()] == [
            (affected, [(22, "2024-09-19")])]


def test_gui_message_for_one_session() -> None:
    title, paragraphs = vlh.gui_message([Finding(22, ("invest_methods",), 21, 22, "2024-09-19")])
    assert title == "Please check this database"
    assert paragraphs == (
        "When this database was upgraded on 19.9.2024, a bug in a library that FlexTool uses may have changed "
        "'not_allowed' into 'cumulative_limits'. Units, connections or nodes that should not invest could then "
        "invest without limit.",
        "FlexTool's repair tool writes a repaired copy and leaves this file as it is: the Copy repair command button "
        "copies the command to paste into a terminal, and the documentation shows how to swap the copy in.",
        "This message stays until a repaired file is in its place.")
    assert not any("remove" in p for p in paragraphs), "never 'remove this database' (Delete deletes the file)"


def test_gui_message_names_each_upgrade_date_once() -> None:
    inv = ("invest_methods",)
    _, paragraphs = vlh.gui_message([Finding(22, inv, 21, 22, "2024-09-19"), Finding(22, inv, 21, 22, "2024-09-19"),
                                     Finding(22, inv, 21, 30, "2025-02-03")])
    assert paragraphs[0].startswith("When this database was upgraded on 19.9.2024 and 3.2.2025, a bug")


def test_gui_planning_survives_an_unexpected_history_error(make, tmp_path: Path, monkeypatch) -> None:
    """An unexpected error of the check (implausible data) is logged: the migration planning goes on, and the file
    is listed as unreadable (findings ``None``: the generic W-0490 message), never as "no finding"."""
    from flextool.gui.data_models import ProjectSettings
    from flextool.gui.input_sources import InputSourceManager

    project = tmp_path / "project"
    make(AFFECTED_HISTORY, "affected.sqlite", project / "input_sources")

    def boom(path, **_kw):
        raise OverflowError("cannot convert float infinity to integer")

    monkeypatch.setattr(vlh, "possible_value_list_overwrite_ro", boom)
    mgr = InputSourceManager(project, ProjectSettings())
    assert len(mgr.plan_db_migrations()) == 4
    assert mgr.value_list_findings() == [(project / "input_sources" / "affected.sqlite", None)]


def test_guard_stops_an_import_that_rewrites_a_member(schema_db_url: str, tmp_path: Path, monkeypatch) -> None:
    """The bug's effect (an add that updates the first member in place) stops the migration step."""
    from flextool.update_flextool.db_handle import open_database_mapping

    path = tmp_path / "g.sqlite"
    shutil.copy2(schema_db_url.removeprefix("sqlite:///"), path)

    def buggy_import(db, parameter_value_lists):
        first = db.get_items("list_value", parameter_value_list_name="invest_methods")[0]
        new = parameter_value_lists[0][1]
        assert db.update_item("list_value", id=first["id"], value=f'"{new}"'.encode(), type="str")[0]
        return 1, []

    with open_database_mapping(f"sqlite:///{path}") as db:
        common.add_value_list_manual(db, [["invest_methods", "first_new"]])   # the real import: fine
        patch_migration(monkeypatch, "import_data", buggy_import)
        with pytest.raises(db_migration.FlexToolMigrationError, match="invest_methods: 'not_allowed'"):
            common.add_value_list_manual(db, [["invest_methods", "second_new"]])
