"""A database whose journal a killed program left behind (:mod:`flextool.update_flextool.left_journal`): every reader finds what
was there before the unfinished commit, a running program is not disturbed, and what cannot be repaired is told as it is."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing
from pathlib import Path

import pytest
from spinedb_api import SpineDBAPIError

from flextool.gui.db_editor_integration import DbEditorManager
from flextool.gui.input_sources import InputSourceManager
from flextool.input_data import load_input
from flextool.update_flextool.database_copy import snapshot
from flextool.update_flextool.db_handle import open_read_only
from flextool.update_flextool.frozen import locked_ro, read_db_version_ro
from flextool.update_flextool.left_journal import being_written, journal_of, take_back
from tests.db_utils import database_rows, leave_unfinished_commit, new_db


@pytest.fixture
def db(tmp_path) -> Path:
    path = tmp_path / "in put#1.sqlite"
    new_db(path, entities=[("node", "west"), ("model", "m")], scenarios=[("s", True, "")], scenario_alternatives=[("s", "base")])
    return path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def west(path: Path) -> bool:
    return ("west",) in load_input(path, alternatives="all", lock_timeout=5).entities("node")


READERS = {
    "run": lambda path: load_input(path, alternatives="all"),
    "version": lambda path: read_db_version_ro(path),
    "copy": lambda path: snapshot(path, path.parent, "copy"),
    "window": lambda path: being_written(path),
}


@pytest.mark.parametrize("reader", READERS)
def test_each_reader_finds_the_database_as_it_was_before_the_unfinished_commit(db, reader):
    before, rows = digest(db), database_rows(db)
    leave_unfinished_commit(db)
    assert digest(db) != before
    READERS[reader](db)
    assert (digest(db), journal_of(db).exists()) == (before, False)
    assert database_rows(db) == rows


def test_a_version_is_read_and_not_unknown(db):
    version = read_db_version_ro(db)
    leave_unfinished_commit(db)
    assert version is not None and read_db_version_ro(db) == version


def test_a_program_that_is_killed_while_a_reader_waits_for_it(db):
    """Its lock goes with it, and the reader that waited gets the journal."""
    before = digest(db)
    leave_unfinished_commit(db)
    hot_file, hot_journal = db.read_bytes(), journal_of(db).read_bytes()
    take_back(db)
    holder = sqlite3.connect(db, isolation_level=None, check_same_thread=False)
    holder.execute("BEGIN EXCLUSIVE")

    def killed() -> None:
        with open(db, "r+b") as file:               # (what it had written so far; its lock is let go after that)
            file.write(hot_file)
        journal_of(db).write_bytes(hot_journal)
        holder.close()

    if os.name == "nt":
        pytest.skip("a file under a lock is not written here")
    timer = threading.Timer(0.3, killed)
    timer.start()
    with open_read_only(db, 10):
        pass
    timer.join()
    assert digest(db) == before


def test_the_journal_of_a_running_program_is_left_alone(db):
    with closing(sqlite3.connect(db, isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        other.execute("UPDATE entity SET name = 'east' WHERE name = 'west'")
        journal = journal_of(db).read_bytes()
        assert journal and being_written(db)
        assert west(db) and not locked_ro(db)           # (its commit has not begun: what is there is read)
        assert journal_of(db).read_bytes() == journal
        other.execute("COMMIT")
    assert not being_written(db) and not west(db)


def test_a_reader_waits_for_a_commit_and_then_says_that_the_file_is_locked(db):
    with closing(sqlite3.connect(db, isolation_level=None)) as other:
        other.execute("BEGIN EXCLUSIVE")
        other.execute("UPDATE entity SET name = 'east' WHERE name = 'west'")
        assert being_written(db) and locked_ro(db)
        with pytest.raises(Exception, match="database is locked"), open_read_only(db, 0.2):
            pass
        other.execute("ROLLBACK")
    assert west(db)


@pytest.mark.parametrize("read_only", ["file", "folder"])
@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="the rights of a POSIX file")
def test_what_cannot_be_taken_back_is_told(tmp_path, db, read_only):
    leave_unfinished_commit(db)
    half = digest(db)
    target, mode = (db, 0o444) if read_only == "file" else (tmp_path, 0o555)
    rights = target.stat().st_mode
    target.chmod(mode)
    try:
        with pytest.raises(SpineDBAPIError) as error:
            load_input(db, alternatives="all")
        assert not being_written(db)
        assert (digest(db), journal_of(db).exists()) == (half, True)     # (nothing is written where the user may not finish it)
    finally:
        target.chmod(rights)
    said = str(error.value)
    assert said.startswith(f"Could not open '{db}': a change that a program began to write to the file was not finished, and it ")
    assert f"keep {db.name}-journal beside it" in said and "SELECT" not in said
    assert "the file or its folder is read-only" in said
    assert west(db)


@pytest.mark.parametrize("left", [
    pytest.param(True, id="an unfinished commit in a read-only folder",
                 marks=pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="the rights of a POSIX folder")),
    pytest.param(False, id="a missing file")])
def test_a_run_says_only_why_the_database_cannot_be_opened(tmp_path, left):
    """The message is whole, so no Python traceback comes with it."""
    folder = tmp_path / "in"
    folder.mkdir()
    path = folder / "input.sqlite"
    if left:
        new_db(path, scenarios=[("s", True, "")])
        leave_unfinished_commit(path)
        folder.chmod(0o555)
    try:
        run = subprocess.run(
            [sys.executable, "-m", "flextool.cli.cmd_run_flextool", str(path), "--scenario-name", "s",
             "--work-folder", str(tmp_path / "work"), "--output-location", str(tmp_path / "out")],
            capture_output=True, text=True, encoding="utf-8", timeout=300, cwd=str(tmp_path),
            env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    finally:
        folder.chmod(0o755)
    said = run.stdout + run.stderr
    assert run.returncode == 1 and "Traceback" not in said and "Native cascade" not in said, said
    reason = "a change that a program began to write to the file was not finished" if left else "the database file does not exist"
    assert said.count(f"Could not open '{path}': {reason}") == 1, said


def test_the_window_does_not_take_a_journal_left_behind_for_a_file_being_edited(db):
    """Neither one that counts, nor one of a program killed before it wrote to the file: that journal stays, without effect."""
    sources, editors = InputSourceManager.__new__(InputSourceManager), DbEditorManager.__new__(DbEditorManager)
    editors.is_editor_running = lambda _path: False
    leave_unfinished_commit(db)
    assert not sources._check_lock(db) and west(db)
    leave_unfinished_commit(db)
    assert not editors.has_uncommitted_changes(db) and west(db)
    journal_of(db).write_bytes(bytes(512))
    assert not sources._check_lock(db) and not editors.has_uncommitted_changes(db) and west(db)
    with closing(sqlite3.connect(db, isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        assert sources._check_lock(db) and editors.has_uncommitted_changes(db)
