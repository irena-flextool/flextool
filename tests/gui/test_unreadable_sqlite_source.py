"""An input source that cannot be read as a Spine database is closed again and left as it was.

``DatabaseMapping(...)`` connects before it finds out that the file is no Spine database, and drops the open connection
with the error.  Left to the garbage collector, the file stays open for a while after each look at the sources, and
Windows lets nobody delete or replace it meanwhile.  Garbage collection is therefore off in these tests.

What each system can check: Linux lists the open files of the process in ``/proc/self/fd``; Windows refuses to delete an
open file, so the deletion at the end is the check; macOS has neither, and there the tests check only the answer and that
the file is unchanged.
"""

from __future__ import annotations

import contextlib
import gc
import os
import sqlite3
from pathlib import Path

import pytest

from flextool.gui.data_models import ProjectSettings
from flextool.gui.input_sources import InputSourceManager
from flextool.sqlite_url import sqlite_url_string
from flextool.update_flextool.db_handle import open_database_mapping


def _empty(path: Path) -> None:
    path.write_bytes(b"")


def _junk(path: Path) -> None:
    path.write_bytes(b"this is no database " * 100)


def _spine_database(path: Path) -> None:
    with open_database_mapping(sqlite_url_string(path), create=True) as db:
        db.add_scenario(name="s")
        db.commit_session("a scenario")


def _truncated(path: Path) -> None:
    _spine_database(path)
    path.write_bytes(path.read_bytes()[:5000])


def _another_sqlite_file(path: Path) -> None:
    with contextlib.closing(sqlite3.connect(path)) as con:
        con.execute("CREATE TABLE notes (text)")
        con.commit()


def _unknown_spine_revision(path: Path) -> None:
    _spine_database(path)
    with contextlib.closing(sqlite3.connect(path)) as con:
        con.execute("UPDATE alembic_version SET version_num = 'no such revision'")
        con.commit()


@pytest.fixture
def no_garbage_collection():
    was_on = gc.isenabled()
    gc.collect()
    gc.disable()
    yield
    if was_on:
        gc.enable()


def _assert_closed(path: Path) -> None:
    """Checked on Linux and Windows (see the module docstring); deletes the file."""
    descriptors = Path("/proc/self/fd")
    if descriptors.is_dir():
        held = []
        for fd in descriptors.iterdir():
            with contextlib.suppress(OSError):      # the descriptor of the listing itself is gone by now
                held.append(os.readlink(fd))
        assert str(path) not in held
    path.unlink()


@pytest.mark.parametrize("make", [_empty, _junk, _truncated, _another_sqlite_file, _unknown_spine_revision],
                         ids=lambda make: make.__name__.strip("_"))
def test_an_unreadable_source_is_closed_and_unchanged(tmp_path: Path, no_garbage_collection, make) -> None:
    path = (tmp_path / "x.sqlite").resolve()
    make(path)
    before = path.read_bytes()

    assert InputSourceManager(tmp_path, ProjectSettings()).read_scenarios_sqlite(path) is None

    assert path.read_bytes() == before
    _assert_closed(path)


def test_a_readable_source_is_closed(tmp_path: Path, no_garbage_collection) -> None:
    path = (tmp_path / "x.sqlite").resolve()
    _spine_database(path)
    assert InputSourceManager(tmp_path, ProjectSettings()).read_scenarios_sqlite(path) == ["s"]
    _assert_closed(path)


def test_an_empty_file_becomes_a_database_when_the_caller_asks_for_one(tmp_path: Path, no_garbage_collection) -> None:
    """Only a file opened to be read is refused when it is empty."""
    path = (tmp_path / "x.sqlite").resolve()
    _empty(path)
    _spine_database(path)
    assert InputSourceManager(tmp_path, ProjectSettings()).read_scenarios_sqlite(path) == ["s"]
    _assert_closed(path)
