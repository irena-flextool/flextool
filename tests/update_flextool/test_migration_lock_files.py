"""The files a migration leaves beside a database: none but the kept copy of a release.

* The migration lock ``<db>.migrate.lock`` is removed when the migration ends (success, failure or cancel); a
  leftover of FlexTool 4.7 and older goes at the next migration, and the window's scan removes leftovers no one holds.
  Removing the file is safe because the holder checks, once it has the lock, that the path still names the file it
  locked (``flextool._file_lock``).
* A test copy of a test build (``a.v85test.sqlite``) keeps no ``.v84.bak``: its original is the copy.
"""
from __future__ import annotations

import shutil
import threading
from pathlib import Path

import pytest

from flextool import _file_lock as fl
from flextool.update_flextool.db_migration import MigrationCancelled, migrate_database
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.frozen import read_db_version_ro
from flextool.update_flextool.migrate_before_run import migration_lock_path


def _v84(v84_schema_db_url: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(v84_schema_db_url.removeprefix("sqlite:///"), path)
    return path


# --- the lock itself ------------------------------------------------------------------------------------------------

def test_the_lock_file_is_removed_on_release(tmp_path: Path) -> None:
    lock = tmp_path / "x.sqlite.migrate.lock"
    with fl.exclusive_file_lock(lock):
        assert lock.is_file()
    assert not lock.exists()
    with pytest.raises(RuntimeError), fl.exclusive_file_lock(lock):
        raise RuntimeError("body failed")
    assert not lock.exists()


def test_a_waiter_whose_file_was_removed_locks_the_new_one(tmp_path: Path) -> None:
    """A holds the lock; B opens the same file and waits.  A removes the file and releases: B's file is no longer the
    path's, so B opens the path again.  Meanwhile C created a new file and took its lock: B waits for C, never holds
    the lock at the same time as C."""
    lock = tmp_path / "x.sqlite.migrate.lock"
    inside: list[str] = []
    overlap: list[str] = []
    b_waiting = threading.Event()
    c_inside = threading.Event()
    c_go = threading.Event()

    def b() -> None:
        with fl.exclusive_file_lock(lock, on_wait=b_waiting.set):
            if inside:
                overlap.append(f"B with {inside}")
            inside.append("B")
            inside.remove("B")

    def c() -> None:
        with fl.exclusive_file_lock(lock):
            inside.append("C")
            c_inside.set()
            c_go.wait(10)
            inside.remove("C")

    with fl.exclusive_file_lock(lock):
        tb = threading.Thread(target=b, daemon=True)
        tb.start()
        assert b_waiting.wait(10)
        # A releases below while B waits on the file A is about to remove.
    tc = threading.Thread(target=c, daemon=True)
    tc.start()
    tb.join(0.5)
    c_go.set()
    tb.join(10)
    tc.join(10)
    assert not tb.is_alive() and not tc.is_alive()
    assert overlap == []
    assert not lock.exists()


def test_remove_if_free_keeps_a_held_lock(tmp_path: Path) -> None:
    lock = tmp_path / "x.sqlite.migrate.lock"
    lock.write_text("", encoding="utf-8")                # a leftover of FlexTool 4.7
    assert fl.remove_if_free(lock) and not lock.exists()
    with fl.exclusive_file_lock(lock):
        assert not fl.remove_if_free(lock)
        assert lock.is_file()
    assert not fl.remove_if_free(lock)                  # nothing there any more


# --- migrations -----------------------------------------------------------------------------------------------------

def test_a_migration_leaves_no_lock_file(tmp_path: Path, v84_schema_db_url: str) -> None:
    db = _v84(v84_schema_db_url, tmp_path / "ok" / "a.sqlite")
    migration_lock_path(db).write_text("", encoding="utf-8")   # a leftover of an earlier FlexTool
    migrate_database(str(db))
    assert read_db_version_ro(db) == FLEXTOOL_DB_VERSION
    assert not migration_lock_path(db).exists()
    assert (db.parent / "a.sqlite.v84.bak").is_file()          # a release keeps the copy (D9)


def test_a_cancelled_or_failed_migration_leaves_no_lock_file(tmp_path: Path, v84_schema_db_url: str) -> None:
    db = _v84(v84_schema_db_url, tmp_path / "cancel" / "a.sqlite")
    with pytest.raises(MigrationCancelled):
        migrate_database(str(db), cancel_check=lambda: True)
    assert not migration_lock_path(db).exists()

    def _fail(*_args) -> None:
        raise RuntimeError("step failed")

    with pytest.raises(RuntimeError, match="step failed"):
        migrate_database(str(db), progress_callback=_fail)
    assert read_db_version_ro(db) == 84
    assert not migration_lock_path(db).exists()


def test_a_test_copy_keeps_no_pre_migration_copy(tmp_path: Path, v84_schema_db_url: str) -> None:
    from flextool.gui.db_version_check import check_and_upgrade_database

    cli = _v84(v84_schema_db_url, tmp_path / "cli" / "a.v85test.sqlite")
    migrate_database(str(cli))
    gui = _v84(v84_schema_db_url, tmp_path / "gui" / "a.v85test.sqlite")
    upgraded, failed, _messages = check_and_upgrade_database(gui)
    assert (upgraded, failed) == (True, False)
    for db in (cli, gui):
        assert read_db_version_ro(db) == FLEXTOOL_DB_VERSION
        assert sorted(p.name for p in db.parent.iterdir()) == ["a.v85test.sqlite"]


def test_the_window_scan_removes_leftover_locks_no_one_holds(tmp_path: Path, schema_db_url: str) -> None:
    from flextool.gui.input_sources import InputSourceManager
    from flextool.gui.settings_io import load_project_settings

    project = tmp_path / "P"
    src = project / "input_sources"
    src.mkdir(parents=True)
    for name in ("a.sqlite", "b.sqlite"):
        shutil.copy2(schema_db_url.removeprefix("sqlite:///"), src / name)
    for name in ("a.sqlite.migrate.lock", "b.sqlite.migrate.lock", "gone.sqlite.migrate.lock"):
        (src / name).write_text("", encoding="utf-8")
    with fl.exclusive_file_lock(src / "b.sqlite.migrate.lock"):     # another process migrates b right now
        InputSourceManager(project, load_project_settings(project)).plan_db_migrations()
        assert sorted(p.name for p in src.iterdir()) == ["a.sqlite", "b.sqlite", "b.sqlite.migrate.lock"]
    assert sorted(p.name for p in src.iterdir()) == ["a.sqlite", "b.sqlite"]


def test_a_lock_file_being_removed_is_opened_again_after_a_wait(tmp_path: Path, monkeypatch) -> None:
    """Windows refuses to open a removed lock file another program still has open ("delete pending"): the lock
    tries again with a growing wait, and names the file when it never opens."""
    import builtins

    lock = tmp_path / "x.sqlite.migrate.lock"
    refusals = [PermissionError(13, "Access is denied")] * 2
    waits: list[float] = []
    real_open = builtins.open

    def _open(*args, **kwargs):
        if refusals:
            raise refusals.pop()
        return real_open(*args, **kwargs)

    monkeypatch.setattr(fl, "open", _open, raising=False)
    monkeypatch.setattr(fl.time, "sleep", waits.append)
    with fl.exclusive_file_lock(lock):
        assert lock.is_file()
    assert waits == [0.05, 0.1]

    refusals[:] = [PermissionError(13, "Access is denied")] * 10
    waits.clear()
    with pytest.raises(fl.FileLockError, match="Cannot open the lock file .*x.sqlite.migrate.lock: Access is denied"):
        with fl.exclusive_file_lock(lock):
            pass
    assert waits == [0.05, 0.1, 0.2, 0.4, 0.8]
