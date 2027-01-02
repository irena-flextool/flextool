"""What the copy from before an upgrade, and putting it back, must not lose: the original when the program is killed while it makes the copy,
what another program saves meanwhile, the other names of the file and its group.

Expected by hand.  An upgrade that does not complete, with no other program, leaves the folder with the names and the bytes that it
had.  When another program saved, its change (an alternative ``of_the_other``) is in the database, ``<db>.premigration.bak`` has the
bytes from before, and the message names both.  The kills are of a child process that ends itself at the named place, and the other program
is a child process with its own ``sqlite3`` connection that does one thing each time it is told to: nothing depends on the time."""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path

import pytest

import flextool._atomic_write as atomic
from flextool.cli import cmd_migrate_database
from flextool.gui.db_version_check import check_and_upgrade_database
from flextool.update_flextool import FLEXTOOL_DB_VERSION, list_default_repair, other_programs
from flextool.update_flextool import migration_backup as mb
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.frozen import read_db_version_ro
from flextool.update_flextool.migrate_before_run import migrate_or_report
from tests.db_utils import leave_unfinished_commit
from tests.update_flextool._rerun import patch_migration
from tests.update_flextool._upgrade_routes import LAST_STEP, OLD, fails_after_a_commit, window
from tests.update_flextool.test_frozen_guard import _downgrade_spinedb_schema

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def db(tmp_path: Path, old_databases) -> Path:
    return Path(shutil.copy2(old_databases[OLD], tmp_path / "m.sqlite"))


@pytest.fixture
def no_wait(monkeypatch) -> None:
    """The short wait for another program: the one of the tests does not move meanwhile."""
    monkeypatch.setattr(other_programs, "SHORT_WAIT_S", 0.05)


def _files(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def _alternatives(path: Path) -> set[str]:
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        return {name for (name,) in connection.execute("SELECT name FROM alternative")}


def _use_wal(path: Path) -> None:
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("PRAGMA journal_mode=WAL")


# ── killed ───────────────────────────────────────────────────────────────────────────────────────────────────────

_KILLED = """
import os, shutil, sys
from pathlib import Path
from flextool.update_flextool.db_migration import migrate_database
from tests.update_flextool._rerun import patch_migration
from tests.update_flextool._upgrade_routes import LAST_STEP

copy, place = shutil.copy2, os.replace

def half(source, target, **options):
    Path(target).write_bytes(Path(source).read_bytes()[:200_000])
    os._exit(9)

def whole(source, target, **options):
    copy(source, target, **options)
    os._exit(9)

class Patch:
    setattr = staticmethod(setattr)

where, database = sys.argv[1:]
if where == "in a step":
    patch_migration(Patch, LAST_STEP, lambda db: os._exit(9))
else:
    shutil.copy2 = {"half a copy": half, "before its name": whole}[where]
migrate_database(database)
"""


def _killed(where: str, path: Path) -> None:
    done = subprocess.run([sys.executable, "-c", _KILLED, where, str(path)], capture_output=True, text=True, encoding="utf-8", cwd=ROOT,
                          env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=600)
    assert done.returncode == 9, done.stderr


@pytest.mark.parametrize("where", ["half a copy", "before its name"])
def test_killed_while_the_copy_is_written_the_next_upgrade_goes_on(db, upgrade, tmp_path, where) -> None:
    """The database is whole then, so no copy may be offered in its place."""
    before = db.read_bytes()
    _killed(where, db)
    left = {path.name for path in tmp_path.iterdir()} - {"m.sqlite", "m.sqlite.migrate.lock"}
    assert db.read_bytes() == before and len(left) == 1 and "m.sqlite.premigration.bak" not in left
    told = upgrade(db)
    assert read_db_version_ro(db) == FLEXTOOL_DB_VERSION and "premigration" not in told
    assert not {path.name for path in tmp_path.iterdir()} - {"m.sqlite", "m.sqlite.migrate.lock"}


def test_killed_in_a_step_the_copy_is_the_original_and_is_offered(db, upgrade, tmp_path) -> None:
    before = db.read_bytes()
    _killed("in a step", db)
    backup = mb.backup_path(db)
    assert backup.read_bytes() == before
    told = upgrade(db)
    assert backup.read_bytes() == before
    assert f"{db} was not migrated: the pre-migration copy {backup.name}" in told
    assert "delete m.sqlite and, if they are there, m.sqlite-journal and m.sqlite-wal, and rename m.sqlite.premigration.bak to m.sqlite" in told


@pytest.mark.parametrize("size", [0, 50, 200_000])
def test_a_cut_off_copy_of_an_older_flextool_is_not_offered(db, tmp_path, size) -> None:
    """FlexTool 4.9.0 and before wrote the copy under its final name."""
    backup = mb.backup_path(db)
    backup.write_bytes(db.read_bytes()[:size])
    before = _files(tmp_path)
    told = window(db)
    assert _files(tmp_path) == before
    assert "it is cut off" in told and f"Delete {backup.name}, not the database" in told and "rename" not in told


def test_only_the_cut_off_copies_of_this_database_are_deleted(db, tmp_path) -> None:
    others = [f"{name}.premigration.bak.12-34.abcd.tmp" for name in ("a.m.sqlite", "m.sqlite2")] + ["m.sqlite.premigration.bak.old", "m.sqlite.tmp"]
    for name in [*others, "m.sqlite.premigration.bak.12-34.abcd.tmp"]:
        (tmp_path / name).write_bytes(b"left")
    migrate_database(str(db))
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted([*others, "m.sqlite"])


def test_the_copy_is_on_the_disk_before_it_gets_its_name(db, monkeypatch) -> None:
    seen: list[str] = []
    flush, place = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda handle: seen.append("flushed") or flush(handle))
    monkeypatch.setattr(os, "replace", lambda source, target: seen.append(Path(target).name) or place(source, target))
    with other_programs.OtherPrograms(db) as others:
        mb.make_backup(db, others)
    assert seen[:2] == ["flushed", "m.sqlite.premigration.bak"]


def test_the_advice_to_recover_by_hand_names_what_sqlite_left(tmp_path) -> None:
    """A journal left beside the database would be written into the copy that takes its place."""
    path = tmp_path / "m.sqlite"
    for text in (mb.recovery_text(path, mb.backup_path(path)), str(mb.kept_copy_error(path, mb.backup_path(path)))):
        assert "delete m.sqlite and, if they are there, m.sqlite-journal and m.sqlite-wal, and rename" in text


# ── another program ──────────────────────────────────────────────────────────────────────────────────────────────

_OTHER = """
import os, sqlite3, sys
connection = sqlite3.connect(sys.argv[1], isolation_level=None, timeout=60)
for order in sys.stdin:
    if order.startswith("vanish"):
        os._exit(0)
    print(connection.execute(order).fetchall(), flush=True)
connection.close()
"""
SAVE = "INSERT INTO alternative (name) VALUES ('of_the_other')"


@pytest.fixture
def other_program() -> Iterator[Callable[[Path], Callable[[str], str]]]:
    """Start another program on a path; it runs each statement that it is told, and answers when that is done."""
    started: list[subprocess.Popen] = []

    def start(path: Path) -> Callable[[str], str]:
        program = subprocess.Popen([sys.executable, "-c", _OTHER, str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                   encoding="utf-8")
        started.append(program)

        def tell(statement: str) -> str:
            program.stdin.write(statement + "\n")
            program.stdin.flush()
            return program.stdout.readline() or str(program.wait())

        return tell

    yield start
    for program in started:
        program.communicate()


def _assert_kept_apart(path: Path, before: bytes, told: str) -> None:
    """Nobody's file was pulled away: the change of the other program is there, and the copy from before the upgrade too."""
    backup = mb.backup_path(path)
    assert "of_the_other" in _alternatives(path)
    assert backup.read_bytes() == before
    assert "another program" in told and f"{path} is half migrated" in told and f"{backup} is the whole database from before" in told
    assert "restored to its" not in told


@pytest.mark.parametrize("wal", [False, True], ids=["journal", "wal"])
def test_what_another_program_saves_in_a_step_is_kept(db, upgrade, other_program, monkeypatch, wal) -> None:
    if wal:
        _use_wal(db)
    before = db.read_bytes()
    patch_migration(monkeypatch, LAST_STEP, fails_after_a_commit(RuntimeError("step failed"), lambda: other_program(db)(SAVE)))
    _assert_kept_apart(db, before, upgrade(db))


def test_what_another_program_saves_before_the_first_step_is_kept(db, upgrade, other_program, monkeypatch) -> None:
    """Between the copy and the first connection that writes."""
    before, repair = db.read_bytes(), list_default_repair.repair_list_defaults
    monkeypatch.setattr(list_default_repair, "repair_list_defaults", lambda path: (other_program(path)(SAVE), repair(path)))
    patch_migration(monkeypatch, LAST_STEP, fails_after_a_commit(RuntimeError("step failed")))
    _assert_kept_apart(db, before, upgrade(db))


def test_what_another_program_saves_after_the_last_step_is_kept(db, other_program) -> None:
    """Between the last connection that wrote and the restore; and the upgrade's own commits before it do not count."""
    before = db.read_bytes()
    with other_programs.OtherPrograms(db) as others:
        backup = mb.make_backup(db, others)
        with closing(sqlite3.connect(db)) as own, other_programs.own_connection(own):
            own.execute("INSERT INTO alternative (name) VALUES ('half_migrated')")
            own.commit()
        other_program(db)(SAVE)
        with pytest.raises(mb.OtherProgramError) as raised:
            mb.restore_from_backup(db, backup, others)
    _assert_kept_apart(db, before, str(raised.value))


def test_cancel_in_the_window_keeps_what_another_program_saved(db, old_databases, other_program) -> None:
    shutil.copy2(old_databases[84], db)
    before = db.read_bytes()
    asked: list[object] = []

    def cancel() -> bool:
        asked.append(other_program(db)(SAVE) if len(asked) == 2 else None)
        return len(asked) > 2

    upgraded, failed, messages = check_and_upgrade_database(db, cancel_check=cancel)
    assert (upgraded, failed) == (False, True) and "migration cancelled" in messages[-1]
    _assert_kept_apart(db, before, messages[-1])


@pytest.mark.parametrize("wal", [False, True], ids=["journal", "wal"])
def test_the_file_is_not_pulled_away_from_a_program_that_is_writing(db, upgrade, other_program, no_wait, monkeypatch, wal) -> None:
    """It has its change open when the step fails, and saves it afterwards."""
    if wal:
        _use_wal(db)
    before, tell = db.read_bytes(), []

    def begins(_db) -> None:
        tell.append(other_program(db))
        tell[0]("BEGIN IMMEDIATE")
        tell[0](SAVE)
        raise RuntimeError("step failed")

    patch_migration(monkeypatch, LAST_STEP, begins)
    told = upgrade(db)
    assert tell[0]("COMMIT") == "[]\n"
    _assert_kept_apart(db, before, told)


@pytest.mark.parametrize("error", [RuntimeError("step failed"), KeyboardInterrupt()])
def test_ctrl_c_says_what_the_two_files_are_too(db, other_program, monkeypatch, capsys, error) -> None:
    before = db.read_bytes()
    patch_migration(monkeypatch, LAST_STEP, fails_after_a_commit(error, lambda: other_program(db)(SAVE)))
    told = ""
    try:
        told = "\n".join(check_and_upgrade_database(db)[2])
    except KeyboardInterrupt:
        pass
    _assert_kept_apart(db, before, told + capsys.readouterr().out)


def test_a_program_that_only_has_the_file_open_does_not_stop_the_restore(db, upgrade, other_program, tmp_path, monkeypatch) -> None:
    before = _files(tmp_path)
    tell = other_program(db)
    tell("SELECT count(*) FROM alternative")
    patch_migration(monkeypatch, LAST_STEP, fails_after_a_commit(RuntimeError("step failed")))
    assert "restored to its" in upgrade(db)
    assert _files(tmp_path) == before


@pytest.mark.parametrize("kind", ["wal", "old Spine schema", "from 84"])
def test_the_upgrade_does_not_take_itself_for_another_program(db, old_databases, upgrade, tmp_path, monkeypatch, kind) -> None:
    """Its connections: the repair of the list defaults, the upgrade of the Spine schema, the steps with a commit each."""
    if kind == "from 84":
        shutil.copy2(old_databases[84], db)
    elif kind == "wal":
        _use_wal(db)
    else:
        _downgrade_spinedb_schema(db)
    before = _files(tmp_path)
    patch_migration(monkeypatch, LAST_STEP, fails_after_a_commit(RuntimeError("step failed")))
    told = upgrade(db)
    assert "restored to its" in told and "another program" not in told
    assert _files(tmp_path) == before


def test_a_commit_of_the_upgrade_that_was_cut_off_does_not_stop_the_restore(db, upgrade, tmp_path, monkeypatch) -> None:
    """Of a full disk, for example.  There is no sure sign then whether another program saved, and the message says so."""
    before = _files(tmp_path)

    def cut_off(_db) -> None:
        leave_unfinished_commit(db)
        raise RuntimeError("step failed")

    patch_migration(monkeypatch, LAST_STEP, cut_off)
    told = upgrade(db)
    assert "restored to its" in told and "If another program saved changes in it meanwhile, they are not in it" in told
    assert _files(tmp_path) == before


# ── changes that are not in the file yet ─────────────────────────────────────────────────────────────────────────

def _copy_to(path: Path) -> None:
    cmd_migrate_database.main([str(path), "--copy-to", str(path.with_name("new.sqlite"))])


def _saved_in_wal(path: Path, other_program) -> Callable[[str], str]:
    """Another program that has the database *path* open, in which its change is in ``-wal`` only."""
    _use_wal(path)
    tell = other_program(path)
    tell(SAVE)
    assert path.with_name("m.sqlite-wal").stat().st_size > 0
    return tell


def _without_index(folder: Path) -> dict[str, bytes]:
    """Without SQLite's index of the ``-wal``, which changes when one reads (and cannot be read on Windows)."""
    return {path.name: path.read_bytes() for path in folder.iterdir() if not path.name.endswith("-shm")}


def _assert_refused_for_wal(told: str) -> None:
    assert "m.sqlite was not migrated: " in told and "m.sqlite-wal" in told and "Close the program that has the database open" in told


def test_a_database_with_changes_beside_it_is_refused(db, upgrade, other_program, no_wait, tmp_path) -> None:
    tell = _saved_in_wal(db, other_program)
    before = _without_index(tmp_path)
    _assert_refused_for_wal(upgrade(db))
    assert _without_index(tmp_path) == before
    tell("vanish")


@pytest.mark.parametrize("by_link", [False, True])
def test_a_copy_of_a_database_with_changes_beside_it_is_refused(db, other_program, no_wait, tmp_path, capsys, by_link) -> None:
    tell, asked = _saved_in_wal(db, other_program), db
    if by_link:
        asked = tmp_path / "link.sqlite"
        try:
            asked.symlink_to(db)
        except OSError:
            pytest.skip("this system lets the user make no symbolic links")
    before = _without_index(tmp_path)
    _copy_to(asked)
    _assert_refused_for_wal(capsys.readouterr().err)
    assert _without_index(tmp_path) == before
    tell("vanish")


def test_changes_that_a_program_left_beside_the_database_are_in_the_copy(db, upgrade, other_program, tmp_path, monkeypatch) -> None:
    """Nobody has the database open any more: SQLite takes them in."""
    _saved_in_wal(db, other_program)("vanish")
    patch_migration(monkeypatch, LAST_STEP, fails_after_a_commit(RuntimeError("step failed")))
    assert "restored to its" in upgrade(db)
    assert [path.name for path in tmp_path.iterdir()] == ["m.sqlite"]
    assert "of_the_other" in _alternatives(db) and "half_migrated" not in _alternatives(db)


def test_changes_that_a_program_left_beside_the_database_are_in_the_migrated_copy(db, other_program, capsys) -> None:
    _saved_in_wal(db, other_program)("vanish")
    _copy_to(db)
    assert "Migrated copy written" in capsys.readouterr().out
    assert "of_the_other" in _alternatives(db.with_name("new.sqlite"))


# ── the file itself ──────────────────────────────────────────────────────────────────────────────────────────────

def test_the_other_names_of_the_file_are_put_back_too(db, upgrade, tmp_path, monkeypatch) -> None:
    try:
        os.link(db, tmp_path / "other_name.sqlite")
    except OSError:
        pytest.skip("this file system has no hard links")
    before = _files(tmp_path)
    patch_migration(monkeypatch, LAST_STEP, fails_after_a_commit(RuntimeError("step failed")))
    assert "restored to its" in upgrade(db)
    assert _files(tmp_path) == before and os.path.samefile(db, tmp_path / "other_name.sqlite")


def test_the_group_of_the_file_is_put_back(db, upgrade, monkeypatch) -> None:
    other_group = next((group for group in getattr(os, "getgroups", list)() if group != db.stat().st_gid), None)
    if other_group is None:
        pytest.skip("this user has one group")
    os.chown(db, -1, other_group)
    patch_migration(monkeypatch, LAST_STEP, fails_after_a_commit(RuntimeError("step failed")))
    assert "restored to its" in upgrade(db)
    assert db.stat().st_gid == other_group


def test_an_owner_that_cannot_be_put_back_is_no_error(db, tmp_path, monkeypatch) -> None:
    def refused(*_args) -> None:
        raise PermissionError(1, "Operation not permitted")

    before, mode = _files(tmp_path), db.stat()
    monkeypatch.setattr(os, "chown", refused, raising=False)
    monkeypatch.setattr(atomic, "_owner", lambda _path: (mode.st_uid + 1, mode.st_gid + 1))
    patch_migration(monkeypatch, LAST_STEP, fails_after_a_commit(RuntimeError("step failed")))
    with pytest.raises(RuntimeError, match="step failed"):
        migrate_database(str(db))
    assert _files(tmp_path) == before


def test_a_copy_of_a_read_only_database_is_migrated(db, capsys) -> None:
    db.chmod(0o444)
    before = db.read_bytes()
    _copy_to(db)
    assert "Migrated copy written" in capsys.readouterr().out
    assert read_db_version_ro(db.with_name("new.sqlite")) == FLEXTOOL_DB_VERSION and db.read_bytes() == before
    db.chmod(0o644)


def test_a_run_leaves_a_read_only_file_without_a_version_to_the_engine(tmp_path, capsys) -> None:
    path = tmp_path / "m.sqlite"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE something (x)")
    path.chmod(0o444)
    assert migrate_or_report(str(path)) == 0
    assert "Could not read the FlexTool version" in capsys.readouterr().out
    path.chmod(0o644)


# ── Windows, where a file that a program has open can be neither renamed over nor deleted ────────────────────────

def test_a_journal_that_is_open_for_a_moment_is_deleted_on_windows(db, tmp_path, monkeypatch) -> None:
    before, journal = _files(tmp_path), db.with_name("m.sqlite-journal")
    unlink, refused = Path.unlink, []

    def open_once(self, missing_ok=False):
        if self == journal and not refused:
            refused.append(self)
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(atomic, "_WINDOWS", True)
    monkeypatch.setattr(mb, "_WINDOWS", True)
    with other_programs.OtherPrograms(db) as others:
        backup = mb.make_backup(db, others)
        db.write_bytes(b"half migrated")
        journal.write_bytes(b"of the half migrated file")
        monkeypatch.setattr(Path, "unlink", open_once)
        assert mb.restore_from_backup(db, backup, others)
    assert refused and _files(tmp_path) == before


@pytest.mark.parametrize("saves", [False, True])
def test_the_copy_is_not_written_over_what_was_saved_while_windows_refused_the_rename(db, other_program, tmp_path, monkeypatch, saves) -> None:
    before, tell = _files(tmp_path), other_program(db)
    with other_programs.OtherPrograms(db) as others:
        backup = mb.make_backup(db, others)

        def refused(_source, _target) -> None:
            if saves:
                tell(SAVE)
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")

        monkeypatch.setattr(mb, "_WINDOWS", True)
        monkeypatch.setattr(os, "replace", refused)
        if saves:
            with pytest.raises(mb.OtherProgramError) as raised:
                mb.restore_from_backup(db, backup, others)
            _assert_kept_apart(db, before["m.sqlite"], str(raised.value))
        else:
            assert mb.restore_from_backup(db, backup, others)
            assert _files(tmp_path) == before
