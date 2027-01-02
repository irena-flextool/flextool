"""What the copy from before an upgrade, and putting it back, must not lose: the original when the program is killed while it makes the copy,
what another program saves meanwhile, the other names of the file and its group.

Expected by hand.  An upgrade that does not complete, with no other program, leaves the folder with the names and the bytes that it
had.  When another program saved, its change (an alternative ``of_the_other``) is in the database, ``<db>.premigration.bak`` has the
bytes from before, and the message names both; when the upgrade itself has saved nothing, the database stays as it is, without a copy.
The kills are of a child process that ends itself at the named place, and the other program is a child process with its own ``sqlite3``
connection that does one thing each time it is told to: nothing depends on the time."""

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
import sqlalchemy

import flextool._atomic_write as atomic
from flextool.cli import cmd_migrate_database
from flextool.gui import db_version_check
from flextool.gui.db_version_check import check_and_upgrade_database
from flextool.input_data import _request
from flextool.update_flextool import FLEXTOOL_DB_VERSION, list_default_repair, other_programs
from flextool.update_flextool import migration_backup as mb
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.frozen import read_db_version_ro
from flextool.update_flextool.left_journal import is_busy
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
    assert db.read_bytes() == before and left == {"m.sqlite.premigration.tmp"}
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
    assert "move m.sqlite and, if they are there, m.sqlite-journal and m.sqlite-wal to another folder, and rename m.sqlite.premigration.bak to m.sqlite" in told


@pytest.mark.parametrize("full_length", [False, True])
@pytest.mark.parametrize("size", [0, 50, 200_000])
def test_a_cut_off_copy_of_an_older_flextool_is_not_offered(db, tmp_path, size, full_length) -> None:
    """FlexTool 4.9.0 and before wrote the copy under its final name.  Windows can give a file its full length before its contents."""
    backup, whole = mb.backup_path(db), db.read_bytes()
    backup.write_bytes(whole[:size].ljust(len(whole) if full_length else 0, b"\0"))
    before = _files(tmp_path)
    told = window(db)
    assert _files(tmp_path) == before
    assert "it is cut off" in told and f"Delete {backup.name}, not the database" in told and "rename" not in told


def test_a_whole_copy_that_ends_in_an_empty_page_is_the_original(db, tmp_path) -> None:
    """SQLite can fill the pages of a table that was deleted with zeros."""
    with closing(sqlite3.connect(db)) as connection:
        connection.execute("PRAGMA secure_delete=ON")
        connection.execute("CREATE TABLE filler AS SELECT hex(zeroblob(50000)) AS x")
        connection.execute("DROP TABLE filler")
    assert not db.read_bytes()[-512:].strip(b"\0")
    shutil.copy2(db, mb.backup_path(db))
    before = _files(tmp_path)
    told = window(db)
    assert "the copy is the original" in told and "cut off" not in told and _files(tmp_path) == before


@pytest.mark.parametrize("fails", [False, True])
def test_a_name_as_long_as_the_copy_allows_is_upgraded(upgrade, old_databases, tmp_path, monkeypatch, fails) -> None:
    """Nothing beside the database has a longer name than ``<db>.premigration.bak``: a system takes 255 characters in a name, and Windows
    often 259 in the whole path."""
    length = 255 if os.name != "nt" else min(255, 259 - len(str(tmp_path)) - 1)
    db = tmp_path / ("m".ljust(length - len(".sqlite.premigration.bak"), "m") + ".sqlite")
    shutil.copy2(old_databases[OLD], db)
    before = _files(tmp_path)
    if fails:
        patch_migration(monkeypatch, LAST_STEP, fails_after_a_commit(RuntimeError("step failed")))
    told = upgrade(db)
    if fails:
        assert "restored to its" in told and _files(tmp_path) == before
    else:
        assert read_db_version_ro(db) == FLEXTOOL_DB_VERSION and [path.name for path in tmp_path.iterdir()] == [db.name]


def test_a_folder_under_the_name_of_the_unfinished_copy_is_named_and_nothing_is_made(db, upgrade, tmp_path) -> None:
    """The copy would get into that folder, and the folder the name of the copy."""
    folder, before = tmp_path / "m.sqlite.premigration.tmp", db.read_bytes()
    folder.mkdir()
    (folder / "mine.txt").write_text("mine", encoding="utf-8")
    told = upgrade(db)
    assert f"{db} was not migrated" in told and f"{folder} is in the way" in told and "The database is unchanged" in told
    assert {path.name for path in tmp_path.iterdir()} - {"m.sqlite.migrate.lock"} == {"m.sqlite", folder.name}
    assert db.read_bytes() == before and [path.name for path in folder.iterdir()] == ["mine.txt"]


def test_only_the_cut_off_copies_of_this_database_are_deleted(db, tmp_path) -> None:
    others = ["a.m.sqlite.premigration.tmp", "m.sqlite2.premigration.tmp", "m.sqlite.premigration.bak.old", "m.sqlite.tmp"]
    for name in [*others, "m.sqlite.premigration.tmp"]:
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
        assert "move m.sqlite and, if they are there, m.sqlite-journal and m.sqlite-wal to another folder, and rename" in text
        assert "delete m.sqlite " not in text


def test_the_advice_to_recover_by_hand_keeps_the_other_names_of_the_file(db, tmp_path) -> None:
    """To move the one name away and rename the copy would leave the other name on the half migrated contents."""
    backup = Path(shutil.copy2(db, mb.backup_path(db)))
    _hard_link(db, tmp_path / "other_name.sqlite")
    for text in (mb.recovery_text(db, backup), str(mb.kept_copy_error(db, backup)), mb._kept_apart(db, backup, other_programs.State.SAVED)):
        assert "has 2 names (hard links)" in text and "move there too, if they are there, m.sqlite-journal and m.sqlite-wal" in text
        assert f"copy the contents of {backup} into {db}" in text and "rename" not in text and "delete m.sqlite " not in text


# ── another program ──────────────────────────────────────────────────────────────────────────────────────────────

_OTHER = """
import os, sqlite3, sys
connection = sqlite3.connect(sys.argv[1], isolation_level=None, timeout=60)
print("open", flush=True)
for order in sys.stdin:
    if order.startswith("vanish"):
        os._exit(0)
    print(connection.execute(order).fetchall(), flush=True)
connection.close()
"""
SAVE = "INSERT INTO alternative (name) VALUES ('of_the_other')"
LARGE = "CREATE TABLE large AS WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 2000) SELECT i, hex(zeroblob(500)) AS x FROM n"


@pytest.fixture
def other_program() -> Iterator[Callable[[Path], Callable[[str], str]]]:
    """Start another program on a path, and come back when it has the file open, which Windows then does not replace; it runs each
    statement that it is told, and answers when that is done."""
    started: list[subprocess.Popen] = []

    def start(path: Path) -> Callable[[str], str]:
        program = subprocess.Popen([sys.executable, "-c", _OTHER, str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                   encoding="utf-8")
        started.append(program)
        assert program.stdout.readline() == "open\n"

        def tell(statement: str, wait: bool = True) -> str:
            program.stdin.write(statement + "\n")
            program.stdin.flush()
            return (program.stdout.readline() or str(program.wait())) if wait else ""

        return tell

    yield start
    for program in started:
        program.communicate()


def _tell_at(connection: sqlite3.Connection, words: str, tell: Callable[..., str], statement: str) -> None:
    """When *connection* begins a statement with *words* for the first time, the other program gets *statement*; nobody waits for it."""
    orders = [statement]
    connection.set_trace_callback(lambda sql: tell(orders.pop(), wait=False) if words in sql and orders else None)


def _assert_not_touched(path: Path, told: str) -> None:
    """The upgrade has saved nothing: the database is the one from before, and what another program saved is in it."""
    assert sorted(file.name for file in path.parent.iterdir()) == [path.name]
    assert "the database was not upgraded" in told and "half migrated" not in told and "restored" not in told


def _assert_kept_apart(path: Path, before: bytes, told: str) -> None:
    """Nobody's file was pulled away: the change of the other program is there, and the copy from before the upgrade too."""
    backup = mb.backup_path(path)
    assert "of_the_other" in _alternatives(path)
    assert backup.read_bytes() == before
    assert "another program" in told and f"{path} is half migrated" in told and f"{backup} is the whole database from before" in told
    assert "restored to its" not in told


@pytest.mark.parametrize("mode", ["DELETE", "PERSIST", "WAL"])
def test_what_another_program_saves_in_a_step_is_kept(db, upgrade, other_program, monkeypatch, mode) -> None:
    """After a commit of the step.  With ``PERSIST`` the journal of a commit that is done stays, emptied."""
    if mode == "WAL":
        _use_wal(db)
    before = db.read_bytes()

    def saves() -> None:
        tell = other_program(db)
        tell(f"PRAGMA journal_mode={mode}")
        tell(SAVE)

    patch_migration(monkeypatch, LAST_STEP, _commits_then(saves))
    _assert_kept_apart(db, before, upgrade(db))


@pytest.mark.parametrize("wal", [False, True], ids=["journal", "wal"])
def test_a_save_that_ends_while_the_restore_waits_for_it_is_kept(db, upgrade, other_program, monkeypatch, wal) -> None:
    """The other program has its journal when the step fails, and gets the order to commit when the restore asks for the lock."""
    if wal:
        _use_wal(db)
    before, tell, connect = db.read_bytes(), other_program(db), other_programs.OtherPrograms._connect

    def connected(self) -> None:
        connect(self)
        _tell_at(self._watching, "BEGIN IMMEDIATE", tell, "COMMIT")

    def begins() -> None:
        tell("BEGIN IMMEDIATE")
        tell(SAVE)

    monkeypatch.setattr(other_programs.OtherPrograms, "_connect", connected)
    patch_migration(monkeypatch, LAST_STEP, _commits_then(begins))
    _assert_kept_apart(db, before, upgrade(db))


def test_a_save_that_ends_while_the_end_of_a_step_waits_for_it_is_kept(db, other_program) -> None:
    """A large one, which is in the file in part already, so that nobody can read there until it is done."""
    before, tell = db.read_bytes(), other_program(db)
    with other_programs.OtherPrograms(db) as others:
        backup = mb.make_backup(db, others)
        with closing(sqlite3.connect(db)) as own, other_programs.own_connection(own):
            own.execute("INSERT INTO alternative (name) VALUES ('half_migrated')")
            own.commit()
            for statement in ("PRAGMA cache_size=5", "BEGIN IMMEDIATE", SAVE, LARGE):
                tell(statement)
            assert db.with_name("m.sqlite-journal").read_bytes()[:4] == b"\xd9\xd5\x05\xf9"      # (one that counts)
            _tell_at(own, "data_version", tell, "COMMIT")
        with pytest.raises(mb.OtherProgramError) as raised:
            mb.restore_from_backup(db, backup, others)
    _assert_kept_apart(db, before, str(raised.value))


def test_a_save_before_a_commit_that_was_cut_off_is_kept(db, other_program) -> None:
    """Between the steps another program saves, and a program is killed in a commit: the journal of the one hides not the save of the other."""
    before = db.read_bytes()
    with other_programs.OtherPrograms(db) as others:
        backup = mb.make_backup(db, others)
        _save_half(db)
        other_program(db)(SAVE)
        leave_unfinished_commit(db)
        with pytest.raises(mb.OtherProgramError) as raised:
            mb.restore_from_backup(db, backup, others)
    _assert_kept_apart(db, before, str(raised.value))


# ── the upgrade has saved nothing ────────────────────────────────────────────────────────────────────────────────

def _cancelled(path: Path, meanwhile: Callable[[], object] = lambda: None) -> str:
    """Of the window's upgrade, before its first step."""
    upgraded, failed, messages = check_and_upgrade_database(path, cancel_check=lambda: meanwhile() or True)
    assert (upgraded, failed) == (False, False) and "migration cancelled" in messages[-1]
    return messages[-1]


def test_cancel_before_the_first_save_leaves_the_file(db) -> None:
    before = db.read_bytes()
    told = _cancelled(db)
    _assert_not_touched(db, told)
    assert db.read_bytes() == before and "another program" not in told


def test_cancel_before_the_first_save_leaves_what_another_program_saved(db, other_program) -> None:
    told = _cancelled(db, lambda: other_program(db)(SAVE) and None)
    _assert_not_touched(db, told)
    assert "another program saved" in told and "of_the_other" in _alternatives(db) and read_db_version_ro(db) == OLD


def test_a_step_that_fails_before_the_first_save_leaves_what_another_program_saved(db, upgrade, other_program, monkeypatch) -> None:
    def step(spine) -> None:
        other_program(db)(SAVE)
        spine.add_item("alternative", name="half_migrated")
        raise RuntimeError("step failed")

    patch_migration(monkeypatch, LAST_STEP, step)
    _assert_not_touched(db, upgrade(db))
    assert {"of_the_other"} == _alternatives(db) & {"of_the_other", "half_migrated"} and read_db_version_ro(db) == OLD


def test_an_upgrade_that_only_waited_for_another_program_leaves_the_file(db, other_program, monkeypatch) -> None:
    """That program began after the copy, and the window gives up."""
    tell, copy = other_program(db), db_version_check.make_backup

    def copied(path, others) -> Path:
        backup = copy(path, others)
        tell("BEGIN IMMEDIATE")
        tell(SAVE)
        return backup

    monkeypatch.setattr(db_version_check, "make_backup", copied)
    monkeypatch.setattr(_request, "LONGEST_WAIT", 0.05)
    told = window(db)
    assert tell("COMMIT") == "[]\n"
    _assert_not_touched(db, told)
    assert "of_the_other" in _alternatives(db)


@pytest.mark.parametrize("own_work, state", [("rolled back", "UNTOUCHED"), ("committed", "SAVED"), ("a table", "SAVED")])
def test_what_the_upgrade_saved_is_told_from_what_it_only_began(db, other_program, own_work, state) -> None:
    """While its connection is open, another program saves too."""
    with other_programs.OtherPrograms(db) as others:
        mb.make_backup(db, others)
        engine = sqlalchemy.create_engine(f"sqlite:///{db}")
        with engine.connect() as connection:
            other_program(db)(SAVE)
            connection.execute(sqlalchemy.text("CREATE TABLE half (x)" if own_work == "a table" else
                                               "INSERT INTO alternative (name) VALUES ('half_migrated')"))
            if own_work != "rolled back":
                connection.commit()
        engine.dispose()
        others.finish()
        assert others.state is other_programs.State[state] and others.saved


# ── another program keeps the file locked for longer than the wait ───────────────────────────────────────────────

def _assert_may_be(path: Path, before: bytes, told: str) -> None:
    """Nobody can tell whether the upgrade has saved: the text says so, and its advice loses neither file."""
    assert mb.backup_path(path).read_bytes() == before
    assert f"{path} may be half migrated" in told and f"{mb.backup_path(path)} is the whole database from before" in told
    assert "is half migrated" not in told and "delete" not in told.lower() and "was not upgraded" not in told and "restored to its" not in told


@pytest.mark.parametrize("own_work", [False, True], ids=["nothing of ours", "ours"])
def test_a_file_that_is_locked_at_the_end_is_not_called_half_migrated(db, upgrade, other_program, no_wait, monkeypatch, own_work) -> None:
    """A big save lets nobody read meanwhile, so the numbers of the upgrade's connection cannot be seen when it ends."""
    before, tell = db.read_bytes(), other_program(db)

    def locks() -> None:
        tell("BEGIN EXCLUSIVE")
        tell(SAVE)

    def step(_db) -> None:
        locks()
        raise RuntimeError("step failed")

    patch_migration(monkeypatch, LAST_STEP, _commits_then(locks) if own_work else step)
    told = upgrade(db)
    assert tell("COMMIT") == "[]\n"
    _assert_may_be(db, before, told)
    assert "of_the_other" in _alternatives(db) and ("half_migrated" in _alternatives(db)) == own_work


def test_the_advice_for_a_locked_file_keeps_its_other_names(db, tmp_path) -> None:
    backup = Path(shutil.copy2(db, mb.backup_path(db)))
    _hard_link(db, tmp_path / "other_name.sqlite")
    told = mb._kept_apart(db, backup, other_programs.State.UNCLEAR)
    _assert_may_be(db, db.read_bytes(), told)
    assert "has 2 names (hard links)" in told and f"copy the contents of {backup} into {db}" in told and "rename" not in told


@pytest.mark.parametrize("ends, state", [("ROLLBACK", "UNTOUCHED"), ("COMMIT", "UNCLEAR")])
def test_a_file_that_was_locked_for_a_while_is_looked_at_again(db, other_program, no_wait, ends, state) -> None:
    """When nobody has saved since the copy, the upgrade has not either.  When somebody has, it is not known who."""
    tell = other_program(db)
    with other_programs.OtherPrograms(db) as others:
        mb.make_backup(db, others)
        with closing(sqlite3.connect(db)) as own, other_programs.own_connection(own):
            tell("BEGIN EXCLUSIVE")
            tell(SAVE)
        tell(ends)
        others.finish()
        assert others.state is other_programs.State[state]


def test_a_file_that_was_locked_in_vain_is_restored_after_a_later_step(db, other_program, no_wait) -> None:
    """Nobody has saved when the next connection begins, so what comes then is the upgrade's own."""
    before, tell = db.read_bytes(), other_program(db)
    with other_programs.OtherPrograms(db) as others:
        backup = mb.make_backup(db, others)
        with closing(sqlite3.connect(db)) as own, other_programs.own_connection(own):
            tell("BEGIN EXCLUSIVE")
        tell("ROLLBACK")
        _save_half(db)
        assert mb.restore_from_backup(db, backup, others)
        assert others.found is other_programs.State.OURS and db.read_bytes() == before


def test_a_file_that_was_locked_when_a_connection_began_is_not_called_untouched(db, other_program, no_wait) -> None:
    """The numbers from the start of that connection are not known, and then it saves."""
    tell = other_program(db)
    with other_programs.OtherPrograms(db) as others:
        mb.make_backup(db, others)
        tell("BEGIN EXCLUSIVE")
        with closing(sqlite3.connect(db, timeout=0.05)) as own, other_programs.own_connection(own):
            tell("ROLLBACK")
            with closing(sqlite3.connect(db)) as second, other_programs.own_connection(second):
                second.execute("SELECT count(*) FROM alternative").fetchall()
            own.execute("INSERT INTO alternative (name) VALUES ('half_migrated')")
            own.commit()
        others.finish()
        assert others.state is other_programs.State.UNCLEAR


# ── interrupted while the state is noted ─────────────────────────────────────────────────────────────────────────

class _InterruptedAt:
    """Ctrl+C at the line number *at* of those of *modules* that run in the body, counted from 0; none when fewer run."""

    def __init__(self, at: int, *modules) -> None:
        self.at, self.count, self.where = at, 0, ""
        self._files = {module.__file__ for module in modules}

    def _trace(self, frame, event, _arg):
        if frame.f_code.co_filename not in self._files:
            return None
        if event == "line":
            self.count += 1
            if self.count == self.at + 1:
                self.where = f"{frame.f_code.co_name}:{frame.f_lineno}"
                raise KeyboardInterrupt
        return self._trace

    def __enter__(self) -> _InterruptedAt:
        self._outer = sys.gettrace()
        sys.settrace(self._trace)
        return self

    def __exit__(self, *_exc) -> None:
        sys.settrace(self._outer)


def _by_the_engine(path: Path, meanwhile: Callable[[], object]) -> None:
    engine = sqlalchemy.create_engine(f"sqlite:///{path}", poolclass=sqlalchemy.pool.NullPool)
    with engine.connect() as connection:
        connection.execute(sqlalchemy.text("INSERT INTO alternative (name) VALUES ('half_migrated')"))
        connection.commit()
        meanwhile()


def _by_sqlite(path: Path, meanwhile: Callable[[], object]) -> None:
    with closing(sqlite3.connect(path)) as own, other_programs.own_connection(own):
        own.execute("INSERT INTO alternative (name) VALUES ('half_migrated')")
        own.commit()
        meanwhile()


@pytest.mark.parametrize("other", [False, True], ids=["alone", "another saves"])
@pytest.mark.parametrize("work", [_by_the_engine, _by_sqlite])
def test_ctrl_c_at_any_line_of_the_watch_loses_neither_file(db, other_program, tmp_path, capsys, work, other) -> None:
    """Of the steps and of the restore after them.  By hand: while the database is not the one from before, the copy is there and whole;
    what the other program saved is in the database; and nobody calls a changed database not upgraded."""
    before, tell = db.read_bytes(), other_program(db)
    at = 0
    while True:
        db.write_bytes(before)
        mb.backup_path(db).unlink(missing_ok=True)
        saved = []
        try:
            with mb.restored_on_failure(db), _InterruptedAt(at, other_programs) as interrupt:
                work(db, (lambda: saved.append(tell(SAVE))) if other else lambda: None)
                raise RuntimeError("step failed")
        except (KeyboardInterrupt, RuntimeError):
            pass
        _assert_neither_lost(db, before, bool(saved), capsys.readouterr().out, interrupt.where)
        if not interrupt.where:
            break
        at += 1
    assert at > 30


@pytest.mark.parametrize("names", [1, 2])
@pytest.mark.parametrize("other", [False, True], ids=["alone", "another saves"])
def test_a_second_ctrl_c_at_any_line_of_the_restore_loses_neither_file(db, other_program, tmp_path, capsys, other, names) -> None:
    if names == 2:
        _hard_link(db, tmp_path / "other_name.sqlite")
    before, tell = db.read_bytes(), other_program(db)
    at = 0
    while True:
        db.write_bytes(before)
        mb.backup_path(db).unlink(missing_ok=True)
        interrupt = _InterruptedAt(at, other_programs, mb)
        try:
            with other_programs.OtherPrograms(db) as others:
                backup = mb.make_backup(db, others)
                _save_half(db)
                if other:
                    tell(SAVE)
                with interrupt:
                    mb.restore_from_backup(db, backup, others)
        except (KeyboardInterrupt, mb.OtherProgramError):
            pass
        _assert_neither_lost(db, before, other, capsys.readouterr().out, interrupt.where)
        if not interrupt.where:
            break
        at += 1
    assert at > 30


def _assert_neither_lost(path: Path, before: bytes, other_saved: bool, told: str, where: str) -> None:
    if path.read_bytes() != before:
        assert mb.backup_path(path).exists() and mb.backup_path(path).read_bytes() == before, where
        assert "was not upgraded" not in told, where
    if other_saved:
        assert "of_the_other" in _alternatives(path), where


@pytest.mark.parametrize("step_fails", [False, True], ids=["good upgrade", "failed step"])
def test_ctrl_c_while_the_end_of_the_upgrade_is_noted_restores_the_file(db, tmp_path, monkeypatch, capsys, step_fails) -> None:
    """The connection is open still, and the restore asks it again."""
    before, read, interrupted = _files(tmp_path), other_programs._schema_version, []

    def interrupt(connection) -> int:
        if db.read_bytes() != before["m.sqlite"] and not interrupted:
            interrupted.append(True)
            raise KeyboardInterrupt
        return read(connection)

    monkeypatch.setattr(other_programs, "_schema_version", interrupt)
    if step_fails:
        patch_migration(monkeypatch, LAST_STEP, fails_after_a_commit(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        migrate_database(str(db))
    assert interrupted and "the database was restored" in capsys.readouterr().out
    assert _files(tmp_path) == before


# ── another program reads, writes or replaces the file ───────────────────────────────────────────────────────────

def _commits_then(action: Callable[[], object]) -> Callable[[object], None]:
    """A step that commits a part of its work, calls *action* and fails."""
    def step(db) -> None:
        db.add_item("alternative", name="half_migrated")
        db.commit_session("half of the step")
        action()
        raise RuntimeError("step failed")

    return step


def test_a_program_that_reads_a_file_with_several_names_is_not_said_to_save(db, upgrade, other_program, no_wait, tmp_path, monkeypatch) -> None:
    """The contents cannot be written back then."""
    _hard_link(db, tmp_path / "other_name.sqlite")
    before, tell = db.read_bytes(), other_program(db)
    patch_migration(monkeypatch, LAST_STEP, _commits_then(lambda: [tell("BEGIN"), tell("SELECT count(*) FROM alternative")]))
    told = upgrade(db)
    assert mb.backup_path(db).read_bytes() == before
    assert "because another program is using it" in told and "holds what that program saves now" not in told and "saved changes" not in told
    tell("COMMIT")
    assert "half_migrated" in _alternatives(db)


@pytest.mark.skipif(os.name == "nt", reason="Windows replaces no file that is open, and the upgrade has it open")
@pytest.mark.parametrize("saved", [False, True])
def test_a_file_that_was_replaced_during_the_upgrade_is_left_alone(db, upgrade, old_databases, tmp_path, monkeypatch, saved) -> None:
    """By a program that synchronises files, for example."""
    before = db.read_bytes()
    new = Path(shutil.copy2(old_databases[84], tmp_path / "new"))
    of_the_new = new.read_bytes()

    def replaced(_db=None) -> None:
        os.replace(new, db)
        raise RuntimeError("step failed")

    patch_migration(monkeypatch, LAST_STEP, _commits_then(replaced) if saved else replaced)
    told = upgrade(db)
    assert _files(tmp_path) == {"m.sqlite": of_the_new, "m.sqlite.premigration.bak": before}
    assert "another file" in told and f"{mb.backup_path(db)} is the whole database from before" in told and "restored to its" not in told


def _hard_link(path: Path, other_name: Path) -> None:
    try:
        os.link(path, other_name)
    except OSError:
        pytest.skip("this file system has no hard links")


def test_an_error_of_the_python_module_is_not_one_of_a_locked_file() -> None:
    connection = sqlite3.connect(":memory:")
    connection.close()
    with pytest.raises(sqlite3.ProgrammingError) as raised:
        connection.execute("SELECT 1")
    assert not is_busy(raised.value)


def test_what_another_program_saves_during_a_good_upgrade_is_in_the_result(db, upgrade, other_program, tmp_path, monkeypatch) -> None:
    repair = list_default_repair.repair_list_defaults
    monkeypatch.setattr(list_default_repair, "repair_list_defaults", lambda path: (other_program(path)(SAVE), repair(path)))
    told = upgrade(db)
    assert read_db_version_ro(db) == FLEXTOOL_DB_VERSION and "another program" not in told
    assert "of_the_other" in _alternatives(db) and [path.name for path in tmp_path.iterdir()] == ["m.sqlite"]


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
        _save_half(db)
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

    def begins() -> None:
        tell.append(other_program(db))
        tell[0]("BEGIN IMMEDIATE")
        tell[0](SAVE)

    patch_migration(monkeypatch, LAST_STEP, _commits_then(begins))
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
    _hard_link(db, tmp_path / "other_name.sqlite")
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


def _save_half(path: Path) -> None:
    """By a connection of the upgrade."""
    with closing(sqlite3.connect(path)) as own, other_programs.own_connection(own):
        own.execute("INSERT INTO alternative (name) VALUES ('half_migrated')")
        own.commit()


@pytest.mark.parametrize("saves", [False, True])
def test_the_copy_is_not_written_over_what_was_saved_while_windows_refused_the_rename(db, other_program, tmp_path, monkeypatch, saves) -> None:
    before, tell = _files(tmp_path), other_program(db)
    with other_programs.OtherPrograms(db) as others:
        backup = mb.make_backup(db, others)
        _save_half(db)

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


@pytest.mark.parametrize("when", ["never", "before the first try", "between two tries"])
def test_what_is_saved_between_two_tries_of_the_rename_is_kept_on_windows(db, other_program, tmp_path, monkeypatch, when) -> None:
    """Another program has the file open at the first try, saves and closes it, and the next try would go through."""
    before, place, tries = _files(tmp_path), os.replace, []
    tell = other_program(db) if when != "never" else None
    aside = other_programs.OtherPrograms.step_aside

    def stepped_aside(self) -> None:
        aside(self)
        if when == "before the first try":
            tell(SAVE)

    def refused_once(source, target) -> None:
        tries.append(target)
        if len(tries) == 1:
            if when == "between two tries":
                tell(SAVE)
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        place(source, target)

    with other_programs.OtherPrograms(db) as others:
        backup = mb.make_backup(db, others)
        _save_half(db)
        monkeypatch.setattr(atomic, "_WINDOWS", True)
        monkeypatch.setattr(mb, "_WINDOWS", True)
        monkeypatch.setattr(other_programs.OtherPrograms, "step_aside", stepped_aside)
        monkeypatch.setattr(os, "replace", refused_once)
        if when == "never":
            assert mb.restore_from_backup(db, backup, others)
            assert len(tries) == 2 and _files(tmp_path) == before
        else:
            with pytest.raises(mb.OtherProgramError) as raised:
                mb.restore_from_backup(db, backup, others)
            _assert_kept_apart(db, before["m.sqlite"], str(raised.value))


def test_a_file_that_takes_the_name_between_two_tries_of_the_rename_is_left_alone_on_windows(db, old_databases, tmp_path, monkeypatch) -> None:
    before, place = db.read_bytes(), os.replace
    new = Path(shutil.copy2(old_databases[84], tmp_path / "new"))
    of_the_new = new.read_bytes()

    def refused_once(source, target) -> None:
        if new.exists():
            place(new, db)
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        place(source, target)

    with other_programs.OtherPrograms(db) as others:
        backup = mb.make_backup(db, others)
        _save_half(db)
        monkeypatch.setattr(atomic, "_WINDOWS", True)
        monkeypatch.setattr(mb, "_WINDOWS", True)
        monkeypatch.setattr(os, "replace", refused_once)
        with pytest.raises(mb.OtherProgramError, match="another file has its name now"):
            mb.restore_from_backup(db, backup, others)
    assert _files(tmp_path) == {"m.sqlite": of_the_new, "m.sqlite.premigration.bak": before}


def test_the_copy_stays_when_the_file_is_not_the_same_after_it_was_written_over(db, tmp_path, monkeypatch) -> None:
    """A file with several names is written over; Windows cannot lock a large one meanwhile, and another program saves."""
    _hard_link(db, tmp_path / "other_name.sqlite")
    before, write = db.read_bytes(), shutil.copyfileobj
    patch_migration(monkeypatch, LAST_STEP, fails_after_a_commit(RuntimeError("step failed")))

    def written(source, target, *length) -> None:
        write(source, target, *length)
        if Path(target.name) == db:
            target.seek(5000)
            target.write(b"of another program")
            target.seek(0, os.SEEK_END)

    monkeypatch.setattr(shutil, "copyfileobj", written)
    told = window(db)
    assert mb.backup_path(db).read_bytes() == before and "restored to its" not in told
    assert f"{db} is a mix" in told and f"{mb.backup_path(db)} is the whole database from before" in told
