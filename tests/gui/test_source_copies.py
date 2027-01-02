"""A database that is added to a project, replaces one there, or is copied into it from outside, comes over whole.

Expected by hand: the copy has the bytes that the source had before a program began an unfinished change, or there is no copy and the
message says what to do.  A source in a folder where the user may not write stays as it is, with every file beside it."""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from flextool import _atomic_write, project_package, source_files
from flextool.gui.data_models import ProjectSettings
from flextool.gui.dialogs import add_dialog
from flextool.gui.input_sources import InputSourceManager
from flextool.gui.settings_io import save_project_settings
from tests.db_utils import leave_unfinished_commit, new_db
from tests.gui.window_kit import make_project

no_read_only_folder = pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="the rights of a POSIX folder")


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "outside" / "m.sqlite"
    path.parent.mkdir()
    new_db(path, entities=[("node", "west")], scenarios=[("s", True, "")])
    return path


@pytest.fixture
def project(tmp_path: Path) -> Path:
    project = make_project(tmp_path)
    save_project_settings(project, ProjectSettings())
    return project


def _contents(folder: Path) -> dict[str, object]:
    return {path.name: os.readlink(path) if path.is_symlink() else path.read_bytes() for path in folder.iterdir()}


def _add(project: Path, source: Path, monkeypatch) -> str:
    """What the Add dialog says when *source* is added and the user answers "Replace"; empty when it is copied."""
    told: list[str] = []
    monkeypatch.setattr(add_dialog.message_box, "ask", lambda *_, **__: "replace")
    monkeypatch.setattr(add_dialog.message_box, "tell", lambda _parent, *text, **_: told.append(" ".join(text)))
    host = SimpleNamespace(_input_dir=project / "input_sources", files_to_convert=[], files_to_update_xlsx=[])
    assert add_dialog.AddDialog._copy_files(host, [source]) == ([] if told else [source.name])
    return "".join(told)


def _replace(project: Path, source: Path, monkeypatch) -> str:
    (project / "input_sources" / source.name).write_bytes(b"the old one")
    (project / "input_sources" / f"{source.name}-journal").write_bytes(b"of the old one")
    return _add(project, source, monkeypatch)


def _copy_external(project: Path, source: Path, _monkeypatch) -> str:
    settings = ProjectSettings(external_refs={source.name: os.path.relpath(source, project)})
    return InputSourceManager(project, settings).copy_external_to_project(source.name)[1] or ""


def _copy_behind_link(project: Path, source: Path, _monkeypatch) -> str:
    """The file behind the link has a name of its own, which does not tell that it is a database."""
    link = project / "input_sources" / source.name
    try:
        link.symlink_to(source)
    except OSError:
        pytest.skip("this system lets the user make no symbolic links")
    return InputSourceManager(project, ProjectSettings()).copy_external_to_project(source.name, link)[1] or ""


@pytest.fixture(params=[_add, _replace, _copy_external, _copy_behind_link], ids=["add", "replace", "external", "link"])
def copied(request, project: Path, monkeypatch) -> Callable[[Path], str]:
    return lambda source: request.param(project, source, monkeypatch)


# -- an unfinished change of a program that is gone


def test_an_unfinished_change_is_taken_back(project, source, copied):
    before = source.read_bytes()
    leave_unfinished_commit(source)
    assert source.read_bytes() != before
    assert copied(source) == ""
    assert _contents(project / "input_sources") == {"m.sqlite": before}
    assert _contents(source.parent) == {"m.sqlite": before}


@no_read_only_folder
@pytest.mark.parametrize("mode", [0o644, 0o444], ids=["a file with", "a file without the right to write"])
def test_it_is_taken_back_in_the_copy_where_the_user_may_not_write(project, source, copied, mode):
    before = source.read_bytes()
    leave_unfinished_commit(source)
    source.chmod(mode)
    there = _contents(source.parent)
    source.parent.chmod(0o555)
    try:
        assert copied(source) == ""
        assert _contents(source.parent) == there
    finally:
        source.parent.chmod(0o755)
    assert _contents(project / "input_sources") == {"m.sqlite": before}
    assert os.access(project / "input_sources" / "m.sqlite", os.W_OK)


@no_read_only_folder
def test_it_is_taken_back_in_the_copy_where_only_sqlite_finds_out_that_the_user_may_not_write(project, source, copied, monkeypatch):
    """Windows says of every folder that it can be written in."""
    before = source.read_bytes()
    leave_unfinished_commit(source)
    source.chmod(0o444)
    there = _contents(source.parent)
    monkeypatch.setattr(os, "access", lambda *_, **__: True)
    assert copied(source) == ""
    assert _contents(source.parent) == there
    assert _contents(project / "input_sources") == {"m.sqlite": before}


@no_read_only_folder
def test_another_program_takes_it_back_while_the_file_is_copied(project, source, copied, monkeypatch):
    """The copy of the file has the unfinished change, and its journal is gone or empty: the two do not belong together."""
    before = source.read_bytes()
    leave_unfinished_commit(source)
    source.chmod(0o444)
    copy2 = shutil.copy2

    def copy_and_let_the_other_go_on(*paths, **options) -> None:
        copy2(*paths, **options)
        source.chmod(0o644)
        source.write_bytes(before)
        source.with_name("m.sqlite-journal").write_bytes(b"")

    monkeypatch.setattr(shutil, "copy2", copy_and_let_the_other_go_on)
    assert "m.sqlite is being written by another program" in copied(source)
    _no_copy(project)


@no_read_only_folder
def test_a_package_has_the_database_from_before_the_unfinished_change(project, source, tmp_path):
    save_project_settings(project, ProjectSettings(external_refs={"m.sqlite": os.path.relpath(source, project)}))
    before = source.read_bytes()
    leave_unfinished_commit(source)
    there = _contents(source.parent)
    source.parent.chmod(0o555)
    try:
        project_package.export_project(project, tmp_path / "p.zip")
        assert _contents(source.parent) == there
    finally:
        source.parent.chmod(0o755)
    project_package.import_project(tmp_path / "p.zip", project.parent, "Unpacked")
    assert _contents(project.parent / "Unpacked" / "input_sources") == {"m.sqlite": before}


# -- a program that is at work


@pytest.mark.parametrize("pages", [5, 2000], ids=["written to the file in part", "not written to the file yet"])
def test_a_database_that_is_being_written_is_refused(project, source, copied, pages):
    with closing(sqlite3.connect(source, isolation_level=None)) as writer:
        writer.execute(f"pragma cache_size = {pages}")
        writer.execute("begin immediate")
        writer.execute("create table of_the_program as with recursive n(i) as (select 1 union all select i + 1 from n where i < 100) "
                       "select hex(zeroblob(500)) as filler from n")
        there = _contents(source.parent)
        said = copied(source)
        assert "m.sqlite is being written by another program" in said and "Close it there" in said
        assert _contents(source.parent) == there
        writer.execute("commit")
        assert writer.execute("select count(*) from of_the_program").fetchone() == (100,)
    _no_copy(project)


def _no_copy(project: Path) -> None:
    """What was there is there still: nothing, the link, or the old file with its journal."""
    there = _contents(project / "input_sources")
    assert there in ({}, {"m.sqlite": b"the old one", "m.sqlite-journal": b"of the old one"}) or (project / "input_sources" / "m.sqlite").is_symlink()
    assert not [name for name in there if name.endswith(".tmp")]


def test_changes_beside_the_database_of_a_program_that_has_it_open_are_refused(project, source, copied):
    with closing(sqlite3.connect(source, isolation_level=None)) as writer:
        writer.execute("pragma journal_mode = wal")
        writer.execute("create table of_the_program(a)")
        said = copied(source)
        assert "m.sqlite-wal" in said and "Close m.sqlite in the program that has it open" in said
        _no_copy(project)
        assert writer.execute("select count(*) from of_the_program").fetchone() == (0,)


def _stopped_in_wal_mode(source: Path) -> None:
    subprocess.run([sys.executable, "-c", "import os, sqlite3, sys; c = sqlite3.connect(sys.argv[1], isolation_level=None); "
                    "c.execute('pragma journal_mode = wal'); c.execute('create table of_the_program(a)'); os._exit(0)", str(source)], check=True)
    assert source.with_name("m.sqlite-wal").stat().st_size


def test_changes_beside_the_database_of_a_program_that_is_gone_come_over(project, source, copied):
    _stopped_in_wal_mode(source)
    assert copied(source) == ""
    assert sorted(_contents(project / "input_sources")) == ["m.sqlite"]
    with closing(sqlite3.connect(project / "input_sources" / "m.sqlite")) as copy:
        assert ("of_the_program",) in copy.execute("select name from sqlite_master").fetchall()


@no_read_only_folder
def test_such_changes_are_refused_where_the_user_may_not_write(project, source, copied):
    _stopped_in_wal_mode(source)
    there = _contents(source.parent)
    source.parent.chmod(0o555)
    try:
        said = copied(source)
        assert _contents(source.parent) == there
    finally:
        source.parent.chmod(0o755)
    assert "m.sqlite-wal" in said and "copy both files into a folder of your own" in said
    _no_copy(project)


@no_read_only_folder
@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_a_sound_database_is_copied_byte_for_byte_and_nothing_is_left_beside_it(project, source, copied, journal):
    with closing(sqlite3.connect(source)) as connection:
        connection.execute(f"pragma journal_mode = {journal}")
    before = source.read_bytes()
    source.chmod(0o444)
    assert copied(source) == ""
    assert _contents(source.parent) == _contents(project / "input_sources") == {"m.sqlite": before}


def test_a_file_that_is_no_database_is_copied_as_it_is(project, source, copied):
    source.write_bytes(b"no database")
    assert copied(source) == ""
    assert _contents(project / "input_sources") == {"m.sqlite": b"no database"}


# -- a copy that fails


def _full_disk(monkeypatch) -> None:
    def half(copied: Path, copy: Path, **_) -> None:
        Path(copy).write_bytes(Path(copied).read_bytes()[:5])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(shutil, "copy2", half)


@pytest.mark.parametrize("name", ["m.sqlite", "m.xlsx"])
@pytest.mark.parametrize("is_link", [False, True], ids=["a file", "a link"])
def test_a_full_disk_leaves_the_old_source_and_the_files_beside_it(project, tmp_path, monkeypatch, name, is_link):
    there, new, shared = project / "input_sources" / name, tmp_path / name, tmp_path / "shared"
    new.write_bytes(b"the new one")
    shared.mkdir()
    for side in ("-journal", "-wal"):
        there.with_name(name + side).write_bytes(b"beside the old one")
    if is_link:
        (shared / name).write_bytes(b"the old one")
        try:
            there.symlink_to(shared / name)
        except OSError:
            pytest.skip("this system lets the user make no symbolic links")
    else:
        there.write_bytes(b"the old one")
    before = _contents(there.parent), _contents(shared)
    _full_disk(monkeypatch)
    with pytest.raises(OSError, match="No space left"):
        source_files.copy_file(new, there)
    assert (_contents(there.parent), _contents(shared)) == before


def test_a_file_is_not_replaced_by_itself(project):
    there = project / "input_sources" / "m.xlsx"
    there.write_bytes(b"the only one")
    there.with_name("m.xlsx-journal").write_bytes(b"beside it")
    with pytest.raises(shutil.SameFileError):
        source_files.copy_file(there, there)
    assert _contents(there.parent) == {"m.xlsx": b"the only one", "m.xlsx-journal": b"beside it"}


# -- Windows, where a program that looks at a file (a virus scanner) stops its replacement for a moment


@pytest.mark.parametrize("way", [source_files.copy_file, source_files.put_in_place])
@pytest.mark.parametrize("held", ["m.xlsx", "m.xlsx-journal"])
def test_a_file_that_is_held_for_a_moment_is_replaced(project, tmp_path, monkeypatch, way, held):
    there, new = project / "input_sources" / "m.xlsx", tmp_path / "new.xlsx"
    there.write_bytes(b"the old one")
    there.with_name("m.xlsx-journal").write_bytes(b"beside the old one")
    new.write_bytes(b"the new one")
    tries: list[str] = []

    def once_held(operation: Callable) -> Callable:
        def run(*paths, **options):
            if Path(paths[-1]).name == held and not tries:
                tries.append(held)
                raise PermissionError(13, "being used by another process")
            return operation(*paths, **options)
        return run

    monkeypatch.setattr(_atomic_write, "_WINDOWS", True)
    monkeypatch.setattr(os, "replace", once_held(os.replace))
    monkeypatch.setattr(Path, "unlink", once_held(Path.unlink))
    way(new, there)
    assert tries == [held] and _contents(there.parent) == {"m.xlsx": b"the new one"}
