"""The upgrade of a database that is a symbolic link to a file which others use too, on every route: the window, ``flextool-run
--migrate``, ``flextool-migrate-database`` and ``flextool-update``.

Expected by hand: the upgrade is that of the file behind the link, and the link stays a link.  One that does not complete leaves the
shared folder with the names and the bytes that it had; the copy of a completed one stands beside the file, with the bytes it had.

The databases are ``old_databases`` of ``conftest.py``; 84 is the last version whose upgrade keeps a copy."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from flextool._errors import FlexToolConfigError
from flextool.gui.db_version_check import check_and_upgrade_database
from flextool.input_data import load_input
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool import migration_backup as mb
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.frozen import read_db_version_ro, sha256_of
from flextool.update_flextool.migrate_before_run import migrate_or_report
from flextool.update_flextool.other_programs import OtherPrograms
from tests.update_flextool._rerun import patch_migration
from tests.update_flextool._upgrade_routes import LAST_STEP, OLD, command, fails_after_a_commit, update, window


def _symlink(link: Path, to: Path) -> Path:
    try:
        link.symlink_to(to)
    except OSError:
        pytest.skip("this system lets the user make no symbolic links")
    return link


@pytest.fixture
def linked(request, tmp_path: Path, old_databases) -> tuple[Path, Path]:
    """``(link, real file)``: the one in ``project``, the other at ``OLD`` in ``shared`` under another name; as a ``chain``, through a second
    link; as ``real.db``, a file whose name does not end in ``.sqlite``."""
    for folder in ("project", "shared", "between"):
        (tmp_path / folder).mkdir()
    kind = getattr(request, "param", "link")
    real = tmp_path / "shared" / ("real.db" if kind == "real.db" else "real.sqlite")
    shutil.copy2(old_databases[OLD], real)
    to = _symlink(tmp_path / "between" / "next.sqlite", real) if kind == "chain" else real
    return _symlink(tmp_path / "project" / "m.sqlite", to), real


def _all(folder: Path) -> dict[str, object]:
    """Every name below *folder* with the target of a link, the hash of a file."""
    return {path.relative_to(folder).as_posix(): os.readlink(path) if path.is_symlink() else sha256_of(path)
            for path in folder.rglob("*") if not path.is_dir()}


@pytest.mark.parametrize("linked", ["link", "real.db"], indirect=True)
def test_the_file_behind_the_link_is_upgraded(linked, upgrade, tmp_path) -> None:
    link, real = linked
    before = _all(tmp_path)
    upgrade(link)
    after = _all(tmp_path)
    assert read_db_version_ro(real) == FLEXTOOL_DB_VERSION
    name = f"shared/{real.name}"
    assert after.pop(name) != before.pop(name) and after == before


@pytest.mark.parametrize("linked", ["link", "chain"], indirect=True)
def test_a_failed_upgrade_gives_the_file_behind_the_link_back(linked, upgrade, tmp_path, monkeypatch) -> None:
    link, real = linked
    before = _all(tmp_path)
    patch_migration(monkeypatch, LAST_STEP, fails_after_a_commit(RuntimeError("step failed")))
    told = upgrade(link)
    assert _all(tmp_path) == before
    assert "restored to its" in told and str(real) in told


def test_a_stopped_upgrade_gives_the_file_behind_the_link_back(linked, tmp_path, monkeypatch) -> None:
    """Ctrl+C in a command, and Cancel in the window before the second of two steps."""
    link, real = linked
    before = _all(tmp_path)
    patch_migration(monkeypatch, LAST_STEP, fails_after_a_commit(KeyboardInterrupt()))
    for stopped in (lambda: migrate_database(str(link)), lambda: check_and_upgrade_database(link)):
        with pytest.raises(KeyboardInterrupt):
            stopped()
        assert _all(tmp_path) == before


def test_cancel_in_the_window_gives_the_file_behind_the_link_back(linked, old_databases, tmp_path) -> None:
    link, real = linked
    shutil.copy2(old_databases[84], real)
    before = _all(tmp_path)
    asked: list[bool] = []
    upgraded, failed, messages = check_and_upgrade_database(link, cancel_check=lambda: asked.append(True) or len(asked) > 2)
    assert (upgraded, failed) == (False, False) and len(asked) == 3
    assert _all(tmp_path) == before
    assert f"m.sqlite (a link to {real}): migration cancelled" in messages[-1] and "restored" in messages[-1]


def test_a_copy_that_an_older_flextool_left_beside_the_link_is_found(linked, upgrade, tmp_path, old_databases) -> None:
    """FlexTool 4.9.0 and before made the copy there: after a kill it is the original, and the file behind the link is half migrated."""
    link, real = linked
    left = mb.backup_path(link)
    shutil.copy2(old_databases[84], left)
    before = _all(tmp_path)
    told = upgrade(link)
    assert _all(tmp_path) == before
    assert f"{real} was not migrated: the pre-migration copy {left.name}" in told
    assert f"move {left} to {real}" in told and f"move {real} and, if they are there," in told and f"delete {real}" not in told and f"{link} stays a link" in told


def test_the_message_says_where_the_kept_copy_is(linked, old_databases, upgrade, tmp_path) -> None:
    link, real = linked
    shutil.copy2(old_databases[84], real)
    told = upgrade(link)
    kept = mb.kept_copy_path(real, 84).with_name("real.sqlite.v84.bak")
    assert str(kept) in told and kept.read_bytes() == old_databases[84].read_bytes()
    assert sorted(_all(tmp_path / "shared")) == ["real.sqlite", "real.sqlite.v84.bak"] and list(_all(tmp_path / "project")) == ["m.sqlite"]


def test_the_copy_that_the_window_offers_to_keep_is_found(linked, old_databases) -> None:
    from flextool.gui.main_window import upgrade_one

    link, real = linked
    shutil.copy2(old_databases[84], real)
    result = upgrade_one("m.sqlite", link, "plain", None, progress_callback=None, cancel_check=None)
    assert result.upgraded and result.kept_copy == real.with_name("real.sqlite.v84.bak")


@pytest.mark.parametrize("closed", ["real.sqlite", "."])
def test_a_file_that_may_not_be_written_is_told_and_left(linked, upgrade, tmp_path, closed) -> None:
    """The file itself, or its folder, where the copy before the upgrade goes."""
    link, real = linked
    before = _all(tmp_path)
    path = tmp_path / "shared" / closed
    mode, inode = path.stat().st_mode, real.stat().st_ino
    path.chmod(mode & ~0o222)
    try:
        if os.access(path, os.W_OK):
            pytest.skip("this user may write it all the same")
        told = upgrade(link)
        assert _all(tmp_path) == before and real.stat().st_ino == inode
    finally:
        path.chmod(mode)
    assert f"{real} was not migrated: this user may not write" in told and "traceback" not in told.lower()


def _run_engine(path: Path) -> str:
    """``flextool-run --migrate`` leaves a missing file to the run, which opens it."""
    assert migrate_or_report(f"sqlite:///{path.as_posix()}") == 0
    with pytest.raises(FlexToolConfigError) as refused:
        load_input(f"sqlite:///{path.as_posix()}", "base")
    return str(refused.value)


@pytest.mark.parametrize("linked", ["link", "chain"], indirect=True)
@pytest.mark.parametrize("route", [window, command, update, _run_engine])
def test_a_link_to_a_file_that_is_away_says_where_it_leads(linked, tmp_path, capsys, route) -> None:
    link, real = linked
    real.unlink()
    before = _all(tmp_path)
    told = (route(link) or "") + capsys.readouterr().err
    assert f"{link} is a link to {real}, which is not there" in told
    assert _all(tmp_path) == before


def test_a_link_to_itself_is_told(tmp_path) -> None:
    link = _symlink(tmp_path / "m.sqlite", tmp_path / "m.sqlite")
    (_upgraded, failed, (message,)) = check_and_upgrade_database(link)
    assert failed and "which is not there" in message
    with pytest.raises(FileNotFoundError, match="which is not there"):
        migrate_database(str(link))


def test_the_restore_takes_what_sqlite_left_beside_the_file_away(tmp_path) -> None:
    """A journal that a failed commit left would be written into the restored file when it is opened next."""
    path = tmp_path / "db.sqlite"
    path.write_bytes(b"original")
    with OtherPrograms(path) as others:
        backup = mb.make_backup(path, others)
        path.write_bytes(b"half migrated")
        for side in ("-journal", "-wal", "-shm"):
            path.with_name(path.name + side).write_bytes(b"of the half migrated file")
        assert mb.restore_from_backup(path, backup, others)
    assert [(left.name, left.read_bytes()) for left in tmp_path.iterdir()] == [("db.sqlite", b"original")]
