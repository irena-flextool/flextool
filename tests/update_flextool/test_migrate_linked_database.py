"""The upgrade of a database that is a symbolic link to a file which others use too, on every route: the window, ``flextool-run
--migrate``, ``flextool-migrate-database`` and ``flextool-update``.

Expected by hand: the upgrade is that of the file behind the link, and the link stays a link.  One that does not complete leaves the
shared folder with the names and the bytes that it had; the copy of a completed one stands beside the file, with the bytes it had.

Seed: ``data/v75_seed_stoch_two_period.json`` at the version before the current one (``OLD``) and at 84, the last one whose upgrade keeps
a copy."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from flextool._errors import FlexToolConfigError
from flextool.cli import cmd_migrate_database
from flextool.gui.db_version_check import check_and_upgrade_database
from flextool.input_data import load_input
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool import migration_backup as mb
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.frozen import read_db_version_ro, sha256_of
from flextool.update_flextool.migrate_before_run import migrate_or_report
from flextool.update_flextool.self_update import _migrate_databases
from tests.db_utils import json_to_db
from tests.update_flextool._rerun import patch_migration

SEED = Path(__file__).resolve().parent / "data" / "v75_seed_stoch_two_period.json"
OLD = FLEXTOOL_DB_VERSION - 1
LAST_STEP = f"_migrate_v{FLEXTOOL_DB_VERSION}_schema_batch"


@pytest.fixture(scope="module")
def seeds(tmp_path_factory: pytest.TempPathFactory) -> dict[int, Path]:
    """The seed at 84 and at ``OLD``."""
    folder = tmp_path_factory.mktemp("linked_seed")
    paths = {84: folder / "v84.sqlite", OLD: folder / "old.sqlite"}
    migrate_database(json_to_db(SEED, paths[84]), up_to=84, backup=False)
    shutil.copy2(paths[84], paths[OLD])
    migrate_database(str(paths[OLD]), up_to=OLD, backup=False)
    return paths


def _window(path: Path) -> str:
    return "\n".join(check_and_upgrade_database(path)[2])


def _run(path: Path) -> None:
    migrate_or_report(f"sqlite:///{path.as_posix()}")


def _command(path: Path) -> None:
    cmd_migrate_database.main([str(path)])


def _update(path: Path) -> str:
    return "\n".join(_migrate_databases([str(path)])[1])


@pytest.fixture(params=[_window, _run, _command, _update], ids=["window", "run", "command", "update"])
def upgrade(request, capsys):
    """Upgrade a path by the route: everything that it says, an error that reaches the user as a traceback too."""
    def route(path: Path) -> str:
        try:
            told = request.param(path) or ""
        except Exception as exc:  # noqa: BLE001
            told = f"traceback: {exc}"
        out = capsys.readouterr()
        return "\n".join((told, out.out, out.err))

    return route


def _symlink(link: Path, to: Path) -> Path:
    try:
        link.symlink_to(to)
    except OSError:
        pytest.skip("this system lets the user make no symbolic links")
    return link


@pytest.fixture
def linked(request, tmp_path: Path, seeds) -> tuple[Path, Path]:
    """``(link, real file)``: the one in ``project``, the other at ``OLD`` in ``shared`` under another name; as a ``chain``, through a second
    link."""
    for folder in ("project", "shared", "between"):
        (tmp_path / folder).mkdir()
    real = tmp_path / "shared" / "real.sqlite"
    shutil.copy2(seeds[OLD], real)
    to = _symlink(tmp_path / "between" / "next.sqlite", real) if getattr(request, "param", "") == "chain" else real
    return _symlink(tmp_path / "project" / "m.sqlite", to), real


def _all(folder: Path) -> dict[str, object]:
    """Every name below *folder* with the target of a link, the hash of a file."""
    return {path.relative_to(folder).as_posix(): os.readlink(path) if path.is_symlink() else sha256_of(path)
            for path in folder.rglob("*") if not path.is_dir()}


def _fails_after_a_commit(error: BaseException):
    def step(db) -> None:
        db.add_item("alternative", name="half_migrated")
        db.commit_session("half of the step")
        raise error

    return step


def test_the_file_behind_the_link_is_upgraded(linked, upgrade, tmp_path) -> None:
    link, real = linked
    before = _all(tmp_path)
    upgrade(link)
    after = _all(tmp_path)
    assert read_db_version_ro(real) == FLEXTOOL_DB_VERSION
    assert after.pop("shared/real.sqlite") != before.pop("shared/real.sqlite") and after == before


@pytest.mark.parametrize("linked", ["link", "chain"], indirect=True)
def test_a_failed_upgrade_gives_the_file_behind_the_link_back(linked, upgrade, tmp_path, monkeypatch) -> None:
    link, real = linked
    before = _all(tmp_path)
    patch_migration(monkeypatch, LAST_STEP, _fails_after_a_commit(RuntimeError("step failed")))
    told = upgrade(link)
    assert _all(tmp_path) == before
    assert "restored to its" in told and str(real) in told


def test_a_stopped_upgrade_gives_the_file_behind_the_link_back(linked, tmp_path, monkeypatch) -> None:
    """Ctrl+C in a command, and Cancel in the window before the second of two steps."""
    link, real = linked
    before = _all(tmp_path)
    patch_migration(monkeypatch, LAST_STEP, _fails_after_a_commit(KeyboardInterrupt()))
    for stopped in (lambda: migrate_database(str(link)), lambda: check_and_upgrade_database(link)):
        with pytest.raises(KeyboardInterrupt):
            stopped()
        assert _all(tmp_path) == before


def test_cancel_in_the_window_gives_the_file_behind_the_link_back(linked, seeds, tmp_path) -> None:
    link, real = linked
    shutil.copy2(seeds[84], real)
    before = _all(tmp_path)
    asked: list[bool] = []
    upgraded, failed, messages = check_and_upgrade_database(link, cancel_check=lambda: asked.append(True) or len(asked) > 2)
    assert (upgraded, failed) == (False, False) and len(asked) == 3
    assert _all(tmp_path) == before
    assert f"m.sqlite (a link to {real}): migration cancelled" in messages[-1] and "restored" in messages[-1]


def test_the_message_says_where_the_kept_copy_is(linked, seeds, upgrade, tmp_path) -> None:
    link, real = linked
    shutil.copy2(seeds[84], real)
    told = upgrade(link)
    kept = mb.kept_copy_path(real, 84).with_name("real.sqlite.v84.bak")
    assert str(kept) in told and kept.read_bytes() == seeds[84].read_bytes()
    assert sorted(_all(tmp_path / "shared")) == ["real.sqlite", "real.sqlite.v84.bak"] and list(_all(tmp_path / "project")) == ["m.sqlite"]


def test_the_copy_that_the_window_offers_to_keep_is_found(linked, seeds) -> None:
    from flextool.gui.main_window import upgrade_one

    link, real = linked
    shutil.copy2(seeds[84], real)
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
@pytest.mark.parametrize("route", [_window, _command, _update, _run_engine])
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
    backup = mb.make_backup(path)
    path.write_bytes(b"half migrated")
    for side in ("-journal", "-wal", "-shm"):
        path.with_name(path.name + side).write_bytes(b"of the half migrated file")
    assert mb.restore_from_backup(path, backup)
    assert [(left.name, left.read_bytes()) for left in tmp_path.iterdir()] == [("db.sqlite", b"original")]
