"""Converting the storages of a database in place (``flatten_storages.flatten_in_place``, the FlexTool window's
conversion; ``specs/release_4.8.0/fl1/spec.md``).

The database is ``tests/update_flextool/_v84_storage_db.py`` upgraded to the current version: ``bat`` converts to a
built-in storage (*round_trip_simultaneous_allowed*) on ``elec`` (``efficiency`` 0.9² = 0.81), ``res`` does not (two
connections).  The rules are those of ``flextool-flatten-storages`` (``tests/model/test_flatten_storages.py``); here only the in-place
handling is checked: the conversion and its marker are one transaction in the database itself (whole or not at all,
also against another writer or a crash), the reports land beside it, a dry run changes nothing.
"""
from __future__ import annotations

import contextlib
import io
import sqlite3
from pathlib import Path

import pytest

from flextool.update_flextool import flatten_storages as fs
from flextool.update_flextool.migrate_before_run import migration_lock_path
from tests.update_flextool import _v84_storage_db as v84
from tests.update_flextool._rerun import version_of


@pytest.fixture(scope="module")
def current_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from flextool.update_flextool.db_migration import migrate_database

    path = v84.build(tmp_path_factory)
    assert version_of(path) == 84
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(str(path), keep_copy=False)
    return path


@pytest.fixture
def db(tmp_path: Path, current_template: Path) -> Path:
    return v84.copy_to(current_template, tmp_path / "model.sqlite")


def _fingerprint(path: Path) -> tuple[bytes, int]:
    return path.read_bytes(), path.stat().st_mtime_ns


def test_converts_in_place_and_reports_beside_it(db: Path) -> None:
    result = fs.flatten_in_place(db)
    assert list(result.converted) == ["bat"] and result.written
    assert result.refused == {"res": [v84.RES_REASON]}
    assert v84.storages(db) == {"bat": "round_trip_simultaneous_allowed", "res": "node_is_the_storage"}
    assert "bat" not in v84.nodes(db) and "res" in v84.nodes(db)
    text = (db.parent / "model.flatten_storages.txt").read_text(encoding="utf-8")
    assert "bat -> storage bat (round_trip_simultaneous_allowed) on node elec" in text
    assert "efficiency = 0.81 (A) <- connection link efficiency 0.9" in text
    assert (db.parent / "model.flatten_storages.json").is_file()
    assert fs.converted_marker(db).endswith("|bat")
    assert fs.summary_lines(result) == [
        "converted: storage bat (round_trip_simultaneous_allowed) on node elec, from node bat",
        f"not converted: storage res: {v84.RES_REASON}",
    ]
    # Nothing else is left beside it: no temporary copy, no lock file.
    assert sorted(p.name for p in db.parent.iterdir()) == [
        "model.flatten_storages.json", "model.flatten_storages.txt", "model.sqlite"]
    assert not migration_lock_path(db).exists()


def test_a_dry_run_changes_nothing(db: Path) -> None:
    before = _fingerprint(db)
    result = fs.flatten_in_place(db, dry_run=True)
    assert list(result.converted) == ["bat"] and not result.written
    assert _fingerprint(db) == before
    assert sorted(p.name for p in db.parent.iterdir()) == ["model.sqlite"]


def test_a_failed_conversion_leaves_the_database_as_it_was(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _broken(_db, _result) -> None:
        raise RuntimeError("broken write")

    monkeypatch.setattr(fs, "apply_flattening", _broken)
    before = _fingerprint(db)
    with pytest.raises(RuntimeError, match="broken write"):
        fs.flatten_in_place(db)
    assert _fingerprint(db) == before
    assert sorted(p.name for p in db.parent.iterdir()) == ["model.sqlite"]


def test_an_older_database_is_refused(tmp_path_factory, current_template: Path) -> None:
    old = v84.build(tmp_path_factory)
    before = _fingerprint(old)
    with pytest.raises(ValueError, match="data version 84: upgrade it before converting its storages"):
        fs.flatten_in_place(old)
    assert _fingerprint(old) == before


def test_nothing_left_to_convert_still_marks_the_database(db: Path) -> None:
    """A second conversion finds nothing to convert: the storages stay, the marker says so (a test copy with nothing
    to convert is marked too, so the window does not try again) and the report names the storage left as it is."""
    fs.flatten_in_place(db)                     # bat converted; res stays
    result = fs.flatten_in_place(db)
    assert result.converted == {} and not result.written
    assert v84.storages(db) == {"bat": "round_trip_simultaneous_allowed", "res": "node_is_the_storage"}
    assert fs.converted_marker(db).endswith("|none")
    assert "not converted: storage res" in (db.parent / "model.flatten_storages.txt").read_text(encoding="utf-8")


def _entities(path: Path) -> set[str]:
    con = sqlite3.connect(path)
    try:
        return {name for (name,) in con.execute("SELECT name FROM entity")}
    finally:
        con.close()


def test_a_commit_of_another_program_meanwhile_survives(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Another program (a database editor) saves an entity after the plan was read: the conversion writes nothing,
    the other program's commit stays, and a later conversion goes through."""
    from flextool.update_flextool.db_handle import open_database_mapping

    real_apply = fs.apply_flattening

    def _editor_saves_then_apply(target, result) -> None:
        with open_database_mapping(f"sqlite:///{db.as_posix()}") as other:
            other.add_item("entity", entity_class_name="node", name="added_by_editor")
            other.commit_session("editor")
        real_apply(target, result)

    monkeypatch.setattr(fs, "apply_flattening", _editor_saves_then_apply)
    with pytest.raises(fs.DatabaseChangedError, match="changed while its storages were being converted"):
        fs.flatten_in_place(db)
    assert "added_by_editor" in _entities(db)
    assert v84.storages(db)["bat"] == "node_is_the_storage" and fs.converted_marker(db) is None
    monkeypatch.setattr(fs, "apply_flattening", real_apply)
    fs.flatten_in_place(db)
    assert v84.storages(db)["bat"] == "round_trip_simultaneous_allowed" and "added_by_editor" in _entities(db)


def test_a_crash_inside_the_commit_rolls_back(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The commit removes node bat and the connection, then fails while adding: the transaction is rolled back and
    the database is as it was (no journal left)."""
    from spinedb_api import DatabaseMapping

    from flextool.update_flextool.frozen import sha256_of

    def _crash(*_args, **_kwargs) -> None:
        raise RuntimeError("crash while adding")

    before = sha256_of(db)
    monkeypatch.setattr(DatabaseMapping, "_do_add_items", _crash)
    with pytest.raises(RuntimeError, match="crash while adding"):
        fs.flatten_in_place(db)
    assert sha256_of(db) == before
    assert sorted(p.name for p in db.parent.iterdir()) == ["model.sqlite"]


def test_a_database_another_program_keeps_locked_is_left_as_it_was(db: Path) -> None:
    from flextool.update_flextool.frozen import sha256_of

    writer = sqlite3.connect(db, isolation_level=None)
    try:
        writer.execute("BEGIN IMMEDIATE")           # another program is writing and does not let go
        before = sha256_of(db)
        with pytest.raises(Exception, match="locked"):
            fs.flatten_in_place(db, busy_timeout=0.5)
        assert sha256_of(db) == before
    finally:
        writer.rollback()
        writer.close()
    assert v84.storages(db)["bat"] == "node_is_the_storage" and fs.converted_marker(db) is None
