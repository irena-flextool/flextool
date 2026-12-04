"""Converting the storages of a database in place (``flatten_storages.flatten_in_place``, the FlexTool window's
conversion; ``specs/release_4.8.0/fl1/spec.md``).

The database is ``tests/update_flextool/_v84_storage_db.py`` upgraded to the current version: ``bat`` converts to a
*round_trip* storage on ``elec`` (``round_trip_efficiency`` 0.9² = 0.81), ``res`` does not (two connections).  The
rules are those of ``flextool-flatten-storages`` (``tests/model/test_flatten_storages.py``); here only the in-place
handling is checked: the file is replaced whole or not at all, the reports land beside it, a dry run changes nothing.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest

from flextool.update_flextool import flatten_storages as fs
from flextool.update_flextool.migrate_before_run import migration_lock_path
from tests.update_flextool import _v84_storage_db as v84


@pytest.fixture(scope="module")
def current_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from flextool.update_flextool.db_migration import migrate_database

    path = v84.build(tmp_path_factory.mktemp("v84_storages"))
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
    assert v84.storages(db) == {"bat": "round_trip", "res": "node_is_the_storage"}
    assert "bat" not in v84.nodes(db) and "res" in v84.nodes(db)
    text = (db.parent / "model.flatten_storages.txt").read_text(encoding="utf-8")
    assert "bat -> storage bat (round_trip) on node elec" in text
    assert "round_trip_efficiency = 0.81 (A) <- connection link efficiency 0.9" in text
    assert (db.parent / "model.flatten_storages.json").is_file()
    assert fs.summary_lines(result) == [
        "converted: storage bat (round_trip) on node elec, from node bat",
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


def test_an_older_database_is_refused(tmp_path: Path, current_template: Path) -> None:
    old = v84.build(tmp_path / "old")
    before = _fingerprint(old)
    with pytest.raises(ValueError, match="data version 84: upgrade it before converting its storages"):
        fs.flatten_in_place(old)
    assert _fingerprint(old) == before


def test_nothing_to_convert_writes_only_the_report(db: Path) -> None:
    fs.flatten_in_place(db)                     # bat converted; res stays
    before = _fingerprint(db)
    result = fs.flatten_in_place(db)
    assert result.converted == {} and not result.written
    assert _fingerprint(db) == before
    assert "not converted: storage res" in (db.parent / "model.flatten_storages.txt").read_text(encoding="utf-8")
