"""FlexTool-owned generated databases (the canonical examples, the input data template) whose schema is not this
FlexTool's: :func:`flextool.update_flextool.canonical_databases.rebuild_if_stale`.

Each file is built in ``tmp_path`` from ``schemas/spinedb_schema.json`` (the session ``schema_db_url``), which is
also the JSON source it is rebuilt from (as ``self_update`` rebuilds the input data template).
A file built from that JSON has exactly the schema's classes, definitions and list members, so it is current; the
stale file is the one an earlier build of the 4.8.0 branch left: still stamped with the current data version, its
storage class with the old ``charge_efficiency`` and without ``efficiency``.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from spinedb_api import import_data

from flextool._resources import package_data_path
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.canonical_databases import rebuild_if_stale
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration.head import schema_differs_ro
from flextool.update_flextool.frozen import freeze, read_db_version_ro, read_frozen
from flextool.sqlite_url import sqlite_url_string

SCHEMA_JSON = Path(package_data_path("schemas/spinedb_schema.json"))


def _owned(schema_db_url: str, tmp_path: Path, name: str = "owned.sqlite") -> Path:
    path = tmp_path / name
    shutil.copy2(schema_db_url.removeprefix("sqlite:///"), path)
    return path


def _url(path: Path) -> str:
    return sqlite_url_string(path.resolve().as_posix())


def _old_storage_class(path: Path) -> None:
    """The storage class as an earlier v85 step left it: ``charge_efficiency`` instead of ``efficiency``."""
    with open_database_mapping(_url(path)) as db:
        efficiency = db.get_item("parameter_definition", entity_class_name="storage", name="efficiency")
        assert efficiency, "the schema has storage.efficiency"
        db.remove_item("parameter_definition", efficiency["id"])
        db.add_parameter_definition(entity_class_name="storage", name="charge_efficiency")
        db.commit_session("test: the storage class of an earlier build")


def _set_version(path: Path, version: int) -> None:
    with open_database_mapping(_url(path)) as db:
        import_data(db, object_parameters=[["model", "version", version, None, "test"]])
        db.commit_session("test: set version")


def _definitions(path: Path) -> set[tuple[str, str]]:
    import sqlite3

    con = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        return set(con.execute("SELECT ec.name, pd.name FROM parameter_definition pd "
                               "JOIN entity_class ec ON pd.entity_class_id = ec.id").fetchall())
    finally:
        con.close()


def test_file_built_from_the_schema_is_left_as_it_is(schema_db_url, tmp_path):
    path = _owned(schema_db_url, tmp_path)
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    assert schema_differs_ro(path) is False
    assert rebuild_if_stale(SCHEMA_JSON, path) is False
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["owned.sqlite"]


def test_current_version_with_an_old_schema_is_rebuilt(schema_db_url, tmp_path):
    """At the current version, one extra definition (``charge_efficiency``) and one missing (``efficiency``): the
    file is rebuilt from its JSON and the old one is kept as ``<name>.v<current>.bak``."""
    path = _owned(schema_db_url, tmp_path)
    _old_storage_class(path)
    assert read_db_version_ro(path) == FLEXTOOL_DB_VERSION
    assert schema_differs_ro(path) is True
    stale = path.read_bytes()

    assert rebuild_if_stale(SCHEMA_JSON, path) is True
    backup = tmp_path / f"owned.sqlite.v{FLEXTOOL_DB_VERSION}.bak"
    assert backup.read_bytes() == stale
    defs = _definitions(path)
    assert ("storage", "efficiency") in defs and ("storage", "charge_efficiency") not in defs
    assert schema_differs_ro(path) is False and read_db_version_ro(path) == FLEXTOOL_DB_VERSION


def test_extra_list_member_is_a_schema_difference(schema_db_url, tmp_path):
    path = _owned(schema_db_url, tmp_path)
    with open_database_mapping(_url(path)) as db:
        import_data(db, parameter_value_lists=[["ramp_methods", "my_own_method"]])
        db.commit_session("test: extra list member")
    assert schema_differs_ro(path) is True


def test_file_of_a_newer_flextool_is_rebuilt(schema_db_url, tmp_path):
    """This FlexTool cannot use a file a newer FlexTool upgraded: rebuilt, the newer file kept as its ``.bak``."""
    path = _owned(schema_db_url, tmp_path)
    newer = FLEXTOOL_DB_VERSION + 1
    _set_version(path, newer)
    stale = path.read_bytes()

    assert rebuild_if_stale(SCHEMA_JSON, path) is True
    assert (tmp_path / f"owned.sqlite.v{newer}.bak").read_bytes() == stale
    assert read_db_version_ro(path) == FLEXTOOL_DB_VERSION


@pytest.mark.parametrize("newer", [False, True])
def test_frozen_file_is_never_rebuilt(schema_db_url, tmp_path, newer):
    path = _owned(schema_db_url, tmp_path)
    freeze(path, "kept")
    _old_storage_class(path)
    if newer:
        _set_version(path, FLEXTOOL_DB_VERSION + 1)
    before = path.read_bytes()
    assert rebuild_if_stale(SCHEMA_JSON, path) is False
    assert path.read_bytes() == before and read_frozen(path) is not None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["owned.sqlite"]
