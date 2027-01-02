"""Shared fixtures of the migration tests."""
from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import pytest

from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.initialize_database import initialize_database

from tests.db_utils import json_to_db
from tests.update_flextool._rerun import (ONLINE_STAGES, TEMPLATES, V75_SEED_DATA, already_applied_records, at_version, copy_db,
                                          import_v75_seed_data, migrate, online_data, quiet, seed_data, url_of,
                                          version_of)
from tests.update_flextool._upgrade_routes import OLD, ROUTES


@pytest.fixture(scope="session")
def v82_schema_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A database with the schema of data version 82 and no entities: the bundled v25 template migrated to 82
    (about 12 s, once per session).  The v83 parts are called directly on copies of it.  Its ``startup_methods`` is
    [no_startup, linear, binary], ``dispatch_realization_methods`` [within_solve, separate_dispatch] with the default
    within_solve, and the descriptions the v83 parts replace are the shipped v82 texts."""
    from flextool.update_flextool.db_migration.v83 import _v83_superseded_texts

    path = at_version(tmp_path_factory, 82)
    # The old texts of the v83 parts are what a v82 database holds (else the parts would keep them as edited).
    old = {key: pair[0] for key, pair in _v83_superseded_texts().items()}
    con = sqlite3.connect(path)
    try:
        held = {(cls, name): desc for cls, name, desc in con.execute(
            "SELECT c.name, d.name, d.description FROM parameter_definition d "
            "JOIN entity_class c ON c.id = d.entity_class_id")}
    finally:
        con.close()
    assert len(old) == 21 and {key: held.get(key) for key in old} == old
    return f"sqlite:///{path}"


@pytest.fixture(scope="session")
def v84_schema_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A database with the schema of data version 84 (node storage parameters, before the storage class) and no
    entities: the bundled v25 template migrated to 84, once per session."""
    return url_of(at_version(tmp_path_factory, 84))


@pytest.fixture(scope="session")
def v85_schema_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A database with the schema of data version 85 (FlexTool 4.8.0: storage class, ``lifetime_method`` default
    reinvest_automatic, ``storage_nested_fix_method``, ``fix_storage_periods``) and no entities: the bundled v25
    template migrated to 85, once per session."""
    return url_of(at_version(tmp_path_factory, 85))


@pytest.fixture(scope="session")
def v86_schema_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A database with the schema of data version 86 (FlexTool 4.8.0) and no entities: the bundled v25 template
    migrated to 86, once per session."""
    return url_of(at_version(tmp_path_factory, 86))


# The clean migration chains of the rerun tests (tests/update_flextool/test_rerun_convergence*.py): module scope, so
# each of those modules builds the chains it uses once.


@pytest.fixture(scope="module")
def v2_chain(tmp_path_factory) -> dict:
    """``{k: path}``: the v2 template (version 0) with the seed data and ``Base``, migrated one step at a time; the
    file at k is the clean content k.  ``"records"``: what the clean chain logged as already applied."""
    folder = tmp_path_factory.mktemp("v2_chain")
    current = folder / "current.sqlite"
    quiet(initialize_database, str(TEMPLATES / "flextool_template_v2.json"), str(current))
    seed_data(current, base=True)
    chain = {0: copy_db(current, folder / "k0.sqlite")}
    with already_applied_records() as records:
        for k in range(1, FLEXTOOL_DB_VERSION + 1):
            migrate(current, up_to=k)
            chain[k] = copy_db(current, folder / f"k{k}.sqlite")
    chain["records"] = records
    return chain


@pytest.fixture(scope="module")
def v75_chain(v2_chain, tmp_path_factory) -> dict:
    """``{k: path}`` for k 75..current: the clean v2 chain at 75 (a real v75 schema) with the data of the v75 seed
    JSON and a valueless ``unit__node__profile``, migrated one step at a time."""
    folder = tmp_path_factory.mktemp("v75_chain")
    current = copy_db(v2_chain[75], folder / "current.sqlite")
    import_v75_seed_data(current)
    with open_database_mapping(url_of(current)) as db:
        db.add_entity(entity_class_name="unit__node__profile", element_name_list=("thermal", "city", "wprof"))
        db.commit_session("a valueless unit__node__profile")
    chain = {75: copy_db(current, folder / "k75.sqlite")}
    with already_applied_records() as records:
        for k in range(76, FLEXTOOL_DB_VERSION + 1):
            migrate(current, up_to=k)
            chain[k] = copy_db(current, folder / f"k{k}.sqlite")
    chain["records"] = records
    return chain


@pytest.fixture(scope="module")
def online_chain(tmp_path_factory) -> dict:
    """``{k: path}``: the v2 template with the seed data, ``Base`` and the online seed data (:func:`online_data`,
    each later part added right after the step of its version), migrated one step at a time.  ``"step only"``:
    ``{k: path}`` of step k's own result at the versions where data comes after it (the oracle of a rerun of step
    k)."""
    folder = tmp_path_factory.mktemp("online_chain")
    current = folder / "current.sqlite"
    quiet(initialize_database, str(TEMPLATES / "flextool_template_v2.json"), str(current))
    seed_data(current, base=True)
    online_data(current, 0)
    chain = {0: copy_db(current, folder / "k0.sqlite"), "step only": {}}
    with already_applied_records() as records:
        for k in range(1, FLEXTOOL_DB_VERSION + 1):
            migrate(current, up_to=k)
            if k in ONLINE_STAGES:
                chain["step only"][k] = copy_db(current, folder / f"k{k}_step.sqlite")
                online_data(current, k)
            chain[k] = copy_db(current, folder / f"k{k}.sqlite")
    chain["records"] = records
    return chain


@pytest.fixture(scope="module")
def v25_chain(tmp_path_factory) -> dict:
    """``{k: path}`` for k 25..current: the v25 template with the seed data (no ``Base``), migrated one step at a
    time."""
    folder = tmp_path_factory.mktemp("v25_chain")
    current = folder / "current.sqlite"
    quiet(initialize_database, str(TEMPLATES / "flextool_template_v25.json"), str(current))
    seed_data(current, base=False)
    chain = {int(version_of(current)): copy_db(current, folder / "k_seed.sqlite")}
    for k in range(min(chain) + 1, FLEXTOOL_DB_VERSION + 1):
        migrate(current, up_to=k)
        chain[k] = copy_db(current, folder / f"k{k}.sqlite")
    return chain


@pytest.fixture(scope="module")
def old_databases(tmp_path_factory: pytest.TempPathFactory) -> dict[int, Path]:
    """The v75 seed as a database at 84 and at the version before the current one (``OLD``)."""
    folder = tmp_path_factory.mktemp("old_databases")
    paths = {84: folder / "v84.sqlite", OLD: folder / "old.sqlite"}
    migrate_database(json_to_db(V75_SEED_DATA, paths[84]), up_to=84, backup=False)
    shutil.copy2(paths[84], paths[OLD])
    migrate_database(str(paths[OLD]), up_to=OLD, backup=False)
    return paths


@pytest.fixture(params=ROUTES, ids=lambda route: route.__name__)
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
