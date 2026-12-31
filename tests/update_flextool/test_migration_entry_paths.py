"""The ways into the migration: a second migrator waits, a newer or unreadable data version is refused with a
message, library code raises instead of exiting, and ``flextool-update`` works outside a Toolbox checkout.

Seed: ``data/v75_seed_stoch_two_period.json`` migrated to ``FLEXTOOL_DB_VERSION - 1`` (one step from current; never a
checked-in ``.sqlite``).  A current database is built from the shipped schema JSON.  Expected values follow from the
data-version rule of ``flextool/update_flextool/data_version.py``: a stamp is a whole number or the file is refused;
no stamp is version 0 only with the classes that FlexTool 3.0-3.1 had.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest
from spinedb_api import import_data, to_database
from spinedb_api.filters.scenario_filter import scenario_filter_config
from spinedb_api.filters.tools import append_filter_config

from flextool._resources import package_data_path
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool import data_version as dv
from flextool.update_flextool import frozen as fz
from flextool.update_flextool import migration_backup as mb
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.initialize_database import initialize_database
from tests.db_utils import json_to_db

REPO = Path(__file__).resolve().parents[2]
SEED = Path(__file__).resolve().parent / "data" / "v75_seed_stoch_two_period.json"
OLD = FLEXTOOL_DB_VERSION - 1
WAITING = "Waiting for another migration of"
BY_OTHER = "The input database was migrated by another run"


@pytest.fixture(scope="module")
def old_db_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("entry_seed") / "seed.sqlite"
    migrate_database(json_to_db(SEED, path), up_to=OLD)
    assert fz.read_db_version_ro(path) == OLD
    return path


@pytest.fixture(scope="module")
def current_db_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("entry_current") / "current.sqlite"
    initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(path), verbose=False)
    assert fz.read_db_version_ro(path) == FLEXTOOL_DB_VERSION
    return path


def _copy(template: Path, folder: Path, name: str = "model.sqlite") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    shutil.copy2(template, path)
    return path


#: Every stored value by class, entity, parameter and alternative; one of a value list as the member it refers to.
_VALUES = """select ec.name, e.name, pd.name, a.name, pv.type, coalesce(lv.value, pv.value) from parameter_value pv
 join parameter_definition pd on pd.id = pv.parameter_definition_id join entity e on e.id = pv.entity_id
 join entity_class ec on ec.id = e.class_id join alternative a on a.id = pv.alternative_id
 left join list_value lv on pv.type = 'list_value_ref' and lv.id = cast(cast(pv.value as text) as integer) order by 1, 2, 3, 4"""


def test_the_filters_of_the_address_do_not_reach_the_migration(tmp_path: Path) -> None:
    """Spine Toolbox can give the migration an address with a scenario filter.  The steps then saw the values of that
    scenario only, and left those of the others as they were, or with a member of another value list, without a message.
    Step 85 makes the node ``tank``, a storage in the alternative ``hidden``, a storage of its own."""
    old = tmp_path / "old.sqlite"
    migrate_database(json_to_db(SEED, old), up_to=84, backup=False, keep_copy=False)
    with open_database_mapping(f"sqlite:///{old.as_posix()}") as db:
        _count, errors = import_data(
            db, alternatives=["shown", "hidden"], scenarios=[("only_shown", True)], scenario_alternatives=[("only_shown", "shown")],
            entities=[("node", "tank")],
            parameter_values=[("node", "tank", "node_type", "storage", "hidden"), ("node", "tank", "existing", 5.0, "hidden"),
                              ("node", "tank", "node_type", "balance", "shown")])
        assert not errors, errors
        db.commit_session("two alternatives")
    found = {}
    for name in ("plain", "filtered"):
        file = _copy(old, tmp_path / name)
        address = f"sqlite:///{file.as_posix()}"
        if name == "filtered":
            address = append_filter_config(address, scenario_filter_config("only_shown"))
        migrate_database(address, up_to=85, backup=False, keep_copy=False)
        with closing(sqlite3.connect(file)) as con:
            found[name] = con.execute(_VALUES).fetchall()
    assert ("storage", "tank") in {row[:2] for row in found["plain"] if row[3] == "hidden"}
    assert found["filtered"] == found["plain"]


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO), env.get("PYTHONPATH", "")) if p)
    return env


def _set_stamp(path: Path, value) -> None:
    """Write *value* as the ``model.version`` default of *path* (sqlite3, as a hand edit or another program would)."""
    blob, value_type = to_database(value)
    con = sqlite3.connect(path)
    try:
        with con:
            con.execute(
                "UPDATE parameter_definition SET default_value = ?, default_type = ? WHERE name = 'version' AND "
                "entity_class_id = (SELECT id FROM entity_class WHERE name = 'model')", (blob, value_type))
    finally:
        con.close()


# ── 1. a migrator that arrives while another one migrates waits for it ───────────────────────────────────────────

#: Process A: migrate with every step slowed by 4 s, so that its pre-migration copy is beside the file meanwhile.
_SLOW_MIGRATION = """
import sys, time
from flextool.update_flextool.db_migration import runner
real = runner._apply_step
def slow(db, version):
    time.sleep(4)
    real(db, version)
runner._apply_step = slow
from flextool.update_flextool.migrate_before_run import migrate_before_run
print("A returned", migrate_before_run(sys.argv[1]), flush=True)
"""

#: Process B, one per route into the migration.
_ROUTES = {
    "run": "from flextool.update_flextool.migrate_before_run import migrate_before_run\n"
           "print('B returned', migrate_before_run(sys.argv[1]), flush=True)",
    "cli": "from flextool.cli.cmd_migrate_database import main\n"
           "sys.exit(main([sys.argv[1]]))",
    "window": "from pathlib import Path\nfrom flextool.gui.db_version_check import check_and_upgrade_database\n"
              "print('B returned', check_and_upgrade_database(Path(sys.argv[1])), flush=True)",
}


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_a_second_migrator_waits_for_the_first_and_finds_the_database_current(tmp_path: Path,
                                                                              old_db_template: Path,
                                                                              route: str) -> None:
    """A holds the lock and has made ``<db>.premigration.bak``; B starts then.  Expected: B waits (one "Waiting"
    line), then finds the database at the current version and changes nothing; A completes; no copy is left."""
    db = _copy(old_db_template, tmp_path / "db")
    a = subprocess.Popen([sys.executable, "-c", _SLOW_MIGRATION, str(db)], env=_env(), cwd=tmp_path,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        deadline = time.monotonic() + 120
        while not mb.backup_path(db).exists():
            assert a.poll() is None, a.communicate()
            assert time.monotonic() < deadline, "process A made no pre-migration copy"
            time.sleep(0.05)
        b = subprocess.run([sys.executable, "-c", "import sys\n" + _ROUTES[route], str(db)], env=_env(),
                           cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=600)
    finally:
        a_out, a_err = a.communicate(timeout=600)
    assert a.returncode == 0, a_out[-3000:] + a_err[-3000:]
    assert "A returned " + str(OLD) in a_out
    assert b.returncode == 0, b.stdout[-3000:] + b.stderr[-3000:]
    assert b.stdout.count(WAITING) == 1, b.stdout
    assert "premigration" not in b.stdout + b.stderr
    if route == "run":
        assert BY_OTHER in b.stdout and "B returned None" in b.stdout
    elif route == "cli":
        assert f"already up-to-date at version {FLEXTOOL_DB_VERSION}" in b.stdout
    else:
        assert "B returned (False, False, [])" in b.stdout
    assert fz.read_db_version_ro(db) == FLEXTOOL_DB_VERSION
    assert not mb.backup_path(db).exists()


# ── 2. a database newer than this FlexTool is refused, untouched ─────────────────────────────────────────────────


def test_a_newer_database_is_refused_without_a_copy_or_an_open(tmp_path: Path, current_db_template: Path,
                                                              monkeypatch, capsys) -> None:
    from flextool.cli import cmd_migrate_database

    db = _copy(current_db_template, tmp_path)
    _set_stamp(db, FLEXTOOL_DB_VERSION + 6)
    digest = fz.sha256_of(db)

    def _no_copy(path):
        raise AssertionError(f"a copy of {path} was made")

    monkeypatch.setattr(mb, "make_backup", _no_copy)
    assert cmd_migrate_database.main([str(db)]) == 1
    err = capsys.readouterr().err
    assert f"data version {FLEXTOOL_DB_VERSION + 6}, newer than this FlexTool" in err
    assert "up-to-date" not in err
    assert fz.sha256_of(db) == digest
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.sqlite"]       # no lock file, no copy left


def test_flextool_update_lists_a_newer_database_and_migrates_the_others(tmp_path: Path, current_db_template: Path,
                                                                       old_db_template: Path) -> None:
    from flextool.update_flextool.self_update import _migrate_databases

    newer = _copy(current_db_template, tmp_path / "a")
    _set_stamp(newer, FLEXTOOL_DB_VERSION + 1)
    old = _copy(old_db_template, tmp_path / "b")
    frozen, not_migrated = _migrate_databases([str(newer), str(old)])
    assert frozen == [] and len(not_migrated) == 1 and "newer than this FlexTool" in not_migrated[0]
    assert fz.read_db_version_ro(old) == FLEXTOOL_DB_VERSION


# ── 3. targets that cannot be migrated raise; any case of the suffix migrates ─────────────────────────────────────


def test_a_target_above_this_flextool_is_refused_before_anything(tmp_path: Path, old_db_template: Path) -> None:
    db = _copy(old_db_template, tmp_path)
    digest = fz.sha256_of(db)
    with pytest.raises(ValueError, match=f"data version {FLEXTOOL_DB_VERSION + 2}"):
        migrate_database(str(db), up_to=FLEXTOOL_DB_VERSION + 2)
    assert fz.sha256_of(db) == digest and fz.read_db_version_ro(db) == OLD


def test_a_missing_file_raises_instead_of_exiting(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No sqlite file at"):
        migrate_database(str(tmp_path / "absent.sqlite"))


def test_an_upper_case_suffix_is_migrated_by_the_library_and_the_window(tmp_path: Path,
                                                                        old_db_template: Path) -> None:
    from flextool.gui.db_version_check import check_and_upgrade_database

    db = _copy(old_db_template, tmp_path / "lib", "Model.SQLite")
    migrate_database(str(db))
    assert fz.read_db_version_ro(db) == FLEXTOOL_DB_VERSION
    db = _copy(old_db_template, tmp_path / "window", "Model.SQLite")
    upgraded, failed, messages = check_and_upgrade_database(db)
    assert upgraded and not failed, messages
    assert fz.read_db_version_ro(db) == FLEXTOOL_DB_VERSION
    assert not mb.backup_path(db).exists()


def test_initialize_database_raises_for_a_name_without_the_suffix(tmp_path: Path) -> None:
    template = str(package_data_path("schemas/spinedb_schema.json"))
    with pytest.raises(ValueError, match=".sqlite file extension"):
        initialize_database(template, str(tmp_path / "model.db"), verbose=False)
    initialize_database(template, str(tmp_path / "Model.SQLite"), verbose=False)
    assert fz.read_db_version_ro(tmp_path / "Model.SQLite") == FLEXTOOL_DB_VERSION


# ── 4. one data-version rule for every reader ─────────────────────────────────────────────────────────────────────


def test_an_unreadable_stamp_is_refused_by_every_reader(tmp_path: Path, current_db_template: Path) -> None:
    """``model.version`` = the string "x": refused by the read-only reader, the mapping reader, the engine, the
    exporter and the migration (file unchanged); the probe gives ``None``."""
    import logging

    from flextool.input_data._database_checks import check_version
    from flextool.engine.input._solve_state import FlexToolConfigError
    from flextool.export_to_tabular.db_reader import read_database
    from flextool.sqlite_url import sqlite_url_string

    db = _copy(current_db_template, tmp_path)
    _set_stamp(db, "x")
    url = sqlite_url_string(db)
    with pytest.raises(dv.DataVersionError, match="cannot be read"):
        dv.read_data_version_ro(db)
    assert fz.read_db_version_ro(db) is None
    with open_database_mapping(url) as mapping:
        with pytest.raises(dv.DataVersionError, match="cannot be read"):
            dv.db_data_version(mapping)
        with pytest.raises(FlexToolConfigError, match="cannot be read"):
            check_version(mapping, logging.getLogger(__name__))
    with pytest.raises(FlexToolConfigError, match="cannot be read"):
        read_database(url)
    digest = fz.sha256_of(db)
    with pytest.raises(dv.DataVersionError, match="cannot be read"):
        migrate_database(str(db))
    assert fz.sha256_of(db) == digest


def test_no_stamp_is_version_0_only_with_flextools_classes(tmp_path: Path) -> None:
    """A Spine database with the ``model`` class, FlexTool's time structure and no stamp is a FlexTool 3.0-3.1 database
    (0); one without them is refused; a fraction is refused, not rounded."""
    url = f"sqlite:///{tmp_path / 'pre_stamp.sqlite'}"
    with open_database_mapping(url, create=True) as db:
        db.add_entity_class(name="model")
        db.add_entity_class(name="timeblockSet")
        db.commit_session("FlexTool 3.0 layout")
    assert dv.read_data_version_ro(tmp_path / "pre_stamp.sqlite") == dv.PRE_STAMP_VERSION == 0
    with open_database_mapping(url) as db:
        assert dv.db_data_version(db) == 0
    url = f"sqlite:///{tmp_path / 'other.sqlite'}"
    with open_database_mapping(url, create=True) as db:
        db.add_entity_class(name="thing")
        db.commit_session("not FlexTool")
    with pytest.raises(dv.DataVersionError, match="not a FlexTool database"):
        dv.read_data_version_ro(tmp_path / "other.sqlite")
    with pytest.raises(dv.DataVersionError, match="cannot be read"):
        dv.decode_stamp(*to_database(88.5), "a database")
    assert dv.decode_stamp(*to_database(88.0), "a database") == 88


def _of_another_tool(path: Path) -> None:
    """A Spine database with classes of SpineOpt, which has a ``model`` too."""
    with open_database_mapping(f"sqlite:///{path}", create=True) as db:
        for name in ("model", "node", "unit", "connection", "temporal_block"):
            db.add_entity_class(name=name)
        db.add_parameter_definition(entity_class_name="model", name="model_start")
        db.commit_session("not FlexTool")


def test_the_advice_to_upgrade_is_given_only_where_the_upgrade_works(tmp_path: Path) -> None:
    """A FlexTool 3.0 file without a stamp is refused with the advice to migrate it, and after that it is read.  Another
    tool's database is refused as no FlexTool database, also with an older Spine schema, and the migration leaves it as
    it is."""
    from flextool._errors import InputVersionError
    from flextool.input_data import load_input
    from tests.update_flextool._raw_seed import build, read_seed

    old = build(read_seed(Path(__file__).parent / "data" / "release_seeds" / "v3_0_0.json"), tmp_path / "old.sqlite")
    with pytest.raises(InputVersionError, match="flextool-migrate-database"):
        load_input(old, alternatives="all")
    migrate_database(str(old))
    assert load_input(old, alternatives="all").whole.details.version == FLEXTOOL_DB_VERSION

    other = tmp_path / "other.sqlite"
    _of_another_tool(other)
    for older_schema in (False, True):
        if older_schema:
            with closing(sqlite3.connect(other)) as con:
                con.execute("UPDATE alembic_version SET version_num = '989fccf80441'")
                con.commit()
        with pytest.raises(InputVersionError, match="is not a FlexTool database") as refused:
            load_input(other, alternatives="all")
        assert refused.value.state == "no_version" and "migrate" not in str(refused.value).lower()
        if not older_schema:
            digest = fz.sha256_of(other)
            with pytest.raises(dv.NoDataVersionError, match="is not a FlexTool database"):
                migrate_database(str(other))
            assert fz.sha256_of(other) == digest


def _without_version(path: Path) -> None:
    with closing(sqlite3.connect(path)) as con:
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("DELETE FROM parameter_definition WHERE name = 'version' AND "
                    "entity_class_id = (SELECT id FROM entity_class WHERE name = 'model')")
        con.commit()


def _before_version_25(path: Path) -> None:
    """The class names of FlexTool 3.x and a parameter of data version 13."""
    with open_database_mapping(f"sqlite:///{path}", create=True) as db:
        for name in ("model", "timeblockSet", "group"):
            db.add_entity_class(name=name)
        db.add_parameter_definition(entity_class_name="group", name="share_loss_of_load")
        db.commit_session("FlexTool 3.x layout")


@pytest.mark.parametrize("current, what", [(True, "the class timeset"), (False, "the parameter group.share_loss_of_load")])
def test_a_lost_stamp_is_refused_and_not_taken_for_version_0(tmp_path: Path, current_db_template: Path, capsys, current,
                                                             what) -> None:
    """A database of a later version whose ``model.version`` is gone: the steps from 0 on would write old defaults as
    values (without its own ``max_share`` values, a unit gave no reserve after them).  The loader, the export and the
    migration refuse it, none advises to migrate it, and the file stays as it is."""
    from flextool._errors import InputVersionError
    from flextool.cli import cmd_migrate_database
    from flextool.input_data import load_input

    path = tmp_path / "lost.sqlite"
    if current:
        _copy(current_db_template, tmp_path, path.name)
        _without_version(path)
    else:
        _before_version_25(path)
    digest = fz.sha256_of(path)
    lost = (f"has lost its FlexTool data version: it has no parameter 'version' in the class 'model', but it has {what}, "
            "which only databases with a version have.")
    with pytest.raises(dv.LostDataVersionError) as refused:
        dv.read_data_version_ro(path)
    assert str(refused.value).startswith(f"{path} {lost}")
    with open_database_mapping(f"sqlite:///{path}") as db, pytest.raises(dv.LostDataVersionError):
        dv.db_data_version(db)
    with pytest.raises(InputVersionError) as refused:
        load_input(path, alternatives="all")
    assert str(refused.value).startswith(f"The input database {lost}") and refused.value.state == "unreadable"
    assert "migrate" not in str(refused.value).lower()
    with pytest.raises(dv.LostDataVersionError):
        migrate_database(str(path))
    assert cmd_migrate_database.main([str(path)]) == 1
    assert lost in capsys.readouterr().err
    assert fz.sha256_of(path) == digest and [p.name for p in tmp_path.glob("*.bak")] == []


# ── 5. a workbook whose version cannot be read, or is newer, is not imported ─────────────────────────────────────


def _navigate_workbook(path: Path, version_cell) -> Path:
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "navigate"
    ws.cell(row=15, column=6, value="FlexTool DB version:")
    ws.cell(row=15, column=7, value=version_cell)
    wb.save(path)
    return path


@pytest.mark.parametrize("cell", [None, "eighty-nine", 88.5])
def test_a_workbook_whose_version_cannot_be_read_is_refused(tmp_path: Path, cell) -> None:
    from flextool.process_inputs.workbook_import import WorkbookVersionError, plan_workbook_import

    workbook = _navigate_workbook(tmp_path / "model.xlsx", cell)
    with pytest.raises(WorkbookVersionError, match="cannot be read"):
        plan_workbook_import(workbook)


def test_a_newer_workbook_is_refused_and_the_target_kept(tmp_path: Path) -> None:
    from flextool.process_inputs.workbook_import import WorkbookVersionError, import_workbook, plan_workbook_import

    workbook = _navigate_workbook(tmp_path / "model.xlsx", FLEXTOOL_DB_VERSION + 1)
    with pytest.raises(WorkbookVersionError, match="newer than this FlexTool"):
        plan_workbook_import(workbook)
    target = tmp_path / "target.sqlite"
    with pytest.raises(RuntimeError, match=f"data version {FLEXTOOL_DB_VERSION + 1}, newer"):
        import_workbook(workbook, target)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.xlsx"]       # nothing built


# ── 6. flextool-update ────────────────────────────────────────────────────────────────────────────────────────────


def test_flextool_update_outside_a_toolbox_checkout_seeds_and_migrates(tmp_path: Path, monkeypatch,
                                                                       capsys) -> None:
    """A PyPI install in an empty folder: no git, no reinstall, no Toolbox project; the folder is seeded (here only
    ``input_data.sqlite``, the seeding itself has its own tests) and the update ends with 0."""
    from flextool.update_flextool import install_info
    from flextool.update_flextool import self_update as su

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(install_info, "git_checkout_root", lambda: None)
    monkeypatch.setattr(su, "_ensure_compatible_solver_stack", lambda: None)

    def _no_reinstall():
        raise AssertionError("a PyPI install is reinstalled")

    def _seed(**_kwargs):
        os.makedirs("templates")
        initialize_database(str(package_data_path("schemas/spinedb_schema.json")), "input_data.sqlite",
                            verbose=False)

    monkeypatch.setattr(su, "_reinstall_if_needed", _no_reinstall)
    monkeypatch.setattr(su, "ensure_runtime_files", _seed)
    monkeypatch.setattr(su.subprocess, "run", lambda *a, **k: pytest.fail(f"ran {a}"))
    assert su.update_flextool(False) == 0
    assert "does not run from an editable git checkout" in capsys.readouterr().out
    assert (tmp_path / "results.sqlite").is_file() and not (tmp_path / ".spinetoolbox").exists()


def test_one_failing_database_does_not_stop_the_others(tmp_path: Path, old_db_template: Path,
                                                      monkeypatch) -> None:
    """The step of the first database raises: it is restored and listed; the second is migrated."""
    from flextool.update_flextool.db_migration import runner
    from flextool.update_flextool.self_update import _migrate_databases

    first = _copy(old_db_template, tmp_path / "a")
    second = _copy(old_db_template, tmp_path / "b")
    real = runner._apply_step
    calls: list[int] = []

    def _fail_once(db, version):
        calls.append(version)
        if len(calls) == 1:
            raise RuntimeError("step exploded")
        real(db, version)

    monkeypatch.setattr(runner, "_apply_step", _fail_once)
    frozen, not_migrated = _migrate_databases([str(first), str(second)])
    assert frozen == [] and len(not_migrated) == 1 and "step exploded" in not_migrated[0]
    assert fz.read_db_version_ro(first) == OLD and fz.read_db_version_ro(second) == FLEXTOOL_DB_VERSION


def test_a_flextool_3_toolbox_project_is_merged_without_a_key_error(tmp_path: Path, monkeypatch) -> None:
    """A FlexTool 3.0 project has ``Import_results`` and ``Plot_results``, which today's project lacks: they stay as
    they are, and ``FlexTool`` takes today's settings (its position is the user's)."""
    from flextool.update_flextool.self_update import migrate_project

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".spinetoolbox").mkdir()
    old = {"project": {"connections": []}, "items": {
        "FlexTool": {"type": "Tool", "x": 1, "y": 2, "specification": "FlexTool3"},
        "Import_results": {"type": "Importer", "x": 3, "y": 4, "specification": "old importer"},
        "Plot_results": {"type": "Tool", "x": 5, "y": 6, "specification": "old plots"}}}
    new = {"project": {"connections": []}, "items": {
        "FlexTool": {"type": "Tool", "x": 9, "y": 9, "specification": "FlexTool"}}}
    (tmp_path / "old.json").write_text(json.dumps(old), encoding="utf-8")
    (tmp_path / "new.json").write_text(json.dumps(new), encoding="utf-8")
    migrate_project(str(tmp_path / "old.json"), str(tmp_path / "new.json"))
    merged = json.loads((tmp_path / "new.json").read_text(encoding="utf-8"))
    assert merged["items"]["FlexTool"] == {"type": "Tool", "x": 1, "y": 2, "specification": "FlexTool"}
    assert merged["items"]["Import_results"] == old["items"]["Import_results"]


def test_the_git_update_keeps_local_edits_and_pulls_fast_forward_only(tmp_path: Path, monkeypatch) -> None:
    """The changed Toolbox project file is put back before ``git pull --ff-only``; a failed pull ends the update
    with 1 and the user's project file as it was.  (The pull itself: ``test_self_update_git_pull.py``.)"""
    from flextool.update_flextool import install_info
    from flextool.update_flextool import self_update as su

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".spinetoolbox").mkdir()
    project = tmp_path / ".spinetoolbox" / "project.json"
    project.write_text('{"the": "user\'s project"}', encoding="utf-8")
    monkeypatch.setattr(install_info, "git_checkout_root", lambda: tmp_path)
    monkeypatch.setattr(install_info, "pull_command", lambda root: (["git", "pull", "--ff-only"], "@{upstream}"))
    commands: list[list[str]] = []

    def _git(argv, **kwargs):
        commands.append(list(argv))
        assert kwargs.get("cwd") == tmp_path
        if argv[:2] == ["git", "restore"]:
            project.write_text('{"the": "shipped project"}', encoding="utf-8")
        returncode = {"diff": 0, "restore": 0, "pull": 1, "rev-parse": 1}[argv[1]]   # (rev-parse: no upstream)
        stdout = ".spinetoolbox/project.json\0" if argv[1] == "diff" else ""
        return subprocess.CompletedProcess(argv, returncode, stdout=stdout, stderr="")

    monkeypatch.setattr(su.subprocess, "run", _git)
    assert su.update_flextool(False) == 1
    assert commands == [["git", "diff", "--name-only", "-z", "HEAD", "--", ".spinetoolbox"],
                        ["git", "restore", "--staged", "--worktree", "--source=HEAD", "--",
                         ".spinetoolbox/project.json"],
                        ["git", "pull", "--ff-only"],
                        ["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"]]
    assert project.read_text(encoding="utf-8") == '{"the": "user\'s project"}'
    assert not (tmp_path / ".spinetoolbox" / "project_temp.json").exists()


def test_an_update_run_from_another_folder_leaves_the_checkouts_project_file(tmp_path: Path, monkeypatch) -> None:
    """The checkout is elsewhere: its project file was not copied, so it is not put back (a changed specification
    file would be); the pull runs."""
    from flextool.update_flextool import install_info
    from flextool.update_flextool import self_update as su

    root, work = tmp_path / "checkout", tmp_path / "work"
    (work / ".spinetoolbox").mkdir(parents=True)
    (work / ".spinetoolbox" / "project.json").write_text("{}", encoding="utf-8")
    root.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(install_info, "git_checkout_root", lambda: root)
    monkeypatch.setattr(install_info, "pull_command", lambda root: (["git", "pull", "--ff-only"], "@{upstream}"))
    commands: list[list[str]] = []

    def _git(argv, **kwargs):
        commands.append(list(argv))
        stdout = ".spinetoolbox/project.json\0" if argv[1] == "diff" else ""
        return subprocess.CompletedProcess(argv, 0 if argv[1] == "diff" else 1, stdout=stdout, stderr="")

    monkeypatch.setattr(su.subprocess, "run", _git)
    assert su.update_flextool(False) == 1
    assert commands == [["git", "diff", "--name-only", "-z", "HEAD", "--", ".spinetoolbox"],
                        ["git", "pull", "--ff-only"],
                        ["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"]]
