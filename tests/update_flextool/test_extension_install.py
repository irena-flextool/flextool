"""Installing extensions: a new database with core only, a selection or every extension; adding an extension later;
the introducing data version 88; the migration never adding what an uninstalled extension owns.

Design: ``specs/extensions/design.md`` §4 (adding writes the extension's items from the shipped schema, no history
replayed), §5 (steps run an extension's part only when the list has it; a missing definition of an installed
extension stops the migration; the introducing version marks every extension installed), §11 (the shared adders
re-added definitions; the stale checks compared with the full schema) and §12 (the command-line
default is every extension).  Spec: ``specs/release_4.8.0/ext2/spec.md``.

The extensions are user constraints, reserves, transfer physics and complex investments (``extensions.EXTENSIONS``);
complex investments splits the core list ``invest_methods`` by entry (spec ``specs/release_4.8.0/ext_phase4``).
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sqlite3
from pathlib import Path

import pytest
from spinedb_api import to_database

from flextool._resources import package_data_path
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import FlexToolMigrationError, migrate_database
from flextool.update_flextool.db_migration.head import schema_differs_ro
from flextool.update_flextool.extensions import (
    FIRST_VERSION,
    METADATA_PREFIX,
    add_extensions,
    extension_names,
    read_installed,
)
from flextool.update_flextool.initialize_database import initialize_database

UC = "user_constraints"
RES = "reserves"
TP = "transfer_physics"
CI = "complex_investments"
ST = "stochastics"
CS = "complex_solves"
SCHEMA = package_data_path("schemas/spinedb_schema.json")


def _every(version: int) -> dict[str, str]:
    """The installed-list rows of a database with every extension, written at *version*."""
    return {METADATA_PREFIX + name: str(version) for name in (CI, CS, RES, ST, TP, UC)}


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _schema_of(path: Path) -> dict[str, set]:
    """Classes, definitions ``(class, name)``, list members ``(list, stored value)`` and parameter groups."""
    con = sqlite3.connect(path)
    try:
        return {
            "classes": {r[0] for r in con.execute("SELECT name FROM entity_class")},
            "definitions": set(con.execute("SELECT c.name, d.name FROM parameter_definition d "
                                           "JOIN entity_class c ON c.id = d.entity_class_id")),
            "members": set(con.execute("SELECT l.name, v.value FROM list_value v "
                                       "JOIN parameter_value_list l ON l.id = v.parameter_value_list_id")),
            "groups": {r[0] for r in con.execute("SELECT name FROM parameter_group")},
        }
    finally:
        con.close()


def _schema_rows(path: Path) -> dict[str, set]:
    """Every field of the classes, definitions (``model.version`` apart), types, list members and groups."""
    con = sqlite3.connect(path)
    try:
        defs = set(con.execute(
            "SELECT c.name, d.name, d.default_value, d.default_type, d.description, l.name, g.name "
            "FROM parameter_definition d JOIN entity_class c ON c.id = d.entity_class_id "
            "LEFT JOIN parameter_value_list l ON l.id = d.parameter_value_list_id "
            "LEFT JOIN parameter_group g ON g.id = d.parameter_group_id"))
        return {
            "classes": set(con.execute("SELECT name, description FROM entity_class")),
            "definitions": {row for row in defs if row[:2] != ("model", "version")},
            "version": {row for row in defs if row[:2] == ("model", "version")},
            "types": set(con.execute("SELECT c.name, d.name, t.type, t.rank FROM parameter_type t "
                                     "JOIN parameter_definition d ON d.id = t.parameter_definition_id "
                                     "JOIN entity_class c ON c.id = d.entity_class_id")),
            "members": set(con.execute("SELECT l.name, v.value, v.\"index\" FROM list_value v "
                                       "JOIN parameter_value_list l ON l.id = v.parameter_value_list_id")),
            "groups": set(con.execute("SELECT name, color, priority FROM parameter_group")),
        }
    finally:
        con.close()


def _metadata(path: Path) -> dict[str, str]:
    con = sqlite3.connect(path)
    try:
        return {name: value for name, value in con.execute("SELECT name, value FROM metadata")
                if name.startswith(METADATA_PREFIX)}
    finally:
        con.close()


@pytest.fixture(scope="module")
def full_db(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("ext_full") / "full.sqlite"
    _quiet(initialize_database, str(SCHEMA), str(path))
    return path


@pytest.fixture(scope="module")
def core_db(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("ext_core") / "core.sqlite"
    _quiet(initialize_database, str(SCHEMA), str(path), extensions=())
    return path


def _copy(src: Path, tmp_path: Path, name: str = "db.sqlite") -> Path:
    dst = tmp_path / name
    shutil.copy(src, dst)
    return dst


def test_new_database_has_every_extension_by_default(full_db) -> None:
    assert extension_names() == (CI, CS, RES, ST, TP, UC)
    assert _metadata(full_db) == _every(FLEXTOOL_DB_VERSION)
    have = _schema_of(full_db)
    assert {"constraint", "reserve", "upDown", "reserve__upDown__storage"} <= have["classes"]
    assert {("unit", "constraint_capacity_coeff"), ("group", "non_synchronous_limit"), ("connection", "reactance"),
            ("group", "transfer_method")} <= have["definitions"]
    assert schema_differs_ro(full_db) is False


def test_core_only_database_lacks_the_user_constraint_items(core_db) -> None:
    have = _schema_of(core_db)
    assert "constraint" not in have["classes"]
    assert not {d for d in have["definitions"] if d[0] == "constraint" or d[1].startswith("constraint_")}
    assert not {m for m in have["members"] if m[0] in ("senses", "constraint_period_methods")}
    assert "constraint" not in have["groups"]  # the group whose definitions are all user constraints
    # nor reserves nor transfer physics
    assert not {"reserve", "upDown", "reserve__upDown__group", "reserve__upDown__storage"} & have["classes"]
    assert not {("group", "non_synchronous_limit"), ("storage", "is_non_synchronous"), ("connection", "reactance"),
                ("group", "transfer_method"), ("group", "base_MVA")} & have["definitions"]
    assert not {m for m in have["members"] if m[0] in ("reserve_methods", "transfer_methods_group", "has_DC")}
    assert "reserve" not in have["groups"]
    # core stays
    assert {("unit", "efficiency"), ("node", "inflow"), ("model", "version"), ("connection", "transfer_method"),
            ("connection", "is_DC"), ("group", "has_inertia")} <= have["definitions"]
    assert any(m[0] == "transfer_methods" for m in have["members"])  # the connection's list stays
    assert _metadata(core_db) == {}
    # not stale: it matches core + its (empty) installed list
    assert schema_differs_ro(core_db) is False


#: The ``invest_methods`` entries of a core-only database, in their order: plain investment (design §12).
CORE_INVEST_METHODS = ["not_allowed", "invest_no_limit", "invest_period", "invest_total", "invest_period_total"]
#: The entries complex investments adds after them.
CI_INVEST_METHODS = ["retire_no_limit", "retire_period", "retire_total", "retire_period_total", "invest_retire_no_limit",
                     "invest_retire_period", "invest_retire_total", "invest_retire_period_total", "cumulative_limits"]


def _list_entries(path: Path, name: str) -> list[str]:
    """The entries of the value list *name* of the database at *path*, in their index order."""
    from spinedb_api import from_database

    con = sqlite3.connect(path)
    try:
        return [from_database(value, typ) for value, typ in con.execute(
            "SELECT v.value, v.type FROM list_value v JOIN parameter_value_list l ON l.id = v.parameter_value_list_id "
            "WHERE l.name = ? ORDER BY v.\"index\"", (name,))]
    finally:
        con.close()


def test_core_only_database_has_plain_investment_only(core_db, full_db, tmp_path) -> None:
    """A core-only database keeps the plain-investment entries of ``invest_methods`` (with the core defaults) and
    none of the complex-investment items; adding the extension appends the other entries in the shipped order and
    gives every field of the full database."""
    assert _list_entries(core_db, "invest_methods") == CORE_INVEST_METHODS
    have = _schema_of(core_db)
    assert not {m for m in have["members"] if m[0] in ("group_invest_methods", "lifetime_methods",
                                                      "end_of_life_methods", "construction_lead_time_methods",
                                                      "capacity_margin_methods", "energy_margin_methods")}
    assert not {("unit", "lifetime_method"), ("unit", "retire_max_total"), ("storage", "payback_time"),
                ("group", "invest_method"), ("group", "capacity_margin_method"), ("node", "energy_margin_method"),
                ("connection", "cumulative_max_capacity"), ("unit", "age_at_model_start"),
                ("storage", "build_year"), ("model", "start_year")} & have["definitions"]
    assert {("unit", "invest_method"), ("unit", "invest_max_total"), ("unit", "lifetime_technical"),
            ("storage", "invest_max_period"), ("solve", "invest_periods")} <= have["definitions"]
    assert "investment" in have["groups"] and "retirement" not in have["groups"]
    assert _list_entries(full_db, "invest_methods") == CORE_INVEST_METHODS + CI_INVEST_METHODS

    path = _copy(core_db, tmp_path)
    assert _quiet(add_extensions, str(path), [CI]) == {CI}
    assert _list_entries(path, "invest_methods") == CORE_INVEST_METHODS + CI_INVEST_METHODS
    with_ci = tmp_path / "ci.sqlite"
    _quiet(initialize_database, str(SCHEMA), str(with_ci), extensions=(CI,))

    def fields(db_path: Path) -> dict[str, set]:  # a list default is a row id, which differs between databases
        rows = {k: v for k, v in _schema_rows(db_path).items() if k != "version"}
        rows["definitions"] = {row[:2] + (None,) + row[3:] if row[3] == "list_value_ref" else row
                               for row in rows["definitions"]}
        return rows

    assert fields(path) == fields(with_ci)


def test_core_only_database_has_no_stochastics_or_complex_solves(core_db, full_db, tmp_path) -> None:
    """A core-only database keeps rolling and nested solves (with the plans an upper solve hands down) and the plain
    storage bindings, and has none of the stochastic or complex-solve items; adding them gives the shipped entries of
    ``storage_binding_methods`` in the shipped order."""
    have = _schema_of(core_db)
    assert not {("solve", "stochastic_branches"), ("solve", "dispatch_realization_method"),
                ("solve", "invest_solve_branching_method"), ("group", "include_stochastics"),
                ("solve", "decomposition"), ("solve", "benders_max_iter"), ("group", "decomposition_method"),
                ("timeset", "representative_period_weights"), ("solve", "representative_period_storage_window"),
                ("group", "use_for_representative_periods"), ("solve", "reduce_system_detail_method"),
                ("solve", "reduce_unit_detail_method")} & have["definitions"]
    assert {("solve", "contains_solves"), ("solve", "solve_mode"), ("solve", "rolling_solve_horizon"),
            ("solve", "realized_periods"), ("solve", "plans_to_lower_solve_periods"),
            ("storage", "storage_nested_method"), ("group", "co2_max_nested_method"),
            ("timeset", "timeset_weights")} <= have["definitions"]
    assert not {m for m in have["members"] if m[0] in ("dispatch_realization_methods", "invest_solve_branching_methods",
                                                      "decomposition_schemes", "decomposition_methods",
                                                      "reduce_system_detail_methods", "reduce_unit_detail_methods")}
    full_binding = _list_entries(full_db, "storage_binding_methods")
    assert _list_entries(core_db, "storage_binding_methods") == [v for v in full_binding
                                                                 if not v.endswith("_blended_weights")]
    path = _copy(core_db, tmp_path)
    assert _quiet(add_extensions, str(path), [CS, ST]) == {CS, ST}
    assert _list_entries(path, "storage_binding_methods") == full_binding


def test_representative_periods_tool_installs_complex_solves(core_db, tmp_path, capsys) -> None:
    """The representative-periods tool writes ``representative_period_weights`` into a core-only database: it first
    installs complex solves and says so."""
    from spinedb_api import Map

    from flextool.representative_periods.preprocess import _write_results_to_db
    path = _copy(core_db, tmp_path)
    _write_results_to_db(f"sqlite:///{path.as_posix()}", "rp", "rp_alt", "y2020",
                         Map(["t0001"], [24.0]), Map(["t0001"], [Map(["t0001"], [1.0])]), {})
    assert "Installed the extension Complex solves (complex_solves): the representative periods need it." in (
        capsys.readouterr().out)
    with open_database_mapping(f"sqlite:///{path.as_posix()}") as db:
        assert read_installed(db) == {CS}
        assert [v["entity_name"] for v in db.get_items("parameter_value")
                if v["parameter_definition_name"] == "representative_period_weights"] == ["rp"]


def test_representative_periods_tool_asks_to_migrate_a_database_without_the_definition(full_db, tmp_path) -> None:
    """A database at an older data version that lacks ``representative_period_weights`` (before data version 77)
    stops the tool with the command that migrates it; nothing is written."""
    from spinedb_api import Map

    from flextool.representative_periods.preprocess import _write_results_to_db
    path = _copy(full_db, tmp_path)
    url = f"sqlite:///{path.as_posix()}"
    with open_database_mapping(url) as db:
        version = db.get_item("parameter_definition", entity_class_name="model", name="version")
        raw, value_type = to_database(76.0)
        db.update_item("parameter_definition", id=version["id"], default_value=raw, default_type=value_type)
        db.remove_item("parameter_definition", db.get_item("parameter_definition", entity_class_name="timeset",
                                                          name="representative_period_weights")["id"])
        db.commit_session("as before data version 77")
    with pytest.raises(RuntimeError, match="data version 76.*flextool-migrate-database"):
        _write_results_to_db(url, "rp", "rp_alt", "y2020", Map(["t0001"], [24.0]),
                             Map(["t0001"], [Map(["t0001"], [1.0])]), {})
    with open_database_mapping(url) as db:
        assert not db.get_items("parameter_value")


def test_selection_for_a_data_template_is_refused(tmp_path) -> None:
    template = package_data_path("schemas/canonical_databases/howto_demand.json")
    with pytest.raises(ValueError, match="selection"):
        _quiet(initialize_database, str(template), str(tmp_path / "x.sqlite"), extensions=())


def test_unknown_extension_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="no_such"):
        _quiet(initialize_database, str(SCHEMA), str(tmp_path / "x.sqlite"), extensions=("no_such",))


def test_full_database_with_its_list_removed_is_stale(full_db, tmp_path) -> None:
    """The list decides, not the items: a database at the current version with the user-constraint items but no
    list entry has items its list does not explain."""
    path = _copy(full_db, tmp_path)
    con = sqlite3.connect(path)
    try:
        con.execute("DELETE FROM metadata WHERE name LIKE ?", (METADATA_PREFIX + "%",))
        con.commit()
    finally:
        con.close()
    assert schema_differs_ro(path) is True


def test_adding_the_extension_gives_the_full_schema(core_db, full_db, tmp_path) -> None:
    path = _copy(core_db, tmp_path)
    added = _quiet(add_extensions, str(path), [UC])
    assert added == {UC}
    assert _metadata(path) == {METADATA_PREFIX + UC: str(FLEXTOOL_DB_VERSION)}
    assert schema_differs_ro(path) is False
    assert _quiet(add_extensions, str(path), [RES, TP, CI, ST, CS]) == {RES, TP, CI, ST, CS}
    assert _schema_of(path) == _schema_of(full_db)
    assert _metadata(path) == _every(FLEXTOOL_DB_VERSION)
    assert schema_differs_ro(path) is False
    before = _schema_of(path)
    assert _quiet(add_extensions, str(path), [UC]) == set()  # already installed: nothing to do
    assert _schema_of(path) == before


def test_adding_keeps_an_edited_description(core_db, tmp_path) -> None:
    """A definition the database already has (here a user-constraint coefficient a user re-created with his own
    text) keeps its fields."""
    path = _copy(core_db, tmp_path)
    with open_database_mapping(f"sqlite:///{path}") as db:
        db.add_parameter_definition(entity_class_name="unit", name="constraint_capacity_coeff", description="mine")
        db.commit_session("hand edit")
    _quiet(add_extensions, str(path), [UC])
    con = sqlite3.connect(path)
    try:
        (text,) = con.execute("SELECT d.description FROM parameter_definition d JOIN entity_class c "
                              "ON c.id = d.entity_class_id WHERE c.name = 'unit' "
                              "AND d.name = 'constraint_capacity_coeff'").fetchone()
    finally:
        con.close()
    assert text == "mine"


def test_adding_refuses_an_older_database(core_db, tmp_path) -> None:
    path = _copy(core_db, tmp_path)
    with open_database_mapping(f"sqlite:///{path}") as db:
        pdef = db.get_item("parameter_definition", entity_class_name="model", name="version")
        value, typ = to_database(float(FLEXTOOL_DB_VERSION - 1))
        db.update_item("parameter_definition", id=pdef["id"], default_value=value, default_type=typ)
        db.commit_session("older")
    with pytest.raises(ValueError, match="migrate"):
        _quiet(add_extensions, str(path), [UC])


#: The definitions the market part of step 88 adds or changes (the description; for the startup methods and
#: ``dispatch_realization_method`` also the default that named a removed member, none in the shipped schema).
V88_MARKET_DEFINITIONS = {("solve", "market_stages"), ("solve", "decision_offset"), ("solve", "lead_time"),
                          ("solve", "fixing_duration"), ("solve", "fixes"), ("solve", "solve_mode"),
                          ("solve", "dispatch_realization_method"), ("unit", "startup_method"),
                          ("connection", "startup_method"), ("reserve", "realization_release_method")}
#: The list members it adds and removes, ``(list, value)``.
V88_MARKET_ADDED = {("solve_mode", "market_design"), ("realization_release_methods", "keep"),
                    ("realization_release_methods", "release")}
V88_MARKET_REMOVED = {("startup_methods", "linear_fix_in_uc"), ("startup_methods", "integer_fix_in_uc"),
                      ("dispatch_realization_methods", "separate_dispatch")}


def _members(rows: dict[str, set]) -> set[tuple[str, str]]:
    """``(list, value)`` of the list members of :func:`_schema_rows` (without the stored index)."""
    return {(name, json.loads(value)) for name, value, _index in rows["members"]}


def test_upgrade_marks_every_extension_installed(v86_schema_db_url, tmp_path) -> None:
    """A database of an earlier version (here 86, through 87) gets every extension, written at data version 88,
    and the full schema: an existing user sees no change.  The marking itself changes no class, definition (with its
    default, type and description), list member or group; the rest of step 88 changes only the market items."""
    from flextool.update_flextool.db_migration.common import _commit_step
    from flextool.update_flextool.db_migration.v88 import _v88_mark_installed

    path = _copy(Path(v86_schema_db_url.removeprefix("sqlite:///")), tmp_path)
    _quiet(migrate_database, str(path), up_to=FIRST_VERSION - 1, keep_copy=False)
    at_87 = _schema_rows(path)
    marked = tmp_path / "marked.sqlite"
    shutil.copy(path, marked)
    with open_database_mapping(f"sqlite:///{marked}") as db:
        _v88_mark_installed(db)
        _commit_step(db, "marking")
    assert _metadata(marked) == _every(FIRST_VERSION)
    assert _schema_rows(marked) == at_87
    _quiet(migrate_database, str(path), up_to=FIRST_VERSION, keep_copy=False)
    assert _metadata(path) == _every(FIRST_VERSION)
    rows = _schema_rows(path)
    for key in ("classes", "groups"):
        assert rows[key] == at_87[key]
    assert {row[:2] for row in rows["definitions"] ^ at_87["definitions"]} == V88_MARKET_DEFINITIONS
    assert {row[:2] for row in rows["types"] ^ at_87["types"]} == V88_MARKET_DEFINITIONS - {
        ("solve", "solve_mode"), ("solve", "dispatch_realization_method"), ("unit", "startup_method"),
        ("connection", "startup_method")}
    assert _members(rows) - _members(at_87) == V88_MARKET_ADDED
    assert _members(at_87) - _members(rows) == V88_MARKET_REMOVED
    _quiet(migrate_database, str(path), keep_copy=False)
    assert schema_differs_ro(path) is False


def test_migration_on_a_core_only_database_adds_nothing(core_db, tmp_path) -> None:
    """Guard: every step after the introducing version 88 (none yet at 88; step 88 itself never runs on a database
    that records its extensions) and a whole migration leave a core-only
    database's schema as it is."""
    from flextool.update_flextool.db_migration.common import _commit_step
    from flextool.update_flextool.db_migration.runner import _apply_step

    path = _copy(core_db, tmp_path)
    before = _schema_of(path)
    with open_database_mapping(f"sqlite:///{path}") as db:
        for version in range(FIRST_VERSION + 1, FLEXTOOL_DB_VERSION + 1):
            _quiet(_apply_step, db, version)
        _commit_step(db, "guard")
    assert _schema_of(path) == before
    _quiet(migrate_database, str(path), keep_copy=False)
    assert _schema_of(path) == before
    assert _metadata(path) == {}


def test_shared_adders_skip_uninstalled_items(core_db, tmp_path) -> None:
    """The adders later steps use: a user-constraint definition, list member or group is not written into a
    database whose list lacks user constraints."""
    from flextool.update_flextool.db_migration.common import (
        _append_list_members,
        _commit_step,
        _ensure_parameter_group,
        _upsert_definition,
        add_parameters_manual,
        add_value_list_manual,
    )

    path = _copy(core_db, tmp_path)
    before = _schema_of(path)
    with open_database_mapping(f"sqlite:///{path}") as db:
        _upsert_definition(db, FLEXTOOL_DB_VERSION + 1, "unit", "constraint_capacity_coeff", description="x")
        _append_list_members(db, "senses", ["equal"])
        _ensure_parameter_group(db, "constraint", "a36784", 70)
        _quiet(add_parameters_manual, db, [["unit", "constraint_online_coeff", None, None, "x"]])
        _quiet(add_value_list_manual, db, [["senses", "less_than"]])
        _commit_step(db, "adders")
    assert _schema_of(path) == before


def test_missing_definition_of_installed_extension_stops(full_db, tmp_path) -> None:
    from flextool.update_flextool.db_migration.common import extension_installed

    path = _copy(full_db, tmp_path)
    with open_database_mapping(f"sqlite:///{path}") as db:
        assert extension_installed(db, UC, requires=[("constraint", "sense")]) is True
        db.remove_item("parameter_definition",
                       db.get_item("parameter_definition", entity_class_name="constraint", name="sense")["id"])
        with pytest.raises(FlexToolMigrationError, match="constraint.sense"):
            extension_installed(db, UC, requires=[("constraint", "sense")])


def test_core_only_part_is_skipped(core_db, tmp_path) -> None:
    from flextool.update_flextool.db_migration.common import extension_installed

    path = _copy(core_db, tmp_path)
    with open_database_mapping(f"sqlite:///{path}") as db:
        assert extension_installed(db, UC, requires=[("constraint", "sense")]) is False
        assert read_installed(db) == frozenset()


def test_command_line_creates_lists_and_adds(tmp_path, capsys) -> None:
    """``flextool-extensions``: ``new`` gives every extension unless ``--core-only`` (design §12), ``list`` marks
    what the database has, ``add`` adds it, ``add`` of an unknown name is refused by the parser."""
    from flextool.cli.cmd_extensions import main

    every, core = tmp_path / "every.sqlite", tmp_path / "core.sqlite"
    assert _quiet(main, ["new", str(every)]) == 0
    assert _metadata(every) == _every(FLEXTOOL_DB_VERSION)
    assert _quiet(main, ["new", str(core), "--core-only"]) == 0
    assert _metadata(core) == {}
    assert _quiet(main, ["new", str(core)]) == 1  # exists
    capsys.readouterr()
    assert main(["list", str(core)]) == 0
    assert f"[ ] {UC}" in capsys.readouterr().out
    assert _quiet(main, ["add", str(core), UC, RES, TP, CI, ST, CS]) == 0
    assert main(["list", str(core)]) == 0
    assert f"[x] {UC}" in capsys.readouterr().out
    assert _schema_of(core) == _schema_of(every)
    with pytest.raises(SystemExit):
        main(["add", str(core), "no_such"])


def test_selection_flags_of_initialize_database(tmp_path) -> None:
    import argparse

    from flextool.update_flextool.extensions import add_selection_arguments, selection_from_args

    parser = argparse.ArgumentParser()
    add_selection_arguments(parser)
    assert selection_from_args(parser.parse_args([])) is None
    assert selection_from_args(parser.parse_args(["--core-only"])) == ()
    assert selection_from_args(parser.parse_args(["--extensions", UC])) == (UC,)
    with pytest.raises(SystemExit):
        parser.parse_args(["--core-only", "--extensions", UC])


def test_unknown_listed_extension_is_stale(full_db, tmp_path) -> None:
    path = _copy(full_db, tmp_path)
    with open_database_mapping(f"sqlite:///{path}") as db:
        db.add_item("metadata", name=METADATA_PREFIX + "from_a_newer_flextool", value="99")
        db.commit_session("newer")
    assert schema_differs_ro(path) is True


@pytest.mark.parametrize("selection", [(), (RES,)])
def test_matpower_import_always_installs_transfer_physics(tmp_path, selection) -> None:
    """``flextool-read-matpower`` writes DC power-flow values (``reactance``, ``base_MVA``, ``reference_node``, the
    group's ``transfer_method``), so the database gets transfer physics whatever the selection."""
    from flextool.process_inputs.read_matpower import (
        MatpowerBranch, MatpowerBus, MatpowerCase, MatpowerGen, create_flextool_db_from_matpower,
    )

    case = MatpowerCase(
        name="two_bus", base_mva=100.0,
        buses=[MatpowerBus(1, 3, 0.0, 0.0), MatpowerBus(2, 1, 50.0, 0.0)],
        generators=[MatpowerGen(1, 100.0, 0.0, 1, [0.0, 20.0, 0.0])],
        branches=[MatpowerBranch(1, 2, 0.0, 0.1, 80.0, 0.0, 1)])
    path = tmp_path / "case.sqlite"
    _quiet(create_flextool_db_from_matpower, case, str(path), extensions=selection)
    assert {name[len(METADATA_PREFIX):] for name in _metadata(path)} == {TP, *selection}
    with open_database_mapping(f"sqlite:///{path}") as db:
        values = {(v["entity_class_name"], v["parameter_definition_name"]) for v in db.get_items("parameter_value")}
    assert {("connection", "reactance"), ("group", "base_MVA"), ("group", "transfer_method")} <= values


def test_leaving_out_extensions_of_a_new_database(full_db, tmp_path) -> None:
    """``remove_from_new`` on a database with every extension and no data gives the schema of one created with the
    rest; it refuses an extension whose items hold data."""
    from flextool.update_flextool.extensions import ExtensionInstallError, remove_from_new

    path = _copy(full_db, tmp_path)
    with open_database_mapping(f"sqlite:///{path}") as db:
        assert remove_from_new(db, [RES, TP, CI, ST, CS]) == {RES, TP, CI, ST, CS}
        db.commit_session("left out")
    expected = tmp_path / "uc.sqlite"
    _quiet(initialize_database, str(SCHEMA), str(expected), extensions=(UC,))
    assert _schema_of(path) == _schema_of(expected)
    # every field too (a list default is a row id, which differs between the two databases): the description of
    # connection.startup_method no longer names dc_power_flow_with_angles
    def fields(db_path: Path) -> dict[str, set]:
        rows = {k: v for k, v in _schema_rows(db_path).items() if k != "version"}
        rows["definitions"] = {row[:2] + (None,) + row[3:] if row[3] == "list_value_ref" else row
                               for row in rows["definitions"]}
        return rows

    assert fields(path) == fields(expected)
    assert _metadata(path) == {METADATA_PREFIX + UC: str(FLEXTOOL_DB_VERSION)}
    assert schema_differs_ro(path) is False

    held = _copy(full_db, tmp_path, "held.sqlite")
    with open_database_mapping(f"sqlite:///{held}") as db:
        db.add_entity(entity_class_name="reserve", entity_byname=("primary",))
        db.commit_session("data")
        with pytest.raises(ExtensionInstallError, match="reserve primary"):
            remove_from_new(db, [RES])
