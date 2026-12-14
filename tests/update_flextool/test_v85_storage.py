"""Data version 85: storages get their own class.

The rules (from ``specs/release_4.8.0/st1a/spec.md``, not from the code): each node with ``node_type`` ``storage`` in
some alternative becomes storage X (``node_is_the_storage``) with ``storage__node(X, X)``, active where ``node_type``
was storage and inactive where it had another value; ``node_type`` storage becomes balance; the storage values move
per alternative; ``existing`` / ``virtual_unitsize`` become ``unit_size_energy`` / ``number_of_existing_storages``
so that every scenario keeps its unit size and existing capacity, and a scenario that cannot is printed; the storage
values of nodes that are never storages are dropped and printed; ``node__profile`` becomes ``storage__profile``.
A migration that crosses 85 keeps the copy of the file as ``<db>.v<old>.bak`` (never over an existing one).
"""
from __future__ import annotations

import contextlib
import io
import shutil
from pathlib import Path

import pytest
from spinedb_api import Map, to_database

from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.db_migration.v85 import v85_sizes
from flextool.update_flextool.db_handle import open_database_mapping


# --- the size rules, hand-derived ---------------------------------------------------------------------------------

def test_period_map_existing_becomes_unit_size_and_period_counts() -> None:
    """M1: existing {p1: 100, p2: 60}, no virtual_unitsize: unit size 100, counts {p1: 1, p2: 0.6} (0.6 × 100 is
    60.0 exactly), nothing changes."""
    ex = Map(["p1", "p2"], [100.0, 60.0], index_name="period")
    u, n, changed = v85_sizes({}, {"base": ex}, ["base"], {"s": ["base"]})
    assert u == {"base": 100.0}
    assert list(n["base"].indexes) == ["p1", "p2"] and list(n["base"].values) == [1.0, 0.6]
    assert n["base"].index_name == "period"
    assert changed == []


def test_unit_size_in_another_alternative() -> None:
    """M2: base existing 2 (storage); big virtual_unitsize 50.  s1 [base]: unit size 2, capacity 2.  s2 [base, big]:
    unit size 50, capacity 100.  Writes: base u 2, n 1; big u 50, n 2."""
    u, n, changed = v85_sizes({"big": 50.0}, {"base": 2.0}, ["base"],
                              {"s1": ["base"], "s2": ["base", "big"]})
    assert u == {"base": 2.0, "big": 50.0}
    assert n == {"base": 1.0, "big": 2.0}
    assert changed == []


def test_conflicting_forms_are_reported() -> None:
    """M3: base virtual_unitsize 50; hi existing 3.  s1 [base, hi] reads 3 as a count (capacity 150), s2 [hi] as a
    capacity (3).  hi takes the capacity form (u 3, n 1), so s1 changes: unit size 50 -> 3, capacity 150 -> 3."""
    u, n, changed = v85_sizes({"base": 50.0}, {"hi": 3.0}, ["hi"],
                              {"s1": ["base", "hi"], "s2": ["hi"]})
    assert n == {"hi": 1.0}
    assert changed == [("s1", (50.0, 150.0), (3.0, 3.0))]


def test_investment_only_storage_gets_the_fallback_unit_size() -> None:
    u, n, changed = v85_sizes({}, {}, ["base"], {"s": ["base"]})
    assert u == {"base": 1000.0} and n == {} and changed == []


def test_storage_is_off_where_its_node_is_off() -> None:
    """Finding 3 of the review: node_type storage in A, the node switched off in B, balance in C: the storage is on
    in A and off in B and C; an alternative where only the node is switched on writes nothing."""
    from flextool.update_flextool.db_migration.v85 import v85_activity

    assert v85_activity({"A": "storage", "C": "balance"}, {"A": True, "B": False, "D": True}) == {
        "A": True, "B": False, "C": False}


# --- the database step --------------------------------------------------------------------------------------------

def _pv(db, cls, byname, name, alt, value) -> None:
    raw, typ = to_database(value)
    db.add_item("parameter_value", entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                alternative_name=alt, value=raw, type=typ)


@pytest.fixture(scope="module")
def v84_db(tmp_path_factory) -> Path:
    """The v25 template migrated to 84 with: storage node ``bat`` (storage in A, balance in B; existing as a period
    Map; a state profile ``pr``); balance node ``bal`` with ``existing`` 5 and a profile ``pr``; scenarios S1 [A],
    S2 [A, B]."""
    from flextool._resources import package_data_path
    from flextool.update_flextool.initialize_database import initialize_database

    path = tmp_path_factory.mktemp("v84_db") / "v84.sqlite"
    with contextlib.redirect_stdout(io.StringIO()):
        initialize_database(str(package_data_path("schemas/pre_v26/flextool_template_v25.json")), str(path))
        migrate_database(f"sqlite:///{path}", up_to=84)
    with open_database_mapping(f"sqlite:///{path}") as db:
        for alt in ("A", "B"):
            db.add_item("alternative", name=alt)
        for name in ("bat", "bal"):
            db.add_item("entity", entity_class_name="node", name=name)
            db.add_item("entity_alternative", entity_class_name="node", entity_byname=(name,), alternative_name="A",
                        active=True)
        db.add_item("entity", entity_class_name="profile", name="pr")
        for node in ("bat", "bal"):
            db.add_item("entity", entity_class_name="node__profile", entity_byname=(node, "pr"))
        _pv(db, "node__profile", ("bat", "pr"), "profile_method", "A", "upper_limit")
        _pv(db, "node", ("bat",), "node_type", "A", "storage")
        _pv(db, "node", ("bat",), "node_type", "B", "balance")
        _pv(db, "node", ("bat",), "existing", "A", Map(["p1", "p2"], [100.0, 60.0], index_name="period"))
        _pv(db, "node", ("bat",), "invest_cost", "A", 200.0)
        _pv(db, "node", ("bat",), "storage_state_start", "A", 0.5)
        _pv(db, "node", ("bal",), "existing", "A", 5.0)
        db.add_item("entity", entity_class_name="connection", name="ln")
        db.add_item("entity", entity_class_name="group", name="g")
        _pv(db, "connection", ("ln",), "transfer_method", "A", "exact")
        _pv(db, "group", ("g",), "transfer_method", "A", "exact")
        for scen, alts in (("S1", ("A",)), ("S2", ("A", "B"))):
            db.add_item("scenario", name=scen)
            for rank, alt in enumerate(alts, start=1):
                db.add_item("scenario_alternative", scenario_name=scen, alternative_name=alt, rank=rank)
        db.commit_session("v84 storage nodes")
    return path


@pytest.fixture(scope="module")
def migrated(v84_db: Path, tmp_path_factory) -> dict:
    dst = tmp_path_factory.mktemp("v85") / "db.sqlite"
    shutil.copy(v84_db, dst)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        migrate_database(str(dst))
    url = f"sqlite:///{dst}"
    with open_database_mapping(url) as db:
        values = {(pv["entity_class_name"], pv["entity_byname"], pv["parameter_definition_name"],
                   pv["alternative_name"]): pv["parsed_value"] for pv in db.find_parameter_values()}
        entities = {(e["entity_class_name"], e["entity_byname"]) for e in db.get_items("entity")}
        active = {(ea["entity_class_name"], ea["entity_byname"], ea["alternative_name"]): ea["active"]
                  for ea in db.get_items("entity_alternative")}
        node_defs = {d["name"] for d in db.get_items("parameter_definition", entity_class_name="node")}
        members = {lv["parsed_value"] for lv in db.get_items("list_value", parameter_value_list_name="node_type")}
        transfer = {name: {lv["parsed_value"] for lv in db.get_items("list_value", parameter_value_list_name=name)}
                    for name in ("transfer_methods", "transfer_methods_group")}
        classes = {c["name"] for c in db.get_items("entity_class")}
    return {"path": dst, "url": url, "out": out.getvalue(), "values": values, "entities": entities,
            "active": active, "node_defs": node_defs, "members": members, "classes": classes, "transfer": transfer}


def test_storage_node_becomes_a_storage(migrated: dict) -> None:
    v = migrated["values"]
    assert ("storage", ("bat",)) in migrated["entities"]
    assert ("storage__node", ("bat", "bat")) in migrated["entities"]
    assert ("storage", ("bal",)) not in migrated["entities"]
    assert v[("storage", ("bat",), "storage_method", "A")] == "node_is_the_storage"
    assert v[("storage", ("bat",), "invest_cost_energy", "A")] == 200.0
    assert v[("storage", ("bat",), "storage_state_start", "A")] == 0.5
    assert v[("storage", ("bat",), "unit_size_energy", "A")] == 100.0
    count = v[("storage", ("bat",), "number_of_existing_storages", "A")]
    assert list(count.indexes) == ["p1", "p2"] and list(count.values) == [1.0, 0.6]
    assert v[("node", ("bat",), "node_type", "A")] == "balance"
    assert v[("node", ("bat",), "node_type", "B")] == "balance"


def test_storage_is_active_where_node_type_was_storage(migrated: dict) -> None:
    """M5: storage in A (True), balance in B (False)."""
    a = migrated["active"]
    assert a[("storage", ("bat",), "A")] is True
    assert a[("storage", ("bat",), "B")] is False


def test_profiles_move_and_other_values_are_dropped(migrated: dict) -> None:
    """M4 / M5: bat's profile moves; bal's existing and profile are dropped and printed."""
    v = migrated["values"]
    assert v[("storage__profile", ("bat", "pr"), "profile_method", "A")] == "upper_limit"
    assert "node__profile" not in migrated["classes"]
    assert ("storage__profile", ("bal", "pr")) not in migrated["entities"]
    out = migrated["out"]
    assert "node bal (existing)" in out
    assert "state profiles of nodes that are never storage nodes (they had no effect): bal/pr" in out
    assert "cannot give every scenario its old size or activity" not in out


def test_node_loses_its_storage_parameters(migrated: dict) -> None:
    assert not migrated["node_defs"] & {"existing", "virtual_unitsize", "invest_cost", "storage_state_start",
                                        "availability", "constraint_state_coeff"}
    assert "storage" not in migrated["members"]


def test_transfer_method_exact_is_exclusive_mip(migrated: dict) -> None:
    """The connection and group transfer_method value exact is renamed exclusive_mip (list member and values)."""
    v = migrated["values"]
    assert v[("connection", ("ln",), "transfer_method", "A")] == "exclusive_mip"
    assert v[("group", ("g",), "transfer_method", "A")] == "exclusive_mip"
    for members in migrated["transfer"].values():
        assert "exclusive_mip" in members and "exact" not in members


def test_unit_availability_text_describes_the_derated_capacity(v84_db: Path, migrated: dict) -> None:
    """The unit availability description of FlexTool 4.7 said the online variable is multiplied by the availability;
    since 4.7.3 availability derates the built capacity and a unit online keeps its full capacity.  v85 replaces that
    sentence and keeps the rest of the text, the text that v87 lays out in the short form."""
    from flextool.update_flextool.db_migration.v87_layout import V87_DESCRIPTION_LAYOUT
    def text(path: Path) -> str:
        with open_database_mapping(f"sqlite:///{path}") as db:
            return db.item(db.mapped_table("parameter_definition"), entity_class_name="unit",
                           name="availability")["description"]
    old = "For online units, the online variable is multiplied by the availability."
    new = ("For a unit with online variables, availability derates its capacity, not the units online: a unit online "
           "keeps its full capacity and min_load.")
    before, after = text(v84_db), text(migrated["path"])
    assert old in before and new not in before
    laid_from, laid_to = V87_DESCRIPTION_LAYOUT[("unit", "availability")]
    assert laid_from == before.replace(old, new)
    assert after == laid_to


def test_rerun_changes_nothing(migrated: dict) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(migrated["url"])
    with open_database_mapping(migrated["url"]) as db:
        values = {(pv["entity_class_name"], pv["entity_byname"], pv["parameter_definition_name"],
                   pv["alternative_name"]): pv["parsed_value"] for pv in db.find_parameter_values()}
    assert values.keys() == migrated["values"].keys()


# --- the kept copy ------------------------------------------------------------------------------------------------

def _copies(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.name.endswith(".bak"))


def test_migration_keeps_the_copy_and_never_overwrites(v84_db: Path, tmp_path: Path) -> None:
    """B1: <db>.v84.bak is the original byte for byte; a second migration from 84 writes <db>.v84.2.bak; a run on a
    current file makes no copy."""
    dst = tmp_path / "db.sqlite"
    shutil.copy(v84_db, dst)
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(str(dst))
    kept = tmp_path / "db.sqlite.v84.bak"
    assert kept.read_bytes() == v84_db.read_bytes()
    assert not (tmp_path / "db.sqlite.premigration.bak").exists()
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(str(dst))
    assert _copies(tmp_path) == ["db.sqlite.v84.bak"]
    shutil.copy(v84_db, dst)
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(str(dst))
    assert kept.read_bytes() == v84_db.read_bytes()
    assert (tmp_path / "db.sqlite.v84.2.bak").read_bytes() == v84_db.read_bytes()


def test_a_built_file_keeps_no_copy(v84_db: Path, tmp_path: Path) -> None:
    dst = tmp_path / "db.sqlite"
    shutil.copy(v84_db, dst)
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(str(dst), keep_copy=False)
    assert _copies(tmp_path) == []


def test_head_refresh_adds_a_missing_definition(migrated: dict, tmp_path: Path) -> None:
    """A database at the current version without a definition its step adds is refreshed (the definition comes back,
    no value is written): at 87, ``constraint.fee_above``."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.db_migration import head, runner

    dst = tmp_path / "db.sqlite"
    shutil.copy(migrated["path"], dst)
    url = f"sqlite:///{dst}"
    with open_database_mapping(url) as db:
        (pdef,) = db.get_items("parameter_definition", entity_class_name="constraint", name="fee_above")
        db.remove_item("parameter_definition", pdef["id"])
        db.commit_session("a database at the current version without a definition of its step")
    assert head._head_schema_missing_ro(dst)
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(url)
    assert not head._head_schema_missing_ro(dst)
    assert runner._current_version_ro(dst, None) == FLEXTOOL_DB_VERSION
