"""Database extensions in the Excel round trip: an export writes only the sheets of the parameters the database
has and carries its installed list; an import gives the database the workbook's extensions, and installs (and says
so) an extension whose values the workbook holds.

Design: ``specs/extensions/design.md`` §3 (the installed list survives the Excel round trip), §7 (an input with
values of an extension the database lacks installs it and says so in the log) and §8 (export writes only the sheets
whose parameters the database has).  Spec: ``specs/release_4.8.0/ext3/spec.md``.

Hand-derived expectations, from ``extensions.EXTENSIONS`` (user constraints: the ``constraint`` class and every
``constraint_*_coeff``):
- a core-only database has no definition named ``constraint*`` and no ``constraint`` class, so its workbook has no
  sheet that names one (the per-class sheets follow the database; the ``unpack_map_params`` sheets
  ``unit_constraint_c``, ``storage_constraint_c`` ... must too) and no ``flextool_extension`` row;
- a database with every extension writes the rows ``flextool_extension:<name>`` (complex_investments, reserves,
  transfer_physics, user_constraints) with the data version they were written at (88), and its workbook comes back
  with all four; the core-only one comes back core only;
- the unit ``u`` with ``constraint_capacity_coeff`` (``c1`` | 2) in alternative ``Base``: imported from a workbook
  that lists no extension, the target gets user constraints, the log line names the ``constraint`` class (the entity
  ``c1``) and ``unit.constraint_capacity_coeff``, and the value is there.
- a workbook of FlexTool 4.8.0 or 4.8.1 (data versions 88 and 89) lists its extensions too: its database keeps that
  choice through the upgrade (:func:`older`), whichever way it is imported: the window's three ways and
  ``flextool-read-tabular-input`` share the import plan, and the command without an upgrade refuses it.
"""
from __future__ import annotations

import shutil
import sqlite3
from dataclasses import replace
from pathlib import Path

import openpyxl
import pytest
from spinedb_api import Map, to_database

from flextool._resources import package_data_path
from flextool.process_inputs import detect_excel_format
from flextool.process_inputs.workbook_import import import_workbook
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.extensions import METADATA_PREFIX
from flextool.update_flextool.initialize_database import initialize_database
from flextool.update_flextool.shipped_defaults import default_differences

from tests._support.older_workbook import as_workbook_of
from tests.db_utils import plain
from tests.update_flextool._rerun import diff, restamp_file, snapshot

UC = "user_constraints"
EVERY = frozenset({"complex_investments", "complex_solves", "reserves", "stochastics", "transfer_physics", UC})
SCHEMA = package_data_path("schemas/spinedb_schema.json")


def _db(path: Path, extensions=None, coeff: bool = False) -> str:
    initialize_database(str(SCHEMA), str(path), extensions=extensions)
    url = f"sqlite:///{path.as_posix()}"
    with open_database_mapping(url) as db:
        if not db.get_alternative_items(name="Base"):
            db.add_alternative(name="Base")
        db.add_entity(entity_class_name="unit", entity_byname=("u",))
        if coeff:
            db.add_entity(entity_class_name="constraint", entity_byname=("c1",))
            value, type_ = to_database(Map(["c1"], [2.0], index_name="constraint"))
            db.add_parameter_value(entity_class_name="unit", entity_byname=("u",),
                                   parameter_definition_name="constraint_capacity_coeff", alternative_name="Base",
                                   value=value, type=type_)
        db.commit_session("data")
    return url


def _export(url: str, xlsx: Path) -> Path:
    from flextool.export_to_tabular.export_to_excel import export_to_excel

    export_to_excel(url, str(xlsx), include_advanced=True)
    return xlsx


def _sheet_texts(xlsx: Path) -> dict[str, set[str]]:
    """Every text cell of the first 12 rows of each sheet (where the definitions are), and the sheet names."""
    wb = openpyxl.load_workbook(xlsx, data_only=True)
    try:
        return {name: {str(v) for row in wb[name].iter_rows(max_row=12, values_only=True) for v in row
                       if isinstance(v, str)} for name in wb.sheetnames}
    finally:
        wb.close()


def _installed(path: Path) -> dict[str, str]:
    con = sqlite3.connect(path)
    try:
        return {n[len(METADATA_PREFIX):]: v for n, v in con.execute("SELECT name, value FROM metadata")
                if n.startswith(METADATA_PREFIX)}
    finally:
        con.close()


def _classes(path: Path) -> set[str]:
    con = sqlite3.connect(path)
    try:
        return {r[0] for r in con.execute("SELECT name FROM entity_class")}
    finally:
        con.close()


@pytest.fixture(scope="module")
def workbooks(tmp_path_factory) -> dict[str, Path]:
    folder = tmp_path_factory.mktemp("ext_wb")
    out = {}
    for name, extensions in (("core", ()), ("full", None)):
        url = _db(folder / f"{name}.sqlite", extensions, coeff=extensions is None)
        out[name] = _export(url, folder / f"{name}.xlsx")
    return out


def test_core_only_export_has_no_extension_sheet_or_row(workbooks) -> None:
    texts = _sheet_texts(workbooks["core"])
    named = {sheet for sheet, cells in texts.items()
             if sheet.startswith(("constraint", "unit_constraint", "storage_constraint", "connection_constraint",
                                  "unit_node_constraint", "connection_node_constraint"))
             or any(c.startswith("constraint_") and c.endswith("_coeff") for c in cells)}
    assert named == set()
    assert not any(METADATA_PREFIX in c for cells in texts.values() for c in cells)


def test_full_export_carries_the_installed_list(workbooks) -> None:
    texts = _sheet_texts(workbooks["full"])
    assert "unit_constraint_c" in texts
    info = detect_excel_format(workbooks["full"])
    assert info.version == FLEXTOOL_DB_VERSION and info.extensions == EVERY
    assert detect_excel_format(workbooks["core"]).extensions == frozenset()


@pytest.mark.parametrize("name, installed", [("core", {}), ("full", dict.fromkeys(EVERY, str(FLEXTOOL_DB_VERSION)))])
def test_round_trip_keeps_the_extensions(workbooks, tmp_path, name, installed) -> None:
    target = tmp_path / "back.sqlite"
    import_workbook(workbooks[name], target)
    assert _installed(target) == installed
    assert ("constraint" in _classes(target)) is bool(installed)


def _drop_extension_rows(src: Path, dst: Path) -> None:
    wb = openpyxl.load_workbook(src)
    try:
        for sheet, column in (("navigate", 6), ("version", 1)):
            if sheet in wb.sheetnames:
                ws = wb[sheet]
                for row in range(1, ws.max_row + 1):
                    if str(ws.cell(row=row, column=column).value or "").startswith(METADATA_PREFIX):
                        ws.cell(row=row, column=column).value = None
                        ws.cell(row=row, column=column + 1).value = None
        wb.save(dst)
    finally:
        wb.close()


def test_values_of_an_uninstalled_extension_install_it(workbooks, tmp_path, capfd) -> None:
    xlsx = tmp_path / "no_list.xlsx"
    _drop_extension_rows(workbooks["full"], xlsx)
    assert detect_excel_format(xlsx).extensions == frozenset()   # the database starts core only
    target = tmp_path / "back.sqlite"
    import_workbook(xlsx, target)
    out = capfd.readouterr().out
    assert ("Installed the extension User constraints (user_constraints): the workbook has data of constraint, "
            "unit.constraint_capacity_coeff.") in out
    assert _installed(target) == {UC: str(FLEXTOOL_DB_VERSION)}
    url = f"sqlite:///{target.as_posix()}"
    with open_database_mapping(url) as db:
        (value,) = [v["parsed_value"] for v in db.get_items("parameter_value")
                    if v["parameter_definition_name"] == "constraint_capacity_coeff"]
    assert list(value.indexes) == ["c1"] and list(value.values) == [2.0]


def _fee_ladder(price: float) -> Map:
    return Map(["1", "2"], [Map(["price", "quantity"], [price, 100.0]), Map(["price", "quantity"], [2.0 * price, float("inf")])], index_name="tier")


#: Data, most of it with another name or meaning at data versions 88 and 89 (the CO2 limits, their fee ladders, the shares of
#: a unit's output): ``(class, entity, parameter, value)``.
_OLDER = [("group", ("g",), "co2_method", "annual"), ("group", ("g",), "co2_max_annual", 5.0),
          ("unit__outputNode", ("u", "n"), "max_share_of_capacity", 0.8), ("profile", ("p",), "profile", 0.5),
          ("reserve__upDown__group", ("primary", "up", "g"), "reservation", 10.0),
          ("unit__outputNode", ("u", "n"), "min_share_of_min_load", 0.5),
          ("group", ("h",), "co2_method", "price_annual_cumulative"), ("group", ("h",), "co2_price", 3.0),
          ("group", ("h",), "co2_max_annual", Map(["p2030", "p2040"], [2e6, 1e6], index_name="period")),
          ("group", ("h",), "co2_max_cumulative", 5e6), ("group", ("h",), "fee_above_co2_max_annual", _fee_ladder(60.0)),
          ("group", ("h",), "fee_above_co2_max_cumulative", _fee_ladder(65.0))]
_LINKS = [("node", ("n",)), ("group", ("g",)), ("group", ("h",)), ("connection", ("c",)), ("profile", ("p",)),
          ("unit__outputNode", ("u", "n")), ("connection__profile", ("c", "p")), ("reserve", ("primary",)),
          ("reserve__upDown__group", ("primary", "up", "g")), ("reserve__upDown__unit__node", ("primary", "up", "u", "n"))]


@pytest.fixture(scope="module")
def older(tmp_path_factory):
    """``older(name, version)``: the workbook of FlexTool 4.8.0 (data version 88) or 4.8.1 (89) of a database with the
    data above, with the extension *reserves* only, or with all of them (*full*, with a coefficient of user constraints
    too)."""
    folder = tmp_path_factory.mktemp("older")

    def build(name: str, version: int) -> Path:
        now = folder / f"{name}.xlsx"
        if not now.exists():
            url = _db(folder / f"{name}.sqlite", None if name == "full" else (name,), coeff=name == "full")
            with open_database_mapping(url) as db:
                for cls, byname in _LINKS:
                    db.add_entity(entity_class_name=cls, entity_byname=byname)
                for cls, byname, parameter, content in _OLDER:
                    value, type_ = to_database(content)
                    db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=parameter,
                                           alternative_name="Base", value=value, type=type_)
                db.commit_session("older data")
            _export(url, now)
        return as_workbook_of(version, now, folder / f"{name}_{version}.xlsx")

    return build


def _values(path: Path) -> dict[tuple, object]:
    with open_database_mapping(f"sqlite:///{path.as_posix()}") as db:
        return {(v["entity_class_name"], v["entity_byname"], v["parameter_definition_name"]): plain(v["parsed_value"])
                for v in db.get_items("parameter_value") if v["entity_class_name"] != "unit"}


def _schema(path: Path) -> dict:
    """The schema with its descriptions and defaults.  The members of a list without their order: an upgrade leaves the
    order of the members that a list has."""
    parts = snapshot(path)
    return {**{part: parts[part] for part in ("definitions", "classes", "lists", "parameter_groups")},
            "list_values": {name: sorted(value for _index, value in members) for name, members in parts["list_values"].items()}}


@pytest.fixture
def one_upgrade(tmp_path_factory, monkeypatch):
    """The database that the import of an older workbook starts from is built once: the first import prepares it itself, up to
    data version 88, and leaves a copy; the later ones start from the copy and go on to their own version."""
    from flextool.process_inputs import workbook_import
    from flextool.update_flextool.db_migration import migrate_database

    prepare = workbook_import.prepare_import_database

    def prepare_once(plan, db_path) -> None:
        if plan.template != workbook_import.V25_TEMPLATE:
            return prepare(plan, db_path)
        at_88 = _PREPARED.get(88)
        if at_88 is None:
            prepare(replace(plan, pre_migrate_to=88), db_path)
            _PREPARED[88] = at_88 = tmp_path_factory.mktemp("prepared") / "at_88.sqlite"
            shutil.copyfile(db_path, at_88)
        else:
            shutil.copyfile(at_88, db_path)
        migrate_database(str(db_path), up_to=plan.pre_migrate_to, keep_copy=False)

    monkeypatch.setattr(workbook_import, "prepare_import_database", prepare_once)


#: Data version: the database of :func:`one_upgrade` (per process, as the module runs on one worker).
_PREPARED: dict[int, Path] = {}


@pytest.mark.usefixtures("one_upgrade")
@pytest.mark.parametrize("name, version, installed", [("reserves", 88, {"reserves"}), ("full", 89, EVERY)])
def test_a_workbook_of_an_older_version_keeps_its_choice_of_extensions(older, tmp_path, name, version, installed) -> None:
    """The database is built at the workbook's version, takes the values under the names of that version, and is then
    upgraded: it ends as a new database with the extensions that the workbook lists (descriptions and defaults too).  A
    link that a run of that version read without a value keeps what the run read: the profile *none*, the reserve 0.  The
    import keeps no copy of a database from before an upgrade: that database is its own."""
    xlsx = older(name, version)
    info = detect_excel_format(xlsx)
    assert (info.version, info.extensions) == (version, installed)
    target, new = tmp_path / "back.sqlite", tmp_path / "new.sqlite"
    import_workbook(xlsx, target)
    assert [p.name for p in tmp_path.iterdir()] == ["back.sqlite"]
    assert _installed(target).keys() == installed
    initialize_database(str(SCHEMA), str(new), extensions=installed)
    assert diff(_schema(new), _schema(target)) == []
    with open_database_mapping(f"sqlite:///{target.as_posix()}") as db:
        assert default_differences(db) == []
    assert _values(target) == {
        **{(cls, byname, parameter): plain(value) for cls, byname, parameter, value in _OLDER},
        ("connection__profile", ("c", "p"), "profile_method"): "none",
        ("reserve__upDown__unit__node", ("primary", "up", "u", "n"), "max_share"): 0.0}


@pytest.mark.usefixtures("one_upgrade")
def test_a_workbook_of_an_older_version_gets_the_extensions_it_has_data_of(older, tmp_path, capfd) -> None:
    """The workbook of every extension without its list: user constraints and reserves stay, since it has data of them, and
    the log says why.  The other extensions are left out, as they all are when a list is empty and the workbook has no data
    of any."""
    xlsx, target = tmp_path / "no_list.xlsx", tmp_path / "back.sqlite"
    _drop_extension_rows(older("full", 89), xlsx)
    import_workbook(xlsx, target)
    out = capfd.readouterr().out
    assert ("Installed the extension User constraints (user_constraints): the workbook has data of constraint, "
            "unit.constraint_capacity_coeff.") in out
    assert "Installed the extension Reserves (reserves): the workbook has data of " in out
    assert "reserve__upDown__group.reservation" in out
    assert _installed(target).keys() == {UC, "reserves"}
    have = snapshot(target)
    assert {"constraint", "reserve", "upDown", "reserve__upDown__group"} <= have["classes"].keys()
    assert not {("connection", "reactance"), ("group", "transfer_method")} & have["definitions"].keys()
    assert {("upDown", ("up",)), ("upDown", ("down",))} <= set(have["entities"])
    assert _values(target)["reserve__upDown__group", ("primary", "up", "g"), "reservation"] == 10.0


def test_the_direct_command_refuses_a_workbook_of_another_version(older, workbooks, tmp_path, monkeypatch) -> None:
    """``flextool-read-self-describing-tabular-input`` writes into the database it is given and upgrades nothing.  An older
    workbook has other names, and its links without a value mean something else: the command stops before it deletes
    anything, with and without ``--no-purge``, and names the way that works.  So it does with a workbook newer than the
    database."""
    from flextool.cli import cmd_read_self_describing_tabular_input

    target = tmp_path / "input.sqlite"
    url = _db(target, ())
    for xlsx, version, extra, advice in (
            (older("reserves", 89), FLEXTOOL_DB_VERSION, [], "flextool-read-tabular-input"),
            (older("reserves", 89), FLEXTOOL_DB_VERSION, ["--no-purge"], "Update to current version"),
            (workbooks["core"], 89, [], "flextool-migrate-database")):
        if version != FLEXTOOL_DB_VERSION:
            restamp_file(target, version)
        before = snapshot(target)
        monkeypatch.setattr("sys.argv", ["import", str(xlsx), url, *extra])
        with pytest.raises(SystemExit) as stopped:
            cmd_read_self_describing_tabular_input.main()
        assert f"is of FlexTool data version {detect_excel_format(xlsx).version}" in str(stopped.value.code)
        assert advice in str(stopped.value.code)
        assert diff(before, snapshot(target)) == []
