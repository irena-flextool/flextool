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
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import openpyxl
import pytest
from spinedb_api import Map, to_database

from flextool._resources import package_data_path
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.extensions import METADATA_PREFIX
from flextool.update_flextool.initialize_database import initialize_database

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
    from flextool.process_inputs import detect_excel_format

    texts = _sheet_texts(workbooks["full"])
    assert "unit_constraint_c" in texts
    info = detect_excel_format(workbooks["full"])
    assert info.version == FLEXTOOL_DB_VERSION and info.extensions == EVERY
    assert detect_excel_format(workbooks["core"]).extensions == frozenset()


@pytest.mark.parametrize("name, installed", [("core", {}), ("full", dict.fromkeys(EVERY, str(FLEXTOOL_DB_VERSION)))])
def test_round_trip_keeps_the_extensions(workbooks, tmp_path, name, installed) -> None:
    from flextool.process_inputs.workbook_import import import_workbook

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
    from flextool.process_inputs import detect_excel_format
    from flextool.process_inputs.workbook_import import import_workbook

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


def _definitions(path: Path) -> set[tuple[str, str]]:
    con = sqlite3.connect(path)
    try:
        return set(con.execute("SELECT c.name, d.name FROM parameter_definition d "
                               "JOIN entity_class c ON c.id = d.entity_class_id"))
    finally:
        con.close()


@pytest.fixture
def one_version_later(monkeypatch):
    """The import plan as a FlexTool one data version later makes it: a workbook of this version is an older one,
    imported into the v25 template migrated up to its version (which has every extension), then migrated."""
    from flextool.process_inputs import workbook_import

    monkeypatch.setattr(workbook_import, "CURRENT_FLEXTOOL_DB_VERSION", FLEXTOOL_DB_VERSION + 1)


def test_an_older_core_only_workbook_stays_core_only(workbooks, tmp_path, one_version_later) -> None:
    from flextool.process_inputs.workbook_import import V25_TEMPLATE, import_workbook, plan_workbook_import

    plan = plan_workbook_import(workbooks["core"])
    assert (plan.template, plan.pre_migrate_to, plan.migrate_after) == (V25_TEMPLATE, FLEXTOOL_DB_VERSION, True)
    assert "--new-target" in plan.import_args(workbooks["core"], "sqlite:///x.sqlite")
    target = tmp_path / "back.sqlite"
    import_workbook(workbooks["core"], target)
    assert _installed(target) == {}
    assert not {"constraint", "reserve", "upDown", "reserve__upDown__group"} & _classes(target)
    have = _definitions(target)
    assert not {("connection", "reactance"), ("group", "transfer_method"), ("group", "non_synchronous_limit")} & have
    assert {("unit", "efficiency"), ("connection", "transfer_method")} <= have
    # the description a core-only database gets: no DC power-flow bullet
    assert "dc_power_flow_with_angles" not in _description(target, "connection", "startup_method")


def test_an_older_workbook_keeps_the_extension_it_has_data_of(workbooks, tmp_path, one_version_later,
                                                              capfd) -> None:
    """The full workbook without its list: user constraints stay (the workbook has their data) and say so; the
    other extensions are left out."""
    from flextool.process_inputs.workbook_import import import_workbook

    xlsx = tmp_path / "no_list.xlsx"
    _drop_extension_rows(workbooks["full"], xlsx)
    target = tmp_path / "back.sqlite"
    import_workbook(xlsx, target)
    assert ("Installed the extension User constraints (user_constraints): the workbook has data of constraint, "
            "unit.constraint_capacity_coeff.") in capfd.readouterr().out
    assert _installed(target) == {UC: "88"}
    assert "constraint" in _classes(target) and "reserve" not in _classes(target)
    assert ("connection", "reactance") not in _definitions(target)


def _description(path: Path, cls: str, name: str) -> str:
    con = sqlite3.connect(path)
    try:
        (text,) = con.execute("SELECT d.description FROM parameter_definition d JOIN entity_class c "
                              "ON c.id = d.entity_class_id WHERE c.name = ? AND d.name = ?", (cls, name)).fetchone()
    finally:
        con.close()
    return text


def test_an_older_workbook_keeps_reserves_it_has_data_of(tmp_path, one_version_later, capfd) -> None:
    """A workbook (no list) with the reserve ``primary`` and its ``reserve__upDown__group`` *primary--up--g*
    (``reservation`` 10): reserves stay with the ``upDown`` entities up and down, and the log says why; user
    constraints and transfer physics are left out."""
    from flextool.process_inputs.workbook_import import import_workbook

    url = _db(tmp_path / "res.sqlite")
    with open_database_mapping(url) as db:
        db.add_entity(entity_class_name="group", entity_byname=("g",))
        db.add_entity(entity_class_name="reserve", entity_byname=("primary",))
        db.add_entity(entity_class_name="reserve__upDown__group", entity_byname=("primary", "up", "g"))
        value, type_ = to_database(10.0)
        db.add_parameter_value(entity_class_name="reserve__upDown__group", entity_byname=("primary", "up", "g"),
                               parameter_definition_name="reservation", alternative_name="Base",
                               value=value, type=type_)
        db.commit_session("reserve")
    xlsx = tmp_path / "res_no_list.xlsx"
    _drop_extension_rows(_export(url, tmp_path / "res.xlsx"), xlsx)
    target = tmp_path / "back.sqlite"
    import_workbook(xlsx, target)
    out = capfd.readouterr().out
    assert "Installed the extension Reserves (reserves): the workbook has data of " in out
    assert "reserve__upDown__group.reservation" in out
    assert _installed(target) == {"reserves": "88"}
    assert {"reserve", "upDown", "reserve__upDown__group"} <= _classes(target)
    assert not {"constraint"} & _classes(target)
    assert ("connection", "reactance") not in _definitions(target)
    con = sqlite3.connect(target)
    try:
        updown = {r[0] for r in con.execute("SELECT e.name FROM entity e JOIN entity_class c "
                                            "ON c.id = e.class_id WHERE c.name = 'upDown'")}
        (reservation,) = con.execute("SELECT count(*) FROM parameter_value v JOIN parameter_definition d "
                                     "ON d.id = v.parameter_definition_id WHERE d.name = 'reservation'").fetchone()
    finally:
        con.close()
    assert updown == {"up", "down"} and reservation == 1
