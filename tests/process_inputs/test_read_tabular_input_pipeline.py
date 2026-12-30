"""``flextool-read-tabular-input`` (Spine Toolbox's "Read input spreadsheet" step, ``flextool-execute-workflow
--tabular-file-path``) replaces the input database by the workbook at the current data version, as the window's
conversion does: the format's template, the pre-migration, the import, the migration.

Before, the FlexTool 3.x specification reader wrote its v25 parameters straight into the database: a database at
the current version has no ``has_storage`` or ``node.storage_state_start`` any more (v85 moved the storage
parameters to the ``storage`` class), so the storage was lost; a self-describing workbook could not be read at all.

Hand-derived expectations:
- A 3.x workbook with node ``bat`` (``has_balance`` and ``has_storage`` yes, ``storage_state_start`` 0.5) and node
  ``n`` (``inflow`` -10): after the migrations ``bat`` is a balance node and a storage of the same name linked to
  it (``storage__node(bat, bat)``, the v85 rule for a storage node) with ``storage_state_start`` 0.5 on the
  storage; ``n`` keeps ``inflow`` -10.  The node ``old`` the target held before is gone (the import replaces the
  data), and the target is at the current data version.
- A self-describing workbook gives the database that its own reader gives in a fresh current template, whether the target
  existed or not.
"""
from __future__ import annotations

import os
import socket
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import openpyxl
import pytest
from spinedb_api import to_database
from spinedb_api.spine_db_server import closing_spine_db_server

from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from tests.db_utils import new_db
from tests.test_specification_excel_import import _current_columns, _write_column_sheet


def _run(monkeypatch, *argv: str) -> None:
    from flextool.cli import cmd_read_tabular_input

    monkeypatch.setattr(sys, "argv", ["flextool-read-tabular-input", *argv])
    cmd_read_tabular_input.main()


def test_the_target_behind_a_spine_db_server_is_its_file(tmp_path) -> None:
    """Spine Toolbox gives the address of a server; before, the step said that the input must be a local sqlite file."""
    from flextool.cli.cmd_read_tabular_input import _target_path

    with closing_spine_db_server(new_db(tmp_path / "in.sqlite")) as server:
        assert _target_path(server) == tmp_path / "in.sqlite"


def _numbers(path: Path, *numbers: int) -> Path:
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("create table t (x)")
        con.executemany("insert into t values (?)", [(n,) for n in numbers])
    return path


def test_a_target_that_a_program_has_open_gets_the_new_content(tmp_path, monkeypatch) -> None:
    """Windows refuses to move a file over one that is open, as the target is in the server of Spine Toolbox.  A program
    that is writing to it stops the step, and the target stays as it was."""
    from flextool.process_inputs import workbook_import

    def refused(*_paths) -> None:
        raise PermissionError(13, "The process cannot access the file")

    monkeypatch.setattr(workbook_import.os, "replace", refused)
    monkeypatch.setattr(workbook_import, "_BUSY_TIMEOUT_S", 0.1)
    target, work = _numbers(tmp_path / "in.sqlite", 1), _numbers(tmp_path / "in.import.sqlite", 2, 3)
    with closing(sqlite3.connect(target, isolation_level=None)) as server:
        assert server.execute("select x from t").fetchall() == [(1,)]
        server.execute("begin immediate")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            workbook_import._put_in_place(work, target)
        server.execute("rollback")
        assert server.execute("select x from t").fetchall() == [(1,)]
        workbook_import._put_in_place(work, target)
        assert server.execute("select x from t").fetchall() == [(2,), (3,)]


def test_a_spine_db_server_that_has_stopped_is_named(tmp_path, monkeypatch, capsys) -> None:
    from flextool.cli import cmd_migrate_database

    with socket.socket() as free:       # a port that nothing listens on
        free.bind(("127.0.0.1", 0))
        address = f"http://127.0.0.1:{free.getsockname()[1]}"
    assert cmd_migrate_database.main([address]) == 1
    assert f"{address} does not answer" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="does not answer"):
        _run(monkeypatch, address, "--tabular-file-path", os.fspath(tmp_path / "none.xlsx"))


def _current_db(path: Path, node: str, alternative: str = "Base", inflow: float = -1.0) -> str:
    """A database at the current data version holding node *node* with *inflow* in *alternative*."""
    new_db(path)
    url = f"sqlite:///{path.as_posix()}"
    with open_database_mapping(url) as db:
        if not db.get_alternative_items(name=alternative):
            db.add_alternative(name=alternative)
        db.add_entity(entity_class_name="node", entity_byname=(node,))
        value, type_ = to_database(inflow)
        db.add_parameter_value(entity_class_name="node", entity_byname=(node,), parameter_definition_name="inflow",
                               alternative_name=alternative, value=value, type=type_)
        db.commit_session("a node")
    return url


def _contents(url: str) -> tuple[float | None, set, dict]:
    with open_database_mapping(url) as db:
        version = next((d["parsed_value"] for d in db.find_parameter_definitions(entity_class_name="model",
                                                                                   name="version")), None)
        entities = {(e["entity_class_name"], tuple(e["entity_byname"])) for e in db.get_items("entity")}
        values = {(v["entity_class_name"], tuple(v["entity_byname"]), v["parameter_definition_name"],
                   v["alternative_name"]): v["parsed_value"] for v in db.find_parameter_values()}
    return version, entities, values


def _specification_workbook(path: Path) -> Path:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    version = wb.create_sheet("version")      # the 3.x templates' changelog: how the format is recognised
    version.append(["FlexTool input data template"])
    version.append([])
    version.append(["Version number", "Date", "Author", "Description"])
    version.append([18, "2024-01-01", "FlexTool", "a template version the importer reads"])
    _write_column_sheet(wb, "node_c", _current_columns("node_c"), [
        {"alternative": "Base", "node": "bat", "has_balance": "yes", "has_storage": "yes",
         "storage_state_start": 0.5},
        {"alternative": "Base", "node": "n", "has_balance": "yes", "inflow": -10},
    ])
    wb.save(path)
    return path


def test_a_specification_workbook_replaces_the_database_at_the_current_version(tmp_path, monkeypatch) -> None:
    """The upgrade of the import leaves no ``.bak`` copy and no work file: the database that it upgrades is its own."""
    xlsx = _specification_workbook(tmp_path / "spec.xlsx")
    target = tmp_path / "input_data.sqlite"
    _current_db(target, "old")
    _run(monkeypatch, f"sqlite:///{target.as_posix()}", "--tabular-file-path", str(xlsx))
    version, entities, values = _contents(f"sqlite:///{target.as_posix()}")
    assert version == FLEXTOOL_DB_VERSION
    assert ("node", ("old",)) not in entities
    assert {("node", ("bat",)), ("storage", ("bat",)), ("storage__node", ("bat", "bat")),
            ("node", ("n",))} <= entities
    assert values[("storage", ("bat",), "storage_state_start", "Base")] == 0.5
    assert values[("node", ("n",), "inflow", "Base")] == -10
    assert sorted(p.name for p in tmp_path.iterdir()) == ["input_data.sqlite", "spec.xlsx"]   # no work file, no .bak


def test_a_self_describing_workbook_gives_what_the_window_gives(tmp_path, monkeypatch) -> None:
    """A workbook exported from a current database (alternative ``init``, node ``n``, ``inflow`` -10): the step's
    database holds ``n`` with -10 in ``init`` and not the target's ``old``, and equals what the window's conversion
    makes of the same workbook (its plan, template, importer command and final migration).  A missing target is created,
    with its folder, the same."""
    import subprocess

    from flextool._child_python import child_env, python_module_argv
    from flextool.export_to_tabular.export_to_excel import export_to_excel
    from flextool.process_inputs.workbook_import import plan_workbook_import, prepare_import_database
    from flextool.update_flextool.db_migration import migrate_database

    source = _current_db(tmp_path / "source.sqlite", "n", alternative="init", inflow=-10.0)
    xlsx = tmp_path / "self_describing.xlsx"
    export_to_excel(source, str(xlsx), include_advanced=True)
    target, missing = tmp_path / "input_data.sqlite", tmp_path / "new" / "input_data.sqlite"
    _current_db(target, "old")
    for path in (target, missing):
        _run(monkeypatch, f"sqlite:///{path.as_posix()}", "--tabular-file-path", str(xlsx))
    stepped = _contents(f"sqlite:///{target.as_posix()}")
    assert _contents(f"sqlite:///{missing.as_posix()}") == stepped
    assert [p.name for p in missing.parent.iterdir()] == ["input_data.sqlite"]
    assert ("node", ("old",)) not in stepped[1]
    assert stepped[2][("node", ("n",), "inflow", "init")] == -10

    window = tmp_path / "window.sqlite"           # main_window._convert_xlsx_to_sqlite's sequence
    plan = plan_workbook_import(xlsx)
    prepare_import_database(plan, window)
    url = f"sqlite:///{window.as_posix()}"
    subprocess.run(python_module_argv(plan.module, *plan.import_args(xlsx, url)), env=child_env(), check=True)
    if plan.migrate_after:
        migrate_database(str(window), keep_copy=False)
    assert stepped == _contents(url)


def test_a_frozen_database_is_not_replaced(tmp_path, monkeypatch) -> None:
    """A frozen input database stops the step, as it stops a migration: the database keeps its data and marker."""
    from flextool.update_flextool.frozen import freeze, read_frozen

    xlsx = _specification_workbook(tmp_path / "spec.xlsx")
    target = tmp_path / "input_data.sqlite"
    url = _current_db(target, "old")
    freeze(target, "reference 1.0")
    before = _contents(url)
    with pytest.raises(SystemExit, match="is frozen"):
        _run(monkeypatch, url, "--tabular-file-path", str(xlsx))
    assert _contents(url) == before and read_frozen(target) is not None


def test_the_plan_of_each_workbook_format() -> None:
    """The window and the command line share one plan (the module docstring of ``workbook_import``): a current
    self-describing workbook imports into the current schema; an older one into the v25 base migrated up to its
    version, then to the current one; a 3.x workbook into the v25 base, then migrated; a 2.x ``.xlsm`` into its frozen
    template (its importer initialises and migrates); anything else is refused, and so is a self-describing workbook
    whose data version cannot be read or is newer than this FlexTool's."""
    from flextool.process_inputs import ExcelFormat, ExcelFormatInfo
    from flextool.process_inputs.workbook_import import (
        CURRENT_TEMPLATE, V25_TEMPLATE, UnknownWorkbook, WorkbookVersionError, plan_workbook_import,
    )

    def plan(fmt, version=None):
        p = plan_workbook_import("w.xlsx", ExcelFormatInfo(fmt, version))
        return p.template, p.pre_migrate_to, p.module.rsplit(".", 1)[1], p.migrate_after

    sd = "cmd_read_self_describing_tabular_input"
    assert plan(ExcelFormat.SELF_DESCRIBING, FLEXTOOL_DB_VERSION) == (CURRENT_TEMPLATE, None, sd, False)
    with pytest.raises(WorkbookVersionError, match="cannot be read"):
        plan(ExcelFormat.SELF_DESCRIBING, None)
    with pytest.raises(WorkbookVersionError, match="newer than this FlexTool"):
        plan(ExcelFormat.SELF_DESCRIBING, FLEXTOOL_DB_VERSION + 1)
    assert plan(ExcelFormat.SELF_DESCRIBING, 80) == (V25_TEMPLATE, 80, sd, True)
    assert plan(ExcelFormat.SELF_DESCRIBING, 25) == (V25_TEMPLATE, None, sd, True)
    assert plan(ExcelFormat.SPECIFICATION, 25) == (V25_TEMPLATE, None, "cmd_read_tabular_input", True)
    # the 2.x importer initialises its own target (so it knows the file is its own: no pre-migration copy)
    assert plan(ExcelFormat.OLD_V2) == (None, None, "cmd_read_old_flextool", False)
    with pytest.raises(UnknownWorkbook):
        plan(ExcelFormat.UNKNOWN)


def test_a_failed_import_leaves_the_database_alone(tmp_path, monkeypatch) -> None:
    """The import of a workbook that is not there fails: the database keeps its data and no work file is left."""
    target = tmp_path / "input_data.sqlite"
    url = _current_db(target, "old")
    before = _contents(url)
    with pytest.raises(SystemExit, match="failed"):
        _run(monkeypatch, url, "--tabular-file-path", str(tmp_path / "missing.xlsx"))
    assert _contents(url) == before
    assert not (tmp_path / "input_data.import.sqlite").exists()


def _old_export_workbook(path: Path) -> Path:
    """A workbook as the old-format export wrote it: the ``version`` sheet's A1 carries the stamp (here data version
    80), and a ``node`` sheet holds one value."""
    wb = openpyxl.Workbook()
    wb.active.title = "version"
    wb["version"]["A1"] = "Generated from FlexTool sqlite version: 80"
    ws = wb.create_sheet("node")
    ws.append(["node", "alternative", "inflow"])
    ws.append(["n", "Base", -10])
    wb.save(path)
    wb.close()
    return path


def test_a_workbook_of_the_old_format_export_is_refused(tmp_path, monkeypatch) -> None:
    """No FlexTool reads the old-format export's layout back: such a workbook was taken for a self-describing one and
    imported nothing with exit 0.  It is now named as what it is and refused, with what to do, by the import plan
    (the window), ``flextool-read-tabular-input`` (the target keeps its data, no work file is left) and the
    self-describing importer."""
    from flextool.cli import cmd_read_self_describing_tabular_input
    from flextool.process_inputs import ExcelFormat, detect_excel_format
    from flextool.process_inputs.workbook_import import OldExportWorkbook, plan_workbook_import

    xlsx = _old_export_workbook(tmp_path / "old.xlsx")
    info = detect_excel_format(xlsx)
    assert (info.format, info.version) == (ExcelFormat.OLD_EXPORT, 80)
    with pytest.raises(OldExportWorkbook, match="'old.xlsx' was written by the old-format Excel export.*Export the "
                                                 "workbook again from the database"):
        plan_workbook_import(xlsx)

    target = tmp_path / "input_data.sqlite"
    url = _current_db(target, "old")
    before = _contents(url)
    with pytest.raises(SystemExit, match="old-format Excel export"):
        _run(monkeypatch, url, "--tabular-file-path", str(xlsx))
    assert _contents(url) == before
    assert not (tmp_path / "input_data.import.sqlite").exists()

    monkeypatch.setattr(sys, "argv", ["cmd_read_self_describing_tabular_input", str(xlsx), url])
    with pytest.raises(SystemExit, match="old-format Excel export"):
        cmd_read_self_describing_tabular_input.main()
    assert _contents(url) == before
