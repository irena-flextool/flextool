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
  data), and the target is at the current data version.  A missing target is created the same.
- A self-describing workbook gives the database that its own reader gives in a fresh current template.
"""
from __future__ import annotations

import sys
from pathlib import Path

import openpyxl
import pytest
from spinedb_api import to_database

from flextool._resources import package_data_path
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.initialize_database import initialize_database
from tests.test_specification_excel_import import _current_columns, _write_column_sheet

MASTER_TEMPLATE = package_data_path("schemas/spinedb_schema.json")


def _run(monkeypatch, *argv: str) -> None:
    from flextool.cli import cmd_read_tabular_input

    monkeypatch.setattr(sys, "argv", ["flextool-read-tabular-input", *argv])
    cmd_read_tabular_input.main()


def _current_db(path: Path, node: str) -> str:
    """A database at the current data version holding node *node* in alternative ``Base``."""
    initialize_database(str(MASTER_TEMPLATE), str(path))
    url = f"sqlite:///{path.as_posix()}"
    with open_database_mapping(url) as db:
        if not db.get_alternative_items(name="Base"):
            db.add_alternative(name="Base")
        db.add_entity(entity_class_name="node", entity_byname=(node,))
        value, type_ = to_database(-1.0)
        db.add_parameter_value(entity_class_name="node", entity_byname=(node,), parameter_definition_name="inflow",
                               alternative_name="Base", value=value, type=type_)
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


@pytest.mark.parametrize("target_exists", [True, False], ids=["existing_target", "missing_target"])
def test_a_specification_workbook_replaces_the_database_at_the_current_version(
        tmp_path, monkeypatch, target_exists) -> None:
    xlsx = _specification_workbook(tmp_path / "spec.xlsx")
    target = tmp_path / "input_data.sqlite"
    if target_exists:
        _current_db(target, "old")
    _run(monkeypatch, f"sqlite:///{target.as_posix()}", "--tabular-file-path", str(xlsx))
    version, entities, values = _contents(f"sqlite:///{target.as_posix()}")
    assert version == FLEXTOOL_DB_VERSION
    assert ("node", ("old",)) not in entities
    assert {("node", ("bat",)), ("storage", ("bat",)), ("storage__node", ("bat", "bat")),
            ("node", ("n",))} <= entities
    assert values[("storage", ("bat",), "storage_state_start", "Base")] == 0.5
    assert values[("node", ("n",), "inflow", "Base")] == -10
    assert not (tmp_path / "input_data.import.sqlite").exists()


def test_a_self_describing_workbook_gives_what_its_reader_gives(tmp_path, monkeypatch) -> None:
    from flextool.export_to_tabular.export_to_excel import export_to_excel
    from flextool.process_inputs.read_self_describing_excel import read_self_describing_excel
    from flextool.process_inputs.write_self_describing_to_db import write_sheet_data_to_db

    source = _current_db(tmp_path / "source.sqlite", "n")
    xlsx = tmp_path / "self_describing.xlsx"
    export_to_excel(source, str(xlsx), include_advanced=True)
    target = tmp_path / "input_data.sqlite"
    _current_db(target, "old")
    _run(monkeypatch, f"sqlite:///{target.as_posix()}", "--tabular-file-path", str(xlsx))

    direct = tmp_path / "direct.sqlite"
    initialize_database(str(MASTER_TEMPLATE), str(direct))
    write_sheet_data_to_db(read_self_describing_excel(str(xlsx)), f"sqlite:///{direct.as_posix()}",
                           purge_first=True, keep_entities=True)
    assert _contents(f"sqlite:///{target.as_posix()}") == _contents(f"sqlite:///{direct.as_posix()}")
    assert ("node", ("old",)) not in _contents(f"sqlite:///{target.as_posix()}")[1]


def test_the_plan_of_each_workbook_format() -> None:
    """The window and the command line share one plan (the module docstring of ``workbook_import``): a current
    self-describing workbook imports into the current schema; an older one into the v25 base migrated up to its
    version, then to the current one; a 3.x workbook into the v25 base, then migrated; a 2.x ``.xlsm`` into its frozen
    template (its importer migrates); anything else is refused."""
    from flextool.process_inputs import ExcelFormat, ExcelFormatInfo
    from flextool.process_inputs.workbook_import import (
        CURRENT_TEMPLATE, V25_TEMPLATE, UnknownWorkbook, plan_workbook_import,
    )
    from flextool.process_inputs.write_old_flextool_to_db import OLD_FLEXTOOL_IMPORT_SCHEMA

    def plan(fmt, version=None):
        p = plan_workbook_import("w.xlsx", ExcelFormatInfo(fmt, version))
        return p.template, p.pre_migrate_to, p.module.rsplit(".", 1)[1], p.migrate_after

    sd = "cmd_read_self_describing_tabular_input"
    assert plan(ExcelFormat.SELF_DESCRIBING, FLEXTOOL_DB_VERSION) == (CURRENT_TEMPLATE, None, sd, False)
    assert plan(ExcelFormat.SELF_DESCRIBING, None) == (CURRENT_TEMPLATE, None, sd, False)
    assert plan(ExcelFormat.SELF_DESCRIBING, 80) == (V25_TEMPLATE, 80, sd, True)
    assert plan(ExcelFormat.SELF_DESCRIBING, 25) == (V25_TEMPLATE, None, sd, True)
    assert plan(ExcelFormat.SPECIFICATION, 25) == (V25_TEMPLATE, None, "cmd_read_tabular_input", True)
    assert plan(ExcelFormat.OLD_V2) == (OLD_FLEXTOOL_IMPORT_SCHEMA, None, "cmd_read_old_flextool", False)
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
