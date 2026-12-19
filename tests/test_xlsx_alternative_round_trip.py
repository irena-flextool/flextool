"""Workbook round trip of the alternatives: every alternative of the database comes back, also one without data
and in no scenario, with its description.

A database built from the live master template holds ``Base`` (no data, no scenario, description "default"),
``init`` (a node's inflow) and ``extra`` (only in scenario ``s``, after ``init``).  Exported to xlsx and imported
into a fresh template (purged first, as the window and ``flextool-read-self-describing-tabular-input`` do), the
alternatives are exactly those three, in that order, with their descriptions.  A workbook without the
``alternative`` sheet (written by an earlier FlexTool) still imports: the alternatives its data and scenarios name.
"""
from __future__ import annotations

from pathlib import Path

import openpyxl
import pytest
from spinedb_api import to_database

from flextool._resources import package_data_path
from flextool.export_to_tabular.export_to_excel import export_to_excel
from flextool.process_inputs.read_self_describing_excel import read_self_describing_excel
from flextool.process_inputs.write_self_describing_to_db import write_sheet_data_to_db
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.initialize_database import initialize_database

MASTER_TEMPLATE = package_data_path("schemas/spinedb_schema.json")
ALTERNATIVES = [("Base", "default"), ("init", "the data"), ("extra", "a scenario's own")]


def _alternatives(url: str) -> list[tuple[str, str | None]]:
    with open_database_mapping(url) as db:
        return [(a["name"], a["description"] or None) for a in db.get_alternative_items()]


@pytest.fixture(scope="module")
def workbook(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("alt_rt")
    src = out / "src.sqlite"
    initialize_database(str(MASTER_TEMPLATE), str(src))
    url = f"sqlite:///{src}"
    with open_database_mapping(url) as db:
        for alt in db.get_alternative_items():
            db.remove_item("alternative", alt["id"])
        for name, description in ALTERNATIVES:
            db.add_alternative(name=name, description=description)
        db.add_entity(entity_class_name="node", entity_byname=("n",))
        value, type_ = to_database(-10.0)
        db.add_parameter_value(entity_class_name="node", entity_byname=("n",), parameter_definition_name="inflow",
                               alternative_name="init", value=value, type=type_)
        db.add_scenario(name="s")
        db.add_scenario_alternative(scenario_name="s", alternative_name="init", rank=1)
        db.add_scenario_alternative(scenario_name="s", alternative_name="extra", rank=2)
        db.commit_session("alternatives")
    assert _alternatives(url) == ALTERNATIVES
    xlsx = out / "rt.xlsx"
    export_to_excel(url, str(xlsx), include_advanced=True)
    return xlsx


def _import(xlsx: Path, folder: Path) -> str:
    db = folder / "rt.sqlite"
    initialize_database(str(MASTER_TEMPLATE), str(db))
    url = f"sqlite:///{db}"
    write_sheet_data_to_db(read_self_describing_excel(str(xlsx)), url, purge_first=True, keep_entities=True)
    return url


def test_every_alternative_comes_back_with_its_description(workbook, tmp_path) -> None:
    assert _alternatives(_import(workbook, tmp_path)) == ALTERNATIVES


def test_a_workbook_without_the_alternative_sheet_still_imports(workbook, tmp_path) -> None:
    """A workbook of an earlier FlexTool has no ``alternative`` sheet: its data's and scenarios' alternatives come
    back (``init`` from the inflow, ``extra`` from scenario ``s``), without descriptions."""
    wb = openpyxl.load_workbook(workbook)
    if "alternative" in wb.sheetnames:
        del wb["alternative"]
    older = tmp_path / "older.xlsx"
    wb.save(older)
    wb.close()
    assert _alternatives(_import(older, tmp_path)) == [("init", None), ("extra", None)]
