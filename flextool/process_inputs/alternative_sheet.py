"""The workbook's ``alternative`` sheet on import: every alternative of the database with its description, also one
that holds no data and is in no scenario (the export writes it: ``export_to_tabular.excel_writer``).

Layout (Excel rows): row 1 ``navigate`` | :data:`ALTERNATIVE_SHEET_MARKER`; row 2 ``alternative`` | ``description``;
rows 3+ one alternative each.  An earlier FlexTool writes no such sheet, and its reader skips this one (it has no
definition row that reader knows).
"""
from __future__ import annotations

from spinedb_api import DatabaseMapping

from flextool.process_inputs.read_self_describing_excel import (
    EntityClassDef,
    SheetData,
    SheetGrid,
    SheetMetadata,
    _cell_value,
)
from flextool.process_inputs.write_to_input_db import add_or_report

#: Cell B1 of the alternative sheet: how the reader recognises it.
ALTERNATIVE_SHEET_MARKER = "Alternative names"


def is_alternative_sheet(ws: SheetGrid) -> bool:
    """Whether the worksheet is the alternative sheet (:data:`ALTERNATIVE_SHEET_MARKER` in cell B1)."""
    val = _cell_value(ws, 0, 1)
    return bool(val) and val.lower() == ALTERNATIVE_SHEET_MARKER.lower()


def parse_alternative_sheet(ws: SheetGrid) -> SheetData:
    """The alternatives of the sheet, in its order, as records of class ``alternative`` whose ``value`` is the
    description (``None`` when empty)."""
    meta = SheetMetadata(sheet_name=ws.title)
    meta.entity_classes = [EntityClassDef("alternative", ["alternative"])]
    data = SheetData(sheet_name=ws.title, metadata=meta)
    for r in range(2, ws.max_row):
        name = _cell_value(ws, r, 0)
        if not name:
            continue
        data.records.append({
            "entity_class": "alternative",
            "entity_byname": (name,),
            "param_name": "description",
            "alternative": name,
            "value": _cell_value(ws, r, 1) or None,
            "index_value": None,
            "index_name": None,
        })
    return data


def is_alternative_sheet_data(sheet: SheetData) -> bool:
    """Whether *sheet* was parsed by :func:`parse_alternative_sheet`."""
    return [ec.class_name for ec in sheet.metadata.entity_classes] == ["alternative"]


def write_alternatives(sheet: SheetData, db: DatabaseMapping, alternatives_added: set[str],
                       problems: list[str]) -> None:
    """Add the alternatives of the sheet, in its order, with their descriptions (one already added, or one the
    database has, is skipped); a refused one is appended to *problems*."""
    for rec in sheet.records:
        name = rec["alternative"]
        if name in alternatives_added:
            continue
        alternatives_added.add(name)
        add_or_report(problems, lambda: db.add_alternative(name=name, description=rec.get("value") or ""),
                      lambda: db.get_item("alternative", name=name),
                      f"alternative {name!r} (sheet '{sheet.sheet_name}')")
