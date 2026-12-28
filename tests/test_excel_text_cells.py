"""Names from the input data are written to Excel workbooks as text, never as formulas or links.

A name such as ``=1+1`` stays the string ``=1+1``: in the result workbooks (xlsxwriter) and in the input export
(openpyxl), and it comes back unchanged when the exported workbook is read in again.
"""
from __future__ import annotations

from pathlib import Path

import openpyxl
import pandas as pd

from flextool.process_outputs._excel_writer import write_excel_with_metadata
from flextool.update_flextool.db_handle import open_database_mapping

from tests._support.result_frames import table
from tests.db_utils import new_db, round_trip

NAMES = ["=1+1", "+A1", "@SUM(A1)", '=HYPERLINK("http://example.invalid","x")', "http://example.invalid", "{=1+1}"]


def _cells(path: Path) -> list:
    wb = openpyxl.load_workbook(path)
    return [cell for ws in wb.worksheets for row in ws.iter_rows() for cell in row if cell.value is not None]


def test_result_workbook_writes_names_as_text(tmp_path: Path) -> None:
    df = pd.DataFrame({"value": [1.0] * len(NAMES)}, index=pd.Index(NAMES, name="unit"))
    path = tmp_path / "out.xlsx"
    write_excel_with_metadata(path, [("unit_flow", "unit_flow_d", table(df))])
    cells = _cells(path)
    assert not [c.coordinate for c in cells if c.data_type == "f"]
    values = {c.value for c in cells}
    assert set(NAMES) <= values
    wb = openpyxl.load_workbook(path)
    assert not any(c.hyperlink for c in wb["unit_flow"]._cells.values())


def test_input_export_keeps_names_starting_with_equals(tmp_path: Path) -> None:
    src = new_db(tmp_path / "src.sqlite", entities=[["node", name, f"{name} description"] for name in NAMES[:3]])
    back = round_trip(src, tmp_path)
    assert not [(c.parent.title, c.coordinate) for c in _cells(tmp_path / "book.xlsx") if c.data_type == "f"]
    with open_database_mapping(back) as db:
        nodes = {e["name"] for e in db.get_items("entity", entity_class_name="node")}
    assert set(NAMES[:3]) <= nodes
