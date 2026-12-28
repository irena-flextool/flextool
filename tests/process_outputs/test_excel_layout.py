"""The cells of a result workbook, written by hand from the rules in ``_excel_writer``: what each sheet holds for a table with several
header rows, a text table, a set and a total; and what Excel cannot hold."""
from __future__ import annotations

import zipfile
from pathlib import Path
from xml.etree import ElementTree

import openpyxl
import pandas as pd
import polars as pl
import pytest

from flextool.process_outputs import _excel_writer
from flextool.process_outputs._excel_writer import UNIT_LEVEL, write_excel_with_metadata
from flextool.result_table import ResultTable

from tests._support.result_frames import table

STEPS = pl.DataFrame({"period": ["p10", "p10", "p5"], "time": ["t1", "t2", "t1"]})


def _sheet(tmp_path: Path, written: ResultTable, key: str = "not_declared"):
    write_excel_with_metadata(tmp_path / "book.xlsx", [("sheet", key, written)])
    return openpyxl.load_workbook(tmp_path / "book.xlsx")["sheet"]


def _cells(sheet) -> list[list]:
    return [[cell.value for cell in row] for row in sheet.iter_rows()]


def _merged(sheet) -> list[str]:
    return sorted(str(r) for r in sheet.merged_cells.ranges)


def test_several_header_rows(tmp_path: Path):
    """Two units at the node ``n`` and one at ``m``: ``n`` is one cell over two columns, ``p10`` one over two rows; the names of the
    column levels stand above those of the row labels; an empty cell stays empty, and Excel has no infinite number."""
    columns = pl.DataFrame({"unit": ["u1", "u1", "u2"], "node": ["n", "m", "m"]})
    flow = ResultTable(STEPS, columns, pl.DataFrame({"a": [2.0, None, 0.0], "b": [1.5, float("inf"), float("-inf")], "c": [1e-9, 3.0, -4.0]}))
    sheet = _sheet(tmp_path, flow, "unit_outputNode_dt_ee")
    assert _cells(sheet) == [
        [None, "unit", "u1", None, "u2"],
        [None, "node", "n", "m", "m"],          # the innermost labels are not merged, nor the units
        [None, UNIT_LEVEL, "MW", "MW", "MW"],
        ["period", "time", None, None, None],
        ["p10", "t1", 2, 1.5, 1e-9],
        [None, "t2", None, "inf", 3],
        ["p5", "t1", 0, "-inf", -4]]
    assert _merged(sheet) == ["A5:A6", "C1:D1"]
    assert not sheet.tables


def test_labels_are_joined_only_within_the_same_outer_label(tmp_path: Path):
    """``x`` under ``a`` and ``x`` under ``b`` are two cells, and so are the two ``a`` with a ``b`` between them.  A level without a
    name, and one row level: its equal labels are not merged."""
    columns = pl.DataFrame({"": ["a", "a", "b", "a"], "side": ["x", "x", "x", "x"], "unit": ["1", "2", "3", "4"]})
    rows = pl.DataFrame({"period": ["p1", "p1"]})
    sheet = _sheet(tmp_path, ResultTable(rows, columns, pl.DataFrame({k: [1.0, 2.0] for k in "abcd"})))
    assert _cells(sheet) == [
        [None, "a", None, "b", "a"], ["side", "x", None, "x", "x"], ["unit", "1", "2", "3", "4"], ["period", None, None, None, None],
        ["p1", 1, 1, 1, 1], ["p1", 2, 2, 2, 2]]
    assert _merged(sheet) == ["B1:C1", "B2:C2"]


def test_text_tables(tmp_path: Path):
    """The name of the worst outage per step, in a table with one column level and in one with two; a step without an outage is
    empty.  The same from a pandas table, as a comparison has it."""
    texts = pl.DataFrame({"a": ["line 1", None, "=u2"], "b": pl.Series([None] * 3, dtype=pl.String)})
    flat = ResultTable(STEPS, pl.DataFrame({"group": ["south", "north"]}), texts)
    expected = [["period", "time", "south", "north"], ["p10", "t1", "line 1", None], ["p10", "t2", None, None], ["p5", "t1", "=u2", None]]
    assert _cells(_sheet(tmp_path, flat)) == expected
    assert _cells(_sheet(tmp_path, table(pd.DataFrame(
        [["line 1", None], [float("nan"), None], ["=u2", None]], columns=pd.Index(["south", "north"], name="group"),
        index=pd.MultiIndex.from_tuples(STEPS.rows(), names=STEPS.columns))))) == expected
    wide = _sheet(tmp_path, flat.under("scenario", "S"))
    assert _cells(wide) == [[None, "scenario", "S", None], [None, "group", "south", "north"], ["period", "time", None, None],
                            ["p10", "t1", "line 1", None], [None, "t2", None, None], ["p5", "t1", "=u2", None]]
    assert not [cell.coordinate for row in wide.iter_rows() for cell in row if cell.data_type == "f"]


def test_a_set_and_a_total(tmp_path: Path):
    members = _sheet(tmp_path, ResultTable.set_of(pl.DataFrame({"group": ["g2", "g1"], "node": ["n", "n"]})))
    assert _cells(members) == [["group", "node"], ["g2", "n"], ["g1", "n"]]
    assert [t.ref for t in members.tables.values()] == ["A1:B3"]
    total = _sheet(tmp_path, ResultTable.total(pl.DataFrame({"category": ["starts", "co2"]}), pl.Series([1.5, None])))
    assert _cells(total) == [["category", "value"], ["starts", 1.5], ["co2", None]]


@pytest.mark.parametrize(("levels", "rows", "columns"), [(["group"], 3 + 1, 2 + 1), (["group", "node"], 3 + 3, 2 + 1), (["unit"], 3 + 1, 2 + 1 + 1 + 3)],
                         ids=["one level", "two levels and the names of the row levels", "one level with the block of units"])
def test_a_table_that_does_not_fit_on_a_sheet_is_left_out(tmp_path: Path, monkeypatch, caplog, levels: list[str], rows: int, columns: int):
    """A table of three steps and one column, with its header rows (*rows*) and with the empty column and the three columns of the
    units beside it (*columns*): it is written when a sheet has just that many, and left out with one less.  The other table is
    written all the same, and the lists of the workbook do not name a sheet that is not there."""
    key = "unit_online_dt_e" if levels == ["unit"] else "not_declared"
    big = ResultTable(STEPS, pl.DataFrame({level: ["x"] for level in levels}), pl.DataFrame({"a": [1.0, 2.0, 3.0]}))
    small = ResultTable.set_of(pl.DataFrame({"group": ["g"]}))
    path = tmp_path / "book.xlsx"
    for less, sheets in ((None, ["big", "small"]), ("_MAX_ROWS", ["small"]), ("_MAX_COLUMNS", ["small"])):
        monkeypatch.setattr(_excel_writer, "_MAX_ROWS", rows - (less == "_MAX_ROWS"))
        monkeypatch.setattr(_excel_writer, "_MAX_COLUMNS", columns - (less == "_MAX_COLUMNS"))
        caplog.clear()
        write_excel_with_metadata(path, [("big", key, big), ("small", "not_declared", small)])
        book = openpyxl.load_workbook(path)
        assert [name for name in book.sheetnames if name in ("big", "small")] == sheets
        assert [row[0] for row in book["Units"].iter_rows(min_row=2, values_only=True)] == sheets
        assert [r.getMessage() for r in caplog.records if "is not in the workbook" in r.getMessage()] == ([] if less is None else [
            f"The sheet 'big' is not in the workbook: it needs {rows} rows and {columns} columns, and a sheet of Excel has at most "
            f"{_excel_writer._MAX_ROWS} rows and {_excel_writer._MAX_COLUMNS} columns.  The parquet files have the results in full."])


def test_a_control_character_in_a_name(tmp_path: Path):
    """The header of a Table with a control character: the name of the column in the Table is the text of the header cell, in the
    form in which Excel writes such a character, so that the file is valid XML; a name that looks like this form stays apart."""
    names = pl.DataFrame({"node": ["\x01a", "_x0001_a", "b\tc"]})
    write_excel_with_metadata(tmp_path / "book.xlsx", [("sheet", "not_declared", ResultTable(STEPS, names, pl.DataFrame({k: [1.0, 2.0, 3.0] for k in "abc"})))])
    with zipfile.ZipFile(tmp_path / "book.xlsx") as book:
        columns = ElementTree.fromstring(book.read("xl/tables/table1.xml")).iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}tableColumn")
        texts = [t.text for t in ElementTree.fromstring(book.read("xl/sharedStrings.xml")).iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")]
    assert [column.get("name") for column in columns] == ["period", "time", "_x0001_a", "_x005F_x0001_a", "b_x0009_c"]
    assert {"_x0001_a", "_x005F_x0001_a", "b\tc"} <= set(texts)
