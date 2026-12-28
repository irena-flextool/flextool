"""The cells of a result workbook, written by hand from the rules in ``_excel_writer``: what each sheet holds for a table with several
header rows, a text table, a set and a total; and what Excel cannot hold."""
from __future__ import annotations

from pathlib import Path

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


@pytest.mark.parametrize("columns", [["group"], ["group", "node"]], ids=["one_level", "two_levels"])
def test_a_table_that_does_not_fit_on_a_sheet_is_refused(tmp_path: Path, monkeypatch, columns: list[str]):
    """The three rows of the table with its header rows (1; 2 and the names of the row levels) need one row more than there are."""
    monkeypatch.setattr(_excel_writer, "_MAX_ROWS", 3 + (1 if len(columns) == 1 else 3) - 1)
    big = ResultTable(STEPS, pl.DataFrame({level: ["x"] for level in columns}), pl.DataFrame({"a": [1.0, 2.0, 3.0]}))
    with pytest.raises(ValueError, match=r"The sheet 'sheet' needs \d rows and 3 columns; a sheet of Excel has at most"):
        _sheet(tmp_path, big)
