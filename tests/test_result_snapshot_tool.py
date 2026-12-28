"""``tools/result_compare.py`` as a gate: two folders of result files made here by hand are equal, and each kind of fault put
into one of them is found.  The numbers inside the limits (last digits) pass and are told."""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import polars as pl
import pytest
import xlsxwriter

pytestmark = pytest.mark.dev_tools

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

from result_compare import compare_trees  # noqa: E402

TABLE = pl.DataFrame({"('S', 'u1')": [1.5, 0.0, None, 1e6], "('S', 'u2')": [2.5, 3.5, 4.5, 5.5],
                      "period": ["p10", "p10", "p5", "p5"], "time": ["t1", "t2", "t1", "t2"]})
FOOTER = {"flextool": json.dumps({"idx": ["period", "time"], "col": ["scenario", "unit"]})}
CSV = "period,time,u1,u2\np10,t1,1.5,0\np10,t2,,632.68646\n"
VALUES = json.dumps({"type": "map", "index_type": "str", "data": [["p10", 1.5], ["p5", 0.0]]})


def _parquet(folder: Path, frame: pl.DataFrame = TABLE, footer: dict = FOOTER) -> None:
    frame.write_parquet(folder / "table.parquet", metadata=footer)


def _csv(folder: Path, text: str = CSV) -> None:
    (folder / "table.csv").write_bytes(text.encode())


def _workbook(folder: Path, value: "float | None" = 1.5, *, merged: str = "A1:B1", sheet_change=lambda sheet: None, **cell_format) -> None:
    with xlsxwriter.Workbook(folder / "book.xlsx") as book:
        book.add_worksheet("Units")
        sheet = book.add_worksheet("table")
        sheet.merge_range(merged, "S")
        if value is not None:
            sheet.write_number(1, 0, value, book.add_format(cell_format))
        sheet.write_string(1, 1, "MW")
        sheet.write_row(2, 0, [2.5, 3.5])
        sheet_change(sheet)


def _database(folder: Path, values: str = VALUES, change: str = "") -> None:
    path = folder / "results.sqlite"
    path.unlink(missing_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""create table entity_class (id, name, description, display_order, active_by_default);
            create table entity_class_dimension (entity_class_id, dimension_id, position);
            create table entity (id, class_id, name, description); create table entity_element (entity_id, element_id, position);
            create table alternative (id, name, description); create table entity_alternative (entity_id, alternative_id, active);
            create table parameter_group (id, name); create table parameter_type (parameter_definition_id, rank, type);
            create table parameter_definition (id, entity_class_id, name, description, default_type, default_value, parameter_group_id);
            create table scenario (id, name); create table scenario_alternative (scenario_id, alternative_id, rank);
            create table parameter_value (entity_id, parameter_definition_id, alternative_id, type, value);
            insert into entity_class values (1, 'unit', 'A unit', 1, 1), (2, 'node', 'A node', 2, 1), (3, 'unit__node', null, 3, 1);
            insert into entity_class_dimension values (3, 1, 0), (3, 2, 1);
            insert into entity values (1, 1, 'u1', 'the first'), (2, 2, 'n1', null), (3, 3, 'u1__n1', null), (4, 2, 'n2', null);
            insert into entity_element values (3, 1, 0), (3, 2, 1);
            insert into alternative values (1, 'S', 'results'); insert into entity_alternative values (1, 1, 1);
            insert into parameter_definition values (1, 1, 'flow_t', '[MW] flow', null, null, null);""")
        db.execute("insert into parameter_value values (1, 1, 1, 'map', ?)", (values.encode(),))
        db.executescript(change)
        db.commit()


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path]:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    for write in (_parquet, _csv, _workbook, _database):
        write(a)
    (a / "plan.json").write_text(json.dumps({"title": "x", "limits": [0.0, 10.5]}), encoding="utf-8")
    shutil.copytree(a, b)
    return a, b


def _set(row: int, column: str, value) -> pl.DataFrame:
    cells = TABLE[column].to_list()
    cells[row] = value
    return TABLE.with_columns(pl.Series(column, cells, dtype=TABLE[column].dtype))


U1, U2 = "('S', 'u1')", "('S', 'u2')"
FAULTS = {
    "a changed cell": (lambda b: _parquet(b, _set(0, U1, 1.6)), "values differ"),
    "a cell changed beside a large one": (lambda b: _parquet(b, _set(0, U1, 1.5 + 1e-5)), "values differ"),
    "two rows changed places": (lambda b: _parquet(b, TABLE[[1, 0, 2, 3]]), "the order of the rows differ"),
    "a row less": (lambda b: _parquet(b, TABLE[:3]), "4 / 3 rows"),
    "columns changed places": (lambda b: _parquet(b, TABLE.select(U2, U1, "period", "time")), "the order of the columns"),
    "a column less": (lambda b: _parquet(b, TABLE.drop(U2)), "the columns differ"),
    "a lost empty cell": (lambda b: _parquet(b, _set(2, U1, 0.0)), "empty on one side only"),
    "NaN for an empty cell": (lambda b: _parquet(b, _set(2, U1, float("nan"))), "empty on one side only"),
    "0 on one side only": (lambda b: _parquet(b, _set(1, U1, 1e-9)), "0 on one side only"),
    "a zero with a sign": (lambda b: _parquet(b, _set(1, U1, -0.0)), "zeros with another sign"),
    "another type": (lambda b: _parquet(b, TABLE.with_columns(pl.col(U2).cast(pl.Float32))), "type Float64 / Float32"),
    "another label": (lambda b: _parquet(b, _set(3, "period", "p6")), "the labels differ"),
    "another level name": (lambda b: _parquet(b, footer={"flextool": json.dumps({"idx": ["period", "time"], "col": ["scenario", "node"]})}),
                           "footer flextool differs"),
    "a CSV cell": (lambda b: _csv(b, CSV.replace("632.68646", "632.68746")), "632.68646 / 632.68746"),
    "an empty CSV cell": (lambda b: _csv(b, CSV.replace("t2,,", "t2,0,")), "'' / '0'"),
    "a whole number with a point": (lambda b: _csv(b, CSV.replace("1.5,0", "1.5,0.0")), "a whole number written as"),
    "a CSV number that is not rounded": (lambda b: _csv(b, CSV.replace("632.68646", "632.686463125")), "more than 8 digits, 632.68646 / 632.686463125"),
    "quotes in a CSV file": (lambda b: _csv(b, CSV.replace("p10,t2", 'p10,"t2"')), "rows with other quotes, first row 2"),
    "the last line end of a CSV file": (lambda b: _csv(b, CSV[:-1]), "the last line has an end on one side only"),
    "infinity in other words": (lambda b: _csv(b, CSV.replace("1.5,0", "1.5,inf")), "'0' / 'inf'"),
    "a CSV label": (lambda b: _csv(b, CSV.replace("p10,t2", "p5,t2")), "'p10' / 'p5'"),
    "a cell of the workbook": (lambda b: _workbook(b, 1.6), "values differ"),
    "an emptied number cell": (lambda b: _workbook(b, None), "1.5 / None"),
    "a number format": (lambda b: _workbook(b, num_format="0.00"), "another number format"),
    "a fill colour": (lambda b: _workbook(b, bg_color="#FF0000"), "another fill"),
    "a font colour": (lambda b: _workbook(b, font_color="#FF0000"), "another font colour"),
    "italics": (lambda b: _workbook(b, italic=True), "another font"),
    "a border": (lambda b: _workbook(b, bottom=1), "another border"),
    "wrapped text": (lambda b: _workbook(b, text_wrap=True), "another alignment"),
    "a comment": (lambda b: _workbook(b, sheet_change=lambda s: s.write_comment("A2", "why")), "comment None / 'why'"),
    "a row height": (lambda b: _workbook(b, sheet_change=lambda s: s.set_row(1, 40)), "row heights of 2"),
    "a column width": (lambda b: _workbook(b, sheet_change=lambda s: s.set_column(1, 1, 40)), "column widths of B"),
    "an autofilter": (lambda b: _workbook(b, sheet_change=lambda s: s.autofilter("A2:B3")), "autofilter None / A2:B3"),
    "a hidden sheet": (lambda b: _workbook(b, sheet_change=lambda s: s.hide()), "visibility visible / hidden"),
    "frozen panes": (lambda b: _workbook(b, sheet_change=lambda s: s.freeze_panes(1, 0)), "frozen panes None / A2"),
    "other merged cells": (lambda b: _workbook(b, merged="A1:C1"), "merged cells"),
    "a value of the database": (lambda b: _database(b, VALUES.replace("1.5", "1.6")), "values differ"),
    "an index of the database": (lambda b: _database(b, VALUES.replace("p5", "p6")), "p5"),
    "the description of a parameter": (lambda b: _database(b, change="update parameter_definition set description = '[GW] flow'"), "parameters: 1 / 1, 1 / 1 on"),
    "the description of a class": (lambda b: _database(b, change="update entity_class set description = 'x' where id = 1"), "classes: 3 / 3, 1 / 1 on"),
    "the description of an entity": (lambda b: _database(b, change="update entity set description = null where id = 1"), "entities: 4 / 4, 1 / 1 on"),
    "the members of an entity": (lambda b: _database(b, change="update entity_element set element_id = 4 where element_id = 2"), "entities: 4 / 4, 1 / 1 on"),
    "an entity that is not active": (lambda b: _database(b, change="update entity_alternative set active = 0"), "entity alternatives: 1 / 1"),
    "a value of a plan": (lambda b: (b / "plan.json").write_text(json.dumps({"title": "x", "limits": [0.0, 10.6]}), encoding="utf-8"), "values differ"),
    "a file less": (lambda b: (b / "table.csv").unlink(), "only in"),
}


@pytest.mark.parametrize("name", FAULTS)
def test_every_kind_of_fault_is_found(folders, name):
    a, b = folders
    change, expected = FAULTS[name]
    change(b)
    _, differences = compare_trees(a, b)
    assert len(differences) == 1, "the fault, and no other"
    (difference,) = differences.values()
    assert any(expected in fault for fault in difference.faults), difference.faults


def test_equal_folders_and_last_digits_pass(folders):
    a, b = folders
    assert compare_trees(a, b) == (5, {})
    # 1e6 is the largest number of the column: 1e-7 is 1e-13 of it.  The 8th digit of a CSV number may differ by one.
    _parquet(b, _set(0, U1, 1.5 + 1e-7))
    _csv(b, CSV.replace("632.68646", "632.68647"))
    count, differences = compare_trees(a, b)
    assert count == 5
    assert {name: (d.faults, d.notes) for name, d in differences.items()} == {
        "table.csv": ([], ["1 cells differ in the 8th digit"]), "table.parquet": ([], ["1 numbers differ in the last digits"])}


def test_labels_that_look_like_numbers_are_compared_as_text(folders):
    """2030.10 and 2030.1 are the same number and two names; the datapackage tells the label columns, else it is the first one."""
    a, b = folders
    fields = [{"name": "u", "flextool:semantics": "average"}, {"name": "year", "flextool:semantics": "dimension"}]
    for folder, year in ((a, "2030.10"), (b, "2030.1")):
        (folder / "table.csv").write_text(f"x,year\n2030.10,{year}\n", encoding="utf-8")
        (folder / "plot.csv").write_text(f"year,x\n{year},1.5\n", encoding="utf-8")
        (folder / "datapackage.json").write_text(json.dumps(
            {"resources": [{"path": "table.csv", "schema": {"fields": fields}, "dialect": {"headerRows": [1]}}]}), encoding="utf-8")
    _, differences = compare_trees(a, b)
    assert {name: d.faults for name, d in differences.items()} == {
        "plot.csv": ["row 1, column 0: '2030.10' / '2030.1'"], "table.csv": ["row 1, column 1: '2030.10' / '2030.1'"]}


def test_nan_and_a_signed_zero_are_faults_in_a_new_file_whatever_the_old_one_has(folders):
    a, b = folders
    bad = _set(2, U1, float("nan")).with_columns(pl.Series(U2, [-0.0, 3.5, 4.5, 5.5]))
    for folder in (a, b):
        _parquet(folder, bad)
    _, differences = compare_trees(a, b)
    assert differences["table.parquet"].faults == [
        f"column {U1}: 1 cells are NaN in the new file (1 in the old one)", f"column {U2}: 1 cells are -0.0 in the new file (1 in the old one)"]
    _parquet(b)
    _, differences = compare_trees(a, b)
    assert f"column {U1}: 1 cells were NaN in the old file" in differences["table.parquet"].notes
