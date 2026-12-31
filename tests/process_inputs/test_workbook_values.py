"""What the import makes of the cells of a workbook: FlexTool's own values (``sheet_values``), and what of them reaches the
database.

Each case is one small sheet.  By hand, from ``docs/excel_interface.md`` and the rules of the reader:
- the data type row says how a cell is read: with ``float`` in it a number where the cell is one (also ``inf``), else a text;
- an index is a text; for ``unit.delay`` it is a number.  Some numbers among texts: all are texts;
- rows keep their order; the levels of a map of several levels are put in numeric order where all their indexes are whole numbers;
- an array has the type of its first cell;
- a key that stands twice stays twice (the run refuses it), on several levels and in a ladder the first and the last one counts.
"""
from __future__ import annotations

import datetime
import json

import pytest

from flextool.input_data import ArrayValue, MapValue
from flextool.process_inputs.read_self_describing_excel import SheetGrid, read_sheet
from flextool.process_inputs.write_self_describing_to_db import sheet_values, write_sheet_data_to_db
from tests.db_utils import database_rows, new_db

INF = float("inf")


def _grid(rows: list[tuple]) -> SheetGrid:
    return SheetGrid("cells", rows, len(rows), max(map(len, rows)))


def _sheet(cls: str, name: str, data_type: str, rows: list[tuple], *indexes: str) -> SheetGrid:
    """A sheet with one parameter: each row holds a cell per index, then the value."""
    pad = [None] * len(indexes)
    return _grid([
        ("navigate", None, *pad, "description"), (None, None, *pad, "data type", data_type),
        ("alternative", f"entity: {cls}", *(f"index: {i}" for i in indexes), "parameter", name),
        *(("base", "e", *row[:-1], None, row[-1]) for row in rows)])


def _ladder(rows: list[tuple]) -> SheetGrid:
    return _grid([
        ("navigate", None, None, "ladder", "price_ladder_annual"), (None, None, None, "data type", "float", "float"),
        ("alternative", "entity: commodity", "index: tier", "parameter", "price", "quantity"),
        *(("base", "e", tier, None, price, quantity) for tier, price, quantity in rows)])


def _value(grid: SheetGrid):
    (value,) = sheet_values(read_sheet(grid)).values()
    return value


@pytest.mark.parametrize(("data_type", "cell", "value"), [
    ("float", 5, 5.0), ("float", "1e3", 1000.0), ("float", "-inf", -INF), ("float", "dear", "dear"), ("float", "(null)", None),
    ("string", 5, "5"), ("string", "01", "01"), ("string", "(empty)", ""), ("string", datetime.datetime(2050, 1, 1), "2050-01-01 00:00:00"),
    ("string/float", "1h", "1h"), ("boolean", True, True), ("boolean", "false", False),
])
def test_a_constant(data_type, cell, value):
    read = _value(_sheet("node", "inflow", data_type, [(cell,)]))
    assert (type(read), read) == (type(value), value)


@pytest.mark.parametrize(("grid", "value", "stored"), [
    (_sheet("node", "inflow", "string/float (1d-map)", [("p10", 1), ("p2", "x"), ("p3", "(null)"), ("p4", "inf")], "period"),
     MapValue("period", "str", ["p10", "p2", "p3", "p4"], [1.0, "x", None, INF]),
     {"index_type": "str", "rank": 1, "data": [["p10", 1.0], ["p2", "x"], ["p3", None], ["p4", INF]], "index_name": "period"}),
    (_sheet("node", "inflow", "float (1d-map)", [(datetime.datetime(2050, 1, 1, 1), 1), (1, 2), ("1h", 3)], "x"),
     MapValue("x", "str", ["2050-01-01 01:00:00", "1", "1h"], [1.0, 2.0, 3.0]),
     {"index_type": "str", "rank": 1, "data": [["2050-01-01 01:00:00", 1.0], ["1", 2.0], ["1h", 3.0]]}),
    (_sheet("node", "inflow", "float (1d-map)", [("p1", 1), ("p1", 2)], "period"),
     MapValue("period", "str", ["p1", "p1"], [1.0, 2.0]),
     {"index_type": "str", "rank": 1, "data": [["p1", 1.0], ["p1", 2.0]], "index_name": "period"}),
    (_sheet("node", "inflow", "float (1d-map)", [(None, "(empty)")], "period"),
     MapValue("period", "str", [], []), {"index_type": "str", "rank": 1, "data": [], "index_name": "period"}),
    (_sheet("unit", "delay", "float (1d-map)", [(2, 0.2), ("0.5", 0.8)], "hour"),
     MapValue("hour", "float", [2.0, 0.5], [0.2, 0.8]),
     {"index_type": "float", "rank": 1, "data": [[2.0, 0.2], [0.5, 0.8]], "index_name": "hour"}),
    (_sheet("unit", "delay", "float (1d-map)", [("late", 0.2), (2, 0.8)], "hour"),
     MapValue("hour", "str", ["late", "2.0"], [0.2, 0.8]),
     {"index_type": "str", "rank": 1, "data": [["late", 0.2], ["2.0", 0.8]], "index_name": "hour"}),
    (_sheet("unit", "delay", "float (1d-map)", [(2, 0.2), ("late", 0.8)], "hour"),
     MapValue("hour", "float", ["2.0", "late"], [0.2, 0.8]),
     {"index_type": "float", "rank": 1, "data": [["2.0", 0.2], ["late", 0.8]], "index_name": "hour"}),
    (_sheet("node", "inflow", "float (3d-map)", [("b2", "s1", 10, 1), ("b2", "s1", 2, "(null)"), ("b1", "s1", 1, 3), ("b1", "s1", 1, 4)],
            "branch", "x", "time"),
     MapValue("branch", "str", ["b2", "b1"], [
         MapValue("x", "str", ["s1"], [MapValue("time", "str", ["2", "10"], [None, 1.0])]),
         MapValue("x", "str", ["s1"], [MapValue("time", "str", ["1"], [3.0])])]),
     {"index_type": "str", "rank": 3, "data": [
         ["b2", {"type": "map", "index_type": "str", "rank": 2, "data": [
             ["s1", {"type": "map", "index_type": "str", "rank": 1, "data": [["2", None], ["10", 1.0]], "index_name": "time"}]]}],
         ["b1", {"type": "map", "index_type": "str", "rank": 2, "data": [
             ["s1", {"type": "map", "index_type": "str", "rank": 1, "data": [["1", 3.0]], "index_name": "time"}]]}]], "index_name": "branch"}),
    (_ladder([(10, 30, "inf"), (2, 20, None), (1, 5, 100), (1, 10, 200)]),
     MapValue("tier", "str", ["1", "2", "10"], [
         MapValue("x", "str", ["price", "quantity"], [10.0, 200.0]), MapValue("x", "str", ["price", "quantity"], [20.0, None]),
         MapValue("x", "str", ["price", "quantity"], [30.0, INF])]),
     {"index_type": "str", "rank": 2, "data": [
         [tier, {"type": "map", "index_type": "str", "rank": 1, "data": [["price", price], ["quantity", quantity]]}]
         for tier, price, quantity in (("1", 10.0, 200.0), ("2", 20.0, None), ("10", 30.0, INF))], "index_name": "tier"}),
    (_sheet("model", "solves", "string (array)", [(0, "a"), (1, "01")], "solve"),
     ArrayValue("solve", "str", ["a", "01"]), {"value_type": "str", "data": ["a", "01"], "index_name": "solve"}),
    (_sheet("model", "solves", "string/float (array)", [(0, 1), (1, "2.5")], "i"),
     ArrayValue("i", "float", [1.0, 2.5]), {"value_type": "float", "data": [1.0, 2.5]}),
    (_sheet("model", "solves", "string/float (array)", [(0, "a"), (1, 2)], "i"),
     ArrayValue("i", "str", ["a", "2.0"]), {"value_type": "str", "data": ["a", "2.0"]}),
    (_sheet("model", "solves", "string (array)", [(None, "(empty)")], "solve"),
     ArrayValue("solve", "float", []), {"value_type": "float", "data": [], "index_name": "solve"}),
], ids=["map", "keys that are dates and numbers", "a key twice", "empty map", "number keys", "a text, then a number key",
        "a number, then a text key", "three levels", "ladder", "texts", "numbers", "a text, then a number", "empty array"])
def test_a_value_of_several_cells(tmp_path, grid, value, stored):
    sheet = read_sheet(grid)
    (key, read), = sheet_values(sheet).items()
    assert read == value
    write_sheet_data_to_db([sheet], new_db(tmp_path / "db.sqlite"))
    assert database_rows(tmp_path / "db.sqlite")["values"][key] == (
        "map" if isinstance(value, MapValue) else "array", json.dumps(stored).encode())


def test_nan_is_written(tmp_path):
    """The text ``nan`` in a column of numbers, which the export writes for one."""
    write_sheet_data_to_db([read_sheet(_sheet("node", "inflow", "float (1d-map)", [("p1", "nan")], "period")),
                            read_sheet(_sheet("node", "peak_inflow", "float", [("nan",)]))], new_db(tmp_path / "db.sqlite"))
    values = database_rows(tmp_path / "db.sqlite")["values"]
    assert values["node", ("e",), "peak_inflow", "base"] == ("float", b"NaN")
    assert values["node", ("e",), "inflow", "base"] == (
        "map", b'{"index_type": "str", "rank": 1, "data": [["p1", NaN]], "index_name": "period"}')


@pytest.mark.parametrize(("cells", "message"), [
    ((1, "a"), "Not all array's values are of the same type."),
    (("(null)", "a"), r"The array model.solves of e in alternative 'base' has a cell \(null\): an array cannot hold a null."),
    ((1, "(null)"), "an array cannot hold a null"), (("(null)", "(null)"), "an array cannot hold a null"),
])
def test_an_array_that_cannot_be_read_stops_the_import(tmp_path, cells, message):
    sheet = read_sheet(_sheet("model", "solves", "string/float (array)", list(enumerate(cells)), "solve"))
    url = new_db(tmp_path / "db.sqlite")
    with pytest.raises(ValueError, match=message):
        write_sheet_data_to_db([sheet], url)
    assert database_rows(tmp_path / "db.sqlite")["values"] == {}
