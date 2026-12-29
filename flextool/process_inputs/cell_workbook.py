"""Open a workbook for reading its cells, or its sheets as tables.

**Cells** (:func:`open_cell_workbook`): ``.xlsx`` with openpyxl (read-only, cached values), ``.ods`` with calamine.  The
readers that walk cells (the format detection, the self-describing reader, the metadata rows, the scenario list
of the window) use the read-only openpyxl interface: ``sheetnames``, ``wb[name]``, ``ws.iter_rows(...,
values_only=True)``, ``ws.cell(row, column).value``, ``close()``.  openpyxl cannot open an OpenDocument
spreadsheet, so an ``.ods`` file is read with calamine into :class:`OdsWorkbook`, which offers the same interface
with the values openpyxl gives for an ``.xlsx``: an empty cell is ``None`` and a whole number an ``int``.

**Tables** (:func:`open_table_workbook`): the import of FlexTool 3.x workbooks reads whole sheets, both formats with
calamine, as rows of cells (:class:`TableWorkbook`).
"""
from __future__ import annotations

import datetime
import logging
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)


class Row(list):
    """The cells of a row of a table, with its *number* in the sheet (or line in the file), counted from 1."""

    __slots__ = ("number",)

    def __init__(self, cells: Iterable[Any], number: int | None) -> None:
        super().__init__(cells)
        self.number = number


#: A table is a list of rows of one length; an empty cell is ``None``.
Table = list[Row]

#: Texts that stand for an empty cell in a table (spreadsheet errors and the usual words for "no value").
_EMPTY_TEXTS = frozenset({
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL",
    "NaN", "None", "n/a", "nan", "null",
})


def is_ods(path: str | Path) -> bool:
    """Whether *path* names an OpenDocument spreadsheet (``.ods``)."""
    return Path(path).suffix.lower() == ".ods"


def _openpyxl_value(value: Any) -> Any:
    """A calamine cell value as openpyxl gives the same cell of an ``.xlsx``."""
    if isinstance(value, str) and value == "":
        return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


class _Cell:
    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value


class OdsSheet:
    """One sheet of an :class:`OdsWorkbook`: its cell values from A1, read once."""

    def __init__(self, title: str, rows: list[list[Any]]) -> None:
        self.title = title
        self._rows = [tuple(_openpyxl_value(v) for v in row) for row in rows]

    def reset_dimensions(self) -> None:
        """Nothing to reset: the rows are read to the sheet's last cell."""

    def iter_rows(self, min_row: int = 1, max_row: int | None = None, min_col: int = 1, max_col: int | None = None,
                  values_only: bool = True) -> Iterator[tuple[Any, ...]]:
        """The values of rows *min_row*..*max_row* and columns *min_col*..*max_col* (1-based, inclusive; openpyxl's
        arguments).  A row is padded with ``None`` up to *max_col* when that is given."""
        if not values_only:
            raise ValueError("An .ods sheet gives cell values only (values_only=True).")
        last_row = len(self._rows) if max_row is None else min(max_row, len(self._rows))
        for row in self._rows[min_row - 1:last_row]:
            if max_col is None:
                yield row[min_col - 1:]
            else:
                cells = row[min_col - 1:max_col]
                yield cells + (None,) * (max_col - min_col + 1 - len(cells))

    def cell(self, row: int, column: int) -> _Cell:
        """The cell at *row*, *column* (1-based); its ``value`` is ``None`` outside the sheet's cells."""
        try:
            return _Cell(self._rows[row - 1][column - 1])
        except IndexError:
            return _Cell(None)


class OdsWorkbook:
    """An ``.ods`` workbook read with calamine, with the read-only openpyxl interface the cell readers use."""

    def __init__(self, path: str | Path) -> None:
        from python_calamine import CalamineWorkbook

        self._workbook = CalamineWorkbook.from_path(str(path))
        self.sheetnames: list[str] = list(self._workbook.sheet_names)

    def __getitem__(self, name: str) -> OdsSheet:
        if name not in self.sheetnames:
            raise KeyError(f"Worksheet {name} does not exist.")
        # From A1 (skip_empty_area=False): the readers address cells by their place on the sheet.
        rows = self._workbook.get_sheet_by_name(name).to_python(skip_empty_area=False)
        return OdsSheet(name, rows)

    def close(self) -> None:
        self._workbook.close()


def open_cell_workbook(path: str | Path):
    """The workbook *path* opened for reading cell values: an ``.ods`` as :class:`OdsWorkbook`, any other as an
    openpyxl workbook loaded read-only with the cached values.  The caller closes it (``close()``)."""
    if is_ods(path):
        return OdsWorkbook(path)
    import openpyxl

    return openpyxl.load_workbook(path, read_only=True, data_only=True)


def _table_value(value: Any) -> Any:
    """A cell of a table: a whole number is an ``int``, an empty cell ``None``, a date a ``datetime``."""
    if isinstance(value, str):
        return None if value in _EMPTY_TEXTS else value
    if isinstance(value, float):
        if value != value:
            return None
        return int(value) if value.is_integer() else value
    if isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
        return datetime.datetime(value.year, value.month, value.day)
    return value


def as_table(rows: list[list[Any]], numbers: Sequence[int] | None = None) -> Table:
    """*rows* as they were read, as a :data:`Table`: every row as wide as the widest.  *numbers*: those of the rows (1, 2,
    ... when not given)."""
    width = max(map(len, rows), default=0)
    return [Row([_table_value(value) for value in row] + [None] * (width - len(row)), number)
            for row, number in zip(rows, numbers or range(1, len(rows) + 1))]


def _openpyxl_rows(path: str | Path, sheet_name: str) -> list[list[Any]]:
    """The rows of a sheet read with openpyxl, without the empty rows at its end; an error value is an empty cell."""
    workbook = open_cell_workbook(path)
    try:
        sheet = workbook[sheet_name]
        sheet.reset_dimensions()
        rows = [[None if cell.data_type == "e" else cell.value for cell in row] for row in sheet.rows]
    finally:
        workbook.close()
    while rows and all(value is None for value in rows[-1]):
        rows.pop()
    return rows


class TableWorkbook:
    """A workbook opened once for all the sheets an import reads as tables (:func:`open_table_workbook`)."""

    def __init__(self, path: str | Path, workbook: Any, sheet_names: list[str]) -> None:
        self.path = Path(path)
        self.sheet_names = sheet_names
        self._workbook = workbook       # calamine's; ``None``: openpyxl reads the sheets

    def table(self, sheet_name: str) -> Table:
        """The cells of a sheet from A1 to its last cell (openpyxl reads a sheet of an ``.xlsx`` that calamine cannot)."""
        if self._workbook is None:
            return as_table(_openpyxl_rows(self.path, sheet_name))
        try:
            rows = self._workbook.get_sheet_by_name(sheet_name).to_python(skip_empty_area=False)
        except Exception as calamine_exc:
            if is_ods(self.path):
                raise ValueError(f"Sheet '{sheet_name}' of the ODS workbook cannot be read: "
                                 f"{calamine_exc}") from calamine_exc
            logger.info("Calamine could not read sheet '%s', trying openpyxl.", sheet_name)
            try:
                rows = _openpyxl_rows(self.path, sheet_name)
            except Exception as exc:
                raise ValueError(f"Neither calamine nor openpyxl can read sheet '{sheet_name}': {exc}") from exc
        return as_table(rows)

    def close(self) -> None:
        if self._workbook is not None:
            self._workbook.close()

    def __enter__(self) -> TableWorkbook:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def open_table_workbook(path: str | Path) -> TableWorkbook:
    """The workbook *path* (.xlsx or .ods) for reading its sheets as tables (calamine; openpyxl for an .xlsx calamine
    cannot open; an .ods only calamine reads, so its error is the one reported)."""
    from python_calamine import CalamineWorkbook, SheetTypeEnum

    try:
        workbook = CalamineWorkbook.from_path(str(path))
        return TableWorkbook(path, workbook, [sheet.name for sheet in workbook.sheets_metadata
                                              if sheet.typ == SheetTypeEnum.WorkSheet])
    except Exception as calamine_exc:
        if is_ods(path):
            raise ValueError(f"'{path}' cannot be read as an ODS workbook: {calamine_exc}") from calamine_exc
    try:
        cells = open_cell_workbook(path)
    except Exception as exc:
        raise ValueError(f"'{path}' cannot be read as an Excel or ODS workbook: {exc}") from exc
    try:
        return TableWorkbook(path, None, [sheet.title for sheet in cells.worksheets])
    finally:
        cells.close()
