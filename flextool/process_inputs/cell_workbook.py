"""Open a workbook for reading its cells: ``.xlsx`` with openpyxl (read-only, cached values), ``.ods`` with calamine.

The readers that walk cells (the format detection, the self-describing reader, the metadata rows, the scenario list
of the window) use the read-only openpyxl interface: ``sheetnames``, ``wb[name]``, ``ws.iter_rows(...,
values_only=True)``, ``ws.cell(row, column).value``, ``close()``.  openpyxl cannot open an OpenDocument
spreadsheet, so an ``.ods`` file is read with calamine into :class:`OdsWorkbook`, which offers the same interface
with the values openpyxl gives for an ``.xlsx``: an empty cell is ``None`` and a whole number an ``int``.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any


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
