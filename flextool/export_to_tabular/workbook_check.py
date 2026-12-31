"""The check of the export: every value of the database is in the workbook as the import reads it back.

Each parameter sheet is read back, right after it is written, by the functions of the import
(``process_inputs.write_self_describing_to_db.sheet_values``), and its values are compared with the database's.  A value
that no sheet gives back stops the export with a message that names it (:class:`UnexportableValueError`): a workbook
without it, or with another value in its place, would lose it on import without a word.
"""

from __future__ import annotations

import math
from typing import Any

from openpyxl.worksheet.worksheet import Worksheet
from spinedb_api import Array, Map

from flextool.export_to_tabular.db_reader import (
    DatabaseContents,
    OtherValue,
    UnexportableValueError,
    map_leaves,
    reads_as_number,
)
from flextool.export_to_tabular.excel_writer._common import _index_texts
from flextool.export_to_tabular.sheet_config import _ladder_kind, is_ladder_value, numeric_type_list
from flextool.input_data import ArrayValue, MapValue
from flextool.process_inputs.read_self_describing_excel import EMPTY_MARKER, NULL_MARKER, SheetGrid, read_sheet
from flextool.process_inputs.write_self_describing_to_db import _natural_key, sheet_values
from flextool.update_flextool.shipped_schema import ranks_in_words, shipped_schema


def _grid(ws: Worksheet) -> SheetGrid:
    """The cell values of the written sheet *ws*, as the import reads them from the saved file."""
    by_row: dict[int, dict[int, Any]] = {}
    for (row, column), cell in ws._cells.items():
        if cell.value is not None:
            by_row.setdefault(row, {})[column] = cell.value
    last = max(by_row, default=1)
    rows = [tuple(map(by_row[r].get, range(1, max(by_row[r]) + 1))) if r in by_row else () for r in range(1, last + 1)]
    return SheetGrid(ws.title, rows, last, max(map(len, rows), default=1))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _own_value(read: Any) -> Any:
    """A value of the import as FlexTool's own.  ``sheet_values`` gives the ``Map`` and ``Array`` that the import writes
    to the database: this is the one place of the export that knows them, until the import has FlexTool's values too."""
    if isinstance(read, Map):
        return MapValue(read.index_name, "float" if read.index_type is float else "str", read.indexes.tolist(),
                        [_own_value(v) if isinstance(v, (Map, Array)) else v for v in read.values])
    if isinstance(read, Array):
        return ArrayValue(read.index_name, "str" if read.value_type is str else "float", list(read.values))
    return read


def _in_import_order(indexes: list[str], values: list) -> tuple[list[str], list]:
    """The *indexes* and *values* of a level of a ladder or a multi-index map in the order of the import, which puts a
    level of whole numbers in numeric order."""
    keys = [_natural_key(i) for i in indexes]
    if any(kind != 0 for kind, _value in keys) or keys == sorted(keys):
        return indexes, values
    order = sorted(range(len(indexes)), key=keys.__getitem__)
    return [indexes[i] for i in order], [values[i] for i in order]


def _same_indexes(stored: list[str], read: MapValue) -> bool:
    """Whether *read* has the indexes *stored*, a number (hours, a load level) in any spelling."""
    texts = _index_texts(read.indexes)
    if stored == texts:
        return True
    try:
        return all(isinstance(i, float) for i in read.indexes) and list(map(float, stored)) == list(map(float, texts))
    except ValueError:
        return False


def _is_empty(value: Any) -> bool:
    """Whether *value* is a map or an array without values."""
    return not value.size if isinstance(value, MapValue) else isinstance(value, ArrayValue) and not value.values


def same_value(stored: Any, read: Any, *, ladder: bool = False, nested: bool = False) -> bool:
    """Whether the value *read* back from the workbook is the *stored* one: the same numbers and texts under the same
    indexes in the same order (:func:`_in_import_order`).

    The import has no other form for these, which mean the same: an empty array and an empty map; one text of a
    parameter that takes an array, and the array of that text; with *ladder*, a tier without a ``quantity`` and one
    whose ``quantity`` is null.  *nested*: the map is a level of a multi-index map."""
    if _is_empty(stored):
        return _is_empty(read)
    if isinstance(stored, MapValue):
        if not isinstance(read, MapValue):
            return False
        indexes, values = _index_texts(stored.indexes), stored.values
        has_branches = any(isinstance(v, MapValue) for v in values)
        nested = nested or ladder or has_branches
        if ladder and not has_branches:  # the price and quantity of a tier
            tiers = [{i: v for i, v in zip(_index_texts(m.indexes), m.values) if v is not None} for m in (stored, read)]
            return bool(tiers[0]) and tiers[0].keys() == tiers[1].keys() and all(
                same_value(v, tiers[1][i]) for i, v in tiers[0].items())
        if nested:
            indexes, values = _in_import_order(indexes, values)
        if not _same_indexes(indexes, read):
            return False
        if set(map(type, values)) == {float} and values == read.values:
            return True  # the common case of a long series; a NaN is not equal here, but below
        return all(same_value(v, w, ladder=ladder, nested=True) for v, w in zip(values, read.values))
    if isinstance(stored, ArrayValue) or isinstance(read, ArrayValue):
        mine, other = (v.values if isinstance(v, ArrayValue) else [v] for v in (stored, read))
        return len(mine) == len(other) and all(map(same_value, mine, other))
    if _is_number(stored):
        return _is_number(read) and (stored == read or (math.isnan(stored) and math.isnan(read)))
    return type(stored) is type(read) and stored == read


def _map_levels(value: MapValue) -> int | str:
    """The number of index levels of a stored map, or in words what keeps it off a sheet of one depth."""
    values = value.values
    branches = [v for v in values if isinstance(v, MapValue)]
    if not branches:
        return 1 if values else "with an empty branch"
    if len(branches) < len(values):
        return ("with a null in place of a whole branch" if all(v is None or isinstance(v, MapValue) for v in values)
                else "whose branches differ in depth")
    levels = {_map_levels(v) for v in branches}
    wrong = sorted(x for x in levels if isinstance(x, str))
    if wrong:
        return wrong[0]
    return "whose branches differ in depth" if len(levels) > 1 else levels.pop() + 1


def _number_like(value: MapValue) -> str | None:
    """A text of the map that the import reads as a number in a column of texts and numbers; None without one."""
    return next((leaf for leaf in map_leaves(value) if isinstance(leaf, str) and reads_as_number(leaf)), None)


def _described(value: Any) -> str:
    """The kind of a stored value in words."""
    if isinstance(value, OtherValue):
        return value.described
    if _is_empty(value):
        return "an empty map" if isinstance(value, MapValue) else "an empty array"
    if isinstance(value, MapValue):
        levels = _map_levels(value)
        if isinstance(levels, str):
            return f"a map {levels}"
        text = _number_like(value)
        return f"a map with {levels} index level{'' if levels == 1 else 's'}" + (
            f" and the text '{text}', which a column that also has numbers gives back as a number" if text else "")
    if isinstance(value, str):
        if value in (NULL_MARKER, EMPTY_MARKER):
            return f"the text {value}, which stands for a value without cells in a workbook"
        return "a text with a space at its start or end" if value != value.strip() else "a text"
    if isinstance(value, ArrayValue):
        return "an array"
    return "a null" if value is None else "a number" if _is_number(value) else f"a {type(value).__name__} value"


def _types_taken(cls: str, name: str) -> tuple[tuple[str, int], ...]:
    """The value types ``(type, map rank)`` the shipped schema has for a parameter, of one that takes a number or a tier
    ladder those of its numbers; empty for a parameter it does not have."""
    if _ladder_kind(cls, name) != "mixed":
        return tuple(shipped_schema().value_types.get((cls, name), ()))
    return tuple(("map", int(t[0])) if t.endswith("d_map") else (t, 0) for t in numeric_type_list(cls, name))


class WorkbookCheck:
    """The values of *db_contents* that the sheets given to :meth:`add` give back; :meth:`finish` raises for the rest."""

    def __init__(self, db_contents: DatabaseContents) -> None:
        self._db_contents = db_contents
        self._read: set[tuple] = set()  # the keys a sheet gave a value: the import takes the first
        self._kept: set[tuple] = set()  # those whose value is the database's
        self._on_sheets: set[tuple[str, str]] = set()  # (class, parameter) with a place on a sheet
        self._unreadable: list[str] = []

    def add(self, ws: Worksheet, classes: list[str], parameters: list[str]) -> None:
        """Read back the written sheet *ws* with the *parameters* of the entity *classes*."""
        self._on_sheets.update((cls, name) for cls in classes for name in parameters)
        try:
            sheet = read_sheet(_grid(ws))
            values = sheet_values(sheet) if sheet is not None else {}
        except ValueError as exc:
            self._unreadable.append(f"sheet '{ws.title}': {exc}")
            return
        stored = self._db_contents.parameter_values
        for key, value in values.items():
            if key in stored and key not in self._read:
                self._read.add(key)
                ladder = _ladder_kind(key[0], key[2]) == "only" or is_ladder_value(key[0], key[2], stored[key])
                if same_value(stored[key], _own_value(value), ladder=ladder):
                    self._kept.add(key)

    def finish(self, include_groups: set[str] | None) -> None:
        """Raise :class:`UnexportableValueError` for the values no sheet gave back.

        Not missing: the values of the parameters that *include_groups* leaves out, and ``model.version`` (the data
        version is on the navigate sheet)."""
        dc = self._db_contents
        lost = [key for key in dc.parameter_values
                if key not in self._kept and (key[0], key[2]) != ("model", "version")
                and (include_groups is None or dc.param_to_group.get((key[0], key[2])) in include_groups)]
        if lost:
            raise UnexportableValueError(self._message(lost))

    def _message(self, lost: list[tuple]) -> str:
        dc = self._db_contents
        # First those of a type the parameter does not take: they can take a valid value of the same sheet with them.
        lost = sorted(lost, key=self._is_taken)
        named = [f"{cls} {', '.join(map(str, byname))} {name} in alternative {alt} "
                 f"({_described(dc.parameter_values[(cls, byname, name, alt)])})" for cls, byname, name, alt in lost[:5]]
        reasons = dict.fromkeys(self._reason(cls, name) for cls, _byname, name, _alt in lost[:5])
        reasons |= {f"The import could not read {text}.": None for text in self._unreadable}
        reasons["Correct or remove the value in the database and export again."] = None
        return (f"The workbook cannot hold {len(lost)} value{'s' if len(lost) > 1 else ''} of the database, so it is not "
                f"written: {'; '.join(named)}{' and more' if len(lost) > 5 else ''}.  {'  '.join(reasons)}")

    def _reason(self, cls: str, name: str) -> str:
        """What the parameter takes, or that FlexTool has no such parameter."""
        types = _types_taken(cls, name)
        if types:
            ladder = {None: "", "mixed": ", or a tier ladder (its level named tier)"}.get(_ladder_kind(cls, name))
            return f"{cls} {name} takes {'a tier ladder' if ladder is None else ranks_in_words(types) + ladder}."
        return f"{cls} {name} is no parameter of FlexTool."

    def _is_taken(self, key: tuple) -> bool:
        """Whether the parameter of the value at *key* takes a value of its type."""
        value, types = self._db_contents.parameter_values[key], _types_taken(key[0], key[2])
        if isinstance(value, OtherValue):
            return False
        if isinstance(value, MapValue):
            return ("map", _map_levels(value)) in types
        kind = "array" if isinstance(value, ArrayValue) else "str" if isinstance(value, str) else "float"
        return kind in {name for name, _rank in types}
