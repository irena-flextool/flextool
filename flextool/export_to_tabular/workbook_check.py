"""The check of the export: every value of the database is in the workbook as the import reads it back.

Each parameter sheet is read back, right after it is written, by the functions of the import
(``process_inputs.write_self_describing_to_db.sheet_values``), and its values are compared with the database's.  A value
that no sheet gives back stops the export with a message that names it (:class:`UnexportableValueError`): a workbook
without it, or with another value in its place, would lose it on import without a word.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from openpyxl.worksheet.worksheet import Worksheet
from spinedb_api import Array, Map

from flextool.export_to_tabular.db_reader import DatabaseContents, map_leaves, reads_as_number, value_type
from flextool.export_to_tabular.excel_writer._common import _index_texts
from flextool.export_to_tabular.sheet_config import UnexportableValueError, _ladder_kind, is_ladder_value, numeric_type_list
from flextool.process_inputs.read_self_describing_excel import EMPTY_MARKER, NULL_MARKER, SheetGrid, read_sheet
from flextool.process_inputs.write_self_describing_to_db import _natural_key, sheet_values
from flextool.update_flextool import FLEXTOOL_DB_VERSION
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
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def _in_import_order(indexes: list[str], values: Any) -> tuple[list[str], Any]:
    """The *indexes* and *values* of a level of a ladder or a multi-index map in the order of the import, which puts a
    level of whole numbers in numeric order."""
    keys = [_natural_key(i) for i in indexes]
    if any(kind != 0 for kind, _value in keys) or keys == sorted(keys):
        return indexes, values
    order = sorted(range(len(indexes)), key=keys.__getitem__)
    return [indexes[i] for i in order], [values[i] for i in order]


def _same_indexes(stored: list[str], read: Map) -> bool:
    """Whether *read* has the indexes *stored*, a number (hours, a load level) in any spelling."""
    texts = _index_texts(read.indexes)
    if stored == texts:
        return True
    try:
        return all(isinstance(i, float) for i in read.indexes) and list(map(float, stored)) == list(map(float, texts))
    except ValueError:
        return False


def same_value(stored: Any, read: Any, *, ladder: bool = False, nested: bool = False) -> bool:
    """Whether the value *read* back from the workbook is the *stored* one: the same numbers and texts under the same
    indexes in the same order (:func:`_in_import_order`).

    The import has no other form for these, which mean the same: an empty array and an empty map; one text of a
    parameter that takes an array, and the array of that text; with *ladder*, a tier without a ``quantity`` and one
    whose ``quantity`` is null.  *nested*: the map is a level of a multi-index map."""
    if isinstance(stored, (Map, Array)) and not len(stored.values):
        return isinstance(read, (Map, Array)) and not len(read.values)
    if isinstance(stored, Map):
        if not isinstance(read, Map):
            return False
        nested = nested or ladder or any(isinstance(v, Map) for v in stored.values)
        if ladder and not any(isinstance(v, Map) for v in stored.values):  # the price and quantity of a tier
            tiers = [{i: v for i, v in zip(_index_texts(m.indexes), m.values) if v is not None} for m in (stored, read)]
            return bool(tiers[0]) and tiers[0].keys() == tiers[1].keys() and all(
                same_value(v, tiers[1][i]) for i, v in tiers[0].items())
        indexes, values = _index_texts(stored.indexes), stored.values
        if nested:
            indexes, values = _in_import_order(indexes, values)
        if not _same_indexes(indexes, read):
            return False
        if isinstance(values, np.ndarray) and values.dtype.kind == "f" and values.tolist() == list(read.values):
            return True  # the common case of a long series; a NaN is not equal here, but below
        return all(same_value(v, w, ladder=ladder, nested=True) for v, w in zip(values, read.values))
    if isinstance(stored, Array) or isinstance(read, Array):
        mine, other = (v.values if isinstance(v, Array) else [v] for v in (stored, read))
        return len(mine) == len(other) and all(map(same_value, mine, other))
    if _is_number(stored):
        return _is_number(read) and (stored == read or (math.isnan(stored) and math.isnan(read)))
    return type(stored) is type(read) and stored == read


def _map_levels(value: Map) -> int | str:
    """The number of index levels of a stored Map, or in words what keeps it off a sheet of one depth."""
    branches = [v for v in value.values if isinstance(v, Map)]
    if not branches:
        return 1 if len(value.values) else "with an empty branch"
    if len(branches) < len(value.values):
        return ("with a null in place of a whole branch" if all(v is None or isinstance(v, Map) for v in value.values)
                else "whose branches differ in depth")
    levels = {_map_levels(v) for v in branches}
    wrong = sorted(x for x in levels if isinstance(x, str))
    if wrong:
        return wrong[0]
    return "whose branches differ in depth" if len(levels) > 1 else levels.pop() + 1


def _number_like(value: Map) -> str | None:
    """A text of the map that the import reads as a number in a column of texts and numbers; None without one."""
    return next((leaf for leaf in map_leaves(value) if isinstance(leaf, str) and reads_as_number(leaf)), None)


def _described(value: Any) -> str:
    """The kind of a stored value in words."""
    if isinstance(value, (Map, Array)) and not len(value.values):
        return "an empty map" if isinstance(value, Map) else "an empty array"
    if isinstance(value, Map):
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
    if isinstance(value, Array):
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
                if same_value(stored[key], value, ladder=ladder):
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
        upgrade: dict[str, None] = {}
        reasons: dict[str, None] = {}
        for key in lost[:5]:
            if change := self._changed_since(key):
                upgrade[change] = None
            else:
                reasons[self._reason(key[0], key[2])] = None
        reasons |= {f"The import could not read {text}.": None for text in self._unreadable}
        if reasons:
            reasons["Correct or remove the value in the database and export again."] = None
        advice = [f"{'; '.join(upgrade)}.  {self._versions()}: upgrade the database first (flextool-migrate-database), "
                  "then export it."] if upgrade else []
        return (f"The workbook cannot hold {len(lost)} value{'s' if len(lost) > 1 else ''} of the database, so it is not "
                f"written: {'; '.join(named)}{' and more' if len(lost) > 5 else ''}.  {'  '.join([*advice, *reasons])}")

    def _reason(self, cls: str, name: str) -> str:
        """What the parameter takes, or that FlexTool has no such parameter."""
        types = _types_taken(cls, name)
        if types:
            ladder = {None: "", "mixed": ", or a tier ladder (its level named tier)"}.get(_ladder_kind(cls, name))
            return f"{cls} {name} takes {'a tier ladder' if ladder is None else ranks_in_words(types) + ladder}."
        versions = self._versions()
        if versions is None:
            return f"{cls} {name} is no parameter of FlexTool."
        return (f"{cls} {name} is no parameter of this FlexTool.  If it was one at the data version of the database "
                f"({versions[0].lower()}{versions[1:]}), upgrade the database first (flextool-migrate-database).")

    def _is_taken(self, key: tuple) -> bool:
        """Whether the parameter of the value at *key* takes a value of its type."""
        value, types = self._db_contents.parameter_values[key], _types_taken(key[0], key[2])
        if isinstance(value, Map):
            return ("map", _map_levels(value)) in types
        kind = "array" if isinstance(value, Array) else "str" if isinstance(value, str) else "float"
        return kind in {name for name, _rank in types}

    def _versions(self) -> str | None:
        """The data versions of an older database and of this FlexTool, for a message; None for a current one."""
        version = self._db_contents.version
        if version is None or version >= FLEXTOOL_DB_VERSION:
            return None
        return f"The database is at data version {version:g}, this FlexTool at {FLEXTOOL_DB_VERSION}"

    def _changed_since(self, key: tuple) -> str | None:
        """What gives the value a place after an upgrade of the older database: its parameter has another name since, or
        takes the array or map now and has a sheet for it.  None where the upgrade does not help."""
        from flextool.update_flextool.db_migration.common import _DEFINITION_RENAMES

        cls, _byname, name, _alt = key
        value = self._db_contents.parameter_values[key]
        if self._versions() is None:
            return None
        own_types = {t for pdef in self._db_contents.parameter_definitions.get(cls, []) if pdef["name"] == name
                     for t in pdef.get("parameter_type_list") or (value_type(value),)}
        for since, old_cls, old, new_cls, new in _DEFINITION_RENAMES:
            if (old_cls, old) == (cls, name) and since > self._db_contents.version and value_type(value) in own_types:
                return f"{cls} {name} is {'' if new_cls == cls else new_cls + ' '}{new} since data version {since}"
        if isinstance(value, (Map, Array)) and self._is_taken(key) and (
                isinstance(value, Array) or _number_like(value) is None):
            return f"{cls} {name} has a sheet for this value in a later data version"
        return None
