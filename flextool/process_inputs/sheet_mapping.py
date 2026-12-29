"""What a mapping of the import specification takes out of a sheet (:func:`extract`).

A mapping of ``import_old_excel_input.json`` is a list of rules, one per *map type* (``Entity``, ``Element``,
``Alternative``, ``ParameterDefinition``, ``ParameterValueIndex``, ...).  Each rule says where the labels of that type are:

* a position from 0 on is a **label column**: each row has its own label;
* a negative position (-1, -2, ...) is a **header row** (the first, the second, ...): each column has its own label;
* ``hidden``: the rule itself has the one value.

The values are in the rows after the header rows, in the columns that are neither label columns nor ``skip_columns`` nor
without a header; when each row or the mapping names the parameter, they are in the column of ``ExpandedValue`` or
``ParameterValue`` instead.  The alternatives of a scenario are all cells below its name.  The labels and values are plain Python: the sheets are small tables of mixed text and
numbers, and a value goes to the database one by one.
"""
from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, field
from math import prod
from typing import Any

from flextool.process_inputs.cell_workbook import Table

#: Map types that a mapping can have several rules of.  An empty cell in their header row does not leave the column out.
_LISTED = frozenset({"Element", "Dimension", "IndexName", "ParameterValueIndex"})

#: The key in the column types for every column that the specification does not type, and the type of such a column in a file
#: whose cells are all text (CSV): the cells that read as numbers are numbers, as in a spreadsheet.
OTHER_COLUMNS = "other"
AS_READ = "as read"

#: A number in a text cell: group 1 when it is a whole one.
_NUMBER = re.compile(r"\s*(?:([+-]?\d+)|[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?|[+-]?inf(?:inity)?)\s*", re.ASCII | re.IGNORECASE)

#: (class, parameter, alternative, entity byname) of a parameter value.
ValueKey = tuple[str, str, str, tuple[str, ...]]


@dataclass
class Extracted:
    """What one mapping takes out of a sheet.  An empty label is ``None``."""

    #: (class, byname)
    entities: list[tuple[str, tuple]] = field(default_factory=list)
    #: (class, byname, alternative, activity cell)
    activities: list[tuple[str, tuple, str, Any]] = field(default_factory=list)
    #: ``constant``, ``map`` or ``array``; ``None`` when the mapping reads no parameter values
    value_type: str | None = None
    #: Each parameter value with its cells that are not empty: (index, value); the index of a constant says nothing.
    values: list[tuple[ValueKey, list[tuple[Any, Any]]]] = field(default_factory=list)
    index_name: str | None = None
    #: Every index label of the sheet, also of rows without a value.
    index_labels: list = field(default_factory=list)
    scenarios: list[str] = field(default_factory=list)
    #: (scenario, its alternatives by rank)
    scenario_alternatives: list[tuple[str, list[str]]] = field(default_factory=list)
    #: The columns with cells that are left out because they are no numbers: (name of the column, (row number, cell) of each).
    not_numbers: list[tuple[str, list[tuple[int, Any]]]] = field(default_factory=list)


class _MappedSheet:
    """The rows and columns of a sheet that a mapping reads, and the labels it gives them."""

    def __init__(self, table: Table, mapping: dict[str, Any]) -> None:
        self.table = table
        self.rules: dict[str, list[dict[str, Any]]] = {}
        for rule in mapping["rules"]:
            configs = self.rules.setdefault(rule["map_type"], [])
            if configs and rule["map_type"] not in _LISTED:
                configs.clear()
            configs.append(rule)
        self.places = {map_type: [rule["position"] for rule in rules if isinstance(rule.get("position"), int)]
                       for map_type, rules in self.rules.items() if map_type != "ScenarioAlternative"}
        positions = [position for places in self.places.values() for position in places]
        n_header = -min(positions + [0])
        if len(table) < n_header:
            raise ValueError(f"the sheet ends before its header row {n_header}")
        self._start = max(n_header, mapping.get("read_start_row", 0))
        self.rows = table[self._start:]
        labels = {position for position in positions if position >= 0} | set(mapping.get("skip_columns", ()))
        self.columns = [column for column in range(len(table[0]) if table else 0) if column not in labels]
        for map_type, rules in self.rules.items():
            for rule in rules if map_type in self.places else ():
                self._apply(rule, may_be_empty=map_type in _LISTED)

    def _apply(self, rule: dict[str, Any], *, may_be_empty: bool) -> None:
        """Leave out the columns without a label in the header row of the rule, and the rows or columns whose label does
        not match its filter."""
        position, pattern = rule.get("position"), rule.get("filter_re")
        if not isinstance(position, int):
            return
        if position < 0:
            header = self.header(position)
            if not may_be_empty:
                self.columns = [column for column in self.columns if header[column] is not None]
            if pattern:
                self.columns = [column for column in self.columns if _matches(pattern, header[column])]
        elif pattern:
            self.rows = [row for row in self.rows if _matches(pattern, row[position])]

    def header(self, position: int) -> list:
        """The header row at a (negative) position."""
        return self.table[-position - 1]

    def column_name(self, column: int) -> str:
        """The name of a column for a message: its labels in the header rows (in the last row above the values, when no map
        type is in the header)."""
        rows = sorted({-position - 1 for places in self.places.values() for position in places if position < 0})
        labels = [self.table[row][column] for row in rows or range(self._start)[-1:]]
        return ", ".join(str(label) for label in labels if label is not None)

    def hidden(self, map_type: str) -> Any:
        """The value that the mapping itself gives a map type."""
        rules = self.rules.get(map_type)
        return rules[0].get("value") if rules else None

    def in_header(self, map_type: str) -> bool:
        return any(position < 0 for position in self.places.get(map_type, ()))

    def of_rows(self, map_type: str) -> list | None:
        """The label of each row; ``None`` when no label column has them."""
        places = self.places.get(map_type)
        if not places or places[0] < 0:
            return None
        return [_label(row[places[0]]) for row in self.rows]

    def of_columns(self, map_type: str, columns: list[int]) -> list:
        """The label of each of *columns*: from the header row, else the hidden value."""
        if self.in_header(map_type):
            header = self.header(self.places[map_type][0])
            return [_label(header[column]) for column in columns]
        return [self.hidden(map_type)] * len(columns)

    @property
    def names(self) -> list[int]:
        """The places of the parts of an entity's byname."""
        return self.places.get("Element") or self.places.get("Entity") or []

    def entities_of_rows(self) -> list[tuple] | None:
        if not self.names or self.names[0] < 0:
            return None
        return [tuple(_label(row[position]) for position in self.names) for row in self.rows]

    def entities_of_columns(self, columns: list[int]) -> list[tuple]:
        if not self.names:
            return [(self.hidden("Entity"),)] * len(columns)
        headers = [self.header(position) for position in self.names]
        return [tuple(_label(header[column]) for header in headers) for column in columns]


def _label(cell: Any) -> Any:
    """A label is text, also when the spreadsheet has a number (a period ``2025``) or a date in its cell; a yes / no cell
    is no label, and the database refuses it."""
    return cell if cell is None or isinstance(cell, (str, bool)) else str(cell)


def _matches(pattern: str, cell: Any) -> bool:
    return cell is not None and re.search(pattern, str(cell)) is not None


def extract(table: Table, mapping: dict[str, Any], column_types: dict[str, str]) -> Extracted:
    """What *mapping* takes out of *table*, whose columns the specification types with *column_types* (``"float"`` or
    ``"string"`` by position; the cells of other columns stay as they are, or have the type :data:`OTHER_COLUMNS`)."""
    sheet = _MappedSheet(table, mapping)
    out = Extracted()
    if "Scenario" in sheet.rules:
        position = sheet.places["Scenario"][0]
        scenarios = sheet.of_columns("Scenario", sheet.columns)
        if "ScenarioAlternative" in sheet.rules:
            out.scenario_alternatives = [
                (scenario, [_label(row[column]) for row in table[-position:] if row[column] is not None])
                for scenario, column in zip(scenarios, sheet.columns)]
        else:
            out.scenarios = scenarios
        return out
    _entities(sheet, out)
    if "ParameterDefinition" in sheet.rules:
        _values(sheet, column_types, out)
    return out


def _entities(sheet: _MappedSheet, out: Extracted) -> None:
    """The entities, those of the dimensions that the mapping imports too, and the activities."""
    entity_class = sheet.hidden("EntityClass")
    for element, dimension in zip(sheet.rules.get("Element", ()), sheet.rules.get("Dimension", ())):
        if element.get("import_entities"):
            out.entities += [(dimension["value"], (_label(row[element["position"]]),)) for row in sheet.rows]
    entities = sheet.entities_of_rows()
    if entities is None:
        # An entity that the mapping names itself is there without a column of values too.
        entities = sheet.entities_of_columns(sheet.columns) if sheet.names else [(sheet.hidden("Entity"),)]
    out.entities += [(entity_class, entity) for entity in entities]
    for column in sheet.places.get("EntityAlternativeActivity", ()):
        out.activities = [(entity_class, entity, alternative, row[column]) for entity, alternative, row
                          in zip(entities, sheet.of_rows("Alternative"), sheet.rows) if row[column] is not None]


def _values(sheet: _MappedSheet, column_types: dict[str, str], out: Extracted) -> None:
    """The parameter values.  A map or array has the order of the sheet: that of a timeline is the order of its time steps.
    (The reader puts the periods of a map in ascending order.)"""
    out.value_type = sheet.hidden("ParameterValueType") or "constant"
    out.index_name = "IndexName_0" if sheet.in_header("IndexName") else sheet.hidden("IndexName")
    # One column has all values when the parameter is not in the header.
    value_places = [] if sheet.in_header("ParameterDefinition") else (
        sheet.places.get("ExpandedValue") or sheet.places.get("ParameterValue") or [])
    columns = value_places or sheet.columns

    entity_class = sheet.hidden("EntityClass")
    entities, alternatives = sheet.entities_of_rows(), sheet.of_rows("Alternative")
    parameters, index = sheet.of_rows("ParameterDefinition"), sheet.of_rows("ParameterValueIndex")
    column_entities = sheet.entities_of_columns(columns) if entities is None else None
    column_alternatives = sheet.of_columns("Alternative", columns)
    column_parameters = sheet.of_columns("ParameterDefinition", columns)
    column_index = sheet.of_columns("IndexName", columns) if sheet.in_header("IndexName") else None
    names = [labels for labels in (entities, alternatives, parameters) if labels is not None]
    out.index_labels = [label for label in dict.fromkeys(index or ()) if label is not None]

    cells = _cells(sheet, columns, column_types, out)
    if value_places:
        _one_type_of_numbers(cells, [True], [list(zip(*names))], [index] if index else [])
    else:
        # A column of "ParameterValue" is one more label here.
        more = [labels for labels in (index, sheet.of_rows("ParameterValue")) if labels is not None]
        _one_type_of_numbers(cells, [column_types.get(str(column)) == "float" for column in columns], names, more)

    by_key: dict[ValueKey, list] = {}
    for at, read in enumerate(cells):
        if column_index is None:
            by_key = {}         # each column is a parameter; else the columns together are one
        for row, cell in enumerate(read):
            if cell is None:
                continue
            key = (entity_class, column_parameters[at] if parameters is None else parameters[row],
                   column_alternatives[at] if alternatives is None else alternatives[row],
                   column_entities[at] if entities is None else entities[row])
            if key not in by_key:
                by_key[key] = []
                out.values.append((key, by_key[key]))
            by_key[key].append((index[row] if index is not None else column_index[at] if column_index else None, cell))


def _cells(sheet: _MappedSheet, columns: list[int], column_types: dict[str, str], out: Extracted) -> list[list]:
    """The cells of *columns*, each column in the type that the specification gives it.  A cell that is not the number it wants
    is left empty and reported, and so is a date in a column of no type: no parameter of FlexTool is a date."""
    cells = []
    for column in columns:
        read = [row[column] for row in sheet.rows]
        column_type = column_types.get(str(column), column_types.get(OTHER_COLUMNS))
        if column_type == "string":
            read = [None if cell is None else str(cell) for cell in read]
        elif column_type != "float" or not all(isinstance(cell, bool) for cell in read):
            wanted = [_number(cell) if column_type == "float" else _undated(cell) for cell in read]
            left_out = [(row.number, cell) for row, cell, kept in zip(sheet.rows, read, wanted)
                        if kept is None and cell is not None and str(cell).strip()]
            if left_out:
                out.not_numbers.append((sheet.column_name(column), left_out))
            read = wanted
            if column_type == AS_READ:
                read = [cell if (number := _number(cell)) is None else number for cell in read]
        cells.append(read)
    return cells


def _one_type_of_numbers(cells: list[list], wants_numbers: list[bool], names: list[list], more: list[list]) -> None:
    """Write the whole numbers of a column as ``5.0`` instead of ``5`` when the column is not one of whole numbers only
    (a decimal, an empty cell, a combination of the labels without a row); constants also when another column of the
    sheet is not.  Both read back as the same number; the text in the database stays what it was in earlier versions."""
    if names and len(set(zip(*names, *more))) < len(names[0]):
        more = [list(range(len(names[0])))]         # rows with the same labels are told apart by their number
    full_grid = not names or len(names[0]) == prod(len(set(labels)) for labels in names + more)
    numbers = [wanted and all(cell is None or type(cell) in (int, float) for cell in read)
               for wanted, read in zip(wants_numbers, cells)]
    whole = [full_grid and all(type(cell) is int for cell in read) for read in cells]
    if names and not more and all(numbers) and not all(whole):
        whole = [False] * len(whole)
    for at, read in enumerate(cells):
        if numbers[at] and not whole[at]:
            cells[at] = [None if cell is None else float(cell) for cell in read]


def _undated(cell: Any) -> Any:
    """The cell, or ``None`` when a spreadsheet has a date, a time or a duration there."""
    return None if isinstance(cell, (datetime.date, datetime.time, datetime.timedelta)) else cell


def _number(cell: Any) -> int | float | None:
    """The number in a cell (yes and no of a spreadsheet are 1 and 0); ``None`` when it holds none."""
    if isinstance(cell, (int, float)):
        return int(cell) if isinstance(cell, bool) else cell
    match = _NUMBER.fullmatch(cell) if isinstance(cell, str) else None
    if match is None:
        return None
    return int(cell) if match[1] else float(cell)
