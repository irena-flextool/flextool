"""The result workbooks (scenario and comparison), with the unit of measure of every column on the sheets.

* A sheet whose columns have two or more levels (a wide table: ``unit, node``; or any table of a scenario
  comparison, which adds the ``scenario`` level) gets one more column level, :data:`UNIT_LEVEL`, as its last
  header row: the unit of each column right above its data.
* A sheet with one column level keeps one header row at ``A1`` with the column names unchanged.  Its data is an
  Excel Table (``tbl_<sheet>``, written with repeated, not merged, index values) that Power Query can read by
  name, and a small block to the right of the Table, one empty column apart, gives the units: one line when every
  value column has the same unit, else one line per value column.
* The first sheet ``Units`` lists every data sheet with its table, units, semantics and description (the sheet
  names link to the sheets); ``_output_metadata`` follows with one row per value column.

The units come from :func:`flextool.process_outputs._output_meta.resolve_columns`.  When some node of the run
is not MWh (a :class:`~flextool.process_outputs._output_meta.UnitContext` is given), the units follow the nodes,
and a table whose unit varies by row (its node, unit, connection or group is a row level) gets one more column,
:data:`UNIT_LEVEL`, with each row's units (one per scenario in a comparison).  Without node units the workbook is
unchanged.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Iterator, Sequence

import xlsxwriter

from flextool.common_utils.garbage import no_cycle_collection
from flextool.lean_parquet import full_disk_names
from flextool.process_outputs._csv_tables import TOTAL_HEADER
from flextool.process_outputs._output_meta import (
    OUTPUT_DESCRIPTION,
    SCENARIO_LEVEL,
    ColumnMeta,
    _scenario_level,
    Semantics,
    display_unit,
    output_metadata_rows,
    resolve_columns,
    row_unit_label,
    row_keys,
    row_units,
    summarise_units,
)
from flextool.result_table import AxisLabels, ResultTable

logger = logging.getLogger(__name__)

#: The name of the column level (wide sheets) and of the header (unit blocks, ``Units`` sheet) that holds the
#: unit of measure.  Not ``unit``: that is already a column level of the unit tables.
UNIT_LEVEL = "unit of measure"
UNITS_SHEET = "Units"
METADATA_SHEET = "_output_metadata"
#: Sheet names the writer uses itself, lower-case (as :func:`excel_sheet_name` keeps its ``used`` set).
RESERVED_SHEET_NAMES: frozenset[str] = frozenset({UNITS_SHEET.lower(), METADATA_SHEET.lower()})
UNITS_SHEET_COLUMNS = ["sheet", "table", UNIT_LEVEL, "semantics", "description"]
METADATA_COLUMNS = ["sheet", "output", "column", "unit", "semantics", "tooltip", "long", "formula"]
#: ``_output_metadata`` of a scenario comparison: the scenario of a column in its own column.
COMPARISON_METADATA_COLUMNS = ["sheet", "output", "scenario", "column", "unit", "semantics", "tooltip", "long",
                               "formula"]
#: The headers of the block of units beside an Excel Table.
_UNIT_BLOCK = ("column", UNIT_LEVEL, "semantics")
#: Column widths (characters) of the ``Units`` and ``_output_metadata`` sheets.
_UNITS_WIDTHS = {"sheet": 32, "table": 32, UNIT_LEVEL: 24, "semantics": 16, "description": 80}
_METADATA_WIDTHS = {"sheet": 32, "output": 32, "scenario": 20, "column": 32, "unit": 14, "semantics": 14,
                    "tooltip": 60, "long": 60, "formula": 40}
_TABLE_STYLE = "Table Style Light 1"
_MAX_TABLE_HEADER = 255
#: A character that XML cannot hold, or only as a space, and a text that reads as the form in which Excel writes one.
_CONTROL, _LIKE_A_CONTROL = re.compile(r"[\x00-\x09\x0b-\x1f]"), re.compile(r"(_x[0-9a-fA-F]{4}_)")
#: The rows and columns that a sheet of Excel has.
_MAX_ROWS, _MAX_COLUMNS = 1_048_576, 16_384


def reserved_sheet_names() -> set[str]:
    """A fresh ``used`` set for :func:`excel_sheet_name` with the writer's own sheet names taken."""
    return set(RESERVED_SHEET_NAMES)


def _labels(table: ResultTable) -> "AxisLabels | list[str]":
    """The labels of the columns of values on the sheet of *table*, as ``_output_meta`` reads them: that of a total is
    :data:`TOTAL_HEADER`, and a set shows its row levels as columns."""
    if table.is_set:
        return table.rows.columns
    return [TOTAL_HEADER] if table.is_total else table.column_labels


def _level_names(table: ResultTable) -> list:
    return table.column_labels.names if table.columns.width else [None]


def _rows(table: ResultTable) -> "AxisLabels | None":
    """The row labels of *table* that can give a unit (a set has no units)."""
    return None if table.is_set else table.row_labels


def _measures(raw_key: str, table: ResultTable, ctx=None) -> list[ColumnMeta | None]:
    """The :class:`ColumnMeta` of every column of *table*, ``None`` for a dimension column or an undeclared
    table."""
    labels = _labels(table)
    resolved = resolve_columns(raw_key, labels, ctx=ctx, rows=_rows(table))
    if resolved is None:
        return [None] * len(labels)
    return [m if m.semantics is not Semantics.DIMENSION else None for m in resolved]


def table_name(sheet_name: str, used: set[str]) -> str:
    """A valid, workbook-unique Excel Table name for *sheet_name*: ``tbl_`` and the sheet name with every
    character other than a letter, digit, ``_`` or ``.`` replaced by ``_`` (the prefix keeps it from reading as
    a cell reference such as ``CO2`` or ``R1C1``), ``_<n>`` added when taken; added to *used* (lower-case)."""
    base = "tbl_" + re.sub(r"[^A-Za-z0-9_.]", "_", sheet_name)
    name, n = base, 1
    while name.lower() in used:
        n += 1
        name = f"{base}_{n}"
    used.add(name.lower())
    return name


def table_headers(labels) -> list[str]:
    """Valid Table headers for *labels*: as text, at most 255 characters, an empty one named ``column_<i>``,
    and each distinct without regard to case (a repeat gets ``_<n>``)."""
    out: list[str] = []
    seen: set[str] = set()
    for i, label in enumerate(labels, start=1):
        text = "" if label is None else str(label)
        text = text[:_MAX_TABLE_HEADER] or f"column_{i}"
        candidate, n = text, 1
        while candidate.lower() in seen:
            n += 1
            tag = f"_{n}"
            candidate = text[:_MAX_TABLE_HEADER - len(tag)] + tag
        seen.add(candidate.lower())
        out.append(candidate)
    return out


def _row_unit_columns(raw_key: str, table: ResultTable, ctx) -> list[tuple[tuple, list[str]]]:
    """``(label, values)`` of the :data:`UNIT_LEVEL` column(s) of a table whose unit varies by row: each row's
    units (:func:`row_unit_label`), one column per comparison scenario.  ``[]`` when the units do not vary by
    row (always so when every node is MWh)."""
    labels = _labels(table)
    by_row = row_units(raw_key, _rows(table), labels, ctx)
    if not by_row:
        return []
    entities = row_keys(raw_key, table.row_labels)
    names = _level_names(table)
    nlevels = len(names)
    scen_pos = names.index(SCENARIO_LEVEL) if nlevels > 1 and SCENARIO_LEVEL in names else None
    groups: dict = {}
    for col in labels:
        key = col[scen_pos] if scen_pos is not None else None
        groups.setdefault(key, []).append(str(col))
    out = []
    for scenario, cols in groups.items():
        parts = [""] * nlevels
        if scen_pos is not None:
            parts[scen_pos] = scenario
        parts[1 if scen_pos == 0 else 0] = UNIT_LEVEL
        values = [row_unit_label({c: by_row.get(e, {}).get(c, "") for c in cols}) for e in entities]
        out.append((tuple(parts), values))
    return out


def _unit_block_rows(labels: Iterable, measures: list[ColumnMeta | None]) -> list[tuple[str, str, str]]:
    """``(column, unit, semantics)`` lines of a Table sheet's unit block: one ``all value columns`` line when
    every value column has the same unit and semantics, else one line per value column."""
    lines = [(str(col), display_unit(m), m.semantics.value)
             for col, m in zip(labels, measures) if m is not None]
    if not lines:
        return []
    if len({(u, s) for _, u, s in lines}) == 1:
        return [("all value columns", lines[0][1], lines[0][2])]
    return lines


# -- writing cells -------------------------------------------------------------------------------------------------

def _write_texts(worksheet, first_row: int, column: int, texts: Iterable["str | None"]) -> None:
    """*texts* down the column *column*; an empty one leaves its cell empty."""
    for row, text in enumerate(texts, first_row):
        if text:
            worksheet.write_string(row, column, text)


def _write_header(worksheet, texts: Iterable[str]) -> None:
    for column, text in enumerate(texts):
        if text:
            worksheet.write_string(0, column, text)


def _write_values(worksheet, table: ResultTable, first_row: int, first_column: int) -> None:
    """The cells of *table*: numbers as numbers, an infinite one as ``inf`` / ``-inf`` (Excel has no such number), text as text."""
    write_number = worksheet.write_number
    for column, values in enumerate(table.values.iter_columns(), first_column):
        if table.is_text:
            _write_texts(worksheet, first_row, column, values.to_list())
            continue
        infinite = values.is_infinite()
        if infinite.any():
            for row in infinite.arg_true():
                worksheet.write_string(first_row + row, column, str(values[row]))
            values = values.replace([float("inf"), float("-inf")], [None, None])
        for row, number in enumerate(values.to_list(), first_row):
            if number is not None:
                write_number(row, column, number)


def _spans(levels: Sequence[list[str]]) -> Iterator[list[tuple[int, int]]]:
    """For each of the label *levels* (outermost first) the cells of its labels as ``(start, length)``: a label that is the same
    as the one before it, in all outer levels too, shares its cell.  The labels of the last level each have their own.  An
    empty label adds to the cell before it as long as the outer levels do."""
    count = len(levels[0])
    alike = joined = [False] + [True] * (count - 1)
    for depth, labels in enumerate(levels):
        alike = [a and labels[i] == labels[i - 1] for i, a in enumerate(alike)]
        shared = alike if depth < len(levels) - 1 else [False] * count
        joined = [j and (s or labels[i] == "") for i, (j, s) in enumerate(zip(joined, shared))]
        starts = [i for i, j in enumerate(joined) if not j]
        yield [(start, end - start) for start, end in zip(starts, [*starts[1:], count])]


def _merge(worksheet, first_row: int, first_column: int, last_row: int, last_column: int, text: str) -> None:
    """One cell over the range, with *text*; a range of one cell is that cell."""
    if (first_row, first_column) != (last_row, last_column):
        worksheet.merge_range(first_row, first_column, last_row, last_column, "")
    if text:
        worksheet.write_string(first_row, first_column, text)


def _unit_row(measures: list[ColumnMeta | None]) -> list[str]:
    """The :data:`UNIT_LEVEL` header row of a sheet with several column levels, without the columns of the units per row."""
    return [display_unit(m) if m is not None else "" for m in measures]


def _write_wide_sheet(worksheet, table: ResultTable, measures: list[ColumnMeta | None],
                      extra: "list[tuple[tuple, list[str]]]") -> None:
    """A sheet with two or more column levels: a header row per level, equal labels side by side in one cell, with
    :data:`UNIT_LEVEL` as the last header row (and the :data:`UNIT_LEVEL` column(s) *extra* last when the units vary by
    row).  The names of the column levels stand in the last column of row labels, those of the row levels in a row of their
    own below the header; equal row labels below each other share one cell, but not those of the last level."""
    names = list(table.columns.columns)
    levels = [table.columns[name].to_list() + [label[i] for label, _ in extra] for i, name in enumerate(names)]
    units = _unit_row(measures) + [""] * len(extra)
    if any(units):
        names.append(UNIT_LEVEL)
        levels.append(units)
    n_labels, first_row = table.rows.width, len(names) + 1
    _write_texts(worksheet, 0, n_labels - 1, names)
    for row, (labels, spans) in enumerate(zip(levels, _spans(levels))):
        for start, length in spans:
            _merge(worksheet, row, n_labels + start, row, n_labels + start + length - 1, labels[start])
    for column, name in enumerate(table.rows.columns):
        _write_texts(worksheet, first_row - 1, column, [name])
    row_levels = [table.rows[name].to_list() for name in table.rows.columns]
    for column, (labels, spans) in enumerate(zip(row_levels, _spans(row_levels))):
        if table.rows.width == 1:
            _write_texts(worksheet, first_row, column, labels)
            continue
        for start, length in spans:
            _merge(worksheet, first_row + start, column, first_row + start + length - 1, column, labels[start])
    _write_values(worksheet, table, first_row, n_labels)
    for column, (_, values) in enumerate(extra, n_labels + table.values.width):
        _write_texts(worksheet, first_row, column, values)


def _write_table_sheet(book, worksheet, table: ResultTable, measures: list[ColumnMeta | None], tables: set[str],
                       extra: "list[tuple[tuple, list[str]]]") -> None:
    """A sheet with one column level: an Excel Table at ``A1`` (with the :data:`UNIT_LEVEL` column *extra* last
    when the units vary by row) and the unit block beside it."""
    row_names = [] if table.is_set else [name or ("index" if table.rows.width == 1 else f"level_{i}")
                                         for i, name in enumerate(table.rows.columns)]
    headers = table_headers([*row_names, *_labels(table), *(label[0] for label, _ in extra)])
    n_rows, n_cols = table.rows.height, len(headers)
    _write_header(worksheet, headers)
    for column, labels in enumerate(table.rows.iter_columns()):
        _write_texts(worksheet, 1, column, labels.to_list())
    _write_values(worksheet, table, 1, table.rows.width)
    for column, (_, values) in enumerate(extra, table.rows.width + table.values.width):
        _write_texts(worksheet, 1, column, values)
    worksheet.add_table(0, 0, n_rows, n_cols - 1, {
        "name": table_name(worksheet.get_name(), tables),
        "columns": [{"header": h} for h in headers],
        "style": _TABLE_STYLE,
    })
    # The name of a column in the Table has to be the text of its header cell also when that has a control character, which
    # xlsxwriter writes as _xHHHH_ in the cell only.
    for column in worksheet.tables[-1]["columns"]:
        column["name"] = _LIKE_A_CONTROL.sub(r"_x005F\1", column["name"])
        column["name"] = _CONTROL.sub(lambda found: f"_x{ord(found[0]):04X}_", column["name"])
    block = _unit_block_rows(_labels(table), measures)
    if block:
        start = n_cols + 1
        bold = book.add_format({"bold": True})
        for j, header in enumerate(_UNIT_BLOCK):
            worksheet.write_string(0, start + j, header, bold)
        for i, line in enumerate(block, start=1):
            for j, text in enumerate(line):
                worksheet.write_string(i, start + j, text)


def _size(table: ResultTable, measures: list[ColumnMeta | None], extra: list) -> tuple[int, int]:
    """The rows and columns that the sheet of *table* takes, with its headers and what stands beside it."""
    columns = table.rows.width + table.values.width + len(extra)
    if table.columns.width >= 2:
        return table.columns.width + any(_unit_row(measures)) + 1 + table.rows.height, columns
    block = len(_unit_block_rows(_labels(table), measures))
    return 1 + max(table.rows.height, block), columns + (1 + len(_UNIT_BLOCK) if block else 0)


def _fits(sheet_name: str, rows: int, columns: int) -> bool:
    """Whether Excel can hold a sheet of this size (a cell outside it would be left out without a word); the log names one that
    is left out."""
    if rows <= _MAX_ROWS and columns <= _MAX_COLUMNS:
        return True
    logger.warning("The sheet '%s' is not in the workbook: it needs %d rows and %d columns, and a sheet of Excel has at most %d rows "
                   "and %d columns.  The parquet files have the results in full.", sheet_name, rows, columns, _MAX_ROWS, _MAX_COLUMNS)
    return False


def _write_list_sheet(book, sheet_name: str, columns: list[str], rows: list[dict], widths: dict[str, int]):
    """A sheet with a line per dict of *rows*, readable column widths and a frozen header row (``Units``,
    ``_output_metadata``)."""
    worksheet = book.add_worksheet(sheet_name)
    _write_header(worksheet, columns)
    for column, name in enumerate(columns):
        _write_texts(worksheet, 1, column, [row.get(name) for row in rows])
    for column, name in enumerate(columns):
        worksheet.set_column(column, column, widths.get(name, 16))
    worksheet.freeze_panes(1, 0)
    return worksheet


def write_plain_workbook(excel_path, sheets: "Iterable[tuple[str, ResultTable]]") -> None:
    """Write ``(sheet_name, table)`` of *sheets*, tables with one column level, to the workbook ``excel_path``: one header row, the row
    labels repeated in every row, no units.  A table that is too large for a sheet is left out, and the log names it."""
    fitting = [(name, table) for name, table in sheets
               if _fits(name, table.rows.height + 1, table.rows.width + table.values.width)]
    with full_disk_names(excel_path), open(excel_path, "wb") as file, xlsxwriter.Workbook(file, **XLSX_TEXT_OPTIONS) as book:
        for name, table in fitting:
            worksheet = book.add_worksheet(name)
            row_levels = table.rows.columns
            for column, header in enumerate(table.columns.to_series(), len(row_levels)):
                _write_texts(worksheet, 0, column, [header])
            _write_header(worksheet, row_levels)
            for column, labels in enumerate(table.rows.iter_columns()):
                _write_texts(worksheet, 1, column, labels.to_list())
            _write_values(worksheet, table, 1, len(row_levels))


# -- the lists of units --------------------------------------------------------------------------------------------

def units_sheet_row(sheet_name: str, raw_key: str, measures: list[ColumnMeta | None]) -> dict[str, str]:
    """The ``Units`` sheet row of one data sheet."""
    present = [m for m in measures if m is not None]
    units = [display_unit(m) for m in present]
    unit = summarise_units(units)
    if len(set(units)) > 1:
        unit += " (by column)"
    semantics = "; ".join(sorted({m.semantics.value for m in present})) if present else "dimension"
    return {"sheet": sheet_name, "table": raw_key, UNIT_LEVEL: unit, "semantics": semantics,
            "description": OUTPUT_DESCRIPTION.get(raw_key, "")}


def _metadata_rows(sheet_name: str, raw_key: str, table: ResultTable, ctx=None) -> list[dict]:
    """The ``_output_metadata`` rows of one data sheet.  In a scenario comparison the scenario of a column is
    given in its own ``scenario`` cell and ``column`` holds the column's own label."""
    labels, names = _labels(table), _level_names(table)
    rows = output_metadata_rows(raw_key, labels if ctx is not None else list(labels), ctx=ctx,
                                rows=_rows(table) if ctx is not None else None)
    scen_pos = _scenario_level(raw_key, len(names), names if any(names) else None)
    if scen_pos is None or len(names) < 2:
        return [{"sheet": sheet_name, **r} for r in rows]
    by_name = {str(col): col for col in labels}
    out = []
    for r in rows:
        col = by_name[r["column"]]
        rest = col[:scen_pos] + col[scen_pos + 1:]
        out.append({"sheet": sheet_name, **r, "scenario": str(col[scen_pos]),
                    "column": str(rest[0]) if len(rest) == 1 else str(rest)})
    return out


#: The arguments of ``xlsxwriter.Workbook`` with which every string is
#: written as text.  xlsxwriter would otherwise turn a string that starts with ``=`` into a formula and a URL-like one
#: into a link, and names from the input data (entities, scenarios, alternatives) are row and column labels.
XLSX_TEXT_OPTIONS = {"options": {"strings_to_formulas": False, "strings_to_urls": False}}


def write_excel_with_metadata(excel_path, sheets: "Iterable[tuple[str, str, ResultTable]]", ctx=None) -> None:
    """Write ``sheets``, a list of ``(sheet_name, raw_output_key, table)``, to the workbook ``excel_path``.

    The workbook opens on the ``Units`` sheet, then ``_output_metadata`` (one row per value column with its
    unit, semantics, tooltip and formula), then the data sheets in the given order.  The sheet names must not
    clash with :data:`RESERVED_SHEET_NAMES` (start the ``used`` set of :func:`excel_sheet_name` from
    :func:`reserved_sheet_names`).  See the module docstring for the layout of a data sheet.  *ctx* is the
    run's :class:`~flextool.process_outputs._output_meta.UnitContext`, or one per scenario of a comparison (keyed
    by the ``scenario`` level's values); ``None`` when every node is MWh.  A table that is too large for a sheet is left out
    and named in the log.
    """
    prepared: list[tuple[str, ResultTable, list[ColumnMeta | None], list]] = []
    meta_rows: list[dict] = []
    units_rows: list[dict] = []
    for sheet_name, raw_key, table in sheets:
        if sheet_name.lower() in RESERVED_SHEET_NAMES:
            raise ValueError(f"The sheet name '{sheet_name}' is used by the workbook itself.")
        measures = _measures(raw_key, table, ctx)
        extra = _row_unit_columns(raw_key, table, ctx) if ctx is not None else []
        if not _fits(sheet_name, *_size(table, measures, extra)):
            continue
        prepared.append((sheet_name, table, measures, extra))
        meta_rows.extend(_metadata_rows(sheet_name, raw_key, table, ctx))
        units_rows.append(units_sheet_row(sheet_name, raw_key, measures))

    with no_cycle_collection(), full_disk_names(excel_path), open(excel_path, "wb") as file, xlsxwriter.Workbook(file, **XLSX_TEXT_OPTIONS) as book:
        units_sheet = _write_list_sheet(book, UNITS_SHEET, UNITS_SHEET_COLUMNS, units_rows, _UNITS_WIDTHS)
        if meta_rows:
            columns = (COMPARISON_METADATA_COLUMNS if any("scenario" in r for r in meta_rows)
                       else METADATA_COLUMNS)
            _write_list_sheet(book, METADATA_SHEET, columns, meta_rows, _METADATA_WIDTHS)
        tables: set[str] = set()
        for sheet_name, table, measures, extra in prepared:
            worksheet = book.add_worksheet(sheet_name)
            if table.columns.width >= 2:
                _write_wide_sheet(worksheet, table, measures, extra)
            else:
                _write_table_sheet(book, worksheet, table, measures, tables, extra)
        link = book.add_format({"font_color": "blue", "underline": 1})
        for i, (sheet_name, *_rest) in enumerate(prepared, start=1):
            target = sheet_name.replace("'", "''")
            units_sheet.write_url(i, 0, f"internal:'{target}'!A1", link, string=sheet_name)
