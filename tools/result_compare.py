"""The strict compare of two folders of result files (``tools/result_snapshot.py``), old and new: what a user's file holds, in its
order.

:func:`compare_trees` compares every file: parquet, CSV, JSON, Excel workbooks and results databases.  Names, labels, types and the
stored order of rows and columns must be equal, empty cells at the same places, and no zero may have a sign.  Numbers may
differ in the last digits (:data:`RELATIVE`, of the largest number of the column; a CSV cell :data:`CSV_RELATIVE` of itself).  Two
things inside these limits are told, because they can matter: how many numbers differ (a *note*), and a cell that is 0
on one side only (a *fault* until it is explained: plots leave zeros out).  NaN and ``-0.0`` in a new parquet file are faults
also where the old one has them.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
import zipfile
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path

import numpy as np
import polars as pl

#: A number of a parquet file, a workbook or a database may differ by this part of the largest number beside it.
RELATIVE = 1e-12
#: A number of a CSV file has 8 significant digits: it may differ by one in the last.
CSV_RELATIVE = 1e-7
_CSV_DIGITS = 8
#: The file that holds the time of the run in its first line.
_SUMMARY = "summary_solve.csv"
#: CSV files that are text as a whole.
_TEXT_FILES = {_SUMMARY, "units.csv"}
#: Parts of a workbook that hold the time it was written.
_WORKBOOK_TIME = {"docProps/core.xml"}
#: The footers with the schema of the writer, and with the random id of a comparison's files (also in its ``_metadata.json``).
_FOOTERS_LEFT_OUT = ("ARROW:schema", "pandas", "flextool_write_id")
#: The same of ``_metadata.json`` of a comparison: its random id, its time and the folders of its members.
_METADATA = "_metadata.json"
_METADATA_LEFT_OUT = ("write_id", "written_at", "path")
_FAULTS_SHOWN = 4


@dataclass
class Difference:
    """What differs in one file: *faults* fail the compare, *notes* are told."""

    faults: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def compare_numbers(a: np.ndarray, b: np.ndarray, out: Difference, where: str, relative: float = RELATIVE,
                    scale: "np.ndarray | None" = None) -> int:
    """The numbers of one column on both sides (finite or infinite, the empty ones left out): faults into *out*; how many
    differ within the limit."""
    signs = np.flatnonzero((a == 0) & (b == 0) & (np.signbit(a) != np.signbit(b)))
    if len(signs):
        out.faults.append(f"{where}: {len(signs)} zeros with another sign, first in place {signs[0]}")
    differ = np.flatnonzero(a != b)
    if not len(differ):
        return 0
    x, y = a[differ], b[differ]
    if scale is None:
        finite = np.abs(np.concatenate([a, b]))
        scale = np.full(len(a), finite[np.isfinite(finite)].max(initial=0.0))
    with np.errstate(invalid="ignore"):
        far = ~(np.abs(x - y) <= relative * scale[differ])
    zero = ~far & ((x == 0) != (y == 0))
    for mask, what in ((far, "values differ"), (zero, "cells are 0 on one side only")):
        if mask.any():
            i = int(np.flatnonzero(mask)[0])
            out.faults.append(f"{where}: {mask.sum()} {what}, first in place {differ[i]}: {x[i]!r} / {y[i]!r}")
    return int((~far & ~zero).sum())


_NEVER_IN_A_FILE: dict[str, Callable[[pl.Series], pl.Series]] = {
    "NaN": lambda s: s.is_nan(),
    "-0.0": lambda s: pl.Series((s.to_numpy() == 0) & np.signbit(s.to_numpy())),
}


def compare_parquet(a: Path, b: Path) -> Difference:
    out = Difference()
    x, y = pl.read_parquet(a.read_bytes()), pl.read_parquet(b.read_bytes())
    if x.columns != y.columns:
        what = "the order of the columns" if sorted(x.columns) == sorted(y.columns) else "the columns"
        first = next((i for i, (p, q) in enumerate(zip(x.columns, y.columns)) if p != q), min(x.width, y.width))
        out.faults.append(f"{what} differ, first at {first}: {x.columns[first:first + 1]} / {y.columns[first:first + 1]}")
        return out
    if x.height != y.height:
        out.faults.append(f"{x.height} / {y.height} rows")
        return out
    small = 0
    for name in x.columns:
        p, q = x[name], y[name]
        if p.dtype != q.dtype:
            out.faults.append(f"column {name}: type {p.dtype} / {q.dtype}")
            continue
        if p.dtype.is_float():
            for what, cells in _NEVER_IN_A_FILE.items():
                old, new = int(cells(p).sum()), int(cells(q).sum())
                if new:
                    out.faults.append(f"column {name}: {new} cells are {what} in the new file ({old} in the old one)")
                elif old:
                    out.notes.append(f"column {name}: {old} cells were {what} in the old file")
        empty = p.is_null() != q.is_null()
        if empty.any():
            at = empty.arg_true()[0]
            out.faults.append(f"column {name}: {empty.sum()} cells empty on one side only, first in row {at}: {p[at]!r} / {q[at]!r}")
            continue
        if p.dtype.is_float():
            if (p.is_nan() != q.is_nan()).fill_null(False).any():
                out.faults.append(f"column {name}: NaN on one side only")
                continue
            keep = p.is_not_null() & p.is_not_nan()
            small += compare_numbers(p.filter(keep).to_numpy(), q.filter(keep).to_numpy(), out, f"column {name}")
        elif not p.equals(q):
            at = (p != q).fill_null(False).arg_true()[0]
            same = p.sort().equals(q.sort())
            out.faults.append(f"column {name}: {'the order of the rows' if same else 'the labels'} differ, first in row {at}: "
                              f"{p[at]!r} / {q[at]!r}")
    footers = [{k: v for k, v in pl.read_parquet_metadata(f).items() if k not in _FOOTERS_LEFT_OUT} for f in (a, b)]
    for key in sorted(set(footers[0]) | set(footers[1])):
        one, other = footers[0].get(key), footers[1].get(key)
        if one != other and (one is None or other is None or json.loads(one) != json.loads(other)):
            out.faults.append(f"footer {key} differs")
    if small:
        out.notes.append(f"{small} numbers differ in the last digits")
    return out


def _number(text: str) -> "float | None":
    try:
        return float(text)
    except ValueError:
        return None


def _digits(number: str) -> int:
    """How many significant digits the text *number* has."""
    return len(number.lower().split("e")[0].lstrip("+-").replace(".", "").lstrip("0"))


def _label_columns(path: Path, rows: list[list[str]]) -> tuple[int, set[int]]:
    """How many header rows the CSV file *path* has, and which of its columns hold labels: as the folder's ``datapackage.json``
    says; for another file (the data of a plot) one row, and the first column and those with a text."""
    package = path.parent / "datapackage.json"
    if package.is_file():
        for resource in json.loads(package.read_text(encoding="utf-8"))["resources"]:
            if resource["path"] == path.name:
                fields = resource["schema"]["fields"]
                dialect = resource.get("dialect", {})
                heads = len(dialect.get("headerRows", [1])) + len(dialect.get("commentRows", []))
                return heads, {i for i, f in enumerate(fields) if f.get("flextool:semantics") == "dimension"}
    width = max(map(len, rows), default=0)
    texts = {j for j in range(width) if any(j < len(row) and row[j] and _number(row[j]) is None for row in rows[1:])}
    return 1, {0} | texts


def compare_csv(a: Path, b: Path) -> Difference:
    """Labels, headers and the text of ``summary_solve.csv`` and ``units.csv`` as text, the values as numbers of 8 digits; quotes and
    line ends too."""
    out = Difference()
    texts = [path.read_bytes().decode("utf-8") for path in (a, b)]
    if a.name == _SUMMARY:
        texts = [text.split("\n", 1)[-1] for text in texts]
    if texts[0].count("\r\n") != texts[1].count("\r\n"):
        out.faults.append("other line ends")
    if texts[0].endswith("\n") != texts[1].endswith("\n"):
        out.faults.append("the last line has an end on one side only")
    x, y = (list(csv.reader(text.splitlines(keepends=True))) for text in texts)
    if [len(r) for r in x] != [len(r) for r in y]:
        out.faults.append(f"{len(x)} / {len(y)} rows, or rows of other lengths")
        return out
    as_text = a.name in _TEXT_FILES
    heads, labels = (0, set()) if as_text else _label_columns(a, x)
    last = form = 0
    for i, (p, q) in enumerate(zip(x, y)):
        for j, (one, other) in enumerate(zip(p, q)):
            if one == other:
                continue
            m, n = _number(one), _number(other)
            if as_text or i < heads or j in labels or m is None or n is None or not (math.isfinite(m) and math.isfinite(n)):
                out.faults.append(f"row {i}, column {j}: {one!r} / {other!r}")
            elif _digits(other) > max(_CSV_DIGITS, _digits(one)):
                out.faults.append(f"row {i}, column {j}: more than {_CSV_DIGITS} digits, {one} / {other}")
            elif m == n:
                if m == int(m) and abs(m) < 1e8:
                    out.faults.append(f"row {i}, column {j}: a whole number written as {one!r} / {other!r}")
                form += 1
            elif abs(m - n) > CSV_RELATIVE * max(abs(m), abs(n)):
                out.faults.append(f"row {i}, column {j}: {one} / {other}")
            else:
                last += 1
    lines = [text.splitlines() for text in texts]
    if len(lines[0]) == len(lines[1]) == len(x):
        quoted = [i for i, (p, q) in enumerate(zip(*lines)) if p.count('"') != q.count('"') and x[i] == y[i]]
        if quoted:
            out.faults.append(f"{len(quoted)} rows with other quotes, first row {quoted[0]}: {lines[0][quoted[0]][:60]} / {lines[1][quoted[0]][:60]}")
    out.notes += [f"{n} {what}" for n, what in ((last, "cells differ in the 8th digit"), (form, "numbers in another notation")) if n]
    return out


def _is_number(value) -> bool:
    return isinstance(value, float) and not math.isnan(value)


def _leaves(value, at: str = "") -> Iterator[tuple[str, object]]:
    """The parts of a JSON value with their places: the keys of a dict, the length of a list, a list of numbers as a whole, and
    each other value."""
    if isinstance(value, dict):
        yield f"{at} keys", list(value)
        for key, item in value.items():
            yield from _leaves(item, f"{at}.{key}")
    elif isinstance(value, list) and not (value and all(map(_is_number, value))):
        yield f"{at} length", len(value)
        for i, item in enumerate(value):
            yield from _leaves(item, f"{at}[{i}]")
    else:
        yield at, value


def compare_values(x, y, out: Difference, where: str, *, one_column: bool = False) -> int:
    """Two JSON values: the same keys in the same order, texts and types; a list of numbers is a column, with *one_column* all
    numbers of the value together are one (a time series of pairs)."""
    small = 0
    numbers: list[tuple[list, list]] = []
    for one, other in zip_longest(_leaves(x), _leaves(y), fillvalue=("nothing", None)):
        (at, m), (there, n) = one, other
        if at != there or type(m) is not type(n) or (isinstance(m, list) and len(m) != len(n)):
            out.faults.append(f"{where}{at}: {str(m)[:80]!r} / {there}: {str(n)[:80]!r}")
            return small
        m, n = (m, n) if isinstance(m, list) else ([m], [n])
        if m and all(map(_is_number, [*m, *n])):
            if one_column:
                numbers.append((m, n))
            else:
                small += compare_numbers(np.array(m), np.array(n), out, f"{where}{at}")
        elif str(m) != str(n):
            out.faults.append(f"{where}{at}: {str(m)[:80]} / {str(n)[:80]}")
    if numbers:
        a, b = (np.array([v for pair in numbers for v in pair[side]]) for side in (0, 1))
        small += compare_numbers(a, b, out, where)
    return small


def compare_json(a: Path, b: Path) -> Difference:
    out = Difference()
    x, y = (json.loads(f.read_text(encoding="utf-8")) for f in (a, b))
    if a.name == _METADATA:
        for part in (x, y, *x.get("members", ()), *y.get("members", ())):
            for key in _METADATA_LEFT_OUT:
                part.pop(key, None)
    small = compare_values(x, y, out, "")
    if small:
        out.notes.append(f"{small} numbers differ in the last digits")
    return out


def compare_workbook(a: Path, b: Path) -> Difference:
    """The parts of the file as they are, which holds for the same writer; else the cells with their formats and comments, and
    the facts of each sheet (:data:`_SHEET_FACTS`)."""
    out = Difference()
    with zipfile.ZipFile(a) as x, zipfile.ZipFile(b) as y:
        names = [{n for n in z.namelist() if n not in _WORKBOOK_TIME} for z in (x, y)]
        if names[0] == names[1] and all(x.read(n) == y.read(n) for n in names[0]):
            return out
    import openpyxl

    with closing(openpyxl.load_workbook(a)) as x, closing(openpyxl.load_workbook(b)) as y:
        if x.sheetnames != y.sheetnames:
            out.faults.append(f"sheets {x.sheetnames} / {y.sheetnames}")
            return out
        if x.active.title != y.active.title:
            out.faults.append(f"it opens on {x.active.title} / {y.active.title}")
        small = 0
        formats: dict[tuple[int, int], list[str]] = {}          # what differs between two formats of the two workbooks
        for name in x.sheetnames:
            p, q = x[name], y[name]
            for what, of in _SHEET_FACTS.items():
                if of(p) != of(q):
                    out.faults.append(f"sheet {name}: {what} {_first_difference(of(p), of(q))}")
            if p.dimensions != q.dimensions:
                continue
            for letter, (m, n) in enumerate(zip(p.iter_cols(), q.iter_cols()), start=1):
                numbers = []
                for c, d in zip(m, n):
                    styles = (c.style_id, d.style_id)
                    if styles not in formats:
                        formats[styles] = [what for what, of in _CELL_FORMAT.items() if of(c) != of(d)]
                    if formats[styles]:
                        out.faults.append(f"sheet {name}, {c.coordinate}: another {', '.join(formats[styles])}")
                    notes = [getattr(getattr(cell, "comment", None), "text", None) for cell in (c, d)]
                    if notes[0] != notes[1]:
                        out.faults.append(f"sheet {name}, {c.coordinate}: comment {notes[0]!r} / {notes[1]!r}")
                    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (c.value, d.value)):
                        numbers.append((float(c.value), float(d.value)))
                    elif c.value != d.value or type(c.value) is not type(d.value):
                        out.faults.append(f"sheet {name}, {c.coordinate}: {c.value!r} / {d.value!r}")
                    link = [getattr(getattr(cell, "hyperlink", None), "location", None) for cell in (c, d)]
                    if link[0] != link[1]:
                        out.faults.append(f"sheet {name}, {c.coordinate}: link {link[0]!r} / {link[1]!r}")
                if numbers:
                    small += compare_numbers(*np.array(numbers).T, out, f"sheet {name}, column {letter}")
    if small:
        out.notes.append(f"{small} numbers differ in the last digits")
    return out


def _first_difference(x, y) -> str:
    if isinstance(x, dict) and isinstance(y, dict):
        key = next(k for k in [*x, *y] if x.get(k) != y.get(k))
        return f"of {key}: {x.get(key)} / {y.get(key)}"
    return f"{str(x)[:80]} / {str(y)[:80]}"


def _sides(cell) -> list:
    return [(side.style, side.color.rgb if side.color else None)
            for side in (cell.border.left, cell.border.right, cell.border.top, cell.border.bottom)]


_CELL_FORMAT: dict[str, Callable] = {
    "number format": lambda c: c.number_format,
    "font": lambda c: (c.font.name, c.font.sz, c.font.b, c.font.i, c.font.u),
    "font colour": lambda c: (c.font.color.rgb, c.font.color.theme) if c.font.color else None,
    "fill": lambda c: (c.fill.fill_type, c.fill.fgColor.rgb) if c.fill.fill_type else None,
    "border": _sides,
    "alignment": lambda c: (c.alignment.horizontal, c.alignment.vertical, bool(c.alignment.wrap_text), c.alignment.text_rotation),
}
_SHEET_FACTS: dict[str, Callable] = {
    "size": lambda s: s.dimensions,
    "visibility": lambda s: s.sheet_state,
    "merged cells": lambda s: sorted(str(r) for r in s.merged_cells.ranges),
    "tables": lambda s: [(t.name, t.ref, [c.name for c in t.tableColumns], t.tableStyleInfo.name if t.tableStyleInfo else None)
                         for t in s.tables.values()],
    "column widths": lambda s: {k: (d.width, d.hidden) for k, d in s.column_dimensions.items()},
    "row heights": lambda s: {k: (d.height, d.hidden) for k, d in s.row_dimensions.items() if d.height or d.hidden},
    "autofilter": lambda s: s.auto_filter.ref,
    "frozen panes": lambda s: s.freeze_panes,
}

#: What a user reads of a results database.  The ids are left out: they depend on the order of writing.
_DATABASE = {
    "classes": "select c.name, c.description, c.display_order, c.active_by_default, (select group_concat(name, ', ') from (select k.name from"
               " entity_class_dimension m join entity_class k on k.id = m.dimension_id where m.entity_class_id = c.id order by m.position))"
               " from entity_class c",
    "entities": "select c.name, e.name, e.description, (select group_concat(name, ', ') from (select k.name from entity_element l"
                " join entity k on k.id = l.element_id where l.entity_id = e.id order by l.position))"
                " from entity e join entity_class c on c.id = e.class_id",
    "alternatives": "select name, description from alternative",
    "entity alternatives": "select c.name, e.name, a.name, x.active from entity_alternative x join entity e on e.id = x.entity_id"
                           " join entity_class c on c.id = e.class_id join alternative a on a.id = x.alternative_id",
    "parameters": "select c.name, d.name, d.description, d.default_type, d.default_value, g.name from parameter_definition d"
                  " join entity_class c on c.id = d.entity_class_id left join parameter_group g on g.id = d.parameter_group_id",
    "types of parameters": "select c.name, d.name, t.type, t.rank from parameter_type t join parameter_definition d on d.id = t.parameter_definition_id"
                           " join entity_class c on c.id = d.entity_class_id",
    "scenarios": "select s.name, a.name, x.rank from scenario s left join scenario_alternative x on x.scenario_id = s.id"
                 " left join alternative a on a.id = x.alternative_id",
    "values": "select c.name, d.name, e.name, a.name, v.type, v.value from parameter_value v join entity e on e.id = v.entity_id"
              " join entity_class c on c.id = e.class_id join parameter_definition d on d.id = v.parameter_definition_id"
              " join alternative a on a.id = v.alternative_id",
}


def compare_database(a: Path, b: Path) -> Difference:
    out, small = Difference(), 0
    with closing(sqlite3.connect(a)) as x, closing(sqlite3.connect(b)) as y:
        for what, query in _DATABASE.items():
            p, q = (sorted((tuple(row) for row in c.execute(query)), key=lambda row: tuple(map(str, row))) for c in (x, y))
            if what != "values":
                only = [[row for row in m if row not in set(n)] for m, n in ((p, q), (q, p))]
                if only[0] or only[1] or len(p) != len(q):
                    out.faults.append(f"{what}: {len(p)} / {len(q)}, {len(only[0])} / {len(only[1])} on one side only, first "
                                      f"{str(only[0][:1])[:160]} / {str(only[1][:1])[:160]}")
                continue
            keys = [[row[:5] for row in rows] for rows in (p, q)]
            if keys[0] != keys[1]:
                only = [str(sorted(set(m) - set(n))[:2]) for m, n in (keys, keys[::-1])]
                out.faults.append(f"{what}: {len(p)} / {len(q)}; only on one side: {' / '.join(only)}")
                continue
            for one, other in zip(p, q):
                if one != other:
                    small += compare_values(json.loads(one[5]), json.loads(other[5]), out, " ".join(one[:3]), one_column=True)
    if small:
        out.notes.append(f"{small} numbers differ in the last digits")
    return out


_COMPARE: dict[str, Callable[[Path, Path], Difference]] = {
    ".parquet": compare_parquet, ".csv": compare_csv, ".json": compare_json, ".xlsx": compare_workbook, ".sqlite": compare_database}


def compare_trees(a: Path, b: Path) -> tuple[int, dict[str, Difference]]:
    """The number of files compared, and ``{file: what differs}`` of the files under *a* and *b*.  A file on one side only, or
    of a kind that this module does not know, is a fault."""
    files = [{p.relative_to(r).as_posix() for p in r.rglob("*") if p.is_file()} for r in (a, b)]
    out = {f: Difference([f"only in {a if f in files[0] else b}"]) for f in sorted(files[0] ^ files[1])}
    both = sorted(files[0] & files[1])
    for name in both:
        compare = _COMPARE.get(Path(name).suffix)
        # A parquet file is read also when both are the same: neither may have a NaN.
        if compare is not compare_parquet and (a / name).read_bytes() == (b / name).read_bytes():
            continue
        found = Difference(["other bytes"]) if compare is None else compare(a / name, b / name)
        if found.faults or found.notes:
            out[name] = found
    return len(both), out


def lines_of(differences: dict[str, Difference], accepted: "re.Pattern | None" = None) -> tuple[list[str], int]:
    """The report lines, and how many files have a fault that *accepted* (a pattern on ``<file>: <fault>``) does not match."""
    lines, failed = [], 0
    for name, d in differences.items():
        faults = [f for f in d.faults if accepted is None or not accepted.search(f"{name}: {f}")]
        failed += bool(faults)
        lines += [f"  FAULT {name}: {f}" for f in faults[:_FAULTS_SHOWN]]
        if len(faults) > _FAULTS_SHOWN:
            lines.append(f"  FAULT {name}: and {len(faults) - _FAULTS_SHOWN} more")
        if len(d.faults) > len(faults):
            lines.append(f"  accepted {name}: {len(d.faults) - len(faults)}")
        lines += [f"  note {name}: {n}" for n in d.notes]
    return lines, failed
