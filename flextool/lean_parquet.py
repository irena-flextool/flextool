"""The parquet file of a result table: how it is laid out, written and read.

A :class:`~flextool.result_table.ResultTable` is stored "wide": a column per column of values, named by the text of its label
(``"('scenario', 'unit', 'node')"``; the bare label with one level), then a column per row level, so that ``pandas.read_parquet`` gives
the plain columns.  A row level whose name a column of values has already (a scenario called ``category``) or that has no name is
stored as ``__index_level_<i>__``, as pandas does.  The names of the levels stand in the file's metadata under ``flextool`` (about 60 bytes), and what
FlexTool notes beside them (units, solves, the write they belong to) under keys of their own.

:func:`write_result_table` writes a table and :func:`read_lean_parquet` gives it back.  For a large table of which only a part is
wanted: :func:`lean_parquet_layout` reads the metadata only, :func:`read_lean_parquet_wide` chosen columns, and :func:`to_long` turns
what is left of them into rows with one column per level.  This module is the one place that knows the names of the columns.

Older files are read too: those of FlexTool 4.8.3 and earlier, written by pyarrow, and those of ``DataFrame.to_parquet``, whose
levels stand in the metadata of pandas.  A file that is damaged or being written raises ``polars.exceptions.PolarsError``
(:func:`damage_is_an_error`).
"""

from __future__ import annotations

import ast
import errno
import json
import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path

import polars as pl

from flextool.result_table import ResultTable, label_texts

#: The metadata keys of the names of the row and column levels, and of the description of each column of values.
_LAYOUT_KEY = "flextool"
_COLUMNS_KEY = "flextool_columns"
#: The id of the write a file belongs to.
WRITE_ID_KEY = "flextool_write_id"
#: The ``{period: solve}`` labels of a table that does not carry them itself (#210).
SOLVE_LABELS_KEY = "flextool_solve_labels"
#: The ``{row entity: {column: unit}}`` units of a row-keyed table whose unit varies by row (written only when some node of the
#: run is not MWh).
ROW_UNITS_KEY = "flextool_row_units"
#: Files up to this size are read into memory in one go and closed before they are parsed.
IN_MEMORY_MAX_BYTES = 64 * 1024 * 1024
#: What says that a disk or quota is full: the numbers of Python, and those of the system in the messages of polars (on Windows its own).
_FULL_DISK = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
_FULL_DISK_OF_SYSTEM = {39, 112} if os.name == "nt" else _FULL_DISK


@contextmanager
def damage_is_an_error(path: str | Path) -> Iterator[None]:
    """Within it a damaged file *path* raises ``PolarsError``.  Some damage makes polars panic, and its ``PanicException`` is no
    ``Exception``: it would pass every handler that skips a file it cannot read, and stop the program."""
    try:
        yield
    except pl.exceptions.PanicException as panic:
        raise pl.exceptions.ComputeError(f"{Path(path).name} is damaged: {panic}") from None


@contextmanager
def full_disk_names(path: str | Path) -> Iterator[None]:
    """Within it, the writing of the file *path*: a full disk (or quota) raises an ``OSError`` (``ENOSPC``) that says so and names the file.
    polars says "File out of specification", xlsxwriter has an error of its own, Python does not name the file."""
    try:
        yield
    except Exception as error:
        found = re.search(r"\(os error (\d+)\)", str(error)) if isinstance(error, pl.exceptions.PolarsError) else None
        numbers = {getattr(cause, "errno", None) for cause in (error, *error.args)}
        if not numbers & _FULL_DISK and (found is None or int(found[1]) not in _FULL_DISK_OF_SYSTEM):
            raise
        raise OSError(errno.ENOSPC, "The disk is full, the file is not complete", str(path)) from error


def write_set_file(members: pl.DataFrame, numbers: str, path: str | Path) -> None:
    """Write the *members* of a set to the parquet file *path*, a missing label as null, with their numbers in a first column *numbers*."""
    footer = {_LAYOUT_KEY: json.dumps({"idx": members.columns})}
    with full_disk_names(path):
        members.with_row_index(numbers).with_columns(pl.col(numbers).cast(pl.Int64)).write_parquet(path, metadata=footer)


def write_result_table(
    table: ResultTable, path: str | Path, *, column_metadata: "dict | None" = None, write_id: str | None = None,
    solve_labels: "dict[str, str] | None" = None, row_units: "dict[str, dict[str, str]] | None" = None,
) -> None:
    """Write *table* to the parquet file *path*.  What stands beside it in the metadata, each read by a function of its own:

    * *column_metadata*, ``{column: {"unit", "semantics", "tooltip", "formula", "docs"}}``: each column of values by its own name
      (:func:`read_lean_parquet_column_meta`);
    * *write_id*: the id of the write this file belongs to; every table and ``_metadata.json`` of one comparison carry the
      same (:func:`read_lean_parquet_write_id`, :attr:`LeanLayout.write_id`);
    * *solve_labels*, ``{period: solve}``: the solve of each period that the table does not carry itself (the investment tables: the
      solve that realized the investments of the period, #210), so that a replay from parquet labels the table as the run
      did (:func:`read_lean_parquet_solve_labels`);
    * *row_units*, ``{row entity: {column: unit}}`` of a table whose unit varies by row (``_output_meta.row_units``), absent in a run
      whose nodes are all MWh (:func:`read_lean_parquet_row_units`).
    """
    rows, columns = table.rows, table.columns
    info: dict[str, list | str] = {}
    if table.is_set:
        frame = rows
    else:
        info["idx"] = [level or None for level in rows.columns]
        if columns.width > 1:
            info["col"] = [level or None for level in columns.columns]
        elif columns.columns != [""]:
            info["col_name"] = columns.columns[0]
        names = [str(label) for label in table.column_labels]
        frame = pl.concat([table.values.rename(dict(zip(table.values.columns, names, strict=True))),
                           rows.rename(_row_columns(rows.columns, set(names)))], how="horizontal")
    footer = {_LAYOUT_KEY: json.dumps(info)}
    for key, content in ((_COLUMNS_KEY, column_metadata), (SOLVE_LABELS_KEY, solve_labels), (ROW_UNITS_KEY, row_units)):
        if content:
            footer[key] = json.dumps(content)
    if write_id is not None:
        footer[WRITE_ID_KEY] = write_id
    with full_disk_names(path):
        frame.write_parquet(path, metadata=footer)


def _checked(read: Callable) -> Callable:
    """*read*, a function of a path first, within :func:`damage_is_an_error`."""
    @wraps(read)
    def checked(path, *args, **kwargs):
        with damage_is_an_error(path):
            return read(path, *args, **kwargs)

    return checked


def _row_columns(levels: list[str], taken: set[str]) -> dict[str, str]:
    """The column of the file for each row level of *levels*, beside columns of values with the names *taken*."""
    stored = {}
    for i, level in enumerate(levels):
        name = level if level and level not in taken else f"__index_level_{i}__"
        while name in taken or (name != level and name in levels):
            name = f"_{name}"
        stored[level] = name
    return stored


@_checked
def read_lean_parquet(path: str | Path) -> ResultTable:
    """The table in the parquet file *path*, named as the file.  A level without a name is "", and so is a missing label (an older
    file can have one)."""
    path = Path(path)
    source = _source(path)
    wide = pl.read_parquet(source, **_ONE_FILE)
    layout = _layout(_metadata(source), wide.schema, wide.height, unnamed="")
    rows = wide.select(label_texts(wide.get_column(name)).fill_null("").alias(level) for name, level in zip(layout.index_physical, layout.idx))
    if not layout.col:
        return ResultTable.set_of(rows, path.stem)
    if not layout.idx:
        rows = pl.DataFrame({"level_0": [str(i) for i in range(wide.height)]}, schema={"level_0": pl.String})
    columns = pl.DataFrame(list(layout.columns), schema=dict.fromkeys(layout.col, pl.String), orient="row")
    values = wide.select(list(_stored(layout, None, path)))
    if set(values.dtypes) != {pl.String}:
        values = values.select(pl.all().cast(pl.Float64))
    return ResultTable(rows, columns, values, path.stem)


def read_lean_parquet_column_meta(path: str | Path) -> dict | None:
    """The *column_metadata* that :func:`write_result_table` stored in the file at *path*, ``None`` without it."""
    return _note(path, _COLUMNS_KEY)


def read_lean_parquet_row_units(path: str | Path) -> "dict[str, dict[str, str]] | None":
    """The *row_units* that :func:`write_result_table` stored in the file at *path*, ``None`` without them."""
    return _note(path, ROW_UNITS_KEY)


def read_lean_parquet_solve_labels(path: str | Path) -> dict[str, str]:
    """The *solve_labels* that :func:`write_result_table` stored in the file at *path*, ``{}`` without them."""
    return {str(k): str(v) for k, v in (_note(path, SOLVE_LABELS_KEY) or {}).items()}


@_checked
def read_lean_parquet_write_id(path: str | Path) -> str | None:
    """The *write_id* that :func:`write_result_table` stored in the file at *path*, ``None`` without one."""
    return _metadata(_source(Path(path))).get(WRITE_ID_KEY) or None


@_checked
def _note(path: str | Path, key: str) -> dict | None:
    note = _metadata(_source(Path(path))).get(key)
    return json.loads(note) if note else None


@dataclass(frozen=True)
class LeanLayout:
    """The layout of a parquet table, from its footer.

    *idx* are the row level names (an unnamed level is ``level_<i>``) and *index_physical* their physical
    columns; *col* the column level names (empty for a flat table, whose columns are all row levels).  Each data
    column has its key (one value per column level) in *columns* and its physical name in *physical*, in file
    order: its name in the file, or, when a row level has that name, the text of its key (``"('category',)"``), and then
    *renamed* gives the name in the file.  *text*: the values are text, not numbers.  *column_meta* is the ``flextool_columns`` note, *num_rows* the row
    count, and *lean* whether the file carries FlexTool's metadata (else that of pandas, or none, described it).  *write_id* is the id of the
    write the file belongs to (:func:`write_result_table`), ``None`` without one.
    """

    idx: tuple[str, ...]
    index_physical: tuple[str, ...]
    col: tuple[str, ...]
    columns: tuple[tuple[str, ...], ...]
    physical: tuple[str, ...]
    column_meta: dict | None
    num_rows: int
    lean: bool
    write_id: str | None = None
    text: bool = False
    renamed: "dict[str, str] | None" = None

    def level_values(self, level: str) -> list[str]:
        """The distinct keys of the column level *level*, in file order."""
        i = self.col.index(level)
        return list(dict.fromkeys(key[i] for key in self.columns))

    def select(self, filters: "dict[str, Callable[[str], bool]] | None" = None) -> list[str]:
        """The physical data columns whose key passes every ``{column level: predicate}`` of *filters*."""
        if not filters:
            return list(self.physical)
        tests = [(self.col.index(level), test) for level, test in filters.items()]
        return [name for name, key in zip(self.physical, self.columns)
                if all(test(key[i]) for i, test in tests)]


#: A path is one file, also with ``[`` or ``=`` in its folder names.
_ONE_FILE = {"glob": False, "hive_partitioning": False}


def _source(path: Path) -> "bytes | Path":
    """What polars reads *path* from: its bytes when the file is small, so that it is closed before it is parsed (a run can replace it
    on Windows), else the path itself."""
    return path.read_bytes() if path.stat().st_size <= IN_MEMORY_MAX_BYTES else path


def _metadata(source: "bytes | Path") -> dict[str, str]:
    """The key-value metadata of the file."""
    return pl.read_parquet_metadata(source)


def _level_names(names: list, prefix: str, unnamed: "str | None" = None) -> tuple[str, ...]:
    return tuple(str(n) if n is not None else f"{prefix}_{i}" if unnamed is None else unnamed for i, n in enumerate(names))


def _tuple_of(physical: str, n_levels: int) -> tuple[str, ...] | None:
    """The key in arrow's tuple text *physical* when it is a tuple of *n_levels* values, else ``None``."""
    try:
        value = ast.literal_eval(physical)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(value, tuple) or len(value) != n_levels:
        return None
    return tuple(str(v) for v in value)


def _key_of(physical: str, n_levels: int, *, tuple_text: bool) -> tuple[str, ...]:
    """The column key of a physical column name: arrow's text of the key tuple when *tuple_text* (a
    ``MultiIndex`` column axis, one level included: ``"('s1',)"``), else the bare name of a single level."""
    if not tuple_text:
        return (physical,)
    key = _tuple_of(physical, n_levels)
    if key is None:
        raise ValueError(f"the column {physical!r} is not a key of {n_levels} levels")
    return key


@_checked
def lean_parquet_layout(path: str | Path, *, unnamed: "str | None" = None) -> LeanLayout:
    """The layout of the parquet table at *path*, without reading its values.  *unnamed*: the name of a level without one (default:
    by its place, ``level_<i>`` or ``column_level_<i>``)."""
    source = _source(Path(path))
    scan = pl.scan_parquet(source, **_ONE_FILE)
    return _layout(_metadata(source), scan.collect_schema(), scan.select(pl.len()).collect().item(), unnamed)


def _layout(meta: dict[str, str], schema: pl.Schema, num_rows: int, unnamed: "str | None" = None) -> LeanLayout:
    """The layout of a file from its metadata *meta* and *schema*: by FlexTool's own metadata, else by that of pandas, else every
    column is a row level (a flat table)."""
    names = list(schema)
    column_meta = json.loads(meta[_COLUMNS_KEY]) if meta.get(_COLUMNS_KEY) else None
    if _LAYOUT_KEY in meta:
        info = json.loads(meta[_LAYOUT_KEY])
        raw_idx = list(info.get("idx") or [])
        # The row levels are the last columns of the file, whatever their names there.
        index_physical = names[len(names) - len(raw_idx):]
        idx = _level_names(raw_idx, "level", unnamed)
        tuple_text = bool(info.get("col"))                # written from a MultiIndex column axis
        if info.get("col"):
            col = _level_names(list(info["col"]), "column_level", unnamed)
        elif info.get("col_name") is not None:
            col = (str(info["col_name"]),)
        elif raw_idx:
            col = ("column" if unnamed is None else unnamed,)
        else:
            col = ()
        lean = True
    elif "pandas" in meta:
        pandas_meta = json.loads(meta["pandas"])
        by_field = {c.get("field_name"): c.get("name") for c in pandas_meta.get("columns", [])}
        index_physical = [c for c in pandas_meta.get("index_columns", []) if isinstance(c, str)]
        idx = _level_names([by_field.get(c) for c in index_physical], "level")
        col = _level_names([c.get("name") for c in pandas_meta.get("column_indexes", [])], "column_level")
        text_only = all(schema[n] == pl.String for n in names)
        if col == ("column_level_0",) and not index_physical and text_only:
            col = ()                                      # a frame of labels without an index: a set
        tuple_text = None                                 # decided from the column names below
        lean = False
    else:
        index_physical, idx, col, lean, tuple_text = [], (), (), False, False
    present = [p for p in index_physical if p in names]
    idx = tuple(level for level, p in zip(idx, index_physical) if p in names)
    if not col:                                       # a flat table: every column is a row level
        return LeanLayout(tuple(names), tuple(names), (), (), (), column_meta, num_rows, lean, meta.get(WRITE_ID_KEY))
    data = names[:len(names) - len(present)] if lean else [n for n in names if n not in set(present)]
    if tuple_text is None:
        # pandas metadata cannot tell a one-level MultiIndex from a plain Index: the names decide, for the whole
        # file at once (every data column the tuple text of one key, or none of them), so the keys never mix.
        tuple_text = len(col) > 1 or (bool(data) and all(_tuple_of(n, len(col)) is not None for n in data))
    columns = tuple(_key_of(n, len(col), tuple_text=tuple_text) for n in data)
    text = bool(data) and all(schema[n] == pl.String for n in data)
    renamed = {str(key): n for n, key in zip(data, columns) if n in idx}        # two columns of one name do not go into a frame
    physical = {n: name for name, n in renamed.items()}
    return LeanLayout(idx, tuple(present), col, columns, tuple(physical.get(n, n) for n in data), column_meta, num_rows, lean,
                      meta.get(WRITE_ID_KEY), text, renamed or None)


@_checked
def read_lean_parquet_wide(path: str | Path, *, keep: "list[str] | None" = None,
                           layout: LeanLayout | None = None) -> pl.DataFrame:
    """The table at *path* as a wide polars frame: the row levels (named as in the layout) and the physical data
    columns *keep* (all when ``None``), in file order.  Only those columns are read."""
    layout = layout if layout is not None else lean_parquet_layout(path)
    return pl.read_parquet(_source(Path(path)), columns=[*layout.index_physical, *_stored(layout, keep, path)], **_ONE_FILE).select(
        _named(layout, keep, path))


def scan_lean_parquet_wide(path: str | Path, *, keep: "list[str] | None" = None, layout: LeanLayout) -> pl.LazyFrame:
    """:func:`read_lean_parquet_wide` as a query, for a large table that is reduced while it is read (within :func:`damage_is_an_error`)."""
    return pl.scan_parquet(Path(path), **_ONE_FILE).select(_named(layout, keep, path))


def _stored(layout: LeanLayout, keep: "list[str] | None", path: str | Path) -> dict[str, str]:
    """``{column of the file: its physical name in the layout}`` of the data columns *keep*, in file order."""
    wanted = set(layout.physical if keep is None else keep)
    unknown = wanted - set(layout.physical)
    if unknown:
        raise KeyError(f"not data columns of {Path(path).name}: {sorted(unknown)[:5]}")
    return {(layout.renamed or {}).get(name, name): name for name in layout.physical if name in wanted}


def _named(layout: LeanLayout, keep: "list[str] | None", path: str | Path) -> list[pl.Expr]:
    names = {**dict(zip(layout.index_physical, layout.idx)), **_stored(layout, keep, path)}
    return [pl.col(stored).alias(name) for stored, name in names.items()]


def _value_kind(dtype) -> str | None:
    """What kind of values a data column of *dtype* holds: ``numbers``, ``text``, the dtype's name for any other,
    ``None`` for a column with no values (``Null``)."""
    if dtype == pl.Null:
        return None
    if dtype.is_numeric():
        return "numbers"
    if dtype == pl.String:
        return "text"
    return str(dtype.base_type())


def to_long(wide: pl.DataFrame, layout: LeanLayout, *, value_name: str = "value") -> pl.DataFrame:
    """*wide* (columns from :func:`read_lean_parquet_wide`, possibly reduced) with one row per (row, data column):
    its row levels, one column per column level, and *value_name*.  Meant for frames already reduced or
    filtered: a large table's long form has rows × columns rows.  Numbers come out as ``Float64``, text as
    text; data columns that mix kinds (numbers and text) or a level that is both a row and a column level raise
    ``ValueError``."""
    if not layout.col:
        return wide
    keys = dict(zip(layout.physical, layout.columns))
    data = [c for c in wide.columns if c in keys]
    index = [c for c in wide.columns if c not in keys]
    clash = [level for level in layout.col if level in index]
    if clash:
        raise ValueError(f"the level {clash[0]!r} is both a row level and a column level")
    kinds: dict[str, list[str]] = {}
    for c in data:
        kind = _value_kind(wide.schema[c])
        if kind is not None:
            kinds.setdefault(kind, []).append(c)
    if len(kinds) > 1:
        parts = "; ".join(f"{kind}: {', '.join(names[:3])}" for kind, names in kinds.items())
        raise ValueError(f"the data columns mix {' and '.join(kinds)} ({parts}); select columns of one kind")
    if data and set(kinds) <= {"numbers"}:
        wide = wide.with_columns(pl.col(data).cast(pl.Float64))
    long = wide.unpivot(index=index, on=data, variable_name="__column", value_name="__value")
    mapping = pl.DataFrame(
        {"__column": data, **{level: [keys[c][i] for c in data] for i, level in enumerate(layout.col)}},
        schema={"__column": pl.String, **{level: pl.String for level in layout.col}},
    )
    long = long.join(mapping, on="__column", how="left", maintain_order="left").drop("__column")
    return long.select(*index, *layout.col, pl.col("__value").alias(value_name))       # a column of the table may be called *value_name*
