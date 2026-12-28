"""The raw results of a run in one file, ``output_raw/rolls.arrows``: the solves append to it, the output stage reads it.

Every solve (roll) puts its tables into a :class:`RollBlock`, and :meth:`RollStore.append` adds the block to the file:
the variables, the realized parameter and set slices, the reports.  The results of the rolls are never all in memory.

**The file** is a sequence of blocks, each a complete Arrow stream of one record batch (zstd) with the metadata
``format``, ``run`` (the id of the run), ``solve`` and ``number``.  The file is opened for each block and closed after
it.  So after a crash all complete blocks can be read, and no handle is open between the solves (Windows).  The order
of the blocks is the order of the solves.

**A block** has the columns ``kind, name, axis, keys, labels, values``, the same for every table:

* ``LEVEL``: a level of a row axis: *name*, the text of its rows in *labels*, their type in *keys*.  Tables with the
  same rows share the axis.
* ``TABLE``: a table over the rows of *axis*, the names of its column levels in *keys*, its form (and the types of its
  column levels) in *labels*.  Its ``COLUMN`` rows follow it.
* ``COLUMN``: a column: its key, one text per column level, in *keys*, its cells in *values*.
* ``REPORT``: a long table without an axis.  Its ``FIELD`` rows follow it: *name*, the data type in *keys*, the cells in
  *labels* (text) or *values* (numbers).

A set is a table without columns: its rows are the set.  No name is ever parsed from text.

**Per-roll files to look at** (``--csv-dump``): :meth:`RollStore.append` also writes each table of the block to
``output_raw/<table>__<roll>.parquet`` and the solve to ``_solve_order.txt``.  They are made from the encoded block, so
they show what the results are made of.
"""
from __future__ import annotations

import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

from flextool._atomic_write import retry_sharing
from flextool.lean_parquet import write_lean_parquet

STORE_FILE = "rolls.arrows"
ORDER_FILE = "_solve_order.txt"
FORMAT = "1"
#: What to do to see the raw results of a run: the end of the messages about the file.
HOW_TO_LOOK_INSIDE = "To look at the results of single solves, repeat the run with --csv-dump (GUI: Debug: Full)."

#: Write the per-roll files in every run, not only with ``--csv-dump``.  For the tests that read them.
FILES_IN_EVERY_RUN = False

LEVEL, TABLE, COLUMN, REPORT, FIELD = range(5)
#: The forms of a table.  A variable's column that a solve lacks is 0 there, a parameter's is empty.
VARIABLE, FRAME, SERIES, SET = "variable", "frame", "series", "set"
#: Suffix of a form: the columns are a MultiIndex, also with one level.
_MULTI = "+"
_SET_MARKER = "__set_marker__"

_TEXTS = pa.list_(pa.string())
_SCHEMA = pa.schema([("kind", pa.int8()), ("name", pa.string()), ("axis", pa.int32()), ("keys", _TEXTS),
                     ("labels", _TEXTS), ("values", pa.list_(pa.float64()))])
_REPORT_TYPES = {str(t): t for t in (pl.String, pl.Float64, pl.Int64, pl.Int32, pl.UInt32, pl.Boolean)}


class RollStoreError(RuntimeError):
    """The file of a run's raw results cannot be read as the results of one run."""


# ---------------------------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------------------------


def _as_text(values: Sequence, where: str) -> tuple[list, str]:
    """*values* as text (None for an empty one) and their type, ``str`` or ``int``."""
    types = {type(v) for v in values}
    if types <= {str}:
        return list(values), "str"
    out, kinds = [], set()
    for v in values:
        if v is None or (isinstance(v, float) and v != v) or v is pd.NA:
            out.append(None)
        elif isinstance(v, str):
            out.append(str(v))
            kinds.add("str")
        elif isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            out.append(str(int(v)))
            kinds.add("int")
        else:
            raise TypeError(f"{where}: a name of type {type(v).__name__} ({v!r})")
    if len(kinds) > 1:
        raise TypeError(f"{where}: names of the types {sorted(kinds)}")
    return out, kinds.pop() if kinds else "str"


def _from_text(values: Sequence, kind: str) -> list:
    return [None if v is None else int(v) for v in values] if kind == "int" else list(values)


class RollBlock:
    """The tables of the solve *solve*, the *number*-th of its run with results (0: reports beside the results);
    :meth:`RollStore.append` writes it."""

    def __init__(self, solve: str, number: int = 1) -> None:
        self.solve = solve
        self.number = number
        self.names: list[str] = []
        self._rows: list[tuple] = []        # (kind, name, axis, keys, labels), and their number of values
        self._counts: list[int] = []
        self._values: list[pa.Array] = []
        self._axes: dict[tuple, int] = {}

    def _row(self, kind: int, name: "str | None", axis: "int | None", keys: "list | None" = None,
             labels: "list | None" = None, count: int = 0) -> None:
        self._rows.append((kind, name, axis, keys, labels))
        self._counts.append(count)

    def _new(self, name: str) -> None:
        if name in self.names:
            raise ValueError(f"solve {self.solve}: two tables {name!r}")
        self.names.append(name)

    def _axis(self, index: pd.Index, table: str) -> int:
        levels = []
        for i, name in enumerate(index.names):
            texts, kind = _as_text(index.get_level_values(i).tolist(), f"{table}, rows")
            levels.append((name, kind, tuple(texts)))
        known = self._axes.get(tuple(levels))
        if known is not None:
            return known
        axis = self._axes[tuple(levels)] = len(self._axes)
        for name, kind, texts in levels:
            self._row(LEVEL, name, axis, [kind], list(texts))
        return axis

    def variable(self, name: str, frame: pd.DataFrame) -> None:
        """A variable or dual: 0 in the solves that lack one of its columns."""
        self._table(name, frame, VARIABLE)

    def slice(self, name: str, table: "pd.DataFrame | pd.Series | pd.Index") -> None:
        """The realized part of a parameter (empty in the solves that lack one of its columns) or a set."""
        if isinstance(table, pd.Index):
            self._new(name)
            self._row(TABLE, name, self._axis(table, name), [], [SET])
        elif isinstance(table, pd.Series):
            self._table(name, table.to_frame(), SERIES)
        else:
            self._table(name, table, FRAME)

    def _table(self, name: str, frame: pd.DataFrame, form: str) -> None:
        self._new(name)
        axis = self._axis(frame.index, name)
        columns = frame.columns
        by_level = [_as_text(columns.get_level_values(i).tolist(), f"{name}, columns") for i in range(columns.nlevels)]
        form += _MULTI if isinstance(columns, pd.MultiIndex) else ""
        self._row(TABLE, name, axis, list(columns.names), [form, *(kind for _, kind in by_level)])
        for key in zip(*(texts for texts, _ in by_level)):
            self._row(COLUMN, None, axis, list(key), None, len(frame))
        if len(frame) and len(columns):
            self._values.append(pa.array(frame.to_numpy(dtype=float).T.ravel()))

    def report(self, name: str, frame: pl.DataFrame) -> None:
        """A long table with its own columns, read back solve by solve."""
        self._new(name)
        self._row(REPORT, name, None)
        for column in frame.iter_columns():
            if column.dtype in (pl.Enum, pl.Categorical, pl.Null):
                column = column.cast(pl.String)
            kind = str(column.dtype)
            if kind not in _REPORT_TYPES:
                raise TypeError(f"{name}: the column {column.name!r} has the type {kind}")
            if kind == "String":
                self._row(FIELD, column.name, None, [kind], column.to_list())
            else:
                self._row(FIELD, column.name, None, [kind], None, len(column))
                self._values.append(column.cast(pl.Float64).to_arrow().cast(pa.float64()))

    def batch(self) -> pa.RecordBatch:
        columns = list(zip(*self._rows)) if self._rows else [[] for _ in range(5)]
        offsets = np.concatenate([[0], np.cumsum(self._counts, dtype=np.int64)]) if self._counts else np.zeros(1)
        if offsets[-1] > np.iinfo(np.int32).max:
            raise RollStoreError(f"solve {self.solve}: {int(offsets[-1])} result values, too many for one block")
        values = pa.concat_arrays(self._values) if self._values else pa.array([], pa.float64())
        return pa.record_batch(
            [*(pa.array(c, f.type) for c, f in zip(columns, _SCHEMA)),
             pa.ListArray.from_arrays(pa.array(offsets.astype(np.int32)), values)], schema=_SCHEMA)


class RollStore:
    """Writes the raw results of a run to *folder* (``output_raw/``), one block per solve; with *files* also the
    per-roll files (module docstring)."""

    def __init__(self, folder: "Path | str", *, files: bool = False) -> None:
        self.folder = Path(folder)
        self.run = uuid.uuid4().hex
        self.files = files or FILES_IN_EVERY_RUN
        self._begun = 0

    def begin(self, solve: str) -> RollBlock:
        """The block for the results of *solve*, the next solve of the run that writes results."""
        self._begun += 1
        return RollBlock(solve, self._begun)

    def append(self, block: RollBlock) -> None:
        """Add *block* to the file.  A write that fails raises; the blocks before it stay readable."""
        batch = block.batch()
        metadata = {"format": FORMAT, "run": self.run, "solve": block.solve, "number": str(block.number)}
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, _SCHEMA.with_metadata(metadata),
                               options=pa.ipc.IpcWriteOptions(compression="zstd")) as writer:
            writer.write_batch(batch.replace_schema_metadata(metadata))
        data = sink.getvalue()
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / STORE_FILE
        end = path.stat().st_size if path.exists() else 0

        def write() -> None:
            with path.open("ab") as file:
                file.truncate(end)          # what a try before this one left
                file.write(data)

        retry_sharing(write)
        if self.files:
            self._write_files(batch, block)

    def _write_files(self, batch: pa.RecordBatch, block: RollBlock) -> None:
        rolls = StoredRolls.of_batch(batch, block.solve)
        for name in block.names:
            path = self.folder / f"{name}__{block.solve}.parquet"
            if name in rolls.report_names:
                rolls.reports(name)[0].write_parquet(path)
                continue
            table = rolls.table(name, empty_cells=True)
            if isinstance(table, pd.Index):
                table = pd.DataFrame({_SET_MARKER: range(len(table))}, index=table)
            write_lean_parquet(table.to_frame() if isinstance(table, pd.Series) else table, path)
        if not block.number:
            return
        order = self.folder / ORDER_FILE
        solves = order.read_text(encoding="utf-8").splitlines() if order.exists() else []
        if block.solve not in solves:
            with order.open("a", encoding="utf-8") as file:
                file.write(f"{block.solve}\n")


# ---------------------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------------------


def _blocks(path: Path, fields: "list[int] | None" = None) -> Iterator[tuple[dict, pa.RecordBatch]]:
    """``(metadata, batch)`` of each block of the file at *path*, only the columns *fields* when given."""
    options = pa.ipc.IpcReadOptions(included_fields=fields) if fields else pa.ipc.IpcReadOptions()
    size, number = path.stat().st_size, 0
    with pa.OSFile(str(path)) as file:
        while file.tell() < size:
            number += 1
            try:
                with pa.ipc.open_stream(file, options=options) as reader:
                    metadata = {k.decode(): v.decode() for k, v in (reader.schema.metadata or {}).items()}
                    batch = reader.read_next_batch()
                    if any(True for _ in reader):
                        raise RollStoreError(f"{path}: block {number} has more than one part")
            except (pa.ArrowInvalid, OSError, StopIteration) as exc:
                raise RollStoreError(
                    f"{path}: block {number} is not complete (the run was stopped while it wrote it), the "
                    f"{number - 1} before it are.  {HOW_TO_LOOK_INSIDE}") from exc
            if metadata.get("format") != FORMAT:
                raise RollStoreError(f"{path}: written by another FlexTool version (format {metadata.get('format')}, "
                                     f"this one reads {FORMAT})")
            yield metadata, batch


@dataclass
class _Table:
    """A table over the solves that have it, in solve order."""

    form: str
    levels: list                                    # the names of the column levels
    types: list[str]
    axis: list                                      # [(level name, type)]
    parts: dict = field(default_factory=dict)       # {solve: _Part}


@dataclass
class _Part:
    block: int
    labels: list                                    # the text of the rows, one list per level
    columns: "pa.Array"                             # the column keys
    first: int                                      # the first COLUMN row in the block

    @property
    def height(self) -> int:
        return len(self.labels[0]) if self.labels else 0


class StoredRolls:
    """The raw results of the run in *folder* (``output_raw/``): empty without a file.

    ``solves``: the solves with results, in run order.  A table of a solve that was written twice is the later one.
    :meth:`table` gives a table over all solves, :meth:`reports` the report of each solve.  The names and rows are read
    at once, the values (into frames of the final size, one block at a time) when the first table is asked for; a table
    is handed out once, so that its memory is free when its reader drops it."""

    def __init__(self, folder: "Path | str") -> None:
        self.path = Path(folder) / STORE_FILE
        self._batch: "pa.RecordBatch | None" = None
        self._read_names([] if not self.path.exists() else _blocks(self.path, [0, 1, 2, 3, 4]))

    @classmethod
    def of_batch(cls, batch: pa.RecordBatch, solve: str) -> "StoredRolls":
        """The results of one block that is not read from a file."""
        rolls = cls.__new__(cls)
        rolls.path = Path(STORE_FILE)
        rolls._batch = batch
        rolls._read_names([({"solve": solve, "run": ""}, batch)])
        return rolls

    # -- names and rows --------------------------------------------------------------------------------

    def _read_names(self, blocks) -> None:
        self.solves: list[str] = []
        self._tables: dict[str, _Table] = {}
        self._reports: dict[str, dict[str, int]] = {}       # {name: {solve: block}}
        self._matrices: "dict[str, np.ndarray] | None" = None
        self._frames: dict[tuple[str, str], pl.DataFrame] = {}
        run = None
        for number, (metadata, batch) in enumerate(blocks):
            if run not in (None, metadata["run"]):
                raise RollStoreError(f"{self.path} holds the results of two runs: only one run at a time can use a "
                                     "work folder.  Run them again, each in a folder of its own.")
            run, solve = metadata["run"], metadata["solve"]
            if solve not in self.solves:
                self.solves.append(solve)
            self._read_block_names(number, solve, batch)

    def _read_block_names(self, number: int, solve: str, batch: pa.RecordBatch) -> None:
        kinds, names, axes = (batch.column(i).to_numpy(zero_copy_only=False) for i in (0, 1, 2))
        keys, labels = batch.column(3), batch.column(4)
        rows_of: dict[int, list] = {}
        ends = np.append(np.flatnonzero((kinds != COLUMN) & (kinds != FIELD)), len(kinds))
        for start, end in zip(ends[:-1].tolist(), ends[1:].tolist()):
            kind, name = kinds[start], names[start]
            if kind == LEVEL:
                rows_of.setdefault(int(axes[start]), []).append((name, keys[start].as_py()[0], labels[start].as_py()))
            elif kind == REPORT:
                self._reports.setdefault(name, {})[solve] = number
            else:
                axis = rows_of[int(axes[start])]
                form, *types = labels[start].as_py()
                table = self._tables.get(name)
                if table is None or not table.parts:
                    table = self._tables[name] = _Table(form, keys[start].as_py(), types, [a[:2] for a in axis])
                elif len(axis) == len(table.axis):          # an empty level has no type of its own
                    table.axis = [(n, t if t != "str" else new[1]) for (n, t), new in zip(table.axis, axis)]
                    table.types = [t if t != "str" else new for t, new in zip(table.types, types)]
                table.parts[solve] = _Part(number, [a[2] for a in axis], keys.slice(start + 1, end - start - 1), start + 1)

    def solves_with(self, name: str) -> list[str]:
        """The solves that have the table or report *name*."""
        parts = self._tables[name].parts if name in self._tables else self._reports.get(name, {})
        return [s for s in self.solves if s in parts]

    @property
    def report_names(self) -> set[str]:
        return set(self._reports)

    # -- values ----------------------------------------------------------------------------------------

    def _kept_parts(self, name: str) -> "list[tuple[str, _Part]]":
        """The parts of a table in solve order.  Those of a parameter or set without a row do not count: their columns
        are no columns of the whole."""
        table = self._tables[name]
        parts = [(s, table.parts[s]) for s in self.solves if s in table.parts]
        if table.form.startswith(VARIABLE):
            return parts
        return [p for p in parts if p[1].height] or parts[:1]

    def _read_values(self) -> None:
        self._matrices, places = {}, {}
        self._keys: dict[str, list] = {}
        for name, table in self._tables.items():
            at, position, last = 0, {}, None
            for solve, part in self._kept_parts(name):
                if last is None or not part.columns.equals(last[0]):
                    last = (part.columns, np.array([position.setdefault(tuple(k), len(position))
                                                    for k in part.columns.to_pylist()], dtype=np.int64))
                places.setdefault(part.block, []).append((name, part, at, last[1]))
                at += part.height
            self._keys[name] = list(position)
            if not table.form.startswith(SET):
                self._matrices[name] = np.full((len(position), at), np.nan)
        reports: dict[int, dict[str, str]] = {}
        for name, parts in self._reports.items():
            for solve, number in parts.items():
                reports.setdefault(number, {})[name] = solve
        blocks = ([({}, self._batch)] if self._batch is not None
                  else _blocks(self.path) if self.path.exists() else [])
        for number, (_, batch) in enumerate(blocks):
            values = batch.column(5)
            offsets, flat = values.offsets.to_numpy(), values.values
            numbers = flat.to_numpy(zero_copy_only=False)
            for name, part, at, columns in places.get(number, ()):
                if part.height and len(columns):
                    first = offsets[part.first]
                    cells = numbers[first:first + len(columns) * part.height].reshape(len(columns), part.height)
                    self._matrices[name][columns, at:at + part.height] = cells
            if number in reports:
                self._read_reports(batch, offsets, flat, reports[number])

    def _read_reports(self, batch: pa.RecordBatch, offsets: np.ndarray, flat: pa.Array, solves: dict[str, str]) -> None:
        kinds, names = (batch.column(i).to_pylist() for i in (0, 1))
        for start, kind in enumerate(kinds):
            if kind != REPORT or names[start] not in solves:
                continue
            columns, i = [], start + 1
            while i < len(kinds) and kinds[i] == FIELD:
                dtype = _REPORT_TYPES[batch.column(3)[i].as_py()[0]]
                cells = (batch.column(4)[i].values if dtype == pl.String
                         else flat.slice(offsets[i], offsets[i + 1] - offsets[i]))
                columns.append(pl.Series(names[i], pl.from_arrow(cells), dtype=pl.String) if dtype == pl.String
                               else pl.Series(names[i], pl.from_arrow(cells)).cast(dtype))
                i += 1
            self._frames[names[start], solves[names[start]]] = pl.DataFrame(columns)

    def _values_of(self, name: str) -> np.ndarray:
        if self._matrices is None:
            self._read_values()
        try:
            return self._matrices.pop(name)
        except KeyError:
            raise RollStoreError(f"the table {name!r} has been handed out already") from None

    def table(self, name: str, *, empty_cells: bool = False) -> "pd.DataFrame | pd.Series | pd.MultiIndex | None":
        """The table *name* over all its solves, None when no solve has it.  Its rows are in solve order, its columns in
        the order they first appear.  A cell that a solve lacks is 0 in a variable (empty with *empty_cells*) and empty
        in a parameter."""
        table = self._tables.get(name)
        if table is None:
            return None
        rows = [[] for _ in table.axis]
        for _, part in self._kept_parts(name):
            for texts, more in zip(rows, part.labels):
                texts.extend(more)
        levels = [_from_text(texts, kind) for texts, (_, kind) in zip(rows, table.axis)]
        names = [n for n, _ in table.axis]
        index = pd.MultiIndex.from_arrays(levels, names=names) if len(names) > 1 else pd.Index(levels[0], name=names[0])
        form = table.form.removesuffix(_MULTI)
        if form == SET:
            return index
        matrix = self._values_of(name)
        if form == VARIABLE and not empty_cells:
            matrix[np.isnan(matrix)] = 0.0
        if form == SERIES:
            return pd.Series(matrix[0], index=index, name=self._keys[name][0][0])
        keys = [_from_text(texts, kind) for texts, kind in zip(zip(*self._keys[name]), table.types)]
        keys = keys or [[] for _ in table.levels]
        columns = (pd.MultiIndex.from_arrays(keys, names=table.levels) if table.form.endswith(_MULTI)
                   else pd.Index(keys[0], name=table.levels[0]))
        return pd.DataFrame(matrix.T, index=index, columns=columns, copy=False)

    def reports(self, name: str) -> list[pl.DataFrame]:
        """The report *name* of each solve that has it, in solve order."""
        if self._matrices is None:
            self._read_values()
        return [self._frames[name, solve] for solve in self.solves_with(name)]


__all__ = ["HOW_TO_LOOK_INSIDE", "RollBlock", "RollStore", "RollStoreError", "STORE_FILE", "StoredRolls"]
